//! **Admission**: turns a parsed request into the engine's [`RequestWire`], or refuses it. The
//! result depends only on the request and the served model. The tokenizer library's word cache and
//! the tokens of recent chats ([`crate::text::KeptChats`]) change its speed, never its output.
//!
//! The rules:
//! 1. A model name other than the served one is refused (404). A key that the request parse does
//!    not read is refused by name (400), such as `typical_p` or a misspelt `min-p`, so a client is
//!    told whenever it would get something other than it asked for. Three kinds of such keys are
//!    accepted: one of [`HARMLESS_KEYS`] with any value, one of [`TRUE_KEYS`] at `true` (vLLM's
//!    default), and any key whose value asks for nothing (`null`, `0`, `[]`, `{}`, and `false`
//!    except for [`TRUE_KEYS`]). Keys that the parse reads have their own rules there (a penalty at
//!    its neutral value, `n` 1, ...); an adapter and a guided decode are read there and refused
//!    here.
//! 2. The prompt: token ids as sent; a text prompt encoded by the tokenizer with its special
//!    tokens; a chat rendered by the chat template and encoded without adding special tokens.
//!    Without a tokenizer, text and chats are refused; without a template, chats are. A chat's
//!    pictures are refused unless the model takes them ([`ServedModel::pictures`]). If it does,
//!    each is checked ([`crate::picture::look`]) and gets its places in the prompt, and
//!    [`read_pictures`] later adds each as an input of its own after the prompt.
//! 3. The stop tokens: the served model's stop set (none under `ignore_eos`), then
//!    `stop_token_ids`, without repeats.
//! 4. The budget: `max_tokens` as parsed (a completion's default of 16 is the parse's). With none
//!    (`null`, or a chat that names none) it is the rest of the positions that a request may take
//!    ([`ServedModel::max_request_tokens`]). A prompt and budget that need more positions are
//!    refused (400), as vLLM 0.34 refuses what does not fit its context.
//! 5. The sampling settings: [`sampling::settings`] of the request's keys, each key the request
//!    leaves out taking the model's default ([`served::SamplingDefaults`], from
//!    `generation_config.json`).
//!
//! The request has the parameters that the served decode rule reads, made by the rule's own
//! function ([`DecodeRule::settings`]), and names the deployment's decode rule.
//! `EngineClient::submit` checks it again (the rule's `admits` and the deployment's places,
//! refusing with `SubmitErrorWire`); the checks here only answer a client sooner and with a clearer
//! reason. What the reply needs beyond the request stays in the parsed request (the stop strings,
//! `include_stop_str_in_output`, the response mode), in [`AdmittedRequest`] (the stop set and
//! budget) and in [`ServedModel`] (the tokenizer's end token).

pub mod sampling;
pub mod served;
pub mod settings;

use coral_runtime_requests::{
    tensor, IntKind, NamedTensorWire, RequestWire, TensorCodecWire, TensorDataWire,
};
use minijinja::Value;

use crate::parse::chat::{Chat, Segs, TemplateArg, TemplateValue, EFFORTS};
use crate::parse::completion::{Ext, OpenAiRequest, Prompt};
use crate::parse::json::{Decimal, Ignored, SkippedValue};
use crate::picture::{self, PictureError, PictureForm};
use crate::text::{ChatOwner, ChatSegments, ChatTemplate, SegmentKind};
pub use served::{SamplingDefaults, ServedModel, DecodeRule, TextFiles, TextLoadError};
pub use settings::{ClientSettings, RuleSettings};

/// **Keys the parse does not read that cannot change a reply**: accepted with any value.
/// Bookkeeping that OpenAI's API and its clients send (`metadata`, `store`, `service_tier`,
/// `prompt_cache_key`, `safety_identifier`) and request tags (`request_id`, `priority`). vLLM's
/// benchmark client sends none of them; every key it sends is read.
pub const HARMLESS_KEYS: [&str; 7] = [
    "metadata",
    "priority",
    "prompt_cache_key",
    "request_id",
    "safety_identifier",
    "service_tier",
    "store",
];

/// **Keys accepted only at their neutral value `true`** (vLLM's default, what this server does):
/// any other value would change the prompt or the reply's text, so it is refused by name.
pub const TRUE_KEYS: [&str; 3] = [
    "add_generation_prompt",
    "skip_special_tokens",
    "spaces_between_special_tokens",
];

/// **Why a request is refused at admission**, before the engine sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RefusedRequest {
    /// The request names a model other than the served one (404).
    Model,
    /// A key this server does not read or serve, by name (400).
    Key(String),
    /// A text or chat prompt, but the model has no tokenizer: send token ids (400).
    NoTokenizer,
    /// A chat request, but the model has no chat template (400).
    NoTemplate,
    /// An image part, and the model takes none (400).
    Image,
    /// More image parts than a request may have (400).
    Pictures {
        /// How many the chat has.
        asked: usize,
        /// The most that a request may have.
        most: usize,
    },
    /// An image part whose picture is refused (400): its index among the chat's pictures, from 0,
    /// and why.
    Picture(usize, PictureError),
    /// The prompt's text cannot be served (400): it is not UTF-8, the template refuses the chat, it
    /// encodes to no tokens, or a chat with pictures contains the tokens that stand for one. Holds
    /// the message for the client.
    Text(String),
    /// The prompt and the budget need more positions than a request may take (400): how many, and
    /// the served limit (the engine's places, not the model's context length).
    TooLarge {
        /// The positions the request needs: its prompt and its budget (at least one new token).
        asked: u64,
        /// The positions a request may take.
        limit: u64,
    },
}

/// **Admits a completion request.**
pub fn completion(
    served: &ServedModel,
    req: &OpenAiRequest,
) -> Result<AdmittedRequest, RefusedRequest> {
    model(served, req.model.as_deref())?;
    extension(&req.ext)?;
    refused_key(&req.ignored)?;
    let settings = |prompt_tokens: usize| {
        let sent = Sent {
            max_tokens: req.max_tokens.filter(|_| req.max_tokens_sent),
            default_max_tokens: req.max_tokens.filter(|_| !req.max_tokens_sent),
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            seed: req.seed,
            stop_token_ids: &req.stop_token_ids,
            ignore_eos: req.ignore_eos,
        };
        settings_of(served, sent, prompt_tokens)
    };
    let (prompt, made) = match &req.prompt {
        Prompt::Ids(ids) => {
            // Made first, so that a prompt that is too long is not copied.
            let made = settings(ids.len())?;
            (ids.clone(), made)
        }
        Prompt::Text(bytes) => {
            let tokenizer = served.tokenizer().ok_or(RefusedRequest::NoTokenizer)?;
            let prompt = tokenizer
                .prompt(utf8(bytes)?)
                .ok_or_else(|| RefusedRequest::Text("the prompt encodes to no tokens".into()))?;
            let made = settings(prompt.len())?;
            (prompt, made)
        }
    };
    Ok(admitted(served, prompt, made))
}

/// **Admits a chat request**, except that its pictures are still to be read
/// ([`AdmittedRequest::unread`]). `whose` is the client that sent it: the tokens of what it sent
/// before are reused where this chat begins the same. `None`: the client is not known, and nothing
/// of the chat is reused or kept.
pub fn chat(
    served: &ServedModel,
    req: &Chat,
    whose: Option<ChatOwner>,
) -> Result<AdmittedRequest, RefusedRequest> {
    model(served, req.model.as_deref())?;
    refused_key(&req.ignored)?;
    let urls: Vec<&[u8]> = req.segs.image_urls().collect();
    let form = served.pictures().filter(|_| !urls.is_empty());
    match form {
        None if !urls.is_empty() => return Err(RefusedRequest::Image),
        Some((form, _)) if urls.len() > form.most => {
            return Err(RefusedRequest::Pictures {
                asked: urls.len(),
                most: form.most,
            })
        }
        _ => {}
    }
    let tokenizer = served.tokenizer().ok_or(RefusedRequest::NoTokenizer)?;
    let template = served.template().ok_or(RefusedRequest::NoTemplate)?;
    let roles: Vec<&str> = req.segs.msg_roles.iter().map(|r| r.name()).collect();
    let (mut kinds, mut texts) = (Vec::new(), Vec::new());
    for (kind, bytes) in req.segs.kinds.iter().zip(req.segs.bytes.iter()) {
        let (kind, text) = match kind {
            SegmentKind::Text => (SegmentKind::Text, utf8(bytes)?),
            SegmentKind::Image => (SegmentKind::Image, ""),
        };
        kinds.push(kind);
        texts.push(text);
    }
    let segments = ChatSegments::new(&roles, &req.segs.msgs, &kinds, &texts)
        .ok_or_else(|| RefusedRequest::Text("the messages do not form a conversation".into()))?;
    let mut rendered = template
        .render_with(&segments, true, template_settings(template, req)?)
        .map_err(|e| RefusedRequest::Text(e.0))?;
    if let Some((form, _)) = form {
        rendered =
            picture::expand(&rendered, form, urls.len()).map_err(|_| picture_tokens(form))?;
    }
    let prompt = served
        .chats()
        .chat_prompt(tokenizer, whose, &rendered)
        .ok_or_else(|| RefusedRequest::Text("the rendered chat encodes to no tokens".into()))?;
    let sent = Sent {
        max_tokens: req.max_tokens,
        default_max_tokens: None,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        seed: req.seed,
        stop_token_ids: &req.stop_token_ids,
        ignore_eos: req.ignore_eos,
    };
    let made = settings_of(served, sent, prompt.len())?;
    let mut admitted = admitted(served, prompt, made);
    if let Some((form, place)) = form {
        let tokens =
            picture::place_tokens(&admitted.prompt, form, *place, served.vocab(), urls.len())
                .map_err(|_| picture_tokens(form))?;
        admitted.request.inputs = vec![named("prompt", &tokens)];
        for (i, url) in urls.iter().enumerate() {
            picture::look(url).map_err(|e| RefusedRequest::Picture(i, e))?;
        }
        admitted.unread = Some(Unread {
            pictures: urls.len(),
            form: *form,
        });
    }
    Ok(admitted)
}

/// **Reads the pictures of an admitted chat** whose segments are `segs`. Each becomes an input
/// after the prompt, in the chat's order. This is the part of admission that takes much memory
/// ([`picture::decode_bound`]) and time, so the transport bounds how many chats do it at once. The
/// segments' text is freed at the end. `now` says how many chats are having their pictures read,
/// this one included.
pub fn read_pictures(
    segs: Segs,
    mut admitted: AdmittedRequest,
    now: &dyn Fn() -> usize,
) -> Result<AdmittedRequest, RefusedRequest> {
    let Some(Unread { form, .. }) = admitted.unread.take() else {
        return Ok(admitted);
    };
    for (i, url) in segs.image_urls().enumerate() {
        let bytes =
            picture::of_url(url, form.size, now).map_err(|e| RefusedRequest::Picture(i, e))?;
        admitted.request.inputs.push(picture_input(bytes, &form));
    }
    Ok(admitted)
}

/// A picture as the engine takes it: 8-bit samples, one plane for each color.
fn picture_input(bytes: Vec<u8>, form: &PictureForm) -> NamedTensorWire {
    let shape = vec![3, form.size.rows as u64, form.size.columns as u64];
    let data = TensorDataWire {
        codec: TensorCodecWire::Int(IntKind::U8),
        shape,
        bytes,
    };
    NamedTensorWire {
        name: form.input.to_owned(),
        data,
    }
}

/// The refusal of a chat with pictures whose text contains the tokens that stand for a picture. One
/// case is not refused: if the template reads a message as a string, a mark that the client wrote
/// there stands for one of the message's own pictures, as in vLLM.
fn picture_tokens(form: &PictureForm) -> RefusedRequest {
    let PictureForm {
        start, place, end, ..
    } = form;
    RefusedRequest::Text(format!(
        "the text of a chat with pictures may not contain {start}, {place} or {end}"
    ))
}

/// What the request sets in the chat template, as vLLM v0.34.0 passes it on: `chat_template_kwargs`
/// by name, then `reasoning_effort`, which replaces the same name there. That effort also sets
/// `enable_thinking` (`false` for `none`), unless the request itself sets `enable_thinking` or
/// `thinking`.
///
/// Refused by name, where vLLM goes on:
/// - a name in `chat_template_kwargs` that the template does not read, or whose value is an array,
///   an object or a number out of range;
/// - a `reasoning_effort` in there that is none of [`EFFORTS`] and not `null`;
/// - `reasoning_effort` for a template that reads neither that name nor `enable_thinking`;
/// - the effort `none` together with a setting that turns thinking on.
fn template_settings(
    template: &ChatTemplate,
    req: &Chat,
) -> Result<Vec<(String, Value)>, RefusedRequest> {
    let mut out = Vec::new();
    for TemplateArg { name, value } in &req.settings {
        let name = utf8(name)?;
        let real = |text: &str| {
            text.parse::<f64>()
                .ok()
                .filter(|x| x.is_finite())
                .map(Value::from)
        };
        let number = |text: &str| {
            text.parse::<i64>()
                .ok()
                .map(Value::from)
                .or_else(|| real(text))
        };
        let value = match value {
            TemplateValue::Null => Some(Value::from(())),
            TemplateValue::Bool(b) => Some(Value::from(*b)),
            TemplateValue::Number(text) => number(utf8(text)?),
            TemplateValue::Text(text) => Some(Value::from(utf8(text)?)),
            TemplateValue::Nested => None,
        };
        match value {
            Some(value)
                if template.reads(name) && (name != "reasoning_effort" || known_effort(&value)) =>
            {
                out.push((name.to_owned(), value));
            }
            _ => return Err(RefusedRequest::Key(format!("chat_template_kwargs.{name}"))),
        }
    }
    let wish = |of: &(String, Value)| matches!(of.0.as_str(), "enable_thinking" | "thinking");
    let none = match &req.effort {
        Some(effort) => effort == b"none",
        None => out
            .iter()
            .any(|(name, value)| name == "reasoning_effort" && value.as_str() == Some("none")),
    };
    let unread = !template.reads("reasoning_effort") && !template.reads("enable_thinking");
    if (none && out.iter().any(|of| wish(of) && of.1.is_true())) || (req.effort.is_some() && unread)
    {
        return Err(RefusedRequest::Key("reasoning_effort".to_owned()));
    }
    let Some(effort) = req.effort.as_deref() else {
        return Ok(out);
    };
    let (effort, named) = (utf8(effort)?, template.reads("reasoning_effort"));
    if named {
        out.retain(|(name, _)| name != "reasoning_effort");
        out.push(("reasoning_effort".to_owned(), Value::from(effort)));
    }
    if template.reads("enable_thinking") && !out.iter().any(wish) {
        out.push(("enable_thinking".to_owned(), Value::from(effort != "none")));
    }
    Ok(out)
}

/// Whether `value` is one of [`EFFORTS`], or `null`.
fn known_effort(value: &Value) -> bool {
    value.is_none() || value.as_str().is_some_and(|name| EFFORTS.contains(&name))
}

/// The keys of a request that a decode rule may read, as sent.
struct Sent<'a> {
    max_tokens: Option<u32>,
    /// The longest answer where the client names none; `None`: all the room there is.
    default_max_tokens: Option<u32>,
    temperature: Option<Decimal>,
    top_p: Option<Decimal>,
    top_k: Option<u32>,
    min_p: Option<Decimal>,
    seed: Option<u64>,
    stop_token_ids: &'a [u32],
    ignore_eos: bool,
}

/// What the served rule makes of these keys, the model's default standing in for each sampling key
/// that the request leaves out.
fn settings_of(
    served: &ServedModel,
    sent: Sent<'_>,
    prompt_tokens: usize,
) -> Result<RuleSettings, RefusedRequest> {
    let d = served.defaults();
    let sampling = sampling::settings(
        sent.temperature.or(d.temperature),
        sent.top_p.or(d.top_p),
        sent.top_k.or(d.top_k),
        sent.min_p.or(d.min_p),
        sent.seed,
    );
    served.settings(ClientSettings {
        max_tokens: sent.max_tokens,
        default_max_tokens: sent.default_max_tokens,
        temperature: sent.temperature,
        top_p: sent.top_p,
        top_k: sent.top_k,
        min_p: sent.min_p,
        seed: sent.seed,
        stop_token_ids: sent.stop_token_ids,
        sampling,
        stop: stop(served, sent.ignore_eos, sent.stop_token_ids),
        prompt_tokens,
        limit: served.max_request_tokens(),
    })
}

/// **An admitted request**: what goes to `EngineClient::submit`, and what the reply needs
/// afterwards.
pub struct AdmittedRequest {
    /// The engine's request for the served decode rule. Its input is `prompt` (the token ids). Its
    /// parameters are those that the rule reads ([`DecodeRule::settings`]).
    ///
    /// A chat with pictures has one more input for each picture ([`PictureForm::input`]), in order,
    /// once they are read. In its `prompt`, the places of a picture hold the vocabulary's size plus
    /// 0, 1, 2 and so on: the row of the picture that belongs there.
    pub request: RequestWire,
    /// The stop token ids.
    pub stop: Vec<u32>,
    /// The token budget.
    pub max_new: u32,
    /// The prompt's token ids (after the chat template, for a chat). Their count is the usage's
    /// `prompt_tokens`, and a reply returns them under `return_token_ids`. Here a picture's places
    /// hold the tokenizer's own place token.
    pub prompt: Vec<u32>,
    /// The pictures that are still to be read ([`read_pictures`]); until then `request` lacks their
    /// inputs. `None`: `request` is complete.
    pub unread: Option<Unread>,
}

/// The pictures of an admitted chat before they are read.
#[derive(Clone, Copy, Debug)]
pub struct Unread {
    /// How many.
    pub pictures: usize,
    /// How the model takes them.
    pub form: PictureForm,
}

impl Unread {
    /// How many bytes they have once they are read.
    pub fn bytes(&self) -> usize {
        self.pictures * self.form.size.bytes()
    }
}

/// The engine's request for `prompt`, with what the rule made of its settings.
fn admitted(served: &ServedModel, prompt: Vec<u32>, made: RuleSettings) -> AdmittedRequest {
    let RuleSettings {
        params,
        max_new,
        stop,
    } = made;
    let request = RequestWire {
        inputs: vec![named("prompt", &prompt)],
        params,
        rule: served.rule(),
        label: 0,
    };
    AdmittedRequest {
        request,
        stop,
        max_new,
        prompt,
        unread: None,
    }
}

/// A `u32` tensor along one axis, by name.
fn named(name: &str, words: &[u32]) -> NamedTensorWire {
    NamedTensorWire {
        name: name.to_owned(),
        data: tensor::of_u32s(words),
    }
}

/// Refuses a model name other than the served one; no name is the served model.
fn model(served: &ServedModel, name: Option<&[u8]>) -> Result<(), RefusedRequest> {
    match name {
        Some(n) if n != served.name() => Err(RefusedRequest::Model),
        _ => Ok(()),
    }
}

/// Refuses a completion's adapter or guided decode.
fn extension(ext: &Ext) -> Result<(), RefusedRequest> {
    if ext.adapter.is_some() {
        Err(RefusedRequest::Key("adapter".into()))
    } else if ext.guided_fsm.is_some() {
        Err(RefusedRequest::Key("guided_fsm".into()))
    } else {
        Ok(())
    }
}

/// Refuses the first ignored key that could change the reply: one whose value is not blank (`false`
/// is blank except for [`TRUE_KEYS`], where it asks for something), unless it is one of
/// [`HARMLESS_KEYS`] or one of [`TRUE_KEYS`] at `true`.
fn refused_key(ignored: &Ignored) -> Result<(), RefusedRequest> {
    let listed = |list: &[&str], name: &[u8]| list.iter().any(|k| k.as_bytes() == name);
    for (name, value) in ignored.iter() {
        let accepted = match value {
            SkippedValue::Blank => true,
            SkippedValue::False => !listed(&TRUE_KEYS, name),
            SkippedValue::True => listed(&HARMLESS_KEYS, name) || listed(&TRUE_KEYS, name),
            SkippedValue::Other => listed(&HARMLESS_KEYS, name),
        };
        if !accepted {
            return Err(RefusedRequest::Key(
                String::from_utf8_lossy(name).into_owned(),
            ));
        }
    }
    Ok(())
}

/// Text as UTF-8, or refused.
fn utf8(bytes: &[u8]) -> Result<&str, RefusedRequest> {
    std::str::from_utf8(bytes).map_err(|_| RefusedRequest::Text("the text is not UTF-8".into()))
}

/// The stop tokens: the served model's stop set unless `ignore_eos`, then the request's, without
/// repeats.
fn stop(served: &ServedModel, ignore_eos: bool, request_ids: &[u32]) -> Vec<u32> {
    let model_ids: &[u32] = if ignore_eos { &[] } else { served.stop_set() };
    let mut ids: Vec<u32> = Vec::with_capacity(model_ids.len() + request_ids.len());
    for &id in model_ids.iter().chain(request_ids) {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

#[cfg(test)]
pub(crate) mod tests {
    use super::served::tests::{config, info, RULE, TOKENIZER, TOKENIZER_CONFIG};
    use super::*;
    use crate::parse::chat::chat as parse_chat;
    use crate::picture::PictureSize;
    use crate::parse::completion::{completion as parse_completion, Completion};

    /// A served model of 100 tokens and context 64 with end tokens 2 (the tokenizer's) and 7, a
    /// tokenizer and a chat template when `text`, else ids only.
    fn served(text: bool) -> ServedModel {
        let files = TextFiles {
            tokenizer: text.then(|| TOKENIZER.as_bytes().to_vec()),
            tokenizer_config: text.then(|| TOKENIZER_CONFIG.as_bytes().to_vec()),
            config: config(100, r#"{"eos_token_id":[2,7]}"#),
            ..TextFiles::default()
        };
        ServedModel::load(&info(), &files, RULE).expect("loads")
    }

    /// The first tensor of `list` named `name`.
    pub(crate) fn tensor<'a>(
        list: &'a [NamedTensorWire],
        name: &str,
    ) -> Option<&'a coral_runtime_requests::TensorDataWire> {
        list.iter().find(|t| t.name == name).map(|t| &t.data)
    }

    /// The words of the request's tensor `name` (an input, else a parameter).
    fn words(a: &AdmittedRequest, name: &str) -> Option<Vec<u32>> {
        let t = tensor(&a.request.inputs, name).or_else(|| tensor(&a.request.params, name))?;
        tensor::words(t)
            .expect("integer words")
            .map(|w| u32::try_from(w).ok())
            .collect()
    }

    fn prompt(a: &AdmittedRequest) -> Vec<u32> {
        words(a, "prompt").expect("a prompt")
    }

    fn admit(s: &ServedModel, body: &str) -> Result<AdmittedRequest, RefusedRequest> {
        match parse_completion(body.as_bytes(), 100).expect("parses") {
            Completion::Served(r) => completion(s, &r),
            Completion::Unserved(u) => panic!("unserved {u:?}"),
        }
    }

    fn admit_chat(s: &ServedModel, body: &str) -> Result<AdmittedRequest, RefusedRequest> {
        let parsed = parse_chat(body.as_bytes(), 100).expect("parses");
        let admitted = chat(s, &parsed, None)?;
        assert_eq!(
            admitted.unread.map_or(0, |u| u.pictures),
            admitted.prompt.iter().filter(|t| **t == 5).count(),
            "one a mark"
        );
        read_pictures(parsed.segs, admitted, &|| 1)
    }

    /// **Token ids pass as sent, with the model's stop set then the request's stop ids, and the
    /// parse's budget.** `ignore_eos` drops the model's stop set; a repeated id is kept once.
    #[test]
    fn an_id_prompt_passes_as_sent() {
        let r =
            admit(&served(false), r#"{"prompt":[5,6],"stop_token_ids":[9,7]}"#).expect("admits");
        assert_eq!(
            (prompt(&r), r.stop.clone(), r.max_new),
            (vec![5, 6], vec![2, 7, 9], 16)
        );
        assert_eq!(
            (words(&r, "stop"), words(&r, "max_new"), r.request.rule),
            (Some(vec![2, 7, 9]), Some(vec![16]), 0)
        );
        let r = admit(
            &served(false),
            r#"{"prompt":[5],"ignore_eos":true,"stop_token_ids":[7]}"#,
        )
        .expect("admits");
        assert_eq!(r.stop, vec![7]);
    }

    /// **The budget**: `max_tokens` as given; `null` is the rest of the context (64 minus the
    /// prompt); a prompt and budget past 64 refuse (400, as vLLM). Control: exactly 64 admits.
    #[test]
    fn the_budget_fits_the_context_or_refuses() {
        let s = served(false);
        assert_eq!(
            admit(&s, r#"{"prompt":[1,2],"max_tokens":null}"#).map(|r| r.max_new),
            Ok(62)
        );
        assert_eq!(
            admit(&s, r#"{"prompt":[1,2],"max_tokens":62}"#).map(|r| r.max_new),
            Ok(62)
        );
        let over = Err(RefusedRequest::TooLarge {
            asked: 65,
            limit: 64,
        });
        assert_eq!(
            admit(&s, r#"{"prompt":[1,2],"max_tokens":63}"#).map(|r| r.max_new),
            over
        );
        let full = format!(
            r#"{{"prompt":[{}],"max_tokens":null}}"#,
            vec!["1"; 64].join(",")
        );
        assert_eq!(admit(&s, &full).map(|r| r.max_new), over);
    }

    /// **A rule's own function makes the settings**: one that reads no parameter gets none, its
    /// answer has the length that its words say, and what it cannot do is refused by name. An
    /// absent `max_tokens` reaches it as absent, though the endpoint has a number for it.
    #[test]
    fn a_rule_from_outside_makes_its_own_settings() {
        fn fixed(words: &[u64], asked: ClientSettings<'_>) -> Result<RuleSettings, RefusedRequest> {
            if asked.max_tokens.is_some() {
                return Err(RefusedRequest::Key("max_tokens".into()));
            }
            Ok(RuleSettings {
                params: vec![],
                max_new: words[0] as u32,
                stop: vec![],
            })
        }
        let files = TextFiles {
            config: config(100, r#"{"eos_token_id":[2,7]}"#),
            ..TextFiles::default()
        };
        let rule = DecodeRule {
            settings: fixed,
            ..RULE
        };
        let s = ServedModel::load(&info(), &files, rule).expect("loads");
        let r = admit(&s, r#"{"prompt":[5,6]}"#).expect("admits");
        assert_eq!(
            (prompt(&r), r.request.params, r.max_new, r.stop),
            (vec![5, 6], vec![], 100, vec![])
        );
        assert_eq!(
            admit(&s, r#"{"prompt":[5,6],"max_tokens":3}"#).map(drop),
            Err(RefusedRequest::Key("max_tokens".into()))
        );
    }

    /// **Another model's name refuses (404); the served name or none admits.**
    #[test]
    fn another_models_name_refuses() {
        let s = served(false);
        assert_eq!(
            admit(&s, r#"{"prompt":[1],"model":"other"}"#).map(drop),
            Err(RefusedRequest::Model)
        );
        assert!(admit(&s, r#"{"prompt":[1],"model":"m"}"#).is_ok());
    }

    /// **Every key the parse does not read is refused by name unless it cannot change the reply**:
    /// `typical_p`, a misspelt `min-p`, an unknown key, `kv_transfer_params`, `logit_bias` and an
    /// adapter are refused; `repetition_penalty` 1.1 is refused by the parse as a penalty.
    /// Accepted: blank values, the harmless keys with any value, `skip_special_tokens` at `true`
    /// (refused at `false`), and vLLM's benchmark client's completion request.
    #[test]
    fn keys_not_read_are_refused_by_name_unless_harmless() {
        let s = served(false);
        let key = |k: &str| Err(RefusedRequest::Key(k.into()));
        for (body, k) in [
            (r#"{"prompt":[1],"typical_p":0.9}"#, "typical_p"),
            (r#"{"prompt":[1],"min-p":0.1}"#, "min-p"),
            (r#"{"prompt":[1],"some_key":[1]}"#, "some_key"),
            (
                r#"{"prompt":[1],"kv_transfer_params":{"do_remote_decode":true}}"#,
                "kv_transfer_params",
            ),
            (r#"{"prompt":[1],"logit_bias":{"5":1}}"#, "logit_bias"),
            (r#"{"prompt":[1],"adapter":"a"}"#, "adapter"),
            (
                r#"{"prompt":[1],"skip_special_tokens":false}"#,
                "skip_special_tokens",
            ),
            (r#"{"prompt":[1],"echo_x":false,"x":1}"#, "x"),
            (
                r#"{"prompt":[1],"store":true,"skip_special_tokens":"yes"}"#,
                "skip_special_tokens",
            ),
        ] {
            assert_eq!(admit(&s, body).map(drop), key(k), "{body}");
        }
        let penalty =
            parse_completion(br#"{"prompt":[1],"repetition_penalty":1.1}"#, 100).expect("parses");
        assert!(
            matches!(penalty, Completion::Unserved(_)),
            "a penalty other than 1 is the parse's refusal"
        );
        for body in [
            r#"{"prompt":[1],"logit_bias":{},"min_tokens":0,"guided_json":null,"typical_p":null}"#,
            r#"{"prompt":[1],"user":"u","metadata":{"k":"v"},"store":true,"service_tier":"auto","request_id":"r"}"#,
            r#"{"prompt":[1],"skip_special_tokens":true,"spaces_between_special_tokens":true}"#,
            r#"{"model":"m","prompt":[1],"repetition_penalty":1.0,"max_tokens":3,"logprobs":null,"stream":true,
                "stream_options":{"include_usage":true},"ignore_eos":true}"#,
        ] {
            assert!(admit(&s, body).is_ok(), "{body}");
        }
        let c = admit_chat(
            &served(true),
            r#"{"messages":[{"role":"user","content":"hello"}],"min_tokens":3}"#,
        );
        assert_eq!(c.map(drop), key("min_tokens"));
        let c = admit_chat(
            &served(true),
            r#"{"messages":[{"role":"user","content":"hello"}],"add_generation_prompt":true,"metadata":{}}"#,
        );
        assert!(c.is_ok());
    }

    /// **A text prompt is encoded with its special tokens; without a tokenizer it refuses.**
    #[test]
    fn a_text_prompt_needs_the_tokenizer() {
        let r = admit(&served(true), r#"{"prompt":"hello world"}"#).expect("admits");
        assert_eq!(prompt(&r), vec![0, 1]);
        assert_eq!(
            admit(&served(false), r#"{"prompt":"hello"}"#).map(drop),
            Err(RefusedRequest::NoTokenizer)
        );
    }

    /// **A chat is rendered by the template with a generation prompt, then encoded; the budget is
    /// the rest of the context when the chat names none.** Without a template or tokenizer it
    /// refuses; an image part refuses.
    #[test]
    fn a_chat_is_rendered_then_encoded() {
        let one = r#"{"messages":[{"role":"user","content":"hello world"}]}"#;
        let r = admit_chat(&served(true), one).expect("admits");
        // "user hello world assistant": `user` and `assistant` are not in the vocabulary (4,
        // `<unk>`).
        assert_eq!(
            (prompt(&r), r.max_new, r.stop.as_slice()),
            (vec![4, 0, 1, 4], 60, &[2, 7][..])
        );
        assert_eq!(
            admit_chat(&served(false), one).map(drop),
            Err(RefusedRequest::NoTokenizer)
        );
        let files = TextFiles {
            tokenizer: Some(TOKENIZER.as_bytes().to_vec()),
            tokenizer_config: Some(br#"{"eos_token":"<eos>"}"#.to_vec()),
            config: config(100, "{}"),
            ..TextFiles::default()
        };
        let no_template = ServedModel::load(&info(), &files, RULE).expect("loads");
        assert_eq!(
            admit_chat(&no_template, one).map(drop),
            Err(RefusedRequest::NoTemplate)
        );
        let image = r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}"#;
        assert_eq!(
            admit_chat(&served(true), image).map(drop),
            Err(RefusedRequest::Image)
        );
    }

    /// **What a request sets in the chat template reaches it, and a name that the template does not
    /// read is refused.** The templates here say `hello` when they think and `world` when not; the
    /// first also adds `hello` for the effort `low`. An effort turns thinking on (`none`: off)
    /// unless the request says otherwise, as in vLLM.
    #[test]
    fn the_templates_settings_reach_it_or_are_refused_by_name() {
        let with = |template: &str| {
            let files = TextFiles {
                tokenizer: Some(TOKENIZER.as_bytes().to_vec()),
                tokenizer_config: Some(br#"{"eos_token":"<eos>"}"#.to_vec()),
                chat_template: Some(template.to_owned()),
                config: config(100, "{}"),
                ..TextFiles::default()
            };
            ServedModel::load(&info(), &files, RULE).expect("loads")
        };
        let thinks = "{% if enable_thinking %}hello{% else %}world{% endif %}";
        let (both, one, neither) = (
            with(&format!(
                "{thinks}{{% if reasoning_effort == 'low' %}} hello{{% endif %}}"
            )),
            with(thinks),
            with("hello"),
        );
        let ask = |s: &ServedModel, extra: &str| {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#);
            admit_chat(s, &body).map(|r| prompt(&r))
        };
        for (extra, on_both, on_one) in [
            ("", vec![1], vec![1]),
            (r#","reasoning_effort":"low""#, vec![0, 0], vec![0]),
            (r#","reasoning_effort":"high""#, vec![0], vec![0]),
            (r#","reasoning_effort":"none""#, vec![1], vec![1]),
            (
                r#","chat_template_kwargs":{"enable_thinking":true}"#,
                vec![0],
                vec![0],
            ),
            (
                r#","reasoning_effort":"low","chat_template_kwargs":{"enable_thinking":false}"#,
                vec![1, 0],
                vec![1],
            ),
        ] {
            assert_eq!(
                (ask(&both, extra), ask(&one, extra)),
                (Ok(on_both), Ok(on_one)),
                "{extra}"
            );
        }
        let refused = |s: &ServedModel, extra: &str, key: &str| {
            assert_eq!(
                ask(s, extra),
                Err(RefusedRequest::Key(key.to_owned())),
                "{extra}"
            );
        };
        refused(&neither, r#","reasoning_effort":"low""#, "reasoning_effort");
        refused(
            &one,
            r#","chat_template_kwargs":{"enable_thinkin":true}"#,
            "chat_template_kwargs.enable_thinkin",
        );
        refused(
            &one,
            r#","chat_template_kwargs":{"enable_thinking":[true]}"#,
            "chat_template_kwargs.enable_thinking",
        );
        refused(
            &one,
            r#","chat_template_kwargs":{"messages":"x"}"#,
            "chat_template_kwargs.messages",
        );
        refused(
            &one,
            r#","chat_template_kwargs":{"enable_thinking":1e500}"#,
            "chat_template_kwargs.enable_thinking",
        );
        for effort in [r#""bogus""#, "42"] {
            let extra = format!(r#","chat_template_kwargs":{{"reasoning_effort":{effort}}}"#);
            refused(&both, &extra, "chat_template_kwargs.reasoning_effort");
        }
        let wish = r#""chat_template_kwargs":{"enable_thinking":true"#;
        refused(
            &both,
            &format!(r#","reasoning_effort":"none",{wish}}}"#),
            "reasoning_effort",
        );
        refused(
            &both,
            &format!(r#",{wish},"reasoning_effort":"none"}}"#),
            "reasoning_effort",
        );
        // A template that reads `thinking` too: an effort does not turn on what the request turned
        // off by that name.
        let other = with("{% if thinking or enable_thinking %}hello{% else %}world{% endif %}");
        let off = r#","reasoning_effort":"low","chat_template_kwargs":{"thinking":false}"#;
        assert_eq!(
            (
                ask(&other, off),
                ask(&other, r#","reasoning_effort":"low""#)
            ),
            (Ok(vec![1]), Ok(vec![0]))
        );
        assert_eq!(ask(&neither, r#","chat_template_kwargs":{}"#), Ok(vec![0]));
    }

    /// A form with 3 places for each picture, and at most 2 pictures in a request.
    pub(crate) const FORM: PictureForm = PictureForm {
        start: "<b>",
        place: "<p>",
        end: "<e>",
        padding: "\n\n",
        tokens_per_picture: 3,
        most: 2,
        size: PictureSize {
            rows: 896,
            columns: 896,
        },
        input: "picture",
    };

    /// The text files of a model that takes pictures as [`FORM`] says. `<b>`, `<p>` and `<e>` are
    /// its tokens 5, 6 and 7. The template reads a message as a list of parts and writes `<b>` for
    /// a picture.
    pub(crate) fn picture_files() -> TextFiles {
        let token = |id: u32, text: &str| {
            format!(
                r#"{{"id":{id},"content":"{text}","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},"#
            )
        };
        let tokens = [token(5, "<b>"), token(6, "<p>"), token(7, "<e>")].concat();
        let tokenizer = TOKENIZER.replacen(
            r#""added_tokens":["#,
            &format!(r#""added_tokens":[{tokens}"#),
            1,
        );
        let template = "{% for m in messages %}{% if m['content'] is string %}{{ m['content'] }}{% else %}{% for p in m['content'] %}\
                        {% if p['type'] == 'image' %}<b>{% else %}{{ p['text'] }}{% endif %}{% endfor %}{% endif %}{% endfor %}";
        TextFiles {
            tokenizer: Some(tokenizer.into_bytes()),
            tokenizer_config: Some(br#"{"eos_token":"<eos>"}"#.to_vec()),
            config: config(100, "{}"),
            chat_template: Some(template.into()),
            ..TextFiles::default()
        }
    }

    /// A chat of one message with these parts: a picture's URL, or a text.
    pub(crate) fn chat_of(parts: &[Result<&str, &str>]) -> String {
        let part = |p: &Result<&str, &str>| match p {
            Ok(url) => format!(r#"{{"type":"image_url","image_url":{{"url":"{url}"}}}}"#),
            Err(text) => format!(r#"{{"type":"text","text":"{text}"}}"#),
        };
        let parts = parts.iter().map(part).collect::<Vec<_>>().join(",");
        format!(r#"{{"messages":[{{"role":"user","content":[{parts}]}}],"max_tokens":4}}"#)
    }

    /// A red and a blue PNG of one pixel.
    pub(crate) const RED: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    const BLUE: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC";

    /// **Each picture of a chat becomes an input after the prompt, in the chat's order, and the
    /// prompt names a picture's row at each of its places.** The prompt that the reply keeps has
    /// the tokenizer's tokens. Controls: a model that takes no pictures refuses the same chat, and
    /// admits a chat without a picture just as one that takes them does.
    #[test]
    fn a_chats_pictures_reach_the_engine_in_order() {
        let load = || ServedModel::load(&info(), &picture_files(), RULE).expect("loads");
        let on = load()
            .with_pictures(Some(FORM))
            .expect("the words are tokens");
        let two = chat_of(&[Err("hello"), Ok(BLUE), Err("world"), Ok(RED)]);
        let r = admit_chat(&on, &two).expect("admits");
        assert_eq!(
            prompt(&r),
            vec![0, 5, 100, 101, 102, 7, 1, 5, 100, 101, 102, 7]
        );
        assert_eq!(r.prompt, vec![0, 5, 6, 6, 6, 7, 1, 5, 6, 6, 6, 7]);
        let names: Vec<&str> = r.request.inputs.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["prompt", "picture", "picture"]);
        for (input, colour) in r.request.inputs[1..]
            .iter()
            .zip([[0u8, 0, 255], [255, 0, 0]])
        {
            assert_eq!(
                (input.data.codec, &input.data.shape[..]),
                (TensorCodecWire::Int(IntKind::U8), &[3, 896, 896][..])
            );
            let planes: Vec<&[u8]> = input.data.bytes.chunks(896 * 896).collect();
            assert!(
                planes
                    .iter()
                    .zip(colour)
                    .all(|(p, c)| p.len() == 896 * 896 && p.iter().all(|v| *v == c)),
                "{colour:?}"
            );
        }
        assert_eq!(
            admit_chat(&load(), &two).map(drop),
            Err(RefusedRequest::Image)
        );
        let none = chat_of(&[Err("hello world")]);
        assert_eq!(
            admit_chat(&on, &none).map(|r| r.request.inputs),
            admit_chat(&load(), &none).map(|r| r.request.inputs)
        );
    }

    /// **The size and the name of a picture's input come from the form**: here another size, with
    /// different numbers of rows and columns, and another name.
    #[test]
    fn a_picture_is_as_large_as_the_form_says() {
        let form = PictureForm {
            size: PictureSize {
                rows: 2,
                columns: 5,
            },
            input: "another",
            ..FORM
        };
        let model = ServedModel::load(&info(), &picture_files(), RULE)
            .expect("loads")
            .with_pictures(Some(form));
        let r = admit_chat(&model.expect("the words are tokens"), &chat_of(&[Ok(RED)]))
            .expect("admits");
        let input = &r.request.inputs[1];
        assert_eq!(
            (input.name.as_str(), &input.data.shape[..]),
            ("another", &[3, 2, 5][..])
        );
        assert_eq!(input.data.bytes, [[255; 10], [0; 10], [0; 10]].concat());
    }

    /// **A template that reads a message as a string gets the picture's mark**, in front of the
    /// text.
    #[test]
    fn a_string_template_gets_the_mark() {
        let files = TextFiles {
            chat_template: Some("{% for m in messages %}{{ m['content'] }}{% endfor %}".into()),
            ..picture_files()
        };
        let model = ServedModel::load(&info(), &files, RULE)
            .expect("loads")
            .with_pictures(Some(FORM))
            .expect("the words are tokens");
        let r = admit_chat(&model, &chat_of(&[Err("hello"), Ok(RED)])).expect("admits");
        assert_eq!(prompt(&r), vec![5, 100, 101, 102, 7, 0]);
    }

    /// **A picture that is not served is refused by its index and reason.** Also refused: too many
    /// pictures, a picture's tokens in the client's text, and a prompt that is too long once it has
    /// its places, which is checked before any picture is looked at. A model whose tokenizer has no
    /// place token does not load.
    #[test]
    fn a_chats_pictures_are_refused_by_name() {
        let load = || ServedModel::load(&info(), &picture_files(), RULE).expect("loads");
        let on = load()
            .with_pictures(Some(FORM))
            .expect("the words are tokens");
        let refused = |parts: &[Result<&str, &str>]| {
            admit_chat(&on, &chat_of(parts))
                .map(drop)
                .expect_err("refused")
        };
        assert_eq!(
            refused(&[Ok(RED), Ok("http://a.b/c.png")]),
            RefusedRequest::Picture(1, PictureError::NotData)
        );
        assert_eq!(
            refused(&[Ok("data:image/webp;base64,UklGRgAA")]),
            RefusedRequest::Picture(0, PictureError::Form)
        );
        assert_eq!(
            refused(&[Ok(RED), Ok(RED), Ok(RED)]),
            RefusedRequest::Pictures { asked: 3, most: 2 }
        );
        for token in ["<b>", "<p>", "<e>"] {
            assert!(
                matches!(refused(&[Ok(RED), Err(token)]), RefusedRequest::Text(m) if m.contains(token)),
                "{token}"
            );
        }
        let long = "hello ".repeat(60);
        assert_eq!(
            refused(&[Ok("not read"), Err(&long)]),
            RefusedRequest::TooLarge {
                asked: 69,
                limit: 64
            }
        );
        let absent = PictureForm {
            place: "<absent>",
            ..FORM
        };
        assert!(matches!(
            load().with_pictures(Some(absent)),
            Err(TextLoadError::PictureToken("<absent>"))
        ));
    }

    /// **No token of a model that takes pictures has an id that names a picture's row**: a
    /// tokenizer of 8 tokens is refused for a model with a vocabulary of 7 and accepted for one of
    /// 8. A model that takes no pictures loads with it in both cases.
    #[test]
    fn a_token_never_names_a_pictures_row() {
        let load = |vocab: u32| {
            let files = TextFiles {
                config: config(vocab, "{}"),
                ..picture_files()
            };
            ServedModel::load(&super::served::tests::info_of(vocab, 64), &files, RULE)
                .expect("loads")
        };
        assert!(load(8).with_pictures(Some(FORM)).is_ok() && load(7).with_pictures(None).is_ok());
        let refused = load(7).with_pictures(Some(FORM)).map(drop);
        assert!(
            matches!(
                refused,
                Err(TextLoadError::TokenPastVocab {
                    tokens: 8,
                    vocab: 7
                })
            ),
            "{refused:?}"
        );
    }

    /// **A key the request leaves out takes the model's default; a key it sends wins.** With Llama
    /// 3.1's defaults (temperature 0.6, top_p 0.9): none sent gives both; `null` is left out; an
    /// explicit temperature 1 and top_p 1 win; temperature 0 is greedy, and so is a tiny one.
    /// Control: without a `generation_config.json`, vLLM's fixed defaults (1, 1).
    #[test]
    fn a_key_the_request_leaves_out_takes_the_models_default() {
        let files = TextFiles {
            config: config(100, r#"{"eos_token_id":2}"#),
            generation_config: Some(br#"{"temperature":0.6,"top_p":0.9}"#.to_vec()),
            ..TextFiles::default()
        };
        let s = ServedModel::load(&info(), &files, RULE).expect("loads");
        let bits = |body: &str| {
            let r = admit(&s, body).expect("admits");
            let w = words(&r, "sampling").expect("sampling");
            (w[0], w[2])
        };
        let (t06, p09, one) = (0.6_f32.to_bits(), 0.9_f32.to_bits(), 1.0_f32.to_bits());
        assert_eq!(bits(r#"{"prompt":[1]}"#), (t06, p09));
        assert_eq!(
            bits(r#"{"prompt":[1],"temperature":null,"top_p":null}"#),
            (t06, p09)
        );
        assert_eq!(
            bits(r#"{"prompt":[1],"temperature":1,"top_p":1}"#),
            (one, one)
        );
        assert_eq!(bits(r#"{"prompt":[1],"temperature":0}"#), (0, one));
        // Greedy, not refused, down to numbers far below the smallest that the token rule takes.
        for tiny in ["1e-6", "1e-39", "1e-45"] {
            let body = format!(r#"{{"prompt":[1],"temperature":{tiny}}}"#);
            assert_eq!(bits(&body), (0, one), "{tiny}");
        }
        let r = admit(&served(false), r#"{"prompt":[1]}"#).expect("admits");
        let w = words(&r, "sampling").expect("sampling");
        assert_eq!((w[0], w[2]), (one, one));
    }

    /// **The sampling keys reach the request's settings**: here a greedy temperature turns `top_k`
    /// off.
    #[test]
    fn the_sampling_keys_reach_the_settings() {
        let r = admit(
            &served(false),
            r#"{"prompt":[1],"temperature":0,"top_k":5,"seed":3}"#,
        )
        .expect("admits");
        let w = words(&r, "sampling").expect("sampling");
        assert_eq!((w[0], w[1], words(&r, "seed")), (0, 0, Some(vec![3, 0])));
        let r = admit(
            &served(false),
            r#"{"prompt":[1],"temperature":0.5,"top_k":5}"#,
        )
        .expect("admits");
        let w = words(&r, "sampling").expect("sampling");
        assert_eq!(
            (w[0], w[1], words(&r, "seed"), words(&r, "stop")),
            (0.5_f32.to_bits(), 5, None, Some(vec![2, 7]))
        );
        let big = admit(&served(false), r#"{"prompt":[1],"seed":4294967298}"#).expect("admits");
        assert_eq!(words(&big, "seed"), Some(vec![2, 1]));
    }
}
