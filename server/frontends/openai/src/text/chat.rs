//! **A model's chat template**: the Jinja program in `chat_template.jinja` or
//! `tokenizer_config.json`, rendered as transformers' `apply_chat_template(messages,
//! tokenize=False, add_generation_prompt=...)` renders it.
//!
//! transformers renders with Jinja2 in a sandbox, with `trim_blocks` and `lstrip_blocks` on, the
//! `loopcontrols` extension, a `raise_exception(message)` global and a `tojson` that writes as
//! Python does. The template's variables are the tokenizer's special tokens (`bos_token`,
//! `eos_token`, ...), `messages`, `tools`, `documents` and `add_generation_prompt`. minijinja is
//! set up the same way, with minijinja-contrib's Python methods (`str.startswith`, `str.split`,
//! `dict.get`, ...) that templates call.
//!
//! A message's content reaches the template as vLLM's chat endpoint hands it over
//! ([`ContentFormat`], detected from the template as vLLM detects it): the texts of its parts
//! joined with a newline, or the list of parts. An image part is `{"type": "image"}` in the list,
//! or, for a template that reads content as a string, the model's image placeholder in front of the
//! text (vLLM v0.34.0, `vllm/renderers/chat_utils/chat_message.py`).
use std::collections::{BTreeMap, BTreeSet};

use minijinja::syntax::SyntaxConfig;
use minijinja::{Environment, Error, ErrorKind, Value};
use serde_json::Value as Json;

use super::content_format::{detect, ContentFormat};
use super::python_json::tojson;
use super::TextError;

/// How a system text part begins whose first line vLLM strips (Claude Code's attribution header).
const BILLING_HEADER: &str = "x-anthropic-billing-header";

/// The name the one template is stored under.
const NAME: &str = "chat";

/// The special-token fields of `tokenizer_config.json` that transformers passes to a template by
/// name.
const SPECIAL_FIELDS: [&str; 7] = [
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
];

/// What this server fills in itself, beside the special tokens.
const FILLED: [&str; 5] = [
    "messages",
    "tools",
    "documents",
    "add_generation_prompt",
    "additional_special_tokens",
];

/// What a content part is: text, or an image (whose pixels the multimodal path carries; the
/// template sees only where it is).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentKind {
    /// A string content or a text part.
    Text,
    /// An image part; its segment's text is empty.
    Image,
}

/// One content part as the template is handed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part<'a> {
    Text(&'a str),
    Image,
}

/// **A conversation, flat**: each message's role, and the segments of all messages in order (one
/// per string content or content part), each with the index of its message, its kind and its text.
/// A message with no segment has empty content. Built only by [`ChatSegments::new`], which checks
/// the indices and kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChatSegments<'a> {
    role: &'a [&'a str],
    message: &'a [u32],
    kind: &'a [SegmentKind],
    text: &'a [&'a str],
}

impl<'a> ChatSegments<'a> {
    /// The conversation whose message `m` has role `role[m]` and whose segment `k` is of message
    /// `message[k]`, of kind `kind[k]` and text `text[k]`; `None` unless there is one index, kind
    /// and text per segment, the indices do not decrease and each names a message, and every image
    /// segment's text is empty.
    pub fn new(
        role: &'a [&'a str],
        message: &'a [u32],
        kind: &'a [SegmentKind],
        text: &'a [&'a str],
    ) -> Option<Self> {
        let in_range = message
            .iter()
            .all(|&m| usize::try_from(m).is_ok_and(|m| m < role.len()));
        let ordered = message.windows(2).all(|w| w[0] <= w[1]);
        let lengths = message.len() == text.len() && kind.len() == text.len();
        let images_empty = kind
            .iter()
            .zip(text)
            .all(|(&k, t)| k == SegmentKind::Text || t.is_empty());
        (lengths && in_range && ordered && images_empty).then_some(ChatSegments {
            role,
            message,
            kind,
            text,
        })
    }

    /// Message `m`'s parts, as vLLM hands them on: in a system message, a text part that starts
    /// with Claude Code's billing header loses that first line (vLLM's
    /// `_strip_claude_code_billing_header`; the header's value changes per request), and is dropped
    /// if nothing follows it. Image parts pass unchanged.
    fn parts(&self, m: usize) -> impl Iterator<Item = Part<'a>> + '_ {
        let system = self.role.get(m) == Some(&"system");
        let segments = self.message.iter().zip(self.kind).zip(self.text);
        segments
            .filter(move |((&k, _), _)| k as usize == m)
            .filter_map(move |((_, &kind), &t)| match kind {
                SegmentKind::Image => Some(Part::Image),
                SegmentKind::Text => match t.strip_prefix(BILLING_HEADER) {
                    Some(_) if system => t
                        .split_once('\n')
                        .map(|(_, rest)| Part::Text(rest))
                        .filter(|p| p != &Part::Text("")),
                    _ => Some(Part::Text(t)),
                },
            })
    }
}

/// Message content for a template that reads it as a string (vLLM v0.34.0,
/// `parse_chat_message_content_parts` with `wrap_dicts=False` and `interleave_strings=False`, then
/// `get_full_multimodal_text_prompt`): the text parts joined with a newline; with images, the
/// placeholders the text does not already hold go in front, each followed by a newline (or only
/// joined by newlines when there is no text). More placeholders in the text than images is refused.
fn string_content<'p>(
    parts: impl Iterator<Item = Part<'p>>,
    placeholder: Option<&str>,
) -> Result<String, TextError> {
    let (mut texts, mut images) = (Vec::new(), 0usize);
    for p in parts {
        match p {
            Part::Text(t) => texts.push(t),
            Part::Image => images += 1,
        }
    }
    let text = texts.join("\n");
    if images == 0 {
        return Ok(text);
    }
    let ph = placeholder
        .ok_or_else(|| TextError("an image part, but the model has no image placeholder".into()))?;
    let missing = images
        .checked_sub(text.matches(ph).count())
        .ok_or_else(|| TextError(format!("more '{ph}' placeholders in the text than images")))?;
    let mut out: Vec<&str> = vec![ph; missing];
    if !text.is_empty() {
        out.push(&text);
    }
    Ok(out.join("\n"))
}

/// **A compiled chat template**, the special tokens it may name, and how it reads a message's
/// content.
pub struct ChatTemplate {
    env: Environment<'static>,
    vars: BTreeMap<String, Value>,
    /// The names that the template reads and that neither the template nor this server sets: a
    /// request may set them.
    open: BTreeSet<String>,
    format: ContentFormat,
    image_placeholder: Option<String>,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate")
            .field("vars", &self.vars.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

/// A special token's text in `tokenizer_config.json`: a string, or an `AddedToken` object's
/// `content`.
fn token_text(v: &Json) -> Option<String> {
    match v {
        Json::String(s) => Some(s.clone()),
        Json::Object(o) => o.get("content").and_then(Json::as_str).map(str::to_owned),
        _ => None,
    }
}

/// `source` with transformers' `{% generation %}` and `{% endgeneration %}` tags (its
/// AssistantTracker extension, which renders the body unchanged and only records where the
/// assistant's text is) written as `{% if true %}` and `{% endif %}`, keeping each tag's
/// whitespace-control marks, so the rendered text is the same. minijinja has no custom tags.
fn without_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(at) = rest.find("{%") {
        out.push_str(&rest[..at]);
        let tag = &rest[at..];
        let Some(close) = tag.find("%}") else {
            out.push_str(tag);
            return out;
        };
        let inner = &tag[2..close];
        let open_mark = inner.strip_prefix(['-', '+']).map_or("", |_| &inner[..1]);
        let body = inner[open_mark.len()..].trim_end_matches(['-', '+']);
        let close_mark = &inner[open_mark.len() + body.len()..];
        let word = match body.trim() {
            "generation" => Some("if true"),
            "endgeneration" => Some("endif"),
            _ => None,
        };
        match word {
            Some(w) => out.push_str(&format!("{{%{open_mark} {w} {close_mark}%}}")),
            None => out.push_str(&tag[..close + 2]),
        }
        rest = &tag[close + 2..];
    }
    out.push_str(rest);
    out
}

impl ChatTemplate {
    /// Compiles template `source`; `specials` are the variables it may name
    /// (`("bos_token", "<bos>")`), and `additional` is `additional_special_tokens`.
    pub fn new(
        source: &str,
        specials: &[(&str, &str)],
        additional: &[String],
    ) -> Result<Self, TextError> {
        let mut env = Environment::new();
        let syntax = SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .map_err(|e| TextError(format!("chat template syntax: {e}")))?;
        env.set_syntax(syntax);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_function(
            "raise_exception",
            |message: String| -> Result<Value, Error> {
                Err(Error::new(ErrorKind::InvalidOperation, message))
            },
        );
        let source = without_generation_tags(source);
        let format =
            detect(&source).ok_or_else(|| TextError("chat template does not parse".into()))?;
        env.add_template_owned(NAME, source)
            .map_err(|e| TextError(format!("chat template does not compile: {e}")))?;
        let read = env
            .get_template(NAME)
            .map_err(|e| TextError(format!("chat template: {e}")))?
            .undeclared_variables(false);
        let given: BTreeSet<&str> = env
            .globals()
            .map(|(name, _)| name)
            .chain(FILLED)
            .chain(SPECIAL_FIELDS)
            .chain(specials.iter().map(|s| s.0))
            .collect();
        let open = read
            .into_iter()
            .filter(|name| !given.contains(name.as_str()))
            .collect();
        let mut vars: BTreeMap<String, Value> = specials
            .iter()
            .map(|&(k, v)| (k.to_owned(), Value::from(v)))
            .collect();
        if !additional.is_empty() {
            vars.insert(
                "additional_special_tokens".to_owned(),
                Value::from(additional.to_vec()),
            );
        }
        Ok(ChatTemplate {
            env,
            vars,
            open,
            format,
            image_placeholder: None,
        })
    }

    /// The template of a Hugging Face model, as transformers picks it: `chat_template.jinja` when
    /// the repository has one, else `tokenizer_config.json`'s `chat_template` (a string, or a list
    /// of named templates whose `default` is used). The special tokens come from
    /// `tokenizer_config.json`; one that is `null` is not passed, so the template sees it undefined
    /// (it renders as nothing), as in transformers. `None` when the model has no template (no
    /// `chat_template.jinja`, and `chat_template` absent or `null`, as in a base model): its chat
    /// requests are refused and its text prompts served, as vLLM does. Any other `chat_template`
    /// value that names no template (a list without `default`, a number) fails.
    pub fn from_hf(
        tokenizer_config: &[u8],
        chat_template_jinja: Option<&str>,
    ) -> Result<Option<Self>, TextError> {
        let cfg: Json = serde_json::from_slice(tokenizer_config)
            .map_err(|e| TextError(format!("tokenizer_config.json: {e}")))?;
        let source = match chat_template_jinja {
            Some(s) => s.to_owned(),
            None => match cfg.get("chat_template") {
                Some(Json::String(s)) => s.clone(),
                Some(Json::Array(named)) => named
                    .iter()
                    .find(|t| t.get("name").and_then(Json::as_str) == Some("default"))
                    .and_then(|t| t.get("template").and_then(Json::as_str))
                    .map(str::to_owned)
                    .ok_or_else(|| {
                        TextError(
                            "tokenizer_config.json: no chat template named \"default\"".into(),
                        )
                    })?,
                None | Some(Json::Null) => return Ok(None),
                Some(_) => {
                    return Err(TextError(
                        "tokenizer_config.json: chat_template is not a template".into(),
                    ))
                }
            },
        };
        let named: Vec<(&str, String)> = SPECIAL_FIELDS
            .iter()
            .filter_map(|&k| cfg.get(k).and_then(token_text).map(|t| (k, t)))
            .collect();
        let specials: Vec<(&str, &str)> = named.iter().map(|(k, t)| (*k, t.as_str())).collect();
        let additional: Vec<String> = cfg
            .get("additional_special_tokens")
            .and_then(Json::as_array)
            .map(|a| a.iter().filter_map(token_text).collect())
            .unwrap_or_default();
        ChatTemplate::new(&source, &specials, &additional).map(Some)
    }

    /// This template with the model's image placeholder (Gemma 3's `<start_of_image>`), which a
    /// template that reads content as a string sees for each image part.
    pub fn with_image_placeholder(mut self, placeholder: &str) -> Self {
        self.image_placeholder = Some(placeholder.to_owned());
        self
    }

    /// Whether a request may set `name`: the template reads it, and neither sets it itself nor gets
    /// it from this server.
    pub fn reads(&self, name: &str) -> bool {
        self.open.contains(name)
    }

    /// How this template reads a message's content.
    pub fn content_format(&self) -> ContentFormat {
        self.format
    }

    /// **The prompt text of `chat`.** With `add_generation_prompt`, the text ends with the opening
    /// of the assistant's turn. Fails when the template raises (Gemma refuses roles that do not
    /// alternate) or errs, and, for a template that reads content as a string, on an image part
    /// without the model's image placeholder.
    pub fn render(
        &self,
        chat: &ChatSegments<'_>,
        add_generation_prompt: bool,
    ) -> Result<String, TextError> {
        self.render_with(chat, add_generation_prompt, Vec::new())
    }

    /// [`ChatTemplate::render`] with the names that a request sets ([`ChatTemplate::reads`]).
    pub(crate) fn render_with(
        &self,
        chat: &ChatSegments<'_>,
        add_generation_prompt: bool,
        mut settings: Vec<(String, Value)>,
    ) -> Result<String, TextError> {
        let mut messages = Vec::with_capacity(chat.role.len());
        for (m, role) in chat.role.iter().enumerate() {
            let content = match self.format {
                ContentFormat::String => Value::from(string_content(
                    chat.parts(m),
                    self.image_placeholder.as_deref(),
                )?),
                // vLLM's `parse_chat_message_content_part` with `wrap_dicts=True`: every part in
                // order, an image as `{"type": "image"}`.
                ContentFormat::OpenAi => Value::from(
                    chat.parts(m)
                        .map(|p| match p {
                            Part::Text(t) => Value::from(BTreeMap::from([
                                ("type", Value::from("text")),
                                ("text", Value::from(t)),
                            ])),
                            Part::Image => {
                                Value::from(BTreeMap::from([("type", Value::from("image"))]))
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
            };
            messages.push(Value::from(BTreeMap::from([
                ("role", Value::from(*role)),
                ("content", content),
            ])));
        }
        settings.push(("tools".to_owned(), Value::from(())));
        self.fill(Value::from(messages), add_generation_prompt, settings)
    }

    /// The template's text for `messages`, passed on unchanged, with `settings` as further
    /// variables.
    pub(super) fn fill(
        &self,
        messages: Value,
        add_generation_prompt: bool,
        settings: Vec<(String, Value)>,
    ) -> Result<String, TextError> {
        let mut ctx = self.vars.clone();
        ctx.insert("messages".to_owned(), messages);
        ctx.insert(
            "add_generation_prompt".to_owned(),
            Value::from(add_generation_prompt),
        );
        ctx.insert("documents".to_owned(), Value::from(()));
        ctx.extend(settings);
        let template = self
            .env
            .get_template(NAME)
            .map_err(|e| TextError(format!("chat template: {e}")))?;
        template
            .render(ctx)
            .map_err(|e| TextError(format!("chat template: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Renders one message `content` of role `role` with template `t`.
    fn one(t: &ChatTemplate, role: &str, content: &str, gen: bool) -> Result<String, TextError> {
        let (r, m, x) = ([role], [0u32], [content]);
        t.render(
            &ChatSegments::new(&r, &m, &[SegmentKind::Text], &x).unwrap(),
            gen,
        )
    }

    fn empty() -> ChatSegments<'static> {
        ChatSegments::new(&[], &[], &[], &[]).unwrap()
    }

    /// The content format decides how a message's parts reach the template: joined with a newline
    /// for a template that reads content as a string, the list of parts for one that loops over it.
    /// A message without parts has empty content.
    #[test]
    fn parts_reach_the_template_in_its_content_format() {
        let (roles, msg, text) = (["user", "assistant"], [0u32, 0], ["a", "b"]);
        let chat = ChatSegments::new(&roles, &msg, &[SegmentKind::Text; 2], &text).unwrap();
        let string = ChatTemplate::new(
            "{% for m in messages %}[{{ m.content }}]{% endfor %}",
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(string.content_format(), ContentFormat::String);
        assert_eq!(string.render(&chat, false).unwrap(), "[a\nb][]");
        let parts =
            "{% for m in messages %}[{% for p in m.content %}{{ p.type }}:{{ p.text }};{% endfor %}]{% endfor %}";
        let parts = ChatTemplate::new(parts, &[], &[]).unwrap();
        assert_eq!(parts.content_format(), ContentFormat::OpenAi);
        assert_eq!(parts.render(&chat, false).unwrap(), "[text:a;text:b;][]");
    }

    /// A system part that starts with Claude Code's billing header loses that line, or the whole
    /// part when nothing follows it, as vLLM strips it; a user part keeps it.
    #[test]
    fn system_parts_lose_the_billing_header_line() {
        let t = ChatTemplate::new(
            "{% for m in messages %}[{{ m.content }}]{% endfor %}",
            &[],
            &[],
        )
        .unwrap();
        let (roles, msg) = (["system", "user"], [0u32, 0, 1]);
        let text = [
            "x-anthropic-billing-header: cch=1;\nrules",
            "x-anthropic-billing-header: cch=2;",
            "x-anthropic-billing-header: u",
        ];
        let chat = ChatSegments::new(&roles, &msg, &[SegmentKind::Text; 3], &text).unwrap();
        assert_eq!(
            t.render(&chat, false).unwrap(),
            "[rules][x-anthropic-billing-header: u]"
        );
    }

    /// Negative controls: segment indices or kinds that do not match the texts, indices that
    /// decrease or name no message, and an image segment with text are refused.
    #[test]
    fn malformed_segments_are_refused() {
        let roles = ["user", "assistant"];
        let two = [SegmentKind::Text; 2];
        assert!(ChatSegments::new(&roles, &[0, 1], &two, &["a"]).is_none());
        assert!(ChatSegments::new(&roles, &[0, 1], &[SegmentKind::Text], &["a", "b"]).is_none());
        assert!(ChatSegments::new(&roles, &[1, 0], &two, &["a", "b"]).is_none());
        assert!(ChatSegments::new(&roles, &[0, 2], &two, &["a", "b"]).is_none());
        assert!(ChatSegments::new(
            &roles,
            &[0, 1],
            &[SegmentKind::Text, SegmentKind::Image],
            &["a", "b"]
        )
        .is_none());
        assert!(ChatSegments::new(
            &roles,
            &[0, 1],
            &[SegmentKind::Text, SegmentKind::Image],
            &["a", ""]
        )
        .is_some());
        assert!(ChatSegments::new(&roles, &[0, 1], &two, &["a", "b"]).is_some());
    }

    /// A template that loops over content sees an image part as `{"type": "image"}` in its place
    /// among the text parts (vLLM v0.34.0 `parse_chat_message_content_part`, `wrap_dicts=True`); no
    /// placeholder is needed.
    #[test]
    fn openai_format_sees_image_parts_in_place() {
        let t = "{% for m in messages %}[{% for p in m.content %}{{ p.type }}{% if p.text %}:{{ p.text }}{% endif %};{% endfor %}]{% endfor %}";
        let t = ChatTemplate::new(t, &[], &[]).unwrap();
        assert_eq!(t.content_format(), ContentFormat::OpenAi);
        let kinds = [
            SegmentKind::Text,
            SegmentKind::Image,
            SegmentKind::Text,
            SegmentKind::Image,
        ];
        let chat = ChatSegments::new(
            &["user", "user"],
            &[0, 0, 0, 1],
            &kinds,
            &["a", "", "b", ""],
        )
        .unwrap();
        assert_eq!(
            t.render(&chat, false).unwrap(),
            "[text:a;image;text:b;][image;]"
        );
    }

    /// A template that reads content as a string sees the model's placeholder for each image in
    /// front of the joined text, separated by newlines (vLLM v0.34.0
    /// `get_full_multimodal_text_prompt`, `interleave_strings=False`); a placeholder the user typed
    /// counts toward the images, and an image-only message is the placeholders alone.
    #[test]
    fn string_format_puts_image_placeholders_in_front() {
        let t = ChatTemplate::new(
            "{% for m in messages %}[{{ m.content }}]{% endfor %}",
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(t.content_format(), ContentFormat::String);
        let t = t.with_image_placeholder("<img>");
        let kinds = [
            SegmentKind::Text,
            SegmentKind::Image,
            SegmentKind::Text,
            SegmentKind::Image,
            SegmentKind::Image,
        ];
        let chat = ChatSegments::new(
            &["user", "user"],
            &[0, 0, 0, 0, 1],
            &kinds,
            &["a", "", "b", "", ""],
        )
        .unwrap();
        assert_eq!(
            t.render(&chat, false).unwrap(),
            "[<img>\n<img>\na\nb][<img>]"
        );
        let kinds = [SegmentKind::Text, SegmentKind::Image, SegmentKind::Image];
        let typed =
            ChatSegments::new(&["user"], &[0, 0, 0], &kinds, &["see <img> here", "", ""]).unwrap();
        assert_eq!(t.render(&typed, false).unwrap(), "[<img>\nsee <img> here]");
    }

    /// Negative controls: a string-format template refuses an image part when the model has no
    /// placeholder (never a silent drop), and more typed placeholders than images; the
    /// billing-header strip leaves image parts alone.
    #[test]
    fn string_format_refuses_what_it_cannot_place() {
        let t = ChatTemplate::new(
            "{% for m in messages %}[{{ m.content }}]{% endfor %}",
            &[],
            &[],
        )
        .unwrap();
        let chat = ChatSegments::new(
            &["user"],
            &[0, 0],
            &[SegmentKind::Text, SegmentKind::Image],
            &["a", ""],
        )
        .unwrap();
        assert!(t
            .render(&chat, false)
            .unwrap_err()
            .0
            .contains("no image placeholder"));
        let t = t.with_image_placeholder("<img>");
        let over = ChatSegments::new(
            &["user"],
            &[0, 0],
            &[SegmentKind::Text, SegmentKind::Image],
            &["<img><img>", ""],
        )
        .unwrap();
        assert!(t
            .render(&over, false)
            .unwrap_err()
            .0
            .contains("more '<img>' placeholders"));
        let kinds = [SegmentKind::Text, SegmentKind::Image];
        let sys = ChatSegments::new(
            &["system"],
            &[0, 0],
            &kinds,
            &["x-anthropic-billing-header: c;", ""],
        )
        .unwrap();
        assert_eq!(t.render(&sys, false).unwrap(), "[<img>]");
    }

    /// A request may set a name that the template reads, but not one that the template sets itself,
    /// a function, or one that the server fills in.
    #[test]
    fn open_names_are_those_the_template_reads() {
        let t = "{% set own = 1 %}{% if enable_thinking %}{{ own }}{{ range(2) }}{{ bos_token }}{% endif %}{{ messages }}{{ tools }}";
        let t = ChatTemplate::new(t, &[], &[]).unwrap();
        assert!(t.reads("enable_thinking"));
        for name in [
            "own",
            "range",
            "raise_exception",
            "bos_token",
            "messages",
            "tools",
            "enable_thinkin",
        ] {
            assert!(!t.reads(name), "{name}");
        }
    }

    #[test]
    fn trims_blocks_and_names_specials() {
        let t = ChatTemplate::new(
            "{{ bos_token }}\n{% for m in messages %}\n  [{{ m.role }}] {{ m.content }}\n{% endfor %}\n{% if add_generation_prompt %}>{% endif %}",
            &[("bos_token", "<s>")],
            &[],
        )
        .unwrap();
        // Jinja2 gives the same: lstrip_blocks strips only before a block tag, so the text line
        // keeps its indent.
        assert_eq!(one(&t, "user", "hi", true).unwrap(), "<s>\n  [user] hi\n>");
    }

    #[test]
    fn generation_tags_render_their_body() {
        let src = "a\n{%- generation %}\n  b{{ 1 }}\n{%- endgeneration +%}\nc{% if x %}{% endif %}";
        assert_eq!(
            without_generation_tags(src),
            "a\n{%- if true %}\n  b{{ 1 }}\n{%- endif +%}\nc{% if x %}{% endif %}"
        );
        assert_eq!(without_generation_tags("{{ '{%' }}"), "{{ '{%' }}");
    }

    #[test]
    fn raise_exception_fails_the_render() {
        let t = ChatTemplate::new("{{ raise_exception('no system') }}", &[], &[]).unwrap();
        assert!(one(&t, "system", "x", false)
            .unwrap_err()
            .0
            .contains("no system"));
    }

    #[test]
    fn python_string_methods() {
        let t = ChatTemplate::new("{{ messages[0].content.split('|')[-1].strip() }}", &[], &[])
            .unwrap();
        assert_eq!(one(&t, "user", "a| b ", false).unwrap(), "b");
    }

    #[test]
    fn named_templates_and_added_token_objects() {
        let cfg = br#"{"chat_template": [{"name": "tool_use", "template": "T"}, {"name": "default", "template": "{{ bos_token }}D"}],
                      "bos_token": {"__type": "AddedToken", "content": "<B>"}, "eos_token": null}"#;
        assert_eq!(
            ChatTemplate::from_hf(cfg, None)
                .unwrap()
                .unwrap()
                .render(&empty(), false)
                .unwrap(),
            "<B>D"
        );
        let jinja = ChatTemplate::from_hf(cfg, Some("J{{ eos_token }}"))
            .unwrap()
            .unwrap();
        assert_eq!(jinja.render(&empty(), false).unwrap(), "J");
    }

    #[test]
    fn a_model_without_a_template_has_none_and_a_bad_template_value_fails() {
        // A base model (Llama 3.1 8B): no `chat_template` key, or `null`, and no
        // `chat_template.jinja`.
        assert!(ChatTemplate::from_hf(br#"{"bos_token": "<s>"}"#, None)
            .unwrap()
            .is_none());
        assert!(ChatTemplate::from_hf(br#"{"chat_template": null}"#, None)
            .unwrap()
            .is_none());
        // `chat_template.jinja` wins over an absent key.
        assert!(ChatTemplate::from_hf(br#"{}"#, Some("J"))
            .unwrap()
            .is_some());
        // Fail closed: a list with no `default`, a value that is no template, a template that does
        // not compile.
        let no_default = br#"{"chat_template": [{"name": "tool_use", "template": "T"}]}"#;
        assert!(ChatTemplate::from_hf(no_default, None).is_err());
        assert!(ChatTemplate::from_hf(br#"{"chat_template": 3}"#, None).is_err());
        assert!(ChatTemplate::from_hf(br#"{"chat_template": "{% if %}"}"#, None).is_err());
    }
}
