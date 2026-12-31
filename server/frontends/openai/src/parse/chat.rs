//! **The chat completions request body** (`POST /v1/chat/completions`, the OpenAI chat API in the
//! subset vLLM's clients send): one JSON object. Its own keys, each at most once:
//! - `"messages"`: a non-empty array of message objects, required. A message has `"role"`
//!   (`"system"`, `"developer"`, `"user"`, `"assistant"` or `"tool"`, each kept as its own role for
//!   the chat template) and `"content"`, both required: a string, or an array of parts (possibly
//!   empty). A part is `{"type":"text","text":<string>}` or
//!   `{"type":"image_url","image_url":{"url":<string>,"detail":<"auto", "low" or "high">}}`
//!   (`detail` is optional and may be `null`), with no other key. A message's `tool_calls` and
//!   `tool_call_id` refuse, since tools are not served, unless they ask for nothing (`null`, `[]`).
//!   Its other keys (`name`, ...) are skipped, as vLLM ignores them, but their values must be well
//!   formed.
//! - `"model"`: a string; `"max_tokens"` or `"max_completion_tokens"` (the current OpenAI SDK's
//!   name for it; when both are given it wins, as in vLLM): an integer below 2^32, and the one that
//!   is used must not be 0; `"temperature"`: a non-negative decimal; `"stream"`: `true` or `false`;
//!   `"seed"`: an integer below 2^64; `"stop_token_ids"` and `"stop"`: as in the completions body;
//!   `"include_stop_str_in_output"`: `true` or `false`; `"return_token_ids"`: `true` or `false`
//!   (default `false`), whether the reply carries the prompt's and each token's ids; `"logprobs"`:
//!   `true` or `false`, `"top_logprobs"`: an integer (only `false` and 0 are served).
//! - `"tools"`, `"tool_choice"` and `"response_format"`: not served, so refused when they ask for
//!   something. `tools` asks for nothing as `null` or `[]`, `tool_choice` as `null`, `"none"` or
//!   `"auto"`, and `response_format` as `null` or exactly `{"type":"text"}`.
//! - `"reasoning_effort"`: one of [`EFFORTS`]; `"chat_template_kwargs"`: an object, what the client
//!   sets in the model's chat template by name. Admission hands both to the template, and refuses a
//!   name that the template does not read.
//! - The generation keys completions share ([`crate::parse::gen`]).
//!
//! `null` is vLLM's `None` (the key's default) for every key but `messages`, which vLLM requires,
//! and `include_stop_str_in_output` and `ignore_eos`, which it types plain `bool`. Any other key is
//! ignored and recorded, as in the completions body. A repeated key or trailing bytes refuse
//! (`ChatErr::Body`). An unknown part type refuses with `ChatErr::PartType` as soon as its part is
//! read, an unknown role with `ChatErr::Role` once its message is. The result is flat: one segment
//! per string content or part, in order, each with its message's role and index, its kind (text or
//! image) and its bytes (the text, or the image URL). The pictures are checked and read at
//! admission ([`crate::picture`]).

use crate::byte_strings::ByteStrings;

use crate::parse::gen::{
    decimal_value, stop_strings, token_ids, u32_value, u64_value, Gen, Unserved, MAX_STOP_TOKEN_IDS,
};
use crate::parse::json::{nullable, Decimal, Ignored, KeysRead, Malformed, Reader};
use crate::parse::stop::StopStrings;

/// **Why a chat body was refused** (each a 400).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChatErr {
    /// Not the accepted grammar: malformed JSON, a missing or repeated key, or a value out of
    /// range.
    Body,
    /// A message role other than `system`, `developer`, `user`, `assistant` and `tool`.
    Role,
    /// A content part type other than `text` and `image_url`.
    PartType,
    /// An image's `detail` other than `auto`, `low` and `high`.
    Detail,
    /// Tool calling (`tools`, a `tool_choice` that forces a tool, a message's `tool_calls` or
    /// `tool_call_id`): not served by this server.
    Tools,
    /// A `response_format` other than text (JSON output): not served by this server.
    ResponseFormat,
    /// A `reasoning_effort` that is none of [`EFFORTS`].
    Effort,
    /// A value of a key this server does not serve other than the key's default.
    Unserved(Unserved),
}

impl From<Malformed> for ChatErr {
    fn from(_: Malformed) -> Self {
        ChatErr::Body
    }
}

/// **A message's role**, one per role name of the OpenAI chat API. The chat template gets each by
/// its own name (`developer` is not read as `system`), and the template, not the frontend, decides
/// which roles the model serves and how each renders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatRole {
    /// `system`.
    System,
    /// `developer`.
    Developer,
    /// `user`.
    User,
    /// `assistant`.
    Assistant,
    /// `tool`: a tool's result.
    Tool,
}

impl ChatRole {
    /// The role's name, as the request wrote it and a chat template reads it.
    pub fn name(self) -> &'static str {
        match self {
            ChatRole::System => "system",
            ChatRole::Developer => "developer",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
            ChatRole::Tool => "tool",
        }
    }

    /// The role a role name names.
    fn of(name: &[u8]) -> Option<ChatRole> {
        const ALL: [ChatRole; 5] = [
            ChatRole::System,
            ChatRole::Developer,
            ChatRole::User,
            ChatRole::Assistant,
            ChatRole::Tool,
        ];
        ALL.into_iter().find(|r| r.name().as_bytes() == name)
    }
}

pub use crate::text::SegmentKind;

/// **A chat's segments, flat**: one per string content or content part, in order.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Segs {
    /// Each segment's message's role.
    pub roles: Vec<ChatRole>,
    /// Each segment's message index in `messages` (two messages of one role are told apart from one
    /// message's two parts by it).
    pub msgs: Vec<u32>,
    /// Each segment's kind.
    pub kinds: Vec<SegmentKind>,
    /// Each segment's bytes: the text, or the image URL.
    pub bytes: ByteStrings,
    /// Each message's role, by message index (a message whose content has no part has one too).
    pub msg_roles: Vec<ChatRole>,
}

impl Segs {
    /// The image URLs, in segment order.
    pub fn image_urls(&self) -> impl Iterator<Item = &[u8]> + '_ {
        self.kinds
            .iter()
            .zip(self.bytes.iter())
            .filter(|(k, _)| **k == SegmentKind::Image)
            .map(|(_, url)| url)
    }
}

/// The values that `reasoning_effort` may have (vLLM v0.34.0's `ReasoningEffort`).
pub const EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// **What a client gives a name of the chat template.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TemplateValue {
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// A number, as it was written.
    Number(Vec<u8>),
    /// A string.
    Text(Vec<u8>),
    /// An array or an object. Admission refuses it by its name.
    Nested,
}

/// One name of the chat template, and what the client gives it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplateArg {
    /// The name.
    pub name: Vec<u8>,
    /// What it is given.
    pub value: TemplateValue,
}

/// Reads the object `chat_template_kwargs`. A repeated name refuses.
fn settings(r: &mut Reader<'_>) -> Result<Vec<TemplateArg>, Malformed> {
    let mut out: Vec<TemplateArg> = Vec::new();
    r.object(|r, name| {
        let value = match r.peek() {
            Some(b'n') if r.null() => TemplateValue::Null,
            Some(b't' | b'f') => TemplateValue::Bool(r.bool()?),
            Some(b'"') => TemplateValue::Text(r.string()?),
            Some(b'[' | b'{') => {
                r.skip()?;
                TemplateValue::Nested
            }
            _ => TemplateValue::Number(r.number()?.to_vec()),
        };
        if out.iter().any(|a| a.name == name) {
            return Err(Malformed);
        }
        out.push(TemplateArg { name, value });
        Ok(())
    })?;
    Ok(out)
}

/// **A parsed chat request.**
#[derive(Debug, PartialEq, Eq)]
pub struct Chat {
    /// The segments, in order.
    pub segs: Segs,
    /// `"model"`.
    pub model: Option<Vec<u8>>,
    /// `"max_completion_tokens"`, else `"max_tokens"`; `None` when neither is given (or `null`).
    pub max_tokens: Option<u32>,
    /// `"temperature"`.
    pub temperature: Option<Decimal>,
    /// `"stream"`.
    pub stream: bool,
    /// `"seed"`.
    pub seed: Option<u64>,
    /// `"stop_token_ids"` (empty when absent).
    pub stop_token_ids: Vec<u32>,
    /// `"include_stop_str_in_output"` (`false` when absent).
    pub include_stop_str: bool,
    /// `"return_token_ids"` (`false` when absent).
    pub return_token_ids: bool,
    /// `"stop"` (empty when absent).
    pub stop: StopStrings,
    /// `"top_p"`.
    pub top_p: Option<Decimal>,
    /// `"top_k"` (`0`: off).
    pub top_k: Option<u32>,
    /// `"min_p"`.
    pub min_p: Option<Decimal>,
    /// `"ignore_eos"`.
    pub ignore_eos: bool,
    /// `"draft_tokens_from"` is `"own"` ([`Gen::own_text`]).
    pub own_text: bool,
    /// `"stream_options"`'s `include_usage`: a streamed reply ends with a usage chunk.
    pub include_usage: bool,
    /// `"reasoning_effort"`, one of [`EFFORTS`].
    pub effort: Option<Vec<u8>>,
    /// `"chat_template_kwargs"` (empty when absent), each name once.
    pub settings: Vec<TemplateArg>,
    /// The keys that the parse does not know, in order: each name, and what its value is. Admission
    /// refuses one that could change the reply ([`crate::admit`]).
    pub ignored: Ignored,
}

/// One content part's keys as read.
#[derive(Default)]
struct Part {
    ty: Option<Vec<u8>>,
    text: Option<Vec<u8>>,
    url: Option<Vec<u8>>,
}

/// `{"url": <string>}`, with an optional `"detail"`: `auto`, `low` or `high` (OpenAI's three), or
/// `null`. The detail is checked and dropped: a picture is read at one size, whatever its detail,
/// as vLLM reads it.
fn image_url(r: &mut Reader<'_>) -> Result<Vec<u8>, ChatErr> {
    let mut url = None;
    let mut seen = KeysRead::default();
    r.object(|r, key| {
        match key.as_slice() {
            b"url" => {
                seen.first("url")?;
                url = Some(r.string()?);
            }
            b"detail" => {
                seen.first("detail")?;
                if nullable(r, Reader::string)?
                    .is_some_and(|d| !matches!(d.as_slice(), b"auto" | b"low" | b"high"))
                {
                    return Err(ChatErr::Detail);
                }
            }
            _ => return Err(ChatErr::Body),
        }
        Ok(())
    })?;
    url.ok_or(ChatErr::Body)
}

/// **One content part**: its kind and bytes. A repeated or unknown key refuses (`Body`); then an
/// unknown type (`PartType`); then a type without exactly its own value (`Body`).
fn part(r: &mut Reader<'_>) -> Result<(SegmentKind, Vec<u8>), ChatErr> {
    let mut p = Part::default();
    r.object(|r, key| {
        let (slot, value) = match key.as_slice() {
            b"type" => (&mut p.ty, r.string()?),
            b"text" => (&mut p.text, r.string()?),
            b"image_url" => (&mut p.url, image_url(r)?),
            _ => return Err(ChatErr::Body),
        };
        if slot.replace(value).is_some() {
            return Err(ChatErr::Body);
        }
        Ok(())
    })?;
    let kind = match p.ty.as_deref() {
        None => return Err(ChatErr::Body),
        Some(b"text") => SegmentKind::Text,
        Some(b"image_url") => SegmentKind::Image,
        Some(_) => return Err(ChatErr::PartType),
    };
    match (kind, p.text, p.url) {
        (SegmentKind::Text, Some(text), None) => Ok((SegmentKind::Text, text)),
        (SegmentKind::Image, None, Some(url)) => Ok((SegmentKind::Image, url)),
        _ => Err(ChatErr::Body),
    }
}

/// **A message's content**: its parts' kinds and bytes (a string is one text part; an array of
/// parts may be empty).
struct Content {
    kinds: Vec<SegmentKind>,
    bytes: ByteStrings,
}

/// A message's content at `r`: a string or an array of parts.
fn content(r: &mut Reader<'_>) -> Result<Content, ChatErr> {
    let mut c = Content {
        kinds: Vec::new(),
        bytes: ByteStrings::new(),
    };
    let mut push = |(kind, bytes): (SegmentKind, Vec<u8>)| {
        c.kinds.push(kind);
        c.bytes.push_string(&bytes);
    };
    match r.peek() {
        Some(b'"') => push((SegmentKind::Text, r.string()?)),
        Some(b'[') => r.array(|r| {
            push(part(r)?);
            Ok::<(), ChatErr>(())
        })?,
        _ => return Err(ChatErr::Body),
    }
    Ok(c)
}

/// Whether a `tools` or `tool_calls` value at `r` asks for tools: anything but `null` or `[]`
/// (skipped, so well formed).
fn asks(r: &mut Reader<'_>) -> Result<bool, Malformed> {
    if r.null() {
        return Ok(false);
    }
    let empty_list = r.peek() == Some(b'[') && r.first_item() == Some(b']');
    r.skip()?;
    Ok(!empty_list)
}

/// Whether a `tool_choice` value at `r` forces a tool: anything but `null`, `"none"` or `"auto"`.
fn forces(r: &mut Reader<'_>) -> Result<bool, Malformed> {
    if r.null() {
        return Ok(false);
    }
    if r.peek() == Some(b'"') {
        let s = r.string()?;
        return Ok(s != b"none" && s != b"auto");
    }
    r.skip()?;
    Ok(true)
}

/// Whether a `response_format` value at `r` asks for structured (JSON) output: anything but `null`
/// or exactly `{"type":"text"}`.
fn json_format(r: &mut Reader<'_>) -> Result<bool, Malformed> {
    if r.null() {
        return Ok(false);
    }
    if r.peek() != Some(b'{') {
        r.skip()?;
        return Ok(true);
    }
    let mut members = 0;
    let mut text = false;
    r.object(|r, key| {
        members += 1;
        if key == b"type" && r.peek() == Some(b'"') {
            text = r.string()? == b"text";
        } else {
            r.skip()?;
        }
        Ok::<(), Malformed>(())
    })?;
    Ok(!(members == 1 && text))
}

/// The body's top-level keys as read.
#[derive(Default)]
struct Fields {
    segs: Option<Segs>,
    model: Option<Vec<u8>>,
    max_tokens: Option<u32>,
    max_completion: Option<u32>,
    temperature: Option<Decimal>,
    stream: Option<bool>,
    seed: Option<u64>,
    stop_ids: Option<Vec<u32>>,
    include_stop: Option<bool>,
    return_ids: Option<bool>,
    stop: Option<StopStrings>,
    logprobs: Option<bool>,
    top_logprobs: Option<u64>,
    gen: Gen,
    tools: bool,
    json_format: bool,
    effort: Option<Vec<u8>>,
    settings: Option<Vec<TemplateArg>>,
}

/// **Message `k`** at `r`, appended to `segs`: its segments (a known role, then its content's
/// parts) and its role.
fn message(r: &mut Reader<'_>, k: u32, segs: &mut Segs) -> Result<(), ChatErr> {
    let mut role = None;
    let mut parts = None;
    r.object(|r, key| {
        match key.as_slice() {
            b"role" => {
                if role.replace(r.string()?).is_some() {
                    return Err(ChatErr::Body);
                }
            }
            b"content" => {
                if parts.replace(content(r)?).is_some() {
                    return Err(ChatErr::Body);
                }
            }
            b"tool_calls" | b"tool_call_id" => {
                if asks(r)? {
                    return Err(ChatErr::Tools);
                }
            }
            _ => {
                r.skip()?;
            }
        }
        Ok(())
    })?;
    let (Some(role), Some(parts)) = (role, parts) else {
        return Err(ChatErr::Body);
    };
    let role = ChatRole::of(&role).ok_or(ChatErr::Role)?;
    for (&kind, bytes) in parts.kinds.iter().zip(parts.bytes.iter()) {
        segs.roles.push(role);
        segs.msgs.push(k);
        segs.kinds.push(kind);
        segs.bytes.push_string(bytes);
    }
    segs.msg_roles.push(role);
    Ok(())
}

/// **The messages array**: every message's segments in order and each message's role; empty
/// refuses.
fn messages(r: &mut Reader<'_>) -> Result<Segs, ChatErr> {
    let mut segs = Segs::default();
    let mut k: u32 = 0;
    r.array(|r| {
        message(r, k, &mut segs)?;
        k = k.checked_add(1).ok_or(ChatErr::Body)?;
        Ok::<(), ChatErr>(())
    })?;
    if segs.msg_roles.is_empty() {
        return Err(ChatErr::Body);
    }
    Ok(segs)
}

impl Fields {
    /// Reads the value of top-level key `key` at `r`.
    fn member(
        &mut self,
        key: Vec<u8>,
        r: &mut Reader<'_>,
        vocab: u32,
        seen: &mut KeysRead,
        ignored: &mut Ignored,
    ) -> Result<(), ChatErr> {
        match key.as_slice() {
            b"messages" => {
                seen.first("messages")?;
                self.segs = Some(messages(r)?);
            }
            b"model" => {
                seen.first("model")?;
                self.model = nullable(r, Reader::string)?;
            }
            b"max_tokens" => {
                seen.first("max_tokens")?;
                self.max_tokens = nullable(r, u32_value)?;
            }
            b"max_completion_tokens" => {
                seen.first("max_completion_tokens")?;
                self.max_completion = nullable(r, u32_value)?;
            }
            b"temperature" => {
                seen.first("temperature")?;
                self.temperature = nullable(r, decimal_value)?;
            }
            b"stream" => {
                seen.first("stream")?;
                self.stream = nullable(r, Reader::bool)?;
            }
            b"seed" => {
                seen.first("seed")?;
                self.seed = nullable(r, u64_value)?;
            }
            b"stop_token_ids" => {
                seen.first("stop_token_ids")?;
                self.stop_ids = nullable(r, |r| token_ids(r, vocab, MAX_STOP_TOKEN_IDS))?;
            }
            b"include_stop_str_in_output" => {
                seen.first("include_stop_str_in_output")?;
                self.include_stop = Some(r.bool()?);
            }
            b"return_token_ids" => {
                seen.first("return_token_ids")?;
                self.return_ids = nullable(r, Reader::bool)?;
            }
            b"stop" => {
                seen.first("stop")?;
                self.stop = nullable(r, stop_strings)?;
            }
            b"logprobs" => {
                seen.first("logprobs")?;
                self.logprobs = nullable(r, Reader::bool)?;
            }
            b"top_logprobs" => {
                seen.first("top_logprobs")?;
                self.top_logprobs = nullable(r, u64_value)?;
            }
            b"tools" => {
                seen.first("tools")?;
                self.tools |= asks(r)?;
            }
            b"tool_choice" => {
                seen.first("tool_choice")?;
                self.tools |= forces(r)?;
            }
            b"response_format" => {
                seen.first("response_format")?;
                self.json_format = json_format(r)?;
            }
            b"reasoning_effort" => {
                seen.first("reasoning_effort")?;
                self.effort = nullable(r, Reader::string)?;
                if self
                    .effort
                    .as_ref()
                    .is_some_and(|e| !EFFORTS.iter().any(|known| known.as_bytes() == e))
                {
                    return Err(ChatErr::Effort);
                }
            }
            b"chat_template_kwargs" => {
                seen.first("chat_template_kwargs")?;
                self.settings = nullable(r, settings)?;
            }
            _ => {
                if !self.gen.read(&key, r, seen)? {
                    ignored.skip(&key, r)?;
                }
            }
        }
        Ok(())
    }
}

/// **The chat body `body`**, its token ids below `vocab`, or its typed refusal. Messages are
/// required and the token limit, if given, is at least 1; then tools or JSON output, if asked for,
/// refuse, then the first unserved value (the shared keys', then `logprobs` true, then
/// `top_logprobs` above 0).
pub fn chat(body: &[u8], vocab: u32) -> Result<Chat, ChatErr> {
    let mut f = Fields::default();
    let mut seen = KeysRead::default();
    let mut ignored = Ignored::new();
    let mut r = Reader::new(body);
    r.object(|r, key| f.member(key, r, vocab, &mut seen, &mut ignored))?;
    r.end()?;
    let segs = f.segs.ok_or(ChatErr::Body)?;
    // vLLM's `max_completion_tokens or max_tokens`.
    let max_tokens = f.max_completion.or(f.max_tokens);
    if max_tokens == Some(0) {
        return Err(ChatErr::Body);
    }
    if f.tools {
        return Err(ChatErr::Tools);
    }
    if f.json_format {
        return Err(ChatErr::ResponseFormat);
    }
    let unserved = f
        .gen
        .unserved(f.stream == Some(true))
        .or(if f.logprobs == Some(true) {
            Some(Unserved::Logprobs)
        } else if f.top_logprobs.is_some_and(|n| n > 0) {
            Some(Unserved::TopLogprobs)
        } else {
            None
        });
    if let Some(u) = unserved {
        return Err(ChatErr::Unserved(u));
    }
    Ok(Chat {
        segs,
        model: f.model,
        max_tokens,
        temperature: f.temperature,
        stream: f.stream == Some(true),
        seed: f.seed,
        stop_token_ids: f.stop_ids.unwrap_or_default(),
        include_stop_str: f.include_stop == Some(true),
        return_token_ids: f.return_ids == Some(true),
        stop: f.stop.unwrap_or_else(StopStrings::none),
        top_p: f.gen.top_p,
        top_k: f.gen.top_k,
        min_p: f.gen.min_p,
        ignore_eos: f.gen.ignore_eos == Some(true),
        own_text: f.gen.own_text,
        include_usage: f.gen.include_usage(),
        effort: f.effort,
        settings: f.settings.unwrap_or_default(),
        ignored,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::json::SkippedValue;

    const ONE_MSG: &str = r#""messages":[{"role":"user","content":"x"}]"#;

    fn parse(body: &str) -> Result<Chat, ChatErr> {
        chat(body.as_bytes(), 1000)
    }

    /// **The token limit**: absent means not given; `max_completion_tokens` wins over `max_tokens`
    /// in either order; a 0 limit refuses only when it is the one used.
    #[test]
    fn the_token_limit_is_either_key_absent_means_not_given_and_max_completion_tokens_wins() {
        let limit = |extra: &str| parse(&format!("{{{ONE_MSG}{extra}}}")).map(|c| c.max_tokens);
        assert_eq!(limit(""), Ok(None));
        assert_eq!(limit(r#","max_tokens":32"#), Ok(Some(32)));
        assert_eq!(limit(r#","max_completion_tokens":48"#), Ok(Some(48)));
        assert_eq!(
            limit(r#","max_tokens":32,"max_completion_tokens":48"#),
            Ok(Some(48))
        );
        assert_eq!(
            limit(r#","max_completion_tokens":48,"max_tokens":32"#),
            Ok(Some(48))
        );
        assert_eq!(limit(r#","max_completion_tokens":0"#), Err(ChatErr::Body));
        assert_eq!(limit(r#","max_tokens":0"#), Err(ChatErr::Body));
        assert_eq!(
            limit(r#","max_tokens":32,"max_completion_tokens":0"#),
            Err(ChatErr::Body)
        );
        assert_eq!(
            limit(r#","max_tokens":0,"max_completion_tokens":48"#),
            Ok(Some(48))
        );
    }

    /// **What a client sets in the template**: any value by its name, each name once, and an effort
    /// that vLLM knows.
    #[test]
    fn the_templates_settings_are_read_by_name() {
        let with =
            |extra: &str| parse(&format!("{{{ONE_MSG}{extra}}}")).map(|c| (c.effort, c.settings));
        assert_eq!(with(""), Ok((None, vec![])));
        assert_eq!(
            with(r#","reasoning_effort":null,"chat_template_kwargs":null"#),
            Ok((None, vec![]))
        );
        assert_eq!(
            with(r#","reasoning_effort":"low""#),
            Ok((Some(b"low".to_vec()), vec![]))
        );
        let all = r#","chat_template_kwargs":{"a":true,"b":null,"c":-1.5,"d":"x","e":[1],"f":{}}"#;
        let named = |n: &str, value| TemplateArg {
            name: n.as_bytes().to_vec(),
            value,
        };
        let want = vec![
            named("a", TemplateValue::Bool(true)),
            named("b", TemplateValue::Null),
            named("c", TemplateValue::Number(b"-1.5".to_vec())),
            named("d", TemplateValue::Text(b"x".to_vec())),
            named("e", TemplateValue::Nested),
            named("f", TemplateValue::Nested),
        ];
        assert_eq!(with(all), Ok((None, want)));
        for bad in [
            r#","reasoning_effort":1"#,
            r#","chat_template_kwargs":[]"#,
            r#","chat_template_kwargs":{"a":1,"a":2}"#,
        ] {
            assert_eq!(with(bad), Err(ChatErr::Body), "{bad}");
        }
        assert_eq!(
            with(r#","reasoning_effort":"extreme""#),
            Err(ChatErr::Effort)
        );
    }

    /// Two user messages and one user message with two text parts have the same roles and texts,
    /// told apart only by the message index.
    #[test]
    fn segments_record_their_message_index() {
        let two =
            parse(r#"{"messages":[{"role":"user","content":"a"},{"role":"user","content":"b"}]}"#)
                .unwrap();
        let one = parse(
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}"#,
        )
        .unwrap();
        assert_eq!(
            (two.segs.roles.clone(), one.segs.roles.clone()),
            (vec![ChatRole::User; 2], vec![ChatRole::User; 2])
        );
        assert_eq!((two.segs.msgs, one.segs.msgs), (vec![0, 1], vec![0, 0]));
    }

    /// **`null` in a chat body, as vLLM 0.34.0 reads it**: optional fields take `null` as their
    /// default; `messages` and `include_stop_str_in_output` refuse it; a repeated key is refused
    /// after a `null`.
    #[test]
    fn null_is_vllms_none_for_optional_chat_fields() {
        let base = parse(&format!("{{{ONE_MSG}}}")).unwrap();
        for key in [
            "model",
            "max_tokens",
            "max_completion_tokens",
            "seed",
            "stop",
            "stream",
            "temperature",
            "stop_token_ids",
            "return_token_ids",
        ] {
            assert_eq!(
                parse(&format!(r#"{{{ONE_MSG},"{key}":null}}"#)),
                Ok(parse(&format!("{{{ONE_MSG}}}")).unwrap()),
                "{key}"
            );
            assert!(
                parse(&format!(r#"{{{ONE_MSG},"{key}":null,"{key}":null}}"#)).is_err(),
                "{key}: a repeated key"
            );
        }
        assert_eq!((base.max_tokens, base.return_token_ids), (None, false));
        assert!(
            parse(&format!(r#"{{{ONE_MSG},"return_token_ids":true}}"#))
                .unwrap()
                .return_token_ids
        );
        assert!(parse(&format!(
            r#"{{{ONE_MSG},"include_stop_str_in_output":null}}"#
        ))
        .is_err());
        assert!(parse(r#"{"messages":null}"#).is_err());
    }

    /// `developer` is its own role; `user` and unknown keys are ignored (the unknown ones recorded
    /// with what their value is: blank, `true`, or other); a malformed ignored value, or nesting
    /// past the skipper's depth, refuses.
    #[test]
    fn developer_is_its_own_role_and_unknown_keys_are_ignored() {
        let c = parse(r#"{"messages":[{"role":"developer","content":"d"},{"role":"user","content":"x","name":"me"}]}"#)
            .unwrap();
        assert_eq!(c.segs.msg_roles, vec![ChatRole::Developer, ChatRole::User]);
        let c = parse(&format!(
            r#"{{{ONE_MSG},"user":"u1","foo":{{"a":[1,-2.5e3,"s",true,null]}},"bar":null,"parallel_tool_calls":false,"t":true}}"#
        ))
        .unwrap();
        let ignored: [(&[u8], SkippedValue); 4] = [
            (b"foo", SkippedValue::Other),
            (b"bar", SkippedValue::Blank),
            (b"parallel_tool_calls", SkippedValue::False),
            (b"t", SkippedValue::True),
        ];
        assert!(c.ignored.iter().eq(ignored), "{:?}", c.ignored);
        assert_eq!(
            parse(&format!(r#"{{{ONE_MSG},"foo":{{"a":}}}}"#)),
            Err(ChatErr::Body)
        );
        assert_eq!(
            parse(&format!(
                r#"{{{ONE_MSG},"foo":{}{}}}"#,
                "[".repeat(40),
                "]".repeat(40)
            )),
            Err(ChatErr::Body)
        );
        assert!(parse(&format!(
            r#"{{{ONE_MSG},"foo":{}{}}}"#,
            "[".repeat(30),
            "]".repeat(30)
        ))
        .is_ok());
    }

    /// **Keys this server does not serve, at their defaults, are served; any other value is refused
    /// naming the key.**
    #[test]
    fn unserved_keys_at_their_defaults_are_served_and_refused_by_name_otherwise() {
        for ok in [
            r#""presence_penalty":0"#,
            r#""presence_penalty":-0.0"#,
            r#""frequency_penalty":0.0"#,
            r#""repetition_penalty":1.0"#,
            r#""n":1"#,
            r#""n":null"#,
            r#""logprobs":false"#,
            r#""top_logprobs":0"#,
            r#""presence_penalty":null,"frequency_penalty":null,"repetition_penalty":null"#,
        ] {
            assert!(parse(&format!("{{{ONE_MSG},{ok}}}")).is_ok(), "{ok}");
        }
        for (bad, why) in [
            (r#""presence_penalty":0.5"#, Unserved::PresencePenalty),
            (r#""frequency_penalty":-1"#, Unserved::FrequencyPenalty),
            (r#""repetition_penalty":1.1"#, Unserved::RepetitionPenalty),
            (r#""n":2"#, Unserved::N),
            (r#""logprobs":true"#, Unserved::Logprobs),
            (r#""top_logprobs":3"#, Unserved::TopLogprobs),
        ] {
            assert_eq!(
                parse(&format!("{{{ONE_MSG},{bad}}}")),
                Err(ChatErr::Unserved(why)),
                "{bad}"
            );
        }
    }

    /// **Tools and JSON output are refused only when asked for**; a `tool` message without a call
    /// id is a role like any other.
    #[test]
    fn parked_tools_and_json_output_are_refused_only_when_asked_for() {
        for ok in [
            r#""tools":[]"#,
            r#""tools":null"#,
            r#""tool_choice":"none""#,
            r#""tool_choice":"auto""#,
            r#""response_format":{"type":"text"}"#,
            r#""response_format":null"#,
        ] {
            assert!(parse(&format!("{{{ONE_MSG},{ok}}}")).is_ok(), "{ok}");
        }
        let tool = r#"[{"type":"function","function":{"name":"f","parameters":{}}}]"#;
        for bad in [
            format!(r#"{{{ONE_MSG},"tools":{tool}}}"#),
            format!(r#"{{{ONE_MSG},"tool_choice":"required"}}"#),
            format!(
                r#"{{{ONE_MSG},"tool_choice":{{"type":"function","function":{{"name":"f"}}}}}}"#
            ),
            r#"{"messages":[{"role":"tool","content":"42","tool_call_id":"c1"}]}"#.to_string(),
            r#"{"messages":[{"role":"assistant","content":"","tool_calls":[{"id":"c1"}]}]}"#
                .to_string(),
        ] {
            assert_eq!(parse(&bad), Err(ChatErr::Tools), "{bad}");
        }
        assert_eq!(
            parse(&format!(
                r#"{{{ONE_MSG},"response_format":{{"type":"json_object"}}}}"#
            )),
            Err(ChatErr::ResponseFormat)
        );
        assert!(parse(
            r#"{"messages":[{"role":"assistant","content":"a","tool_calls":[]},{"role":"user","content":"x"}]}"#
        )
        .is_ok());
    }

    /// **An image's `detail` is read as OpenAI's API has it**: left out, `null` or one of its three
    /// values gives the same parsed chat; another value, a value that is not a string, a repeated
    /// or an unknown key refuses.
    #[test]
    fn an_image_detail_is_accepted_or_refused() {
        let image = |keys: &str| {
            let url = format!(r#"{{"type":"image_url","image_url":{{"url":"u"{keys}}}}}"#);
            parse(&format!(
                r#"{{"messages":[{{"role":"user","content":[{url}]}}]}}"#
            ))
        };
        let plain = image("").unwrap();
        assert_eq!(plain.segs.image_urls().collect::<Vec<_>>(), [b"u"]);
        for ok in ["null", r#""auto""#, r#""low""#, r#""high""#] {
            assert_eq!(
                image(&format!(r#","detail":{ok}"#)).as_ref(),
                Ok(&plain),
                "{ok}"
            );
        }
        assert_eq!(image(r#","detail":"blurry""#), Err(ChatErr::Detail));
        for bad in [
            r#","detail":1"#,
            r#","detail":"low","detail":"low""#,
            r#","size":"low""#,
            r#","url":"v""#,
        ] {
            assert_eq!(image(bad), Err(ChatErr::Body), "{bad}");
        }
    }

    /// **Every OpenAI role is kept by its own name**; a name outside them (`robot`, `User`, the
    /// empty name) refuses.
    #[test]
    fn every_role_is_kept_by_its_own_name() {
        use ChatRole::*;
        let names = ["system", "developer", "user", "assistant", "tool"];
        let msgs: Vec<String> = names
            .iter()
            .map(|r| format!(r#"{{"role":"{r}","content":"{r}"}}"#))
            .collect();
        let c = parse(&format!(r#"{{"messages":[{}]}}"#, msgs.join(","))).unwrap();
        assert_eq!(
            c.segs.msg_roles,
            vec![System, Developer, User, Assistant, Tool]
        );
        for bad in ["robot", "User", ""] {
            assert_eq!(
                parse(&format!(
                    r#"{{"messages":[{{"role":"{bad}","content":"x"}}]}}"#
                )),
                Err(ChatErr::Role),
                "{bad}"
            );
        }
    }
}
