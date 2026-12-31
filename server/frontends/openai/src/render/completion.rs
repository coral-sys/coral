//! **Completion response bodies** in the OpenAI completions format, and [`Reply`], one request's
//! writer, plus what the chat writer shares with it ([`OpenAiFinish`], [`ReplyMode`], the response
//! [`ReplyShape`] and the event framing).
//!
//! - Whole: one JSON body `{"id", "object":"text_completion", "created", "model",
//!   "choices":[{"index":0, "text", "token_ids"?, "prompt_token_ids"?, "logprobs", "finish_reason",
//!   "stop_reason"}], "usage":{"prompt_tokens", "completion_tokens", "total_tokens",
//!   "prompt_tokens_details"?, "completion_tokens_details"?}}`, under head `Json(Ok)`.
//! - Stream: under head `EventStream`, one server-sent event `data: {...}\n\n` per token, a final
//!   event with the finish, a usage event when the request asked for one
//!   (`stream_options.include_usage`), then `data: [DONE]\n\n`.
//!
//! `created` is when the request was admitted, in seconds since the Unix epoch, the same in every
//! event of a stream. `logprobs` is always `null`: a request for them is refused, but clients read
//! the key. `token_ids` and `prompt_token_ids` (the prompt's ids, on a stream's first event only,
//! as vLLM sends them) appear only when the request set `return_token_ids`.
//!
//! The two `_details` of the usage appear only when the engine reports them, which
//! `--enable-prompt-tokens-details` (vLLM's option) turns on. `prompt_tokens_details` says in
//! `cached_tokens` how many of the prompt's tokens the prefix cache served, 0 included; a whole
//! body also has vLLM's two other keys there as `null`, and a stream leaves them out, as vLLM's
//! does. `completion_tokens_details` says how many draft tokens are in the answer and how many are
//! not.
//!
//! The writer formats what it is handed, in order: the tokens of the request's own stream (with
//! each token's released text) and the finish that [`crate::render::finish`] chose. It writes no
//! HTTP head ([`ReplyMode::head`] names the one the transport writes) and holds no state but its
//! own request's.
use coral_frontend_traits::{UsageDetails, ProposedTokens};

use crate::parse::stop::StopStrings;
use crate::render::errors::{Head, Status};
use crate::render::json::{push_dec, push_esc};

/// **Why a response ended**, as OpenAI's `finish_reason` and `stop_reason` send it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenAiFinish {
    /// The tokenizer's end-of-sequence token: `stop` / `null`.
    Eos,
    /// Any other token of the request's stop set, by id: `stop` / the id. Under `ignore_eos` this
    /// includes the end-of-sequence token, if the request names it as a stop token.
    StopToken(u32),
    /// The token limit: `length` / `null`.
    Length,
    /// The request's stop string at this index: `stop` / the string.
    StopString(u32),
    /// The server shut down after at least one token: `abort` / `null`.
    Abort,
}

/// How a reply sends its tokens. A whole body always carries the usage, so `include_usage` matters
/// only to a stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplyMode {
    /// One JSON body, written at the finish.
    Whole,
    /// An event stream: one server-sent event per token.
    Stream,
    /// A [`ReplyMode::Stream`] with a usage event before `[DONE]`.
    StreamWithUsage,
}

impl ReplyMode {
    /// The mode a request asks for: its `stream` flag and, when streaming, its
    /// `stream_options.include_usage`.
    pub fn of(stream: bool, include_usage: bool) -> ReplyMode {
        match (stream, include_usage) {
            (false, _) => ReplyMode::Whole,
            (true, false) => ReplyMode::Stream,
            (true, true) => ReplyMode::StreamWithUsage,
        }
    }

    /// Whether the reply is an event stream.
    pub fn streams(self) -> bool {
        self != ReplyMode::Whole
    }

    /// The head the transport writes before the reply's bytes: an event stream, or a whole JSON
    /// `200`.
    pub fn head(self) -> Head {
        if self.streams() {
            Head::EventStream
        } else {
            Head::Json(Status::Ok)
        }
    }
}

/// **What a reply's bodies carry besides its tokens.** Shared by the completion and chat writers.
#[derive(Clone, Debug)]
pub struct ReplyShape {
    /// The response id.
    pub id: Vec<u8>,
    /// When the request was admitted, in seconds since the Unix epoch.
    pub created: u64,
    /// The model name the bodies carry.
    pub model: Vec<u8>,
    /// Whole or streamed.
    pub mode: ReplyMode,
    /// The prompt's length in tokens.
    pub prompt_tokens: u64,
    /// The request's stop strings, which a stop-string finish names.
    pub stops: StopStrings,
}

impl ReplyShape {
    /// The `finish_reason` value: `null` while running, else `"stop"`, `"length"` or `"abort"`.
    pub fn push_finish_reason(out: &mut Vec<u8>, f: Option<OpenAiFinish>) {
        out.extend_from_slice(match f {
            None => b"null",
            Some(OpenAiFinish::Eos | OpenAiFinish::StopToken(_) | OpenAiFinish::StopString(_)) => {
                b"\"stop\""
            }
            Some(OpenAiFinish::Length) => b"\"length\"",
            Some(OpenAiFinish::Abort) => b"\"abort\"",
        });
    }

    /// `finish_reason`'s value, then `,"stop_reason":` and its value: the stop token's id, the stop
    /// string (named only when its index is inside the request's stop list), else `null`.
    pub fn push_fin(&self, out: &mut Vec<u8>, f: Option<OpenAiFinish>) {
        Self::push_finish_reason(out, f);
        out.extend_from_slice(b",\"stop_reason\":");
        match f {
            Some(OpenAiFinish::StopToken(t)) => push_dec(out, t.into()),
            Some(OpenAiFinish::StopString(k)) => {
                match usize::try_from(k).ok().and_then(|k| self.stops.get(k)) {
                    Some(s) => {
                        out.push(b'"');
                        push_esc(out, s);
                        out.push(b'"');
                    }
                    None => out.extend_from_slice(b"null"),
                }
            }
            _ => out.extend_from_slice(b"null"),
        }
    }

    /// `,"usage":{...}}`: the usage for `completion` generated tokens, closing the body's object.
    /// `details` holds how many of the prompt's tokens the prefix cache served, and how many draft
    /// tokens are in the answer and how many are not; one that is `None` is left out.
    pub fn push_usage(&self, out: &mut Vec<u8>, completion: u64, details: UsageDetails) {
        out.extend_from_slice(b",\"usage\":{\"prompt_tokens\":");
        push_dec(out, self.prompt_tokens.into());
        out.extend_from_slice(b",\"completion_tokens\":");
        push_dec(out, completion.into());
        out.extend_from_slice(b",\"total_tokens\":");
        push_dec(out, u128::from(self.prompt_tokens) + u128::from(completion));
        if let Some(n) = details.cached {
            out.extend_from_slice(b",\"prompt_tokens_details\":{\"cached_tokens\":");
            push_dec(out, n.into());
            if !self.mode.streams() {
                out.extend_from_slice(b",\"created_cache_tokens\":null,\"multimodal_tokens\":null");
            }
            out.push(b'}');
        }
        if let Some(ProposedTokens { kept, refused }) = details.proposed_tokens {
            out.extend_from_slice(
                b",\"completion_tokens_details\":{\"accepted_prediction_tokens\":",
            );
            push_dec(out, kept.into());
            out.extend_from_slice(b",\"rejected_prediction_tokens\":");
            push_dec(out, refused.into());
            out.push(b'}');
        }
        out.extend_from_slice(b"}}");
    }
}

/// Appends one server-sent event whose JSON `json` writes.
pub fn push_event(out: &mut Vec<u8>, json: impl FnOnce(&mut Vec<u8>)) {
    out.extend_from_slice(b"data: ");
    json(out);
    out.extend_from_slice(b"\n\n");
}

/// `,"prompt_token_ids":[<id>,...]`. It is written when the reply is opened, while the engine
/// computes the prompt, so formatting up to a hundred thousand ids does not delay the first token.
pub(crate) fn prompt_ids(ids: &[u32]) -> Vec<u8> {
    let mut out = Vec::new();
    push_ids(&mut out, b"prompt_token_ids", ids);
    out
}

/// `,"<key>":[<id>,...]`: a list of token ids.
pub(crate) fn push_ids(out: &mut Vec<u8>, key: &[u8], ids: &[u32]) {
    out.extend_from_slice(b",\"");
    out.extend_from_slice(key);
    out.extend_from_slice(b"\":[");
    // Room for six digits and a comma per id. Longer ids only make the list grow once more.
    out.reserve(7 * ids.len());
    for (k, &id) in ids.iter().enumerate() {
        if k > 0 {
            out.push(b',');
        }
        push_dec(out, id.into());
    }
    out.push(b']');
}

/// The stream's last event.
pub const DONE: &[u8] = b"data: [DONE]\n\n";

/// **What a completion reply takes from its request** (the request parse fills it from the
/// request's keys).
#[derive(Clone, Copy, Debug)]
pub struct ReplyReq<'a> {
    /// The response id the client chose (`rid`); `None`: the server numbers the response.
    pub rid: Option<&'a [u8]>,
    /// The model the request names; `None`: the served one.
    pub model: Option<&'a [u8]>,
    /// Whether the reply is an event stream (`stream`).
    pub stream: bool,
    /// Whether a stream ends with a usage event (`stream_options.include_usage`).
    pub include_usage: bool,
    /// Whether the reply carries the prompt's and each token's ids (`return_token_ids`).
    pub return_token_ids: bool,
    /// The request's stop strings, which a stop-string finish names.
    pub stop: &'a StopStrings,
}

/// **One completion request's body writer.** A streaming reply keeps its token count, and the
/// prompt's ids until its first event, so its memory does not grow with the response; a whole one
/// keeps the text and ids for its one body. [`Reply::finish`] consumes the reply, so no token
/// follows the finish and a reply finishes at most once.
#[derive(Debug)]
pub struct Reply {
    shape: ReplyShape,
    return_ids: bool,
    /// The prompt's ids as [`prompt_ids`] writes them, under `return_token_ids`, until an event or
    /// the body carries them.
    prompt_ids: Option<Vec<u8>>,
    text: Vec<u8>,
    ids: Vec<u32>,
    count: u64,
}

impl Reply {
    /// Opens the reply to request `req`. `model` names the served model, `prompt` holds the
    /// prompt's token ids (their count is the usage's `prompt_tokens`; the reply returns them under
    /// `return_token_ids`), `serial` numbers the response id (`cmpl-<serial>`) when the request
    /// sent no `rid`, and `created` is when the request was admitted (seconds since the Unix
    /// epoch). A completion writes nothing before its first token.
    pub fn new(
        req: ReplyReq<'_>,
        model: &[u8],
        prompt: Vec<u32>,
        serial: u64,
        created: u64,
    ) -> Reply {
        let id = match req.rid {
            Some(r) => r.to_vec(),
            None => format!("cmpl-{serial}").into_bytes(),
        };
        let shape = ReplyShape {
            id,
            created,
            model: req.model.unwrap_or(model).to_vec(),
            mode: ReplyMode::of(req.stream, req.include_usage),
            prompt_tokens: u64::try_from(prompt.len()).unwrap_or(u64::MAX),
            stops: req.stop.clone(),
        };
        let prompt_ids = req.return_token_ids.then(|| prompt_ids(&prompt));
        Reply {
            shape,
            return_ids: req.return_token_ids,
            prompt_ids,
            text: Vec::new(),
            ids: Vec::new(),
            count: 0,
        }
    }

    /// The head the transport writes before this reply's bytes.
    pub fn head(&self) -> Head {
        self.shape.mode.head()
    }

    /// `{"id":"<id>","object":"text_completion","created":<created>,"model":"<model>`.
    fn push_head(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"{\"id\":\"");
        push_esc(out, &self.shape.id);
        out.extend_from_slice(b"\",\"object\":\"text_completion\",\"created\":");
        push_dec(out, self.shape.created.into());
        out.extend_from_slice(b",\"model\":\"");
        push_esc(out, &self.shape.model);
    }

    /// `","choices":[{"index":0,"text":"<text>", "token_ids"?, "prompt_token_ids"?, "logprobs",
    /// "finish_reason", "stop_reason"}]`: `prompt_token_ids` when `prompt` is given.
    fn push_choice(
        &self,
        out: &mut Vec<u8>,
        text: &[u8],
        ids: &[u32],
        prompt: Option<&[u8]>,
        f: Option<OpenAiFinish>,
    ) {
        out.extend_from_slice(b"\",\"choices\":[{\"index\":0,\"text\":\"");
        push_esc(out, text);
        out.push(b'"');
        if self.return_ids {
            push_ids(out, b"token_ids", ids);
        }
        if let Some(p) = prompt {
            out.extend_from_slice(p);
        }
        out.extend_from_slice(b",\"logprobs\":null,\"finish_reason\":");
        self.shape.push_fin(out, f);
        out.extend_from_slice(b"}]");
    }

    /// Appends token `id`, whose released text is `text`: its event when the reply streams, else
    /// kept for the one body.
    pub fn token(&mut self, id: u32, text: &[u8], out: &mut Vec<u8>) {
        if self.shape.mode.streams() {
            let prompt = self.prompt_ids.take();
            push_event(out, |out| {
                self.push_head(out);
                self.push_choice(out, text, &[id], prompt.as_deref(), None);
                out.push(b'}');
            });
        } else {
            self.text.extend_from_slice(text);
            self.ids.push(id);
        }
        self.count = self.count.saturating_add(1);
    }

    /// Appends text that no new token brings (the held text a stream's end releases): an event with
    /// that text and an empty `token_ids` list when the reply streams, else kept for the one body.
    /// Nothing is sent for empty text; the token count does not change.
    pub fn text(&mut self, text: &[u8], out: &mut Vec<u8>) {
        if text.is_empty() {
            return;
        }
        if self.shape.mode.streams() {
            let prompt = self.prompt_ids.take();
            push_event(out, |out| {
                self.push_head(out);
                self.push_choice(out, text, &[], prompt.as_deref(), None);
                out.push(b'}');
            });
        } else {
            self.text.extend_from_slice(text);
        }
    }

    /// **Ends the reply for reason `f`**: a stream's final event, its usage event when asked for,
    /// and `[DONE]`; or the one whole body, with every token's text (and ids) and the usage, which
    /// has `details` ([`ReplyShape::push_usage`]).
    pub fn finish(mut self, f: OpenAiFinish, details: UsageDetails, out: &mut Vec<u8>) {
        if self.shape.mode.streams() {
            let prompt = self.prompt_ids.take();
            push_event(out, |out| {
                self.push_head(out);
                self.push_choice(out, b"", &[], prompt.as_deref(), Some(f));
                out.push(b'}');
            });
            if self.shape.mode == ReplyMode::StreamWithUsage {
                push_event(out, |out| {
                    self.push_head(out);
                    out.extend_from_slice(b"\",\"choices\":[]");
                    self.shape.push_usage(out, self.count, details);
                });
            }
            out.extend_from_slice(DONE);
        } else {
            self.push_head(out);
            self.push_choice(
                out,
                &self.text,
                &self.ids,
                self.prompt_ids.as_deref(),
                Some(f),
            );
            self.shape.push_usage(out, self.count, details);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::byte_strings::ByteStrings;

    /// The prompt's ids are written when the reply is opened, and only the first event carries
    /// them.
    #[test]
    fn the_prompts_ids_are_ready_before_the_first_token() {
        let (stop, name) = (stops(&[]), &b"m"[..]);
        let asked = |return_token_ids| ReplyReq {
            rid: None,
            model: None,
            stream: true,
            include_usage: false,
            return_token_ids,
            stop: &stop,
        };
        let mut r = Reply::new(asked(true), name, vec![5, 128_009], 1, 0);
        assert_eq!(
            r.prompt_ids.as_deref(),
            Some(&br#","prompt_token_ids":[5,128009]"#[..])
        );
        let (mut first, mut second) = (Vec::new(), Vec::new());
        r.token(7, b"a", &mut first);
        r.token(8, b"b", &mut second);
        let has = |event: &[u8]| {
            String::from_utf8_lossy(event)
                .contains(r#""token_ids":[7],"prompt_token_ids":[5,128009],"logprobs""#)
        };
        assert!(has(&first) && !String::from_utf8_lossy(&second).contains("prompt_token_ids"));
        assert_eq!(
            Reply::new(asked(false), name, vec![5], 1, 0).prompt_ids,
            None
        );
    }

    /// A reply without any token still sends the prompt's ids once: with the text that no token
    /// brought, else with the finish.
    #[test]
    fn the_prompts_ids_go_out_once_without_a_token() {
        let (stop, name) = (stops(&[]), &b"m"[..]);
        for (stream, text, times) in [
            (true, &b"held"[..], [1, 0]),
            (true, b"", [0, 1]),
            (false, b"held", [0, 1]),
        ] {
            let req = ReplyReq {
                rid: None,
                model: None,
                stream,
                include_usage: true,
                return_token_ids: true,
                stop: &stop,
            };
            let mut r = Reply::new(req, name, vec![5, 128_009], 1, 0);
            let (mut first, mut end) = (Vec::new(), Vec::new());
            r.text(text, &mut first);
            r.finish(OpenAiFinish::Abort, UsageDetails::default(), &mut end);
            let ids = r#""token_ids":[],"prompt_token_ids":[5,128009],"logprobs""#;
            let said = [first, end].map(|out| String::from_utf8_lossy(&out).matches(ids).count());
            assert_eq!(said, times, "stream {stream}, {text:?}");
        }
    }

    fn stops(list: &[&[u8]]) -> StopStrings {
        StopStrings {
            strings: list.iter().copied().collect::<ByteStrings>(),
        }
    }

    struct Req {
        rid: Option<&'static [u8]>,
        model: Option<&'static [u8]>,
        stream: bool,
        usage: bool,
        ids: bool,
        stop: StopStrings,
        details: UsageDetails,
    }

    fn plain() -> Req {
        Req {
            rid: None,
            model: None,
            stream: false,
            usage: false,
            ids: false,
            stop: StopStrings::none(),
            details: UsageDetails::default(),
        }
    }

    /// The reply's head, then its bytes after the given tokens and the finish.
    fn run(r: &Req, toks: &[(u32, &str)], f: OpenAiFinish) -> (Head, String) {
        let req = ReplyReq {
            rid: r.rid,
            model: r.model,
            stream: r.stream,
            include_usage: r.usage,
            return_token_ids: r.ids,
            stop: &r.stop,
        };
        let mut reply = Reply::new(req, b"served", vec![1, 2, 3], 42, 1_700_000_000);
        let mut out = Vec::new();
        for (id, t) in toks {
            reply.token(*id, t.as_bytes(), &mut out);
        }
        let head = reply.head();
        reply.finish(f, r.details, &mut out);
        (head, String::from_utf8(out).expect("UTF-8"))
    }

    const PRE: &str = r#"data: {"id":"cmpl-42","object":"text_completion","created":1700000000,"model":"served","choices":"#;

    #[test]
    fn a_whole_completion_is_vllms_shape() {
        let r = Req {
            rid: Some(b"abc"),
            ..plain()
        };
        let (head, body) = run(&r, &[(5, "Hel"), (6, "lo\n\"")], OpenAiFinish::Length);
        assert_eq!(head, Head::Json(Status::Ok));
        assert_eq!(
            body,
            r#"{"id":"abc","object":"text_completion","created":1700000000,"model":"served","choices":[{"index":0,"text":"Hello\u000a\"","logprobs":null,"finish_reason":"length","stop_reason":null}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#
        );
        let r = Req {
            model: Some(b"m"),
            ids: true,
            ..plain()
        };
        let (_, body) = run(&r, &[(5, "a"), (6, "b"), (7, "")], OpenAiFinish::Eos);
        assert_eq!(
            body,
            r#"{"id":"cmpl-42","object":"text_completion","created":1700000000,"model":"m","choices":[{"index":0,"text":"ab","token_ids":[5,6,7],"prompt_token_ids":[1,2,3],"logprobs":null,"finish_reason":"stop","stop_reason":null}],"usage":{"prompt_tokens":3,"completion_tokens":3,"total_tokens":6}}"#
        );
    }

    #[test]
    fn a_stream_sends_one_event_per_token_the_finish_usage_and_done() {
        let r = Req {
            stream: true,
            usage: true,
            ids: true,
            ..plain()
        };
        let (head, out) = run(&r, &[(9, "x"), (10, "y")], OpenAiFinish::StopToken(10));
        assert_eq!(head, Head::EventStream);
        let ev: Vec<&str> = out.split("\n\n").collect();
        assert_eq!(
            ev,
            [
                format!(r#"{PRE}[{{"index":0,"text":"x","token_ids":[9],"prompt_token_ids":[1,2,3],"logprobs":null,"finish_reason":null,"stop_reason":null}}]}}"#)
                    .as_str(),
                format!(
                    r#"{PRE}[{{"index":0,"text":"y","token_ids":[10],"logprobs":null,"finish_reason":null,"stop_reason":null}}]}}"#
                )
                .as_str(),
                format!(r#"{PRE}[{{"index":0,"text":"","token_ids":[],"logprobs":null,"finish_reason":"stop","stop_reason":10}}]}}"#)
                    .as_str(),
                format!(r#"{PRE}[],"usage":{{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}}}"#).as_str(),
                "data: [DONE]",
                "",
            ]
        );
        // Without usage or ids: no usage event, no token_ids, a newline escaped inside its one
        // event line.
        let r = Req {
            stream: true,
            ..plain()
        };
        let (_, out) = run(&r, &[(9, "a\nb")], OpenAiFinish::Length);
        let ev: Vec<&str> = out.split("\n\n").collect();
        assert_eq!(ev.len(), 4, "{out}");
        assert!(
            ev[0].ends_with(
                r#""text":"a\u000ab","logprobs":null,"finish_reason":null,"stop_reason":null}]}"#
            ),
            "{}",
            ev[0]
        );
        assert!(
            ev[1].ends_with(r#""finish_reason":"length","stop_reason":null}]}"#),
            "{}",
            ev[1]
        );
        assert_eq!(&ev[2..], ["data: [DONE]", ""]);
        assert!(
            !out.contains("usage") && !out.contains("token_ids"),
            "{out}"
        );
    }

    /// A whole request's `include_usage` changes nothing: one mode for a whole reply.
    #[test]
    fn include_usage_only_affects_a_stream() {
        assert_eq!(
            run(
                &Req {
                    usage: true,
                    ..plain()
                },
                &[(1, "a")],
                OpenAiFinish::Eos
            ),
            run(&plain(), &[(1, "a")], OpenAiFinish::Eos)
        );
        assert_eq!(ReplyMode::of(false, true), ReplyMode::Whole);
    }

    /// At a shutdown the reply ends `abort` with the tokens sent so far: whole, or a stream's final
    /// event and usage counting only the sent tokens.
    #[test]
    fn an_abort_ends_with_the_tokens_sent() {
        let (_, body) = run(&plain(), &[(5, "a"), (6, "b")], OpenAiFinish::Abort);
        assert!(body.ends_with(r#""text":"ab","logprobs":null,"finish_reason":"abort","stop_reason":null}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#), "{body}");
        let r = Req {
            stream: true,
            usage: true,
            ..plain()
        };
        let (_, out) = run(&r, &[(9, "x")], OpenAiFinish::Abort);
        let ev: Vec<&str> = out.split("\n\n").collect();
        assert_eq!(
            ev,
            [
                format!(r#"{PRE}[{{"index":0,"text":"x","logprobs":null,"finish_reason":null,"stop_reason":null}}]}}"#)
                    .as_str(),
                format!(
                    r#"{PRE}[{{"index":0,"text":"","logprobs":null,"finish_reason":"abort","stop_reason":null}}]}}"#
                )
                .as_str(),
                format!(r#"{PRE}[],"usage":{{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}}}"#).as_str(),
                "data: [DONE]",
                "",
            ]
        );
    }

    /// A stop-string finish names the string at its index, escaped; an index outside the request's
    /// list names none.
    #[test]
    fn a_stop_string_finish_names_the_string_inside_the_list_only() {
        let r = Req {
            stop: stops(&[b"x\"y"]),
            ..plain()
        };
        let (_, b) = run(&r, &[(5, "a")], OpenAiFinish::StopString(0));
        assert!(
            b.contains(r#""finish_reason":"stop","stop_reason":"x\"y"}"#),
            "{b}"
        );
        let (_, b) = run(&r, &[(5, "a")], OpenAiFinish::StopString(3));
        assert!(
            b.contains(r#""finish_reason":"stop","stop_reason":null}"#),
            "{b}"
        );
    }

    /// The usage carries the draft tokens when the engine reports them, with or without the prefix
    /// cache's count, and no `completion_tokens_details` otherwise.
    #[test]
    fn proposed_tokens_only_when_reported() {
        let details = |cached| UsageDetails {
            cached,
            proposed_tokens: Some(ProposedTokens {
                kept: 7,
                refused: 2,
            }),
        };
        let said = r#""completion_tokens_details":{"accepted_prediction_tokens":7,"rejected_prediction_tokens":2}}"#;
        let (_, b) = run(
            &Req {
                details: details(None),
                ..plain()
            },
            &[(5, "a")],
            OpenAiFinish::Length,
        );
        assert!(b.ends_with(&format!(r#""total_tokens":4,{said}}}"#)), "{b}");
        let both = Req {
            details: details(Some(3)),
            stream: true,
            usage: true,
            ..plain()
        };
        let (_, b) = run(&both, &[(5, "a")], OpenAiFinish::Length);
        assert!(
            b.contains(&format!(
                r#""prompt_tokens_details":{{"cached_tokens":3}},{said}}}"#
            )),
            "{b}"
        );
        let (_, b) = run(&plain(), &[(5, "a")], OpenAiFinish::Length);
        assert!(!b.contains("completion_tokens_details"), "{b}");
    }

    /// The usage carries the prefix cache's count when the engine reports it, 0 included, and no
    /// `prompt_tokens_details` otherwise.
    #[test]
    fn prompt_tokens_details_only_when_reported() {
        let usage = |cached: Option<u32>| {
            let (_, b) = run(
                &Req {
                    details: UsageDetails {
                        cached,
                        proposed_tokens: None,
                    },
                    ..plain()
                },
                &[(5, "a")],
                OpenAiFinish::Length,
            );
            b[b.find(r#""usage":"#).expect("usage")..].to_string()
        };
        assert_eq!(
            usage(Some(2)),
            r#""usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4,"prompt_tokens_details":{"cached_tokens":2,"created_cache_tokens":null,"multimodal_tokens":null}}}"#
        );
        assert!(usage(Some(0)).contains(r#""prompt_tokens_details":{"cached_tokens":0,"#));
        assert_eq!(
            usage(None),
            r#""usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}"#
        );
        let (_, b) = run(
            &Req {
                details: UsageDetails {
                    cached: Some(2),
                    proposed_tokens: None,
                },
                stream: true,
                usage: true,
                ..plain()
            },
            &[(5, "a")],
            OpenAiFinish::Length,
        );
        let last = r#""choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4,"prompt_tokens_details":{"cached_tokens":2}}}"#;
        assert!(
            b.ends_with(&format!("{last}\n\ndata: [DONE]\n\n")),
            "a stream leaves the two nulls out: {b}"
        );
    }

    /// **`text` adds text with no token**: in a whole body it joins the text and the usage still
    /// counts one token; in a stream it is its own event with an empty `token_ids`; empty text
    /// sends nothing.
    #[test]
    fn text_without_a_token() {
        let none = StopStrings::none();
        let req = |stream| ReplyReq {
            rid: Some(b"r"),
            model: None,
            stream,
            include_usage: false,
            return_token_ids: true,
            stop: &none,
        };
        let (mut whole, mut out) = (
            Reply::new(req(false), b"m", vec![1, 2, 3], 1, 0),
            Vec::new(),
        );
        whole.token(5, b"ab", &mut out);
        whole.text(b"cd", &mut out);
        whole.text(b"", &mut out);
        whole.finish(OpenAiFinish::Length, UsageDetails::default(), &mut out);
        let body = String::from_utf8(out).expect("UTF-8");
        assert!(body.contains(r#""text":"abcd","token_ids":[5]"#), "{body}");
        assert!(body.contains(r#""completion_tokens":1"#), "{body}");
        let (mut stream, mut out) = (Reply::new(req(true), b"m", vec![1, 2, 3], 1, 0), Vec::new());
        stream.text(b"", &mut out);
        assert!(out.is_empty());
        stream.text(b"cd", &mut out);
        let event = String::from_utf8(out).expect("UTF-8");
        assert!(
            event.starts_with("data: ") && event.contains(r#""text":"cd","token_ids":[]"#),
            "{event}"
        );
    }
}
