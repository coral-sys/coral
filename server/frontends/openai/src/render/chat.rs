//! **Chat completion response bodies** in the OpenAI chat format, and [`ChatReply`], one request's
//! writer.
//!
//! The fields are those of the completion bodies where both formats have them, in vLLM's order:
//!
//! - Whole: one JSON body `{"id", "object":"chat.completion", "created", "model",
//!   "choices":[{"index":0, "message":{"role":"assistant","content"}, "token_ids"?, "logprobs",
//!   "finish_reason", "stop_reason"}], "prompt_token_ids"?, "usage":{"prompt_tokens",
//!   "completion_tokens", "total_tokens", "prompt_tokens_details"?,
//!   "completion_tokens_details"?}}`, under head `Json(Ok)`.
//! - Stream: under head `EventStream`, a first event whose delta carries only the role and empty
//!   content, as vLLM's first chunk does (with `"prompt_token_ids"`?); one event per token whose
//!   delta carries only its text (and whose choice its `"token_ids"`?); a final event with empty
//!   content and the finish; a usage event when asked for; then `data: [DONE]\n\n`. Each event's
//!   object is `chat.completion.chunk`.
//!
//! `token_ids` and `prompt_token_ids` appear only when the request set `return_token_ids`, in
//! vLLM's places: the prompt's ids (after the chat template) beside the choices, each token's ids
//! in its choice. The two `_details` of the usage appear only when the engine reports them
//! ([`crate::render::completion`]).
//!
//! The response id is `chatcmpl-<serial>`. As for a completion, the writer formats the tokens of
//! its request's own stream and the finish that [`crate::render::finish`] chose, and writes no HTTP
//! head.
use coral_frontend_traits::UsageDetails;

use crate::parse::stop::StopStrings;
use crate::render::completion::{push_event, push_ids, OpenAiFinish, ReplyMode, ReplyShape, DONE};
use crate::render::errors::Head;
use crate::render::json::{push_dec, push_esc};

/// **What a chat reply takes from its request** (the request parse fills it from the request's
/// keys).
#[derive(Clone, Copy, Debug)]
pub struct ChatReq<'a> {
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

/// **One chat request's body writer.** A streaming reply keeps only its token count; a whole one
/// keeps the text and ids for its one body. [`ChatReply::finish`] consumes the reply.
#[derive(Debug)]
pub struct ChatReply {
    shape: ReplyShape,
    return_ids: bool,
    /// The prompt's ids under `return_token_ids`, for the one body (a stream sends them in its
    /// first event).
    prompt_ids: Option<Vec<u32>>,
    text: Vec<u8>,
    ids: Vec<u32>,
    count: u64,
}

impl ChatReply {
    /// Opens the reply and appends its first bytes (the role event, when it streams) to `out`.
    /// `req` is what the reply takes from the request, `model` the served model's name, `prompt`
    /// the prompt's token ids (their count is the usage's `prompt_tokens`; the reply returns them
    /// under `return_token_ids`), `serial` numbers the response id, and `created` is when the
    /// request was admitted (seconds since the Unix epoch).
    pub fn new(
        req: ChatReq<'_>,
        model: &[u8],
        prompt: Vec<u32>,
        serial: u64,
        created: u64,
        out: &mut Vec<u8>,
    ) -> ChatReply {
        let shape = ReplyShape {
            id: format!("chatcmpl-{serial}").into_bytes(),
            created,
            model: req.model.unwrap_or(model).to_vec(),
            mode: ReplyMode::of(req.stream, req.include_usage),
            prompt_tokens: u64::try_from(prompt.len()).unwrap_or(u64::MAX),
            stops: req.stop.clone(),
        };
        let mut r = ChatReply {
            shape,
            return_ids: req.return_token_ids,
            prompt_ids: req.return_token_ids.then_some(prompt),
            text: Vec::new(),
            ids: Vec::new(),
            count: 0,
        };
        if r.shape.mode.streams() {
            let prompt = r.prompt_ids.take();
            push_event(out, |out| {
                r.push_head(out, true);
                out.extend_from_slice(
                    b"\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null}]",
                );
                if let Some(p) = &prompt {
                    push_ids(out, b"prompt_token_ids", p);
                }
                out.push(b'}');
            });
        }
        r
    }

    /// The head the transport writes before this reply's bytes.
    pub fn head(&self) -> Head {
        self.shape.mode.head()
    }

    /// `{"id":"<id>","object":"chat.completion","created":<created>,"model":"<model>` (`chunk`:
    /// `chat.completion.chunk`).
    fn push_head(&self, out: &mut Vec<u8>, chunk: bool) {
        out.extend_from_slice(b"{\"id\":\"");
        push_esc(out, &self.shape.id);
        out.extend_from_slice(if chunk {
            b"\",\"object\":\"chat.completion.chunk\",\"created\":"
        } else {
            b"\",\"object\":\"chat.completion\",\"created\":"
        });
        push_dec(out, self.shape.created.into());
        out.extend_from_slice(b",\"model\":\"");
        push_esc(out, &self.shape.model);
    }

    /// An event whose delta carries `text`, whose choice carries `ids` under `return_token_ids`,
    /// and whose finish is `f`'s (`null` while running, with no `stop_reason`).
    fn push_delta(&self, out: &mut Vec<u8>, text: &[u8], ids: &[u32], f: Option<OpenAiFinish>) {
        push_event(out, |out| {
            self.push_head(out, true);
            out.extend_from_slice(b"\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"");
            push_esc(out, text);
            out.extend_from_slice(b"\"}");
            if self.return_ids {
                push_ids(out, b"token_ids", ids);
            }
            out.extend_from_slice(b",\"logprobs\":null,\"finish_reason\":");
            match f {
                None => ReplyShape::push_finish_reason(out, None),
                Some(_) => self.shape.push_fin(out, f),
            }
            out.extend_from_slice(b"}]}");
        });
    }

    /// Appends token `id`, whose released text is `text`: its event when the reply streams, else
    /// kept for the one body.
    pub fn token(&mut self, id: u32, text: &[u8], out: &mut Vec<u8>) {
        if self.shape.mode.streams() {
            self.push_delta(out, text, &[id], None);
        } else {
            self.text.extend_from_slice(text);
            self.ids.push(id);
        }
        self.count = self.count.saturating_add(1);
    }

    /// Appends text that no new token brings (the held text a stream's end releases): its delta
    /// event when the reply streams, else kept for the one body. Nothing is sent for empty text;
    /// the token count does not change.
    pub fn text(&mut self, text: &[u8], out: &mut Vec<u8>) {
        if text.is_empty() {
            return;
        }
        if self.shape.mode.streams() {
            self.push_delta(out, text, &[], None);
        } else {
            self.text.extend_from_slice(text);
        }
    }

    /// **Ends the reply for reason `f`**: a stream's final event, its usage event when asked for,
    /// and `[DONE]`; or the one whole body, with every token's text (and ids) and the usage, which
    /// has `details` ([`ReplyShape::push_usage`]).
    pub fn finish(self, f: OpenAiFinish, details: UsageDetails, out: &mut Vec<u8>) {
        if self.shape.mode.streams() {
            self.push_delta(out, b"", &[], Some(f));
            if self.shape.mode == ReplyMode::StreamWithUsage {
                push_event(out, |out| {
                    self.push_head(out, true);
                    out.extend_from_slice(b"\",\"choices\":[]");
                    self.shape.push_usage(out, self.count, details);
                });
            }
            out.extend_from_slice(DONE);
        } else {
            self.push_head(out, false);
            out.extend_from_slice(
                b"\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"",
            );
            push_esc(out, &self.text);
            out.extend_from_slice(b"\"}");
            if self.return_ids {
                push_ids(out, b"token_ids", &self.ids);
            }
            out.extend_from_slice(b",\"logprobs\":null,\"finish_reason\":");
            self.shape.push_fin(out, Some(f));
            out.extend_from_slice(b"}]");
            if let Some(p) = &self.prompt_ids {
                push_ids(out, b"prompt_token_ids", p);
            }
            self.shape.push_usage(out, self.count, details);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::errors::Status;
    use coral_frontend_traits::ProposedTokens;

    /// The reply's head, then every byte it wrote for tokens `Hi` and `"!` and finish `f`.
    fn run(stream: bool, include_usage: bool, f: OpenAiFinish) -> (Head, String) {
        let stop = StopStrings::none();
        let req = ChatReq {
            model: None,
            stream,
            include_usage,
            return_token_ids: false,
            stop: &stop,
        };
        let mut out = Vec::new();
        let mut r = ChatReply::new(req, b"m", vec![1, 2, 3], 7, 1_700_000_000, &mut out);
        r.token(4, b"Hi", &mut out);
        r.token(5, b"\"!", &mut out);
        let head = r.head();
        r.finish(f, UsageDetails::default(), &mut out);
        (head, String::from_utf8(out).expect("UTF-8"))
    }

    const HEAD: &str = r#"data: {"id":"chatcmpl-7","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[{"index":0,"delta":"#;

    #[test]
    fn chat_bodies_are_vllms_shape() {
        let (head, whole) = run(false, false, OpenAiFinish::Eos);
        assert_eq!(head, Head::Json(Status::Ok));
        assert_eq!(
            whole,
            r#"{"id":"chatcmpl-7","object":"chat.completion","created":1700000000,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"Hi\"!"},"logprobs":null,"finish_reason":"stop","stop_reason":null}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#
        );
        let (head, stream) = run(true, false, OpenAiFinish::Eos);
        assert_eq!(head, Head::EventStream);
        let events: Vec<&str> = stream.split("\n\n").collect();
        assert_eq!(
            events,
            [
                format!(r#"{HEAD}{{"role":"assistant","content":""}},"logprobs":null,"finish_reason":null}}]}}"#)
                    .as_str(),
                format!(r#"{HEAD}{{"content":"Hi"}},"logprobs":null,"finish_reason":null}}]}}"#).as_str(),
                format!(r#"{HEAD}{{"content":"\"!"}},"logprobs":null,"finish_reason":null}}]}}"#).as_str(),
                format!(r#"{HEAD}{{"content":""}},"logprobs":null,"finish_reason":"stop","stop_reason":null}}]}}"#)
                    .as_str(),
                "data: [DONE]",
                "",
            ]
        );
    }

    #[test]
    fn a_stop_token_and_an_abort_finish() {
        let (_, whole) = run(false, false, OpenAiFinish::StopToken(2));
        assert!(
            whole.contains(r#""finish_reason":"stop","stop_reason":2}]"#),
            "{whole}"
        );
        let (_, stream) = run(true, false, OpenAiFinish::StopToken(2));
        assert!(
            stream.contains(
                r#"{"content":""},"logprobs":null,"finish_reason":"stop","stop_reason":2}]}"#
            ),
            "{stream}"
        );
        let (_, whole) = run(false, false, OpenAiFinish::Abort);
        assert!(
            whole.contains(
                r#""content":"Hi\"!"},"logprobs":null,"finish_reason":"abort","stop_reason":null}]"#
            ),
            "{whole}"
        );
        let (_, stream) = run(true, false, OpenAiFinish::Abort);
        let events: Vec<&str> = stream.split("\n\n").collect();
        assert_eq!(
            &events[3..],
            [
                format!(r#"{HEAD}{{"content":""}},"logprobs":null,"finish_reason":"abort","stop_reason":null}}]}}"#)
                    .as_str(),
                "data: [DONE]",
                ""
            ]
        );
    }

    /// **`return_token_ids` puts the ids in vLLM's places**: a whole body has each token's ids in
    /// its choice and the prompt's beside the choices; a stream has the prompt's on its first
    /// (role) event only and each token's in its event's choice. Without it neither appears (the
    /// tests above).
    #[test]
    fn return_token_ids_puts_the_prompt_and_token_ids_where_vllm_does() {
        let stop = StopStrings::none();
        let run_ids = |stream| {
            let req = ChatReq {
                model: None,
                stream,
                include_usage: false,
                return_token_ids: true,
                stop: &stop,
            };
            let mut out = Vec::new();
            let mut r = ChatReply::new(req, b"m", vec![1, 2, 3], 7, 1_700_000_000, &mut out);
            r.token(4, b"Hi", &mut out);
            r.token(5, b"!", &mut out);
            r.finish(OpenAiFinish::Length, UsageDetails::default(), &mut out);
            String::from_utf8(out).expect("UTF-8")
        };
        assert_eq!(
            run_ids(false),
            r#"{"id":"chatcmpl-7","object":"chat.completion","created":1700000000,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"Hi!"},"token_ids":[4,5],"logprobs":null,"finish_reason":"length","stop_reason":null}],"prompt_token_ids":[1,2,3],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#
        );
        let events: Vec<String> = run_ids(true).split("\n\n").map(str::to_owned).collect();
        assert_eq!(
            events,
            [
                format!(
                    r#"{HEAD}{{"role":"assistant","content":""}},"logprobs":null,"finish_reason":null}}],"prompt_token_ids":[1,2,3]}}"#
                ),
                format!(
                    r#"{HEAD}{{"content":"Hi"}},"token_ids":[4],"logprobs":null,"finish_reason":null}}]}}"#
                ),
                format!(
                    r#"{HEAD}{{"content":"!"}},"token_ids":[5],"logprobs":null,"finish_reason":null}}]}}"#
                ),
                format!(
                    r#"{HEAD}{{"content":""}},"token_ids":[],"logprobs":null,"finish_reason":"length","stop_reason":null}}]}}"#
                ),
                "data: [DONE]".to_owned(),
                String::new(),
            ]
        );
    }

    /// A stream with `include_usage` ends with a usage event before `[DONE]`; without it there is
    /// none.
    #[test]
    fn a_stream_with_include_usage_ends_with_a_usage_event() {
        let (_, with) = run(true, true, OpenAiFinish::Eos);
        let usage = r#"data: {"id":"chatcmpl-7","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#;
        assert!(
            with.ends_with(&format!("{usage}\n\ndata: [DONE]\n\n")),
            "{with}"
        );
        let (_, without) = run(true, false, OpenAiFinish::Eos);
        assert!(!without.contains(r#""choices":[]"#), "{without}");
    }

    /// A chat's usage has the prefix cache's count when the engine reports it: in a whole body with
    /// vLLM's two `null` keys, in a stream without them.
    #[test]
    fn a_chat_s_usage_says_what_the_cache_had() {
        let stop = StopStrings::none();
        let usage = |stream, cached| {
            let req = ChatReq {
                model: None,
                stream,
                include_usage: stream,
                return_token_ids: false,
                stop: &stop,
            };
            let mut out = Vec::new();
            let mut r = ChatReply::new(req, b"m", vec![1, 2, 3], 7, 1_700_000_000, &mut out);
            r.token(4, b"Hi", &mut out);
            r.finish(
                OpenAiFinish::Length,
                UsageDetails {
                    cached,
                    proposed_tokens: None,
                },
                &mut out,
            );
            let text = String::from_utf8(out).expect("UTF-8");
            text[text.find(r#""total_tokens""#).expect("a usage")..].to_string()
        };
        let whole = r#""total_tokens":4,"prompt_tokens_details":{"cached_tokens":2,"created_cache_tokens":null,"multimodal_tokens":null}}}"#;
        assert_eq!(
            (usage(false, Some(2)).as_str(), usage(false, None).as_str()),
            (whole, r#""total_tokens":4}}"#)
        );
        let last = "\"total_tokens\":4,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\ndata: [DONE]\n\n";
        assert_eq!(usage(true, Some(0)), last);
        // The draft tokens are reported in fields of their own.
        let req = ChatReq {
            model: None,
            stream: false,
            include_usage: false,
            return_token_ids: false,
            stop: &stop,
        };
        let mut out = Vec::new();
        let mut r = ChatReply::new(req, b"m", vec![1, 2, 3], 7, 1_700_000_000, &mut out);
        r.token(4, b"Hi", &mut out);
        let proposed_tokens = Some(ProposedTokens {
            kept: 5,
            refused: 2,
        });
        r.finish(
            OpenAiFinish::Length,
            UsageDetails {
                cached: None,
                proposed_tokens,
            },
            &mut out,
        );
        let whole = r#""total_tokens":4,"completion_tokens_details":{"accepted_prediction_tokens":5,"rejected_prediction_tokens":2}}}"#;
        assert!(String::from_utf8(out).expect("UTF-8").ends_with(whole));
    }

    /// **`text` adds text with no token**: a whole body joins it and still counts one token; a
    /// stream sends it as its own delta; empty text sends nothing.
    #[test]
    fn text_without_a_token() {
        let stop = StopStrings::none();
        let mut out = Vec::new();
        let mut whole = ChatReply::new(
            ChatReq {
                model: None,
                stream: false,
                include_usage: false,
                return_token_ids: false,
                stop: &stop,
            },
            b"m",
            vec![1, 2, 3],
            7,
            1_700_000_000,
            &mut out,
        );
        whole.token(4, b"Hi", &mut out);
        whole.text(b" there", &mut out);
        whole.finish(OpenAiFinish::Length, UsageDetails::default(), &mut out);
        let body = String::from_utf8(out).expect("UTF-8");
        assert!(
            body.contains(r#""content":"Hi there""#) && body.contains(r#""completion_tokens":1"#),
            "{body}"
        );
        let mut out = Vec::new();
        let mut stream = ChatReply::new(
            ChatReq {
                model: None,
                stream: true,
                include_usage: false,
                return_token_ids: false,
                stop: &stop,
            },
            b"m",
            vec![1, 2, 3],
            7,
            1_700_000_000,
            &mut out,
        );
        let opened = out.len();
        stream.text(b"", &mut out);
        assert_eq!(out.len(), opened);
        stream.text(b" there", &mut out);
        let events = String::from_utf8(out).expect("UTF-8");
        assert!(
            events[opened..].starts_with("data: ") && events[opened..].contains(r#"" there""#),
            "{events}"
        );
    }
}
