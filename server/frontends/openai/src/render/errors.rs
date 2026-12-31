//! **Whole responses and how the transport heads them**: the OpenAI error bodies (a whole response,
//! or one event that ends a started stream), and the `GET /health`, `GET /v1/models` and `GET
//! /metrics` bodies.
//!
//! The functions here write bodies only. Each that answers a request returns a [`Whole`]: the body
//! bytes and a [`Head`] naming the status and content type, which the transport maps to the status
//! line and headers (`Content-Length`, keep-alive and `Retry-After` are the transport's). The head
//! of a completion or chat reply comes from `crate::render::completion::ReplyMode::head`.
//!
//! An error body is OpenAI's:
//! `{"error":{"message":"...","type":"...","param":"<key>"|null,"code":<status>}}`. The type is
//! `invalid_request_error` below 500, `not_implemented` for 501, else `server_error`; `param` names
//! the request key a refusal is about. The message is escaped where it is written ([`push_esc`]),
//! so the JSON keeps one string and an event keeps one line whatever the message holds (a device
//! fault's quotes or newlines).
use coral_frontend_traits::{EngineCount, Health, Metrics};

use crate::parse::chat::ChatErr;
use crate::parse::gen::Unserved;
use crate::render::json::{push_dec, push_esc};

/// **A response's status**, as the transport writes it ([`Status::code`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// 200.
    Ok,
    /// 400: a malformed or refused request.
    BadRequest,
    /// 404: a path that is not served, or a model name other than the served one.
    NotFound,
    /// 405: a served path with another method.
    MethodNotAllowed,
    /// 413: a body over the configured cap, or a text too long for the memory that the server has
    /// for bodies.
    PayloadTooLarge,
    /// 500: the reply failed after the request was accepted: the engine faulted while it ran, or
    /// its stream gave a token or an end that cannot be right. Also a server task that did not
    /// finish.
    InternalError,
    /// 501: a route the served model does not offer (`POST /v1/embeddings`).
    NotImplemented,
    /// 503: the server cannot serve the request: it is shutting down, the engine failed before it
    /// took the request, or the engine gave the request up.
    Unavailable,
    /// 503 with `Retry-After`: the server or its engine has no room for the request now.
    Busy,
}

impl Status {
    /// The HTTP status code.
    pub fn code(self) -> u16 {
        match self {
            Status::Ok => 200,
            Status::BadRequest => 400,
            Status::NotFound => 404,
            Status::MethodNotAllowed => 405,
            Status::PayloadTooLarge => 413,
            Status::InternalError => 500,
            Status::NotImplemented => 501,
            Status::Unavailable | Status::Busy => 503,
        }
    }

    /// Whether the transport adds `Retry-After` (a busy refusal the client retries).
    pub fn retry_after(self) -> bool {
        self == Status::Busy
    }
}

/// **How the transport heads a response**: its status and content type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    /// `application/json` with this status.
    Json(Status),
    /// `200`, `text/event-stream` with `Cache-Control: no-cache`: a server-sent event stream.
    EventStream,
    /// `200`, `text/plain; version=0.0.4`: the Prometheus text format.
    Prometheus,
}

/// **A whole response**: its head and its whole body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Whole {
    /// The status and content type.
    pub head: Head,
    /// The body.
    pub body: Vec<u8>,
}

/// Appends the OpenAI error JSON for `status`, `message` and the request key `param` (`None`:
/// `null`).
fn push_error(out: &mut Vec<u8>, status: Status, message: &str, param: Option<&str>) {
    let code = status.code();
    let kind: &[u8] = match code {
        0..=499 => b"invalid_request_error",
        501 => b"not_implemented",
        _ => b"server_error",
    };
    out.extend_from_slice(br#"{"error":{"message":""#);
    push_esc(out, message.as_bytes());
    out.extend_from_slice(br#"","type":""#);
    out.extend_from_slice(kind);
    out.extend_from_slice(br#"","param":"#);
    match param {
        Some(p) => {
            out.push(b'"');
            push_esc(out, p.as_bytes());
            out.push(b'"');
        }
        None => out.extend_from_slice(b"null"),
    }
    out.extend_from_slice(br#","code":"#);
    push_dec(out, code.into());
    out.extend_from_slice(b"}}");
}

/// **The whole error response** with status `status`, carrying `message` and naming request key
/// `param`.
pub fn error(status: Status, message: &str, param: Option<&str>) -> Whole {
    let mut body = Vec::new();
    push_error(&mut body, status, message, param);
    Whole {
        head: Head::Json(status),
        body,
    }
}

/// **The events that end a started stream with an error**: one server-sent event carrying the error
/// JSON for `status` and `message` (no key named), then `data: [DONE]`.
pub fn push_error_event(out: &mut Vec<u8>, status: Status, message: &str) {
    out.extend_from_slice(b"data: ");
    push_error(out, status, message, None);
    out.extend_from_slice(b"\n\ndata: [DONE]\n\n");
}

/// The message a status carries when the server names no reason of its own.
fn plain_message(status: Status) -> &'static str {
    match status {
        Status::Ok => "ok",
        Status::BadRequest => "bad request",
        Status::NotFound => "not found",
        Status::MethodNotAllowed => "method not allowed",
        Status::PayloadTooLarge => "request too large",
        Status::InternalError => "internal server error",
        Status::NotImplemented => "not implemented",
        Status::Unavailable => "the server cannot serve the request",
        Status::Busy => "the server is busy; retry",
    }
}

/// **The whole error response for `status`** with its plain message and no key named (a route
/// refusal, a malformed body, a busy or unavailable server).
pub fn plain(status: Status) -> Whole {
    error(status, plain_message(status), None)
}

/// What a client is told whose request the server has no room for now, beside [`Status::Busy`].
pub const BUSY: &str = "the server is busy; try again";

/// The request key a refused value is under, and the message naming it.
fn unserved_text(u: Unserved) -> (&'static str, &'static str) {
    match u {
        Unserved::PresencePenalty => ("presence_penalty", "presence_penalty: only 0 is served"),
        Unserved::FrequencyPenalty => ("frequency_penalty", "frequency_penalty: only 0 is served"),
        Unserved::RepetitionPenalty => {
            ("repetition_penalty", "repetition_penalty: only 1 is served")
        }
        Unserved::StreamOption => (
            "stream_options",
            "stream_options: only include_usage is served",
        ),
        Unserved::StreamOptionsWhole => (
            "stream_options",
            "stream_options: only allowed when stream is true",
        ),
        Unserved::N => ("n", "n: only 1 is served"),
        Unserved::Logprobs => ("logprobs", "logprobs: not served"),
        Unserved::TopLogprobs => ("top_logprobs", "top_logprobs: only 0 is served"),
        Unserved::Echo => ("echo", "echo: only false is served"),
        Unserved::BestOf => ("best_of", "best_of: only 1 is served"),
        Unserved::Suffix => ("suffix", "suffix: only an empty suffix is served"),
        Unserved::Prompts => ("prompt", "prompt: only one prompt per request is served"),
    }
}

/// **The 400 refusing an unserved value** of a completion or chat key, naming the key.
pub fn unserved(u: Unserved) -> Whole {
    let (param, message) = unserved_text(u);
    error(Status::BadRequest, message, Some(param))
}

/// **The 400 refusing a chat body**, naming the key where the refusal has one.
pub fn chat_refused(e: ChatErr) -> Whole {
    let (param, message) = match e {
        ChatErr::Body => (None, "malformed chat request"),
        ChatErr::Role => (
            Some("messages"),
            "message role must be system, developer, user, assistant or tool",
        ),
        ChatErr::PartType => (
            Some("messages"),
            "content part type must be text or image_url",
        ),
        ChatErr::Detail => (
            Some("messages"),
            "image_url.detail must be auto, low or high",
        ),
        ChatErr::Tools => (
            Some("tools"),
            "tools: tool calling is not served by this server",
        ),
        ChatErr::Effort => (
            Some("reasoning_effort"),
            "reasoning_effort must be none, minimal, low, medium, high, xhigh or max",
        ),
        ChatErr::ResponseFormat => (
            Some("response_format"),
            "response_format: structured (JSON) output is not served by this server",
        ),
        ChatErr::Unserved(u) => return unserved(u),
    };
    error(Status::BadRequest, message, param)
}

/// **The 400 refusing a chat with an image content part**: the served model takes no image input.
pub fn no_image_input() -> Whole {
    error(
        Status::BadRequest,
        "this model takes no image input",
        Some("messages"),
    )
}

/// **The 501 answering `POST /v1/embeddings`**: the served model declares no embedding output.
pub fn embeddings_not_served() -> Whole {
    error(
        Status::NotImplemented,
        "the served model declares no embedding output",
        None,
    )
}

/// **`GET /health`**: `200` with `{"status":"ok"}` while the engine admits requests, else `503`, so
/// that a load balancer sends it none: with `{"status":"draining"}` once it was told to stop, and
/// with `{"status":"faulted"}` once it failed, as vLLM answers 503 when its engine is dead. On an
/// `untested_driver` each body also names it and says that it is outside the tested guarantee.
pub fn health(health: Health, untested_driver: Option<&str>) -> Whole {
    let (status, word) = match health {
        Health::Serving => (Status::Ok, "ok"),
        Health::Draining => (Status::Unavailable, "draining"),
        Health::Failed => (Status::Unavailable, "faulted"),
    };
    let mut body = format!(r#"{{"status":"{word}""#).into_bytes();
    if let Some(version) = untested_driver {
        body.extend_from_slice(br#","driver":""#);
        push_esc(&mut body, version.as_bytes());
        body.extend_from_slice(br#"","warning":"untested driver, outside the tested guarantee""#);
    }
    body.push(b'}');
    Whole {
        head: Head::Json(status),
        body,
    }
}

/// **`GET /v1/models`** for the served model `model`, owned by `owner`, `created` seconds after the
/// Unix epoch: OpenAI's list with one entry,
/// `{"object":"list","data":[{"id":"<model>","object":"model","created":<created>,"owned_by":"<owner>"}]}`,
/// the name and the owner JSON-escaped so a client reads back exactly what was set.
pub fn models(model: &[u8], owner: &[u8], created: u64) -> Whole {
    let mut body = br#"{"object":"list","data":[{"id":""#.to_vec();
    push_esc(&mut body, model);
    body.extend_from_slice(br#"","object":"model","created":"#);
    push_dec(&mut body, created.into());
    body.extend_from_slice(br#","owned_by":""#);
    push_esc(&mut body, owner);
    body.extend_from_slice(br#""}]}"#);
    Whole {
        head: Head::Json(Status::Ok),
        body,
    }
}

/// The engine's counters that vLLM has too: the engine's name, vLLM's name, and vLLM's help text.
const AS_VLLM: [(&str, &str, &str); 4] = [
    (
        "draft_steps",
        "vllm:spec_decode_num_drafts_total",
        "Number of spec decoding drafts.",
    ),
    (
        "draft_tokens_submitted",
        "vllm:spec_decode_num_draft_tokens_total",
        "Number of draft tokens.",
    ),
    (
        "draft_tokens_accepted",
        "vllm:spec_decode_num_accepted_tokens_total",
        "Number of accepted tokens.",
    ),
    (
        "draft_tokens_accepted_at",
        "vllm:spec_decode_num_accepted_tokens_per_pos_total",
        "Accepted tokens per draft position.",
    ),
];

/// **`GET /metrics`**: `200` with Prometheus text, each line labeled with `model_name` as in vLLM.
/// First come `m`'s two numbers under vLLM's names, `vllm:num_requests_running` and
/// `vllm:num_requests_waiting`, then the engine's own `counts`. A count that vLLM has too gets
/// vLLM's name (`AS_VLLM`), any other `coral:` and its own. One that has a reason
/// ([`EngineCount::why`]) shows it under the label [`EngineCount::label`].
pub fn metrics(model: &[u8], m: &Metrics, counts: &[EngineCount]) -> Whole {
    let mut body = Vec::new();
    let gauges = [
        (
            "vllm:num_requests_running",
            "Number of requests in model execution batches.",
            m.running,
        ),
        (
            "vllm:num_requests_waiting",
            "Number of requests waiting to be processed.",
            m.waiting,
        ),
    ];
    let named = |c: &EngineCount| match AS_VLLM.iter().find(|(ours, ..)| *ours == c.name) {
        Some((_, name, help)) => (name.to_string(), *help),
        None => (format!("coral:{}", c.name), c.help),
    };
    let gauges = gauges
        .map(|(name, help, value)| (name.to_string(), help, None, value))
        .into_iter();
    let more = counts.iter().map(|c| {
        let (name, help) = named(c);
        (
            name,
            help,
            c.why.as_deref().map(|why| (c.label, why)),
            c.value,
        )
    });
    let mut last = String::new();
    for (name, help, why, value) in gauges.chain(more) {
        // Counts of one name follow each other, so the name is explained once.
        if name != last {
            let kind = if name.ends_with("_total") {
                "counter"
            } else {
                "gauge"
            };
            body.extend_from_slice(
                format!("# HELP {name} {help}\n# TYPE {name} {kind}\n").as_bytes(),
            );
        }
        body.extend_from_slice(name.as_bytes());
        body.extend_from_slice(b"{model_name=\"");
        push_label(&mut body, model);
        if let Some((label, why)) = why {
            body.extend_from_slice(format!("\",{label}=\"").as_bytes());
            push_label(&mut body, why.as_bytes());
        }
        body.extend_from_slice(b"\"} ");
        push_dec(&mut body, value.into());
        body.push(b'\n');
        last = name;
    }
    Whole {
        head: Head::Prometheus,
        body,
    }
}

/// Appends `v` as a Prometheus label value: backslash, double quote and newline escaped, as the
/// text format asks.
fn push_label(out: &mut Vec<u8>, v: &[u8]) {
    for &b in v {
        match b {
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'"' => out.extend_from_slice(b"\\\""),
            b'\n' => out.extend_from_slice(b"\\n"),
            _ => out.push(b),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(b: &[u8]) -> &str {
        core::str::from_utf8(b).expect("UTF-8")
    }

    #[test]
    fn status_codes_and_retry_after() {
        let all = [
            (Status::Ok, 200),
            (Status::BadRequest, 400),
            (Status::NotFound, 404),
            (Status::MethodNotAllowed, 405),
            (Status::PayloadTooLarge, 413),
            (Status::InternalError, 500),
            (Status::NotImplemented, 501),
            (Status::Unavailable, 503),
            (Status::Busy, 503),
        ];
        for (s, code) in all {
            assert_eq!(s.code(), code, "{s:?}");
            assert_eq!(s.retry_after(), s == Status::Busy, "{s:?}");
        }
    }

    /// A message holding a quote, a backslash and a newline is escaped where it is written: the
    /// whole error keeps one JSON string, and the error event keeps one line, then `[DONE]`.
    #[test]
    fn errors_are_openai_json_escaped_and_typed() {
        let msg = "the engine failed the request: Fault(\"bad\\path\nline\")";
        let w = error(Status::Unavailable, msg, None);
        assert_eq!(w.head, Head::Json(Status::Unavailable));
        assert_eq!(
            text(&w.body),
            r#"{"error":{"message":"the engine failed the request: Fault(\"bad\\path\u000aline\")","type":"server_error","param":null,"code":503}}"#
        );
        let w = error(Status::BadRequest, "x", Some("max_tokens"));
        assert_eq!(
            text(&w.body),
            r#"{"error":{"message":"x","type":"invalid_request_error","param":"max_tokens","code":400}}"#
        );
        assert!(text(&embeddings_not_served().body)
            .contains(r#""type":"not_implemented","param":null,"code":501"#));
        let mut ev = Vec::new();
        push_error_event(&mut ev, Status::Unavailable, msg);
        let ev = text(&ev);
        assert_eq!(
            ev.lines().filter(|l| l.starts_with("data: ")).count(),
            2,
            "one error line, then [DONE]: {ev}"
        );
        assert!(
            ev.starts_with(r#"data: {"error":{"message":"the engine failed"#),
            "{ev}"
        );
        assert!(ev.ends_with("\n\ndata: [DONE]\n\n"), "{ev}");
    }

    /// Every plain refusal is JSON under its own status and code, typed by its class.
    #[test]
    fn plain_refusals_carry_their_status() {
        for s in [
            Status::BadRequest,
            Status::NotFound,
            Status::MethodNotAllowed,
            Status::PayloadTooLarge,
            Status::InternalError,
            Status::NotImplemented,
            Status::Unavailable,
            Status::Busy,
        ] {
            let w = plain(s);
            assert_eq!(w.head, Head::Json(s));
            let body = text(&w.body);
            assert!(
                body.contains(&format!(r#""code":{}}}}}"#, s.code())),
                "{body}"
            );
            assert!(body.contains(r#""param":null"#), "{body}");
        }
    }

    /// A refused value is a 400 naming its key, both in `param` and in the message; a chat body's
    /// unserved key is the same refusal. Negative control: a malformed chat body names no key.
    #[test]
    fn refusals_name_their_key() {
        let w = unserved(Unserved::N);
        assert_eq!(w.head, Head::Json(Status::BadRequest));
        assert_eq!(
            text(&w.body),
            r#"{"error":{"message":"n: only 1 is served","type":"invalid_request_error","param":"n","code":400}}"#
        );
        assert_eq!(
            chat_refused(ChatErr::Unserved(Unserved::Echo)),
            unserved(Unserved::Echo)
        );
        assert!(text(&chat_refused(ChatErr::Tools).body).contains(r#""param":"tools""#));
        assert!(text(&chat_refused(ChatErr::Body).body).contains(r#""param":null"#));
        assert!(text(&chat_refused(ChatErr::Effort).body).contains(r#""param":"reasoning_effort""#));
        assert!(
            text(&no_image_input().body).contains(r#""message":"this model takes no image input""#)
        );
    }

    #[test]
    fn health_models_and_metrics_bodies() {
        for (is, status, body) in [
            (Health::Serving, Status::Ok, r#"{"status":"ok"}"#),
            (
                Health::Draining,
                Status::Unavailable,
                r#"{"status":"draining"}"#,
            ),
            (
                Health::Failed,
                Status::Unavailable,
                r#"{"status":"faulted"}"#,
            ),
        ] {
            let said = health(is, None);
            assert_eq!((said.head, text(&said.body)), (Head::Json(status), body));
            let on = health(is, Some("595.45.04"));
            let end = r#","driver":"595.45.04","warning":"untested driver, outside the tested guarantee"}"#;
            let more = body.trim_end_matches('}').to_string() + end;
            assert_eq!((on.head, text(&on.body)), (Head::Json(status), &*more));
        }
        let m = models(b"org/m\"x\\y", b"coral", 1_700_000_000);
        assert_eq!(m.head, Head::Json(Status::Ok));
        assert_eq!(
            text(&m.body),
            r#"{"object":"list","data":[{"id":"org/m\"x\\y","object":"model","created":1700000000,"owned_by":"coral"}]}"#
        );
        let t = models(b"m", b"test build: \"x\"", 1);
        assert_eq!(
            text(&t.body),
            r#"{"object":"list","data":[{"id":"m","object":"model","created":1,"owned_by":"test build: \"x\""}]}"#
        );
        let refused = |why: &str, value| EngineCount {
            name: "records_refused",
            help: "Records, by the reason.",
            label: "why",
            why: Some(why.into()),
            value,
        };
        let at = |place: &str, value| EngineCount {
            name: "draft_tokens_accepted_at",
            help: "Kept.",
            label: "position",
            why: Some(place.into()),
            value,
        };
        let counts = [
            refused("CellTaken", 3),
            refused("Full", 1),
            at("0", 9),
            at("1", 4),
        ];
        let p = metrics(
            b"org/m\"x\\y",
            &Metrics {
                running: 2,
                waiting: 0,
            },
            &counts,
        );
        assert_eq!(p.head, Head::Prometheus);
        assert_eq!(
            text(&p.body),
            concat!(
                "# HELP vllm:num_requests_running Number of requests in model execution batches.\n",
                "# TYPE vllm:num_requests_running gauge\n",
                "vllm:num_requests_running{model_name=\"org/m\\\"x\\\\y\"} 2\n",
                "# HELP vllm:num_requests_waiting Number of requests waiting to be processed.\n",
                "# TYPE vllm:num_requests_waiting gauge\n",
                "vllm:num_requests_waiting{model_name=\"org/m\\\"x\\\\y\"} 0\n",
                "# HELP coral:records_refused Records, by the reason.\n",
                "# TYPE coral:records_refused gauge\n",
                "coral:records_refused{model_name=\"org/m\\\"x\\\\y\",why=\"CellTaken\"} 3\n",
                "coral:records_refused{model_name=\"org/m\\\"x\\\\y\",why=\"Full\"} 1\n",
                "# HELP vllm:spec_decode_num_accepted_tokens_per_pos_total Accepted tokens per draft position.\n",
                "# TYPE vllm:spec_decode_num_accepted_tokens_per_pos_total counter\n",
                "vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name=\"org/m\\\"x\\\\y\",position=\"0\"} 9\n",
                "vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name=\"org/m\\\"x\\\\y\",position=\"1\"} 4\n",
            )
        );
    }
}
