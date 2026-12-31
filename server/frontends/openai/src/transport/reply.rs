//! **One request's reply, driven by its engine stream** ([`ReplyStream`]): each item the stream
//! yields becomes the reply's next bytes. No I/O here; the transport polls the stream and sends the
//! bytes.
//!
//! - Only settled tokens are rendered, in the order of their places: a token that the engine may
//!   still replace waits until a chunk settles its place. A later chunk that changes a settled
//!   token is an engine error, whether that token still waits or was rendered already. The same
//!   token sent again at a rendered place is skipped. The last [`KEPT_TOKENS`] rendered tokens are
//!   kept for this comparison; a token sent again further back cannot be compared, and is an engine
//!   error too.
//! - Each rendered token must be in the model's vocabulary ([`deliverable`]); one the tokenizer
//!   does not know has empty text. Its text (left out for a stop token, unless
//!   `include_stop_str_in_output`) goes through the UTF-8 hold-back ([`Utf8Hold`]) and then the
//!   stop-string render ([`StopRender`]); what they release is the token's text in the reply.
//! - A stop string completed while tokens arrive finishes the reply at once: the transport calls
//!   `stop(k)` and reads nothing more ([`ReplyStep::Stop`]).
//! - At the stream's end the held text is released and the finish rule ([`outcome`]) decides the
//!   finish or the error. A streaming reply sends an error as an event after what it already sent;
//!   a whole reply has sent nothing, so the transport answers with a whole error response instead
//!   ([`ReplyStep::Failed`]).

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use coral_frontend_traits::UsageDetails;
use coral_runtime_requests::{tensor, ChunkWire, EndWire, StreamItemWire, TensorDataWire};

use crate::admit::ServedModel;
use crate::parse::stop::StopStrings;
use crate::render::chat::ChatReply;
use crate::render::completion::{OpenAiFinish, Reply};
use crate::render::errors::{push_error_event, Status, BUSY};
use crate::render::finish::{deliverable, outcome, EndFacts, ReplyEnd};
use crate::render::utf8::Utf8Hold;
use crate::stop_text::StopRender;
use crate::text::Lead;

/// **How many rendered tokens a reply keeps**, to compare a settled token that the engine sends
/// again: 16 KiB a stream, however long the response. An engine sends a token again within the
/// block of places it is working on.
pub const KEPT_TOKENS: usize = 4096;

/// The body writer of a completion or a chat reply.
#[derive(Debug)]
pub enum Writer {
    /// A completion reply.
    Completion(Reply),
    /// A chat reply.
    Chat(ChatReply),
}

impl Writer {
    fn token(&mut self, id: u32, text: &[u8], out: &mut Vec<u8>) {
        match self {
            Writer::Completion(r) => r.token(id, text, out),
            Writer::Chat(r) => r.token(id, text, out),
        }
    }

    fn text(&mut self, text: &[u8], out: &mut Vec<u8>) {
        match self {
            Writer::Completion(r) => r.text(text, out),
            Writer::Chat(r) => r.text(text, out),
        }
    }

    fn finish(self, f: OpenAiFinish, details: UsageDetails, out: &mut Vec<u8>) {
        match self {
            Writer::Completion(r) => r.finish(f, details, out),
            Writer::Chat(r) => r.finish(f, details, out),
        }
    }
}

/// **What the transport does after an item.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplyStep {
    /// Keep reading the stream.
    More,
    /// The reply finished on stop string `k`: call `stop(k)` on the stream and read nothing more.
    Stop(u32),
    /// The reply is over (finished, or ended by an error event): drop the stream.
    Over,
    /// A whole reply failed before sending anything: answer with this error instead.
    Failed(Status, &'static str),
}

/// What the request asked for that the reply needs (the request itself went to
/// `EngineClient::submit`).
#[derive(Debug)]
pub struct Asked {
    /// The stop token ids.
    pub stop: Vec<u32>,
    /// The token budget.
    pub max_new: u32,
    /// `ignore_eos`.
    pub ignore_eos: bool,
    /// `include_stop_str_in_output`.
    pub include_stop: bool,
}

/// **One request's reply in progress.**
#[derive(Debug)]
pub struct ReplyStream {
    served: Arc<ServedModel>,
    writer: Option<Writer>,
    streams: bool,
    asked: Asked,
    /// What the tokenizer's decoder still drops at the start of the text.
    lead: Lead,
    utf8: Utf8Hold,
    stops: StopRender,
    /// Tokens received and not yet rendered, by place, with whether each is settled.
    tokens: BTreeMap<u64, (u32, bool)>,
    /// The next place to render.
    next: u64,
    /// The last tokens rendered, at most [`KEPT_TOKENS`], ending with the one at place `next - 1`.
    /// A token that a later chunk sends for one of these places is compared with them.
    rendered: VecDeque<u32>,
    count: u32,
    last: Option<u32>,
}

impl ReplyStream {
    /// The reply `writer` (`streams`: it sends events as it goes) to a request that asked `asked`
    /// with stop strings `stop_strings`; `lead`: what the tokenizer's decoder still drops after the
    /// prompt.
    pub fn new(
        served: Arc<ServedModel>,
        writer: Writer,
        streams: bool,
        stop_strings: &StopStrings,
        asked: Asked,
        lead: Lead,
    ) -> Self {
        let stops = StopRender::new(&stop_strings.strings, asked.include_stop);
        ReplyStream {
            served,
            writer: Some(writer),
            streams,
            asked,
            lead,
            utf8: Utf8Hold::default(),
            stops,
            tokens: BTreeMap::new(),
            next: 0,
            rendered: VecDeque::new(),
            count: 0,
            last: None,
        }
    }

    /// **Takes the stream's next item**, appending the bytes to send to `out`. `said` gives what
    /// the stream says beside its tokens so far, for the usage. It is called once, when the reply
    /// finishes, and not for a reply that ends in an error.
    pub fn item(
        &mut self,
        item: StreamItemWire,
        said: &dyn Fn() -> UsageDetails,
        out: &mut Vec<u8>,
    ) -> ReplyStep {
        if self.writer.is_none() {
            return ReplyStep::Over;
        }
        match item {
            StreamItemWire::Chunk(c) => self.chunk(c, said, out),
            StreamItemWire::End(end) => self.end(end, said, out),
        }
    }

    fn chunk(
        &mut self,
        c: ChunkWire,
        said: &dyn Fn() -> UsageDetails,
        out: &mut Vec<u8>,
    ) -> ReplyStep {
        let Some(tokens) = token_ids(&c.data) else {
            return self.fail(
                Status::InternalError,
                "the engine sent output that is not one token per place",
                out,
            );
        };
        for (k, w) in tokens.into_iter().enumerate() {
            let Some(place) = u64::try_from(k).ok().and_then(|k| c.at.checked_add(k)) else {
                return self.fail(
                    Status::InternalError,
                    "the engine sent a token past the last output place",
                    out,
                );
            };
            if place < self.next {
                match self.rendered_at(place) {
                    Some(old) if old == w => continue,
                    Some(_) => {
                        return self.fail(
                            Status::InternalError,
                            "the engine changed a settled token",
                            out,
                        )
                    }
                    None => {
                        let message =
                            "the engine sent a settled token again too late to compare it";
                        return self.fail(Status::InternalError, message, out);
                    }
                }
            }
            match self.tokens.get(&place) {
                Some(&(old, true)) if old != w => {
                    return self.fail(
                        Status::InternalError,
                        "the engine changed a settled token",
                        out,
                    );
                }
                Some(&(_, true)) => {}
                _ => {
                    self.tokens.insert(place, (w, c.settled));
                }
            }
        }
        while let Some(&(w, true)) = self.tokens.get(&self.next) {
            self.tokens.remove(&self.next);
            self.next = self.next.saturating_add(1);
            if self.rendered.len() >= KEPT_TOKENS {
                self.rendered.pop_front();
            }
            self.rendered.push_back(w);
            let step = self.token(w, said, out);
            if step != ReplyStep::More {
                return step;
            }
        }
        ReplyStep::More
    }

    /// The token rendered at `place`, if it is one of the last [`KEPT_TOKENS`].
    fn rendered_at(&self, place: u64) -> Option<u32> {
        let back = usize::try_from(self.next.checked_sub(place)?).ok()?;
        self.rendered
            .get(self.rendered.len().checked_sub(back)?)
            .copied()
    }

    fn token(&mut self, id: u32, said: &dyn Fn() -> UsageDetails, out: &mut Vec<u8>) -> ReplyStep {
        if !deliverable(&self.served, id) {
            return self.fail(
                Status::InternalError,
                "the engine delivered a token past the model's vocabulary",
                out,
            );
        }
        self.count = self.count.saturating_add(1);
        self.last = Some(id);
        let mut piece = Vec::new();
        if !self.asked.stop.contains(&id) || self.asked.include_stop {
            if let Some(t) = self.served.tokenizer() {
                t.push_next(id, &mut self.lead, &mut piece);
            }
        }
        let mut chars = Vec::new();
        self.utf8.push(&piece, &mut chars);
        let mut released = Vec::new();
        let hit = if self.stops.is_ended() {
            None
        } else {
            self.stops.step(&chars, false, &mut released)
        };
        let Some(writer) = self.writer.as_mut() else {
            return ReplyStep::Over;
        };
        writer.token(id, &released, out);
        match hit.and_then(|k| u32::try_from(k).ok()) {
            Some(k) => {
                if let Some(w) = self.writer.take() {
                    // A decode step gives one token and the accepted draft tokens after it. The
                    // step's tokens that are still waiting come after the end of the answer, so
                    // they do not count as accepted.
                    let behind = self.tokens.values().filter(|(_, settled)| *settled).count();
                    let behind = u64::try_from(behind).unwrap_or(u64::MAX);
                    let UsageDetails {
                        cached,
                        proposed_tokens,
                    } = said();
                    let details = UsageDetails {
                        cached,
                        proposed_tokens: proposed_tokens.map(|g| g.without_last(behind)),
                    };
                    w.finish(OpenAiFinish::StopString(k), details, out);
                }
                ReplyStep::Stop(k)
            }
            None => ReplyStep::More,
        }
    }

    fn end(
        &mut self,
        end: EndWire,
        said: &dyn Fn() -> UsageDetails,
        out: &mut Vec<u8>,
    ) -> ReplyStep {
        let mut chars = Vec::new();
        self.utf8.finish(&mut chars);
        let mut tail = Vec::new();
        let held = if self.stops.is_ended() {
            None
        } else {
            self.stops.step(&chars, true, &mut tail)
        };
        let held_stop = held.and_then(|k| u32::try_from(k).ok());
        let d = EndFacts {
            count: self.count,
            last: self.last,
            held_stop,
        };
        let a = &self.asked;
        match outcome(&self.served, &a.stop, a.max_new, a.ignore_eos, end, d) {
            ReplyEnd::Finish(f) => {
                if let Some(mut w) = self.writer.take() {
                    w.text(&tail, out);
                    w.finish(f, said(), out);
                }
                ReplyStep::Over
            }
            ReplyEnd::Forged => {
                let message = "the engine ended the request for no reason its stream shows";
                self.fail_after(&tail, Status::InternalError, message, out)
            }
            ReplyEnd::Unavailable(message) => {
                self.fail_after(&tail, Status::Unavailable, message, out)
            }
            ReplyEnd::Busy => self.fail(Status::Busy, BUSY, out),
            ReplyEnd::Faulted(message) => {
                self.fail_after(&tail, Status::InternalError, message, out)
            }
        }
    }

    /// Ends the reply with an error, after the released `tail`.
    fn fail_after(
        &mut self,
        tail: &[u8],
        status: Status,
        message: &'static str,
        out: &mut Vec<u8>,
    ) -> ReplyStep {
        if let Some(w) = self.writer.as_mut() {
            w.text(tail, out);
        }
        self.fail(status, message, out)
    }

    /// Ends the reply with an error: an event when it streams, else a whole error response.
    fn fail(&mut self, status: Status, message: &'static str, out: &mut Vec<u8>) -> ReplyStep {
        self.writer = None;
        if self.streams {
            push_error_event(out, status, message);
            ReplyStep::Over
        } else {
            ReplyStep::Failed(status, message)
        }
    }
}

/// A token chunk's tokens: an integer tensor with one token a place, each a `u32`; `None` for
/// anything else.
fn token_ids(data: &TensorDataWire) -> Option<Vec<u32>> {
    let tokens = tensor::words(data)?;
    let places = data.shape.first().copied().unwrap_or(1);
    if u64::try_from(tokens.len()).ok()? != places {
        return None;
    }
    tokens.map(|w| u32::try_from(w).ok()).collect()
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::admit::served::tests::{config, info, RULE, TOKENIZER, TOKENIZER_CONFIG};
    use crate::admit::TextFiles;
    use crate::render::completion::ReplyReq;
    use crate::byte_strings::ByteStrings;

    fn served() -> Arc<ServedModel> {
        let files = TextFiles {
            tokenizer: Some(TOKENIZER.as_bytes().to_vec()),
            tokenizer_config: Some(TOKENIZER_CONFIG.as_bytes().to_vec()),
            config: config(100, r#"{"eos_token_id":[2]}"#),
            ..TextFiles::default()
        };
        Arc::new(ServedModel::load(&info(), &files, RULE).expect("loads"))
    }

    /// A completion reply (streaming or whole) with stop strings `stops`, stop set {2}, budget
    /// `max_new`.
    pub(in crate::transport) fn reply(stream: bool, stops: &[&[u8]], max_new: u32) -> ReplyStream {
        let stops = StopStrings {
            strings: stops.iter().copied().collect::<ByteStrings>(),
        };
        let req = ReplyReq {
            rid: Some(b"r"),
            model: None,
            stream,
            include_usage: false,
            return_token_ids: true,
            stop: &stops,
        };
        let writer = Writer::Completion(Reply::new(req, b"m", vec![7], 1, 0));
        let asked = Asked {
            stop: vec![2],
            max_new,
            ignore_eos: false,
            include_stop: false,
        };
        ReplyStream::new(served(), writer, stream, &stops, asked, Lead::Kept)
    }

    fn chunk(at: u32, tokens: &[u32], settled: bool) -> StreamItemWire {
        StreamItemWire::Chunk(ChunkWire {
            at: at.into(),
            data: tensor::of_u32s(tokens),
            settled,
        })
    }

    /// Feeds `items`, returning each step and all bytes.
    fn feed(r: &mut ReplyStream, items: Vec<StreamItemWire>) -> (Vec<ReplyStep>, String) {
        let mut out = Vec::new();
        let steps = items
            .into_iter()
            .map(|i| r.item(i, &UsageDetails::default, &mut out))
            .collect();
        (steps, String::from_utf8(out).expect("UTF-8"))
    }

    /// **A whole reply renders settled tokens in place order and finishes as the finish rule
    /// says**: `hello world` then the end token 2, whose text is left out; `stop`/`null`.
    #[test]
    fn a_whole_reply_renders_settled_tokens() {
        let mut r = reply(false, &[], 8);
        let (steps, body) = feed(
            &mut r,
            vec![
                chunk(0, &[0], true),
                chunk(1, &[1, 2], true),
                StreamItemWire::End(EndWire::Done),
            ],
        );
        assert_eq!(steps, [ReplyStep::More, ReplyStep::More, ReplyStep::Over]);
        assert!(
            body.contains(r#""text":"helloworld","token_ids":[0,1,2],"prompt_token_ids":[7],"logprobs":null,"finish_reason":"stop","stop_reason":null"#),
            "{body}"
        );
    }

    /// **An unsettled token waits and a later chunk may replace it; a settled token waiting behind
    /// it may not change.**
    #[test]
    fn unsettled_tokens_wait_and_settled_tokens_stay() {
        let mut r = reply(false, &[], 2);
        let items = vec![
            chunk(0, &[1, 1], false),
            chunk(0, &[0], true),
            chunk(1, &[1], true),
            StreamItemWire::End(EndWire::Done),
        ];
        let (_, body) = feed(&mut r, items);
        assert!(
            body.contains(r#""text":"helloworld","token_ids":[0,1],"prompt_token_ids":[7],"logprobs":null,"finish_reason":"length""#),
            "{body}"
        );
        let mut r = reply(true, &[], 4);
        let (steps, events) = feed(
            &mut r,
            vec![
                chunk(0, &[1], false),
                chunk(1, &[0], true),
                chunk(1, &[1], true),
            ],
        );
        assert_eq!(steps, [ReplyStep::More, ReplyStep::More, ReplyStep::Over]);
        assert!(
            !events.contains("hello") && events.contains("the engine changed a settled token"),
            "{events}"
        );
    }

    /// **A rendered place is compared, not skipped unread**: the same settled token sent again
    /// there is skipped and the reply goes on; another token there ends the reply with the same
    /// error as at a place not yet rendered.
    #[test]
    fn a_rendered_place_is_checked_when_sent_again() {
        let mut r = reply(true, &[], 4);
        let (steps, events) = feed(&mut r, vec![chunk(0, &[0], true), chunk(0, &[0, 1], true)]);
        assert_eq!(steps, [ReplyStep::More, ReplyStep::More]);
        assert!(
            events.contains(r#""text":"hello""#) && events.contains(r#""text":"world""#),
            "{events}"
        );
        assert!(!events.contains("changed a settled token"), "{events}");
        let (steps, events) = feed(&mut r, vec![chunk(0, &[1], true)]);
        assert_eq!(steps, [ReplyStep::Over]);
        assert!(
            events.contains("the engine changed a settled token"),
            "{events}"
        );
    }

    /// **A token that comes early waits for the tokens before it**, so tokens that come out of
    /// order are sent in order. If those never come, the reply ends with an error, and the early
    /// token is not sent.
    #[test]
    fn a_token_that_comes_early_waits_for_its_place() {
        let mut r = reply(true, &[], 2);
        let (steps, events) = feed(&mut r, vec![chunk(1, &[1], true)]);
        assert_eq!((steps, events.as_str()), (vec![ReplyStep::More], ""));
        let (_, events) = feed(&mut r, vec![chunk(0, &[0], true)]);
        let at = |token: &str| {
            events
                .find(&format!(r#""text":"{token}""#))
                .unwrap_or_else(|| panic!("{token}: {events}"))
        };
        assert!(at("hello") < at("world"), "{events}");
        let mut r = reply(true, &[], 2);
        let (steps, events) = feed(
            &mut r,
            vec![chunk(1, &[1], true), StreamItemWire::End(EndWire::Done)],
        );
        assert_eq!(steps, [ReplyStep::More, ReplyStep::Over]);
        assert!(
            events.contains("the engine ended the request for no reason")
                && !events.contains("world"),
            "{events}"
        );
    }

    /// **A long stream keeps the last [`KEPT_TOKENS`] tokens only**: after more tokens than that,
    /// the oldest kept one is still compared (the same token is skipped, another is an error), and
    /// one before it is an error, not skipped unread.
    #[test]
    fn a_long_stream_keeps_a_bounded_token_list() {
        const N: u32 = 20_000;
        let kept = u32::try_from(KEPT_TOKENS).expect("a small count");
        let long = || {
            let (mut r, mut out) = (reply(true, &[], 2 * N), Vec::new());
            for at in (0..N).step_by(100) {
                assert_eq!(
                    r.item(
                        chunk(at, &[at / 100 % 2; 100], true),
                        &UsageDetails::default,
                        &mut out
                    ),
                    ReplyStep::More
                );
                out.clear();
            }
            r
        };
        let token = |place: u32| place / 100 % 2;
        let mut r = long();
        assert_eq!((r.rendered.len(), r.tokens.len()), (KEPT_TOKENS, 0));
        assert!(r.rendered.capacity() <= 2 * KEPT_TOKENS);
        let oldest = N - kept;
        assert_eq!(
            feed(&mut r, vec![chunk(oldest, &[token(oldest)], true)]),
            (vec![ReplyStep::More], String::new())
        );
        let (steps, events) = feed(&mut r, vec![chunk(oldest, &[1 - token(oldest)], true)]);
        assert!(
            steps == [ReplyStep::Over] && events.contains("the engine changed a settled token"),
            "{events}"
        );
        let (steps, events) = feed(
            &mut long(),
            vec![chunk(oldest - 1, &[token(oldest - 1)], true)],
        );
        assert!(
            steps == [ReplyStep::Over] && events.contains("too late to compare it"),
            "{events}"
        );
    }

    /// **A stop string completed mid-stream finishes the reply at once and asks for `stop(k)`**;
    /// the text is cut at the match.
    #[test]
    fn a_stop_string_mid_stream_stops_the_stream() {
        let mut r = reply(true, &[b"lowo"], 100);
        let (steps, events) = feed(
            &mut r,
            vec![
                chunk(0, &[0], true),
                chunk(1, &[1], true),
                chunk(2, &[0], true),
            ],
        );
        assert_eq!(
            steps,
            [ReplyStep::More, ReplyStep::Stop(0), ReplyStep::Over]
        );
        // `lowo` is 4 bytes, so 3 are held back: `he` goes with `hello`, `l` with `world` (cut at
        // the match).
        assert!(
            events.contains(r#""text":"he","#) && events.contains(r#""text":"l","#),
            "{events}"
        );
        assert!(
            events.contains(r#""finish_reason":"stop","stop_reason":"lowo""#),
            "{events}"
        );
        assert!(events.ends_with("data: [DONE]\n\n"), "{events}");
    }

    /// **A stop string inside a step's tokens ends the answer there, and the usage counts only what
    /// is in the answer**: of a step whose three draft tokens were all accepted, those after the
    /// string count as rejected, so the usage never has more accepted draft tokens than the answer
    /// has tokens. The stream itself says three accepted each time, which is too many where the
    /// string ends early.
    #[test]
    fn an_accepted_draft_token_behind_a_stop_string_is_refused() {
        use coral_frontend_traits::ProposedTokens;
        let said = || UsageDetails {
            cached: None,
            proposed_tokens: Some(ProposedTokens {
                kept: 3,
                refused: 0,
            }),
        };
        for (tokens, stood) in [
            ([1, 0, 0, 0], 0),
            ([0, 1, 0, 0], 1),
            ([0, 0, 1, 0], 2),
            ([0, 0, 0, 1], 3),
        ] {
            let mut r = reply(false, &[b"world"], 100);
            let mut out = Vec::new();
            assert_eq!(
                r.item(chunk(0, &[0], true), &said, &mut out),
                ReplyStep::More
            );
            assert_eq!(
                r.item(chunk(1, &tokens, true), &said, &mut out),
                ReplyStep::Stop(0)
            );
            let body = String::from_utf8(out).expect("UTF-8");
            let told = format!(
                r#""completion_tokens":{},"total_tokens":{},"completion_tokens_details":{{"accepted_prediction_tokens":{stood},"rejected_prediction_tokens":{}}}"#,
                stood + 2,
                stood + 3,
                3 - stood
            );
            assert!(body.contains(&told), "{told}: {body}");
        }
    }

    /// The stream is asked for its details once, when the reply ends, and not at each token.
    #[test]
    fn a_reply_asks_for_its_details_at_its_end_alone() {
        let asked = std::cell::Cell::new(0);
        let said = || {
            asked.set(asked.get() + 1);
            UsageDetails::default()
        };
        let (mut r, mut out) = (reply(true, &[], 8), Vec::new());
        for at in 0..3 {
            assert_eq!(
                (r.item(chunk(at, &[0], true), &said, &mut out), asked.get()),
                (ReplyStep::More, 0)
            );
        }
        assert_eq!(
            r.item(chunk(3, &[2], true), &said, &mut out),
            ReplyStep::More
        );
        assert_eq!(
            (
                r.item(StreamItemWire::End(EndWire::Done), &said, &mut out),
                asked.get()
            ),
            (ReplyStep::Over, 1)
        );
    }

    /// **Errors**: output that is not one token per place, a token past the vocabulary, or a forged
    /// `Done` ends a streaming reply with an error event and a whole reply with a whole error.
    /// After a fault, the text held back is sent first, then the event.
    #[test]
    fn engine_errors_end_the_reply() {
        let mut two = tensor::of_u32s(&[0, 1]);
        two.shape = vec![1];
        let mut r = reply(true, &[], 4);
        let (steps, events) = feed(
            &mut r,
            vec![StreamItemWire::Chunk(ChunkWire {
                at: 0,
                data: two,
                settled: true,
            })],
        );
        assert_eq!(steps, [ReplyStep::Over]);
        assert!(
            events.contains("the engine sent output that is not one token per place"),
            "{events}"
        );
        let mut r = reply(true, &[], 4);
        let (steps, events) = feed(&mut r, vec![chunk(0, &[100], true)]);
        assert_eq!(steps, [ReplyStep::Over]);
        assert!(
            events.contains("the engine delivered a token past the model's vocabulary"),
            "{events}"
        );
        // An id inside the vocabulary that the tokenizer does not know (50; it knows 0 to 4) is a
        // token with empty text.
        let mut r = reply(false, &[], 2);
        let (steps, body) = feed(
            &mut r,
            vec![chunk(0, &[50, 0], true), StreamItemWire::End(EndWire::Done)],
        );
        assert_eq!(steps, [ReplyStep::More, ReplyStep::Over]);
        assert!(
            body.contains(
                r#""text":"hello","token_ids":[50,0],"prompt_token_ids":[7],"logprobs":null,"finish_reason":"length""#
            ),
            "{body}"
        );
        let mut r = reply(false, &[], 4);
        let (steps, _) = feed(
            &mut r,
            vec![chunk(0, &[0], true), StreamItemWire::End(EndWire::Done)],
        );
        assert_eq!(
            steps[1],
            ReplyStep::Failed(
                Status::InternalError,
                "the engine ended the request for no reason its stream shows"
            )
        );
        let mut r = reply(true, &[b"xyz"], 4);
        let (steps, events) = feed(
            &mut r,
            vec![chunk(0, &[0], true), StreamItemWire::End(EndWire::Fault)],
        );
        assert_eq!(steps, [ReplyStep::More, ReplyStep::Over]);
        // `xyz` holds 2 bytes back: `hel` goes with the token, `lo` is released at the end, then
        // the error event.
        assert!(
            events.contains(r#""text":"hel","#) && events.contains(r#""text":"lo","#),
            "{events}"
        );
        assert!(events.contains("the engine faulted"), "{events}");
        let mut r = reply(false, &[], 4);
        let (steps, _) = feed(&mut r, vec![StreamItemWire::End(EndWire::Shutdown)]);
        assert_eq!(
            steps,
            [ReplyStep::Failed(
                Status::Unavailable,
                "the server shut down"
            )]
        );
        let mut r = reply(false, &[], 4);
        let (steps, _) = feed(
            &mut r,
            vec![chunk(0, &[0], true), StreamItemWire::End(EndWire::Unserved)],
        );
        assert_eq!(
            steps,
            [
                ReplyStep::More,
                ReplyStep::Failed(Status::Unavailable, "this server cannot serve the request")
            ]
        );
        let mut r = reply(true, &[], 4);
        let (steps, events) = feed(
            &mut r,
            vec![chunk(0, &[0], true), StreamItemWire::End(EndWire::Unserved)],
        );
        assert_eq!(steps, [ReplyStep::More, ReplyStep::Over]);
        assert!(
            events.contains("this server cannot serve the request"),
            "{events}"
        );
        assert!(
            !events.contains("shut down") && !events.contains(r#""finish_reason":"abort""#),
            "{events}"
        );
    }
}
