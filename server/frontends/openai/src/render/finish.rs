//! **How a reply ends**: from the stream's end and what was delivered, checked against the request,
//! come OpenAI's `finish_reason` and `stop_reason`, or an error. Every end that [`EndWire`] has is
//! in this table, and the first row that applies decides:
//!
//! | end | condition | outcome |
//! | --- | --- | --- |
//! | `Done` | the held text released at the end completes stop string `i` | `stop` / string `i` |
//! | `Done` | the last token is in the stop set, is the tokenizer's end token, and `ignore_eos` is off | `stop` / `null` |
//! | `Done` | the last token is in the stop set otherwise | `stop` / the token id |
//! | `Done` | the request got its whole budget (`max_new` tokens) | `length` |
//! | `Done` | none of the above: the engine ended the request for no reason the stream shows | [`ReplyEnd::Forged`] |
//! | `Shutdown` | after at least one token | `abort` |
//! | `Shutdown` | before any token | [`ReplyEnd::Unavailable`] |
//! | `Unserved` | any | [`ReplyEnd::Unavailable`] |
//! | `Fault` | any | [`ReplyEnd::Faulted`] |
//! | `Cancelled` | before any token | [`ReplyEnd::Busy`] |
//! | `Cancelled` | after at least one token | [`ReplyEnd::Unavailable`] |
//!
//! A stop string completed while tokens are still arriving finishes the reply before any end is
//! read, so it is not a case here. The engine's proof says that each end it gives is allowed. This
//! check is a second one, on what reached the frontend: a `Done` that the delivered tokens do not
//! explain is an error, not a finished reply.

use coral_runtime_requests::EndWire;

use crate::admit::ServedModel;
use crate::render::completion::OpenAiFinish;

/// **What the transport sends when a request's stream ends.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplyEnd {
    /// Finish the reply this way, after the held text (cut at its first stop-string match).
    Finish(OpenAiFinish),
    /// The engine ended the request with `Done` but the stream explains no finish: an error event
    /// if the reply has started, else a whole 500.
    Forged,
    /// The engine could not finish the request (it shut down before any token, cancelled it, or
    /// cannot serve it): the held text and an error event if the reply has started, else a whole
    /// 503 with this message.
    Unavailable(&'static str),
    /// The engine gave the request up before its first token, for another needs its room: a whole
    /// 503 that tells the client to try again. (A client that left reads no end.)
    Busy,
    /// The engine faulted: the held text and an error event, with no finish reason, if the reply
    /// has started, else a whole 500 with this message. Never a reply that looks finished.
    Faulted(&'static str),
}

/// What was delivered for a request when its stream ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndFacts {
    /// How many output tokens the stream delivered.
    pub count: u32,
    /// The last of them.
    pub last: Option<u32>,
    /// The stop string the held text released at the end completes, if any.
    pub held_stop: Option<u32>,
}

/// **The outcome of a stream that ended with `end`**, for a request with stop set `stop`, budget
/// `max_new` and `ignore_eos`, served by `served`. (The request itself went to
/// `EngineClient::submit`; the transport keeps these.)
pub fn outcome(
    served: &ServedModel,
    stop: &[u32],
    max_new: u32,
    ignore_eos: bool,
    end: EndWire,
    d: EndFacts,
) -> ReplyEnd {
    match end {
        EndWire::Done => done(served, stop, max_new, ignore_eos, d),
        EndWire::Shutdown if d.count > 0 => ReplyEnd::Finish(OpenAiFinish::Abort),
        EndWire::Shutdown => ReplyEnd::Unavailable("the server shut down"),
        EndWire::Unserved => ReplyEnd::Unavailable("this server cannot serve the request"),
        EndWire::Fault => ReplyEnd::Faulted("the engine faulted: the request was not finished"),
        EndWire::Cancelled if d.count == 0 => ReplyEnd::Busy,
        EndWire::Cancelled => ReplyEnd::Unavailable("the engine cancelled the request"),
    }
}

/// The `Done` cases.
fn done(
    served: &ServedModel,
    stop: &[u32],
    max_new: u32,
    ignore_eos: bool,
    d: EndFacts,
) -> ReplyEnd {
    if let Some(i) = d.held_stop {
        return ReplyEnd::Finish(OpenAiFinish::StopString(i));
    }
    if let Some(last) = d.last.filter(|t| stop.contains(t)) {
        if served.eos() == Some(last) && !ignore_eos {
            return ReplyEnd::Finish(OpenAiFinish::Eos);
        }
        return ReplyEnd::Finish(OpenAiFinish::StopToken(last));
    }
    if d.count == max_new {
        return ReplyEnd::Finish(OpenAiFinish::Length);
    }
    ReplyEnd::Forged
}

/// **Whether token `id` can be delivered**: it is in the model's vocabulary. An id that the
/// tokenizer does not know (a model's vocabulary may be padded past its tokenizer's, as Qwen's is)
/// is delivered with empty text, as vLLM sends it. An id past the vocabulary ends the request with
/// an error.
pub fn deliverable(served: &ServedModel, id: u32) -> bool {
    id < served.vocab()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admit::served::tests::{config, info, RULE, TOKENIZER, TOKENIZER_CONFIG};
    use crate::admit::TextFiles;

    /// A model of 100 tokens whose tokenizer knows ids 0 to 4, with end token 2 (the tokenizer's)
    /// and 7.
    fn served() -> ServedModel {
        let files = TextFiles {
            tokenizer: Some(TOKENIZER.as_bytes().to_vec()),
            tokenizer_config: Some(TOKENIZER_CONFIG.as_bytes().to_vec()),
            config: config(100, r#"{"eos_token_id":[2,7]}"#),
            ..TextFiles::default()
        };
        ServedModel::load(&info(), &files, RULE).expect("loads")
    }

    /// The outcome for a request with stop set `stop` and budget 4.
    fn out(s: &ServedModel, stop: &[u32], ignore_eos: bool, end: EndWire, d: EndFacts) -> ReplyEnd {
        outcome(s, stop, 4, ignore_eos, end, d)
    }

    fn got(count: u32, last: Option<u32>) -> EndFacts {
        EndFacts {
            count,
            last,
            held_stop: None,
        }
    }

    /// **`Done` follows the cases in order**: a held stop string first, then the tokenizer's end
    /// token (`stop`/`null`), then another stop token (`stop`/the id), then the budget (`length`);
    /// a stop token on the last budget place is a stop, not a length.
    #[test]
    fn done_is_explained_by_the_first_matching_case() {
        let s = served();
        const STOP: &[u32] = &[2, 7];
        let held = EndFacts {
            count: 4,
            last: Some(2),
            held_stop: Some(1),
        };
        assert_eq!(
            out(&s, STOP, false, EndWire::Done, held),
            ReplyEnd::Finish(OpenAiFinish::StopString(1))
        );
        assert_eq!(
            out(&s, STOP, false, EndWire::Done, got(2, Some(2))),
            ReplyEnd::Finish(OpenAiFinish::Eos)
        );
        assert_eq!(
            out(&s, STOP, false, EndWire::Done, got(2, Some(7))),
            ReplyEnd::Finish(OpenAiFinish::StopToken(7))
        );
        assert_eq!(
            out(&s, STOP, false, EndWire::Done, got(4, Some(0))),
            ReplyEnd::Finish(OpenAiFinish::Length)
        );
        assert_eq!(
            out(&s, STOP, false, EndWire::Done, got(4, Some(7))),
            ReplyEnd::Finish(OpenAiFinish::StopToken(7))
        );
    }

    /// **Under `ignore_eos` the tokenizer's end token, when the request names it, is a stop token
    /// by id** (vLLM's multi-EOS rule); not in the stop set, it ends nothing.
    #[test]
    fn under_ignore_eos_the_end_token_is_a_stop_token_by_id() {
        let s = served();
        let r = out(&s, &[2], true, EndWire::Done, got(1, Some(2)));
        assert_eq!(r, ReplyEnd::Finish(OpenAiFinish::StopToken(2)));
        assert_eq!(
            out(&s, &[], true, EndWire::Done, got(1, Some(2))),
            ReplyEnd::Forged
        );
    }

    /// **A `Done` the stream does not explain is forged**: short of the budget, the last token not
    /// a stop token, no held stop string; and a `Done` with no token at all.
    #[test]
    fn an_unexplained_done_is_forged() {
        let s = served();
        const STOP: &[u32] = &[2, 7];
        assert_eq!(
            out(&s, STOP, false, EndWire::Done, got(3, Some(0))),
            ReplyEnd::Forged
        );
        assert_eq!(
            out(&s, STOP, false, EndWire::Done, got(0, None)),
            ReplyEnd::Forged
        );
    }

    /// **The other ends**: a shutdown after a token aborts, before any token it is unavailable. A
    /// fault, a cancellation and a request that cannot be served are errors whatever was delivered,
    /// and the last is not reported as a shutdown.
    #[test]
    fn the_other_ends() {
        let s = served();
        const STOP: &[u32] = &[2];
        assert_eq!(
            out(&s, STOP, false, EndWire::Shutdown, got(1, Some(0))),
            ReplyEnd::Finish(OpenAiFinish::Abort)
        );
        assert_eq!(
            out(&s, STOP, false, EndWire::Shutdown, got(0, None)),
            ReplyEnd::Unavailable("the server shut down")
        );
        let u = ReplyEnd::Unavailable("this server cannot serve the request");
        assert_eq!(out(&s, STOP, false, EndWire::Unserved, got(3, Some(0))), u);
        assert_eq!(out(&s, STOP, false, EndWire::Unserved, got(0, None)), u);
        let f = ReplyEnd::Faulted("the engine faulted: the request was not finished");
        assert_eq!(out(&s, STOP, false, EndWire::Fault, got(3, Some(0))), f);
        assert_eq!(out(&s, STOP, false, EndWire::Fault, got(0, None)), f);
        let before = out(&s, STOP, false, EndWire::Cancelled, got(0, None));
        assert_eq!(before, ReplyEnd::Busy);
        let after = out(&s, STOP, false, EndWire::Cancelled, got(1, Some(0)));
        assert_eq!(
            after,
            ReplyEnd::Unavailable("the engine cancelled the request")
        );
    }

    /// **A deliverable id is in the vocabulary**, whether or not the tokenizer knows it (it knows 0
    /// to 4 here; 5 to 99 are padding). Control: 100 is past the vocabulary.
    #[test]
    fn a_deliverable_id_is_in_the_vocabulary() {
        let s = served();
        assert!((0..100).all(|id| deliverable(&s, id)));
        assert!(!deliverable(&s, 100));
    }
}
