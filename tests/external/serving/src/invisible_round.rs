//! Separate rule allowing an invisible first round and checking dependency on that round.
//!
//! A request has two model outputs, `y[0]` and `y[1]`:
//! - `y[0]` is an invisible first round (never emitted as a client chunk) that must be token `1`.
//! - `y[1]` is the visible output: it equals `2` when `y[0].token == 1`, and `0` otherwise.
//!
//! This demonstrates two properties of the serving specification
//! (`coral_spec::serving::response_semantics`):
//! 1. `ordered_tokens` is a strictly increasing map (not a bijection), so the cut rule can omit
//!    an invisible round `y[0]` while emitting `y[1]` at chunk index 0.
//! 2. Full coverage requires `y[0]` to be explained too, so the visible output `y[1]` genuinely
//!    depends on the invisible first round.
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response_semantics::{
    Event, Response, ServingSemantics, all_explained, allowed_by, answer_allowed, answered,
    ordered_tokens, prefix, response_token_in_bounds, tokens_mapped,
};
#[cfg(verus_keep_ghost)]
use crate::tiny_model::{ClientChunk, ModelOutput, settled_chunk};
use vstd::prelude::*;

verus! {

/// Request type for the invisible-round rule.
pub ghost struct InvisibleRoundRequest {
    pub admitted: bool,
}

/// Cut rule: `y` has 2 outputs, `y[0]` is hidden, and only `y[1]` is emitted as chunk 0.
pub open spec fn invisible_round_cut(
    _q: InvisibleRoundRequest,
    r: Response<ClientChunk>,
    y: Seq<ModelOutput>,
) -> bool {
    &&& y.len() == 2
    &&& r.done
    &&& r.chunks.len() == 1
    &&& r.chunks[0] == ClientChunk { token: y[1].token, offset: 0, settled: true }
}

/// ServingSemantics with an invisible first round `y[0] = 1` that determines `y[1] = 2`.
pub open spec fn invisible_round_semantics() -> ServingSemantics<
    InvisibleRoundRequest,
    ModelOutput,
    ClientChunk,
> {
    ServingSemantics {
        admits: |q: InvisibleRoundRequest| q.admitted,
        valid: |v: ModelOutput| 0 <= v.token < 3,
        seed: |_q: InvisibleRoundRequest| None,
        explains: |_q: InvisibleRoundRequest, _seed: u64, y: Seq<ModelOutput>, i: nat|
            i < y.len() && if i == 0 {
                y[0].token == 1
            } else {
                y[i as int].token == if y[0].token == 1 {
                    2int
                } else {
                    0int
                }
            },
        cut: |q: InvisibleRoundRequest, r: Response<ClientChunk>, y: Seq<ModelOutput>|
            invisible_round_cut(q, r, y),
        output_tokens: |v: ModelOutput| seq![v.token],
        chunk_tokens: |c: ClientChunk| seq![c.token],
    }
}

/// Positive: `[Chunk(2), End { done: true }]` is allowed via hidden sequence `y = [1, 2]`.
pub proof fn positive_invisible_first_round()
    ensures
        answer_allowed(
            invisible_round_semantics(),
            InvisibleRoundRequest { admitted: true },
            seq![Event::Chunk(settled_chunk(2, 0)), Event::End { done: true }],
        ),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = invisible_round_semantics();
    let q = InvisibleRoundRequest { admitted: true };
    let y = seq![ModelOutput { token: 1 }, ModelOutput { token: 2 }];
    let r = Response { chunks: seq![settled_chunk(2, 0)], done: true };
    let events = seq![Event::Chunk(settled_chunk(2, 0)), Event::End { done: true }];
    assert(prefix(events, r));
    let from = |_a: (int, int)| (1int, 0int);
    assert(tokens_mapped(s, r, y, from)) by {
        assert forall|a: (int, int)| #[trigger] response_token_in_bounds(s, r, a) implies {
            &&& 0 <= from(a).0 < y.len()
            &&& 0 <= from(a).1 < (s.output_tokens)(y[from(a).0]).len()
            &&& (s.chunk_tokens)(r.chunks[a.0])[a.1] == (s.output_tokens)(y[from(a).0])[from(a).1]
        } by {
            assert(a.0 == 0 && a.1 == 0);
        }
    }
    assert(ordered_tokens(s, r, y));
    assert((s.cut)(q, r, y));
    assert(all_explained(s, q, 0u64, y));
    assert(allowed_by(s, q, events, y));
}

/// Negative: `[Chunk(0), End { done: true }]` is rejected because `y[0]` must be explained as `1`,
/// which forces `y[1]` to be `2`.
pub proof fn reject_wrong_invisible_round_dependency()
    ensures
        !answer_allowed(
            invisible_round_semantics(),
            InvisibleRoundRequest { admitted: true },
            seq![Event::Chunk(settled_chunk(0, 0)), Event::End { done: true }],
        ),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = invisible_round_semantics();
    let q = InvisibleRoundRequest { admitted: true };
    let events = seq![Event::Chunk(settled_chunk(0, 0)), Event::End { done: true }];
    assert(events[0] is Chunk);
    assert(answered(events));
    if answer_allowed(s, q, events) {
        let y = choose|y: Seq<ModelOutput>| #[trigger] allowed_by(s, q, events, y);
        let r = choose|r: Response<ClientChunk>| #[trigger]
            prefix(events, r) && ordered_tokens(s, r, y) && (s.cut)(q, r, y);
        let seed = choose|seed: u64| #[trigger]
            all_explained(s, q, seed, y) && ((s.seed)(q) matches Some(z) ==> seed == z);
        assert((s.explains)(q, seed, y, 0nat));
        assert((s.explains)(q, seed, y, 1nat));
        assert(y[0].token == 1);
        assert(y[1].token == 2);
        assert(events[0] == Event::Chunk(settled_chunk(0, 0)));
        assert(r.chunks[0] == settled_chunk(0, 0));
    }
}

} // verus!
