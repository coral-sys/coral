//! Seed-sensitive rule comparing `Some(0)` against `None`.
//!
//! Proves:
//! 1. With `seed = Some(0)`, token `0` is allowed and token `1` is rejected.
//! 2. With `seed = None`, both token `0` and token `1` are allowed.
//! 3. A greedy (seed-independent) rule cannot distinguish `allowed_by` from a weakened version
//!    that omits seed pinning, whereas this seed-sensitive rule exposes the missing seed check.
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response_semantics::{
    Event, Response, ServingSemantics, all_explained, allowed_by, answer_allowed, answered,
    ordered_tokens, prefix, response_token_in_bounds, tokens_mapped,
};
#[cfg(verus_keep_ghost)]
use crate::tiny_model::{ClientChunk, ModelOutput, settled_chunk};
use vstd::prelude::*;

verus! {

/// Request carrying an optional pinned seed.
pub ghost struct SeededRuleRequest {
    pub admitted: bool,
    pub pinned_seed: Option<u64>,
}

/// One-output cut rule for the seed-sensitive example.
pub open spec fn one_token_cut(
    _q: SeededRuleRequest,
    r: Response<ClientChunk>,
    y: Seq<ModelOutput>,
) -> bool {
    &&& y.len() == 1
    &&& r.done
    &&& r.chunks.len() == 1
    &&& r.chunks[0] == ClientChunk { token: y[0].token, offset: 0, settled: true }
}

/// Seed-sensitive semantics: `seed == 0` produces token `0`; any `seed != 0` produces token `1`.
pub open spec fn seed_sensitive_semantics() -> ServingSemantics<
    SeededRuleRequest,
    ModelOutput,
    ClientChunk,
> {
    ServingSemantics {
        admits: |q: SeededRuleRequest| q.admitted,
        valid: |v: ModelOutput| 0 <= v.token < 2,
        seed: |q: SeededRuleRequest| q.pinned_seed,
        explains: |_q: SeededRuleRequest, seed: u64, y: Seq<ModelOutput>, i: nat|
            i < y.len() && y[i as int].token == if seed == 0u64 {
                0int
            } else {
                1int
            },
        cut: |q: SeededRuleRequest, r: Response<ClientChunk>, y: Seq<ModelOutput>|
            one_token_cut(q, r, y),
        output_tokens: |v: ModelOutput| seq![v.token],
        chunk_tokens: |c: ClientChunk| seq![c.token],
    }
}

/// Weakened `allowed_by` that forgets to pin `seed` to `(s.seed)(q)`.
pub open spec fn allowed_by_no_seed_pin<Q, V, C>(
    s: ServingSemantics<Q, V, C>,
    q: Q,
    events: Seq<Event<C>>,
    y: Seq<V>,
) -> bool {
    &&& (s.admits)(q)
    &&& forall|i: int| 0 <= i < y.len() ==> (s.valid)(#[trigger] y[i])
    &&& exists|r: Response<C>| #[trigger]
        prefix(events, r) && ordered_tokens(s, r, y) && (s.cut)(q, r, y)
    &&& exists|seed: u64| #[trigger] all_explained(s, q, seed, y)
}

proof fn lemma_one_token_ordered(
    s: ServingSemantics<SeededRuleRequest, ModelOutput, ClientChunk>,
    r: Response<ClientChunk>,
    y: Seq<ModelOutput>,
)
    requires
        s == seed_sensitive_semantics(),
        one_token_cut(SeededRuleRequest { admitted: true, pinned_seed: None }, r, y),
    ensures
        ordered_tokens(s, r, y),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let id_map = |a: (int, int)| a;
    assert(tokens_mapped(s, r, y, id_map)) by {
        assert forall|a: (int, int)| #[trigger] response_token_in_bounds(s, r, a) implies {
            &&& 0 <= id_map(a).0 < y.len()
            &&& 0 <= id_map(a).1 < (s.output_tokens)(y[id_map(a).0]).len()
            &&& (s.chunk_tokens)(r.chunks[a.0])[a.1] == (s.output_tokens)(y[id_map(a).0])[id_map(
                a,
            ).1]
        } by {
            assert(a.0 == 0 && a.1 == 0);
        }
    }
}

/// Positive: `Some(0)` allows token `0`.
pub proof fn positive_pinned_seed_zero_allows_token_zero()
    ensures
        answer_allowed(
            seed_sensitive_semantics(),
            SeededRuleRequest { admitted: true, pinned_seed: Some(0u64) },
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
    let s = seed_sensitive_semantics();
    let q = SeededRuleRequest { admitted: true, pinned_seed: Some(0u64) };
    let y = seq![ModelOutput { token: 0 }];
    let r = Response { chunks: seq![settled_chunk(0, 0)], done: true };
    let events = seq![Event::Chunk(settled_chunk(0, 0)), Event::End { done: true }];
    assert(prefix(events, r));
    lemma_one_token_ordered(s, r, y);
    assert((s.cut)(q, r, y));
    assert(all_explained(s, q, 0u64, y));
    assert(allowed_by(s, q, events, y));
}

/// Rejection: `Some(0)` rejects token `1`.
pub proof fn reject_pinned_seed_zero_token_one()
    ensures
        !answer_allowed(
            seed_sensitive_semantics(),
            SeededRuleRequest { admitted: true, pinned_seed: Some(0u64) },
            seq![Event::Chunk(settled_chunk(1, 0)), Event::End { done: true }],
        ),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = seed_sensitive_semantics();
    let q = SeededRuleRequest { admitted: true, pinned_seed: Some(0u64) };
    let events = seq![Event::Chunk(settled_chunk(1, 0)), Event::End { done: true }];
    assert(events[0] is Chunk);
    assert(answered(events));
    if answer_allowed(s, q, events) {
        let y = choose|y: Seq<ModelOutput>| #[trigger] allowed_by(s, q, events, y);
        let r = choose|r: Response<ClientChunk>| #[trigger]
            prefix(events, r) && ordered_tokens(s, r, y) && (s.cut)(q, r, y);
        let seed = choose|seed: u64| #[trigger]
            all_explained(s, q, seed, y) && ((s.seed)(q) matches Some(z) ==> seed == z);
        assert(seed == 0u64);
        assert((s.explains)(q, seed, y, 0nat));
        assert(y[0].token == 0);
        assert(events[0] == Event::Chunk(settled_chunk(1, 0)));
        assert(r.chunks[0] == settled_chunk(1, 0));
    }
}

/// Positive: `None` allows both token `0` and token `1`.
pub proof fn positive_unpinned_seed_allows_both()
    ensures
        answer_allowed(
            seed_sensitive_semantics(),
            SeededRuleRequest { admitted: true, pinned_seed: None },
            seq![Event::Chunk(settled_chunk(0, 0)), Event::End { done: true }],
        ),
        answer_allowed(
            seed_sensitive_semantics(),
            SeededRuleRequest { admitted: true, pinned_seed: None },
            seq![Event::Chunk(settled_chunk(1, 0)), Event::End { done: true }],
        ),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = seed_sensitive_semantics();
    let q = SeededRuleRequest { admitted: true, pinned_seed: None };

    let y0 = seq![ModelOutput { token: 0 }];
    let r0 = Response { chunks: seq![settled_chunk(0, 0)], done: true };
    let e0 = seq![Event::Chunk(settled_chunk(0, 0)), Event::End { done: true }];
    assert(prefix(e0, r0));
    lemma_one_token_ordered(s, r0, y0);
    assert(all_explained(s, q, 0u64, y0));
    assert(allowed_by(s, q, e0, y0));

    let y1 = seq![ModelOutput { token: 1 }];
    let r1 = Response { chunks: seq![settled_chunk(1, 0)], done: true };
    let e1 = seq![Event::Chunk(settled_chunk(1, 0)), Event::End { done: true }];
    assert(prefix(e1, r1));
    lemma_one_token_ordered(s, r1, y1);
    assert(all_explained(s, q, 1u64, y1));
    assert(allowed_by(s, q, e1, y1));
}

/// A greedy (seed-independent) semantics cannot expose a missing seed check: `allowed_by` and
/// `allowed_by_no_seed_pin` are logically equivalent whenever `explains` ignores `seed`.
pub proof fn lemma_greedy_cannot_expose_missing_seed_pin<Q, V, C>(
    s: ServingSemantics<Q, V, C>,
    q: Q,
    events: Seq<Event<C>>,
    y: Seq<V>,
)
    requires
        forall|z1: u64, z2: u64, i: nat|
            #![trigger (s.explains)(q, z1, y, i), (s.explains)(q, z2, y, i)]
            i < y.len() ==> (s.explains)(q, z1, y, i) == (s.explains)(q, z2, y, i),
    ensures
        allowed_by(s, q, events, y) <==> allowed_by_no_seed_pin(s, q, events, y),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    if allowed_by_no_seed_pin(s, q, events, y) {
        let z0 = choose|seed: u64| #[trigger] all_explained(s, q, seed, y);
        let target = match (s.seed)(q) {
            Some(z) => z,
            None => z0,
        };
        assert(all_explained(s, q, target, y)) by {
            assert forall|i: nat| i < y.len() implies #[trigger] (s.explains)(q, target, y, i) by {
                assert((s.explains)(q, z0, y, i));
                assert((s.explains)(q, z0, y, i) == (s.explains)(q, target, y, i));
            }
        }
        assert(allowed_by(s, q, events, y));
    }
}

/// By contrast, the seed-sensitive rule separates `allowed_by` from `allowed_by_no_seed_pin`:
/// under `Some(0)`, token `1` is accepted without seed pinning and rejected with it.
pub proof fn control_missing_seed_pin_exposed()
    ensures
        allowed_by_no_seed_pin(
            seed_sensitive_semantics(),
            SeededRuleRequest { admitted: true, pinned_seed: Some(0u64) },
            seq![Event::Chunk(settled_chunk(1, 0)), Event::End { done: true }],
            seq![ModelOutput { token: 1 }],
        ),
        !allowed_by(
            seed_sensitive_semantics(),
            SeededRuleRequest { admitted: true, pinned_seed: Some(0u64) },
            seq![Event::Chunk(settled_chunk(1, 0)), Event::End { done: true }],
            seq![ModelOutput { token: 1 }],
        ),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = seed_sensitive_semantics();
    let q = SeededRuleRequest { admitted: true, pinned_seed: Some(0u64) };
    let y = seq![ModelOutput { token: 1 }];
    let r = Response { chunks: seq![settled_chunk(1, 0)], done: true };
    let events = seq![Event::Chunk(settled_chunk(1, 0)), Event::End { done: true }];
    assert(prefix(events, r));
    lemma_one_token_ordered(s, r, y);
    assert((s.cut)(q, r, y));
    assert(all_explained(s, q, 1u64, y));
    assert(allowed_by_no_seed_pin(s, q, events, y));

    if allowed_by(s, q, events, y) {
        let seed = choose|seed: u64| #[trigger]
            all_explained(s, q, seed, y) && ((s.seed)(q) matches Some(z) ==> seed == z);
        assert(seed == 0u64);
        assert((s.explains)(q, seed, y, 0nat));
    }
}

} // verus!
