//! Negative controls for the serving specification (`coral_spec::serving::response_semantics`).
//! Each takes one part away and shows an observation that the weakened form accepts and the full
//! form rejects. Controls 1 and 6 do this with models of their own, the others with weakened copies
//! of the definitions.
//!
//! 1. Admission of the auxiliary inputs (here a flag of the example's own rule).
//! 2. Seed pinning (delegated to `seed_sensitive::control_missing_seed_pin_exposed`).
//! 3. Whole-chunk identity in `prefix`.
//! 4. Ordered token projection (`ordered_tokens`).
//! 5. The outer stream guard (`exists|r| prefix(events, r)`).
//! 6. One model for all outputs (no switching between outputs).
//! 7. Full coverage of the outputs (with an empty set of covered outputs anything passes, as in
//!    `coral/core/theorems/src/serving/response/refused.rs`).
#[cfg(verus_keep_ghost)]
use crate::seed_sensitive::{
    SeededRuleRequest, allowed_by_no_seed_pin, control_missing_seed_pin_exposed,
    seed_sensitive_semantics,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response_semantics::{
    Event, Response, ServingSemantics, all_explained, allowed_by, answer_allowed, answered,
    ordered_tokens, prefix, response_token_in_bounds, tokens_mapped,
};
#[cfg(verus_keep_ghost)]
use crate::tiny_model::{
    ClientChunk, ModelOutput, Prompt, Request, req_p, settled_chunk, tiny_cut, tiny_semantics,
};
use vstd::prelude::*;

verus! {

// ============================================================================
// Control 1: Loss of auxiliary-input admission check (`aux_inputs_fit`)
// ============================================================================
/// Request carrying a separate auxiliary-input admission flag.
pub ghost struct AuxInputRequest {
    pub base_admitted: bool,
    pub aux_inputs_ok: bool,
}

// A rule whose only right token is 0. It admits a request whose auxiliary inputs do not fit only
// where `check_aux` is false.
pub open spec fn aux_semantics(check_aux: bool) -> ServingSemantics<
    AuxInputRequest,
    ModelOutput,
    ClientChunk,
> {
    ServingSemantics {
        admits: |q: AuxInputRequest| q.base_admitted && (!check_aux || q.aux_inputs_ok),
        valid: |v: ModelOutput| 0 <= v.token < 3,
        seed: |_q: AuxInputRequest| None,
        explains: |_q: AuxInputRequest, _seed: u64, y: Seq<ModelOutput>, i: nat|
            i < y.len() && y[i as int].token == 0,
        cut: |_q: AuxInputRequest, r: Response<ClientChunk>, y: Seq<ModelOutput>|
            y.len() == 1 && r.done && r.chunks.len() == 1 && r.chunks[0] == settled_chunk(
                y[0].token,
                0,
            ),
        output_tokens: |v: ModelOutput| seq![v.token],
        chunk_tokens: |c: ClientChunk| seq![c.token],
    }
}

/// Dropping the check of the auxiliary inputs admits a request whose auxiliary inputs do not fit.
pub proof fn control_loss_of_aux_inputs_fit()
    ensures
        !answer_allowed(
            aux_semantics(true),
            AuxInputRequest { base_admitted: true, aux_inputs_ok: false },
            seq![Event::Chunk(settled_chunk(0, 0)), Event::End { done: true }],
        ),
        answer_allowed(
            aux_semantics(false),
            AuxInputRequest { base_admitted: true, aux_inputs_ok: false },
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
    let q = AuxInputRequest { base_admitted: true, aux_inputs_ok: false };
    let events = seq![Event::Chunk(settled_chunk(0, 0)), Event::End { done: true }];
    assert(events[0] is Chunk);
    assert(answered(events));

    let s_full = aux_semantics(true);
    if answer_allowed(s_full, q, events) {
        let y = choose|y: Seq<ModelOutput>| #[trigger] allowed_by(s_full, q, events, y);
        assert((s_full.admits)(q));
    }
    let s_weak = aux_semantics(false);
    let y = seq![ModelOutput { token: 0 }];
    let r = Response { chunks: seq![settled_chunk(0, 0)], done: true };
    assert(prefix(events, r));
    let id_map = |a: (int, int)| a;
    assert(tokens_mapped(s_weak, r, y, id_map)) by {
        assert forall|a: (int, int)| #[trigger] response_token_in_bounds(s_weak, r, a) implies {
            &&& 0 <= id_map(a).0 < y.len()
            &&& 0 <= id_map(a).1 < (s_weak.output_tokens)(y[id_map(a).0]).len()
            &&& (s_weak.chunk_tokens)(r.chunks[a.0])[a.1] == (s_weak.output_tokens)(
                y[id_map(a).0],
            )[id_map(a).1]
        } by {
            assert(a.0 == 0 && a.1 == 0);
        }
    }
    assert(ordered_tokens(s_weak, r, y));
    assert(all_explained(s_weak, q, 0u64, y));
    assert(allowed_by(s_weak, q, events, y));
}

// ============================================================================
// Control 2: Loss of seed pinning
// ============================================================================
/// Re-exports the seed-pinning separation check from `seed_sensitive`.
pub proof fn control_loss_of_seed_pinning()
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
    control_missing_seed_pin_exposed();
}

// ============================================================================
// Control 3: Loss of whole-chunk identity
// ============================================================================
/// Weakened `prefix` that compares only projected tokens instead of whole chunks.
pub open spec fn prefix_tokens_only<Q, V, C>(
    s: ServingSemantics<Q, V, C>,
    events: Seq<Event<C>>,
    r: Response<C>,
) -> bool {
    forall|i: int|
        0 <= i < events.len() ==> match #[trigger] events[i] {
            Event::Chunk(c) => {
                i < r.chunks.len() && (s.chunk_tokens)(c) == (s.chunk_tokens)(r.chunks[i])
            },
            Event::End { done } => { i == r.chunks.len() && i == events.len() - 1 && done == r.done
            },
        }
}

/// Comparing only tokens misses corrupted chunk metadata (`settled: false`, `offset: 99`).
pub proof fn control_loss_of_whole_chunk_identity()
    ensures
        ({
            let s = tiny_semantics();
            let r = Response { chunks: seq![settled_chunk(0, 0), settled_chunk(2, 1)], done: true };
            let bad_events = seq![
                Event::Chunk(ClientChunk { token: 0, offset: 99, settled: false }),
            ];
            prefix_tokens_only(s, bad_events, r) && !prefix(bad_events, r)
        }),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = tiny_semantics();
    let r = Response { chunks: seq![settled_chunk(0, 0), settled_chunk(2, 1)], done: true };
    let bad = ClientChunk { token: 0, offset: 99, settled: false };
    let bad_events = seq![Event::Chunk(bad)];
    assert((s.chunk_tokens)(bad) == seq![0int]);
    assert((s.chunk_tokens)(r.chunks[0]) == seq![0int]);
    assert(prefix_tokens_only(s, bad_events, r));
    if prefix(bad_events, r) {
        assert(bad_events[0] == Event::Chunk(bad));
        assert(bad == r.chunks[0]);
    }
}

// ============================================================================
// Control 4: Loss of ordered token projection (`ordered_tokens`)
// ============================================================================
/// Weakened `allowed_by` that omits `ordered_tokens`.
pub open spec fn allowed_by_no_ordered_tokens<Q, V, C>(
    s: ServingSemantics<Q, V, C>,
    q: Q,
    events: Seq<Event<C>>,
    y: Seq<V>,
) -> bool {
    &&& (s.admits)(q)
    &&& forall|i: int| 0 <= i < y.len() ==> (s.valid)(#[trigger] y[i])
    &&& exists|r: Response<C>| #[trigger] prefix(events, r) && (s.cut)(q, r, y)
    &&& exists|seed: u64| #[trigger]
        all_explained(s, q, seed, y) && ((s.seed)(q) matches Some(z) ==> seed == z)
}

/// ServingSemantics whose cut constrains only lengths and finality, relying on `ordered_tokens` for
/// token provenance and order.
pub open spec fn length_only_cut_semantics() -> ServingSemantics<
    Request,
    ModelOutput,
    ClientChunk,
> {
    ServingSemantics {
        cut: |_q: Request, r: Response<ClientChunk>, y: Seq<ModelOutput>|
            y.len() == 2 && r.done && r.chunks.len() == 2,
        ..tiny_semantics()
    }
}

/// Dropping `ordered_tokens` allows reversed tokens `[2, 0]` for `y = [0, 2]`.
pub proof fn control_loss_of_ordered_tokens()
    ensures
        allowed_by_no_ordered_tokens(
            length_only_cut_semantics(),
            req_p(),
            seq![
                Event::Chunk(settled_chunk(2, 0)),
                Event::Chunk(settled_chunk(0, 1)),
                Event::End { done: true },
            ],
            seq![ModelOutput { token: 0 }, ModelOutput { token: 2 }],
        ),
        !allowed_by(
            length_only_cut_semantics(),
            req_p(),
            seq![
                Event::Chunk(settled_chunk(2, 0)),
                Event::Chunk(settled_chunk(0, 1)),
                Event::End { done: true },
            ],
            seq![ModelOutput { token: 0 }, ModelOutput { token: 2 }],
        ),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = length_only_cut_semantics();
    let y = seq![ModelOutput { token: 0 }, ModelOutput { token: 2 }];
    let r = Response { chunks: seq![settled_chunk(2, 0), settled_chunk(0, 1)], done: true };
    let events = seq![
        Event::Chunk(settled_chunk(2, 0)),
        Event::Chunk(settled_chunk(0, 1)),
        Event::End { done: true },
    ];
    assert(prefix(events, r));
    assert((s.cut)(req_p(), r, y));
    assert(all_explained(s, req_p(), 0u64, y)) by {
        assert forall|i: nat| i < y.len() implies #[trigger] (s.explains)(req_p(), 0u64, y, i) by {
            if i == 0 {
                assert(crate::tiny_model::tiny_scores(Prompt::P, y, 0) == seq![2int, 2int, 0int]);
            } else {
                assert(i == 1);
                assert(crate::tiny_model::tiny_scores(Prompt::P, y, 1) == seq![0int, 1int, 3int]);
            }
        }
    }
    assert(allowed_by_no_ordered_tokens(s, req_p(), events, y));

    if allowed_by(s, req_p(), events, y) {
        let r2 = choose|r2: Response<ClientChunk>| #[trigger]
            prefix(events, r2) && ordered_tokens(s, r2, y) && (s.cut)(req_p(), r2, y);
        assert(events[0] == Event::Chunk(settled_chunk(2, 0)));
        assert(events[1] == Event::Chunk(settled_chunk(0, 1)));
        assert(r2.chunks == r.chunks);
        let from = choose|from: spec_fn((int, int)) -> (int, int)| #[trigger]
            tokens_mapped(s, r2, y, from);
        assert(response_token_in_bounds(s, r2, (0int, 0int)));
        assert(response_token_in_bounds(s, r2, (1int, 0int)));
        assert(from((0int, 0int)).0 == 1);
        assert(from((1int, 0int)).0 == 0);
    }
}

// ============================================================================
// Control 5: Loss of outer stream guard (`exists|r| prefix(events, r)`)
// ============================================================================
/// Weakened `answer_allowed` without the outer `exists|r| prefix(events, r)` guard.
pub open spec fn answer_allowed_no_outer_guard<Q, V, C>(
    s: ServingSemantics<Q, V, C>,
    q: Q,
    events: Seq<Event<C>>,
) -> bool {
    answered(events) ==> exists|y: Seq<V>| #[trigger] allowed_by(s, q, events, y)
}

/// Dropping the outer stream guard allows malformed unanswered streams such as two `End(false)`
/// events in a row.
pub proof fn control_loss_of_outer_stream_guard()
    ensures
        !answer_allowed(
            tiny_semantics(),
            req_p(),
            seq![Event::End { done: false }, Event::End { done: false }],
        ),
        answer_allowed_no_outer_guard(
            tiny_semantics(),
            req_p(),
            seq![Event::End { done: false }, Event::End { done: false }],
        ),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = tiny_semantics();
    let events = seq![
        Event::<ClientChunk>::End { done: false },
        Event::<ClientChunk>::End { done: false },
    ];
    assert(!answered(events));
    assert(answer_allowed_no_outer_guard(s, req_p(), events));
    if answer_allowed(s, req_p(), events) {
        let r = choose|r: Response<ClientChunk>| #[trigger] prefix(events, r);
        assert(events[0] == Event::<ClientChunk>::End { done: false });
        assert(0 == events.len() - 1);
    }
}

// ============================================================================
// Control 6: Loss of fixed model across outputs
// ============================================================================
/// Second deterministic model that always outputs token `1`.
pub open spec fn alt_model_semantics() -> ServingSemantics<Request, ModelOutput, ClientChunk> {
    ServingSemantics {
        explains: |_q: Request, _seed: u64, y: Seq<ModelOutput>, i: nat|
            i < y.len() && y[i as int].token == 1,
        ..tiny_semantics()
    }
}

/// Helper for per-output model choice (each output may use either `s1` or `s2`).
pub open spec fn explained_by_either<Q, V, C>(
    s1: ServingSemantics<Q, V, C>,
    s2: ServingSemantics<Q, V, C>,
    q: Q,
    seed: u64,
    y: Seq<V>,
) -> bool {
    forall|i: nat|
        #![trigger (s1.explains)(q, seed, y, i)]
        #![trigger (s2.explains)(q, seed, y, i)]
        i < y.len() ==> ((s1.explains)(q, seed, y, i) || (s2.explains)(q, seed, y, i))
}

/// Weakened `allowed_by` that lets each output index pick either `s1` or `s2`.
pub open spec fn allowed_by_unfixed_model<Q, V, C>(
    s1: ServingSemantics<Q, V, C>,
    s2: ServingSemantics<Q, V, C>,
    q: Q,
    events: Seq<Event<C>>,
    y: Seq<V>,
) -> bool {
    &&& (s1.admits)(q)
    &&& forall|i: int| 0 <= i < y.len() ==> (s1.valid)(#[trigger] y[i])
    &&& exists|r: Response<C>| #[trigger]
        prefix(events, r) && ordered_tokens(s1, r, y) && (s1.cut)(q, r, y)
    &&& exists|seed: u64| #[trigger] explained_by_either(s1, s2, q, seed, y)
}

/// Allowing per-output model switching accepts `[0, 1]` (output 0 from `tiny_semantics`,
/// output 1 from `alt_model_semantics`), which neither fixed model allows.
pub proof fn control_loss_of_fixed_model()
    ensures
        !allowed_by(
            tiny_semantics(),
            req_p(),
            seq![
                Event::Chunk(settled_chunk(0, 0)),
                Event::Chunk(settled_chunk(1, 1)),
                Event::End { done: true },
            ],
            seq![ModelOutput { token: 0 }, ModelOutput { token: 1 }],
        ),
        !allowed_by(
            alt_model_semantics(),
            req_p(),
            seq![
                Event::Chunk(settled_chunk(0, 0)),
                Event::Chunk(settled_chunk(1, 1)),
                Event::End { done: true },
            ],
            seq![ModelOutput { token: 0 }, ModelOutput { token: 1 }],
        ),
        allowed_by_unfixed_model(
            tiny_semantics(),
            alt_model_semantics(),
            req_p(),
            seq![
                Event::Chunk(settled_chunk(0, 0)),
                Event::Chunk(settled_chunk(1, 1)),
                Event::End { done: true },
            ],
            seq![ModelOutput { token: 0 }, ModelOutput { token: 1 }],
        ),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s1 = tiny_semantics();
    let s2 = alt_model_semantics();
    let y = seq![ModelOutput { token: 0 }, ModelOutput { token: 1 }];
    let r = Response { chunks: seq![settled_chunk(0, 0), settled_chunk(1, 1)], done: true };
    let events = seq![
        Event::Chunk(settled_chunk(0, 0)),
        Event::Chunk(settled_chunk(1, 1)),
        Event::End { done: true },
    ];

    // Rejected by s1 alone.
    crate::tiny_model::reject_p_wrong_second_token_all_y(y);

    // Rejected by s2 alone (y[0].token == 0 != 1).
    if allowed_by(s2, req_p(), events, y) {
        let seed = choose|seed: u64| #[trigger]
            all_explained(s2, req_p(), seed, y) && ((s2.seed)(req_p()) matches Some(z) ==> seed
                == z);
        assert((s2.explains)(req_p(), seed, y, 0nat));
    }
    // Accepted when the model is not fixed across outputs.

    assert(prefix(events, r));
    let id_map = |a: (int, int)| a;
    assert(tokens_mapped(s1, r, y, id_map)) by {
        assert forall|a: (int, int)| #[trigger] response_token_in_bounds(s1, r, a) implies {
            &&& 0 <= id_map(a).0 < y.len()
            &&& 0 <= id_map(a).1 < (s1.output_tokens)(y[id_map(a).0]).len()
            &&& (s1.chunk_tokens)(r.chunks[a.0])[a.1] == (s1.output_tokens)(y[id_map(a).0])[id_map(
                a,
            ).1]
        } by {
            assert(a.1 == 0);
            if a.0 == 0 {
                assert(r.chunks[0].token == y[0].token);
            } else {
                assert(a.0 == 1);
                assert(r.chunks[1].token == y[1].token);
            }
        }
    }
    assert(ordered_tokens(s1, r, y));
    assert(tiny_cut(req_p(), r, y));
    assert(explained_by_either(s1, s2, req_p(), 0u64, y)) by {
        assert(crate::tiny_model::tiny_scores(Prompt::P, y, 0) == seq![2int, 2int, 0int]);
        assert((s1.explains)(req_p(), 0u64, y, 0nat));
        assert((s2.explains)(req_p(), 0u64, y, 1nat));
    }
    assert(allowed_by_unfixed_model(s1, s2, req_p(), events, y));
}

// ============================================================================
// Control 7: Missing coverage premise (empty-coverage counterexample, matching
// `coral/core/theorems/src/serving/response/refused.rs`)
// ============================================================================
/// Partial-coverage analogue of `coral_spec::model::explanation::each_explained`.
pub open spec fn explained_on_clean<Q, V, C>(
    s: ServingSemantics<Q, V, C>,
    q: Q,
    seed: u64,
    y: Seq<V>,
    clean: ISet<nat>,
) -> bool {
    forall|i: nat| i < y.len() && #[trigger] clean.contains(i) ==> (s.explains)(q, seed, y, i)
}

/// Partial-coverage analogue of `coral_spec::model::explanation::answer_by`.
pub open spec fn allowed_by_partial_coverage<Q, V, C>(
    s: ServingSemantics<Q, V, C>,
    q: Q,
    events: Seq<Event<C>>,
    y: Seq<V>,
    clean: ISet<nat>,
) -> bool {
    &&& (s.admits)(q)
    &&& forall|i: int| 0 <= i < y.len() ==> (s.valid)(#[trigger] y[i])
    &&& exists|r: Response<C>| #[trigger]
        prefix(events, r) && ordered_tokens(s, r, y) && (s.cut)(q, r, y)
    &&& exists|seed: u64| #[trigger]
        explained_on_clean(s, q, seed, y, clean) && ((s.seed)(q) matches Some(z) ==> seed == z)
}

/// Fabricated `[1, 1]` stream for prompt `P` used by the missing-coverage control.
pub open spec fn fabricated_events() -> Seq<Event<ClientChunk>> {
    seq![
        Event::Chunk(settled_chunk(1, 0)),
        Event::Chunk(settled_chunk(1, 1)),
        Event::End { done: true },
    ]
}

/// Fabricated `[1, 1]` model outputs for prompt `P` used by the missing-coverage control.
pub open spec fn fabricated_outputs() -> Seq<ModelOutput> {
    seq![ModelOutput { token: 1 }, ModelOutput { token: 1 }]
}

/// Without a full-coverage premise (`forall|i| i < y.len() ==> clean.contains(i)`), an
/// existentially chosen `clean` set accepts completely fabricated outputs `[1, 1]` for prompt `P`
/// via `clean = ISet::empty()`, whereas full-coverage `allowed_by` rejects them.
pub proof fn control_missing_coverage_premise()
    ensures
        exists|clean: ISet<nat>| #[trigger]
            allowed_by_partial_coverage(
                tiny_semantics(),
                req_p(),
                fabricated_events(),
                fabricated_outputs(),
                clean,
            ),
        !allowed_by(tiny_semantics(), req_p(), fabricated_events(), fabricated_outputs()),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = tiny_semantics();
    let y = fabricated_outputs();
    let r = Response { chunks: seq![settled_chunk(1, 0), settled_chunk(1, 1)], done: true };
    let events = fabricated_events();
    assert(prefix(events, r));
    let id_map = |a: (int, int)| a;
    assert(tokens_mapped(s, r, y, id_map)) by {
        assert forall|a: (int, int)| #[trigger] response_token_in_bounds(s, r, a) implies {
            &&& 0 <= id_map(a).0 < y.len()
            &&& 0 <= id_map(a).1 < (s.output_tokens)(y[id_map(a).0]).len()
            &&& (s.chunk_tokens)(r.chunks[a.0])[a.1] == (s.output_tokens)(y[id_map(a).0])[id_map(
                a,
            ).1]
        } by {
            assert(a.1 == 0);
            if a.0 == 0 {
                assert(r.chunks[0].token == y[0].token);
            } else {
                assert(a.0 == 1);
                assert(r.chunks[1].token == y[1].token);
            }
        }
    }
    assert(ordered_tokens(s, r, y));
    assert(tiny_cut(req_p(), r, y));

    let none = ISet::<nat>::empty();
    assert(explained_on_clean(s, req_p(), 0u64, y, none));
    assert(allowed_by_partial_coverage(s, req_p(), events, y, none));

    if allowed_by(s, req_p(), events, y) {
        let seed = choose|seed: u64| #[trigger]
            all_explained(s, req_p(), seed, y) && ((s.seed)(req_p()) matches Some(z) ==> seed == z);
        assert((s.explains)(req_p(), seed, y, 0nat));
        let sc0 = crate::tiny_model::tiny_scores(Prompt::P, y, 0);
        assert(sc0 == seq![2int, 2int, 0int]);
        assert(sc0[0] < sc0[1]);
    }
}

} // verus!
