//! Tiny deterministic two-output model exercising the serving specification
//! (`coral_spec::serving::response_semantics`).
//!
//! Uses distinct types for `Q` (`Request`), `V` (`ModelOutput`), and `C` (`ClientChunk`) to
//! verify generic type inference without any Coral-internal types.
//!
//! Model behavior (vocabulary `{0, 1, 2}`, ties broken to the lowest token ID):
//! - Prompt `P`:
//!   - position 0: scores `[2, 2, 0]` -> winner `0`
//!   - position 1 after token `0`: scores `[0, 1, 3]` -> winner `2`
//!   - unique completed sequence: `[0, 2]`
//! - Prompt `Q`:
//!   - position 0: scores `[0, 3, 1]` -> winner `1`
//!   - position 1 after token `1`: scores `[2, 0, 1]` -> winner `0`
//!   - unique completed sequence: `[1, 0]`
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response_semantics::{
    Event, Response, ServingSemantics, all_explained, allowed_by, answer_allowed, answered,
    ordered_tokens, prefix, response_token_in_bounds, token_pos_before, tokens_mapped,
};
use vstd::prelude::*;

verus! {

/// Prompt selector for the tiny two-output model.
pub ghost enum Prompt {
    P,
    Q,
}

/// Request type `Q` (distinct from `V` and `C`).
pub ghost struct Request {
    pub prompt: Prompt,
    pub admitted: bool,
}

/// Model output type `V` (distinct from `Q` and `C`).
pub ghost struct ModelOutput {
    pub token: int,
}

/// Client chunk type `C` (distinct from `Q` and `V`).
pub ghost struct ClientChunk {
    pub token: int,
    pub offset: nat,
    pub settled: bool,
}

/// Scores produced by the tiny deterministic model at position `pos` given prior outputs `y`.
pub open spec fn tiny_scores(prompt: Prompt, y: Seq<ModelOutput>, pos: nat) -> Seq<int> {
    match prompt {
        Prompt::P => {
            if pos == 0 {
                seq![2int, 2int, 0int]
            } else if pos == 1 && y.len() > 0 && y[0].token == 0 {
                seq![0int, 1int, 3int]
            } else {
                seq![0int, 0int, 0int]
            }
        },
        Prompt::Q => {
            if pos == 0 {
                seq![0int, 3int, 1int]
            } else if pos == 1 && y.len() > 0 && y[0].token == 1 {
                seq![2int, 0int, 1int]
            } else {
                seq![0int, 0int, 0int]
            }
        },
    }
}

/// Deterministic argmax with ties broken to the lowest index.
pub open spec fn is_argmax_lowest(scores: Seq<int>, tok: int) -> bool {
    &&& 0 <= tok < scores.len()
    &&& forall|j: int| 0 <= j < scores.len() ==> scores[j] <= scores[tok]
    &&& forall|j: int| 0 <= j < tok ==> scores[j] < scores[tok]
}

/// Cut rule: exactly two outputs, one settled chunk per token at the matching offset, finished.
pub open spec fn tiny_cut(_q: Request, r: Response<ClientChunk>, y: Seq<ModelOutput>) -> bool {
    &&& y.len() == 2
    &&& r.done
    &&& r.chunks.len() == 2
    &&& r.chunks[0] == ClientChunk { token: y[0].token, offset: 0, settled: true }
    &&& r.chunks[1] == ClientChunk { token: y[1].token, offset: 1, settled: true }
}

/// Semantic interpretation of the tiny deterministic two-output model.
pub open spec fn tiny_semantics() -> ServingSemantics<Request, ModelOutput, ClientChunk> {
    ServingSemantics {
        admits: |q: Request| q.admitted,
        valid: |v: ModelOutput| 0 <= v.token < 3,
        seed: |_q: Request| None,
        explains: |q: Request, _seed: u64, y: Seq<ModelOutput>, i: nat|
            i < y.len() && is_argmax_lowest(tiny_scores(q.prompt, y, i), y[i as int].token),
        cut: |q: Request, r: Response<ClientChunk>, y: Seq<ModelOutput>| tiny_cut(q, r, y),
        output_tokens: |v: ModelOutput| seq![v.token],
        chunk_tokens: |c: ClientChunk| seq![c.token],
    }
}

pub open spec fn req_p() -> Request {
    Request { prompt: Prompt::P, admitted: true }
}

pub open spec fn req_q() -> Request {
    Request { prompt: Prompt::Q, admitted: true }
}

pub open spec fn req_unadmitted(prompt: Prompt) -> Request {
    Request { prompt, admitted: false }
}

pub open spec fn settled_chunk(token: int, offset: nat) -> ClientChunk {
    ClientChunk { token, offset, settled: true }
}

/// Helper: for `P`, any 2-output sequence explained at positions 0 and 1 must be `[0, 2]`.
proof fn lemma_p_unique_outputs(seed: u64, y: Seq<ModelOutput>)
    requires
        y.len() == 2,
        all_explained(tiny_semantics(), req_p(), seed, y),
    ensures
        y[0].token == 0,
        y[1].token == 2,
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = tiny_semantics();
    assert((s.explains)(req_p(), seed, y, 0nat));
    let sc0 = tiny_scores(Prompt::P, y, 0);
    assert(sc0 == seq![2int, 2int, 0int]);
    assert(is_argmax_lowest(sc0, y[0].token));
    if y[0].token == 1 {
        assert(sc0[0] < sc0[1]);
    } else if y[0].token == 2 {
        assert(sc0[0] <= sc0[2]);
    }
    assert(y[0].token == 0);

    assert((s.explains)(req_p(), seed, y, 1nat));
    let sc1 = tiny_scores(Prompt::P, y, 1);
    assert(sc1 == seq![0int, 1int, 3int]);
    assert(is_argmax_lowest(sc1, y[1].token));
    if y[1].token == 0 {
        assert(sc1[2] <= sc1[0]);
    } else if y[1].token == 1 {
        assert(sc1[2] <= sc1[1]);
    }
    assert(y[1].token == 2);
}

/// Helper: for `Q`, any 2-output sequence explained at position 0 has `y[0].token == 1`.
proof fn lemma_q_first_output(seed: u64, y: Seq<ModelOutput>)
    requires
        y.len() == 2,
        all_explained(tiny_semantics(), req_q(), seed, y),
    ensures
        y[0].token == 1,
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = tiny_semantics();
    assert((s.explains)(req_q(), seed, y, 0nat));
    let sc0 = tiny_scores(Prompt::Q, y, 0);
    assert(sc0 == seq![0int, 3int, 1int]);
    assert(is_argmax_lowest(sc0, y[0].token));
    if y[0].token == 0 {
        assert(sc0[1] <= sc0[0]);
    } else if y[0].token == 2 {
        assert(sc0[1] <= sc0[2]);
    }
    assert(y[0].token == 1);
}

/// Helper: identity position map satisfies `ordered_tokens` for a 2-chunk response matching `y`.
proof fn lemma_two_token_ordered(r: Response<ClientChunk>, y: Seq<ModelOutput>)
    requires
        tiny_cut(req_p(), r, y),
    ensures
        ordered_tokens(tiny_semantics(), r, y),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = tiny_semantics();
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
}

// ============================================================================
// Positive examples
// ============================================================================
/// Positive 1: Completed `[0, 2]` with `End { done: true }` is allowed for prompt `P`.
pub proof fn positive_p_completed()
    ensures
        answer_allowed(
            tiny_semantics(),
            req_p(),
            seq![
                Event::Chunk(settled_chunk(0, 0)),
                Event::Chunk(settled_chunk(2, 1)),
                Event::End { done: true },
            ],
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
    let y = seq![ModelOutput { token: 0 }, ModelOutput { token: 2 }];
    let r = Response { chunks: seq![settled_chunk(0, 0), settled_chunk(2, 1)], done: true };
    let events = seq![
        Event::Chunk(settled_chunk(0, 0)),
        Event::Chunk(settled_chunk(2, 1)),
        Event::End { done: true },
    ];
    assert(prefix(events, r));
    lemma_two_token_ordered(r, y);
    assert((s.cut)(req_p(), r, y));
    assert(all_explained(s, req_p(), 0u64, y)) by {
        assert forall|i: nat| i < y.len() implies #[trigger] (s.explains)(req_p(), 0u64, y, i) by {
            if i == 0 {
                assert(tiny_scores(Prompt::P, y, 0) == seq![2int, 2int, 0int]);
            } else {
                assert(i == 1);
                assert(tiny_scores(Prompt::P, y, 1) == seq![0int, 1int, 3int]);
            }
        }
    }
    assert(allowed_by(s, req_p(), events, y));
}

/// Positive 2: Observed first chunk `[0]` (without `End`) is allowed as a prefix for prompt `P`.
pub proof fn positive_p_first_chunk_prefix()
    ensures
        answer_allowed(tiny_semantics(), req_p(), seq![Event::Chunk(settled_chunk(0, 0))]),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = tiny_semantics();
    let y = seq![ModelOutput { token: 0 }, ModelOutput { token: 2 }];
    let r = Response { chunks: seq![settled_chunk(0, 0), settled_chunk(2, 1)], done: true };
    let events = seq![Event::Chunk(settled_chunk(0, 0))];
    assert(prefix(events, r));
    lemma_two_token_ordered(r, y);
    assert((s.cut)(req_p(), r, y));
    assert(all_explained(s, req_p(), 0u64, y)) by {
        assert forall|i: nat| i < y.len() implies #[trigger] (s.explains)(req_p(), 0u64, y, i) by {
            if i == 0 {
                assert(tiny_scores(Prompt::P, y, 0) == seq![2int, 2int, 0int]);
            } else {
                assert(i == 1);
                assert(tiny_scores(Prompt::P, y, 1) == seq![0int, 1int, 3int]);
            }
        }
    }
    assert(allowed_by(s, req_p(), events, y));
}

/// Positive 3: Completed `[1, 0]` with `End { done: true }` is allowed for prompt `Q`.
pub proof fn positive_q_completed()
    ensures
        answer_allowed(
            tiny_semantics(),
            req_q(),
            seq![
                Event::Chunk(settled_chunk(1, 0)),
                Event::Chunk(settled_chunk(0, 1)),
                Event::End { done: true },
            ],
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
    let y = seq![ModelOutput { token: 1 }, ModelOutput { token: 0 }];
    let r = Response { chunks: seq![settled_chunk(1, 0), settled_chunk(0, 1)], done: true };
    let events = seq![
        Event::Chunk(settled_chunk(1, 0)),
        Event::Chunk(settled_chunk(0, 1)),
        Event::End { done: true },
    ];
    assert(prefix(events, r));
    lemma_two_token_ordered(r, y);
    assert((s.cut)(req_q(), r, y));
    assert(all_explained(s, req_q(), 0u64, y)) by {
        assert forall|i: nat| i < y.len() implies #[trigger] (s.explains)(req_q(), 0u64, y, i) by {
            if i == 0 {
                assert(tiny_scores(Prompt::Q, y, 0) == seq![0int, 3int, 1int]);
            } else {
                assert(i == 1);
                assert(tiny_scores(Prompt::Q, y, 1) == seq![2int, 0int, 1int]);
            }
        }
    }
    assert(allowed_by(s, req_q(), events, y));
}

/// Positive 4: Empty observation `[]` is allowed even when admission is false.
pub proof fn positive_empty_even_unadmitted()
    ensures
        answer_allowed(
            tiny_semantics(),
            req_unadmitted(Prompt::P),
            Seq::<Event<ClientChunk>>::empty(),
        ),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let events = Seq::<Event<ClientChunk>>::empty();
    let r = Response { chunks: Seq::<ClientChunk>::empty(), done: false };
    assert(prefix(events, r));
    assert(!answered(events));
}

/// Positive 5: `[End { done: false }]` is allowed even when admission is false.
pub proof fn positive_unfinished_end_even_unadmitted()
    ensures
        answer_allowed(
            tiny_semantics(),
            req_unadmitted(Prompt::P),
            seq![Event::End { done: false }],
        ),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let events = seq![Event::End { done: false }];
    let r = Response { chunks: Seq::<ClientChunk>::empty(), done: false };
    assert(prefix(events, r));
    assert(!answered(events));
}

// ============================================================================
// Rejection examples
// ============================================================================
/// Rejection 1: `[0, 1]` for prompt `P` is rejected for EVERY proposed hidden sequence `y`.
pub proof fn reject_p_wrong_second_token_all_y(y: Seq<ModelOutput>)
    ensures
        !allowed_by(
            tiny_semantics(),
            req_p(),
            seq![
                Event::Chunk(settled_chunk(0, 0)),
                Event::Chunk(settled_chunk(1, 1)),
                Event::End { done: true },
            ],
            y,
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
        Event::Chunk(settled_chunk(0, 0)),
        Event::Chunk(settled_chunk(1, 1)),
        Event::End { done: true },
    ];
    if allowed_by(s, req_p(), events, y) {
        let r = choose|r: Response<ClientChunk>| #[trigger]
            prefix(events, r) && ordered_tokens(s, r, y) && (s.cut)(req_p(), r, y);
        let seed = choose|seed: u64| #[trigger]
            all_explained(s, req_p(), seed, y) && ((s.seed)(req_p()) matches Some(z) ==> seed == z);
        lemma_p_unique_outputs(seed, y);
        assert(events[1] == Event::Chunk(settled_chunk(1, 1)));
        assert(r.chunks[1] == settled_chunk(1, 1));
        assert(r.chunks[1].token == y[1].token);
    }
}

/// Rejection 1b: `[0, 1]` for prompt `P` fails `answer_allowed`.
pub proof fn reject_p_wrong_second_token()
    ensures
        !answer_allowed(
            tiny_semantics(),
            req_p(),
            seq![
                Event::Chunk(settled_chunk(0, 0)),
                Event::Chunk(settled_chunk(1, 1)),
                Event::End { done: true },
            ],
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
        Event::Chunk(settled_chunk(0, 0)),
        Event::Chunk(settled_chunk(1, 1)),
        Event::End { done: true },
    ];
    assert(events[0] is Chunk);
    assert(answered(events));
    if answer_allowed(s, req_p(), events) {
        let y = choose|y: Seq<ModelOutput>| #[trigger] allowed_by(s, req_p(), events, y);
        reject_p_wrong_second_token_all_y(y);
    }
}

/// Rejection 2: `[0, 2]` for prompt `Q` is rejected (`Q` starts with token `1`).
pub proof fn reject_q_p_output()
    ensures
        !answer_allowed(
            tiny_semantics(),
            req_q(),
            seq![
                Event::Chunk(settled_chunk(0, 0)),
                Event::Chunk(settled_chunk(2, 1)),
                Event::End { done: true },
            ],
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
        Event::Chunk(settled_chunk(0, 0)),
        Event::Chunk(settled_chunk(2, 1)),
        Event::End { done: true },
    ];
    assert(events[0] is Chunk);
    assert(answered(events));
    if answer_allowed(s, req_q(), events) {
        let y = choose|y: Seq<ModelOutput>| #[trigger] allowed_by(s, req_q(), events, y);
        let r = choose|r: Response<ClientChunk>| #[trigger]
            prefix(events, r) && ordered_tokens(s, r, y) && (s.cut)(req_q(), r, y);
        let seed = choose|seed: u64| #[trigger]
            all_explained(s, req_q(), seed, y) && ((s.seed)(req_q()) matches Some(z) ==> seed == z);
        lemma_q_first_output(seed, y);
        assert(events[0] == Event::Chunk(settled_chunk(0, 0)));
        assert(r.chunks[0] == settled_chunk(0, 0));
        assert(r.chunks[0].token == y[0].token);
    }
}

/// Rejection 3a: Duplicate token position is rejected directly by `ordered_tokens`.
pub proof fn reject_duplicate_token_position()
    ensures
        !ordered_tokens(
            tiny_semantics(),
            Response { chunks: seq![settled_chunk(0, 0), settled_chunk(0, 1)], done: true },
            seq![ModelOutput { token: 0 }],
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
    let r = Response { chunks: seq![settled_chunk(0, 0), settled_chunk(0, 1)], done: true };
    let y = seq![ModelOutput { token: 0 }];
    if ordered_tokens(s, r, y) {
        let from = choose|from: spec_fn((int, int)) -> (int, int)| #[trigger]
            tokens_mapped(s, r, y, from);
        let a = (0int, 0int);
        let b = (1int, 0int);
        assert(response_token_in_bounds(s, r, a));
        assert(response_token_in_bounds(s, r, b));
        assert(token_pos_before(a, b));
        assert(token_pos_before(from(a), from(b)));
        assert(from(a).0 == 0 && from(a).1 == 0);
        assert(from(b).0 == 0 && from(b).1 == 0);
    }
}

/// Rejection 3b: Reversed token positions `[2, 0]` against `y = [0, 2]` are rejected directly by
/// `ordered_tokens`.
pub proof fn reject_reversed_token_positions()
    ensures
        !ordered_tokens(
            tiny_semantics(),
            Response { chunks: seq![settled_chunk(2, 0), settled_chunk(0, 1)], done: true },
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
    let s = tiny_semantics();
    let r = Response { chunks: seq![settled_chunk(2, 0), settled_chunk(0, 1)], done: true };
    let y = seq![ModelOutput { token: 0 }, ModelOutput { token: 2 }];
    if ordered_tokens(s, r, y) {
        let from = choose|from: spec_fn((int, int)) -> (int, int)| #[trigger]
            tokens_mapped(s, r, y, from);
        let a = (0int, 0int);
        let b = (1int, 0int);
        assert(response_token_in_bounds(s, r, a));
        assert(response_token_in_bounds(s, r, b));
        assert(token_pos_before(a, b));
        assert(token_pos_before(from(a), from(b)));
        assert(from(a).0 == 1);
        assert(from(b).0 == 0);
    }
}

/// Rejection 4: Content after `End` is rejected regardless of admission (`done = false` or `true`).
pub proof fn reject_content_after_end(q: Request, done: bool)
    ensures
        !answer_allowed(
            tiny_semantics(),
            q,
            seq![Event::End { done }, Event::Chunk(settled_chunk(0, 0))],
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
    let events = seq![Event::End { done }, Event::Chunk(settled_chunk(0, 0))];
    if answer_allowed(s, q, events) {
        let r = choose|r: Response<ClientChunk>| #[trigger] prefix(events, r);
        assert(events[0] == Event::<ClientChunk>::End { done });
        assert(0 == events.len() - 1);
    }
}

/// Rejection 5a: Successful empty end `[End { done: true }]` is rejected for admitted `P`.
pub proof fn reject_successful_empty_end_admitted()
    ensures
        !answer_allowed(tiny_semantics(), req_p(), seq![Event::End { done: true }]),
{
    reveal(prefix);
    reveal(answered);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = tiny_semantics();
    let events = seq![Event::End { done: true }];
    assert(events[0] == Event::<ClientChunk>::End { done: true });
    assert(answered(events));
    if answer_allowed(s, req_p(), events) {
        let y = choose|y: Seq<ModelOutput>| #[trigger] allowed_by(s, req_p(), events, y);
        let r = choose|r: Response<ClientChunk>| #[trigger]
            prefix(events, r) && ordered_tokens(s, r, y) && (s.cut)(req_p(), r, y);
        assert(0 == r.chunks.len());
        assert(r.chunks.len() == 2);
    }
}

/// Rejection 5b: Successful empty end `[End { done: true }]` cannot pass with false admission.
pub proof fn reject_successful_empty_end_unadmitted()
    ensures
        !answer_allowed(
            tiny_semantics(),
            req_unadmitted(Prompt::P),
            seq![Event::End { done: true }],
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
    let q = req_unadmitted(Prompt::P);
    let events = seq![Event::End { done: true }];
    assert(events[0] == Event::<ClientChunk>::End { done: true });
    assert(answered(events));
    if answer_allowed(s, q, events) {
        let y = choose|y: Seq<ModelOutput>| #[trigger] allowed_by(s, q, events, y);
        assert((s.admits)(q));
    }
}

/// Rejection 6: Mismatched `settled` flag is rejected.
pub proof fn reject_mismatched_settled_flag()
    ensures
        !answer_allowed(
            tiny_semantics(),
            req_p(),
            seq![Event::Chunk(ClientChunk { token: 0, offset: 0, settled: false })],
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
    let bad = ClientChunk { token: 0, offset: 0, settled: false };
    let events = seq![Event::Chunk(bad)];
    assert(events[0] is Chunk);
    assert(answered(events));
    if answer_allowed(s, req_p(), events) {
        let y = choose|y: Seq<ModelOutput>| #[trigger] allowed_by(s, req_p(), events, y);
        let r = choose|r: Response<ClientChunk>| #[trigger]
            prefix(events, r) && ordered_tokens(s, r, y) && (s.cut)(req_p(), r, y);
        assert(r.chunks[0] == bad);
        assert(r.chunks[0].settled);
    }
}

/// Rejection 7: Chunk offset drift is rejected.
pub proof fn reject_chunk_offset_drift()
    ensures
        !answer_allowed(
            tiny_semantics(),
            req_p(),
            seq![
                Event::Chunk(settled_chunk(0, 0)),
                Event::Chunk(settled_chunk(2, 2)),
                Event::End { done: true },
            ],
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
        Event::Chunk(settled_chunk(0, 0)),
        Event::Chunk(settled_chunk(2, 2)),
        Event::End { done: true },
    ];
    assert(events[0] is Chunk);
    assert(answered(events));
    if answer_allowed(s, req_p(), events) {
        let y = choose|y: Seq<ModelOutput>| #[trigger] allowed_by(s, req_p(), events, y);
        let r = choose|r: Response<ClientChunk>| #[trigger]
            prefix(events, r) && ordered_tokens(s, r, y) && (s.cut)(req_p(), r, y);
        assert(events[1] == Event::Chunk(settled_chunk(2, 2)));
        assert(r.chunks[1] == settled_chunk(2, 2));
        assert(r.chunks[1].offset == 1);
    }
}

} // verus!
