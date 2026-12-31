//! **Coral adapter and equivalence proofs for the generic serving specification.**
//!
//! Specializes `coral_spec::serving::response_semantics::ServingSemantics` to Coral's `ReqInput`,
//! `TensorDataV`, and `ChunkV` for a fixed `Reference` and `ClaimRule`, and proves five lemmas:
//! 1. `lemma_answer_by_all_indices`: upgrades `answer_by` from any set of explained outputs that
//!    has all of `0..y.len()` to `ISet::full()`.
//! 2. `lemma_events`: `prefix` iff `first_of` and `answered` iff `was_answered` under pointwise
//!    event mapping.
//! 3. `lemma_order`: `ordered_tokens` iff `output_tokens_in_order` via per-map equivalence to
//!    `tokens_placed`.
//! 4. `lemma_allowed_by_iff`: `allowed_by` iff `answer_by` of all outputs, for fixed `y`.
//! 5. `lemma_answer_iff`: `answer_allowed` iff `answer_explained` of all outputs.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{
    OutputExplanation, Reference, SeededRequest, answer_by, answer_explained, each_explained,
    explains_output, first_of, was_answered,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::ClaimRule;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    ClientOutput, ItemV, comes_before, output_has_token, output_tokens_in_order, tokens_placed,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ChunkV, ReqInput};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response_semantics::{
    Event, Response, ServingSemantics, all_explained, allowed_by, answer_allowed, answered,
    ordered_tokens, prefix, response_token_in_bounds, token_pos_before, tokens_mapped,
};
#[cfg(verus_keep_ghost)]
pub use coral_spec::serving::coral_semantics::{coral_semantics, events_of, item_to_event};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Helper conversions
/// Converts a Coral `ClientOutput` into a generic `Response<ChunkV>` by field equality.
#[verifier::opaque]
pub open spec fn response_of(x: ClientOutput) -> Response<ChunkV> {
    Response { chunks: x.chunks, done: x.done }
}

/// Converts a generic `Response<ChunkV>` into a Coral `ClientOutput` by field equality.
#[verifier::opaque]
pub open spec fn client_output_of(r: Response<ChunkV>) -> ClientOutput {
    ClientOutput { chunks: r.chunks, done: r.done }
}

// ---------------------------------------------------------------- Lemma 1: All outputs
/// When `clean` contains every index in `0..y.len()`,
/// `answer_by` holds with `ISet::full()`. Retains the existing seed and client-output witnesses.
pub proof fn lemma_answer_by_all_indices(
    m: Reference,
    rule: ClaimRule,
    request: ReqInput,
    items: Seq<ItemV>,
    y: Seq<TensorDataV>,
    clean: ISet<nat>,
)
    requires
        answer_by(m, rule, request, items, y, clean),
        forall|i: nat| i < y.len() ==> clean.contains(i),
    ensures
        answer_by(m, rule, request, items, y, ISet::full()),
{
    reveal(answer_by);
    reveal(each_explained);
    let seed: u64 = choose|seed: u64| #[trigger]
        each_explained(m, rule, SeededRequest { input: request, seed }, y, clean) && ((rule.seed)(
            request,
        ) matches Some(s) ==> seed == s);
    let q = SeededRequest { input: request, seed };
    assert(each_explained(m, rule, q, y, ISet::full())) by {
        assert forall|i: nat|
            i < y.len() && #[trigger] ISet::<nat>::full().contains(i) implies exists|
            x: OutputExplanation,
        | #[trigger]
            explains_output(m, rule, q, y, i, x) by {
            assert(clean.contains(i));
        }
    }
}

// ---------------------------------------------------------------- Lemma 2: Events
/// Forward prefix equivalence: `prefix` on `response_of(x)` iff `first_of` on `x`.
pub proof fn lemma_prefix_iff(items: Seq<ItemV>, x: ClientOutput)
    ensures
        prefix(events_of(items), response_of(x)) <==> first_of(items, x),
{
    reveal(events_of);
    reveal(item_to_event);
    reveal(response_of);
    reveal(first_of);
    reveal(prefix);
    let evs = events_of(items);
    let r = response_of(x);
    if prefix(evs, r) {
        assert forall|i: int| 0 <= i < items.len() implies match #[trigger] items[i] {
            ItemV::Chunk(c) => i < x.chunks.len() && c == x.chunks[i],
            ItemV::End { done } => i == x.chunks.len() && i == items.len() - 1 && done == x.done,
        } by {
            assert(evs[i] == item_to_event(items[i]));
            match items[i] {
                ItemV::Chunk(c) => {
                    assert(evs[i] == Event::Chunk(c));
                },
                ItemV::End { done } => {
                    assert(evs[i] == Event::<ChunkV>::End { done });
                },
            }
        }
    }
    if first_of(items, x) {
        assert forall|i: int| 0 <= i < evs.len() implies match #[trigger] evs[i] {
            Event::Chunk(c) => i < r.chunks.len() && c == r.chunks[i],
            Event::End { done } => i == r.chunks.len() && i == evs.len() - 1 && done == r.done,
        } by {
            assert(evs[i] == item_to_event(items[i]));
            match items[i] {
                ItemV::Chunk(c) => {
                    assert(evs[i] == Event::Chunk(c));
                },
                ItemV::End { done } => {
                    assert(evs[i] == Event::<ChunkV>::End { done });
                },
            }
        }
    }
}

/// Reverse prefix equivalence: `prefix` on `r` iff `first_of` on `client_output_of(r)`.
pub proof fn lemma_prefix_rev_iff(items: Seq<ItemV>, r: Response<ChunkV>)
    ensures
        prefix(events_of(items), r) <==> first_of(items, client_output_of(r)),
{
    reveal(response_of);
    reveal(client_output_of);
    let x = client_output_of(r);
    assert(response_of(x) == r);
    lemma_prefix_iff(items, x);
}

/// Answered equivalence: `answered` on `events_of(items)` iff `was_answered` on `items`.
pub proof fn lemma_answered_iff(items: Seq<ItemV>)
    ensures
        answered(events_of(items)) <==> was_answered(items),
{
    reveal(events_of);
    reveal(item_to_event);
    reveal(was_answered);
    reveal(answered);
    let evs = events_of(items);
    if answered(evs) {
        let i: int = choose|i: int|
            0 <= i < evs.len() && ((#[trigger] evs[i]) is Chunk || evs[i] matches Event::End {
                done: true,
            });
        assert(evs[i] == item_to_event(items[i]));
        match items[i] {
            ItemV::Chunk(_c) => {
                assert(0 <= i < items.len() && items[i] is Chunk);
            },
            ItemV::End { done } => {
                assert(done);
                assert(0 <= i < items.len() && items[i] == ItemV::End { done: true });
            },
        }
    }
    if was_answered(items) {
        let i: int = choose|i: int|
            0 <= i < items.len() && ((#[trigger] items[i]) is Chunk || items[i] == ItemV::End {
                done: true,
            });
        assert(evs[i] == item_to_event(items[i]));
        match items[i] {
            ItemV::Chunk(_c) => {
                assert(0 <= i < evs.len() && evs[i] is Chunk);
            },
            ItemV::End { done } => {
                assert(done);
                assert(0 <= i < evs.len() && evs[i] matches Event::End { done: true });
            },
        }
    }
}

/// Combined event and response conversion equivalence.
pub proof fn lemma_events(items: Seq<ItemV>, x: ClientOutput, r: Response<ChunkV>)
    ensures
        client_output_of(response_of(x)) == x,
        response_of(client_output_of(r)) == r,
        prefix(events_of(items), response_of(x)) <==> first_of(items, x),
        prefix(events_of(items), r) <==> first_of(items, client_output_of(r)),
        answered(events_of(items)) <==> was_answered(items),
{
    reveal(response_of);
    reveal(client_output_of);
    lemma_prefix_iff(items, x);
    lemma_prefix_rev_iff(items, r);
    lemma_answered_iff(items);
}

// ---------------------------------------------------------------- Lemma 3: Token order
/// Per-map equivalence between `tokens_mapped` and `tokens_placed`.
pub proof fn lemma_tokens_mapped_iff(
    m: Reference,
    rule: ClaimRule,
    x: ClientOutput,
    y: Seq<TensorDataV>,
    from: spec_fn((int, int)) -> (int, int),
)
    ensures
        tokens_mapped(coral_semantics(m, rule), response_of(x), y, from) <==> tokens_placed(
            x,
            y,
            from,
        ),
{
    reveal(coral_semantics);
    reveal(response_of);
    reveal(tokens_placed);
    reveal(tokens_mapped);
    let s = coral_semantics(m, rule);
    let r = response_of(x);
    assert forall|a: (int, int)|
        #![trigger response_token_in_bounds(s, r, a)]
        #![trigger output_has_token(x, a)]
        response_token_in_bounds(s, r, a) <==> output_has_token(x, a) by {
        if 0 <= a.0 < x.chunks.len() {
            assert(r.chunks[a.0] == x.chunks[a.0]);
            assert((s.chunk_tokens)(r.chunks[a.0]) == TensorDataV::words(x.chunks[a.0].data));
        }
    }
    if tokens_mapped(s, r, y, from) {
        assert forall|a: (int, int)| #[trigger] output_has_token(x, a) implies 0 <= from(a).0
            < y.len() && 0 <= from(a).1 < TensorDataV::words(y[from(a).0]).len()
            && TensorDataV::words(x.chunks[a.0].data)[a.1] == TensorDataV::words(y[from(a).0])[from(
            a,
        ).1] by {
            assert(response_token_in_bounds(s, r, a));
            let src = from(a);
            assert(0 <= src.0 < y.len());
            assert((s.output_tokens)(y[src.0]) == TensorDataV::words(y[src.0]));
            assert((s.chunk_tokens)(r.chunks[a.0]) == TensorDataV::words(x.chunks[a.0].data));
        }
        assert forall|a: (int, int), b: (int, int)| #[trigger]
            output_has_token(x, a) && #[trigger] output_has_token(x, b) && comes_before(
                a,
                b,
            ) implies comes_before(from(a), from(b)) by {
            assert(response_token_in_bounds(s, r, a));
            assert(response_token_in_bounds(s, r, b));
            assert(token_pos_before(a, b));
            assert(token_pos_before(from(a), from(b)));
        }
    }
    if tokens_placed(x, y, from) {
        assert forall|a: (int, int)| #[trigger] response_token_in_bounds(s, r, a) implies {
            let src = from(a);
            &&& 0 <= src.0 < y.len()
            &&& 0 <= src.1 < (s.output_tokens)(y[src.0]).len()
            &&& (s.chunk_tokens)(r.chunks[a.0])[a.1] == (s.output_tokens)(y[src.0])[src.1]
        } by {
            assert(output_has_token(x, a));
            let src = from(a);
            assert(0 <= src.0 < y.len());
            assert((s.output_tokens)(y[src.0]) == TensorDataV::words(y[src.0]));
            assert((s.chunk_tokens)(r.chunks[a.0]) == TensorDataV::words(x.chunks[a.0].data));
        }
        assert forall|a: (int, int), b: (int, int)| #[trigger]
            response_token_in_bounds(s, r, a) && #[trigger] response_token_in_bounds(s, r, b)
                && token_pos_before(a, b) implies token_pos_before(from(a), from(b)) by {
            assert(output_has_token(x, a));
            assert(output_has_token(x, b));
            assert(comes_before(a, b));
            assert(comes_before(from(a), from(b)));
        }
    }
}

/// Existential token-order equivalence: `ordered_tokens` iff `output_tokens_in_order`.
pub proof fn lemma_order(m: Reference, rule: ClaimRule, x: ClientOutput, y: Seq<TensorDataV>)
    ensures
        ordered_tokens(coral_semantics(m, rule), response_of(x), y) <==> output_tokens_in_order(
            x,
            y,
        ),
{
    reveal(output_tokens_in_order);
    reveal(ordered_tokens);
    let s = coral_semantics(m, rule);
    let r = response_of(x);
    if ordered_tokens(s, r, y) {
        let from = choose|from: spec_fn((int, int)) -> (int, int)| #[trigger]
            tokens_mapped(s, r, y, from);
        lemma_tokens_mapped_iff(m, rule, x, y, from);
        assert(tokens_placed(x, y, from));
    }
    if output_tokens_in_order(x, y) {
        let from = choose|from: spec_fn((int, int)) -> (int, int)| #[trigger]
            tokens_placed(x, y, from);
        lemma_tokens_mapped_iff(m, rule, x, y, from);
        assert(tokens_mapped(s, r, y, from));
    }
}

// ---------------------------------------------------------------- Lemma 4: allowed_by iff
// answer_by
/// Equivalence between `all_explained` and `each_explained` of all outputs, for a fixed seed.
pub proof fn lemma_all_explained_iff(
    m: Reference,
    rule: ClaimRule,
    request: ReqInput,
    seed: u64,
    y: Seq<TensorDataV>,
)
    ensures
        all_explained(coral_semantics(m, rule), request, seed, y) <==> each_explained(
            m,
            rule,
            SeededRequest { input: request, seed },
            y,
            ISet::full(),
        ),
{
    reveal(coral_semantics);
    reveal(each_explained);
    reveal(all_explained);
    let s = coral_semantics(m, rule);
    let q = SeededRequest { input: request, seed };
    if all_explained(s, request, seed, y) {
        assert forall|i: nat|
            i < y.len() && #[trigger] ISet::<nat>::full().contains(i) implies exists|
            x: OutputExplanation,
        | #[trigger]
            explains_output(m, rule, q, y, i, x) by {
            assert((s.explains)(request, seed, y, i));
        }
    }
    if each_explained(m, rule, q, y, ISet::full()) {
        assert forall|i: nat| i < y.len() implies #[trigger] (s.explains)(request, seed, y, i) by {
            assert(ISet::<nat>::full().contains(i));
        }
    }
}

/// For fixed `y`, `allowed_by` under `coral_semantics` is equivalent to `answer_by` of all outputs.
pub proof fn lemma_allowed_by_iff(
    m: Reference,
    rule: ClaimRule,
    request: ReqInput,
    items: Seq<ItemV>,
    y: Seq<TensorDataV>,
)
    ensures
        allowed_by(coral_semantics(m, rule), request, events_of(items), y) <==> answer_by(
            m,
            rule,
            request,
            items,
            y,
            ISet::full(),
        ),
{
    reveal(answer_by);
    reveal(allowed_by);
    reveal(coral_semantics);
    reveal(response_of);
    reveal(client_output_of);
    let s = coral_semantics(m, rule);
    let evs = events_of(items);
    if allowed_by(s, request, evs, y) {
        assert forall|i: int| 0 <= i < y.len() implies rule.valid.contains(#[trigger] y[i]) by {
            assert((s.valid)(y[i]));
        }
        let r = choose|r: Response<ChunkV>| #[trigger]
            prefix(evs, r) && ordered_tokens(s, r, y) && (s.cut)(request, r, y);
        let x = client_output_of(r);
        lemma_events(items, x, r);
        lemma_order(m, rule, x, y);
        assert(first_of(items, x) && output_tokens_in_order(x, y) && (rule.cut)(request, x, y));

        let seed = choose|seed: u64| #[trigger]
            all_explained(s, request, seed, y) && ((s.seed)(request) matches Some(z) ==> seed == z);
        lemma_all_explained_iff(m, rule, request, seed, y);
        assert(each_explained(m, rule, SeededRequest { input: request, seed }, y, ISet::full()) && (
        (rule.seed)(request) matches Some(z) ==> seed == z));
    }
    if answer_by(m, rule, request, items, y, ISet::full()) {
        assert forall|i: int| 0 <= i < y.len() implies (s.valid)(#[trigger] y[i]) by {
            assert(rule.valid.contains(y[i]));
        }
        let x = choose|x: ClientOutput| #[trigger]
            first_of(items, x) && output_tokens_in_order(x, y) && (rule.cut)(request, x, y);
        let r = response_of(x);
        lemma_events(items, x, r);
        lemma_order(m, rule, x, y);
        assert(prefix(evs, r) && ordered_tokens(s, r, y) && (s.cut)(request, r, y));

        let seed = choose|seed: u64| #[trigger]
            each_explained(m, rule, SeededRequest { input: request, seed }, y, ISet::full()) && ((
            rule.seed)(request) matches Some(z) ==> seed == z);
        lemma_all_explained_iff(m, rule, request, seed, y);
        assert(all_explained(s, request, seed, y) && ((s.seed)(request) matches Some(z) ==> seed
            == z));
    }
}

// ---------------------------------------------------------------- Lemma 5: answer_allowed iff
// answer_explained
/// Top-level equivalence: `answer_allowed` under `coral_semantics` is equivalent to
/// `answer_explained` of all outputs (including empty, interrupted, and successful empty streams).
pub proof fn lemma_answer_iff(m: Reference, rule: ClaimRule, request: ReqInput, items: Seq<ItemV>)
    ensures
        answer_allowed(coral_semantics(m, rule), request, events_of(items)) <==> answer_explained(
            m,
            rule,
            request,
            items,
            ISet::full(),
        ),
{
    reveal(answer_explained);
    reveal(answer_allowed);
    let s = coral_semantics(m, rule);
    let evs = events_of(items);

    // Well-formed prefix equivalence before splitting on answered / was_answered.
    assert((exists|r: Response<ChunkV>| #[trigger] prefix(evs, r)) <==> (exists|x: ClientOutput|
     #[trigger]
        first_of(items, x))) by {
        if exists|r: Response<ChunkV>| #[trigger] prefix(evs, r) {
            let r = choose|r: Response<ChunkV>| #[trigger] prefix(evs, r);
            lemma_prefix_rev_iff(items, r);
            assert(first_of(items, client_output_of(r)));
        }
        if exists|x: ClientOutput| #[trigger] first_of(items, x) {
            let x = choose|x: ClientOutput| #[trigger] first_of(items, x);
            lemma_prefix_iff(items, x);
            assert(prefix(evs, response_of(x)));
        }
    }

    lemma_answered_iff(items);

    if answered(evs) {
        if exists|y: Seq<TensorDataV>| #[trigger] allowed_by(s, request, evs, y) {
            let y = choose|y: Seq<TensorDataV>| #[trigger] allowed_by(s, request, evs, y);
            lemma_allowed_by_iff(m, rule, request, items, y);
            assert(answer_by(m, rule, request, items, y, ISet::full()));
        }
        if exists|y: Seq<TensorDataV>| #[trigger]
            answer_by(m, rule, request, items, y, ISet::full()) {
            let y = choose|y: Seq<TensorDataV>| #[trigger]
                answer_by(m, rule, request, items, y, ISet::full());
            lemma_allowed_by_iff(m, rule, request, items, y);
            assert(allowed_by(s, request, evs, y));
        }
    }
}

// ---------------------------------------------------------------- Generic serving falsifier proofs
/// Empty observations satisfy `answer_allowed` even when `s.admits(q)` is false.
pub proof fn lemma_empty_allowed_when_unadmitted<Q, V, C>(s: ServingSemantics<Q, V, C>, q: Q)
    requires
        !(s.admits)(q),
    ensures
        answer_allowed(s, q, Seq::<Event<C>>::empty()),
{
    reveal(prefix);
    reveal(answered);
    reveal(answer_allowed);
    let observed = Seq::<Event<C>>::empty();
    let r = Response::<C> { chunks: Seq::empty(), done: false };
    assert(prefix(observed, r));
    assert(!answered(observed));
}

/// An interrupted stream `[End { done: false }]` satisfies `answer_allowed` even when
/// `s.admits(q)` is false.
pub proof fn lemma_interrupted_end_allowed_when_unadmitted<Q, V, C>(
    s: ServingSemantics<Q, V, C>,
    q: Q,
)
    requires
        !(s.admits)(q),
    ensures
        answer_allowed(s, q, seq![Event::<C>::End { done: false }]),
{
    reveal(prefix);
    reveal(answered);
    reveal(answer_allowed);
    let observed = seq![Event::<C>::End { done: false }];
    let r = Response::<C> { chunks: Seq::empty(), done: false };
    assert(prefix(observed, r));
    assert(!answered(observed));
}

/// A successful empty stream `[End { done: true }]` cannot satisfy `answer_allowed` when
/// `s.admits(q)` is false.
pub proof fn lemma_done_end_rejected_when_unadmitted<Q, V, C>(s: ServingSemantics<Q, V, C>, q: Q)
    requires
        !(s.admits)(q),
    ensures
        !answer_allowed(s, q, seq![Event::<C>::End { done: true }]),
{
    reveal(answered);
    reveal(allowed_by);
    reveal(answer_allowed);
    let observed = seq![Event::<C>::End { done: true }];
    if answer_allowed(s, q, observed) {
        assert(observed[0] matches Event::End { done: true });
        assert(answered(observed));
        let y = choose|y: Seq<V>| allowed_by(s, q, observed, y);
        assert((s.admits)(q));
    }
}

/// A chunk after `End` (`[End { done: false }, Chunk(c)]`) cannot satisfy `answer_allowed`,
/// regardless of `s.admits(q)`.
pub proof fn lemma_chunk_after_end_rejected<Q, V, C>(s: ServingSemantics<Q, V, C>, q: Q, c: C)
    ensures
        !answer_allowed(s, q, seq![Event::End { done: false }, Event::Chunk(c)]),
{
    reveal(prefix);
    reveal(answer_allowed);
    let observed = seq![Event::End { done: false }, Event::Chunk(c)];
    if answer_allowed(s, q, observed) {
        let r = choose|r: Response<C>| prefix(observed, r);
        assert(observed[0] == Event::End::<C> { done: false });
    }
}

} // verus!
