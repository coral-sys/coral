//! **What filled a place in the host's memory** (`filled_right`). For each place in the host cache
//! that the session has a note for (`HostCache::filled`), the record that copied there is on the
//! list, and by its own integers the page that it copied there ends at the step that the note
//! names. For a state, the state is the one after that step. So a copy back that is given a place
//! knows from the step alone whose steps lie there.
//!
//! One form serves both: a state is a page of one position (`copy_numbers`), so its number `first`
//! is the position of its step.
//!
//! It is about the past, and reads only the kinds and the records. Both only grow, so no later call
//! takes it back. That the place still holds that record's bytes is said by the path
//! (`CopiesKept::one_slot`), not here.
//!
//! What is refused: a record that is not on the list, or one that runs steps; another page of the
//! same record; the step one further on; another plan than the record's; a state's place that a
//! record of pages filled; a place of one store of pages that a record of another store's pages
//! filled.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "ghost types, which only proofs read"
    )
)]
use super::copies_written::CopiesKept;
#[cfg(verus_keep_ghost)]
use super::copies_held::offload_in_flight;
#[cfg(verus_keep_ghost)]
use super::copies_written::said_of;
use super::decides::Decides;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::SubmittedAs;
use coral_runtime_execution::session::{
    control::{
        prefix_cache::transfers::{HostCache, FilledBy},
        PageReusePolicy,
    },
    path::open::copies::{CopyPlanContext, CopyOpened, CopyPlans},
};
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ParamId;
use vstd::prelude::*;

verus! {

/// Page `g` of the request, with `positions` positions a page, begins at position `first` and ends
/// at step `last`.
pub(crate) open spec fn ends_at(
    chain: Seq<StepId>,
    first: int,
    positions: int,
    g: int,
    last: StepId,
) -> bool {
    0 <= g && first == g * positions && (g + 1) * positions <= chain.len() && chain[(g + 1)
        * positions - 1] == last
}

/// **Kind `k` of the places in the host's memory is the kind of what plan `c` copies**: the number
/// of its store of pages, or, after all of these, the kind of the states. The plan names its store
/// by the block table, the places by the store's own number, and the two are in different orders
/// where a model's window comes first in its plans.
pub(crate) open spec fn host_place_kind_matches(x: CopyPlanContext, c: CopyOpened, k: int) -> bool {
    if c.numbers.caches@.len() > 0 {
        0 <= k < x.tables.len() && x.tables[k] == Some(c.store_or_table as int)
    } else {
        k == x.tables.len()
    }
}

/// **Record `b.record` copied to a place of kind `k`, as page `b.at` of those that it copied, a
/// value that ends at step `b.step`**: it is on the list, it copies, and its integers say so of the
/// one batched request that it names. The place's kind is that of what the record's plan copies
/// (`host_place_kind_matches`). So a place of one store that a record of another store's pages
/// filled is refused, even where both pages end at the same step. `of`: the session's plans that
/// copy.
#[verifier::opaque]
pub(crate) open spec fn filled_by_copy(z: CopiesKept, of: CopyPlans, k: int, b: FilledBy) -> bool {
    let (j, s) = (b.record as int, said_of(z.records[b.record as int]));
    &&& j < z.kinds.len() && j < z.records.len() && 0 <= s.plan < of.plans().len() && b.plan
        == s.plan
    &&& z.kinds[j] matches SubmittedAs::Copies(batch) && batch.den().len() == 1 && (
    of.plans()[s.plan] matches Some(c) && {
        &&& b.page_index < c.numbers.pages@.len() && host_place_kind_matches(
            of.over(),
            c,
            k,
        )
        // It has all of its plan's integers, those that name the page are among them, and the batch
        // index is 0, its only batched request.
        &&& c.rest@.len() == z.raw.plans@[s.plan].frame.params@.len()
            && c.numbers.pages@[b.page_index as int].row < c.rest@.len()
            && c.numbers.pages@[b.page_index as int].first < c.rest@.len()
        &&& s.ints[ParamId(c.numbers.pages@[b.page_index as int].row as nat)] == 0
        &&& forall|p: nat| p < c.rest@.len() ==> #[trigger] s.ints.contains_key(ParamId(p))
        &&& exists|g: int| #[trigger]
            ends_at(
                batch.den()[0].chain,
                s.ints[ParamId(c.numbers.pages@[b.page_index as int].first as nat)],
                c.numbers.rows as int,
                g,
                StepId(b.step as nat),
            )
    })
}

/// **`filled_by_copy` holds of every place that has a note.**
#[verifier::opaque]
pub(crate) open spec fn filled_right(z: CopiesKept, of: CopyPlans, f: HostCache) -> bool {
    forall|k: int, p: int| #[trigger] f.filled(k, p) matches Some(b) ==> filled_by_copy(z, of, k, b)
}

/// The same of the session: without places in the host's memory there is nothing to say.
pub(crate) open spec fn host_places_filled(
    z: CopiesKept,
    of: CopyPlans,
    host_cache: Option<HostCache>,
) -> bool {
    host_cache matches Some(f) ==> filled_right(z, of, f)
}

/// Each place has its old note, or none, or one that is right of the records `z`.
#[verifier::opaque]
pub(crate) open spec fn new_fills_match(
    z: CopiesKept,
    of: CopyPlans,
    was: Option<HostCache>,
    f: HostCache,
) -> bool {
    forall|k: int, p: int| #[trigger]
        f.filled(k, p) matches Some(b) ==> (was matches Some(f0) && f0.filled(k, p) == Some(b))
            || filled_by_copy(z, of, k, b)
}

/// **What a call may do to these notes**, by the records that were on the list before it: nothing,
/// or each new note is right of those records.
pub(crate) open(super) spec fn call_fills_match<P: PageReusePolicy>(
    z: CopiesKept,
    of: CopyPlans,
    was: Decides<P>,
    now: Decides<P>,
) -> bool {
    now.host_cache == was.host_cache || (now.host_cache matches Some(f) ==> new_fills_match(
        z,
        of,
        was.host_cache,
        f,
    ))
}

/// The host cache is as it was, or has the same notes and the same offload.
pub(crate) open spec fn host_cache_same(was: Option<HostCache>, now: Option<HostCache>) -> bool {
    now == was || (was matches Some(x) && now matches Some(y) && y.same_fills(&x))
}

/// The host cache is as it was, or has the same notes, even where an offload began or ended.
pub(crate) open spec fn host_cache_words_same(
    was: Option<HostCache>,
    now: Option<HostCache>,
) -> bool {
    now == was || (was matches Some(x) && now matches Some(y) && y.same_filled_places(&x))
}

/// A host cache has the same notes as itself.
pub(crate) proof fn lemma_host_cache_words_itself(host_cache: Option<HostCache>)
    ensures
        host_cache_words_same(host_cache, host_cache) && (host_cache matches Some(f)
            ==> f.same_filled_places(&f)),
{
    reveal(HostCache::same_filled_places);
}

/// Where `host_cache_same` holds, the notes are the same and the same offload is in flight.
pub(crate) proof fn lemma_host_cache_same(was: Option<HostCache>, now: Option<HostCache>)
    requires
        host_cache_same(was, now),
    ensures
        host_cache_words_same(was, now) && offload_in_flight(now) == offload_in_flight(was),
{
    if now != was {
        reveal(HostCache::same_fills);
        reveal(HostCache::same_filled_places);
    }
}

/// A call that fills no place.
pub(crate) proof fn lemma_same_fills_match(
    z: CopiesKept,
    of: CopyPlans,
    was: HostCache,
    now: HostCache,
)
    requires
        now.same_filled_places(&was),
    ensures
        new_fills_match(z, of, Some(was), now),
{
    reveal(HostCache::same_filled_places);
    reveal(new_fills_match);
}

/// A host cache without a note.
pub(crate) proof fn lemma_no_fills_match(
    z: CopiesKept,
    of: CopyPlans,
    was: Option<HostCache>,
    now: HostCache,
)
    requires
        forall|k: int, p: int| (#[trigger] now.filled(k, p)) is None,
    ensures
        new_fills_match(z, of, was, now),
{
    reveal(new_fills_match);
}

/// One more place is filled, by a record that is on the list.
pub(crate) proof fn lemma_one_fill_matches(
    z: CopiesKept,
    of: CopyPlans,
    was: HostCache,
    now: HostCache,
    at: (int, int),
    b: FilledBy,
)
    requires
        filled_by_copy(z, of, at.0, b),
        forall|k: int, x: int| (k, x) != at ==> #[trigger] now.filled(k, x) == was.filled(k, x),
        now.filled(at.0, at.1) == was.filled(at.0, at.1) || now.filled(at.0, at.1) == Some(b),
    ensures
        new_fills_match(z, of, Some(was), now),
{
    reveal(new_fills_match);
}

/// **The notes stay right**: the kinds and the records only grow. `y`: the session after the call.
pub(super) proof fn lemma_filled_goes_on<P: PageReusePolicy>(
    x: CopiesKept,
    y: CopiesKept,
    of: CopyPlans,
    was: Decides<P>,
    now: Decides<P>,
)
    requires
        host_places_filled(x, of, was.host_cache) && call_fills_match(x, of, was, now) && y.raw
            == x.raw,
        x.kinds.is_prefix_of(y.kinds) && x.records.is_prefix_of(y.records),
    ensures
        host_places_filled(y, of, now.host_cache),
{
    if let Some(f) = now.host_cache {
        reveal(filled_right);
        reveal(new_fills_match);
        assert forall|k: int, p: int| (#[trigger] f.filled(k, p)) is Some implies filled_by_copy(
            y,
            of,
            k,
            f.filled(k, p)->0,
        ) by {
            let b = f.filled(k, p)->0;
            assert(filled_by_copy(x, of, k, b));
            reveal(filled_by_copy);
            assert(x.kinds[b.record as int] == y.kinds[b.record as int]
                && x.records[b.record as int] == y.records[b.record as int]);
        }
    }
}

// ---------------------------------------------------------------- What it refuses
/// A record that is not on the list is refused, though the next record may get its number.
proof fn lemma_unlisted_refused(z: CopiesKept, of: CopyPlans, k: int, b: FilledBy)
    requires
        b.record >= z.kinds.len(),
    ensures
        !filled_by_copy(z, of, k, b),
{
    reveal(filled_by_copy);
}

/// The step one further on is refused, for a chain names no step twice.
proof fn lemma_shifted_word_refused(z: CopiesKept, of: CopyPlans, k: int, b: FilledBy, b2: FilledBy)
    requires
        filled_by_copy(z, of, k, b),
        b2 == (FilledBy { step: b2.step, ..b }) && b2.step != b.step,
        0 < (of.plans()[said_of(z.records[b.record as int]).plan]->0).numbers.rows,
    ensures
        !filled_by_copy(z, of, k, b2),
{
    reveal(filled_by_copy);
    if filled_by_copy(z, of, k, b2) {
        let s = said_of(z.records[b.record as int]);
        let c = of.plans()[s.plan]->0;
        let (chain, positions) = (
            (z.kinds[b.record as int]->Copies_0).den()[0].chain,
            c.numbers.rows as int,
        );
        let first = s.ints[ParamId(c.numbers.pages@[b.page_index as int].first as nat)];
        let g = choose|g: int| #[trigger]
            ends_at(chain, first, positions, g, StepId(b.step as nat));
        let h = choose|g: int| #[trigger]
            ends_at(chain, first, positions, g, StepId(b2.step as nat));
        assert(g * positions == h * positions && 0 < positions);
        vstd::arithmetic::mul::lemma_mul_is_commutative(g, positions);
        vstd::arithmetic::mul::lemma_mul_is_commutative(h, positions);
        vstd::arithmetic::mul::lemma_mul_equality_converse(positions, g, h);
        assert(StepId(b.step as nat) == StepId(b2.step as nat));
    }
}

/// A state's place that a record of pages filled is refused, and so is a page's place that a record
/// of a state filled.
proof fn lemma_other_kind_refused(z: CopiesKept, of: CopyPlans, k: int, b: FilledBy)
    requires
        filled_by_copy(z, of, k, b),
    ensures
        0 <= k < of.over().tables.len() ==> !filled_by_copy(
            z,
            of,
            of.over().tables.len() as int,
            b,
        ),
        k == of.over().tables.len() ==> forall|g: int|
            0 <= g < of.over().tables.len() ==> !#[trigger] filled_by_copy(z, of, g, b),
{
    reveal(filled_by_copy);
}

/// **Place 0 of store 1 noted as place 0 of store 0** is refused, since no two stores have one
/// block table. The step does not tell them apart: page 5 of a chat ends with the same step in
/// both.
proof fn lemma_other_store_refused(z: CopiesKept, of: CopyPlans, k: int, g: int, b: FilledBy)
    requires
        filled_by_copy(z, of, k, b) && 0 <= k < of.over().tables.len() && 0 <= g
            < of.over().tables.len() && of.over().tables[k] != of.over().tables[g],
    ensures
        !filled_by_copy(z, of, g, b),
{
    reveal(filled_by_copy);
}

/// An honest case: **place 0 of each of two stores**, filled by a record of its own store's plan.
/// `a` and `b`: the two notes, which may name one step.
proof fn lemma_equal_places_filled(
    z: CopiesKept,
    of: CopyPlans,
    was: HostCache,
    mid: HostCache,
    now: HostCache,
    a: FilledBy,
    b: FilledBy,
)
    requires
        filled_right(z, of, was) && filled_by_copy(z, of, 0, a) && filled_by_copy(z, of, 1, b)
            && a.step == b.step,
        forall|k: int, x: int|
            (k, x) != (0int, 0int) ==> #[trigger] mid.filled(k, x) == was.filled(k, x),
        forall|k: int, x: int|
            (k, x) != (1int, 0int) ==> #[trigger] now.filled(k, x) == mid.filled(k, x),
        mid.filled(0, 0) == Some(a) && now.filled(1, 0) == Some(b),
    ensures
        filled_right(z, of, now) && now.filled(0, 0) == Some(a),
{
    reveal(filled_right);
    assert(now.filled(0, 0) == mid.filled(0, 0));
    assert forall|k: int, p: int| (#[trigger] now.filled(k, p)) is Some implies filled_by_copy(
        z,
        of,
        k,
        now.filled(k, p)->0,
    ) by {
        assert((k, p) != (1int, 0int) ==> now.filled(k, p) == mid.filled(k, p));
        assert((k, p) != (0int, 0int) ==> mid.filled(k, p) == was.filled(k, p));
    }
}

} // verus!
