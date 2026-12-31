//! **What the session keeps of a record that copies pages and states of a request to the host**
//! (`copies_right`): whose they are.
//!
//! Such a record runs no step and has no block. Its own numbers say which page of a pool it reads,
//! for which batch index and from which position on, and its names say the steps of the batched
//! request. The record itself does not show that the page holds those steps. So this is said here,
//! once, when the record goes out: the cells as they were then, each with its last writer among the
//! records before (`origins_ok`), and the page as the entry of the request's own list
//! (`page_named`). A later call changes neither, since it only adds records after this one.
//!
//! A state is described in the same way, by the library's store for it: the cells as they were
//! then, each with its last writer in the store's own history, and the unit that holds the state of
//! the step that the record names.
//!
//! A value that a record restores was left in the host cache by one earlier record that copied it
//! out (`finds_offloaded_value`). That record is named here. The two facts say one value, both
//! records name the same step for each cached position, and the path says that both had one slot,
//! which no record between them filled again (`CopiesKept::one_slot`). Only the list of records can
//! say this of a record. So it is said when the record is on the list, beside what was shown of the
//! record before it went out.
//!
//! These cases are refused: a page of another request; another page of the same request; steps
//! counted from a wrong position; a page that was given to another request before the record went
//! out; a unit whose state is of an earlier step; and a value that a copy of another request left.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "ghost types, which only proofs read"
    )
)]
#[cfg(verus_keep_ghost)]
use super::restored_by_record::{restore_fits, lemma_back_goes_on, left_there};
use coral_runtime_execution::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::copied_values_sourced::{page_named, state_named};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::cell_join::history_below;
use coral_runtime_session_tables::cells::InvocationCellAccess;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cells::held_ok,
    origins::{lemma_origins_longer, origins_ok, older_steps_held},
};
use coral_runtime_session_tables::{
    cells::CellHistory,
    origins::{CellContents, InvocationCellUse},
};
use coral_runtime_table_checks::unit_restore::InvocationHeader;
use coral_runtime_table_checks::store_driver::SaidWords;
use coral_plan_ir::data::{AssertData, DeploymentData};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    host_copies::{buffer_of, same_copied_value, in_piece},
    page_copies::{position_by_param_only, page_by_params, copies_page_of},
    recurrent_state_copies::{state_by_params, copies_state_of},
};
use coral_plan_dataflow::{
    host_copies::CopyPositionParams, page_copies::CopyAt, kept_unit_kind::UnitFacts,
    kept_cache_writes::PagedCacheLayout,
};
use coral_spec::model::graph::StepId;
use coral_spec::execution::memory::{BufferId, ItemKey, Names, ParamId};
use coral_spec::execution::run::written::SubmittedInvocation;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`

verus! {

/// What a record that copies says of itself: its plan, its numbers and its names. This is a type of
/// its own and not an import under another name, so that the signer's tool finds it.
pub(crate) type CopySaid = InvocationHeader;

/// What the clause reads of the session.
#[allow(clippy::type_complexity, reason = "two host cache buffers of each of the two records, and the bytes of the slot")]
pub(crate) ghost struct CopiesKept {
    /// The deployment's plans.
    pub(crate) raw: DeploymentData,
    /// What each listed record is.
    pub(crate) kinds: Seq<SubmittedAs>,
    /// The listed records.
    pub(crate) records: Seq<SubmittedInvocation>,
    /// How many of them went out whole. One that failed while it was submitted is on the list after
    /// them, and the session has stopped.
    pub(crate) next: int,
    /// What each record took of the pages, by its number.
    pub(crate) taken: Seq<InvocationCellUse>,
    /// The caches of the pools.
    pub(crate) caches: Seq<PagedCacheLayout>,
    /// For each cache its store of pages: an index into `chain`.
    pub(crate) of: Seq<int>,
    /// The stores of pages: the number of each and its units.
    pub(crate) chain: Seq<(int, int)>,
    /// The library's own stores: the history of each.
    pub(crate) histories: Seq<CellHistory>,
    /// For each listed record, what each of those stores said to its kernels; nothing for a record
    /// that did nothing there.
    pub(crate) words: SaidWords,
    /// The units of each store.
    pub(crate) units: Seq<nat>,
    /// Which of those stores a fact about a copied state is about.
    pub(crate) store_about: spec_fn(AssertData) -> int,
    /// Whether a record that says this of itself, and leaves this in that store, brought back there
    /// what its plan says (`StorePlaced::came`).
    pub(crate) came: spec_fn(CopySaid, int, InvocationCellAccess) -> bool,
    /// The later of two records reads what the earlier one copied out, in one slot of so many
    /// bytes. The host cache buffer of each is given, the later one's first (`restored_from_slot`).
    pub(crate) one_slot: spec_fn((int, int), (BufferId, BufferId), nat) -> bool,
}

/// What the records before record `k` took. The list ends at the last record that had a batched
/// request.
pub(crate) open spec fn taken_before(taken: Seq<InvocationCellUse>, k: int) -> Seq<
    InvocationCellUse,
> {
    if k < taken.len() {
        taken.take(k)
    } else {
        taken
    }
}

/// What a listed record says of itself.
pub(crate) open spec fn said_of(s: SubmittedInvocation) -> CopySaid {
    InvocationHeader { plan: s.plan as int, ints: s.args.ints, names: s.names }
}

/// How one entry fact of a copy is about a page.
pub(crate) ghost struct PageCopyFact {
    /// The paged value: a plan that serves, and its entry fact.
    pub(crate) serving_entry_fact: (int, int),
    /// Its cache.
    pub(crate) cache: int,
    /// The record's numbers.
    pub(crate) copy_params: CopyAt,
    /// What the cells held when the record went out.
    pub(crate) held: CellContents,
    /// The request: one batched request, with its older steps, in its pages.
    pub(crate) request: InvocationCellUse,
    /// Which page of the request.
    pub(crate) page: int,
}

/// **Entry fact `y` of record `k`, which says `s`, is about page `n.page` of the request's list**,
/// which held the request's steps when the record went out.
#[verifier::opaque]
pub(crate) open spec fn page_copied(
    z: CopiesKept,
    k: int,
    s: CopySaid,
    y: int,
    n: PageCopyFact,
) -> bool {
    let (c, before) = (z.caches[n.cache], taken_before(z.taken, k));
    let store = z.chain[z.of[n.cache]];
    &&& 0 <= n.cache < z.caches.len() && n.cache < z.of.len() && 0 <= z.of[n.cache] < z.chain.len()
    &&& copies_page_of(z.raw, (s.plan, y), n.serving_entry_fact, c, n.copy_params)
    &&& origins_ok(before, before.len() as int, n.held) && older_steps_held(
        n.held,
        n.request,
        store.0,
    )
    &&& page_named(s.ints, s.names, c, n.copy_params, store, n.request, n.page)
}

/// How one entry fact of a copy is about a state.
pub(crate) ghost struct StateCopyFact {
    /// The state: a plan that serves, and its entry fact.
    pub(crate) serving_entry_fact: (int, int),
    /// What its facts say of its cells.
    pub(crate) f: UnitFacts,
    /// The record's numbers.
    pub(crate) copy_params: CopyAt,
    /// What the units held when the record went out.
    pub(crate) held: CellContents,
}

/// **Entry fact `y` of record `k` is about the unit of the request's state**, in the library's own
/// store for it.
#[verifier::opaque]
pub(crate) open spec fn state_copied(
    z: CopiesKept,
    k: int,
    s: CopySaid,
    y: int,
    n: StateCopyFact,
) -> bool {
    let g = (z.store_about)(z.raw.plans@[s.plan].entry@[y]);
    &&& 0 <= g < z.histories.len() && g < z.units.len()
    &&& copies_state_of(z.raw, (s.plan, y), n.serving_entry_fact, n.f, n.copy_params)
    &&& held_ok(history_below(z.histories[g], k), n.held)
    &&& state_named(s.ints, s.names, n.copy_params, z.units[g], n.held)
}

/// How one entry fact of a copy finds a value that an earlier record copied from the GPU.
pub(crate) ghost struct OffloadedValue {
    /// The record that took it out.
    pub(crate) from: int,
    /// Which of that record's exit facts says that it left the value.
    pub(crate) left: int,
    /// The numbers by which this record names the cached positions.
    pub(crate) ka: CopyPositionParams,
    /// The numbers by which the other record did.
    pub(crate) ke: CopyPositionParams,
    /// How many bytes the slot has.
    pub(crate) bytes: nat,
}

/// The step that a record which says `s` names for cached position `i` of the page at the numbers
/// `k`.
pub(crate) open spec fn row_named(s: CopySaid, k: CopyPositionParams, i: int) -> Option<StepId> {
    let key = ItemKey {
        group: s.ints[ParamId(k.row as nat)],
        index: s.ints[ParamId(k.first as nat)] + i,
    };
    if s.names.contains_key(key) {
        Some(s.names[key])
    } else {
        None
    }
}

/// The record has the numbers `k`.
pub(crate) open spec fn has_numbers(s: CopySaid, k: CopyPositionParams) -> bool {
    &&& s.ints.contains_key(ParamId(k.row as nat)) && s.ints.contains_key(ParamId(k.first as nat))
    &&& k.device_unit matches Some(p) ==> s.ints.contains_key(ParamId(p as nat))
}

/// **What entry fact `y` of record `k` finds in the host's memory was left there by record
/// `n.from`.** That record is a copy too, by a fact that says the same value. Both name the same
/// step for each cached position, and both had one slot.
#[verifier::opaque]
pub(crate) open spec fn finds_offloaded_value(
    z: CopiesKept,
    k: int,
    s: CopySaid,
    y: int,
    n: OffloadedValue,
) -> bool {
    let (e, a) = (said_of(z.records[n.from]), z.raw.plans@[s.plan].entry@[y]);
    let b = z.raw.plans@[e.plan].exit@[n.left];
    &&& 0 <= n.from < k && n.from < z.kinds.len() && z.kinds[n.from] is Copies
    &&& 0 <= e.plan < z.raw.plans@.len() && 0 <= n.left < z.raw.plans@[e.plan].exit@.len()
    &&& same_copied_value(a.den(), z.raw.plans@[e.plan].exit@[n.left].den(), n.ka, n.ke)
        && in_piece(a.den(), n.bytes as int) && has_numbers(s, n.ka) && has_numbers(e, n.ke)
    &&& forall|i: int|
        0 <= i < a.den()->Stores_view.bounds[0].constant ==> (#[trigger] row_named(
            s,
            n.ka,
            i,
        )) is Some && row_named(s, n.ka, i) == row_named(e, n.ke, i)
    &&& (z.one_slot)(
        (n.from, k),
        (BufferId(buffer_of(a) as nat), BufferId(buffer_of(b) as nat)),
        n.bytes,
    )
}

/// **Each value that the listed record `k` brings back was left by one such record.**
#[verifier::opaque]
pub(crate) open spec fn restored_values_were_offloaded(z: CopiesKept, k: int, s: CopySaid) -> bool {
    let es = z.raw.plans@[s.plan].entry@;
    forall|y: int|
        0 <= y < es.len() && position_by_param_only(#[trigger] es[y]) ==> exists|n: OffloadedValue|
         #[trigger]
            finds_offloaded_value(z, k, s, y, n)
}

/// **Each thing that a record `k` which says `s` copies is the request's**, by its plan's entry
/// facts. This is known before the record goes out, since none of it is an address.
#[verifier::opaque]
pub(crate) open spec fn copy_fits(z: CopiesKept, k: int, s: CopySaid) -> bool {
    let es = z.raw.plans@[s.plan].entry@;
    &&& 0 <= s.plan < z.raw.plans@.len() && restore_fits(z, k, s)
    &&& forall|y: int|
        0 <= y < es.len() && page_by_params(#[trigger] es[y]) ==> exists|n: PageCopyFact|
         #[trigger]
            page_copied(z, k, s, y, n)
    &&& forall|y: int|
        0 <= y < es.len() && state_by_params(#[trigger] es[y]) ==> exists|n: StateCopyFact|
         #[trigger]
            state_copied(z, k, s, y, n)
}

/// **Every listed record that copies is right**, also one of a session that stopped: its numbers
/// and names were fixed before its first call. What a record brings back is said only of those that
/// went out whole. Of one that failed while it was submitted nobody knows which of its copies the
/// devices had, and nobody reads it.
#[verifier::opaque]
pub(crate) open spec fn copies_right(z: CopiesKept) -> bool {
    forall|k: int|
        0 <= k < z.kinds.len() && (#[trigger] z.kinds[k]) is Copies ==> copy_fits(
            z,
            k,
            said_of(z.records[k]),
        ) && (k < z.next ==> restored_values_were_offloaded(z, k, said_of(z.records[k])))
}

/// **A call only adds records**: what was listed stays, and so does what each record took and did.
/// A record that was listed without a batched request gets none later.
#[verifier::opaque]
pub(crate) open spec fn copies_go_on(a: CopiesKept, b: CopiesKept) -> bool {
    let n = a.kinds.len();
    &&& b.raw == a.raw && b.caches == a.caches && b.of == a.of && b.chain == a.chain && b.units
        == a.units && b.store_about == a.store_about && b.came == a.came
    &&& a.kinds.is_prefix_of(b.kinds) && a.records.is_prefix_of(b.records) && a.taken.is_prefix_of(
        b.taken,
    ) && n == a.records.len() && a.next <= b.next
    &&& n <= a.words.len() && SaidWords::grows(a.words, b.words)
    &&& forall|jk: (int, int), ae: (BufferId, BufferId), n: nat|
        (a.one_slot)(jk, ae, n) ==> #[trigger] (b.one_slot)(jk, ae, n)
    &&& forall|i: int|
        a.taken.len() <= i < b.taken.len() && i < n ==> (#[trigger] b.taken[i]).requests.len() == 0
    &&& a.histories.len() == b.histories.len() && forall|g: int|
        0 <= g < a.histories.len() ==> n <= (#[trigger] a.histories[g]).records.len()
            && a.histories[g].records.is_prefix_of(b.histories[g].records) && b.histories[g] == (
        CellHistory { records: b.histories[g].records, ..a.histories[g] })
}

/// **So what was true of a record still is**, for a listed record, or for the next one, `k`, before
/// it goes out.
pub(crate) proof fn lemma_copy_goes_on(a: CopiesKept, b: CopiesKept, k: int, s: CopySaid)
    requires
        copies_go_on(a, b) && copy_fits(a, k, s),
        0 <= k <= a.kinds.len() && (k < a.kinds.len() || b.taken == a.taken),
        forall|g: int|
            0 <= g < a.histories.len() ==> #[trigger] left_there(b, k, g) == left_there(a, k, g),
    ensures
        copy_fits(b, k, s),
{
    reveal(copy_fits);
    lemma_back_goes_on(a, b, k, s);
    assert(a.raw == b.raw) by {
        reveal(copies_go_on);
    }
    let es = a.raw.plans@[s.plan].entry@;
    assert forall|y: int| 0 <= y < es.len() && page_by_params(#[trigger] es[y]) implies exists|
        n: PageCopyFact,
    | #[trigger]
        page_copied(b, k, s, y, n) by {
        let n = choose|n: PageCopyFact| #[trigger] page_copied(a, k, s, y, n);
        lemma_page_goes_on(a, b, k, s, y, n);
    }
    assert forall|y: int| 0 <= y < es.len() && state_by_params(#[trigger] es[y]) implies exists|
        n: StateCopyFact,
    | #[trigger]
        state_copied(b, k, s, y, n) by {
        let n = choose|n: StateCopyFact| #[trigger] state_copied(a, k, s, y, n);
        reveal(copies_go_on);
        reveal(state_copied);
        let g = (a.store_about)(es[y]);
        assert(b.histories[g].records.take(k) =~= a.histories[g].records.take(k));
        assert(history_below(b.histories[g], k) == history_below(a.histories[g], k));
        assert(state_copied(b, k, s, y, n));
    }
}

/// And what a listed record brought back is still what the other record left.
proof fn lemma_came_goes_on(a: CopiesKept, b: CopiesKept, k: int, s: CopySaid)
    requires
        copies_go_on(a, b) && restored_values_were_offloaded(a, k, s) && 0 <= k <= a.kinds.len(),
    ensures
        restored_values_were_offloaded(b, k, s),
{
    reveal(restored_values_were_offloaded);
    reveal(copies_go_on);
    let es = a.raw.plans@[s.plan].entry@;
    assert forall|y: int|
        0 <= y < es.len() && position_by_param_only(#[trigger] es[y]) implies exists|
        n: OffloadedValue,
    | #[trigger]
        finds_offloaded_value(b, k, s, y, n) by {
        let n = choose|n: OffloadedValue| #[trigger] finds_offloaded_value(a, k, s, y, n);
        reveal(finds_offloaded_value);
        assert(a.records[n.from] == b.records[n.from] && a.kinds[n.from] == b.kinds[n.from]);
        assert(finds_offloaded_value(b, k, s, y, n));
    }
}

/// The same for one page.
proof fn lemma_page_goes_on(
    a: CopiesKept,
    b: CopiesKept,
    k: int,
    s: CopySaid,
    y: int,
    n: PageCopyFact,
)
    requires
        copies_go_on(a, b) && page_copied(a, k, s, y, n),
        0 <= k <= a.kinds.len(),
    ensures
        page_copied(b, k, s, y, n),
{
    reveal(copies_go_on);
    reveal(page_copied);
    let (l, m) = (taken_before(a.taken, k), taken_before(b.taken, k));
    assert(m.take(l.len() as int) =~= l) by {
        assert forall|i: int| 0 <= i < l.len() implies m[i] == l[i] by {
            assert(b.taken[i] == a.taken[i]);
        }
    }
    lemma_origins_longer(l, m, n.held);
}

/// **The clause stays**, if each new record that copies satisfies it.
pub(crate) proof fn lemma_copies_go_on(a: CopiesKept, b: CopiesKept)
    requires
        copies_right(a) && copies_go_on(a, b),
        forall|k: int|
            a.kinds.len() <= k < b.kinds.len() && (#[trigger] b.kinds[k]) is Copies ==> copy_fits(
                b,
                k,
                said_of(b.records[k]),
            ) && (k < b.next ==> restored_values_were_offloaded(b, k, said_of(b.records[k]))),
        // A record that failed while it was submitted never becomes one that went out whole.
        b.next == a.next || a.kinds.len() <= a.next,
    ensures
        copies_right(b),
{
    reveal(copies_right);
    assert forall|k: int|
        0 <= k < b.kinds.len() && (#[trigger] b.kinds[k]) is Copies implies copy_fits(
        b,
        k,
        said_of(b.records[k]),
    ) && (k < b.next ==> restored_values_were_offloaded(b, k, said_of(b.records[k]))) by {
        if k < a.kinds.len() {
            assert(a.kinds[k] == b.kinds[k] && a.records[k] == b.records[k]) by {
                reveal(copies_go_on);
            }
            assert forall|g: int| 0 <= g < a.histories.len() implies #[trigger] left_there(b, k, g)
                == left_there(a, k, g) by {
                reveal(copies_go_on);
                assert(a.histories[g].records.is_prefix_of(b.histories[g].records) && k
                    < a.histories[g].records.len());
                assert(b.histories[g].records[k] == a.histories[g].records[k]);
            }
            lemma_copy_goes_on(a, b, k, said_of(a.records[k]));
            if k < a.next {
                lemma_came_goes_on(a, b, k, said_of(a.records[k]));
            }
        }
    }
}

} // verus!
