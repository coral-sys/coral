//! **The unit of a state is held for its copy as a page is** (`copies_held::copy_held` with `own`).
//! A copy back leaves its state in the unit of the request slot that it fills, and an offload reads
//! the unit that its mover's request slot goes on from. The pools count that unit among the pages
//! that the copy's request slot holds, as one of store -1 (`RequestSlotPages::ways`), so what keeps
//! the pages for a copy keeps the unit as well.
//!
//! **So a step reads no state that is still to come, and writes into no unit that is still being
//! copied out** (`lemma_shared_state_copies_seen`). What its batched requests say to the library's
//! own stores is said by the units of their request slots, and none of these is held
//! (`RequestSlotPages::words_conflict_free`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::{
    copies::{ints_written, CopiedPage},
    restored_by_record::{restore_fits, left_there, took, unit_of_cache},
    copies_held::{
        copies_held, copy_held, held_back, held_for_offload, lemma_no_row_restores_none,
        declared_offload_held, takes_none, way_store,
    },
    copies_written::{copy_fits, said_of, CopiesKept, CopySaid},
    pages_named::{
        restores_page, is_copying, named_by, own_store, own_unit, row_lies, said_from, says_out,
        takes_out, named_to_read, written_by,
    },
    pages_seen::{shared_records_seen, share_page},
    proved::copies_fit::lemma_page_ints,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    concurrent_copies::PageAt,
    page_restore::page_came,
    path::open::{
        copies::{copy_opened, CopyPlanContext, CopyOpened},
        copies_say::{lemma_copy_numbers, lemma_copy_state},
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    frame_names::BatchedRequest,
    staged_facts::record_states::SpecUnitWords,
    store_driver::{
        restores_one_state, left_in_store, lemma_one_left, lists_restored_state, batch_named,
        tells, cells_of_actions, units_named, RestoredStateAt,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{
    host_transfers::CopyHold, copy_conflicts::requests_conflict_free, RequestSlotPages,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{
    StoresWithHistories, RequestStores, SaidWords, StoreDrivers,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::unit_restore::unit_named;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cells::{lemma_one_run, CellStep},
    origins::StoreCell,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_split_digits;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::AssertData;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    copy_numbers::{numbers_of, state_at},
    page_copies::{says_page, CopyAt},
    recurrent_state_copies::{lemma_device_state_one_place, state_by_params, copies_state_of},
    kept_unit_kind::UnitFacts,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ParamId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_nonnegative;
use vstd::prelude::*;

verus! {

/// Record `k` did something in unit `x` of a store of the library's own, and in no other unit of
/// any of them.
#[verifier::opaque]
pub(crate) open spec fn one_unit(z: CopiesKept, k: int, x: int) -> bool {
    &&& forall|g: int, p: CellStep|
        0 <= g < z.histories.len() && #[trigger] left_there(z, k, g).leaves(p) ==> p.0.unit == x
    &&& forall|g: int, p: CellStep|
        0 <= g < z.histories.len() && #[trigger] left_there(z, k, g).reads(p) ==> p.0.unit == x
}

/// Record `k` did nothing in any unit of the library's own stores, and told its kernels no unit of
/// any.
#[verifier::opaque]
pub(crate) open spec fn no_unit(z: CopiesKept, k: int) -> bool {
    &&& forall|g: int, p: CellStep|
        0 <= g < z.histories.len() ==> !#[trigger] left_there(z, k, g).leaves(p)
    &&& forall|g: int, p: CellStep|
        0 <= g < z.histories.len() ==> !#[trigger] left_there(z, k, g).reads(p)
    &&& forall|g: int| (#[trigger] z.words.get(k, g)) is None
}

/// A page that a copy brings, by its plan's numbers, is a page of the pools.
proof fn lemma_restored_page_in_pools(z: CopiesKept, x: RequestSlotPages, k: int, u: PageAt)
    requires
        k < z.taken.len() && z.taken == x.log().taken && x.record_pages_held((k + 1) as u64, k)
            && restore_fits(z, k, said_of(z.records[k])) && restores_page(z, k, u) && 0 <= k,
    ensures
        0 <= u.0,
{
    let (s, t) = (said_of(z.records[k]), took(z, k));
    reveal(RequestSlotPages::record_pages_held);
    reveal(restore_fits);
    reveal(page_came);
    reveal(unit_named);
    let (a, i, b) = choose|a: AssertData, i: int, b: CopyAt|
        0 <= i < z.caches.len() && #[trigger] says_page(z.raw, s.plan, a, z.caches[i], b) && u == (
            z.chain[z.of[i]].0,
            s.ints[ParamId(b.device_unit as nat)],
        );
    let p = choose|p: int| #[trigger] page_came(s, unit_of_cache(z, i), b, t, p);
    let c = unit_of_cache(z, i).cells;
    lemma_split_digits(p as nat, 0, c as nat);
    lemma_mul_nonnegative(p, c);
    assert(t.lies(0, p * c, StoreCell { store: u.0, unit: u.1, cell: 0 }));
}

/// **The unit into which record `k` brings a state is held for it.** `unit`: that unit, which is
/// the request slot's own. A record that brings a page alone did nothing in any unit.
pub(crate) proof fn lemma_back_unit_held(
    z: CopiesKept,
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    k: int,
    unit: u32,
)
    requires
        is_copying(z, k) && k < z.taken.len() && k < u64::MAX && z.taken == x.log().taken && took(
            z,
            k,
        ).requests.len() > 0,
        x.record_pages_held((k + 1) as u64, k) && restore_fits(z, k, said_of(z.records[k]))
            && takes_none(z.raw, said_of(z.records[k]).plan),
        no_unit(z, k) || one_unit(z, k, unit as int) && x.copy_holds().contains(
            CopyHold { copy: (k + 1) as u64, store: -1, page: unit, alone: true },
        ),
    ensures
        copy_held(z, x, offload, k, true),
{
    assert forall|u: PageAt|
        (u.0 < 0) == true && #[trigger] named_by(z, k).contains(u) implies held_back(x, k, u) by {
        assert(!row_lies(z, k, u, true));
        assert(!takes_out(z, k, u)) by {
            reveal(takes_none);
        }
        if restores_page(z, k, u) {
            lemma_restored_page_in_pools(z, x, k, u);
        }
        assert(own_unit(z, k, u, false));
        let (g, p) = choose|g: int, p: CellStep|
            0 <= g < z.histories.len() && u == (own_store(g), p.0.unit) && (#[trigger] left_there(
                z,
                k,
                g,
            ).leaves(p) || left_there(z, k, g).reads(p));
        assert(!no_unit(z, k)) by {
            reveal(no_unit);
        }
        assert(u.1 == unit) by {
            reveal(one_unit);
        }
        assert(way_store(u) == -1);
    }
}

/// Each unit of the list is held for the transfer. The sender of a copy of states shows this.
#[verifier::opaque]
pub(crate) open spec fn units_held(
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    n: int,
    list: Seq<CopiedPage>,
) -> bool {
    forall|i: int|
        0 <= i < list.len() && n < u64::MAX ==> held_for_offload(
            x,
            offload,
            n,
            (-1int, (#[trigger] list[i]).device_place as int),
        )
}

/// If the units of the list are held for the transfer, so is each unit that the record says of
/// itself, since its numbers name no unit outside the list.
pub(super) proof fn lemma_says_units_held(
    z: CopiesKept,
    a: (RequestSlotPages, Option<(u64, u64)>),
    n: int,
    over: CopyPlanContext,
    c: (int, CopyOpened),
    list: (Seq<CopiedPage>, Seq<i64>),
    s: CopySaid,
)
    requires
        copy_opened(over, c.0, c.1) && over.raw == z.raw && 0 <= c.0 < z.raw.plans@.len(),
        ints_written(c.1.numbers, c.1.rest@, list.0, list.1) && s.plan == c.0 && s.ints == ints_den(
            list.1,
        ),
        n < u64::MAX && (c.1.numbers.caches@.len() == 0 ==> units_held(a.0, a.1, n, list.0)),
        // A store of pages has a number, and none is below 0.
        forall|e: int| 0 <= e < z.chain.len() ==> 0 <= (#[trigger] z.chain[e]).0,
    ensures
        declared_offload_held(z, a.0, a.1, n, s, true),
{
    reveal(declared_offload_held);
    reveal(units_held);
    let ((x, offload), (pages, ints)) = (a, list);
    let (q, m) = (c.0, c.1.numbers);
    let es = z.raw.plans@[q].entry@;
    assert forall|u: PageAt|
        (u.0 < 0) == true && #[trigger] says_out(z, s, u) implies held_for_offload(
        x,
        offload,
        n,
        u,
    ) by {
        lemma_copy_numbers(over, q, c.1);
        reveal(numbers_of);
        let (y, of, f, at) = choose|y: int, of: (int, int), f: UnitFacts, at: CopyAt|
            0 <= y < es.len() && state_by_params(es[y]) && #[trigger] copies_state_of(
                z.raw,
                (s.plan, y),
                of,
                f,
                at,
            ) && 0 <= (z.store_about)(es[y]) && u == (
                own_store((z.store_about)(es[y])),
                s.ints[ParamId(at.device_unit as nat)],
            );
        assert(copies_state_of(z.raw, (s.plan, y), of, f, at));
        lemma_copy_state(over, q, c.1, y);
        let w = choose|w: ((int, int), UnitFacts, int)| #[trigger] state_at(z.raw, q, y, m, w);
        lemma_device_state_one_place(z.raw, (q, y), (of, f, at), (w.0, w.1, m.pages@[w.2]));
        lemma_page_ints(m, c.1.rest@, pages, ints, w.2);
        assert(u.1 == pages[w.2].device_place);
        assert(held_for_offload(x, offload, n, (-1int, pages[w.2].device_place as int)));
    }
}

/// **The units of an offload are held once its record is on the list**, since the record has no
/// batched request and did nothing in the library's own stores.
pub(crate) proof fn lemma_out_unit_held(
    z: CopiesKept,
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    k: int,
)
    requires
        is_copying(z, k) && took(z, k).requests.len() == 0 && copy_fits(z, k, said_of(z.records[k]))
            && no_unit(z, k),
        forall|u: PageAt|
            u.0 < 0 && #[trigger] says_out(z, said_of(z.records[k]), u) ==> held_for_offload(
                x,
                offload,
                k,
                u,
            ),
    ensures
        copy_held(z, x, offload, k, true),
{
    reveal(no_unit);
    assert forall|u: PageAt|
        (u.0 < 0) == true && #[trigger] named_by(z, k).contains(u) implies held_for_offload(
        x,
        offload,
        k,
        u,
    ) && !written_by(z, k).contains(u) by {
        assert(!own_unit(z, k, u, false) && !own_unit(z, k, u, true));
        assert(!row_lies(z, k, u, true));
        lemma_no_row_restores_none(z, k, u);
        assert(says_out(z, said_of(z.records[k]), u));
    }
}

/// **Record `k` said its units to the stores, and none of them is held against it**: store by
/// store, `words` is what it said there.
#[verifier::opaque]
pub(crate) open spec fn said_words_conflict_free(
    z: CopiesKept,
    x: RequestSlotPages,
    k: int,
    words: Seq<SpecUnitWords>,
) -> bool {
    &&& z.histories.len() <= words.len() && z.words.are(k, words)
    &&& forall|g: int|
        0 <= g < z.histories.len() ==> units_named(#[trigger] left_there(z, k, g), words[g])
    &&& forall|g: int| 0 <= g < words.len() ==> x.words_conflict_free(#[trigger] words[g])
}

/// **A step goes after the end of each copy that it shares a unit with**, if one of the two writes
/// that unit. `copies_held::lemma_shared_copies_seen` says the same of the pages. `x`: the pools
/// when its batched requests were made. `offload`: the offload at that time.
pub(crate) proof fn lemma_shared_state_copies_seen(
    z: CopiesKept,
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    k: int,
    seen: nat,
    words: Seq<SpecUnitWords>,
)
    requires
        copies_held(z, x, offload, seen, true) && k < z.kinds.len() && !is_copying(z, k),
        said_words_conflict_free(z, x, k, words),
    ensures
        shared_records_seen(z, k, seen, true),
{
    reveal(shared_records_seen);
    reveal(copies_held);
    assert forall|j: int|
        0 <= j < k && is_copying(z, j) != is_copying(z, k) && #[trigger] share_page(
            z,
            j,
            k,
            true,
        ) implies j < seen by {
        let u = choose|u: PageAt|
            (u.0 < 0) == true && #[trigger] named_by(z, j).contains(u) && named_by(z, k).contains(u)
                && (written_by(z, j).contains(u) || written_by(z, k).contains(u));
        if j >= seen {
            assert(copy_held(z, x, offload, j, true));
            assert(!row_lies(z, k, u, false) && !row_lies(z, k, u, true));
            if took(z, j).requests.len() > 0 {
                assert(held_back(x, j, u));
                assert(own_unit(z, k, u, false));
                lemma_unit_not_held(
                    z,
                    x,
                    k,
                    words,
                    u,
                    CopyHold { copy: (j + 1) as u64, store: -1, page: u.1 as u32, alone: true },
                );
            } else {
                assert(held_for_offload(x, offload, j, u) && !written_by(z, j).contains(u));
                assert(own_unit(z, k, u, true));
                lemma_unit_not_held(
                    z,
                    x,
                    k,
                    words,
                    u,
                    CopyHold { copy: (offload->0).0, store: -1, page: u.1 as u32, alone: false },
                );
            }
        }
    }
}

/// A unit that such a record names is not held alone by any copy, and a unit in which it leaves a
/// state is not held at all.
proof fn lemma_unit_not_held(
    z: CopiesKept,
    x: RequestSlotPages,
    k: int,
    words: Seq<SpecUnitWords>,
    u: PageAt,
    w: CopyHold,
)
    requires
        said_words_conflict_free(z, x, k, words) && x.copy_holds().contains(w) && w.store == -1
            && w.page == u.1,
    ensures
        !own_unit(z, k, u, !w.alone),
{
    reveal(said_words_conflict_free);
    reveal(SaidWords::are);
    reveal(units_named);
    reveal(RequestSlotPages::words_conflict_free);
    reveal(RequestSlotPages::unit_conflict_free);
    if own_unit(z, k, u, !w.alone) {
        if w.alone && named_to_read(z, k, u) {
            let (g, b) = choose|g: int, b: int|
                0 <= g && u.0 == own_store(g) && #[trigger] said_from(z.words, k, g, b) == Some(
                    u.1,
                );
            assert(z.words.get(k, g) == Some(words[g]));
            assert(x.words_conflict_free(words[g]) && words[g].reads[b].from == w.page);
            return;
        }
        let (g, p) = choose|g: int, p: CellStep|
            0 <= g < z.histories.len() && u == (own_store(g), p.0.unit) && (#[trigger] left_there(
                z,
                k,
                g,
            ).leaves(p) || !!w.alone && left_there(z, k, g).reads(p));
        let (rec, said) = (left_there(z, k, g), words[g]);
        assert(units_named(rec, said) && x.words_conflict_free(said));
        if rec.leaves(p) {
            let i = choose|i: int|
                0 <= i < said.writes.len() && #[trigger] said.writes[i] == p.0.unit;
            assert(said.writes[i] == w.page);
        } else {
            let b = choose|b: int|
                0 <= b < said.reads.len() && (#[trigger] said.reads[b]).has && said.reads[b].from
                    == p.0.unit;
            assert(said.reads[b].from == w.page);
        }
    }
}

/// The stores' history of record `n` is what was said of it.
proof fn lemma_history_said<S: StoreDrivers>(
    own: StoresWithHistories<S>,
    z: CopiesKept,
    n: int,
    g: int,
)
    requires
        own.right() && z.histories == own.records() && 0 <= n < own.recorded_actions().len() && 0
            <= g < z.histories.len(),
    ensures
        left_there(z, n, g) == cells_of_actions::<S>(own.recorded_actions()[n], g),
        own.recorded_actions()[n] matches Some(x) ==> S::lists(x).len() == z.histories.len(),
{
    own.lemma_found();
    reveal(tells);
    assert(z.histories[g].records.len() == own.recorded_actions().len());
}

/// A record of which nothing was said did nothing in any unit.
pub(crate) proof fn lemma_said_nothing<S: RequestStores>(
    own: StoresWithHistories<S>,
    z: CopiesKept,
    n: int,
)
    requires
        own.right() && z.histories == own.records() && z.words == own.words() && 0 <= n
            < own.recorded_actions().len() && own.recorded_actions()[n] is None,
    ensures
        no_unit(z, n),
{
    reveal(no_unit);
    reveal(SaidWords::are);
    own.lemma_words(n);
    lemma_one_run(ISet::empty(), ISet::empty());
    assert forall|g: int, p: CellStep| 0 <= g < z.histories.len() implies !#[trigger] left_there(
        z,
        n,
        g,
    ).leaves(p) by {
        lemma_history_said(own, z, n, g);
    }
    assert forall|g: int, p: CellStep| 0 <= g < z.histories.len() implies !#[trigger] left_there(
        z,
        n,
        g,
    ).reads(p) by {
        lemma_history_said(own, z, n, g);
    }
}

/// A record that brought a state back did something in that unit alone.
pub(crate) proof fn lemma_restored_state_said<S: RequestStores>(
    own: StoresWithHistories<S>,
    z: CopiesKept,
    n: int,
    b: RestoredStateAt,
)
    requires
        own.right() && z.histories == own.records() && 0 <= n < own.recorded_actions().len(),
        own.recorded_actions()[n] matches Some(x) && restores_one_state::<S>(
            x,
            own.drivers().units(),
            b,
        ),
    ensures
        one_unit(z, n, b.unit),
{
    reveal(one_unit);
    reveal(restores_one_state);
    reveal(lists_restored_state);
    lemma_one_run(ISet::empty(), ISet::empty());
    lemma_one_left(b.unit, b.step);
    let l = S::lists(own.recorded_actions()[n]->0);
    assert forall|g: int, p: CellStep|
        0 <= g < z.histories.len() && #[trigger] left_there(z, n, g).leaves(p) implies p.0.unit
        == b.unit by {
        lemma_history_said(own, z, n, g);
        assert(l[g] == left_in_store(Some(b), g));
    }
    assert forall|g: int, p: CellStep|
        0 <= g < z.histories.len() && #[trigger] left_there(z, n, g).reads(p) implies p.0.unit
        == b.unit by {
        lemma_history_said(own, z, n, g);
        assert(l[g] == left_in_store(Some(b), g));
    }
}

/// A record that runs steps said each unit in which the history has it.
pub(crate) proof fn lemma_said_step<S: RequestStores>(
    own: StoresWithHistories<S>,
    z: CopiesKept,
    x: RequestSlotPages,
    n: int,
    of: (Seq<BatchedRequest>, Seq<Option<u32>>),
)
    requires
        own.right() && z.histories == own.records() && z.words == own.words() && 0 <= n
            < own.recorded_actions().len(),
        own.recorded_actions()[n] matches Some(r) && batch_named::<S>(
            r,
            of.0,
            of.1,
            own.drivers().units(),
        ) && requests_conflict_free::<S>(x, r),
    ensures
        said_words_conflict_free(z, x, n, S::words_of(own.recorded_actions()[n]->0)),
{
    reveal(said_words_conflict_free);
    reveal(requests_conflict_free);
    reveal(batch_named);
    let r = own.recorded_actions()[n]->0;
    own.lemma_words(n);
    if z.histories.len() > 0 {
        lemma_history_said(own, z, n, 0);
    }
    assert forall|g: int| 0 <= g < z.histories.len() implies units_named(
        #[trigger] left_there(z, n, g),
        S::words_of(r)[g],
    ) by {
        lemma_history_said(own, z, n, g);
        S::lemma_units_named(r, of.0, of.1, 0, g);
    }
}

/// **Control: a step is refused if one of its batched requests goes on from a state that a copy
/// still brings.** Record 0 brings it, and record 1 is handed in with no end seen.
proof fn control_state_still_comes(z: CopiesKept, u: PageAt)
    requires
        z.kinds.len() == 2 && is_copying(z, 0) && !is_copying(z, 1) && u.0 < 0 && written_by(
            z,
            0,
        ).contains(u) && named_by(z, 0).contains(u) && named_by(z, 1).contains(u),
    ensures
        !shared_records_seen(z, 1, 0, true),
{
    reveal(shared_records_seen);
    assert(share_page(z, 0, 1, true));
    if shared_records_seen(z, 1, 0, true) {
        assert(0 < 0);
    }
}

} // verus!
