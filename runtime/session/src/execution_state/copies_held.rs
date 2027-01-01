//! **The pages of a copy are held until its end was seen** (`copies_held`): for each listed record
//! that copies and was not collected yet, the pools hold every page that it names
//! (`RequestSlotPages::copy_holds`). A page that a copy brings is held under the record's own
//! number, which is one more than its index in the list, and as a request slot's own. A page that a
//! copy takes out is held under the number of its transfer, which may have several records.
//!
//! **So a step shares no page with such a copy that one of the two writes**
//! (`lemma_shared_copies_seen`). A batched request of a step has a request slot for which no copy
//! is in flight, and the copies hold nothing that this request slot lists or writes
//! (`RequestSlotPages::apart_from`). Any copy that shares such a page with the step was collected
//! before the step.
//!
//! **The end of a copy is told after each of its records.** Only that call releases a hold, and
//! only those of that copy (`EngineHandle::only_copy_completed`). A copy back is one record. For an
//! offload the session asks after how many records it is over (`HostCache::pending_offload`): no
//! record of it comes after that number, and before its last record went out the number is higher
//! than any. A transfer of three records whose end is told after the first is refused
//! (`control_completed_after_the_first`).
//!
//! This is said while nothing stopped the session: after a stop no step goes out.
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
    restored_by_record::{restore_fits, took, unit_of_cache},
    copies_written::{copies_go_on, copies_right, copy_fits, said_of, CopiesKept, CopySaid},
    pages_named::{
        restores_page, is_copying, named_by, own_store, own_unit, row_lies, says_out, takes_out,
        written_by,
    },
    pages_seen::pages_seen,
    pages_seen::{lemma_named_stay},
    proved::copies_fit::lemma_page_ints,
};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    concurrent_copies::PageAt,
    control::prefix_cache::transfers::HostCache,
    page_restore::page_came,
    path::{
        each_table::{lemma_caches_tabled, lemma_plans_tabled, rows_list},
        groups::{lemma_state_pages, path_state},
        open::{
            copies::{copy_opened, CopyPlanContext, CopyOpened},
            copies_say::{lemma_copy_cache, lemma_copy_numbers},
        },
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{host_transfers::CopyHold, RequestSlotPages};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    staged_facts::{
        table_of::{caches_on, fact_on, facts_paged_on, rows_apart},
        table_words::{cells_on_table, is_table},
    },
    unit_restore::unit_named,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::StoreCell;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_split_digits;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{AssertData, DeploymentData};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    copy_numbers::{numbers_of, page_at},
    page_copies::{
        lemma_device_page_one_place, page_by_params, device_page_form, copies_page_of, says_page,
        CopyAt,
    },
    kept_cells_page::number,
    kept_covers::{lemma_paged_word, paged},
    recurrent_state_copies::state_by_params,
    kept_cache_writes::{stores_cached_positions, PagedCacheLayout},
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ParamId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound},
    mul::{
        lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

/// The offload in flight, and after how many records it is over (`HostCache::pending_offload`). A
/// session without a host cache has none.
pub(crate) open spec fn offload_in_flight(host_cache: Option<HostCache>) -> Option<(u64, u64)> {
    match host_cache {
        Some(f) => f.pending_offload(),
        None => None,
    }
}

/// The number by which a hold names the store of `u`: a page of the pools by its store's own
/// number, a unit of any of the library's own stores by -1. A request slot has the same unit in all
/// of those.
pub(crate) open spec fn way_store(u: PageAt) -> int {
    if u.0 < 0 {
        -1
    } else {
        u.0
    }
}

/// The pools hold page or unit `u` for the transfer `offload`, and record `k` is one of its
/// records.
pub(crate) open spec fn held_for_offload(
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    k: int,
    u: PageAt,
) -> bool {
    0 <= u.1 <= u32::MAX && offload is Some && k < (offload->0).1 && x.copy_holds().contains(
        CopyHold { copy: (offload->0).0, store: way_store(u), page: u.1 as u32, alone: false },
    )
}

/// The pools hold `u` for record `k`, which brings it.
pub(crate) open spec fn held_back(x: RequestSlotPages, k: int, u: PageAt) -> bool {
    0 <= u.1 <= u32::MAX && k < u64::MAX && x.copy_holds().contains(
        CopyHold { copy: (k + 1) as u64, store: way_store(u), page: u.1 as u32, alone: true },
    )
}

/// **Each page of the pools that copy `k` names is held for it**, or with `own` each unit of the
/// library's own stores. A copy that brings something back has a batched request. One that goes out
/// has none, and writes nothing on the GPU.
pub(crate) open spec fn copy_held(
    z: CopiesKept,
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    k: int,
    own: bool,
) -> bool {
    forall|u: PageAt|
        (u.0 < 0) == own && #[trigger] named_by(z, k).contains(u) ==> if took(z, k).requests.len()
            > 0 {
            held_back(x, k, u)
        } else {
            held_for_offload(x, offload, k, u) && !written_by(z, k).contains(u)
        }
}

/// **Every listed copy that is not among the first `seen` records has what it names held.**
#[verifier::opaque]
pub(crate) open spec fn copies_held(
    z: CopiesKept,
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    seen: nat,
    own: bool,
) -> bool {
    forall|k: int|
        seen <= k < z.kinds.len() && is_copying(z, k) ==> #[trigger] copy_held(
            z,
            x,
            offload,
            k,
            own,
        )
}

/// What the session keeps of the holds, and what they are for: each listed record went out after
/// every end that it had to wait for, of the pages and of the states (`pages_seen`). This holds
/// also for a record that failed while it was submitted.
pub(in crate::execution_state) open(in crate::execution_state) spec fn holds_now<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
    &&& s.fault is None ==> copies_held(
        s.copied(),
        s.handle.pages(),
        offload_in_flight(s.policy.host_cache),
        s.reads.collected(),
        false,
    )
    // The same for the units of the library's own stores: no step reads a state that is still being
    // brought back, or writes into a unit that is still being copied out.
    &&& s.fault is None ==> copies_held(
        s.copied(),
        s.handle.pages(),
        offload_in_flight(s.policy.host_cache),
        s.reads.collected(),
        true,
    )
    &&& pages_seen(s.copied(), s.path.view().finished_at_submission, false)
    &&& pages_seen(s.copied(), s.path.view().finished_at_submission, true)
}

// ---------------------------------------------------------------- What a call may do
/// Whatever was held for a copy that is not among the first `seen` records is still held.
#[verifier::opaque]
pub(crate) open spec fn holds_preserved(
    z: CopiesKept,
    a: (RequestSlotPages, Option<(u64, u64)>),
    b: (RequestSlotPages, Option<(u64, u64)>),
    seen: nat,
) -> bool {
    forall|k: int, own: bool|
        seen <= k < z.kinds.len() && is_copying(z, k) && copy_held(z, a.0, a.1, k, own)
            ==> #[trigger] copy_held(z, b.0, b.1, k, own)
}

/// **What a call leaves of the holds**: all of them, and the same transfer; or all but those of
/// copies that were collected. `a`: the pools and the transfer before the call, `b`: after it.
pub(crate) open spec fn holds_preserved_until_seen(
    z: CopiesKept,
    a: (RequestSlotPages, Option<(u64, u64)>),
    b: (RequestSlotPages, Option<(u64, u64)>),
    seen: nat,
) -> bool {
    a.0.copy_holds().subset_of(b.0.copy_holds()) && a.1 == b.1 || holds_preserved(z, a, b, seen)
}

/// So the holds that are needed are still there, and they are needed for no more copies than
/// before.
pub(crate) proof fn lemma_held_on(
    z: CopiesKept,
    a: (RequestSlotPages, Option<(u64, u64)>),
    b: (RequestSlotPages, Option<(u64, u64)>),
    was: nat,
    seen: nat,
    own: bool,
)
    requires
        copies_held(z, a.0, a.1, was, own) && was <= seen && holds_preserved_until_seen(
            z,
            a,
            b,
            seen,
        ),
    ensures
        copies_held(z, b.0, b.1, seen, own),
{
    reveal(copies_held);
    reveal(holds_preserved);
    assert forall|k: int|
        seen <= k < z.kinds.len() && is_copying(z, k) implies #[trigger] copy_held(
        z,
        b.0,
        b.1,
        k,
        own,
    ) by {
        assert(copy_held(z, a.0, a.1, k, own));
    }
}

/// **The holds suffice for a longer list**, if none of the new records copies, or what each of them
/// names is held already.
pub(crate) proof fn lemma_held_listed(
    a: CopiesKept,
    b: CopiesKept,
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    seen: nat,
    own: bool,
)
    requires
        copies_go_on(a, b) && copies_held(a, x, offload, seen, own),
        forall|k: int|
            a.kinds.len() <= k < b.kinds.len() && is_copying(b, k) ==> #[trigger] copy_held(
                b,
                x,
                offload,
                k,
                own,
            ),
    ensures
        copies_held(b, x, offload, seen, own),
{
    reveal(copies_held);
    assert(a.kinds.len() <= b.kinds.len()) by {
        reveal(copies_go_on);
    }
    assert forall|k: int|
        seen <= k < b.kinds.len() && is_copying(b, k) implies #[trigger] copy_held(
        b,
        x,
        offload,
        k,
        own,
    ) by {
        if k < a.kinds.len() {
            lemma_named_stay(a, b, k);
            assert(copy_held(a, x, offload, k, own));
            assert(took(b, k).requests.len() == took(a, k).requests.len()) by {
                reveal(copies_go_on);
            }
        }
    }
}

/// **An offload begins when none was in flight**: the pools hold what they held.
pub(crate) proof fn lemma_offload_begins(
    z: CopiesKept,
    a: (RequestSlotPages, Option<(u64, u64)>),
    b: (RequestSlotPages, Option<(u64, u64)>),
    seen: nat,
)
    requires
        a.0.copy_holds().subset_of(b.0.copy_holds()) && a.1 is None,
    ensures
        holds_preserved(z, a, b, seen),
{
    reveal(holds_preserved);
}

/// **The last record of an offload went out**: the offload is over after as many records as there
/// are.
pub(crate) proof fn lemma_offload_sent(
    z: CopiesKept,
    x: RequestSlotPages,
    offload: (u64, u64),
    records: u64,
    seen: nat,
)
    requires
        z.kinds.len() <= records,
    ensures
        holds_preserved(z, (x, Some(offload)), (x, Some((offload.0, records))), seen),
{
    reveal(holds_preserved);
}

/// **The pools were told of the end of copy `copy` with `seen` records collected**, and what was
/// held for it is released. The copy is one of these records, or it is the offload, and then all
/// its records are among them.
pub(crate) proof fn lemma_copy_completed(
    z: CopiesKept,
    a: (RequestSlotPages, Option<(u64, u64)>),
    b: (RequestSlotPages, Option<(u64, u64)>),
    copy: u64,
    seen: nat,
)
    requires
        copy <= seen && b.0.copy_holds_but(a.0, copy),
        a.1 is Some && (a.1->0).0 == copy && seen < (a.1->0).1 ==> b == a,
        a.1 is Some && (a.1->0).0 == copy && seen >= (a.1->0).1 ==> b.1 is None,
        a.1 is None || (a.1->0).0 != copy ==> b.1 == a.1,
    ensures
        holds_preserved(z, a, b, seen),
{
    reveal(holds_preserved);
    reveal(RequestSlotPages::copy_holds_but);
    if b != a {
        assert forall|k: int, own: bool|
            seen <= k < z.kinds.len() && is_copying(z, k) && copy_held(
                z,
                a.0,
                a.1,
                k,
                own,
            ) implies #[trigger] copy_held(z, b.0, b.1, k, own) by {
            assert forall|u: PageAt|
                (u.0 < 0) == own && #[trigger] named_by(z, k).contains(u) implies if took(
                z,
                k,
            ).requests.len() > 0 {
                held_back(b.0, k, u)
            } else {
                held_for_offload(b.0, b.1, k, u) && !written_by(z, k).contains(u)
            } by {
                if took(z, k).requests.len() > 0 {
                    assert(held_back(a.0, k, u));
                    let w = CopyHold {
                        copy: (k + 1) as u64,
                        store: way_store(u),
                        page: u.1 as u32,
                        alone: true,
                    };
                    assert(a.0.copy_holds().contains(w) && w.copy != copy);
                } else {
                    assert(held_for_offload(a.0, a.1, k, u));
                    let w = CopyHold {
                        copy: (a.1->0).0,
                        store: way_store(u),
                        page: u.1 as u32,
                        alone: false,
                    };
                    assert(a.0.copy_holds().contains(w) && w.copy != copy);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- A new copy
/// **What record `k` brings is held for it** as soon as the pools took its batched request
/// (`RequestSlotPages::record_pages_held`). Its plan finds nothing on the GPU by a number.
pub(crate) proof fn lemma_back_held(
    z: CopiesKept,
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    k: int,
)
    requires
        is_copying(z, k) && k < z.taken.len() && k < u64::MAX && z.taken == x.log().taken && took(
            z,
            k,
        ).requests.len() > 0,
        x.record_pages_held((k + 1) as u64, k) && restore_fits(z, k, said_of(z.records[k]))
            && takes_none(z.raw, said_of(z.records[k]).plan),
    ensures
        copy_held(z, x, offload, k, false),
{
    let (s, t) = (said_of(z.records[k]), took(z, k));
    assert(t == x.log().taken[k]);
    reveal(RequestSlotPages::record_pages_held);
    assert forall|u: PageAt| u.0 >= 0 && #[trigger] named_by(z, k).contains(u) implies held_back(
        x,
        k,
        u,
    ) by {
        assert(!own_unit(z, k, u, false));
        assert(!takes_out(z, k, u)) by {
            reveal(takes_none);
        }
        if row_lies(z, k, u, true) {
            let (r, p, cell) = choose|r: int, p: int, cell: int|
                0 <= r < t.requests.len() && 0 <= p < t.requests[r].chain.len()
                    && #[trigger] t.lies(r, p, StoreCell { store: u.0, unit: u.1, cell })
                    && t.is_new_step(r, p);
            assert(t.lies(r, p, StoreCell { store: u.0, unit: u.1, cell }));
        } else {
            reveal(restore_fits);
            reveal(page_came);
            reveal(unit_named);
            let (a, i, b) = choose|a: AssertData, i: int, b: CopyAt|
                0 <= i < z.caches.len() && #[trigger] says_page(z.raw, s.plan, a, z.caches[i], b)
                    && u == (z.chain[z.of[i]].0, s.ints[ParamId(b.device_unit as nat)]);
            let p = choose|p: int| #[trigger] page_came(s, unit_of_cache(z, i), b, t, p);
            let c = unit_of_cache(z, i).cells;
            lemma_split_digits(p as nat, 0, c as nat);
            lemma_mul_nonnegative(p, c);
            let at = StoreCell { store: u.0, unit: u.1, cell: 0 };
            assert(t.lies(0, p * c, at) && t.is_new_step(0, p * c));
        }
    }
}

/// The records of plan `plan` find nothing on the GPU by their numbers, neither a page nor a state:
/// they copy nothing out.
#[verifier::opaque]
pub(crate) open spec fn takes_none(d: DeploymentData, plan: int) -> bool {
    forall|y: int|
        0 <= y < d.plans@[plan].entry@.len() ==> !page_by_params(
            #[trigger] d.plans@[plan].entry@[y],
        ) && !state_by_params(d.plans@[plan].entry@[y])
}

/// **What a record that copies out says of itself is held for the transfer**: the pages, or with
/// `own` the units. `n`, the record's number, is one of the transfer's. This is asked before the
/// record goes out.
#[verifier::opaque]
pub(crate) open spec fn declared_offload_held(
    z: CopiesKept,
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    n: int,
    s: CopySaid,
    own: bool,
) -> bool {
    forall|u: PageAt|
        (u.0 < 0) == own && #[trigger] says_out(z, s, u) ==> held_for_offload(x, offload, n, u)
}

/// The pages of a copy from store `k` are held. The caller that submits the copy shows this. No
/// record has the highest number.
#[verifier::opaque]
pub(crate) open spec fn list_held(
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    n: int,
    k: int,
    pages: Seq<CopiedPage>,
) -> bool {
    forall|i: int|
        0 <= i < pages.len() && n < u64::MAX ==> held_for_offload(
            x,
            offload,
            n,
            (k, (#[trigger] pages[i]).device_place as int),
        )
}

/// **Each page that a record of plan `q` copies out is of store `k`**, whichever cache its facts
/// are read as one of: a copy is from one store.
#[verifier::opaque]
pub(crate) open spec fn out_of(z: CopiesKept, q: int, k: int) -> bool {
    0 <= k && forall|y: int, of: (int, int), i: int, at: CopyAt|
        0 <= y < z.raw.plans@[q].entry@.len() && page_by_params(z.raw.plans@[q].entry@[y]) && 0 <= i
            < z.caches.len() && i < z.of.len() && #[trigger] copies_page_of(
            z.raw,
            (q, y),
            of,
            z.caches[i],
            at,
        ) ==> z.chain[z.of[i]].0 == k
}

/// A fact that copies a page states every number of the page's cache, so if it can be read as a
/// page of two caches, they are the same cache.
proof fn lemma_copy_reads_one_cache(
    d: DeploymentData,
    at: (int, int),
    a: ((int, int), PagedCacheLayout, CopyAt),
    b: ((int, int), PagedCacheLayout, CopyAt),
)
    requires
        copies_page_of(d, at, a.0, a.1, a.2) && copies_page_of(d, at, b.0, b.1, b.2),
    ensures
        a.1 == b.1,
{
    reveal(copies_page_of);
    reveal(device_page_form);
    let v = d.plans@[at.0].entry@[at.1].den()->Stores_view;
    let (l, m) = (v.cells[0].offset.linear, v.bounds);
    assert(m[0] == number(a.1.rows_per_page) && m[0] == number(b.1.rows_per_page) && m[2] == number(
        a.1.layout.elements_per_row,
    ) && m[2] == number(b.1.layout.elements_per_row));
    assert(l.terms[0].0 == a.1.layout.row_bytes && l.terms[0].0 == b.1.layout.row_bytes
        && l.terms[2].0 == a.1.layout.page_bytes && l.terms[2].0 == b.1.layout.page_bytes
        && l.constant == a.1.base && l.constant == b.1.base);
    assert(a.1.layout == b.1.layout);
}

/// **A plan that copies from the store with block table `c.store` takes pages of that store and of
/// no other.** A serving fact that reads one of its values finds its pages by one block table, and
/// that is the table of each cache that the fact fits (`pages_tabled`).
pub(super) proof fn lemma_out_of<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, q: int, c: CopyOpened)
    requires
        s.holds() && copy_opened(s.copying.over(), q, c) && 0 <= q < s.copied().raw.plans@.len(),
        c.numbers.caches@.len() > 0 && c.store_or_table < s.handle.chain_stores().len(),
    ensures
        out_of(s.copied(), q, s.handle.chain_stores()[c.store_or_table as int].store.0 as int),
{
    let (p, z, over, d) = (
        s.path.view(),
        s.copied(),
        s.copying.over(),
        s.path.startup().served().d(),
    );
    let (es, m) = (z.raw.plans@[q].entry@, c.numbers);
    assert(path_state(p, d) && s.copying_right()) by {
        s.lemma_path_state();
        s.lemma_copying_right();
    }
    assert(over.raw == z.raw && over.caches =~= z.caches && over.cache_tables =~= z.of);
    lemma_state_pages(p, d);
    lemma_copy_numbers(over, q, c);
    let ts = rows_list(p.update, p.shapes());
    let (cs, of) = lemma_caches_tabled(
        z.raw,
        p.opened.0.spec_plans(),
        (p.pools, p.stores),
        p.update,
        p.shapes(),
    );
    lemma_plans_tabled(z.raw, p.opened.0.spec_plans(), (p.pools, p.stores), p.update, p.shapes());
    assert forall|y: int, r: (int, int), i: int, at: CopyAt|
        0 <= y < es.len() && page_by_params(es[y]) && 0 <= i < z.caches.len() && i < z.of.len()
            && #[trigger] copies_page_of(
            z.raw,
            (q, y),
            r,
            z.caches[i],
            at,
        ) implies z.chain[z.of[i]].0
        == s.handle.chain_stores()[c.store_or_table as int].store.0 by {
        reveal(numbers_of);
        let w = choose|w: ((int, int), int, int)| #[trigger] page_at(z.raw, q, y, m, w);
        assert(page_at(z.raw, q, y, m, w));
        lemma_copy_reads_one_cache(
            z.raw,
            (q, y),
            (r, z.caches[i], at),
            (w.0, m.caches@[w.1].den(), m.pages@[w.2]),
        );
        let j = lemma_copy_cache(over, q, c, w.1);
        assert(z.caches[i] == z.caches[j] && z.of[j] == c.store_or_table);
        // One serving fact, whose pages both of them find by its table.
        let a = z.raw.plans@[r.0].entry@[r.1];
        assert(paged(a) && stores_cached_positions(a.den(), z.caches[i]) && 0 <= r.0
            < z.raw.plans@.len() && 0 <= r.1 < z.raw.plans@[r.0].entry@.len()) by {
            reveal(copies_page_of);
        }
        let n = lemma_paged_word(a);
        reveal(caches_on);
        assert(cs[i].den() == p.pools[i].0 && cs[j].den() == p.pools[j].0 && of[i] < ts.len()
            && of[j] < ts.len());
        reveal(facts_paged_on);
        assert(facts_paged_on(z.raw.plans@[r.0].entry@, cs, of, ts));
        assert(fact_on(a, cs, of, ts));
        reveal(fact_on);
        reveal(cells_on_table);
        assert(cells_on_table(a->Stores_view.cells@, ts[of[i] as int]) && cells_on_table(
            a->Stores_view.cells@,
            ts[of[j] as int],
        ));
        reveal(rows_apart);
        let b = a->Stores_view.cells@[n].offset.words@[0].1.buffer;
        assert(is_table(ts[of[i] as int], b) && is_table(ts[of[j] as int], b));
        assert(of[i] == of[j]);
        assert(z.of[i] == of[i] && z.of[j] == of[j]);
    }
    reveal(out_of);
}

/// So all that the record says of itself is held: its numbers name no page but those of the list.
/// `at`: the record's number, and the store that it copies from.
pub(super) proof fn lemma_declared_offload_held(
    z: CopiesKept,
    a: (RequestSlotPages, Option<(u64, u64)>),
    at: (int, int),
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
        at.0 < u64::MAX && (c.1.numbers.caches@.len() > 0 ==> out_of(z, c.0, at.1) && list_held(
            a.0,
            a.1,
            at.0,
            at.1,
            list.0,
        )),
    ensures
        declared_offload_held(z, a.0, a.1, at.0, s, false),
{
    let (n, k) = at;
    reveal(declared_offload_held);
    reveal(list_held);
    reveal(out_of);
    let ((x, offload), (pages, ints)) = (a, list);
    let (q, m) = (c.0, c.1.numbers);
    let es = z.raw.plans@[q].entry@;
    assert forall|u: PageAt| u.0 >= 0 && #[trigger] says_out(z, s, u) implies held_for_offload(
        x,
        offload,
        n,
        u,
    ) by {
        let (y, of, i, at) = choose|y: int, of: (int, int), i: int, at: CopyAt|
            0 <= y < es.len() && page_by_params(es[y]) && 0 <= i < z.caches.len() && i < z.of.len()
                && 0 <= z.of[i] < z.chain.len() && #[trigger] copies_page_of(
                z.raw,
                (s.plan, y),
                of,
                z.caches[i],
                at,
            ) && u == (z.chain[z.of[i]].0, s.ints[ParamId(at.device_unit as nat)]);
        assert(copies_page_of(z.raw, (s.plan, y), of, z.caches[i], at));
        lemma_copy_numbers(over, q, c.1);
        reveal(numbers_of);
        let w = choose|w: ((int, int), int, int)| #[trigger] page_at(z.raw, q, y, m, w);
        lemma_device_page_one_place(
            z.raw,
            (q, y),
            (of, z.caches[i], at),
            (w.0, m.caches@[w.1].den(), m.pages@[w.2]),
        );
        lemma_page_ints(m, c.1.rest@, pages, ints, w.2);
        assert(z.chain[z.of[i]].0 == k);
        assert(held_for_offload(x, offload, n, (k, pages[w.2].device_place as int)));
        assert(u == (k, pages[w.2].device_place as int));
    }
}

/// **And so what the record names is held once it is on the list**: it has no batched request in
/// the pages, so it brings nothing back.
pub(crate) proof fn lemma_out_held(
    z: CopiesKept,
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    k: int,
)
    requires
        is_copying(z, k) && took(z, k).requests.len() == 0 && copy_fits(
            z,
            k,
            said_of(z.records[k]),
        ),
        forall|u: PageAt|
            u.0 >= 0 && #[trigger] says_out(z, said_of(z.records[k]), u) ==> held_for_offload(
                x,
                offload,
                k,
                u,
            ),
    ensures
        copy_held(z, x, offload, k, false),
{
    assert forall|u: PageAt|
        u.0 >= 0 && #[trigger] named_by(z, k).contains(u) implies held_for_offload(x, offload, k, u)
        && !written_by(z, k).contains(u) by {
        assert(!own_unit(z, k, u, false) && !own_unit(z, k, u, true) && !row_lies(z, k, u, true));
        lemma_no_row_restores_none(z, k, u);
        assert(says_out(z, said_of(z.records[k]), u));
    }
}

/// A record that has no batched request in the pages brings none back.
pub(crate) proof fn lemma_no_row_restores_none(z: CopiesKept, k: int, u: PageAt)
    requires
        copy_fits(z, k, said_of(z.records[k])) && took(z, k).requests.len() == 0,
    ensures
        !restores_page(z, k, u),
{
    reveal(copy_fits);
    reveal(restore_fits);
    reveal(page_came);
    let s = said_of(z.records[k]);
    if restores_page(z, k, u) {
        let (a, i, b) = choose|a: AssertData, i: int, b: CopyAt|
            0 <= i < z.caches.len() && #[trigger] says_page(z.raw, s.plan, a, z.caches[i], b) && u
                == (z.chain[z.of[i]].0, s.ints[ParamId(b.device_unit as nat)]);
        let p = choose|p: int| #[trigger] page_came(s, unit_of_cache(z, i), b, took(z, k), p);
        assert(page_came(s, unit_of_cache(z, i), b, took(z, k), p));
    }
}

// ---------------------------------------------------------------- What it is for
/// **Each copy before step `k` is one of the first `seen` if it shares a page of the pools with the
/// step and one of the two writes that page**: `pages_seen::shared_records_seen` of a step, without
/// the units of the library's own stores.
#[verifier::opaque]
pub(crate) open spec fn shared_copies_seen(z: CopiesKept, k: int, seen: nat) -> bool {
    forall|j: int, u: PageAt|
        0 <= j < k && u.0 >= 0 && is_copying(z, j) && #[trigger] named_by(z, j).contains(u)
            && named_by(z, k).contains(u) && (written_by(z, j).contains(u) || written_by(
            z,
            k,
        ).contains(u)) ==> j < seen
}

/// Page `u` stands in the page list of a batched request of record `k`. With `new` it stands where
/// a new step has its place, whether a step lies there or not.
pub(crate) open spec fn nested_lists(z: CopiesKept, k: int, u: PageAt, new: bool) -> bool {
    let t = took(z, k);
    exists|s: int, p: int|
        0 <= s < t.requests.len() && 0 <= p && #[trigger] (t.unit)(u.0, s, p) == u.1 && (new ==> (p
            + 1) * (t.cells)(u.0) > t.requests[s].old)
}

/// **A step goes out after the end of each copy that it shares a page with, if one of the two
/// writes that page**: no copy in flight holds a page that the step's batched requests list. `x`:
/// the pools when the batched requests were made, `offload`: the offload at that time.
pub(crate) proof fn lemma_shared_copies_seen(
    z: CopiesKept,
    x: RequestSlotPages,
    offload: Option<(u64, u64)>,
    k: int,
    seen: nat,
)
    requires
        copies_held(z, x, offload, seen, false) && k < z.kinds.len() && !is_copying(z, k),
        x.apart_from(took(z, k)),
    ensures
        shared_copies_seen(z, k, seen),
{
    reveal(shared_copies_seen);
    reveal(copies_held);
    reveal(RequestSlotPages::apart_from);
    let t = took(z, k);
    assert forall|j: int, u: PageAt|
        0 <= j < k && u.0 >= 0 && is_copying(z, j) && #[trigger] named_by(z, j).contains(u)
            && named_by(z, k).contains(u) && (written_by(z, j).contains(u) || written_by(
            z,
            k,
        ).contains(u)) implies j < seen by {
        if j >= seen {
            assert(copy_held(z, x, offload, j, false));
            assert(!own_unit(z, k, u, false) && !own_unit(z, k, u, true));
            if took(z, j).requests.len() > 0 {
                assert(held_back(x, j, u));
                let w = CopyHold {
                    copy: (j + 1) as u64,
                    store: u.0,
                    page: u.1 as u32,
                    alone: true,
                };
                lemma_lies_lists(z, k, u, false);
                let (s, p) = choose|s: int, p: int|
                    0 <= s < t.requests.len() && 0 <= p && #[trigger] (t.unit)(u.0, s, p) == u.1;
                assert(x.copy_holds().contains(w) && (t.unit)(w.store, s, p) == w.page);
            } else {
                assert(held_for_offload(x, offload, j, u));
                let w = CopyHold {
                    copy: (offload->0).0,
                    store: u.0,
                    page: u.1 as u32,
                    alone: false,
                };
                lemma_lies_lists(z, k, u, true);
                let (s, p) = choose|s: int, p: int|
                    0 <= s < t.requests.len() && 0 <= p && #[trigger] (t.unit)(u.0, s, p) == u.1
                        && (p + 1) * (t.cells)(u.0) > t.requests[s].old;
                assert(x.copy_holds().contains(w) && (t.unit)(w.store, s, p) == w.page);
            }
        }
    }
}

/// If a cached position of a batched request lies in a page, that page is in the batched request's
/// list.
proof fn lemma_lies_lists(z: CopiesKept, k: int, u: PageAt, new: bool)
    requires
        row_lies(z, k, u, new),
    ensures
        nested_lists(z, k, u, new) && u.1 >= 0,
{
    let t = took(z, k);
    let (s, x, cell) = choose|s: int, x: int, cell: int|
        0 <= s < t.requests.len() && 0 <= x < t.requests[s].chain.len() && #[trigger] t.lies(
            s,
            x,
            StoreCell { store: u.0, unit: u.1, cell },
        ) && (new ==> t.is_new_step(s, x));
    let c = (t.cells)(u.0);
    let p = x / c;
    assert(0 <= p && x < (p + 1) * c) by {
        lemma_div_pos_is_pos(x, c);
        lemma_fundamental_div_mod(x, c);
        lemma_mod_bound(x, c);
        lemma_mul_is_commutative(c, p);
        lemma_mul_is_distributive_add_other_way(c, p, 1);
    }
    assert((t.unit)(u.0, s, p) == u.1);
}

// ---------------------------------------------------------------- What it refuses, and what it
// lets in
/// **Control: a transfer of three records whose end is told after the first one.** Its records are
/// 0 to 2 and its number is 1. With one record collected nothing is held for it any more, though
/// record 1 still names a page.
proof fn control_completed_after_the_first(z: CopiesKept, x: RequestSlotPages, u: PageAt)
    requires
        z.kinds.len() == 3 && is_copying(z, 1) && took(z, 1).requests.len() == 0 && u.0 >= 0
            && named_by(z, 1).contains(u),
    ensures
        !copies_held(z, x, None, 1, false),
{
    reveal(copies_held);
    if copies_held(z, x, None, 1, false) {
        assert(copy_held(z, x, None, 1, false));
        assert(held_for_offload(x, None, 1, u));
    }
}

/// **Control: a page of store 1 is held as the page of store 0 with the same number.** In its own
/// store nobody holds it, so it could be given to another request while its copy runs.
proof fn control_held_in_another_store(x: RequestSlotPages, pages: Seq<CopiedPage>)
    requires
        pages.len() == 1 && forall|w: CopyHold| #[trigger]
            x.copy_holds().contains(w) ==> w.store == 0,
    ensures
        !list_held(x, Some((7u64, u64::MAX)), 3, 1, pages),
{
    reveal(list_held);
    if list_held(x, Some((7u64, u64::MAX)), 3, 1, pages) {
        assert(held_for_offload(
            x,
            Some((7u64, u64::MAX)),
            3,
            (1int, pages[0].device_place as int),
        ));
    }
}

/// **Control: a plan that copies a page of store 1 is said to copy from store 0.** `y`: its fact,
/// which is about a page of cache `i`.
proof fn control_plan_of_another_store(
    z: CopiesKept,
    q: int,
    y: int,
    of: (int, int),
    i: int,
    at: CopyAt,
)
    requires
        0 <= y < z.raw.plans@[q].entry@.len() && page_by_params(z.raw.plans@[q].entry@[y])
            && copies_page_of(z.raw, (q, y), of, z.caches[i], at),
        0 <= i < z.caches.len() && i < z.of.len() && z.chain[z.of[i]].0 == 1,
    ensures
        !out_of(z, q, 0),
{
    reveal(out_of);
}

/// **A request that joins a page of the prefix cache while a copy takes it out is let in.** Record
/// 0 copies the page out and still runs. Record 1 is a step with a batched request that lists the
/// page. Neither of the two writes it.
proof fn control_reader_let_in(z: CopiesKept, u: PageAt)
    requires
        forall|v: PageAt| #[trigger]
            named_by(z, 0).contains(v) && named_by(z, 1).contains(v) ==> v == u,
        !written_by(z, 0).contains(u) && !written_by(z, 1).contains(u),
    ensures
        shared_copies_seen(z, 1, 0),
{
    reveal(shared_copies_seen);
}

} // verus!
