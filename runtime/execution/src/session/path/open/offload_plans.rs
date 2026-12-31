//! **The plans of the host offload** ([`OffloadPlans`]), chosen once when the session opens: for
//! each store of pages the plans that offload its pages, by the number of pages, and the one that
//! restores a page ([`PagePlans`]); and the two that offload and restore a state. A deployment
//! without all of them has none, and then no request is offloaded to the host's memory.
//!
//! Two things are checked here once, and never at a call: each offload plan has a value in common
//! with the restore plan of its kind (`copies_meet`), and states each page that its record names
//! (`names_page`). So for each value that a record restores, `lemma_back_pairs` names the fact by
//! which a record of the offload plan left it.
#[cfg(verus_keep_ghost)]
use super::copies::{CopyPlanContext, CopyOpened};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    restore_params::restore_params_are,
    host_copies::{copies_meet, host_cache_fact, names_page, one_for_one, page_by},
    restored_unit::by_number,
    page_copies::position_by_param_only,
};
use coral_collections::ragged::Ragged;
use coral_plan_dataflow::page_copies::CopyAt;
use vstd::prelude::*;

verus! {

/// **One buffer in the host's memory of an offload plan**: which piece of which page it is. A
/// plan's list has them in the order of the slots that its records take.
///
/// A place in the host cache has pieces 0, 1, 2 and so on, on each GPU. For an offload plan, piece
/// `n` of a page is the `n`-th piece of the place on that GPU. A restore plan does no counting of
/// its own: it reads the piece of the buffer that its own is paired with ([`OffloadedPage`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostCacheUse {
    /// The buffer's number in the plan.
    pub buffer: u64,
    /// The GPU that the slot belongs to, from which the copy is made.
    pub gpu: u64,
    /// The page of the record that it belongs to.
    pub page: u32,
    /// The piece of that page on that GPU.
    pub piece: usize,
}

/// One slot that a record of a restore plan reads, in the order of its copies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostCacheRead {
    /// The buffer's number in the plan.
    pub buffer: u64,
    /// The GPU that the copy writes to.
    pub gpu: u64,
    /// The piece of the place in the host cache on that GPU.
    pub piece: usize,
    /// The buffer of the offload plan that filled the slot.
    pub offload_buffer: u64,
}

/// **Which buffer of an offload plan held what each buffer of the restore plan finds**, for one
/// page of the offload plan.
pub struct OffloadedPage {
    /// The offload plan.
    pub plan: usize,
    /// The index of the page in its record.
    pub page: u32,
    /// The buffer of the restore plan, and that of the offload plan.
    pub pairs: Vec<(u64, u64)>,
    /// The slots that follow from them, one for each copy of the restore plan.
    pub reads: Vec<HostCacheRead>,
}

/// A plan that restores one page or one state, and what a record of it writes.
pub struct RestorePlan {
    /// The plan.
    pub plan: usize,
    /// The parameters that give the place on the GPU, the request's batch index, and the position
    /// of the page's first row, or of the state's step.
    pub position_params: CopyAt,
    /// The integers that all records of the plan share, with a placeholder at the three parameters
    /// that each record sets itself (`rest_right`).
    pub rest: Vec<i64>,
    /// The number of rows in a page; 1 for a state.
    pub positions: i64,
    /// For each offload plan and each of its pages, which buffers held what the buffers of this
    /// plan find.
    pub offloaded_pages: Vec<OffloadedPage>,
}

/// A plan that offloads pages.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OffloadPlan {
    /// The plan.
    pub plan: usize,
    /// The number of pages that it offloads at once.
    pub pages: usize,
}

/// The plans for the pages of one store.
pub struct PagePlans {
    /// The store's block table.
    pub table: usize,
    /// Those that offload its pages, in increasing order of the number of pages.
    pub offload: Vec<OffloadPlan>,
    /// The one that restores a page.
    pub restore: RestorePlan,
}

/// The offload and restore plans of a deployment.
pub struct OffloadPlans {
    /// The plans for the pages of each store, by store.
    pub pages: Vec<PagePlans>,
    /// The plan that offloads a state and the one that restores it, if the model keeps states.
    pub recurrent_states: Option<(usize, RestorePlan)>,
    /// The buffers in the host's memory of each offload plan; empty for every other plan. This is
    /// only advice: the path checks each list of slots.
    pub uses: Ragged<HostCacheUse>,
}

/// **Offload plan `o` left what restore plan `b` restores**, whichever page of its record it was:
/// the two share a value, and `o` states each page that its record names.
#[verifier::opaque]
pub open spec fn left_by(x: CopyPlanContext, p: Seq<Option<CopyOpened>>, o: int, b: int) -> bool {
    &&& 0 <= o < p.len() && p[o] is Some && copies_meet(x.raw, b, o)
    &&& forall|i: int|
        0 <= i < p[o]->0.numbers.pages@.len() ==> names_page(
            x.raw,
            o,
            ((#[trigger] p[o]->0.numbers.pages@[i]).row, p[o]->0.numbers.pages@[i].first),
        )
}

/// Some slot of the list has both buffers of the pair `want`.
#[verifier::opaque]
pub open spec fn has_slot(r: Seq<HostCacheRead>, want: (u64, u64)) -> bool {
    exists|n: int|
        0 <= n < r.len() && (#[trigger] r[n]).buffer == want.0 && r[n].offload_buffer == want.1
}

/// Each pair has its slot on the list.
#[verifier::opaque]
pub open spec fn reads_all(pairs: Seq<(u64, u64)>, r: Seq<HostCacheRead>) -> bool {
    forall|j: int| 0 <= j < pairs.len() ==> has_slot(r, #[trigger] pairs[j])
}

/// **The pairs are those of the plans** (`page_by`): each value that the restore plan finds was
/// left by the offload plan in the buffer of the pair, by the fact that names page `at`. A page has
/// the same number of rows in both.
#[verifier::opaque]
pub open spec fn pairs_right(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    b: RestorePlan,
    l: OffloadedPage,
) -> bool {
    &&& 0 <= l.plan < p.len() && p[l.plan as int] is Some && l.page
        < p[l.plan as int]->0.numbers.pages@.len()
    &&& ({
        let n = p[l.plan as int]->0.numbers.pages@[l.page as int];
        one_for_one(l.pairs@) && page_by(
            x.raw,
            b.plan as int,
            l.plan as int,
            (n.row, n.first),
            l.pairs@,
        ) && reads_all(l.pairs@, l.reads@) && p[l.plan as int]->0.numbers.rows == b.positions
    })
}

/// **Plan `b.plan` restores one page of store `of` and none of another store, or with `None` one
/// state**: each value that it finds in the host's memory is of the rows that `b.at` names, and
/// `b.at` also names where it leaves them on the GPU. `b.rest` has one integer for each parameter
/// of the plan, the batch index is 0, and none of the three parameters counts rows or picks.
#[verifier::opaque]
pub open spec fn restores_one(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    b: RestorePlan,
    of: Option<int>,
) -> bool {
    let (q, d) = (b.plan as int, x.raw);
    &&& 0 <= q < d.plans@.len() && super::copies::rest_right(
        b.rest@,
        d.plans@[q].frame.params@.len(),
        x.counts,
    ) && 0 < b.positions && (of is None ==> b.positions == 1)
    &&& b.position_params.device_unit < b.rest@.len() && b.position_params.row < b.rest@.len()
        && b.position_params.first < b.rest@.len() && b.rest@[b.position_params.row as int] == 0
        && b.position_params.device_unit != b.position_params.row && b.position_params.device_unit
        != b.position_params.first && b.position_params.row != b.position_params.first
    &&& super::copies::counts_apart(b.position_params, x.counts) && b.position_params.row
        != x.counts.0 && b.position_params.row
        != x.counts.1
    // The values that it finds by its record's numbers are all in the host's memory, and by the
    // same numbers it states where it leaves them.
    &&& restore_params_are(d, q, b.position_params) && forall|y: int|
        0 <= y < d.plans@[q].entry@.len() && position_by_param_only(
            #[trigger] d.plans@[q].entry@[y],
        ) ==> host_cache_fact(d, q, d.plans@[q].entry@[y])
            && d.plans@[q].entry@[y].den()->Stores_view.bounds[0].constant == b.positions
    &&& forall|i: int|
        0 <= i < b.offloaded_pages@.len() ==> pairs_right(
            x,
            p,
            b,
            #[trigger] b.offloaded_pages@[i],
        )
    // A page is restored with all the layers of its store, and the plan states nothing about
    // another store.
    &&& forall|i: int|
        0 <= i < x.caches.len() ==> by_number(d, q, (#[trigger] x.caches[i]).layout.pool.0) == (of
            == Some(x.page_stores[i])) && (of == Some(x.page_stores[i])
            ==> x.caches[i].rows_per_page == b.positions)
    &&& of is Some ==> forall|g: int, i: int|
        0 <= g < x.state_store_count && 0 <= i < (x.state_store_buffers)(g).len() ==> !by_number(
            d,
            q,
            #[trigger] (x.state_store_buffers)(g)[i] as nat,
        )
}

/// **The plans for the pages of store `k` fit one another**: the restore plan restores a page of
/// that store, and each of the offload plans takes pages of it and leaves exactly what the restore
/// plan finds.
#[verifier::opaque]
pub open spec fn pages_right(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    k: int,
    t: PagePlans,
) -> bool {
    &&& x.tables[k] == Some(t.table as int) && restores_one(x, p, t.restore, Some(k)) && 0
        < t.offload@.len()
    &&& forall|i: int|
        0 <= i < t.offload@.len() ==> {
            let o = #[trigger] t.offload@[i];
            &&& left_by(x, p, o.plan as int, t.restore.plan as int) && 0 < o.pages
                == p[o.plan as int]->0.numbers.pages@.len()
            &&& p[o.plan as int]->0.numbers.caches@.len() > 0 && p[o.plan as int]->0.store_or_table
                == t.table && p[o.plan as int]->0.numbers.rows == t.restore.positions
        }
        // The offload plans whose records a page of this store is restored from took it from this
        // store.
    &&& forall|i: int|
        0 <= i < t.restore.offloaded_pages@.len() ==> p[(
        #[trigger] t.restore.offloaded_pages@[i]).plan as int]->0.store_or_table == t.table
    &&& forall|i: int, j: int|
        0 <= i < j < t.offload@.len() ==> (#[trigger] t.offload@[i]).pages < (
        #[trigger] t.offload@[j]).pages
}

/// **The two plans of the states fit one another**: plan `s.0` offloads one state from a store of
/// the library's own, and `s.1` restores one into that store and into no other.
#[verifier::opaque]
pub open spec fn states_right(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    s: (usize, RestorePlan),
) -> bool {
    let (o, b) = s;
    &&& restores_one(x, p, b, None) && left_by(x, p, o as int, b.plan as int)
    &&& p[o as int]->0.numbers.caches@.len() == 0 && p[o as int]->0.numbers.pages@.len()
        == 1
    // Among the library's own stores, it states each buffer of the one from which the state was
    // offloaded, and none of another.
    &&& p[o as int]->0.store_or_table < x.state_store_count && forall|g: int, i: int|
        0 <= g < x.state_store_count && 0 <= i < (x.state_store_buffers)(g).len() ==> by_number(
            x.raw,
            b.plan as int,
            #[trigger] (x.state_store_buffers)(g)[i] as nat,
        ) == (g == p[o as int]->0.store_or_table)
}

/// **Each store of pages has its plans, and all of them fit one another.** Without a restore plan,
/// whatever was offloaded from a store would be lost, so a deployment that lacks one has no
/// `OffloadPlans`.
#[verifier::opaque]
pub open spec fn offload_plans_right(
    x: CopyPlanContext,
    p: Seq<Option<CopyOpened>>,
    t: OffloadPlans,
) -> bool {
    &&& 0 < t.pages@.len()
        == x.tables.len()
    // Each store has a block table of its own, since that table tells whose pages a plan moves.
    &&& forall|a: int, b: int|
        0 <= a < b < x.tables.len() ==> #[trigger] x.tables[a] != #[trigger] x.tables[b]
    &&& forall|k: int| 0 <= k < t.pages@.len() ==> pages_right(x, p, k, #[trigger] t.pages@[k])
    &&& t.recurrent_states matches Some(s) ==> states_right(x, p, s)
}

impl PagePlans {
    /// The plan that offloads the most pages, but at most `n`: the last such plan of the list.
    /// `None`: every plan takes more.
    pub fn largest_offload_plan(&self, n: usize) -> (o: Option<OffloadPlan>)
        ensures
            o matches Some(o) ==> o.pages <= n && exists|i: int|
                0 <= i < self.offload@.len() && #[trigger] self.offload@[i] == o,
    {
        let mut i: usize = self.offload.len();
        while i > 0
            invariant
                i <= self.offload@.len(),
            decreases i,
        {
            i -= 1;
            if self.offload[i].pages <= n {
                return Some(self.offload[i]);
            }
        }
        None
    }
}

} // verus!
