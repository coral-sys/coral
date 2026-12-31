//! **What a record of each plan that copies writes** (`CopyPlans`), read from the plans once: the
//! parameters of each page (`coral_plan_dataflow::copy_numbers`), and the one store to which all
//! its pages belong. With them a record writes two integers for each page, and the plan is not read
//! again.
//!
//! The path itself does not use them. The session takes them when it opens
//! (`super::ReadyPath::check`).
use super::refusal::{NoOffloadPlans, PathRefused};
#[cfg(verus_keep_ghost)]
use super::offload_plans::offload_plans_right;
use super::offload_layout::{all_said, find_offload_plans, HostCacheLayout, CopyPlanLookup};
use super::offload_plans::OffloadPlans;
use coral_runtime_session_tables::ids::StoreShape;
use crate::session::opened_plans::OpenedPlans;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_runtime_table_checks::{served_list::PlacedList, session_library::SessionLibrary};
#[cfg(verus_keep_ghost)]
use crate::session::homes::pools::pools_den;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_plan_units::key_forms::KeyParts;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::copy_numbers::numbers_of;
use coral_plan_dataflow::copy_numbers::{copy_numbers, DeploymentStates, NoNumbers, PlanNumbers};
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::staged_facts::record_states::CellBuffers;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::restored_unit::by_number;
use coral_plan_dataflow::restored_unit_check::device_unit_param_x;
use coral_plan_dataflow::page_copies::CopyAt;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::page_copies::position_by_param_only;
use coral_plan_dataflow::page_copies::position_by_param_only_x;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::recurrent_state_copies::state_by_params;
use coral_plan_dataflow::recurrent_state_copies::state_by_params_x;
use coral_plan_dataflow::kept_cache_writes::{PagedCacheLayout, PagedCacheLayoutData};
use vstd::prelude::*;

verus! {

/// What was read of one plan.
pub struct CopyOpened {
    /// The parameters of each page, or of each state.
    pub numbers: PlanNumbers,
    /// The one store to which they belong. For a plan that copies pages, the index of the block
    /// table of the pages' store. For a plan that copies states, the index of the library's own
    /// store.
    pub store_or_table: usize,
    /// The integers with which every record starts, one for each parameter of the plan, in its
    /// order: the parameter's least value, and 0 for a count of rows or picks (`rest_right`). A
    /// record replaces those that give a place, a position or a batched request.
    pub rest: Vec<i64>,
}

/// What the plans of a session are read against: the plans, its caches, and the block table of
/// each.
pub ghost struct CopyPlanContext {
    /// The plans.
    pub raw: DeploymentData,
    /// The caches.
    pub caches: Seq<PagedCacheLayout>,
    /// For each cache, the block table that its store names.
    pub cache_tables: Seq<int>,
    /// For each cache, the index of its store of pages. It is also the kind of that store's places
    /// in the host cache.
    pub page_stores: Seq<int>,
    /// For each store of pages, its block table, if it has one.
    pub tables: Seq<Option<int>>,
    /// The parameters that count a record's batch tokens and its picks. A copy has none of either.
    pub counts: (u64, u64),
    /// For a fact about a state, which of the library's own stores it is about.
    pub store_about: spec_fn(AssertData) -> int,
    /// How many of these stores there are.
    pub state_store_count: nat,
    /// The buffers of each of them on the GPUs.
    pub state_store_buffers: spec_fn(int) -> Seq<u64>,
}

/// `cells` are the buffers of which `x` speaks, store by store.
pub(super) open spec fn cells_are(x: CopyPlanContext, cells: CellBuffers) -> bool {
    x.state_store_count == cells@.len() && forall|g: int|
        0 <= g < x.state_store_count ==> #[trigger] (x.state_store_buffers)(g) == cells@[g]
}

/// The index of the block table that a store names.
// verus-lint: allow(no-new-open-spec): one field as a proof reads it
pub open spec fn store_table_index(s: StoreShape) -> Option<int> {
    match s.table {
        Some(t) => Some(t as int),
        None => None,
    }
}

/// `CopyPlanContext` for a session with the caches `pools` and the stores `stores`.
// verus-lint: allow(no-new-open-spec): its fields, which the session's clause reads alike
pub open spec fn copies_over<L: SessionLibrary>(
    raw: DeploymentData,
    n: KeyParts,
    pools: Seq<(PagedCacheLayout, int)>,
    stores: (Seq<StoreShape>, Seq<int>),
) -> CopyPlanContext {
    CopyPlanContext {
        raw,
        caches: pools.map_values(|c: (PagedCacheLayout, int)| c.0),
        cache_tables: Seq::new(pools.len(), |c: int| stores.0[stores.1[c]].table->0 as int),
        page_stores: Seq::new(pools.len(), |c: int| stores.1[c]),
        tables: stores.0.map_values(|s: StoreShape| store_table_index(s)),
        counts: (n.token_count_param, n.picks),
        store_about: |a: AssertData| <L::Kinds as PlacedList>::store_about(a),
        state_store_count: <L::Kinds as PlacedList>::cells(raw, n).len(),
        state_store_buffers: |g: int| <L::Kinds as PlacedList>::cells(raw, n)[g],
    }
}

/// No parameter that gives a page's place or position counts rows or picks. A copy has none of
/// these, so it writes 0 there.
// verus-lint: allow(no-new-open-spec): four comparisons, which the record's proof reads
pub open spec fn counts_apart(k: CopyAt, counts: (u64, u64)) -> bool {
    k.first != counts.0 && k.device_unit != counts.0 && k.first != counts.1 && k.device_unit
        != counts.1
}

/// `rest` has one integer for each of the `params` parameters, and 0 for the two that count a
/// record's batch tokens and its picks, since a copy has none of either. The path checks for each
/// record that the others are in their ranges.
// verus-lint: allow(no-new-open-spec): a length and two entries, which the record's proof reads
pub open spec fn rest_right(rest: Seq<i64>, params: nat, counts: (u64, u64)) -> bool {
    &&& rest.len() == params && (counts.0 < params ==> rest[counts.0 as int] == 0) && (counts.1
        < params ==> rest[counts.1 as int] == 0)
}

/// The index of the batched request is 0 for each page, whatever else a record writes.
#[verifier::opaque]
pub open spec fn request_index_zero(pages: Seq<CopyAt>, rest: Seq<i64>) -> bool {
    forall|i: int|
        0 <= i < pages.len() ==> (#[trigger] pages[i]).row < rest.len() && rest[pages[i].row as int]
            == 0
}

/// Cache `c` is one of the session's, of a store with block table `t`.
#[verifier::opaque]
pub open spec fn cache_of_store(x: CopyPlanContext, c: PagedCacheLayout, t: int) -> bool {
    exists|i: int|
        0 <= i < x.caches.len() && i < x.cache_tables.len() && #[trigger] x.caches[i] == c
            && x.cache_tables[i] == t
}

/// **`c` is what plan `q` says**: its parameters are the plan's (`numbers_of`), `rest` has one
/// integer for each parameter, no parameter that gives a page's place or position is a count, the
/// integer for the batched request is 0, and each cache whose pages it reads, or each fact about a
/// state, belongs to the one store. The plan reads nothing from the host's memory and restores
/// nothing (`leaves_no_store_by_param`).
#[verifier::opaque]
pub open spec fn copy_opened(x: CopyPlanContext, q: int, c: CopyOpened) -> bool {
    &&& numbers_of(x.raw, q, c.numbers) && rest_right(
        c.rest@,
        x.raw.plans@[q].frame.params@.len(),
        x.counts,
    )
    &&& forall|j: int|
        0 <= j < c.numbers.caches@.len() ==> cache_of_store(
            x,
            (#[trigger] c.numbers.caches@[j]).den(),
            c.store_or_table as int,
        )
    &&& forall|y: int|
        0 <= y < x.raw.plans@[q].entry@.len() ==> !position_by_param_only(
            #[trigger] x.raw.plans@[q].entry@[y],
        )
    &&& forall|i: int|
        0 <= i < c.numbers.pages@.len() ==> counts_apart(#[trigger] c.numbers.pages@[i], x.counts)
    &&& request_index_zero(c.numbers.pages@, c.rest@)
    &&& forall|y: int|
        0 <= y < x.raw.plans@[q].entry@.len() && state_by_params(
            #[trigger] x.raw.plans@[q].entry@[y],
        ) ==> c.numbers.caches@.len() == 0 && (x.store_about)(x.raw.plans@[q].entry@[y])
            == c.store_or_table
    &&& leaves_no_store_by_param(x, q)
}

/// **Plan `q` does not write a cache or a store of states at a place given by its record's
/// integers.** It does so only in the host's memory.
#[verifier::opaque]
pub open spec fn leaves_no_store_by_param(x: CopyPlanContext, q: int) -> bool {
    &&& forall|i: int|
        0 <= i < x.caches.len() ==> !by_number(x.raw, q, (#[trigger] x.caches[i]).layout.pool.0)
    &&& forall|g: int, i: int|
        0 <= g < x.state_store_count && 0 <= i < (x.state_store_buffers)(g).len() ==> !by_number(
            x.raw,
            q,
            #[trigger] (x.state_store_buffers)(g)[i] as nat,
        )
}

/// **Among the library's own stores, plan `q` writes at a place given by its record's integers in
/// each buffer of store `own`, and in no buffer of another.** `None`: in none of them, as for a
/// plan that restores a page.
#[verifier::opaque]
pub open spec fn leaves_only_state_store(x: CopyPlanContext, q: int, own: Option<int>) -> bool {
    &&& own matches Some(g) ==> 0 <= g < x.state_store_count
    &&& forall|g: int, i: int|
        0 <= g < x.state_store_count && 0 <= i < (x.state_store_buffers)(g).len() ==> by_number(
            x.raw,
            q,
            #[trigger] (x.state_store_buffers)(g)[i] as nat,
        ) == (own == Some(g))
}

/// For each plan, what was read of it. `None` for a plan that offloads nothing.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read its ghost field"))]
pub struct CopyPlans {
    by_plan: Vec<Option<CopyOpened>>,
    over: Ghost<CopyPlanContext>,
    /// The plans for offloads and restores. `None`: the startup asked for no places in the host
    /// cache.
    offload_plans: Option<OffloadPlans>,
}

impl CopyPlans {
    /// Each entry was read from its plan.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        &&& self.by_plan@.len() == self.over@.raw.plans@.len()
        &&& forall|q: int|
            0 <= q < self.by_plan@.len() ==> ((#[trigger] self.by_plan@[q]) matches Some(c)
                ==> copy_opened(self.over@, q, c))
        &&& self.offload_plans matches Some(t) ==> offload_plans_right(self.over@, self.by_plan@, t)
    }

    /// What they were read against.
    pub closed spec fn over(&self) -> CopyPlanContext {
        self.over@
    }

    /// What was read of each plan.
    pub closed spec fn plans(&self) -> Seq<Option<CopyOpened>> {
        self.by_plan@
    }

    /// The plans for offloads and restores, which fit one another. `None`: this session offloads
    /// nothing.
    pub fn offload_plans(&self) -> (t: Option<&OffloadPlans>)
        ensures
            t matches Some(t) ==> offload_plans_right(self.over(), self.plans(), *t),
    {
        proof {
            use_type_invariant(self);
        }
        self.offload_plans.as_ref()
    }

    /// What was read of plan `q`.
    pub fn of_plan(&self, q: usize) -> (r: Option<&CopyOpened>)
        ensures
            r matches Some(c) ==> q < self.plans().len() && self.plans()[q as int] == Some(*c),
            r matches Some(c) ==> q < self.over().raw.plans@.len() && copy_opened(
                self.over(),
                q as int,
                *c,
            ),
    {
        proof {
            use_type_invariant(self);
        }
        if q >= self.by_plan.len() {
            return None;
        }
        self.by_plan[q].as_ref()
    }
}

/// `over` speaks of the caches `pools` and of `stores`, with the block table of each cache's store.
spec fn context_has_caches(
    pools: Seq<(PagedCacheLayoutData, u32)>,
    stores: (Vec<StoreShape>, Vec<usize>),
    over: CopyPlanContext,
) -> bool {
    &&& stores.1@.len() == pools.len() == over.caches.len() == over.cache_tables.len()
    &&& forall|i: int| 0 <= i < pools.len() ==> #[trigger] over.caches[i] == pools[i].0.den()
    &&& forall|i: int| 0 <= i < pools.len() ==> (#[trigger] stores.1@[i]) < stores.0@.len()
    &&& forall|i: int|
        0 <= i < pools.len() ==> (stores.0@[stores.1@[i] as int].table matches Some(t)
            ==> #[trigger] over.cache_tables[i] == t)
}

/// `over` speaks of the plans `d`, of the counts that their keys name, and of the library's own
/// stores.
spec fn over_of<L: SessionLibrary>(over: CopyPlanContext, d: DeploymentData, n: KeyParts) -> bool {
    over.raw == d && over.counts == (n.token_count_param, n.picks) && over.state_store_count
        == <L::Kinds as PlacedList>::cells(d, n).len() && (forall|g: int| #[trigger]
        (over.state_store_buffers)(g) == <L::Kinds as PlacedList>::cells(d, n)[g]) && forall|
        a: AssertData,
    | #[trigger]
        (over.store_about)(a) == <L::Kinds as PlacedList>::store_about(a)
}

/// The block table of the store of cache `c`, found among `pools`.
fn table_of_cache(
    c: &PagedCacheLayoutData,
    pools: &[(PagedCacheLayoutData, u32)],
    stores: &(Vec<StoreShape>, Vec<usize>),
    over: Ghost<CopyPlanContext>,
) -> (r: Option<usize>)
    requires
        context_has_caches(pools@, *stores, over@),
    ensures
        r matches Some(t) ==> cache_of_store(over@, c.den(), t as int),
{
    let mut i: usize = 0;
    while i < pools.len()
        invariant
            i <= pools@.len() && context_has_caches(pools@, *stores, over@),
        decreases pools@.len() - i,
    {
        if pools[i].0.same(c) {
            let t = stores.0[stores.1[i]].table;
            assert(t is Some ==> cache_of_store(over@, c.den(), t->0 as int)) by {
                reveal(cache_of_store);
                assert(t is Some ==> over@.caches[i as int] == c.den()
                    && over@.cache_tables[i as int] == t->0);
            }
            return t;
        }
        i += 1;
    }
    None
}

/// Whether plan `q` reads a value from the host's memory at a place given by its record's integers.
/// Then it restores pages or a state.
fn finds_in_host_cache(d: &DeploymentData, q: usize) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        !r ==> forall|y: int|
            0 <= y < d.plans@[q as int].entry@.len() ==> !position_by_param_only(
                #[trigger] d.plans@[q as int].entry@[y],
            ),
{
    let es = &d.plans[q].entry;
    let mut y: usize = 0;
    while y < es.len()
        invariant
            y <= es@.len() && es@ == d.plans@[q as int].entry@ && forall|x: int|
                0 <= x < y ==> !position_by_param_only(#[trigger] es@[x]),
        decreases es@.len() - y,
    {
        if position_by_param_only_x(&es[y]) {
            return true;
        }
        y += 1;
    }
    false
}

/// Whether plan `q` writes a cache, or a buffer of `cells`, at a place given by its record's
/// integers. Then it restores pages or a state.
fn leaves_here(
    d: &DeploymentData,
    q: usize,
    pools: &[(PagedCacheLayoutData, u32)],
    stores: &(Vec<StoreShape>, Vec<usize>),
    cells: &CellBuffers,
    over: Ghost<CopyPlanContext>,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len() && context_has_caches(pools@, *stores, over@) && over@.raw == *d
            && cells_are(over@, *cells),
    ensures
        !r ==> leaves_no_store_by_param(over@, q as int),
{
    let mut i: usize = 0;
    while i < pools.len()
        invariant
            i <= pools@.len() && q < d.plans@.len() && context_has_caches(pools@, *stores, over@)
                && over@.raw == *d,
            forall|x: int|
                0 <= x < i ==> !by_number(*d, q as int, (#[trigger] over@.caches[x]).layout.pool.0),
        decreases pools@.len() - i,
    {
        assert(over@.caches[i as int] == pools[i as int].0.den());
        if !matches!(device_unit_param_x(d, q, pools[i].0.layout.pool.0, steps), Some(None)) {
            return true;
        }
        i += 1;
    }
    let mut g: usize = 0;
    while g < cells.rows()
        invariant
            g <= cells@.len() && q < d.plans@.len(),
            forall|x: int, y: int|
                0 <= x < g && 0 <= y < cells@[x].len() ==> !by_number(
                    *d,
                    q as int,
                    #[trigger] cells@[x][y] as nat,
                ),
        decreases cells@.len() - g,
    {
        let row = cells.row(g);
        let mut j: usize = 0;
        while j < row.len()
            invariant
                g < cells@.len() && j <= row@.len() && row@ == cells@[g as int] && q
                    < d.plans@.len(),
                forall|y: int|
                    0 <= y < j ==> !by_number(*d, q as int, #[trigger] cells@[g as int][y] as nat),
            decreases row@.len() - j,
        {
            if !matches!(device_unit_param_x(d, q, row[j], steps), Some(None)) {
                return true;
            }
            j += 1;
        }
        g += 1;
    }
    proof {
        reveal(leaves_no_store_by_param);
    }
    false
}

/// The one store that all facts of plan `q` about states are about, and whether there is such a
/// fact. `None`: they are about two stores, or about one that no kind of the library keeps. The
/// index is 0 if there is no such fact.
fn store_of_states<L: SessionLibrary>(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Option<
    (usize, bool),
>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some(g) ==> forall|y: int|
            0 <= y < d.plans@[q as int].entry@.len() && state_by_params(
                #[trigger] d.plans@[q as int].entry@[y],
            ) ==> g.1 && <L::Kinds as PlacedList>::store_about(d.plans@[q as int].entry@[y]) == g.0,
{
    let es = &d.plans[q].entry;
    let mut found: (usize, bool) = (0, false);
    let mut y: usize = 0;
    while y < es.len()
        invariant
            y <= es@.len() && es@ == d.plans@[q as int].entry@,
            forall|x: int|
                0 <= x < y && state_by_params(#[trigger] es@[x]) ==> found.1
                    && <L::Kinds as PlacedList>::store_about(es@[x]) == found.0,
        decreases es@.len() - y,
    {
        if state_by_params_x(&es[y]) {
            let g = <L::Kinds as PlacedList>::find_store_about(&es[y], steps)?;
            if found.1 && found.0 != g {
                return None;
            }
            found = (g, true);
        }
        y += 1;
    }
    Some(found)
}

/// Checks that no parameter of a page is a count. The error is the page that has one.
fn check_counts(pages: &[CopyAt], counts: (u64, u64)) -> (r: Result<(), CopyAt>)
    ensures
        r is Ok ==> forall|i: int|
            0 <= i < pages@.len() ==> counts_apart(#[trigger] pages@[i], counts),
{
    let mut i: usize = 0;
    while i < pages.len()
        invariant
            i <= pages@.len() && forall|e: int|
                0 <= e < i ==> counts_apart(#[trigger] pages@[e], counts),
        decreases pages@.len() - i,
    {
        let k = pages[i];
        if k.first == counts.0 || k.device_unit == counts.0 || k.first == counts.1 || k.device_unit
            == counts.1 {
            return Err(k);
        }
        i += 1;
    }
    Ok(())
}

/// The block table of the one store to which all of `caches` belong. 0 if there are no caches.
fn store_of_caches(
    q: usize,
    caches: &[PagedCacheLayoutData],
    pools: &[(PagedCacheLayoutData, u32)],
    stores: &(Vec<StoreShape>, Vec<usize>),
    over: Ghost<CopyPlanContext>,
) -> (r: Result<usize, PathRefused>)
    requires
        context_has_caches(pools@, *stores, over@),
    ensures
        r matches Ok(t) ==> forall|j: int|
            0 <= j < caches@.len() ==> cache_of_store(
                over@,
                (#[trigger] caches@[j]).den(),
                t as int,
            ),
{
    let mut table: usize = 0;
    let mut j: usize = 0;
    while j < caches.len()
        invariant
            j <= caches@.len() && context_has_caches(pools@, *stores, over@),
            forall|e: int|
                0 <= e < j ==> cache_of_store(over@, (#[trigger] caches@[e]).den(), table as int),
        decreases caches@.len() - j,
    {
        let t = match table_of_cache(&caches[j], pools, stores, over) {
            Some(t) => t,
            None => return Err(PathRefused::Stores),
        };
        if j > 0 && t != table {
            return Err(PathRefused::CopyOfTwoStores { plan: q });
        }
        table = t;
        j += 1;
    }
    Ok(table)
}

/// Checks that the integer for the batched request of each page is 0. The error is the page for
/// which it is not.
fn check_rows(pages: &[CopyAt], rest: &[i64]) -> (r: Result<(), CopyAt>)
    ensures
        r is Ok ==> request_index_zero(pages@, rest@),
{
    proof {
        reveal(request_index_zero);
    }
    let mut i: usize = 0;
    while i < pages.len()
        invariant
            i <= pages@.len(),
            forall|e: int|
                0 <= e < i ==> (#[trigger] pages@[e]).row < rest@.len()
                    && rest@[pages@[e].row as int] == 0,
        decreases pages@.len() - i,
    {
        let k = pages[i];
        if k.row >= rest.len() as u64 || rest[k.row as usize] != 0 {
            return Err(k);
        }
        i += 1;
    }
    Ok(())
}

/// The integers of a record of plan `q` before it writes its own: the least value of each
/// parameter, and 0 for the counts. A pool's size has only one admitted value, and a record with
/// another one would be refused.
pub(super) fn rest_of(d: &DeploymentData, q: usize, counts: (u64, u64)) -> (r: Vec<i64>)
    requires
        q < d.plans@.len(),
    ensures
        rest_right(r@, d.plans@[q as int].frame.params@.len(), counts),
{
    let ps = &d.plans[q].frame.params;
    let mut r: Vec<i64> = Vec::with_capacity(ps.len());
    while r.len() < ps.len()
        invariant
            ps@ == d.plans@[q as int].frame.params@ && r@.len() <= ps@.len(),
            forall|p: int|
                0 <= p < r@.len() && (p == counts.0 || p == counts.1) ==> #[trigger] r@[p] == 0,
        decreases ps@.len() - r@.len(),
    {
        let p = r.len();
        r.push(
            if p as u64 == counts.0 || p as u64 == counts.1 {
                0
            } else {
                ps[p].0
            },
        );
    }
    r
}

/// Reads one plan that copies. `states`: those of the deployment.
fn open_copy<L: SessionLibrary>(
    d: &DeploymentData,
    q: usize,
    states: &DeploymentStates,
    pools: &[(PagedCacheLayoutData, u32)],
    stores: &(Vec<StoreShape>, Vec<usize>),
    over: (&KeyParts, Ghost<CopyPlanContext>),
    steps: &mut u64,
) -> (r: Result<CopyOpened, PathRefused>)
    requires
        q < d.plans@.len() && states.kept_in(*d) && context_has_caches(pools@, *stores, over.1@)
            && over_of::<L>(over.1@, *d, *over.0),
        forall|y: int|
            0 <= y < d.plans@[q as int].entry@.len() ==> !position_by_param_only(
                #[trigger] d.plans@[q as int].entry@[y],
            ),
        leaves_no_store_by_param(over.1@, q as int),
    ensures
        r matches Ok(c) ==> copy_opened(over.1@, q as int, c),
{
    let numbers = match copy_numbers(d, q, states, steps) {
        Ok(n) => n,
        Err(why) => return Err(PathRefused::CopyNumbers { plan: q, why }),
    };
    if let Err(k) = check_counts(
        numbers.pages.as_slice(),
        (over.0.token_count_param, over.0.picks),
    ) {
        return Err(
            PathRefused::CopyNumbers { plan: q, why: NoNumbers::Param { param: k.device_unit } },
        );
    }
    let rest = rest_of(d, q, (over.0.token_count_param, over.0.picks));
    if let Err(k) = check_rows(numbers.pages.as_slice(), rest.as_slice()) {
        return Err(PathRefused::CopyNumbers { plan: q, why: NoNumbers::Param { param: k.row } });
    }
    let (g, recurrent_states) = match store_of_states::<L>(d, q, steps) {
        Some(x) => x,
        None => return Err(PathRefused::CopyOfTwoStores { plan: q }),
    };
    if recurrent_states && !numbers.caches.is_empty() {
        return Err(PathRefused::CopyOfTwoStores { plan: q });
    }
    let table = store_of_caches(q, numbers.caches.as_slice(), pools, stores, over.1)?;
    let c = CopyOpened {
        numbers,
        store_or_table: if recurrent_states {
            g
        } else {
            table
        },
        rest,
    };
    proof {
        reveal(copy_opened);
    }
    Ok(c)
}

/// Whether `t` is in `l`.
fn has_table(l: &[usize], t: usize) -> (b: bool)
    ensures
        b == l@.contains(t),
{
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len() && forall|j: int| 0 <= j < i ==> #[trigger] l@[j] != t,
        decreases l@.len() - i,
    {
        if l[i] == t {
            assert(l@[i as int] == t);
            return true;
        }
        i += 1;
    }
    false
}

/// **The block table of each store, a different one for each.** If two stores had one table, the
/// plans for one would be those for the other too, and nothing would say whose pages a copy moves.
///
/// # Errors
///
/// A store names no table, or the table of a store before it.
pub(super) fn tables_of(stores: &[StoreShape]) -> (r: Result<Vec<usize>, PathRefused>)
    ensures
        r matches Ok(l) ==> l@.len() == stores@.len() && forall|k: int|
            0 <= k < l@.len() ==> stores@[k].table == Some(#[trigger] l@[k]),
        r matches Ok(l) ==> forall|a: int, b: int|
            0 <= a < b < l@.len() ==> #[trigger] l@[a] != #[trigger] l@[b],
{
    let mut l: Vec<usize> = Vec::with_capacity(stores.len());
    while l.len() < stores.len()
        invariant
            l@.len() <= stores@.len() && forall|k: int|
                0 <= k < l@.len() ==> stores@[k].table == Some(#[trigger] l@[k]),
            forall|a: int, b: int| 0 <= a < b < l@.len() ==> #[trigger] l@[a] != #[trigger] l@[b],
        decreases stores@.len() - l@.len(),
    {
        let Some(t) = stores[l.len()].table else {
            return Err(PathRefused::Stores);
        };
        if has_table(l.as_slice(), t) {
            return Err(PathRefused::Offload(NoOffloadPlans::SharedTable { store: l.len() }));
        }
        assert(forall|a: int| 0 <= a < l@.len() ==> l@.contains(#[trigger] l@[a]));
        l.push(t);
    }
    Ok(l)
}

/// For each plan, whether its records are copies.
pub(super) fn plans_that_copy<U>(o: &OpenedPlans<U>, n: usize) -> (r: Vec<bool>)
    requires
        o.spec_plans().len() == n,
    ensures
        r@.len() == n && forall|q: int|
            0 <= q < n ==> #[trigger] r@[q] == (
            o.spec_plans()[q].spec_plan_invocation_kind() is Copies),
{
    let mut r: Vec<bool> = Vec::with_capacity(n);
    while r.len() < n
        invariant
            r@.len() <= n && o.spec_plans().len() == n && forall|q: int|
                0 <= q < r@.len() ==> #[trigger] r@[q] == (
                o.spec_plans()[q].spec_plan_invocation_kind() is Copies),
        decreases n - r@.len(),
    {
        r.push(matches!(o.plan(r.len()).plan_invocation_kind(), InvocationKind::Copies));
    }
    r
}

/// **Reads every plan that copies, once.** `copies`: for each plan, whether it copies. `pools`: the
/// caches. `stores`: the stores, and the store of each cache. `over`: the parts of the plans' keys,
/// and what the plans are read against. `host_cache`: the places in the host cache, and what each
/// plan's records take there.
pub fn open_copies<L: SessionLibrary>(
    d: &DeploymentData,
    copies: &[bool],
    pools: &[(PagedCacheLayoutData, u32)],
    stores: &(Vec<StoreShape>, Vec<usize>),
    over: (&KeyParts, Ghost<CopyPlanContext>),
    host_cache: HostCacheLayout,
    steps: &mut u64,
) -> (r: Result<CopyPlans, PathRefused>)
    requires
        input_bounds_ok(*d) && copies@.len() == d.plans@.len(),
        pools@.len() == stores.1@.len() && forall|i: int|
            0 <= i < pools@.len() ==> (#[trigger] stores.1@[i]) < stores.0@.len(),
        over.1@ == copies_over::<L>(
            *d,
            *over.0,
            pools_den(pools@),
            (stores.0@, stores.1@.map_values(|s: usize| s as int)),
        ),
    ensures
        r matches Ok(c) ==> c.over() == over.1@,
{
    proof {
        assert forall|i: int| 0 <= i < pools@.len() implies #[trigger] over.1@.caches[i]
            == pools@[i].0.den() by {
            assert(pools_den(pools@)[i].0 == pools@[i].0.den());
        }
        assert(over_of::<L>(over.1@, *d, *over.0));
        assert(context_has_caches(pools@, *stores, over.1@));
    }
    let mut cells: CellBuffers = Ragged::new();
    <L::Kinds as PlacedList>::append_cell_buffers(d, over.0, &mut cells);
    assert(cells_are(over.1@, cells));
    let mut by_plan: Vec<Option<CopyOpened>> = Vec::new();
    // Read for the first plan that copies, and kept for the others: the reading holds each state
    // against every plan.
    let mut states: Option<DeploymentStates> = None;
    while by_plan.len() < d.plans.len()
        invariant
            states matches Some(s) ==> s.kept_in(*d),
            by_plan@.len() <= d.plans@.len() && input_bounds_ok(*d) && copies@.len()
                == d.plans@.len(),
            context_has_caches(pools@, *stores, over.1@) && over_of::<L>(over.1@, *d, *over.0)
                && cells_are(over.1@, cells),
            forall|q: int|
                0 <= q < by_plan@.len() ==> ((#[trigger] by_plan@[q]) matches Some(c)
                    ==> copy_opened(over.1@, q, c)),
        decreases d.plans@.len() - by_plan@.len(),
    {
        let q = by_plan.len();
        let one = if copies[q] && !finds_in_host_cache(d, q) && !leaves_here(
            d,
            q,
            pools,
            stores,
            &cells,
            over.1,
            steps,
        ) {
            let read = match states {
                Some(s) => s,
                None => DeploymentStates::read(d, steps),
            };
            let c = open_copy::<L>(d, q, &read, pools, stores, over, steps)?;
            states = Some(read);
            Some(c)
        } else {
            None
        };
        by_plan.push(one);
    }
    // Without places in the host cache nothing is offloaded, and no plans for it are looked up.
    let offload_plans = if host_cache.kinds.is_empty() {
        None
    } else {
        if let Err(why) = all_said(d, copies, host_cache, steps) {
            return Err(PathRefused::Offload(why));
        }
        let tables = tables_of(stores.0.as_slice())?;
        let look = CopyPlanLookup {
            pools,
            cache_stores: stores.1.as_slice(),
            tables: tables.as_slice(),
            cells: &cells,
            counts: (over.0.token_count_param, over.0.picks),
        };
        match find_offload_plans(d, by_plan.as_slice(), look, host_cache, over.1, steps) {
            Ok(t) => Some(t),
            Err(why) => return Err(PathRefused::Offload(why)),
        }
    };
    Ok(CopyPlans { by_plan, over: over.1, offload_plans })
}

} // verus!
