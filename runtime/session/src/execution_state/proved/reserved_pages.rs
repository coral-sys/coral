//! **What a kernel loads of a page pool whatever its list says is nobody's**
//! (`lemma_reserved_pages_are_nobodys`). This is about every record up to a finished one, and every
//! load that the contract names at a plain place of a page pool. Such a load lies in the pages that
//! the store set aside when it opened. No record ever listed one of those pages for a request, and
//! no record up to the load's own stored a cached position there. Such a load of any other buffer
//! meets no cached position of a pool (`lemma_other_buffer_is_nobodys`).
//!
//! The claim holds such bytes fixed, whoever's they are, since no input of the contract names them
//! (`unnamed_reads`, `core/spec/src/execution/item_isolation.rs`). This module says that they are
//! no request's.
//!
//! **What it rests on.** That a kernel stays in the bytes of its contract is trusted (`device_ok`,
//! in `serving_at`), as for every other read here. That the contract names the load is its author's
//! word. Bytes of a page that belong to no kept value, such as the padding of a cached position,
//! are in no cached position, and nothing is said of them.
//!
//! The parts, each shown in one place: verified startup compared the loads with what each store
//! sets aside (`homes::reserved_pages`). The pool gives no such page, and stamps each page that a
//! record lists (`RequestSlotPages::lemma_reserved_pages_unlisted`). And a record stores nothing
//! into a cell that has none of its steps (`cells_left`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::lines::startup_facts;
#[cfg(verus_keep_ghost)]
use super::serving_names::{lemma_session_ground, serving_at};
#[cfg(verus_keep_ghost)]
use super::serving_paged::{
    lemma_record_leaves_cells, no_cells, of_store, paged_at, paged_run, paged_there, paging_base,
    paging_right,
};
#[cfg(verus_keep_ghost)]
use super::serving_pages::{lemma_cache_store, lemma_ground, lemma_paging, paging_of};
#[cfg(verus_keep_ghost)]
use super::copies_came::lemma_pages_came;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::paged_store::{full_cell, lemma_entry_fact};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::plans_accepted;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_served::names_no_number;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{DeploymentData, FrameData};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::lemma_plan_den;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::restored_unit::by_number;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells_kind::{facts_are, kept_cells, lemma_facts_there, page_kept};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::units_fit;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::values_in_memory::record_misses;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::reserved_pages::{
    by_plan_alone, reserved_pages_right, in_reserved_pages, named::row_named,
    plan_reserved_pages_right,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::pools::{cache_end, pool_fits, pools_fit, rows_in_page};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{lemma_pool_listed, lemma_pool_units};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_state, lemma_state_reserved_pages_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::pool_rows::{lemma_row_in_pool, pool_pages, pools_held};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::sources::cells_left;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{padded, StoreCell};
use coral_runtime_session_tables::origins::InvocationCellUse;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::place::{lemma_tiles_disjoint, tiles_apart};
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayout;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::{
    contract_check::{contract_safe, event_safe, views_safe},
    view_own::{cell_own, view_own},
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_value_layout::value_end;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::accesses_in_frame::contracts_safe;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::{
    cache_kept, stores_cached_positions, cached_position_bytes,
};
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    args_ok, buffer_bytes, buffer_span, contract_of, invocation_args_ok, invocation_shape_ok,
    Deployment,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::ints_hold;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Cell `x` of read view `v` of event `j` of unit `u` of record `n`.
pub(super) ghost struct LoadAt {
    /// The record.
    pub(super) n: int,
    /// The unit.
    pub(super) u: int,
    /// The event of the unit's contract.
    pub(super) j: int,
    /// The view among its reads.
    pub(super) v: int,
    /// The cell of the view.
    pub(super) x: int,
}

/// The view of a load.
pub(super) open spec fn view_of(w: Served, a: LoadAt) -> View {
    contract_of(w.d, w.r.invocations[a.n].plan, a.u).events[a.j].reads[a.v]
}

/// **The load is there and is placed by the plan alone**: a contract names it in what its launches
/// read, at a place that depends on no word of memory. A record that copies a page by its own
/// numbers is not meant.
pub(super) open spec fn loads_plainly<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, a: LoadAt) -> bool {
    let c = contract_of(w.d, w.r.invocations[a.n].plan, a.u);
    &&& 0 <= a.n <= k && !(
    s.path.view().opened.0.spec_plans()[w.r.invocations[a.n].plan as int].spec_plan_invocation_kind() is Copies)
    &&& 0 <= a.u < w.r.invocations[a.n].units.len() && 0 <= a.j < c.events.len() && 0 <= a.v
        < c.events[a.j].reads.len()
    &&& 0 <= a.x < view_of(w, a).cells.len() && by_plan_alone(view_of(w, a).cells[a.x])
}

/// Entry fact `of.1` of plan `of.0` reads its value from the cached positions of cache `c`, which
/// every plan keeps.
pub(super) open spec fn reads_cache(
    dx: DeploymentData,
    of: (int, int),
    c: PagedCacheLayout,
) -> bool {
    &&& paged_there(dx, of) && page_kept(dx, of.0, dx.plans@[of.0].entry@[of.1], c)
    &&& stores_cached_positions(dx.plans@[of.0].entry@[of.1].den(), c)
}

/// How many of the first pages of store `e` are reserved, as the session's own pages say.
pub(super) open spec fn reserved_pages_at<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, e: int) -> int {
    s.handle.pages().stores().store(
        s.handle.chain_stores()[e].store.0 as int,
    ).pool().reserved_pages() as int
}

/// **No record up to `k` lists a reserved page for any of its batched requests.** `taken`: what
/// each record took. `store`: the store's number.
#[verifier::opaque]
pub(super) open spec fn reserved_pages_unlisted(
    taken: Seq<InvocationCellUse>,
    store: int,
    k: int,
    reserved_pages: int,
) -> bool {
    forall|m: int, r: int, i: int|
        0 <= m <= k && m < taken.len() && 0 <= r < taken[m].requests.len() && #[trigger] (
        taken[m].unit)(store, r, i) >= 0 ==> reserved_pages <= (taken[m].unit)(store, r, i)
}

/// **No record up to `n` stored a cached position of cache `c` in a reserved page.**
#[verifier::opaque]
pub(super) open spec fn reserved_pages_unwritten(
    w: Served,
    c: PagedCacheLayout,
    n: int,
    reserved_pages: int,
) -> bool {
    forall|m: int, v: int|
        0 <= m <= n && 0 <= v < reserved_pages * c.rows_per_page ==> #[trigger] record_misses(
            w.r,
            m,
            cached_position_bytes(w.r.invocations[m].args, c, v),
        )
}

/// **THE STATEMENT: a load by the plan alone from a page pool loads no request's cached position.**
/// `i`: the cache whose buffer it is of; `b`: any cache of the session.
///
/// Not meant is a load whose page a word of memory names, in the offset (`loads_plainly`) or
/// through two guards (`row_named`): that such a page is the request's own is said by the kernels'
/// contracts.
///
/// `of`: an entry fact, of whatever plan, that reads the cache; each paged entry fact has its cache
/// so (`lemma_cache_read`). The statement says:
///
/// - its bytes meet no cached position of any cache in a page that a request can have, which is any
///   after the reserved pages of the cache's own store;
/// - no record of the session listed a reserved page of the pool's store;
/// - and no record up to the load's own stored a cached position there.
pub(super) proof fn lemma_reserved_pages_are_nobodys<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    a: LoadAt,
    i: int,
    of: (int, int),
) -> (e: int)
    requires
        serving_at(s, w, k, ck),
        loads_plainly(s, w, k, a),
        reads_cache(s.path.view().opened.1.raw, of, s.path.view().pools[i].0),
        0 <= i < s.path.view().pools.len() && view_of(w, a).cells[a.x].buffer
            == s.path.view().pools[i].0.layout.pool,
        forall|b: int|
            0 <= b < s.path.view().pools.len() && (#[trigger] s.path.view().pools[b]).0.layout.pool
                == view_of(w, a).cells[a.x].buffer ==> !row_named(
                w.d.plans[w.r.invocations[a.n].plan as int].frame,
                view_of(w, a),
                view_of(w, a).cells[a.x],
                s.path.view().pools[b].0.layout.page_bytes,
            ),
    ensures
        e == table_of(s.path.view().stores, i),
        forall|m: Mem, pt: Point, b: int, v: int|
            #![trigger point_ok(m, w.r.invocations[a.n].args, view_of(w, a), pt), cached_position_bytes(w.r.invocations[a.n].args, s.path.view().pools[b].0, v)]
            point_ok(m, w.r.invocations[a.n].args, view_of(w, a), pt) && 0 <= b
                < s.path.view().pools.len() && 0 <= v < s.path.view().pools[b].1
                * s.path.view().pools[b].0.rows_per_page && reserved_pages_at(
                s,
                table_of(s.path.view().stores, b),
            ) <= v / s.path.view().pools[b].0.rows_per_page ==> cell_bytes(
                m,
                w.r.invocations[a.n].args,
                pt,
                view_of(w, a).cells[a.x],
            ).disjoint(
                cached_position_bytes(w.r.invocations[a.n].args, s.path.view().pools[b].0, v),
            ),
        reserved_pages_unlisted(
            s.handle.taken(),
            s.handle.chain_stores()[e].store.0 as int,
            k as int,
            reserved_pages_at(s, e),
        ),
        reserved_pages_unwritten(w, s.path.view().pools[i].0, a.n, reserved_pages_at(s, e)),
{
    let (p, r, st) = (s.path.view(), w.r, w.r.invocations[a.n]);
    let (c, f) = (p.pools[i].0, p.stores.0[p.stores.1[i]].reserved_pages as int);
    // The plan's number, and its place among those opened.
    let (q, nth) = (st.plan, st.plan as int);
    lemma_session_ground(s, w, k, ck);
    let e = lemma_reserved_pages_of_store(s, w, k, ck, i);
    // Verified startup's check, at this load.
    lemma_state_reserved_pages_right(p, w.d);
    lemma_plan_there(s, w, k, ck, a.n, a.u);
    assert(0 <= q < p.opened.0.spec_plans().len() && a.u < w.d.plans[q as int].units.len()
        && args_ok(w.d, q, st.args));
    assert(plan_reserved_pages_right(w.d, nth as nat, p.pools, i, f)) by {
        reveal(reserved_pages_right);
    }
    let (view, x) = (view_of(w, a), view_of(w, a).cells[a.x]);
    assert(in_reserved_pages(w.d, q, view, x, c, f)) by {
        reveal(plan_reserved_pages_right);
        assert(contract_of(w.d, q, a.u).events[a.j].reads[a.v].cells[a.x] == x);
    }
    assert forall|m: Mem, pt: Point, b: int, v: int|
        #![trigger point_ok(m, st.args, view, pt), cached_position_bytes(st.args, p.pools[b].0, v)]
        point_ok(m, st.args, view, pt) && 0 <= b < p.pools.len() && 0 <= v < p.pools[b].1
            * p.pools[b].0.rows_per_page && reserved_pages_at(s, table_of(p.stores, b)) <= v
            / p.pools[b].0.rows_per_page implies cell_bytes(m, st.args, pt, x).disjoint(
        cached_position_bytes(st.args, p.pools[b].0, v),
    ) by {
        lemma_pool_there(s, w, k, ck, a.n, b);
        lemma_pool_there(s, w, k, ck, a.n, i);
        reveal(in_reserved_pages);
        assert(in_box(st.args, pt, view.rank, view.bounds));
        lemma_cell_plain(m, st.args, pt, x);
        // The check asks this of each cache: for one in the buffer, with what its own store sets
        // aside, and for any other, whether it has a byte of the buffer.
        assert(plan_reserved_pages_right(
            w.d,
            nth as nat,
            p.pools,
            b,
            p.stores.0[p.stores.1[b]].reserved_pages as int,
        )) by {
            reveal(reserved_pages_right);
        }
        assert(if x.buffer == p.pools[b].0.layout.pool {
            in_reserved_pages(
                w.d,
                q,
                view,
                x,
                p.pools[b].0,
                p.stores.0[p.stores.1[b]].reserved_pages as int,
            )
        } else {
            tiles_apart(w.d.plans[q as int].frame, x.buffer, p.pools[b].0.layout.pool)
        }) by {
            reveal(plan_reserved_pages_right);
            assert(contract_of(w.d, q, a.u).events[a.j].reads[a.v].cells[a.x] == x);
        }
        if p.pools[b].0.layout.pool == c.layout.pool {
            let y = lemma_reserved_pages_of_store(s, w, k, ck, b);
            lemma_behind_front(
                st.args,
                x,
                eval_linear(st.args, pt, x.offset.linear),
                p.pools[b].0,
                (reserved_pages_at(s, y), v),
            );
        } else {
            lemma_in_buffer(
                st.args,
                w.d.plans[q as int].frame,
                x,
                eval_linear(st.args, pt, x.offset.linear),
                (c, p.pools[i].1),
                f,
            );
            lemma_row_in_pool(st.args, w.d.plans[q as int].frame, p.pools[b].0, p.pools[b].1, v);
            lemma_tiles_disjoint(w.d, q, st.args, x.buffer, p.pools[b].0.layout.pool);
        }
    }
    lemma_unlisted(s, w, k, ck, e);
    lemma_pool_there(s, w, k, ck, a.n, i);
    lemma_unwritten(s, w, k, ck, (i, e, a.n), of);
    e
}

/// **The other half: a load by the plan alone of a buffer that is no page pool loads no byte of any
/// cache's pages**, the reserved ones among them, so no buffer is a pool under another name. The
/// memories meant are those at which the event's integer facts hold, as they do at each load of a
/// finished record (`invocation_physical`): there the load stays in the buffer that it names.
pub(super) proof fn lemma_other_buffer_is_nobodys<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, a: LoadAt)
    requires
        serving_at(s, w, k, ck),
        loads_plainly(s, w, k, a),
        forall|i: int|
            0 <= i < s.path.view().pools.len() ==> (#[trigger] s.path.view().pools[i]).0.layout.pool
                != view_of(w, a).cells[a.x].buffer,
    ensures
        forall|m: Mem, pt: Point, b: int, v: int|
            #![trigger point_ok(m, w.r.invocations[a.n].args, view_of(w, a), pt), cached_position_bytes(w.r.invocations[a.n].args, s.path.view().pools[b].0, v)]
            point_ok(m, w.r.invocations[a.n].args, view_of(w, a), pt) && ints_hold(
                contract_of(w.d, w.r.invocations[a.n].plan, a.u).events[a.j].int_pre,
                m,
                w.r.invocations[a.n].args,
            ) && 0 <= b < s.path.view().pools.len() && 0 <= v < s.path.view().pools[b].1
                * s.path.view().pools[b].0.rows_per_page ==> cell_bytes(
                m,
                w.r.invocations[a.n].args,
                pt,
                view_of(w, a).cells[a.x],
            ).disjoint(
                cached_position_bytes(w.r.invocations[a.n].args, s.path.view().pools[b].0, v),
            ),
{
    let (p, st) = (s.path.view(), w.r.invocations[a.n]);
    let (q, view, x) = (st.plan, view_of(w, a), view_of(w, a).cells[a.x]);
    let (nth, e, g) = (q as int, contract_of(w.d, q, a.u).events[a.j], w.d.plans[q as int].frame);
    lemma_session_ground(s, w, k, ck);
    lemma_state_reserved_pages_right(p, w.d);
    lemma_plan_there(s, w, k, ck, a.n, a.u);
    assert(contracts_safe(w.d));
    assert forall|m: Mem, pt: Point, b: int, v: int|
        #![trigger point_ok(m, st.args, view, pt), cached_position_bytes(st.args, p.pools[b].0, v)]
        point_ok(m, st.args, view, pt) && ints_hold(e.int_pre, m, st.args) && 0 <= b < p.pools.len()
            && 0 <= v < p.pools[b].1 * p.pools[b].0.rows_per_page implies cell_bytes(
        m,
        st.args,
        pt,
        x,
    ).disjoint(cached_position_bytes(st.args, p.pools[b].0, v)) by {
        lemma_pool_there(s, w, k, ck, a.n, b);
        assert(plan_reserved_pages_right(
            w.d,
            nth as nat,
            p.pools,
            b,
            p.stores.0[p.stores.1[b]].reserved_pages as int,
        )) by {
            reveal(reserved_pages_right);
        }
        assert(tiles_apart(g, x.buffer, p.pools[b].0.layout.pool)) by {
            reveal(plan_reserved_pages_right);
            assert(e.reads[a.v].cells[a.x] == x);
        }
        lemma_load_own(w.d, (q, a.u, a.j), (m, st.args, pt), (a.v, a.x));
        lemma_row_in_pool(st.args, g, p.pools[b].0, p.pools[b].1, v);
        lemma_tiles_disjoint(w.d, q, st.args, x.buffer, p.pools[b].0.layout.pool);
    }
}

// ---------------------------------------------------------------- The numbers
/// Words with factor 0 add nothing.
proof fn lemma_no_words(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat)
    requires
        n <= ws.len() && forall|i: int| 0 <= i < ws.len() ==> (#[trigger] ws[i]).0 == 0,
    ensures
        sum_words(m, args, pt, ws, n) matches Some(t) ==> t == 0,
    decreases n,
{
    if n > 0 {
        lemma_no_words(m, args, pt, ws, (n - 1) as nat);
        assert(ws[n - 1].0 == 0);
    }
}

/// A cell whose place no word of memory names has bytes only where its linear term says, whatever
/// memory holds.
proof fn lemma_cell_plain(m: Mem, args: Args, pt: Point, x: Cell)
    requires
        by_plan_alone(x),
    ensures
        cell_bytes(m, args, pt, x).subset_of(
            match eval_linear(args, pt, x.offset.linear) {
                Some(o) => if args.base.contains_key(x.buffer) {
                    byte_range(addr_plus(args.base[x.buffer], o), x.dtype.width)
                } else {
                    ISet::empty()
                },
                None => ISet::empty(),
            },
        ),
{
    reveal(by_plan_alone);
    lemma_no_words(m, args, pt, x.offset.words, x.offset.words.len());
}

/// Cell `of.1` of read view `of.0` of an event whose integer facts hold stays in the buffer that it
/// names (`contracts_safe`). `at`: the plan, the unit and the event.
proof fn lemma_load_own(d: Deployment, at: (nat, int, int), of: (Mem, Args, Point), c: (int, int))
    requires
        ({
            let e = contract_of(d, at.0, at.1).events[at.2];
            &&& contracts_safe(d) && at.0 < d.plans.len() && 0 <= at.1
                < d.plans[at.0 as int].units.len() && 0 <= at.2 < contract_of(
                d,
                at.0,
                at.1,
            ).events.len()
            &&& 0 <= c.0 < e.reads.len() && 0 <= c.1 < e.reads[c.0].cells.len()
            &&& args_ok(d, at.0, of.1) && ints_hold(e.int_pre, of.0, of.1) && point_ok(
                of.0,
                of.1,
                e.reads[c.0],
                of.2,
            )
        }),
    ensures
        ({
            let x = contract_of(d, at.0, at.1).events[at.2].reads[c.0].cells[c.1];
            let g = d.plans[at.0 as int].frame;
            g.buffers.contains_key(x.buffer) && cell_bytes(of.0, of.1, of.2, x).subset_of(
                buffer_bytes(of.1, g, x.buffer),
            )
        }),
{
    let (g, e) = (d.plans[at.0 as int].frame, contract_of(d, at.0, at.1).events[at.2]);
    reveal(contracts_safe);
    assert(contract_safe(d, at.0, at.1 as nat));
    reveal(contract_safe);
    assert(event_safe(of.0, of.1, g, e));
    assert(view_own(of.0, of.1, g, e.reads[c.0])) by {
        reveal(views_safe);
    }
    assert(cell_own(of.0, of.1, g, of.2, e.reads[c.0].cells[c.1])) by {
        reveal(view_own);
        assert(in_box(of.1, of.2, e.reads[c.0].rank, e.reads[c.0].bounds));
    }
}

/// Bytes in the first `at.0` pages meet no cached position of a later page of the same buffer.
proof fn lemma_behind_front(
    args: Args,
    x: Cell,
    o: Option<int>,
    c: PagedCacheLayout,
    at: (int, int),
)
    requires
        o matches Some(o) ==> 0 <= o && o + x.dtype.width <= at.0 * c.layout.page_bytes,
        x.buffer == c.layout.pool && rows_in_page(c),
        0 <= at.1 && at.0 <= at.1 / c.rows_per_page,
    ensures
        o matches Some(o) ==> byte_range(addr_plus(args.base[x.buffer], o), x.dtype.width).disjoint(
            cached_position_bytes(args, c, at.1),
        ),
{
    let (f, v) = at;
    if o is Some {
        vstd::arithmetic::div_mod::lemma_mod_bound(v, c.rows_per_page);
        vstd::arithmetic::mul::lemma_mul_inequality(f, v / c.rows_per_page, c.layout.page_bytes);
        vstd::arithmetic::mul::lemma_mul_is_commutative(v / c.rows_per_page, c.layout.page_bytes);
        vstd::arithmetic::mul::lemma_mul_nonnegative(c.layout.row_bytes, v % c.rows_per_page);
    }
}

/// Bytes in the first `f` pages lie in the pool's buffer, which has more pages.
proof fn lemma_in_buffer(
    args: Args,
    g: coral_spec::execution::plan_verifier::ArgFrame,
    x: Cell,
    o: Option<int>,
    c: (PagedCacheLayout, int),
    f: int,
)
    requires
        o matches Some(o) ==> 0 <= o && o + x.dtype.width <= f * c.0.layout.page_bytes,
        x.buffer == c.0.layout.pool && pool_pages(args, g, c.0, c.1) && 0 <= f < c.1,
    ensures
        o matches Some(o) ==> byte_range(
            addr_plus(args.base[x.buffer], o),
            x.dtype.width,
        ).subset_of(buffer_bytes(args, g, x.buffer)),
{
    reveal(pool_pages);
    let k = c.0;
    // The last page's cached positions end after its start, and a page has bytes.
    vstd::arithmetic::mul::lemma_mul_nonnegative(
        k.layout.elements_per_row,
        k.layout.cell_type.width as int,
    );
    vstd::arithmetic::mul::lemma_mul_nonnegative(k.layout.row_bytes, k.rows_per_page - 1);
    assert(0 <= value_end(cache_kept(k)) <= k.layout.page_bytes);
    vstd::arithmetic::mul::lemma_mul_inequality(f, c.1 - 1, k.layout.page_bytes);
    vstd::arithmetic::mul::lemma_mul_is_commutative(c.1 - 1, k.layout.page_bytes);
    assert(f * k.layout.page_bytes <= cache_end(k, c.1));
}

// ---------------------------------------------------------------- The session
/// Record `n`'s plan is one of those opened, its unit one of the plan's, and its arguments are ones
/// that the plan admits.
proof fn lemma_plan_there<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, n: int, u: int)
    requires
        serving_at(s, w, k, ck),
        0 <= n <= k && 0 <= u < w.r.invocations[n].units.len(),
    ensures
        w.r.invocations[n].plan < s.path.view().opened.0.spec_plans().len() && u
            < w.d.plans[w.r.invocations[n].plan as int].units.len(),
        args_ok(w.d, w.r.invocations[n].plan, w.r.invocations[n].args),
{
    let (p, r) = (s.path.view(), w.r);
    lemma_session_ground(s, w, k, ck);
    lemma_ground(s, w, k, ck);
    lemma_finished_invocations(w.d, r, k);
    assert(invocation_physical(w.d, r.invocations[n]));
    assert(invocation_shape_ok(w.d, r.invocations[n]) && invocation_args_ok(w.d, r.invocations[n]))
        by {
        reveal(invocation_physical);
    }
    assert(p.opened.0.spec_plans().len() == p.opened.1.raw.plans@.len()) by {
        reveal(plans_right);
    }
    reveal(DeploymentData::den);
}

/// Cache `b` has its pages in its buffer under the arguments of record `n`, and a page holds its
/// cached positions. And its store has more pages than it sets aside.
proof fn lemma_pool_there<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, n: int, b: int)
    requires
        serving_at(s, w, k, ck),
        0 <= n <= k && 0 <= b < s.path.view().pools.len(),
    ensures
        ({
            let (p, g) = (s.path.view(), w.d.plans[w.r.invocations[n].plan as int].frame);
            &&& pool_pages(w.r.invocations[n].args, g, p.pools[b].0, p.pools[b].1) && rows_in_page(
                p.pools[b].0,
            ) && g.buffers.contains_key(p.pools[b].0.layout.pool)
            &&& p.stores.0[p.stores.1[b]].reserved_pages < p.pools[b].1
        }),
{
    let (p, st) = (s.path.view(), w.r.invocations[n]);
    lemma_session_ground(s, w, k, ck);
    lemma_state(p, w.d);
    lemma_pool_units(p, w.d);
    let e = lemma_cache_store(s, w, k, ck, b);
    lemma_paging(s, w, k, ck, e);
    let g = paging_of(s, w, k, e);
    assert(pools_held(g.x.raw.den(), g.lw.r, g.pools) && st.plan < p.opened.1.raw.plans@.len()) by {
        reveal(paging_base);
    }
    let q = st.plan as int;
    assert(pool_pages(st.args, w.d.plans[q].frame, p.pools[b].0, p.pools[b].1)) by {
        reveal(pools_held);
        assert(g.pools[b] == p.pools[b] && g.lw.r.invocations[n] == st);
    }
    assert(rows_in_page(p.pools[b].0)) by {
        reveal(pool_pages);
    }
    assert(w.d.plans[q].frame.buffers.contains_key(p.pools[b].0.layout.pool)) by {
        reveal(pools_fit);
        reveal(pool_fits);
        assert(pool_fits(p.opened.1.raw.plans@[q].frame, p.pools[b].0, p.pools[b].1));
        lemma_plan_den(p.opened.1.raw.plans@[q]);
        reveal(DeploymentData::den);
        reveal(FrameData::den);
    }
    lemma_state_reserved_pages_right(p, w.d);
    reveal(reserved_pages_right);
}

/// The store of cache `i` sets aside what verified startup was told: the engine's own pages and the
/// path's list have the same number.
proof fn lemma_reserved_pages_of_store<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, i: int) -> (e:
    int)
    requires
        serving_at(s, w, k, ck),
        0 <= i < s.path.view().pools.len(),
    ensures
        e == table_of(s.path.view().stores, i) && 0 <= e < s.path.view().tables.len() && 0 <= e
            < s.handle.chain_stores().len(),
        of_store(paging_of(s, w, k, e), i),
        reserved_pages_at(s, e) == s.path.view().stores.0[s.path.view().stores.1[i]].reserved_pages,
{
    let (p, h) = (s.path.view(), s.handle);
    lemma_session_ground(s, w, k, ck);
    let e = lemma_cache_store(s, w, k, ck, i);
    lemma_pool_units(p, w.d);
    assert(stores_right(h, p.stores, p.opened.0.spec_plans()) && h.inv()) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    reveal(stores_right);
    reveal(units_fit);
    assert(chain_at(h.chain_stores(), table_of(p.stores, i), p.stores.1[i]));
    h.lemma_pages();
    e
}

/// No record listed a reserved page: the request slots' pages say so of all records that were
/// submitted.
proof fn lemma_unlisted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, e: int)
    requires
        serving_at(s, w, k, ck),
        0 <= e < s.handle.chain_stores().len(),
    ensures
        reserved_pages_unlisted(
            s.handle.taken(),
            s.handle.chain_stores()[e].store.0 as int,
            k as int,
            reserved_pages_at(s, e),
        ),
{
    let h = s.handle;
    assert(h.inv()) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    h.lemma_pages();
    let (x, g, taken) = (h.pages(), h.chain_stores()[e].store.0 as int, h.taken());
    assert forall|m: int, r: int, i: int|
        0 <= m <= k && m < taken.len() && 0 <= r < taken[m].requests.len() && #[trigger] (
        taken[m].unit)(g, r, i) >= 0 implies reserved_pages_at(s, e) <= (taken[m].unit)(
        g,
        r,
        i,
    ) by {
        x.lemma_reserved_pages_unlisted(m, g, r, i);
    }
    reveal(reserved_pages_unlisted);
}

/// No record up to `at.2` stored a cached position of cache `at.0`, of store `at.1`, in a
/// reserved page: a record stores nothing into a cell that has none of its new steps.
proof fn lemma_unwritten<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    at: (int, int, int),
    of: (int, int),
)
    requires
        serving_at(s, w, k, ck),
        0 <= at.2 <= k && 0 <= at.0 < s.path.view().pools.len() && at.1 == table_of(
            s.path.view().stores,
            at.0,
        ) && 0 <= at.1 < s.path.view().tables.len() && 0 <= at.1 < s.handle.chain_stores().len(),
        of_store(paging_of(s, w, k, at.1), at.0) && reads_cache(
            s.path.view().opened.1.raw,
            of,
            s.path.view().pools[at.0].0,
        ),
        reserved_pages_at(s, at.1) <= s.path.view().pools[at.0].1,
        !(
        s.path.view().opened.0.spec_plans()[w.r.invocations[at.2].plan as int].spec_plan_invocation_kind() is Copies),
        reserved_pages_unlisted(
            s.handle.taken(),
            s.handle.chain_stores()[at.1].store.0 as int,
            k as int,
            reserved_pages_at(s, at.1),
        ),
    ensures
        reserved_pages_unwritten(w, s.path.view().pools[at.0].0, at.2, reserved_pages_at(s, at.1)),
{
    let (i, e, n) = at;
    let (p, r, g, f) = (s.path.view(), w.r, paging_of(s, w, k, e), reserved_pages_at(s, e));
    let (c, run, dx) = (p.pools[i].0, paged_run(g), p.opened.1.raw);
    lemma_session_ground(s, w, k, ck);
    lemma_ground(s, w, k, ck);
    lemma_paging(s, w, k, ck, e);
    lemma_pages_came(s, w, k, ck, (e, i), n, of);
    lemma_pool_there(s, w, k, ck, n, i);
    assert(run.units == p.pools[i].1 && run.store == s.handle.chain_stores()[e].store.0) by {
        reveal(of_store);
    }
    let q = r.invocations[n].plan as int;
    assert(!by_number(dx, q, c.layout.pool.0)) by {
        assert(0 <= q < p.opened.0.spec_plans().len()) by {
            reveal(paging_base);
            reveal(plans_right);
        }
        reveal(plans_right);
        assert(names_no_number(dx, q));
        reveal(names_no_number);
    }
    assert forall|m: int, v: int|
        0 <= m <= n && 0 <= v < f * c.rows_per_page implies #[trigger] record_misses(
        r,
        m,
        cached_position_bytes(r.invocations[m].args, c, v),
    ) by {
        lemma_record_leaves_cells(g, m, n, of, i);
        let at = StoreCell {
            store: run.store,
            unit: v / c.rows_per_page,
            cell: v % c.rows_per_page,
        };
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(v, c.rows_per_page);
        vstd::arithmetic::div_mod::lemma_mod_bound(v, c.rows_per_page);
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(v, c.rows_per_page);
        vstd::arithmetic::mul::lemma_mul_is_commutative(f, c.rows_per_page);
        vstd::arithmetic::div_mod::lemma_multiply_divide_lt(v, c.rows_per_page, f);
        let t = run.records[m].taken;
        assert(!t.writes(full_cell(c.places, at))) by {
            reveal(coral_runtime_session_tables::origins::InvocationCellUse::writes);
            if t.writes(full_cell(c.places, at)) {
                let (b, x) = choose|b: int, x: int|
                    t.is_new_step(b, x) && #[trigger] t.lies(b, x, full_cell(c.places, at));
                let taken = s.handle.taken();
                let whole = padded(taken, k + 1 as int, no_cells())[m];
                assert(run.records[m] == paged_at(g, m) && (t == whole || t == whole.reading()));
                if m < taken.len() {
                    assert(taken[m] == whole);
                    assert((taken[m].unit)(run.store, b, x / (t.cells)(run.store)) == at.unit);
                    reveal(reserved_pages_unlisted);
                } else {
                    assert(t.requests.len() == 0);
                }
                assert(false);
            }
        }
        reveal(cells_left);
        assert(record_misses(
            r,
            m,
            cached_position_bytes(r.invocations[m].args, c, c.rows_per_page * at.unit + at.cell),
        ));
    }
    reveal(reserved_pages_unwritten);
}

/// **Each value in a page that some plan reads has its cache among the session's**, so the
/// statement speaks of every store of pages that is read.
pub(super) proof fn lemma_cache_read<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    of: (int, int),
) -> (i: int)
    requires
        serving_at(s, w, k, ck),
        paged_there(s.path.view().opened.1.raw, of),
    ensures
        0 <= i < s.path.view().pools.len() && reads_cache(
            s.path.view().opened.1.raw,
            of,
            s.path.view().pools[i].0,
        ),
{
    let p = s.path.view();
    let (dx, a) = (p.opened.1.raw, p.opened.1.raw.plans@[of.0].entry@[of.1]);
    lemma_session_ground(s, w, k, ck);
    lemma_ground(s, w, k, ck);
    lemma_state(p, w.d);
    assert(kept_cells(dx)) by {
        reveal(startup_facts);
        reveal(plans_accepted);
    }
    reveal(kept_cells);
    let c = choose|c: PagedCacheLayout| #[trigger] page_kept(dx, of.0, a, c);
    let f = lemma_facts_there(dx, of.0, a, c);
    assert(f.entry.c == c) by {
        reveal(facts_are);
    }
    lemma_entry_fact(dx, a, f);
    lemma_pool_listed(dx, p.pools, of.0, of.1, c)
}

} // verus!
