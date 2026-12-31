//! **A record leaves the other rows of a page pool unchanged** (`rows_left`, a clause of
//! `sources::paged_ready`): `cache_kept::lemma_row_kept` for every row below the pool's number of
//! pages. That lemma is about a row inside the pool's buffer, so the buffer must hold the rows of
//! all the pages that are counted (`pool_pages`).
#[cfg(verus_keep_ghost)]
use {
    super::cache_kept::{lemma_no_slot_kept, lemma_row_kept, slots_checked},
    coral_runtime_table_checks::staged_facts::{table_of::writers_on, table_words::SpecTableShape},
    coral_math::blocks::closing_place,
    coral_plan_ir::bounds::input_bounds_ok,
    super::sources::{no_row_stored, rows_left, PagedInvocation},
    coral_runtime_table_checks::staged_facts::cell_facts::no_new_step,
    super::values_in_memory::record_misses,
    super::homes::{buffer_placed, placed},
    super::homes::pools::{cache_end, pool_fits, pools_fit, rows_in_page},
    super::host_writes::{records_placed, SessionPlaces},
    super::kept_args::memory_of,
    super::weights_sourced::{
        record_ranges_from_open, lemma_event_leaves, lemma_fact_stays, lemma_off_host_kept,
        lemma_record_leaves, weights_ready, FactCell, RunAllocationRanges, RunUpToInvocation,
    },
    coral_collections::ragged::Ragged,
    coral_plan_ir::data::{AssertData, DeploymentData, FrameData, ViewData},
    coral_plan_devices::devices::lemma_plan_den,
    coral_plan_dataflow::restored_unit::by_number,
    coral_plan_dataflow::kept_stated::{
        cells_on_host, kept_stated, leaves, on_host, same_buffer, same_buffers,
    },
    coral_plan_dataflow::kept_whole::off_host,
    coral_plan_dataflow::proposals::{fact_left, keeps_apart},
    coral_plan_dataflow::kept_cache_writes::{
        all_plans_write_at_slots, lemma_paged_cell, names_slots, stores_cached_positions,
        cached_position_bytes, PagedCacheLayout,
    },
    coral_theorems::execution::run::unfinished_run::lemma_finished_invocations,
    coral_theorems::execution::run::invocation_physical,
    coral_plan_verifier::accesses_in_frame::contracts_safe,
    coral_spec::execution::plan_verifier::{
        args_ok, buffer_bytes, buffer_span, contract_of, plan_event, ArgFrame, Deployment,
    },
    coral_spec::execution::kernel_contract::{ints_hold, views_write_bytes},
    coral_spec::execution::memory::{Addr, Args, BufferId, Mem},
    coral_spec::execution::run::unfinished_run::unfinished_physical,
    coral_spec::execution::run::Run,
    vstd::arithmetic::mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

/// **The cache's buffer holds the cache's rows of `units` pages**, under a record's arguments, and
/// a page holds its rows (`lemma_pools_held`). It need not hold `units` whole pages: the buffer of
/// a later layer starts inside the first page (`homes/pools.rs`).
#[verifier::opaque]
pub open spec fn pool_pages(args: Args, f: ArgFrame, c: PagedCacheLayout, units: int) -> bool {
    &&& args.base.contains_key(c.layout.pool)
    &&& buffer_span(args, f, f.buffers[c.layout.pool]) matches Some((a, e)) && a + cache_end(
        c,
        units,
    ) <= e
    &&& rows_in_page(c)
}

/// **In every record of the run, every cache's buffer holds the cache's rows in every page of its
/// store.**
#[verifier::opaque]
pub open spec fn pools_held(d: Deployment, r: Run, ps: Seq<(PagedCacheLayout, int)>) -> bool {
    forall|k: int, c: int|
        #![trigger r.invocations[k], ps[c]]
        0 <= k < r.invocations.len() && 0 <= c < ps.len() ==> pool_pages(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            ps[c].0,
            ps[c].1,
        )
}

/// **What the check at startup found about the plans (`check_pools`) holds in every record whose
/// arguments the session placed.** The buffer has the plan's size at any arguments that the plan
/// admits, so neither the record's homes nor a fixed place of the pool matter.
pub proof fn lemma_pools_held(
    dx: DeploymentData,
    r: Run,
    p: SessionPlaces,
    ats: Ragged<usize>,
    ps: Seq<(PagedCacheLayout, int)>,
)
    requires
        pools_fit(dx, ps),
        memory_of(dx, p, ats),
        records_placed(dx.den(), r, p),
    ensures
        pools_held(dx.den(), r, ps),
{
    assert forall|k: int, c: int|
        #![trigger r.invocations[k], ps[c]]
        0 <= k < r.invocations.len() && 0 <= c < ps.len() implies pool_pages(
        r.invocations[k].args,
        dx.den().plans[r.invocations[k].plan as int].frame,
        ps[c].0,
        ps[c].1,
    ) by {
        let (q, args) = (r.invocations[k].plan as int, r.invocations[k].args);
        let b = ps[c].0.layout.pool;
        reveal(records_placed);
        reveal(memory_of);
        let f = p.frames[q];
        assert(f == dx.plans@[q].frame);
        reveal(pools_fit);
        assert(pool_fits(f, ps[c].0, ps[c].1));
        reveal(pool_fits);
        reveal(placed);
        assert(buffer_placed(
            f,
            (p.invocation_homes)(k),
            (p.allocation_homes)(q),
            args,
            b.0 as int,
        ));
        reveal(buffer_placed);
        reveal(FrameData::den);
        assert(b == BufferId(b.0 as int as nat));
        assert(f.den().buffers[b] == f.buffers@[b.0 as int].den());
        reveal(pool_pages);
    }
    reveal(pools_held);
}

/// A row of one of the pages lies in the buffer.
pub proof fn lemma_row_in_pool(args: Args, f: ArgFrame, c: PagedCacheLayout, units: int, v: int)
    requires
        pool_pages(args, f, c, units),
        0 <= v < units * c.rows_per_page,
    ensures
        cached_position_bytes(args, c, v).subset_of(buffer_bytes(args, f, c.layout.pool)),
{
    reveal(pool_pages);
    let (q, i) = (v / c.rows_per_page, v % c.rows_per_page);
    let w = c.layout.elements_per_row * c.layout.cell_type.width;
    let at = c.base + c.layout.page_bytes * q + c.layout.row_bytes * i;
    // A row of zero bytes lies anywhere. Any other row has a width, and so does its page.
    if w > 0 {
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(v, c.rows_per_page);
        vstd::arithmetic::div_mod::lemma_mod_bound(v, c.rows_per_page);
        lemma_mul_is_commutative(units, c.rows_per_page);
        vstd::arithmetic::div_mod::lemma_multiply_divide_lt(v, c.rows_per_page, units);
        // Row `i` lies among the page's rows.
        lemma_mul_nonnegative(c.layout.row_bytes, i);
        lemma_mul_inequality(i, c.rows_per_page - 1, c.layout.row_bytes);
        lemma_mul_is_commutative(c.layout.row_bytes, i);
        lemma_mul_is_commutative(c.layout.row_bytes, c.rows_per_page - 1);
        // Page `q` is the last page or one before it.
        lemma_mul_nonnegative(c.layout.page_bytes, q);
        lemma_mul_inequality(q, units - 1, c.layout.page_bytes);
        lemma_mul_is_commutative(c.layout.page_bytes, q);
        lemma_mul_is_commutative(units - 1, c.layout.page_bytes);
        assert(0 <= at && at + w <= cache_end(c, units));
    }
}

/// **Record `n` stores nothing into a row of the pool that holds the cell of none of its new
/// steps**. `kn.1` is the record, and `t` the block table of the cache's store.
pub proof fn lemma_rows_left(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    c: PagedCacheLayout,
    t: SpecTableShape,
    p: PagedInvocation,
    units: int,
)
    requires
        input_bounds_ok(dx),
        writers_on(dx, c, t),
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        all_plans_write_at_slots(dx, c) && !by_number(
            dx,
            r.invocations[kn.1].plan as int,
            c.layout.pool.0,
        ),
        1 <= c.places && slots_checked(
            dx.den(),
            r,
            kn.1,
            (c.places * c.rows_per_page, t),
            (p.tables.pages, p.tables.batch),
        ),
        pool_pages(
            r.invocations[kn.1].args,
            dx.den().plans[r.invocations[kn.1].plan as int].frame,
            c,
            units,
        ),
    ensures
        rows_left(r, kn.1, c, p, units),
{
    let st = r.invocations[kn.1];
    reveal(rows_left);
    assert forall|v: int|
        0 <= v < units * c.rows_per_page && #[trigger] no_new_step(
            p.tables.pages,
            p.tables.batch,
            c.places * c.rows_per_page,
            closing_place(c.places, v),
        ) implies record_misses(r, kn.1, cached_position_bytes(st.args, c, v)) by {
        lemma_mul_nonnegative(c.places, v);
        lemma_row_in_pool(st.args, dx.den().plans[st.plan as int].frame, c, units, v);
        lemma_row_kept(dx, r, kn, (c, v), t, (p.tables.pages, p.tables.batch));
    }
}

/// **A record stores nothing into any row of the pool if its plan states no fact that names the
/// rows of a write.**
pub proof fn lemma_no_row_stored(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    c: PagedCacheLayout,
    units: int,
)
    requires
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        all_plans_write_at_slots(dx, c) && !by_number(
            dx,
            r.invocations[kn.1].plan as int,
            c.layout.pool.0,
        ),
        forall|u: int, j: int, i: int|
            0 <= u < r.invocations[kn.1].units.len() && 0 <= j < contract_of(
                dx.den(),
                r.invocations[kn.1].plan,
                u,
            ).events.len() && 0 <= i < contract_of(
                dx.den(),
                r.invocations[kn.1].plan,
                u,
            ).events[j].int_pre.len() ==> !names_slots(
                #[trigger] contract_of(dx.den(), r.invocations[kn.1].plan, u).events[j].int_pre[i],
            ),
        pool_pages(
            r.invocations[kn.1].args,
            dx.den().plans[r.invocations[kn.1].plan as int].frame,
            c,
            units,
        ),
    ensures
        no_row_stored(r, kn.1, c, units),
{
    let st = r.invocations[kn.1];
    reveal(no_row_stored);
    assert forall|v: int| 0 <= v < units * c.rows_per_page implies #[trigger] record_misses(
        r,
        kn.1,
        cached_position_bytes(st.args, c, v),
    ) by {
        lemma_row_in_pool(st.args, dx.den().plans[st.plan as int].frame, c, units, v);
        lemma_no_slot_kept(dx, r, kn, (c, v));
    }
}

/// **If a plan leaves unchanged what any plan finds at its start, it leaves the pool's allocation
/// unchanged** (`proposals::keeps_apart`), since the facts that `keeps_apart` leaves out are not
/// about a page on a GPU. So does one that writes into no allocation of the fact `at` itself
/// (`leaves`). `at`: a plan and an entry fact of it that finds rows of cache `c`.
/// Returns the fact's cell, which lies in the pool.
proof fn lemma_pool_left(dx: DeploymentData, p: int, at: (int, int), c: PagedCacheLayout) -> (x:
    FactCell)
    requires
        kept_stated(dx) && 0 <= p < dx.plans@.len() && (keeps_apart(dx, p) || leaves(
            dx,
            p,
            dx.plans@[at.0].entry@[at.1],
        )),
        0 <= at.0 < dx.plans@.len() && 0 <= at.1 < dx.plans@[at.0].entry@.len(),
        off_host(dx, at.0, dx.plans@[at.0].entry@[at.1]),
        stores_cached_positions(dx.plans@[at.0].entry@[at.1].den(), c),
    ensures
        x == (FactCell { plan: at.0, fact: at.1, cell: 0 }) && x.wf(dx),
        c.layout.pool == BufferId(x.buffer(dx) as nat) && same_buffer(dx, at.0, p, x.buffer(dx))
            && leaves(dx, p, dx.plans@[at.0].entry@[at.1]),
{
    let a = dx.plans@[at.0].entry@[at.1];
    lemma_off_host_kept(dx, at, p);
    lemma_paged_cell(a.den(), c);
    let x = FactCell { plan: at.0, fact: at.1, cell: 0 };
    let b = x.buffer(dx);
    assert(a is Stores && a->Stores_view.cells@.len() > 0 && !cells_on_host(dx, at.0, a)) by {
        reveal(off_host);
        reveal(cells_on_host);
        assert(!on_host(dx, at.0, a->Stores_view.cells@[0].buffer.0));
    }
    assert(a->Stores_view.cells@[0].buffer.0 == b && c.layout.pool == BufferId(b as nat)) by {
        reveal(AssertData::den);
        reveal(ViewData::den);
        assert(a.den()->Stores_view.cells[0] == a->Stores_view.cells@[0].den());
    }
    assert(same_buffer(dx, at.0, p, b)) by {
        reveal(same_buffers);
    }
    if !leaves(dx, p, a) {
        reveal(keeps_apart);
        assert(fact_left(dx, p, at.0, at.1));
    }
    x
}

/// **An event of such a plan stores no byte of a row of the pool**, by its write views, from any
/// memory in which its integer facts hold. `at`: as above; `h`: the homes of the run `r`; `from`:
/// the unit and the event of record `m`'s plan, and that memory.
pub proof fn lemma_apart_none_written(
    dx: DeploymentData,
    r: Run,
    h: RunAllocationRanges,
    m: int,
    at: (int, int),
    on: (PagedCacheLayout, int),
    from: ((int, int), Mem),
)
    requires
        contracts_safe(dx.den()) && records_placed(dx.den(), r, h.session_places)
            && record_ranges_from_open(dx, r, h) && kept_stated(dx),
        0 <= m < r.invocations.len() && r.invocations[m].plan < dx.plans@.len() && keeps_apart(
            dx,
            r.invocations[m].plan as int,
        ),
        0 <= at.0 < dx.plans@.len() && 0 <= at.1 < dx.plans@[at.0].entry@.len(),
        off_host(dx, at.0, dx.plans@[at.0].entry@[at.1]),
        stores_cached_positions(dx.plans@[at.0].entry@[at.1].den(), on.0),
        pool_pages(
            r.invocations[m].args,
            dx.den().plans[r.invocations[m].plan as int].frame,
            on.0,
            on.1,
        ),
        plan_event(dx.den(), r.invocations[m].plan, from.0.0, from.0.1) && args_ok(
            dx.den(),
            r.invocations[m].plan,
            r.invocations[m].args,
        ),
        ints_hold(
            contract_of(dx.den(), r.invocations[m].plan, from.0.0).events[from.0.1].int_pre,
            from.1,
            r.invocations[m].args,
        ),
    ensures
        forall|v: int, y: Addr|
            0 <= v < on.1 * on.0.rows_per_page && #[trigger] cached_position_bytes(
                r.invocations[m].args,
                on.0,
                v,
            ).contains(y) ==> !views_write_bytes(
                from.1,
                r.invocations[m].args,
                contract_of(dx.den(), r.invocations[m].plan, from.0.0).events[from.0.1].writes,
            ).contains(y),
{
    let (st, (c, units), (ev, mem)) = (r.invocations[m], on, from);
    let p = st.plan as int;
    let x = lemma_pool_left(dx, p, at, c);
    lemma_event_leaves(dx, r, h, x, m, ev, mem);
    assert(dx.den().plans[p].frame == dx.plans@[p].frame.den()) by {
        lemma_plan_den(dx.plans@[p]);
        reveal(DeploymentData::den);
    }
    let written = views_write_bytes(
        mem,
        st.args,
        contract_of(dx.den(), st.plan, ev.0).events[ev.1].writes,
    );
    assert forall|v: int, y: Addr|
        0 <= v < units * c.rows_per_page && #[trigger] cached_position_bytes(
            st.args,
            c,
            v,
        ).contains(y) implies !written.contains(y) by {
        lemma_row_in_pool(st.args, dx.den().plans[p].frame, c, units, v);
        assert(buffer_bytes(st.args, dx.plans@[p].frame.den(), c.layout.pool).contains(y));
    }
}

/// **A record whose plan leaves unchanged what any plan finds at its start stores nothing into any
/// row of the pool.** Such a plan only proposes and has rows of its own (`proposals::keeps_apart`).
/// Or it writes into no allocation of the fact `at`, as a plan that only reads the pages.
/// `at`: a plan and an entry fact of it that finds rows of cache `c`, not in the host's memory.
pub proof fn lemma_apart_no_row_stored(
    dx: DeploymentData,
    w: RunUpToInvocation,
    m: int,
    at: (int, int),
    c: PagedCacheLayout,
    units: int,
)
    requires
        weights_ready(dx, w),
        0 <= m <= w.last_record,
        keeps_apart(dx, w.r.invocations[m].plan as int) || leaves(
            dx,
            w.r.invocations[m].plan as int,
            dx.plans@[at.0].entry@[at.1],
        ),
        0 <= at.0 < dx.plans@.len() && 0 <= at.1 < dx.plans@[at.0].entry@.len(),
        off_host(dx, at.0, dx.plans@[at.0].entry@[at.1]),
        stores_cached_positions(dx.plans@[at.0].entry@[at.1].den(), c),
        pool_pages(
            w.r.invocations[m].args,
            dx.den().plans[w.r.invocations[m].plan as int].frame,
            c,
            units,
        ),
    ensures
        no_row_stored(w.r, m, c, units),
{
    let (r, st) = (w.r, w.r.invocations[m]);
    let p = st.plan as int;
    lemma_fact_stays(dx, w, at, m, m);
    reveal(weights_ready);
    lemma_finished_invocations(dx.den(), r, w.last_record);
    assert(invocation_physical(dx.den(), r.invocations[m]));
    let x = lemma_pool_left(dx, p, at, c);
    lemma_plan_den(dx.plans@[p]);
    assert(dx.den().plans[p].frame == dx.plans@[p].frame.den()) by {
        reveal(DeploymentData::den);
    }
    reveal(no_row_stored);
    assert forall|v: int| 0 <= v < units * c.rows_per_page implies #[trigger] record_misses(
        r,
        m,
        cached_position_bytes(st.args, c, v),
    ) by {
        lemma_row_in_pool(st.args, dx.den().plans[p].frame, c, units, v);
        reveal(record_misses);
        assert forall|u: int, e: int|
            #![trigger r.invocations[m].units[u].events[e]]
            0 <= u < r.invocations[m].units.len() && 0 <= e
                < r.invocations[m].units[u].events.len() implies r.invocations[m].units[u].events[e].stores.disjoint(
        cached_position_bytes(st.args, c, v)) by {
            lemma_record_leaves(dx, r, w.last_record, w.homes, x, m, (u, e));
        }
    }
}

/// Control: a record that stores one byte of a cached position does not pass for one that stores
/// into no row, under whatever name the byte was written: the statement is about addresses.
proof fn control_a_byte_of_a_row_stored(
    r: Run,
    m: int,
    c: PagedCacheLayout,
    units: int,
    v: int,
    at: (int, int),
    x: Addr,
)
    requires
        0 <= v < units * c.rows_per_page && 0 <= at.0 < r.invocations[m].units.len() && 0 <= at.1
            < r.invocations[m].units[at.0].events.len(),
        r.invocations[m].units[at.0].events[at.1].stores.contains(x),
        cached_position_bytes(r.invocations[m].args, c, v).contains(x),
    ensures
        !no_row_stored(r, m, c, units),
{
    if no_row_stored(r, m, c, units) {
        reveal(no_row_stored);
        reveal(record_misses);
        assert(record_misses(r, m, cached_position_bytes(r.invocations[m].args, c, v)));
        assert(r.invocations[m].units[at.0].events[at.1].stores.disjoint(
            cached_position_bytes(r.invocations[m].args, c, v),
        ));
    }
}

} // verus!
