//! **A record leaves alone every cache row that is the cell of none of its new steps.** The proof
//! that every stored value has its source uses this for the records between the one that wrote a
//! row and the one that reads it.
//!
//! Two facts are combined here. The plan verifier (`cache_writes_at_slots`) says that an event
//! stores into row `v` of a kept cache only at a token whose slot word is the last cell that the
//! row stands for (`v` itself if each cell has a row), by the slot table that the event's own
//! `Apart` fact names. The record check (`cells_say`) says what that table holds: the cells of
//! the steps that the record runs, and -1. So no event stores into a row that belongs to no new
//! step.
//!
//! With several stores of pages, a record has a slot table for each. Verified startup says that an
//! event which stores into a cache states cache facts of that cache's store alone (`writers_on`).
//! So the block table that a fact names tells whose slots the event reads.
//!
//! Only finished records are covered, since their events met their contracts
//! (`lemma_finished_invocations`).
//!
//! A plan that restores a page has no slots: its record's numbers say which page it stores into
//! (`by_number`), and `page_restore` treats it. This file is about the other plans.
//!
//! `slots_checked` says that at each event that states a cache fact over a store's block table, the
//! device's slot table is the checked one of that store. `cache_slots::lemma_slots_checked` proves
//! it from verified startup, the record check and the copies.
#[cfg(verus_keep_ghost)]
use {
    super::cache_slots::lemma_fact_den,
    super::values_in_memory::record_misses,
    coral_runtime_table_checks::batch::Batch,
    coral_runtime_table_checks::staged_facts::apart_kv::{KvIds, kv_fact, lemma_kv_token},
    coral_runtime_table_checks::staged_facts::cell_facts::{lemma_slot_is_new, no_new_step},
    coral_runtime_table_checks::staged_facts::record_cells::{
        CellTables, BatchPages, cells_at, cells_say,
    },
    coral_runtime_table_checks::staged_facts::table_of::{event_on, facts_on_table, writers_on},
    coral_runtime_table_checks::staged_facts::table_words::{is_table, SpecTableShape},
    coral_math::blocks::closing_place,
    coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit},
    coral_plan_ir::data::DeploymentData,
    coral_plan_dataflow::cache_writers::event_off_cache,
    coral_plan_dataflow::restored_unit::by_number,
    coral_plan_dataflow::kept_cache_writes::*,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::unfinished_run::*,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use {coral_theorems::execution::run::unfinished_run::*, coral_theorems::execution::run::*};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The `Apart` fact at place `at.2` of event `at.1` of unit `at.0` of record `n` is the cache fact
/// `ids`. Its slot table is that of `t` and is long enough for the live rows, and `t` matches the
/// batch in the memory that the event starts from.
#[verifier::opaque]
pub open spec fn slots_at(
    d: Deployment,
    r: Run,
    n: int,
    at: (int, int, int),
    it: (KvIds, CellTables),
    by: (BatchPages, Batch),
) -> bool {
    let st = r.invocations[n];
    let (ids, t) = it;
    &&& contract_of(d, st.plan, at.0).events[at.1].int_pre[at.2] == kv_fact(ids)
    &&& t.slots == ids.slots && t.slot_kind == ids.slot_kind
    &&& st.args.ints.contains_key(ParamId(ids.token_count_param.0 as nat)) && st.args.ints[ParamId(
        ids.token_count_param.0 as nat,
    )] <= t.tokens
    &&& cells_say(cells_at(st.units[at.0].events[at.1].m0, st.args, t), by.0, by.1, t)
}

/// The fact at that place is the cache fact `it.0`. If it is over the block table `on.1`, its slot
/// table is that of `it.1`, as `slots_at` says, with `on.0` cells per page.
#[verifier::opaque]
pub open spec fn slots_if(
    d: Deployment,
    r: Run,
    n: int,
    at: (int, int, int),
    it: (KvIds, CellTables),
    on: (int, SpecTableShape),
    by: (BatchPages, Batch),
) -> bool {
    &&& contract_of(d, r.invocations[n].plan, at.0).events[at.1].int_pre[at.2] == kv_fact(it.0)
    &&& is_table(on.1, it.0.block) ==> slots_at(d, r, n, at, it, by) && it.1.cells == on.0
}

/// **The device's tables are the checked ones** (`cache_slots::lemma_slots_checked`): if an event
/// of record `n` states a fact that names the rows of a write (`names_slots`) over a store's block
/// table `on.1`, the slot table that it names is the checked one of that store, with `on.0` cells
/// per page.
#[verifier::opaque]
pub open spec fn slots_checked(
    d: Deployment,
    r: Run,
    n: int,
    on: (int, SpecTableShape),
    by: (BatchPages, Batch),
) -> bool {
    let st = r.invocations[n];
    forall|u: int, j: int, i: int|
        0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() && 0 <= i < contract_of(
            d,
            st.plan,
            u,
        ).events[j].int_pre.len() && names_slots(
            #[trigger] contract_of(d, st.plan, u).events[j].int_pre[i],
        ) ==> exists|it: (KvIds, CellTables)| #[trigger] slots_if(d, r, n, (u, j, i), it, on, by)
}

/// If the `Apart` fact at place `at.2` of event `at.1` of unit `at.0` of the record is a cache
/// fact, it is over the block table `t`.
pub closed spec fn fact_over(
    d: Deployment,
    st: PlanInvocation,
    at: (int, int, int),
    t: SpecTableShape,
) -> bool {
    forall|ids: KvIds|
        contract_of(d, st.plan, at.0).events[at.1].int_pre[at.2] == #[trigger] kv_fact(ids)
            ==> is_table(t, ids.block)
}

/// If the cache facts of an event of record `n` are over the table `on.1`, none of its tokens names
/// a row that belongs to no new step.
proof fn lemma_no_token(
    d: Deployment,
    r: Run,
    n: int,
    at: (int, int),
    on: (int, SpecTableShape, int),
    by: (BatchPages, Batch),
    it: (int, int),
)
    requires
        slots_checked(d, r, n, (on.0, on.1), by),
        no_new_step(by.0, by.1, on.0, on.2),
        0 <= on.2,
        0 <= at.0 < r.invocations[n].units.len(),
        0 <= at.1 < r.invocations[n].units[at.0].events.len(),
        0 <= it.0 < contract_of(d, r.invocations[n].plan, at.0).events[at.1].int_pre.len()
            ==> fact_over(d, r.invocations[n], (at.0, at.1, it.0), on.1),
    ensures
        !names_at(
            contract_of(d, r.invocations[n].plan, at.0).events[at.1],
            r.invocations[n].units[at.0].events[at.1].m0,
            r.invocations[n].args,
            it,
            on.2,
        ),
{
    let st = r.invocations[n];
    let e = contract_of(d, st.plan, at.0).events[at.1];
    let m = st.units[at.0].events[at.1].m0;
    if names_at(e, m, st.args, it, on.2) {
        let x = choose|x: (KvIds, CellTables)| #[trigger]
            slots_if(d, r, n, (at.0, at.1, it.0), x, (on.0, on.1), by);
        assert(slots_if(d, r, n, (at.0, at.1, it.0), x, (on.0, on.1), by)) by {
            reveal(slots_checked);
            assert(names_slots(e.int_pre[it.0]));
        }
        reveal(slots_if);
        assert(is_table(on.1, x.0.block));
        reveal(slots_at);
        lemma_kv_token(m, st.args, x.0, it.1, on.2);
        lemma_slot_is_new(m, st.args, by.0, by.1, x.1, it.1, on.2);
    }
}

/// An event that stores nothing into the cache's buffer stores nothing into its row `v`.
proof fn lemma_event_off(
    dx: DeploymentData,
    r: Run,
    n: int,
    at: (int, int),
    cv: (PagedCacheLayout, int),
)
    requires
        invocation_physical(dx.den(), r.invocations[n]),
        event_off_cache(
            dx.den(),
            r.invocations[n].plan,
            contract_of(dx.den(), r.invocations[n].plan, at.0).events[at.1],
            cv.0,
        ),
        cached_position_bytes(r.invocations[n].args, cv.0, cv.1).subset_of(
            buffer_bytes(
                r.invocations[n].args,
                dx.den().plans[r.invocations[n].plan as int].frame,
                cv.0.layout.pool,
            ),
        ),
        0 <= at.0 < r.invocations[n].units.len(),
        0 <= at.1 < r.invocations[n].units[at.0].events.len(),
    ensures
        r.invocations[n].units[at.0].events[at.1].stores.disjoint(
            cached_position_bytes(r.invocations[n].args, cv.0, cv.1),
        ),
{
    let (d, st) = (dx.den(), r.invocations[n]);
    let (c, v) = cv;
    let e = contract_of(d, st.plan, at.0).events[at.1];
    let ev = st.units[at.0].events[at.1];
    assert(event_ok(e, st.args, ev) && ints_hold(e.int_pre, ev.m0, st.args) && args_ok(
        d,
        st.plan,
        st.args,
    )) by {
        reveal(invocation_physical);
    }
    reveal(event_off_cache);
    assert forall|y: Addr|
        !(ev.stores.contains(y) && cached_position_bytes(st.args, c, v).contains(y)) by {
        if ev.stores.contains(y) && cached_position_bytes(st.args, c, v).contains(y) {
            assert(views_write_bytes(ev.m0, st.args, e.writes).contains(y));
        }
    }
}

/// The event states cache facts over table `t` alone, also in the contract's specification.
proof fn lemma_facts_over(dx: DeploymentData, st: PlanInvocation, at: (int, int), t: SpecTableShape)
    requires
        input_bounds_ok(dx),
        st.plan < dx.den().plans.len(),
        0 <= at.0 < dx.den().plans[st.plan as int].units.len(),
        0 <= at.1 < contract_of(dx.den(), st.plan, at.0).events.len(),
        facts_on_table(
            dx.contracts@[dx.plans@[st.plan as int].units@[at.0].contract.0 as int].events@[at.1].int_pre@,
            t,
        ),
    ensures
        forall|i: int|
            0 <= i < contract_of(dx.den(), st.plan, at.0).events[at.1].int_pre.len()
                ==> #[trigger] fact_over(dx.den(), st, (at.0, at.1, i), t),
{
    assert forall|i: int|
        0 <= i < contract_of(
            dx.den(),
            st.plan,
            at.0,
        ).events[at.1].int_pre.len() implies #[trigger] fact_over(
        dx.den(),
        st,
        (at.0, at.1, i),
        t,
    ) by {
        lemma_fact_den(dx, st.plan as int, (at.0, at.1, i));
        reveal(facts_on_table);
    }
}

/// **Record `n` stores nothing into row `v` of cache `c`** if the last cell that the row stands for
/// (`v` itself if each cell has a row) is the cell of no step that the record runs. `t`: the block
/// table of the cache's store. `by`: that store's pages of each batched request, and the batch that
/// its tables were checked against.
pub proof fn lemma_row_kept(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    cv: (PagedCacheLayout, int),
    t: SpecTableShape,
    by: (BatchPages, Batch),
)
    requires
        input_bounds_ok(dx),
        writers_on(dx, cv.0, t),
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        all_plans_write_at_slots(dx, cv.0) && !by_number(
            dx,
            r.invocations[kn.1].plan as int,
            cv.0.layout.pool.0,
        ),
        slots_checked(dx.den(), r, kn.1, (cv.0.places * cv.0.rows_per_page, t), by),
        no_new_step(by.0, by.1, cv.0.places * cv.0.rows_per_page, closing_place(cv.0.places, cv.1)),
        0 <= cv.1 && 0 <= closing_place(cv.0.places, cv.1),
        cached_position_bytes(r.invocations[kn.1].args, cv.0, cv.1).subset_of(
            buffer_bytes(
                r.invocations[kn.1].args,
                dx.den().plans[r.invocations[kn.1].plan as int].frame,
                cv.0.layout.pool,
            ),
        ),
    ensures
        record_misses(r, kn.1, cached_position_bytes(r.invocations[kn.1].args, cv.0, cv.1)),
{
    let ((k, n), (c, v), d) = (kn, cv, dx.den());
    let w = closing_place(c.places, v);
    let st = r.invocations[n];
    let bytes = cached_position_bytes(st.args, c, v);
    lemma_finished_invocations(d, r, k);
    assert(invocation_physical(d, r.invocations[n]));
    assert(invocation_shape_ok(d, st) && invocation_args_ok(d, st) && events_physical_ok(d, st)
        && events_int_pre(d, st)) by {
        reveal(invocation_physical);
    }
    reveal(record_misses);
    assert forall|u: int, j: int|
        #![trigger r.invocations[n].units[u].events[j]]
        0 <= u < r.invocations[n].units.len() && 0 <= j
            < r.invocations[n].units[u].events.len() implies r.invocations[n].units[u].events[j].stores.disjoint(
    bytes) by {
        let q = st.plan as int;
        assert(st.plan < d.plans.len() && st.units.len() == d.plans[q].units.len()
            && st.units[u].events.len() == contract_of(d, st.plan, u).events.len()) by {
            reveal(invocation_physical);
        }
        lemma_plan_sizes(dx, q);
        lemma_fact_places(dx, q, u);
        assert(event_on(dx, (q, u, j), c, t)) by {
            reveal(writers_on);
        }
        reveal(event_on);
        if event_off_cache(d, st.plan, contract_of(d, st.plan, u).events[j], c) {
            lemma_event_off(dx, r, n, (u, j), cv);
        } else {
            lemma_facts_over(dx, st, (u, j), t);
            assert forall|it: (int, int)|
                !#[trigger] names_at(
                    contract_of(d, st.plan, u).events[j],
                    st.units[u].events[j].m0,
                    st.args,
                    it,
                    w,
                ) by {
                if 0 <= it.0 < contract_of(d, st.plan, u).events[j].int_pre.len() {
                    assert(fact_over(d, st, (u, j, it.0), t));
                }
                lemma_no_token(d, r, n, (u, j), (c.places * c.rows_per_page, t, w), by, it);
            }
            lemma_event_kept(dx, r, n, (u, j), cv);
        }
    }
}

/// **If the plan of record `kn.1` states no fact that names the rows of a write, the record stores
/// nothing into row `v` of cache `c`**: it has no slot table that names a row.
pub proof fn lemma_no_slot_kept(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    cv: (PagedCacheLayout, int),
)
    requires
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        all_plans_write_at_slots(dx, cv.0) && !by_number(
            dx,
            r.invocations[kn.1].plan as int,
            cv.0.layout.pool.0,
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
        0 <= cv.1,
        cached_position_bytes(r.invocations[kn.1].args, cv.0, cv.1).subset_of(
            buffer_bytes(
                r.invocations[kn.1].args,
                dx.den().plans[r.invocations[kn.1].plan as int].frame,
                cv.0.layout.pool,
            ),
        ),
    ensures
        record_misses(r, kn.1, cached_position_bytes(r.invocations[kn.1].args, cv.0, cv.1)),
{
    let ((k, n), (c, v), d) = (kn, cv, dx.den());
    let w = closing_place(c.places, v);
    let st = r.invocations[n];
    lemma_finished_invocations(d, r, k);
    assert(invocation_physical(d, r.invocations[n]));
    reveal(record_misses);
    assert forall|u: int, j: int|
        #![trigger r.invocations[n].units[u].events[j]]
        0 <= u < r.invocations[n].units.len() && 0 <= j
            < r.invocations[n].units[u].events.len() implies r.invocations[n].units[u].events[j].stores.disjoint(
    cached_position_bytes(st.args, c, v)) by {
        assert(st.units[u].events.len() == contract_of(d, st.plan, u).events.len()) by {
            reveal(invocation_physical);
        }
        assert forall|it: (int, int)|
            !#[trigger] names_at(
                contract_of(d, st.plan, u).events[j],
                st.units[u].events[j].m0,
                st.args,
                it,
                w,
            ) by {
            if 0 <= it.0 < contract_of(d, st.plan, u).events[j].int_pre.len() {
                assert(!names_slots(contract_of(d, st.plan, u).events[j].int_pre[it.0]));
            }
        }
        lemma_event_kept(dx, r, n, (u, j), cv);
    }
}

/// If no token of an event names row `v`, the event stores nothing into it.
proof fn lemma_event_kept(
    dx: DeploymentData,
    r: Run,
    n: int,
    at: (int, int),
    cv: (PagedCacheLayout, int),
)
    requires
        invocation_physical(dx.den(), r.invocations[n]),
        all_plans_write_at_slots(dx, cv.0) && !by_number(
            dx,
            r.invocations[n].plan as int,
            cv.0.layout.pool.0,
        ),
        forall|it: (int, int)|
            !#[trigger] names_at(
                contract_of(dx.den(), r.invocations[n].plan, at.0).events[at.1],
                r.invocations[n].units[at.0].events[at.1].m0,
                r.invocations[n].args,
                it,
                closing_place(cv.0.places, cv.1),
            ),
        0 <= cv.1,
        cached_position_bytes(r.invocations[n].args, cv.0, cv.1).subset_of(
            buffer_bytes(
                r.invocations[n].args,
                dx.den().plans[r.invocations[n].plan as int].frame,
                cv.0.layout.pool,
            ),
        ),
        0 <= at.0 < r.invocations[n].units.len(),
        0 <= at.1 < r.invocations[n].units[at.0].events.len(),
    ensures
        r.invocations[n].units[at.0].events[at.1].stores.disjoint(
            cached_position_bytes(r.invocations[n].args, cv.0, cv.1),
        ),
{
    let d = dx.den();
    let st = r.invocations[n];
    let u = at.0;
    let j = at.1;
    let c = cv.0;
    let v = cv.1;
    let w = closing_place(c.places, v);
    let e = contract_of(d, st.plan, u).events[j];
    let ev = st.units[u].events[j];
    assert(event_ok(e, st.args, ev) && ints_hold(e.int_pre, ev.m0, st.args) && args_ok(
        d,
        st.plan,
        st.args,
    ) && event_chain_ok(st.units[u]) && st.plan < d.plans.len() && st.units.len()
        == d.plans[st.plan as int].units.len()) by {
        reveal(invocation_physical);
    }
    lemma_plan_sizes(dx, st.plan as int);
    assert(plan_event(d, st.plan, u, j)) by {
        reveal(invocation_physical);
    }
    lemma_event_by_row(dx, c, st.plan as int, u, j);
    assert forall|y: Addr|
        !(ev.stores.contains(y) && cached_position_bytes(st.args, c, v).contains(y)) by {
        if ev.stores.contains(y) && cached_position_bytes(st.args, c, v).contains(y) {
            assert(views_write_bytes(ev.m0, st.args, e.writes).contains(y));
            reveal(event_writes_at_slots);
            let it = choose|it: (int, int)| #[trigger] names_at(e, ev.m0, st.args, it, w);
            assert(!names_at(e, ev.m0, st.args, it, w));
        }
    }
}

/// `all_plans_write_at_slots` at one event.
pub proof fn lemma_event_by_row(dx: DeploymentData, c: PagedCacheLayout, q: int, u: int, j: int)
    requires
        all_plans_write_at_slots(dx, c) && !by_number(dx, q, c.layout.pool.0),
        0 <= q < dx.plans@.len(),
        0 <= u < dx.plans@[q].units@.len(),
        0 <= j < contract_of(dx.den(), q as nat, u).events.len(),
    ensures
        event_writes_at_slots(dx.den(), q as nat, contract_of(dx.den(), q as nat, u).events[j], c),
{
    reveal(all_plans_write_at_slots);
    reveal(plan_writes_at_slots);
    reveal(unit_writes_at_slots);
    assert(plan_by_cells(dx, q, c));
    reveal(plan_by_cells);
    assert(plan_writes_at_slots(dx, q, c));
    assert(unit_writes_at_slots(dx, q, u, c));
}

/// A unit has as many events as its contract's data lists.
proof fn lemma_fact_places(dx: DeploymentData, q: int, u: int)
    requires
        input_bounds_ok(dx),
        0 <= q < dx.plans@.len() && 0 <= u < dx.plans@[q].units@.len(),
    ensures
        contract_of(dx.den(), q as nat, u).events.len()
            == dx.contracts@[dx.plans@[q].units@[u].contract.0 as int].events@.len(),
{
    reveal(coral_plan_ir::data::PlanData::den);
    reveal(coral_plan_ir::data::ContractData::den);
    lemma_bounds_unit(dx, q, u);
    let c = dx.plans@[q].units@[u].contract;
    assert(dx.den().plans[q].units[u] == dx.plans@[q].units@[u].den());
    assert(dx.den().contracts.contains_key(ContractId(c.0 as nat)));
}

/// A plan has as many units as its data lists.
proof fn lemma_plan_sizes(dx: DeploymentData, q: int)
    requires
        0 <= q < dx.den().plans.len(),
    ensures
        q < dx.plans@.len(),
        dx.den().plans[q].units.len() == dx.plans@[q].units@.len(),
{
    reveal(coral_plan_ir::data::PlanData::den);
}

} // verus!
