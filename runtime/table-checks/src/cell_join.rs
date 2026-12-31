//! **The join of the plan's side and the store's**: an entry fact about a kept value has its
//! source, for every kind of store (`lemma_kept_sourced`).
//!
//! The plan speaks of pairs (cell number, key) and the store of pairs (cell, step). A cell number
//! `v` of store `g` is cell `v % pr` of unit `v / pr`, and a key names the step that the run's own
//! names give it, the ones that the core reads.
//!
//! What a record owes, by its words in the memories where it starts and ends, and where its events
//! start:
//! - it reads exactly the pairs that its plan's entry fact speaks of (`reads_match_entry_fact`);
//! - it leaves none that its plan's exit fact does not speak of, and the fact speaks of none that
//!   it did not leave, or read and leave alone (`leaves_are`);
//! - it stores into no byte of a cell that it does not spoil (`record_spares_other_cells`). Where
//!   the plan lists the cells that its events store into, `writes_only_spoiled_cells` gives it
//!   (`lemma_not_overwritten_kept`); pages have it from what the session shows of them already.
//!
//! The first is an equation of sets: a record that lists less than its plan reads, or more, does
//! not have it. The second is no equation: a page's exit fact speaks of the older positions of its
//! requests too, which the record read and did not write. So all that an exit fact names is there
//! when the record has ended (`lemma_exit_fact_true`), and for a cell that is changed in place it
//! names the new step. And a record that stores into a cell and does not list it is refused by the
//! third.
//!
//! **What the join does not guard**: a name that means another request's step, on both sides alike.
//! Then the cell does hold what the name says, and the fact has its source. The core refuses such a
//! record: `invocation_names_ok` (`core/spec/src/execution/plan_verifier.rs`) asks that each port's
//! keys are the graph's window on the step graph, and `invocations_names_ok`
//! (`core/spec/src/execution/run.rs`) asks it of every record of a run.
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::exit::{lemma_exit_is_true, pair_valid_at_end};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{StoreCell, CellContents};
use coral_plan_dataflow::kept_cells::KeptKind;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells::*;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::leaves;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{AssertData, DeploymentData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::{cached_position_bytes, PagedCacheLayout};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{event_ok, ints_hold, views_write_bytes};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::points::{
    entry_carried, point_carried, points_sourced,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Cells and steps
/// One store of a session as the plans see it: which one it is, how many units it has, and what the
/// plans say of the value kept there.
pub ghost struct PlanStore {
    /// The store.
    pub store: int,
    /// How many units it has.
    pub units: int,
    /// Its cells in the plans' buffer, and the lists of pairs.
    pub kind: KeptKind,
}

/// Cell number `v` of the store.
// verus-lint: allow(no-new-open-spec): one division, which the join computes with
pub open spec fn cell_of(w: PlanStore, v: int) -> StoreCell {
    StoreCell {
        store: w.store,
        unit: v / w.kind.cells.rows_per_page,
        cell: v % w.kind.cells.rows_per_page,
    }
}

/// The number of a cell of the store.
// verus-lint: allow(no-new-open-spec): one product, which the join computes with
pub open spec fn number_of(w: PlanStore, c: StoreCell) -> int {
    w.kind.cells.rows_per_page * c.unit + c.cell
}

/// `v` is the number of one of the store's cells.
// verus-lint: allow(no-new-open-spec): two bounds
pub open spec fn is_number(w: PlanStore, v: int) -> bool {
    0 <= v < w.kind.cells.rows_per_page * w.units
}

/// `p` is the pair that a plan's pair `q` stands for: its cell, and the step that the names give
/// its key.
// verus-lint: allow(no-new-open-spec): one pair
pub open spec fn stands_for(w: PlanStore, names: Names, q: (int, ItemKey), p: CellStep) -> bool {
    names.contains_key(q.1) && p == (cell_of(w, q.0), names[q.1])
}

/// `p` is in the list `l`, by the record's names.
#[verifier::opaque]
pub open spec fn listed(w: PlanStore, names: Names, l: ISet<(int, ItemKey)>, p: CellStep) -> bool {
    exists|q: (int, ItemKey)| #[trigger] l.contains(q) && stands_for(w, names, q, p)
}

// ---------------------------------------------------------------- What a record owes
/// Every pair of the list is about a cell of the store, by a key that has a name.
#[verifier::opaque]
pub open spec fn in_store(w: PlanStore, names: Names, l: ISet<(int, ItemKey)>) -> bool {
    forall|q: (int, ItemKey)| #[trigger]
        l.contains(q) ==> is_number(w, q.0) && names.contains_key(q.1)
}

/// **The record reads in the store exactly what its plan's entry fact speaks of**, at the words
/// where it starts.
#[verifier::opaque]
pub open spec fn reads_match_entry_fact(
    w: PlanStore,
    st: PlanInvocation,
    rec: InvocationCellAccess,
) -> bool {
    let l = (w.kind.reads)(invocation_entry(st), st.args);
    &&& (w.kind.starts)(invocation_entry(st), st.args) && in_store(w, st.names, l)
    &&& forall|p: CellStep|
        p.0.store == w.store ==> #[trigger] rec.reads(p) == listed(w, st.names, l, p)
}

/// **What it leaves in the store, its plan's exit fact speaks of**, at the words where it ends. The
/// fact may speak of more: the older cached positions in a request's pages, which the record read
/// and did not write over. So for a cell that is changed in place it names the new step alone. A
/// plan that has no exit fact about the value can end in any memory, and its list is empty, so its
/// records leave nothing in the store.
#[verifier::opaque]
pub open spec fn leaves_are(
    w: PlanStore,
    st: PlanInvocation,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
) -> bool {
    let l = (w.kind.leaves)(st.plan as int)(invocation_exit(st), st.args);
    &&& (w.kind.ends)(st.plan as int)(invocation_exit(st), st.args) && in_store(w, st.names, l)
    &&& forall|p: CellStep|
        p.0.store == w.store && #[trigger] rec.leaves(p) ==> listed(w, st.names, l, p)
    &&& forall|p: CellStep| #[trigger]
        listed(w, st.names, l, p) ==> pair_valid_at_end(rec, spoils, p)
}

/// **What the exit fact names is there when the record has ended**: each pair on its list has its
/// last writer among the records, this one included. It is what the second half of `leaves_are` is
/// for: a fact that went on naming a step that its record wrote over would be false.
pub proof fn lemma_exit_fact_true(
    w: PlanStore,
    st: PlanInvocation,
    h: CellHistory,
    rec: InvocationCellAccess,
    before: CellContents,
    p: CellStep,
) -> (j: int)
    requires
        held_ok(h, before) && reads_are_held(before, rec),
        leaves_are(w, st, rec, h.overwrite_rule),
        listed(w, st.names, (w.kind.leaves)(st.plan as int)(invocation_exit(st), st.args), p),
        !h.gone.contains(h.records.len() as int),
    ensures
        wrote_last(h.push(rec), h.records.len() as int + 1, p, j),
{
    reveal(leaves_are);
    lemma_exit_is_true(h, rec, before, p)
}

/// **Its events store only into cells that it spoils**: each number that the plan's list `stores`
/// has, at the words where an event starts, for a cell of the store. A batched request with a token
/// and a proposed one leaves two states in a unit, and its kernel writes over the whole unit: the
/// store's `overwrite_rule` says so, and the cells in which nothing is left count too.
#[verifier::opaque]
pub open spec fn writes_only_spoiled_cells(
    w: PlanStore,
    st: PlanInvocation,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
) -> bool {
    forall|u: int, e: int, v: int|
        #![trigger st.units[u].events[e], cell_overwritten(rec, spoils, cell_of(w, v))]
        0 <= u < st.units.len() && 0 <= e < st.units[u].events.len() && is_number(w, v) && (
        w.kind.stores)(st.plan as int)(st.units[u].events[e].m0, st.args).contains(v)
            ==> cell_overwritten(rec, spoils, cell_of(w, v))
}

/// The record has the store where the arguments `args` have it.
#[verifier::opaque]
pub open spec fn store_placed(w: PlanStore, st: PlanInvocation, args: Args) -> bool {
    let b = w.kind.cells.layout.pool;
    st.args.base.contains_key(b) && args.base.contains_key(b) && st.args.base[b] == args.base[b]
}

/// The store lies whole inside the record's buffer.
#[verifier::opaque]
pub open spec fn store_inside(d: Deployment, w: PlanStore, st: PlanInvocation) -> bool {
    let c = w.kind.cells;
    forall|v: int|
        is_number(w, v) ==> #[trigger] cached_position_bytes(st.args, c, v).subset_of(
            buffer_bytes(st.args, d.plans[st.plan as int].frame, c.layout.pool),
        )
}

/// Where the store's cells lie, under a record's arguments. Cells may share bytes: `overwrite_rule`
/// says which of them a write destroys.
// verus-lint: allow(no-new-open-spec): the bytes of each cell, which the join computes with
pub open spec fn places_of(w: PlanStore, args: Args) -> CellPlaces {
    CellPlaces {
        has: |c: StoreCell|
            c.store == w.store && 0 <= c.unit < w.units && 0 <= c.cell < w.kind.cells.rows_per_page,
        bytes: |c: StoreCell| cached_position_bytes(args, w.kind.cells, number_of(w, c)),
    }
}

/// The record leaves something in the store.
#[verifier::opaque]
pub open spec fn leaves_some(w: PlanStore, rec: InvocationCellAccess) -> bool {
    exists|p: CellStep| #[trigger] rec.leaves(p) && p.0.store == w.store
}

/// **What the session gives for the entry facts of record `k`**, about a value kept in store `w`.
#[verifier::opaque]
pub open spec fn store_given(r: Run, h: CellHistory, w: PlanStore, k: int) -> bool {
    let args = r.invocations[k].args;
    &&& reads_found(h, k) && 0 <= k < h.records.len() && k < r.invocations.len()
    &&& 0 < w.kind.cells.rows_per_page
    &&& forall|m: int| 0 <= m <= k ==> store_placed(w, #[trigger] r.invocations[m], args)
    &&& reads_match_entry_fact(w, r.invocations[k], h.records[k])
    &&& forall|m: int|
        0 <= m < k ==> record_spares_other_cells(
            r,
            m,
            #[trigger] h.records[m],
            h.overwrite_rule,
            places_of(w, args),
        )
    // What a record says at its end counts only if it left something here and was not given up.
    // (The kernels of a record that was given up did run.)
    &&& forall|m: int|
        0 <= m < k && !h.gone.contains(m) && leaves_some(w, h.records[m]) ==> leaves_are(
            w,
            #[trigger] r.invocations[m],
            h.records[m],
            h.overwrite_rule,
        )
}

// ---------------------------------------------------------------- Cell numbers
/// Cell number `v` is a cell of the store, and `v` is that cell's number.
proof fn lemma_number(w: PlanStore, v: int, args: Args)
    requires
        0 < w.kind.cells.rows_per_page,
        is_number(w, v),
    ensures
        number_of(w, cell_of(w, v)) == v,
        (places_of(w, args).has)(cell_of(w, v)),
{
    let pr = w.kind.cells.rows_per_page;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(v, pr);
    vstd::arithmetic::div_mod::lemma_mod_bound(v, pr);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(v, pr);
    vstd::arithmetic::mul::lemma_mul_is_commutative(pr, w.units);
    vstd::arithmetic::div_mod::lemma_multiply_divide_lt(v, pr, w.units);
}

/// A cell of the store has a number, and that number gives the cell back.
pub proof fn lemma_cell(w: PlanStore, c: StoreCell)
    requires
        0 < w.kind.cells.rows_per_page,
        c.store == w.store && 0 <= c.unit < w.units && 0 <= c.cell < w.kind.cells.rows_per_page,
    ensures
        is_number(w, number_of(w, c)),
        cell_of(w, number_of(w, c)) == c,
{
    let (pr, v) = (w.kind.cells.rows_per_page, number_of(w, c));
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(v, pr, c.unit, c.cell);
    vstd::arithmetic::mul::lemma_mul_nonnegative(pr, c.unit);
    vstd::arithmetic::mul::lemma_mul_inequality(c.unit + 1, w.units, pr);
    vstd::arithmetic::mul::lemma_mul_is_commutative(c.unit + 1, pr);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w.units, pr);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add(pr, c.unit, 1);
}

// ---------------------------------------------------------------- What a record stores
/// **A record stores into no byte of a cell that it does not spoil**: such a cell is on no event's
/// list, so by the plan no event writes into its bytes.
pub proof fn lemma_not_overwritten_kept(
    dx: DeploymentData,
    r: Run,
    m: int,
    w: PlanStore,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
    args: Args,
)
    requires
        0 <= m < r.invocations.len(),
        invocation_physical(dx.den(), r.invocations[m]),
        stores_listed(
            dx.den(),
            r.invocations[m].plan,
            w.kind.cells,
            (w.kind.stores)(r.invocations[m].plan as int),
        ),
        writes_only_spoiled_cells(w, r.invocations[m], rec, spoils),
        store_placed(w, r.invocations[m], args) && store_inside(dx.den(), w, r.invocations[m]),
        0 < w.kind.cells.rows_per_page,
    ensures
        record_spares_other_cells(r, m, rec, spoils, places_of(w, args)),
{
    let (d, st, c, at) = (dx.den(), r.invocations[m], w.kind.cells, places_of(w, args));
    assert forall|cell: StoreCell| #[trigger]
        (at.has)(cell) && !cell_overwritten(rec, spoils, cell) implies protected(
        r,
        m - 1,
        m + 1,
        (at.bytes)(cell),
    ) by {
        let v = number_of(w, cell);
        lemma_cell(w, cell);
        assert forall|n: int, u: int, e: int|
            #![trigger r.invocations[n].units[u].events[e]]
            m - 1 < n < m + 1 && 0 <= u < r.invocations[n].units.len() && 0 <= e
                < r.invocations[n].units[u].events.len() implies r.invocations[n].units[u].events[e].stores.disjoint(
        (at.bytes)(cell)) by {
            assert(cached_position_bytes(st.args, c, v) == cached_position_bytes(args, c, v)
                && cached_position_bytes(st.args, c, v).subset_of(
                buffer_bytes(st.args, d.plans[st.plan as int].frame, c.layout.pool),
            )) by {
                reveal(store_placed);
                reveal(store_inside);
            }
            lemma_event_left(d, st, w, rec, spoils, (u, e), v);
        }
    }
    reveal(record_spares_other_cells);
}

/// One event.
proof fn lemma_event_left(
    d: Deployment,
    st: PlanInvocation,
    w: PlanStore,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
    at: (int, int),
    v: int,
)
    requires
        invocation_physical(d, st),
        stores_listed(d, st.plan, w.kind.cells, (w.kind.stores)(st.plan as int)),
        writes_only_spoiled_cells(w, st, rec, spoils),
        cached_position_bytes(st.args, w.kind.cells, v).subset_of(
            buffer_bytes(st.args, d.plans[st.plan as int].frame, w.kind.cells.layout.pool),
        ),
        is_number(w, v) && !cell_overwritten(rec, spoils, cell_of(w, v)),
        0 <= at.0 < st.units.len() && 0 <= at.1 < st.units[at.0].events.len(),
    ensures
        st.units[at.0].events[at.1].stores.disjoint(
            cached_position_bytes(st.args, w.kind.cells, v),
        ),
{
    let ((u, e), c) = (at, w.kind.cells);
    let ev = st.units[u].events[e];
    let k = contract_of(d, st.plan, u).events[e];
    assert(event_ok(k, st.args, ev) && ints_hold(k.int_pre, ev.m0, st.args) && args_ok(
        d,
        st.plan,
        st.args,
    ) && u < d.plans[st.plan as int].units.len() && e < contract_of(d, st.plan, u).events.len())
        by {
        reveal(invocation_physical);
    }
    assert forall|x: Addr|
        !(#[trigger] ev.stores.contains(x) && cached_position_bytes(st.args, c, v).contains(x)) by {
        if ev.stores.contains(x) && cached_position_bytes(st.args, c, v).contains(x) {
            assert(views_write_bytes(ev.m0, st.args, k.writes).contains(x));
            assert((w.kind.stores)(st.plan as int)(ev.m0, st.args).contains(v)) by {
                reveal(stores_listed);
                assert(ints_hold(contract_of(d, st.plan, u).events[e].int_pre, ev.m0, st.args));
            }
            reveal(writes_only_spoiled_cells);
            assert(st.units[u].events[e] == ev);
        }
    }
}

// ---------------------------------------------------------------- One point
/// Two facts of two records that speak of one element at one place are joined (`point_carried`), if
/// nothing was stored into the cell in between.
proof fn lemma_place_carried(
    dx: DeploymentData,
    r: Run,
    at: (int, int),
    x1: CellPoint,
    by: (int, int),
    x0: CellPoint,
    cv: (PagedCacheLayout, int),
)
    requires
        ({
            let (sk, sj, (c, v)) = (r.invocations[at.0], r.invocations[by.0], cv);
            let (a1, a0) = (entry_of(dx.den(), r, at.0)[at.1], exit_of(dx.den(), r, by.0)[by.1]);
            &&& x1.m == invocation_entry(sk) && x1.args == sk.args && x0.m == invocation_exit(sj)
                && x0.args == sj.args
            &&& same_place(a1, x1, a0, x0) && finds(a1, c, x1, v) && finds(a0, c, x0, v)
            &&& key_at(a1, x1) matches Some(k1) && key_at(a0, x0) matches Some(k0)
                && sk.names.contains_key(k1) && sj.names.contains_key(k0) && sk.names[k1]
                == sj.names[k0]
            &&& sk.args.base.contains_key(c.layout.pool) && sj.args.base.contains_key(c.layout.pool)
                && sk.args.base[c.layout.pool] == sj.args.base[c.layout.pool]
            &&& protected(r, by.0, at.0, cached_position_bytes(sk.args, c, v))
            &&& eval_affine(x1.m, x1.args, x1.pt, a1->Stores_target.element) is Some
        }),
    ensures
        point_carried(dx.den(), r, at, x1.pt, by.0, by.1, x0.pt),
{
    let (c, v) = cv;
    reveal(finds);
    reveal(same_place);
    let (sk, sj) = (r.invocations[at.0], r.invocations[by.0]);
    let (a1, a0) = (entry_of(dx.den(), r, at.0)[at.1], exit_of(dx.den(), r, by.0)[by.1]);
    if let (
        MemAssert::Stores { view: v1, target: t1 },
        MemAssert::Stores { view: v0, target: t0 },
    ) = (a1, a0) {
        let fp = cells_bytes(x0.m, x0.args, x0.pt, v0.cells);
        assert(fp.subset_of(cached_position_bytes(sk.args, c, v))) by {
            assert forall|y: Addr| fp.contains(y) implies cached_position_bytes(
                sk.args,
                c,
                v,
            ).contains(y) by {
                let i = choose|i: int|
                    0 <= i < v0.cells.len() && #[trigger] cell_bytes(
                        x0.m,
                        x0.args,
                        x0.pt,
                        v0.cells[i],
                    ).contains(y);
                assert(cell_bytes(x0.m, x0.args, x0.pt, v0.cells[i]).subset_of(
                    cached_position_bytes(sj.args, c, v),
                ));
            }
        }
        assert(protected(r, by.0, at.0, fp)) by {
            assert forall|n: int, u: int, e: int|
                #![trigger r.invocations[n].units[u].events[e]]
                by.0 < n < at.0 && 0 <= u < r.invocations[n].units.len() && 0 <= e
                    < r.invocations[n].units[u].events.len() implies r.invocations[n].units[u].events[e].stores.disjoint(
            fp) by {
                assert(r.invocations[n].units[u].events[e].stores.disjoint(
                    cached_position_bytes(sk.args, c, v),
                ));
            }
        }
        assert forall|i: int| 0 <= i < v0.cells.len() implies #[trigger] v1.cells[i].dtype
            == v0.cells[i].dtype && cell_addr(x1.m, x1.args, x1.pt, v1.cells[i]) == cell_addr(
            x0.m,
            x0.args,
            x0.pt,
            v0.cells[i],
        ) by {
            assert(v0.cells[i].buffer == c.layout.pool);
        }
        reveal(point_carried);
    }
}

/// The pair that a point of the entry fact is about is one that the record reads: its cell number
/// and its key.
pub proof fn lemma_point_read(
    dx: DeploymentData,
    st: PlanInvocation,
    w: PlanStore,
    rec: InvocationCellAccess,
    a: AssertData,
    x1: CellPoint,
) -> (v: int)
    requires
        reads_match_entry_fact(w, st, rec),
        kept_in_cells(dx, st.plan as int, a, w.kind),
        x1.m == invocation_entry(st) && x1.args == st.args,
        a.den() matches MemAssert::Stores { view, .. } && point_ok(x1.m, x1.args, view, x1.pt),
    ensures
        finds(a.den(), w.kind.cells, x1, v) && is_number(w, v),
        key_at(a.den(), x1) matches Some(k1) && st.names.contains_key(k1) && rec.reads(
            (cell_of(w, v), st.names[k1]),
        ),
{
    let l = (w.kind.reads)(x1.m, x1.args);
    reveal(reads_match_entry_fact);
    assert(speaks_of(a.den(), w.kind.cells, w.kind.starts, w.kind.reads)) by {
        reveal(kept_in_cells);
    }
    let v = lemma_read_listed(a.den(), w.kind.cells, w.kind.starts, w.kind.reads, x1);
    let k1 = key_at(a.den(), x1)->Some_0;
    assert(l.contains((v, k1)));
    assert(is_number(w, v) && st.names.contains_key(k1)) by {
        reveal(in_store);
    }
    let p = (cell_of(w, v), st.names[k1]);
    assert(listed(w, st.names, l, p)) by {
        reveal(listed);
        assert(stands_for(w, st.names, (v, k1), p));
    }
    assert(p.0.store == w.store);
    v
}

/// **One point of the entry fact has its source.**
proof fn lemma_point_sourced(
    dx: DeploymentData,
    r: Run,
    h: CellHistory,
    w: PlanStore,
    at: (int, int),
    pt: Point,
)
    requires
        store_given(r, h, w, at.0),
        forall|m: int| 0 <= m <= at.0 ==> (#[trigger] r.invocations[m]).plan < dx.plans@.len(),
        0 <= at.0 && 0 <= at.1 < dx.plans@[r.invocations[at.0].plan as int].entry@.len(),
        ({
            let (q, sk) = (r.invocations[at.0].plan as int, r.invocations[at.0]);
            let a = dx.plans@[q].entry@[at.1];
            &&& kept_in_cells(dx, q, a, w.kind)
            &&& a.den() matches MemAssert::Stores { view, target } && point_ok(
                invocation_entry(sk),
                sk.args,
                view,
                pt,
            ) && eval_affine(invocation_entry(sk), sk.args, pt, target.element) is Some
        }),
    ensures
        exists|j: int, y: int, pt0: Point|
            0 <= j < at.0 && 0 <= y < exit_of(dx.den(), r, j).len() && #[trigger] point_carried(
                dx.den(),
                r,
                at,
                pt,
                j,
                y,
                pt0,
            ),
{
    let (k, sk) = (at.0, r.invocations[at.0]);
    let x1 = CellPoint { m: invocation_entry(sk), args: sk.args, pt };
    let a = dx.plans@[sk.plan as int].entry@[at.1];
    let places = places_of(w, sk.args);
    reveal(store_given);
    let v = lemma_point_read(dx, sk, w, h.records[k], a, x1);
    let p = (cell_of(w, v), sk.names[key_at(a.den(), x1)->Some_0]);
    lemma_number(w, v, sk.args);
    let j = lemma_pair_kept(r, h, k, places, p);
    assert(leaves_some(w, h.records[j])) by {
        reveal(leaves_some);
        assert(h.records[j].leaves(p) && p.0.store == w.store);
    }
    assert((places.bytes)(p.0) == cached_position_bytes(sk.args, w.kind.cells, v));
    lemma_writer_carries(dx, r, h, w, at, x1, (v, j));
}

/// The writer's exit fact speaks of the pair, and has the reader's element at the same place.
proof fn lemma_writer_carries(
    dx: DeploymentData,
    r: Run,
    h: CellHistory,
    w: PlanStore,
    at: (int, int),
    x1: CellPoint,
    by: (int, int),
)
    requires
        0 <= by.1 < at.0 < r.invocations.len(),
        r.invocations[at.0].plan < dx.plans@.len() && r.invocations[by.1].plan < dx.plans@.len(),
        0 <= at.1 < dx.plans@[r.invocations[at.0].plan as int].entry@.len(),
        ({
            let (sk, sj, (v, j)) = (r.invocations[at.0], r.invocations[by.1], by);
            let a = dx.plans@[sk.plan as int].entry@[at.1];
            &&& kept_in_cells(dx, sk.plan as int, a, w.kind)
            &&& x1.m == invocation_entry(sk) && x1.args == sk.args && finds(
                a.den(),
                w.kind.cells,
                x1,
                v,
            )
            &&& key_at(a.den(), x1) matches Some(k1) && sk.names.contains_key(k1)
                && h.records[j].leaves((cell_of(w, v), sk.names[k1]))
            &&& eval_affine(x1.m, x1.args, x1.pt, a.den()->Stores_target.element) is Some
            &&& is_number(w, v) && 0 < w.kind.cells.rows_per_page
            &&& leaves_are(w, sj, h.records[j], h.overwrite_rule) && store_placed(w, sj, sk.args)
            &&& protected(r, j, at.0, cached_position_bytes(sk.args, w.kind.cells, v))
        }),
    ensures
        exists|j: int, y: int, pt0: Point|
            0 <= j < at.0 && 0 <= y < exit_of(dx.den(), r, j).len() && #[trigger] point_carried(
                dx.den(),
                r,
                at,
                x1.pt,
                j,
                y,
                pt0,
            ),
{
    let (d, (v, j), c) = (dx.den(), by, w.kind.cells);
    let (sk, sj) = (r.invocations[at.0], r.invocations[j]);
    let (q, pl) = (sk.plan as int, sj.plan as int);
    let a = dx.plans@[q].entry@[at.1];
    let k1 = key_at(a.den(), x1)->Some_0;
    let p = (cell_of(w, v), sk.names[k1]);
    let l0 = (w.kind.leaves)(pl)(invocation_exit(sj), sj.args);
    reveal(leaves_are);
    assert(listed(w, sj.names, l0, p));
    reveal(listed);
    let e0 = choose|e0: (int, ItemKey)| #[trigger]
        l0.contains(e0) && stands_for(w, sj.names, e0, p);
    assert(e0.0 == v) by {
        reveal(in_store);
        lemma_number(w, v, sk.args);
        lemma_number(w, e0.0, sk.args);
    }
    assert(kept_by(dx, q, a, w.kind, pl)) by {
        reveal(kept_in_cells);
    }
    reveal(kept_by);
    let yz = choose|yz: (int, CellPoint)|
        yz.1.m == invocation_exit(sj) && yz.1.args == sj.args && #[trigger] tells(
            dx,
            pl,
            a,
            c,
            yz,
            (v, e0.1),
        );
    assert(yz.1.m == invocation_exit(sj) && yz.1.args == sj.args && tells(
        dx,
        pl,
        a,
        c,
        yz,
        (v, e0.1),
    )) by {
        reveal(each_cell_has_fact);
        assert((w.kind.leaves)(pl)(invocation_exit(sj), sj.args).contains((v, e0.1)));
    }
    reveal(tells);
    let (y, z) = yz;
    let a0 = dx.plans@[pl].exit@[y].den();
    assert(exit_of(d, r, j)[y] == a0 && y < exit_of(d, r, j).len() && entry_of(d, r, at.0)[at.1]
        == a.den()) by {
        reveal(PlanData::den);
    }
    let x0 = choose|x0: CellPoint|
        x0.m == z.m && x0.args == z.args && #[trigger] same_place(a.den(), x1, a0, x0) && finds(
            a0,
            c,
            x0,
            v,
        ) && key_at(a0, x0) == key_at(a0, z);
    assert(x0.m == z.m && x0.args == z.args && same_place(a.den(), x1, a0, x0) && finds(
        a0,
        c,
        x0,
        v,
    ) && key_at(a0, x0) == key_at(a0, z)) by {
        reveal(states_cells);
    }
    assert(sk.args.base.contains_key(c.layout.pool) && sj.args.base.contains_key(c.layout.pool)
        && sk.args.base[c.layout.pool] == sj.args.base[c.layout.pool]) by {
        reveal(store_placed);
    }
    lemma_place_carried(dx, r, at, x1, (j, y), x0, (c, v));
}

// ---------------------------------------------------------------- THE JOIN
/// **An entry fact about a kept value has its source, whatever the store keeps**: pages, the pages
/// of a window, or a state in a unit. `kept_in_cells` is what the plans say (`plan-values`),
/// `store_given` what the session does.
pub proof fn lemma_kept_sourced(
    dx: DeploymentData,
    r: Run,
    h: CellHistory,
    w: PlanStore,
    at: (int, int),
)
    requires
        store_given(r, h, w, at.0),
        forall|m: int| 0 <= m <= at.0 ==> (#[trigger] r.invocations[m]).plan < dx.plans@.len(),
        0 <= at.1 < dx.plans@[r.invocations[at.0].plan as int].entry@.len(),
        kept_in_cells(
            dx,
            r.invocations[at.0].plan as int,
            dx.plans@[r.invocations[at.0].plan as int].entry@[at.1],
            w.kind,
        ),
    ensures
        entry_sourced(dx.den(), r, at.0, at.1),
{
    let (d, (k, x), sk) = (dx.den(), at, r.invocations[at.0]);
    assert(0 <= k < r.invocations.len() && reads_match_entry_fact(w, sk, h.records[k])) by {
        reveal(store_given);
    }
    let a = dx.plans@[sk.plan as int].entry@[x];
    assert(entry_of(d, r, k)[x] == a.den()) by {
        reveal(PlanData::den);
    }
    let m = invocation_entry(sk);
    assert((w.kind.starts)(m, sk.args)) by {
        reveal(reads_match_entry_fact);
    }
    assert(speaks_of(a.den(), w.kind.cells, w.kind.starts, w.kind.reads)) by {
        reveal(kept_in_cells);
    }
    assert(a.den() is Stores) by {
        reveal(speaks_of);
        reveal(speaks_within);
    }
    if let MemAssert::Stores { view, target } = a.den() {
        assert forall|pt: Point| #[trigger]
            in_box(sk.args, pt, view.rank, view.bounds) implies guards_defined(
            m,
            sk.args,
            pt,
            view.guards,
        ) && (guards_hold(m, sk.args, pt, view.guards) ==> exists|j: int, y: int, pt0: Point|
            0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] point_carried(
                d,
                r,
                (k, x),
                pt,
                j,
                y,
                pt0,
            )) by {
            let x1 = CellPoint { m, args: sk.args, pt };
            assert(guards_defined(m, sk.args, pt, view.guards) && eval_affine(
                m,
                sk.args,
                pt,
                target.element,
            ) is Some) by {
                reveal(speaks_of);
                reveal(speaks_within);
                assert(in_box(x1.args, x1.pt, view.rank, view.bounds));
            }
            if guards_hold(m, sk.args, pt, view.guards) {
                lemma_point_sourced(dx, r, h, w, at, pt);
            }
        }
    }
    reveal(points_sourced);
    reveal(entry_carried);
}

// ---------------------------------------------------------------- A reader that finds its cells by
// numbers
/// The first `k` records of a history.
// verus-lint: allow(no-new-open-spec): one prefix
pub open spec fn history_below(h: CellHistory, k: int) -> CellHistory {
    CellHistory { records: h.records.take(k), ..h }
}

/// **The records before record `k`, over the cells of a store**: each stores into no cell beside
/// those that it leaves something in, and what it says at its end is what it left. The same is
/// asked before a record that serves, but here record `k` itself need not find its cells by the
/// store's tables.
#[verifier::opaque]
pub open spec fn earlier_left(r: Run, h: CellHistory, v: PlanStore, k: int) -> bool {
    let args = r.invocations[k].args;
    &&& h.records.len() == k
    &&& forall|m: int| 0 <= m < k ==> store_placed(v, #[trigger] r.invocations[m], args)
    &&& forall|m: int|
        0 <= m < k ==> record_spares_other_cells(
            r,
            m,
            #[trigger] h.records[m],
            h.overwrite_rule,
            places_of(v, args),
        )
    &&& forall|m: int|
        0 <= m < k && !h.gone.contains(m) && leaves_some(v, h.records[m]) ==> leaves_are(
            v,
            #[trigger] r.invocations[m],
            h.records[m],
            h.overwrite_rule,
        )
}

} // verus!
