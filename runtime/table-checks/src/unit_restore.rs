//! **A record that brings one unit of a store back** (`restores_whole_unit`): what it left there,
//! in the session's own words, and what follows for a later reader of the store.
//!
//! A record that serves stores what its batched requests computed, in the cells that its tables
//! name. A record that copies a value back from the host's memory has no table. Its numbers say
//! which unit of the store it wrote, and from which step of which request on (`CopyAt`). So what it
//! left is one whole unit, with the steps that it names there. A page is a unit of several cells
//! and a state a unit of one, so one statement covers both.
//!
//! The plans say of such a record that it ends where its numbers are, that its exit facts speak of
//! that unit's cells, and that its events store into them alone. With this, such a record gives
//! the two facts that the join asks of every earlier record (`lemma_unit_left`):
//! `cell_join::leaves_are`, and that every other cell is as before.
#[cfg(verus_keep_ghost)]
use crate::cell_join::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{cells::exit::pair_valid_at_end, cells::*, origins::StoreCell};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{restored_unit::*, kept_cells::*, page_copies::*};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use coral_spec::execution::memory::{Names, ParamId};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// A store as the session has it.
pub ghost struct UnitStore {
    /// The store's number.
    pub store: int,
    /// How many units it has.
    pub units: int,
    /// How many cells a unit has.
    pub cells: int,
}

/// The store that the plans see as `w`.
// verus-lint: allow(no-new-open-spec): three fields
pub open spec fn unit_store(w: PlanStore) -> UnitStore {
    UnitStore { store: w.store, units: w.units, cells: w.kind.cells.rows_per_page }
}

/// What an invocation says of itself: its plan, its integers and its names. All of it is known
/// before the invocation goes out, and nothing else of the invocation is read here.
pub ghost struct InvocationHeader {
    /// The plan.
    pub plan: int,
    /// The integers.
    pub ints: IMap<ParamId, int>,
    /// The names.
    pub names: Names,
}

/// What record `st` says of itself.
// verus-lint: allow(no-new-open-spec): three fields
pub open spec fn record_header(st: PlanInvocation) -> InvocationHeader {
    InvocationHeader { plan: st.plan as int, ints: st.args.ints, names: st.names }
}

/// The record's value of parameter `p`.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn number_at(st: InvocationHeader, p: u64) -> int {
    st.ints[ParamId(p as nat)]
}

/// Cell `i` of the unit that the record's numbers name.
// verus-lint: allow(no-new-open-spec): one cell
pub open spec fn unit_cell_at(st: InvocationHeader, u: UnitStore, k: CopyAt, i: int) -> StoreCell {
    StoreCell { store: u.store, unit: number_at(st, k.device_unit), cell: i }
}

/// The name of the step whose value belongs in cell `i` of the unit: the batch index that the
/// record's numbers give, and the position `i` after the unit's first one.
// verus-lint: allow(no-new-open-spec): one key
pub open spec fn unit_key(st: InvocationHeader, k: CopyAt, i: int) -> ItemKey {
    ItemKey { group: number_at(st, k.row), index: number_at(st, k.first) + i }
}

/// **The record's numbers name a unit of the store, and the record has a name for the step of each
/// cell.**
#[verifier::opaque]
pub open spec fn unit_named(st: InvocationHeader, u: UnitStore, k: CopyAt) -> bool {
    &&& st.ints.contains_key(ParamId(k.device_unit as nat)) && st.ints.contains_key(
        ParamId(k.row as nat),
    ) && st.ints.contains_key(ParamId(k.first as nat))
    &&& 0 < u.cells && 0 <= number_at(st, k.device_unit) < u.units
    &&& forall|i: int| 0 <= i < u.cells ==> st.names.contains_key(#[trigger] unit_key(st, k, i))
}

/// The pair `p` is cell `i` of the unit, with the step that the record names there.
// verus-lint: allow(no-new-open-spec): one pair
pub open spec fn unit_pair(
    st: InvocationHeader,
    u: UnitStore,
    k: CopyAt,
    i: int,
    p: CellStep,
) -> bool {
    0 <= i < u.cells && p == (unit_cell_at(st, u, k, i), st.names[unit_key(st, k, i)])
}

/// **What the record left in the store**: each cell of the unit that its numbers name, with the
/// step that it names there, and nothing else.
#[verifier::opaque]
pub open spec fn restores_whole_unit(
    st: InvocationHeader,
    u: UnitStore,
    k: CopyAt,
    rec: InvocationCellAccess,
) -> bool {
    unit_named(st, u, k) && forall|p: CellStep|
        p.0.store == u.store ==> (#[trigger] rec.leaves(p) <==> exists|i: int| #[trigger]
            unit_pair(st, u, k, i, p))
}

// ---------------------------------------------------------------- In the plans' words
/// Cell `i` of the unit has the number that the plans' pair of it has.
proof fn lemma_unit_number(w: PlanStore, st: PlanInvocation, k: CopyAt, i: int)
    requires
        unit_named(record_header(st), unit_store(w), k) && 0 <= i < w.kind.cells.rows_per_page,
    ensures
        ({
            let q = device_unit_pair(st.args, w.kind.cells, k, i);
            &&& is_number(w, q.0) && cell_of(w, q.0) == unit_cell_at(
                record_header(st),
                unit_store(w),
                k,
                i,
            )
            &&& q.1 == unit_key(record_header(st), k, i) && st.names.contains_key(q.1)
        }),
{
    reveal(unit_named);
    let c = unit_cell_at(record_header(st), unit_store(w), k, i);
    lemma_cell(w, c);
    let q = device_unit_pair(st.args, w.kind.cells, k, i);
    assert(q.0 == number_of(w, c));
    assert(is_number(w, q.0) && cell_of(w, q.0) == c);
    assert(q.1 == unit_key(record_header(st), k, i));
}

/// **The record left just what the plans' list of the unit says.**
proof fn lemma_restored_unit_listed(
    w: PlanStore,
    st: PlanInvocation,
    k: CopyAt,
    rec: InvocationCellAccess,
    m: Mem,
)
    requires
        restores_whole_unit(record_header(st), unit_store(w), k, rec),
    ensures
        in_store(w, st.names, device_unit_list(w.kind.cells, k)(m, st.args)),
        forall|p: CellStep|
            p.0.store == w.store ==> #[trigger] rec.leaves(p) == listed(
                w,
                st.names,
                device_unit_list(w.kind.cells, k)(m, st.args),
                p,
            ),
{
    let (c, u, l) = (w.kind.cells, unit_store(w), device_unit_list(w.kind.cells, k)(m, st.args));
    reveal(restores_whole_unit);
    assert(in_store(w, st.names, l)) by {
        assert forall|q: (int, ItemKey)| #[trigger] l.contains(q) implies is_number(w, q.0)
            && st.names.contains_key(q.1) by {
            let i = choose|i: int|
                0 <= i < c.rows_per_page && q == #[trigger] device_unit_pair(st.args, c, k, i);
            lemma_unit_number(w, st, k, i);
        }
        reveal(in_store);
    }
    assert forall|p: CellStep| p.0.store == w.store implies #[trigger] rec.leaves(p) == listed(
        w,
        st.names,
        l,
        p,
    ) by {
        reveal(listed);
        if rec.leaves(p) {
            let i = choose|i: int| #[trigger] unit_pair(record_header(st), u, k, i, p);
            lemma_unit_number(w, st, k, i);
            let q = device_unit_pair(st.args, c, k, i);
            assert(l.contains(q) && stands_for(w, st.names, q, p));
        }
        if listed(w, st.names, l, p) {
            let q = choose|q: (int, ItemKey)| #[trigger]
                l.contains(q) && stands_for(w, st.names, q, p);
            let i = choose|i: int|
                0 <= i < c.rows_per_page && q == #[trigger] device_unit_pair(st.args, c, k, i);
            lemma_unit_number(w, st, k, i);
            assert(unit_pair(record_header(st), u, k, i, p));
        }
    }
}

/// **What the record left, its plan's exit facts speak of, and they speak of nothing else.**
pub proof fn lemma_restore_leaves(
    w: PlanStore,
    st: PlanInvocation,
    k: CopyAt,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
)
    requires
        restores_whole_unit(record_header(st), unit_store(w), k, rec) && st.args.base.contains_key(
            w.kind.cells.layout.pool,
        ),
        (w.kind.ends)(st.plan as int) == device_unit_place(w.kind.cells, k) && (w.kind.leaves)(
            st.plan as int,
        ) == device_unit_list(w.kind.cells, k),
    ensures
        leaves_are(w, st, rec, spoils),
{
    let l = device_unit_list(w.kind.cells, k)(invocation_exit(st), st.args);
    lemma_restored_unit_listed(w, st, k, rec, invocation_exit(st));
    assert(numbers_there(st.args, w.kind.cells, k)) by {
        reveal(restores_whole_unit);
        reveal(unit_named);
        reveal(numbers_there);
    }
    assert forall|p: CellStep| #[trigger] listed(w, st.names, l, p) implies pair_valid_at_end(
        rec,
        spoils,
        p,
    ) by {
        assert(p.0.store == w.store) by {
            reveal(listed);
        }
        assert(rec.leaves(p));
        reveal(pair_valid_at_end);
    }
    reveal(leaves_are);
}

/// **The record's events store only into cells that it left something in.**
proof fn lemma_restore_writes_only_its_cells(
    w: PlanStore,
    st: PlanInvocation,
    k: CopyAt,
    rec: InvocationCellAccess,
    spoils: OverwriteRule,
)
    requires
        restores_whole_unit(record_header(st), unit_store(w), k, rec) && (w.kind.stores)(
            st.plan as int,
        ) == device_unit_cells(w.kind.cells, k.device_unit),
    ensures
        writes_only_spoiled_cells(w, st, rec, spoils),
{
    let u = unit_store(w);
    assert forall|a: int, e: int, v: int|
        #![trigger st.units[a].events[e], cell_overwritten(rec, spoils, cell_of(w, v))]
        0 <= a < st.units.len() && 0 <= e < st.units[a].events.len() && is_number(w, v) && (
        w.kind.stores)(st.plan as int)(st.units[a].events[e].m0, st.args).contains(
            v,
        ) implies cell_overwritten(rec, spoils, cell_of(w, v)) by {
        let i = choose|i: int|
            0 <= i < w.kind.cells.rows_per_page && v == #[trigger] device_unit_cell(
                st.args,
                w.kind.cells,
                k.device_unit,
                i,
            );
        let p = (
            unit_cell_at(record_header(st), u, k, i),
            st.names[unit_key(record_header(st), k, i)],
        );
        reveal(restores_whole_unit);
        lemma_unit_number(w, st, k, i);
        assert(unit_pair(record_header(st), u, k, i, p));
        assert(rec.leaves(p) && p.0 == cell_of(w, v));
        lemma_own_cell_overwritten(rec, spoils, p);
    }
    reveal(writes_only_spoiled_cells);
}

/// **What later readers of the store need of a record that brought a unit back**: what the record
/// left is what its plan says, and every cell outside that unit is as before. `m`: the record's
/// number, and what the store's history has of it. `by`: the store as the plans see it, and the
/// record's numbers.
pub proof fn lemma_unit_left(
    dx: DeploymentData,
    r: Run,
    m: (int, InvocationCellAccess),
    by: (PlanStore, CopyAt),
    spoils: OverwriteRule,
    args: Args,
)
    requires
        0 <= m.0 < r.invocations.len() && invocation_physical(dx.den(), r.invocations[m.0]),
        restores_whole_unit(record_header(r.invocations[m.0]), unit_store(by.0), by.1, m.1),
        (by.0.kind.ends)(r.invocations[m.0].plan as int) == device_unit_place(by.0.kind.cells, by.1)
            && (by.0.kind.leaves)(r.invocations[m.0].plan as int) == device_unit_list(
            by.0.kind.cells,
            by.1,
        ),
        (by.0.kind.stores)(r.invocations[m.0].plan as int) == device_unit_cells(
            by.0.kind.cells,
            by.1.device_unit,
        ) && stores_listed(
            dx.den(),
            r.invocations[m.0].plan,
            by.0.kind.cells,
            device_unit_cells(by.0.kind.cells, by.1.device_unit),
        ),
        store_placed(by.0, r.invocations[m.0], args) && store_inside(
            dx.den(),
            by.0,
            r.invocations[m.0],
        ),
    ensures
        leaves_are(by.0, r.invocations[m.0], m.1, spoils),
        record_spares_other_cells(r, m.0, m.1, spoils, places_of(by.0, args)),
{
    let ((m, rec), (w, k)) = (m, by);
    let st = r.invocations[m];
    assert(0 < w.kind.cells.rows_per_page) by {
        reveal(restores_whole_unit);
        reveal(unit_named);
    }
    assert(st.args.base.contains_key(w.kind.cells.layout.pool)) by {
        reveal(store_placed);
    }
    lemma_restore_leaves(w, st, k, rec, spoils);
    lemma_restore_writes_only_its_cells(w, st, k, rec, spoils);
    lemma_not_overwritten_kept(dx, r, m, w, rec, spoils, args);
}

// ---------------------------------------------------------------- Records that lie
/// Planted: **a cell of the unit is left out.**
pub proof fn lemma_cell_left_out_refused(
    st: InvocationHeader,
    u: UnitStore,
    k: CopyAt,
    rec: InvocationCellAccess,
    i: int,
)
    requires
        0 <= i < u.cells && !rec.leaves((unit_cell_at(st, u, k, i), st.names[unit_key(st, k, i)])),
    ensures
        !restores_whole_unit(st, u, k, rec),
{
    reveal(restores_whole_unit);
    let p = (unit_cell_at(st, u, k, i), st.names[unit_key(st, k, i)]);
    assert(unit_pair(st, u, k, i, p));
}

/// Planted: **a cell of another unit is written too**, whatever step it is said to hold: the
/// neighbour's, or that of a row that the record also stores.
pub proof fn lemma_other_unit_refused(
    st: InvocationHeader,
    u: UnitStore,
    k: CopyAt,
    rec: InvocationCellAccess,
    p: CellStep,
)
    requires
        rec.leaves(p) && p.0.store == u.store && p.0.unit != number_at(st, k.device_unit),
    ensures
        !restores_whole_unit(st, u, k, rec),
{
    reveal(restores_whole_unit);
    assert(forall|i: int| !#[trigger] unit_pair(st, u, k, i, p));
}

/// Planted: **the steps stand one cell further on**: a cell of the unit holds the step that the
/// record names in the next one, and the two are not one step.
pub proof fn lemma_shifted_refused(
    st: InvocationHeader,
    u: UnitStore,
    k: CopyAt,
    rec: InvocationCellAccess,
    i: int,
)
    requires
        0 <= i < u.cells && rec.leaves(
            (unit_cell_at(st, u, k, i), st.names[unit_key(st, k, i + 1)]),
        ),
        st.names[unit_key(st, k, i + 1)] != st.names[unit_key(st, k, i)],
    ensures
        !restores_whole_unit(st, u, k, rec),
{
    let p = (unit_cell_at(st, u, k, i), st.names[unit_key(st, k, i + 1)]);
    assert forall|j: int| !#[trigger] unit_pair(st, u, k, j, p) by {
        if unit_pair(st, u, k, j, p) {
            assert(unit_cell_at(st, u, k, j).cell == j);
        }
    }
    reveal(restores_whole_unit);
}

/// An honest record passes: it leaves each cell of the unit with the step that it names there.
pub proof fn lemma_honest_passes(st: InvocationHeader, u: UnitStore, k: CopyAt)
    requires
        unit_named(st, u, k),
    ensures
        restores_whole_unit(
            st,
            u,
            k,
            one_run(
                ISet::empty(),
                ISet::new(|p: CellStep| exists|i: int| #[trigger] unit_pair(st, u, k, i, p)),
            ),
        ),
{
    lemma_one_run(
        ISet::empty(),
        ISet::new(|p: CellStep| exists|i: int| #[trigger] unit_pair(st, u, k, i, p)),
    );
    reveal(restores_whole_unit);
}

} // verus!
