//! **A plan that leaves one unit of a store by its record's numbers** (`restores_unit`): what the
//! plans say of a kept value when one of them copies a page or a state back to the card.
//!
//! A plan that serves leaves what its tables name, cell by cell. A plan that copies back has no
//! table: a parameter of its record says which unit of the store it writes, another at which step
//! of the request the unit begins (`CopyAt`). It writes that unit whole and no other, and says at
//! its end that the value stands there. So such a plan has a part of its own in the kind of a kept
//! value (`with_restores`): where its record ends, what it leaves, and where it stores. Every other
//! plan's part stays as it was (`lemma_kept_with_restores`).
//!
//! Nothing here knows a page or a state. A page is a unit of several cells, a state a unit of one.
#[cfg(verus_keep_ghost)]
use crate::kept_cells::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_alike::cells_apart;
#[cfg(verus_keep_ghost)]
use crate::page_copies::{by_param, int_at, device_unit_list, device_unit_place};
use crate::page_copies::CopyAt;
#[cfg(verus_keep_ghost)]
use crate::kept_stated::same_buffers;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::{cached_position_bytes, PagedCacheLayout};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{data::*, ids::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Which plans restore a unit of the value, and by which of their record's numbers.
pub type RestoreBy = spec_fn(int) -> Option<CopyAt>;

/// **The cells of the record's unit**: where a plan that copies back stores.
// verus-lint: allow(no-new-open-spec): the list by its one cell
pub open spec fn device_unit_cells(c: PagedCacheLayout, device_unit: u64) -> CellList {
    |m: Mem, args: Args| ISet::new(|v: int| in_device_unit(args, c, device_unit, v))
}

/// Cell `v` is one of the unit's.
// verus-lint: allow(no-new-open-spec): one cell, which each reader of the list compares with
pub open spec fn in_device_unit(args: Args, c: PagedCacheLayout, device_unit: u64, v: int) -> bool {
    let r = v - device_unit_cell(args, c, device_unit, 0);
    0 <= r < c.rows_per_page && v == device_unit_cell(args, c, device_unit, r)
}

/// Cell `r` of the unit that parameter `device_unit` says.
// verus-lint: allow(no-new-open-spec): one number
pub open spec fn device_unit_cell(
    args: Args,
    c: PagedCacheLayout,
    device_unit: u64,
    r: int,
) -> int {
    c.rows_per_page * int_at(args, device_unit) + r
}

/// **What the plans say of a value that some of them restore**: the value's kind, but for those
/// plans' own parts.
// verus-lint: allow(no-new-open-spec): the kind with three fields by plan
pub open spec fn with_restores(kind: KeptKind, restores: RestoreBy) -> KeptKind {
    KeptKind {
        ends: |p: int| ends_with_restores(kind, restores(p), p),
        leaves: |p: int| leaves_with_restores(kind, restores(p), p),
        stores: |p: int| stores_with_restores(kind, restores(p), p),
        ..kind
    }
}

/// Where the record of plan `p` ends: at its numbers `k`, if it restores a unit.
// verus-lint: allow(no-new-open-spec): one of two places
pub open spec fn ends_with_restores(kind: KeptKind, k: Option<CopyAt>, p: int) -> RecordPlace {
    match k {
        Some(k) => device_unit_place(kind.cells, k),
        None => (kind.ends)(p),
    }
}

/// What it leaves then.
// verus-lint: allow(no-new-open-spec): one of two lists
pub open spec fn leaves_with_restores(kind: KeptKind, k: Option<CopyAt>, p: int) -> PairList {
    match k {
        Some(k) => device_unit_list(kind.cells, k),
        None => (kind.leaves)(p),
    }
}

/// And where it stores.
// verus-lint: allow(no-new-open-spec): one of two lists
pub open spec fn stores_with_restores(kind: KeptKind, k: Option<CopyAt>, p: int) -> CellList {
    match k {
        Some(k) => device_unit_cells(kind.cells, k.device_unit),
        None => (kind.stores)(p),
    }
}

/// **Plan `p` restores one unit of the value that entry fact `a` of plan `q` reads**, the one that
/// the numbers `k` of its record say: it has the buffer; it says at its end that the value stands
/// in that unit, whole and under the record's own names; and none of its events stores into another
/// cell.
#[verifier::opaque]
pub open spec fn restores_unit(
    d: DeploymentData,
    q: int,
    a: AssertData,
    c: PagedCacheLayout,
    p: int,
    k: CopyAt,
) -> bool {
    &&& same_buffers(d, q, p, a) && stores_listed(
        d.den(),
        p as nat,
        c,
        device_unit_cells(c, k.device_unit),
    )
    &&& exists|y: int| #[trigger] about(d, p, y, a, c)
    &&& forall|y: int| #[trigger]
        about(d, p, y, a, c) ==> speaks_of(
            d.plans@[p].exit@[y].den(),
            c,
            device_unit_place(c, k),
            device_unit_list(c, k),
        ) && states_cells(a.den(), d.plans@[p].exit@[y].den(), c)
}

/// Such a plan keeps the value, by its own part of the kind.
proof fn lemma_restored_kept(
    d: DeploymentData,
    q: int,
    a: AssertData,
    kind: KeptKind,
    restores: RestoreBy,
    p: int,
)
    requires
        restores(p) matches Some(k) && restores_unit(d, q, a, kind.cells, p, k),
    ensures
        kept_by(d, q, a, with_restores(kind, restores), p),
{
    let (c, k, w) = (kind.cells, restores(p)->Some_0, with_restores(kind, restores));
    assert(w.cells == c && (w.ends)(p) == device_unit_place(c, k) && (w.leaves)(p)
        == device_unit_list(c, k) && (w.stores)(p) == device_unit_cells(c, k.device_unit));
    reveal(restores_unit);
    let y = choose|y: int| #[trigger] about(d, p, y, a, c);
    lemma_one_fact_covers_all(d, p, a, w, y);
    assert forall|x: int| #[trigger] about(d, p, x, a, w.cells) implies speaks_within(
        d.plans@[p].exit@[x].den(),
        w.cells,
        (w.ends)(p),
        (w.leaves)(p),
    ) && states_cells(a.den(), d.plans@[p].exit@[x].den(), w.cells) by {
        reveal(speaks_of);
    }
    reveal(kept_by);
}

/// A plan that restores nothing keeps the value as before.
proof fn lemma_other_kept(
    d: DeploymentData,
    q: int,
    a: AssertData,
    kind: KeptKind,
    restores: RestoreBy,
    p: int,
)
    requires
        restores(p) is None && kept_by(d, q, a, kind, p),
    ensures
        kept_by(d, q, a, with_restores(kind, restores), p),
{
    let w = with_restores(kind, restores);
    assert(w.cells == kind.cells && (w.ends)(p) == (kind.ends)(p) && (w.leaves)(p) == (kind.leaves)(
        p,
    ) && (w.stores)(p) == (kind.stores)(p));
    reveal(kept_by);
    assert(each_cell_has_fact(d, p, a, w)) by {
        reveal(each_cell_has_fact);
    }
}

/// **So every plan keeps the value**, those that serve by their tables and those that copy back by
/// their record's numbers.
pub proof fn lemma_kept_with_restores(
    d: DeploymentData,
    q: int,
    a: AssertData,
    kind: KeptKind,
    restores: RestoreBy,
)
    requires
        speaks_of(a.den(), kind.cells, kind.starts, kind.reads),
        forall|p: int|
            0 <= p < d.plans@.len() ==> match #[trigger] restores(p) {
                Some(k) => restores_unit(d, q, a, kind.cells, p, k),
                None => kept_by(d, q, a, kind, p),
            },
    ensures
        kept_in_cells(d, q, a, with_restores(kind, restores)),
{
    let w = with_restores(kind, restores);
    assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] kept_by(d, q, a, w, p) by {
        match restores(p) {
            Some(k) => lemma_restored_kept(d, q, a, kind, restores, p),
            None => lemma_other_kept(d, q, a, kind, restores, p),
        }
    }
    reveal(kept_in_cells);
}

// ---------------------------------------------------------------- Where such a plan stores
/// Exit fact `e` speaks of buffer `b` and names its request by a parameter: it says a unit by the
/// record's numbers.
// verus-lint: allow(no-new-open-spec): the fact's name and its first cell's buffer, by which the plans are told apart
pub open spec fn number_in(e: AssertData, b: nat) -> bool {
    by_param(e) && (e matches AssertData::Stores { view, .. } && view.cells@.len() > 0
        && view.cells@[0].buffer.0 == b)
}

/// The last term of the fact's place is parameter `device_unit`, which says the unit.
// verus-lint: allow(no-new-open-spec): one term
pub open spec fn device_unit_is(e: AssertData, device_unit: u64) -> bool {
    e matches AssertData::Stores { view, .. } && view.cells@.len() > 0
        && view.cells@[0].offset.linear.terms@.len() > 0
        && view.cells@[0].offset.linear.terms@.last().1 == VarData::Param(ParamIx(device_unit))
}

/// **Plan `p` says by its record's numbers what it leaves in buffer `b`**: it restores a unit. A
/// plan that serves says it by its tables.
#[verifier::opaque]
pub open spec fn by_number(d: DeploymentData, p: int, b: nat) -> bool {
    exists|y: int| 0 <= y < d.plans@[p].exit@.len() && number_in(#[trigger] d.plans@[p].exit@[y], b)
}

/// All those facts say one unit, that of parameter `device_unit`.
#[verifier::opaque]
pub open spec fn one_device_unit(d: DeploymentData, p: int, b: nat, device_unit: u64) -> bool {
    forall|y: int|
        0 <= y < d.plans@[p].exit@.len() && number_in(#[trigger] d.plans@[p].exit@[y], b)
            ==> device_unit_is(d.plans@[p].exit@[y], device_unit)
}

/// **Plan `p` stores into the cells `c` of the unit that its record says, and that its facts speak
/// of, and nowhere else.**
#[verifier::opaque]
pub open spec fn stores_by_number(d: DeploymentData, p: int, c: PagedCacheLayout) -> bool {
    exists|device_unit: u64| #[trigger]
        one_device_unit(d, p, c.layout.pool.0, device_unit) && stores_listed(
            d.den(),
            p as nat,
            c,
            device_unit_cells(c, device_unit),
        )
}

/// A byte of unit `g` that lies in cell `v`: the cell is one of that unit's.
pub(crate) proof fn lemma_cell_of_unit(c: PagedCacheLayout, g: int, v: int, at: int)
    requires
        cells_apart(c),
        c.layout.page_bytes * g <= at < c.layout.page_bytes * g + c.layout.page_bytes,
        cell_start(c, v) <= at < cell_start(c, v) + c.layout.elements_per_row
            * c.layout.cell_type.width,
    ensures
        v == c.rows_per_page * g + v % c.rows_per_page && 0 <= v % c.rows_per_page
            < c.rows_per_page,
{
    let (u, r, pb) = (v / c.rows_per_page, v % c.rows_per_page, c.layout.page_bytes);
    assert(0 < c.rows_per_page && 0 <= c.base && 0 <= c.layout.row_bytes && c.base
        + c.layout.row_bytes * (c.rows_per_page - 1) + c.layout.elements_per_row
        * c.layout.cell_type.width <= pb) by {
        reveal(cells_apart);
        vstd::arithmetic::mul::lemma_mul_nonnegative(
            c.layout.elements_per_row,
            c.layout.cell_type.width as int,
        );
    }
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(v, c.rows_per_page);
    vstd::arithmetic::div_mod::lemma_mod_bound(v, c.rows_per_page);
    coral_math::index::lemma_scaled_least(
        c.layout.row_bytes,
        c.rows_per_page - 1,
        r,
        c.rows_per_page - 1,
    );
    vstd::arithmetic::mul::lemma_mul_nonnegative(c.layout.row_bytes, r);
    assert(pb * u <= at < pb * u + pb);
    vstd::arithmetic::mul::lemma_mul_is_commutative(pb, u);
    vstd::arithmetic::mul::lemma_mul_is_commutative(pb, g);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(at, pb, u, at - pb * u);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(at, pb, g, at - pb * g);
}

/// How far into the store's buffer a byte of cell `v` lies.
pub(crate) proof fn lemma_cached_position_byte(args: Args, c: PagedCacheLayout, v: int, y: Addr)
    requires
        cells_apart(c) && cached_position_bytes(args, c, v).contains(y),
    ensures
        cell_start(c, v) <= y.offset - args.base[c.layout.pool].offset < cell_start(c, v)
            + c.layout.elements_per_row * c.layout.cell_type.width,
{
    assert(0 <= c.layout.elements_per_row * c.layout.cell_type.width) by {
        reveal(cells_apart);
        vstd::arithmetic::mul::lemma_mul_nonnegative(
            c.layout.elements_per_row,
            c.layout.cell_type.width as int,
        );
    }
}

} // verus!
