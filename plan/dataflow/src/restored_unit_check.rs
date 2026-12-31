//! **The checks of a plan that leaves one unit of a store by its record's numbers**
//! (`restored_unit`): which plans do (`device_unit_param_x`), and that each event of such a plan
//! writes no byte of the store or the record's unit, whole (`check_plan_stores_in_device_unit`:
//! `restored_unit::stores_listed` of `device_unit_cells`).
//!
//! A plan that copies back is a few copies by the driver, one block each. A plan that makes the
//! value of a request is a model's: its last kernel stores into the unit itself, element by
//! element. One rule takes both (`kept_values_writes`): the unit is the last term of the place, and
//! the other terms stay inside one unit.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use coral_plan_analysis::event_tiles::EventTiles;
#[cfg(verus_keep_ghost)]
use crate::restored_unit::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells::stores_listed;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_alike::cells_apart;
use crate::kept_cells_places::cached_positions_end;
#[cfg(verus_keep_ghost)]
use crate::kept_unit_kind::stores_in;
use crate::page_copies::by_param_x;
#[cfg(verus_keep_ghost)]
use crate::page_copies::by_param;
use crate::cache_writers::{check_writers, faulty_event, AsksWriters, EventAt, Writer};
#[cfg(verus_keep_ghost)]
use crate::cache_writers::{each_right, event_off_cache};
use crate::kept_values_writes::check_event_in_unit;
#[cfg(verus_keep_ghost)]
use crate::kept_values_writes::event_in_unit;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::cached_position_bytes;
use crate::kept_cache_writes::PagedCacheLayoutData;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_graph_ir::steps::*;
use coral_plan_analysis::lists::Tiles;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::reach_sound::den_ok;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Which plans
/// Whether some exit fact of plan `p` names its request by a parameter. Of a plan that serves none
/// does, and one look at each fact says so.
pub fn any_number_x(d: &DeploymentData, p: usize, steps: &mut u64) -> (r: bool)
    requires
        p < d.plans@.len(),
    ensures
        !r ==> forall|b: nat| !#[trigger] by_number(*d, p as int, b),
{
    let xs = &d.plans[p].exit;
    count(steps, xs.len() as u64);
    let mut y: usize = 0;
    while y < xs.len()
        invariant
            p < d.plans@.len() && *xs == d.plans@[p as int].exit && y <= xs@.len(),
            forall|i: int| 0 <= i < y ==> !by_param(#[trigger] xs@[i]),
        decreases xs@.len() - y,
    {
        if by_param_x(&xs[y]) {
            return true;
        }
        y += 1;
    }
    proof {
        reveal(by_number);
    }
    false
}

/// `number_in`, decided.
pub(crate) fn check_number_in(e: &AssertData, b: u64) -> (r: bool)
    ensures
        r == number_in(*e, b as nat),
{
    match e {
        AssertData::Stores { view, .. } => by_param_x(e) && !view.cells.is_empty()
            && view.cells[0].buffer.0 == b,
        _ => false,
    }
}

/// `by_number`, exactly.
pub(crate) fn check_by_number(d: &DeploymentData, p: usize, b: u64, steps: &mut u64) -> (r: bool)
    requires
        p < d.plans@.len(),
    ensures
        r == by_number(*d, p as int, b as nat),
{
    let xs = &d.plans[p].exit;
    count(steps, xs.len() as u64);
    let mut y: usize = 0;
    while y < xs.len()
        invariant
            p < d.plans@.len() && *xs == d.plans@[p as int].exit && y <= xs@.len(),
            forall|i: int| 0 <= i < y ==> !number_in(#[trigger] xs@[i], b as nat),
        decreases xs@.len() - y,
    {
        if check_number_in(&xs[y], b) {
            assert(by_number(*d, p as int, b as nat)) by {
                reveal(by_number);
                assert(number_in(d.plans@[p as int].exit@[y as int], b as nat));
            }
            return true;
        }
        y += 1;
    }
    proof {
        reveal(by_number);
    }
    false
}

/// The parameter that the last term of the fact's place is.
pub(crate) fn device_unit_of(e: &AssertData) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> device_unit_is(*e, n),
{
    let v = match e {
        AssertData::Stores { view, .. } => view,
        _ => return None,
    };
    if v.cells.is_empty() {
        return None;
    }
    let ts = &v.cells[0].offset.linear.terms;
    if ts.is_empty() {
        return None;
    }
    match ts[ts.len() - 1].1 {
        VarData::Param(p) => Some(p.0),
        _ => None,
    }
}

/// **The number by which plan `p` says which unit of buffer `b` it leaves**: `Some(None)`, it says
/// none there. `None`: its facts say it by no number, or by more than one.
pub fn device_unit_param_x(d: &DeploymentData, p: usize, b: u64, steps: &mut u64) -> (r: Option<
    Option<u64>,
>)
    requires
        p < d.plans@.len(),
    ensures
        r == Some(None::<u64>) ==> !by_number(*d, p as int, b as nat),
        r matches Some(Some(device_unit)) ==> by_number(*d, p as int, b as nat) && one_device_unit(
            *d,
            p as int,
            b as nat,
            device_unit,
        ),
{
    let xs = &d.plans[p].exit;
    count(steps, xs.len() as u64);
    let mut n: Option<u64> = None;
    let mut y: usize = 0;
    while y < xs.len()
        invariant
            p < d.plans@.len() && *xs == d.plans@[p as int].exit && y <= xs@.len(),
            n is None ==> forall|i: int| 0 <= i < y ==> !number_in(#[trigger] xs@[i], b as nat),
            n matches Some(k) ==> by_number(*d, p as int, b as nat) && forall|i: int|
                0 <= i < y && number_in(#[trigger] xs@[i], b as nat) ==> device_unit_is(xs@[i], k),
        decreases xs@.len() - y,
    {
        if check_number_in(&xs[y], b) {
            let k = device_unit_of(&xs[y])?;
            if let Some(m) = n {
                if m != k {
                    return None;
                }
            }
            n = Some(k);
            assert(by_number(*d, p as int, b as nat)) by {
                reveal(by_number);
                assert(number_in(d.plans@[p as int].exit@[y as int], b as nat));
            }
        }
        y += 1;
    }
    proof {
        reveal(by_number);
        reveal(one_device_unit);
    }
    Some(n)
}

// ---------------------------------------------------------------- What such a plan writes
/// The parameter that says the unit.
struct ByNumber(u64);

impl AsksWriters for ByNumber {
    closed spec fn right(
        &self,
        d: Deployment,
        p: int,
        o: (int, int),
        c: PagedCacheLayoutData,
        i: int,
    ) -> bool {
        event_in_unit(d, p as nat, contract_of(d, p as nat, o.0).events[o.1], c.den(), self.0)
    }

    closed spec fn has(&self, c: PagedCacheLayoutData, i: int) -> bool {
        cells_apart(c.den())
    }

    proof fn lemma_off(
        &self,
        d: Deployment,
        p: int,
        o: (int, int),
        c: PagedCacheLayoutData,
        i: int,
    ) {
        reveal(event_off_cache);
        reveal(stores_in);
        reveal(event_in_unit);
    }

    fn check(&self, d: &DeploymentData, w: &Writer<'_>, t: &Tiles, steps: &mut u64) -> (r: bool) {
        proof {
            reveal(Writer::is_there);
        }
        check_event_in_unit(d, w.plan, w.event, (w.cells, self.0), t, steps)
    }
}

/// **Every event of plan `p` stores into the unit of `c` that parameter `device_unit` says, or into
/// none.** `Err`: the event that does not, or `None` where the plan has not the buffer, or the
/// store's cells do not lie apart.
pub(crate) fn check_plan_stores_in_device_unit(
    d: &DeploymentData,
    p: usize,
    c: &PagedCacheLayoutData,
    device_unit: u64,
    lists: &EventTiles,
    steps: &mut u64,
) -> (r: Result<(), Option<EventAt>>)
    requires
        den_ok(*d, p as int) && c.wf() && lists.are_of(d.plans@[p as int], d.contracts@),
    ensures
        r is Ok ==> stores_listed(
            d.den(),
            p as nat,
            c.den(),
            device_unit_cells(c.den(), device_unit),
        ) && cells_apart(c.den()),
{
    proof {
        reveal(cells_apart);
    }
    if cached_positions_end(c).is_none() {
        return Err(None);
    }
    let (k, mut cs) = (ByNumber(device_unit), Vec::new());
    cs.push(c.again());
    assert(k.has(cs@[0], 0));
    if let Err(x) = check_writers(&k, d, p, &cs, lists, steps) {
        return Err(faulty_event(x));
    }
    proof {
        assert(each_right(k, d.den(), p as int, cs@[0], 0));
        lemma_units_listed(d.den(), p as int, cs@[0], device_unit);
    }
    Ok(())
}

/// The plan, from its events.
proof fn lemma_units_listed(d: Deployment, p: int, c: PagedCacheLayoutData, device_unit: u64)
    requires
        0 <= p && each_right(ByNumber(device_unit), d, p, c, 0),
    ensures
        stores_listed(d, p as nat, c.den(), device_unit_cells(c.den(), device_unit)),
{
    let k = ByNumber(device_unit);
    assert forall|u: int, j: int, args: Args, m: Mem, v: int, y: Addr|
        #![trigger contract_of(d, p as nat, u).events[j], cached_position_bytes(args, c.den(), v).contains(y), ints_hold(contract_of(d, p as nat, u).events[j].int_pre, m, args)]
        0 <= u < d.plans[p].units.len() && 0 <= j < contract_of(d, p as nat, u).events.len()
            && args_ok(d, p as nat, args) && ints_hold(
            contract_of(d, p as nat, u).events[j].int_pre,
            m,
            args,
        ) && 0 <= v && cached_position_bytes(args, c.den(), v).subset_of(
            buffer_bytes(args, d.plans[p].frame, c.den().layout.pool),
        ) && cached_position_bytes(args, c.den(), v).contains(y) && views_write_bytes(
            m,
            args,
            contract_of(d, p as nat, u).events[j].writes,
        ).contains(y) implies device_unit_cells(c.den(), device_unit)(m, args).contains(v) by {
        let e = contract_of(d, p as nat, u).events[j];
        assert(k.right(d, p, (u, j), c, 0)) by {
            reveal(each_right);
        }
        assert(stores_in(d, p as nat, e, c.den(), (m, args), v, y)) by {
            reveal(stores_in);
        }
        reveal(event_in_unit);
    }
    reveal(stores_listed);
}

} // verus!
