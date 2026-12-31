//! **No other plan writes to the home of a block table** ([`check_table_ranges_unshared`]). The
//! checks of a plan are about the table's own buffer. A scratch buffer that the caller placed at
//! the table's home would destroy the page numbers that every request reads, so verified startup
//! checks the homes too. A buffer may lie there if nothing in its plan writes to it, including a
//! write past the end of a neighbouring buffer (`never_written`).
use super::refusal::PathRefused;
use crate::session::homes::kept::Ragged;
use crate::session::homes::AllocationRange;
use crate::session::opened_plans::PlanOpened;
use coral_plan_analysis::event_tiles::EventTiles;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::event_tiles::plans_listed;
use coral_plan_verifier::only_upload::check_never_written;
use coral_runtime_table_checks::staged_facts::table_open::UpdatePlan;
use coral_plan_ir::data::DeploymentData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::session::homes::allocation_ranges_disjoint,
    super::fresh::table_ranges_unshared,
    super::tables::{lemma_one_opened, tables_opened},
    crate::session::path::groups::{
        beside_updates, buffer_allocation, is_table, table_range_unshared_by_plan,
    },
    coral_runtime_table_checks::staged_facts::table_open,
    coral_plan_ir::bounds::input_bounds_ok,
    coral_plan_verifier::only_upload::never_written,
    coral_spec::execution::memory::BufferId,
};

verus! {

/// Plan `q` is neither the load plan nor one of the update plans.
pub(super) open spec fn beside(load: int, update: Seq<UpdatePlan>, q: int) -> bool {
    q != load && forall|x: int| 0 <= x < update.len() ==> (#[trigger] update[x]).plan != q
}

/// Buffer `b` of plan `q` does not overlap the home that plan `q2` has for buffer `t`, or nothing
/// in plan `q` writes to it.
#[verifier::opaque]
pub(super) open spec fn buffer_avoids_table(
    d: DeploymentData,
    homes: (Ragged<usize>, Seq<AllocationRange>),
    q: int,
    b: int,
    q2: int,
    t: int,
) -> bool {
    allocation_ranges_disjoint(
        buffer_allocation(d, homes, q, b),
        buffer_allocation(d, homes, q2, t),
    ) || never_written(d.den(), q as nat, BufferId(b as nat))
}

/// `buffer_avoids_table` for every buffer of every plan that is neither the load plan nor an update
/// plan, against buffer `t` of plan `q2`.
#[verifier::opaque]
pub(super) open spec fn table_range_unshared(
    d: DeploymentData,
    load: int,
    update: Seq<UpdatePlan>,
    homes: (Ragged<usize>, Seq<AllocationRange>),
    q2: int,
    t: int,
) -> bool {
    forall|q: int, b: int|
        0 <= q < d.plans@.len() && beside(load, update, q) && 0 <= b
            < d.plans@[q].frame.buffers@.len() ==> #[trigger] buffer_avoids_table(
            d,
            homes,
            q,
            b,
            q2,
            t,
        )
}

/// No other plan writes to any of the homes `checked`. For each of them, `for_table` has a plan and
/// the buffer of that plan at this home.
#[verifier::opaque]
spec fn checked_ranges_unshared(
    at: (DeploymentData, int, Seq<UpdatePlan>),
    homes: (Ragged<usize>, Seq<AllocationRange>),
    checked: Seq<usize>,
    for_table: Seq<(int, int)>,
) -> bool {
    checked.len() == for_table.len() && forall|i: int|
        0 <= i < checked.len() ==> (#[trigger] checked[i]) < homes.1.len()
            && homes.1[checked[i] as int] == buffer_allocation(
            at.0,
            homes,
            for_table[i].0,
            for_table[i].1,
        ) && table_range_unshared(at.0, at.1, at.2, homes, for_table[i].0, for_table[i].1)
}

/// **What holds for a home holds for each buffer at that home**, in any plan.
proof fn lemma_same_home(
    at: (DeploymentData, int, Seq<UpdatePlan>),
    homes: (Ragged<usize>, Seq<AllocationRange>),
    one: (int, int),
    other: (int, int),
)
    requires
        table_range_unshared(at.0, at.1, at.2, homes, one.0, one.1),
        buffer_allocation(at.0, homes, one.0, one.1) == buffer_allocation(
            at.0,
            homes,
            other.0,
            other.1,
        ),
    ensures
        table_range_unshared(at.0, at.1, at.2, homes, other.0, other.1),
{
    reveal(table_range_unshared);
    reveal(buffer_avoids_table);
    assert forall|q: int, b: int|
        0 <= q < at.0.plans@.len() && beside(at.1, at.2, q) && 0 <= b
            < at.0.plans@[q].frame.buffers@.len() implies #[trigger] buffer_avoids_table(
        at.0,
        homes,
        q,
        b,
        other.0,
        other.1,
    ) by {
        assert(buffer_avoids_table(at.0, homes, q, b, one.0, one.1));
    }
}

/// A buffer whose home was checked needs no check of its own.
proof fn lemma_checked_home(
    at: (DeploymentData, int, Seq<UpdatePlan>),
    homes: (Ragged<usize>, Seq<AllocationRange>),
    checked: Seq<usize>,
    for_table: Seq<(int, int)>,
    h: usize,
    other: (int, int),
)
    requires
        checked_ranges_unshared(at, homes, checked, for_table),
        exists|i: int| 0 <= i < checked.len() && #[trigger] checked[i] == h,
        homes.1[h as int] == buffer_allocation(at.0, homes, other.0, other.1),
    ensures
        table_range_unshared(at.0, at.1, at.2, homes, other.0, other.1),
{
    reveal(checked_ranges_unshared);
    let i = choose|i: int| 0 <= i < checked.len() && #[trigger] checked[i] == h;
    lemma_same_home(at, homes, for_table[i], other);
}

/// Whether home `h` is one of `checked`.
fn was_checked(checked: &[usize], h: usize) -> (r: bool)
    ensures
        r ==> exists|i: int| 0 <= i < checked@.len() && #[trigger] checked@[i] == h,
{
    let mut i: usize = 0;
    while i < checked.len()
        invariant
            i <= checked@.len(),
        decreases checked@.len() - i,
    {
        if checked[i] == h {
            assert(checked@[i as int] == h);
            return true;
        }
        i += 1;
    }
    false
}

/// The home of buffer `b` of plan `q`. `None`: the plan has no such buffer, or the buffer has no
/// home.
fn home_of(
    d: &DeploymentData,
    of: &Ragged<usize>,
    hs: &[AllocationRange],
    q: usize,
    b: usize,
) -> (r: Option<usize>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some(h) ==> h < hs@.len() && b < d.plans@[q as int].frame.buffers@.len()
            && hs@[h as int] == buffer_allocation(*d, (*of, hs@), q as int, b as int),
{
    let f = &d.plans[q].frame;
    if q >= of.rows() || b >= f.buffers.len() {
        return None;
    }
    let (a, row) = (f.buffers[b].alloc, of.row(q));
    if a >= row.len() as u64 || row[a as usize] >= hs.len() {
        return None;
    }
    Some(row[a as usize])
}

/// Whether `q` is one of this table's update plans.
fn is_update(update: &[UpdatePlan], q: usize) -> (r: bool)
    ensures
        r == exists|x: int| 0 <= x < update@.len() && (#[trigger] update@[x]).plan == q,
{
    let mut x: usize = 0;
    while x < update.len()
        invariant
            x <= update@.len(),
            forall|y: int| 0 <= y < x ==> (#[trigger] update@[y]).plan != q,
        decreases update@.len() - x,
    {
        if update[x].plan == q {
            return true;
        }
        x += 1;
    }
    false
}

/// Checks `table_range_unshared` for one buffer of a table, whose home is `hs[h]`. `but`: the load
/// plan and the table's update plans.
fn check_buffer_avoids_table(
    d: &DeploymentData,
    but: (usize, &[UpdatePlan]),
    homes: (&Ragged<usize>, &[AllocationRange]),
    h: usize,
    t: Ghost<(int, int)>,
    events: &[EventTiles],
    steps: &mut u64,
) -> (r: Result<(), PathRefused>)
    requires
        input_bounds_ok(*d),
        plans_listed(*d, events@),
        h < homes.1@.len() && homes.1@[h as int] == buffer_allocation(
            *d,
            (*homes.0, homes.1@),
            t@.0,
            t@.1,
        ),
    ensures
        r is Ok ==> table_range_unshared(
            *d,
            but.0 as int,
            but.1@,
            (*homes.0, homes.1@),
            t@.0,
            t@.1,
        ),
{
    let (load, update) = but;
    let (of, hs) = homes;
    let ghost all = (*of, hs@);
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && input_bounds_ok(*d) && all == (*of, hs@),
            plans_listed(*d, events@),
            h < hs@.len() && hs@[h as int] == buffer_allocation(*d, all, t@.0, t@.1),
            forall|q1: int, b: int|
                0 <= q1 < q && beside(load as int, update@, q1) && 0 <= b
                    < d.plans@[q1].frame.buffers@.len() ==> #[trigger] buffer_avoids_table(
                    *d,
                    all,
                    q1,
                    b,
                    t@.0,
                    t@.1,
                ),
        decreases d.plans@.len() - q,
    {
        if q != load && !is_update(update, q) {
            let n = d.plans[q].frame.buffers.len();
            let mut b: usize = 0;
            while b < n
                invariant
                    q < d.plans@.len() && n == d.plans@[q as int].frame.buffers@.len() && b <= n,
                    input_bounds_ok(*d) && all == (*of, hs@) && plans_listed(*d, events@),
                    h < hs@.len() && hs@[h as int] == buffer_allocation(*d, all, t@.0, t@.1),
                    forall|b1: int|
                        0 <= b1 < b ==> #[trigger] buffer_avoids_table(
                            *d,
                            all,
                            q as int,
                            b1,
                            t@.0,
                            t@.1,
                        ),
                decreases n - b,
            {
                let refused = PathRefused::TableRangeWritten { plan: q, buffer: b };
                let x = match home_of(d, of, hs, q, b) {
                    Some(x) => &hs[x],
                    None => return Err(refused),
                };
                let y = &hs[h];
                let apart = x.device != y.device || x.first as u128 + x.size as u128
                    <= y.first as u128 || y.first as u128 + y.size as u128 <= x.first as u128;
                // Only for a buffer that overlaps the table's home, since this looks at all events
                // of the plan.
                if !apart && !check_never_written(d, events, q, b, steps) {
                    return Err(refused);
                }
                assert(buffer_avoids_table(*d, all, q as int, b as int, t@.0, t@.1)) by {
                    reveal(buffer_avoids_table);
                }
                b += 1;
            }
        }
        q += 1;
    }
    proof {
        reveal(table_range_unshared);
    }
    Ok(())
}

/// **No other plan writes to the home of any GPU's block table**: `table_range_unshared` for each
/// of the table's buffers, in every plan that has it. The first update plan names all of these
/// buffers. Without an update plan there is nothing to check.
fn check_table_range_unshared(
    d: &DeploymentData,
    load: usize,
    update: &[UpdatePlan],
    of: &Ragged<usize>,
    hs: &[AllocationRange],
    events: &[EventTiles],
) -> (r: Result<(), PathRefused>)
    requires
        input_bounds_ok(*d),
        plans_listed(*d, events@),
    ensures
        r is Ok && update@.len() > 0 ==> forall|q2: int, c: int|
            0 <= q2 < d.plans@.len() && 0 <= c < update@[0].copies@.len()
                && update@[0].copies@[c].table.0 < d.plans@[q2].frame.buffers@.len()
                ==> #[trigger] table_range_unshared(
                *d,
                load as int,
                update@,
                (*of, hs@),
                q2,
                update@[0].copies@[c].table.0 as int,
            ),
{
    if update.is_empty() {
        return Ok(());
    }
    let ghost all = (*of, hs@);
    let mut steps: u64 = 0;
    let copies = &update[0].copies;
    // The table has the same home in every plan, and checking a home reads all plans, so each home
    // is checked once.
    let mut checked: Vec<usize> = Vec::new();
    let ghost mut for_table: Seq<(int, int)> = Seq::empty();
    let ghost at = (*d, load as int, update@);
    proof {
        reveal(checked_ranges_unshared);
    }
    let mut c: usize = 0;
    while c < copies.len()
        invariant
            at == (*d, load as int, update@) && checked_ranges_unshared(
                at,
                all,
                checked@,
                for_table,
            ),
            update@.len() > 0 && copies@ == update@[0].copies@ && c <= copies@.len()
                && input_bounds_ok(*d) && all == (*of, hs@) && plans_listed(*d, events@),
            forall|q2: int, c1: int|
                0 <= q2 < d.plans@.len() && 0 <= c1 < c && copies@[c1].table.0
                    < d.plans@[q2].frame.buffers@.len() ==> #[trigger] table_range_unshared(
                    *d,
                    load as int,
                    update@,
                    all,
                    q2,
                    copies@[c1].table.0 as int,
                ),
        decreases copies@.len() - c,
    {
        let t = copies[c].table.0;
        let mut q2: usize = 0;
        while q2 < d.plans.len()
            invariant
                q2 <= d.plans@.len() && input_bounds_ok(*d) && all == (*of, hs@) && plans_listed(
                    *d,
                    events@,
                ),
                at == (*d, load as int, update@) && checked_ranges_unshared(
                    at,
                    all,
                    checked@,
                    for_table,
                ),
                forall|q1: int|
                    0 <= q1 < q2 && t < d.plans@[q1].frame.buffers@.len()
                        ==> #[trigger] table_range_unshared(
                        *d,
                        load as int,
                        update@,
                        all,
                        q1,
                        t as int,
                    ),
            decreases d.plans@.len() - q2,
        {
            if t < d.plans[q2].frame.buffers.len() as u64 {
                let h = match home_of(d, of, hs, q2, t as usize) {
                    Some(h) => h,
                    None => return Err(
                        PathRefused::TableRangeWritten { plan: q2, buffer: t as usize },
                    ),
                };
                let ghost here = (q2 as int, t as int);
                if was_checked(checked.as_slice(), h) {
                    proof {
                        lemma_checked_home(at, all, checked@, for_table, h, here);
                    }
                } else {
                    check_buffer_avoids_table(
                        d,
                        (load, update),
                        (of, hs),
                        h,
                        Ghost(here),
                        events,
                        &mut steps,
                    )?;
                    checked.push(h);
                    proof {
                        reveal(checked_ranges_unshared);
                        for_table = for_table.push(here);
                    }
                }
            }
            q2 += 1;
        }
        c += 1;
    }
    Ok(())
}

/// The result of the check implies `groups::table_range_unshared_by_plan`, since the first update
/// plan names each GPU's table.
proof fn lemma_table_home(
    of: (DeploymentData, int, Option<(int, int)>),
    update: Seq<UpdatePlan>,
    homes: (Ragged<usize>, Seq<AllocationRange>),
)
    requires
        of.2 is Some ==> update.len() > 0,
        update.len() > 0 ==> forall|q2: int, c: int|
            0 <= q2 < of.0.plans@.len() && 0 <= c < update[0].copies@.len()
                && update[0].copies@[c].table.0 < of.0.plans@[q2].frame.buffers@.len()
                ==> #[trigger] table_range_unshared(
                of.0,
                of.1,
                update,
                homes,
                q2,
                update[0].copies@[c].table.0 as int,
            ),
    ensures
        table_range_unshared_by_plan(of, update, homes),
{
    reveal(table_range_unshared_by_plan);
    let ts = table_open::rows_of(update, of.2).buffers;
    assert forall|q: int, b: int, q2: int, t: int| #[trigger]
        beside_updates(of.0, of.1, update, q, b) && #[trigger] is_table(
            of.0,
            ts,
            q2,
            t,
        ) implies allocation_ranges_disjoint(
        buffer_allocation(of.0, homes, q, b),
        buffer_allocation(of.0, homes, q2, t),
    ) || never_written(of.0.den(), q as nat, BufferId(b as nat)) by {
        reveal(beside_updates);
        reveal(is_table);
        let c = choose|c: int| 0 <= c < ts.len() && (#[trigger] ts[c]).0 == t;
        assert(ts[c] == update[0].copies@[c].table);
        assert(table_range_unshared(
            of.0,
            of.1,
            update,
            homes,
            q2,
            update[0].copies@[c].table.0 as int,
        ));
        reveal(table_range_unshared);
        assert(buffer_avoids_table(of.0, homes, q, b, q2, t));
        reveal(buffer_avoids_table);
    }
}

/// **No other plan writes to the home of any block table** (`check_table_range_unshared` for each
/// table). For one table, the update plans of the other tables are among the plans that are
/// checked. `of_v`: the opened plans, and the shapes and pools of the tables.
pub(super) fn check_table_ranges_unshared<U>(
    d: &DeploymentData,
    load: usize,
    update: &Ragged<UpdatePlan>,
    of: &Ragged<usize>,
    hs: &[AllocationRange],
    of_v: Ghost<(Seq<PlanOpened<U>>, super::TableShapesAndPages)>,
    events: &[EventTiles],
) -> (r: Result<(), PathRefused>)
    requires
        plans_listed(*d, events@) && input_bounds_ok(*d) && tables_opened(
            *d,
            load as int,
            of_v@.0,
            *update,
            of_v@.1.0,
            of_v@.1.1,
        ),
    ensures
        r is Ok ==> table_ranges_unshared((*d, load as int), *update, of_v@.1.0, (*of, hs@)),
{
    let ghost (us, shapes) = (*update, of_v@.1.0);
    proof {
        reveal(tables_opened);
    }
    let mut t: usize = 0;
    while t < update.rows()
        invariant
            t <= update@.len() && us == *update && shapes == of_v@.1.0 && shapes.len()
                == update@.len() && input_bounds_ok(*d) && plans_listed(*d, events@),
            tables_opened(*d, load as int, of_v@.0, us, shapes, of_v@.1.1),
            forall|i: int|
                0 <= i < t ==> table_range_unshared_by_plan(
                    (*d, load as int, Some(#[trigger] shapes[i])),
                    us@[i],
                    (*of, hs@),
                ),
        decreases update@.len() - t,
    {
        check_table_range_unshared(d, load, update.row(t), of, hs, events)?;
        proof {
            lemma_one_opened(*d, load as int, of_v@.0, us, shapes, of_v@.1.1, t as int);
            lemma_table_home((*d, load as int, Some(shapes[t as int])), us@[t as int], (*of, hs@));
        }
        t += 1;
    }
    proof {
        reveal(table_ranges_unshared);
    }
    Ok(())
}

} // verus!
