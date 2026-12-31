//! **Every event stays within its buffers** (`events_within_buffers`, a clause of the core's
//! `plan_accesses_safe`): wherever an event's integer facts hold, its views are defined and every
//! byte they can touch is in the plan's buffers.
//!
//! The check is `contract_check` on every unit of every plan. That says more than that clause asks:
//! each access stays inside the buffer it names, not only inside the plan's buffers, and a buffer a
//! unit writes shares no storage with another buffer of the unit. The other two clauses, about
//! pairs of events, are `conflicts_ordered`.
use coral_plan_analysis::contract_check::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::inside::*;
use coral_plan_ir::refusal::*;
use coral_plan_analysis::view_own::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- From one view to the frame
/// A byte of a buffer of the frame is a byte of the frame.
proof fn lemma_buffer_in_frame(d: Deployment, q: nat, args: Args, b: BufferId, x: Addr)
    requires
        d.plans[q as int].frame.buffers.contains_key(b),
        buffer_bytes(args, d.plans[q as int].frame, b).contains(x),
    ensures
        frame_bytes(d, q, args).contains(x),
{
    reveal(frame_bytes);
}

/// A word byte of a term whose words are inside their tables.
proof fn lemma_words_in_frame(d: Deployment, q: nat, args: Args, pt: Point, a: Affine, x: Addr)
    requires
        words_own(args, d.plans[q as int].frame, pt, a),
        affine_reads(args, pt, a).contains(x),
    ensures
        frame_bytes(d, q, args).contains(x),
{
    reveal(words_own);
    reveal(affine_reads);
    let k = choose|k: int|
        0 <= k < a.words.len() && #[trigger] word_bytes(args, pt, a.words[k].1).contains(x);
    let w = a.words[k].1;
    assert(word_in(args, d.plans[q as int].frame, pt, w));
    lemma_buffer_in_frame(d, q, args, w.buffer, x);
}

/// The bytes a view reads through, and those it writes, are in the frame.
proof fn lemma_view_in_frame(d: Deployment, q: nat, args: Args, m: Mem, v: View)
    requires
        view_own(m, args, d.plans[q as int].frame, v),
    ensures
        view_footprint(m, args, v).subset_of(frame_bytes(d, q, args)),
        view_write_bytes(m, args, v).subset_of(frame_bytes(d, q, args)),
{
    reveal(view_own);
    let f = d.plans[q as int].frame;
    assert forall|x: Addr| view_footprint(m, args, v).contains(x) implies frame_bytes(
        d,
        q,
        args,
    ).contains(x) by {
        reveal(view_footprint);
        let pt = choose|pt: Point| #[trigger]
            in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
                || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
                args,
                pt,
                v.write_units,
            ).contains(x) || (guards_hold(m, args, pt, v.guards) && cells_bytes(
                m,
                args,
                pt,
                v.cells,
            ).contains(x)));
        if guards_reads(args, pt, v.guards).contains(x) {
            reveal(guards_reads);
            let k = choose|k: int|
                0 <= k < v.guards.len() && #[trigger] affine_reads(args, pt, v.guards[k]).contains(
                    x,
                );
            lemma_words_in_frame(d, q, args, pt, v.guards[k], x);
        } else if cells_reads(args, pt, v.cells).contains(x) {
            reveal(cells_reads);
            let k = choose|k: int|
                0 <= k < v.cells.len() && #[trigger] affine_reads(
                    args,
                    pt,
                    v.cells[k].offset,
                ).contains(x);
            lemma_words_in_frame(d, q, args, pt, v.cells[k].offset, x);
        } else if cells_reads(args, pt, v.write_units).contains(x) {
            reveal(cells_reads);
            let k = choose|k: int|
                0 <= k < v.write_units.len() && #[trigger] affine_reads(
                    args,
                    pt,
                    v.write_units[k].offset,
                ).contains(x);
            lemma_words_in_frame(d, q, args, pt, v.write_units[k].offset, x);
        } else {
            reveal(cells_bytes);
            let k = choose|k: int|
                0 <= k < v.cells.len() && #[trigger] cell_bytes(m, args, pt, v.cells[k]).contains(
                    x,
                );
            assert(cell_own(m, args, f, pt, v.cells[k]));
            lemma_buffer_in_frame(d, q, args, v.cells[k].buffer, x);
        }
    }
    assert forall|x: Addr| view_write_bytes(m, args, v).contains(x) implies frame_bytes(
        d,
        q,
        args,
    ).contains(x) by {
        reveal(view_write_bytes);
        let pt = choose|pt: Point| #[trigger]
            point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
        assert(in_box(args, pt, v.rank, v.bounds) && guards_hold(m, args, pt, v.guards));
        reveal(cells_bytes);
        let k = choose|k: int|
            0 <= k < v.write_units.len() && #[trigger] cell_bytes(
                m,
                args,
                pt,
                v.write_units[k],
            ).contains(x);
        assert(cell_own(m, args, f, pt, v.write_units[k]));
        lemma_buffer_in_frame(d, q, args, v.write_units[k].buffer, x);
    }
}

/// ... for every view of a list.
proof fn lemma_views_in_frame(d: Deployment, q: nat, args: Args, m: Mem, vs: Seq<View>)
    requires
        views_safe(m, args, d.plans[q as int].frame, vs),
    ensures
        views_footprint(m, args, vs).subset_of(frame_bytes(d, q, args)),
        views_write_bytes(m, args, vs).subset_of(frame_bytes(d, q, args)),
        views_defined(m, args, vs),
{
    reveal(views_safe);
    assert forall|x: Addr| views_footprint(m, args, vs).contains(x) implies frame_bytes(
        d,
        q,
        args,
    ).contains(x) by {
        reveal(views_footprint);
        let k = choose|k: int|
            0 <= k < vs.len() && #[trigger] view_footprint(m, args, vs[k]).contains(x);
        lemma_view_in_frame(d, q, args, m, vs[k]);
    }
    assert forall|x: Addr| views_write_bytes(m, args, vs).contains(x) implies frame_bytes(
        d,
        q,
        args,
    ).contains(x) by {
        reveal(views_write_bytes);
        let k = choose|k: int|
            0 <= k < vs.len() && #[trigger] view_write_bytes(m, args, vs[k]).contains(x);
        lemma_view_in_frame(d, q, args, m, vs[k]);
    }
    assert(views_defined(m, args, vs)) by {
        reveal(views_defined);
    }
}

/// **A safe contract keeps each of its events within its buffers.**
proof fn lemma_safe_c1(d: Deployment, q: nat, u: int, j: int, args: Args, m: Mem)
    requires
        0 <= u,
        contract_safe(d, q, u as nat),
        0 <= j < contract_of(d, q, u).events.len(),
        args_ok(d, q, args),
        ints_hold(contract_of(d, q, u).events[j].int_pre, m, args),
    ensures
        event_within_buffers(d, q, u, j, args, m),
{
    let e = contract_of(d, q, u).events[j];
    assert(event_safe(m, args, d.plans[q as int].frame, e)) by {
        reveal(contract_safe);
    }
    lemma_views_in_frame(d, q, args, m, e.reads);
    lemma_views_in_frame(d, q, args, m, e.writes);
    reveal(event_within_buffers);
}

/// Every contract of every plan is safe.
#[verifier::opaque]
pub open spec fn contracts_safe(d: Deployment) -> bool {
    forall|q: nat, u: nat|
        q < d.plans.len() && u < d.plans[q as int].units.len() ==> #[trigger] contract_safe(d, q, u)
}

/// **`events_within_buffers` from the check of each contract.**
pub proof fn lemma_c1_ok(d: Deployment)
    requires
        contracts_safe(d),
    ensures
        events_within_buffers(d),
{
    reveal(events_within_buffers);
    assert forall|q: nat, u: int, j: int, args: Args, m: Mem|
        #![trigger event_within_buffers(d, q, u, j, args, m)]
        0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len()
            && args_ok(d, q, args) && ints_hold(
            contract_of(d, q, u).events[j].int_pre,
            m,
            args,
        ) implies event_within_buffers(d, q, u, j, args, m) by {
        assert(q < d.plans.len()) by {
            reveal(args_ok);
        }
        assert(contract_safe(d, q, u as nat)) by {
            reveal(contracts_safe);
        }
        lemma_safe_c1(d, q, u, j, args, m);
    }
}

// ---------------------------------------------------------------- The check
/// **Every unit's contract, checked in its plan**: `events_within_buffers`, soundly. The refusal is
/// `check_contract`'s, with the plan and the unit. Its cost grows with the units and what their
/// contracts name.
pub fn check_accesses_in_frame(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> contracts_safe(d.den()) && events_within_buffers(d.den()),
{
    let ghost dd = d.den();
    let np = d.plans.len();
    let mut q: usize = 0;
    while q < np
        invariant
            q <= np <= d.plans@.len(),
            dd == d.den(),
            forall|x: nat, u: nat|
                x < q && u < d.plans@[x as int].units@.len() ==> #[trigger] contract_safe(dd, x, u),
        decreases np - q,
    {
        let us = &d.plans[q].units;
        let mut u: usize = 0;
        while u < us.len()
            invariant
                q < d.plans@.len(),
                *us == d.plans@[q as int].units,
                u <= us@.len(),
                dd == d.den(),
                forall|y: nat| y < u ==> #[trigger] contract_safe(dd, q as nat, y),
            decreases us@.len() - u,
        {
            check_contract(d, PlanIx(q as u64), UnitIx(u as u64), steps)?;
            u += 1;
        }
        q += 1;
    }
    proof {
        assert(contracts_safe(dd)) by {
            reveal(contracts_safe);
            assert forall|x: nat, u: nat|
                x < dd.plans.len() && u
                    < dd.plans[x as int].units.len() implies #[trigger] contract_safe(dd, x, u) by {
                assert(dd.plans[x as int] == d.plans@[x as int].den());
                assert(dd.plans[x as int].units.len() == d.plans@[x as int].units@.len()) by {
                    reveal(PlanData::den);
                }
            }
        }
        lemma_c1_ok(dd);
    }
    Ok(())
}

} // verus!
