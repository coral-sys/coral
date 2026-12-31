//! The premises that read only the invocations carry to the cut: its invocations are the first
//! `k + 1` of `r`'s, unchanged.
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Invocation `k2` of the cut is invocation `k2` of `r`, for every invocation the cut keeps.
proof fn lemma_cut_step(r: Run, k: nat, k2: int)
    requires
        k < r.invocations.len(),
        0 <= k2 <= k,
    ensures
        cut(r, k).invocations.len() == k + 1,
        cut(r, k).invocations[k2] == r.invocations[k2],
{
    lemma_cut_parts(r, k);
}

/// The first invocation's integer entry facts hold of the cut: its first invocation is `r`'s.
proof fn lemma_cut_startup(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        startup_ints_ok(d, r),
    ensures
        startup_ints_ok(d, cut(r, k)),
{
    lemma_cut_step(r, k, 0);
}

/// Every invocation of the cut is dynamically valid, and no byte has two names across them: they
/// are invocations of `r`.
proof fn lemma_cut_args(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        invocations_args_ok(d, r),
    ensures
        invocations_args_ok(d, cut(r, k)),
{
    let c = cut(r, k);
    lemma_cut_step(r, k, 0);
    assert forall|k2: int| 0 <= k2 < c.invocations.len() implies invocation_args_ok(
        d,
        #[trigger] c.invocations[k2],
    ) by {
        lemma_cut_step(r, k, k2);
    }
    reveal(addresses_apart);
    assert forall|k2: int, k3: int, b: BufferId, b2: BufferId, x: Addr, y: Addr|
        0 <= k2 < c.invocations.len() && 0 <= k3 < c.invocations.len() && #[trigger] buffer_bytes(
            c.invocations[k2].args,
            d.plans[c.invocations[k2].plan as int].frame,
            b,
        ).contains(x) && #[trigger] buffer_bytes(
            c.invocations[k3].args,
            d.plans[c.invocations[k3].plan as int].frame,
            b2,
        ).contains(y) && x.device != y.device && x.device.0 < d.devices.len() && y.device.0
            < d.devices.len() && d.devices[x.device.0 as int].node
            == d.devices[y.device.0 as int].node implies x.offset != y.offset by {
        lemma_cut_step(r, k, k2);
        lemma_cut_step(r, k, k3);
    }
    reveal(buffers_aligned_in_allocations);
    assert forall|k2: int| 0 <= k2 < c.invocations.len() implies bases_aligned(
        #[trigger] c.invocations[k2].args,
        d.plans[c.invocations[k2].plan as int].frame,
        d.devices,
    ) by {
        lemma_cut_step(r, k, k2);
    }
    assert forall|k2: int, b: BufferId|
        0 <= k2 < c.invocations.len() && #[trigger] is_placed_device_buffer(d, c, k2, b) implies {
        let f = d.plans[c.invocations[k2].plan as int].frame;
        let args = c.invocations[k2].args;
        let (a, e) = buffer_span(args, f, f.buffers[b])->Some_0;
        in_one_allocation(
            c,
            args.base[b].device,
            args.base[b].offset,
            args.base[b].offset + (e - a),
        )
    } by {
        lemma_cut_step(r, k, k2);
        lemma_cut_parts(r, k);
        assert(is_placed_device_buffer(d, r, k2, b));
        let f = d.plans[r.invocations[k2].plan as int].frame;
        let args = r.invocations[k2].args;
        let (a, e) = buffer_span(args, f, f.buffers[b])->Some_0;
        let (dev, lo, hi) = (
            args.base[b].device,
            args.base[b].offset,
            args.base[b].offset + (e - a),
        );
        assert(in_one_allocation(r, dev, lo, hi));
        reveal(in_one_allocation);
        let g = choose|g: int|
            0 <= g < r.given.len() && #[trigger] r.given[g].0 == dev && r.given[g].1 <= lo && hi
                <= r.given[g].1 + r.given[g].2;
        assert(c.given[g] == r.given[g]);
    }
}

/// A carry between two invocations the cut keeps reads only invocations between them, all kept
/// unchanged.
proof fn lemma_cut_carried(d: Deployment, r: Run, k: nat, j: int, y: int, k2: int, x: int)
    requires
        k < r.invocations.len(),
        0 <= j < k2 <= k,
        carried(d, r, j, y, k2, x),
    ensures
        carried(d, cut(r, k), j, y, k2, x),
{
    let c = cut(r, k);
    lemma_cut_step(r, k, j);
    lemma_cut_step(r, k, k2);
    let fp = footprint(
        invocation_exit(r.invocations[j]),
        r.invocations[j].args,
        exit_of(d, r, j)[y],
    );
    assert(protected(r, j, k2, fp));
    assert forall|k3: int, u: int, e: int|
        #![trigger c.invocations[k3].units[u].events[e]]
        j < k3 < k2 && 0 <= u < c.invocations[k3].units.len() && 0 <= e
            < c.invocations[k3].units[u].events.len() implies c.invocations[k3].units[u].events[e].stores.disjoint(
    fp) by {
        lemma_cut_step(r, k, k3);
        assert(r.invocations[k3].units[u].events[e] == c.invocations[k3].units[u].events[e]);
    }
    assert(protected(c, j, k2, fp));
}

/// Every non-`Stores` entry fact of a later invocation of the cut is carried from an earlier one's
/// exit fact, as in `r`.
proof fn lemma_cut_carry(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        int_carry_ok_through(d, r, k),
    ensures
        int_carry_ok(d, cut(r, k)),
{
    reveal(int_carry_ok_through);
    let c = cut(r, k);
    lemma_cut_step(r, k, 0);
    assert forall|k2: int, x: int|
        0 < k2 < c.invocations.len() && 0 <= x < entry_of(d, c, k2).len() && !((#[trigger] entry_of(
            d,
            c,
            k2,
        )[x]) is Stores) implies exists|j: int, y: int|
        0 <= j < k2 && 0 <= y < exit_of(d, c, j).len() && #[trigger] carried(d, c, j, y, k2, x) by {
        lemma_cut_step(r, k, k2);
        assert(entry_of(d, c, k2) == entry_of(d, r, k2));
        let (j, y) = choose|j: int, y: int|
            0 <= j < k2 && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(d, r, j, y, k2, x);
        lemma_cut_step(r, k, j);
        lemma_cut_carried(d, r, k, j, y, k2, x);
        assert(exit_of(d, c, j) == exit_of(d, r, j));
    }
}

/// **The first invocation's integer facts, the invocations' arguments and the carried facts hold of
/// the cut.**
pub proof fn lemma_cut_steps(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        startup_ints_ok(d, r),
        invocations_args_ok(d, r),
        int_carry_ok_through(d, r, k),
    ensures
        startup_ints_ok(d, cut(r, k)),
        invocations_args_ok(d, cut(r, k)),
        int_carry_ok(d, cut(r, k)),
{
    lemma_cut_startup(d, r, k);
    lemma_cut_args(d, r, k);
    lemma_cut_carry(d, r, k);
}

} // verus!
