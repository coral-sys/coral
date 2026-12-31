//! **The read-back copies all that the host reads** (`readback_covers`): the last unit that stores
//! into the rows an exit fact states is a copy between devices, and one of its outputs is read as
//! the fact's view says. So the range that the copy's call names, which is the slot the host reads,
//! holds every byte of the view at any arguments (`lemma_slot_has_view`): the session checks no
//! length while it serves. And it is exactly the block that the read's contract names
//! (`lemma_slot_is_block`).
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::{
    copies_ok,
    meets::named::{lemma_unit_output_named, lemma_unit_writes_named},
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::lemma_contract_den;
use coral_plan_devices::host_reads::check_same_reads;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_reads::{
    copies_block, lemma_copied_bytes, plain_block, same_reads, view_word_free,
};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{received, SlotWord};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Unit `w` of plan `q` is a copy between devices (its one launch names a peer), and one of its
/// outputs is read as view `v` says. So the range the copy's call names holds every byte the view
/// reads (`lemma_slot_has_view`).
#[verifier::opaque]
pub open spec fn readback_covers(d: Deployment, q: nat, w: int, v: View) -> bool {
    let k = contract_of(d, q, w);
    &&& k.events.len() == 1 && k.events[0].launches.len() == 1
        && k.events[0].launches[0].peer is Some
    &&& exists|o: int| 0 <= o < k.outputs.len() && same_reads(#[trigger] k.outputs[o].view, v)
}

/// Unit `w`'s contract is the one its data names.
proof fn lemma_unit_contract(d: DeploymentData, q: int, w: int)
    requires
        0 <= q < d.plans@.len(),
        0 <= w < d.plans@[q].units@.len(),
        d.plans@[q].units@[w].contract.0 < d.contracts@.len(),
    ensures
        contract_of(d.den(), q as nat, w)
            == d.contracts@[d.plans@[q].units@[w].contract.0 as int].den(),
{
    reveal(PlanData::den);
}

/// Whether the copy of unit `w` covers all that view `v` reads.
pub(crate) fn check_readback_covers(
    d: &DeploymentData,
    q: usize,
    w: usize,
    v: &ViewData,
    steps: &mut u64,
) -> (r: bool)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        w < d.plans@[q as int].units@.len(),
    ensures
        r ==> readback_covers(d.den(), q as nat, w as int, v.den()),
{
    let c = d.plans[q].units[w].contract.0;
    if c >= d.contracts.len() as u64 {
        return false;
    }
    let k = &d.contracts[c as usize];
    proof {
        lemma_unit_contract(*d, q as int, w as int);
    }
    if k.events.len() != 1 || k.events[0].launches.len() != 1
        || k.events[0].launches[0].peer.is_none() {
        return false;
    }
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            contract_of(d.den(), q as nat, w as int) == k.den(),
            k.events@.len() == 1 && k.events@[0].launches@.len() == 1
                && k.events@[0].launches@[0].peer is Some,
        decreases k.outputs@.len() - o,
    {
        if check_same_reads(&k.outputs[o].view, v, steps) {
            proof {
                reveal(readback_covers);
                lemma_contract_den(*k);
                lemma_event_den(k.events@[0]);
                lemma_launch_den(k.events@[0].launches@[0]);
                reveal(OutputData::den);
                let kd = contract_of(d.den(), q as nat, w as int);
                assert(kd.outputs[o as int].view == k.outputs@[o as int].view.den());
            }
            return true;
        }
        o += 1;
    }
    false
}

/// **The slot holds every byte the exit fact's view reads**: `to` is the range that the read-back's
/// call names at the record's arguments (its destination pointer and its length word), and the slot
/// is that range. `u` is the plan and the read-back.
pub proof fn lemma_slot_has_view(
    d: DeploymentData,
    u: (int, int),
    v: View,
    args: Args,
    m: Mem,
    to: (Addr, int),
)
    requires
        copies_ok(d),
        input_bounds_ok(d),
        0 <= u.0 < d.plans@.len(),
        0 <= u.1 < d.plans@[u.0].units@.len(),
        args_ok(d.den(), u.0 as nat, args),
        readback_covers(d.den(), u.0 as nat, u.1, v),
        view_word_free(v),
        ({
            let words = received(
                contract_of(d.den(), u.0 as nat, u.1).events[0].launches[0],
                args,
                m,
            );
            words[0] is Ptr && words[0]->Ptr_0 is Some && words[1] == SlotWord::Ptr(Some(to.0))
                && words[2] == SlotWord::Scalar(Some(to.1), 8)
        }),
        0 <= to.1,
    ensures
        view_footprint(m, args, v).subset_of(byte_range(to.0, to.1 as nat)),
{
    reveal(readback_covers);
    let k = contract_of(d.den(), u.0 as nat, u.1);
    let o = choose|o: int| 0 <= o < k.outputs.len() && same_reads(#[trigger] k.outputs[o].view, v);
    lemma_unit_output_named(d, u, args, m, o, to);
    assert forall|x: Addr| #[trigger] view_footprint(m, args, v).contains(x) implies view_footprint(
        m,
        args,
        k.outputs[o].view,
    ).contains(x) by {
        reveal(view_word_free);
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
        assert(cells_bytes(m, args, pt, k.outputs[o].view.cells).contains(x));
    }
}

/// **The slot is the block the host reads**: `to` is the range that the read-back's call names at
/// the record's arguments, as in `lemma_slot_has_view`, and the slot is that range; `r` is the
/// block that the read's contract names, which the read-back wrote (`host_read_unit` has both). So
/// the host reads inside what its contract says, however few of the plan's rows are live. `u` is
/// the plan, the read-back and the read.
pub proof fn lemma_slot_is_block(
    d: DeploymentData,
    u: (int, int, int),
    r: View,
    args: Args,
    m: Mem,
    to: (Addr, int),
)
    requires
        copies_ok(d),
        input_bounds_ok(d),
        0 <= u.0 < d.plans@.len(),
        0 <= u.1 < d.plans@[u.0].units@.len(),
        copies_block(d.den(), u.0 as nat, u.1, u.2, r),
        plain_block(r),
        ({
            let words = received(
                contract_of(d.den(), u.0 as nat, u.1).events[0].launches[0],
                args,
                m,
            );
            words[0] is Ptr && words[0]->Ptr_0 is Some && words[1] == SlotWord::Ptr(Some(to.0))
                && words[2] == SlotWord::Scalar(Some(to.1), 8)
        }),
        0 <= to.1,
    ensures
        view_footprint(m, args, r) == byte_range(to.0, to.1 as nat),
{
    assert(contract_of(d.den(), u.0 as nat, u.1).events.len() == 1 && contract_of(
        d.den(),
        u.0 as nat,
        u.1,
    ).events[0].launches.len() == 1 && contract_of(
        d.den(),
        u.0 as nat,
        u.1,
    ).events[0].launches[0].peer is Some) by {
        reveal(copies_block);
    }
    lemma_unit_writes_named(d, (u.0, u.1), args, m, to);
    lemma_copied_bytes(d.den(), u.0 as nat, u.1, u.2, r, args, m);
}

} // verus!
