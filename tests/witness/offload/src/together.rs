//! **All that the claim assumes of a run holds of one run in which a page goes to host memory and
//! comes back** (`lemma_one_page_out_and_back`), and none of what it says about the copies holds
//! for nothing.
#[cfg(verus_keep_ghost)]
use super::deploy::*;
#[cfg(verus_keep_ghost)]
use super::kept::*;
#[cfg(verus_keep_ghost)]
use super::order::*;
#[cfg(verus_keep_ghost)]
use super::rows::*;
#[cfg(verus_keep_ghost)]
use super::rules::*;
#[cfg(verus_keep_ghost)]
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::sealed::*;
#[cfg(verus_keep_ghost)]
use coral_witness_assumed::{assumptions, conditions};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::lemma_unordered_ops_apart_before;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::lemma_past_hb;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::physical_safety::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// What there is for them to speak of: record 3 sends back the slot that record 1 filled, and had
/// ended by the end of the trace; four pairs of calls are ordered by nothing.
pub open spec fn copies_beside_steps(d: Deployment, r: Run) -> bool {
    let p = past_run(d, r);
    &&& part_before(d, r, 3, card(), r.trace.ops.len() as int)
    &&& kept_upload(d, r, card(), 3, op_ref(r.trace.ops[3])) && kept_from(
        d,
        r,
        card(),
        (3, op_ref(r.trace.ops[3])),
        (1, op_ref(r.trace.ops[1])),
    )
    &&& ops_unordered(d, p, 1, 2) && ops_unordered(d, p, 2, 3) && ops_unordered(d, p, 2, 5)
        && ops_unordered(d, p, 4, 5)
}

/// **Record 4 reads what came back**: page B, which held 0 at first, and holds there the 7 that
/// record 0 had left in page A and record 1 in the slot. And record 5 fills the slot anew.
pub open spec fn page_read_again(r: Run) -> bool {
    let ops = r.trace.ops;
    &&& r.trace.mem0.bytes[place(0)] == 0 && r.trace.mem0.bytes[place(2)] == 0
    &&& ops[0].event.stores.contains(place(0)) && ops[0].event.m1.bytes[place(0)] == 7
    &&& ops[1].event.m1.bytes[place(1)] == 7
    &&& ops[3].event.stores.contains(place(2))
    &&& ops[4].event.loads.contains(place(2)) && ops[4].event.m0.bytes[place(2)] == 7
    &&& ops[1].event.stores.contains(place(1)) && ops[5].event.stores.contains(place(1))
}

/// **They hold together**, whatever is said of the host's own work (it has none here) and of the
/// operators.
pub proof fn lemma_one_page_out_and_back(sem: Sem, ran: IMap<(DeviceId, int), HostWorkEntry>)
    ensures
        conditions(offload(), page_run(), ran, declared()),
        assumptions(sem, offload(), page_run(), ran),
        copies_beside_steps(offload(), page_run()),
        page_read_again(page_run()),
{
    let (d, r) = (offload(), page_run());
    lemma_shape(0);
    lemma_declared();
    lemma_device_duties();
    lemma_facts();
    lemma_apart();
    lemma_unordered_ops_apart_before(d, past_run(d, r));
    lemma_one_use();
    lemma_device_rows();
    lemma_launch_row();
    lemma_order_rows();
    lemma_host_rows(ran);
    lemma_slot_row(ran);
    lemma_kernel_row(sem);
    lemma_beside();
    lemma_read_again();
}

proof fn lemma_beside()
    ensures
        copies_beside_steps(offload(), page_run()),
{
    let (d, r) = (offload(), page_run());
    lemma_shape(1);
    lemma_shape(3);
    lemma_ref(3);
    lemma_kept_upload();
    lemma_kept_from();
    assert forall|i: int, j: int| 0 <= i < j < 6 && !before(i, j) implies #[trigger] ops_unordered(
        d,
        past_run(d, r),
        i,
        j,
    ) by {
        lemma_past_hb(d, r, i, j);
        lemma_past_hb(d, r, j, i);
        lemma_hb_iff_ends_before(i, j);
        lemma_hb_iff_ends_before(j, i);
    }
}

proof fn lemma_read_again()
    ensures
        page_read_again(page_run()),
{
    lemma_places();
    lemma_shape(0);
    lemma_shape(1);
    lemma_shape(3);
    lemma_shape(4);
    lemma_shape(5);
    lemma_mem(0);
    lemma_mem(1);
    lemma_mem(2);
    lemma_mem(4);
    assert(byte(0).contains(place(0)) && byte(1).contains(place(1)) && byte(2).contains(place(2)));
}

} // verus!
