//! **A record of an update plan takes one staging slot on a GPU that has a copy of the table, and
//! no outbox** (`lemma_one_slot`): every copy between devices in the plan is one of its uploads,
//! each to a GPU of its own, from the slot that the run fills.
#[cfg(verus_keep_ghost)]
use {
    super::counts::{update_within_run_slots, run_slot_count},
    crate::session::path::groups::{copies_slot, plan_slot_count, takes_slot},
    coral_plan_verifier::const_len::const_len,
    coral_runtime_table_checks::staged_facts::table_open::{
        contract_at, from_peer, run_copy, update_opened, uploads_listed, UpdatePlan,
    },
    coral_plan_verifier::staged_copy::{moves, staged_copy},
    coral_runtime_runner::runner::plan_events::{
        copy_on, event_data, lemma_copy_ends, lemma_event_parts, PlanOwner,
    },
    coral_plan_devices::copy::{
        copies_ok,
        peer_writes::{lemma_peer_one_event, lemma_peer_pointers, lemma_upload_off_host},
        upload_in,
    },
    coral_plan_ir::data::DeploymentData,
    coral_plan_ir::ids::BufferIx,
};
use vstd::prelude::*;

verus! {

/// If no two numbers below `n` pass a test, at most one passes.
proof fn lemma_one_passes(n: nat, of: spec_fn(int) -> bool)
    requires
        forall|a: int, b: int|
            0 <= a < n && 0 <= b < n && #[trigger] of(a) && #[trigger] of(b) ==> a == b,
    ensures
        Seq::new(n, |b: int| b).filter(of).len() <= 1,
        (forall|b: int| 0 <= b < n ==> !#[trigger] of(b)) ==> Seq::new(n, |b: int| b).filter(
            of,
        ).len() == 0,
    decreases n,
{
    reveal(Seq::filter);
    let s = Seq::new(n, |b: int| b);
    if n > 0 {
        let m = (n - 1) as nat;
        assert(s.drop_last() =~= Seq::new(m, |b: int| b));
        assert(s.last() == n - 1);
        lemma_one_passes(m, of);
        if of(n - 1) {
            assert forall|b: int| 0 <= b < m implies !#[trigger] of(b) by {}
        }
    }
}

/// **A buffer that takes a slot is the staging slot of the copy to that GPU.** So it is as long as
/// one run, and is never an outbox.
proof fn lemma_slot_of_copy(
    raw: DeploymentData,
    u: UpdatePlan,
    size: (int, int),
    key: (u64, int, bool),
    b: int,
) -> (c: int)
    requires
        update_opened(raw, u, size.0, size.1) && copies_ok(raw),
        forall|i: int|
            0 <= i < raw.plans@[u.plan as int].units@.len() ==> (
            #[trigger] raw.plans@[u.plan as int].units@[i]).contract.0 < raw.contracts@.len(),
        takes_slot(raw, u.plan as int, key.0, key.1, key.2, b) && 0 <= b <= u64::MAX,
    ensures
        !key.2 && key.1 == 4 * (size.1 * u.rows),
        0 <= c < u.copies@.len() && u.copies@[c].slot.0 == b,
        raw.plans@[u.plan as int].frame.allocs@[raw.plans@[u.plan as int].frame.buffers@[u.copies@[c].dst.0 as int].alloc as int].device
            == key.0,
{
    let ((x, n, back), (rows, width)) = (key, size);
    let (q, f) = (u.plan as int, raw.plans@[u.plan as int].frame);
    reveal(update_opened);
    reveal(takes_slot);
    let (i, j) = choose|i: int, j: int| #[trigger] copies_slot(raw, q, x, b, back, i, j);
    lemma_event_parts(raw, q, i, j, PlanOwner::Device(0));
    let e = event_data(raw, q, i, j);
    lemma_copy_ends(raw, q, i, j, x, b as u64, back);
    lemma_peer_one_event(raw, raw.plans@[q].units@[i].contract.0 as int, j, 0);
    lemma_peer_pointers(raw, q, i);
    lemma_upload_off_host(raw, q, i);
    let k = contract_at(raw, q, i);
    assert(e == k.events@[0]);
    assert(from_peer(k)) by {
        reveal(from_peer);
        assert(k.events@[j].launches@[0].peer is Some);
    }
    let c = choose|c: int| 0 <= c < u.copies@.len() && (#[trigger] u.copies@[c]).upload == i;
    assert(0 <= c < u.copies@.len() && u.copies@[c].upload == i) by {
        reveal(uploads_listed);
    }
    let at = u.copies@[c];
    assert(run_copy(raw, q, at, u.first, 4 * (width * u.rows), 4 * (width * rows)));
    reveal(run_copy);
    reveal(staged_copy);
    assert(e.reads@[0].cells@[0].buffer.0 == at.slot.0 && e.writes@[0].cells@[0].buffer.0
        == at.dst.0) by {
        reveal(moves);
    }
    let l = e.launches@[0];
    let on = |b: BufferIx| f.allocs@[f.buffers@[b.0 as int].alloc as int].device;
    assert(!(raw.devices@[on(at.dst) as int].kind is Host)
        && raw.devices@[l.peer->Some_0 as int].kind is Host && l.device == x);
    assert(on(at.dst) == x && Some(on(at.slot)) == l.peer);
    assert(!back);
    assert(b == at.slot.0);
    assert(const_len(f, b, 4 * (width * u.rows)));
    reveal(const_len);
    c
}

/// **`update_within_run_slots` holds for a plan that was opened as an update plan.**
pub(in crate::session::path) proof fn lemma_one_slot(
    raw: DeploymentData,
    u: UpdatePlan,
    size: (int, int),
)
    requires
        update_opened(raw, u, size.0, size.1) && copies_ok(raw),
        forall|i: int|
            0 <= i < raw.plans@[u.plan as int].units@.len() ==> (
            #[trigger] raw.plans@[u.plan as int].units@[i]).contract.0 < raw.contracts@.len(),
    ensures
        update_within_run_slots(raw, u, size.1),
{
    let q = u.plan as int;
    let bs = raw.plans@[q].frame.buffers@.len();
    assert(raw.plans@[q].frame.buffers.len() == bs);
    assert forall|x: u64, n: int, back: bool| #[trigger]
        plan_slot_count(raw, q, x, n, back) <= run_slot_count(size.1, u.rows as int, n, back) by {
        let of = |b: int| takes_slot(raw, q, x, n, back, b);
        assert forall|a: int, b: int|
            0 <= a < bs && 0 <= b < bs && #[trigger] of(a) && #[trigger] of(b) implies a == b by {
            let c = lemma_slot_of_copy(raw, u, size, (x, n, back), a);
            let e = lemma_slot_of_copy(raw, u, size, (x, n, back), b);
            reveal(update_opened);
            reveal(uploads_listed);
            if c < e {
                assert(u.copies@[c].dst.0 != u.copies@[e].dst.0);
            } else if e < c {
                assert(u.copies@[e].dst.0 != u.copies@[c].dst.0);
            }
        }
        lemma_one_passes(bs, of);
        if exists|b: int| 0 <= b < bs && #[trigger] of(b) {
            let b = choose|b: int| 0 <= b < bs && #[trigger] of(b);
            let c = lemma_slot_of_copy(raw, u, size, (x, n, back), b);
        }
    }
    reveal(update_within_run_slots);
}

} // verus!
