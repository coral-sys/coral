//! **An upload covers only bytes that its event writes**
//! (`coral_backend_compiled_model::keeps_events::uploads_stay_in_writes`): the engine staged
//! exactly the bytes that the event writes, one of its duties, and the copy of a checked plan
//! writes at the same place at every memory. Nothing here comes from an assumption about a device.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::keeps_events::uploads_stay_in_writes;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::fixed::lemma_peer_writes_fixed;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::views_write_bytes;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Each upload of the history is of an event whose launch names a peer: only a copy's event is
/// uploaded.
#[verifier::opaque]
pub open spec fn uploads_name_a_peer(h: History) -> bool {
    forall|i: int|
        0 <= i < h.acts.len() && (#[trigger] h.acts[i]).work is Upload
            ==> h.acts[i].event.launches[0].peer is Some
}

/// **Every upload of the history stays in what its event writes.** `x`: the plans, whose copies the
/// check passed.
pub proof fn lemma_uploads_stay(x: DeploymentData, r: Run, h: History, dev: DeviceId)
    requires
        copies_ok(x),
        plans_have_contracts(x.den()),
        tells(x.den(), r, h),
        one_queue(x.den(), r, dev),
        log_notes_calls(x.den(), r, h, dev),
        uploads_name_a_peer(h),
        // The engine's duty (`submission_prefix_rules`).
        uploads_staged(x.den(), r),
    ensures
        uploads_stay_in_writes(h),
{
    reveal(uploads_stay_in_writes);
    assert forall|i: int|
        0 <= i < h.acts.len() && ended(#[trigger] h.acts[i])
            && h.acts[i].work is Upload implies stays_in_writes(h.acts[i]) by {
        lemma_upload_stays(x, r, h, dev, i);
    }
}

/// The staged bytes of an upload are those that its event writes, at the memory that its invocation
/// tells.
proof fn lemma_staged_at(d: Deployment, r: Run, h: History, dev: DeviceId, i: int)
    requires
        tells(d, r, h),
        one_queue(d, r, dev),
        log_notes_calls(d, r, h, dev),
        uploads_staged(d, r),
        0 <= i < h.acts.len(),
        h.acts[i].work is Upload,
    ensures
        ranges(run_of_act(h.acts[i]).given()) == event_write_bytes(d, r, h.acts[i].at),
        act_named(d, r, h.acts[i]),
{
    let a = h.acts[i];
    assert(act_named(d, r, a)) by {
        reveal(tells);
    }
    assert(parts(d, r, a.at).contains(dev)) by {
        reveal(act_named);
        reveal(one_queue);
        let y = a.event.launches[0].device;
        assert(parts(d, r, a.at).contains(y));
    }
    let n = choose|n: int| #[trigger]
        logged(r.logs, dev, n, a.at) && entry_ran(d, r, dev, n, op_of(h, i));
    assert(logged(r.logs, dev, n, a.at) && entry_ran(d, r, dev, n, op_of(h, i))) by {
        reveal(log_notes_calls);
    }
    reveal(entry_ran);
    reveal(uploads_staged);
    reveal(act_named);
    let l = a.work->Upload_0;
    assert(r.logs[dev][n] matches Submission::Op { at, staged, .. } && at == a.at && staged == Some(
        mem_of(seq![l]),
    ));
    assert(run_of_act(a).given() =~= seq![l]);
    assert(ranges(seq![l]) =~= mem_of(seq![l]).bytes.dom());
}

/// One upload.
proof fn lemma_upload_stays(x: DeploymentData, r: Run, h: History, dev: DeviceId, i: int)
    requires
        copies_ok(x),
        plans_have_contracts(x.den()),
        tells(x.den(), r, h),
        one_queue(x.den(), r, dev),
        log_notes_calls(x.den(), r, h, dev),
        uploads_name_a_peer(h),
        uploads_staged(x.den(), r),
        0 <= i < h.acts.len(),
        h.acts[i].work is Upload,
    ensures
        stays_in_writes(h.acts[i]),
{
    let d = x.den();
    let a = h.acts[i];
    lemma_staged_at(d, r, h, dev, i);
    reveal(act_named);
    reveal(stays_in_writes);
    reveal(event_write_bytes);
    assert(a.event.launches[0].peer is Some) by {
        reveal(uploads_name_a_peer);
    }
    let (k, u, j) = (a.at.step as int, a.at.unit as int, a.at.local as int);
    let id = plan_unit(d, a.plan, u).contract;
    let m1 = r.invocations[k].units[u].events[j].m0;
    assert(d.contracts.contains_key(id));
    assert(a.event == d.contracts[id].events[j]);
    assert(event_write_bytes(d, r, a.at) =~= views_write_bytes(m1, a.args, a.event.writes));
    assert forall|m: Mem|
        ranges(run_of_act(a).given()).subset_of(
            #[trigger] views_write_bytes(m, a.args, a.event.writes),
        ) by {
        lemma_peer_writes_fixed(x, id, (j, 0), a.args, (m, m1));
    }
}

} // verus!
