//! **What is known of an upload out of a host cache slot** (`upload_fit::is_restore_upload`). An
//! earlier record's copy out of the GPU filled the slot, and no host code did, so `uploads_filled`
//! says nothing of it.
//!
//! `lemma_restore_upload_entry` gives the upload's log entry, which holds its staged bytes, and
//! that the upload copies out of a kept source.
//!
//! `lemma_offload_that_filled_slot` finds, from the logs alone, the readback that filled exactly
//! that slot, with nothing written there since (`kept_from`).
//!
//! `lemma_restore_uploads_send_offloaded_bytes` applies the trusted premise `kept_slots_truthful`,
//! whose conditions it requires: the staged bytes are those that the readback left
//! (`restore_uploads_send_offloaded_bytes`). `lemma_session_restore_uploads_send_offloaded_bytes`
//! gives the same for the session's run.
#[cfg(verus_keep_ghost)]
use crate::session::host_work_facts::{host_works_fit, lemma_works_in_views, host_work_physical_facts};
#[cfg(verus_keep_ghost)]
use crate::session::opened::first_entry_stored;
#[cfg(verus_keep_ghost)]
use crate::session::producer::{
    lemma_duties_met, lemma_runs_physical, open_physical, plans_accepted, ran_physical,
};
#[cfg(verus_keep_ghost)]
use crate::session::rules::uploads_staged::no_kept_source;
#[cfg(verus_keep_ghost)]
use crate::session::session_run::{session_runs, SessionParts};
#[cfg(verus_keep_ghost)]
use crate::session::slot_order::upload_entry;
#[cfg(verus_keep_ghost)]
use crate::session::upload_fit::is_restore_upload;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{host_entries_own, kept_slots_truthful, HostWorkEntry};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, BufferId, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{host_buffers_have_one_use, kept_source};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::{part_before, past_run};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::lemma_unordered_ops_apart_before;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// **Each upload out of a host cache slot sent what the readback that filled the slot left there**,
/// read on that readback's own past. The logs cannot show this: a GPU that did something else could
/// have the very same logs. So it comes from a trusted premise about the driver, once the premise's
/// conditions hold (`lemma_restore_uploads_send_offloaded_bytes`).
#[verifier::opaque]
pub open spec fn restore_uploads_send_offloaded_bytes(d: Deployment, r: Run) -> bool {
    forall|i: int, i0: int, dev: DeviceId, k: int, k0: int|
        0 <= i < r.trace.ops.len() && 0 <= i0 < i && kept_upload(
            d,
            r,
            dev,
            k,
            op_ref(r.trace.ops[i]),
        ) && #[trigger] kept_from(
            d,
            r,
            dev,
            (k, op_ref(r.trace.ops[i])),
            (k0, op_ref(r.trace.ops[i0])),
        ) ==> sent_what_was_left(r.logs[dev][k], past_run(d, r).trace.ops[i0].event.m1)
}

/// `restore_uploads_send_offloaded_bytes`, from the trusted premise `kept_slots_truthful` read at
/// the end of the trace.
pub proof fn lemma_restore_uploads_send_offloaded_bytes(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
)
    requires
        kept_slots_truthful(d, r, ran),
        engine_duties(d, r) && contracts_apart(d, past_run(d, r)) && host_buffers_have_one_use(d)
            && host_entries_own(d, r) && host_works_fit(d, r, ran),
        entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int),
    ensures
        restore_uploads_send_offloaded_bytes(d, r),
{
    lemma_works_in_views(d, r, ran);
    lemma_submission_prefix_rules(d, r);
    reveal(restore_uploads_send_offloaded_bytes);
    lemma_unordered_ops_apart_before(d, past_run(d, r));
    reveal(kept_slots_truthful);
    let len = r.trace.ops.len() as int;
    assert forall|i: int, i0: int, dev: DeviceId, k: int, k0: int|
        0 <= i < len && 0 <= i0 < i && kept_upload(d, r, dev, k, op_ref(r.trace.ops[i]))
            && #[trigger] kept_from(
            d,
            r,
            dev,
            (k, op_ref(r.trace.ops[i])),
            (k0, op_ref(r.trace.ops[i0])),
        ) implies sent_what_was_left(r.logs[dev][k], past_run(d, r).trace.ops[i0].event.m1) by {
        assert(part_before(d, r, i, dev, len)) by {
            reveal(kept_upload);
            reveal(entry_has);
            assert(r.logs[dev][k] is Op);
        }
    }
}

/// **`restore_uploads_send_offloaded_bytes` for the session's run**, under the premises of physical
/// safety (`lemma_runs_physical`).
pub proof fn lemma_session_restore_uploads_send_offloaded_bytes<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        plans_accepted(h.opened.1.raw, pe),
        k < r.invocations.len(),
        first_entry_stored(d, r),
        session_runs(h, pe, d, r),
        ran_physical(h, d, r),
        open_physical(h, d, r, k),
    ensures
        restore_uploads_send_offloaded_bytes(d, r),
{
    let ran = h.sides.ran();
    lemma_runs_physical(h, pe, d, r, k);
    assert(host_buffers_have_one_use(d)) by {
        reveal(open_physical);
        lemma_duties_met(h, pe, d, r, k);
    }
    assert(kept_slots_truthful(d, r, ran)) by {
        reveal(ran_physical);
    }
    assert(host_works_fit(d, r, ran)) by {
        reveal(open_physical);
        reveal(host_work_physical_facts);
    }
    lemma_restore_uploads_send_offloaded_bytes(d, r, ran);
}

/// **The log entry of an upload out of a host cache slot.** The entry that its device ran holds the
/// op's staged bytes, so it is an upload, and it copies out of a kept source.
pub(in crate::session) proof fn lemma_restore_upload_entry(d: Deployment, r: Run, i: int) -> (u: (
    DeviceId,
    int,
))
    requires
        submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
            && device_ran_logged_calls(d, r),
        0 <= i < r.trace.ops.len(),
        invocation_shape_ok(d, r.invocations[r.trace.ops[i].step as int]),
        r.trace.ops[i].staged is Some && !op_on_host(d, r.trace.ops[i]),
        is_restore_upload(d, r, i),
    ensures
        upload_entry(r, i, u) && r.logs[u.0][u.1] is Op && r.logs[u.0][u.1]->Op_staged
            == r.trace.ops[i].staged,
        kept_upload(d, r, u.0, u.1, op_ref(r.trace.ops[i])),
{
    let o = r.trace.ops[i];
    let e = op_ref(o);
    lemma_submission_prefix_rules(d, r);
    let st = r.invocations[o.step as int];
    let ev = contract_of(d, o.plan, o.unit as int).events[o.local as int];
    assert(invocation_args_ok(d, st));
    assert(o.plan == st.plan && st.plan < d.plans.len() && o.unit
        < d.plans[st.plan as int].units.len());
    assert(st.units[o.unit as int].events.len() == contract_of(
        d,
        st.plan,
        o.unit as int,
    ).events.len());
    assert(ev.launches.len() > 0) by {
        let q = o.plan as int;
        assert(contract_of(d, q as nat, o.unit as int).events[o.local as int] == ev);
    }
    let dev = ev.launches[0].device;
    assert(event_of(d, r, e) == ev && launched_on(ev, dev) && parts(d, r, e).contains(dev));
    assert(!is_host(d.devices, dev)) by {
        reveal(op_on_host);
    }
    let n = choose|n: int| #[trigger] logged(r.logs, dev, n, e) && entry_ran(d, r, dev, n, o);
    reveal(entry_ran);
    assert(r.logs[dev][n] is Op && r.logs[dev][n]->Op_at == e && r.logs[dev][n]->Op_staged
        == o.staged);
    assert(is_event(d, r, e) && is_upload(d, r, e));
    assert(kept_upload(d, r, dev, n, e)) by {
        reveal(no_kept_source);
        let b = choose|b: BufferId| #[trigger]
            kept_source(d, st.plan, b) && event_touches(
                contract_of(d, st.plan, e.unit as int).events[e.local as int],
                b,
            );
        assert(kept_source(d, r.invocations[e.step as int].plan, b) && event_touches(
            event_of(d, r, e),
            b,
        ));
        reveal(kept_upload);
    }
    (dev, n)
}

/// **The readback that filled a slot comes before the upload in the trace.** The upload's call held
/// the end of the readback, or of a later copy on the same stream, and whatever a call had seen end
/// had run before it (`completion_reports_truthful`).
pub(in crate::session) proof fn lemma_filled_first(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    at: (int, int),
    from: (int, int),
)
    requires
        submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d),
        completion_reports_truthful(d, r) && device_trace_linearizes_hb(d, r) && !is_host(
            d.devices,
            dev,
        ),
        0 <= at.1 < r.trace.ops.len() && 0 <= from.1 < r.trace.ops.len(),
        logged(r.logs, dev, at.0, op_ref(r.trace.ops[at.1])),
        kept_from(
            d,
            r,
            dev,
            (at.0, op_ref(r.trace.ops[at.1])),
            (from.0, op_ref(r.trace.ops[from.1])),
        ),
    ensures
        from.1 < at.1,
{
    let (k, i, i0) = (at.0, at.1, from.1);
    let e0 = op_ref(r.trace.ops[i0]);
    assert(knew_or_later(d, r, dev, k, e0, dev)) by {
        reveal(kept_from);
    }
    reveal(completion_reports_truthful);
    if !knew_done(r, dev, k, e0, dev) {
        reveal(knew_or_later);
        let (n, n1, e1) = choose|n: int, n1: int, e1: EventRef|
            n < n1 && #[trigger] logged(r.logs, dev, n, e0) && #[trigger] logged(
                r.logs,
                dev,
                n1,
                e1,
            ) && entry_stream(r.logs[dev][n]) is Some && entry_stream(r.logs[dev][n1])
                == entry_stream(r.logs[dev][n]) && #[trigger] knew_done(r, dev, k, e1, dev);
        let i1 = choose|i1: int|
            0 <= i1 < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i1]) == e1
                && !r.trace.ops[i1].unfinished.contains(dev);
        let p = (e0, op_ref(r.trace.ops[i1]));
        let (a, b): (Part, Part) = ((p.0, dev), (p.1, dev));
        assert(waits_for(r.logs, a, b)) by {
            reveal(waits_for);
            reveal(wait_kind);
            reveal(stream_wait);
            assert(logged(r.logs, a.1, n, a.0) && logged(r.logs, b.1, n1, b.0) && entry_stream(
                r.logs[a.1][n],
            ) == entry_stream(r.logs[a.1][n1]));
            assert(stream_wait(r.logs, a, b));
        }
        assert(run_fences(r).contains(p)) by {
            reveal(run_fences);
            reveal(submitted_waits);
            assert(waits_for(r.logs, (p.0, dev), (p.1, dev)));
        }
        assert(hb_edge(d, run_fences(r), r.trace.ops[i0], r.trace.ops[i1]));
        reveal(device_trace_linearizes_hb);
    }
}

/// **The readback that filled the slot of an upload**: an event of an earlier occurrence, which
/// writes exactly the bytes of the slot.
pub(in crate::session) proof fn lemma_offload_that_filled_slot(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    n: int,
    e: EventRef,
) -> (from: (int, EventRef))
    requires
        submission_prefix_rules(d, r),
        kept_upload(d, r, dev, n, e),
    ensures
        kept_from(d, r, dev, (n, e), from),
        is_event(d, r, from.1) && ref_lt(from.1, e) && event_write_bytes(d, r, from.1)
            == host_bytes(d, r, e),
        forall|x: Addr| #[trigger] host_bytes(d, r, e).contains(x) ==> is_host(d.devices, x.device),
{
    assert(kept_uploads_ok(d, r)) by {
        reveal(submission_prefix_rules);
    }
    reveal(kept_uploads_ok);
    let from = choose|from: (int, EventRef)| #[trigger] kept_from(d, r, dev, (n, e), from);
    assert(filled_by(d, r, dev, (n, e), from)) by {
        reveal(kept_from);
    }
    reveal(filled_by);
    reveal(is_readback);
    reveal(host_bytes);
    from
}

} // verus!
