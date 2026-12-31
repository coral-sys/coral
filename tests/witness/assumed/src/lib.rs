//! **The ten assumptions that the claim makes of a run, and what they ask first**, written once for
//! the witnesses. It names no run. The first nine are the lines of `execution_assumptions`, the
//! tenth is `kernel_assumption`'s: `lemma_as_the_claim_says`. That `conditions` has all that they
//! ask first: `lemma_conditions_suffice`.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "every function is a spec or a proof, so a plain build uses none of the types and imports"
    )
)]
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::ContractId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_buffers_have_one_use;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::physical_safety::entry_facts_hold_below;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// What the assumptions ask before they promise anything. `declared`: the pairs of a plan and a
/// contract that are declared.
pub open spec fn conditions(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    declared: ISet<(nat, ContractId)>,
) -> bool {
    &&& contracts_declared(d, declared) && engine_duties(d, r)
    &&& entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int)
        && unordered_ops_apart_before(d, past_run(d, r), r.trace.ops.len() as int)
    &&& host_buffers_have_one_use(d) && host_entries_own(d, r) && host_works_in_views(d, r, ran)
}

/// The ten assumptions.
pub open spec fn assumptions(
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& device_trace_wf_ok(d, r) && device_ran_logged_calls(d, r) && device_respects_waits(d, r)
        && completion_reports_truthful(d, r) && device_safe(d, r) && device_trace_logged(d, r)
    &&& host_thread_logged(d, r, ran) && host_memory_truthful(d, r, ran)
    &&& kept_slots_truthful(d, r, ran)
    &&& device_ok(sem, d, r)
}

/// **They are the claim's own**: of a trace whose units all run declared contracts, the claim
/// assumes just these.
pub proof fn lemma_as_the_claim_says(t: SessionTrace, r: Run)
    requires
        contracts_declared(t.opened.d, t.opened.declared),
    ensures
        assumptions(t.opened.sem, t.opened.d, r, t.world.ran) <==> execution_assumptions(t, r)
            && kernel_assumption(t, r),
{
}

/// What the assumptions say at the end of the trace, with no condition in front.
pub open spec fn said_bare(
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    let (p, n) = (past_run(d, r), r.trace.ops.len() as int);
    // `device_trace_wf_ok`
    &&& unfinished_in_parts(d, r) && back_to_back(
        d,
        r,
    )
    // `device_ran_logged_calls`
    &&& forall|i: int, dev: DeviceId| #[trigger]
        part_before(d, r, i, dev, n) && !op_on_host(d, r.trace.ops[i]) ==> staged_op_ok(
            r.trace.ops[i],
        )
    &&& forall|i: int, dev: DeviceId|
        0 <= i < n && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(dev) && !is_host(
            d.devices,
            dev,
        ) ==> exists|k: int| #[trigger]
            logged(r.logs, dev, k, op_ref(r.trace.ops[i])) && entry_ran(
                d,
                r,
                dev,
                k,
                r.trace.ops[i],
            )
        // `device_respects_waits`
    &&& device_waits_ran(d, r)
    // `completion_reports_truthful`
    &&& forall|dev: DeviceId, k: int, e: EventRef, x: DeviceId| #[trigger]
        knew_done(r, dev, k, e, x) && !is_host(d.devices, x) ==> exists|i: int|
            0 <= i < n && op_ref(#[trigger] r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(x)
            // `device_safe`
    &&& forall|i: int, dev: DeviceId| #[trigger]
        part_before(d, r, i, dev, n) && !op_engine_built(d, r.trace.ops[i]) ==> op_event_ok(
            d,
            part_run(d, p, i, dev),
            i,
        )
        // `device_trace_logged`
    &&& forall|i: int, i2: int|
        0 <= i < i2 < n ==> op_ref(#[trigger] r.trace.ops[i]) != op_ref(
            #[trigger] r.trace.ops[i2],
        )
    // `host_thread_logged`, `host_memory_truthful`
    &&& host_order_ok(d, r) && host_waits_ran(d, r)
    &&& host_back_to_back(d, r)
    // `kept_slots_truthful`
    &&& forall|i: int, i0: int, dev: DeviceId, k: int, k0: int|
        #![trigger part_before(d, r, i, dev, n), kept_from(d, r, dev, (k, op_ref(r.trace.ops[i])), (k0, op_ref(r.trace.ops[i0])))]
        part_before(d, r, i, dev, n) && 0 <= i0 < i && kept_upload(
            d,
            r,
            dev,
            k,
            op_ref(r.trace.ops[i]),
        ) && kept_from(d, r, dev, (k, op_ref(r.trace.ops[i])), (k0, op_ref(r.trace.ops[i0])))
            ==> sent_what_was_left(
            r.logs[dev][k],
            p.trace.ops[i0].event.m1,
        )
    // `device_ok`
    &&& kernel_units_ok(sem, d, r)
}

/// **`conditions` has all that the assumptions ask first**: with it each says what it says. A
/// condition that the core adds in front of one of them, and that is not in `conditions`, fails
/// this proof.
pub proof fn lemma_conditions_suffice(
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    declared: ISet<(nat, ContractId)>,
)
    requires
        conditions(d, r, ran, declared) && assumptions(sem, d, r, ran),
    ensures
        said_bare(sem, d, r, ran),
{
    let (p, n) = (past_run(d, r), r.trace.ops.len() as int);
    assert(forall|i: int, dev: DeviceId| #[trigger]
        part_before(d, r, i, dev, n) && !op_on_host(d, r.trace.ops[i]) ==> staged_op_ok(
            r.trace.ops[i],
        ));
    assert(device_waits_ran(d, r) && unfinished_in_parts(d, r) && back_to_back(d, r)
        && kernel_units_ok(sem, d, r));
    assert(submissions_at_most_once(r) && submitted_launches_ok(d, r) && replays_match(d, r)
        && comm_ordered(d, r)) by {
        reveal(submission_prefix_rules);
    }
    assert(forall|i: int, i2: int|
        0 <= i < i2 < n ==> op_ref(#[trigger] r.trace.ops[i]) != op_ref(#[trigger] r.trace.ops[i2]))
        by {
        reveal(device_trace_logged);
    }
    assert(host_order_ok(d, r) && host_waits_ran(d, r)) by {
        reveal(host_thread_logged);
    }
    assert(host_back_to_back(d, r)) by {
        reveal(host_memory_truthful);
    }
    assert(forall|i: int, dev: DeviceId| #[trigger]
        part_before(d, r, i, dev, n) && !op_engine_built(d, r.trace.ops[i]) ==> op_event_ok(
            d,
            part_run(d, past_run(d, r), i, dev),
            i,
        )) by {
        reveal(device_safe);
    }
    assert forall|dev: DeviceId, k: int, e: EventRef, x: DeviceId| #[trigger]
        knew_done(r, dev, k, e, x) && !is_host(d.devices, x) implies exists|i: int|
        0 <= i < n && op_ref(#[trigger] r.trace.ops[i]) == e && !r.trace.ops[i].unfinished.contains(
            x,
        ) by {
        reveal(completion_reports_truthful);
    }
    assert forall|i: int, i0: int, dev: DeviceId, k: int, k0: int|
        #![trigger part_before(d, r, i, dev, n), kept_from(d, r, dev, (k, op_ref(r.trace.ops[i])), (k0, op_ref(r.trace.ops[i0])))]
        part_before(d, r, i, dev, n) && 0 <= i0 < i && kept_upload(
            d,
            r,
            dev,
            k,
            op_ref(r.trace.ops[i]),
        ) && kept_from(
            d,
            r,
            dev,
            (k, op_ref(r.trace.ops[i])),
            (k0, op_ref(r.trace.ops[i0])),
        ) implies sent_what_was_left(r.logs[dev][k], p.trace.ops[i0].event.m1) by {
        reveal(kept_slots_truthful);
    }
}

} // verus!
