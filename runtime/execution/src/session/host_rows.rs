//! **Which host a host-built op runs on, and that every trace op is in its plan.** Both are used to
//! show `host_built_ok_through`.
//!
//! An op of a host-built unit has a part on a host (`lemma_host_ops_on_host`). A unit is host-built
//! if some launch of its contract is on a host. The startup check of the host units
//! (`open_host_units`, for every plan and every host) refuses a unit with launches on a host and
//! elsewhere (`MixedOwners`), and a unit with an event that has no launch. So such a unit runs on
//! that host alone, and every one of its events has a launch there. The form for the whole
//! deployment is `host_units_unmixed`. It follows once the host units of every plan are opened on
//! every host (the third clause of `host_units_ok`, for one plan and one host at a time).
//!
//! Every op of the live run is in its plan, and the ops of one record share its plan
//! (`lemma_device_trace_ops_wf_logged`, which gives `device_trace_ops_wf`). This follows from the
//! premise `device_trace_logged` and the submission rules, by `lemma_ops_in_plan_by_logs`. No
//! record needs to have finished.
//!
//! To avoid a circular argument, neither proof reads `unordered_invocations_disjoint`,
//! `host_built_physical_ok` or any op's integer precondition. They read only the trusted
//! assumptions, named clauses of the submission rules, and the opened host units.
#[cfg(verus_keep_ghost)]
use super::host_physical::host_ops_on_host;
#[cfg(verus_keep_ghost)]
use super::opened_ok::{lemma_opened_hosts, opened_ok, OpenCtx};
#[cfg(verus_keep_ghost)]
use super::opened_plans::OpenedPlans;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::{host_units_ok, on_host, on_device, HostUnits};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// Every unit of every plan with a launch on a host runs on that host alone. Startup shows it: it
/// opens the host units of every plan on every host (`open_host_units`), and `host_units_ok` says
/// it for that plan and host (a mixed unit is refused, `MixedOwners`).
#[verifier::opaque]
pub open spec fn host_units_unmixed(d: Deployment) -> bool {
    forall|p: nat, u: int, h: DeviceId|
        p < d.plans.len() && 0 <= u < d.plans[p as int].units.len() && is_host(d.devices, h)
            && #[trigger] on_device(d, p, u, h) ==> on_host(d, p, u, h)
}

/// The startup checks give `host_units_unmixed`: the host units of every plan on every host
/// were opened, each with `host_units_ok` (what `OpenedPlans` keeps of each plan in `plan_opened`,
/// over the hosts that `hosts_are` lists). `opened(p, i)` has the host units of plan `p` on
/// host number `i`.
pub proof fn lemma_host_units_unmixed<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    k: K,
    hosts: Seq<u64>,
    opened: spec_fn(int, int) -> HostUnits<K::Unit>,
)
    requires
        forall|h: DeviceId| #[trigger]
            is_host(d.devices, h) ==> exists|i: int| 0 <= i < hosts.len() && hosts[i] as nat == h.0,
        forall|p: int, i: int|
            0 <= p < d.plans.len() && 0 <= i < hosts.len() ==> (#[trigger] opened(
                p,
                i,
            )).deployment() == d && opened(p, i).plan() == p as nat && opened(p, i).host()
                == DeviceId(hosts[i] as nat) && host_units_ok::<B, K>(opened(p, i), k),
    ensures
        host_units_unmixed(d),
{
    reveal(host_units_unmixed);
    assert forall|p: nat, u: int, h: DeviceId|
        p < d.plans.len() && 0 <= u < d.plans[p as int].units.len() && is_host(d.devices, h)
            && #[trigger] on_device(d, p, u, h) implies on_host(d, p, u, h) by {
        let i = choose|i: int| 0 <= i < hosts.len() && hosts[i] as nat == h.0;
        let hu = opened(p as int, i);
        assert(hu.deployment() == d && hu.plan() == p && hu.host() == DeviceId(hosts[i] as nat));
        assert(hu.host() == h);
        assert(host_units_ok::<B, K>(hu, k));
        reveal(host_units_ok);
        let (d0, p0, h0) = (hu.deployment(), hu.plan(), hu.host());
        assert(d0 == d && p0 == p && h0 == h);
        assert(0 <= u < d0.plans[p0 as int].units.len());
        assert(on_device(d0, p0, u, h0));
        assert(on_host(d0, p0, u, h0));
    }
}

/// **`host_units_unmixed` from what the session keeps of its startup** (`opened_ok`: the host units
/// of every plan on every host, each with `host_units_ok`).
pub proof fn lemma_opened_unmixed<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
)
    requires
        opened_ok::<B, K>(o, c, k),
    ensures
        host_units_unmixed(c.deployment),
{
    lemma_opened_hosts::<B, K>(o, c, k);
    lemma_host_units_unmixed::<B, K>(
        c.deployment,
        k,
        o.spec_hosts(),
        |p: int, i: int| o.spec_plans()[p].spec_host_units()[i],
    );
}

/// **An op of a host-built unit has a part on a host** (`host_ops_on_host`).
pub proof fn lemma_host_ops_on_host(d: Deployment, r: Run)
    requires
        host_units_unmixed(d),
        device_trace_ops_wf(d, r.trace),
        ops_name_events(r),
    ensures
        host_ops_on_host(d, r),
{
    reveal(host_ops_on_host);
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && unit_host_built(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ) implies exists|h: DeviceId|
        is_host(d.devices, h) && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(h) by {
        let o = r.trace.ops[i];
        let c = contract_of(d, o.plan, o.unit as int);
        assert(op_in_plan(d, o));
        let (j, l) = choose|j: int, l: int|
            0 <= j < c.events.len() && 0 <= l < c.events[j].launches.len() && is_host(
                d.devices,
                (#[trigger] c.events[j].launches[l]).device,
            );
        let h = c.events[j].launches[l].device;
        assert(on_device(d, o.plan, o.unit as int, h)) by {
            reveal(on_device);
        }
        assert(on_host(d, o.plan, o.unit as int, h)) by {
            reveal(host_units_unmixed);
        }
        let ev = c.events[o.local as int];
        assert(ev.launches.len() > 0 && ev.launches[0].device == h) by {
            reveal(on_host);
        }
        assert(o.step < r.invocations.len() && o.plan == r.invocations[o.step as int].plan) by {
            reveal(ops_name_events);
        }
        assert(event_of(d, r, op_ref(o)) == ev);
        assert(launched_on(ev, h));
        assert(parts(d, r, op_ref(o)).contains(h));
    }
}

/// **Every op of the live run is in its plan, and the ops of one record share its plan**
/// (`device_trace_ops_wf`).
pub proof fn lemma_device_trace_ops_wf_logged(d: Deployment, r: Run)
    requires
        device_trace_logged(d, r),
        submission_prefix_rules(d, r),
    ensures
        device_trace_ops_wf(d, r.trace),
        ops_name_events(r),
{
    lemma_submission_prefix_rules(d, r);
    lemma_ops_in_plan_by_logs(d, r);
    assert(ops_name_events(r)) by {
        reveal(submission_prefix_rules);
    }
    assert forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && (
        #[trigger] r.trace.ops[i]).step == (
        #[trigger] r.trace.ops[i2]).step implies r.trace.ops[i].plan == r.trace.ops[i2].plan by {
        reveal(ops_name_events);
    }
}

} // verus!
