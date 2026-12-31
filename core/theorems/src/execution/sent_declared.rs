//! **Each call that a GPU was given is of a declared contract** (`theorem_calls_declared`). The
//! claim says it in two halves: each call is a launch of an occurrence of the plan (`calls_ok`),
//! and each unit with a launch that no host runs runs a declared contract (`contracts_declared`).
//! Here they are one sentence, of the calls themselves: those of an entry of its own, and the nodes
//! of a graph that was replayed. A unit in which the host works beside a kernel is no way round it
//! (`control_kernel_beside_host_work`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, is_host, plan_unit, unit_host_built};
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::kernel_contract::ContractId;
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{call_planned, calls_ok, entry_planned, run_of};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves};
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{contracts_declared, event_of, launches_off_host, launches_on};
use coral_spec::execution::run::{EventRef, Run, Sent, Submission};
use vstd::prelude::*;

verus! {

/// The contract of occurrence `e`, as the plan of its invocation runs it, is one of `declared`.
#[verifier::opaque]
pub open spec fn of_declared(
    d: Deployment,
    declared: ISet<(nat, ContractId)>,
    r: Run,
    e: EventRef,
) -> bool {
    let p = r.invocations[e.step as int].plan;
    declared.contains((p, plan_unit(d, p, e.unit as int).contract))
}

/// One call: a launch of the plan on a GPU.
proof fn lemma_call_declared(
    d: Deployment,
    declared: ISet<(nat, ContractId)>,
    r: Run,
    dev: DeviceId,
    c: Sent,
    el: (EventRef, int),
)
    requires
        contracts_declared(d, declared) && !is_host(d.devices, dev),
        call_planned(d, r, dev, c, el),
    ensures
        of_declared(d, declared, r, el.0),
{
    let (e, l) = el;
    let (p, u) = (r.invocations[e.step as int].plan, e.unit as int);
    let k = contract_of(d, p, u);
    assert(!is_host(d.devices, k.events[e.local as int].launches[l].device));
    assert(launches_off_host(d, p, u)) by {
        reveal(launches_off_host);
    }
    assert(declared.contains((p, d.plans[p as int].units[u].contract))) by {
        reveal(contracts_declared);
    }
    reveal(of_declared);
}

/// **Each call that a GPU was given, by itself or as a node of a graph, is of a declared
/// contract**, in every run that the trace can be. A copy with a host is one, too: the set holds
/// the copies of the checked form.
pub proof fn theorem_calls_declared(t: SessionTrace, w: Served, dev: DeviceId, n: int)
    requires
        release_claim(t) && run_of(t, w),
        !is_host(t.opened.d.devices, dev) && w.r.logs.contains_key(dev) && 0 <= n
            < w.r.logs[dev].len(),
    ensures
        match w.r.logs[dev][n] {
            Submission::Op { at, sent, .. } => sent.len() > 0 ==> of_declared(
                t.opened.d,
                t.opened.declared,
                w.r,
                at,
            ),
            Submission::Replay { launches, .. } => forall|j: int|
                0 <= j < launches.len() ==> of_declared(
                    t.opened.d,
                    t.opened.declared,
                    w.r,
                    (#[trigger] launches[j]).0,
                ),
            Submission::Saw { .. } => true,
        },
{
    let (d, r) = (t.opened.d, w.r);
    assert(run_serves(t, w) && contracts_declared(d, t.opened.declared)) by {
        reveal(release_claim);
    }
    assert(calls_ok(d, r)) by {
        reveal(run_serves);
    }
    assert(entry_planned(d, r, dev, r.logs[dev][n])) by {
        reveal(calls_ok);
    }
    reveal(entry_planned);
    match r.logs[dev][n] {
        Submission::Op { at, sent, .. } => {
            if sent.len() > 0 {
                let ix = launches_on(event_of(d, r, at).launches, dev);
                lemma_call_declared(d, t.opened.declared, r, dev, sent[0], (at, ix[0]));
            }
        },
        Submission::Replay { launches: at, graph, node_of, .. } => {
            let nodes = r.captured[(dev, graph)].nodes;
            assert forall|j: int| 0 <= j < at.len() implies of_declared(
                d,
                t.opened.declared,
                r,
                (#[trigger] at[j]).0,
            ) by {
                lemma_call_declared(
                    d,
                    t.opened.declared,
                    r,
                    dev,
                    nodes[node_of[j] as int],
                    (at[j].0, at[j].1 as int),
                );
            }
        },
        Submission::Saw { .. } => {},
    }
}

/// Control: **a kernel beside work of the host**: unit `u` of plan `p` has a launch that a host
/// runs, so it counts as host-built, and launch `l` of its event `e` is a kernel's that no
/// declaration gives. No claim is made of such a session.
proof fn control_kernel_beside_host_work(t: SessionTrace, p: int, u: int, e: int, l: int)
    requires
        0 <= p < t.opened.d.plans.len() && 0 <= u < t.opened.d.plans[p].units.len()
            && unit_host_built(t.opened.d, p as nat, u),
        ({
            let k = contract_of(t.opened.d, p as nat, u);
            0 <= e < k.events.len() && 0 <= l < k.events[e].launches.len() && !is_host(
                t.opened.d.devices,
                k.events[e].launches[l].device,
            )
        }),
        !t.opened.declared.contains((p as nat, t.opened.d.plans[p].units[u].contract)),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        assert(contracts_declared(t.opened.d, t.opened.declared)) by {
            reveal(release_claim);
        }
        assert(launches_off_host(t.opened.d, p as nat, u)) by {
            reveal(launches_off_host);
        }
        reveal(contracts_declared);
    }
}

/// Its twin: the same deployment with that contract declared, where every other unit runs a
/// declared one. So the claim's line holds of it.
proof fn witness_declared_beside_host_work(
    d: Deployment,
    declared: ISet<(nat, ContractId)>,
    p: int,
    u: int,
)
    requires
        0 <= p < d.plans.len() && 0 <= u < d.plans[p].units.len(),
        forall|p2: int, u2: int|
            0 <= p2 < d.plans.len() && 0 <= u2 < d.plans[p2].units.len() && (p2, u2) != (p, u)
                ==> declared.contains((p2 as nat, #[trigger] d.plans[p2].units[u2].contract)),
    ensures
        contracts_declared(d, declared.insert((p as nat, d.plans[p].units[u].contract))),
{
    reveal(contracts_declared);
}

} // verus!
