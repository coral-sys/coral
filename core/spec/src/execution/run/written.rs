//! **What a run's plan invocations are**: a function of what was fixed when each invocation was
//! submitted (`SubmittedInvocation`: its steps, plan, arguments and names) and of the trace. Nobody
//! picks an invocation's memories. An event's invocation has the loads and the stores of the trace
//! op with its name; its first memory is where the event before it in plan order ends (the first
//! event starts at the trace's first memory, and an invocation starts where the one before it
//! ends); its last memory is that one with the op's stores applied. An event with no op yet loads
//! and stores nothing.
//!
//! So the invocations' shape, their chaining and their replay of the trace (`lemma_written_shape`,
//! `lemma_written_replays`) hold by definition, for a run with work in flight too. An invocation's
//! memories change while its work runs, and no more once it and every invocation before it have
//! finished (`lemma_written_settled`).
//!
//! This does not say that an op loaded what the plan-order memory holds: that is proved from
//! ownership. Nor that the ops ran as the logs say: those are the device assumptions. What the
//! kernels' inner nodes evaluated to (`UnitEvent::body_values`) is not in the trace, so it is one
//! more argument, `bodies`: an unknown, as the trace is.
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
use crate::model::eval::Tensor;
use crate::model::graph::StepId;
use crate::execution::memory::{Args, Names};
#[cfg(verus_keep_ghost)]
use crate::execution::memory::Mem;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
use vstd::prelude::*;
verus! {

/// What is fixed when an invocation is submitted.
pub struct SubmittedInvocation {
    /// The steps it runs.
    pub steps: Seq<StepId>,
    /// The index of the plan it runs.
    pub plan: nat,
    /// Its arguments.
    pub args: Args,
    /// The step each item key stands for.
    pub names: Names,
}

/// What the inner nodes of each unit evaluated to, by invocation and unit: not observed.
pub type BodyValues = spec_fn(nat, int) -> IMap<(int, int), Tensor>;

/// The last of `ops` whose name is `e`.
#[verifier::opaque]
pub open spec fn last_op(ops: Seq<DeviceOp>, e: EventRef) -> Option<DeviceOp>
    decreases ops.len(),
{
    if ops.len() == 0 {
        None
    } else if op_ref(ops.last()) == e {
        Some(ops.last())
    } else {
        last_op(ops.drop_last(), e)
    }
}

/// The trace's op of occurrence `e` (a trace has at most one, `ops_once`). `None`: it has none yet.
#[verifier::opaque]
pub open spec fn op_at(t: DeviceTrace, e: EventRef) -> Option<DeviceOp> {
    last_op(t.ops, e)
}

/// The invocation of occurrence `e` from memory `m`.
#[verifier::opaque]
pub open spec fn event_from(t: DeviceTrace, e: EventRef, m: Mem) -> EventExecution {
    match op_at(t, e) {
        Some(o) => EventExecution {
            m0: m,
            m1: apply(m, o.event),
            loads: o.event.loads,
            stores: o.event.stores,
        },
        None => EventExecution { m0: m, m1: m, loads: ISet::empty(), stores: ISet::empty() },
    }
}

/// The invocations of the first `n` events of unit `u` of invocation `k`, from memory `m`.
#[verifier::opaque]
pub open spec fn events_from(t: DeviceTrace, k: nat, u: nat, m: Mem, n: nat) -> Seq<EventExecution>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        let before = events_from(t, k, u, m, (n - 1) as nat);
        let at = if n == 1 {
            m
        } else {
            before.last().m1
        };
        before.push(event_from(t, EventRef { step: k, unit: u, local: (n - 1) as nat }, at))
    }
}

/// The invocation of unit `u` of invocation `k`, from memory `m`: one event for each event of its
/// contract.
#[verifier::opaque]
pub open spec fn unit_from(
    d: Deployment,
    t: DeviceTrace,
    bodies: BodyValues,
    k: nat,
    s: SubmittedInvocation,
    u: nat,
    m: Mem,
) -> UnitEvent {
    UnitEvent {
        args: s.args,
        events: events_from(t, k, u, m, contract_of(d, s.plan, u as int).events.len()),
        body_values: bodies(k, u as int),
    }
}

/// The invocations of the first `n` units of invocation `k`, from memory `m`.
#[verifier::opaque]
pub open spec fn units_from(
    d: Deployment,
    t: DeviceTrace,
    bodies: BodyValues,
    k: nat,
    s: SubmittedInvocation,
    m: Mem,
    n: nat,
) -> Seq<UnitEvent>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        let before = units_from(d, t, bodies, k, s, m, (n - 1) as nat);
        let at = if n == 1 {
            m
        } else {
            exit(before.last())
        };
        before.push(unit_from(d, t, bodies, k, s, (n - 1) as nat, at))
    }
}

/// Invocation `k`, from memory `m`: what was submitted, and one unit invocation for each unit of
/// its plan.
#[verifier::opaque]
pub open spec fn invocation_from(
    d: Deployment,
    t: DeviceTrace,
    bodies: BodyValues,
    k: nat,
    s: SubmittedInvocation,
    m: Mem,
) -> PlanInvocation {
    PlanInvocation {
        steps: s.steps,
        plan: s.plan,
        args: s.args,
        names: s.names,
        units: units_from(d, t, bodies, k, s, m, d.plans[s.plan as int].units.len()),
    }
}

/// The first `n` plan invocations.
#[verifier::opaque]
pub open spec fn invocations_from(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    n: nat,
) -> Seq<PlanInvocation>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        let before = invocations_from(d, l, t, bodies, (n - 1) as nat);
        let at = if n == 1 {
            t.mem0
        } else {
            invocation_exit(before.last())
        };
        before.push(invocation_from(d, t, bodies, (n - 1) as nat, l[n - 1], at))
    }
}

/// **The plan invocations of the submitted invocations `l` over trace `t`.**
#[verifier::opaque]
pub open spec fn written(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
) -> Seq<PlanInvocation> {
    invocations_from(d, l, t, bodies, l.len())
}

/// Each submitted invocation runs a plan of the deployment that has a unit, and each of its units'
/// contracts has an event.
#[verifier::opaque]
pub open spec fn plans_run(d: Deployment, l: Seq<SubmittedInvocation>) -> bool {
    &&& forall|k: int|
        0 <= k < l.len() ==> (#[trigger] l[k]).plan < d.plans.len()
            && d.plans[l[k].plan as int].units.len() >= 1
    &&& forall|k: int, u: int|
        0 <= k < l.len() && 0 <= u < d.plans[l[k].plan as int].units.len() ==> (
        #[trigger] contract_of(d, l[k].plan, u)).events.len() >= 1
}

} // verus!
