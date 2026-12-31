//! **The plan's order, at the level of the logs** (`plan_edges_logged`): for every occurrence that
//! is fully logged and every plan edge into it (from an event it meets: a declared predecessor of
//! it in its unit, or a sync edge of the plan), a chain of the run's fences leads from the edge's
//! source to it, over occurrences, with no word of the trace. It is our duty (the runner builds its
//! waits from exactly these edges), so it is not trusted; it is the first half of the rule
//! `waits_cover_hb`. Unlike `plan_edges_in_closure`, which speaks of two ops that both ran, it says
//! something on a live run, where the source may not have run yet; with the existence clauses
//! (`device_waits_ran`, `host_waits_ran`, the second clauses of `completion_reports_truthful` and
//! `host_order_ok`) every link of the chain walks back to an op in the trace, so
//! `plan_edges_in_closure` follows (`lemma_plan_edges_closed`).
#![allow(
    unused_imports,
    reason = "statements only: every item here is erased by plain cargo"
)]
use crate::execution::plan_verifier::*;
use crate::execution::kernel_contract::*;
use crate::execution::run::*;
use vstd::prelude::*;

verus! {

/// A chain of fences `f` over occurrences, from `e1` to `e2`.
#[verifier::opaque]
pub open spec fn fence_chain(f: Fences, e1: EventRef, e2: EventRef) -> bool {
    exists|p: Seq<EventRef>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == e1 && p.last() == e2 && forall|k: int|
            0 <= k < p.len() - 1 ==> #[trigger] f.contains((p[k], p[k + 1]))
}

/// A plan edge of the run from occurrence `e1` to occurrence `e2`: both of one invocation, their
/// events meet, and `e1` is a declared predecessor of `e2` in its unit or the invocation's plan has
/// a sync edge between their units.
pub open spec fn plan_edge(d: Deployment, r: Run, e1: EventRef, e2: EventRef) -> bool {
    &&& e1.step == e2.step && is_event(d, r, e1) && is_event(d, r, e2)
    &&& events_meet(
        d.plans[r.invocations[e2.step as int].plan as int].frame,
        event_of(d, r, e1),
        event_of(d, r, e2),
    )
    &&& {
        ||| (e1.unit == e2.unit && event_of(d, r, e2).preds.contains(EventId(e1.local)))
        ||| d.plans[r.invocations[e2.step as int].plan as int].sync.contains((e1.unit, e2.unit))
    }
}

/// Occurrence `e` has a launch, and every part of it is in its device's log (a collective may be
/// logged on one GPU and not yet on the other). The launch, as in `complete`: an event with no part
/// would be fully logged with no entry naming it.
#[verifier::opaque]
pub open spec fn fully_logged(d: Deployment, r: Run, e: EventRef) -> bool {
    &&& event_of(d, r, e).launches.len() > 0
    &&& forall|dev: DeviceId| #[trigger]
        parts(d, r, e).contains(dev) ==> exists|n: int| #[trigger] logged(r.logs, dev, n, e)
}

/// **Engine half, Obligation: the plan's order is in the logs' waits.** For every occurrence all of
/// whose parts are logged and every plan edge into it, a chain of the run's fences leads from the
/// edge's source to it.
#[verifier::opaque]
pub open spec fn plan_edges_logged(d: Deployment, r: Run) -> bool {
    forall|e1: EventRef, e2: EventRef| #[trigger]
        plan_edge(d, r, e1, e2) && fully_logged(d, r, e2) ==> fence_chain(run_fences(r), e1, e2)
}

} // verus!
