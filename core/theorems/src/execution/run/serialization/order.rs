//! Every conflicting trace pair is in submission order
//! (`crate::execution::run::serialization::serial::conflicts_keyed`), from the premises of
//! `theorem_serialization`. Happens-before is reachability over direct edges between trace ops
//! (`coral_spec::execution::run::hb`); each direct edge between in-range ops goes forward in (step,
//! unit, local) order (`lemma_edge_key`: a declared predecessor points back in its unit's contract,
//! a sync edge forward in its plan, a wait forward in submission order), and the order is
//! transitive along the path (`lemma_path_key`). Every op a path visits is a trace op, so
//! `device_trace_ops_wf` keeps every edge in range.
#[cfg(verus_keep_ghost)]
use super::serial::{conflicts_keyed, lemma_hb_key};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// `op_submitted_before` is transitive.
proof fn lemma_key_lt_trans(a: DeviceOp, b: DeviceOp, c: DeviceOp)
    requires
        op_submitted_before(a, b),
        op_submitted_before(b, c),
    ensures
        op_submitted_before(a, c),
{
}

/// A direct happens-before edge between two trace ops goes forward in (step, unit, local) order
/// (`crate::execution::run::serialization::serial::lemma_hb_key`, its op facts from
/// `device_trace_ops_wf`).
proof fn lemma_edge_key(d: Deployment, fences: Fences, t: DeviceTrace, a: int, b: int)
    requires
        hb_forward(d, fences),
        device_trace_ops_wf(d, t),
        0 <= a < t.ops.len(),
        0 <= b < t.ops.len(),
        hb_edge(d, fences, t.ops[a], t.ops[b]),
    ensures
        op_submitted_before(t.ops[a], t.ops[b]),
{
    assert(op_in_plan(d, t.ops[a]) && op_in_plan(d, t.ops[b]));
    lemma_hb_key(d, fences, t.ops[a], t.ops[b]);
}

/// Along a happens-before path, the first op is before every later one in (step, unit, local)
/// order.
pub proof fn lemma_path_key(d: Deployment, fences: Fences, t: DeviceTrace, path: Seq<int>, k: int)
    requires
        hb_forward(d, fences),
        device_trace_ops_wf(d, t),
        path.len() >= 2,
        forall|j: int| 0 <= j < path.len() ==> 0 <= #[trigger] path[j] < t.ops.len(),
        forall|j: int|
            #![trigger path[j]]
            0 <= j < path.len() - 1 ==> hb_edge(d, fences, t.ops[path[j]], t.ops[path[j + 1]]),
        1 <= k < path.len(),
    ensures
        op_submitted_before(t.ops[path[0]], t.ops[path[k]]),
    decreases k,
{
    assert(0 <= path[k - 1] < t.ops.len() && 0 <= path[k] < t.ops.len());
    assert(hb_edge(d, fences, t.ops[path[k - 1]], t.ops[path[k]]));
    lemma_edge_key(d, fences, t, path[k - 1], path[k]);
    if k > 1 {
        lemma_path_key(d, fences, t, path, k - 1);
        lemma_key_lt_trans(t.ops[path[0]], t.ops[path[k - 1]], t.ops[path[k]]);
    }
}

/// **Every conflicting trace pair is in submission order**, from the premises of
/// `theorem_serialization` (`plans_have_contracts` is not needed: `device_trace_ops_wf` already
/// puts every op's contract in the deployment).
pub proof fn lemma_conflicts_keyed(d: Deployment, fences: Fences, t: DeviceTrace)
    requires
        plans_have_contracts(d),
        device_trace_ops_wf(d, t),
        hb_forward(d, fences),
        race_free(d, fences, t),
    ensures
        conflicts_keyed(t),
{
    assert forall|i: int, i2: int|
        0 <= i < i2 < t.ops.len() && conflict(
            #[trigger] t.ops[i].event,
            #[trigger] t.ops[i2].event,
        ) implies op_submitted_before(t.ops[i], t.ops[i2]) by {
        assert(hb(d, fences, t, i, i2));
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|k: int|
                #![trigger path[k]]
                0 <= k < path.len() - 1 ==> hb_edge(d, fences, t.ops[path[k]], t.ops[path[k + 1]]));
        lemma_path_key(d, fences, t, path, path.len() - 1);
    }
}

} // verus!
