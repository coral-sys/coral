//! **What is known of a value before a unit runs** (`known`), as the premises of the claim's
//! theorem ask it.
#[cfg(verus_keep_ghost)]
use crate::model::eval::*;
#[cfg(verus_keep_ghost)]
use crate::model::graph::*;
use vstd::prelude::*;

verus! {

/// What the unit step asks of a value that was there before: it is of the graph, it has its length
/// if it is a number, it is zero at a padding step, and a leaf's or a weight's is a number. It does
/// not ask how the value came about.
pub open spec fn value_known(w: EvaluationContext, env: Env, id: ValueId) -> bool {
    let op = w.operator_graph.nodes[id.node].op;
    &&& instantiated(w.operator_graph, w.step_graph, id) && w.operator_graph.kinds.contains_key(op)
    &&& env[id] is Ok ==> ok_value(env[id]).len() == (w.operator_graph.lens)(id)
    &&& value_given(w, env, id)
}

/// What no unit computes is there as it is given: a value at a padding step is zero, and a leaf's
/// or a weight's is a number.
pub open spec fn value_given(w: EvaluationContext, env: Env, id: ValueId) -> bool {
    let op = w.operator_graph.nodes[id.node].op;
    &&& is_pad(w.operator_graph, w.step_graph, id.step) ==> env[id] == Outcome::Ok(
        zero_tensor((w.operator_graph.lens)(id)),
    )
    &&& w.operator_graph.kinds[op] is ClientInput || w.operator_graph.kinds[op] is Weight
        ==> env[id] is Ok
}

/// Each value of `env` is `value_known`.
#[verifier::opaque]
pub open spec fn known(w: EvaluationContext, env: Env) -> bool {
    forall|id: ValueId| #[trigger] env.contains_key(id) ==> value_known(w, env, id)
}

} // verus!
