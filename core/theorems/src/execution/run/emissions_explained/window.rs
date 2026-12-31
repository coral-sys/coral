//! A member of a window stands before the reading step (`value_definition_rank`), or at the same
//! place with a smaller order in the graph; so a clean value of an explaining valuation is `Ok`
//! (induction on the place, then on that order).
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::lemma_explains_unnamed;
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::{lemma_input_smaller, value_definition_rank};
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// Up to `depth`, the ancestor exists, is at least `n` steps older, and has `n` fewer ancestors.
pub proof fn lemma_ancestor_depth(d: StepGraph, s: StepId, e: EdgeId, n: nat)
    requires
        n <= depth(d, s, e),
    ensures
        ancestor(d, s, e, n) is Some,
        ancestor(d, s, e, n).unwrap().0 + n <= s.0,
        depth(d, ancestor(d, s, e, n).unwrap(), e) + n == depth(d, s, e),
    decreases n,
{
    if n > 0 {
        lemma_ancestor_depth(d, s, e, (n - 1) as nat);
        let q = ancestor(d, s, e, (n - 1) as nat).unwrap();
        assert(depth(d, q, e) >= 1);
        assert(parent(d, q, e) is Some);
        assert(ancestor(d, s, e, n) == parent(d, q, e));
    }
}

/// A member of a window that does not take the reader's whole group (`holds_group`) is an older
/// step, or the step itself when the window starts at distance 0.
pub proof fn lemma_window_member(d: StepGraph, s: StepId, w: DepWindow, j: int)
    requires
        !holds_group(d, w),
        0 <= j < window_steps(d, s, w).len(),
    ensures
        window_steps(d, s, w)[j].0 < s.0 || (window_steps(d, s, w)[j] == s && w.lo == 0),
{
    if let Pick::Ends(b) = w.pick {
        let back = crate::optimization::graph::lemma_end_at(d, s, w, b, j);
        lemma_ancestor_depth(d, s, w.edge, back);
        return;
    }
    let reach: nat = depth(d, s, w.edge) + 1;
    let top: nat = match w.hi {
        Some(h) => if h < reach {
            h
        } else {
            reach
        },
        None => reach,
    };
    assert(w.lo < top);
    let dist: nat = (top - 1 - j) as nat;
    lemma_ancestor_depth(d, s, w.edge, dist);
    assert(window_steps(d, s, w)[j] == ancestor(d, s, w.edge, dist).unwrap());
    if dist == 0 {
        assert(ancestor(d, s, w.edge, 0) == Some(s));
    }
}

/// Input member `(i, j)` of `id` stands earlier (`value_definition_rank`), or at the same place
/// with a smaller order.
pub proof fn lemma_window_input_smaller(
    w: EvaluationContext,
    order: spec_fn(GraphNodeId) -> nat,
    id: ValueId,
    i: int,
    j: int,
)
    requires
        ranked_by(w.operator_graph, order),
        w.operator_graph.nodes.contains_key(id.node),
        0 <= i < input_ids(w.operator_graph, w.step_graph, id).len(),
        0 <= j < input_ids(w.operator_graph, w.step_graph, id)[i].len(),
    ensures
        value_definition_rank(
            w.operator_graph,
            w.step_graph,
            input_ids(w.operator_graph, w.step_graph, id)[i][j].step,
        ) < value_definition_rank(w.operator_graph, w.step_graph, id.step) || (
        value_definition_rank(
            w.operator_graph,
            w.step_graph,
            input_ids(w.operator_graph, w.step_graph, id)[i][j].step,
        ) == value_definition_rank(w.operator_graph, w.step_graph, id.step) && order(
            input_ids(w.operator_graph, w.step_graph, id)[i][j].node,
        ) < order(id.node)),
{
    lemma_input_smaller(w.operator_graph, w.step_graph, order, id, i, j);
}

/// A value of an explaining valuation that lies in an input-closed set whose valued members are not
/// faults is `Ok`. (Inputs of a valued non-leaf are valued, so the set need only miss faults where
/// `env` is defined.)
#[verifier::spinoff_prover]
pub proof fn lemma_clean_ok_named(
    w: EvaluationContext,
    mk: Marks,
    env: Env,
    s: ISet<ValueId>,
    order: spec_fn(GraphNodeId) -> nat,
    id: ValueId,
)
    requires
        explains_named(w, mk, env),
        ranked_by(w.operator_graph, order),
        ancestor_closed(w, s),
        forall|x: ValueId| #[trigger]
            s.contains(x) && env.contains_key(x) ==> !mk.faults.contains(x),
        s.contains(id),
        env.contains_key(id),
    ensures
        env[id] is Ok,
    decreases value_definition_rank(w.operator_graph, w.step_graph, id.step), order(id.node),
{
    reveal(explains_named);
    reveal(has_a_number);
    assert(node_ok_named(w, mk, env, id));
    let n = w.operator_graph.nodes[id.node];
    let ids = input_ids(w.operator_graph, w.step_graph, id);
    if !is_pad(w.operator_graph, w.step_graph, id.step) && !(
    w.operator_graph.kinds[n.op] is ClientInput) && !(w.operator_graph.kinds[n.op] is Weight) {
        assert forall|i: int, j: int| 0 <= i < ids.len() && 0 <= j < ids[i].len() implies (
        #[trigger] env[ids[i][j]]) is Ok by {
            assert(s.contains(ids[i][j]));
            assert(env.contains_key(ids[i][j]));
            lemma_window_input_smaller(w, order, id, i, j);
            lemma_clean_ok_named(w, mk, env, s, order, ids[i][j]);
        }
        assert(all_ok(env, ids));
    }
}

/// The same in a valuation that names no miss.
pub proof fn lemma_clean_ok(
    w: EvaluationContext,
    faults: ISet<ValueId>,
    env: Env,
    s: ISet<ValueId>,
    order: spec_fn(GraphNodeId) -> nat,
    id: ValueId,
)
    requires
        explains(w, faults, env),
        ranked_by(w.operator_graph, order),
        ancestor_closed(w, s),
        forall|x: ValueId| #[trigger] s.contains(x) && env.contains_key(x) ==> !faults.contains(x),
        s.contains(id),
        env.contains_key(id),
    ensures
        env[id] is Ok,
{
    lemma_explains_unnamed(w, faults, env);
    lemma_clean_ok_named(w, Marks { faults, misses: ISet::empty() }, env, s, order, id);
}

} // verus!
