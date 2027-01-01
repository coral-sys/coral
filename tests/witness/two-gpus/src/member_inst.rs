//! Every port member of a record's unit is a value the run instantiates, as the core's naming check
//! asks. A port the body reads names inputs of the body's value, which is instantiated; a mirror
//! names what its original names; a pure copy names the value it moves, a node of the step's own
//! stage.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// Every input of a value the record instantiates is instantiated.
#[verifier::opaque]
pub open spec fn inputs_in(w: EvaluationContext, st: PlanInvocation) -> bool {
    forall|id: ValueId, i: int, j: int|
        #![trigger instantiated(w.operator_graph, w.step_graph, id), input_ids(w.operator_graph, w.step_graph, id)[i][j]]
        instantiated(w.operator_graph, w.step_graph, id) && st.steps.contains(id.step) && 0 <= i
            < input_ids(w.operator_graph, w.step_graph, id).len() && 0 <= j < input_ids(
            w.operator_graph,
            w.step_graph,
            id,
        )[i].len() ==> instantiated(
            w.operator_graph,
            w.step_graph,
            input_ids(w.operator_graph, w.step_graph, id)[i][j],
        )
}

/// Every output of `k` stores a body value, and no operand reads the item before it.
pub open spec fn body_outs(k: KernelContract) -> bool {
    &&& crate::plain::takes_no_other_item(k)
    &&& forall|o: int| 0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source is Body
}

/// Member `j` of port `p` of item `i` is instantiated.
pub open spec fn member_in(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
    p: int,
    j: int,
) -> bool {
    match member_id(m, args, names, b.inputs[p], i, j) {
        Some(id) => instantiated(w.operator_graph, w.step_graph, id),
        None => false,
    }
}

/// Every mirror port of a binding that the binding check accepts copies an earlier ordinary port.
pub proof fn lemma_binding_mirrors(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        binding_ok(w, k, b, args, names, m),
    ensures
        mirrors_ok(w.operator_graph.nodes, w.operator_graph.kinds, k, b),
{
}

/// A port that is operand `a` of body node `bi`.
proof fn lemma_operand_member(
    w: EvaluationContext,
    st: PlanInvocation,
    k: KernelContract,
    b: Binding,
    m: Mem,
    i: int,
    p: int,
    j: int,
    bi: int,
    a: int,
)
    requires
        binding_ok(w, k, b, st.args, st.names, m),
        inputs_in(w, st),
        0 <= i < item_count(m, st.args, k),
        0 <= p < k.inputs.len(),
        0 <= j < member_count(m, st.args, k.inputs[p], i),
        0 <= bi < k.body.len(),
        0 <= a < k.body[bi].args.len(),
        k.body[bi].args[a] == Operand::Input(p as nat),
        body_value_id(m, st.args, st.names, b, i, bi) matches Some(id) ==> st.steps.contains(
            id.step,
        ),
    ensures
        member_in(w, k, b, st.args, st.names, m, i, p, j),
{
    assert(members_exact(w, k, b, st.args, st.names, m, i, bi, a));
    let id = body_value_id(m, st.args, st.names, b, i, bi).unwrap();
    assert(instantiated(w.operator_graph, w.step_graph, id));
    let ids = input_ids(w.operator_graph, w.step_graph, id);
    let ws = window_steps(w.step_graph, id.step, w.operator_graph.nodes[id.node].inputs[a].window);
    assert(w.operator_graph.nodes[b.body_nodes[bi]].inputs.len() == k.body[bi].args.len());
    assert(ids[a].len() == ws.len());
    assert(ids[a][j] == ValueId {
        step: ws[j],
        node: w.operator_graph.nodes[id.node].inputs[a].source,
    });
    assert(instantiated(w.operator_graph, w.step_graph, ids[a][j])) by {
        reveal(inputs_in);
    }
}

/// A port of a unit whose outputs are body values: the body reads it, or it mirrors one the body
/// reads.
pub proof fn lemma_body_member(
    w: EvaluationContext,
    st: PlanInvocation,
    k: KernelContract,
    b: Binding,
    m: Mem,
    i: int,
    p: int,
    j: int,
)
    requires
        binding_ok(w, k, b, st.args, st.names, m),
        inputs_in(w, st),
        body_outs(k),
        0 <= i < item_count(m, st.args, k),
        0 <= p < k.inputs.len(),
        0 <= j < member_count(m, st.args, k.inputs[p], i),
        k.inputs[p].pin.get() is None,
        k.inputs[p].mirror matches Some(q) ==> k.inputs[q as int].pin.get() is None,
        forall|bi: int|
            0 <= bi < k.body.len() ==> (#[trigger] body_value_id(
                m,
                st.args,
                st.names,
                b,
                i,
                bi,
            ) matches Some(id) ==> st.steps.contains(id.step)),
    ensures
        member_in(w, k, b, st.args, st.names, m, i, p, j),
{
    hide(coverage_ok);
    assert(port_used(k, p) && mirror_ok(w.operator_graph.nodes, w.operator_graph.kinds, k, b, p));
    if let Some(q) = k.inputs[p].mirror {
        assert(port_used(k, q as int));
        assert(member_count(m, st.args, k.inputs[q as int], i) == member_count(
            m,
            st.args,
            k.inputs[p],
            i,
        )) by {
            reveal(member_count);
        }
        let (bi, a) = choose|bi: int, a: int|
            0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len()
                && #[trigger] k.body[bi].args[a] == Operand::Input(q);
        lemma_operand_member(w, st, k, b, m, i, q as int, j, bi, a);
    } else {
        let (bi, a) = choose|bi: int, a: int|
            0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len()
                && #[trigger] k.body[bi].args[a] == Operand::Input(p as nat);
        lemma_operand_member(w, st, k, b, m, i, p, j, bi, a);
    }
}

} // verus!
