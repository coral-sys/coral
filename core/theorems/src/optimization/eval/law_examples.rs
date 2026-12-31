//! The law conditions read only the replaced node's own input count. An op that refuses a wrong
//! count, replaced by a law that is defined at every count from one on, passes
//! (`example_count_refusing_op_passes`); at a wrong count the law is defined where the op is not,
//! which is why the count is part of the conditions (`example_wrong_count_is_not_asked`). A law
//! that is wrong at the right count is still refused (`example_wrong_law_refused`).
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// The replaced op (0) takes exactly one input of one member and returns it; the law's op (1)
/// returns its first input's member at any count from one on; op 2 appends a zero to it.
spec fn ex_policy() -> OperatorSemantics {
    OperatorSemantics {
        rel: |o: OpId, cs: Seq<Seq<Tensor>>, t: Tensor| true,
        exact: |o: OpId, cs: Seq<Seq<Tensor>>|
            if o == OpId(0) {
                if cs.len() == 1 && cs[0].len() == 1 {
                    Some(cs[0][0])
                } else {
                    None
                }
            } else if cs.len() >= 1 && cs[0].len() == 1 {
                if o == OpId(1) {
                    Some(cs[0][0])
                } else {
                    Some(cs[0][0].push(0real))
                }
            } else {
                None
            },
    }
}

/// The replaced node's one input.
spec fn ex_input() -> Input {
    Input { source: GraphNodeId { base: 1, sub: 0 }, window: now() }
}

/// The replaced node: op 0 on its one input.
spec fn ex_node() -> GraphNode {
    GraphNode { op: OpId(0), inputs: seq![ex_input()] }
}

/// The replaced node's id.
spec fn ex_id() -> GraphNodeId {
    GraphNodeId { base: 0, sub: 0 }
}

/// A one-node law: op `o` on the replaced node's input.
spec fn ex_law(o: nat) -> IMap<GraphNodeId, GraphNode> {
    IMap::empty().insert(ex_id(), GraphNode { op: OpId(o), inputs: seq![ex_input()] })
}

/// The law's value at `cs` is its op on the replaced node's first input.
proof fn lemma_ex_law(o: nat, cs: Seq<Seq<Tensor>>)
    requires
        cs.len() >= 1,
    ensures
        law_node_exact(ex_policy(), ex_node(), ex_law(o), cs, ex_id()) == (ex_policy().exact)(
            OpId(o),
            seq![cs[0]],
        ),
{
    let (p, node, r, n) = (ex_policy(), ex_node(), ex_law(o), ex_id());
    lemma_ext_pos(node, ex_input());
    assert(node.inputs.len() == 1 && node.inputs[0] == ex_input());
    assert(ext_pos(node, ex_input()) == Some(0int));
    assert(r.contains_key(n) && r[n].op == OpId(o) && r[n].inputs == seq![ex_input()]);
    assert(law_node_exact_inputs(p, node, r, cs, n, 0) == Some(Seq::<Seq<Tensor>>::empty()));
    assert(Seq::<Seq<Tensor>>::empty().push(cs[0]) =~= seq![cs[0]]);
    assert(law_node_exact_inputs(p, node, r, cs, n, 1) == Some(seq![cs[0]]));
    assert(law_node_exact(p, node, r, cs, n) == (p.exact)(OpId(o), seq![cs[0]]));
}

/// **An op that refuses a wrong count passes**: replaced by op 1, it meets shape, exactness and
/// definedness.
proof fn example_count_refusing_op_passes()
    ensures
        law_entry_ok(ex_policy(), ex_id(), ex_node(), ex_law(1)),
{
    let (p, n, node, r) = (ex_policy(), ex_id(), ex_node(), ex_law(1));
    lemma_ext_pos(node, ex_input());
    assert(node.inputs[0] == ex_input());
    assert forall|m: GraphNodeId, i: int| r.contains_key(m) && 0 <= i < r[m].inputs.len() implies {
        ||| ext_pos(node, #[trigger] r[m].inputs[i]) is Some
        ||| {
            &&& law_internal_ok(m, r[m].inputs[i].source)
            &&& r.contains_key(r[m].inputs[i].source)
            &&& is_cur(r[m].inputs[i].window)
        }
    } by {
        assert(m == n && i == 0);
    }
    assert(law_shape_ok(n, node, r));
    assert forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(node.op, cs)]
        cs.len() == node.inputs.len() && (p.exact)(node.op, cs) is Some implies law_node_exact(
        p,
        node,
        r,
        cs,
        n,
    ) == (p.exact)(node.op, cs) by {
        lemma_ex_law(1, cs);
    }
    assert forall|cs: Seq<Seq<Tensor>>|
        #![trigger law_node_exact(p, node, r, cs, n)]
        cs.len() == node.inputs.len() && law_node_exact(p, node, r, cs, n) is Some implies (
    p.exact)(node.op, cs) is Some by {
        lemma_ex_law(1, cs);
    }
}

/// At a wrong count (two inputs) the law is defined and the replaced op is not: definedness over
/// every count would refuse this law, which only ever replaces a node of one input.
proof fn example_wrong_count_is_not_asked() {
    let (p, n, node, r) = (ex_policy(), ex_id(), ex_node(), ex_law(1));
    let t = seq![1real];
    let cs = seq![seq![t], seq![t]];
    lemma_ex_law(1, cs);
    assert(cs[0] == seq![t]);
    assert(law_node_exact(p, node, r, cs, n) == Some(t));
    assert((p.exact)(node.op, cs) is None);
}

/// **A law wrong at the right count is refused**: op 2 appends a zero, so at one input it differs
/// from the op.
proof fn example_wrong_law_refused()
    ensures
        !law_exact_ok(ex_policy(), ex_id(), ex_node(), ex_law(2)),
{
    let (p, n, node, r) = (ex_policy(), ex_id(), ex_node(), ex_law(2));
    let t = seq![1real];
    let cs = seq![seq![t]];
    lemma_ex_law(2, cs);
    assert(cs[0] == seq![t]);
    assert((p.exact)(node.op, cs) == Some(t));
    assert(law_node_exact(p, node, r, cs, n) == Some(t.push(0real)));
    assert(t.push(0real).len() != t.len());
}

} // verus!
