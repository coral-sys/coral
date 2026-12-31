//! Part 2 of the existence form: one extension of `big` per full node kind, law nodes, and the
//! step.
#![allow(
    unused_imports,
    reason = "each part of the split existence form takes the shared imports of exists.rs"
)]
use crate::optimization::eval::derive_proof::exists::*;
use super::invariant::*;
use super::cone::*;
use crate::optimization::eval::derive_proof::exact::*;
use crate::optimization::eval::derive_proof::exact2::*;
use crate::optimization::eval::derive_proof::exact3::*;
use crate::optimization::eval::expand_lemmas::dag::*;
use crate::optimization::eval::expand_lemmas::lemmas::*;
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

// ---------------------------------------------------------------- One extension per full kind
/// A leaf (sub 0): `big` names it at its ingress value or weight.
pub(crate) proof fn lemma_leaf_ref(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    u: ValueId,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        rewrites_ok(g1, cert),
        explains_optimized_graph(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        env.contains_key(u),
        !is_pad(g1, step_graph, u.step),
        u.node.sub == 0,
        g1.nodes.contains_key(u.node),
        derive(g1, cert).nodes[u.node].op == g1.nodes[u.node].op,
        is_leaf(g1, g1.nodes[u.node].op),
    ensures
        big.contains_key(base_val(u)),
{
    lemma_derive_fields(g1, cert);
    assert(base_id(u.node) == u.node);
    assert(base_val(u) == u);
    lemma_env_leaf(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    lemma_env_inst(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    let t = ok_value(env[u]);
    lemma_big_extend(p, g1, step_graph, ingress, weights, u, t, big);
}

/// A full node rewired from its non-leaf reference-graph node: its inputs are full nodes mirroring
/// the base's reference-graph inputs, so `big` names those, and the exact value over them is the
/// node's own value.
pub(crate) proof fn lemma_rewired_ref(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    u: ValueId,
    me: GraphNodeId,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        inputs_meet_induction_conclusion(p, g1, cert, step_graph, env, big, u),
        env.contains_key(u),
        !faults.contains(u),
        derive(g1, cert).nodes.contains_key(u.node),
        g1.nodes.contains_key(base_id(u.node)),
        derive(g1, cert).nodes[u.node] == rewire(
            cert,
            base_id(u.node),
            me,
            g1.nodes[base_id(u.node)],
        ),
        !is_leaf(g1, g1.nodes[base_id(u.node)].op),
        !is_pad(g1, step_graph, u.step),
    ensures
        big.contains_key(base_val(u)),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let bv = base_val(u);
    let nd = g1.nodes[b];
    let ids2 = input_ids(d, step_graph, u);
    let ids1 = input_ids(g1, step_graph, bv);
    let cs = reference_inputs(g1, step_graph, big, bv);
    lemma_big_ok(p, g1, step_graph, ingress, weights, big);
    lemma_derive_fields(g1, cert);
    lemma_rewire(cert, b, me, nd);
    lemma_ids_mirror(g1, cert, step_graph, u, me);
    assert(operator_graph_nodes_ok(g1));
    assert forall|i: int, j: int| 0 <= i < ids2.len() && 0 <= j < ids2[i].len() implies {
        &&& big.contains_key(ids1[i][j])
        &&& env[#[trigger] ids2[i][j]] == Outcome::Ok(ok_value(big[ids1[i][j]]))
    } by {
        assert(induction_conclusion(p, g1, cert, step_graph, env, big, ids2[i][j]));
        lemma_full_node_is_no_part(g1, cert, ids2[i][j]);
        if is_pad(g1, step_graph, ids2[i][j].step) {
            lemma_ref_pad(p, g1, step_graph, ingress, weights, big, base_val(ids2[i][j]));
        }
        lemma_img_full(p, g1, cert, step_graph, big, ids2[i][j]);
    }
    assert(reference_inputs_named(g1, step_graph, big, bv)) by {
        assert forall|i: int, j: int|
            0 <= i < ids1.len() && 0 <= j < ids1[i].len() implies big.contains_key(
            #[trigger] ids1[i][j],
        ) by {
            assert(big.contains_key(ids1[i][j]) && env[ids2[i][j]] == Outcome::Ok(
                ok_value(big[ids1[i][j]]),
            ));
        }
    }
    assert(all_ok(env, ids2));
    lemma_env_step(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    assert forall|i: int| 0 <= i < ids2.len() implies #[trigger] ok_values(env, ids2)[i]
        =~= cs[i] by {
        assert forall|j: int| 0 <= j < ids2[i].len() implies ok_values(env, ids2)[i][j]
            == cs[i][j] by {
            assert(env[ids2[i][j]] == Outcome::Ok(ok_value(big[ids1[i][j]])));
        }
    }
    assert(ok_values(env, ids2) =~= cs);
    lemma_env_inst(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    lemma_extend_op(p, g1, step_graph, ingress, weights, bv, big);
}

/// A non-leaf partition's combine: every part is defined over the base's reference inputs, which
/// `big` names, so the base's exact value is defined (`parts_defined`), and `big` names it.
pub(crate) proof fn lemma_combine_ref(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    u: ValueId,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        inputs_meet_induction_conclusion(p, g1, cert, step_graph, env, big, u),
        env.contains_key(u),
        !is_pad(g1, step_graph, u.step),
        u.node.sub == 0,
        g1.nodes.contains_key(u.node),
        partition_ops_of(g1, cert, u.node) is Some,
        !is_leaf(g1, g1.nodes[u.node].op),
        derive(g1, cert).nodes[u.node] == combine_node(
            u.node.base,
            partition_ops_of(g1, cert, u.node)->Some_0.combine,
            rewrite_of(cert, u.node)->Partition_parts.len(),
        ),
    ensures
        big.contains_key(base_val(u)),
{
    let d = derive(g1, cert);
    let b = u.node;
    let rw = rewrite_of(cert, b);
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let nd = g1.nodes[b];
    let cs = reference_inputs(g1, step_graph, big, u);
    let ids2 = input_ids(d, step_graph, u);
    assert(base_id(b) == b && base_val(u) == u);
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
    assert(po.parts.len() == rw->Partition_parts.len());
    assert(rw->Partition_parts.len() >= 1);
    lemma_derive_fields(g1, cert);
    lemma_now_steps(step_graph, u.step);
    assert forall|k: int| 0 <= k < po.parts.len() implies slices_defined(p, po, cs, k) && (
    #[trigger] (p.exact)(po.parts[k], part_inputs(p, po, cs, k))) is Some && reference_inputs_named(
        g1,
        step_graph,
        big,
        u,
    ) by {
        let pk = ValueId { step: u.step, node: nid(b.base, (k + 1) as nat) };
        assert(ids2[k][0] == pk);
        assert(induction_conclusion(p, g1, cert, step_graph, env, big, ids2[k][0]));
        assert(base_id(pk.node) == b);
        assert(base_val(pk) == u);
        assert(is_nonleaf_part(g1, cert, pk));
    }
    assert(reference_inputs_named(g1, step_graph, big, u)) by {
        assert(0 < po.parts.len());
        assert((p.exact)(po.parts[0], part_inputs(p, po, cs, 0)) is Some);
    }
    assert((g1.laws.partition)(nd.op, rw->Partition_axis, rw->Partition_extent, rw->Partition_parts)
        == Some(po));
    assert(parts_defined(p, nd.op, po, nd.inputs.len())) by {
        reveal(partitions_right);
    }
    reveal(parts_defined);
    assert((p.exact)(nd.op, cs) is Some);
    lemma_env_inst(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    lemma_extend_op(p, g1, step_graph, ingress, weights, u, big);
}

// ---------------------------------------------------------------- Law nodes
/// `law_node_exact_inputs` of a law node over `big`'s inputs of its base is the first `i` of its
/// optimized-graph input values (exact3's `lemma_law_ins`, from the induction facts instead of a
/// given reference).
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_law_inputs_from_invariant(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    u: ValueId,
    i: int,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        inputs_meet_induction_conclusion(p, g1, cert, step_graph, env, big, u),
        all_ok(env, input_ids(derive(g1, cert), step_graph, u)),
        !is_pad(g1, step_graph, u.step),
        derive(g1, cert).nodes.contains_key(u.node),
        law_of(g1, cert, base_id(u.node)) is Some,
        law_shape_ok(
            base_id(u.node),
            g1.nodes[base_id(u.node)],
            law_of(g1, cert, base_id(u.node))->Some_0.0,
        ),
        derive(g1, cert).nodes[u.node] == law_of(g1, cert, base_id(u.node))->Some_0.0[u.node],
        law_of(g1, cert, base_id(u.node))->Some_0.0.contains_key(u.node),
        0 <= i <= derive(g1, cert).nodes[u.node].inputs.len(),
    ensures
        law_node_exact_inputs(
            p,
            g1.nodes[base_id(u.node)],
            law_of(g1, cert, base_id(u.node))->Some_0.0,
            reference_inputs(g1, step_graph, big, base_val(u)),
            u.node,
            i,
        ) == Some(ok_values(env, input_ids(derive(g1, cert), step_graph, u)).take(i)),
    decreases i,
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let nd = g1.nodes[b];
    let r0 = law_of(g1, cert, b)->Some_0.0;
    let cs = reference_inputs(g1, step_graph, big, base_val(u));
    let ids2 = input_ids(d, step_graph, u);
    let vals = ok_values(env, ids2);
    if i <= 0 {
        assert(vals.take(0) =~= Seq::<Seq<Tensor>>::empty());
    } else {
        lemma_law_inputs_from_invariant(
            p,
            g1,
            cert,
            step_graph,
            cx,
            ingress,
            weights,
            faults,
            env,
            u,
            i - 1,
            big,
        );
        let inp = r0[u.node].inputs[i - 1];
        assert(vals.take(i) =~= vals.take(i - 1).push(vals[i - 1]));
        assert(ids2.len() == d.nodes[u.node].inputs.len());
        lemma_ext_pos(nd, inp);
        if ext_pos(nd, inp) is Some {
            let pos = ext_pos(nd, inp)->Some_0;
            lemma_law_input_ext_len(g1, cert, step_graph, u, i - 1);
            assert forall|j: int| 0 <= j < ids2[i - 1].len() implies ok_value(
                env[#[trigger] ids2[i - 1][j]],
            ) == cs[pos][j] by {
                lemma_law_ext_value(
                    p,
                    g1,
                    cert,
                    step_graph,
                    cx,
                    ingress,
                    weights,
                    faults,
                    env,
                    u,
                    i - 1,
                    j,
                    big,
                );
            }
            assert(vals[i - 1] =~= cs[pos]);
        } else {
            lemma_law_input_int(g1, cert, step_graph, u, i - 1);
            let x2 = ids2[i - 1][0];
            assert(induction_conclusion(p, g1, cert, step_graph, env, big, x2));
            assert(base_val(x2) == base_val(u));
            lemma_law_subs(g1, cert, b, inp.source);
            assert(law_int(g1, cert, x2));
            assert(vals[i - 1] =~= seq![ok_value(env[x2])]);
        }
    }
}

/// An external input member of a law node: `big` names it, at the node's input value.
pub(crate) proof fn lemma_law_ext_value(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    u: ValueId,
    i: int,
    j: int,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        inputs_meet_induction_conclusion(p, g1, cert, step_graph, env, big, u),
        derive(g1, cert).nodes.contains_key(u.node),
        law_of(g1, cert, base_id(u.node)) is Some,
        law_shape_ok(
            base_id(u.node),
            g1.nodes[base_id(u.node)],
            law_of(g1, cert, base_id(u.node))->Some_0.0,
        ),
        derive(g1, cert).nodes[u.node] == law_of(g1, cert, base_id(u.node))->Some_0.0[u.node],
        law_of(g1, cert, base_id(u.node))->Some_0.0.contains_key(u.node),
        0 <= i < input_ids(derive(g1, cert), step_graph, u).len(),
        0 <= j < input_ids(derive(g1, cert), step_graph, u)[i].len(),
        ext_pos(
            g1.nodes[base_id(u.node)],
            law_of(g1, cert, base_id(u.node))->Some_0.0[u.node].inputs[i],
        ) is Some,
    ensures
        ({
            let pos = ext_pos(
                g1.nodes[base_id(u.node)],
                law_of(g1, cert, base_id(u.node))->Some_0.0[u.node].inputs[i],
            )->Some_0;
            let x2 = input_ids(derive(g1, cert), step_graph, u)[i][j];
            &&& x2 == input_ids(g1, step_graph, base_val(u))[pos][j]
            &&& big.contains_key(x2)
            &&& ok_value(env[x2]) == reference_inputs(g1, step_graph, big, base_val(u))[pos][j]
        }),
{
    let x2 = input_ids(derive(g1, cert), step_graph, u)[i][j];
    lemma_big_ok(p, g1, step_graph, ingress, weights, big);
    lemma_law_input(g1, cert, step_graph, u, i, j);
    assert(induction_conclusion(p, g1, cert, step_graph, env, big, x2));
    lemma_full_node_is_no_part(g1, cert, x2);
    if is_pad(g1, step_graph, x2.step) {
        lemma_ref_pad(p, g1, step_graph, ingress, weights, big, x2);
    }
    lemma_img_full(p, g1, cert, step_graph, big, x2);
}

/// A law node: its value is its law value over `big`'s inputs of its base; at the law's top (sub
/// 0), whose base inputs `big` names, `law_defined_ok` makes the base's exact value defined, `big`
/// names it, and `law_exact_ok` makes the node's value that reference.
pub(crate) proof fn lemma_law_ref(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    u: ValueId,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        inputs_meet_induction_conclusion(p, g1, cert, step_graph, env, big, u),
        env.contains_key(u),
        !faults.contains(u),
        !is_pad(g1, step_graph, u.step),
        derive(g1, cert).nodes.contains_key(u.node),
        law_own(g1, cert, u.node),
        u.node.sub == 0 ==> reference_inputs_named(g1, step_graph, big, base_val(u)),
    ensures
        induction_conclusion(p, g1, cert, step_graph, env, big, u),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let bv = base_val(u);
    let nd = g1.nodes[b];
    let r0 = law_of(g1, cert, b)->Some_0.0;
    let cs = reference_inputs(g1, step_graph, big, bv);
    let ids2 = input_ids(d, step_graph, u);
    lemma_big_ok(p, g1, step_graph, ingress, weights, big);
    lemma_derive_fields(g1, cert);
    lemma_law_facts(p, g1, cert, u.node);
    lemma_env_step(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    assert(all_ok(env, ids2));
    lemma_law_inputs_from_invariant(
        p,
        g1,
        cert,
        step_graph,
        cx,
        ingress,
        weights,
        faults,
        env,
        u,
        d.nodes[u.node].inputs.len() as int,
        big,
    );
    assert(ok_values(env, ids2).take(ids2.len() as int) =~= ok_values(env, ids2));
    assert(law_node_exact(p, nd, r0, cs, u.node) == (p.exact)(r0[u.node].op, ok_values(env, ids2)));
    if u.node.sub == 0 {
        assert(u.node == b && bv == u);
        assert(law_defined_ok(p, b, nd, r0));
        assert((p.exact)(nd.op, cs) is Some);
        assert(law_exact_ok(p, b, nd, r0));
        lemma_env_inst(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
        lemma_extend_op(p, g1, step_graph, ingress, weights, bv, big);
        lemma_img_full(p, g1, cert, step_graph, big, u);
        assert(!law_int(g1, cert, u) && !is_nonleaf_part(g1, cert, u));
    } else {
        assert(law_int(g1, cert, u) && !is_nonleaf_part(g1, cert, u));
    }
}

/// At a law top `u` in the cone: every reference-graph input of its base is read by a node of its
/// law cone (`laws_cover`), which sits inside the cone at `u`'s step, so the induction (at a lower
/// measure) has `big` name it.
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_law_named(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    a: ISet<ValueId>,
    r1: spec_fn(GraphNodeId) -> nat,
    u: ValueId,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        ranked_by(g1, r1),
        cone_ok(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a),
        a.contains(u),
        !is_pad(g1, step_graph, u.step),
        derive(g1, cert).nodes.contains_key(u.node),
        law_of(g1, cert, base_id(u.node)) is Some,
        u.node.sub == 0,
    ensures
        reference_inputs_named(g1, step_graph, big, base_val(u)),
    decreases
            value_definition_rank(g1, step_graph, u.step),
            optimized_graph_rank(g1, cert, r1)(u.node),
            1nat,
{
    let b = base_id(u.node);
    let bv = base_val(u);
    let nd = g1.nodes[b];
    let r0 = law_of(g1, cert, b)->Some_0.0;
    let ids1 = input_ids(g1, step_graph, bv);
    assert(u.node == b && bv == u);
    lemma_law_cone_in(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a, u);
    assert(law_covers(b, nd, r0));
    assert(operator_graph_nodes_ok(g1));
    assert forall|pos: int, j: int|
        0 <= pos < ids1.len() && 0 <= j < ids1[pos].len() implies big.contains_key(
        #[trigger] ids1[pos][j],
    ) by {
        assert(0 <= pos < nd.inputs.len());
        assert(law_reads(b, nd, r0, nd.inputs[pos]));
        let (m, i): (GraphNodeId, int) = choose|m: GraphNodeId, i: int|
            #![trigger law_cone(b, nd, r0).contains(m), r0[m].inputs[i]]
            law_cone(b, nd, r0).contains(m) && r0.contains_key(m) && 0 <= i < r0[m].inputs.len()
                && r0[m].inputs[i] == nd.inputs[pos];
        let xm = ValueId { step: u.step, node: m };
        let x2 = lemma_law_reader(
            p,
            g1,
            cert,
            step_graph,
            cx,
            ingress,
            weights,
            faults,
            env,
            a,
            u,
            m,
            i,
            pos,
            j,
        );
        lemma_image_meas(g1, cert, step_graph, r1, u, (pos, j), x2);
        lemma_cone_value_has_image(
            p,
            g1,
            cert,
            step_graph,
            cx,
            ingress,
            weights,
            faults,
            env,
            a,
            r1,
            x2,
            big,
        );
        lemma_full_node_is_no_part(g1, cert, x2);
    }
}

/// Law node `m` of `u`'s law cone reads input `pos` of `u`'s base at its input `i`: member `j` of
/// that input is the base's reference-graph input member, in the cone.
pub(crate) proof fn lemma_law_reader(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    a: ISet<ValueId>,
    u: ValueId,
    m: GraphNodeId,
    i: int,
    pos: int,
    j: int,
) -> (x2: ValueId)
    requires
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        cone_ok(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a),
        !is_pad(g1, step_graph, u.step),
        derive(g1, cert).nodes.contains_key(u.node),
        law_of(g1, cert, base_id(u.node)) is Some,
        u.node.sub == 0,
        a.contains(ValueId { step: u.step, node: m }),
        law_of(g1, cert, base_id(u.node))->Some_0.0.contains_key(m),
        0 <= i < law_of(g1, cert, base_id(u.node))->Some_0.0[m].inputs.len(),
        0 <= pos < g1.nodes[base_id(u.node)].inputs.len(),
        law_of(g1, cert, base_id(u.node))->Some_0.0[m].inputs[i] == g1.nodes[base_id(
            u.node,
        )].inputs[pos],
        0 <= j < input_ids(g1, step_graph, base_val(u))[pos].len(),
    ensures
        x2 == input_ids(g1, step_graph, base_val(u))[pos][j],
        a.contains(x2),
        x2.node.sub == 0 && base_id(x2.node) == x2.node,
{
    let b = base_id(u.node);
    let nd = g1.nodes[b];
    let r0 = law_of(g1, cert, b)->Some_0.0;
    let xm = ValueId { step: u.step, node: m };
    let d = derive(g1, cert);
    lemma_cone_at(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a, xm);
    lemma_env_node(p, g1, cert, step_graph, cx, ingress, weights, faults, env, xm);
    assert(r0.contains_key(m));
    lemma_law_facts(p, g1, cert, u.node);
    assert(m.base == b.base);
    assert(base_id(m) == b);
    lemma_law_subs(g1, cert, b, m);
    lemma_law_facts(p, g1, cert, m);
    assert(base_val(xm) == base_val(u));
    let inp = r0[m].inputs[i];
    lemma_ext_pos(nd, inp);
    assert(ext_pos(nd, inp) is Some);
    let pos2 = ext_pos(nd, inp)->Some_0;
    lemma_law_input_ext_len(g1, cert, step_graph, xm, i);
    assert(nd.inputs[pos2] == nd.inputs[pos]);
    assert(input_ids(g1, step_graph, base_val(u))[pos2] == input_ids(
        g1,
        step_graph,
        base_val(u),
    )[pos]);
    lemma_law_input(g1, cert, step_graph, xm, i, j);
    let x2 = input_ids(d, step_graph, xm)[i][j];
    assert(a.contains(x2));
    x2
}

/// The law cone of a law top `u` in the cone lies in the cone at `u`'s step.
pub(crate) proof fn lemma_law_cone_in(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    a: ISet<ValueId>,
    u: ValueId,
)
    requires
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        cone_ok(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a),
        a.contains(u),
        !is_pad(g1, step_graph, u.step),
        derive(g1, cert).nodes.contains_key(u.node),
        law_of(g1, cert, base_id(u.node)) is Some,
        u.node.sub == 0,
    ensures
        forall|m: GraphNodeId| #[trigger]
            law_cone(u.node, g1.nodes[u.node], law_of(g1, cert, u.node)->Some_0.0).contains(m)
                ==> a.contains(ValueId { step: u.step, node: m }),
{
    let b = u.node;
    let nd = g1.nodes[b];
    let r0 = law_of(g1, cert, b)->Some_0.0;
    let t = ISet::new(|m: GraphNodeId| a.contains(ValueId { step: u.step, node: m }));
    assert(base_id(u.node) == b);
    assert(law_closed(nd, r0, t)) by {
        assert forall|m: GraphNodeId, i: int|
            #![trigger t.contains(m), r0[m].inputs[i]]
            t.contains(m) && r0.contains_key(m) && 0 <= i < r0[m].inputs.len() && ext_pos(
                nd,
                r0[m].inputs[i],
            ) is None implies t.contains(r0[m].inputs[i].source) by {
            let xm = ValueId { step: u.step, node: m };
            lemma_cone_at(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a, xm);
            lemma_env_node(p, g1, cert, step_graph, cx, ingress, weights, faults, env, xm);
            lemma_law_facts(p, g1, cert, u.node);
            assert(m.base == b.base);
            assert(base_id(m) == b);
            lemma_law_subs(g1, cert, b, m);
            lemma_law_facts(p, g1, cert, m);
            lemma_law_input_int(g1, cert, step_graph, xm, i);
            assert(input_ids(derive(g1, cert), step_graph, xm)[i][0] == ValueId {
                step: u.step,
                node: r0[m].inputs[i].source,
            });
        }
    }
    assert(t.contains(b));
    assert forall|m: GraphNodeId| #[trigger] law_cone(b, nd, r0).contains(m) implies a.contains(
        ValueId { step: u.step, node: m },
    ) by {
        assert(t.contains(m));
    }
}

// ---------------------------------------------------------------- The step and the induction
/// The step, by the node's kind: `big` names the base value (for a part, the inputs of its base),
/// and the step lemma of that kind gives the image.
pub(crate) proof fn lemma_def_step(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    r1: spec_fn(GraphNodeId) -> nat,
    u: ValueId,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        ranked_by(g1, r1),
        !is_pad(g1, step_graph, u.step) && law_of(g1, cert, base_id(u.node)) is Some && u.node.sub
            == 0 ==> reference_inputs_named(g1, step_graph, big, base_val(u)),
        !is_pad(g1, step_graph, u.step) && is_nonleaf_part(g1, cert, u) ==> chain_named(
            g1,
            cert,
            step_graph,
            big,
            u,
        ),
        !is_pad(g1, step_graph, u.step) ==> inputs_meet_induction_conclusion(
            p,
            g1,
            cert,
            step_graph,
            env,
            big,
            u,
        ),
        env.contains_key(u),
        !faults.contains(u),
        derive(g1, cert).nodes.contains_key(u.node),
    ensures
        induction_conclusion(p, g1, cert, step_graph, env, big, u),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let nd = g1.nodes[b];
    let x = d.nodes[u.node];
    let ids2 = input_ids(d, step_graph, u);
    lemma_big_ok(p, g1, step_graph, ingress, weights, big);
    if is_pad(g1, step_graph, u.step) {
        // A padding value: zero, its image; `big` names its base value at zero.
        lemma_env_pad(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
        lemma_env_inst(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
        assert(base_val(u).step == u.step);
        lemma_extend_pad(p, g1, step_graph, ingress, weights, base_val(u), big);
        return;
    }
    if law_own(g1, cert, u.node) {
        lemma_law_ref(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u, big);
        return;
    }
    lemma_classify(g1, cert, u.node);
    lemma_derive_fields(g1, cert);
    assert(rewrite_of(cert, b) is ProvedLaw ==> u.node.sub > rewrite_sub_count(cert, b)) by {
        if rewrite_of(cert, b) is ProvedLaw {
            assert(cert.rewrites.contains_key(b));
            assert(rewrite_ok(g1, b, cert.rewrites[b]));
        }
    }
    assert(!law_int(g1, cert, u));
    assert forall|i: int, j: int| 0 <= i < ids2.len() && 0 <= j < ids2[i].len() implies {
        &&& image_outside_laws(p, g1, cert, step_graph, big, ids2[i][j]) is Some
        &&& env[#[trigger] ids2[i][j]] == Outcome::Ok(
            image_outside_laws(p, g1, cert, step_graph, big, ids2[i][j])->Some_0,
        )
    } by {
        lemma_input_meas(g1, cert, step_graph, r1, u, i, j);
        assert(induction_conclusion(p, g1, cert, step_graph, env, big, ids2[i][j]));
    }
    if u.node.sub > rewrite_sub_count(cert, b) {
        // A slice reads its source's full value at the current step: `big` names it.
        lemma_now_steps(step_graph, u.step);
        let whole = ValueId { step: u.step, node: b };
        assert(ids2[0][0] == whole);
        assert(induction_conclusion(p, g1, cert, step_graph, env, big, ids2[0][0]));
        assert(!is_nonleaf_part(g1, cert, whole));
        assert(base_val(whole) == base_val(u));
        assert(!is_nonleaf_part(g1, cert, u));
    } else if partition_ops_of(g1, cert, b) is Some {
        assert(cert.rewrites.contains_key(b));
        assert(!is_leaf(g1, nd.op));
        if u.node.sub == 0 {
            assert(b == u.node);
            lemma_combine_ref(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u, big);
            assert(!is_nonleaf_part(g1, cert, u));
        } else {
            lemma_part_image_from_invariant(
                p,
                g1,
                cert,
                step_graph,
                cx,
                ingress,
                weights,
                faults,
                env,
                big,
                u,
            );
            return;
        }
    } else {
        let me = if rewrite_of(cert, b) is Replicate {
            u.node
        } else {
            b
        };
        assert(x == rewire(cert, b, me, nd));
        lemma_rewire(cert, b, me, nd);
        assert(full_node(cert, u.node));
        lemma_full_node_is_no_part(g1, cert, u);
        if is_leaf(g1, nd.op) {
            if rewrite_of(cert, b) is Replicate {
                assert(cert.rewrites.contains_key(b));
                assert(rewrite_ok(g1, b, cert.rewrites[b]));
            }
            assert(u.node == b);
            lemma_leaf_ref(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u, big);
        } else {
            lemma_rewired_ref(
                p,
                g1,
                cert,
                step_graph,
                cx,
                ingress,
                weights,
                faults,
                env,
                u,
                me,
                big,
            );
        }
    }
    assert(step_pre(p, g1, cert, step_graph, cx, ingress, weights, faults, env, big, u));
    lemma_step(p, g1, cert, step_graph, cx, ingress, weights, faults, env, big, u);
}

} // verus!
