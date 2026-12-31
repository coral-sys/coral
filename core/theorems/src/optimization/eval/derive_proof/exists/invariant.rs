//! Part 2 of the existence form: the induction invariant, small facts, and a part's input facts.
#![allow(
    unused_imports,
    reason = "each part of the split existence form takes the shared imports of exists.rs"
)]
use crate::optimization::eval::derive_proof::exists::*;
use super::kinds::*;
use super::cone::*;
use crate::optimization::eval::derive_proof::exact::*;
use crate::optimization::eval::derive_proof::exact2::*;
use crate::optimization::eval::derive_proof::exact3::*;
use crate::optimization::eval::expand_lemmas::lemmas::*;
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

// ---------------------------------------------------------------- The invariant
/// `u` is a part of a non-leaf partition: its image reads only its base's reference-graph inputs,
/// never the base value.
pub open spec fn is_nonleaf_part(g1: OperatorGraph, cert: RewriteCert, u: ValueId) -> bool {
    let b = base_id(u.node);
    &&& partition_ops_of(g1, cert, b) is Some
    &&& 1 <= u.node.sub <= rewrite_of(cert, b)->Partition_parts.len()
    &&& !is_leaf(g1, g1.nodes[b].op)
}

/// `e` names every reference-graph input of `bv`.
pub open spec fn reference_inputs_named(
    g1: OperatorGraph,
    step_graph: StepGraph,
    e: Env,
    bv: ValueId,
) -> bool {
    forall|i: int, j: int|
        0 <= i < input_ids(g1, step_graph, bv).len() && 0 <= j < input_ids(
            g1,
            step_graph,
            bv,
        )[i].len() ==> e.contains_key(#[trigger] input_ids(g1, step_graph, bv)[i][j])
}

/// Part `u` is defined over its base's reference inputs: its slices and its op.
pub open spec fn part_def(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    e: Env,
    u: ValueId,
) -> bool {
    let po = partition_ops_of(g1, cert, base_id(u.node))->Some_0;
    let cs = reference_inputs(g1, step_graph, e, base_val(u));
    let k = u.node.sub - 1;
    &&& slices_defined(p, po, cs, k)
    &&& (p.exact)(po.parts[k], part_inputs(p, po, cs, k)) is Some
}

/// What the induction gives a clean named optimized-graph value: its image, and `e` names its base
/// value (a part: its base's inputs, and it is defined).
pub open spec fn induction_conclusion(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    env: Env,
    e: Env,
    u: ValueId,
) -> bool {
    if is_pad(g1, step_graph, u.step) {
        e.contains_key(base_val(u)) && step_post(p, g1, cert, step_graph, env, e, u)
    } else if is_nonleaf_part(g1, cert, u) {
        reference_inputs_named(g1, step_graph, e, base_val(u)) && part_def(
            p,
            g1,
            cert,
            step_graph,
            e,
            u,
        ) && step_post(p, g1, cert, step_graph, env, e, u)
    } else if law_int(g1, cert, u) {
        law_post(p, g1, cert, step_graph, env, e, u)
    } else {
        e.contains_key(base_val(u)) && step_post(p, g1, cert, step_graph, env, e, u)
    }
}

/// The premises every step reads.
pub open spec fn induction_premises(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
) -> bool {
    &&& rewrites_ok(g1, cert)
    &&& laws_right(p, g1, cert)
    &&& laws_cover(g1, cert)
    &&& operator_graph_shape_ok(derive(g1, cert))
    &&& exact_policy(p)
    &&& partitions_right(p, g1, cert)
    &&& exact_lens_ok(p, g1, step_graph)
    &&& pad_slices_ok(p, g1, cert, step_graph)
    &&& explains_optimized_graph(p, g1, cert, step_graph, cx, ingress, weights, faults, env)
}

/// The induction hypothesis on `u`'s optimized-graph inputs.
pub open spec fn inputs_meet_induction_conclusion(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    env: Env,
    e: Env,
    u: ValueId,
) -> bool {
    forall|i: int, j: int|
        0 <= i < input_ids(derive(g1, cert), step_graph, u).len() && 0 <= j < input_ids(
            derive(g1, cert),
            step_graph,
            u,
        )[i].len() ==> induction_conclusion(
            p,
            g1,
            cert,
            step_graph,
            env,
            e,
            #[trigger] input_ids(derive(g1, cert), step_graph, u)[i][j],
        )
}

/// `e` names the producer of every chained input of part `u` (the value its parts stand for).
pub open spec fn chain_named(
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    e: Env,
    u: ValueId,
) -> bool {
    let b = base_id(u.node);
    let ids1 = input_ids(g1, step_graph, base_val(u));
    forall|i: int, j: int|
        0 <= i < ids1.len() && 0 <= j < ids1[i].len() && sliced(
            partition_ops_of(g1, cert, b)->Some_0,
            i,
        ) && chained(
            g1,
            cert,
            partition_ops_of(g1, cert, b)->Some_0,
            g1.nodes[b].inputs[i].source,
            i,
        ) ==> e.contains_key(#[trigger] ids1[i][j])
}

// ---------------------------------------------------------------- Small facts
/// A named reference value has the reference graph's length.
pub proof fn lemma_ref_len(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    e: Env,
    v: ValueId,
)
    requires
        operator_graph_wf(g1),
        is_reference_env(p, g1, step_graph, ingress, weights, e),
        e.contains_key(v),
    ensures
        e[v] is Ok,
        ok_value(e[v]).len() == (g1.lens)(v),
{
    lemma_ref_ok(p, g1, step_graph, ingress, weights, e, v);
    reveal(is_reference_env);
    assert(node_ok(
        exact_reference_context(p, g1, step_graph, ingress, weights),
        ISet::empty(),
        e,
        v,
    ));
}

/// The reference values of named inputs have the lengths the reference graph gives them.
pub proof fn lemma_cs_shaped(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    e: Env,
    bv: ValueId,
)
    requires
        operator_graph_wf(g1),
        is_reference_env(p, g1, step_graph, ingress, weights, e),
        reference_inputs_named(g1, step_graph, e, bv),
    ensures
        inputs_have_graph_lengths(g1, step_graph, bv, reference_inputs(g1, step_graph, e, bv)),
        all_ok(e, input_ids(g1, step_graph, bv)),
{
    let ids = input_ids(g1, step_graph, bv);
    let cs = reference_inputs(g1, step_graph, e, bv);
    assert forall|i: int, j: int| 0 <= i < ids.len() && 0 <= j < ids[i].len() implies (
    #[trigger] cs[i][j]).len() == (g1.lens)(ids[i][j]) && e[ids[i][j]] is Ok by {
        lemma_ref_len(p, g1, step_graph, ingress, weights, e, ids[i][j]);
    }
    assert forall|i: int, j: int| 0 <= i < ids.len() && 0 <= j < ids[i].len() implies (
    #[trigger] e[ids[i][j]]) is Ok by {
        assert(cs[i][j].len() == (g1.lens)(ids[i][j]));
    }
}

/// A named optimized-graph value's base value is instantiated in the reference graph, and an `Ok`
/// named value has the optimized graph's length.
pub proof fn lemma_env_inst(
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
)
    requires
        rewrites_ok(g1, cert),
        explains_optimized_graph(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        env.contains_key(u),
    ensures
        instantiated(g1, step_graph, base_val(u)),
        env[u] is Ok ==> ok_value(env[u]).len() == (derive(g1, cert).lens)(u),
{
    reveal(explains_optimized_graph);
    let w2 = optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights);
    assert(node_ok(w2, faults, env, u));
    lemma_derive_fields(g1, cert);
    lemma_classify(g1, cert, u.node);
}

/// **Extending `big` by a non-leaf value** whose inputs it names and whose exact value over them is
/// defined (the length is `exact_lens_ok`'s).
pub proof fn lemma_extend_op(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    v: ValueId,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        operator_graph_wf(g1),
        exact_lens_ok(p, g1, step_graph),
        instantiated(g1, step_graph, v),
        !is_pad(g1, step_graph, v.step),
        !is_leaf(g1, g1.nodes[v.node].op),
        reference_inputs_named(g1, step_graph, big, v),
        (p.exact)(g1.nodes[v.node].op, reference_inputs(g1, step_graph, big, v)) is Some,
    ensures
        big.contains_key(v),
        big[v] == Outcome::Ok(
            (p.exact)(g1.nodes[v.node].op, reference_inputs(g1, step_graph, big, v))->Some_0,
        ),
{
    let cs = reference_inputs(g1, step_graph, big, v);
    lemma_big_ok(p, g1, step_graph, ingress, weights, big);
    lemma_cs_shaped(p, g1, step_graph, ingress, weights, big, v);
    assert(inputs_have_graph_lengths(g1, step_graph, v, cs));
    assert(operator_graph_nodes_ok(g1));
    assert(g1.kinds.contains_key(g1.nodes[v.node].op));
    lemma_big_extend(
        p,
        g1,
        step_graph,
        ingress,
        weights,
        v,
        (p.exact)(g1.nodes[v.node].op, cs)->Some_0,
        big,
    );
}

/// **Extending `big` by a padding value**: zero of its length.
pub proof fn lemma_extend_pad(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    v: ValueId,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        operator_graph_wf(g1),
        instantiated(g1, step_graph, v),
        is_pad(g1, step_graph, v.step),
    ensures
        big.contains_key(v),
        big[v] == Outcome::Ok(zero_tensor((g1.lens)(v))),
{
    lemma_big_extend(p, g1, step_graph, ingress, weights, v, zero_tensor((g1.lens)(v)), big);
}

/// A full node is not a part of a non-leaf partition.
pub proof fn lemma_full_node_is_no_part(g1: OperatorGraph, cert: RewriteCert, u: ValueId)
    requires
        full_node(cert, u.node),
    ensures
        !is_nonleaf_part(g1, cert, u),
        !law_int(g1, cert, u),
{
}

/// `u` is an internal node of a law: one that the law adds, not a slice of its result.
pub open spec fn law_int(g1: OperatorGraph, cert: RewriteCert, u: ValueId) -> bool {
    law_own(g1, cert, u.node) && u.node.sub > 0
}

/// A law node's value is its law value over `e`'s inputs of its base.
pub open spec fn law_post(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    env: Env,
    e: Env,
    u: ValueId,
) -> bool {
    let b = base_id(u.node);
    let lx = law_node_exact(
        p,
        g1.nodes[b],
        law_of(g1, cert, b)->Some_0.0,
        reference_inputs(g1, step_graph, e, base_val(u)),
        u.node,
    );
    &&& lx is Some
    &&& env[u] == Outcome::Ok(lx->Some_0)
}

// ---------------------------------------------------------------- A part's input facts
// `e` names each reference-graph input of the base, and a sliced input's slice is defined. The
// image itself is `lemma_step_part_in` of `exact2`, which asks for these facts and not for a
// reference value of the base.
/// The shape of input `i`, member `j` of part `u`: the optimized-graph member `x2` stands for the
/// reference-graph member `y` (same step); a sliced, unchained member is the source's slice of
/// `u`'s index (not a part); an unsliced one is a full node.
pub(crate) proof fn lemma_member_shape(
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    u: ValueId,
    i: int,
    j: int,
)
    requires
        rewrites_ok(g1, cert),
        derive(g1, cert).nodes.contains_key(u.node),
        g1.nodes.contains_key(base_id(u.node)),
        is_nonleaf_part(g1, cert, u),
        derive(g1, cert).nodes[u.node] == part_node(
            g1,
            cert,
            base_id(u.node),
            partition_ops_of(g1, cert, base_id(u.node))->Some_0,
            (u.node.sub - 1) as nat,
        ),
        0 <= i < g1.nodes[base_id(u.node)].inputs.len(),
        0 <= j < input_ids(g1, step_graph, base_val(u))[i].len(),
    ensures
        ({
            let ids2 = input_ids(derive(g1, cert), step_graph, u);
            let ids1 = input_ids(g1, step_graph, base_val(u));
            let po = partition_ops_of(g1, cert, base_id(u.node))->Some_0;
            let s = g1.nodes[base_id(u.node)].inputs[i].source;
            let k = u.node.sub - 1;
            &&& i < ids2.len() && j < ids2[i].len()
            &&& base_val(ids2[i][j]) == ids1[i][j]
            &&& ids2[i][j].step == ids1[i][j].step
            &&& ids1[i][j].node == s
            &&& g1.nodes.contains_key(s) && s.sub == 0
            &&& (sliced(po, i) && !chained(g1, cert, po, s, i)) ==> {
                &&& !is_nonleaf_part(g1, cert, ids2[i][j])
                &&& ids2[i][j].node.sub > rewrite_sub_count(cert, s)
                &&& slice_op_of(cert, s, ids2[i][j].node) == po.in_slices[i]->Some_0[k]
            }
            &&& !sliced(po, i) ==> full_node(cert, ids2[i][j].node) && !is_nonleaf_part(
                g1,
                cert,
                ids2[i][j],
            )
            &&& !law_int(g1, cert, ids2[i][j])
        }),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let bv = base_val(u);
    let nd = g1.nodes[b];
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let k = (u.node.sub - 1) as nat;
    let ids2 = input_ids(d, step_graph, u);
    let ids1 = input_ids(g1, step_graph, bv);
    let s = nd.inputs[i].source;
    let y = ids1[i][j];
    assert(operator_graph_nodes_ok(g1));
    assert(g1.nodes.contains_key(s));
    assert(s.sub == 0);
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
    let inp = part_input(g1, cert, b, po, k, i);
    assert(d.nodes[u.node].inputs[i] == inp);
    let x2 = ids2[i][j];
    assert(x2 == ValueId { step: y.step, node: inp.source });
    assert(y == ValueId { step: y.step, node: s });
    if sliced(po, i) && !chained(g1, cert, po, s, i) {
        let ops = po.in_slices[i]->Some_0;
        assert(po.in_axes[i] is Some <==> po.in_slices[i] is Some);
        assert(slice_ops_listed(g1, po.in_slices[i], rewrite_of(cert, b)->Partition_parts.len()));
        assert(base_id(s) == s);
        assert(slice_op_of(cert, s, x2.node) == ops[k as int]);
        assert(x2.node.sub > rewrite_sub_count(cert, s));
    } else if !sliced(po, i) {
        lemma_read_of(cert, b, nid(b.base, k + 1), i as nat, s);
        lemma_full_node_is_no_part(g1, cert, x2);
    } else {
        assert(partition_ops_of(g1, cert, s) is Some);
        assert(rewrite_of(cert, s) is Partition);
    }
}

/// A padded member of part `u`'s input `i`: `e` names it at zeros, and the plan's slice op is
/// defined on those zeros (`pad_slices_ok`).
pub(crate) proof fn lemma_pad_member(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    e: Env,
    u: ValueId,
    i: int,
    j: int,
)
    requires
        rewrites_ok(g1, cert),
        exact_policy(p),
        pad_slices_ok(p, g1, cert, step_graph),
        is_reference_env(p, g1, step_graph, ingress, weights, e),
        g1.nodes.contains_key(base_id(u.node)),
        is_nonleaf_part(g1, cert, u),
        0 <= i < g1.nodes[base_id(u.node)].inputs.len(),
        0 <= j < input_ids(g1, step_graph, base_val(u))[i].len(),
        e.contains_key(input_ids(g1, step_graph, base_val(u))[i][j]),
        instantiated(g1, step_graph, input_ids(g1, step_graph, base_val(u))[i][j]),
        is_pad(g1, step_graph, input_ids(g1, step_graph, base_val(u))[i][j].step),
    ensures
        ({
            let po = partition_ops_of(g1, cert, base_id(u.node))->Some_0;
            let cs = reference_inputs(g1, step_graph, e, base_val(u));
            &&& sliced(po, i) ==> ((p.exact)(
                po.in_slices[i]->Some_0[u.node.sub - 1],
                seq![seq![cs[i][j]]],
            )) is Some
            &&& pad_slice_defined(p, g1, cert, step_graph, u, i, j)
        }),
{
    let b = base_id(u.node);
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let ids1 = input_ids(g1, step_graph, base_val(u));
    let cs = reference_inputs(g1, step_graph, e, base_val(u));
    let y = ids1[i][j];
    assert(operator_graph_nodes_ok(g1));
    assert(y.node == g1.nodes[b].inputs[i].source);
    lemma_ref_ok(p, g1, step_graph, ingress, weights, e, y);
    assert(cs[i][j] == ok_value(e[y]));
    if sliced(po, i) {
        assert(cert.rewrites.contains_key(b));
        assert(rewrite_ok(g1, b, cert.rewrites[b]));
        assert(instantiated(
            g1,
            step_graph,
            ValueId { step: y.step, node: g1.nodes[b].inputs[i].source },
        ));
        assert(po.in_axes[i] is Some <==> po.in_slices[i] is Some);
        assert(po.parts.len() == rewrite_of(cert, b)->Partition_parts.len());
    }
}

/// Input `i`, member `j` of part `u`: `e` names the reference-graph member (the induction fact at
/// the optimized-graph member, or the chained producer's naming), and its step instantiates it.
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_member_env(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    e: Env,
    u: ValueId,
    i: int,
    j: int,
)
    requires
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        is_reference_env(p, g1, step_graph, ingress, weights, e),
        inputs_meet_induction_conclusion(p, g1, cert, step_graph, env, e, u),
        derive(g1, cert).nodes.contains_key(u.node),
        g1.nodes.contains_key(base_id(u.node)),
        is_nonleaf_part(g1, cert, u),
        chain_named(g1, cert, step_graph, e, u),
        env.contains_key(u),
        !is_pad(g1, step_graph, u.step),
        derive(g1, cert).nodes[u.node] == part_node(
            g1,
            cert,
            base_id(u.node),
            partition_ops_of(g1, cert, base_id(u.node))->Some_0,
            (u.node.sub - 1) as nat,
        ),
        0 <= i < g1.nodes[base_id(u.node)].inputs.len(),
        0 <= j < input_ids(g1, step_graph, base_val(u))[i].len(),
    ensures
        e.contains_key(input_ids(g1, step_graph, base_val(u))[i][j]),
        instantiated(g1, step_graph, input_ids(g1, step_graph, base_val(u))[i][j]),
        ({
            let po = partition_ops_of(g1, cert, base_id(u.node))->Some_0;
            let y = input_ids(g1, step_graph, base_val(u))[i][j];
            !is_pad(g1, step_graph, y.step) && sliced(po, i) && !chained(
                g1,
                cert,
                po,
                g1.nodes[base_id(u.node)].inputs[i].source,
                i,
            ) ==> ((p.exact)(
                po.in_slices[i]->Some_0[u.node.sub - 1],
                seq![seq![reference_inputs(g1, step_graph, e, base_val(u))[i][j]]],
            )) is Some
        }),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let k = (u.node.sub - 1) as nat;
    let ids2 = input_ids(d, step_graph, u);
    let y = input_ids(g1, step_graph, base_val(u))[i][j];
    lemma_member_shape(g1, cert, step_graph, u, i, j);
    let x2 = ids2[i][j];
    assert(induction_conclusion(p, g1, cert, step_graph, env, e, x2));
    lemma_derive_fields(g1, cert);
    assert(computed_kind(g1, po.parts[k as int]));
    lemma_env_step(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    assert(env.contains_key(x2));
    lemma_env_inst(p, g1, cert, step_graph, cx, ingress, weights, faults, env, x2);
    assert(e.contains_key(y));
    assert(reference_inputs(g1, step_graph, e, base_val(u))[i][j] == ok_value(e[y]));
}

#[verifier::spinoff_prover]
pub(crate) proof fn lemma_part_member_from_invariant(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    e: Env,
    u: ValueId,
    i: int,
    j: int,
)
    requires
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        is_reference_env(p, g1, step_graph, ingress, weights, e),
        inputs_meet_induction_conclusion(p, g1, cert, step_graph, env, e, u),
        derive(g1, cert).nodes.contains_key(u.node),
        g1.nodes.contains_key(base_id(u.node)),
        is_nonleaf_part(g1, cert, u),
        chain_named(g1, cert, step_graph, e, u),
        env.contains_key(u),
        !is_pad(g1, step_graph, u.step),
        derive(g1, cert).nodes[u.node] == part_node(
            g1,
            cert,
            base_id(u.node),
            partition_ops_of(g1, cert, base_id(u.node))->Some_0,
            (u.node.sub - 1) as nat,
        ),
        0 <= i < g1.nodes[base_id(u.node)].inputs.len(),
        0 <= j < input_ids(g1, step_graph, base_val(u))[i].len(),
    ensures
        ({
            let ids2 = input_ids(derive(g1, cert), step_graph, u);
            let ids1 = input_ids(g1, step_graph, base_val(u));
            let po = partition_ops_of(g1, cert, base_id(u.node))->Some_0;
            let cs = reference_inputs(g1, step_graph, e, base_val(u));
            let k = u.node.sub - 1;
            &&& i < ids2.len() && j < ids2[i].len()
            &&& e.contains_key(ids1[i][j])
            &&& sliced(po, i) ==> ((p.exact)(
                po.in_slices[i]->Some_0[k],
                seq![seq![cs[i][j]]],
            )) is Some
            &&& pad_slice_defined(p, g1, cert, step_graph, u, i, j)
        }),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let bv = base_val(u);
    let nd = g1.nodes[b];
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let k = (u.node.sub - 1) as nat;
    let ids2 = input_ids(d, step_graph, u);
    let ids1 = input_ids(g1, step_graph, bv);
    let cs = reference_inputs(g1, step_graph, e, bv);
    let s = nd.inputs[i].source;
    let y = ids1[i][j];
    lemma_member_shape(g1, cert, step_graph, u, i, j);
    lemma_member_env(p, g1, cert, step_graph, cx, ingress, weights, faults, env, e, u, i, j);
    if is_pad(g1, step_graph, y.step) {
        assert(instantiated(g1, step_graph, y));
        lemma_pad_member(p, g1, cert, step_graph, ingress, weights, e, u, i, j);
    } else if sliced(po, i) && chained(g1, cert, po, s, i) {
        assert(cs[i][j] == ok_value(e[y]));
        lemma_chain_slice_defined(p, g1, cert, step_graph, ingress, weights, e, b, k as int, i, y);
    } else if sliced(po, i) {
        assert(cs[i][j] == ok_value(e[y]));
    }
}

/// A chained input's producer `y`, named by `e`, makes the consumer's slice `in_slices[i][k]` of it
/// defined (the producer's partition law: its part `k` is defined and equals its `out_slices[k]` of
/// the producer's value).
pub(crate) proof fn lemma_chain_slice_defined(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    e: Env,
    b: GraphNodeId,
    k: int,
    i: int,
    y: ValueId,
)
    requires
        rewrites_ok(g1, cert),
        partitions_right(p, g1, cert),
        is_reference_env(p, g1, step_graph, ingress, weights, e),
        e.contains_key(y),
        g1.nodes.contains_key(b),
        partition_ops_of(g1, cert, b) is Some,
        0 <= k < rewrite_of(cert, b)->Partition_parts.len(),
        0 <= i < g1.nodes[b].inputs.len(),
        y.node == g1.nodes[b].inputs[i].source,
        sliced(partition_ops_of(g1, cert, b)->Some_0, i),
        chained(g1, cert, partition_ops_of(g1, cert, b)->Some_0, y.node, i),
        !is_pad(g1, step_graph, y.step),
    ensures
        ((p.exact)(
            partition_ops_of(g1, cert, b)->Some_0.in_slices[i]->Some_0[k],
            seq![seq![ok_value(e[y])]],
        )) is Some,
{
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let s = y.node;
    let ps = partition_ops_of(g1, cert, s)->Some_0;
    let rs = rewrite_of(cert, s);
    assert(operator_graph_nodes_ok(g1));
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
    assert(g1.nodes.contains_key(s) && s.sub == 0);
    assert(cert.rewrites.contains_key(s));
    assert(rewrite_ok(g1, s, cert.rewrites[s]));
    assert(slice_ops_listed(g1, ps.out_slices, rs->Partition_parts.len()));
    assert(po.in_axes[i] is Some <==> po.in_slices[i] is Some);
    assert(slice_ops_listed(g1, po.in_slices[i], rewrite_of(cert, b)->Partition_parts.len()));
    assert(ps.parts.len() == rs->Partition_parts.len());
    assert((g1.laws.partition)(
        g1.nodes[s].op,
        rs->Partition_axis,
        rs->Partition_extent,
        rs->Partition_parts,
    ) == Some(ps));
    assert(parts_exact(p, g1.nodes[s].op, ps, g1.nodes[s].inputs.len())) by {
        reveal(partitions_right);
    }
    reveal(parts_exact);
    lemma_ref_ok(p, g1, step_graph, ingress, weights, e, y);
    assert(!is_leaf(g1, g1.nodes[s].op));
    assert((p.exact)(g1.nodes[s].op, reference_inputs(g1, step_graph, e, y)) == Some(
        ok_value(e[y]),
    ));
    assert((p.exact)(
        ps.parts[k],
        part_inputs(p, ps, reference_inputs(g1, step_graph, e, y), k),
    ) is Some);
}

/// A part of a non-leaf partition: its image over its base's reference inputs, which `e` names, and
/// it is defined.
pub(crate) proof fn lemma_part_image_from_invariant(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    e: Env,
    u: ValueId,
)
    requires
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        is_reference_env(p, g1, step_graph, ingress, weights, e),
        inputs_meet_induction_conclusion(p, g1, cert, step_graph, env, e, u),
        env.contains_key(u),
        !faults.contains(u),
        derive(g1, cert).nodes.contains_key(u.node),
        g1.nodes.contains_key(base_id(u.node)),
        is_nonleaf_part(g1, cert, u),
        chain_named(g1, cert, step_graph, e, u),
        !is_pad(g1, step_graph, u.step),
        derive(g1, cert).nodes[u.node] == part_node(
            g1,
            cert,
            base_id(u.node),
            partition_ops_of(g1, cert, base_id(u.node))->Some_0,
            (u.node.sub - 1) as nat,
        ),
    ensures
        induction_conclusion(p, g1, cert, step_graph, env, e, u),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let bv = base_val(u);
    let nd = g1.nodes[b];
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let k = (u.node.sub - 1) as int;
    let ids2 = input_ids(d, step_graph, u);
    let ids1 = input_ids(g1, step_graph, bv);
    let cs = reference_inputs(g1, step_graph, e, bv);
    lemma_derive_fields(g1, cert);
    assert forall|i: int, j: int| 0 <= i < ids1.len() && 0 <= j < ids1[i].len() implies {
        &&& e.contains_key(#[trigger] ids1[i][j])
        &&& (sliced(po, i) ==> ((p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][j]]],
        )) is Some)
        &&& pad_slice_defined(p, g1, cert, step_graph, u, i, j)
    } by {
        assert(ids1.len() == nd.inputs.len());
        lemma_part_member_from_invariant(
            p,
            g1,
            cert,
            step_graph,
            cx,
            ingress,
            weights,
            faults,
            env,
            e,
            u,
            i,
            j,
        );
    }
    assert(reference_inputs_named(g1, step_graph, e, bv));
    assert(ref_names_inputs(g1, step_graph, e, bv));
    assert forall|i: int, j: int| 0 <= i < ids2.len() && 0 <= j < ids2[i].len() implies {
        &&& image_outside_laws(p, g1, cert, step_graph, e, ids2[i][j]) is Some
        &&& env[#[trigger] ids2[i][j]] == Outcome::Ok(
            image_outside_laws(p, g1, cert, step_graph, e, ids2[i][j])->Some_0,
        )
    } by {
        assert(induction_conclusion(p, g1, cert, step_graph, env, e, ids2[i][j]));
    }
    assert(step_pre_core(p, g1, cert, step_graph, cx, ingress, weights, faults, env, e, u));
    assert forall|i: int, j: int|
        #![trigger input_ids(g1, step_graph, base_val(u))[i][j]]
        0 <= i < g1.nodes[base_id(u.node)].inputs.len() && 0 <= j < input_ids(
            g1,
            step_graph,
            base_val(u),
        )[i].len() implies pad_slice_defined(p, g1, cert, step_graph, u, i, j) by {
        assert(ids1.len() == nd.inputs.len());
        assert(e.contains_key(ids1[i][j]));
    }
    lemma_step_part_in(p, g1, cert, step_graph, cx, ingress, weights, faults, env, e, u);
    assert(slices_defined(p, po, cs, k)) by {
        assert forall|i: int, j: int|
            0 <= i < cs.len() && po.in_slices[i] is Some && 0 <= j
                < cs[i].len() implies #[trigger] ((p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][j]]],
        )) is Some by {
            assert(cert.rewrites.contains_key(b));
            assert(rewrite_ok(g1, b, cert.rewrites[b]));
            assert(i < po.in_slices.len());
            assert(sliced(po, i));
            assert(cs[i].len() == ids1[i].len());
        }
    }
}

} // verus!
