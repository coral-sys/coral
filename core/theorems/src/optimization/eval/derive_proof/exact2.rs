//! `lemma_derive_clean_exact`: the exact image of every optimized-graph node kind outside a law
//! (`image_outside_laws`: a full node the reference at its base, a part `k` the exact part op over
//! `part_inputs` of its base's reference inputs, a slice its op over its source) and one step lemma
//! per kind (`lemma_step`), read by exact3's induction. `lemma_part_member` and
//! `lemma_step_part_in` ask of the reference only that it names the inputs of the part's base, not
//! the base's value: the existence form has no more. `lemma_ref_ok`: every named reference value is
//! `Ok`.
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::{partitions_right, parts_exact};
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::derive_proof::exact::*;
#[cfg(verus_keep_ghost)]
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

// ---------------------------------------------------------------- Reference values are Ok
/// A named reference value is a reference-graph node's value.
pub proof fn lemma_ref_node(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    ref_env: Env,
    v: ValueId,
)
    requires
        is_reference_env(p, g1, step_graph, ingress, weights, ref_env),
        ref_env.contains_key(v),
    ensures
        g1.nodes.contains_key(v.node),
{
    reveal(is_reference_env);
    assert(node_ok(
        exact_reference_context(p, g1, step_graph, ingress, weights),
        ISet::empty(),
        ref_env,
        v,
    ));
}

proof fn lemma_ref_ok_rec(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    ref_env: Env,
    r1: spec_fn(GraphNodeId) -> nat,
    v: ValueId,
)
    requires
        ranked_by(g1, r1),
        is_reference_env(p, g1, step_graph, ingress, weights, ref_env),
        ref_env.contains_key(v),
    ensures
        ref_env[v] is Ok,
    decreases value_definition_rank(g1, step_graph, v.step), r1(v.node),
{
    lemma_ref_node(p, g1, step_graph, ingress, weights, ref_env, v);
    let nd = g1.nodes[v.node];
    if is_pad(g1, step_graph, v.step) {
        lemma_ref_pad(p, g1, step_graph, ingress, weights, ref_env, v);
        return;
    }
    lemma_ref_leaf(p, g1, step_graph, ingress, weights, ref_env, v);
    if !(g1.kinds[nd.op] is ClientInput) && !(g1.kinds[nd.op] is Weight) {
        lemma_ref_step(p, g1, step_graph, ingress, weights, ref_env, v);
        let ids = input_ids(g1, step_graph, v);
        assert forall|i: int, j: int| 0 <= i < ids.len() && 0 <= j < ids[i].len() implies (
        #[trigger] ref_env[ids[i][j]]) is Ok by {
            lemma_input_smaller(g1, step_graph, r1, v, i, j);
            lemma_ref_ok_rec(p, g1, step_graph, ingress, weights, ref_env, r1, ids[i][j]);
        }
    }
}

/// Every named reference value is `Ok`; a non-leaf one is the exact function of its (named, `Ok`)
/// inputs.
pub proof fn lemma_ref_ok(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    ref_env: Env,
    v: ValueId,
)
    requires
        operator_graph_wf(g1),
        is_reference_env(p, g1, step_graph, ingress, weights, ref_env),
        ref_env.contains_key(v),
    ensures
        ref_env[v] is Ok,
        g1.nodes.contains_key(v.node),
        is_pad(g1, step_graph, v.step) ==> ref_env[v] == Outcome::Ok(zero_tensor((g1.lens)(v))),
        !is_pad(g1, step_graph, v.step) && !(g1.kinds[g1.nodes[v.node].op] is ClientInput) && !(
        g1.kinds[g1.nodes[v.node].op] is Weight) ==> (p.exact)(
            g1.nodes[v.node].op,
            ok_values(ref_env, input_ids(g1, step_graph, v)),
        ) == Some(ok_value(ref_env[v])),
{
    assert(same_step_acyclic(g1));
    let r1 = choose|r: spec_fn(GraphNodeId) -> nat| ranked_by(g1, r);
    lemma_ref_ok_rec(p, g1, step_graph, ingress, weights, ref_env, r1, v);
    lemma_ref_node(p, g1, step_graph, ingress, weights, ref_env, v);
    let nd = g1.nodes[v.node];
    if is_pad(g1, step_graph, v.step) {
        lemma_ref_pad(p, g1, step_graph, ingress, weights, ref_env, v);
    } else if !(g1.kinds[nd.op] is ClientInput) && !(g1.kinds[nd.op] is Weight) {
        lemma_ref_step(p, g1, step_graph, ingress, weights, ref_env, v);
        let ids = input_ids(g1, step_graph, v);
        assert forall|i: int, j: int| 0 <= i < ids.len() && 0 <= j < ids[i].len() implies (
        #[trigger] ref_env[ids[i][j]]) is Ok by {
            lemma_ref_ok_rec(p, g1, step_graph, ingress, weights, ref_env, r1, ids[i][j]);
        }
    }
}

// ---------------------------------------------------------------- The image of an optimized-graph
// value
/// The reference values of the reference-graph inputs of `bv`.
pub open spec fn reference_inputs(
    g1: OperatorGraph,
    step_graph: StepGraph,
    ref_env: Env,
    bv: ValueId,
) -> Seq<Seq<Tensor>> {
    ok_values(ref_env, input_ids(g1, step_graph, bv))
}

/// The exact image of optimized-graph value `u`, for a node that is no law's internal node: zeros
/// at a padding step.
pub open spec fn image_outside_laws(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    ref_env: Env,
    u: ValueId,
) -> Option<Tensor> {
    let b = base_id(u.node);
    let bv = base_val(u);
    let rv = ok_value(ref_env[bv]);
    if is_pad(g1, step_graph, u.step) {
        Some(zero_tensor((derive(g1, cert).lens)(u)))
    } else if u.node.sub > rewrite_sub_count(cert, b) {
        (p.exact)(slice_op_of(cert, b, u.node), seq![seq![rv]])
    } else {
        match partition_ops_of(g1, cert, b) {
            Some(po) => if 1 <= u.node.sub && u.node.sub <= rewrite_of(
                cert,
                b,
            )->Partition_parts.len() {
                (p.exact)(
                    po.parts[u.node.sub - 1],
                    part_inputs(
                        p,
                        po,
                        reference_inputs(g1, step_graph, ref_env, bv),
                        u.node.sub - 1,
                    ),
                )
            } else {
                Some(rv)
            },
            None => Some(rv),
        }
    }
}

/// A full node has its base's length.
pub proof fn lemma_full_len(g1: OperatorGraph, cert: RewriteCert, v: ValueId)
    requires
        full_node(cert, v.node),
    ensures
        (derive(g1, cert).lens)(v) == (g1.lens)(base_val(v)),
{
    reveal(expand_len);
}

/// A full node's image is the reference at its base.
pub proof fn lemma_img_full(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    ref_env: Env,
    v: ValueId,
)
    requires
        full_node(cert, v.node),
        is_pad(g1, step_graph, v.step) ==> ref_env[base_val(v)] == Outcome::Ok(
            zero_tensor((g1.lens)(base_val(v))),
        ),
    ensures
        image_outside_laws(p, g1, cert, step_graph, ref_env, v) == Some(
            ok_value(ref_env[base_val(v)]),
        ),
{
    lemma_full_len(g1, cert, v);
}

/// The steps of the current-step window are the step itself.
pub proof fn lemma_now_steps(d: StepGraph, t: StepId)
    ensures
        window_steps(d, t, now()) =~= seq![t],
{
    assert(ancestor(d, t, EdgeId(0), 0) == Some(t));
}

// ---------------------------------------------------------------- One step per node kind
/// The facts every kind's step reads about `u` and its optimized-graph inputs (the induction
/// hypothesis on them), except that the reference names `u`'s base value.
pub open spec fn step_pre_core(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    ref_env: Env,
    u: ValueId,
) -> bool {
    let ids2 = input_ids(derive(g1, cert), step_graph, u);
    &&& rewrites_ok(g1, cert)
    &&& exact_policy(p)
    &&& partitions_right(p, g1, cert)
    &&& explains_optimized_graph(p, g1, cert, step_graph, cx, ingress, weights, faults, env)
    &&& is_reference_env(p, g1, step_graph, ingress, weights, ref_env)
    &&& env.contains_key(u)
    &&& !faults.contains(u)
    &&& derive(g1, cert).nodes.contains_key(u.node)
    &&& forall|i: int, j: int|
        0 <= i < ids2.len() && 0 <= j < ids2[i].len() ==> {
            &&& image_outside_laws(p, g1, cert, step_graph, ref_env, ids2[i][j]) is Some
            &&& env[#[trigger] ids2[i][j]] == Outcome::Ok(
                image_outside_laws(p, g1, cert, step_graph, ref_env, ids2[i][j])->Some_0,
            )
        }
}

/// The facts every kind's step reads: `step_pre_core`, and the reference names `u`'s base value.
pub open spec fn step_pre(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    ref_env: Env,
    u: ValueId,
) -> bool {
    &&& step_pre_core(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u)
    &&& ref_env.contains_key(base_val(u))
}

/// The reference names every reference-graph input of `bv`.
pub open spec fn ref_names_inputs(
    g1: OperatorGraph,
    step_graph: StepGraph,
    ref_env: Env,
    bv: ValueId,
) -> bool {
    forall|i: int, j: int|
        0 <= i < input_ids(g1, step_graph, bv).len() && 0 <= j < input_ids(
            g1,
            step_graph,
            bv,
        )[i].len() ==> ref_env.contains_key(#[trigger] input_ids(g1, step_graph, bv)[i][j])
}

/// The step's conclusion.
pub open spec fn step_post(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    env: Env,
    ref_env: Env,
    u: ValueId,
) -> bool {
    &&& image_outside_laws(p, g1, cert, step_graph, ref_env, u) is Some
    &&& env[u] == Outcome::Ok(image_outside_laws(p, g1, cert, step_graph, ref_env, u)->Some_0)
}

/// A node rewired from its reference-graph node (Identity, Replicate): its inputs are full nodes
/// mirroring the base's reference-graph inputs, so it is the reference at its base.
proof fn lemma_step_rewired(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    ref_env: Env,
    u: ValueId,
    me: GraphNodeId,
)
    requires
        !is_pad(g1, step_graph, u.step),
        step_pre(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u),
        g1.nodes.contains_key(base_id(u.node)),
        derive(g1, cert).nodes[u.node] == rewire(
            cert,
            base_id(u.node),
            me,
            g1.nodes[base_id(u.node)],
        ),
        full_node(cert, u.node),
        !(g1.kinds[g1.nodes[base_id(u.node)].op] is ClientInput),
        !(g1.kinds[g1.nodes[base_id(u.node)].op] is Weight),
    ensures
        step_post(p, g1, cert, step_graph, env, ref_env, u),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let bv = base_val(u);
    let nd = g1.nodes[b];
    let ids2 = input_ids(d, step_graph, u);
    let ids1 = input_ids(g1, step_graph, bv);
    lemma_derive_fields(g1, cert);
    lemma_rewire(cert, b, me, nd);
    lemma_ids_mirror(g1, cert, step_graph, u, me);
    lemma_env_step(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    lemma_ref_step(p, g1, step_graph, ingress, weights, ref_env, bv);
    assert forall|i: int, j: int| 0 <= i < ids2.len() && 0 <= j < ids2[i].len() implies {
        &&& ref_env[ids1[i][j]] is Ok
        &&& env[#[trigger] ids2[i][j]] == ref_env[ids1[i][j]]
    } by {
        lemma_ref_ok(p, g1, step_graph, ingress, weights, ref_env, ids1[i][j]);
        lemma_img_full(p, g1, cert, step_graph, ref_env, ids2[i][j]);
    }
    assert forall|i: int, j: int| 0 <= i < ids1.len() && 0 <= j < ids1[i].len() implies (
    #[trigger] ref_env[ids1[i][j]]) is Ok by {
        lemma_ref_ok(p, g1, step_graph, ingress, weights, ref_env, ids1[i][j]);
    }
    lemma_agree_finish(p, nd.op, env, ref_env, faults, ids2, ids1, u, bv);
    lemma_img_full(p, g1, cert, step_graph, ref_env, u);
}

/// A leaf node, which keeps its reference-graph op: its ingress value or weight, the reference.
proof fn lemma_step_leaf(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    ref_env: Env,
    u: ValueId,
)
    requires
        !is_pad(g1, step_graph, u.step),
        step_pre(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u),
        u.node.sub == 0,
        derive(g1, cert).nodes[u.node].op == g1.nodes[u.node].op,
        g1.kinds[g1.nodes[u.node].op] is ClientInput || g1.kinds[g1.nodes[u.node].op] is Weight,
    ensures
        step_post(p, g1, cert, step_graph, env, ref_env, u),
{
    lemma_derive_fields(g1, cert);
    assert(base_id(u.node) == u.node);
    assert(base_val(u) == u);
    lemma_env_leaf(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    lemma_ref_leaf(p, g1, step_graph, ingress, weights, ref_env, u);
    lemma_img_full(p, g1, cert, step_graph, ref_env, u);
}

/// A non-leaf partition's combine reads its parts at the current step; by the partition law it is
/// the reference.
proof fn lemma_step_combine(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    ref_env: Env,
    u: ValueId,
)
    requires
        !is_pad(g1, step_graph, u.step),
        step_pre(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u),
        u.node.sub == 0,
        partition_ops_of(g1, cert, u.node) is Some,
        !is_leaf(g1, g1.nodes[u.node].op),
        derive(g1, cert).nodes[u.node] == combine_node(
            u.node.base,
            partition_ops_of(g1, cert, u.node)->Some_0.combine,
            rewrite_of(cert, u.node)->Partition_parts.len(),
        ),
    ensures
        step_post(p, g1, cert, step_graph, env, ref_env, u),
{
    let d = derive(g1, cert);
    let b = u.node;
    let rw = rewrite_of(cert, b);
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let nd = g1.nodes[b];
    let cs = reference_inputs(g1, step_graph, ref_env, u);
    let ids2 = input_ids(d, step_graph, u);
    assert(base_id(b) == b && base_val(u) == u);
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
    assert(po.parts.len() == rw->Partition_parts.len());
    lemma_derive_fields(g1, cert);
    lemma_ref_ok(p, g1, step_graph, ingress, weights, ref_env, u);
    lemma_env_step(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    lemma_now_steps(step_graph, u.step);
    assert forall|k: int| 0 <= k < ids2.len() implies #[trigger] ok_values(env, ids2)[k]
        =~= exact_part_results(p, po, cs)[k] by {
        assert(ids2[k][0] == ValueId { step: u.step, node: nid(b.base, (k + 1) as nat) });
        assert(env[ids2[k][0]] == Outcome::Ok(
            image_outside_laws(p, g1, cert, step_graph, ref_env, ids2[k][0])->Some_0,
        ));
    }
    assert(ok_values(env, ids2) =~= exact_part_results(p, po, cs));
    assert(all_ok(env, ids2));
    assert((g1.laws.partition)(nd.op, rw->Partition_axis, rw->Partition_extent, rw->Partition_parts)
        == Some(po));
    assert(parts_exact(p, nd.op, po, nd.inputs.len())) by {
        reveal(partitions_right);
    }
    reveal(parts_exact);
    assert((p.exact)(nd.op, cs) == Some(ok_value(ref_env[u])));
}

/// A slice node reads its base's full value at the current step: its op over the base's reference.
proof fn lemma_step_slice(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    ref_env: Env,
    u: ValueId,
)
    requires
        !is_pad(g1, step_graph, u.step),
        step_pre(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u),
        u.node.sub > rewrite_sub_count(cert, base_id(u.node)),
        is_slice_node(g1, cert, base_id(u.node), u.node),
        derive(g1, cert).nodes[u.node] == slice_node(
            base_id(u.node),
            slice_op_of(cert, base_id(u.node), u.node),
        ),
        g1.nodes.contains_key(base_id(u.node)),
    ensures
        step_post(p, g1, cert, step_graph, env, ref_env, u),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let ids2 = input_ids(d, step_graph, u);
    lemma_derive_fields(g1, cert);
    assert(operator_graph_nodes_ok(g1));
    let o = slice_op_of(cert, b, u.node);
    let (c, i, k) = choose|c: GraphNodeId, i: int, k: int| slice_use(g1, cert, c, i, k, b, o);
    lemma_slice_kind(g1, cert, c, i, k, b, o);
    lemma_env_step(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    lemma_now_steps(step_graph, u.step);
    let whole = ValueId { step: u.step, node: b };
    assert(ids2[0][0] == whole);
    assert(b.sub == 0);
    assert(base_val(whole) == base_val(u));
    lemma_img_full(p, g1, cert, step_graph, ref_env, whole);
    assert(ids2.len() == 1);
    assert(ids2[0].len() == 1);
    assert(env[ids2[0][0]] == Outcome::Ok(
        image_outside_laws(p, g1, cert, step_graph, ref_env, ids2[0][0])->Some_0,
    ));
    assert(ok_values(env, ids2)[0] =~= seq![ok_value(ref_env[base_val(u)])]);
    assert(ok_values(env, ids2) =~= seq![seq![ok_value(ref_env[base_val(u)])]]);
    assert(all_ok(env, ids2));
}

/// A slice's op is a listed Continuous op (so a slice node is not a leaf).
pub(crate) proof fn lemma_slice_kind(
    g1: OperatorGraph,
    cert: RewriteCert,
    c: GraphNodeId,
    i: int,
    k: int,
    s: GraphNodeId,
    o: OpId,
)
    requires
        rewrites_ok(g1, cert),
        slice_use(g1, cert, c, i, k, s, o),
    ensures
        g1.kinds.contains_key(o),
        g1.kinds[o] is Continuous,
{
    let po = partition_ops_of(g1, cert, c)->Some_0;
    assert(cert.rewrites.contains_key(c));
    assert(rewrite_ok(g1, c, cert.rewrites[c]));
    assert(po.in_axes[i] is Some <==> po.in_slices[i] is Some);
    assert(slice_ops_listed(g1, po.in_slices[i], rewrite_of(cert, c)->Partition_parts.len()));
    assert(g1.kinds.contains_key(po.in_slices[i]->Some_0[k]));
}

/// Where part `k` reads a slice of a padded member, the slice op is defined on its zeros. (The
/// reference gives it: the partitioned op is defined on the member, so its slices are.)
pub open spec fn pad_slice_defined(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    u: ValueId,
    i: int,
    j: int,
) -> bool {
    let po = partition_ops_of(g1, cert, base_id(u.node))->Some_0;
    let y = input_ids(g1, step_graph, base_val(u))[i][j];
    is_pad(g1, step_graph, y.step) && sliced(po, i) ==> (p.exact)(
        po.in_slices[i]->Some_0[u.node.sub - 1],
        seq![seq![zero_tensor((g1.lens)(y))]],
    ) is Some
}

/// `lemma_pad_slice` where part `k` reads the producer's part `k`.
#[verifier::spinoff_prover]
proof fn lemma_pad_chained(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    b: GraphNodeId,
    i: int,
    k: int,
    x2: ValueId,
)
    requires
        chained(g1, cert, partition_ops_of(g1, cert, b)->Some_0, g1.nodes[b].inputs[i].source, i),
        rewrites_ok(g1, cert),
        partitions_right(p, g1, cert),
        g1.nodes.contains_key(b),
        !is_leaf(g1, g1.nodes[b].op),
        partition_ops_of(g1, cert, b) is Some,
        0 <= i < g1.nodes[b].inputs.len(),
        sliced(partition_ops_of(g1, cert, b)->Some_0, i),
        0 <= k < rewrite_of(cert, b)->Partition_parts.len(),
        x2.node == part_input(
            g1,
            cert,
            b,
            partition_ops_of(g1, cert, b)->Some_0,
            k as nat,
            i,
        ).source,
        (p.exact)(
            partition_ops_of(g1, cert, b)->Some_0.in_slices[i]->Some_0[k],
            seq![
                seq![
                    zero_tensor(
                        (g1.lens)(ValueId { step: x2.step, node: g1.nodes[b].inputs[i].source }),
                    ),
                ],
            ],
        ) is Some,
    ensures
        (p.exact)(
            partition_ops_of(g1, cert, b)->Some_0.in_slices[i]->Some_0[k],
            seq![
                seq![
                    zero_tensor(
                        (g1.lens)(ValueId { step: x2.step, node: g1.nodes[b].inputs[i].source }),
                    ),
                ],
            ],
        ) == Some(zero_tensor((derive(g1, cert).lens)(x2))),
{
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let s = g1.nodes[b].inputs[i].source;
    let o = po.in_slices[i]->Some_0[k];
    let n = (g1.lens)(ValueId { step: x2.step, node: s });
    assert(operator_graph_nodes_ok(g1));
    assert(g1.nodes.contains_key(s) && s.sub == 0);
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
    assert(po.in_axes[i] is Some <==> po.in_slices[i] is Some);
    assert(slice_ops_listed(g1, po.in_slices[i], rewrite_of(cert, b)->Partition_parts.len()));
    reveal(expand_len);
    let ps = partition_ops_of(g1, cert, s)->Some_0;
    let rs = rewrite_of(cert, s);
    assert(cert.rewrites.contains_key(s));
    assert(rewrite_ok(g1, s, cert.rewrites[s]));
    assert(slice_ops_listed(g1, ps.out_slices, rs->Partition_parts.len()));
    assert((g1.laws.partition)(
        g1.nodes[s].op,
        rs->Partition_axis,
        rs->Partition_extent,
        rs->Partition_parts,
    ) == Some(ps));
    assert(partition_zero(p, ps, rs->Partition_axis, rs->Partition_extent, rs->Partition_parts))
        by {
        reveal(partitions_right);
    }
    assert(ps.out_slices->Some_0[k] == o);
    assert(slice_zero(
        p,
        ps.out_slices->Some_0[k],
        n,
        slice_len(n, rs->Partition_extent, rs->Partition_parts, k),
    ));
    assert(base_id(x2.node) == s);
}

/// `lemma_pad_slice` where part `k` reads a slice node of the source.
#[verifier::spinoff_prover]
proof fn lemma_pad_sliced(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    b: GraphNodeId,
    i: int,
    k: int,
    x2: ValueId,
)
    requires
        !chained(g1, cert, partition_ops_of(g1, cert, b)->Some_0, g1.nodes[b].inputs[i].source, i),
        rewrites_ok(g1, cert),
        partitions_right(p, g1, cert),
        g1.nodes.contains_key(b),
        !is_leaf(g1, g1.nodes[b].op),
        partition_ops_of(g1, cert, b) is Some,
        0 <= i < g1.nodes[b].inputs.len(),
        sliced(partition_ops_of(g1, cert, b)->Some_0, i),
        0 <= k < rewrite_of(cert, b)->Partition_parts.len(),
        x2.node == part_input(
            g1,
            cert,
            b,
            partition_ops_of(g1, cert, b)->Some_0,
            k as nat,
            i,
        ).source,
        (p.exact)(
            partition_ops_of(g1, cert, b)->Some_0.in_slices[i]->Some_0[k],
            seq![
                seq![
                    zero_tensor(
                        (g1.lens)(ValueId { step: x2.step, node: g1.nodes[b].inputs[i].source }),
                    ),
                ],
            ],
        ) is Some,
    ensures
        (p.exact)(
            partition_ops_of(g1, cert, b)->Some_0.in_slices[i]->Some_0[k],
            seq![
                seq![
                    zero_tensor(
                        (g1.lens)(ValueId { step: x2.step, node: g1.nodes[b].inputs[i].source }),
                    ),
                ],
            ],
        ) == Some(zero_tensor((derive(g1, cert).lens)(x2))),
{
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let s = g1.nodes[b].inputs[i].source;
    let o = po.in_slices[i]->Some_0[k];
    let n = (g1.lens)(ValueId { step: x2.step, node: s });
    assert(operator_graph_nodes_ok(g1));
    assert(g1.nodes.contains_key(s) && s.sub == 0);
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
    assert(po.in_axes[i] is Some <==> po.in_slices[i] is Some);
    assert(slice_ops_listed(g1, po.in_slices[i], rewrite_of(cert, b)->Partition_parts.len()));
    reveal(expand_len);
    assert(slice_use(g1, cert, b, i, k, s, o));
    assert(slice_wanted(g1, cert, s, o));
    assert(slice_op_of(cert, s, x2.node) == o);
    assert(base_id(x2.node) == s);
    let (c, i1, k1) = choose|c: GraphNodeId, i1: int, k1: int| slice_use(g1, cert, c, i1, k1, s, o);
    let pc = partition_ops_of(g1, cert, c)->Some_0;
    let rc = rewrite_of(cert, c);
    assert(cert.rewrites.contains_key(c));
    assert(rewrite_ok(g1, c, cert.rewrites[c]));
    assert(pc.in_axes[i1] is Some <==> pc.in_slices[i1] is Some);
    assert(slice_ops_listed(g1, pc.in_slices[i1], rc->Partition_parts.len()));
    assert((g1.laws.partition)(
        g1.nodes[c].op,
        rc->Partition_axis,
        rc->Partition_extent,
        rc->Partition_parts,
    ) == Some(pc));
    assert(partition_zero(p, pc, rc->Partition_axis, rc->Partition_extent, rc->Partition_parts))
        by {
        reveal(partitions_right);
    }
    assert(slice_zero(
        p,
        pc.in_slices[i1]->Some_0[k1],
        n,
        slice_len(n, rc->Partition_extent, rc->Partition_parts, k1),
    ));
    assert(x2.node.sub > rewrite_sub_count(cert, s));
}

/// The value part `k` of `b` reads for a padded member (a slice, or the producer's part) is the
/// slice of the member's zeros.
pub proof fn lemma_pad_slice(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    b: GraphNodeId,
    i: int,
    k: int,
    x2: ValueId,
)
    requires
        rewrites_ok(g1, cert),
        partitions_right(p, g1, cert),
        g1.nodes.contains_key(b),
        !is_leaf(g1, g1.nodes[b].op),
        partition_ops_of(g1, cert, b) is Some,
        0 <= i < g1.nodes[b].inputs.len(),
        sliced(partition_ops_of(g1, cert, b)->Some_0, i),
        0 <= k < rewrite_of(cert, b)->Partition_parts.len(),
        x2.node == part_input(
            g1,
            cert,
            b,
            partition_ops_of(g1, cert, b)->Some_0,
            k as nat,
            i,
        ).source,
        (p.exact)(
            partition_ops_of(g1, cert, b)->Some_0.in_slices[i]->Some_0[k],
            seq![
                seq![
                    zero_tensor(
                        (g1.lens)(ValueId { step: x2.step, node: g1.nodes[b].inputs[i].source }),
                    ),
                ],
            ],
        ) is Some,
    ensures
        (p.exact)(
            partition_ops_of(g1, cert, b)->Some_0.in_slices[i]->Some_0[k],
            seq![
                seq![
                    zero_tensor(
                        (g1.lens)(ValueId { step: x2.step, node: g1.nodes[b].inputs[i].source }),
                    ),
                ],
            ],
        ) == Some(zero_tensor((derive(g1, cert).lens)(x2))),
{
    if chained(g1, cert, partition_ops_of(g1, cert, b)->Some_0, g1.nodes[b].inputs[i].source, i) {
        lemma_pad_chained(p, g1, cert, b, i, k, x2);
    } else {
        lemma_pad_sliced(p, g1, cert, b, i, k, x2);
    }
}

/// Input `i`, member `j` of part `k` of a non-leaf partition reads the value `part_inputs` names:
/// the reference member (unsliced), its slice (sliced), or the producer's part, equal to that slice
/// by the producer's partition law (chained).
pub proof fn lemma_part_member(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    ref_env: Env,
    u: ValueId,
    i: int,
    j: int,
)
    requires
        !is_pad(g1, step_graph, u.step),
        step_pre_core(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u),
        ref_names_inputs(g1, step_graph, ref_env, base_val(u)),
        g1.nodes.contains_key(base_id(u.node)),
        partition_ops_of(g1, cert, base_id(u.node)) is Some,
        1 <= u.node.sub <= rewrite_of(cert, base_id(u.node))->Partition_parts.len(),
        !is_leaf(g1, g1.nodes[base_id(u.node)].op),
        derive(g1, cert).nodes[u.node] == part_node(
            g1,
            cert,
            base_id(u.node),
            partition_ops_of(g1, cert, base_id(u.node))->Some_0,
            (u.node.sub - 1) as nat,
        ),
        0 <= i < g1.nodes[base_id(u.node)].inputs.len(),
        0 <= j < input_ids(g1, step_graph, base_val(u))[i].len(),
        pad_slice_defined(p, g1, cert, step_graph, u, i, j),
    ensures
        ({
            let ids2 = input_ids(derive(g1, cert), step_graph, u);
            let po = partition_ops_of(g1, cert, base_id(u.node))->Some_0;
            let cs = reference_inputs(g1, step_graph, ref_env, base_val(u));
            let k = u.node.sub - 1;
            &&& i < ids2.len() && j < ids2[i].len()
            &&& ok_value(env[ids2[i][j]]) == part_inputs(p, po, cs, k)[i][j]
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
    let cs = reference_inputs(g1, step_graph, ref_env, bv);
    let s = nd.inputs[i].source;
    let y = ids1[i][j];
    assert(operator_graph_nodes_ok(g1));
    assert(g1.nodes.contains_key(s));
    assert(s.sub == 0);
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
    assert(ref_env.contains_key(y));
    lemma_ref_ok(p, g1, step_graph, ingress, weights, ref_env, y);
    let inp = part_input(g1, cert, b, po, k, i);
    assert(d.nodes[u.node].inputs[i] == inp);
    let x2 = ids2[i][j];
    assert(x2 == ValueId { step: y.step, node: inp.source });
    assert(y == ValueId { step: y.step, node: s });
    assert(cs[i][j] == ok_value(ref_env[y]));
    if sliced(po, i) {
        let ops = po.in_slices[i]->Some_0;
        assert(po.in_axes[i] is Some <==> po.in_slices[i] is Some);
        assert(slice_ops_listed(g1, po.in_slices[i], rewrite_of(cert, b)->Partition_parts.len()));
        assert(part_inputs(p, po, cs, k as int)[i][j] == (p.exact)(
            ops[k as int],
            seq![seq![cs[i][j]]],
        )->Some_0);
        if is_pad(g1, step_graph, y.step) {
            lemma_pad_slice(p, g1, cert, b, i, k as int, x2);
            assert(base_val(x2) == y) by {
                assert(base_id(s) == s);
            }
        } else if chained(g1, cert, po, s, i) {
            let ps = partition_ops_of(g1, cert, s)->Some_0;
            let rs = rewrite_of(cert, s);
            assert(cert.rewrites.contains_key(s));
            assert(rewrite_ok(g1, s, cert.rewrites[s]));
            assert(slice_ops_listed(g1, ps.out_slices, rs->Partition_parts.len()));
            assert(ps.parts.len() == rs->Partition_parts.len());
            assert(base_val(x2) == y);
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
            assert((p.exact)(g1.nodes[s].op, reference_inputs(g1, step_graph, ref_env, y)) == Some(
                ok_value(ref_env[y]),
            ));
        } else {
            assert(base_id(s) == s);
            assert(base_val(x2) == y);
            assert(slice_op_of(cert, s, x2.node) == ops[k as int]);
        }
    } else {
        lemma_read_of(cert, b, nid(b.base, k + 1), i as nat, s);
        lemma_img_full(p, g1, cert, step_graph, ref_env, x2);
        assert(base_val(x2) == y);
    }
}

/// The reference defines a partitioned node's slices, on padded members too.
proof fn lemma_member_slices_defined(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    ref_env: Env,
    u: ValueId,
    i: int,
    j: int,
)
    requires
        rewrites_ok(g1, cert),
        exact_policy(p),
        partitions_right(p, g1, cert),
        is_reference_env(p, g1, step_graph, ingress, weights, ref_env),
        ref_env.contains_key(base_val(u)),
        !is_pad(g1, step_graph, u.step),
        g1.nodes.contains_key(base_id(u.node)),
        partition_ops_of(g1, cert, base_id(u.node)) is Some,
        1 <= u.node.sub <= rewrite_of(cert, base_id(u.node))->Partition_parts.len(),
        !is_leaf(g1, g1.nodes[base_id(u.node)].op),
        0 <= i < g1.nodes[base_id(u.node)].inputs.len(),
        0 <= j < input_ids(g1, step_graph, base_val(u))[i].len(),
    ensures
        pad_slice_defined(p, g1, cert, step_graph, u, i, j),
{
    let b = base_id(u.node);
    let bv = base_val(u);
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let rb = rewrite_of(cert, b);
    let k = u.node.sub - 1;
    let y = input_ids(g1, step_graph, bv)[i][j];
    let cs = reference_inputs(g1, step_graph, ref_env, bv);
    if is_pad(g1, step_graph, y.step) && sliced(po, i) {
        assert(operator_graph_nodes_ok(g1));
        assert(cert.rewrites.contains_key(b));
        assert(rewrite_ok(g1, b, cert.rewrites[b]));
        assert(g1.kinds.contains_key(g1.nodes[b].op));
        lemma_ref_ok(p, g1, step_graph, ingress, weights, ref_env, bv);
        lemma_ref_step(p, g1, step_graph, ingress, weights, ref_env, bv);
        lemma_ref_ok(p, g1, step_graph, ingress, weights, ref_env, y);
        assert((g1.laws.partition)(
            g1.nodes[b].op,
            rb->Partition_axis,
            rb->Partition_extent,
            rb->Partition_parts,
        ) == Some(po));
        assert(parts_exact(p, g1.nodes[b].op, po, g1.nodes[b].inputs.len())) by {
            reveal(partitions_right);
        }
        reveal(parts_exact);
        assert((p.exact)(g1.nodes[b].op, cs) is Some);
        assert(po.parts.len() == rb->Partition_parts.len());
        assert((p.exact)(po.parts[k], part_inputs(p, po, cs, k)) is Some);
        assert(slices_defined(p, po, cs, k));
        assert(cs[i][j] == ok_value(ref_env[y]));
    }
}

/// A part of a non-leaf partition reads exactly `part_inputs` of its base's reference inputs: its
/// op over them. The reference need not name the part's base (`lemma_step_part` asks that); instead
/// the slices of padded members are given as defined.
pub proof fn lemma_step_part_in(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    ref_env: Env,
    u: ValueId,
)
    requires
        !is_pad(g1, step_graph, u.step),
        step_pre_core(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u),
        ref_names_inputs(g1, step_graph, ref_env, base_val(u)),
        g1.nodes.contains_key(base_id(u.node)),
        partition_ops_of(g1, cert, base_id(u.node)) is Some,
        1 <= u.node.sub <= rewrite_of(cert, base_id(u.node))->Partition_parts.len(),
        !is_leaf(g1, g1.nodes[base_id(u.node)].op),
        forall|i: int, j: int|
            #![trigger input_ids(g1, step_graph, base_val(u))[i][j]]
            0 <= i < g1.nodes[base_id(u.node)].inputs.len() && 0 <= j < input_ids(
                g1,
                step_graph,
                base_val(u),
            )[i].len() ==> pad_slice_defined(p, g1, cert, step_graph, u, i, j),
        derive(g1, cert).nodes[u.node] == part_node(
            g1,
            cert,
            base_id(u.node),
            partition_ops_of(g1, cert, base_id(u.node))->Some_0,
            (u.node.sub - 1) as nat,
        ),
    ensures
        step_post(p, g1, cert, step_graph, env, ref_env, u),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let bv = base_val(u);
    let nd = g1.nodes[b];
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let k = (u.node.sub - 1) as int;
    let ids2 = input_ids(d, step_graph, u);
    let ids1 = input_ids(g1, step_graph, bv);
    let cs = reference_inputs(g1, step_graph, ref_env, bv);
    lemma_derive_fields(g1, cert);
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
    assert(computed_kind(g1, po.parts[k]));
    lemma_env_step(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    assert(ids2.len() == nd.inputs.len() && cs.len() == nd.inputs.len());
    assert forall|i: int| 0 <= i < ids2.len() implies #[trigger] ok_values(env, ids2)[i]
        =~= part_inputs(p, po, cs, k)[i] by {
        assert(ids2[i].len() == ids1[i].len());
        assert forall|j: int| 0 <= j < ids2[i].len() implies ok_values(env, ids2)[i][j]
            == part_inputs(p, po, cs, k)[i][j] by {
            assert(ids1[i][j] == ids1[i][j]);
            assert(pad_slice_defined(p, g1, cert, step_graph, u, i, j));
            lemma_part_member(
                p,
                g1,
                cert,
                step_graph,
                cx,
                ingress,
                weights,
                faults,
                env,
                ref_env,
                u,
                i,
                j,
            );
        }
    }
    assert(ok_values(env, ids2) =~= part_inputs(p, po, cs, k));
    assert(all_ok(env, ids2));
}

/// A part of a non-leaf partition reads exactly `part_inputs` of its base's reference inputs: its
/// op over them.
pub proof fn lemma_step_part(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    ref_env: Env,
    u: ValueId,
)
    requires
        !is_pad(g1, step_graph, u.step),
        step_pre_core(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u),
        ref_names_inputs(g1, step_graph, ref_env, base_val(u)),
        g1.nodes.contains_key(base_id(u.node)),
        partition_ops_of(g1, cert, base_id(u.node)) is Some,
        1 <= u.node.sub <= rewrite_of(cert, base_id(u.node))->Partition_parts.len(),
        !is_leaf(g1, g1.nodes[base_id(u.node)].op),
        ref_env.contains_key(base_val(u)),
        derive(g1, cert).nodes[u.node] == part_node(
            g1,
            cert,
            base_id(u.node),
            partition_ops_of(g1, cert, base_id(u.node))->Some_0,
            (u.node.sub - 1) as nat,
        ),
    ensures
        step_post(p, g1, cert, step_graph, env, ref_env, u),
{
    assert forall|i: int, j: int|
        #![trigger input_ids(g1, step_graph, base_val(u))[i][j]]
        0 <= i < g1.nodes[base_id(u.node)].inputs.len() && 0 <= j < input_ids(
            g1,
            step_graph,
            base_val(u),
        )[i].len() implies pad_slice_defined(p, g1, cert, step_graph, u, i, j) by {
        lemma_member_slices_defined(p, g1, cert, step_graph, ingress, weights, ref_env, u, i, j);
    }
    lemma_step_part_in(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u);
}

/// The step, by the node's kind, for every node but a law's own.
pub proof fn lemma_step(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    ref_env: Env,
    u: ValueId,
)
    requires
        !is_pad(g1, step_graph, u.step),
        step_pre(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u),
        rewrite_of(cert, base_id(u.node)) is ProvedLaw ==> u.node.sub > rewrite_sub_count(
            cert,
            base_id(u.node),
        ),
    ensures
        step_post(p, g1, cert, step_graph, env, ref_env, u),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let nd = g1.nodes[b];
    let x = d.nodes[u.node];
    lemma_classify(g1, cert, u.node);
    lemma_derive_fields(g1, cert);
    if u.node.sub > rewrite_sub_count(cert, b) {
        lemma_step_slice(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u);
    } else if partition_ops_of(g1, cert, b) is Some {
        assert(cert.rewrites.contains_key(b));
        assert(!is_leaf(g1, nd.op));
        if u.node.sub == 0 {
            lemma_step_combine(
                p,
                g1,
                cert,
                step_graph,
                cx,
                ingress,
                weights,
                faults,
                env,
                ref_env,
                u,
            );
        } else {
            lemma_ref_step(p, g1, step_graph, ingress, weights, ref_env, base_val(u));
            lemma_step_part(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u);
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
        if g1.kinds[nd.op] is ClientInput || g1.kinds[nd.op] is Weight {
            if rewrite_of(cert, b) is Replicate {
                assert(cert.rewrites.contains_key(b));
                assert(rewrite_ok(g1, b, cert.rewrites[b]));
            }
            assert(u.node == b);
            lemma_step_leaf(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u);
        } else {
            lemma_step_rewired(
                p,
                g1,
                cert,
                step_graph,
                cx,
                ingress,
                weights,
                faults,
                env,
                ref_env,
                u,
                me,
            );
        }
    }
}

} // verus!
