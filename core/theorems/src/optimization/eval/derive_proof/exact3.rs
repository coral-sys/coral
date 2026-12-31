//! `lemma_derive_clean_exact`: the induction over all node kinds, laws included.
//!
//! A law's node `m` (base `b` law-rewritten) has the exact image
//! `law_node_exact(p, b's node, law nodes, ref inputs of b, m)`; at `b` itself (sub 0) the law's
//! exactness (`law_exact_ok`) gives the reference. Every other node keeps exact2's image and step,
//! since no node outside a law reads a law's internal node. `lemma_derive_clean_exact_core` derives
//! the premises of `lemma_derive_clean_exact_full` from the public statement's (`admissible_data`,
//! `partitions_right`, `laws_right`).
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::derive_proof::exact::*;
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::derive_proof::exact2::*;
#[cfg(verus_keep_ghost)]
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

// ---------------------------------------------------------------- Laws in a certificate (`law_of`
// is in `coral_spec::{model::eval, optimization::preservation}`)
/// `m` is a node of the law that replaces its base, not a slice of the law's result.
pub open spec fn law_own(g1: OperatorGraph, cert: RewriteCert, m: GraphNodeId) -> bool {
    law_of(g1, cert, base_id(m)) is Some && m.sub <= rewrite_sub_count(cert, base_id(m))
}

/// A law replaces a non-leaf node and adds only non-leaf nodes (from `laws_wf`:
/// `lemma_laws_non_leaf`).
pub open spec fn laws_non_leaf(g1: OperatorGraph, cert: RewriteCert) -> bool {
    forall|b: GraphNodeId| #[trigger]
        law_of(g1, cert, b) is Some ==> {
            &&& !is_leaf(g1, g1.nodes[b].op)
            &&& forall|m: GraphNodeId| #[trigger]
                law_of(g1, cert, b)->Some_0.0.contains_key(m) ==> !is_leaf(
                    g1,
                    law_of(g1, cert, b)->Some_0.0[m].op,
                )
        }
}

/// The exact image of optimized-graph value `u`: a law's internal node its law value, everything
/// else `image_outside_laws`.
pub open spec fn exact_image(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    ref_env: Env,
    u: ValueId,
) -> Option<Tensor> {
    let b = base_id(u.node);
    match law_of(g1, cert, b) {
        Some(r) => if 0 < u.node.sub <= rewrite_sub_count(cert, b) && !is_pad(
            g1,
            step_graph,
            u.step,
        ) {
            law_node_exact(
                p,
                g1.nodes[b],
                r.0,
                reference_inputs(g1, step_graph, ref_env, base_val(u)),
                u.node,
            )
        } else {
            image_outside_laws(p, g1, cert, step_graph, ref_env, u)
        },
        None => image_outside_laws(p, g1, cert, step_graph, ref_env, u),
    }
}

/// The premises that every step of the induction reads.
pub open spec fn rewrites_and_laws_right(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
) -> bool {
    &&& rewrites_ok(g1, cert)
    &&& exact_policy(p)
    &&& partitions_right(p, g1, cert)
    &&& laws_right(p, g1, cert)
    &&& laws_non_leaf(g1, cert)
}

pub open spec fn image_step_premises_with_laws(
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
    &&& rewrites_and_laws_right(p, g1, cert)
    &&& explains_optimized_graph(p, g1, cert, step_graph, cx, ingress, weights, faults, env)
    &&& is_reference_env(p, g1, step_graph, ingress, weights, ref_env)
    &&& env.contains_key(u)
    &&& !faults.contains(u)
    &&& ref_env.contains_key(base_val(u))
    &&& derive(g1, cert).nodes.contains_key(u.node)
    &&& forall|i: int, j: int|
        0 <= i < ids2.len() && 0 <= j < ids2[i].len() ==> {
            &&& exact_image(p, g1, cert, step_graph, ref_env, ids2[i][j]) is Some
            &&& env[#[trigger] ids2[i][j]] == Outcome::Ok(
                exact_image(p, g1, cert, step_graph, ref_env, ids2[i][j])->Some_0,
            )
        }
}

pub open spec fn value_is_exact_image(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    env: Env,
    ref_env: Env,
    u: ValueId,
) -> bool {
    &&& exact_image(p, g1, cert, step_graph, ref_env, u) is Some
    &&& env[u] == Outcome::Ok(exact_image(p, g1, cert, step_graph, ref_env, u)->Some_0)
}

// ---------------------------------------------------------------- Inputs
/// The steps of a current-step window (any edge) are the step itself.
pub proof fn lemma_cur_steps(d: StepGraph, t: StepId, w: DepWindow)
    requires
        is_cur(w),
    ensures
        window_steps(d, t, w) =~= seq![t],
{
    assert(ancestor(d, t, w.edge, 0) == Some(t));
}

/// The input of a law node: external inputs are the replaced node's reference-graph inputs (same
/// source, same window), internal ones a law node of the same base at the current step.
pub proof fn lemma_law_input(
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    u: ValueId,
    i: int,
    j: int,
)
    requires
        law_of(g1, cert, base_id(u.node)) is Some,
        law_shape_ok(
            base_id(u.node),
            g1.nodes[base_id(u.node)],
            law_of(g1, cert, base_id(u.node))->Some_0.0,
        ),
        rewrites_ok(g1, cert),
        derive(g1, cert).nodes.contains_key(u.node),
        derive(g1, cert).nodes[u.node] == law_of(g1, cert, base_id(u.node))->Some_0.0[u.node],
        law_of(g1, cert, base_id(u.node))->Some_0.0.contains_key(u.node),
        0 <= i < input_ids(derive(g1, cert), step_graph, u).len(),
        0 <= j < input_ids(derive(g1, cert), step_graph, u)[i].len(),
    ensures
        ({
            let b = base_id(u.node);
            let nd = g1.nodes[b];
            let r0 = law_of(g1, cert, b)->Some_0.0;
            let inp = r0[u.node].inputs[i];
            let x2 = input_ids(derive(g1, cert), step_graph, u)[i][j];
            let ids1 = input_ids(g1, step_graph, base_val(u));
            &&& ext_pos(nd, inp) is Some ==> {
                let pos = ext_pos(nd, inp)->Some_0;
                &&& 0 <= pos < nd.inputs.len() && nd.inputs[pos] == inp
                &&& input_ids(derive(g1, cert), step_graph, u)[i] == ids1[pos]
                &&& x2 == ids1[pos][j] && base_val(x2) == x2 && x2.node.sub == 0
            }
            &&& ext_pos(nd, inp) is None ==> {
                &&& law_internal_ok(u.node, inp.source) && r0.contains_key(inp.source)
                &&& j == 0 && x2 == (ValueId { step: u.step, node: inp.source })
                &&& base_val(x2) == base_val(u) && x2.node.sub >= 1
            }
        }),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let nd = g1.nodes[b];
    let r0 = law_of(g1, cert, b)->Some_0.0;
    let inp = r0[u.node].inputs[i];
    assert(operator_graph_nodes_ok(g1));
    lemma_image_base(g1, cert, u.node);
    assert(d.nodes[u.node].inputs[i] == inp);
    lemma_ext_pos(nd, inp);
    if ext_pos(nd, inp) is Some {
        let pos = ext_pos(nd, inp)->Some_0;
        assert(0 <= pos < nd.inputs.len() && nd.inputs[pos] == inp);
        assert(g1.nodes.contains_key(inp.source));
        assert(inp.source.sub == 0);
        assert(input_ids(d, step_graph, u)[i] =~= input_ids(g1, step_graph, base_val(u))[pos]);
    } else {
        assert(r0[u.node].inputs[i] == inp);
        lemma_cur_steps(step_graph, u.step, inp.window);
        assert(inp.source.base == b.base);
    }
}

// ---------------------------------------------------------------- The law step
/// `law_node_exact_inputs` of a law node over the reference inputs of its base is the first `i` of
/// its optimized-graph input values.
proof fn lemma_law_ins(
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
)
    requires
        !is_pad(g1, step_graph, u.step),
        image_step_premises_with_laws(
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
        ),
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
            reference_inputs(g1, step_graph, ref_env, base_val(u)),
            u.node,
            i,
        ) == Some(ok_values(env, input_ids(derive(g1, cert), step_graph, u)).take(i)),
    decreases i,
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let nd = g1.nodes[b];
    let r0 = law_of(g1, cert, b)->Some_0.0;
    let cs = reference_inputs(g1, step_graph, ref_env, base_val(u));
    let ids2 = input_ids(d, step_graph, u);
    let vals = ok_values(env, ids2);
    if i <= 0 {
        assert(vals.take(0) =~= Seq::<Seq<Tensor>>::empty());
    } else {
        lemma_law_ins(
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
            i - 1,
        );
        let inp = r0[u.node].inputs[i - 1];
        assert(vals.take(i) =~= vals.take(i - 1).push(vals[i - 1]));
        assert(ids2.len() == d.nodes[u.node].inputs.len());
        lemma_ext_pos(nd, inp);
        if ext_pos(nd, inp) is Some {
            let pos = ext_pos(nd, inp)->Some_0;
            assert forall|j: int| 0 <= j < ids2[i - 1].len() implies ok_value(
                env[#[trigger] ids2[i - 1][j]],
            ) == cs[pos][j] by {
                lemma_law_input(g1, cert, step_graph, u, i - 1, j);
                let x2 = ids2[i - 1][j];
                lemma_inputs_outside_laws(
                    p,
                    g1,
                    cert,
                    step_graph,
                    ingress,
                    weights,
                    ref_env,
                    u,
                    i - 1,
                    j,
                );
                lemma_ref_ok(p, g1, step_graph, ingress, weights, ref_env, x2);
                lemma_img_full(p, g1, cert, step_graph, ref_env, x2);
            }
            lemma_law_input_ext_len(g1, cert, step_graph, u, i - 1);
            assert(vals[i - 1] =~= cs[pos]);
        } else {
            lemma_law_input_int(g1, cert, step_graph, u, i - 1);
            let x2 = ids2[i - 1][0];
            assert(env[ids2[i - 1][0]] == Outcome::Ok(
                exact_image(p, g1, cert, step_graph, ref_env, ids2[i - 1][0])->Some_0,
            ));
            lemma_law_subs(g1, cert, b, inp.source);
            assert(exact_image(p, g1, cert, step_graph, ref_env, x2) == law_node_exact(
                p,
                nd,
                r0,
                cs,
                inp.source,
            ));
            assert(vals[i - 1] =~= seq![ok_value(env[x2])]);
        }
    }
}

/// An external input's optimized-graph values are the reference-graph input's (the whole list, so
/// the lengths agree).
pub proof fn lemma_law_input_ext_len(
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    u: ValueId,
    i: int,
)
    requires
        rewrites_ok(g1, cert),
        law_of(g1, cert, base_id(u.node)) is Some,
        derive(g1, cert).nodes.contains_key(u.node),
        derive(g1, cert).nodes[u.node] == law_of(g1, cert, base_id(u.node))->Some_0.0[u.node],
        0 <= i < derive(g1, cert).nodes[u.node].inputs.len(),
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
            &&& 0 <= pos < g1.nodes[base_id(u.node)].inputs.len()
            &&& input_ids(derive(g1, cert), step_graph, u)[i] =~= input_ids(
                g1,
                step_graph,
                base_val(u),
            )[pos]
        }),
{
    let b = base_id(u.node);
    let nd = g1.nodes[b];
    let inp = law_of(g1, cert, b)->Some_0.0[u.node].inputs[i];
    lemma_ext_pos(nd, inp);
    let pos = ext_pos(nd, inp)->Some_0;
    assert(0 <= pos < nd.inputs.len() && nd.inputs[pos] == inp);
    lemma_image_base(g1, cert, u.node);
}

/// An internal input is one value: the law node it names, at the current step.
pub proof fn lemma_law_input_int(
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    u: ValueId,
    i: int,
)
    requires
        rewrites_ok(g1, cert),
        law_of(g1, cert, base_id(u.node)) is Some,
        law_shape_ok(
            base_id(u.node),
            g1.nodes[base_id(u.node)],
            law_of(g1, cert, base_id(u.node))->Some_0.0,
        ),
        law_of(g1, cert, base_id(u.node))->Some_0.0.contains_key(u.node),
        derive(g1, cert).nodes.contains_key(u.node),
        derive(g1, cert).nodes[u.node] == law_of(g1, cert, base_id(u.node))->Some_0.0[u.node],
        0 <= i < derive(g1, cert).nodes[u.node].inputs.len(),
        ext_pos(
            g1.nodes[base_id(u.node)],
            law_of(g1, cert, base_id(u.node))->Some_0.0[u.node].inputs[i],
        ) is None,
    ensures
        ({
            let r0 = law_of(g1, cert, base_id(u.node))->Some_0.0;
            let inp = r0[u.node].inputs[i];
            let ids2 = input_ids(derive(g1, cert), step_graph, u);
            &&& law_internal_ok(u.node, inp.source) && r0.contains_key(inp.source)
            &&& ids2[i] =~= seq![ValueId { step: u.step, node: inp.source }]
            &&& base_id(inp.source) == base_id(u.node)
            &&& inp.source.sub >= 1
        }),
{
    let b = base_id(u.node);
    let r0 = law_of(g1, cert, b)->Some_0.0;
    let inp = r0[u.node].inputs[i];
    assert(law_internal_ok(u.node, inp.source) && r0.contains_key(inp.source) && is_cur(
        inp.window,
    ));
    lemma_cur_steps(step_graph, u.step, inp.window);
    assert(inp.source.base == b.base);
}

/// A law node is the exact function of its optimized-graph inputs, which `law_node_exact` names; at
/// the law's own node (sub 0) the law's exactness makes it the reference.
proof fn lemma_step_law(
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
        image_step_premises_with_laws(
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
        ),
        law_own(g1, cert, u.node),
    ensures
        value_is_exact_image(p, g1, cert, step_graph, env, ref_env, u),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let bv = base_val(u);
    let nd = g1.nodes[b];
    let r = law_of(g1, cert, b)->Some_0;
    let r0 = r.0;
    let cs = reference_inputs(g1, step_graph, ref_env, bv);
    let ids2 = input_ids(d, step_graph, u);
    lemma_classify(g1, cert, u.node);
    lemma_derive_fields(g1, cert);
    lemma_image_base(g1, cert, u.node);
    let law = rewrite_of(cert, b)->ProvedLaw_law;
    assert((g1.laws.apply)(law, g1.nodes, b) == Some(r));
    assert(cert.rewrites.contains_key(b));
    assert(law_entry_ok(p, b, nd, r0)) by {
        reveal(laws_right);
    }
    assert(r0.contains_key(u.node) && d.nodes[u.node] == r0[u.node]);
    assert(!is_leaf(g1, nd.op) && !is_leaf(g1, r0[u.node].op));
    assert(g1.kinds.contains_key(r0[u.node].op)) by {
        assert(cert.rewrites.contains_key(b));
        assert(rewrite_ok(g1, b, cert.rewrites[b]));
    }
    lemma_env_step(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    assert(all_ok(env, ids2));
    lemma_law_ins(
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
        d.nodes[u.node].inputs.len() as int,
    );
    assert(ok_values(env, ids2).take(ids2.len() as int) =~= ok_values(env, ids2));
    assert(law_node_exact(p, nd, r0, cs, u.node) == (p.exact)(r0[u.node].op, ok_values(env, ids2)));
    if u.node.sub == 0 {
        assert(u.node == b);
        lemma_ref_ok(p, g1, step_graph, ingress, weights, ref_env, bv);
        assert(law_exact_ok(p, b, nd, r0));
        assert((p.exact)(nd.op, cs) == Some(ok_value(ref_env[bv])));
        lemma_img_full(p, g1, cert, step_graph, ref_env, u);
    }
}

// ---------------------------------------------------------------- Inputs of a node outside a law
/// A node outside a law reads no law's internal node, so `image_outside_laws` and `exact_image`
/// agree on its inputs; and every input's base value is named by the reference.
proof fn lemma_inputs_outside_laws(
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
        rewrites_and_laws_right(p, g1, cert),
        !is_pad(g1, step_graph, u.step),
        is_reference_env(p, g1, step_graph, ingress, weights, ref_env),
        ref_env.contains_key(base_val(u)),
        derive(g1, cert).nodes.contains_key(u.node),
        0 <= i < input_ids(derive(g1, cert), step_graph, u).len(),
        0 <= j < input_ids(derive(g1, cert), step_graph, u)[i].len(),
    ensures
        ref_env.contains_key(base_val(input_ids(derive(g1, cert), step_graph, u)[i][j])),
        !law_own(g1, cert, u.node) ==> exact_image(
            p,
            g1,
            cert,
            step_graph,
            ref_env,
            input_ids(derive(g1, cert), step_graph, u)[i][j],
        ) == image_outside_laws(
            p,
            g1,
            cert,
            step_graph,
            ref_env,
            input_ids(derive(g1, cert), step_graph, u)[i][j],
        ),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let bv = base_val(u);
    let nd = g1.nodes[b];
    let x = d.nodes[u.node];
    let x2 = input_ids(d, step_graph, u)[i][j];
    let ids1 = input_ids(g1, step_graph, bv);
    lemma_classify(g1, cert, u.node);
    lemma_derive_fields(g1, cert);
    lemma_image_base(g1, cert, u.node);
    assert(operator_graph_nodes_ok(g1));
    assert(x2 == ValueId {
        step: window_steps(step_graph, u.step, x.inputs[i].window)[j],
        node: x.inputs[i].source,
    });
    if law_own(g1, cert, u.node) {
        let r0 = law_of(g1, cert, b)->Some_0.0;
        let law = rewrite_of(cert, b)->ProvedLaw_law;
        assert((g1.laws.apply)(law, g1.nodes, b) == law_of(g1, cert, b));
        assert(cert.rewrites.contains_key(b));
        assert(law_entry_ok(p, b, nd, r0)) by {
            reveal(laws_right);
        }
        lemma_law_input(g1, cert, step_graph, u, i, j);
        lemma_ext_pos(nd, r0[u.node].inputs[i]);
        if ext_pos(nd, r0[u.node].inputs[i]) is Some {
            lemma_ref_step(p, g1, step_graph, ingress, weights, ref_env, bv);
        }
    } else {
        // No node of a law: rewired, combine, part or slice.
        lemma_inputs_nonlaw(p, g1, cert, step_graph, ingress, weights, ref_env, u, i, j);
    }
}

/// `lemma_inputs_outside_laws` for a node that is no law's own.
#[verifier::spinoff_prover]
proof fn lemma_inputs_nonlaw(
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
        rewrites_and_laws_right(p, g1, cert),
        !is_pad(g1, step_graph, u.step),
        is_reference_env(p, g1, step_graph, ingress, weights, ref_env),
        ref_env.contains_key(base_val(u)),
        derive(g1, cert).nodes.contains_key(u.node),
        !law_own(g1, cert, u.node),
        0 <= i < input_ids(derive(g1, cert), step_graph, u).len(),
        0 <= j < input_ids(derive(g1, cert), step_graph, u)[i].len(),
    ensures
        ref_env.contains_key(base_val(input_ids(derive(g1, cert), step_graph, u)[i][j])),
        exact_image(
            p,
            g1,
            cert,
            step_graph,
            ref_env,
            input_ids(derive(g1, cert), step_graph, u)[i][j],
        ) == image_outside_laws(
            p,
            g1,
            cert,
            step_graph,
            ref_env,
            input_ids(derive(g1, cert), step_graph, u)[i][j],
        ),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let bv = base_val(u);
    let nd = g1.nodes[b];
    let x = d.nodes[u.node];
    let x2 = input_ids(d, step_graph, u)[i][j];
    let ids1 = input_ids(g1, step_graph, bv);
    lemma_classify(g1, cert, u.node);
    lemma_image_base(g1, cert, u.node);
    assert(operator_graph_nodes_ok(g1));
    assert(u.node.sub <= rewrite_sub_count(cert, b) ==> !(rewrite_of(cert, b) is ProvedLaw)) by {
        if rewrite_of(cert, b) is ProvedLaw {
            assert(cert.rewrites.contains_key(b));
            assert(rewrite_ok(g1, b, cert.rewrites[b]));
        }
    }
    assert(x2 == ValueId {
        step: window_steps(step_graph, u.step, x.inputs[i].window)[j],
        node: x.inputs[i].source,
    });
    if u.node.sub > rewrite_sub_count(cert, b) {
        // A slice: its base's full value at the current step.
        lemma_cur_steps(step_graph, u.step, now());
        assert(x2 == ValueId { step: u.step, node: b });
    } else if partition_ops_of(g1, cert, b) is Some {
        let po = partition_ops_of(g1, cert, b)->Some_0;
        assert(cert.rewrites.contains_key(b));
        assert(rewrite_ok(g1, b, cert.rewrites[b]));
        assert(!is_leaf(g1, nd.op));
        if u.node.sub == 0 {
            lemma_cur_steps(step_graph, u.step, now());
            assert(base_val(x2) == bv);
        } else {
            let k = (u.node.sub - 1) as nat;
            let s = nd.inputs[i].source;
            assert(g1.nodes.contains_key(s) && s.sub == 0);
            assert(x.inputs[i] == part_input(g1, cert, b, po, k, i));
            lemma_ref_step(p, g1, step_graph, ingress, weights, ref_env, bv);
            assert(ids1[i][j] == ValueId {
                step: window_steps(step_graph, u.step, x.inputs[i].window)[j],
                node: s,
            });
            if sliced(po, i) && !chained(g1, cert, po, s, i) {
                assert(x2.node.sub > rewrite_sub_count(cert, s));
            } else if !sliced(po, i) {
                lemma_read_of(cert, b, nid(b.base, k + 1), i as nat, s);
            }
        }
    } else {
        let me = if rewrite_of(cert, b) is Replicate {
            u.node
        } else {
            b
        };
        lemma_ids_mirror(g1, cert, step_graph, u, me);
        lemma_ref_step(p, g1, step_graph, ingress, weights, ref_env, bv);
    }
}

// ---------------------------------------------------------------- The induction
#[verifier::spinoff_prover]
proof fn lemma_clean_value_is_exact_image(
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
    s: ISet<ValueId>,
    r2: spec_fn(GraphNodeId) -> nat,
    u: ValueId,
)
    requires
        rewrites_and_laws_right(p, g1, cert),
        operator_graph_shape_ok(derive(g1, cert)),
        explains_optimized_graph(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        is_reference_env(p, g1, step_graph, ingress, weights, ref_env),
        ranked_by(derive(g1, cert), r2),
        clean_set(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, s),
        s.contains(u),
        env.contains_key(u),
        ref_env.contains_key(base_val(u)),
    ensures
        value_is_exact_image(p, g1, cert, step_graph, env, ref_env, u),
    decreases value_definition_rank(derive(g1, cert), step_graph, u.step), r2(u.node),
{
    let d = derive(g1, cert);
    let ids2 = input_ids(d, step_graph, u);
    if is_pad(g1, step_graph, u.step) {
        lemma_env_pad(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
        return;
    }
    lemma_env_node(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    lemma_clean_step(p, g1, cert, step_graph, cx, ingress, weights, faults, s, u);
    lemma_derive_fields(g1, cert);
    let x = d.nodes[u.node];
    if !(g1.kinds[x.op] is ClientInput) && !(g1.kinds[x.op] is Weight) {
        lemma_env_step(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    } else {
        assert(operator_graph_nodes_ok(d));
        assert(x.inputs.len() == 0);
        assert(ids2.len() == 0);
    }
    assert forall|i: int, j: int| 0 <= i < ids2.len() && 0 <= j < ids2[i].len() implies {
        &&& exact_image(p, g1, cert, step_graph, ref_env, ids2[i][j]) is Some
        &&& env[#[trigger] ids2[i][j]] == Outcome::Ok(
            exact_image(p, g1, cert, step_graph, ref_env, ids2[i][j])->Some_0,
        )
    } by {
        let x2 = ids2[i][j];
        lemma_inputs_outside_laws(p, g1, cert, step_graph, ingress, weights, ref_env, u, i, j);
        lemma_input_smaller(d, step_graph, r2, u, i, j);
        lemma_clean_value_is_exact_image(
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
            s,
            r2,
            x2,
        );
    }
    assert(image_step_premises_with_laws(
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
    ));
    if law_own(g1, cert, u.node) {
        lemma_step_law(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u);
    } else {
        assert forall|i: int, j: int| 0 <= i < ids2.len() && 0 <= j < ids2[i].len() implies {
            &&& image_outside_laws(p, g1, cert, step_graph, ref_env, ids2[i][j]) is Some
            &&& env[#[trigger] ids2[i][j]] == Outcome::Ok(
                image_outside_laws(p, g1, cert, step_graph, ref_env, ids2[i][j])->Some_0,
            )
        } by {
            lemma_inputs_outside_laws(p, g1, cert, step_graph, ingress, weights, ref_env, u, i, j);
        }
        assert(step_pre(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u));
        let b = base_id(u.node);
        assert(rewrite_of(cert, b) is ProvedLaw ==> u.node.sub > rewrite_sub_count(cert, b)) by {
            if rewrite_of(cert, b) is ProvedLaw {
                assert(cert.rewrites.contains_key(b));
                assert(rewrite_ok(g1, b, cert.rewrites[b]));
            }
        }
        lemma_step(p, g1, cert, step_graph, cx, ingress, weights, faults, env, ref_env, u);
    }
}

/// `lemma_derive_clean_exact` with `admissible_data` taken apart: for a certificate whose rewrites
/// pass their data checks, laws included, and whose optimized graph is well shaped
/// (`operator_graph_shape_ok`), under an exact policy whose partitions and laws satisfy their exact
/// laws (`partitions_right`, `laws_right`), a clean full value of the optimized graph that the
/// valuation names equals the exact reference at its base.
pub proof fn lemma_derive_clean_exact_full(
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
    w: ValueId,
)
    requires
        rewrites_ok(g1, cert),
        operator_graph_shape_ok(derive(g1, cert)),
        laws_non_leaf(g1, cert),
        exact_policy(p),
        partitions_right(p, g1, cert),
        laws_right(p, g1, cert),
        explains(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, env),
        reference_env(p, g1, step_graph, ingress, weights, ref_env),
        clean(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, w),
        env.contains_key(w),
        full_node(cert, w.node),
        ref_env.contains_key(base_val(w)),
    ensures
        env[w] == ref_env[base_val(w)],
{
    let w2 = optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights);
    assert(same_step_acyclic(derive(g1, cert)));
    let r2 = choose|r: spec_fn(GraphNodeId) -> nat| ranked_by(derive(g1, cert), r);
    let s = choose|s: ISet<ValueId>|
        s.contains(w) && ancestor_closed(w2, s) && forall|x: ValueId| #[trigger]
            s.contains(x) ==> !faults.contains(x);
    reveal(explains_optimized_graph);
    reveal(is_reference_env);
    reveal(clean_set);
    lemma_clean_value_is_exact_image(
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
        s,
        r2,
        w,
    );
    lemma_ref_ok(p, g1, step_graph, ingress, weights, ref_env, base_val(w));
    lemma_img_full(p, g1, cert, step_graph, ref_env, w);
}

/// `laws_wf` (in `rewrite_ok`) gives `laws_non_leaf`.
pub proof fn lemma_laws_non_leaf(g1: OperatorGraph, cert: RewriteCert)
    requires
        rewrites_ok(g1, cert),
    ensures
        laws_non_leaf(g1, cert),
{
    assert forall|b: GraphNodeId| #[trigger] law_of(g1, cert, b) is Some implies {
        &&& !is_leaf(g1, g1.nodes[b].op)
        &&& forall|m: GraphNodeId| #[trigger]
            law_of(g1, cert, b)->Some_0.0.contains_key(m) ==> !is_leaf(
                g1,
                law_of(g1, cert, b)->Some_0.0[m].op,
            )
    } by {
        assert(cert.rewrites.contains_key(b));
        assert(rewrite_ok(g1, b, cert.rewrites[b]));
    }
}

/// `crate::optimization::eval::lemma_derive_clean_exact`'s statement, proved from
/// `lemma_derive_clean_exact_full`: `admissible_data` gives the data facts and the optimized
/// graph's shape.
pub proof fn lemma_derive_clean_exact_core(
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
    w: ValueId,
)
    requires
        admissible_data(g1, cert),
        partitions_right(p, g1, cert),
        laws_right(p, g1, cert),
        exact_policy(p),
        explains(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, env),
        reference_env(p, g1, step_graph, ingress, weights, ref_env),
        clean(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, w),
        env.contains_key(w),
        full_node(cert, w.node),
        ref_env.contains_key(ValueId { step: w.step, node: base_id(w.node) }),
    ensures
        env[w] == ref_env[(ValueId { step: w.step, node: base_id(w.node) })],
{
    lemma_admissible_rewrites_ok(g1, cert);
    lemma_laws_non_leaf(g1, cert);
    lemma_derive_clean_exact_full(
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
        w,
    );
}

} // verus!
