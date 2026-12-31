//! Part 3 of the existence form: chained parts and the minimal cone, and the induction over it.
#![allow(
    unused_imports,
    reason = "each part of the split existence form takes the shared imports of exists.rs"
)]
use crate::optimization::eval::derive_proof::exists::*;
use super::invariant::*;
use super::kinds::*;
use crate::optimization::eval::derive_proof::exact::*;
use crate::optimization::eval::derive_proof::exact2::*;
use crate::optimization::eval::derive_proof::exact3::*;
use crate::optimization::eval::expand_lemmas::dag::*;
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

// ================================================================ Part 3: chained parts (the
// minimal cone) A chained producer's full value is never evaluated; its consumer's parts read its
// parts. In the minimal cone of `w` (`anc`: the least set that holds `w` and the inputs of each of
// its non-padding values) a part's siblings are all present: a part is read only by its combine,
// which reads every part, or by a chained consumer's part, whose siblings (present by the same
// argument) read the producer's other parts. So `big` names a chained producer through all of its
// parts.
/// A value `x` at the step of member `at.1` of reference-graph input `at.0` of `u`'s base, and at
/// any node of that input's base (a copy, a part, a law's node, a slice), is below `u` in the
/// induction measure (`value_definition_rank` its step, then `optimized_graph_rank`).
pub(crate) proof fn lemma_image_meas(
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    r1: spec_fn(GraphNodeId) -> nat,
    u: ValueId,
    at: (int, int),
    x: ValueId,
)
    requires
        ranked_by(g1, r1),
        g1.nodes.contains_key(base_id(u.node)),
        0 <= at.0 < input_ids(g1, step_graph, base_val(u)).len(),
        0 <= at.1 < input_ids(g1, step_graph, base_val(u))[at.0].len(),
        x.step == input_ids(g1, step_graph, base_val(u))[at.0][at.1].step,
        base_id(x.node) == input_ids(g1, step_graph, base_val(u))[at.0][at.1].node,
    ensures
        value_definition_rank(g1, step_graph, x.step) < value_definition_rank(
            g1,
            step_graph,
            u.step,
        ) || (value_definition_rank(g1, step_graph, x.step) == value_definition_rank(
            g1,
            step_graph,
            u.step,
        ) && optimized_graph_rank(g1, cert, r1)(x.node) < optimized_graph_rank(g1, cert, r1)(
            u.node,
        )),
{
    let (pos, j) = at;
    let b = base_id(u.node);
    let inp = g1.nodes[b].inputs[pos];
    assert(input_ids(g1, step_graph, base_val(u))[pos] == window_steps(
        step_graph,
        u.step,
        inp.window,
    ).map_values(|s: StepId| ValueId { step: s, node: inp.source }));
    if holds_group(step_graph, inp.window) {
        lemma_reads_group(g1, b, pos);
    }
    lemma_lands(reads_group(g1, step_graph.group), step_graph, u.step, inp.window, j);
    if in_group(g1, inp.window) {
        lemma_image_below(g1, cert, r1, pos, x.node, u.node);
    }
}

/// An optimized-graph value's input is below it in the measure, and a node that is no law's own
/// reads no law's internal node.
pub(crate) proof fn lemma_input_meas(
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    r1: spec_fn(GraphNodeId) -> nat,
    u: ValueId,
    i: int,
    j: int,
)
    requires
        rewrites_ok(g1, cert),
        ranked_by(g1, r1),
        derive(g1, cert).nodes.contains_key(u.node),
        0 <= i < input_ids(derive(g1, cert), step_graph, u).len(),
        0 <= j < input_ids(derive(g1, cert), step_graph, u)[i].len(),
    ensures
        ({
            let x2 = input_ids(derive(g1, cert), step_graph, u)[i][j];
            &&& value_definition_rank(g1, step_graph, x2.step) < value_definition_rank(
                g1,
                step_graph,
                u.step,
            ) || (value_definition_rank(g1, step_graph, x2.step) == value_definition_rank(
                g1,
                step_graph,
                u.step,
            ) && optimized_graph_rank(g1, cert, r1)(x2.node) < optimized_graph_rank(g1, cert, r1)(
                u.node,
            ))
            &&& !law_own(g1, cert, u.node) ==> !law_int(g1, cert, x2)
        }),
{
    let d = derive(g1, cert);
    let inp = d.nodes[u.node].inputs[i];
    assert(input_ids(d, step_graph, u)[i] == window_steps(
        step_graph,
        u.step,
        inp.window,
    ).map_values(|s: StepId| ValueId { step: s, node: inp.source }));
    lemma_optimized_graph_falls(g1, cert, r1, u.node, i);
    lemma_lands(reads_group(g1, step_graph.group), step_graph, u.step, inp.window, j);
    if !law_own(g1, cert, u.node) {
        lemma_input_outside(g1, cert, step_graph, u, i, j);
    }
}

/// A node that is no law's own reads no law's internal node: it reads its own base, a full node, a
/// part or a slice.
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_input_outside(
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
        !law_own(g1, cert, u.node),
        0 <= i < input_ids(derive(g1, cert), step_graph, u).len(),
        0 <= j < input_ids(derive(g1, cert), step_graph, u)[i].len(),
    ensures
        !law_int(g1, cert, input_ids(derive(g1, cert), step_graph, u)[i][j]),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let nd = g1.nodes[b];
    let x = d.nodes[u.node];
    let x2 = input_ids(d, step_graph, u)[i][j];
    lemma_classify(g1, cert, u.node);
    assert(operator_graph_nodes_ok(g1));
    assert(x2 == ValueId {
        step: window_steps(step_graph, u.step, x.inputs[i].window)[j],
        node: x.inputs[i].source,
    });
    if u.node.sub > rewrite_sub_count(cert, b) {
        // A slice: its base's full value.
        assert(x2.node == b);
    } else if partition_ops_of(g1, cert, b) is Some {
        let po = partition_ops_of(g1, cert, b)->Some_0;
        assert(cert.rewrites.contains_key(b));
        assert(rewrite_ok(g1, b, cert.rewrites[b]));
        if u.node.sub == 0 {
            assert(x.inputs[i] == Input { source: nid(b.base, (i + 1) as nat), window: now() });
            assert(base_id(x2.node) == b);
        } else {
            let k = (u.node.sub - 1) as nat;
            let s = nd.inputs[i].source;
            assert(g1.nodes.contains_key(s) && s.sub == 0);
            assert(x.inputs[i] == part_input(g1, cert, b, po, k, i));
            if sliced(po, i) && !chained(g1, cert, po, s, i) {
                assert(x2.node.sub > rewrite_sub_count(cert, s));
            } else if !sliced(po, i) {
                lemma_read_of(cert, b, nid(b.base, k + 1), i as nat, s);
                lemma_full_node_is_no_part(g1, cert, x2);
            }
        }
    } else {
        let me = if rewrite_of(cert, b) is Replicate {
            u.node
        } else {
            b
        };
        assert(x == rewire(cert, b, me, nd)) by {
            if rewrite_of(cert, b) is ProvedLaw {
                assert(cert.rewrites.contains_key(b));
                assert(rewrite_ok(g1, b, cert.rewrites[b]));
            }
        }
        lemma_rewire(cert, b, me, nd);
        assert(g1.nodes.contains_key(nd.inputs[i].source));
        lemma_read_of(cert, b, me, i as nat, nd.inputs[i].source);
        lemma_full_node_is_no_part(g1, cert, x2);
    }
}

/// `t` holds every input of each of its values that is not at a padding step (a padding value reads
/// nothing).
pub open spec fn closed_past_padding(w2: EvaluationContext, t: ISet<ValueId>) -> bool {
    forall|x: ValueId, i: int, j: int|
        #![trigger t.contains(x), input_ids(w2.operator_graph, w2.step_graph, x)[i][j]]
        t.contains(x) && !is_pad(w2.operator_graph, w2.step_graph, x.step) && 0 <= i < input_ids(
            w2.operator_graph,
            w2.step_graph,
            x,
        ).len() && 0 <= j < input_ids(w2.operator_graph, w2.step_graph, x)[i].len() ==> t.contains(
            input_ids(w2.operator_graph, w2.step_graph, x)[i][j],
        )
}

/// An input-closed set is closed past non-padding values.
pub proof fn lemma_closed_past_padding(w2: EvaluationContext, t: ISet<ValueId>)
    requires
        ancestor_closed(w2, t),
    ensures
        closed_past_padding(w2, t),
{
}

/// The minimal cone of `w`: the values every set holding `w` and closed past non-padding values
/// holds.
pub open spec fn anc(w2: EvaluationContext, w: ValueId) -> ISet<ValueId> {
    ISet::new(
        |x: ValueId|
            forall|t: ISet<ValueId>| #[trigger]
                closed_past_padding(w2, t) && t.contains(w) ==> t.contains(x),
    )
}

/// Part `x`'s siblings (every part of its base at its step) are in `a`.
pub open spec fn sibs_in(
    g1: OperatorGraph,
    cert: RewriteCert,
    a: ISet<ValueId>,
    x: ValueId,
) -> bool {
    is_nonleaf_part(g1, cert, x) ==> forall|k: int|
        0 <= k < rewrite_of(cert, base_id(x.node))->Partition_parts.len() ==> a.contains(
            #[trigger] sib(x, k),
        )
}

/// Part `k` of `x`'s base at `x`'s step.
pub open spec fn sib(x: ValueId, k: int) -> ValueId {
    ValueId { step: x.step, node: nid(x.node.base, (k + 1) as nat) }
}

/// The minimal cone is closed past non-padding values (`closed_past_padding`), holds `w`, and lies
/// in every such set that holds `w`.
pub proof fn lemma_anc(w2: EvaluationContext, w: ValueId, t: ISet<ValueId>)
    ensures
        closed_past_padding(w2, anc(w2, w)),
        anc(w2, w).contains(w),
        closed_past_padding(w2, t) && t.contains(w) ==> forall|x: ValueId| #[trigger]
            anc(w2, w).contains(x) ==> t.contains(x),
{
    let a = anc(w2, w);
    assert forall|x: ValueId, i: int, j: int|
        #![trigger a.contains(x), input_ids(w2.operator_graph, w2.step_graph, x)[i][j]]
        a.contains(x) && !is_pad(w2.operator_graph, w2.step_graph, x.step) && 0 <= i < input_ids(
            w2.operator_graph,
            w2.step_graph,
            x,
        ).len() && 0 <= j < input_ids(
            w2.operator_graph,
            w2.step_graph,
            x,
        )[i].len() implies a.contains(input_ids(w2.operator_graph, w2.step_graph, x)[i][j]) by {
        assert forall|t2: ISet<ValueId>| #[trigger]
            closed_past_padding(w2, t2) && t2.contains(w) implies t2.contains(
            input_ids(w2.operator_graph, w2.step_graph, x)[i][j],
        ) by {
            assert(t2.contains(x));
        }
    }
}

/// The parts of a partitioned non-leaf reference-graph node are optimized-graph nodes, each its
/// part node.
pub proof fn lemma_sib_node(g1: OperatorGraph, cert: RewriteCert, b: GraphNodeId, k: int)
    requires
        rewrites_ok(g1, cert),
        g1.nodes.contains_key(b),
        b.sub == 0,
        partition_ops_of(g1, cert, b) is Some,
        0 <= k < rewrite_of(cert, b)->Partition_parts.len(),
    ensures
        derive(g1, cert).nodes.contains_key(nid(b.base, (k + 1) as nat)),
        derive(g1, cert).nodes[nid(b.base, (k + 1) as nat)] == part_node(
            g1,
            cert,
            b,
            partition_ops_of(g1, cert, b)->Some_0,
            k as nat,
        ),
{
    let m = nid(b.base, (k + 1) as nat);
    assert(base_id(m) == b);
    lemma_expand_cases(g1, cert, b, m);
    lemma_expand(g1, cert, b, m);
    lemma_derive_node(g1, cert, m);
}

/// `lemma_part_reader` at a part `x`: its input `i` is a part only when chained.
pub(crate) proof fn lemma_part_reader_part(
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    x: ValueId,
    i: int,
    j: int,
)
    requires
        rewrites_ok(g1, cert),
        derive(g1, cert).nodes.contains_key(x.node),
        g1.nodes.contains_key(base_id(x.node)),
        partition_ops_of(g1, cert, base_id(x.node)) is Some,
        1 <= x.node.sub <= rewrite_of(cert, base_id(x.node))->Partition_parts.len(),
        derive(g1, cert).nodes[x.node] == part_node(
            g1,
            cert,
            base_id(x.node),
            partition_ops_of(g1, cert, base_id(x.node))->Some_0,
            (x.node.sub - 1) as nat,
        ),
        0 <= i < input_ids(derive(g1, cert), step_graph, x).len(),
        0 <= j < input_ids(derive(g1, cert), step_graph, x)[i].len(),
        is_nonleaf_part(g1, cert, input_ids(derive(g1, cert), step_graph, x)[i][j]),
    ensures
        ({
            let d = derive(g1, cert);
            let z = input_ids(d, step_graph, x)[i][j];
            let kz = rewrite_of(cert, base_id(z.node))->Partition_parts.len();
            &&& is_nonleaf_part(g1, cert, x)
            &&& kz == rewrite_of(cert, base_id(x.node))->Partition_parts.len()
            &&& forall|k: int|
                0 <= k < kz ==> {
                    &&& d.nodes.contains_key((#[trigger] sib(x, k)).node)
                    &&& i < input_ids(d, step_graph, sib(x, k)).len() && j < input_ids(
                        d,
                        step_graph,
                        sib(x, k),
                    )[i].len()
                    &&& input_ids(d, step_graph, sib(x, k))[i][j] == sib(z, k)
                }
        }),
{
    let d = derive(g1, cert);
    let ids2 = input_ids(d, step_graph, x);
    let z = ids2[i][j];
    let b = base_id(x.node);
    let nd = g1.nodes[b];
    let xn = d.nodes[x.node];
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let kb = rewrite_of(cert, b)->Partition_parts.len();
    let k0 = (x.node.sub - 1) as nat;
    assert(operator_graph_nodes_ok(g1));
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
    assert(!is_leaf(g1, nd.op));
    let s0 = nd.inputs[i].source;
    assert(xn.inputs[i] == part_input(g1, cert, b, po, k0, i));
    assert(z.node == xn.inputs[i].source);
    assert(g1.nodes.contains_key(s0) && s0.sub == 0);
    if sliced(po, i) && chained(g1, cert, po, s0, i) {
        let ps = partition_ops_of(g1, cert, s0)->Some_0;
        assert(cert.rewrites.contains_key(s0));
        assert(rewrite_ok(g1, s0, cert.rewrites[s0]));
        assert(po.in_axes[i] is Some <==> po.in_slices[i] is Some);
        assert(slice_ops_listed(g1, po.in_slices[i], kb));
        assert(slice_ops_listed(g1, ps.out_slices, rewrite_of(cert, s0)->Partition_parts.len()));
        assert(base_id(z.node) == s0);
        assert forall|k: int| 0 <= k < kb implies {
            &&& d.nodes.contains_key((#[trigger] sib(x, k)).node)
            &&& i < input_ids(d, step_graph, sib(x, k)).len() && j < input_ids(
                d,
                step_graph,
                sib(x, k),
            )[i].len()
            &&& input_ids(d, step_graph, sib(x, k))[i][j] == sib(z, k)
        } by {
            lemma_sib_node(g1, cert, b, k);
            assert(sib(x, k).node == nid(b.base, (k + 1) as nat));
            assert(d.nodes[sib(x, k).node].inputs[i] == part_input(g1, cert, b, po, k as nat, i));
        }
    } else if sliced(po, i) {
        assert(z.node.sub > rewrite_sub_count(cert, base_id(s0)));
        assert(!is_nonleaf_part(g1, cert, z));
    } else {
        lemma_read_of(cert, b, nid(b.base, k0 + 1), i as nat, s0);
        assert(!is_nonleaf_part(g1, cert, z));
    }
}

/// A law node's input is never a part: an external input is a reference-graph node (sub 0), an
/// internal one a node of the law.
pub(crate) proof fn lemma_law_reads_no_part(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    x: ValueId,
    i: int,
    j: int,
)
    requires
        rewrites_ok(g1, cert),
        laws_right(p, g1, cert),
        derive(g1, cert).nodes.contains_key(x.node),
        law_own(g1, cert, x.node),
        0 <= i < input_ids(derive(g1, cert), step_graph, x).len(),
        0 <= j < input_ids(derive(g1, cert), step_graph, x)[i].len(),
    ensures
        !is_nonleaf_part(g1, cert, input_ids(derive(g1, cert), step_graph, x)[i][j]),
{
    lemma_law_facts(p, g1, cert, x.node);
    lemma_law_input(g1, cert, step_graph, x, i, j);
}

/// The facts of a law's own node `m`: its law's entry is checked, and `m` is the law's node.
pub proof fn lemma_law_facts(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    m: GraphNodeId,
)
    requires
        rewrites_ok(g1, cert),
        laws_right(p, g1, cert),
        derive(g1, cert).nodes.contains_key(m),
        law_own(g1, cert, m),
    ensures
        ({
            let b = base_id(m);
            let r0 = law_of(g1, cert, b)->Some_0.0;
            &&& g1.nodes.contains_key(b)
            &&& rewrite_of(cert, b) is ProvedLaw
            &&& partition_ops_of(g1, cert, b) is None
            &&& law_entry_ok(p, b, g1.nodes[b], r0)
            &&& r0.contains_key(m) && derive(g1, cert).nodes[m] == r0[m]
            &&& !is_leaf(g1, g1.nodes[b].op) && !is_leaf(g1, r0[m].op)
            &&& g1.kinds.contains_key(r0[m].op)
        }),
{
    let b = base_id(m);
    let r = law_of(g1, cert, b)->Some_0;
    let r0 = r.0;
    lemma_classify(g1, cert, m);
    lemma_image_base(g1, cert, m);
    let law = rewrite_of(cert, b)->ProvedLaw_law;
    assert((g1.laws.apply)(law, g1.nodes, b) == Some(r));
    assert(cert.rewrites.contains_key(b));
    assert(law_entry_ok(p, b, g1.nodes[b], r0)) by {
        reveal(laws_right);
    }
    lemma_laws_non_leaf(g1, cert);
    assert(g1.kinds.contains_key(r0[m].op)) by {
        assert(cert.rewrites.contains_key(b));
        assert(rewrite_ok(g1, b, cert.rewrites[b]));
    }
}

/// **Who reads a part**: input `i`, member `j` of optimized-graph value `x` is a part `z` of a
/// non-leaf partition only when `x` is that partition's combine (which reads every part at its
/// step), or `x` is a part whose input `i` is chained to `z`'s base (equal part counts), and then
/// every part of `x`'s base reads, at input `i` member `j`, the matching part of `z`'s base.
pub proof fn lemma_part_reader(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    x: ValueId,
    i: int,
    j: int,
)
    requires
        rewrites_ok(g1, cert),
        laws_right(p, g1, cert),
        derive(g1, cert).nodes.contains_key(x.node),
        0 <= i < input_ids(derive(g1, cert), step_graph, x).len(),
        0 <= j < input_ids(derive(g1, cert), step_graph, x)[i].len(),
        is_nonleaf_part(g1, cert, input_ids(derive(g1, cert), step_graph, x)[i][j]),
    ensures
        ({
            let d = derive(g1, cert);
            let ids2 = input_ids(d, step_graph, x);
            let z = ids2[i][j];
            let kz = rewrite_of(cert, base_id(z.node))->Partition_parts.len();
            ||| (base_id(x.node) == base_id(z.node) && x.node.sub == 0 && z.step == x.step
                && forall|k: int|
                0 <= k < kz ==> k < ids2.len() && 0 < ids2[k].len() && #[trigger] ids2[k][0] == sib(
                    z,
                    k,
                ))
            ||| (is_nonleaf_part(g1, cert, x) && kz == rewrite_of(
                cert,
                base_id(x.node),
            )->Partition_parts.len() && forall|k: int|
                0 <= k < kz ==> {
                    &&& d.nodes.contains_key((#[trigger] sib(x, k)).node)
                    &&& i < input_ids(d, step_graph, sib(x, k)).len() && j < input_ids(
                        d,
                        step_graph,
                        sib(x, k),
                    )[i].len()
                    &&& input_ids(d, step_graph, sib(x, k))[i][j] == sib(z, k)
                })
        }),
{
    let d = derive(g1, cert);
    let ids2 = input_ids(d, step_graph, x);
    let z = ids2[i][j];
    let b = base_id(x.node);
    let nd = g1.nodes[b];
    let xn = d.nodes[x.node];
    lemma_classify(g1, cert, x.node);
    lemma_derive_fields(g1, cert);
    assert(operator_graph_nodes_ok(g1));
    if law_own(g1, cert, x.node) {
        // A law node reads its base's reference-graph inputs (sub 0) or its own law's nodes: never
        // a part.
        lemma_law_reads_no_part(p, g1, cert, step_graph, x, i, j);
        return;
    }
    assert(x.node.sub <= rewrite_sub_count(cert, b) ==> !(rewrite_of(cert, b) is ProvedLaw)) by {
        if rewrite_of(cert, b) is ProvedLaw {
            assert(cert.rewrites.contains_key(b));
            assert(rewrite_ok(g1, b, cert.rewrites[b]));
        }
    }
    assert(z.node == xn.inputs[i].source);
    if x.node.sub > rewrite_sub_count(cert, b) {
        // A slice reads its source's sub 0.
        assert(xn.inputs[i].source == b);
        assert(!is_nonleaf_part(g1, cert, z));
    } else if partition_ops_of(g1, cert, b) is Some {
        assert(cert.rewrites.contains_key(b));
        assert(rewrite_ok(g1, b, cert.rewrites[b]));
        let po = partition_ops_of(g1, cert, b)->Some_0;
        let kb = rewrite_of(cert, b)->Partition_parts.len();
        if x.node.sub == 0 {
            lemma_now_steps(step_graph, x.step);
            assert(xn.inputs[i] == Input { source: nid(b.base, (i + 1) as nat), window: now() });
            assert(z == sib(x, i));
            assert(base_id(z.node) == b);
            assert forall|k: int| 0 <= k < kb implies k < ids2.len() && 0 < ids2[k].len()
                && #[trigger] ids2[k][0] == sib(z, k) by {
                assert(xn.inputs[k] == Input {
                    source: nid(b.base, (k + 1) as nat),
                    window: now(),
                });
            }
        } else {
            lemma_part_reader_part(g1, cert, step_graph, x, i, j);
        }
    } else {
        let me = if rewrite_of(cert, b) is Replicate {
            x.node
        } else {
            b
        };
        assert(xn == rewire(cert, b, me, nd));
        lemma_rewire(cert, b, me, nd);
        lemma_read_of(cert, b, me, i as nat, nd.inputs[i].source);
        assert(!is_nonleaf_part(g1, cert, z));
    }
}

/// The values whose nodes are optimized-graph nodes form a set closed past non-padding values.
pub(crate) proof fn lemma_nodes_closed(g1: OperatorGraph, cert: RewriteCert, w2: EvaluationContext)
    requires
        rewrites_ok(g1, cert),
        operator_graph_shape_ok(derive(g1, cert)),
        w2.operator_graph == derive(g1, cert),
    ensures
        closed_past_padding(
            w2,
            ISet::new(|x: ValueId| derive(g1, cert).nodes.contains_key(x.node)),
        ),
{
    let d = derive(g1, cert);
    let t = ISet::new(|x: ValueId| d.nodes.contains_key(x.node));
    assert(operator_graph_nodes_ok(d));
    assert forall|x: ValueId, i: int, j: int|
        #![trigger t.contains(x), input_ids(w2.operator_graph, w2.step_graph, x)[i][j]]
        t.contains(x) && !is_pad(w2.operator_graph, w2.step_graph, x.step) && 0 <= i < input_ids(
            w2.operator_graph,
            w2.step_graph,
            x,
        ).len() && 0 <= j < input_ids(
            w2.operator_graph,
            w2.step_graph,
            x,
        )[i].len() implies t.contains(input_ids(w2.operator_graph, w2.step_graph, x)[i][j]) by {
        assert(input_ids(d, w2.step_graph, x)[i][j].node == d.nodes[x.node].inputs[i].source);
    }
}

/// **Sibling closure of the minimal cone**: every part in the minimal cone of an optimized-graph
/// value that is itself no part has all of its siblings there.
pub proof fn lemma_minimal_cone_has_siblings(
    p: OperatorSemantics,
    w2: EvaluationContext,
    g1: OperatorGraph,
    cert: RewriteCert,
    w: ValueId,
)
    requires
        rewrites_ok(g1, cert),
        laws_right(p, g1, cert),
        operator_graph_shape_ok(derive(g1, cert)),
        w2.operator_graph == derive(g1, cert),
        derive(g1, cert).nodes.contains_key(w.node),
        !is_nonleaf_part(g1, cert, w),
    ensures
        forall|x: ValueId| #[trigger]
            anc(w2, w).contains(x) ==> sibs_in(g1, cert, anc(w2, w), x) && derive(
                g1,
                cert,
            ).nodes.contains_key(x.node),
{
    let d = derive(g1, cert);
    let a = anc(w2, w);
    let dn = ISet::new(|x: ValueId| d.nodes.contains_key(x.node));
    lemma_nodes_closed(g1, cert, w2);
    lemma_anc(w2, w, dn);
    let t = ISet::new(
        |x: ValueId| a.contains(x) && sibs_in(g1, cert, a, x) && d.nodes.contains_key(x.node),
    );
    assert forall|x: ValueId, i: int, j: int|
        #![trigger t.contains(x), input_ids(w2.operator_graph, w2.step_graph, x)[i][j]]
        t.contains(x) && !is_pad(w2.operator_graph, w2.step_graph, x.step) && 0 <= i < input_ids(
            w2.operator_graph,
            w2.step_graph,
            x,
        ).len() && 0 <= j < input_ids(
            w2.operator_graph,
            w2.step_graph,
            x,
        )[i].len() implies t.contains(input_ids(w2.operator_graph, w2.step_graph, x)[i][j]) by {
        let z = input_ids(w2.operator_graph, w2.step_graph, x)[i][j];
        assert(a.contains(z));
        assert(dn.contains(z));
        if is_nonleaf_part(g1, cert, z) {
            lemma_part_reader(p, g1, cert, w2.step_graph, x, i, j);
            let kz = rewrite_of(cert, base_id(z.node))->Partition_parts.len();
            assert forall|k: int| 0 <= k < kz implies a.contains(#[trigger] sib(z, k)) by {
                let ids2 = input_ids(d, w2.step_graph, x);
                if base_id(x.node) == base_id(z.node) && x.node.sub == 0 && z.step == x.step {
                    assert(ids2[k][0] == sib(z, k));
                } else {
                    assert(a.contains(sib(x, k)));
                    assert(sib(x, k).step == x.step);
                    assert(input_ids(d, w2.step_graph, sib(x, k))[i][j] == sib(z, k));
                }
            }
        }
    }
    assert(t.contains(w));
    lemma_anc(w2, w, t);
}

// ---------------------------------------------------------------- The cone premise and the
// induction over it
/// The cone `a` of the induction: closed past non-padding values, named by the valuation,
/// fault-free, sibling-closed (opaque).
#[verifier::opaque]
pub open spec fn cone_ok(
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
) -> bool {
    &&& closed_past_padding(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), a)
    &&& forall|x: ValueId| #[trigger]
        a.contains(x) ==> env.contains_key(x) && !faults.contains(x) && sibs_in(g1, cert, a, x)
}

/// What the cone gives at one of its values.
pub(crate) proof fn lemma_cone_at(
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
    x: ValueId,
)
    requires
        cone_ok(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a),
        a.contains(x),
    ensures
        env.contains_key(x),
        !faults.contains(x),
        sibs_in(g1, cert, a, x),
        !is_pad(g1, step_graph, x.step) ==> forall|i: int, j: int|
            0 <= i < input_ids(derive(g1, cert), step_graph, x).len() && 0 <= j < input_ids(
                derive(g1, cert),
                step_graph,
                x,
            )[i].len() ==> a.contains(#[trigger] input_ids(derive(g1, cert), step_graph, x)[i][j]),
{
    reveal(cone_ok);
    let w2 = optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights);
    assert(w2.operator_graph == derive(g1, cert) && w2.step_graph == step_graph);
    lemma_derive_fields(g1, cert);
    assert(is_pad(w2.operator_graph, w2.step_graph, x.step) == is_pad(g1, step_graph, x.step));
    if !is_pad(g1, step_graph, x.step) {
        assert forall|i: int, j: int|
            0 <= i < input_ids(derive(g1, cert), step_graph, x).len() && 0 <= j < input_ids(
                derive(g1, cert),
                step_graph,
                x,
            )[i].len() implies a.contains(
            #[trigger] input_ids(derive(g1, cert), step_graph, x)[i][j],
        ) by {
            assert(a.contains(input_ids(w2.operator_graph, w2.step_graph, x)[i][j]));
        }
    }
}

#[verifier::spinoff_prover]
pub(crate) proof fn lemma_cone_value_has_image(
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
    ensures
        induction_conclusion(p, g1, cert, step_graph, env, big, u),
    decreases
            value_definition_rank(g1, step_graph, u.step),
            optimized_graph_rank(g1, cert, r1)(u.node),
            2nat,
{
    let d = derive(g1, cert);
    lemma_cone_at(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a, u);
    lemma_env_node(p, g1, cert, step_graph, cx, ingress, weights, faults, env, u);
    lemma_derive_fields(g1, cert);
    let ids2 = input_ids(d, step_graph, u);
    if is_pad(g1, step_graph, u.step) {
        lemma_def_step(p, g1, cert, step_graph, cx, ingress, weights, faults, env, r1, u, big);
        return;
    }
    assert forall|i: int, j: int|
        0 <= i < ids2.len() && 0 <= j < ids2[i].len() implies induction_conclusion(
        p,
        g1,
        cert,
        step_graph,
        env,
        big,
        #[trigger] ids2[i][j],
    ) by {
        lemma_input_meas(g1, cert, step_graph, r1, u, i, j);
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
            ids2[i][j],
            big,
        );
    }
    if is_nonleaf_part(g1, cert, u) {
        let b = base_id(u.node);
        let bv = base_val(u);
        let ids1 = input_ids(g1, step_graph, bv);
        let po = partition_ops_of(g1, cert, b)->Some_0;
        lemma_classify(g1, cert, u.node);
        assert(cert.rewrites.contains_key(b));
        assert(rewrite_ok(g1, b, cert.rewrites[b]));
        assert(operator_graph_wf(g1));
        assert forall|i: int, j: int|
            0 <= i < ids1.len() && 0 <= j < ids1[i].len() && sliced(po, i) && chained(
                g1,
                cert,
                po,
                g1.nodes[b].inputs[i].source,
                i,
            ) implies big.contains_key(#[trigger] ids1[i][j]) by {
            lemma_chain_shape(g1, cert, step_graph, u, i, j);
            if is_pad(g1, step_graph, ids1[i][j].step) {
                assert(induction_conclusion(p, g1, cert, step_graph, env, big, ids2[i][j]));
            } else {
                lemma_chain_producer(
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
                    u,
                    i,
                    j,
                    big,
                );
            }
        }
    } else if law_of(g1, cert, base_id(u.node)) is Some && u.node.sub == 0 {
        lemma_law_named(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a, r1, u, big);
    }
    lemma_def_step(p, g1, cert, step_graph, cx, ingress, weights, faults, env, r1, u, big);
}

/// The shape at a chained input `i`, member `j` of part `u`: the member `x2` is the producer's part
/// of `u`'s index, a part of a non-leaf partition with as many parts as `u`'s, standing for the
/// producer `y`, the reference-graph input.
pub(crate) proof fn lemma_chain_shape(
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    u: ValueId,
    i: int,
    j: int,
)
    requires
        rewrites_ok(g1, cert),
        is_nonleaf_part(g1, cert, u),
        derive(g1, cert).nodes.contains_key(u.node),
        0 <= i < input_ids(g1, step_graph, base_val(u)).len(),
        0 <= j < input_ids(g1, step_graph, base_val(u))[i].len(),
        sliced(partition_ops_of(g1, cert, base_id(u.node))->Some_0, i),
        chained(
            g1,
            cert,
            partition_ops_of(g1, cert, base_id(u.node))->Some_0,
            g1.nodes[base_id(u.node)].inputs[i].source,
            i,
        ),
    ensures
        ({
            let y = input_ids(g1, step_graph, base_val(u))[i][j];
            let ids2 = input_ids(derive(g1, cert), step_graph, u);
            &&& i < ids2.len() && j < ids2[i].len()
            &&& is_nonleaf_part(g1, cert, ids2[i][j])
            &&& base_val(ids2[i][j]) == y
            &&& ids2[i][j].step == y.step
            &&& y.node.sub == 0 && g1.nodes.contains_key(y.node)
            &&& partition_ops_of(g1, cert, y.node) is Some && !is_leaf(g1, g1.nodes[y.node].op)
            &&& y.node == g1.nodes[base_id(u.node)].inputs[i].source
            &&& forall|k: int|
                0 <= k < rewrite_of(cert, y.node)->Partition_parts.len() ==> base_val(
                    #[trigger] sib(ids2[i][j], k),
                ) == y && is_nonleaf_part(g1, cert, sib(ids2[i][j], k)) && sib(
                    ids2[i][j],
                    k,
                ).node.sub - 1 == k
        }),
{
    let d = derive(g1, cert);
    let b = base_id(u.node);
    let bv = base_val(u);
    let nd = g1.nodes[b];
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let k0 = (u.node.sub - 1) as nat;
    let s0 = nd.inputs[i].source;
    let ids1 = input_ids(g1, step_graph, bv);
    let ids2 = input_ids(d, step_graph, u);
    let y = ids1[i][j];
    lemma_classify(g1, cert, u.node);
    lemma_derive_fields(g1, cert);
    assert(operator_graph_nodes_ok(g1));
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
    assert(d.nodes[u.node] == part_node(g1, cert, b, po, k0));
    assert(d.nodes[u.node].inputs[i] == part_input(g1, cert, b, po, k0, i));
    let x2 = ids2[i][j];
    assert(x2 == ValueId { step: y.step, node: nid(s0.base, k0 + 1) });
    assert(g1.nodes.contains_key(s0) && s0.sub == 0);
    let ps = partition_ops_of(g1, cert, s0)->Some_0;
    let rs = rewrite_of(cert, s0);
    assert(cert.rewrites.contains_key(s0));
    assert(rewrite_ok(g1, s0, cert.rewrites[s0]));
    assert(po.in_axes[i] is Some <==> po.in_slices[i] is Some);
    assert(slice_ops_listed(g1, po.in_slices[i], rewrite_of(cert, b)->Partition_parts.len()));
    assert(slice_ops_listed(g1, ps.out_slices, rs->Partition_parts.len()));
    assert(y.node == s0);
}

/// The facts `lemma_chain_producer` needs at its chained member: the optimized-graph member `x2` is
/// a part of producer `y` in the cone, and all of `y`'s parts are its siblings.
pub(crate) proof fn lemma_producer_setup(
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
    i: int,
    j: int,
)
    requires
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        ranked_by(g1, r1),
        cone_ok(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a),
        a.contains(u),
        is_nonleaf_part(g1, cert, u),
        derive(g1, cert).nodes.contains_key(u.node),
        0 <= i < input_ids(g1, step_graph, base_val(u)).len(),
        0 <= j < input_ids(g1, step_graph, base_val(u))[i].len(),
        sliced(partition_ops_of(g1, cert, base_id(u.node))->Some_0, i),
        chained(
            g1,
            cert,
            partition_ops_of(g1, cert, base_id(u.node))->Some_0,
            g1.nodes[base_id(u.node)].inputs[i].source,
            i,
        ),
        !is_pad(g1, step_graph, u.step),
    ensures
        ({
            let y = input_ids(g1, step_graph, base_val(u))[i][j];
            let x2 = input_ids(derive(g1, cert), step_graph, u)[i][j];
            &&& a.contains(x2) && env.contains_key(x2)
            &&& is_nonleaf_part(g1, cert, x2) && base_val(x2) == y
            &&& y.node.sub == 0 && g1.nodes.contains_key(y.node)
            &&& partition_ops_of(g1, cert, y.node) is Some && !is_leaf(g1, g1.nodes[y.node].op)
            &&& forall|k: int|
                0 <= k < rewrite_of(cert, y.node)->Partition_parts.len() ==> base_val(
                    #[trigger] sib(x2, k),
                ) == y && is_nonleaf_part(g1, cert, sib(x2, k)) && sib(x2, k).node.sub - 1 == k
        }),
{
    let x2 = input_ids(derive(g1, cert), step_graph, u)[i][j];
    lemma_chain_shape(g1, cert, step_graph, u, i, j);
    lemma_cone_at(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a, u);
    assert(a.contains(x2));
    lemma_cone_at(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a, x2);
}

/// At a part `u` reading producer `y` chained at input `i`, member `j`: every part of `y` at that
/// step is in the cone (sibling closure), each is defined over `y`'s inputs (the induction, at a
/// lower measure), so `big` names `y`.
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_chain_producer(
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
    i: int,
    j: int,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        ranked_by(g1, r1),
        cone_ok(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a),
        a.contains(u),
        is_nonleaf_part(g1, cert, u),
        derive(g1, cert).nodes.contains_key(u.node),
        0 <= i < input_ids(g1, step_graph, base_val(u)).len(),
        0 <= j < input_ids(g1, step_graph, base_val(u))[i].len(),
        sliced(partition_ops_of(g1, cert, base_id(u.node))->Some_0, i),
        chained(
            g1,
            cert,
            partition_ops_of(g1, cert, base_id(u.node))->Some_0,
            g1.nodes[base_id(u.node)].inputs[i].source,
            i,
        ),
        !is_pad(g1, step_graph, input_ids(g1, step_graph, base_val(u))[i][j].step),
        !is_pad(g1, step_graph, u.step),
    ensures
        big.contains_key(input_ids(g1, step_graph, base_val(u))[i][j]),
    decreases
            value_definition_rank(g1, step_graph, u.step),
            optimized_graph_rank(g1, cert, r1)(u.node),
            1nat,
{
    let y = input_ids(g1, step_graph, base_val(u))[i][j];
    let x2 = input_ids(derive(g1, cert), step_graph, u)[i][j];
    lemma_producer_setup(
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
        u,
        i,
        j,
    );
    lemma_producer_parts(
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
        u,
        i,
        j,
        x2,
        y,
        big,
    );
    lemma_producer_extend(p, g1, cert, step_graph, cx, ingress, weights, faults, env, x2, y, big);
}

/// Every part `k` of chained producer `y` (whose part `x2` is in the cone, read by part `u`): the
/// induction at it.
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_producer_parts(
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
    i: int,
    j: int,
    x2: ValueId,
    y: ValueId,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        ranked_by(g1, r1),
        cone_ok(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a),
        a.contains(x2),
        is_nonleaf_part(g1, cert, u),
        is_nonleaf_part(g1, cert, x2),
        base_val(x2) == y,
        !is_pad(g1, step_graph, y.step),
        g1.nodes.contains_key(base_id(u.node)),
        0 <= i < input_ids(g1, step_graph, base_val(u)).len(),
        0 <= j < input_ids(g1, step_graph, base_val(u))[i].len(),
        y == input_ids(g1, step_graph, base_val(u))[i][j],
        forall|k: int|
            0 <= k < rewrite_of(cert, y.node)->Partition_parts.len() ==> base_val(
                #[trigger] sib(x2, k),
            ) == y && is_nonleaf_part(g1, cert, sib(x2, k)) && sib(x2, k).node.sub - 1 == k,
    ensures
        forall|k: int|
            0 <= k < rewrite_of(cert, y.node)->Partition_parts.len() ==> slices_defined(
                p,
                partition_ops_of(g1, cert, y.node)->Some_0,
                reference_inputs(g1, step_graph, big, y),
                k,
            ) && (#[trigger] (p.exact)(
                partition_ops_of(g1, cert, y.node)->Some_0.parts[k],
                part_inputs(
                    p,
                    partition_ops_of(g1, cert, y.node)->Some_0,
                    reference_inputs(g1, step_graph, big, y),
                    k,
                ),
            )) is Some && reference_inputs_named(g1, step_graph, big, y),
    decreases
            value_definition_rank(g1, step_graph, u.step),
            optimized_graph_rank(g1, cert, r1)(u.node),
            0nat,
{
    let ps = partition_ops_of(g1, cert, y.node)->Some_0;
    let cs = reference_inputs(g1, step_graph, big, y);
    lemma_cone_at(p, g1, cert, step_graph, cx, ingress, weights, faults, env, a, x2);
    assert forall|k: int|
        0 <= k < rewrite_of(cert, y.node)->Partition_parts.len() implies slices_defined(
        p,
        ps,
        cs,
        k,
    ) && (#[trigger] (p.exact)(ps.parts[k], part_inputs(p, ps, cs, k))) is Some
        && reference_inputs_named(g1, step_graph, big, y) by {
        let sk = sib(x2, k);
        assert(a.contains(sk));
        lemma_image_meas(g1, cert, step_graph, r1, u, (i, j), sk);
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
            sk,
            big,
        );
    }
}

/// A producer `y` of a chained input, every part of which is defined over `y`'s inputs (which `big`
/// names): its exact value is defined (`parts_defined`), so `big` names it. `x2` is one of its
/// parts in the cone.
pub(crate) proof fn lemma_producer_extend(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    faults: ISet<ValueId>,
    env: Env,
    x2: ValueId,
    y: ValueId,
    big: Env,
)
    requires
        is_big(p, g1, step_graph, ingress, weights, big),
        induction_premises(p, g1, cert, step_graph, cx, ingress, weights, faults, env),
        env.contains_key(x2),
        base_val(x2) == y,
        !is_pad(g1, step_graph, y.step),
        y.node.sub == 0,
        g1.nodes.contains_key(y.node),
        partition_ops_of(g1, cert, y.node) is Some,
        !is_leaf(g1, g1.nodes[y.node].op),
        forall|k: int|
            0 <= k < rewrite_of(cert, y.node)->Partition_parts.len() ==> slices_defined(
                p,
                partition_ops_of(g1, cert, y.node)->Some_0,
                reference_inputs(g1, step_graph, big, y),
                k,
            ) && (#[trigger] (p.exact)(
                partition_ops_of(g1, cert, y.node)->Some_0.parts[k],
                part_inputs(
                    p,
                    partition_ops_of(g1, cert, y.node)->Some_0,
                    reference_inputs(g1, step_graph, big, y),
                    k,
                ),
            )) is Some && reference_inputs_named(g1, step_graph, big, y),
    ensures
        big.contains_key(y),
{
    let s0 = y.node;
    let ps = partition_ops_of(g1, cert, s0)->Some_0;
    let rs = rewrite_of(cert, s0);
    let cs = reference_inputs(g1, step_graph, big, y);
    assert(cert.rewrites.contains_key(s0));
    assert(rewrite_ok(g1, s0, cert.rewrites[s0]));
    assert(rs->Partition_parts.len() >= 1);
    assert(ps.parts.len() == rs->Partition_parts.len());
    assert(reference_inputs_named(g1, step_graph, big, y)) by {
        assert((p.exact)(ps.parts[0], part_inputs(p, ps, cs, 0)) is Some);
    }
    assert((g1.laws.partition)(
        g1.nodes[s0].op,
        rs->Partition_axis,
        rs->Partition_extent,
        rs->Partition_parts,
    ) == Some(ps));
    assert(parts_defined(p, g1.nodes[s0].op, ps, g1.nodes[s0].inputs.len())) by {
        reveal(partitions_right);
    }
    reveal(parts_defined);
    assert((p.exact)(g1.nodes[s0].op, cs) is Some);
    lemma_env_inst(p, g1, cert, step_graph, cx, ingress, weights, faults, env, x2);
    lemma_extend_op(p, g1, step_graph, ingress, weights, y, big);
}

} // verus!
