//! The optimized graph keeps the graph shape (`operator_graph_shape_ok`) for every certificate
//! whose rewrites pass their data checks (`lemma_derive_dag_shape`), laws included: a law's node
//! map passes `law_shape_ok` and has subs up to the number that its rewrite says (both in
//! `laws_wf`). So the plan verifier's `operator_graph_shape_ok(derive(g1, cert))` follows from
//! `rewrites_ok`.
//!
//! The one fact that the parts of the proof share (`lemma_node_inputs`): every input of an
//! optimized-graph node is either inside its base at the current step, from a node of lower local
//! rank (the rewrite's own nodes by sub, then the node itself, then slices), or the image of one of
//! the base's reference-graph inputs, with that input's window. The optimized-graph rank is the
//! base's start plus the local rank, and a base starts past the last rank of every base it can read
//! inside its own group of steps, however many nodes a rewrite adds; a stage keeps every same-step
//! source because the reference graph's stages do.
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::expand_lemmas::lemmas::*;
use crate::optimization::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// An optimized-graph node's rank inside its base, one rule for every rewrite: the rewrite's own
/// nodes (copies, parts, a law's added nodes) by sub, then the node itself, then its slices.
pub open spec fn local_rank(cert: RewriteCert, m: GraphNodeId) -> nat {
    let own = rewrite_sub_count(cert, base_id(m));
    if m.sub == 0 {
        own + 1
    } else if m.sub <= own {
        m.sub
    } else {
        own + 2
    }
}

/// The first rank of base `b`: past every rank of the bases of lower reference-graph rank that `b`
/// reads, among its first `k` inputs. Outside this file it is known by `lemma_image_below` and
/// `lemma_optimized_graph_ranked` alone.
pub closed spec fn base_start(
    g1: OperatorGraph,
    cert: RewriteCert,
    r1: spec_fn(GraphNodeId) -> nat,
    b: GraphNodeId,
    k: nat,
) -> nat
    decreases r1(b), k,
{
    if k == 0 || k > g1.nodes[b].inputs.len() {
        0
    } else {
        let before = base_start(g1, cert, r1, b, (k - 1) as nat);
        let inp = g1.nodes[b].inputs[k - 1];
        let s = inp.source;
        if r1(s) < r1(b) {
            let past = base_start(g1, cert, r1, s, g1.nodes[s].inputs.len()) + rewrite_sub_count(
                cert,
                s,
            ) + 3;
            if before >= past {
                before
            } else {
                past
            }
        } else {
            before
        }
    }
}

/// The optimized-graph rank from a reference-graph rank `r1`: where the base starts, then the rank
/// inside it.
pub open spec fn optimized_graph_rank(
    g1: OperatorGraph,
    cert: RewriteCert,
    r1: spec_fn(GraphNodeId) -> nat,
) -> spec_fn(GraphNodeId) -> nat {
    |m: GraphNodeId|
        base_start(g1, cert, r1, base_id(m), g1.nodes[base_id(m)].inputs.len()) + local_rank(
            cert,
            m,
        )
}

/// Base `b` starts past the last rank of the base of each input of lower reference-graph rank among
/// its first `k`.
proof fn lemma_base_start(
    g1: OperatorGraph,
    cert: RewriteCert,
    r1: spec_fn(GraphNodeId) -> nat,
    b: GraphNodeId,
    k: nat,
    pos: int,
)
    requires
        0 <= pos < k <= g1.nodes[b].inputs.len(),
        r1(g1.nodes[b].inputs[pos].source) < r1(b),
    ensures
        ({
            let s = g1.nodes[b].inputs[pos].source;
            base_start(g1, cert, r1, s, g1.nodes[s].inputs.len()) + rewrite_sub_count(cert, s) + 3
                <= base_start(g1, cert, r1, b, k)
        }),
    decreases k,
{
    if pos < k - 1 {
        lemma_base_start(g1, cert, r1, b, (k - 1) as nat, pos);
    }
}

/// **Any node of a base that `b` reads by a window that can land in its own group, a slice too,
/// ranks below every node of `b`'s base.**
pub proof fn lemma_image_below(
    g1: OperatorGraph,
    cert: RewriteCert,
    r1: spec_fn(GraphNodeId) -> nat,
    pos: int,
    x: GraphNodeId,
    m: GraphNodeId,
)
    requires
        ranked_by(g1, r1),
        g1.nodes.contains_key(base_id(m)),
        0 <= pos < g1.nodes[base_id(m)].inputs.len(),
        in_group(g1, g1.nodes[base_id(m)].inputs[pos].window),
        base_id(x) == g1.nodes[base_id(m)].inputs[pos].source,
    ensures
        optimized_graph_rank(g1, cert, r1)(x) < optimized_graph_rank(g1, cert, r1)(m),
{
    let b = base_id(m);
    assert(r1(g1.nodes[b].inputs[pos].source) < r1(b));
    lemma_base_start(g1, cert, r1, b, g1.nodes[b].inputs.len(), pos);
}

/// Input `inp` is the image of input `pos` of reference-graph node `b`: same source base and same
/// window.
pub open spec fn image_input(g1: OperatorGraph, b: GraphNodeId, inp: Input, pos: int) -> bool {
    0 <= pos < g1.nodes[b].inputs.len() && base_id(inp.source) == g1.nodes[b].inputs[pos].source
        && inp.window == g1.nodes[b].inputs[pos].window
}

/// Input `j` of optimized-graph node `m` (value `x`) reads an optimized-graph node: inside `m`'s
/// base at the current step from a node of lower local rank, or the image of one of the base's
/// reference-graph inputs with its window.
pub open spec fn input_ok(
    g1: OperatorGraph,
    cert: RewriteCert,
    m: GraphNodeId,
    x: GraphNode,
    j: int,
) -> bool {
    let b = base_id(m);
    let src = x.inputs[j].source;
    &&& derive(g1, cert).nodes.contains_key(src)
    &&& {
        ||| (base_id(src) == b && is_cur(x.inputs[j].window) && local_rank(cert, src) < local_rank(
            cert,
            m,
        ))
        ||| exists|pos: int| #[trigger] image_input(g1, b, x.inputs[j], pos)
    }
}

/// Optimized-graph node `m`: its op is listed, a leaf op has no inputs, and every input is
/// `input_ok`.
pub open spec fn node_inputs_ok(g1: OperatorGraph, cert: RewriteCert, m: GraphNodeId) -> bool {
    let x = derive(g1, cert).nodes[m];
    &&& g1.kinds.contains_key(x.op)
    &&& (g1.kinds[x.op] is ClientInput || g1.kinds[x.op] is Weight) ==> x.inputs.len() == 0
    &&& forall|j: int| 0 <= j < x.inputs.len() ==> #[trigger] input_ok(g1, cert, m, x, j)
}

// ---------------------------------------------------------------- Existence of the nodes inputs
// name
/// Every reference-graph node keeps itself: a law's node map holds the node it replaces
/// (`laws_wf`).
proof fn lemma_keeps(g1: OperatorGraph, cert: RewriteCert, s: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
    ensures
        law_keeps_self(g1, cert, s),
{
    if cert.rewrites.contains_key(s) {
        assert(rewrite_ok(g1, s, cert.rewrites[s]));
    }
}

/// A reference-graph node is an optimized-graph node, its local rank past its rewrite's own nodes.
proof fn lemma_reference_node_in(g1: OperatorGraph, cert: RewriteCert, s: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        g1.nodes.contains_key(s),
    ensures
        derive(g1, cert).nodes.contains_key(s),
        base_id(s) == s,
        local_rank(cert, s) == rewrite_sub_count(cert, s) + 1,
{
    assert(s.sub == 0);
    lemma_keeps(g1, cert, s);
    lemma_reference_node_kept(g1, cert, s);
}

/// Part `k` of a partitioned reference-graph node `s` is an optimized-graph node of local rank
/// `k + 1`.
proof fn lemma_part_in(g1: OperatorGraph, cert: RewriteCert, s: GraphNodeId, k: nat)
    requires
        rewrites_ok(g1, cert),
        partition_ops_of(g1, cert, s) is Some,
        k < rewrite_of(cert, s)->Partition_parts.len(),
    ensures
        derive(g1, cert).nodes.contains_key(nid(s.base, k + 1)),
        base_id(nid(s.base, k + 1)) == s,
        local_rank(cert, nid(s.base, k + 1)) == k + 1,
{
    assert(cert.rewrites.contains_key(s));
    assert(s.sub == 0);
    let m = nid(s.base, k + 1);
    assert(base_id(m) == s);
    lemma_expand_cases(g1, cert, s, m);
    lemma_expand(g1, cert, s, m);
    lemma_derive_node(g1, cert, m);
}

/// A slice a consumer reads is an optimized-graph node at its source's base, with the slice node's
/// value.
proof fn lemma_slice_in(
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
        derive(g1, cert).nodes.contains_key(slice_id(cert, s, o)),
        base_id(slice_id(cert, s, o)) == s,
        derive(g1, cert).nodes[slice_id(cert, s, o)] == slice_node(s, o),
{
    let po = partition_ops_of(g1, cert, c)->Some_0;
    assert(cert.rewrites.contains_key(c));
    assert(operator_graph_nodes_ok(g1));
    assert(g1.nodes.contains_key(s));
    assert(s.sub == 0);
    let m = slice_id(cert, s, o);
    assert(base_id(m) == s);
    assert(slice_op_of(cert, s, m) == o);
    assert(slice_use(g1, cert, c, i, k, s, slice_op_of(cert, s, m)));
    assert(slice_wanted(g1, cert, s, slice_op_of(cert, s, m)));
    assert(is_slice_node(g1, cert, s, m));
    lemma_expand(g1, cert, s, m);
    if expand_base(g1, cert, s).contains_key(m) {
        lemma_base_subs(g1, cert, s, m);
    }
    lemma_derive_node(g1, cert, m);
}

/// A slice's op is a listed Continuous op.
proof fn lemma_slice_listed(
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

// ---------------------------------------------------------------- Per node
/// An input read by `read_of` (copies, the node itself, unsliced parts) is the image of the
/// reference-graph input.
proof fn lemma_read_ok(
    g1: OperatorGraph,
    cert: RewriteCert,
    b: GraphNodeId,
    me: GraphNodeId,
    j: int,
)
    requires
        rewrites_ok(g1, cert),
        g1.nodes.contains_key(b),
        0 <= j < g1.nodes[b].inputs.len(),
    ensures
        derive(g1, cert).nodes.contains_key(
            read_of(cert, b, me, j as nat, g1.nodes[b].inputs[j].source),
        ),
        base_id(read_of(cert, b, me, j as nat, g1.nodes[b].inputs[j].source))
            == g1.nodes[b].inputs[j].source,
{
    let s = g1.nodes[b].inputs[j].source;
    assert(operator_graph_nodes_ok(g1));
    assert(g1.nodes.contains_key(s));
    assert(s.sub == 0);
    lemma_keeps(g1, cert, s);
    lemma_read_of(cert, b, me, j as nat, s);
    lemma_read_in_derive(g1, cert, b, me, j as nat, s);
}

/// A node rewired from its reference-graph node (Identity, Replicate, or a partition for which the
/// law environment has no operators) has a listed op and image inputs.
proof fn lemma_node_rewired(g1: OperatorGraph, cert: RewriteCert, m: GraphNodeId, me: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        derive(g1, cert).nodes.contains_key(m),
        derive(g1, cert).nodes[m] == rewire(cert, base_id(m), me, g1.nodes[base_id(m)]),
        g1.nodes.contains_key(base_id(m)),
    ensures
        node_inputs_ok(g1, cert, m),
{
    let b = base_id(m);
    let nd = g1.nodes[b];
    let x = derive(g1, cert).nodes[m];
    assert(operator_graph_nodes_ok(g1));
    lemma_rewire(cert, b, me, nd);
    assert forall|j: int| 0 <= j < x.inputs.len() implies #[trigger] input_ok(
        g1,
        cert,
        m,
        x,
        j,
    ) by {
        lemma_read_ok(g1, cert, b, me, j);
        assert(image_input(g1, b, x.inputs[j], j));
    }
}

/// The combine of a non-leaf partition reads its parts at the current step.
proof fn lemma_node_combine(g1: OperatorGraph, cert: RewriteCert, m: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        derive(g1, cert).nodes.contains_key(m),
        m.sub == 0,
        partition_ops_of(g1, cert, base_id(m)) is Some,
        derive(g1, cert).nodes[m] == combine_node(
            m.base,
            partition_ops_of(g1, cert, base_id(m))->Some_0.combine,
            rewrite_of(cert, base_id(m))->Partition_parts.len(),
        ),
    ensures
        node_inputs_ok(g1, cert, m),
{
    let b = base_id(m);
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let x = derive(g1, cert).nodes[m];
    assert(b == m);
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
    assert(computed_kind(g1, po.combine));
    assert forall|j: int| 0 <= j < x.inputs.len() implies #[trigger] input_ok(
        g1,
        cert,
        m,
        x,
        j,
    ) by {
        lemma_part_in(g1, cert, b, j as nat);
    }
}

/// Input `j` of part `k` of a non-leaf partitioned node: the image of reference-graph input `j`
/// (read, chained, or a slice).
proof fn lemma_part_input(g1: OperatorGraph, cert: RewriteCert, b: GraphNodeId, k: nat, j: int)
    requires
        rewrites_ok(g1, cert),
        g1.nodes.contains_key(b),
        !is_leaf(g1, g1.nodes[b].op),
        partition_ops_of(g1, cert, b) is Some,
        k < rewrite_of(cert, b)->Partition_parts.len(),
        0 <= j < g1.nodes[b].inputs.len(),
    ensures
        ({
            let inp = part_input(g1, cert, b, partition_ops_of(g1, cert, b)->Some_0, k, j);
            &&& derive(g1, cert).nodes.contains_key(inp.source)
            &&& base_id(inp.source) == g1.nodes[b].inputs[j].source
            &&& inp.window == g1.nodes[b].inputs[j].window
        }),
{
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let nd = g1.nodes[b];
    let s = nd.inputs[j].source;
    assert(operator_graph_nodes_ok(g1));
    assert(g1.nodes.contains_key(s));
    assert(s.sub == 0);
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
    if sliced(po, j) {
        let ops = po.in_slices[j]->Some_0;
        assert(po.in_axes[j] is Some <==> po.in_slices[j] is Some);
        assert(slice_ops_listed(g1, po.in_slices[j], rewrite_of(cert, b)->Partition_parts.len()));
        assert(ops.len() == rewrite_of(cert, b)->Partition_parts.len());
        if chained(g1, cert, po, s, j) {
            let ps = partition_ops_of(g1, cert, s)->Some_0;
            assert(cert.rewrites.contains_key(s));
            assert(rewrite_ok(g1, s, cert.rewrites[s]));
            assert(slice_ops_listed(g1, ps.out_slices, rewrite_of(cert, s)->Partition_parts.len()));
            lemma_part_in(g1, cert, s, k);
        } else {
            assert(base_id(s) == s);
            assert(slice_use(g1, cert, b, j, k as int, s, ops[k as int]));
            lemma_slice_in(g1, cert, b, j, k as int, s, ops[k as int]);
        }
    } else {
        lemma_read_ok(g1, cert, b, nid(b.base, k + 1), j);
    }
}

/// A part of a non-leaf partitioned node reads the images of its reference-graph inputs.
proof fn lemma_node_part(g1: OperatorGraph, cert: RewriteCert, m: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        derive(g1, cert).nodes.contains_key(m),
        g1.nodes.contains_key(base_id(m)),
        1 <= m.sub <= rewrite_of(cert, base_id(m))->Partition_parts.len(),
        partition_ops_of(g1, cert, base_id(m)) is Some,
        !is_leaf(g1, g1.nodes[base_id(m)].op),
        derive(g1, cert).nodes[m] == part_node(
            g1,
            cert,
            base_id(m),
            partition_ops_of(g1, cert, base_id(m))->Some_0,
            (m.sub - 1) as nat,
        ),
    ensures
        node_inputs_ok(g1, cert, m),
{
    let b = base_id(m);
    let po = partition_ops_of(g1, cert, b)->Some_0;
    let k = (m.sub - 1) as nat;
    let x = derive(g1, cert).nodes[m];
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
    assert(computed_kind(g1, po.parts[k as int]));
    assert forall|j: int| 0 <= j < x.inputs.len() implies #[trigger] input_ok(
        g1,
        cert,
        m,
        x,
        j,
    ) by {
        lemma_part_input(g1, cert, b, k, j);
        assert(image_input(g1, b, x.inputs[j], j));
    }
}

/// A slice node reads its base's full value at the current step.
proof fn lemma_node_slice(g1: OperatorGraph, cert: RewriteCert, m: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        derive(g1, cert).nodes.contains_key(m),
        g1.nodes.contains_key(base_id(m)),
        is_slice_node(g1, cert, base_id(m), m),
        derive(g1, cert).nodes[m] == slice_node(base_id(m), slice_op_of(cert, base_id(m), m)),
    ensures
        node_inputs_ok(g1, cert, m),
{
    let b = base_id(m);
    let o = slice_op_of(cert, b, m);
    let x = derive(g1, cert).nodes[m];
    let (c, i, k) = choose|c: GraphNodeId, i: int, k: int| slice_use(g1, cert, c, i, k, b, o);
    lemma_slice_listed(g1, cert, c, i, k, b, o);
    lemma_reference_node_in(g1, cert, b);
    assert forall|j: int| 0 <= j < x.inputs.len() implies #[trigger] input_ok(
        g1,
        cert,
        m,
        x,
        j,
    ) by {
        assert(j == 0);
    }
}

/// A law's own optimized-graph node (`laws_wf` passed): a listed non-leaf op; an external input is
/// one of the replaced node's inputs (its image), an internal one a lower internal node of the same
/// base at the current step.
proof fn lemma_node_law(g1: OperatorGraph, cert: RewriteCert, m: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        derive(g1, cert).nodes.contains_key(m),
        rewrite_of(cert, base_id(m)) is ProvedLaw,
        m.sub <= rewrite_sub_count(cert, base_id(m)),
    ensures
        node_inputs_ok(g1, cert, m),
        computed_kind(g1, derive(g1, cert).nodes[m].op),
{
    let b = base_id(m);
    let nd = g1.nodes[b];
    let x = derive(g1, cert).nodes[m];
    let law = rewrite_of(cert, b)->ProvedLaw_law;
    lemma_classify(g1, cert, m);
    assert(operator_graph_nodes_ok(g1));
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
    let r = (g1.laws.apply)(law, g1.nodes, b);
    assert(laws_wf(g1, b, rewrite_sub_count(cert, b), r));
    let mm = r->Some_0.0;
    assert(mm.contains_key(m) && x == mm[m]);
    assert(law_shape_ok(b, nd, mm));
    assert(m.base == b.base && computed_kind(g1, x.op));
    assert forall|j: int| 0 <= j < x.inputs.len() implies #[trigger] input_ok(
        g1,
        cert,
        m,
        x,
        j,
    ) by {
        let inp = mm[m].inputs[j];
        assert(inp == x.inputs[j]);
        lemma_ext_pos(nd, inp);
        if ext_pos(nd, inp) is Some {
            let pos = ext_pos(nd, inp)->Some_0;
            assert(nd.inputs[pos] == inp);
            let s = inp.source;
            assert(g1.nodes.contains_key(s));
            lemma_reference_node_in(g1, cert, s);
            assert(image_input(g1, b, x.inputs[j], pos));
        } else {
            let src = inp.source;
            assert(law_internal_ok(m, src) && mm.contains_key(src) && is_cur(inp.window));
            assert(src.base == b.base && src.sub <= rewrite_sub_count(cert, b));
            assert(base_id(src) == b);
            lemma_expand_cases(g1, cert, b, src);
            lemma_expand(g1, cert, b, src);
            lemma_derive_node(g1, cert, src);
        }
    }
}

/// Every optimized-graph node of a certificate passing its data checks has a listed op, no inputs
/// when a leaf, and inputs that are `input_ok`.
pub proof fn lemma_node_inputs(g1: OperatorGraph, cert: RewriteCert, m: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        derive(g1, cert).nodes.contains_key(m),
    ensures
        node_inputs_ok(g1, cert, m),
{
    let b = base_id(m);
    let nd = g1.nodes[b];
    let x = derive(g1, cert).nodes[m];
    lemma_classify(g1, cert, m);
    assert(operator_graph_nodes_ok(g1));
    if m.sub > rewrite_sub_count(cert, b) {
        lemma_node_slice(g1, cert, m);
    } else if rewrite_of(cert, b) is ProvedLaw {
        lemma_node_law(g1, cert, m);
    } else {
        match rewrite_of(cert, b) {
            Rewrite::Identity => {
                lemma_node_rewired(g1, cert, m, b);
            },
            Rewrite::Replicate { .. } => {
                lemma_node_rewired(g1, cert, m, m);
            },
            Rewrite::Partition { axis, extent, parts } => {
                if partition_ops_of(g1, cert, b) is Some {
                    assert(cert.rewrites.contains_key(b));
                    assert(!is_leaf(g1, nd.op));
                    if m.sub == 0 {
                        lemma_node_combine(g1, cert, m);
                    } else {
                        lemma_node_part(g1, cert, m);
                    }
                } else {
                    lemma_node_rewired(g1, cert, m, b);
                }
            },
            Rewrite::ProvedLaw { .. } => {},
        }
    }
}

/// Output `i` of stage `s` in the optimized graph is an optimized-graph node instantiated by `s`
/// (the reference graph's outputs are reference-graph nodes, kept in the optimized graph and in
/// their stages).
proof fn lemma_output_staged(g1: OperatorGraph, cert: RewriteCert, s: StageId, i: int)
    requires
        rewrites_ok(g1, cert),
        derive(g1, cert).outputs.contains_key(s),
        0 <= i,
        i < derive(g1, cert).outputs[s].len(),
    ensures
        derive(g1, cert).stages.contains_key(s),
        derive(g1, cert).stages[s].contains(derive(g1, cert).outputs[s][i]),
{
    lemma_derive_fields(g1, cert);
    assert(operator_graph_nodes_ok(g1));
    let n = g1.outputs[s][i];
    assert(g1.stages.contains_key(s) && g1.stages[s].contains(n));
    lemma_reference_node_in(g1, cert, n);
}

/// Every output of the optimized graph is instantiated by its stage, as two facts so each has a
/// trigger in the goal's relevant part: (a) a stage with outputs is an optimized-graph stage
/// (triggered by `outputs.contains_key(s)`, from the antecedent); (b) each output is in its stage
/// (triggered by the output term). One quantifier for both would carry the trigger only in (b)'s
/// conjunct, which Z3 ignores in the branch where (a) fails.
proof fn lemma_outputs_staged(g1: OperatorGraph, cert: RewriteCert)
    requires
        rewrites_ok(g1, cert),
    ensures
        forall|s: StageId| #[trigger]
            derive(g1, cert).outputs.contains_key(s) && derive(g1, cert).outputs[s].len() > 0
                ==> derive(g1, cert).stages.contains_key(s),
        forall|s: StageId, i: int|
            derive(g1, cert).outputs.contains_key(s) && 0 <= i < derive(g1, cert).outputs[s].len()
                ==> derive(g1, cert).stages[s].contains(#[trigger] derive(g1, cert).outputs[s][i]),
{
    assert forall|s: StageId| #[trigger]
        derive(g1, cert).outputs.contains_key(s) && derive(g1, cert).outputs[s].len()
            > 0 implies derive(g1, cert).stages.contains_key(s) by {
        lemma_output_staged(g1, cert, s, 0);
    }
    assert forall|s: StageId, i: int|
        derive(g1, cert).outputs.contains_key(s) && 0 <= i < derive(
            g1,
            cert,
        ).outputs[s].len() implies derive(g1, cert).stages[s].contains(
        #[trigger] derive(g1, cert).outputs[s][i],
    ) by {
        lemma_output_staged(g1, cert, s, i);
    }
}

/// Input `i` of optimized-graph node `n`: it reads whole groups only where the reference graph
/// does, and along each input that can land in the reader's group in the reference graph
/// `optimized_graph_rank` falls.
pub proof fn lemma_optimized_graph_falls(
    g1: OperatorGraph,
    cert: RewriteCert,
    r1: spec_fn(GraphNodeId) -> nat,
    n: GraphNodeId,
    i: int,
)
    requires
        rewrites_ok(g1, cert),
        ranked_by(g1, r1),
        derive(g1, cert).nodes.contains_key(n),
        0 <= i < derive(g1, cert).nodes[n].inputs.len(),
    ensures
        ({
            let inp = derive(g1, cert).nodes[n].inputs[i];
            &&& inp.window.pick is Group ==> reads_group(g1, inp.window.edge)
            &&& in_group(g1, inp.window) ==> optimized_graph_rank(g1, cert, r1)(inp.source)
                < optimized_graph_rank(g1, cert, r1)(n)
        }),
{
    let d = derive(g1, cert);
    let b = base_id(n);
    let inp = d.nodes[n].inputs[i];
    lemma_node_inputs(g1, cert, n);
    assert(input_ok(g1, cert, n, d.nodes[n], i));
    lemma_image_base(g1, cert, n);
    if !(base_id(inp.source) == b && is_cur(inp.window) && local_rank(cert, inp.source)
        < local_rank(cert, n)) {
        let pos = choose|pos: int| #[trigger] image_input(g1, b, inp, pos);
        assert(inp.window == g1.nodes[b].inputs[pos].window);
        if inp.window.pick is Group {
            reveal(reads_group);
        }
        if in_group(g1, inp.window) {
            lemma_image_below(g1, cert, r1, pos, inp.source, n);
        }
    }
}

/// `optimized_graph_rank` strictly increases along every input of the optimized graph that can land
/// inside the reader's own group.
pub proof fn lemma_optimized_graph_ranked(
    g1: OperatorGraph,
    cert: RewriteCert,
    r1: spec_fn(GraphNodeId) -> nat,
)
    requires
        rewrites_ok(g1, cert),
        ranked_by(g1, r1),
    ensures
        ranked_by(derive(g1, cert), optimized_graph_rank(g1, cert, r1)),
{
    let d = derive(g1, cert);
    let r2 = optimized_graph_rank(g1, cert, r1);
    assert forall|e: EdgeId| #[trigger] reads_group(d, e) implies reads_group(g1, e) by {
        let (n, i) = {
            reveal(reads_group);
            choose|n: GraphNodeId, i: int|
                #![trigger d.nodes[n].inputs[i]]
                d.nodes.contains_key(n) && 0 <= i < d.nodes[n].inputs.len()
                    && d.nodes[n].inputs[i].window.pick is Group && d.nodes[n].inputs[i].window.edge
                    == e
        };
        lemma_optimized_graph_falls(g1, cert, r1, n, i);
    }
    assert forall|n: GraphNodeId, i: int|
        #![trigger d.nodes[n].inputs[i]]
        d.nodes.contains_key(n) && 0 <= i < d.nodes[n].inputs.len() && in_group(
            d,
            d.nodes[n].inputs[i].window,
        ) implies r2(d.nodes[n].inputs[i].source) < r2(n) by {
        lemma_optimized_graph_falls(g1, cert, r1, n, i);
    }
}

// ---------------------------------------------------------------- The shape
/// A padded node's optimized-graph nodes compute (none is a leaf).
proof fn lemma_pad_node(g1: OperatorGraph, cert: RewriteCert, m: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        derive(g1, cert).nodes.contains_key(m),
        !is_leaf(g1, g1.nodes[base_id(m)].op),
    ensures
        !is_leaf(g1, derive(g1, cert).nodes[m].op),
{
    let b = base_id(m);
    lemma_classify(g1, cert, m);
    if m.sub <= rewrite_sub_count(cert, b) && rewrite_of(cert, b) is ProvedLaw {
        lemma_node_law(g1, cert, m);
    } else if m.sub > rewrite_sub_count(cert, b) {
        let o = slice_op_of(cert, b, m);
        let (c, i, k) = choose|c: GraphNodeId, i: int, k: int| slice_use(g1, cert, c, i, k, b, o);
        lemma_slice_listed(g1, cert, c, i, k, b, o);
    } else if partition_ops_of(g1, cert, b) is Some {
        assert(cert.rewrites.contains_key(b));
        assert(rewrite_ok(g1, b, cert.rewrites[b]));
        let po = partition_ops_of(g1, cert, b)->Some_0;
        if m.sub > 0 {
            assert(computed_kind(g1, po.parts[m.sub - 1]));
        }
    }
}

/// The optimized graph keeps the padding well formed.
proof fn lemma_derive_padding(g1: OperatorGraph, cert: RewriteCert)
    requires
        rewrites_ok(g1, cert),
    ensures
        padding_ok(derive(g1, cert)),
{
    let d = derive(g1, cert);
    lemma_derive_fields(g1, cert);
    assert(operator_graph_nodes_ok(g1));
    assert(padding_ok(g1));
    assert forall|st: StageId| #[trigger] pad_stage_ok(d, st) by {
        assert(pad_stage_ok(g1, st));
        if d.padding.pad == Some(st) {
            assert forall|m: GraphNodeId| #[trigger]
                d.stages[st].contains(m) implies d.nodes.contains_key(m) && !(
            d.kinds[d.nodes[m].op] is ClientInput) && !(d.kinds[d.nodes[m].op] is Weight) by {
                assert(g1.stages[st].contains(base_id(m)));
                lemma_pad_node(g1, cert, m);
                lemma_node_inputs(g1, cert, m);
            }
        }
    }
    assert forall|n: GraphNodeId, i: int|
        #![trigger d.nodes[n].inputs[i]]
        d.nodes.contains_key(n) && 0 <= i < d.nodes[n].inputs.len() implies pad_input_ok(
        d,
        d.nodes[n].inputs[i],
    ) by {
        let b = base_id(n);
        lemma_node_inputs(g1, cert, n);
        assert(input_ok(g1, cert, n, d.nodes[n], i));
        lemma_image_base(g1, cert, n);
        let inp = d.nodes[n].inputs[i];
        if looks_back(inp) && d.padding.padded.contains_key(inp.window.edge) {
            assert(!is_cur(inp.window));
            let pos = choose|pos: int| #[trigger] image_input(g1, b, inp, pos);
            let g = g1.nodes[b].inputs[pos];
            assert(inp.window == g.window && base_id(inp.source) == g.source);
            assert(pad_input_ok(g1, g));
            let st = g1.padding.pad->Some_0;
            assert(pad_stage_ok(g1, st));
            assert(g1.stages[st].contains(base_id(inp.source)));
            assert(d.stages[st].contains(inp.source));
        }
    }
}

/// A window of the optimized graph is well formed: it is the current step's, or one of the
/// reference graph's.
proof fn lemma_optimized_graph_window(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId, i: int)
    requires
        rewrites_ok(g1, cert),
        derive(g1, cert).nodes.contains_key(n),
        0 <= i < derive(g1, cert).nodes[n].inputs.len(),
    ensures
        window_wf(derive(g1, cert).nodes[n].inputs[i].window),
{
    let (d, b) = (derive(g1, cert), base_id(n));
    let inp = d.nodes[n].inputs[i];
    lemma_node_inputs(g1, cert, n);
    assert(input_ok(g1, cert, n, d.nodes[n], i));
    lemma_image_base(g1, cert, n);
    assert(operator_graph_nodes_ok(g1));
    if !is_cur(inp.window) {
        let pos = choose|pos: int| #[trigger] image_input(g1, b, inp, pos);
        assert(window_wf(g1.nodes[b].inputs[pos].window));
    }
}

/// The optimized graph of a certificate passing its data checks keeps the graph shape: nodes well
/// formed, same-step acyclic (rank `optimized_graph_rank`), stage closed, and padding well formed.
pub proof fn lemma_derive_dag_shape(g1: OperatorGraph, cert: RewriteCert)
    requires
        rewrites_ok(g1, cert),
    ensures
        operator_graph_shape_ok(derive(g1, cert)),
{
    let d = derive(g1, cert);
    lemma_derive_fields(g1, cert);
    assert(operator_graph_nodes_ok(g1));
    // Nodes.
    assert forall|n: GraphNodeId| #[trigger] d.nodes.contains_key(n) implies {
        &&& d.kinds.contains_key(d.nodes[n].op)
        &&& forall|i: int|
            0 <= i < d.nodes[n].inputs.len() ==> d.nodes.contains_key(
                #[trigger] d.nodes[n].inputs[i].source,
            )
        &&& forall|i: int|
            0 <= i < d.nodes[n].inputs.len() ==> window_wf(#[trigger] d.nodes[n].inputs[i].window)
        &&& (d.kinds[d.nodes[n].op] is ClientInput || d.kinds[d.nodes[n].op] is Weight)
            ==> d.nodes[n].inputs.len() == 0
    } by {
        lemma_node_inputs(g1, cert, n);
        assert forall|i: int| 0 <= i < d.nodes[n].inputs.len() implies d.nodes.contains_key(
            #[trigger] d.nodes[n].inputs[i].source,
        ) by {
            assert(input_ok(g1, cert, n, d.nodes[n], i));
        }
        assert forall|i: int| 0 <= i < d.nodes[n].inputs.len() implies window_wf(
            #[trigger] d.nodes[n].inputs[i].window,
        ) by {
            lemma_optimized_graph_window(g1, cert, n, i);
        }
    }
    lemma_outputs_staged(g1, cert);
    assert forall|s: StageId, n: GraphNodeId|
        d.stages.contains_key(s) && #[trigger] d.stages[s].contains(n) implies d.nodes.contains_key(
        n,
    ) by {}
    assert(operator_graph_nodes_ok(d));
    // Same-step acyclic.
    assert(same_step_acyclic(g1));
    let r1 = choose|r: spec_fn(GraphNodeId) -> nat| ranked_by(g1, r);
    let r2 = optimized_graph_rank(g1, cert, r1);
    lemma_optimized_graph_ranked(g1, cert, r1);
    assert(ranked_by(d, r2));
    // Stage closed.
    assert forall|s: StageId, n: GraphNodeId, i: int|
        #![trigger d.stages[s].contains(n), d.nodes[n].inputs[i]]
        d.stages.contains_key(s) && d.padding.pad != Some(s) && d.stages[s].contains(n)
            && d.nodes.contains_key(n) && 0 <= i < d.nodes[n].inputs.len()
            && d.nodes[n].inputs[i].window.lo == 0 implies d.stages[s].contains(
        d.nodes[n].inputs[i].source,
    ) by {
        let b = base_id(n);
        let src = d.nodes[n].inputs[i].source;
        lemma_node_inputs(g1, cert, n);
        assert(input_ok(g1, cert, n, d.nodes[n], i));
        lemma_image_base(g1, cert, n);
        assert(g1.stages.contains_key(s) && g1.stages[s].contains(b));
        if !(base_id(src) == b) {
            let pos = choose|pos: int| #[trigger] image_input(g1, b, d.nodes[n].inputs[i], pos);
            assert(g1.stages[s].contains(g1.nodes[b].inputs[pos].source));
        }
    }
    lemma_derive_padding(g1, cert);
}

} // verus!
