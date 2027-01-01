//! What the decode check (`check_decode`) asks of the rule's place in the graph beside `links_ok`,
//! and what follows for the optimized graph. The certificate keeps the rule's output node as it is
//! (`output_kept`), and the rule names reference-graph nodes by their base ids (`links_at_bases`,
//! true of every `Links` view). The lemma that the rule's stages and the stay of by-request leaves
//! carry from the reference graph to the optimized graph (`lemma_links_on_optimized_graph`) builds
//! on these, for every admissible certificate whose derived graph has no copy, part, law node or
//! slice of the rule's output (`output_alone`).
use coral_graph_ir::data::*;
use crate::data::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::parts::lemma_rewrite_of_data;
use coral_graph_ir::parts::{part_lookup, check_parts_canonical, check_partition_table_canonical};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::parts::{partition_table, partition_table_canonical};
use crate::plugin::links::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::dag::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{
    aux_input_kinds_ok, takes_in, value_edge_ok, aux_input_node, value_leaf_ok, value_stage_ok,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{
    LinksV, no_lookback_reads, closed_over_request_local, reads_feed, reads_parent,
    input_token_edge, output_computed, input_token_look_back_confined,
};

verus! {

/// The rule names reference-graph nodes by their base ids (as every `Links` view does).
#[verifier::opaque]
pub open spec fn links_at_bases(l: LinksV) -> bool {
    &&& l.input_node.sub == 0 && l.output.sub == 0
    &&& forall|k: int| 0 <= k < l.leaves.len() ==> (#[trigger] l.leaves[k]).0.sub == 0
    &&& forall|k: int|
        0 <= k < l.aux_input_kinds.len() ==> (#[trigger] l.aux_input_kinds[k]).leaf.sub == 0
}

/// Every `Links` view names base ids.
pub proof fn lemma_links_view_at_bases(x: Links)
    ensures
        links_at_bases(x@),
{
    reveal(links_at_bases);
}

// ---------------------------------------------------------------- The rule's output node is kept
/// Why a decode row is refused here (a fixed phrase, asserted by its test).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_OUTPUT_REWRITTEN: &'static str = "the certificate rewrites the rule's output node";

/// The certificate keeps the rule's output node as it is: no copy, part or law. A copy would send
/// the next step's reader to a copy, and `stages_ok` and `local_leaves_stay` would no longer carry
/// over to the optimized graph. A law at the output could keep what a greedy rule reads and still
/// change what a sampling rule draws (for example its temperature); keeping the output node closes
/// that too.
// verus-lint: allow(no-new-open-spec): one condition on one rewrite; the decode row's meaning reads it as stated
pub open spec fn output_kept(d: DeploymentData, l: LinksV) -> bool {
    rewrite_of(cert_den(d.cert@), l.output) is Identity
}

/// Why a decode row is refused here (a fixed phrase, asserted by its test).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_WORD_READER_REWRITTEN: &'static str =
    "the certificate rewrites a node that reads the input leaf of a rule with a feed edge";

/// With a feed edge, the certificate keeps every node that reads the rule's input leaf, or copies
/// it whole to other ranks. Such a node also reads the output over the feed edge (`joins_words`),
/// and so does each copy; a part or a law of it, or a slice of the leaf, could read one without the
/// other.
// verus-lint: allow(no-new-open-spec): one condition on the certificate; the decode row's meaning reads it as stated
#[verifier::opaque]
pub open spec fn words_kept(g1: OperatorGraph, cert: RewriteCert, l: LinksV) -> bool {
    l.feed is Some ==> forall|c: GraphNodeId, i: int|
        #![trigger g1.nodes[c].inputs[i]]
        g1.nodes.contains_key(c) && 0 <= i < g1.nodes[c].inputs.len()
            && g1.nodes[c].inputs[i].source == l.input_node ==> kept_or_copied(cert, c)
}

/// The certificate keeps node `c`, or copies it to other ranks. A copy has the op and the windows
/// of the original, and reads each source or a copy of it.
// verus-lint: allow(no-new-open-spec): one condition on one rewrite
pub open spec fn kept_or_copied(cert: RewriteCert, c: GraphNodeId) -> bool {
    let split = false;
    rewrite_of(cert, c) is Identity || rewrite_of(cert, c) is Replicate || split
}

/// Node `c` is kept, or copied whole, if it reads the leaf `leaf`.
spec fn reader_kept(d: DeploymentData, leaf: u64, c: int) -> bool {
    (exists|i: int|
        0 <= i < d.reference_graph.nodes@[c].inputs@.len() && (
        #[trigger] d.reference_graph.nodes@[c].inputs@[i]).source.den() == reference_node_id(leaf))
        ==> kept_or_copied(cert_den(d.cert@), reference_node_id(c as u64))
}

/// `reader_kept`, decided.
fn check_reader_kept(d: &DeploymentData, leaf: u64, c: usize) -> (r: bool)
    requires
        c < d.reference_graph.nodes@.len(),
    ensures
        r ==> reader_kept(*d, leaf, c as int),
{
    let v = &d.reference_graph.nodes[c].inputs;
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            v@ == d.reference_graph.nodes@[c as int].inputs@,
            c < d.reference_graph.nodes@.len(),
            forall|k: int|
                0 <= k < i ==> (#[trigger] v@[k]).source.den() != reference_node_id(leaf),
        decreases v.len() - i,
    {
        if v[i].source.base.0 == leaf && v[i].source.sub == 0 {
            proof {
                lemma_rewrite_of_data(d.cert@, c as nat);
                assert(reference_node_id(c as u64) == nid(c as nat, 0));
            }
            return c >= d.cert.len()
                || matches!(d.cert[c], RewriteData::Identity | RewriteData::Replicate { .. });
        }
        i += 1;
    }
    true
}

/// `words_kept`, or its cause.
pub fn check_words_kept(d: &DeploymentData, l: &Links) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> words_kept(d.reference_graph.den(), cert_den(d.cert@), l@),
{
    proof {
        reveal(words_kept);
    }
    if l.feed.is_none() {
        return Ok(());
    }
    let mut c: usize = 0;
    while c < d.reference_graph.nodes.len()
        invariant
            c <= d.reference_graph.nodes@.len(),
            forall|k: int| 0 <= k < c ==> #[trigger] reader_kept(*d, l.input_node.0, k),
        decreases d.reference_graph.nodes.len() - c,
    {
        if !check_reader_kept(d, l.input_node.0, c) {
            return Err(CAUSE_WORD_READER_REWRITTEN);
        }
        c += 1;
    }
    proof {
        let (g1, cert) = (d.reference_graph.den(), cert_den(d.cert@));
        assert forall|n: GraphNodeId, i: int|
            #![trigger g1.nodes[n].inputs[i]]
            g1.nodes.contains_key(n) && 0 <= i < g1.nodes[n].inputs.len()
                && g1.nodes[n].inputs[i].source == l@.input_node implies kept_or_copied(
            cert,
            n,
        ) by {
            reveal(GraphData::den);
            assert(reader_kept(*d, l.input_node.0, n.base as int));
            assert(n == reference_node_id(n.base as u64));
            assert(d.reference_graph.nodes@[n.base as int].inputs@[i].source.den()
                == reference_node_id(l.input_node.0));
        }
    }
    Ok(())
}

/// `output_kept`, or its cause.
pub fn check_output_kept(d: &DeploymentData, l: &Links) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> output_kept(*d, l@),
{
    let b = l.output.0;
    proof {
        lemma_rewrite_of_data(d.cert@, b as nat);
        assert(l@.output == nid(b as nat, 0));
    }
    if b < d.cert.len() as u64 {
        match &d.cert[b as usize] {
            RewriteData::Identity => Ok(()),
            _ => Err(CAUSE_OUTPUT_REWRITTEN),
        }
    } else {
        Ok(())
    }
}

// ---------------------------------------------------------------- The rule's place carries over to
// the optimized graph
/// The optimized graph has no node at the rule's output base but the output itself: no copy, part,
/// law node or slice of it. (A partitioned node that reads the output sliced would read a slice
/// node of the output, and its window would no longer read the output itself.)
#[verifier::opaque]
pub open spec fn output_alone(g2: OperatorGraph, l: LinksV) -> bool {
    forall|m: GraphNodeId| #[trigger]
        g2.nodes.contains_key(m) && m.base == l.output.base ==> m == l.output
}

/// The reference graph's node ids are base ids, and its stages name its nodes.
proof fn lemma_reference_node_base(g1: OperatorGraph, n: GraphNodeId)
    requires
        operator_graph_wf(g1),
    ensures
        g1.nodes.contains_key(n) ==> n.sub == 0,
        forall|st: StageId| #[trigger]
            g1.stages.contains_key(st) && g1.stages[st].contains(n) ==> g1.nodes.contains_key(n),
{
    reveal(operator_graph_wf);
    reveal(operator_graph_shape_ok);
    reveal(operator_graph_nodes_ok);
}

/// Every reference-graph node `b` is an optimized-graph node; kept or replicated, it is itself
/// rewired.
proof fn lemma_reference_node_in_optimized_graph(
    g1: OperatorGraph,
    cert: RewriteCert,
    b: GraphNodeId,
)
    requires
        rewrites_ok(g1, cert),
        g1.nodes.contains_key(b),
    ensures
        derive(g1, cert).nodes.contains_key(b),
        (rewrite_of(cert, b) is Identity || rewrite_of(cert, b) is Replicate) ==> derive(
            g1,
            cert,
        ).nodes[b] == rewire(cert, b, b, g1.nodes[b]),
{
    reveal(rewrites_ok);
    reveal(expand);
    reveal(expand_base);
    lemma_reference_node_base(g1, b);
    assert(base_id(b) == b);
    if cert.rewrites.contains_key(b) {
        assert(rewrite_ok(g1, b, cert.rewrites[b]));
    }
}

/// A replicated or partitioned node has an optimized-graph node at sub 1.
proof fn lemma_first_copy_in_optimized_graph(g1: OperatorGraph, cert: RewriteCert, b: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        g1.nodes.contains_key(b),
        rewrite_of(cert, b) is Replicate || rewrite_of(cert, b) is Partition,
    ensures
        derive(g1, cert).nodes.contains_key(nid(b.base, 1)),
        rewrite_of(cert, b) is Partition ==> partition_ops_of(g1, cert, b) is Some && derive(
            g1,
            cert,
        ).nodes[nid(b.base, 1)] == part_node(g1, cert, b, partition_ops_of(g1, cert, b)->Some_0, 0),
{
    reveal(rewrites_ok);
    reveal(expand);
    reveal(expand_base);
    lemma_reference_node_base(g1, b);
    assert(base_id(nid(b.base, 1)) == b);
    assert(cert.rewrites.contains_key(b));
    assert(rewrite_ok(g1, b, cert.rewrites[b]));
}

/// With the output alone in the optimized graph, it is neither replicated nor partitioned, so a
/// read of it is the output itself.
proof fn lemma_read_output(
    g1: OperatorGraph,
    cert: RewriteCert,
    l: LinksV,
    c: GraphNodeId,
    me: GraphNodeId,
    i: nat,
)
    requires
        rewrites_ok(g1, cert),
        links_at_bases(l),
        g1.nodes.contains_key(l.output),
        output_alone(derive(g1, cert), l),
    ensures
        !(rewrite_of(cert, l.output) is Replicate),
        !(rewrite_of(cert, l.output) is Partition),
        read_of(cert, c, me, i, l.output) == l.output,
{
    reveal(links_at_bases);
    reveal(output_alone);
    if rewrite_of(cert, l.output) is Replicate || rewrite_of(cert, l.output) is Partition {
        lemma_first_copy_in_optimized_graph(g1, cert, l.output);
        assert(nid(l.output.base, 1) != l.output);
    }
    assert(base_id(l.output) == l.output);
}

/// A reference-graph node of stage `st` that reads the output back has an optimized-graph node of
/// its base that reads it with the same window.
proof fn lemma_reads_back_image(
    g1: OperatorGraph,
    cert: RewriteCert,
    l: LinksV,
    n: GraphNodeId,
    i: int,
)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        output_alone(derive(g1, cert), l),
        g1.nodes.contains_key(n),
        0 <= i < g1.nodes[n].inputs.len(),
        reads_parent(g1.nodes[n].inputs[i], l),
    ensures
        exists|m: GraphNodeId, j: int|
            #![trigger derive(g1, cert).nodes[m].inputs[j]]
            derive(g1, cert).nodes.contains_key(m) && m.base == n.base && 0 <= j < derive(
                g1,
                cert,
            ).nodes[m].inputs.len() && derive(g1, cert).nodes[m].inputs[j] == g1.nodes[n].inputs[i],
{
    let g2 = derive(g1, cert);
    let inp = g1.nodes[n].inputs[i];
    lemma_admissible_rewrites_ok(g1, cert);
    reveal(links_at_bases);
    lemma_reference_node_base(g1, n);
    assert(inp.source == l.output);
    assert(g1.nodes.contains_key(l.output)) by {
        reveal(rewrites_ok);
        reveal(operator_graph_wf);
        reveal(operator_graph_shape_ok);
        reveal(operator_graph_nodes_ok);
    }
    lemma_read_output(g1, cert, l, n, n, i as nat);
    match rewrite_of(cert, n) {
        Rewrite::Identity => {
            lemma_reference_node_in_optimized_graph(g1, cert, n);
            assert(g2.nodes[n].inputs[i] == inp);
        },
        Rewrite::Replicate { .. } => {
            lemma_reference_node_in_optimized_graph(g1, cert, n);
            assert(g2.nodes[n].inputs[i] == inp);
        },
        Rewrite::Partition { axis, extent, parts } => {
            lemma_first_copy_in_optimized_graph(g1, cert, n);
            let m = nid(n.base, 1);
            let po = partition_ops_of(g1, cert, n)->Some_0;
            lemma_read_output(g1, cert, l, n, m, i as nat);
            // A sliced read of the output would be a slice node of the output in the optimized
            // graph.
            if sliced(po, i) {
                assert(!chained(g1, cert, po, l.output, i));
                lemma_output_unsliced(g1, cert, l, n, i);
            }
            assert(g2.nodes[m].inputs[i] == inp);
        },
        Rewrite::ProvedLaw { law, .. } => {
            reveal(rewrites_ok);
            reveal(expand);
            reveal(expand_base);
            assert(cert.rewrites.contains_key(n) && rewrite_ok(g1, n, cert.rewrites[n]));
            let (r, rules) = (g1.laws.apply)(law, g1.nodes, n)->Some_0;
            assert(law_of(g1, cert, n) == (g1.laws.apply)(law, g1.nodes, n));
            assert(law_covers(n, g1.nodes[n], r));
            assert(law_reads(n, g1.nodes[n], r, inp));
            let (m, j) = choose|m: GraphNodeId, j: int|
                #![trigger law_cone(n, g1.nodes[n], r).contains(m), r[m].inputs[j]]
                law_cone(n, g1.nodes[n], r).contains(m) && r.contains_key(m) && 0 <= j
                    < r[m].inputs.len() && r[m].inputs[j] == inp;
            assert(law_shape_ok(n, g1.nodes[n], r));
            assert(m.base == n.base);
            assert(base_id(m) == n);
            assert(g2.nodes.contains_key(m) && g2.nodes[m] == r[m]);
            assert(g2.nodes[m].inputs[j] == inp);
        },
    }
}

/// No partitioned node reads the output sliced: the slice node it would read is an optimized-graph
/// node at the output's base.
proof fn lemma_output_unsliced(
    g1: OperatorGraph,
    cert: RewriteCert,
    l: LinksV,
    n: GraphNodeId,
    i: int,
)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        output_alone(derive(g1, cert), l),
        g1.nodes.contains_key(n),
        0 <= i < g1.nodes[n].inputs.len(),
        g1.nodes[n].inputs[i].source == l.output,
        partition_ops_of(g1, cert, n) is Some,
        sliced(partition_ops_of(g1, cert, n)->Some_0, i),
        !chained(g1, cert, partition_ops_of(g1, cert, n)->Some_0, l.output, i),
    ensures
        false,
{
    let po = partition_ops_of(g1, cert, n)->Some_0;
    lemma_admissible_rewrites_ok(g1, cert);
    reveal(links_at_bases);
    reveal(output_alone);
    reveal(rewrites_ok);
    reveal(expand);
    reveal(expand_base);
    lemma_reference_node_base(g1, n);
    let rw = cert.rewrites[n];
    assert(cert.rewrites.contains_key(n) && rewrite_ok(g1, n, rw));
    assert(rw is Partition);
    let (axis, extent, parts) = (rw->Partition_axis, rw->Partition_extent, rw->Partition_parts);
    assert(partition_ops_of(g1, cert, n) == (g1.laws.partition)(
        g1.nodes[n].op,
        axis,
        extent,
        parts,
    ));
    assert(part_ops_listed(g1, g1.nodes[n].op, axis, extent, parts, g1.nodes[n].inputs.len()));
    assert(parts.len() >= 1);
    let _ = po.in_axes[i];
    assert(slice_ops_listed(g1, po.in_slices[i], parts.len()));
    assert(po.in_slices[i]->Some_0.len() >= 1);
    let o = po.in_slices[i]->Some_0[0];
    assert(computed_kind(g1, g1.nodes[n].op));
    assert(slice_use(g1, cert, n, i, 0, l.output, o));
    let s = slice_id(cert, l.output, o);
    assert(base_id(l.output) == l.output);
    assert(slice_op_of(cert, l.output, s) == o);
    assert(is_slice_node(g1, cert, l.output, s));
    assert(g1.nodes.contains_key(l.output)) by {
        reveal(operator_graph_wf);
        reveal(operator_graph_shape_ok);
        reveal(operator_graph_nodes_ok);
    }
    assert(derive(g1, cert).nodes.contains_key(s));
    assert(s.base == l.output.base && s.sub >= 1);
}

/// An optimized-graph node of stage `st` that reads the output back is the image of a
/// reference-graph node of `st` that does, and the other way.
proof fn lemma_reads_back(g1: OperatorGraph, cert: RewriteCert, l: LinksV, st: StageId)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        output_alone(derive(g1, cert), l),
        g1.stages.contains_key(st),
    ensures
        reads_back(derive(g1, cert), l, st) == reads_back(g1, l, st),
{
    let g2 = derive(g1, cert);
    lemma_admissible_rewrites_ok(g1, cert);
    reveal(links_at_bases);
    reveal(reads_back);
    assert(operator_graph_wf(g1)) by {
        reveal(rewrites_ok);
    }
    if reads_back(g2, l, st) {
        let (n2, i) = choose|n2: GraphNodeId, i: int|
            #![trigger g2.nodes[n2].inputs[i]]
            g2.stages[st].contains(n2) && g2.nodes.contains_key(n2) && 0 <= i
                < g2.nodes[n2].inputs.len() && reads_parent(g2.nodes[n2].inputs[i], l);
        let b = base_id(n2);
        let x = g2.nodes[n2];
        lemma_node_inputs(g1, cert, n2);
        assert(input_ok(g1, cert, n2, x, i));
        // A current-step input never reads back (its window ends at 1); so it is the image of a
        // reference-graph input.
        assert(!is_cur(x.inputs[i].window));
        let pos = choose|pos: int| #[trigger] image_input(g1, b, x.inputs[i], pos);
        assert(g1.nodes[b].inputs[pos].source == base_id(x.inputs[i].source));
        assert(base_id(l.output) == l.output);
        assert(g1.stages[st].contains(b));
        assert(g1.nodes[b].inputs[pos] == Input { source: l.output, window: x.inputs[i].window })
            by {
            assert(x.inputs[i].source == l.output);
        }
        assert(reads_parent(g1.nodes[b].inputs[pos], l));
    }
    if reads_back(g1, l, st) {
        let (n, i) = choose|n: GraphNodeId, i: int|
            #![trigger g1.nodes[n].inputs[i]]
            g1.stages[st].contains(n) && g1.nodes.contains_key(n) && 0 <= i
                < g1.nodes[n].inputs.len() && reads_parent(g1.nodes[n].inputs[i], l);
        lemma_reads_back_image(g1, cert, l, n, i);
        let (m, j) = choose|m: GraphNodeId, j: int|
            #![trigger g2.nodes[m].inputs[j]]
            g2.nodes.contains_key(m) && m.base == n.base && 0 <= j < g2.nodes[m].inputs.len()
                && g2.nodes[m].inputs[j] == g1.nodes[n].inputs[i];
        lemma_reference_node_base(g1, n);
        assert(base_id(m) == n);
        assert(g2.stages[st].contains(m));
        assert(reads_parent(g2.nodes[m].inputs[j], l));
    }
}

/// Stage `st` of the optimized graph holds `n`, a reference-graph node id, exactly when stage `st`
/// of the reference graph does.
proof fn lemma_stage_same(g1: OperatorGraph, cert: RewriteCert, st: StageId, n: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        n.sub == 0,
        g1.stages.contains_key(st),
    ensures
        derive(g1, cert).stages.contains_key(st),
        derive(g1, cert).stages[st].contains(n) == g1.stages[st].contains(n),
{
    assert(operator_graph_wf(g1)) by {
        reveal(rewrites_ok);
    }
    lemma_reference_node_base(g1, n);
    assert(base_id(n) == n);
    if g1.stages[st].contains(n) {
        lemma_reference_node_in_optimized_graph(g1, cert, n);
    }
}

/// **The rule's stages, checked on the reference graph, hold on the optimized graph.**
proof fn lemma_stages_on_optimized_graph(g1: OperatorGraph, cert: RewriteCert, l: LinksV)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        output_alone(derive(g1, cert), l),
        stages_ok(g1, l),
    ensures
        stages_ok(derive(g1, cert), l),
{
    let g2 = derive(g1, cert);
    lemma_admissible_rewrites_ok(g1, cert);
    reveal(links_at_bases);
    reveal(stages_ok);
    reveal(emits_output);
    lemma_stage_same(g1, cert, l.input_stage, l.input_node);
    lemma_stage_same(g1, cert, l.first_stage, l.input_node);
    lemma_stage_same(g1, cert, l.stage, l.input_node);
    lemma_reads_back(g1, cert, l, l.input_stage);
    lemma_reads_back(g1, cert, l, l.first_stage);
    lemma_reads_back(g1, cert, l, l.stage);
    assert(g2.outputs == g1.outputs);
}

/// **What a by-request leaf reaches stays in its step on the optimized graph too**: the
/// optimized-graph nodes whose base the reference graph's witness holds are a witness for the
/// optimized graph.
proof fn lemma_local_on_optimized_graph(g1: OperatorGraph, cert: RewriteCert, l: LinksV)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        output_alone(derive(g1, cert), l),
        local_leaves_stay(g1, l),
        l.feed matches Some(f) ==> f.from == l.output,
    ensures
        local_leaves_stay(derive(g1, cert), l),
{
    let g2 = derive(g1, cert);
    lemma_admissible_rewrites_ok(g1, cert);
    reveal(links_at_bases);
    reveal(output_alone);
    reveal(local_leaves_stay);
    reveal(closed_over_request_local);
    reveal(no_lookback_reads);
    let t1 = choose|t: ISet<GraphNodeId>| #[trigger]
        closed_over_request_local(g1, l, t) && no_lookback_reads(g1, l, t) && t.contains(l.output);
    let t2 = ISet::new(|m: GraphNodeId| t1.contains(base_id(m)));
    assert forall|k: int|
        0 <= k < l.leaves.len() && (#[trigger] l.leaves[k]).1 is ByRequestLocal implies t2.contains(
        l.leaves[k].0,
    ) by {
        assert(base_id(l.leaves[k].0) == l.leaves[k].0);
    }
    assert forall|n2: GraphNodeId, i: int|
        #![trigger g2.nodes[n2].inputs[i]]
        g2.nodes.contains_key(n2) && 0 <= i < g2.nodes[n2].inputs.len()
            && g2.nodes[n2].inputs[i].window.lo == 0 && t2.contains(
            g2.nodes[n2].inputs[i].source,
        ) implies t2.contains(n2) by {
        let b = base_id(n2);
        let x = g2.nodes[n2];
        lemma_node_inputs(g1, cert, n2);
        assert(input_ok(g1, cert, n2, x, i));
        if base_id(x.inputs[i].source) != b || !is_cur(x.inputs[i].window) {
            let pos = choose|pos: int| #[trigger] image_input(g1, b, x.inputs[i], pos);
            let s = g1.nodes[b].inputs[pos].source;
            assert(t1.contains(s));
            assert(g1.nodes[b].inputs[pos].window.lo == 0);
            assert(t1.contains(b));
        }
    }
    assert(closed_over_request_local(g2, l, t2));
    assert forall|n2: GraphNodeId, i: int|
        #![trigger g2.nodes[n2].inputs[i]]
        g2.nodes.contains_key(n2) && 0 <= i < g2.nodes[n2].inputs.len() && looks_back(
            g2.nodes[n2].inputs[i],
        ) && t2.contains(g2.nodes[n2].inputs[i].source) implies reads_parent(
        g2.nodes[n2].inputs[i],
        l,
    ) || reads_feed(g2.nodes[n2].inputs[i], l) by {
        let b = base_id(n2);
        let x = g2.nodes[n2];
        lemma_node_inputs(g1, cert, n2);
        assert(input_ok(g1, cert, n2, x, i));
        // A current-step input does not look back; so it is the image of a reference-graph input
        // with the same window.
        assert(!is_cur(x.inputs[i].window));
        let pos = choose|pos: int| #[trigger] image_input(g1, b, x.inputs[i], pos);
        let src = x.inputs[i].source;
        let s = g1.nodes[b].inputs[pos].source;
        assert(base_id(src) == s);
        assert(looks_back(g1.nodes[b].inputs[pos]));
        assert(reads_parent(g1.nodes[b].inputs[pos], l) || reads_feed(g1.nodes[b].inputs[pos], l));
        // The output is alone at its base in the optimized graph, and the feed edge reads it.
        assert(l.feed matches Some(f) ==> f.from == l.output);
        assert(s == l.output);
        assert(g2.nodes.contains_key(src) && src.base == l.output.base);
        assert(src == l.output);
    }
    assert(no_lookback_reads(g2, l, t2));
    assert(base_id(l.output) == l.output && t2.contains(l.output));
}

/// **Links carry over to the optimized graph** (`request_dependencies_and_leaves_valid`'s premise):
/// for every admissible certificate whose derived graph has no copy, part, law node or slice of the
/// rule's output, the stages and the stay of by-request leaves that `links_ok` checks on the
/// reference graph hold on the optimized graph.
pub proof fn lemma_links_on_optimized_graph(g1: OperatorGraph, cert: RewriteCert, l: LinksV)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        output_alone(derive(g1, cert), l),
        stages_ok(g1, l),
        local_leaves_stay(g1, l),
        l.feed matches Some(f) ==> f.from == l.output,
    ensures
        stages_ok(derive(g1, cert), l),
        local_leaves_stay(derive(g1, cert), l),
{
    lemma_stages_on_optimized_graph(g1, cert, l);
    lemma_local_on_optimized_graph(g1, cert, l);
}

/// An optimized-graph node whose op is a leaf (a client input or a weight) is a kept
/// reference-graph leaf at sub 0: copies need a continuous op, and parts, combines, slices and law
/// nodes have non-leaf ops.
proof fn lemma_leaf_kept(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId)
    requires
        admissible_data(g1, cert),
        derive(g1, cert).nodes.contains_key(n),
        is_leaf(g1, derive(g1, cert).nodes[n].op),
    ensures
        n.sub == 0,
        g1.nodes.contains_key(n),
        rewrite_of(cert, n) is Identity,
        derive(g1, cert).nodes[n] == rewire(cert, n, n, g1.nodes[n]),
{
    lemma_admissible_rewrites_ok(g1, cert);
    reveal(rewrites_ok);
    reveal(expand);
    reveal(expand_base);
    let b = base_id(n);
    let g2 = derive(g1, cert);
    assert(g1.nodes.contains_key(b));
    lemma_reference_node_base(g1, b);
    let base = expand_base(g1, cert, b);
    if !base.contains_key(n) {
        // A slice node: its op is one of a consumer's slice ops, which are continuous.
        assert(is_slice_node(g1, cert, b, n));
        let o = slice_op_of(cert, b, n);
        let (c, i, k) = choose|c: GraphNodeId, i: int, k: int| #[trigger]
            slice_use(g1, cert, c, i, k, b, o);
        let po = partition_ops_of(g1, cert, c)->Some_0;
        assert(cert.rewrites.contains_key(c) && rewrite_ok(g1, c, cert.rewrites[c]));
        let rw = cert.rewrites[c];
        assert(rw is Partition);
        let (axis, extent, parts) = (rw->Partition_axis, rw->Partition_extent, rw->Partition_parts);
        assert(part_ops_listed(g1, g1.nodes[c].op, axis, extent, parts, g1.nodes[c].inputs.len()));
        let _ = po.in_axes[i];
        assert(slice_ops_listed(g1, po.in_slices[i], parts.len()));
        assert(g2.nodes[n].op == o);
        assert(g1.kinds[po.in_slices[i]->Some_0[k]] is Continuous);
        assert(false);
    }
    if cert.rewrites.contains_key(b) {
        let rw = cert.rewrites[b];
        assert(rewrite_ok(g1, b, rw));
        match rw {
            Rewrite::Identity => {},
            Rewrite::Replicate { .. } => {
                assert(g2.nodes[n].op == g1.nodes[b].op);
                assert(false);
            },
            Rewrite::Partition { axis, extent, parts } => {
                let po = part_ops(g1, b, axis, extent, parts)->Some_0;
                assert(part_ops_listed(
                    g1,
                    g1.nodes[b].op,
                    axis,
                    extent,
                    parts,
                    g1.nodes[b].inputs.len(),
                ));
                if n.sub == 0 {
                    assert(g2.nodes[n].op == po.combine);
                } else {
                    let k = (n.sub - 1) as int;
                    assert(g2.nodes[n].op == po.parts[k]);
                    assert(computed_kind(g1, po.parts[k]));
                }
                assert(false);
            },
            Rewrite::ProvedLaw { law, added } => {
                let (m, rules) = (g1.laws.apply)(law, g1.nodes, b)->Some_0;
                assert(laws_wf(g1, b, added, (g1.laws.apply)(law, g1.nodes, b)));
                assert(m.contains_key(n));
                assert(computed_kind(g1, m[n].op));
                assert(false);
            },
        }
    }
    assert(n == b);
}

/// The rule's stages are stages of the reference graph, and of the optimized graph.
proof fn lemma_rule_stages(g1: OperatorGraph, cert: RewriteCert, l: LinksV, n: GraphNodeId)
    requires
        stages_ok(g1, l),
    ensures
        in_rule_stage(derive(g1, cert), l, n) == (in_rule_stage(g1, l, base_id(n)) && derive(
            g1,
            cert,
        ).nodes.contains_key(n)),
{
    reveal(stages_ok);
}

/// **Windows**: every looking-back input of an optimized-graph step of the rule is over a named
/// edge, and on the output it reads the step before, as on the reference graph.
proof fn lemma_windows_on_optimized_graph(g1: OperatorGraph, cert: RewriteCert, l: LinksV)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        output_alone(derive(g1, cert), l),
        stages_ok(g1, l),
        windows_ok(g1, l),
        l.feed matches Some(f) ==> f.from == l.output,
    ensures
        windows_ok(derive(g1, cert), l),
{
    let g2 = derive(g1, cert);
    lemma_admissible_rewrites_ok(g1, cert);
    reveal(links_at_bases);
    reveal(windows_ok);
    assert forall|n: GraphNodeId, i: int|
        #![trigger g2.nodes[n].inputs[i]]
        in_rule_stage(g2, l, n) && g2.nodes.contains_key(n) && 0 <= i
            < g2.nodes[n].inputs.len() implies window_ok(g2.nodes[n].inputs[i], l) by {
        let b = base_id(n);
        let x = g2.nodes[n];
        lemma_rule_stages(g1, cert, l, n);
        lemma_node_inputs(g1, cert, n);
        assert(input_ok(g1, cert, n, x, i));
        if !is_cur(x.inputs[i].window) {
            let pos = choose|pos: int| #[trigger] image_input(g1, b, x.inputs[i], pos);
            assert(window_ok(g1.nodes[b].inputs[pos], l));
            assert(base_id(l.output) == l.output);
            if base_id(x.inputs[i].source) == l.output {
                reveal(output_alone);
                assert(x.inputs[i].source == l.output);
            }
        }
    }
}

/// **A step that takes in an input token looks back over the same edges on the optimized graph**
/// (`input_token_look_back_confined`): every input there that looks back has the window of an input
/// of its base, and the base is in the same stages.
proof fn lemma_rows_on_optimized_graph(g1: OperatorGraph, cert: RewriteCert, l: LinksV)
    requires
        admissible_data(g1, cert),
        input_token_look_back_confined(g1, l),
    ensures
        input_token_look_back_confined(derive(g1, cert), l),
{
    let g2 = derive(g1, cert);
    lemma_admissible_rewrites_ok(g1, cert);
    lemma_derive_fields(g1, cert);
    reveal(input_token_look_back_confined);
    assert forall|st: StageId, e: EdgeId|
        (st == l.input_stage || l.input_first && st == l.first_stage || l.fed && st == l.stage)
            && #[trigger] stage_looks_back(g2, st, e) implies input_token_edge(g2, l, e) by {
        let (n, i) = choose|n: GraphNodeId, i: int|
            #![trigger g2.nodes[n].inputs[i]]
            g2.stages.contains_key(st) && g2.stages[st].contains(n) && g2.nodes.contains_key(n) && 0
                <= i < g2.nodes[n].inputs.len() && looks_back(g2.nodes[n].inputs[i])
                && g2.nodes[n].inputs[i].window.edge == e;
        let (b, x) = (base_id(n), g2.nodes[n]);
        lemma_node_inputs(g1, cert, n);
        assert(input_ok(g1, cert, n, x, i));
        let pos = choose|pos: int| #[trigger] image_input(g1, b, x.inputs[i], pos);
        assert(g1.stages[st].contains(b) && looks_back(g1.nodes[b].inputs[pos])
            && g1.nodes[b].inputs[pos].window.edge == e);
        assert(stage_looks_back(g1, st, e));
    }
}

/// **The kinds of auxiliary input of a request have on the optimized graph what they have on the
/// reference graph**: a leaf from outside is no copy, a stage holds the nodes made of those that it
/// held, and every input that looks back has the window of an input of its base.
proof fn lemma_aux_input_kinds_on_optimized_graph(g1: OperatorGraph, cert: RewriteCert, l: LinksV)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        aux_input_kinds_ok(g1, l),
    ensures
        aux_input_kinds_ok(derive(g1, cert), l),
{
    let g2 = derive(g1, cert);
    lemma_admissible_rewrites_ok(g1, cert);
    lemma_derive_fields(g1, cert);
    reveal(aux_input_kinds_ok);
    reveal(links_at_bases);
    assert forall|k: int| 0 <= k < l.aux_input_kinds.len() implies value_stage_ok(
        g2,
        l,
        #[trigger] l.aux_input_kinds[k],
    ) && value_leaf_ok(g2, l, l.aux_input_kinds[k]) && value_edge_ok(
        g2,
        l,
        l.aux_input_kinds[k],
    ) by {
        let b = l.aux_input_kinds[k];
        assert(value_stage_ok(g1, l, b) && value_leaf_ok(g1, l, b));
        assert(is_client_leaf(g1, b.leaf));
        lemma_client_leaf_kept(g1, cert, b.leaf);
        assert(base_id(b.leaf) == b.leaf);
        assert forall|e: EdgeId| #[trigger] stage_looks_back(g2, b.stage, e) implies e
            == l.load_edge by {
            lemma_stage_back(g1, cert, b.stage, e);
        }
        assert forall|n: GraphNodeId| #[trigger]
            takes_in(g2, n) && g2.stages[b.stage].contains(n) implies n == b.leaf by {
            lemma_leaf_kept(g1, cert, n);
            assert(base_id(n) == n && takes_in(g1, n));
        }
        assert forall|st: StageId|
            g2.stages.contains_key(st) && #[trigger] g2.stages[st].contains(b.leaf) implies st
            == b.stage by {
            assert(g1.stages[st].contains(b.leaf));
        }
    }
    assert forall|e: EdgeId| #[trigger] reads_group(g2, e) implies e == l.input_edge by {
        lemma_group_back(g1, cert, e);
    }
}

/// Where a stage of the optimized graph looks back along an edge, that stage of the reference graph
/// does.
proof fn lemma_stage_back(g1: OperatorGraph, cert: RewriteCert, st: StageId, e: EdgeId)
    requires
        admissible_data(g1, cert),
        stage_looks_back(derive(g1, cert), st, e),
    ensures
        stage_looks_back(g1, st, e),
{
    let g2 = derive(g1, cert);
    lemma_admissible_rewrites_ok(g1, cert);
    lemma_derive_fields(g1, cert);
    let (n, i) = choose|n: GraphNodeId, i: int|
        #![trigger g2.nodes[n].inputs[i]]
        g2.stages.contains_key(st) && g2.stages[st].contains(n) && g2.nodes.contains_key(n) && 0
            <= i < g2.nodes[n].inputs.len() && looks_back(g2.nodes[n].inputs[i])
            && g2.nodes[n].inputs[i].window.edge == e;
    let (b, x) = (base_id(n), g2.nodes[n]);
    lemma_node_inputs(g1, cert, n);
    assert(input_ok(g1, cert, n, x, i));
    let pos = choose|pos: int| #[trigger] image_input(g1, b, x.inputs[i], pos);
    assert(g1.stages[st].contains(b) && looks_back(g1.nodes[b].inputs[pos])
        && g1.nodes[b].inputs[pos].window.edge == e);
}

/// Where a node of the optimized graph reads whole groups along an edge, a node of the reference
/// graph does.
proof fn lemma_group_back(g1: OperatorGraph, cert: RewriteCert, e: EdgeId)
    requires
        admissible_data(g1, cert),
        reads_group(derive(g1, cert), e),
    ensures
        reads_group(g1, e),
{
    let g2 = derive(g1, cert);
    lemma_admissible_rewrites_ok(g1, cert);
    reveal(reads_group);
    let (n, i) = choose|n: GraphNodeId, i: int|
        #![trigger g2.nodes[n].inputs[i]]
        g2.nodes.contains_key(n) && 0 <= i < g2.nodes[n].inputs.len()
            && g2.nodes[n].inputs[i].window.pick is Group && g2.nodes[n].inputs[i].window.edge == e;
    let (b, x) = (base_id(n), g2.nodes[n]);
    lemma_node_inputs(g1, cert, n);
    assert(input_ok(g1, cert, n, x, i));
    let pos = choose|pos: int| #[trigger] image_input(g1, b, x.inputs[i], pos);
    assert(g1.nodes.contains_key(b) && g1.nodes[b].inputs[pos].window.pick is Group
        && g1.nodes[b].inputs[pos].window.edge == e);
}

/// No rewrite is of a client leaf.
proof fn lemma_client_leaf_unwritten(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        is_client_leaf(g1, n),
    ensures
        rewrite_of(cert, n) is Identity,
{
    reveal(rewrites_ok);
    if cert.rewrites.contains_key(n) {
        assert(rewrite_ok(g1, n, cert.rewrites[n]));
        if cert.rewrites[n] is ProvedLaw {
            assert(laws_wf(
                g1,
                n,
                cert.rewrites[n]->ProvedLaw_added,
                (g1.laws.apply)(cert.rewrites[n]->ProvedLaw_law, g1.nodes, n),
            ));
        }
    }
}

/// **A client leaf of the reference graph is one of the optimized graph**, under its own id.
pub proof fn lemma_client_leaf_kept(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId)
    requires
        admissible_data(g1, cert),
        is_client_leaf(g1, n),
    ensures
        is_client_leaf(derive(g1, cert), n),
{
    lemma_admissible_rewrites_ok(g1, cert);
    lemma_reference_node_in_optimized_graph(g1, cert, n);
    lemma_client_leaf_unwritten(g1, cert, n);
}

/// **Leaves**: the optimized graph's client leaves are the reference graph's, so the input leaf and
/// the rule's marked leaves cover them as on the reference graph.
proof fn lemma_leaves_on_optimized_graph(g1: OperatorGraph, cert: RewriteCert, l: LinksV)
    requires
        admissible_data(g1, cert),
        leaves_covered(g1, l),
    ensures
        leaves_covered(derive(g1, cert), l),
{
    let g2 = derive(g1, cert);
    lemma_admissible_rewrites_ok(g1, cert);
    reveal(leaves_covered);
    let inp = l.input_node;
    assert(g1.nodes.contains_key(inp) && kind_of(g1, g1.nodes[inp].op) == Some(
        OpKind::ClientInput,
    ));
    lemma_reference_node_in_optimized_graph(g1, cert, inp);
    lemma_client_leaf_unwritten(g1, cert, inp);
    assert(g2.nodes[inp].op == g1.nodes[inp].op);
    assert(is_client_leaf(g2, inp));
    assert forall|n: GraphNodeId| #[trigger] is_client_leaf(g2, n) implies n == l.input_node
        || l.names(n) || aux_input_node(l, n) by {
        lemma_leaf_kept(g1, cert, n);
        assert(is_client_leaf(g1, n));
    }
}

/// **Weights**: the optimized graph's weights are the reference graph's, in the load stage, which
/// takes in no request leaf and is no stage of the rule; every input reads the load step as the
/// reference graph's does (a slice of a weight sits in the load stage and reads it at its own step;
/// a part reads the slice over the load edge, with the reference graph's window).
proof fn lemma_weights_on_optimized_graph(g1: OperatorGraph, cert: RewriteCert, l: LinksV)
    requires
        admissible_data(g1, cert),
        stages_ok(g1, l),
        weights_loaded(g1, l),
    ensures
        weights_loaded(derive(g1, cert), l),
{
    let g2 = derive(g1, cert);
    lemma_admissible_rewrites_ok(g1, cert);
    reveal(weights_loaded);
    reveal(load_stage_ok);
    let ls = l.load_stage;
    assert(g1.stages.contains_key(ls));
    assert(g2.stages.contains_key(ls) && g2.outputs == g1.outputs);
    assert forall|n: GraphNodeId| #[trigger]
        g2.nodes.contains_key(n) && kind_of(g2, g2.nodes[n].op) == Some(
            OpKind::Weight,
        ) implies g2.stages[ls].contains(n) by {
        lemma_leaf_kept(g1, cert, n);
        assert(base_id(n) == n);
    }
    assert forall|n: GraphNodeId| #[trigger] g2.stages[ls].contains(n) implies !is_client_leaf(
        g2,
        n,
    ) && !in_rule_stage(g2, l, n) by {
        let b = base_id(n);
        assert(g1.stages[ls].contains(b));
        if is_client_leaf(g2, n) {
            lemma_leaf_kept(g1, cert, n);
            assert(b == n && is_client_leaf(g1, n));
        }
        lemma_rule_stages(g1, cert, l, n);
    }
    assert(load_stage_ok(g2, l));
    assert forall|n: GraphNodeId, i: int|
        #![trigger g2.nodes[n].inputs[i]]
        g2.nodes.contains_key(n) && 0 <= i < g2.nodes[n].inputs.len() implies load_input_ok(
        g2.nodes[n].inputs[i],
        l,
        g2.stages[ls].contains(n),
        g2.stages[ls].contains(g2.nodes[n].inputs[i].source),
    ) by {
        let b = base_id(n);
        let x = g2.nodes[n];
        lemma_node_inputs(g1, cert, n);
        assert(input_ok(g1, cert, n, x, i));
        let src = x.inputs[i].source;
        assert(g2.nodes.contains_key(src));
        if !(base_id(src) == b && is_cur(x.inputs[i].window)) {
            let pos = choose|pos: int| #[trigger] image_input(g1, b, x.inputs[i], pos);
            assert(load_input_ok(
                g1.nodes[b].inputs[pos],
                l,
                g1.stages[ls].contains(b),
                g1.stages[ls].contains(g1.nodes[b].inputs[pos].source),
            ));
        }
    }
}

/// The links of a rule whose output were the input leaf: what is proved of the output for them
/// holds of the leaf.
spec fn leaf_as_output(l: LinksV) -> LinksV {
    LinksV { output: l.input_node, ..l }
}

/// The input leaf is alone in the optimized graph when its readers are kept: a slice of it would
/// have a partitioned reader.
proof fn lemma_input_leaf_alone(g1: OperatorGraph, cert: RewriteCert, l: LinksV)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        leaves_covered(g1, l),
        words_kept(g1, cert, l),
        l.feed is Some,
    ensures
        output_alone(derive(g1, cert), leaf_as_output(l)),
        links_at_bases(leaf_as_output(l)),
        g1.nodes.contains_key(l.input_node),
{
    lemma_admissible_rewrites_ok(g1, cert);
    reveal(links_at_bases);
    reveal(leaves_covered);
    reveal(words_kept);
    lemma_client_leaf_unwritten(g1, cert, l.input_node);
    assert(output_unsliced(g1, cert, leaf_as_output(l))) by {
        reveal(output_unsliced);
    }
    lemma_output_alone(g1, cert, leaf_as_output(l));
}

/// `n` is node `base_id(n)` of the reference graph itself or one of its copies, and the optimized
/// graph has it.
// verus-lint: allow(no-new-open-spec): one condition on one node
spec fn whole_node(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId) -> bool {
    &&& g1.nodes.contains_key(base_id(n)) && kept_or_copied(cert, base_id(n))
    &&& n.sub <= rewrite_sub_count(cert, base_id(n))
}

/// A whole node of the optimized graph has the original's op and windows, each source by `read_of`
/// at its own id.
proof fn lemma_whole_node(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        whole_node(g1, cert, n),
    ensures
        derive(g1, cert).nodes.contains_key(n),
        derive(g1, cert).nodes[n] == rewire(cert, base_id(n), n, g1.nodes[base_id(n)]),
{
    reveal(rewrites_ok);
    reveal(expand);
    reveal(expand_base);
    let b = base_id(n);
    lemma_reference_node_base(g1, b);
    assert(base_id(b) == b);
    if rewrite_of(cert, b) is Identity {
        assert(n == b);
    }
    if cert.rewrites.contains_key(b) {
        assert(rewrite_ok(g1, b, cert.rewrites[b]));
    }
}

/// A whole node reads the leaf and the output in the optimized graph at the same inputs as its
/// original, with the same windows.
proof fn lemma_kept_reads(g1: OperatorGraph, cert: RewriteCert, l: LinksV, n: GraphNodeId, i: int)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        output_alone(derive(g1, cert), l),
        output_alone(derive(g1, cert), leaf_as_output(l)),
        whole_node(g1, cert, n),
        0 <= i < g1.nodes[base_id(n)].inputs.len(),
    ensures
        derive(g1, cert).nodes[n].inputs.len() == g1.nodes[base_id(n)].inputs.len(),
        ({
            let (x, y) = (g1.nodes[base_id(n)].inputs[i], derive(g1, cert).nodes[n].inputs[i]);
            y.window == x.window && (y.source == l.input_node <==> x.source == l.input_node) && (
            y.source == l.output <==> x.source == l.output)
        }),
{
    let b = base_id(n);
    lemma_admissible_rewrites_ok(g1, cert);
    lemma_whole_node(g1, cert, n);
    let s = g1.nodes[b].inputs[i].source;
    assert(g1.nodes.contains_key(s) && base_id(s) == s) by {
        reveal(rewrites_ok);
        reveal(operator_graph_wf);
        reveal(operator_graph_shape_ok);
        reveal(operator_graph_nodes_ok);
    }
    assert(links_at_bases(leaf_as_output(l))) by {
        reveal(links_at_bases);
    }
    if s == l.output {
        lemma_read_output(g1, cert, l, b, n, i as nat);
    }
    if s == l.input_node {
        lemma_read_output(g1, cert, leaf_as_output(l), b, n, i as nat);
    }
    let r = read_of(cert, b, n, i as nat, s);
    assert(base_id(r) == s);
    assert(derive(g1, cert).nodes[n].inputs[i] == (Input {
        source: r,
        window: g1.nodes[b].inputs[i].window,
    }));
    reveal(links_at_bases);
    assert(base_id(l.output) == l.output && base_id(l.input_node) == l.input_node);
}

/// A whole node joins its words on the optimized graph when its original does on the reference
/// graph; it feeds, and joins in order, on both or on neither.
proof fn lemma_kept_joins(g1: OperatorGraph, cert: RewriteCert, l: LinksV, n: GraphNodeId)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        output_alone(derive(g1, cert), l),
        output_alone(derive(g1, cert), leaf_as_output(l)),
        whole_node(g1, cert, n),
        l.feed matches Some(f) ==> f.from == l.output,
        joins_words(g1.nodes[base_id(n)].inputs, l),
    ensures
        joins_words(derive(g1, cert).nodes[n].inputs, l),
        feeds(derive(g1, cert).nodes[n].inputs, l) == feeds(g1.nodes[base_id(n)].inputs, l),
        joins_in_order(derive(g1, cert).nodes[n].inputs, l) == joins_in_order(
            g1.nodes[base_id(n)].inputs,
            l,
        ),
{
    reveal(joins_words);
    reveal(feeds);
    let (x, y) = (g1.nodes[base_id(n)].inputs, derive(g1, cert).nodes[n].inputs);
    lemma_admissible_rewrites_ok(g1, cert);
    lemma_whole_node(g1, cert, n);
    assert(x.len() == y.len());
    assert forall|i: int| 0 <= i < x.len() implies {
        &&& #[trigger] reads_leaf(y[i], l) == reads_leaf(x[i], l)
        &&& reads_feed(y[i], l) == reads_feed(x[i], l)
        &&& (y[i].source == l.input_node <==> x[i].source == l.input_node)
    } by {
        lemma_kept_reads(g1, cert, l, n, i);
    }
    if x.len() == 2 {
        assert(reads_leaf(y[0], l) == reads_leaf(x[0], l));
        assert(reads_leaf(y[1], l) == reads_leaf(x[1], l));
    }
    if feeds(x, l) {
        let i = choose|i: int| 0 <= i < x.len() && reads_feed(#[trigger] x[i], l);
        assert(reads_leaf(y[i], l) == reads_leaf(x[i], l));
        assert(reads_feed(y[i], l));
        let k = choose|k: int| 0 <= k < x.len() && reads_leaf(#[trigger] x[k], l);
        assert(reads_leaf(y[k], l));
    }
    if feeds(y, l) {
        let i = choose|i: int| 0 <= i < y.len() && reads_feed(#[trigger] y[i], l);
        assert(reads_leaf(y[i], l) == reads_leaf(x[i], l));
        assert(reads_feed(x[i], l));
    }
    assert forall|i: int|
        0 <= i < y.len() && (#[trigger] y[i]).source == l.input_node implies reads_leaf(y[i], l)
        && feeds(y, l) by {
        assert(reads_leaf(y[i], l) == reads_leaf(x[i], l));
        assert(x[i].source == l.input_node);
    }
}

/// A node of the optimized graph that reads the leaf, or the output over the feed edge, is a whole
/// node: a kept node of the reference graph that does, or its copy.
proof fn lemma_word_reader(g1: OperatorGraph, cert: RewriteCert, l: LinksV, n: GraphNodeId, i: int)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        output_alone(derive(g1, cert), leaf_as_output(l)),
        words_kept(g1, cert, l),
        l.feed matches Some(f) && f.from == l.output,
        derive(g1, cert).nodes.contains_key(n),
        joins_words(g1.nodes[base_id(n)].inputs, l),
        0 <= i < derive(g1, cert).nodes[n].inputs.len(),
        derive(g1, cert).nodes[n].inputs[i].source == l.input_node || reads_feed(
            derive(g1, cert).nodes[n].inputs[i],
            l,
        ),
    ensures
        whole_node(g1, cert, n),
{
    let g2 = derive(g1, cert);
    let b = base_id(n);
    let x = g2.nodes[n];
    lemma_admissible_rewrites_ok(g1, cert);
    lemma_node_inputs(g1, cert, n);
    assert(input_ok(g1, cert, n, x, i));
    reveal(links_at_bases);
    reveal(output_alone);
    assert(base_id(l.output) == l.output && base_id(l.input_node) == l.input_node);
    if x.inputs[i].source == l.input_node && b == l.input_node {
        // The leaf would read itself.
        assert(n == l.input_node);
        assert(exists|pos: int| #[trigger] image_input(g1, b, x.inputs[i], pos));
    }
    let pos = choose|pos: int| #[trigger] image_input(g1, b, x.inputs[i], pos);
    assert(image_input(g1, b, x.inputs[i], pos));
    let ins = g1.nodes[b].inputs;
    assert(exists|k: int| 0 <= k < ins.len() && (#[trigger] ins[k]).source == l.input_node) by {
        reveal(joins_words);
        reveal(feeds);
        if x.inputs[i].source != l.input_node {
            assert(reads_feed(ins[pos], l));
        }
    }
    let k = choose|k: int| 0 <= k < ins.len() && (#[trigger] ins[k]).source == l.input_node;
    assert(g1.nodes.contains_key(b)) by {
        reveal(expand);
        reveal(expand_base);
    }
    assert(kept_or_copied(cert, b)) by {
        reveal(words_kept);
        assert(g1.nodes[b].inputs[k].source == l.input_node);
    }
    if n.sub > rewrite_sub_count(cert, b) {
        // A slice of `b`: it reads `b` alone, at its own step.
        reveal(expand);
        reveal(expand_base);
        assert(is_slice_node(g1, cert, b, n));
        assert(x == slice_node(b, slice_op_of(cert, b, n)));
        assert(x.inputs[i].source == b);
        assert(false);
    }
}

/// A node of the optimized graph takes words as its original in the reference graph does.
proof fn lemma_word_node_on_optimized_graph(
    g1: OperatorGraph,
    cert: RewriteCert,
    l: LinksV,
    n: GraphNodeId,
)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        output_alone(derive(g1, cert), l),
        output_alone(derive(g1, cert), leaf_as_output(l)),
        words_kept(g1, cert, l),
        l.feed matches Some(f) && f.from == l.output,
        derive(g1, cert).nodes.contains_key(n),
        word_node_ok(g1, l, base_id(n)),
    ensures
        word_node_ok(derive(g1, cert), l, n),
{
    let g2 = derive(g1, cert);
    let b = base_id(n);
    let y = g2.nodes[n].inputs;
    reveal(word_node_ok);
    lemma_admissible_rewrites_ok(g1, cert);
    assert(base_id(b) == b);
    assert(feed_alone(y, l)) by {
        lemma_node_inputs(g1, cert, n);
        reveal(feed_alone);
        reveal(output_alone);
        reveal(links_at_bases);
        assert forall|i: int|
            0 <= i < y.len() && looks_back(#[trigger] y[i]) && y[i].window.edge
                == l.feed->0.edge implies reads_feed(y[i], l) by {
            assert(input_ok(g1, cert, n, g2.nodes[n], i));
            // An input from inside the node's own base reads at its own step, so this one is an
            // input of the original.
            let pos = choose|pos: int| #[trigger] image_input(g1, b, y[i], pos);
            assert(image_input(g1, b, y[i], pos));
            assert(reads_feed(g1.nodes[b].inputs[pos], l));
            assert(base_id(y[i].source) == l.output);
            assert(g2.nodes.contains_key(y[i].source) && y[i].source.base == l.output.base);
        }
    }
    if exists|i: int|
        0 <= i < y.len() && ((#[trigger] y[i]).source == l.input_node || reads_feed(y[i], l)) {
        let i = choose|i: int|
            0 <= i < y.len() && ((#[trigger] y[i]).source == l.input_node || reads_feed(y[i], l));
        lemma_word_reader(g1, cert, l, n, i);
        lemma_kept_joins(g1, cert, l, n);
    } else {
        reveal(joins_words);
        reveal(feeds);
    }
}

/// The input leaf and the output are of one length on the optimized graph as on the reference
/// graph, and the stages emit the same nodes.
proof fn lemma_leaf_takes_on_optimized_graph(g1: OperatorGraph, cert: RewriteCert, l: LinksV)
    requires
        links_at_bases(l),
        leaf_takes_output(g1, l),
    ensures
        leaf_takes_output(derive(g1, cert), l),
{
    reveal(links_at_bases);
    reveal(leaf_takes_output);
    let g2 = derive(g1, cert);
    assert forall|s: StepId, p: StepId| #[trigger]
        (g2.lens)(ValueId { step: s, node: l.input_node }) == #[trigger] (g2.lens)(
            ValueId { step: p, node: l.output },
        ) by {
        assert((g1.lens)(ValueId { step: s, node: l.input_node }) == (g1.lens)(
            ValueId { step: p, node: l.output },
        ));
    }
}

/// **The feed edge**: the nodes that join a step's words are kept or copied to other ranks, so each
/// copy joins them on the optimized graph in the same order, and no other node reads them.
proof fn lemma_device_feed_on_optimized_graph(g1: OperatorGraph, cert: RewriteCert, l: LinksV)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        output_alone(derive(g1, cert), l),
        words_kept(g1, cert, l),
        stages_ok(g1, l),
        leaves_covered(g1, l),
        device_feed_ok(g1, l),
    ensures
        device_feed_ok(derive(g1, cert), l),
{
    let g2 = derive(g1, cert);
    reveal(device_feed_ok);
    if l.feed is Some {
        lemma_admissible_rewrites_ok(g1, cert);
        lemma_input_leaf_alone(g1, cert, l);
        lemma_leaf_takes_on_optimized_graph(g1, cert, l);
        assert forall|n: GraphNodeId| #[trigger] g2.nodes.contains_key(n) implies word_node_ok(
            g2,
            l,
            n,
        ) by {
            assert(g1.nodes.contains_key(base_id(n)));
            lemma_word_node_on_optimized_graph(g1, cert, l, n);
        }
        let j = l.feed->0.join;
        assert(joins_in_order(g1.nodes[j].inputs, l));
        assert(kept_or_copied(cert, j)) by {
            reveal(words_kept);
            assert(g1.nodes[j].inputs[0].source == l.input_node);
        }
        assert(operator_graph_wf(g1)) by {
            reveal(rewrites_ok);
        }
        lemma_reference_node_base(g1, j);
        assert(base_id(j) == j);
        assert(whole_node(g1, cert, j));
        lemma_whole_node(g1, cert, j);
        lemma_kept_reads(g1, cert, l, j, 0);
        lemma_kept_reads(g1, cert, l, j, 1);
        assert(g1.stages.contains_key(l.stage)) by {
            reveal(stages_ok);
        }
        lemma_stage_same(g1, cert, l.stage, j);
    }
}

/// **A node of the optimized graph that takes a word in over the feed edge has the op of the node
/// that the links name in the reference graph** (`join`): it is that node or a copy of it on
/// another rank, since the certificate keeps or copies that node, and a slice of it reads at its
/// own step alone.
pub proof fn lemma_feeding_op(g1: OperatorGraph, cert: RewriteCert, l: LinksV, n: GraphNodeId)
    requires
        links_ok(g1, l),
        words_kept(g1, cert, l),
        links_ok(derive(g1, cert), l),
        derive(g1, cert).nodes.contains_key(n),
        feeds(derive(g1, cert).nodes[n].inputs, l),
    ensures
        l.feed matches Some(f) && g1.nodes.contains_key(f.join) && derive(g1, cert).nodes[n].op
            == g1.nodes[f.join].op,
{
    reveal(links_ok);
    reveal(device_feed_ok);
    let j = l.feed->0.join;
    let x = derive(g1, cert).nodes[n];
    assert(l.feed is Some) by {
        reveal(feeds);
    }
    assert(base_id(n) == j && joins_in_order(x.inputs, l)) by {
        assert(word_node_ok(derive(g1, cert), l, n));
        reveal(word_node_ok);
    }
    assert(kept_or_copied(cert, j)) by {
        reveal(words_kept);
        assert(g1.nodes[j].inputs[0].source == l.input_node);
    }
    reveal(expand);
    reveal(expand_base);
    if !expand_base(g1, cert, j).contains_key(n) {
        assert(x == slice_node(j, slice_op_of(cert, j, n)));
        assert(x.inputs.len() == 1);
    }
}

/// **The decode rule's place, checked on the reference graph, fits the optimized graph**
/// (`request_dependencies_and_leaves_valid`'s premise): for every admissible certificate whose
/// derived graph has no copy, part, law node or slice of the rule's output, which keeps the output
/// node itself, and the nodes that take in a word when the rule has a feed edge, `links_ok` on the
/// reference graph gives `links_ok` on the optimized graph.
pub proof fn lemma_links_ok_on_optimized_graph(g1: OperatorGraph, cert: RewriteCert, l: LinksV)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        output_alone(derive(g1, cert), l),
        rewrite_of(cert, l.output) is Identity,
        words_kept(g1, cert, l),
        links_ok(g1, l),
    ensures
        links_ok(derive(g1, cert), l),
{
    reveal(links_ok);
    // The certificate keeps the output node, so its operation is the one that the model gives it.
    lemma_admissible_rewrites_ok(g1, cert);
    lemma_reference_node_in_optimized_graph(g1, cert, l.output);
    lemma_derive_fields(g1, cert);
    assert(output_computed(derive(g1, cert), l));
    assert(l.feed matches Some(f) ==> f.from == l.output) by {
        reveal(device_feed_ok);
    }
    lemma_stages_on_optimized_graph(g1, cert, l);
    lemma_windows_on_optimized_graph(g1, cert, l);
    lemma_rows_on_optimized_graph(g1, cert, l);
    lemma_aux_input_kinds_on_optimized_graph(g1, cert, l);
    lemma_leaves_on_optimized_graph(g1, cert, l);
    lemma_local_on_optimized_graph(g1, cert, l);
    lemma_weights_on_optimized_graph(g1, cert, l);
    lemma_device_feed_on_optimized_graph(g1, cert, l);
}

/// **Which nodes of the derived graph take a step's words over the feed edge**: the joining node
/// and its copies on other ranks, all of them and no other. A slice of the joining node has its
/// base too, but a higher sub, and takes no word.
pub proof fn lemma_join_copies(g1: OperatorGraph, cert: RewriteCert, l: LinksV, n: GraphNodeId)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        output_alone(derive(g1, cert), l),
        words_kept(g1, cert, l),
        links_ok(g1, l),
        l.feed is Some,
    ensures
        derive(g1, cert).nodes.contains_key(n) && feeds(derive(g1, cert).nodes[n].inputs, l)
            <==> base_id(n) == l.feed->0.join && n.sub <= rewrite_sub_count(cert, l.feed->0.join),
{
    let (g2, b, j) = (derive(g1, cert), base_id(n), l.feed->0.join);
    reveal(links_ok);
    reveal(device_feed_ok);
    lemma_admissible_rewrites_ok(g1, cert);
    lemma_input_leaf_alone(g1, cert, l);
    assert(base_id(b) == b);
    if b == j && n.sub <= rewrite_sub_count(cert, j) {
        assert(kept_or_copied(cert, j)) by {
            reveal(words_kept);
            assert(g1.nodes[j].inputs[0].source == l.input_node);
        }
        assert(whole_node(g1, cert, n));
        lemma_whole_node(g1, cert, n);
        assert(joins_words(g1.nodes[j].inputs, l) && feeds(g1.nodes[j].inputs, l)) by {
            assert(word_node_ok(g1, l, j));
            reveal(word_node_ok);
            reveal(feeds);
            assert(reads_feed(g1.nodes[j].inputs[1], l));
        }
        lemma_kept_joins(g1, cert, l, n);
    }
    if g2.nodes.contains_key(n) && feeds(g2.nodes[n].inputs, l) {
        assert(g1.nodes.contains_key(b)) by {
            reveal(expand);
            reveal(expand_base);
        }
        assert(word_node_ok(g1, l, b));
        reveal(word_node_ok);
        let i = choose|i: int|
            0 <= i < g2.nodes[n].inputs.len() && reads_feed(#[trigger] g2.nodes[n].inputs[i], l);
        assert(0 <= i < g2.nodes[n].inputs.len() && reads_feed(g2.nodes[n].inputs[i], l)) by {
            reveal(feeds);
        }
        lemma_word_reader(g1, cert, l, n, i);
        lemma_kept_joins(g1, cert, l, n);
    }
}

// ---------------------------------------------------------------- No partition slices the rule's
// output
/// Why a decode row is refused here: a partition reads the rule's output through a slice.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_OUTPUT_SLICED: &'static str = "a partition slices the rule's output node";

/// Why a decode row is refused here: a partition reads the rule's output, and its part list or the
/// partition table is not in canonical form.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_OUTPUT_READER_NONCANONICAL: &'static str =
    "a partition that reads the rule's output is not in canonical form";

/// No partitioned node reads the rule's output through a slice. (Its parts would read a slice node
/// of the output, and a window on the output would no longer read the output itself.)
#[verifier::opaque]
pub open spec fn output_unsliced(g1: OperatorGraph, cert: RewriteCert, l: LinksV) -> bool {
    forall|c: GraphNodeId, i: int|
        #![trigger partition_ops_of(g1, cert, c), g1.nodes[c].inputs[i]]
        partition_ops_of(g1, cert, c) is Some && g1.nodes.contains_key(c) && 0 <= i
            < g1.nodes[c].inputs.len() && g1.nodes[c].inputs[i].source == l.output ==> !sliced(
            partition_ops_of(g1, cert, c)->Some_0,
            i,
        )
}

/// A partitioned reference-graph node's operators are the parts table's row for its key, and its
/// inputs are the data's.
proof fn lemma_ops_of_data(g: GraphData, cert: Seq<RewriteData>, cb: nat)
    requires
        cb < g.nodes@.len(),
        cb < cert.len(),
        cert[cb as int] is Partition,
    ensures
        partition_ops_of(g.den(), cert_den(cert), nid(cb, 0)) == find(
            partition_table(g.parts@),
            (
                OpId(g.nodes@[cb as int].op as nat),
                cert[cb as int]->Partition_axis.den(),
                cert[cb as int]->Partition_extent as nat,
                parts_den(cert[cb as int]->Partition_parts@),
            ),
            partition_table(g.parts@).len(),
        ),
        g.den().nodes.contains_key(nid(cb, 0)),
        g.den().nodes[nid(cb, 0)] == g.nodes@[cb as int].den(),
{
    reveal(GraphData::den);
    reveal(laws_den);
    lemma_rewrite_of_data(cert, cb);
    assert(partition_table(g.parts@) =~= g.parts@.map_values(|p: PartUseData| (p.key(), p.den())));
}

/// Node `c`'s inputs that read the output are not sliced, by the operators `partition_ops_of` gives
/// it.
#[verifier::opaque]
pub open spec fn unsliced_at(
    g1: OperatorGraph,
    cert: RewriteCert,
    l: LinksV,
    c: GraphNodeId,
) -> bool {
    forall|i: int|
        #![trigger g1.nodes[c].inputs[i]]
        partition_ops_of(g1, cert, c) is Some && g1.nodes.contains_key(c) && 0 <= i
            < g1.nodes[c].inputs.len() && g1.nodes[c].inputs[i].source == l.output ==> !sliced(
            partition_ops_of(g1, cert, c)->Some_0,
            i,
        )
}

/// `output_unsliced`, or its cause. One pass over the certificate; the parts table is scanned for
/// each partitioned node that reads the output.
pub fn check_output_unsliced(d: &DeploymentData, l: &Links, steps: &mut u64) -> (r: Result<
    (),
    &'static str,
>)
    ensures
        r is Ok ==> output_unsliced(d.reference_graph.den(), cert_den(d.cert@), l@),
{
    let ghost (g1, c1) = (d.reference_graph.den(), cert_den(d.cert@));
    let g = &d.reference_graph;
    let cert = &d.cert;
    let ob = l.output.0;
    let ptab_ok = check_partition_table_canonical(g.parts.as_slice(), steps);
    let n = if cert.len() < g.nodes.len() {
        cert.len()
    } else {
        g.nodes.len()
    };
    let mut cb: usize = 0;
    while cb < n
        invariant
            n <= cert@.len() && n <= g.nodes@.len(),
            cb <= n,
            g1 == d.reference_graph.den() && c1 == cert_den(d.cert@),
            *g == d.reference_graph && *cert == d.cert,
            l@.output == reference_node_id(ob),
            ptab_ok ==> partition_table_canonical(g.parts@),
            forall|x: nat| x < cb ==> #[trigger] unsliced_at(g1, c1, l@, nid(x, 0)),
        decreases n - cb,
    {
        let ghost c = nid(cb as nat, 0);
        if let RewriteData::Partition { axis, extent, parts } = &cert[cb] {
            let node = &g.nodes[cb];
            proof {
                lemma_ops_of_data(*g, cert@, cb as nat);
            }
            let mut reads = false;
            let mut i: usize = 0;
            while i < node.inputs.len()
                invariant
                    i <= node.inputs@.len(),
                    !reads ==> forall|j: int|
                        0 <= j < i ==> !(#[trigger] node.inputs@[j].source.base.0 == ob
                            && node.inputs@[j].source.sub == 0),
                decreases node.inputs@.len() - i,
            {
                if node.inputs[i].source.base.0 == ob && node.inputs[i].source.sub == 0 {
                    reads = true;
                }
                i += 1;
            }
            if reads {
                if !ptab_ok || !check_parts_canonical(parts.as_slice(), *extent, steps) {
                    return Err(CAUSE_OUTPUT_READER_NONCANONICAL);
                }
                if let Some(h) = part_lookup(
                    g.parts.as_slice(),
                    node.op,
                    axis,
                    *extent,
                    parts.as_slice(),
                    steps,
                ) {
                    let po = &g.parts[h];
                    let mut i: usize = 0;
                    while i < node.inputs.len()
                        invariant
                            i <= node.inputs@.len(),
                            *po == g.parts@[h as int],
                            forall|j: int|
                                0 <= j < i && #[trigger] node.inputs@[j].source.base.0 == ob
                                    && node.inputs@[j].source.sub == 0 ==> !(j < po.in_slices@.len()
                                    && po.in_slices@[j] is Some),
                        decreases node.inputs@.len() - i,
                    {
                        if node.inputs[i].source.base.0 == ob && node.inputs[i].source.sub == 0 && i
                            < po.in_slices.len() && po.in_slices[i].is_some() {
                            return Err(CAUSE_OUTPUT_SLICED);
                        }
                        i += 1;
                    }
                    proof {
                        assert forall|j: int|
                            #![trigger g1.nodes[c].inputs[j]]
                            partition_ops_of(g1, c1, c) is Some && g1.nodes.contains_key(c) && 0
                                <= j < g1.nodes[c].inputs.len() && g1.nodes[c].inputs[j].source
                                == l@.output implies !sliced(
                            partition_ops_of(g1, c1, c)->Some_0,
                            j,
                        ) by {
                            assert(g1.nodes[c].inputs[j] == node.inputs@[j].den());
                            assert(node.inputs@[j].source.base.0 == ob && node.inputs@[j].source.sub
                                == 0);
                            assert(partition_ops_of(g1, c1, c) == Some(po.den()));
                        }
                    }
                } else {
                    proof {
                        assert(partition_ops_of(g1, c1, c) is None);
                    }
                }
            } else {
                proof {
                    assert forall|j: int|
                        #![trigger g1.nodes[c].inputs[j]]
                        partition_ops_of(g1, c1, c) is Some && g1.nodes.contains_key(c) && 0 <= j
                            < g1.nodes[c].inputs.len() && g1.nodes[c].inputs[j].source
                            == l@.output implies !sliced(
                        partition_ops_of(g1, c1, c)->Some_0,
                        j,
                    ) by {
                        assert(g1.nodes[c].inputs[j] == node.inputs@[j].den());
                    }
                }
            }
            assert(unsliced_at(g1, c1, l@, c)) by {
                reveal(unsliced_at);
            }
        } else {
            proof {
                lemma_rewrite_of_data(cert@, cb as nat);
                assert(partition_ops_of(g1, c1, c) is None);
                assert(unsliced_at(g1, c1, l@, c)) by {
                    reveal(unsliced_at);
                }
            }
        }
        cb += 1;
    }
    proof {
        reveal(output_unsliced);
        assert forall|c: GraphNodeId, i: int|
            #![trigger partition_ops_of(g1, c1, c), g1.nodes[c].inputs[i]]
            partition_ops_of(g1, c1, c) is Some && g1.nodes.contains_key(c) && 0 <= i
                < g1.nodes[c].inputs.len() && g1.nodes[c].inputs[i].source
                == l@.output implies !sliced(partition_ops_of(g1, c1, c)->Some_0, i) by {
            reveal(GraphData::den);
            lemma_rewrite_of_data(cert@, c.base);
            assert(c == nid(c.base, 0));
            assert(c.base < n);
            assert(unsliced_at(g1, c1, l@, nid(c.base, 0)));
            reveal(unsliced_at);
        }
    }
    Ok(())
}

/// **The output is alone in the optimized graph** when the certificate keeps it and no partition
/// slices it.
pub proof fn lemma_output_alone(g1: OperatorGraph, cert: RewriteCert, l: LinksV)
    requires
        admissible_data(g1, cert),
        links_at_bases(l),
        rewrite_of(cert, l.output) is Identity,
        output_unsliced(g1, cert, l),
    ensures
        output_alone(derive(g1, cert), l),
{
    reveal(links_at_bases);
    reveal(output_alone);
    reveal(output_unsliced);
    reveal(expand);
    reveal(expand_base);
    let o = l.output;
    assert(base_id(o) == o);
    assert forall|m: GraphNodeId| #[trigger]
        derive(g1, cert).nodes.contains_key(m) && m.base == o.base implies m == o by {
        assert(base_id(m) == o);
        if !expand_base(g1, cert, o).contains_key(m) {
            assert(is_slice_node(g1, cert, o, m));
            let s = slice_op_of(cert, o, m);
            let (c, i, k) = choose|c: GraphNodeId, i: int, k: int| #[trigger]
                slice_use(g1, cert, c, i, k, o, s);
            assert(g1.nodes[c].inputs[i].source == o);
            assert(!sliced(partition_ops_of(g1, cert, c)->Some_0, i));
        }
    }
}

} // verus!
