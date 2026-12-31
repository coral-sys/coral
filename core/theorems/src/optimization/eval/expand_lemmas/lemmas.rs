//! What every consumer of `derive` needs:
//! - `lemma_image_base`, `lemma_reference_node_kept`: every optimized-graph node has a
//!   reference-graph image (its base), and every reference-graph node is an optimized-graph node in
//!   the same stages.
//! - `lemma_derive_fields`: the optimized graph's kinds, laws, stage ids and outputs are the
//!   reference graph's; its lengths are the reference graph's on sub-0 ids and `added_len`
//!   elsewhere.
//! - `lemma_derive_identity`: an all-`Identity` certificate gives the reference graph's nodes,
//!   stages, kinds, laws and outputs back, and the reference graph's lengths on sub-0 ids (the only
//!   ones the reference graph's lengths cover).
//! - `lemma_classify`: each optimized-graph node is a full copy, a part, the combine at sub 0, a
//!   law node, or a slice of its base that a consumer reads, with its wiring (`lemma_rewire`,
//!   `lemma_read_of`, `lemma_read_in_derive`).
//!
//! That the optimized graph keeps the graph shape (`operator_graph_shape_ok(derive(g1, cert))`, a
//! clause of `admissible_data`) is `lemma_derive_dag_shape`, in `dag`.
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// A law that applies at `n` keeps `n` among its nodes (so `n` holds its full value in the
/// optimized graph). Part of `laws_wf`.
pub open spec fn law_keeps_self(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId) -> bool {
    match rewrite_of(cert, n) {
        Rewrite::ProvedLaw { law, .. } => match (g1.laws.apply)(law, g1.nodes, n) {
            Some(r) => r.0.contains_key(n),
            None => true,
        },
        _ => true,
    }
}

/// The data facts the expand lemmas read (part of `admissible_data`): the reference graph is well
/// formed, every rewrite is on a reference-graph node and passes its check (a partitioned op is
/// never a leaf, a law adds no more nodes than its rewrite says).
pub open spec fn rewrites_ok(g1: OperatorGraph, cert: RewriteCert) -> bool {
    &&& operator_graph_wf(g1)
    &&& forall|n: GraphNodeId| #[trigger]
        cert.rewrites.contains_key(n) ==> g1.nodes.contains_key(n) && n.sub == 0 && rewrite_ok(
            g1,
            n,
            cert.rewrites[n],
        )
}

/// `admissible_data` gives `rewrites_ok`.
pub proof fn lemma_admissible_rewrites_ok(g1: OperatorGraph, cert: RewriteCert)
    requires
        admissible_data(g1, cert),
    ensures
        rewrites_ok(g1, cert),
{
}

/// Every rewrite of `cert` is `Identity`.
pub open spec fn identity_cert(cert: RewriteCert) -> bool {
    forall|n: GraphNodeId| #[trigger] cert.rewrites.contains_key(n) ==> cert.rewrites[n] is Identity
}

// ---------------------------------------------------------------- Access to derive and expand
/// An optimized-graph node of `derive` is a node of its base's expansion, with that value.
pub proof fn lemma_derive_node(g1: OperatorGraph, cert: RewriteCert, m: GraphNodeId)
    ensures
        derive(g1, cert).nodes.contains_key(m) == (g1.nodes.contains_key(base_id(m)) && expand(
            g1,
            cert,
            base_id(m),
        ).contains_key(m)),
        derive(g1, cert).nodes.contains_key(m) ==> derive(g1, cert).nodes[m] == expand(
            g1,
            cert,
            base_id(m),
        )[m],
{
}

/// The optimized graph keeps the reference graph's kinds, laws, stage ids and outputs; a stage of
/// the optimized graph instantiates the optimized-graph nodes whose base its reference-graph stage
/// instantiates; a value's length is the reference graph's on a sub-0 node and `added_len` on a
/// node `derive` adds.
pub proof fn lemma_derive_fields(g1: OperatorGraph, cert: RewriteCert)
    ensures
        derive(g1, cert).kinds == g1.kinds,
        derive(g1, cert).laws == g1.laws,
        derive(g1, cert).outputs == g1.outputs,
        derive(g1, cert).padding == g1.padding,
        forall|s: StageId| #[trigger]
            derive(g1, cert).stages.contains_key(s) == g1.stages.contains_key(s),
        forall|s: StageId, m: GraphNodeId|
            g1.stages.contains_key(s) ==> (#[trigger] derive(g1, cert).stages[s].contains(m) == (
            g1.stages[s].contains(base_id(m)) && derive(g1, cert).nodes.contains_key(m))),
        forall|id: ValueId| #[trigger]
            (derive(g1, cert).lens)(id) == if id.node.sub == 0 {
                (g1.lens)(id)
            } else {
                added_len(g1, cert, id)
            },
{
}

/// The nodes of `n`'s own rewrite: their keys and values.
pub proof fn lemma_expand_cases(
    g1: OperatorGraph,
    cert: RewriteCert,
    n: GraphNodeId,
    m: GraphNodeId,
)
    ensures
        ({
            let node = g1.nodes[n];
            let e = expand_base(g1, cert, n);
            let rw = rewrite_of(cert, n);
            let id_case = e.contains_key(m) == (m == n) && (m == n ==> e[m] == rewire(
                cert,
                n,
                n,
                node,
            ));
            &&& rw is Identity ==> id_case
            &&& rw is Replicate ==> (e.contains_key(m) == (m.base == n.base && m.sub
                <= rw->Replicate_copies) && (e.contains_key(m) ==> e[m] == rewire(
                cert,
                n,
                m,
                node,
            )))
            &&& rw is Partition ==> {
                let parts = rw->Partition_parts;
                let po = part_ops(g1, n, rw->Partition_axis, rw->Partition_extent, parts);
                &&& po is None ==> id_case
                &&& po is Some ==> {
                    &&& e.contains_key(m) == (m.base == n.base && m.sub <= parts.len())
                    &&& (e.contains_key(m) && m.sub == 0) ==> e[m] == combine_node(
                        n.base,
                        po->Some_0.combine,
                        parts.len(),
                    )
                    &&& (e.contains_key(m) && m.sub > 0) ==> e[m] == part_node(
                        g1,
                        cert,
                        n,
                        po->Some_0,
                        (m.sub - 1) as nat,
                    )
                }
            }
            &&& rw is ProvedLaw ==> {
                let r = (g1.laws.apply)(rw->ProvedLaw_law, g1.nodes, n);
                &&& r is Some ==> e == r->Some_0.0
                &&& r is None ==> id_case
            }
        }),
{
    reveal(expand_base);
}

/// The expansion of `n` is its own rewrite's nodes, then its slices.
pub proof fn lemma_expand(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId, m: GraphNodeId)
    ensures
        expand(g1, cert, n).contains_key(m) == (expand_base(g1, cert, n).contains_key(m)
            || is_slice_node(g1, cert, n, m)),
        expand_base(g1, cert, n).contains_key(m) ==> expand(g1, cert, n)[m] == expand_base(
            g1,
            cert,
            n,
        )[m],
        !expand_base(g1, cert, n).contains_key(m) && is_slice_node(g1, cert, n, m) ==> expand(
            g1,
            cert,
            n,
        )[m] == slice_node(n, slice_op_of(cert, n, m)),
{
    reveal(expand);
}

/// A node of the law applied at `n` has `n`'s base and a sub up to `rewrite_sub_count`.
pub proof fn lemma_law_subs(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId, m: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        law_of(g1, cert, n) is Some,
        law_of(g1, cert, n)->Some_0.0.contains_key(m),
    ensures
        m.base == n.base,
        m.sub <= rewrite_sub_count(cert, n),
{
    assert(cert.rewrites.contains_key(n));
    assert(rewrite_ok(g1, n, cert.rewrites[n]));
}

/// A rewrite adds nodes of `n`'s base at subs up to `rewrite_sub_count` only, so no slice id
/// collides with them.
pub proof fn lemma_base_subs(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId, m: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        n.sub == 0,
        expand_base(g1, cert, n).contains_key(m),
    ensures
        m.base == n.base,
        m.sub <= rewrite_sub_count(cert, n),
{
    lemma_expand_cases(g1, cert, n, m);
    if law_of(g1, cert, n) is Some {
        lemma_law_subs(g1, cert, n, m);
    }
}

/// Past `b`'s own subs a length is `expand_len`'s: a law has length rules for its own nodes only.
pub proof fn lemma_slice_sub_len(g1: OperatorGraph, cert: RewriteCert, id: ValueId)
    requires
        rewrites_ok(g1, cert),
        id.node.sub > rewrite_sub_count(cert, base_id(id.node)),
    ensures
        added_len(g1, cert, id) == expand_len(g1, cert, id),
{
    let b = base_id(id.node);
    if law_of(g1, cert, b) is Some {
        assert(cert.rewrites.contains_key(b));
        assert(rewrite_ok(g1, b, cert.rewrites[b]));
        let r = law_of(g1, cert, b)->Some_0;
        assert(!r.1.contains_key(id.node)) by {
            if r.1.contains_key(id.node) {
                assert(r.0.contains_key(id.node));
            }
        }
    }
}

/// The expansion of a reference-graph id `n` (sub 0) contains `n` (given a law keeps its own node).
pub proof fn lemma_expand_has_self(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId)
    requires
        n.sub == 0,
        law_keeps_self(g1, cert, n),
    ensures
        expand(g1, cert, n).contains_key(n),
        expand_base(g1, cert, n).contains_key(n),
        expand(g1, cert, n)[n] == expand_base(g1, cert, n)[n],
{
    lemma_expand_cases(g1, cert, n, n);
    lemma_expand(g1, cert, n, n);
}

// ---------------------------------------------------------------- Wiring
/// A rewired node keeps the op, the input count and every window; input `i` reads `read_of` of its
/// reference-graph source.
pub proof fn lemma_rewire(cert: RewriteCert, c: GraphNodeId, me: GraphNodeId, node: GraphNode)
    ensures
        rewire(cert, c, me, node).op == node.op,
        rewire(cert, c, me, node).inputs.len() == node.inputs.len(),
        forall|i: int|
            0 <= i < node.inputs.len() ==> #[trigger] rewire(cert, c, me, node).inputs[i] == (
            Input {
                source: read_of(cert, c, me, i as nat, node.inputs[i].source),
                window: node.inputs[i].window,
            }),
{
}

/// The node an input reads has its reference-graph source's base: the source's full value (sub 0),
/// or one of its copies (subs `1..=copies`) when the source is replicated.
pub proof fn lemma_read_of(
    cert: RewriteCert,
    c: GraphNodeId,
    me: GraphNodeId,
    i: nat,
    s: GraphNodeId,
)
    ensures
        base_id(read_of(cert, c, me, i, s)) == base_id(s),
        read_of(cert, c, me, i, s).sub == 0 || (rewrite_of(cert, base_id(s)) is Replicate && 1
            <= read_of(cert, c, me, i, s).sub <= rewrite_of(cert, base_id(s))->Replicate_copies),
        !(rewrite_of(cert, base_id(s)) is Replicate) ==> read_of(cert, c, me, i, s) == base_id(s),
{
}

/// The node an input reads is an optimized-graph node, when its reference-graph source is a
/// reference-graph node with sub 0.
pub proof fn lemma_read_in_derive(
    g1: OperatorGraph,
    cert: RewriteCert,
    c: GraphNodeId,
    me: GraphNodeId,
    i: nat,
    s: GraphNodeId,
)
    requires
        g1.nodes.contains_key(s),
        s.sub == 0,
        law_keeps_self(g1, cert, s),
    ensures
        derive(g1, cert).nodes.contains_key(read_of(cert, c, me, i, s)),
{
    let r = read_of(cert, c, me, i, s);
    lemma_read_of(cert, c, me, i, s);
    assert(base_id(s) == s);
    lemma_derive_node(g1, cert, r);
    lemma_expand_cases(g1, cert, s, r);
    lemma_expand(g1, cert, s, r);
    if r.sub == 0 {
        assert(r == s);
        lemma_expand_has_self(g1, cert, s);
    }
}

// ---------------------------------------------------------------- Images
/// Every optimized-graph node's base is a reference-graph node.
pub proof fn lemma_image_base(g1: OperatorGraph, cert: RewriteCert, m: GraphNodeId)
    requires
        derive(g1, cert).nodes.contains_key(m),
    ensures
        g1.nodes.contains_key(base_id(m)),
{
    lemma_derive_node(g1, cert, m);
}

/// Every reference-graph node is an optimized-graph node (holding its full value), in every stage
/// that instantiates it.
pub proof fn lemma_reference_node_kept(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId)
    requires
        g1.nodes.contains_key(n),
        n.sub == 0,
        law_keeps_self(g1, cert, n),
    ensures
        derive(g1, cert).nodes.contains_key(n),
        forall|s: StageId|
            g1.stages.contains_key(s) && #[trigger] g1.stages[s].contains(n) ==> derive(
                g1,
                cert,
            ).stages[s].contains(n),
{
    assert(base_id(n) == n);
    lemma_expand_has_self(g1, cert, n);
    lemma_derive_node(g1, cert, n);
    lemma_derive_fields(g1, cert);
}

// ---------------------------------------------------------------- Classification
/// What each optimized-graph node is. A node at or below its base's own subs is its rewrite's:
/// `Identity`, the node itself rewired; `Replicate`, the node or a copy (sub `<= copies`), rewired
/// as that copy; `Partition` (operators `po`), the combine at sub 0 and part `k` (op `po.parts[k]`)
/// at sub `k + 1`; `ProvedLaw`, the law's node. A `Partition` or `ProvedLaw` whose environment
/// gives nothing leaves the node rewired, as `Identity` (an admissible certificate never has that).
/// A node past its base's own subs is a slice of the base that some consumer reads: op
/// `slice_op_of`, one input, the base's full value at the current step.
pub proof fn lemma_classify(g1: OperatorGraph, cert: RewriteCert, m: GraphNodeId)
    requires
        rewrites_ok(g1, cert),
        derive(g1, cert).nodes.contains_key(m),
    ensures
        ({
            let b = base_id(m);
            let x = derive(g1, cert).nodes[m];
            let node = g1.nodes[b];
            let rw = rewrite_of(cert, b);
            let as_identity = m == b && x == rewire(cert, b, b, node);
            let own = m.sub <= rewrite_sub_count(cert, b);
            &&& g1.nodes.contains_key(b)
            &&& own ==> {
                &&& rw is Identity ==> as_identity
                &&& rw is Replicate ==> m.sub <= rw->Replicate_copies && x == rewire(
                    cert,
                    b,
                    m,
                    node,
                )
                &&& rw is Partition ==> {
                    let parts = rw->Partition_parts;
                    let po = part_ops(g1, b, rw->Partition_axis, rw->Partition_extent, parts);
                    &&& po is None ==> as_identity
                    &&& po is Some ==> {
                        &&& m.sub <= parts.len()
                        &&& m.sub == 0 ==> x == combine_node(
                            b.base,
                            po->Some_0.combine,
                            parts.len(),
                        )
                        &&& m.sub > 0 ==> x == part_node(
                            g1,
                            cert,
                            b,
                            po->Some_0,
                            (m.sub - 1) as nat,
                        )
                    }
                }
                &&& rw is ProvedLaw ==> {
                    let r = (g1.laws.apply)(rw->ProvedLaw_law, g1.nodes, b);
                    &&& r is Some ==> r->Some_0.0.contains_key(m) && x == r->Some_0.0[m]
                    &&& r is None ==> as_identity
                }
            }
            &&& !own ==> is_slice_node(g1, cert, b, m) && x == slice_node(
                b,
                slice_op_of(cert, b, m),
            )
        }),
{
    let b = base_id(m);
    lemma_derive_node(g1, cert, m);
    lemma_expand_cases(g1, cert, b, m);
    lemma_expand(g1, cert, b, m);
    assert(m.base == b.base);
    if expand_base(g1, cert, b).contains_key(m) {
        lemma_base_subs(g1, cert, b, m);
    }
}

// ---------------------------------------------------------------- Identity
/// Under an all-`Identity` certificate a well-formed reference-graph node rewires to itself: every
/// source is a sub-0 reference-graph node and nothing is replicated.
proof fn lemma_rewire_identity(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId)
    requires
        operator_graph_wf(g1),
        identity_cert(cert),
        g1.nodes.contains_key(n),
    ensures
        rewire(cert, n, n, g1.nodes[n]) == g1.nodes[n],
{
    let node = g1.nodes[n];
    let x = rewire(cert, n, n, node);
    assert(operator_graph_nodes_ok(g1));
    lemma_rewire(cert, n, n, node);
    assert forall|i: int| 0 <= i < node.inputs.len() implies x.inputs[i] == node.inputs[i] by {
        let s = node.inputs[i].source;
        assert(g1.nodes.contains_key(s));
        assert(s.sub == 0);
        assert(!(rewrite_of(cert, base_id(s)) is Replicate)) by {
            if cert.rewrites.contains_key(base_id(s)) {
                assert(cert.rewrites[base_id(s)] is Identity);
            }
        }
        lemma_read_of(cert, n, n, i as nat, s);
        assert(base_id(s) == s);
    }
    assert(x.inputs =~= node.inputs);
}

/// Under an all-`Identity` certificate nothing is partitioned, so no consumer reads a slice.
proof fn lemma_identity_no_slices(g1: OperatorGraph, cert: RewriteCert, s: GraphNodeId, o: OpId)
    requires
        identity_cert(cert),
    ensures
        !slice_wanted(g1, cert, s, o),
{
    assert forall|c: GraphNodeId, i: int, k: int|
        !#[trigger] slice_use(g1, cert, c, i, k, s, o) by {
        if cert.rewrites.contains_key(c) {
            assert(cert.rewrites[c] is Identity);
        }
        assert(partition_ops_of(g1, cert, c) is None);
    }
}

/// An all-`Identity` certificate gives the reference graph back: the same nodes, stages, kinds,
/// laws and outputs, and the reference graph's lengths on every sub-0 id. The optimized graph's
/// lengths on other ids come from `added_len`; the reference graph's lengths do not cover them.
pub proof fn lemma_derive_identity(g1: OperatorGraph, cert: RewriteCert)
    requires
        operator_graph_wf(g1),
        identity_cert(cert),
    ensures
        derive(g1, cert).nodes == g1.nodes,
        derive(g1, cert).stages == g1.stages,
        derive(g1, cert).kinds == g1.kinds,
        derive(g1, cert).laws == g1.laws,
        derive(g1, cert).outputs == g1.outputs,
        forall|id: ValueId|
            id.node.sub == 0 ==> #[trigger] (derive(g1, cert).lens)(id) == (g1.lens)(id),
{
    let d = derive(g1, cert);
    lemma_derive_fields(g1, cert);
    assert forall|m: GraphNodeId| #[trigger]
        d.nodes.contains_key(m) == g1.nodes.contains_key(m) by {
        let b = base_id(m);
        lemma_derive_node(g1, cert, m);
        assert(rewrite_of(cert, b) is Identity) by {
            if cert.rewrites.contains_key(b) {
                assert(cert.rewrites[b] is Identity);
            }
        }
        lemma_expand_cases(g1, cert, b, m);
        lemma_expand(g1, cert, b, m);
        lemma_identity_no_slices(g1, cert, b, slice_op_of(cert, b, m));
        if g1.nodes.contains_key(m) {
            assert(m.sub == 0);
            assert(b == m);
        }
    }
    assert forall|m: GraphNodeId| #[trigger] d.nodes.contains_key(m) implies d.nodes[m]
        == g1.nodes[m] by {
        lemma_derive_node(g1, cert, m);
        assert(m.sub == 0);
        assert(base_id(m) == m);
        assert(rewrite_of(cert, m) is Identity) by {
            if cert.rewrites.contains_key(m) {
                assert(cert.rewrites[m] is Identity);
            }
        }
        lemma_expand_cases(g1, cert, m, m);
        lemma_expand(g1, cert, m, m);
        lemma_rewire_identity(g1, cert, m);
    }
    assert(d.nodes =~= g1.nodes);
    assert(operator_graph_nodes_ok(g1));
    assert forall|s: StageId| #[trigger] d.stages.contains_key(s) implies d.stages[s]
        == g1.stages[s] by {
        assert forall|m: GraphNodeId| #[trigger]
            d.stages[s].contains(m) == g1.stages[s].contains(m) by {
            if g1.stages[s].contains(m) {
                assert(g1.nodes.contains_key(m));
                assert(m.sub == 0);
                assert(base_id(m) == m);
            }
            if d.stages[s].contains(m) {
                assert(d.nodes.contains_key(m));
                assert(m.sub == 0);
                assert(base_id(m) == m);
            }
        }
        assert(d.stages[s] =~= g1.stages[s]);
    }
    assert(d.stages =~= g1.stages);
}

} // verus!
