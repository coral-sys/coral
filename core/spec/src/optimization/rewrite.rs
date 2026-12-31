//! The checked rewrites of a graph: certificates, `derive` and `expand`.
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use crate::model::graph::{
    DepWindow, EdgeId, GraphNode, Input, OpId, OperatorGraph, PartitionOps, StageId, ValueId,
    base_id,
};
use crate::model::graph::GraphNodeId;
pub use variants::{Pick, Rewrite};

verus! {

// ---------------------------------------------------------------- Rewrite certificates and derive
/// The index space a partition splits: output columns, the reduction (summation) index, or the
/// expert index.
pub enum PartitionAxis {
    /// The output columns.
    Output,
    /// The summation index (each part yields a partial sum).
    Reduction,
    /// The expert index of a mixture-of-experts layer.
    Expert,
}

/// One consumer edge: input `input` of node `consumer`.
pub struct ConsumerUse {
    /// The consuming node.
    pub consumer: GraphNodeId,
    /// The index of the consumer's input.
    pub input: nat,
}

/// The untrusted optimizer's certificate: one rewrite per reference-graph node.
pub struct RewriteCert {
    /// The rewrite of each reference-graph node; a node with no entry is unchanged.
    pub rewrites: IMap<GraphNodeId, Rewrite>,
}

/// The rewrite the certificate gives node `n`; `Identity` when it lists none.
pub open spec fn rewrite_of(cert: RewriteCert, n: GraphNodeId) -> Rewrite {
    if cert.rewrites.contains_key(n) {
        cert.rewrites[n]
    } else {
        Rewrite::Identity
    }
}

// ---------------------------------------------------------------- expand and expand_len
//
// `expand(g1, cert, n)` is the set of optimized-graph nodes that reference-graph node `n` (sub 0)
// becomes. Every node it returns has base `n.base`, and `n` itself always holds `n`'s full value,
// so the image of a reference-graph node is the same id. Sub ids are fixed so consumers can name
// them. First the nodes of `n`'s own rewrite (`expand_base`):
// - `Identity`: `n` only.
// - `Replicate { copies, uses }`: `n` and copies at subs `1..=copies`, all with `n`'s op and
//   wiring; copy `j` (a value of `uses`) is sub `j + 1`.
// - `Partition { axis, extent, parts }` with `po = laws.partition(op, axis, extent, parts)`,
//   `P = parts.len()`: part `k` at sub `1 + k` with op `po.parts[k]`; `n` (sub 0) is the combine
//   (op `po.combine`), reading the `P` parts at the current step. A leaf is never partitioned
//   (`rewrite_ok`); its shards are its consumers' slice nodes.
// - `ProvedLaw { law, added }`: the law environment's nodes (`apply(law, g1.nodes, n).0`) when the
//   law applies (taken as given, not rewired; the ones it adds at subs `1..=added`), else
//   `Identity`'s. Their lengths come from the law's length rules (`added_len`).
//
// Then the slices of `n` that consumers read, whatever `n`'s rewrite:
// slice op `o` of `n` is the node at sub `rewrite_sub_count(n) + 1 + o.0` (`rewrite_sub_count`:
// copies, parts, a law's added nodes, or 0), with op `o` and one input, `n`'s full value at the
// current step. It exists when some partitioned consumer reads `n` at an input whose `in_slices`
// names `o` and that input is not chained. A slice lives at its source's base, so `derive`'s stage
// rule puts a weight's slice in the load step and an activation's slice in its serving step;
// consumers wanting the same slice share it.
//
// Wiring. A part `k` of a partitioned consumer reads its input `i`: when `in_slices[i]` is
// `Some(ops)`, part `k` of the producer if the producer is partitioned with
// `out_slices == in_slices[i]` (chaining), else the slice node `ops[k]` of the source; otherwise
// (and for every other node) `read_of`: a replicated source's copy that `uses` assigns to the
// reading optimized-graph node's own id first, then to the reference-graph edge, each only when it
// names an existing copy (`< copies`), else the source's full value. Every input keeps its
// reference-graph window.
/// The node id with these two parts.
pub open spec fn nid(base: nat, sub: nat) -> GraphNodeId {
    GraphNodeId { base, sub }
}

/// The current step only (ancestor distance 0), on any edge.
pub open spec fn now() -> DepWindow {
    DepWindow { edge: EdgeId(0), lo: 0, hi: Some(1), pick: Pick::Each }
}

/// The op is a leaf: its value comes from the client or is a weight.
pub open spec fn is_leaf(g1: OperatorGraph, op: OpId) -> bool {
    g1.kinds.contains_key(op) && (g1.kinds[op] is ClientInput || g1.kinds[op] is Weight)
}

/// The optimized-graph node that input `i` of optimized-graph node `me` (derived from
/// reference-graph consumer `c`) reads, for the reference graph source `s`.
pub open spec fn read_of(
    cert: RewriteCert,
    c: GraphNodeId,
    me: GraphNodeId,
    i: nat,
    s: GraphNodeId,
) -> GraphNodeId {
    match rewrite_of(cert, base_id(s)) {
        Rewrite::Replicate { copies, uses } => {
            let own = ConsumerUse { consumer: me, input: i };
            let edge = ConsumerUse { consumer: c, input: i };
            if uses.contains_key(own) && uses[own] < copies {
                nid(s.base, uses[own] + 1)
            } else if uses.contains_key(edge) && uses[edge] < copies {
                nid(s.base, uses[edge] + 1)
            } else {
                base_id(s)
            }
        },
        _ => base_id(s),
    }
}

/// Reference-graph node `node` (id `c`) as optimized-graph node `me`: the same op and windows, each
/// input wired by `read_of`.
pub open spec fn rewire(
    cert: RewriteCert,
    c: GraphNodeId,
    me: GraphNodeId,
    node: GraphNode,
) -> GraphNode {
    GraphNode {
        op: node.op,
        inputs: node.inputs.map(
            |i: int, inp: Input|
                Input { source: read_of(cert, c, me, i as nat, inp.source), window: inp.window },
        ),
    }
}

/// The partition operators of reference-graph node `n` under rewrite
/// `Partition { axis, extent, parts }`.
pub open spec fn part_ops(
    g1: OperatorGraph,
    n: GraphNodeId,
    axis: PartitionAxis,
    extent: nat,
    parts: Seq<ISet<nat>>,
) -> Option<PartitionOps> {
    (g1.laws.partition)(g1.nodes[n].op, axis, extent, parts)
}

/// The partition operators of reference-graph node `n` under its own rewrite, when that is a
/// `Partition` for which the law environment has operators.
pub open spec fn partition_ops_of(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId) -> Option<
    PartitionOps,
> {
    match rewrite_of(cert, n) {
        Rewrite::Partition { axis, extent, parts } => part_ops(g1, n, axis, extent, parts),
        _ => None,
    }
}

/// The subs `n`'s own rewrite uses past sub 0: its copies, its parts, the nodes a law adds, or
/// none. The one place that says where a rewrite's own nodes end and the slices begin.
pub open spec fn rewrite_sub_count(cert: RewriteCert, n: GraphNodeId) -> nat {
    match rewrite_of(cert, n) {
        Rewrite::Replicate { copies, .. } => copies,
        Rewrite::Partition { parts, .. } => parts.len(),
        Rewrite::ProvedLaw { added, .. } => added,
        Rewrite::Identity => 0,
    }
}

/// The id of slice op `o` of reference-graph node `s`.
pub open spec fn slice_id(cert: RewriteCert, s: GraphNodeId, o: OpId) -> GraphNodeId {
    nid(s.base, rewrite_sub_count(cert, s) + 1 + o.0)
}

/// The slice op a slice sub of `s` names.
pub open spec fn slice_op_of(cert: RewriteCert, s: GraphNodeId, m: GraphNodeId) -> OpId {
    OpId((m.sub - rewrite_sub_count(cert, s) - 1) as nat)
}

/// Input `i` of a consumer with partition operators `po` is chained: its source is a non-leaf
/// partitioned with `out_slices` equal to `po.in_slices[i]` (both `Some`), so part `k` reads the
/// source's part `k`. (A leaf computes nothing, so no law would tie parts of it to slices of its
/// value.)
pub open spec fn chained(
    g1: OperatorGraph,
    cert: RewriteCert,
    po: PartitionOps,
    s: GraphNodeId,
    i: int,
) -> bool {
    match partition_ops_of(g1, cert, s) {
        Some(ps) => !is_leaf(g1, g1.nodes[s].op) && ps.out_slices is Some && ps.out_slices
            == po.in_slices[i],
        None => false,
    }
}

/// Input `i` of reference-graph node `c` is read sliced by `c`'s partition `po`.
pub open spec fn sliced(po: PartitionOps, i: int) -> bool {
    0 <= i < po.in_slices.len() && po.in_slices[i] is Some
}

/// Part `k` of non-leaf consumer `c` (operators `po`) reads slice op `o` of `s` at its input `i`,
/// not chained.
pub open spec fn slice_use(
    g1: OperatorGraph,
    cert: RewriteCert,
    c: GraphNodeId,
    i: int,
    k: int,
    s: GraphNodeId,
    o: OpId,
) -> bool {
    match partition_ops_of(g1, cert, c) {
        Some(po) => {
            &&& g1.nodes.contains_key(c)
            &&& !is_leaf(g1, g1.nodes[c].op)
            &&& 0 <= i < g1.nodes[c].inputs.len()
            &&& g1.nodes[c].inputs[i].source == s
            &&& sliced(po, i)
            &&& 0 <= k < po.in_slices[i]->Some_0.len()
            &&& po.in_slices[i]->Some_0[k] == o
            &&& !chained(g1, cert, po, s, i)
        },
        None => false,
    }
}

/// Some consumer reads slice op `o` of `s`.
pub open spec fn slice_wanted(
    g1: OperatorGraph,
    cert: RewriteCert,
    s: GraphNodeId,
    o: OpId,
) -> bool {
    exists|c: GraphNodeId, i: int, k: int| #[trigger] slice_use(g1, cert, c, i, k, s, o)
}

/// `m` is a slice node of reference-graph node `n`: past `n`'s own subs, and wanted by a consumer.
pub open spec fn is_slice_node(
    g1: OperatorGraph,
    cert: RewriteCert,
    n: GraphNodeId,
    m: GraphNodeId,
) -> bool {
    &&& m.base == n.base
    &&& m.sub > rewrite_sub_count(cert, n)
    &&& slice_wanted(g1, cert, n, slice_op_of(cert, n, m))
}

/// Slice op `o` of `s`: one input, `s`'s full value at the current step.
pub open spec fn slice_node(s: GraphNodeId, o: OpId) -> GraphNode {
    GraphNode { op: o, inputs: seq![Input { source: s, window: now() }] }
}

/// The combine of a partition into `p` parts of node base `b`: op `combine`, reading parts `0..p`
/// (subs `1..=p`) at the current step.
pub open spec fn combine_node(b: nat, combine: OpId, p: nat) -> GraphNode {
    GraphNode {
        op: combine,
        inputs: Seq::new(p, |k: int| Input { source: nid(b, (k + 1) as nat), window: now() }),
    }
}

/// Input `i` of part `k` of non-leaf reference-graph node `c` (operators `po`), keeping the
/// reference graph's window: the producer's part `k` when chained, the source's slice
/// `in_slices[i][k]` when sliced, else `read_of`.
pub open spec fn part_input(
    g1: OperatorGraph,
    cert: RewriteCert,
    c: GraphNodeId,
    po: PartitionOps,
    k: nat,
    i: int,
) -> Input {
    let inp = g1.nodes[c].inputs[i];
    let s = inp.source;
    if sliced(po, i) {
        if chained(g1, cert, po, s, i) {
            Input { source: nid(s.base, k + 1), window: inp.window }
        } else {
            Input {
                source: slice_id(cert, base_id(s), po.in_slices[i]->Some_0[k as int]),
                window: inp.window,
            }
        }
    } else {
        Input { source: read_of(cert, c, nid(c.base, k + 1), i as nat, s), window: inp.window }
    }
}

/// Part `k` of a partition of reference-graph node `c` (operators `po`): op `po.parts[k]`, reading
/// `part_input` per input. (A partitioned node is never a leaf: `rewrite_ok` refuses it; a weight's
/// shards are its consumers' slice nodes.)
pub open spec fn part_node(
    g1: OperatorGraph,
    cert: RewriteCert,
    c: GraphNodeId,
    po: PartitionOps,
    k: nat,
) -> GraphNode {
    GraphNode {
        op: po.parts[k as int],
        inputs: Seq::new(g1.nodes[c].inputs.len(), |i: int| part_input(g1, cert, c, po, k, i)),
    }
}

/// The nodes of `n`'s own rewrite (see the comment at the head of this section).
#[verifier::opaque]
pub open spec fn expand_base(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId) -> IMap<
    GraphNodeId,
    GraphNode,
> {
    let node = g1.nodes[n];
    let ident = IMap::new(|m: GraphNodeId| m == n, |m: GraphNodeId| rewire(cert, n, n, node));
    match rewrite_of(cert, n) {
        Rewrite::Identity => ident,
        Rewrite::Replicate { copies, .. } => IMap::new(
            |m: GraphNodeId| m.base == n.base && m.sub <= copies,
            |m: GraphNodeId| rewire(cert, n, m, node),
        ),
        Rewrite::Partition { axis, extent, parts } => match part_ops(g1, n, axis, extent, parts) {
            Some(po) => IMap::new(
                |m: GraphNodeId| m.base == n.base && m.sub <= parts.len(),
                |m: GraphNodeId|
                    if m.sub == 0 {
                        combine_node(n.base, po.combine, parts.len())
                    } else {
                        part_node(g1, cert, n, po, (m.sub - 1) as nat)
                    },
            ),
            None => ident,
        },
        Rewrite::ProvedLaw { law, .. } => match (g1.laws.apply)(law, g1.nodes, n) {
            Some(r) => r.0,
            None => ident,
        },
    }
}

/// The optimized-graph nodes that reference-graph node `n` (sub 0) becomes under `cert`: its own
/// rewrite's nodes (`expand_base`), then the slices of `n` that consumers read. Every node has
/// `n`'s base; `n` itself holds `n`'s full value. See the section comment above for the sub ids and
/// the wiring.
#[verifier::opaque]
pub open spec fn expand(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId) -> IMap<
    GraphNodeId,
    GraphNode,
> {
    let base = expand_base(g1, cert, n);
    IMap::new(
        |m: GraphNodeId| base.contains_key(m) || is_slice_node(g1, cert, n, m),
        |m: GraphNodeId|
            if base.contains_key(m) {
                base[m]
            } else {
                slice_node(n, slice_op_of(cert, n, m))
            },
    )
}

/// The length of slice `k` of a value of `n` elements split over `0..extent` into `parts`.
pub open spec fn slice_len(n: nat, extent: nat, parts: Seq<ISet<nat>>, k: int) -> nat {
    if extent == 0 || k >= parts.len() {
        n
    } else {
        n * parts[k].len() / extent
    }
}

/// The length of a value of a node `derive` adds by a rewrite: a copy or the combine has its base's
/// length; a part along `Output` holds `|parts[k]| / extent` of its base's elements; a part along
/// `Reduction` or `Expert` is a full-shape partial and has its base's length; a slice holds
/// `|parts[k]| / extent` of its source's elements, for the partition of a consumer that reads it
/// (`slice_lens_exact` makes it exact). (A law's internal nodes take their lengths from the law's
/// rules: `added_len`.) The slice case picks one consumer; under `admissible_data` every consumer
/// gives the same length (`lemma_expand_len_any` of `coral_theorems::optimization::eval`).
#[verifier::opaque]
pub open spec fn expand_len(g1: OperatorGraph, cert: RewriteCert, id: ValueId) -> nat {
    let b = base_id(id.node);
    let full = (g1.lens)(ValueId { step: id.step, node: b });
    if id.node.sub > rewrite_sub_count(cert, b) && slice_wanted(
        g1,
        cert,
        b,
        slice_op_of(cert, b, id.node),
    ) {
        let (c, i, k) = choose|c: GraphNodeId, i: int, k: int|
            slice_use(g1, cert, c, i, k, b, slice_op_of(cert, b, id.node));
        match rewrite_of(cert, c) {
            Rewrite::Partition { extent, parts, .. } => if extent == 0 || k >= parts.len() {
                full
            } else {
                full * parts[k].len() / extent
            },
            _ => full,
        }
    } else {
        match rewrite_of(cert, b) {
            Rewrite::Partition { axis, extent, parts } => if id.node.sub == 0 || id.node.sub
                > parts.len() || extent == 0 {
                full
            } else if axis is Output {
                full * parts[id.node.sub - 1].len() / extent
            } else {
                full
            },
            _ => full,
        }
    }
}

/// The length of a value of an added node: from the law's length rule for a `ProvedLaw` internal
/// node, else from `expand_len` (copies, parts, slices, rebuilds).
pub open spec fn added_len(g1: OperatorGraph, cert: RewriteCert, id: ValueId) -> nat {
    match rewrite_of(cert, base_id(id.node)) {
        Rewrite::ProvedLaw { law, .. } => match (g1.laws.apply)(law, g1.nodes, base_id(id.node)) {
            Some(r) => if r.1.contains_key(id.node) {
                r.1[id.node].konst + r.1[id.node].coeff * (g1.lens)(
                    ValueId { step: id.step, node: r.1[id.node].of },
                )
            } else {
                expand_len(g1, cert, id)
            },
            None => expand_len(g1, cert, id),
        },
        _ => expand_len(g1, cert, id),
    }
}

/// The optimized graph, `derive` of the reference graph and the certificate: the union of every
/// reference-graph node's expansion. Stages instantiate every node derived from a node they
/// instantiate; outputs are unchanged (the image of a reference-graph node is itself).
pub open spec fn derive(g1: OperatorGraph, cert: RewriteCert) -> OperatorGraph {
    let nodes = IMap::new(
        |m: GraphNodeId|
            g1.nodes.contains_key(base_id(m)) && expand(g1, cert, base_id(m)).contains_key(m),
        |m: GraphNodeId| expand(g1, cert, base_id(m))[m],
    );
    OperatorGraph {
        nodes,
        kinds: g1.kinds,
        laws: g1.laws,
        stages: IMap::new(
            |s: StageId| g1.stages.contains_key(s),
            |s: StageId|
                ISet::new(
                    |m: GraphNodeId| g1.stages[s].contains(base_id(m)) && nodes.contains_key(m),
                ),
        ),
        outputs: g1.outputs,
        lens: |id: ValueId|
            if id.node.sub == 0 {
                (g1.lens)(id)
            } else {
                added_len(g1, cert, id)
            },
        padding: g1.padding,
    }
}

} // verus!
/// The enums whose variants carry data, apart so that the lint exception below covers only the
/// accessors Verus generates for them; plain cargo, which has no accessors, still denies a missing
/// variant or field doc.
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use crate::model::graph::*;
    use crate::optimization::rewrite::*;
    #[cfg(verus_keep_ghost)]
    use vstd::prelude::*;

    verus! {

/// Which steps of the chain a window holds.
pub enum Pick {
    /// Each step in the range.
    Each,
    /// Each step in the range, and all of the reader's own group.
    Group,
    /// Of the steps in the range, those that end a block of so many, counted from the root: a value
    /// that is kept once in so many steps.
    Ends(nat),
}

/// The closed set of checked rewrites. A node with no entry is unchanged (`Identity`).
pub enum Rewrite {
    /// The node is kept as it is.
    Identity,
    /// Split `0..extent` of `axis` into `parts` (each index in exactly one part), plus the
    /// reduction or concat that rebuilds the full value. Row and column sharding and expert
    /// parallelism.
    Partition {
        /// The index space split.
        axis: PartitionAxis,
        /// The size of the index space, `0..extent`.
        extent: nat,
        /// The index set of each part; each index lies in exactly one part.
        parts: Seq<ISet<nat>>,
    },
    /// `copies` copies of a continuous node; `uses` wires each consumer edge to one copy. Forbidden
    /// on discrete operators (`optimization::preservation::rewrite_ok`).
    Replicate {
        /// How many copies are made.
        copies: nat,
        /// The copy each consumer edge reads.
        uses: IMap<ConsumerUse, nat>,
    },
    /// One entry of the external law environment (for example MLA weight absorption).
    ProvedLaw {
        /// The law environment entry applied.
        law: LawId,
        /// How many nodes the law adds beside the replaced one: they are subs `1..=added` of its
        /// base.
        added: nat,
    },
}

} // verus!
}
