//! When a rewrite is admissible, and that an admissible one keeps the exact reference.
#[cfg(verus_keep_ghost)]
use crate::model::graph::*;
#[cfg(verus_keep_ghost)]
use crate::optimization::rewrite::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use crate::model::eval::{
    Choices, CodecEnv, Env, OperatorSemantics, Tensor, EvaluationContext, choices_valid, clean,
    decided, explains, reference_env, zero_tensor,
};

verus! {

// ---------------------------------------------------------------- Admissible certificates
/// Index `x` lies in some part.
pub open spec fn in_some_part(parts: Seq<ISet<nat>>, x: nat) -> bool {
    exists|k: int| 0 <= k < parts.len() && #[trigger] parts[k].contains(x)
}

/// Every index in `0..extent` lies in exactly one part, and no part names an index outside it.
pub open spec fn parts_cover(extent: nat, parts: Seq<ISet<nat>>) -> bool {
    &&& forall|x: nat| x < extent ==> #[trigger] in_some_part(parts, x)
    &&& forall|k1: int, k2: int, x: nat|
        0 <= k1 < parts.len() && 0 <= k2 < parts.len() && #[trigger] parts[k1].contains(x)
            && #[trigger] parts[k2].contains(x) ==> k1 == k2
    &&& forall|k: int, x: nat|
        0 <= k < parts.len() && #[trigger] parts[k].contains(x) ==> x < extent
}

/// Every consumer edge of `n` in the reference graph reads one of the `copies` copies.
pub open spec fn uses_complete(
    g1: OperatorGraph,
    n: GraphNodeId,
    copies: nat,
    uses: IMap<ConsumerUse, nat>,
) -> bool {
    forall|c: GraphNodeId, i: int|
        #![trigger g1.nodes[c].inputs[i]]
        g1.nodes.contains_key(c) && 0 <= i < g1.nodes[c].inputs.len()
            && g1.nodes[c].inputs[i].source == n ==> {
            &&& uses.contains_key(ConsumerUse { consumer: c, input: i as nat })
            &&& uses[ConsumerUse { consumer: c, input: i as nat }] < copies
        }
}

// Partition law bodies.
/// The inputs of part `k`: each sliced input cut by its slice op for that part, the others whole.
pub open spec fn part_inputs(
    p: OperatorSemantics,
    po: PartitionOps,
    cs: Seq<Seq<Tensor>>,
    k: int,
) -> Seq<Seq<Tensor>> {
    Seq::new(
        cs.len(),
        |i: int|
            match po.in_slices[i] {
                Some(ops) => cs[i].map_values(|m: Tensor| (p.exact)(ops[k], seq![seq![m]])->Some_0),
                None => cs[i],
            },
    )
}

/// Every slice op of part `k` is defined on its input.
pub open spec fn slices_defined(
    p: OperatorSemantics,
    po: PartitionOps,
    cs: Seq<Seq<Tensor>>,
    k: int,
) -> bool {
    forall|i: int, j: int|
        #![trigger po.in_slices[i], cs[i][j]]
        0 <= i < cs.len() && po.in_slices[i] is Some && 0 <= j < cs[i].len() ==> ((p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][j]]],
        )) is Some
}

/// The exact result of each part on its inputs, as the combine's inputs.
pub open spec fn exact_part_results(
    p: OperatorSemantics,
    po: PartitionOps,
    cs: Seq<Seq<Tensor>>,
) -> Seq<Seq<Tensor>> {
    Seq::new(
        po.parts.len(),
        |k: int| seq![(p.exact)(po.parts[k], part_inputs(p, po, cs, k))->Some_0],
    )
}

/// (b') Definedness: wherever every part (and its slices) is defined, the partitioned op is (no
/// combine conjunct, since a chained producer's combine is never evaluated). Quantified only over
/// ops the environment partitions (`partition_law_ok`).
pub open spec fn partition_defined(p: OperatorSemantics, op: OpId, po: PartitionOps) -> bool {
    forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(op, cs)]
        (forall|k: int|
            0 <= k < po.parts.len() ==> slices_defined(p, po, cs, k) && (#[trigger] (p.exact)(
                po.parts[k],
                part_inputs(p, po, cs, k),
            )) is Some) ==> (p.exact)(op, cs) is Some
}

/// (a) Exactness: wherever `op` is defined, its parts and slices are, and the combine of the parts
/// equals `op`'s result.
pub open spec fn partition_exact(p: OperatorSemantics, op: OpId, po: PartitionOps) -> bool {
    forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(op, cs)]
        (p.exact)(op, cs) is Some ==> {
            &&& forall|k: int|
                0 <= k < po.parts.len() ==> slices_defined(p, po, cs, k) && (#[trigger] (p.exact)(
                    po.parts[k],
                    part_inputs(p, po, cs, k),
                )) is Some
            &&& (p.exact)(po.combine, exact_part_results(p, po, cs)) == (p.exact)(op, cs)
            &&& po.out_slices is Some ==> forall|k: int|
                0 <= k < po.parts.len() ==> (#[trigger] (p.exact)(
                    po.parts[k],
                    part_inputs(p, po, cs, k),
                )) == (p.exact)(po.out_slices->Some_0[k], seq![seq![(p.exact)(op, cs)->Some_0]])
        }
}

/// (c) Zero: a slice of a zero tensor is the zero tensor of the slice's length (every reindexing op
/// has this), and only an Output partition has out-slices. A padded value's slice and its
/// producer's part are then the same zeros.
pub open spec fn partition_zero(
    p: OperatorSemantics,
    po: PartitionOps,
    axis: PartitionAxis,
    extent: nat,
    parts: Seq<ISet<nat>>,
) -> bool {
    &&& po.out_slices is Some ==> axis is Output
    &&& forall|i: int, k: int, n: nat|
        #![trigger (p.exact)(po.in_slices[i]->Some_0[k], seq![seq![zero_tensor(n)]])]
        0 <= i < po.in_slices.len() && po.in_slices[i] is Some && 0 <= k < parts.len()
            ==> slice_zero(p, po.in_slices[i]->Some_0[k], n, slice_len(n, extent, parts, k))
    &&& forall|k: int, n: nat|
        #![trigger (p.exact)(po.out_slices->Some_0[k], seq![seq![zero_tensor(n)]])]
        po.out_slices is Some && 0 <= k < parts.len() ==> slice_zero(
            p,
            po.out_slices->Some_0[k],
            n,
            slice_len(n, extent, parts, k),
        )
}

/// Where op `o` is defined on `n` zeros, it gives `l` zeros.
pub open spec fn slice_zero(p: OperatorSemantics, o: OpId, n: nat, l: nat) -> bool {
    (p.exact)(o, seq![seq![zero_tensor(n)]]) matches Some(t) ==> t == zero_tensor(l)
}

/// The partition environment is exact: for every
/// `(op, axis, extent, parts)` the environment partitions with covering parts, (a) wherever `op` is
/// defined the parts and slices are defined, the combine over the parts equals `op`, and an Output
/// part equals its out-slice of the whole result (`partition_exact`); (b') wherever the parts are
/// defined, `op` is (`partition_defined`); (c) slices keep zeros (`partition_zero`). Proved once
/// per law library.
pub open spec fn partition_law_ok(p: OperatorSemantics, laws: LawEnv) -> bool {
    forall|op: OpId, axis: PartitionAxis, extent: nat, parts: Seq<ISet<nat>>|
        #![trigger (laws.partition)(op, axis, extent, parts)]
        (laws.partition)(op, axis, extent, parts) is Some && parts_cover(extent, parts) ==> {
            &&& partition_exact(p, op, (laws.partition)(op, axis, extent, parts)->Some_0)
            &&& partition_defined(p, op, (laws.partition)(op, axis, extent, parts)->Some_0)
            &&& partition_zero(
                p,
                (laws.partition)(op, axis, extent, parts)->Some_0,
                axis,
                extent,
                parts,
            )
        }
}

// Law bodies.
/// Law node `m` may read law node `s`: `s` is an internal node, and earlier than `m` unless `m` is
/// the law's top.
pub open spec fn law_internal_ok(m: GraphNodeId, s: GraphNodeId) -> bool {
    s.sub >= 1 && (m.sub == 0 || s.sub < m.sub)
}

/// The position of an external input among the replaced node's inputs (same source and window).
pub open spec fn ext_pos(node: GraphNode, inp: Input) -> Option<int> {
    node.inputs.index_of_first(inp)
}

/// 1 for a law's top node (sub 0), 0 for an internal one: the first component of the law
/// recursion's measure.
pub open spec fn law_top_rank(m: GraphNodeId) -> int {
    if m.sub == 0 {
        1
    } else {
        0
    }
}

/// The exact value of law node `m` when the members of the replaced node's inputs have the values
/// `cs`.
pub open spec fn law_node_exact(
    p: OperatorSemantics,
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
    cs: Seq<Seq<Tensor>>,
    m: GraphNodeId,
) -> Option<Tensor>
    decreases law_top_rank(m), m.sub, 1int, 0int,
{
    if !r.contains_key(m) {
        None
    } else {
        match law_node_exact_inputs(p, node, r, cs, m, r[m].inputs.len() as int) {
            Some(ins) => (p.exact)(r[m].op, ins),
            None => None,
        }
    }
}

/// The exact inputs of law node `m`'s first `i` inputs: an external input takes the replaced node's
/// input at its position, an internal one the exact value of the law node it reads.
pub open spec fn law_node_exact_inputs(
    p: OperatorSemantics,
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
    cs: Seq<Seq<Tensor>>,
    m: GraphNodeId,
    i: int,
) -> Option<Seq<Seq<Tensor>>>
    decreases law_top_rank(m), m.sub, 0int, i,
{
    if i <= 0 {
        Some(Seq::empty())
    } else {
        match law_node_exact_inputs(p, node, r, cs, m, i - 1) {
            Some(acc) => {
                let inp = r[m].inputs[i - 1];
                match ext_pos(node, inp) {
                    Some(pos) => if 0 <= pos < cs.len() {
                        Some(acc.push(cs[pos]))
                    } else {
                        None
                    },
                    None => if law_internal_ok(m, inp.source) {
                        match law_node_exact(p, node, r, cs, inp.source) {
                            Some(t) => Some(acc.push(seq![t])),
                            None => None,
                        }
                    } else {
                        None
                    },
                }
            },
            None => None,
        }
    }
}

/// (a) Shape: a law's nodes `r` for node `n` are well shaped: `n` is among them, all share its
/// base, and every input is external or reads an allowed internal node at the current step.
pub open spec fn law_shape_ok(
    n: GraphNodeId,
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
) -> bool {
    &&& r.contains_key(n)
    &&& forall|m: GraphNodeId| #[trigger] r.contains_key(m) ==> m.base == n.base
    &&& forall|m: GraphNodeId, i: int|
        #![trigger r[m].inputs[i]]
        r.contains_key(m) && 0 <= i < r[m].inputs.len() ==> {
            ||| ext_pos(node, r[m].inputs[i]) is Some
            ||| {
                &&& law_internal_ok(m, r[m].inputs[i].source)
                &&& r.contains_key(r[m].inputs[i].source)
                &&& is_cur(r[m].inputs[i].window)
            }
        }
}

/// (b) Exactness: wherever the replaced op is defined on one member list per input of the node, the
/// replacement computes the same exact value.
pub open spec fn law_exact_ok(
    p: OperatorSemantics,
    n: GraphNodeId,
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
) -> bool {
    forall|cs: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(node.op, cs)]
        cs.len() == node.inputs.len() && (p.exact)(node.op, cs) is Some ==> law_node_exact(
            p,
            node,
            r,
            cs,
            n,
        ) == (p.exact)(node.op, cs)
}

/// (b') Definedness: wherever the replacement is defined on one member list per input of the node,
/// the replaced op is. `reference_names_full` needs it.
pub open spec fn law_defined_ok(
    p: OperatorSemantics,
    n: GraphNodeId,
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
) -> bool {
    forall|cs: Seq<Seq<Tensor>>|
        #![trigger law_node_exact(p, node, r, cs, n)]
        cs.len() == node.inputs.len() && law_node_exact(p, node, r, cs, n) is Some ==> (p.exact)(
            node.op,
            cs,
        ) is Some
}

/// What is asked of one law application: (a) shape, (b) exactness and (b') definedness.
pub open spec fn law_entry_ok(
    p: OperatorSemantics,
    n: GraphNodeId,
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
) -> bool {
    let exact = law_exact_ok(p, n, node, r);
    &&& law_shape_ok(n, node, r)
    &&& exact
    &&& law_defined_ok(p, n, node, r)
}

/// The law environment is exact: every application of a law of it has (a) shape, (b) exactness and
/// (b') definedness (`law_entry_ok`). Proved once per law library, for each law of it.
pub open spec fn law_env_ok(p: OperatorSemantics, laws: LawEnv) -> bool {
    forall|law: LawId, nodes: IMap<GraphNodeId, GraphNode>, n: GraphNodeId|
        #![trigger (laws.apply)(law, nodes, n)]
        (laws.apply)(law, nodes, n) is Some ==> law_entry_ok(
            p,
            n,
            nodes[n],
            (laws.apply)(law, nodes, n)->Some_0.0,
        )
}

/// Optional slice ops, one per part, each listed in the reference graph's kinds as Continuous.
pub open spec fn slice_ops_listed(g1: OperatorGraph, sl: Option<Seq<OpId>>, n: nat) -> bool {
    match sl {
        Some(ops) => ops.len() == n && forall|k: int|
            0 <= k < n ==> g1.kinds.contains_key(#[trigger] ops[k])
                && g1.kinds[ops[k]] is Continuous,
        None => true,
    }
}

/// An operator that a rewrite may replace or bring: a computed one, no leaf and no decision. The
/// laws are shown of exact results, and a decision may have none, so a rewritten one could choose
/// differently from the reference with no law against it.
pub open spec fn computed_kind(g1: OperatorGraph, op: OpId) -> bool {
    g1.kinds.contains_key(op) && g1.kinds[op] is Continuous
}

/// The law environment gives this partition's operators: one per part, the combine, and one input
/// axis per input of the rewritten node, with slice ops for each input that has an axis, and for
/// the output of an `Output` partition alone. The reference graph's kinds list them all as computed
/// ops (`computed_kind`). That is checked where a certificate uses them, since the space of part
/// ops is unbounded. A leaf is never partitioned (`rewrite_ok`); its shards are its consumers'
/// slice nodes.
pub open spec fn part_ops_listed(
    g1: OperatorGraph,
    op: OpId,
    axis: PartitionAxis,
    extent: nat,
    parts: Seq<ISet<nat>>,
    arity: nat,
) -> bool {
    match (g1.laws.partition)(op, axis, extent, parts) {
        Some(po) => {
            &&& po.parts.len() == parts.len()
            &&& po.in_axes.len() == arity
            &&& po.in_slices.len() == arity
            &&& forall|i: int|
                #![trigger po.in_axes[i]]
                0 <= i < arity ==> (po.in_axes[i] is Some <==> po.in_slices[i] is Some)
                    && slice_ops_listed(g1, po.in_slices[i], parts.len())
            &&& (po.out_slices is Some <==> axis is Output) && slice_ops_listed(
                g1,
                po.out_slices,
                parts.len(),
            )
            &&& computed_kind(g1, po.combine)
            &&& forall|k: int| 0 <= k < parts.len() ==> computed_kind(g1, #[trigger] po.parts[k])
            &&& (g1.kinds.contains_key(op) && (g1.kinds[op] is ClientInput
                || g1.kinds[op] is Weight)) ==> forall|k: int|
                0 <= k < parts.len() ==> g1.kinds[#[trigger] po.parts[k]] is Continuous
        },
        None => false,
    }
}

/// Every part is a contiguous index range (a stated limit of the plan verifier: strided partitions
/// are refused).
pub open spec fn parts_contiguous(parts: Seq<ISet<nat>>) -> bool {
    forall|k: int, x: nat, y: nat, z: nat|
        #![trigger parts[k].contains(x), parts[k].contains(z), parts[k].contains(y)]
        0 <= k < parts.len() && parts[k].contains(x) && parts[k].contains(z) && x <= y <= z
            ==> parts[k].contains(y)
}

/// The length of input `i` of node `n`'s source value at step `s`.
pub open spec fn src_len(g1: OperatorGraph, n: GraphNodeId, s: StepId, i: int) -> nat {
    (g1.lens)(ValueId { step: s, node: g1.nodes[n].inputs[i].source })
}

/// Slice lengths are never rounded: for every partition the certificate uses, every input it reads
/// sliced has a length `len` with `len * |parts[k]|` divisible by `extent` at every step (slice `k`
/// has length `len * |parts[k]| / extent`), and `extent > 0`.
pub open spec fn slice_lens_exact(g1: OperatorGraph, cert: RewriteCert) -> bool {
    forall|n: GraphNodeId| #[trigger]
        cert.rewrites.contains_key(n) ==> match cert.rewrites[n] {
            Rewrite::Partition { axis, extent, parts } => extent > 0 && match (g1.laws.partition)(
                g1.nodes[n].op,
                axis,
                extent,
                parts,
            ) {
                Some(po) => forall|s: StepId, i: int, k: int|
                    #![trigger po.in_axes[i], parts[k], src_len(g1, n, s, i)]
                    0 <= i < po.in_axes.len() && po.in_axes[i] is Some && 0 <= k < parts.len() && i
                        < g1.nodes[n].inputs.len() ==> ((src_len(g1, n, s, i)
                        * parts[k].len()) as int) % (extent as int) == 0,
                None => false,
            },
            _ => true,
        }
}

/// A law application's data shape (decidable): it applies; its nodes keep `n`'s base and include
/// `n` (holding the full value); every internal node (sub >= 1), and only those, has a length rule
/// reading `n` or one of `n`'s input sources; every input names one of its nodes or a
/// reference-graph node; every node's sub is at most `added`, the certificate's word for how many
/// nodes the law adds; the op of `n` and of each of its nodes is a computed one in the reference
/// graph's kinds (`computed_kind`), so no leaf and no decision; and its shape (`law_shape_ok`): an
/// external input is one of `n`'s own inputs (same source and window), an internal one reads a
/// lower internal node at the current step. (The semantic equivalence is `law_env_ok`.)
pub open spec fn laws_wf(g1: OperatorGraph, n: GraphNodeId, added: nat, r: LawResult) -> bool {
    match r {
        Some((m, rules)) => {
            &&& m.contains_key(n)
            &&& law_shape_ok(n, g1.nodes[n], m)
            &&& computed_kind(g1, g1.nodes[n].op)
            &&& forall|x: GraphNodeId| #[trigger]
                rules.contains_key(x) <==> (m.contains_key(x) && x.sub >= 1)
            &&& forall|x: GraphNodeId| #[trigger]
                rules.contains_key(x) ==> rules[x].of == n || exists|i: int|
                    0 <= i < g1.nodes[n].inputs.len() && #[trigger] g1.nodes[n].inputs[i].source
                        == rules[x].of
            &&& forall|x: GraphNodeId| #[trigger]
                m.contains_key(x) ==> {
                    &&& x.base == n.base
                    &&& x.sub <= added
                    &&& g1.kinds.contains_key(m[x].op)
                    &&& computed_kind(g1, m[x].op)
                    &&& forall|i: int|
                        0 <= i < m[x].inputs.len() ==> m.contains_key(
                            #[trigger] m[x].inputs[i].source,
                        ) || g1.nodes.contains_key(m[x].inputs[i].source)
                }
        },
        None => false,
    }
}

/// The data half of one rewrite's check (first-order; no policy).
pub open spec fn rewrite_ok(g1: OperatorGraph, n: GraphNodeId, rw: Rewrite) -> bool {
    match rw {
        Rewrite::Identity => true,
        Rewrite::Partition { axis, extent, parts } => parts_cover(extent, parts)
            && parts_contiguous(parts) && part_ops_listed(
            g1,
            g1.nodes[n].op,
            axis,
            extent,
            parts,
            g1.nodes[n].inputs.len(),
        ) && computed_kind(g1, g1.nodes[n].op) && parts.len() >= 1,
        Rewrite::Replicate { copies, uses } => {
            &&& copies >= 1
            &&& g1.kinds[g1.nodes[n].op] is Continuous
            &&& uses_complete(g1, n, copies, uses)
        },
        Rewrite::ProvedLaw { law, added } => laws_wf(
            g1,
            n,
            added,
            (g1.laws.apply)(law, g1.nodes, n),
        ),
    }
}

// ---------------------------------------------------------------- Laws read every input
/// The law application of reference-graph node `b` under `cert`, when `b` is law-rewritten.
pub open spec fn law_of(g1: OperatorGraph, cert: RewriteCert, b: GraphNodeId) -> LawResult {
    match rewrite_of(cert, b) {
        Rewrite::ProvedLaw { law, .. } => (g1.laws.apply)(law, g1.nodes, b),
        _ => None,
    }
}

/// Law node set `t` holds the source of every internal input of its law nodes (an input `ext_pos`
/// does not match).
pub open spec fn law_closed(
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
    t: ISet<GraphNodeId>,
) -> bool {
    forall|m: GraphNodeId, i: int|
        #![trigger t.contains(m), r[m].inputs[i]]
        t.contains(m) && r.contains_key(m) && 0 <= i < r[m].inputs.len() && ext_pos(
            node,
            r[m].inputs[i],
        ) is None ==> t.contains(r[m].inputs[i].source)
}

/// The law cone of `n`: the law nodes that every law-closed set holding `n` holds.
pub open spec fn law_cone(n: GraphNodeId, node: GraphNode, r: IMap<GraphNodeId, GraphNode>) -> ISet<
    GraphNodeId,
> {
    ISet::new(
        |m: GraphNodeId|
            forall|t: ISet<GraphNodeId>| #[trigger]
                law_closed(node, r, t) && t.contains(n) ==> t.contains(m),
    )
}

/// Input `inp` (source and window, as `ext_pos` matches) is read by a law node of `n`'s law cone.
pub open spec fn law_reads(
    n: GraphNodeId,
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
    inp: Input,
) -> bool {
    exists|m: GraphNodeId, i: int|
        #![trigger law_cone(n, node, r).contains(m), r[m].inputs[i]]
        law_cone(n, node, r).contains(m) && r.contains_key(m) && 0 <= i < r[m].inputs.len()
            && r[m].inputs[i] == inp
}

/// Every input of the replaced node is read by a law node of its law cone.
pub open spec fn law_covers(
    n: GraphNodeId,
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
) -> bool {
    forall|pos: int|
        0 <= pos < node.inputs.len() ==> law_reads(n, node, r, #[trigger] node.inputs[pos])
}

/// **A law reads every input of the node it replaces** (a clause of `admissible_data`, checked at
/// startup per law application). Without it a law top `g(x)` for `f(x, y)` leaves a clean `b` whose
/// reference-graph input `y` may have no reference value, and `reference_names_full` could fail.
pub open spec fn laws_cover(g1: OperatorGraph, cert: RewriteCert) -> bool {
    forall|b: GraphNodeId| #[trigger]
        law_of(g1, cert, b) is Some ==> law_covers(b, g1.nodes[b], law_of(g1, cert, b)->Some_0.0)
}

/// The data half of admissibility (first-order, decidable): the reference graph is well formed
/// (acyclic, base ids), the certificate rewrites only reference-graph nodes, each rewrite passes
/// its data check (`rewrite_ok`: partition coverage and listed part ops, no leaf and no decision
/// partitioned, replicated or replaced, the law applies), slice lengths are exact and each use of a
/// slice agrees on its length (`slice_lens_agree`), the derived optimized graph keeps the graph
/// shape (one topological pass over the optimized graph, covering every rewrite), and every law
/// reads every input it replaces (`laws_cover`).
pub open spec fn admissible_data(g1: OperatorGraph, cert: RewriteCert) -> bool {
    &&& operator_graph_wf(g1)
    &&& forall|n: GraphNodeId| #[trigger]
        cert.rewrites.contains_key(n) ==> g1.nodes.contains_key(n) && n.sub == 0 && rewrite_ok(
            g1,
            n,
            cert.rewrites[n],
        )
    &&& slice_lens_exact(g1, cert)
    &&& slice_lens_agree(g1, cert)
    &&& operator_graph_shape_ok(derive(g1, cert))
    &&& laws_cover(g1, cert)
}

/// Every use of one slice op of one source agrees on `|parts[k]| / extent`, so a slice node's
/// length (`expand_len`) does not depend on which consumer it is read for.
pub open spec fn slice_lens_agree(g1: OperatorGraph, cert: RewriteCert) -> bool {
    forall|
        c1: GraphNodeId,
        i1: int,
        k1: int,
        c2: GraphNodeId,
        i2: int,
        k2: int,
        s: GraphNodeId,
        o: OpId,
    |
        #![trigger slice_use(g1, cert, c1, i1, k1, s, o), slice_use(g1, cert, c2, i2, k2, s, o)]
        slice_use(g1, cert, c1, i1, k1, s, o) && slice_use(g1, cert, c2, i2, k2, s, o)
            ==> rewrite_of(cert, c1)->Partition_parts[k1].len() * rewrite_of(
            cert,
            c2,
        )->Partition_extent == rewrite_of(cert, c2)->Partition_parts[k2].len() * rewrite_of(
            cert,
            c1,
        )->Partition_extent
}

/// The exact result of an operator is one of its acceptable results. Without it a policy could
/// accept only wrong ones, and every kernel would be judged against them. Opaque: only a proof that
/// uses it reveals it.
#[verifier::opaque]
pub open spec fn exact_in_rel(p: OperatorSemantics) -> bool {
    forall|op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor|
        #![trigger (p.rel)(op, ins, t)]
        (p.exact)(op, ins) == Some(t) ==> (p.rel)(op, ins, t)
}

/// The policy half of admissibility: an exact result is acceptable, and the law and partition
/// environments are exactly equivalent under the policy's exact functions.
/// (`execution::plan_verifier::policy_env_ok` asks it of a whole `SemanticsEnv`, and `codecs_ok`
/// beside it.) Proved once per law library. `theorem_serve` and `lemma_derive_clean_exact`
/// (coral-theorems) ask nothing more of the operators' results.
pub open spec fn policy_ok(p: OperatorSemantics, laws: LawEnv) -> bool {
    &&& exact_in_rel(p)
    &&& law_env_ok(p, laws)
    &&& partition_law_ok(p, laws)
}

// ---------------------------------------------------------------- The shape of the optimized graph
/// The current-step window.
pub open spec fn is_cur(w: DepWindow) -> bool {
    w.lo == 0 && w.hi == Some(1nat) && w.pick is Each
}

/// A node holding its base's full value: sub 0, or a replica copy (subs 1..=copies).
pub open spec fn full_node(cert: RewriteCert, m: GraphNodeId) -> bool {
    m.sub == 0 || match rewrite_of(cert, base_id(m)) {
        Rewrite::Replicate { copies, .. } => 1 <= m.sub <= copies,
        _ => false,
    }
}

// ---------------------------------------------------------------- A clean optimized-graph value is
// the exact reference
/// The optimized-graph world of a run's graph, step_graph, policy, codecs and leaves.
pub open spec fn optimized_graph_world(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
    cx: CodecEnv,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
) -> EvaluationContext {
    EvaluationContext {
        operator_graph: derive(g1, cert),
        step_graph,
        policy: p,
        codecs: cx,
        ingress,
        weights,
    }
}

// ---------------------------------------------------------------- The reference link: premises and
// conclusions
/// Input tuple `ins` has the lengths the reference graph gives the inputs of value `v` (per graph
/// input, per window member).
pub open spec fn inputs_have_graph_lengths(
    g1: OperatorGraph,
    step_graph: StepGraph,
    v: ValueId,
    ins: Seq<Seq<Tensor>>,
) -> bool {
    let ids = input_ids(g1, step_graph, v);
    &&& ins.len() == ids.len()
    &&& forall|i: int| 0 <= i < ids.len() ==> (#[trigger] ins[i]).len() == ids[i].len()
    &&& forall|i: int, j: int|
        0 <= i < ids.len() && 0 <= j < ids[i].len() ==> (#[trigger] ins[i][j]).len() == (g1.lens)(
            ids[i][j],
        )
}

/// The exact policy's results have the reference graph's lengths: at every non-leaf reference-graph
/// value `v` that its step instantiates and that is not padding, on inputs with the lengths the
/// reference graph gives `v`'s inputs, an exact result has `v`'s length. Its own premise beside
/// `policy_env_ok` (it needs the reference graph and the step graph), discharged once per model as
/// a shape computation.
pub open spec fn exact_lens_ok(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
) -> bool {
    forall|v: ValueId, ins: Seq<Seq<Tensor>>|
        #![trigger inputs_have_graph_lengths(g1, step_graph, v, ins), (p.exact)(g1.nodes[v.node].op, ins)]
        g1.nodes.contains_key(v.node) && instantiated(g1, step_graph, v) && !is_pad(
            g1,
            step_graph,
            v.step,
        ) && !is_leaf(g1, g1.nodes[v.node].op) && inputs_have_graph_lengths(g1, step_graph, v, ins)
            && (p.exact)(g1.nodes[v.node].op, ins) is Some ==> (p.exact)(
            g1.nodes[v.node].op,
            ins,
        )->Some_0.len() == (g1.lens)(v)
}

/// **The slice ops that a certificate's partitions use on padded sources are defined on zeros, and
/// give zeros**: for every partitioned reference-graph consumer `c`, sliced input `i`, part `k` and
/// padding step `t` that instantiates the source, slice op `in_slices[i][k]` on the zeros of the
/// source's reference-graph length at `t` is defined and gives the zeros of the slice length. It
/// gives `pad_slice_defined` (coral-theorems) at every part and member.
pub open spec fn pad_slices_ok(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
    step_graph: StepGraph,
) -> bool {
    forall|c: GraphNodeId, i: int, k: int, t: StepId|
        #![trigger partition_ops_of(g1, cert, c), g1.nodes[c].inputs[i], is_pad(g1, step_graph, t), (p.exact)(partition_ops_of(g1, cert, c)->Some_0.in_slices[i]->Some_0[k], seq![seq![zero_tensor((g1.lens)(ValueId { step: t, node: g1.nodes[c].inputs[i].source }))]])]
        g1.nodes.contains_key(c) && partition_ops_of(g1, cert, c) is Some && 0 <= i
            < g1.nodes[c].inputs.len() && sliced(partition_ops_of(g1, cert, c)->Some_0, i) && 0 <= k
            < partition_ops_of(g1, cert, c)->Some_0.parts.len() && is_pad(g1, step_graph, t)
            && instantiated(g1, step_graph, ValueId { step: t, node: g1.nodes[c].inputs[i].source })
            ==> (p.exact)(
            partition_ops_of(g1, cert, c)->Some_0.in_slices[i]->Some_0[k],
            seq![
                seq![
                    zero_tensor((g1.lens)(ValueId { step: t, node: g1.nodes[c].inputs[i].source })),
                ],
            ],
        ) == Some(
            zero_tensor(
                slice_len(
                    (g1.lens)(ValueId { step: t, node: g1.nodes[c].inputs[i].source }),
                    rewrite_of(cert, c)->Partition_extent,
                    rewrite_of(cert, c)->Partition_parts,
                    k,
                ),
            ),
        )
}

/// (A), for an exact policy. The rewrites keep the reference's values, for every step graph, input
/// and weights: a clean full value of the optimized graph (a node of the reference graph, outputs
/// included, or a replica's copy) that a valuation explaining the optimized graph names equals the
/// exact reference at its base node, wherever the reference names that base value. Parts, slices
/// and a law's internal nodes have no counterpart in the reference graph and are not covered. It
/// speaks of the exact reading of the optimized graph (`p` exact), not of the numbers a served run
/// produced under a looser policy. Not claimed here: that every value the reference graph computes
/// is also named by some valuation of the exact optimized graph.
#[verifier::opaque]
pub open spec fn rewrites_keep_exact(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
) -> bool {
    forall|
        step_graph: StepGraph,
        cx: CodecEnv,
        ingress: IMap<ValueId, Tensor>,
        weights: IMap<GraphNodeId, Tensor>,
        faults: ISet<ValueId>,
        env: Env,
        ref_env: Env,
        w: ValueId,
    |
        #![trigger explains(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, env), reference_env(p, g1, step_graph, ingress, weights, ref_env), env[w]]
        explains(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, env)
            && reference_env(p, g1, step_graph, ingress, weights, ref_env) && clean(
            optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights),
            faults,
            w,
        ) && env.contains_key(w) && full_node(cert, w.node) && ref_env.contains_key(
            ValueId { step: w.step, node: base_id(w.node) },
        ) ==> env[w] == ref_env[ValueId { step: w.step, node: base_id(w.node) }]
}

/// (B), for an exact policy. The reference names every such value, for every well-formed step graph
/// and every input and weights: for a clean full value of the optimized graph that a valuation
/// explaining the optimized graph names, some exact reference rollout of the reference graph names
/// its base value. With (A), the two are then equal. Like (A), it speaks of the exact reading of
/// the optimized graph.
#[verifier::opaque]
pub open spec fn exact_names_full(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
) -> bool {
    forall|
        step_graph: StepGraph,
        cx: CodecEnv,
        ingress: IMap<ValueId, Tensor>,
        weights: IMap<GraphNodeId, Tensor>,
        faults: ISet<ValueId>,
        env: Env,
        w: ValueId,
    |
        #![trigger explains(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, env), env[w]]
        step_graph_wf(step_graph) && explains(
            optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights),
            faults,
            env,
        ) && clean(optimized_graph_world(p, g1, cert, step_graph, cx, ingress, weights), faults, w)
            && env.contains_key(w) && full_node(cert, w.node) ==> exists|ref_env: Env| #[trigger]
            reference_env(p, g1, step_graph, ingress, weights, ref_env) && ref_env.contains_key(
                ValueId { step: w.step, node: base_id(w.node) },
            )
}

/// **(A) The rewrites keep the reference's values, however the model's open choices fall**
/// (`rewrites_keep_exact`): for every way `pick` to settle them, one for both graphs. A graph with
/// a router has no exact result past it, so a clause without the choices would say nothing there.
/// Limit: `pick` is a function of the operator and its inputs, so two values with equal inputs get
/// one choice.
#[verifier::opaque]
pub open spec fn rewrites_keep_reference(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
) -> bool {
    forall|pick: Choices| #[trigger]
        choices_valid(p, g1, pick) ==> rewrites_keep_exact(decided(p, pick), g1, cert)
}

/// **(B) The reference names every such value, however the model's open choices fall**
/// (`exact_names_full`).
#[verifier::opaque]
pub open spec fn reference_names_full(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
) -> bool {
    forall|pick: Choices| #[trigger]
        choices_valid(p, g1, pick) ==> exact_names_full(decided(p, pick), g1, cert)
}

/// `exact_lens_ok` for every well-formed step graph: a property of the model and its policy alone
/// (it reads only the policy's exact functions).
#[verifier::opaque]
pub open spec fn exact_lens_all(p: OperatorSemantics, g1: OperatorGraph) -> bool {
    forall|step_graph: StepGraph| #[trigger]
        step_graph_wf(step_graph) ==> exact_lens_ok(p, g1, step_graph)
}

/// `pad_slices_ok` for every well-formed step graph: a property of the model, the certificate and
/// the policy alone (it reads only the policy's exact functions).
#[verifier::opaque]
pub open spec fn pad_slices_all(
    p: OperatorSemantics,
    g1: OperatorGraph,
    cert: RewriteCert,
) -> bool {
    forall|step_graph: StepGraph| #[trigger]
        step_graph_wf(step_graph) ==> pad_slices_ok(p, g1, cert, step_graph)
}

} // verus!
