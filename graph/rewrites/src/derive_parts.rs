//! **The optimized graph's expansions of partitioned, sliced and law-rewritten bases** (`derived`
//! holds the contract of an expansion and the other kinds). For a reference-graph node `b` with a
//! `Partition` rewrite whose operators the partition table lists, `build_partition_expansion` gives
//! sub 0 the combine and subs `1..=P` the parts, each equal to the core's
//! `expand_base(g1, cert, b)` there, with the lengths of the core's `derive`. `build_slice_table`
//! (`derive_slices`) makes one pass over the consumers and records which slice ops of which node
//! some part reads; `append_slices` appends a base's slice subs. `build_law_expansion`
//! (`derive_laws`) gives a law-rewritten base's expansion from the law table. A part's unsliced
//! input reads through `derived::find_rewired_source` (core `read_of`, fan-out independent).
//!
//! Every exit that builds no expansion returns a `GraphRefusal` with a fixed cause (the `CAUSE_*`
//! and `FEATURE_*` phrases below), at the reference-graph node.
//! `Unsupported(FEATURE_NON_CANONICAL_PARTS)`: a part list that is not canonical (`parts_canonical`
//! of coral-graph-ir: one interval per part, in order, covering the extent), at the node or at a
//! chained source, although the core allows any partition. `InputBounds`: a length or sub index
//! that does not fit 64 bits, or a source past the reference graph. `Admissible`: data the core's
//! `admissible_data` excludes (an unpriced partition, too few part or slice operators, a law
//! application the table does not list or whose nodes or length rules fall outside its base's own
//! subs); `derive_expansions` runs after the admissibility check, so these exits are reached only
//! by plain-cargo callers.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the named lifetime on a const"
)]
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use crate::places::*;
use crate::derive_laws::*;
use crate::derive_slices::*;
use crate::derived::*;
use coral_graph_ir::parts::*;
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
#[cfg(verus_keep_ghost)]
use crate::law_indices::*;
use coral_graph_ir::refusal::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- Refusals
/// A derived length or sub index does not fit 64 bits.
pub const CAUSE_LEN_FITS: &'static str = "a derived length or sub index does not fit 64 bits";

/// An input's source names a node past the reference graph.
pub const CAUSE_SOURCE_PAST_REFERENCE_GRAPH: &'static str =
    "an input's source names a node past G1";

/// The partition table does not list the node's partition (core `rewrite_ok` asks `part_ops` to).
pub const CAUSE_NO_PARTITION: &'static str =
    "the partition table does not list this node's partition";

/// The partition table lists fewer part operators than the partition has parts.
pub const CAUSE_PART_OPS_COUNT: &'static str =
    "the partition table lists fewer part operators than the node has parts";

/// A sliced input lists a different number of slice operators than the partition has parts.
pub const CAUSE_SLICE_OPS_COUNT: &'static str =
    "a sliced input does not list one slice operator per part";

/// The law table lists no application of the certificate's law at the node.
pub const CAUSE_NO_LAW: &'static str =
    "the law table lists no application of this law at this node";

/// A law application's node is not at its base, or is at a sub past the number of nodes that the
/// rewrite says (core `laws_wf`).
pub const CAUSE_LAW_NODE_SUB: &'static str =
    "a law application's node is outside the subs that its rewrite says";

/// A law application gives a length rule at its own node (sub 0); core `laws_wf` lists rules at
/// subs >= 1 only.
pub const CAUSE_LAW_RULE_SUB0: &'static str =
    "a law application gives a length rule at its own node (sub 0)";

/// A part list that is not canonical, which the core allows but this check does not decide.
pub const FEATURE_NON_CANONICAL_PARTS: &'static str =
    "a part list that is not one interval per part, in order, covering the extent";

/// A refusal at reference-graph node `b`.
pub(crate) fn fail(rule: GraphRule, cause: &'static str, b: u64) -> (r: GraphRefusal) {
    GraphRefusal::Failed { rule, cause, node: Some(NodeIx(b)), values: Vec::new() }
}

// ---------------------------------------------------------------- Small pieces
pub(crate) fn ops_same(a: &[u64], b: &[u64]) -> (r: bool)
    ensures
        r == (ops_den(a@) == ops_den(b@)),
{
    if a.len() != b.len() {
        assert(ops_den(a@).len() != ops_den(b@).len());
        return false;
    }
    let mut k: usize = 0;
    while k < a.len()
        invariant
            k <= a@.len(),
            a@.len() == b@.len(),
            forall|j: int| 0 <= j < k ==> a@[j] == b@[j],
        decreases a@.len() - k,
    {
        if a[k] != b[k] {
            assert(ops_den(a@)[k as int] != ops_den(b@)[k as int]);
            return false;
        }
        k += 1;
    }
    assert(ops_den(a@) =~= ops_den(b@));
    true
}

pub(crate) fn opt_ops_same(a: &Option<OpListData>, b: &Option<OpListData>) -> (r: bool)
    ensures
        r == (opt_ops(*a) == opt_ops(*b)),
{
    match (a, b) {
        (Some(x), Some(y)) => ops_same(&x.ops, &y.ops),
        (None, None) => true,
        _ => false,
    }
}

pub(crate) fn check_is_leaf(g: &GraphData, op: u64) -> (r: bool)
    ensures
        r == is_leaf(g.den(), OpId(op as nat)),
{
    proof {
        reveal(GraphData::den);
    }
    if op < g.kinds.len() as u64 {
        matches!(&g.kinds[op as usize], OpKindData::ClientInput | OpKindData::Weight)
    } else {
        false
    }
}

/// The partition operators of reference-graph node `s` under its own rewrite (core
/// `partition_ops_of`), for a canonical part list. `Err` when it cannot tell (a non-canonical
/// list).
pub(crate) fn find_partition<'a>(g: &'a GraphData, c: &[RewriteData], s: &NodeIdData) -> (r: Result<
    Option<&'a PartUseData>,
    GraphRefusal,
>)
    requires
        partition_table_canonical(g.parts@),
    ensures
        r matches Ok(o) ==> match o {
            Some(p) => partition_ops_of(g.den(), cert_den(c@), s.den()) == Some(p.den()),
            None => partition_ops_of(g.den(), cert_den(c@), s.den()) is None,
        },
{
    let ghost (g1, cert) = (g.den(), cert_den(c@));
    if s.sub != 0 || s.base.0 >= c.len() as u64 {
        assert(!cert.rewrites.contains_key(s.den()));
        return Ok(None);
    }
    assert(cert.rewrites.contains_key(s.den()) && cert.rewrites[s.den()]
        == c@[s.base.0 as int].den());
    proof {
        lemma_rewrite_of_data(c@, s.base.0 as nat);
        assert(s.den() == nid(s.base.0 as nat, 0));
    }
    match &c[s.base.0 as usize] {
        RewriteData::Partition { axis, extent, parts } => {
            let mut ps_steps: u64 = 0;
            if s.base.0 >= g.nodes.len() as u64 || !check_parts_canonical(
                parts,
                *extent,
                &mut ps_steps,
            ) {
                return Err(GraphRefusal::Unsupported(FEATURE_NON_CANONICAL_PARTS));
            }
            proof {
                lemma_reference_node(*g, s.base.0 as nat);
                lemma_g_partition(
                    *g,
                    OpId(g.nodes@[s.base.0 as int].op as nat),
                    axis.den(),
                    *extent as nat,
                    parts_den(parts@),
                );
            }
            assert(g1.nodes.contains_key(s.den()) && g1.nodes[s.den()]
                == g.nodes@[s.base.0 as int].den());
            let op = g.nodes[s.base.0 as usize].op;
            let mut ps_steps: u64 = 0;
            match part_lookup(&g.parts, op, axis, *extent, parts, &mut ps_steps) {
                Some(h) => Ok(Some(&g.parts[h])),
                None => Ok(None),
            }
        },
        _ => Ok(None),
    }
}

/// `rewrite_sub_count(cert, s)` (copies, parts, a law's added nodes, or 0), when it fits.
pub(crate) fn count_rewrite_subs(c: &[RewriteData], s: &NodeIdData) -> (r: u64)
    ensures
        r as nat == rewrite_sub_count(cert_den(c@), s.den()) || r == u64::MAX,
{
    let ghost cert = cert_den(c@);
    if s.sub != 0 || s.base.0 >= c.len() as u64 {
        assert(!cert.rewrites.contains_key(s.den()));
        return 0;
    }
    assert(cert.rewrites.contains_key(s.den()) && cert.rewrites[s.den()]
        == c@[s.base.0 as int].den());
    proof {
        lemma_rewrite_of_data(c@, s.base.0 as nat);
        assert(s.den() == nid(s.base.0 as nat, 0));
    }
    match &c[s.base.0 as usize] {
        RewriteData::Replicate { copies, .. } => *copies,
        RewriteData::Partition { parts, .. } => {
            assert(parts_den(parts@).len() == parts@.len());
            parts.len() as u64
        },
        RewriteData::ProvedLaw { added, .. } => *added,
        RewriteData::Identity => 0,
    }
}

// ---------------------------------------------------------------- Facts of the data's meaning
/// The reference graph's length at `v` is the data's length at `v`'s base (the same at every step),
/// or 0 past it.
pub(crate) proof fn lemma_g_lens(g: GraphData, v: ValueId)
    ensures
        (g.den().lens)(v) == if v.node.base < g.lens@.len() {
            g.lens@[v.node.base as int] as nat
        } else {
            0
        },
{
    reveal(GraphData::den);
}

/// The reference graph's partition prices are the data's partition table.
pub(crate) proof fn lemma_g_partition(
    g: GraphData,
    op: OpId,
    axis: PartitionAxis,
    extent: nat,
    ps: Seq<ISet<nat>>,
)
    ensures
        (g.den().laws.partition)(op, axis, extent, ps) == find(
            partition_table(g.parts@),
            (op, axis, extent, ps),
            partition_table(g.parts@).len(),
        ),
{
    reveal(GraphData::den);
    reveal(laws_den);
}

/// core's `part_input`, by case: chained, sliced, or read through `read_of`.
pub(crate) proof fn lemma_part_input_cases(
    g1: OperatorGraph,
    cert: RewriteCert,
    n: GraphNodeId,
    pd: PartitionOps,
    k: nat,
    i: int,
)
    ensures
        ({
            let inp = g1.nodes[n].inputs[i];
            part_input(g1, cert, n, pd, k, i) == if sliced(pd, i) {
                if chained(g1, cert, pd, inp.source, i) {
                    Input { source: nid(inp.source.base, k + 1), window: inp.window }
                } else {
                    Input {
                        source: slice_id(
                            cert,
                            base_id(inp.source),
                            pd.in_slices[i]->Some_0[k as int],
                        ),
                        window: inp.window,
                    }
                }
            } else {
                Input {
                    source: read_of(cert, n, nid(n.base, k + 1), i as nat, inp.source),
                    window: inp.window,
                }
            }
        }),
{
    reveal(part_input);
}

// ---------------------------------------------------------------- One part
/// **core's `part_input`**: input `i` of part `k` of partitioned reference-graph node `cb`
/// (operators `po`).
pub(crate) fn build_part_input(
    g: &GraphData,
    c: &[RewriteData],
    cb: usize,
    po: &PartUseData,
    k: usize,
    i: usize,
) -> (r: Result<InputData, GraphRefusal>)
    requires
        cert_sorted(c@),
        partition_table_canonical(g.parts@),
        cb < g.nodes@.len(),
        i < g.nodes@[cb as int].inputs@.len(),
        (k as u64) < u64::MAX,
    ensures
        r matches Ok(x) ==> x.den() == part_input(
            g.den(),
            cert_den(c@),
            reference_node_id(cb as u64),
            po.den(),
            k as nat,
            i as int,
        ),
{
    let ghost (g1, cert, pd) = (g.den(), cert_den(c@), po.den());
    let ghost n = reference_node_id(cb as u64);
    proof {
        lemma_reference_node(*g, cb as nat);
    }
    assert(g1.nodes.contains_key(n) && g1.nodes[n] == g.nodes@[cb as int].den());
    let inp = &g.nodes[cb].inputs[i];
    assert(g1.nodes[n].inputs[i as int] == inp.den());
    proof {
        lemma_part_input_cases(g1, cert, n, pd, k as nat, i as int);
    }
    let s = &inp.source;
    let ghost sd = s.den();
    assert(pd.in_slices.len() == po.in_slices@.len());
    if i < po.in_slices.len() {
        assert(pd.in_slices[i as int] == opt_ops(po.in_slices@[i as int]));
        match &po.in_slices[i] {
            Some(ol) => {
                let ops = &ol.ops;
                // Sliced: chained, or the source's slice node.
                let chained_now = match find_partition(g, c, s) {
                    Err(e) => {
                        return Err(e);
                    },
                    Ok(None) => false,
                    Ok(Some(ps)) => {
                        if s.base.0 >= g.nodes.len() as u64 {
                            return Err(
                                fail(
                                    GraphRule::InputBounds,
                                    CAUSE_SOURCE_PAST_REFERENCE_GRAPH,
                                    cb as u64,
                                ),
                            );
                        }
                        proof {
                            lemma_reference_node(*g, s.base.0 as nat);
                        }
                        assert(sd.sub == 0 && g1.nodes.contains_key(sd) && g1.nodes[sd]
                            == g.nodes@[s.base.0 as int].den());
                        !check_is_leaf(g, g.nodes[s.base.0 as usize].op) && ps.out_slices.is_some()
                            && opt_ops_same(&ps.out_slices, &po.in_slices[i])
                    },
                };
                assert(chained_now == chained(g1, cert, pd, sd, i as int));
                if chained_now {
                    return Ok(
                        InputData {
                            source: NodeIdData { base: NodeIx(s.base.0), sub: k as u64 + 1 },
                            edge: inp.edge,
                            lo: inp.lo,
                            hi: inp.hi,
                            pick: inp.pick,
                        },
                    );
                }
                if k >= ops.len() {
                    return Err(fail(GraphRule::Admissible, CAUSE_SLICE_OPS_COUNT, cb as u64));
                }
                let o = ops[k];
                let sb = NodeIdData { base: NodeIx(s.base.0), sub: 0 };
                assert(sb.den() == base_id(sd));
                let bc = count_rewrite_subs(c, &sb);
                if bc == u64::MAX || bc >= u64::MAX - 1 || o > u64::MAX - 1 - bc {
                    return Err(fail(GraphRule::InputBounds, CAUSE_LEN_FITS, s.base.0));
                }
                assert(ops_den(ops@)[k as int] == OpId(o as nat));
                Ok(
                    InputData {
                        source: NodeIdData { base: NodeIx(s.base.0), sub: bc + 1 + o },
                        edge: inp.edge,
                        lo: inp.lo,
                        hi: inp.hi,
                        pick: inp.pick,
                    },
                )
            },
            None => {
                let me = NodeIdData { base: NodeIx(cb as u64), sub: k as u64 + 1 };
                let cn = NodeIdData { base: NodeIx(cb as u64), sub: 0 };
                let (src, _st) = find_rewired_source(c, &cn, &me, i as u64, s);
                Ok(
                    InputData {
                        source: src,
                        edge: inp.edge,
                        lo: inp.lo,
                        hi: inp.hi,
                        pick: inp.pick,
                    },
                )
            },
        }
    } else {
        let me = NodeIdData { base: NodeIx(cb as u64), sub: k as u64 + 1 };
        let cn = NodeIdData { base: NodeIx(cb as u64), sub: 0 };
        let (src, _st) = find_rewired_source(c, &cn, &me, i as u64, s);
        Ok(InputData { source: src, edge: inp.edge, lo: inp.lo, hi: inp.hi, pick: inp.pick })
    }
}

/// **core's `part_node`**: part `k` of partitioned reference-graph node `cb`.
pub(crate) fn build_part_node(
    g: &GraphData,
    c: &[RewriteData],
    cb: usize,
    po: &PartUseData,
    k: usize,
) -> (r: Result<NodeData, GraphRefusal>)
    requires
        cert_sorted(c@),
        partition_table_canonical(g.parts@),
        cb < g.nodes@.len(),
        k < po.ops@.len(),
        (k as u64) < u64::MAX,
    ensures
        r matches Ok(x) ==> x.den() == part_node(
            g.den(),
            cert_den(c@),
            reference_node_id(cb as u64),
            po.den(),
            k as nat,
        ),
{
    let ghost (g1, cert, pd, n) = (g.den(), cert_den(c@), po.den(), reference_node_id(cb as u64));
    let nin = g.nodes[cb].inputs.len();
    let mut ins: Vec<InputData> = Vec::new();
    let mut i: usize = 0;
    while i < nin
        invariant
            cert_sorted(c@),
            partition_table_canonical(g.parts@),
            cb < g.nodes@.len(),
            (k as u64) < u64::MAX,
            k < po.ops@.len(),
            nin == g.nodes@[cb as int].inputs@.len(),
            i <= nin,
            ins@.len() == i,
            forall|j: int|
                0 <= j < i ==> (#[trigger] ins@[j]).den() == part_input(
                    g1,
                    cert,
                    n,
                    pd,
                    k as nat,
                    j,
                ),
            g1 == g.den() && cert == cert_den(c@) && pd == po.den() && n == reference_node_id(
                cb as u64,
            ),
        decreases nin - i,
    {
        match build_part_input(g, c, cb, po, k, i) {
            Ok(x) => ins.push(x),
            Err(e) => {
                return Err(e);
            },
        }
        i += 1;
    }
    let r = NodeData { op: po.ops[k], inputs: ins };
    proof {
        lemma_reference_node(*g, cb as nat);
    }
    assert(g1.nodes.contains_key(n) && g1.nodes[n] == g.nodes@[cb as int].den());
    assert(pd.parts[k as int] == OpId(po.ops@[k as int] as nat));
    assert(r.den().inputs =~= Seq::new(
        g1.nodes[n].inputs.len(),
        |j: int| part_input(g1, cert, n, pd, k as nat, j),
    ));
    Ok(r)
}

/// **core's `combine_node`**: op `combine`, reading parts `0..p` (subs `1..=p`) at the current
/// step.
pub(crate) fn build_combine_node(b: u64, combine: u64, p: u64) -> (r: NodeData)
    requires
        p < u64::MAX,
    ensures
        r.den() == combine_node(b as nat, OpId(combine as nat), p as nat),
{
    let mut ins: Vec<InputData> = Vec::new();
    let mut k: u64 = 0;
    while k < p
        invariant
            k <= p,
            p < u64::MAX,
            ins@.len() == k,
            forall|j: int|
                0 <= j < k ==> (#[trigger] ins@[j]).den() == (Input {
                    source: nid(b as nat, (j + 1) as nat),
                    window: now(),
                }),
        decreases p - k,
    {
        ins.push(
            InputData {
                source: NodeIdData { base: NodeIx(b), sub: k + 1 },
                edge: 0,
                lo: 0,
                hi: Some(1),
                pick: PickData::Each,
            },
        );
        k += 1;
    }
    let r = NodeData { op: combine, inputs: ins };
    assert(r.den().inputs =~= Seq::new(
        p as nat,
        |j: int| Input { source: nid(b as nat, (j + 1) as nat), window: now() },
    ));
    r
}

// ---------------------------------------------------------------- The expansion
/// The expansion of a partitioned base `b`: `expansion[sub]` is optimized-graph node `(b, sub)` for
/// `sub <= P`, and `lens[sub]` its length.
pub(crate) open spec fn partitioned_expansion_ok(
    g: GraphData,
    c: Seq<RewriteData>,
    b: nat,
    expansion: Seq<Option<NodeData>>,
    lens: Seq<u64>,
) -> bool {
    let (g1, cert, n) = (g.den(), cert_den(c), GraphNodeId { base: b, sub: 0 });
    &&& partition_ops_of(g1, cert, n) is Some
    &&& expansion.len() == rewrite_sub_count(cert, n) + 1 && lens.len() == expansion.len()
    &&& forall|sub: int|
        0 <= sub < expansion.len() ==> {
            &&& expand_base(g1, cert, n).contains_key(nid(b, sub as nat))
            &&& (#[trigger] expansion[sub]) matches Some(x) && x.den() == expand_base(
                g1,
                cert,
                n,
            )[nid(b, sub as nat)]
        }
    &&& forall|sub: int, t: StepId|
        #![trigger (derive(g1, cert).lens)(ValueId { step: t, node: nid(b, sub as nat) })]
        0 <= sub < lens.len() ==> (derive(g1, cert).lens)(
            ValueId { step: t, node: nid(b, sub as nat) },
        ) == lens[sub] as nat
}

/// The length of part `k` (sub `k + 1`) of a partition of a base of length `full`: along `Output`,
/// `full * width / extent`.
pub(crate) fn compute_part_len(
    full: u64,
    axis: &AxisData,
    parts: &[IntervalsData],
    extent: u64,
    k: usize,
    b: u64,
) -> (r: Result<u64, GraphRefusal>)
    requires
        parts_canonical(parts@, extent as int),
        k < parts@.len(),
    ensures
        r matches Ok(l) ==> l as nat == if axis.den() is Output {
            (full as nat * parts_den(parts@)[k as int].len() / extent as nat) as nat
        } else {
            full as nat
        },
{
    proof {
        reveal(parts_canonical);
        lemma_part_len(parts@, extent as int, k as int);
        lemma_canon_pos(parts@, extent as int);
    }
    match axis {
        AxisData::Output => {
            let (lo, hi) = parts[k].ranges[0];
            let w = (hi - lo) as u128;
            proof {
                vstd::arithmetic::mul::lemma_mul_upper_bound(
                    full as int,
                    u64::MAX as int,
                    w as int,
                    u64::MAX as int,
                );
                assert((u64::MAX as int) * (u64::MAX as int) <= u128::MAX);
            }
            let v = (full as u128) * w / (extent as u128);
            assert(w == width(parts@, k as int));
            if v > u64::MAX as u128 {
                return Err(fail(GraphRule::InputBounds, CAUSE_LEN_FITS, b));
            }
            Ok(v as u64)
        },
        _ => {
            assert(!(axis.den() is Output));
            Ok(full)
        },
    }
}

/// The parts `0..P` of partitioned base `b` (operators `po`) and their lengths.
pub(crate) fn build_part_nodes(
    g: &GraphData,
    c: &[RewriteData],
    b: usize,
    po: &PartUseData,
    pr: (&AxisData, u64, &[IntervalsData]),
    full: u64,
) -> (r: Result<(Vec<Option<NodeData>>, Vec<u64>), GraphRefusal>)
    requires
        cert_sorted(c@),
        partition_table_canonical(g.parts@),
        b < g.nodes@.len(),
        (pr.2@.len() as u64) + 1 < u64::MAX,
        po.ops@.len() >= pr.2@.len(),
        parts_canonical(pr.2@, pr.1 as int),
    ensures
        r matches Ok((ps, pl)) ==> {
            &&& ps@.len() == pr.2@.len() && pl@.len() == pr.2@.len()
            &&& forall|j: int|
                0 <= j < pr.2@.len() ==> ((#[trigger] ps@[j]) matches Some(x) && x.den()
                    == part_node(
                    g.den(),
                    cert_den(c@),
                    reference_node_id(b as u64),
                    po.den(),
                    j as nat,
                ))
            &&& forall|j: int|
                0 <= j < pr.2@.len() ==> (#[trigger] pl@[j]) as nat == if pr.0.den() is Output {
                    (full as nat * parts_den(pr.2@)[j].len() / pr.1 as nat) as nat
                } else {
                    full as nat
                }
        },
{
    let (axis, extent, parts) = pr;
    let ghost (g1, cert, pd, n) = (g.den(), cert_den(c@), po.den(), reference_node_id(b as u64));
    let np = parts.len();
    let mut ps: Vec<Option<NodeData>> = Vec::new();
    let mut pl: Vec<u64> = Vec::new();
    let mut k: usize = 0;
    while k < np
        invariant
            cert_sorted(c@),
            partition_table_canonical(g.parts@),
            b < g.nodes@.len(),
            np == parts@.len(),
            np as u64 + 1 < u64::MAX,
            po.ops@.len() >= np,
            parts_canonical(parts@, extent as int),
            k <= np,
            ps@.len() == k && pl@.len() == k,
            forall|j: int|
                0 <= j < k ==> ((#[trigger] ps@[j]) matches Some(x) && x.den() == part_node(
                    g1,
                    cert,
                    n,
                    pd,
                    j as nat,
                )),
            forall|j: int|
                0 <= j < k ==> (#[trigger] pl@[j]) as nat == if axis.den() is Output {
                    (full as nat * parts_den(parts@)[j].len() / extent as nat) as nat
                } else {
                    full as nat
                },
            g1 == g.den() && cert == cert_den(c@) && pd == po.den() && n == reference_node_id(
                b as u64,
            ),
        decreases np - k,
    {
        let x = match build_part_node(g, c, b, po, k) {
            Ok(x) => x,
            Err(e) => {
                return Err(e);
            },
        };
        let l = match compute_part_len(full, axis, parts, extent, k, b as u64) {
            Ok(l) => l,
            Err(e) => {
                return Err(e);
            },
        };
        ps.push(Some(x));
        pl.push(l);
        k += 1;
    }
    Ok((ps, pl))
}

/// **The expansion of a partitioned reference-graph node `b`**: the combine at sub 0 and the `P`
/// parts, with their lengths.
pub(crate) fn build_partition_expansion(g: &GraphData, c: &[RewriteData], b: usize) -> (r: Result<
    (Vec<Option<NodeData>>, Vec<u64>),
    GraphRefusal,
>)
    requires
        c@[b as int] is Partition,
        cert_sorted(c@),
        partition_table_canonical(g.parts@),
        b < g.nodes@.len(),
        b < c@.len(),
    ensures
        r matches Ok((expansion, lens)) ==> partitioned_expansion_ok(
            *g,
            c@,
            b as nat,
            expansion@,
            lens@,
        ),
{
    let ghost (g1, cert) = (g.den(), cert_den(c@));
    let ghost n = reference_node_id(b as u64);
    let bn = NodeIdData { base: NodeIx(b as u64), sub: 0 };
    assert(bn.den() == n);
    assert(cert.rewrites.contains_key(n) && cert.rewrites[n] == c@[b as int].den());
    let (axis, extent, parts) = match &c[b] {
        RewriteData::Partition { axis, extent, parts } => (axis, *extent, parts),
        _ => vstd::pervasive::unreached(),
    };
    let po = match find_partition(g, c, &bn) {
        Ok(Some(p)) => p,
        Ok(None) => return Err(fail(GraphRule::Admissible, CAUSE_NO_PARTITION, b as u64)),
        Err(e) => {
            return Err(e);
        },
    };
    let ghost pd = po.den();
    let mut ps_steps: u64 = 0;
    if !check_parts_canonical(parts, extent, &mut ps_steps) {
        return Err(GraphRefusal::Unsupported(FEATURE_NON_CANONICAL_PARTS));
    }
    let np = parts.len();
    if np as u64 >= u64::MAX - 1 {
        return Err(fail(GraphRule::InputBounds, CAUSE_LEN_FITS, b as u64));
    }
    if po.ops.len() < np {
        return Err(fail(GraphRule::Admissible, CAUSE_PART_OPS_COUNT, b as u64));
    }
    proof {
        assert(parts_den(parts@).len() == parts@.len());
    }
    let full: u64 = if b < g.lens.len() {
        g.lens[b]
    } else {
        0
    };
    let (mut ps, mut pl) = match build_part_nodes(g, c, b, po, (axis, extent, parts), full) {
        Ok(v) => v,
        Err(e) => {
            return Err(e);
        },
    };
    let mut expansion: Vec<Option<NodeData>> = Vec::new();
    let mut lens: Vec<u64> = Vec::new();
    expansion.push(Some(build_combine_node(b as u64, po.combine, np as u64)));
    lens.push(full);
    let ghost (ps0, pl0) = (ps@, pl@);
    expansion.append(&mut ps);
    lens.append(&mut pl);
    proof {
        assert forall|j: int| 1 <= j <= np implies ((#[trigger] expansion@[j]) matches Some(x)
            && x.den() == part_node(g1, cert, n, pd, (j - 1) as nat)) by {
            assert(expansion@[j] == ps0[j - 1]);
        }
        assert forall|j: int| 1 <= j <= np implies (#[trigger] lens@[j]) as nat
            == if axis.den() is Output {
            (full as nat * parts_den(parts@)[j - 1].len() / extent as nat) as nat
        } else {
            full as nat
        } by {
            assert(lens@[j] == pl0[j - 1]);
        }
    }
    proof {
        lemma_g_lens(*g, ValueId { step: StepId(0), node: n });
        assert(full as nat == (g.den().lens)(ValueId { step: StepId(0), node: n }));
        assert(c@[b as int] is Partition);
        lemma_partitioned_base(*g, c@, b as nat, expansion@, lens@, full);
    }
    Ok((expansion, lens))
}

/// The built expansion meets `partitioned_expansion_ok`: reveal `expand_base` and `expand_len` at
/// the expansion's subs.
pub(crate) proof fn lemma_partitioned_base(
    g: GraphData,
    c: Seq<RewriteData>,
    b: nat,
    expansion: Seq<Option<NodeData>>,
    lens: Seq<u64>,
    full: u64,
)
    requires
        b < g.nodes@.len(),
        b < c.len(),
        c[b as int] is Partition,
        partition_ops_of(g.den(), cert_den(c), GraphNodeId { base: b, sub: 0 }) is Some,
        full as nat == (g.den().lens)(
            ValueId { step: StepId(0), node: GraphNodeId { base: b, sub: 0 } },
        ),
        ({
            let (axis, extent, parts) = (
                c[b as int]->Partition_axis,
                c[b as int]->Partition_extent,
                c[b as int]->Partition_parts,
            );
            let (g1, cert, n) = (g.den(), cert_den(c), GraphNodeId { base: b, sub: 0 });
            let pd = partition_ops_of(g1, cert, n)->Some_0;
            let np = parts@.len();
            &&& parts_canonical(parts@, extent as int)
            &&& expansion.len() == np + 1 && lens.len() == np + 1
            &&& expansion[0] matches Some(x) && x.den() == combine_node(b, pd.combine, np as nat)
            &&& lens[0] == full
            &&& forall|j: int|
                1 <= j <= np ==> ((#[trigger] expansion[j]) matches Some(x) && x.den() == part_node(
                    g1,
                    cert,
                    n,
                    pd,
                    (j - 1) as nat,
                ))
            &&& forall|j: int|
                1 <= j <= np ==> (#[trigger] lens[j]) as nat == if axis.den() is Output {
                    (full as nat * parts_den(parts@)[j - 1].len() / extent as nat) as nat
                } else {
                    full as nat
                }
        }),
    ensures
        partitioned_expansion_ok(g, c, b, expansion, lens),
{
    reveal(GraphData::den);
    reveal(RewriteData::den);
    reveal(derive);
    reveal(added_len);
    let (g1, cert, n) = (g.den(), cert_den(c), GraphNodeId { base: b, sub: 0 });
    let (axis, extent, parts) = (
        c[b as int]->Partition_axis,
        c[b as int]->Partition_extent,
        c[b as int]->Partition_parts,
    );
    let pd = partition_ops_of(g1, cert, n)->Some_0;
    assert(cert.rewrites.contains_key(n) && cert.rewrites[n] == c[b as int].den());
    assert(rewrite_of(cert, n) == (Rewrite::Partition {
        axis: axis.den(),
        extent: extent as nat,
        parts: parts_den(parts@),
    }));
    assert(parts_den(parts@).len() == parts@.len());
    assert(rewrite_sub_count(cert, n) == parts@.len());
    lemma_canon_pos(parts@, extent as int);
    reveal(expand_base);
    reveal(expand_len);
    assert(part_ops(g1, n, axis.den(), extent as nat, parts_den(parts@)) == Some(pd));
    assert forall|sub: int| 0 <= sub < expansion.len() implies {
        &&& expand_base(g1, cert, n).contains_key(nid(b, sub as nat))
        &&& (#[trigger] expansion[sub]) matches Some(x) && x.den() == expand_base(g1, cert, n)[nid(
            b,
            sub as nat,
        )]
    } by {
        assert(nid(b, sub as nat).base == n.base);
    }
    assert forall|sub: int, t: StepId|
        #![trigger (derive(g1, cert).lens)(ValueId { step: t, node: nid(b, sub as nat) })]
        0 <= sub < lens.len() implies (derive(g1, cert).lens)(
        ValueId { step: t, node: nid(b, sub as nat) },
    ) == lens[sub] as nat by {
        let id = ValueId { step: t, node: nid(b, sub as nat) };
        assert(base_id(id.node) == n);
        assert((g1.lens)(ValueId { step: t, node: n }) == full as nat);
        if sub > 0 {
            assert(!(id.node.sub > rewrite_sub_count(cert, n)));
        }
    }
}

// ---------------------------------------------------------------- The base expansion of every kind
/// A partitioned expansion (`partitioned_expansion_ok`) is right on all its subs: they are
/// `expand_base`'s, and no slice sub is at or below `rewrite_sub_count`.
pub(crate) proof fn lemma_partitioned_expansion_ok(
    g: GraphData,
    c: Seq<RewriteData>,
    b: nat,
    expansion: Seq<Option<NodeData>>,
    lens: Seq<u64>,
)
    requires
        partitioned_expansion_ok(g, c, b, expansion, lens),
    ensures
        expansion_ok(g.den(), cert_den(c), b, expansion, lens, 0, expansion.len() as nat),
{
    reveal(expansion_ok);
    reveal(expansion_end);
    reveal(expand);
    reveal(is_slice_node);
    let (g1, cert, n) = (g.den(), cert_den(c), GraphNodeId { base: b, sub: 0 });
    assert(nid(b, 0) == n);
    assert forall|j: nat| 0 <= j < expansion.len() implies {
        &&& (expansion[j as int] is Some <==> expand(g1, cert, nid(b, 0)).contains_key(nid(b, j)))
        &&& expansion[j as int] matches Some(x) ==> x.den() == expand(g1, cert, nid(b, 0))[nid(
            b,
            j,
        )]
        &&& forall|s: StepId| #[trigger]
            (derive(g1, cert).lens)(ValueId { step: s, node: nid(b, j) }) == lens[j as int] as nat
    } by {
        assert(expansion[j as int] is Some);
        assert(!is_slice_node(g1, cert, n, nid(b, j)));
        assert forall|s: StepId| #[trigger]
            (derive(g1, cert).lens)(ValueId { step: s, node: nid(b, j) })
                == lens[j as int] as nat by {
            assert((derive(g1, cert).lens)(ValueId { step: s, node: nid(b, (j as int) as nat) })
                == lens[j as int] as nat);
        }
    }
}

/// An expansion right on `0..mid`, kept there, and right on `mid..len` is right on `0..len`.
pub(crate) proof fn lemma_expansion_join(
    g: OperatorGraph,
    c: RewriteCert,
    b: nat,
    old: (Seq<Option<NodeData>>, Seq<u64>),
    expansion: Seq<Option<NodeData>>,
    lens: Seq<u64>,
)
    requires
        expansion_ok(g, c, b, old.0, old.1, 0, old.0.len() as nat),
        expansion.len() >= old.0.len(),
        forall|j: int| 0 <= j < old.0.len() ==> expansion[j] == old.0[j] && lens[j] == old.1[j],
        expansion_ok(g, c, b, expansion, lens, old.0.len() as nat, expansion.len() as nat),
    ensures
        expansion_ok(g, c, b, expansion, lens, 0, expansion.len() as nat),
{
    reveal(expansion_ok);
    reveal(expansion_end);
    assert forall|j: nat| 0 <= j < expansion.len() implies {
        &&& (expansion[j as int] is Some <==> expand(g, c, nid(b, 0)).contains_key(nid(b, j)))
        &&& expansion[j as int] matches Some(x) ==> x.den() == expand(g, c, nid(b, 0))[nid(b, j)]
        &&& forall|s: StepId| #[trigger]
            (derive(g, c).lens)(ValueId { step: s, node: nid(b, j) }) == lens[j as int] as nat
    } by {
        if j < old.0.len() {
            assert(old.0[j as int] == expansion[j as int] && old.1[j as int] == lens[j as int]);
        }
    }
}

/// **The base expansion of `b`** (its own rewrite's subs `0..=rewrite_sub_count`, not a law): kept,
/// replicated or partitioned, with `expansion_ok` on them, and its steps.
pub(crate) fn base_expansion(g1: &GraphData, cert: &Vec<RewriteData>, b: usize) -> (r: Result<
    BuiltExpansion,
    GraphRefusal,
>)
    requires
        b < g1.nodes@.len(),
        cert@.len() <= g1.nodes@.len(),
        cert_sorted(cert@),
        partition_table_canonical(g1.parts@),
        !(rewrite_of(cert_den(cert@), nid(b as nat, 0)) is ProvedLaw),
    ensures
        r matches Ok((expansion, lens, _)) ==> expansion@.len() == rewrite_sub_count(
            cert_den(cert@),
            nid(b as nat, 0),
        ) + 1 && expansion_ok(
            g1.den(),
            cert_den(cert@),
            b as nat,
            expansion@,
            lens@,
            0,
            expansion@.len() as nat,
        ),
{
    proof {
        lemma_rewrite_of_data(cert@, b as nat);
    }
    let kind: u8 = if b < cert.len() {
        match &cert[b] {
            RewriteData::Replicate { .. } => 1,
            RewriteData::Partition { .. } => 2,
            _ => 0,
        }
    } else {
        0
    };
    if kind == 1 {
        replicate_expansion(g1, cert, b as u64)
    } else if kind == 2 {
        match build_partition_expansion(g1, cert, b) {
            Ok((expansion, lens)) => {
                proof {
                    lemma_partitioned_expansion_ok(*g1, cert@, b as nat, expansion@, lens@);
                    assert(nid(b as nat, 0) == (GraphNodeId { base: b as nat, sub: 0 }));
                }
                let n = expansion.len() as u64;
                Ok((expansion, lens, n))
            },
            Err(e) => Err(e),
        }
    } else {
        Ok(identity_expansion(g1, cert, b as u64))
    }
}

/// A right expansion's lengths are as long as its subs.
pub(crate) proof fn lemma_expansion_lens(
    g: OperatorGraph,
    c: RewriteCert,
    b: nat,
    expansion: Seq<Option<NodeData>>,
    lens: Seq<u64>,
    lo: nat,
    hi: nat,
)
    requires
        expansion_ok(g, c, b, expansion, lens, lo, hi),
    ensures
        lens.len() == expansion.len(),
{
    reveal(expansion_ok);
}

/// **Base `b`'s whole expansion**: its own rewrite's expansion, then its slice subs; with its
/// steps.
pub(crate) fn whole_expansion(
    g1: &GraphData,
    cert: &Vec<RewriteData>,
    st: &[NodeFractions],
    b: usize,
    law_index: Option<usize>,
) -> (r: Result<WholeExpansion, GraphRefusal>)
    requires
        b < cert@.len() ==> (cert@[b as int] matches RewriteData::ProvedLaw { law, .. }
            ==> law_found(g1.laws@, law, b as u64, g1.laws@.len(), law_index)),
        b < g1.nodes@.len(),
        cert@.len() <= g1.nodes@.len(),
        admissible_data(g1.den(), cert_den(cert@)),
        cert_sorted(cert@),
        partition_table_canonical(g1.parts@),
        slice_table_ok(*g1, cert@, st@),
    ensures
        r matches Ok((expansion, lens, _)) ==> expansion_ok(
            g1.den(),
            cert_den(cert@),
            b as nat,
            expansion@,
            lens@,
            0,
            expansion@.len() as nat,
        ) && expansion_end(g1.den(), cert_den(cert@), b as nat, expansion@.len() as nat),
{
    let ghost (g, c) = (g1.den(), cert_den(cert@));
    proof {
        lemma_rewrite_of_data(cert@, b as nat);
    }
    let is_law = b < cert.len() && matches!(&cert[b], RewriteData::ProvedLaw { .. });
    let own = if is_law {
        match build_law_expansion(g1, cert, b, law_index) {
            Ok((expansion, ln)) => Ok((expansion, ln, 0)),
            Err(e) => Err(e),
        }
    } else {
        base_expansion(g1, cert, b)
    };
    let (own, own_lens, n1) = match own {
        Ok(p) => p,
        Err(e) => {
            return Err(e);
        },
    };
    proof {
        lemma_expansion_lens(g, c, b as nat, own@, own_lens@, 0, own@.len() as nat);
    }
    let full = own_len(g1, b);
    let (expansion, ln) = (Places::of(own, None), Places::of(own_lens, full));
    let ghost (expansion0, ln0) = (expansion@, ln@);
    let (expansion, ln) = match append_slices(g1, cert, st, b, expansion, ln) {
        Ok(both) => both,
        Err(e) => {
            return Err(e);
        },
    };
    proof {
        lemma_expansion_join(g, c, b as nat, (expansion0, ln0), expansion@, ln@);
    }
    Ok((expansion, ln, n1))
}

} // verus!
