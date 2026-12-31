//! The data of a graph: a reference graph with its law tables (`GraphData`), the certificate of its
//! rewrites (`RewriteData`) and the registered specs that say what its numbers mean
//! (`RegisteredSpec`). Plain first-order data a builder writes. Every struct `FooData` has
//! `den(self)`, the core type `Foo` it stands for; `den` destructures the whole record with no
//! `..`, so a field added later fails to compile until `den` handles it. Builder input is
//! untrusted: the checks of `graph/verifier` refuse counts, overflow, duplicate ids and dangling
//! indices themselves.
//!
//! Representation choices:
//! - reference-graph node `base` is index `base` of `GraphData::nodes` (`sub == 0`); op and stage
//!   ids are indices too.
//! - The law environment is the finite table of the law applications the certificate uses.
use crate::ids::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Finite maps as pair lists
/// The value of the last of the first `n` pairs with key `k`.
// verus-lint: allow(no-new-open-spec): the pair-list lookup den uses for maps (last match wins); unfolded with den
pub open spec fn find<K, V>(s: Seq<(K, V)>, k: K, n: nat) -> Option<V>
    decreases n,
{
    if n == 0 {
        None
    } else if s[n - 1].0 == k {
        Some(s[n - 1].1)
    } else {
        find(s, k, (n - 1) as nat)
    }
}

/// The map a pair list denotes (a repeated key takes its last value).
// verus-lint: allow(no-new-open-spec): the map a pair list denotes; unfolded with den
pub open spec fn imap_of<K, V>(s: Seq<(K, V)>) -> IMap<K, V> {
    IMap::new(|k: K| find(s, k, s.len()) is Some, |k: K| find(s, k, s.len())->Some_0)
}

/// `find` returns a listed pair.
pub proof fn lemma_find<K, V>(s: Seq<(K, V)>, k: K, n: nat)
    requires
        n <= s.len(),
    ensures
        find(s, k, n) matches Some(v) ==> exists|i: int| 0 <= i < n && #[trigger] s[i] == (k, v),
        find(s, k, n) is None ==> forall|i: int| 0 <= i < n ==> (#[trigger] s[i]).0 != k,
    decreases n,
{
    if n > 0 {
        if s[n - 1].0 == k {
            assert(s[n - 1] == (k, s[n - 1].1));
        } else {
            lemma_find(s, k, (n - 1) as nat);
        }
    }
}

// ---------------------------------------------------------------- Graph and certificate
/// Plan data for the core's `GraphNodeId` (`den`).
#[derive(Clone)]
pub struct NodeIdData {
    /// Denotes the core field `base` (`den`).
    pub base: NodeIx,
    /// Denotes the core field `sub` (`den`).
    pub sub: u64,
}

impl NodeIdData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> GraphNodeId {
        let NodeIdData { base, sub } = self;
        GraphNodeId { base: base.0 as nat, sub: sub as nat }
    }
}

/// An optional number, as the core's `Option<nat>`.
// verus-lint: allow(no-new-open-spec): part of den (the denotation of a list or option field), unfolded with it
pub open spec fn opt_nat(o: Option<u64>) -> Option<nat> {
    match o {
        Some(x) => Some(x as nat),
        None => None,
    }
}

/// Plan data for the core's `Pick` (`den`): which steps of its range an input reads.
#[derive(Clone, Copy)]
pub enum PickData {
    /// The core's `Each` case (`den`).
    Each,
    /// The core's `Group` case (`den`).
    Group,
    /// The core's `Ends` case (`den`).
    Ends(u64),
}

impl PickData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Pick {
        match self {
            PickData::Each => Pick::Each,
            PickData::Group => Pick::Group,
            PickData::Ends(k) => Pick::Ends(k as nat),
        }
    }

    /// Each step of the range is read.
    pub fn is_each(&self) -> (r: bool)
        ensures
            r == (self.den() is Each),
    {
        matches!(self, PickData::Each)
    }
}

/// Plan data for the core's `Input` (`den`).
#[derive(Clone)]
pub struct InputData {
    /// Denotes the core field `source` (`den`).
    pub source: NodeIdData,
    /// Denotes the core field `edge` (`den`).
    pub edge: u64,
    /// Denotes the core field `lo` (`den`).
    pub lo: u64,
    /// Denotes the core field `hi` (`den`).
    pub hi: Option<u64>,
    /// Denotes the core field `pick` (`den`).
    pub pick: PickData,
}

impl InputData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> Input {
        let InputData { source, edge, lo, hi, pick } = self;
        Input {
            source: source.den(),
            window: DepWindow {
                edge: EdgeId(edge as nat),
                lo: lo as nat,
                hi: opt_nat(hi),
                pick: pick.den(),
            },
        }
    }
}

/// Plan data for the core's `GraphNode` (`den`).
#[derive(Clone)]
pub struct NodeData {
    /// Denotes the core field `op` (`den`).
    pub op: u64,
    /// Denotes the core field `inputs` (`den`).
    pub inputs: Vec<InputData>,
}

impl NodeData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> GraphNode {
        let NodeData { op, inputs } = self;
        GraphNode { op: OpId(op as nat), inputs: inputs@.map_values(|i: InputData| i.den()) }
    }
}

/// Plan data for the core's `OpKind` (`den`).
#[derive(Clone)]
pub enum OpKindData {
    /// The core's `ClientInput` case (`den`).
    ClientInput,
    /// The core's `Weight` case (`den`).
    Weight,
    /// The core's `Continuous` case (`den`).
    Continuous,
    /// The core's `Discrete` case (`den`).
    Discrete,
}

impl OpKindData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> OpKind {
        match self {
            OpKindData::ClientInput => OpKind::ClientInput,
            OpKindData::Weight => OpKind::Weight,
            OpKindData::Continuous => OpKind::Continuous,
            OpKindData::Discrete => OpKind::Discrete,
        }
    }
}

/// The length of an added node's value: `konst + coeff *` the length of `of`'s.
#[derive(Clone)]
pub struct LenRuleData {
    /// Denotes the core field `konst` (`den`).
    pub konst: u64,
    /// Denotes the core field `coeff` (`den`).
    pub coeff: u64,
    /// Denotes the core field `of` (`den`).
    pub of: NodeIdData,
}

impl LenRuleData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> LenRule {
        let LenRuleData { konst, coeff, of } = self;
        LenRule { konst: konst as nat, coeff: coeff as nat, of: of.den() }
    }
}

/// Law `law` applied at reference-graph node `node` gives the nodes `nodes`, with a length rule for
/// each added one.
#[derive(Clone)]
pub struct LawUseData {
    /// The law. With `node` it is the row's key in the law table (`key`).
    pub law: u64,
    /// The reference-graph node that the law replaces.
    pub node: u64,
    /// The nodes that the law gives, each with its id: the first map of `den`.
    pub nodes: Vec<(NodeIdData, NodeData)>,
    /// The length rules of the added nodes, by id: the second map of `den`.
    pub lens: Vec<(NodeIdData, LenRuleData)>,
}

impl LawUseData {
    /// The law table key: (law id, reference-graph node).
    // verus-lint: allow(no-new-open-spec): the law table key; unfolded with den
    pub open spec fn key(self) -> (LawId, GraphNodeId) {
        (LawId(self.law as nat), GraphNodeId { base: self.node as nat, sub: 0 })
    }

    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> (IMap<GraphNodeId, GraphNode>, IMap<GraphNodeId, LenRule>) {
        // Not in den: `law` and `node` are the table key (`key`), which `laws_den` reads through
        // `law_tab`.
        let LawUseData { law: _, node: _, nodes, lens } = self;
        (
            imap_of(nodes@.map_values(|p: (NodeIdData, NodeData)| (p.0.den(), p.1.den()))),
            imap_of(lens@.map_values(|p: (NodeIdData, LenRuleData)| (p.0.den(), p.1.den()))),
        )
    }
}

/// One part of a partition: the indices of half-open intervals `[lo, hi)`.
#[derive(Clone)]
pub struct IntervalsData {
    /// The intervals, as `(lo, hi)` pairs.
    pub ranges: Vec<(u64, u64)>,
}

/// A list of op ids (a partition's slice ops, one per part).
#[derive(Clone)]
pub struct OpListData {
    /// The op ids, in part order.
    pub ops: Vec<u64>,
}

/// The parts' index sets.
// verus-lint: allow(no-new-open-spec): part of den (the denotation of a list or option field), unfolded with it
pub open spec fn parts_den(parts: Seq<IntervalsData>) -> Seq<ISet<nat>> {
    parts.map_values(|p: IntervalsData| intervals_den(p.ranges@))
}

/// An optional axis's denotation.
// verus-lint: allow(no-new-open-spec): part of den (the denotation of a list or option field), unfolded with it
pub open spec fn opt_axis(o: Option<AxisData>) -> Option<PartitionAxis> {
    match o {
        Some(a) => Some(a.den()),
        None => None,
    }
}

/// The op ids that a list of numbers denotes, in its order.
// verus-lint: allow(no-new-open-spec): part of den (the denotation of a list or option field), unfolded with it
pub open spec fn ops_den(ops: Seq<u64>) -> Seq<OpId> {
    ops.map_values(|o: u64| OpId(o as nat))
}

/// An optional op list's denotation.
// verus-lint: allow(no-new-open-spec): part of den (the denotation of a list or option field), unfolded with it
pub open spec fn opt_ops(o: Option<OpListData>) -> Option<Seq<OpId>> {
    match o {
        Some(v) => Some(ops_den(v.ops@)),
        None => None,
    }
}

/// Splitting op `op` along `axis` over `0..extent` into `parts` uses the part ops `ops`, the
/// combine op `combine`, and the slice ops of the inputs read sliced and of the output.
#[derive(Clone)]
pub struct PartUseData {
    /// The op that is split. With `axis`, `extent` and `parts` it is the row's key in the partition
    /// table (`key`).
    pub op: u64,
    /// The axis along which it is split.
    pub axis: AxisData,
    /// The number of indices along the axis.
    pub extent: u64,
    /// The indices of each part.
    pub parts: Vec<IntervalsData>,
    /// The op of each part, in part order. Denotes the core field `parts` (`den`).
    pub ops: Vec<u64>,
    /// Denotes the core field `combine` (`den`).
    pub combine: u64,
    /// Denotes the core field `in_axes` (`den`).
    pub in_axes: Vec<Option<AxisData>>,
    /// Denotes the core field `in_slices` (`den`).
    pub in_slices: Vec<Option<OpListData>>,
    /// Denotes the core field `out_slices` (`den`).
    pub out_slices: Option<OpListData>,
}

impl PartUseData {
    /// The partition table key: (op, axis, extent, the index set of each part).
    // verus-lint: allow(no-new-open-spec): the law table key; unfolded with den
    pub open spec fn key(self) -> (OpId, PartitionAxis, nat, Seq<ISet<nat>>) {
        (OpId(self.op as nat), self.axis.den(), self.extent as nat, parts_den(self.parts@))
    }

    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> PartitionOps {
        // Not in den: `op`, `axis`, `extent` and `parts` are the table key (`key`), which
        // `laws_den` reads.
        let PartUseData {
            op: _,
            axis: _,
            extent: _,
            parts: _,
            ops,
            combine,
            in_axes,
            in_slices,
            out_slices,
        } = self;
        PartitionOps {
            parts: ops_den(ops@),
            combine: OpId(combine as nat),
            in_axes: in_axes@.map_values(|a: Option<AxisData>| opt_axis(a)),
            in_slices: in_slices@.map_values(|o: Option<OpListData>| opt_ops(o)),
            out_slices: opt_ops(out_slices),
        }
    }
}

/// The law table as the law environment reads it: each use keyed by (law, reference-graph node).
// verus-lint: allow(no-new-open-spec): part of den (the law environment's tables), unfolded with it
pub open spec fn law_tab(laws: Seq<LawUseData>) -> Seq<
    ((LawId, GraphNodeId), (IMap<GraphNodeId, GraphNode>, IMap<GraphNodeId, LenRule>)),
> {
    laws.map_values(|l: LawUseData| (l.key(), l.den()))
}

/// The law environment of two tables: a law applies at the nodes the first lists, and only to the
/// node the use was made for (the reference graph's node `nodes[n.base]`): for a graph whose node
/// `n` is another node, `apply` answers nothing, so `law_env_ok`, which asks every graph `apply`
/// answers for, judges only that node. A partition of an op is one the second table lists; nothing
/// else.
// verus-lint: allow(no-new-open-spec): part of den (the law environment's tables), unfolded with it
#[verifier::opaque]
pub open spec fn laws_den(
    laws: Seq<LawUseData>,
    parts: Seq<PartUseData>,
    nodes: Seq<NodeData>,
) -> LawEnv {
    let t = law_tab(laws);
    let q = parts.map_values(|p: PartUseData| (p.key(), p.den()));
    LawEnv {
        apply: |l: LawId, g: IMap<GraphNodeId, GraphNode>, n: GraphNodeId|
            if g.contains_key(n) && n.sub == 0 && n.base < nodes.len() && g[n]
                == nodes[n.base as int].den() {
                find(t, (l, n), t.len())
            } else {
                None
            },
        partition: |op: OpId, axis: PartitionAxis, extent: nat, ps: Seq<ISet<nat>>|
            find(q, (op, axis, extent, ps), q.len()),
    }
}

/// One stage of a graph: the nodes that a step of it instantiates, and those that it emits.
#[derive(Clone)]
pub struct StageData {
    /// The stage's nodes: its entry in the core field `stages` (`GraphData::den`).
    pub nodes: Vec<u64>,
    /// The nodes it emits, in order: its entry in the core field `outputs`, which has none for an
    /// empty list.
    pub outputs: Vec<u64>,
}

/// The id of node `base` of the reference graph. The optimized graph keeps it for that node.
// verus-lint: allow(no-new-open-spec): the reference graph's node id of a base index; a one-line name the checks share
pub open spec fn reference_node_id(base: u64) -> GraphNodeId {
    GraphNodeId { base: base as nat, sub: 0 }
}

/// Plan data for the core's `OperatorGraph` (`den`).
#[derive(Clone)]
pub struct GraphData {
    /// Denotes the core field `nodes` (`den`).
    pub nodes: Vec<NodeData>,
    /// Denotes the core field `kinds` (`den`).
    pub kinds: Vec<OpKindData>,
    /// The law table. Denotes the core field `laws`, together with `parts` (`laws_den`).
    pub laws: Vec<LawUseData>,
    /// The partition table, the other half of the core field `laws`.
    pub parts: Vec<PartUseData>,
    /// Denotes the core field `stages` (`den`).
    pub stages: Vec<StageData>,
    /// The element count of node `base`'s value, the same at every step.
    pub lens: Vec<u64>,
    /// The padding the reference graph declares (core `model::graph::PaddingSpec`); a model with no
    /// padded window leaves it empty.
    pub padding: PaddingSpecData,
}

/// A padded edge: its base edge and how many padding steps a window on it may reach (core
/// `model::graph::PadEdge`).
#[derive(Clone)]
pub struct PadEdgeData {
    /// Denotes the core field `base` (`den`).
    pub base: u64,
    /// Denotes the core field `steps` (`den`).
    pub steps: u64,
}

impl PadEdgeData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> PadEdge {
        let PadEdgeData { base, steps } = self;
        PadEdge { base: EdgeId(base as nat), steps: steps as nat }
    }
}

/// The padding of the reference graph: the stage of the padding steps, and the padded edges by edge
/// id (core `model::graph::PaddingSpec`).
#[derive(Clone)]
pub struct PaddingSpecData {
    /// Denotes the core field `pad` (`den`).
    pub pad: Option<u64>,
    /// Denotes the core field `padded`, as (edge, padded edge) pairs; a repeated edge takes its
    /// last entry.
    pub padded: Vec<(u64, PadEdgeData)>,
}

impl PaddingSpecData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> PaddingSpec {
        let PaddingSpecData { pad, padded } = self;
        PaddingSpec {
            pad: match pad {
                Some(s) => Some(StageId(s as nat)),
                None => None,
            },
            padded: imap_of(
                padded@.map_values(|p: (u64, PadEdgeData)| (EdgeId(p.0 as nat), p.1.den())),
            ),
        }
    }
}

impl GraphData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    #[verifier::opaque]
    pub open spec fn den(self) -> OperatorGraph {
        let GraphData { nodes, kinds, laws, parts, stages, lens, padding: hist } = self;
        OperatorGraph {
            nodes: IMap::new(
                |n: GraphNodeId| n.sub == 0 && n.base < nodes@.len(),
                |n: GraphNodeId| nodes@[n.base as int].den(),
            ),
            kinds: IMap::new(|o: OpId| o.0 < kinds@.len(), |o: OpId| kinds@[o.0 as int].den()),
            laws: laws_den(laws@, parts@, nodes@),
            stages: IMap::new(
                |s: StageId| s.0 < stages@.len(),
                |s: StageId|
                    ISet::new(
                        |n: GraphNodeId|
                            exists|i: int|
                                0 <= i < stages@[s.0 as int].nodes@.len() && n == reference_node_id(
                                    #[trigger] stages@[s.0 as int].nodes@[i],
                                ),
                    ),
            ),
            // A stage that emits nothing has no entry (core's pad_stage_ok asks this of the padding
            // stage).
            outputs: IMap::new(
                |s: StageId| s.0 < stages@.len() && stages@[s.0 as int].outputs@.len() > 0,
                |s: StageId| stages@[s.0 as int].outputs@.map_values(|b: u64| reference_node_id(b)),
            ),
            lens: |v: ValueId|
                if v.node.base < lens@.len() {
                    lens@[v.node.base as int] as nat
                } else {
                    0
                },
            padding: hist.den(),
        }
    }
}

/// Plan data for the core's `PartitionAxis` (`den`).
#[derive(Clone)]
pub enum AxisData {
    /// The core's `Output` case (`den`).
    Output,
    /// The core's `Reduction` case (`den`).
    Reduction,
    /// The core's `Expert` case (`den`).
    Expert,
}

impl AxisData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> PartitionAxis {
        match self {
            AxisData::Output => PartitionAxis::Output,
            AxisData::Reduction => PartitionAxis::Reduction,
            AxisData::Expert => PartitionAxis::Expert,
        }
    }
}

/// The indices of a list of half-open intervals.
// verus-lint: allow(no-new-open-spec): part of den (the denotation of a list or option field), unfolded with it
#[verifier::opaque]
pub open spec fn intervals_den(p: Seq<(u64, u64)>) -> ISet<nat> {
    ISet::new(|x: nat| exists|i: int| 0 <= i < p.len() && (#[trigger] p[i]).0 <= x < p[i].1)
}

/// Input `input` of node `consumer` reads copy `copy`.
#[derive(Clone)]
pub struct UseData {
    /// Denotes the core field `consumer` (`den`).
    pub consumer: NodeIdData,
    /// Denotes the core field `input` (`den`).
    pub input: u64,
    /// The copy it reads: the second half of `den`.
    pub copy: u64,
}

impl UseData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> (ConsumerUse, nat) {
        let UseData { consumer, input, copy } = self;
        (ConsumerUse { consumer: consumer.den(), input: input as nat }, copy as nat)
    }
}

/// Plan data for the core's `Rewrite` (`den`).
#[derive(Clone)]
pub enum RewriteData {
    /// The core's `Identity` case (`den`).
    Identity,
    /// The core's `Partition` case (`den`).
    Partition {
        /// Denotes the core field `axis` (`den`).
        axis: AxisData,
        /// Denotes the core field `extent` (`den`).
        extent: u64,
        /// Denotes the core field `parts` (`den`).
        parts: Vec<IntervalsData>,
    },
    /// The core's `Replicate` case (`den`).
    Replicate {
        /// Denotes the core field `copies` (`den`).
        copies: u64,
        /// Denotes the core field `uses` (`den`).
        uses: Vec<UseData>,
    },
    /// The core's `ProvedLaw` case (`den`).
    ProvedLaw {
        /// Denotes the core field `law` (`den`).
        law: u64,
        /// Denotes the core field `added` (`den`).
        added: u64,
    },
}

impl RewriteData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    #[verifier::opaque]
    pub open spec fn den(self) -> Rewrite {
        match self {
            RewriteData::Identity => Rewrite::Identity,
            RewriteData::Partition { axis, extent, parts } => Rewrite::Partition {
                axis: axis.den(),
                extent: extent as nat,
                parts: parts_den(parts@),
            },
            RewriteData::Replicate { copies, uses } => Rewrite::Replicate {
                copies: copies as nat,
                uses: imap_of(uses@.map_values(|u: UseData| u.den())),
            },
            RewriteData::ProvedLaw { law, added } => Rewrite::ProvedLaw {
                law: LawId(law as nat),
                added: added as nat,
            },
        }
    }
}

/// Entry `base` is the rewrite of reference-graph node `base`.
// verus-lint: allow(no-new-open-spec): part of den (the denotation of a list or option field), unfolded with it
pub open spec fn cert_den(c: Seq<RewriteData>) -> RewriteCert {
    RewriteCert {
        rewrites: IMap::new(
            |n: GraphNodeId| n.sub == 0 && n.base < c.len(),
            |n: GraphNodeId| c[n.base as int].den(),
        ),
    }
}

/// A registered spec: its id (`org.name/kind`) and its attributes.
#[derive(Clone)]
pub struct RegisteredSpec {
    /// The spec's registered id.
    pub id: String,
    /// Its attributes: numbers whose meaning the operator, codec or rule says.
    pub attributes: Vec<u64>,
}

// ---------------------------------------------------------------- A law use answers for its own
// node only
/// On the reference graph's own node map, a law use answers as the table says.
pub proof fn lemma_law_apply_reference_graph(g: GraphData, l: LawId, n: GraphNodeId)
    requires
        n.sub == 0,
        n.base < g.nodes@.len(),
    ensures
        (g.den().laws.apply)(l, g.den().nodes, n) == find(law_tab(g.laws@), (l, n), g.laws@.len()),
{
    reveal(GraphData::den);
    reveal(laws_den);
    assert(g.den().nodes.contains_key(n));
}

/// On a graph whose node `n` is not the reference graph's node `n`, no law use answers.
pub proof fn lemma_law_apply_other(
    g: GraphData,
    l: LawId,
    n: GraphNodeId,
    other: IMap<GraphNodeId, GraphNode>,
)
    requires
        n.sub == 0,
        n.base < g.nodes@.len(),
        other.contains_key(n),
        other[n] != g.nodes@[n.base as int].den(),
    ensures
        (g.den().laws.apply)(l, other, n) is None,
{
    reveal(GraphData::den);
    reveal(laws_den);
}

// ---------------------------------------------------------------- A stage that emits nothing has
// no outputs entry
/// A listed stage with an empty output list (a padding stage) is not in the graph's `outputs`, as
/// core's `pad_stage_ok` asks; a stage that emits is.
pub proof fn lemma_silent_stage(g: GraphData, s: nat)
    requires
        s < g.stages@.len(),
    ensures
        g.den().outputs.contains_key(StageId(s)) <==> g.stages@[s as int].outputs@.len() > 0,
{
    reveal(GraphData::den);
}

} // verus!
