//! The model argument of `verify_plan`: what the target gives from its `ModelSpec`, never the plan
//! builder. The graph is the reference graph (Rule::Model checks that the plan's reference graph is
//! this graph), and the weight sources say which checkpoint tensors hold each weight leaf. A
//! builder that chose the names could swap two tensors of one shape and every other check would
//! still pass, so the rows come from the model.
use coral_graph_ir::data::*;
use crate::data::*;
use coral_graph_ir::ids::NodeIx;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use vstd::prelude::*;

verus! {

/// One tensor of the checkpoint: its name and its own shape.
pub struct CheckpointTensorData {
    /// The tensor's name, as the checkpoint's index stores it.
    pub name: String,
    /// The tensor's shape as stored (outermost dimension first); a transposed tensor has the same
    /// element count but a different shape.
    pub shape: Vec<u64>,
}

/// The scales of a weight stored as codes, a tensor for each of the codes' tensors: the code at row
/// `i`, column `j` of a tensor has the scale at row `i / block_rows`, column `j / block_cols` of
/// the scales' tensor of the same number.
pub struct WeightScalesData {
    /// The scales' tensors, one for each tensor of codes, in the same order. The shape of each is
    /// rows of blocks, then blocks of a row.
    pub tensors: Vec<CheckpointTensorData>,
    /// The checkpoint's dtype text for each of them (for example `F32`).
    pub dtype: String,
    /// The rows of codes that one scale covers.
    pub block_rows: u64,
    /// The columns of codes that one scale covers.
    pub block_cols: u64,
}

/// One weight leaf of the model's graph and the checkpoint tensors that hold it, one after another:
/// most have one, and the matrices of a layer's experts, each a tensor of its own in the file, can
/// be one leaf.
pub struct WeightSourceData {
    /// The weight-kind node of the graph.
    pub node: NodeIx,
    /// The checkpoint's tensors, in the order in which the leaf has their elements. Their shapes
    /// differ at most in the outermost dimension. The order is the model's word, as a name is: no
    /// check can tell two tensors of one shape apart.
    pub tensors: Vec<CheckpointTensorData>,
    /// The checkpoint's dtype text for each of the tensors (for example `BF16`).
    pub dtype: String,
    /// The codec the weight is read with, by its registered id and words (a core `DType` gives only
    /// the width, so bf16 and fp16 differ only here). Not an index into the plan's codec table: the
    /// builder writes that table, so an index would let it change what the model's row means. With
    /// scales it is a format of two cells, a code and its scale as the checkpoint has them; what
    /// stands on a device is that format's loaded form.
    pub codec: RegisteredSpec,
    /// The scales of a weight whose tensor holds codes; `None` where one tensor holds the whole
    /// weight.
    pub scales: Option<WeightScalesData>,
}

/// How the bytes of one node are read where the client or the decoding meets the model: a client
/// input, or an output node.
pub struct LeafCodecData {
    /// The node of the graph.
    pub node: NodeIx,
    /// The codec of its bytes, by registered id and words (as for a weight, not an index into the
    /// plan's table).
    pub codec: RegisteredSpec,
}

/// The model argument: the reference graph, what its operations mean, its decoding, and its weight
/// sources, from the target's `ModelSpec`.
pub struct ModelData {
    /// The model's graph, the reference graph. Its law and split tables are empty: those rows are
    /// the plan's to choose.
    pub graph: GraphData,
    /// What each operation of the graph means: operation `i` of `graph.kinds` is the library's
    /// operation of this id and words. The plan lists the same rows first and may append its own
    /// (slices, combines).
    pub ops: Vec<RegisteredSpec>,
    /// The step rules the model is decoded with. A row names the graph's output node, so the plan's
    /// are the same.
    pub decode: Vec<RegisteredSpec>,
    /// One row per weight leaf, at most one per node.
    pub weights: Vec<WeightSourceData>,
    /// One row for each client input and each output node of a stage, at most one per node.
    pub leaves: Vec<LeafCodecData>,
}

/// Node `b` of the model's graph is a weight.
// verus-lint: allow(no-new-open-spec): part of weights_ok, which callers read as stated
pub open spec fn is_weight(g: GraphData, b: int) -> bool {
    let op = g.nodes@[b].op as int;
    0 <= b < g.nodes@.len() && op < g.kinds@.len() && g.kinds@[op] is Weight
}

/// The number of elements of a tensor of this shape.
// verus-lint: allow(no-new-open-spec): part of weights_ok, which callers read as stated
pub open spec fn elements(shape: Seq<u64>) -> int
    decreases shape.len(),
{
    if shape.len() == 0 {
        1
    } else {
        elements(shape.drop_last()) * shape.last()
    }
}

/// The number of elements of the tensors together.
// verus-lint: allow(no-new-open-spec): part of weights_ok, which callers read as stated
pub open spec fn elements_of(tensors: Seq<CheckpointTensorData>) -> int
    decreases tensors.len(),
{
    if tensors.len() == 0 {
        0
    } else {
        elements_of(tensors.drop_last()) + elements(tensors.last().shape@)
    }
}

/// Two shapes differ at most in the outermost dimension.
// verus-lint: allow(no-new-open-spec): part of weights_ok, which callers read as stated
#[verifier::opaque]
pub open spec fn same_inner(a: Seq<u64>, b: Seq<u64>) -> bool {
    a.len() == b.len() && forall|d: int| 1 <= d < a.len() ==> #[trigger] a[d] == b[d]
}

/// Every tensor's shape differs from the first's at most in the outermost dimension.
// verus-lint: allow(no-new-open-spec): part of weights_ok, which callers read as stated
#[verifier::opaque]
pub open spec fn tensors_alike(tensors: Seq<CheckpointTensorData>) -> bool {
    forall|p: int|
        0 <= p < tensors.len() ==> same_inner((#[trigger] tensors[p]).shape@, tensors[0].shape@)
}

/// A row names a weight of the graph and at least one tensor, its tensors' shapes differ at most in
/// the outermost dimension, and they have together as many elements as the weight. That it names no
/// tensor twice is not said here: the loader decides it when it finds the tensors, and refuses the
/// row with both places.
// verus-lint: allow(no-new-open-spec): part of weights_ok, which callers read as stated
pub open spec fn weight_source_ok(g: GraphData, row: WeightSourceData) -> bool {
    let b = row.node.0 as int;
    &&& is_weight(g, b) && b < g.lens@.len()
    &&& row.tensors@.len() > 0 && tensors_alike(row.tensors@)
    &&& elements_of(row.tensors@) == g.lens@[b]
}

/// Every weight of `m.graph` has exactly one row, and each row's tensors have as many elements as
/// its weight.
// verus-lint: allow(no-new-open-spec): part of what a verified result carries, which callers read as stated
#[verifier::opaque]
pub open spec fn weights_ok(m: ModelData) -> bool {
    &&& forall|i: int|
        0 <= i < m.weights@.len() ==> weight_source_ok(m.graph, #[trigger] m.weights@[i])
    &&& forall|i: int, j: int|
        0 <= i < j < m.weights@.len() ==> (#[trigger] m.weights@[i]).node != (
        #[trigger] m.weights@[j]).node
    &&& forall|b: int| #[trigger]
        is_weight(m.graph, b) ==> exists|i: int|
            0 <= i < m.weights@.len() && (#[trigger] m.weights@[i]).node.0 == b
}

/// Two table rows with the same meaning: one registered id, the same words.
// verus-lint: allow(no-new-open-spec): part of model_matches, which callers read as stated
pub open spec fn same_spec(a: RegisteredSpec, b: RegisteredSpec) -> bool {
    a.id@ == b.id@ && a.attributes@ == b.attributes@
}

/// Graph `g`, a plan's, is the model's graph `k`, but for the law environment and for operations
/// the plan adds after the model's. Every node uses one of the model's operations, so an added one
/// never gives a node of the model its meaning.
// verus-lint: allow(no-new-open-spec): part of model_matches, which callers read as stated
#[verifier::opaque]
pub open spec fn operator_graph_matches(g: OperatorGraph, k: OperatorGraph) -> bool {
    &&& g == (OperatorGraph { kinds: g.kinds, laws: g.laws, ..k })
    &&& forall|o: OpId| #[trigger]
        k.kinds.contains_key(o) ==> g.kinds.contains_key(o) && g.kinds[o] == k.kinds[o]
    &&& forall|n: GraphNodeId| #[trigger]
        k.nodes.contains_key(n) ==> k.kinds.contains_key(k.nodes[n].op)
}

/// The plan's tables give the model's operations and decoding the model's meaning. Rows the plan
/// adds are reached only through rewrites the certificate check accepts, since no node of the model
/// uses them (`operator_graph_matches`): the model has a row for each of its operations, the plan's
/// table starts with those rows, and the decode rows are the same.
// verus-lint: allow(no-new-open-spec): part of model_matches, which callers read as stated
#[verifier::opaque]
pub open spec fn meanings_match(m: ModelData, p: PolicyData) -> bool {
    &&& m.ops@.len() == m.graph.kinds@.len() <= p.ops@.len()
    &&& forall|i: int| 0 <= i < m.ops@.len() ==> same_spec(p.ops@[i], #[trigger] m.ops@[i])
    &&& m.decode@.len() == p.decode@.len() && forall|i: int|
        0 <= i < m.decode@.len() ==> same_spec(p.decode@[i], #[trigger] m.decode@[i])
}

/// Node `b` is where the client or the decoding meets the model: a client input, or an output of
/// some stage.
// verus-lint: allow(no-new-open-spec): part of leaves_ok, which callers read as stated
#[verifier::opaque]
pub open spec fn is_boundary(g: GraphData, b: int) -> bool {
    ||| 0 <= b < g.nodes@.len() && g.nodes@[b].op < g.kinds@.len()
        && g.kinds@[g.nodes@[b].op as int] is ClientInput
    ||| exists|s: int, i: int|
        0 <= s < g.stages@.len() && 0 <= i < g.stages@[s].outputs@.len()
            && #[trigger] g.stages@[s].outputs@[i] == b
}

/// Every client input and every output node has a row, and no node has two.
// verus-lint: allow(no-new-open-spec): part of what a verified result carries, which callers read as stated
#[verifier::opaque]
pub open spec fn leaves_ok(m: ModelData) -> bool {
    &&& forall|i: int, j: int|
        0 <= i < j < m.leaves@.len() ==> (#[trigger] m.leaves@[i]).node != (
        #[trigger] m.leaves@[j]).node
    &&& forall|b: int| #[trigger]
        is_boundary(m.graph, b) ==> exists|i: int|
            0 <= i < m.leaves@.len() && (#[trigger] m.leaves@[i]).node.0 == b
}

/// Codec number `codec` means, in the plan's table, what `row` says.
// verus-lint: allow(no-new-open-spec): part of model_matches, which callers read as stated
pub open spec fn means(p: PolicyData, codec: u64, spec: RegisteredSpec) -> bool {
    codec < p.codecs@.len() && same_spec(p.codecs@[codec as int], spec)
}

/// Codec number `codec` is, in the plan's table, the one that a view of the row's weight names.
/// With scales the row says how the checkpoint has them, and a view may name another form of the
/// same format; the loader, which has the formats, asks the load plan's entry for the loaded form,
/// and every later view is one that an entry or an output stores.
// verus-lint: allow(no-new-open-spec): part of model_matches, which callers read as stated
pub open spec fn views_as(p: PolicyData, codec: u64, row: WeightSourceData) -> bool {
    match row.scales {
        None => means(p, codec, row.codec),
        Some(_) => codec < p.codecs@.len() && p.codecs@[codec as int].id@ == row.codec.id@,
    }
}

/// A view of `target`'s node with codec number `codec` reads the bytes as the model says, if the
/// model has a row for the node.
// verus-lint: allow(no-new-open-spec): part of model_matches, which callers read as stated
#[verifier::opaque]
pub open spec fn codec_ok(m: ModelData, p: PolicyData, codec: u64, target: TargetData) -> bool {
    target.node.sub == 0 ==> {
        &&& forall|i: int|
            0 <= i < m.weights@.len() && (#[trigger] m.weights@[i]).node == target.node.base
                ==> views_as(p, codec, m.weights@[i])
        &&& forall|i: int|
            0 <= i < m.leaves@.len() && (#[trigger] m.leaves@[i]).node == target.node.base
                ==> means(p, codec, m.leaves@[i].codec)
    }
}

/// Fact `a`, if it stores a node, does so in the node's codec.
// verus-lint: allow(no-new-open-spec): part of model_matches, which callers read as stated
pub open spec fn fact_codec_ok(m: ModelData, p: PolicyData, a: AssertData) -> bool {
    a matches AssertData::Stores { view, target } ==> codec_ok(m, p, view.codec, target)
}

/// Every port and every output of unit `u` views its node in the node's codec.
// verus-lint: allow(no-new-open-spec): part of model_matches, which callers read as stated
#[verifier::opaque]
pub open spec fn unit_codecs_ok(m: ModelData, d: DeploymentData, u: UnitData) -> bool {
    u.contract.0 < d.contracts@.len() ==> {
        let (k, to) = (d.contracts@[u.contract.0 as int], u.binding);
        &&& forall|i: int|
            0 <= i < k.inputs@.len() && i < to.inputs@.len() ==> codec_ok(
                m,
                d.policy,
                k.inputs@[i].view.codec,
                #[trigger] to.inputs@[i],
            )
        &&& forall|i: int|
            0 <= i < k.outputs@.len() && i < to.outputs@.len() ==> codec_ok(
                m,
                d.policy,
                k.outputs@[i].view.codec,
                #[trigger] to.outputs@[i],
            )
    }
}

/// Wherever plan `p` views a node the model has a codec spec for, it uses that codec: on entry, on
/// exit and in every unit.
// verus-lint: allow(no-new-open-spec): part of model_matches, which callers read as stated
#[verifier::opaque]
pub open spec fn plan_codecs_ok(m: ModelData, d: DeploymentData, p: PlanData) -> bool {
    &&& forall|i: int|
        0 <= i < p.entry@.len() ==> fact_codec_ok(m, d.policy, #[trigger] p.entry@[i])
    &&& forall|i: int| 0 <= i < p.exit@.len() ==> fact_codec_ok(m, d.policy, #[trigger] p.exit@[i])
    &&& forall|i: int| 0 <= i < p.units@.len() ==> unit_codecs_ok(m, d, #[trigger] p.units@[i])
}

/// The model's rows are well formed, and every plan reads and writes the bytes of the weights, the
/// client inputs and the output nodes as they say.
// verus-lint: allow(no-new-open-spec): part of model_matches, which callers read as stated
#[verifier::opaque]
pub open spec fn codecs_match(m: ModelData, d: DeploymentData) -> bool {
    &&& weights_ok(m)
    &&& leaves_ok(m)
    &&& forall|p: int| 0 <= p < d.plans@.len() ==> plan_codecs_ok(m, d, #[trigger] d.plans@[p])
}

/// **The plan is about the model** (Rule::Model, checked by `check_model` in `coral-plan-units`).
/// It reads the plan data itself: what an operation or codec number means is in the plan's tables,
/// which the builder writes and `den` leaves out.
// verus-lint: allow(no-new-open-spec): part of what a verified result carries, which callers read as stated
pub open spec fn model_matches(m: ModelData, d: DeploymentData) -> bool {
    &&& operator_graph_matches(d.reference_graph.den(), m.graph.den())
    &&& meanings_match(m, d.policy)
    &&& codecs_match(m, d)
}

} // verus!
