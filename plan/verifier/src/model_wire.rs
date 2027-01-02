//! The reference model as plain data (`coral_plan_schema::model::ModelWire`) turned into the
//! checked `ModelData`, with a proof that nothing changed. The claim speaks of the model, and a
//! swapped weight name or a lost node would give a true theorem about another model that no later
//! check refuses: the model is not a proposal, as a plan is. So its conversion must be proved, and
//! `model_of` promises `same_model`.
//!
//! What "the same" says: a number, an optional number and an enum case are equal; a text has the
//! same characters; a list has the same length and the same item at every index. Each relation
//! takes both structs apart with every field named and no `..`, so a field added on either side
//! fails to compile until the relation names it. Naming it is not enough: whoever adds a field also
//! writes its equation here.
//!
//! The type specifications here are the transparent form, which states nothing: Verus reads the
//! real fields of the plain types, all of them public. Nothing in this file is trusted.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use coral_graph_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::model::{
    LeafCodecData, ModelData, WeightScalesData, CheckpointTensorData, WeightSourceData,
};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::{
    LeafCodecWire, ModelWire, WeightScalesWire, CheckpointTensorWire, WeightSourceWire,
};
use coral_plan_schema::open::{
    ArgumentPlaces, HostCopyQueue, FileGroup, GroupDigest, NamedFile, OpenConfig, OpenedWith,
    OtherOperator, TargetConstants, WeightBytes,
};
use coral_plan_schema::declared::{OwnReadWhyWire, OwnReadWire};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The plain types, as Verus reads
// them
/// The fields of `NodeIxWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExNodeIxWire(NodeIxWire);

/// The fields of `NodeIdWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExNodeIdWire(NodeIdWire);

/// The cases of `PickWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExPickWire(PickWire);

/// The fields of `InputWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExInputWire(InputWire);

/// The fields of `NodeWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExNodeWire(NodeWire);

/// The cases of `OpKindWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExOpKindWire(OpKindWire);

/// The fields of `LenRuleWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExLenRuleWire(LenRuleWire);

/// The fields of `LawUseWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExLawUseWire(LawUseWire);

/// The fields of `IntervalsWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExIntervalsWire(IntervalsWire);

/// The fields of `OpListWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExOpListWire(OpListWire);

/// The cases of `AxisWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExAxisWire(AxisWire);

/// The fields of `PartUseWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExPartUseWire(PartUseWire);

/// The fields of `StageWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExStageWire(StageWire);

/// The fields of `PadEdgeWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExPadEdgeWire(PadEdgeWire);

/// The fields of `HistoryWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExHistoryWire(HistoryWire);

/// The fields of `GraphWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExGraphWire(GraphWire);

/// The fields of `RegisteredSpecWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExRegisteredSpecWire(RegisteredSpecWire);

/// The fields of `CheckpointTensorWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExCheckpointTensorWire(CheckpointTensorWire);

/// The fields of `WeightScalesWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExWeightScalesWire(WeightScalesWire);

/// The fields of `WeightSourceWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExWeightSourceWire(WeightSourceWire);

/// The fields of `LeafCodecWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExLeafCodecWire(LeafCodecWire);

/// The fields of `ModelWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExModelWire(ModelWire);

// ---------------------------------------------------------------- What "the same" says
/// The same list: one length, and at every index two items that `same` relates.
#[verifier::opaque]
pub open spec fn same_list<A, B>(w: Seq<A>, m: Seq<B>, same: spec_fn(A, B) -> bool) -> bool {
    &&& w.len() == m.len()
    &&& forall|i: int| 0 <= i < w.len() ==> same(#[trigger] w[i], #[trigger] m[i])
}

/// The same node index.
#[verifier::opaque]
pub open spec fn same_node_ix(w: NodeIxWire, m: NodeIx) -> bool {
    let NodeIxWire(ix) = w;
    let NodeIx(m_ix) = m;
    ix == m_ix
}

/// The same node id.
#[verifier::opaque]
pub open spec fn same_node_id(w: NodeIdWire, m: NodeIdData) -> bool {
    let NodeIdWire { base, sub } = w;
    let NodeIdData { base: m_base, sub: m_sub } = m;
    &&& same_node_ix(base, m_base)
    &&& sub == m_sub
}

/// The same choice among the steps of a range.
#[verifier::opaque]
pub open spec fn same_pick(w: PickWire, m: PickData) -> bool {
    match w {
        PickWire::Each => m is Each,
        PickWire::Group => m is Group,
        PickWire::Ends(k) => m == PickData::Ends(k),
    }
}

/// The same input of a node.
#[verifier::opaque]
pub open spec fn same_input(w: InputWire, m: InputData) -> bool {
    let InputWire { source, edge, lo, hi, pick } = w;
    let InputData { source: m_source, edge: m_edge, lo: m_lo, hi: m_hi, pick: m_pick } = m;
    &&& same_node_id(source, m_source)
    &&& edge == m_edge
    &&& lo == m_lo
    &&& hi == m_hi
    &&& same_pick(pick, m_pick)
}

/// The same node.
#[verifier::opaque]
pub open spec fn same_node(w: NodeWire, m: NodeData) -> bool {
    let NodeWire { op, inputs } = w;
    let NodeData { op: m_op, inputs: m_inputs } = m;
    &&& op == m_op
    &&& same_list(inputs@, m_inputs@, |a: InputWire, b: InputData| same_input(a, b))
}

/// The same kind of operation.
#[verifier::opaque]
pub open spec fn same_op_kind(w: OpKindWire, m: OpKindData) -> bool {
    match w {
        OpKindWire::ClientInput => m is ClientInput,
        OpKindWire::Weight => m is Weight,
        OpKindWire::Continuous => m is Continuous,
        OpKindWire::Discrete => m is Discrete,
    }
}

/// The same length rule.
#[verifier::opaque]
pub open spec fn same_len_rule(w: LenRuleWire, m: LenRuleData) -> bool {
    let LenRuleWire { konst, coeff, of } = w;
    let LenRuleData { konst: m_konst, coeff: m_coeff, of: m_of } = m;
    &&& konst == m_konst
    &&& coeff == m_coeff
    &&& same_node_id(of, m_of)
}

/// The same node of a law's result, with its id.
#[verifier::opaque]
pub open spec fn same_law_node(w: (NodeIdWire, NodeWire), m: (NodeIdData, NodeData)) -> bool {
    &&& same_node_id(w.0, m.0)
    &&& same_node(w.1, m.1)
}

/// The same length rule of a law's result, with its node's id.
#[verifier::opaque]
pub open spec fn same_law_len(w: (NodeIdWire, LenRuleWire), m: (NodeIdData, LenRuleData)) -> bool {
    &&& same_node_id(w.0, m.0)
    &&& same_len_rule(w.1, m.1)
}

/// The same use of a law.
#[verifier::opaque]
pub open spec fn same_law_use(w: LawUseWire, m: LawUseData) -> bool {
    let LawUseWire { law, node, nodes, lens } = w;
    let LawUseData { law: m_law, node: m_node, nodes: m_nodes, lens: m_lens } = m;
    &&& law == m_law
    &&& node == m_node
    &&& same_list(
        nodes@,
        m_nodes@,
        |a: (NodeIdWire, NodeWire), b: (NodeIdData, NodeData)| same_law_node(a, b),
    )
    &&& same_list(
        lens@,
        m_lens@,
        |a: (NodeIdWire, LenRuleWire), b: (NodeIdData, LenRuleData)| same_law_len(a, b),
    )
}

/// The same intervals.
#[verifier::opaque]
pub open spec fn same_intervals(w: IntervalsWire, m: IntervalsData) -> bool {
    let IntervalsWire { ranges } = w;
    let IntervalsData { ranges: m_ranges } = m;
    ranges@ == m_ranges@
}

/// The same list of op ids.
#[verifier::opaque]
pub open spec fn same_op_list(w: OpListWire, m: OpListData) -> bool {
    let OpListWire { ops } = w;
    let OpListData { ops: m_ops } = m;
    ops@ == m_ops@
}

/// The same list of op ids, or none on both sides.
#[verifier::opaque]
pub open spec fn same_op_list_option(w: Option<OpListWire>, m: Option<OpListData>) -> bool {
    match w {
        Some(a) => m is Some && same_op_list(a, m->Some_0),
        None => m is None,
    }
}

/// The same axis of a partition.
#[verifier::opaque]
pub open spec fn same_axis(w: AxisWire, m: AxisData) -> bool {
    match w {
        AxisWire::Output => m is Output,
        AxisWire::Reduction => m is Reduction,
        AxisWire::Expert => m is Expert,
    }
}

/// The same axis, or none on both sides.
#[verifier::opaque]
pub open spec fn same_axis_option(w: Option<AxisWire>, m: Option<AxisData>) -> bool {
    match w {
        Some(a) => m is Some && same_axis(a, m->Some_0),
        None => m is None,
    }
}

/// The same split of an operation.
#[verifier::opaque]
pub open spec fn same_part_use(w: PartUseWire, m: PartUseData) -> bool {
    let PartUseWire { op, axis, extent, parts, ops, combine, in_axes, in_slices, out_slices } = w;
    let PartUseData {
        op: m_op,
        axis: m_axis,
        extent: m_extent,
        parts: m_parts,
        ops: m_ops,
        combine: m_combine,
        in_axes: m_in_axes,
        in_slices: m_in_slices,
        out_slices: m_out_slices,
    } = m;
    &&& op == m_op
    &&& same_axis(axis, m_axis)
    &&& extent == m_extent
    &&& same_list(parts@, m_parts@, |a: IntervalsWire, b: IntervalsData| same_intervals(a, b))
    &&& ops@ == m_ops@
    &&& combine == m_combine
    &&& same_list(
        in_axes@,
        m_in_axes@,
        |a: Option<AxisWire>, b: Option<AxisData>| same_axis_option(a, b),
    )
    &&& same_list(
        in_slices@,
        m_in_slices@,
        |a: Option<OpListWire>, b: Option<OpListData>| same_op_list_option(a, b),
    )
    &&& same_op_list_option(out_slices, m_out_slices)
}

/// The same stage.
#[verifier::opaque]
pub open spec fn same_stage(w: StageWire, m: StageData) -> bool {
    let StageWire { nodes, outputs } = w;
    let StageData { nodes: m_nodes, outputs: m_outputs } = m;
    &&& nodes@ == m_nodes@
    &&& outputs@ == m_outputs@
}

/// The same padded edge.
#[verifier::opaque]
pub open spec fn same_pad_edge(w: PadEdgeWire, m: PadEdgeData) -> bool {
    let PadEdgeWire { base, steps } = w;
    let PadEdgeData { base: m_base, steps: m_steps } = m;
    &&& base == m_base
    &&& steps == m_steps
}

/// The same padded edge, with its edge id.
#[verifier::opaque]
pub open spec fn same_padded(w: (u64, PadEdgeWire), m: (u64, PadEdgeData)) -> bool {
    &&& w.0 == m.0
    &&& same_pad_edge(w.1, m.1)
}

/// The same padding.
#[verifier::opaque]
pub open spec fn same_history(w: HistoryWire, m: PaddingSpecData) -> bool {
    let HistoryWire { pad, padded } = w;
    let PaddingSpecData { pad: m_pad, padded: m_padded } = m;
    &&& pad == m_pad
    &&& same_list(
        padded@,
        m_padded@,
        |a: (u64, PadEdgeWire), b: (u64, PadEdgeData)| same_padded(a, b),
    )
}

/// The same graph.
#[verifier::opaque]
pub open spec fn same_graph(w: GraphWire, m: GraphData) -> bool {
    let GraphWire { nodes, kinds, laws, parts, stages, lens, hist } = w;
    let GraphData {
        nodes: m_nodes,
        kinds: m_kinds,
        laws: m_laws,
        parts: m_parts,
        stages: m_stages,
        lens: m_lens,
        padding: m_hist,
    } = m;
    &&& same_list(nodes@, m_nodes@, |a: NodeWire, b: NodeData| same_node(a, b))
    &&& same_list(kinds@, m_kinds@, |a: OpKindWire, b: OpKindData| same_op_kind(a, b))
    &&& same_list(laws@, m_laws@, |a: LawUseWire, b: LawUseData| same_law_use(a, b))
    &&& same_list(parts@, m_parts@, |a: PartUseWire, b: PartUseData| same_part_use(a, b))
    &&& same_list(stages@, m_stages@, |a: StageWire, b: StageData| same_stage(a, b))
    &&& lens@ == m_lens@
    &&& same_history(hist, m_hist)
}

/// The same registered spec: one id, the same words.
#[verifier::opaque]
pub open spec fn same_registered_spec(w: RegisteredSpecWire, m: RegisteredSpec) -> bool {
    let RegisteredSpecWire { id, attributes: words } = w;
    let RegisteredSpec { id: m_id, attributes: m_words } = m;
    &&& id@ == m_id@
    &&& words@ == m_words@
}

/// The same tensor: one name and one shape.
#[verifier::opaque]
pub open spec fn same_checkpoint_tensor(w: CheckpointTensorWire, m: CheckpointTensorData) -> bool {
    let CheckpointTensorWire { name, shape } = w;
    let CheckpointTensorData { name: m_name, shape: m_shape } = m;
    &&& name@ == m_name@
    &&& shape@ == m_shape@
}

/// The same scales: the same checkpoint tensors in the same order, each with its shape, one dtype
/// and one size of block.
#[verifier::opaque]
pub open spec fn same_weight_scales(w: WeightScalesWire, m: WeightScalesData) -> bool {
    let WeightScalesWire { tensors, dtype, block_rows, block_cols } = w;
    let WeightScalesData {
        tensors: m_tensors,
        dtype: m_dtype,
        block_rows: m_block_rows,
        block_cols: m_block_cols,
    } = m;
    &&& same_list(
        tensors@,
        m_tensors@,
        |a: CheckpointTensorWire, b: CheckpointTensorData| same_checkpoint_tensor(a, b),
    )
    &&& dtype@ == m_dtype@
    &&& block_rows == m_block_rows
    &&& block_cols == m_block_cols
}

/// The same scales, or none on both sides.
#[verifier::opaque]
pub open spec fn same_scale_option(
    w: Option<WeightScalesWire>,
    m: Option<WeightScalesData>,
) -> bool {
    match w {
        Some(a) => m matches Some(b) && same_weight_scales(a, b),
        None => m is None,
    }
}

/// The same weight source: one node, the same checkpoint tensors in the same order, each with its
/// shape, one dtype, one codec, and the same scales.
#[verifier::opaque]
pub open spec fn same_weight_source(w: WeightSourceWire, m: WeightSourceData) -> bool {
    let WeightSourceWire { node, tensors, dtype, codec, scales } = w;
    let WeightSourceData {
        node: m_node,
        tensors: m_tensors,
        dtype: m_dtype,
        codec: m_codec,
        scales: m_scales,
    } = m;
    &&& same_node_ix(node, m_node)
    &&& same_list(
        tensors@,
        m_tensors@,
        |a: CheckpointTensorWire, b: CheckpointTensorData| same_checkpoint_tensor(a, b),
    )
    &&& dtype@ == m_dtype@
    &&& same_registered_spec(codec, m_codec)
    &&& same_scale_option(scales, m_scales)
}

/// The same leaf codec.
#[verifier::opaque]
pub open spec fn same_leaf_codec(w: LeafCodecWire, m: LeafCodecData) -> bool {
    let LeafCodecWire { node, codec } = w;
    let LeafCodecData { node: m_node, codec: m_codec } = m;
    &&& same_node_ix(node, m_node)
    &&& same_registered_spec(codec, m_codec)
}

/// **The same model**: `m` is what the plain `w` says, field by field. The contract of the
/// session's startup names it, so that the claim speaks of the model the operator gave.
#[verifier::opaque]
pub open spec fn same_model(w: ModelWire, m: ModelData) -> bool {
    let ModelWire { graph, ops, decode, weights, leaves } = w;
    let ModelData {
        graph: m_graph,
        ops: m_ops,
        decode: m_decode,
        weights: m_weights,
        leaves: m_leaves,
    } = m;
    &&& same_graph(graph, m_graph)
    &&& same_list(
        ops@,
        m_ops@,
        |a: RegisteredSpecWire, b: RegisteredSpec| same_registered_spec(a, b),
    )
    &&& same_list(
        decode@,
        m_decode@,
        |a: RegisteredSpecWire, b: RegisteredSpec| same_registered_spec(a, b),
    )
    &&& same_list(
        weights@,
        m_weights@,
        |a: WeightSourceWire, b: WeightSourceData| same_weight_source(a, b),
    )
    &&& same_list(leaves@, m_leaves@, |a: LeafCodecWire, b: LeafCodecData| same_leaf_codec(a, b))
}

// ---------------------------------------------------------------- The conversion
/// A list, item by item: `one` turns an item into one that `same` relates to it.
pub(crate) fn list_of<A, B, F: Fn(A) -> B>(
    w: Vec<A>,
    one: F,
    same: Ghost<spec_fn(A, B) -> bool>,
) -> (m: Vec<B>)
    requires
        forall|a: A| #[trigger] one.requires((a,)),
        forall|a: A, b: B| #[trigger] one.ensures((a,), b) ==> same@(a, b),
    ensures
        same_list(w@, m@, same@),
{
    let mut m: Vec<B> = Vec::with_capacity(w.len());
    for a in it: w
        invariant
            it.seq() == w@,
            forall|a: A| #[trigger] one.requires((a,)),
            forall|a: A, b: B| #[trigger] one.ensures((a,), b) ==> same@(a, b),
            m@.len() == it.index@,
            forall|i: int| 0 <= i < m@.len() ==> same@(#[trigger] w@[i], #[trigger] m@[i]),
    {
        m.push(one(a));
    }
    proof {
        reveal(same_list);
    }
    m
}

fn node_ix_of(w: NodeIxWire) -> (m: NodeIx)
    ensures
        same_node_ix(w, m),
{
    reveal(same_node_ix);
    let NodeIxWire(ix) = w;
    NodeIx(ix)
}

pub(crate) fn node_id_of(w: NodeIdWire) -> (m: NodeIdData)
    ensures
        same_node_id(w, m),
{
    reveal(same_node_id);
    let NodeIdWire { base, sub } = w;
    NodeIdData { base: node_ix_of(base), sub }
}

fn pick_of(w: PickWire) -> (m: PickData)
    ensures
        same_pick(w, m),
{
    reveal(same_pick);
    match w {
        PickWire::Each => PickData::Each,
        PickWire::Group => PickData::Group,
        PickWire::Ends(k) => PickData::Ends(k),
    }
}

fn input_of(w: InputWire) -> (m: InputData)
    ensures
        same_input(w, m),
{
    reveal(same_input);
    let InputWire { source, edge, lo, hi, pick } = w;
    InputData { source: node_id_of(source), edge, lo, hi, pick: pick_of(pick) }
}

fn node_of(w: NodeWire) -> (m: NodeData)
    ensures
        same_node(w, m),
{
    reveal(same_node);
    let NodeWire { op, inputs } = w;
    NodeData {
        op,
        inputs: list_of(inputs, input_of, Ghost(|a: InputWire, b: InputData| same_input(a, b))),
    }
}

fn op_kind_of(w: OpKindWire) -> (m: OpKindData)
    ensures
        same_op_kind(w, m),
{
    reveal(same_op_kind);
    match w {
        OpKindWire::ClientInput => OpKindData::ClientInput,
        OpKindWire::Weight => OpKindData::Weight,
        OpKindWire::Continuous => OpKindData::Continuous,
        OpKindWire::Discrete => OpKindData::Discrete,
    }
}

fn len_rule_of(w: LenRuleWire) -> (m: LenRuleData)
    ensures
        same_len_rule(w, m),
{
    reveal(same_len_rule);
    let LenRuleWire { konst, coeff, of } = w;
    LenRuleData { konst, coeff, of: node_id_of(of) }
}

fn law_node_of(w: (NodeIdWire, NodeWire)) -> (m: (NodeIdData, NodeData))
    ensures
        same_law_node(w, m),
{
    reveal(same_law_node);
    let (id, node) = w;
    (node_id_of(id), node_of(node))
}

fn law_len_of(w: (NodeIdWire, LenRuleWire)) -> (m: (NodeIdData, LenRuleData))
    ensures
        same_law_len(w, m),
{
    reveal(same_law_len);
    let (id, rule) = w;
    (node_id_of(id), len_rule_of(rule))
}

fn law_use_of(w: LawUseWire) -> (m: LawUseData)
    ensures
        same_law_use(w, m),
{
    reveal(same_law_use);
    let LawUseWire { law, node, nodes, lens } = w;
    LawUseData {
        law,
        node,
        nodes: list_of(
            nodes,
            law_node_of,
            Ghost(|a: (NodeIdWire, NodeWire), b: (NodeIdData, NodeData)| same_law_node(a, b)),
        ),
        lens: list_of(
            lens,
            law_len_of,
            Ghost(|a: (NodeIdWire, LenRuleWire), b: (NodeIdData, LenRuleData)| same_law_len(a, b)),
        ),
    }
}

pub(crate) fn intervals_of(w: IntervalsWire) -> (m: IntervalsData)
    ensures
        same_intervals(w, m),
{
    reveal(same_intervals);
    let IntervalsWire { ranges } = w;
    IntervalsData { ranges }
}

fn op_list_of(w: OpListWire) -> (m: OpListData)
    ensures
        same_op_list(w, m),
{
    reveal(same_op_list);
    let OpListWire { ops } = w;
    OpListData { ops }
}

fn op_list_option_of(w: Option<OpListWire>) -> (m: Option<OpListData>)
    ensures
        same_op_list_option(w, m),
{
    reveal(same_op_list_option);
    w.map(op_list_of)
}

pub(crate) fn axis_of(w: AxisWire) -> (m: AxisData)
    ensures
        same_axis(w, m),
{
    reveal(same_axis);
    match w {
        AxisWire::Output => AxisData::Output,
        AxisWire::Reduction => AxisData::Reduction,
        AxisWire::Expert => AxisData::Expert,
    }
}

fn axis_option_of(w: Option<AxisWire>) -> (m: Option<AxisData>)
    ensures
        same_axis_option(w, m),
{
    reveal(same_axis_option);
    w.map(axis_of)
}

fn part_use_of(w: PartUseWire) -> (m: PartUseData)
    ensures
        same_part_use(w, m),
{
    reveal(same_part_use);
    let PartUseWire { op, axis, extent, parts, ops, combine, in_axes, in_slices, out_slices } = w;
    PartUseData {
        op,
        axis: axis_of(axis),
        extent,
        parts: list_of(
            parts,
            intervals_of,
            Ghost(|a: IntervalsWire, b: IntervalsData| same_intervals(a, b)),
        ),
        ops,
        combine,
        in_axes: list_of(
            in_axes,
            axis_option_of,
            Ghost(|a: Option<AxisWire>, b: Option<AxisData>| same_axis_option(a, b)),
        ),
        in_slices: list_of(
            in_slices,
            op_list_option_of,
            Ghost(|a: Option<OpListWire>, b: Option<OpListData>| same_op_list_option(a, b)),
        ),
        out_slices: op_list_option_of(out_slices),
    }
}

fn stage_of(w: StageWire) -> (m: StageData)
    ensures
        same_stage(w, m),
{
    reveal(same_stage);
    let StageWire { nodes, outputs } = w;
    StageData { nodes, outputs }
}

fn pad_edge_of(w: PadEdgeWire) -> (m: PadEdgeData)
    ensures
        same_pad_edge(w, m),
{
    reveal(same_pad_edge);
    let PadEdgeWire { base, steps } = w;
    PadEdgeData { base, steps }
}

fn padded_of(w: (u64, PadEdgeWire)) -> (m: (u64, PadEdgeData))
    ensures
        same_padded(w, m),
{
    reveal(same_padded);
    let (edge, to) = w;
    (edge, pad_edge_of(to))
}

fn history_of(w: HistoryWire) -> (m: PaddingSpecData)
    ensures
        same_history(w, m),
{
    reveal(same_history);
    let HistoryWire { pad, padded } = w;
    PaddingSpecData {
        pad,
        padded: list_of(
            padded,
            padded_of,
            Ghost(|a: (u64, PadEdgeWire), b: (u64, PadEdgeData)| same_padded(a, b)),
        ),
    }
}

pub(crate) fn graph_of(w: GraphWire) -> (m: GraphData)
    ensures
        same_graph(w, m),
{
    reveal(same_graph);
    let GraphWire { nodes, kinds, laws, parts, stages, lens, hist } = w;
    GraphData {
        nodes: list_of(nodes, node_of, Ghost(|a: NodeWire, b: NodeData| same_node(a, b))),
        kinds: list_of(kinds, op_kind_of, Ghost(|a: OpKindWire, b: OpKindData| same_op_kind(a, b))),
        laws: list_of(laws, law_use_of, Ghost(|a: LawUseWire, b: LawUseData| same_law_use(a, b))),
        parts: list_of(
            parts,
            part_use_of,
            Ghost(|a: PartUseWire, b: PartUseData| same_part_use(a, b)),
        ),
        stages: list_of(stages, stage_of, Ghost(|a: StageWire, b: StageData| same_stage(a, b))),
        lens,
        padding: history_of(hist),
    }
}

pub(crate) fn registered_spec_of(w: RegisteredSpecWire) -> (m: RegisteredSpec)
    ensures
        same_registered_spec(w, m),
{
    reveal(same_registered_spec);
    let RegisteredSpecWire { id, attributes: words } = w;
    RegisteredSpec { id, attributes: words }
}

fn checkpoint_tensor_of(w: CheckpointTensorWire) -> (m: CheckpointTensorData)
    ensures
        same_checkpoint_tensor(w, m),
{
    reveal(same_checkpoint_tensor);
    let CheckpointTensorWire { name, shape } = w;
    CheckpointTensorData { name, shape }
}

fn tensors_of(w: Vec<CheckpointTensorWire>) -> (m: Vec<CheckpointTensorData>)
    ensures
        same_list(
            w@,
            m@,
            |a: CheckpointTensorWire, b: CheckpointTensorData| same_checkpoint_tensor(a, b),
        ),
{
    list_of(
        w,
        checkpoint_tensor_of,
        Ghost(|a: CheckpointTensorWire, b: CheckpointTensorData| same_checkpoint_tensor(a, b)),
    )
}

fn weight_scales_of(w: WeightScalesWire) -> (m: WeightScalesData)
    ensures
        same_weight_scales(w, m),
{
    reveal(same_weight_scales);
    let WeightScalesWire { tensors, dtype, block_rows, block_cols } = w;
    WeightScalesData { tensors: tensors_of(tensors), dtype, block_rows, block_cols }
}

fn scale_option_of(w: Option<WeightScalesWire>) -> (m: Option<WeightScalesData>)
    ensures
        same_scale_option(w, m),
{
    reveal(same_scale_option);
    #[allow(clippy::manual_map, reason = "Verus has no specification for Option::map with a closure")]
    match w {
        Some(a) => Some(weight_scales_of(a)),
        None => None,
    }
}

fn weight_source_of(w: WeightSourceWire) -> (m: WeightSourceData)
    ensures
        same_weight_source(w, m),
{
    reveal(same_weight_source);
    let WeightSourceWire { node, tensors, dtype, codec, scales } = w;
    WeightSourceData {
        node: node_ix_of(node),
        tensors: tensors_of(tensors),
        dtype,
        codec: registered_spec_of(codec),
        scales: scale_option_of(scales),
    }
}

fn leaf_codec_of(w: LeafCodecWire) -> (m: LeafCodecData)
    ensures
        same_leaf_codec(w, m),
{
    reveal(same_leaf_codec);
    let LeafCodecWire { node, codec } = w;
    LeafCodecData { node: node_ix_of(node), codec: registered_spec_of(codec) }
}

/// The checked model that says what the plain one says. The texts and the lists of numbers move;
/// nothing is copied.
pub fn model_of(w: ModelWire) -> (m: ModelData)
    ensures
        same_model(w, m),
{
    reveal(same_model);
    let ModelWire { graph, ops, decode, weights, leaves } = w;
    ModelData {
        graph: graph_of(graph),
        ops: list_of(
            ops,
            registered_spec_of,
            Ghost(|a: RegisteredSpecWire, b: RegisteredSpec| same_registered_spec(a, b)),
        ),
        decode: list_of(
            decode,
            registered_spec_of,
            Ghost(|a: RegisteredSpecWire, b: RegisteredSpec| same_registered_spec(a, b)),
        ),
        weights: list_of(
            weights,
            weight_source_of,
            Ghost(|a: WeightSourceWire, b: WeightSourceData| same_weight_source(a, b)),
        ),
        leaves: list_of(
            leaves,
            leaf_codec_of,
            Ghost(|a: LeafCodecWire, b: LeafCodecData| same_leaf_codec(a, b)),
        ),
    }
}

/// A file of verified startup's config.
#[verifier::external_type_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExNamedFile(NamedFile);

/// A checkpoint file of it.
#[verifier::external_type_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExWeightBytes(WeightBytes);

/// A group of a target's files.
#[verifier::external_type_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExFileGroup(FileGroup);

/// A group's digest.
#[verifier::external_type_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExGroupDigest(GroupDigest);

/// Where some arguments of a kernel stand.
#[verifier::external_type_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExArgumentPlaces(ArgumentPlaces);

/// The config a target is opened from.
#[verifier::external_type_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExOpenConfig(OpenConfig);

/// What a target fixes for a plan.
#[verifier::external_type_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExTargetConstants(TargetConstants);

/// What an open target was opened with.
#[verifier::external_type_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExOpenedWith(OpenedWith);

/// Where its copies to the host's memory go.
#[verifier::external_type_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExCopiesQueue(HostCopyQueue);

/// An operator of the opened plan that is not the model's.
#[verifier::external_type_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExOtherOperator(OtherOperator);

/// The fields of `OwnReadWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExOwnReadWire(OwnReadWire);

/// The cases of `OwnReadWhyWire`, for Verus.
#[verifier::external_type_specification]
pub struct ExOwnReadWhyWire(OwnReadWhyWire);

} // verus!
