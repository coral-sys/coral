//! Two models with the same content are the same model to every plain one: `same_model_data(a, b)`,
//! which equal digest bytes give (`model_bytes`), means that `same_model(w, a)` and
//! `same_model(w, b)` agree for every plain model `w`. So a model with the bytes of the opened one
//! is what the operator gave exactly when the opened one is.
//!
//! One lemma for each relation of `model_wire`, with a line for each field. It fails when
//! `same_model_data` forgets a field that `same_model` has.
use crate::model_wire::*;
use coral_graph_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::model::{
    LeafCodecData, ModelData, WeightScalesData, CheckpointTensorData, WeightSourceData,
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::model_bytes::{same_model_data, same_tensors};
use coral_plan_devices::model_bytes::TreeEncoded;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::{
    LeafCodecWire, ModelWire, WeightScalesWire, CheckpointTensorWire, WeightSourceWire,
};
use vstd::prelude::*;

verus! {

/// **Models with the same content agree with the same plain models.**
pub proof fn lemma_same_model_data(w: ModelWire, a: ModelData, b: ModelData)
    requires
        same_model_data(a, b),
    ensures
        same_model(w, a) <==> same_model(w, b),
{
    reveal(same_model);
    lemma_graph(w.graph, a.graph, b.graph);
    let same = |x: RegisteredSpecWire, y: RegisteredSpec| same_registered_spec(x, y);
    assert forall|x: RegisteredSpecWire, i: int| 0 <= i < a.ops@.len() implies #[trigger] same(
        x,
        a.ops@[i],
    ) == same(x, b.ops@[i]) by {
        lemma_registered_spec(x, a.ops@[i], b.ops@[i]);
    }
    lemma_list(w.ops@, a.ops, b.ops, same);
    let same = |x: RegisteredSpecWire, y: RegisteredSpec| same_registered_spec(x, y);
    assert forall|x: RegisteredSpecWire, i: int| 0 <= i < a.decode@.len() implies #[trigger] same(
        x,
        a.decode@[i],
    ) == same(x, b.decode@[i]) by {
        lemma_registered_spec(x, a.decode@[i], b.decode@[i]);
    }
    lemma_list(w.decode@, a.decode, b.decode, same);
    let same = |x: WeightSourceWire, y: WeightSourceData| same_weight_source(x, y);
    assert forall|x: WeightSourceWire, i: int| 0 <= i < a.weights@.len() implies #[trigger] same(
        x,
        a.weights@[i],
    ) == same(x, b.weights@[i]) by {
        lemma_weight_source(x, a.weights@[i], b.weights@[i]);
    }
    lemma_list(w.weights@, a.weights, b.weights, same);
    let same = |x: LeafCodecWire, y: LeafCodecData| same_leaf_codec(x, y);
    assert forall|x: LeafCodecWire, i: int| 0 <= i < a.leaves@.len() implies #[trigger] same(
        x,
        a.leaves@[i],
    ) == same(x, b.leaves@[i]) by {
        lemma_leaf_codec(x, a.leaves@[i], b.leaves@[i]);
    }
    lemma_list(w.leaves@, a.leaves, b.leaves, same);
}

// ---------------------------------------------------------------- Lists
/// Lists of numbers with the same items are equal.
proof fn lemma_nums(a: Vec<u64>, b: Vec<u64>)
    requires
        a.same(b),
    ensures
        a@ == b@,
{
    assert(a@ =~= b@);
}

/// Lists whose items agree under `same` agree as lists.
proof fn lemma_list<A, B: TreeEncoded>(w: Seq<A>, a: Vec<B>, b: Vec<B>, same: spec_fn(A, B) -> bool)
    requires
        a.same(b),
        forall|x: A, i: int| 0 <= i < a@.len() ==> #[trigger] same(x, a@[i]) == same(x, b@[i]),
    ensures
        same_list(w, a@, same) == same_list(w, b@, same),
{
    reveal(same_list);
    assert forall|i: int| 0 <= i < w.len() && w.len() == a@.len() implies same(w[i], a@[i]) == same(
        w[i],
        b@[i],
    ) by {}
}

// ---------------------------------------------------------------- One lemma for each relation
/// A node index.
proof fn lemma_node_ix(w: NodeIxWire, a: NodeIx, b: NodeIx)
    requires
        a.same(b),
    ensures
        same_node_ix(w, a) == same_node_ix(w, b),
{
    reveal(same_node_ix);
}

/// A node id.
proof fn lemma_node_id(w: NodeIdWire, a: NodeIdData, b: NodeIdData)
    requires
        a.same(b),
    ensures
        same_node_id(w, a) == same_node_id(w, b),
{
    reveal(same_node_id);
    lemma_node_ix(w.base, a.base, b.base);
    assert(a.sub == b.sub);
}

/// An input of a node.
proof fn lemma_input(w: InputWire, a: InputData, b: InputData)
    requires
        a.same(b),
    ensures
        same_input(w, a) == same_input(w, b),
{
    reveal(same_input);
    lemma_node_id(w.source, a.source, b.source);
    assert(a.edge == b.edge);
    assert(a.lo == b.lo);
    assert(a.hi == b.hi);
    assert(a.pick == b.pick);
}

/// A node.
proof fn lemma_node(w: NodeWire, a: NodeData, b: NodeData)
    requires
        a.same(b),
    ensures
        same_node(w, a) == same_node(w, b),
{
    reveal(same_node);
    assert(a.op == b.op);
    let same = |x: InputWire, y: InputData| same_input(x, y);
    assert forall|x: InputWire, i: int| 0 <= i < a.inputs@.len() implies #[trigger] same(
        x,
        a.inputs@[i],
    ) == same(x, b.inputs@[i]) by {
        lemma_input(x, a.inputs@[i], b.inputs@[i]);
    }
    lemma_list(w.inputs@, a.inputs, b.inputs, same);
}

/// A kind of operation.
proof fn lemma_op_kind(w: OpKindWire, a: OpKindData, b: OpKindData)
    requires
        a.same(b),
    ensures
        same_op_kind(w, a) == same_op_kind(w, b),
{
    reveal(same_op_kind);
}

/// A length rule.
proof fn lemma_len_rule(w: LenRuleWire, a: LenRuleData, b: LenRuleData)
    requires
        a.same(b),
    ensures
        same_len_rule(w, a) == same_len_rule(w, b),
{
    reveal(same_len_rule);
    assert(a.konst == b.konst);
    assert(a.coeff == b.coeff);
    lemma_node_id(w.of, a.of, b.of);
}

/// A node of a law's result.
proof fn lemma_law_node(
    w: (NodeIdWire, NodeWire),
    a: (NodeIdData, NodeData),
    b: (NodeIdData, NodeData),
)
    requires
        a.same(b),
    ensures
        same_law_node(w, a) == same_law_node(w, b),
{
    reveal(same_law_node);
    lemma_node_id(w.0, a.0, b.0);
    lemma_node(w.1, a.1, b.1);
}

/// A length rule of a law's result.
proof fn lemma_law_len(
    w: (NodeIdWire, LenRuleWire),
    a: (NodeIdData, LenRuleData),
    b: (NodeIdData, LenRuleData),
)
    requires
        a.same(b),
    ensures
        same_law_len(w, a) == same_law_len(w, b),
{
    reveal(same_law_len);
    lemma_node_id(w.0, a.0, b.0);
    lemma_len_rule(w.1, a.1, b.1);
}

/// A use of a law.
proof fn lemma_law_use(w: LawUseWire, a: LawUseData, b: LawUseData)
    requires
        a.same(b),
    ensures
        same_law_use(w, a) == same_law_use(w, b),
{
    reveal(same_law_use);
    assert(a.law == b.law);
    assert(a.node == b.node);
    let same = |x: (NodeIdWire, NodeWire), y: (NodeIdData, NodeData)| same_law_node(x, y);
    assert forall|x: (NodeIdWire, NodeWire), i: int|
        0 <= i < a.nodes@.len() implies #[trigger] same(x, a.nodes@[i]) == same(x, b.nodes@[i]) by {
        lemma_law_node(x, a.nodes@[i], b.nodes@[i]);
    }
    lemma_list(w.nodes@, a.nodes, b.nodes, same);
    let same = |x: (NodeIdWire, LenRuleWire), y: (NodeIdData, LenRuleData)| same_law_len(x, y);
    assert forall|x: (NodeIdWire, LenRuleWire), i: int|
        0 <= i < a.lens@.len() implies #[trigger] same(x, a.lens@[i]) == same(x, b.lens@[i]) by {
        lemma_law_len(x, a.lens@[i], b.lens@[i]);
    }
    lemma_list(w.lens@, a.lens, b.lens, same);
}

/// A list of intervals.
proof fn lemma_intervals(w: IntervalsWire, a: IntervalsData, b: IntervalsData)
    requires
        a.same(b),
    ensures
        same_intervals(w, a) == same_intervals(w, b),
{
    reveal(same_intervals);
    assert(a.ranges@ =~= b.ranges@);
}

/// A list of op ids.
proof fn lemma_op_list(w: OpListWire, a: OpListData, b: OpListData)
    requires
        a.same(b),
    ensures
        same_op_list(w, a) == same_op_list(w, b),
{
    reveal(same_op_list);
    lemma_nums(a.ops, b.ops);
}

/// A list of op ids, or none.
proof fn lemma_op_list_option(w: Option<OpListWire>, a: Option<OpListData>, b: Option<OpListData>)
    requires
        a.same(b),
    ensures
        same_op_list_option(w, a) == same_op_list_option(w, b),
{
    reveal(same_op_list_option);
    if w is Some && a is Some {
        lemma_op_list(w->Some_0, a->Some_0, b->Some_0);
    }
}

/// An axis of a partition.
proof fn lemma_axis(w: AxisWire, a: AxisData, b: AxisData)
    requires
        a.same(b),
    ensures
        same_axis(w, a) == same_axis(w, b),
{
    reveal(same_axis);
}

/// An axis, or none.
proof fn lemma_axis_option(w: Option<AxisWire>, a: Option<AxisData>, b: Option<AxisData>)
    requires
        a.same(b),
    ensures
        same_axis_option(w, a) == same_axis_option(w, b),
{
    reveal(same_axis_option);
    if w is Some && a is Some {
        lemma_axis(w->Some_0, a->Some_0, b->Some_0);
    }
}

/// A split of an operation.
proof fn lemma_part_use(w: PartUseWire, a: PartUseData, b: PartUseData)
    requires
        a.same(b),
    ensures
        same_part_use(w, a) == same_part_use(w, b),
{
    reveal(same_part_use);
    assert(a.op == b.op);
    lemma_axis(w.axis, a.axis, b.axis);
    assert(a.extent == b.extent);
    let same = |x: IntervalsWire, y: IntervalsData| same_intervals(x, y);
    assert forall|x: IntervalsWire, i: int| 0 <= i < a.parts@.len() implies #[trigger] same(
        x,
        a.parts@[i],
    ) == same(x, b.parts@[i]) by {
        lemma_intervals(x, a.parts@[i], b.parts@[i]);
    }
    lemma_list(w.parts@, a.parts, b.parts, same);
    lemma_nums(a.ops, b.ops);
    assert(a.combine == b.combine);
    let same = |x: Option<AxisWire>, y: Option<AxisData>| same_axis_option(x, y);
    assert forall|x: Option<AxisWire>, i: int| 0 <= i < a.in_axes@.len() implies #[trigger] same(
        x,
        a.in_axes@[i],
    ) == same(x, b.in_axes@[i]) by {
        lemma_axis_option(x, a.in_axes@[i], b.in_axes@[i]);
    }
    lemma_list(w.in_axes@, a.in_axes, b.in_axes, same);
    let same = |x: Option<OpListWire>, y: Option<OpListData>| same_op_list_option(x, y);
    assert forall|x: Option<OpListWire>, i: int|
        0 <= i < a.in_slices@.len() implies #[trigger] same(x, a.in_slices@[i]) == same(
        x,
        b.in_slices@[i],
    ) by {
        lemma_op_list_option(x, a.in_slices@[i], b.in_slices@[i]);
    }
    lemma_list(w.in_slices@, a.in_slices, b.in_slices, same);
    lemma_op_list_option(w.out_slices, a.out_slices, b.out_slices);
}

/// A stage.
proof fn lemma_stage(w: StageWire, a: StageData, b: StageData)
    requires
        a.same(b),
    ensures
        same_stage(w, a) == same_stage(w, b),
{
    reveal(same_stage);
    lemma_nums(a.nodes, b.nodes);
    lemma_nums(a.outputs, b.outputs);
}

/// A padded edge.
proof fn lemma_pad_edge(w: PadEdgeWire, a: PadEdgeData, b: PadEdgeData)
    requires
        a.same(b),
    ensures
        same_pad_edge(w, a) == same_pad_edge(w, b),
{
    reveal(same_pad_edge);
    assert(a.base == b.base);
    assert(a.steps == b.steps);
}

/// A padded edge, with its edge id.
proof fn lemma_padded(w: (u64, PadEdgeWire), a: (u64, PadEdgeData), b: (u64, PadEdgeData))
    requires
        a.same(b),
    ensures
        same_padded(w, a) == same_padded(w, b),
{
    reveal(same_padded);
    assert(a.0 == b.0);
    lemma_pad_edge(w.1, a.1, b.1);
}

/// The padding.
proof fn lemma_history(w: HistoryWire, a: PaddingSpecData, b: PaddingSpecData)
    requires
        a.same(b),
    ensures
        same_history(w, a) == same_history(w, b),
{
    reveal(same_history);
    assert(a.pad == b.pad);
    let same = |x: (u64, PadEdgeWire), y: (u64, PadEdgeData)| same_padded(x, y);
    assert forall|x: (u64, PadEdgeWire), i: int| 0 <= i < a.padded@.len() implies #[trigger] same(
        x,
        a.padded@[i],
    ) == same(x, b.padded@[i]) by {
        lemma_padded(x, a.padded@[i], b.padded@[i]);
    }
    lemma_list(w.padded@, a.padded, b.padded, same);
}

/// The graph.
proof fn lemma_graph(w: GraphWire, a: GraphData, b: GraphData)
    requires
        a.same(b),
    ensures
        same_graph(w, a) == same_graph(w, b),
{
    reveal(same_graph);
    let same = |x: NodeWire, y: NodeData| same_node(x, y);
    assert forall|x: NodeWire, i: int| 0 <= i < a.nodes@.len() implies #[trigger] same(
        x,
        a.nodes@[i],
    ) == same(x, b.nodes@[i]) by {
        lemma_node(x, a.nodes@[i], b.nodes@[i]);
    }
    lemma_list(w.nodes@, a.nodes, b.nodes, same);
    let same = |x: OpKindWire, y: OpKindData| same_op_kind(x, y);
    assert forall|x: OpKindWire, i: int| 0 <= i < a.kinds@.len() implies #[trigger] same(
        x,
        a.kinds@[i],
    ) == same(x, b.kinds@[i]) by {
        lemma_op_kind(x, a.kinds@[i], b.kinds@[i]);
    }
    lemma_list(w.kinds@, a.kinds, b.kinds, same);
    let same = |x: LawUseWire, y: LawUseData| same_law_use(x, y);
    assert forall|x: LawUseWire, i: int| 0 <= i < a.laws@.len() implies #[trigger] same(
        x,
        a.laws@[i],
    ) == same(x, b.laws@[i]) by {
        lemma_law_use(x, a.laws@[i], b.laws@[i]);
    }
    lemma_list(w.laws@, a.laws, b.laws, same);
    let same = |x: PartUseWire, y: PartUseData| same_part_use(x, y);
    assert forall|x: PartUseWire, i: int| 0 <= i < a.parts@.len() implies #[trigger] same(
        x,
        a.parts@[i],
    ) == same(x, b.parts@[i]) by {
        lemma_part_use(x, a.parts@[i], b.parts@[i]);
    }
    lemma_list(w.parts@, a.parts, b.parts, same);
    let same = |x: StageWire, y: StageData| same_stage(x, y);
    assert forall|x: StageWire, i: int| 0 <= i < a.stages@.len() implies #[trigger] same(
        x,
        a.stages@[i],
    ) == same(x, b.stages@[i]) by {
        lemma_stage(x, a.stages@[i], b.stages@[i]);
    }
    lemma_list(w.stages@, a.stages, b.stages, same);
    lemma_nums(a.lens, b.lens);
    lemma_history(w.hist, a.padding, b.padding);
}

/// A registered spec.
proof fn lemma_registered_spec(w: RegisteredSpecWire, a: RegisteredSpec, b: RegisteredSpec)
    requires
        a.same(b),
    ensures
        same_registered_spec(w, a) == same_registered_spec(w, b),
{
    reveal(same_registered_spec);
    assert(a.id@ == b.id@);
    lemma_nums(a.attributes, b.attributes);
}

/// A list of tensors, each with its name and its shape.
proof fn lemma_tensors(
    w: Seq<CheckpointTensorWire>,
    a: Vec<CheckpointTensorData>,
    b: Vec<CheckpointTensorData>,
)
    requires
        same_tensors(a, b),
    ensures
        same_list(
            w,
            a@,
            |x: CheckpointTensorWire, y: CheckpointTensorData| same_checkpoint_tensor(x, y),
        ) == same_list(
            w,
            b@,
            |x: CheckpointTensorWire, y: CheckpointTensorData| same_checkpoint_tensor(x, y),
        ),
{
    reveal(same_tensors);
    reveal(same_list);
    assert forall|i: int| 0 <= i < w.len() && w.len() == a@.len() implies same_checkpoint_tensor(
        #[trigger] w[i],
        a@[i],
    ) == same_checkpoint_tensor(w[i], b@[i]) by {
        reveal(same_checkpoint_tensor);
        assert(a@[i].name@ == b@[i].name@);
        lemma_nums(a@[i].shape, b@[i].shape);
    }
}

/// The scales of a weight.
proof fn lemma_scale_option(
    w: Option<WeightScalesWire>,
    a: Option<WeightScalesData>,
    b: Option<WeightScalesData>,
)
    requires
        a.same(b),
    ensures
        same_scale_option(w, a) == same_scale_option(w, b),
{
    reveal(same_scale_option);
    reveal(same_weight_scales);
    if let (Some(x), Some(y)) = (a, b) {
        assert(x.dtype@ == y.dtype@);
        if let Some(s) = w {
            lemma_tensors(s.tensors@, x.tensors, y.tensors);
        }
    }
}

/// A weight source.
proof fn lemma_weight_source(w: WeightSourceWire, a: WeightSourceData, b: WeightSourceData)
    requires
        a.same(b),
    ensures
        same_weight_source(w, a) == same_weight_source(w, b),
{
    reveal(same_weight_source);
    lemma_node_ix(w.node, a.node, b.node);
    lemma_tensors(w.tensors@, a.tensors, b.tensors);
    assert(a.dtype@ == b.dtype@);
    lemma_registered_spec(w.codec, a.codec, b.codec);
    lemma_scale_option(w.scales, a.scales, b.scales);
}

/// A leaf codec.
proof fn lemma_leaf_codec(w: LeafCodecWire, a: LeafCodecData, b: LeafCodecData)
    requires
        a.same(b),
    ensures
        same_leaf_codec(w, a) == same_leaf_codec(w, b),
{
    reveal(same_leaf_codec);
    lemma_node_ix(w.node, a.node, b.node);
    lemma_registered_spec(w.codec, a.codec, b.codec);
}

} // verus!
