//! Controls for the reference model's bytes (`model_bytes`): a change of any one field, of an enum
//! case, of how items split between neighbouring lists or of a text gives other bytes and another
//! digest; equal models give equal ones. The proof (`lemma_model_bytes_same`) covers every model;
//! these runs show the writer on concrete ones. They speak of the bytes only: a field the bytes
//! forgot would show here, one that the relation `same_model_data` forgot would not.
use coral_graph_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::model::{
    LeafCodecData, ModelData, WeightScalesData, CheckpointTensorData, WeightSourceData,
};
use coral_plan_devices::model_bytes::{model_bytes, model_digest};
use std::collections::HashMap;

fn id(base: u64, sub: u64) -> NodeIdData {
    NodeIdData {
        base: NodeIx(base),
        sub,
    }
}

fn node(op: u64) -> NodeData {
    NodeData {
        op,
        inputs: vec![InputData {
            source: id(1, 2),
            edge: 3,
            lo: 4,
            hi: Some(5),
            pick: PickData::Each,
        }],
    }
}

fn row(name: &str) -> RegisteredSpec {
    RegisteredSpec {
        id: name.to_string(),
        attributes: vec![6, 7],
    }
}

/// A model with a value in every field.
fn model() -> ModelData {
    ModelData {
        graph: GraphData {
            nodes: vec![node(0), node(1)],
            kinds: vec![
                OpKindData::ClientInput,
                OpKindData::Weight,
                OpKindData::Continuous,
                OpKindData::Discrete,
            ],
            laws: vec![LawUseData {
                law: 8,
                node: 9,
                nodes: vec![(id(10, 11), node(2))],
                lens: vec![(
                    id(12, 13),
                    LenRuleData {
                        konst: 14,
                        coeff: 15,
                        of: id(16, 17),
                    },
                )],
            }],
            parts: vec![PartUseData {
                op: 18,
                axis: AxisData::Output,
                extent: 19,
                parts: vec![IntervalsData {
                    ranges: vec![(20, 21), (22, 23)],
                }],
                ops: vec![24, 25],
                combine: 26,
                in_axes: vec![Some(AxisData::Reduction), None, Some(AxisData::Expert)],
                in_slices: vec![Some(OpListData { ops: vec![27] }), None],
                out_slices: Some(OpListData { ops: vec![28] }),
            }],
            stages: vec![StageData {
                nodes: vec![29, 30],
                outputs: vec![31],
            }],
            lens: vec![32, 33],
            padding: PaddingSpecData {
                pad: Some(34),
                padded: vec![(
                    35,
                    PadEdgeData {
                        base: 36,
                        steps: 37,
                    },
                )],
            },
        },
        ops: vec![row("op")],
        decode: vec![row("decode")],
        weights: vec![WeightSourceData {
            node: NodeIx(38),
            tensors: vec![
                tensor("model.weight", &[39, 40]),
                tensor("model.other", &[39, 40]),
            ],
            dtype: "BF16".to_string(),
            codec: row("bf16"),
            scales: None,
        }],
        leaves: vec![LeafCodecData {
            node: NodeIx(41),
            codec: row("u32"),
        }],
    }
}

fn tensor(name: &str, shape: &[u64]) -> CheckpointTensorData {
    CheckpointTensorData {
        name: name.to_string(),
        shape: shape.to_vec(),
    }
}

/// Scales for the one weight.
fn scales() -> WeightScalesData {
    WeightScalesData {
        tensors: vec![tensor("model.scales", &[1, 2])],
        dtype: "F32".to_string(),
        block_rows: 43,
        block_cols: 44,
    }
}

/// `(what, the model with that one thing changed)`.
macro_rules! changed {
    ($($m:ident: $($change:expr),+ $(,)?);* $(;)?) => {
        vec![$({
            let mut $m = model();
            $($change;)+
            (stringify!($($change),+), $m)
        }),*]
    };
}

#[test]
fn a_change_of_any_field_changes_the_bytes_and_the_digest() {
    let cases = changed! {
        m: m.graph.nodes.truncate(1);
        m: m.graph.nodes.swap(0, 1);
        m: m.graph.nodes[0].op = 99;
        m: m.graph.nodes[0].inputs.clear();
        m: m.graph.nodes[0].inputs[0].source.base = NodeIx(99);
        m: m.graph.nodes[0].inputs[0].source.sub = 99;
        m: m.graph.nodes[0].inputs[0].edge = 99;
        m: m.graph.nodes[0].inputs[0].lo = 99;
        m: m.graph.nodes[0].inputs[0].hi = Some(99);
        m: m.graph.nodes[0].inputs[0].hi = None;
        m: m.graph.nodes[0].inputs[0].pick = PickData::Group;
        m: m.graph.nodes[0].inputs[0].pick = PickData::Ends(4);
        m: m.graph.nodes[0].inputs[0].pick = PickData::Ends(1);
        m: m.graph.kinds[0] = OpKindData::Weight;
        m: m.graph.kinds[0] = OpKindData::Continuous;
        m: m.graph.kinds[0] = OpKindData::Discrete;
        m: m.graph.laws.clear();
        m: m.graph.laws[0].law = 99;
        m: m.graph.laws[0].node = 99;
        m: m.graph.laws[0].nodes[0].0 = id(99, 11);
        m: m.graph.laws[0].nodes[0].1.op = 99;
        m: m.graph.laws[0].lens[0].0 = id(12, 99);
        m: m.graph.laws[0].lens[0].1.konst = 99;
        m: m.graph.laws[0].lens[0].1.coeff = 99;
        m: m.graph.laws[0].lens[0].1.of = id(99, 17);
        m: m.graph.parts.clear();
        m: m.graph.parts[0].op = 99;
        m: m.graph.parts[0].axis = AxisData::Reduction;
        m: m.graph.parts[0].axis = AxisData::Expert;
        m: m.graph.parts[0].extent = 99;
        m: m.graph.parts[0].parts[0].ranges[1].0 = 99;
        m: m.graph.parts[0].parts[0].ranges[1].1 = 99;
        m: m.graph.parts[0].ops[1] = 99;
        m: m.graph.parts[0].combine = 99;
        m: m.graph.parts[0].in_axes[1] = Some(AxisData::Output);
        m: m.graph.parts[0].in_slices[1] = Some(OpListData { ops: vec![] });
        m: m.graph.parts[0].in_slices[0] = Some(OpListData { ops: vec![99] });
        m: m.graph.parts[0].out_slices = None;
        m: m.graph.stages[0].nodes[0] = 99;
        m: m.graph.stages[0].outputs[0] = 99;
        m: m.graph.stages[0] = StageData { nodes: vec![29], outputs: vec![30, 31] };
        m: m.graph.lens[1] = 99;
        m: m.graph.padding.pad = None;
        m: m.graph.padding.pad = Some(99);
        m: m.graph.padding.padded[0].0 = 99;
        m: m.graph.padding.padded[0].1.base = 99;
        m: m.graph.padding.padded[0].1.steps = 99;
        m: m.ops[0].id.push('x');
        m: m.ops[0].attributes[1] = 99;
        m: m.decode[0].id.push('x');
        m: m.decode[0].attributes[1] = 99;
        m: m.ops.push(row("decode")), m.decode.clear();
        m: m.weights.clear();
        m: m.weights[0].node = NodeIx(99);
        m: m.weights[0].tensors[0].name = "model.weighs".to_string();
        m: m.weights[0].tensors[1].name = "model.others".to_string();
        m: m.weights[0].tensors.swap(0, 1);
        m: m.weights[0].tensors.truncate(1);
        m: m.weights[0].tensors = vec![tensor("model.weightmodel.other", &[39, 40])];
        m: m.weights[0].tensors[0].name = "model.weightB".to_string(), m.weights[0].dtype = "F16".to_string();
        m: m.weights[0].tensors[0].shape = vec![40, 39], m.weights[0].tensors[1].shape = vec![40, 39];
        m: m.weights[0].tensors[0].shape = vec![40, 39];
        m: m.weights[0].tensors[1].shape = vec![40, 39];
        m: m.weights[0].tensors[1].shape = vec![];
        m: m.weights[0].tensors[0].shape = vec![38, 40], m.weights[0].tensors[1].shape = vec![40, 40];
        m: m.weights[0].tensors[0].shape = vec![40, 40], m.weights[0].tensors[1].shape = vec![38, 40];
        m: m.weights[0].dtype = "F16".to_string();
        m: m.weights[0].dtype = "\u{442}16".to_string();
        m: m.weights[0].codec.id = "fp16".to_string();
        m: m.weights[0].codec.attributes.push(0);
        m: m.weights[0].scales = Some(scales());
        m: m.weights[0].scales = Some(WeightScalesData { tensors: vec![tensor("model.scale2", &[1, 2])], ..scales() });
        m: m.weights[0].scales = Some(WeightScalesData { tensors: vec![], ..scales() });
        m: m.weights[0].scales = Some(WeightScalesData { tensors: vec![tensor("model.scales", &[2, 1])], ..scales() });
        m: m.weights[0].scales = Some(WeightScalesData { dtype: "BF16".to_string(), ..scales() });
        m: m.weights[0].scales = Some(WeightScalesData { block_rows: 99, ..scales() });
        m: m.weights[0].scales = Some(WeightScalesData { block_cols: 99, ..scales() });
        m: m.leaves.clear();
        m: m.leaves[0].node = NodeIx(99);
        m: m.leaves[0].codec.id = "i32".to_string();
        m: m.leaves[0].codec.attributes[0] = 99;
    };
    let mut bytes = HashMap::from([(model_bytes(&model()), "no change")]);
    let mut digests = HashMap::from([(model_digest(&model()), "no change")]);
    for (what, m) in &cases {
        assert_eq!(
            bytes.insert(model_bytes(m), what),
            None,
            "{what}: bytes of another model"
        );
        assert_eq!(
            digests.insert(model_digest(m), what),
            None,
            "{what}: digest of another model"
        );
    }
}

/// **A row whose tensors have one shape is written with that one shape**, after their names, and
/// the digest of this model is pinned: another number means another name for a model that did not
/// change. The same row with one shape changed is written with a list of shapes, which is longer.
#[test]
fn tensors_of_one_shape_keep_the_digest_they_had() {
    let digest: String = model_digest(&model())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        digest,
        "f1be89d1cdf52d9d7936393de9916dc73dad5b8a4bbfcf11ed7659f64169180b"
    );
    let mut other = model();
    other.weights[0].tensors[1].shape[0] = 41;
    assert!(model_bytes(&other).len() > model_bytes(&model()).len());
}

#[test]
fn equal_models_have_equal_bytes_and_digests() {
    assert_eq!(model_bytes(&model()), model_bytes(&model()));
    assert_eq!(model_digest(&model()), model_digest(&model()));
}
