//! The model of a test's plan, for the tests that call `verify_plan`.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::model::*;

/// The model that plan `d` is about (Rule::Model): its graph and tables, a weight source of the
/// node's length for every weight, and a codec spec for every client input and output. Every codec
/// spec is the plan's first, or an empty one.
pub fn model_of(d: DeploymentData) -> ModelData {
    let codec = || match d.policy.codecs.first() {
        Some(c) => RegisteredSpec {
            id: c.id.clone(),
            attributes: c.attributes.clone(),
        },
        None => RegisteredSpec {
            id: String::new(),
            attributes: vec![],
        },
    };
    let g = &d.reference_graph;
    let mut weights = vec![];
    let mut leaves = vec![];
    for (b, n) in g.nodes.iter().enumerate() {
        let node = NodeIx(b as u64);
        let kind = &g.kinds[n.op as usize];
        if matches!(kind, OpKindData::Weight) {
            let tensors = vec![CheckpointTensorData {
                name: format!("w{b}"),
                shape: vec![g.lens[b]],
            }];
            weights.push(WeightSourceData {
                node,
                tensors,
                dtype: String::new(),
                codec: codec(),
                scales: None,
            });
        }
        if matches!(kind, OpKindData::ClientInput)
            || g.stages.iter().any(|s| s.outputs.contains(&node.0))
        {
            leaves.push(LeafCodecData {
                node,
                codec: codec(),
            });
        }
    }
    ModelData {
        graph: d.reference_graph,
        ops: d.policy.ops,
        decode: d.policy.decode,
        weights,
        leaves,
    }
}
