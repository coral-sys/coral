//! The tiny model with one value that each step makes from the last step's: a short convolution
//! between the last layer and the final norm, beside the two layers whose keys and values lie in
//! pages.
use super::config_of;
use super::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST};
use super::plan::DEVICE;
use coral_cpu_kernels::{catalog_for, TARGET};
use coral_model_llama31::{codec_specs, Config, Model};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::data::RegisteredSpecWire;
use coral_plan_schema::graph::{Kind, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::model::{ModelWire, ReferenceModelWire, CheckpointTensorWire, WeightSourceWire};
use coral_plan_schema::token_step::{ops, RegionWire, StoreWire, TokenModel, TokenStep};

/// The convolution's channels, which are as many as the model is wide.
pub const CHANNELS: u64 = 16;
/// The rows of inputs that a step keeps for the next one.
pub const TAPS: u64 = 2;
/// Rows a page holds.
pub const PAGE_ROWS: u64 = 4;
/// The most requests held.
pub const SLOTS: u64 = 32;
/// The classes: one row a request, as every step reads the value of the last one.
pub const CLASSES: [BatchBucketWire; 2] = [
    BatchBucketWire {
        requests: 1,
        tokens: 1,
    },
    BatchBucketWire {
        requests: 4,
        tokens: 4,
    },
];

/// The model and the node of the value that a step keeps for the next one. `read_again`: one more
/// operator reads that value in the step that made it, a slice of it, which nothing reads.
///
/// # Errors
/// What the model's reader or the graph refuses.
pub fn model(read_again: bool) -> Result<(TokenModel, NodeIxWire), String> {
    parts(read_again).map(|(model, kept, ..)| (model, kept))
}

/// The same, with the step's own nodes and the final norm, whose row a network beside the model
/// goes on from.
pub(super) fn parts(
    read_again: bool,
) -> Result<(TokenModel, NodeIxWire, TokenStep, NodeIxWire), String> {
    let said = |e: &dyn std::fmt::Debug| format!("{e:?}");
    let m = Config::read(&mut config_of(2))
        .map_err(|e| said(&e))
        .and_then(Model::new)?;
    let mut g = m.graph.clone();
    // The nodes from the final norm on are made again, after the convolution.
    let last = g.nodes.split_off(m.norm_out.0 as usize);
    let mut weights = m.weight_sources();
    let length = CHANNELS * (TAPS + 1);
    let row = g.op_index(ops::WEIGHT, &[weights.len() as u64, length], Kind::Weight)?;
    let taps = g.node(row, &[], length)?;
    weights.push(WeightSourceWire {
        node: taps,
        tensors: vec![CheckpointTensorWire {
            name: "conv.weight".to_string(),
            shape: vec![CHANNELS, TAPS + 1],
        }],
        dtype: "F32".to_string(),
        codec: RegisteredSpecWire {
            id: "coral/f32".to_string(),
            attributes: vec![],
        },
        scales: None,
    });
    let x = (m.layers.last().ok_or("no layer")?.sum_ffn, Reach::Now);
    let own = NodeIxWire(g.nodes.len() as u64);
    let row = g.op_index("coral/conv-shift", &[CHANNELS, TAPS], Kind::Continuous)?;
    let kept = g.node(row, &[(own, Reach::Before), x], CHANNELS * TAPS)?;
    let row = g.op_index(
        "coral/conv-step",
        &[CHANNELS, TAPS, m.config.format],
        Kind::Continuous,
    )?;
    let conv = g.node(
        row,
        &[(kept, Reach::Before), x, (taps, Reach::Now)],
        CHANNELS,
    )?;
    let mut before_norm = conv;
    if read_again {
        let row = g.op_index(
            "coral/slice",
            &[1, CHANNELS * TAPS, 0, CHANNELS],
            Kind::Continuous,
        )?;
        before_norm = g.node(row, &[(kept, Reach::Now)], CHANNELS)?;
    }
    // The norm reads the convolution, the head the norm, and the sampler the head.
    let moved = |n: NodeIxWire| {
        if n.0 < m.norm_out.0 {
            n
        } else {
            NodeIxWire(n.0 + before_norm.0 + 1 - m.norm_out.0)
        }
    };
    for (at, node) in last.iter().enumerate() {
        let from = |(s, r): &(NodeIxWire, Reach)| {
            if at == 0 && *s == x.0 {
                (conv, *r)
            } else {
                (moved(*s), *r)
            }
        };
        g.node(
            node.op,
            &node.inputs.iter().map(from).collect::<Vec<_>>(),
            node.len,
        )?;
    }
    g.emitting = m.graph.emitting.iter().map(|n| moved(*n)).collect();
    let step = TokenStep {
        logits: moved(m.logits),
        sample: moved(m.sample),
        ..m.step()
    };
    let data = ModelWire {
        graph: step.graph_data(&g).map_err(|e| said(&e))?,
        ops: g.registered_specs(),
        decode: vec![RegisteredSpecWire {
            id: ops::SAMPLE_ONE.to_string(),
            attributes: step.rule_words(),
        }],
        weights,
        leaves: step.leaf_codecs(),
    };
    let reference = ReferenceModelWire {
        data,
        codecs: codec_specs(&m.config),
    };
    let mut model = m.token_model(reference);
    // The layers' nodes are where they were. The state has a store of its own, and a region with
    // the nodes that read it.
    model.region_of.truncate(m.norm_out.0 as usize);
    model.region_of.resize(g.nodes.len(), None);
    for n in kept.0..=before_norm.0 {
        model.region_of[n as usize] = Some(model.regions.len() as u64);
    }
    model.regions.push(RegionWire {
        store: 1,
        cell_bytes: 4 * CHANNELS * TAPS,
        has_stated_values: true,
    });
    model.stores.push(StoreWire {
        cells: Some(1),
        steps_read: Some(1),
        in_place: false,
    });
    model.graph = g;
    Ok((model, kept, step, moved(m.norm_out)))
}

/// The CPU's kernels for `classes`.
pub fn kernels(classes: &[BatchBucketWire]) -> KernelCatalogWire {
    catalog_for(classes)
}

/// The one device.
pub fn placement() -> Placement {
    Placement {
        device_kind: TARGET.to_string(),
        backend: TARGET.to_string(),
        devices: vec![DEVICE],
        rows_per_page: PAGE_ROWS,
        pages: vec![161],
        slots: SLOTS,
        recurrent_states: None,
        copy_digest: COPY_DIGEST.to_vec(),
        host_copy_digest: HOST_COPY_DIGEST.to_vec(),
        host_read_digest: HOST_READ_DIGEST.to_vec(),
        host_slice_digest: vec![6; 32],
    }
}
