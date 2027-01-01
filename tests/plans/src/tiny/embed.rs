//! The smallest token model: one table with a row of logits for each token, and the sampler. Its
//! graph is written here. Its plans are [`crate::tiny::plan`]'s ([`deployment`]) or the servers'
//! own builder's ([`built`]), both over `coral-cpu-kernels`' kernels. No step reads an earlier one,
//! so the logits of a request's next token depend on its last token alone.
use crate::tiny::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST};
use crate::tiny::plan::{build, Tiny, DEVICE};
use coral_cpu_kernels::{catalog, TARGET};
use coral_planner_lm::plan::frame::Pool;
use coral_planner_lm::plan::{build as build_plans, PlanLayout, Plans, Target};
use coral_plan_schema::data::PolicyWire;
use coral_plan_schema::kernel::BatchBucketWire;
use std::num::NonZeroU64;
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_model_llama31::{ops, slot, SETTINGS_WORDS, STAGE_EMIT, STAGE_FILL, STAGE_LOAD};
use coral_plan_schema::data::{GraphWire, HistoryWire, RegisteredSpecWire, StageWire};
use coral_plan_schema::model::{
    LeafCodecWire, ModelWire, ReferenceModelWire, CheckpointTensorWire, WeightSourceWire,
};
use coral_plan_schema::load::{with_load_step, LOAD_EDGE};

fn plain(id: &str) -> RegisteredSpecWire {
    RegisteredSpecWire {
        id: id.to_string(),
        attributes: vec![],
    }
}

/// The model over `vocab` tokens: its graph, its rows and its one checkpoint tensor.
pub fn model(vocab: u64) -> Result<ReferenceModelWire, String> {
    walked(vocab).map(|(_, model)| model)
}

/// The same, with the graph that a plan builder walks.
fn walked(vocab: u64) -> Result<(ModelGraph, ReferenceModelWire), String> {
    let mut g = ModelGraph::default();
    let input = |g: &mut ModelGraph, s, len| -> Result<_, String> {
        let row = g.op_index(ops::INPUT, &[s], Kind::ClientInput)?;
        g.node(row, &[], len)
    };
    let token = input(&mut g, slot::TOKEN, 1)?;
    let position = input(&mut g, slot::POSITION, 1)?;
    let settings = input(&mut g, slot::SETTINGS, SETTINGS_WORDS)?;
    let size = vocab.checked_mul(vocab).ok_or("a table that large")?;
    let row = g.op_index(ops::WEIGHT, &[0, size], Kind::Weight)?;
    let table = g.node(row, &[], size)?;
    let now = |n| (n, Reach::Now);
    let row = g.op_index(ops::LOOKUP, &[1, vocab, vocab], Kind::Continuous)?;
    let logits = g.node(row, &[now(token), now(table)], vocab)?;
    let row = g.op_index(ops::SAMPLE, &[vocab], Kind::Discrete)?;
    let sample = g.node(row, &[now(logits), now(settings), now(position)], 1)?;
    let graph = GraphWire {
        nodes: g.node_data(),
        kinds: g.kinds(),
        laws: vec![],
        parts: vec![],
        // A step that emits computes every node; an earlier step of a prompt computes nothing.
        stages: vec![
            StageWire {
                nodes: (0..g.nodes.len() as u64).collect(),
                outputs: vec![sample.0],
            },
            StageWire {
                nodes: vec![token.0, position.0, table.0],
                outputs: vec![],
            },
        ],
        lens: g.lens(),
        hist: HistoryWire {
            pad: None,
            padded: vec![],
        },
    };
    let (graph, _) = with_load_step(graph).map_err(|e| format!("{e:?}"))?;
    // No feed edge: its three words are 0.
    let words = vec![
        0, 0, 0, token.0, STAGE_FILL, STAGE_EMIT, STAGE_EMIT, 1, sample.0, position.0, settings.0,
        LOAD_EDGE, STAGE_LOAD, 0, 0, 0, vocab,
    ];
    let leaf = |(node, id): (_, &str)| LeafCodecWire {
        node,
        codec: plain(id),
    };
    let weight = WeightSourceWire {
        node: table,
        tensors: vec![CheckpointTensorWire {
            name: "table.weight".to_string(),
            shape: vec![vocab, vocab],
        }],
        dtype: "F32".to_string(),
        codec: plain("coral/f32"),
        scales: None,
    };
    let data = ModelWire {
        graph,
        ops: g.registered_specs(),
        decode: vec![RegisteredSpecWire {
            id: ops::SAMPLE_ONE.to_string(),
            attributes: words,
        }],
        weights: vec![weight],
        leaves: [
            (token, "coral/i32"),
            (position, "coral/i64"),
            (settings, "coral/u32"),
            (sample, "coral/i64"),
        ]
        .map(leaf)
        .into(),
    };
    let codecs = ["coral/f32", "coral/i32", "coral/i64", "coral/u32"]
        .map(plain)
        .into();
    Ok((g, ReferenceModelWire { data, codecs }))
}

/// The plans that **the servers' own builder** makes of the model over `vocab` tokens, from the
/// CPU's kernels: one that serves records of one request with one token, and the one that loads.
/// The model keeps nothing from step to step, so there is no store of pages.
pub fn built(vocab: u64) -> Result<Plans, String> {
    let (graph, reference) = walked(vocab)?;
    let policy = PolicyWire {
        ops: reference.data.ops,
        codecs: reference.codecs,
        decode: reference.data.decode,
        laws: vec![],
        parts: vec![],
    };
    let target = Target {
        device_kind: TARGET.to_string(),
        backend: TARGET.to_string(),
        ranks: vec![DEVICE],
        classes: vec![BatchBucketWire {
            requests: 1,
            tokens: 1,
        }],
        pool: Pool {
            regions: vec![],
            once: false,
        },
        pages: vec![],
        slots: 1,
        width: NonZeroU64::MIN,
        silent_steps: false,
        copy_digest: COPY_DIGEST.to_vec(),
        host_copy_digest: HOST_COPY_DIGEST.to_vec(),
        host_read_digest: HOST_READ_DIGEST.to_vec(),
        host_slice_digest: vec![6; 32],
    };
    let layout = PlanLayout::one_device(
        &graph,
        reference.data.graph,
        policy,
        reference.data.leaves,
        &|_| None,
    );
    layout
        .and_then(|layout| build_plans(layout, &catalog(), &target))
        .map_err(|e| format!("{e:?}"))
}

/// The model over four tokens, with a plan for one token of one request a record and the load plan.
pub fn deployment() -> Result<Tiny, String> {
    build(model(4)?).map_err(|e| format!("{e:?}"))
}
