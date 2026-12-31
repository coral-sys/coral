//! The plans of the tiny Qwen3.6, built by `coral-planner-lm` from the CPU's catalog. Its attention
//! layers keep every step's keys and values in pages of [`PAGE_ROWS`] rows. Its recurrent layers
//! keep two values a request, the convolution's last inputs and the memory, each whole in a unit of
//! the store of states. A record has one new row a request, so a prompt goes in one token a record.
use crate::checkpoint::one_name;
use crate::read::ReadPlans;
use crate::tiny::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST};
use crate::tiny::paged::state_ranges;
use crate::tiny::plan::DEVICE;
use crate::tiny::StoredTensor;
use coral_cpu_kernels::{catalog_for, TARGET};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::Plans;
use coral_model_qwen36::config::Qwen36Config;
use coral_model_qwen36::graph::Qwen36Model;
use coral_model_qwen36::{codec_specs, Qwen36};
use coral_plan_schema::data::RegisteredSpecWire;
use coral_plan_schema::graph::{Kind, ModelGraph};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::model::{ModelWire, ReferenceModelWire, WeightSourceWire};
use coral_plan_schema::token_step::{ops, PromptForm, TokenFamily, TokenModel, TokenStep};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// Rows a page holds.
pub const PAGE_ROWS: u64 = 4;
/// Pages in the pool.
pub const PAGES: u64 = 97;
/// The rows of the block table, which are the most requests held, and the entries of one.
pub const TABLE: (usize, usize) = (32, 16);

/// What the published code said of the tiny model: its configuration, and its tokens for six
/// prompts (`tests/hardware/bench/reference`).
pub const PUBLISHED: &str = include_str!("../../hardware/bench/reference/tiny_qwen36.json");

/// Which part of the model the plans run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TinyPart {
    /// One recurrent and one attention layer, and no experts: the residual after them is the one
    /// before them. No model of the family.
    TwoLayersNoExperts,
    /// Two recurrent and two attention layers, by turns, whole.
    Whole,
    /// The same with a shared expert as wide inside as a routed one, as the real model's is: 8
    /// numbers, where the published run has 7.
    WholeWithEqualExperts,
}

/// The classes of `most` rows and fewer, each with as many requests as rows. The smallest has two:
/// a prompt goes in one token a record, most of which emit nothing, so each class has a pick table,
/// and a request alone takes one row of two.
pub fn classes(most: u64) -> Vec<BatchBucketWire> {
    [2, 4, 8]
        .into_iter()
        .filter(|n| *n <= most)
        .map(|n| BatchBucketWire {
            requests: n,
            tokens: n,
        })
        .collect()
}

/// The `config.json` that the published code ran, and for a part of the model its first layers.
fn config(part: TinyPart) -> Result<String, String> {
    let all: Value = serde_json::from_str(PUBLISHED).map_err(|e| e.to_string())?;
    let mut config = all["config"].clone();
    if part == TinyPart::TwoLayersNoExperts {
        let text = &mut config["text_config"];
        text["layer_types"]
            .as_array_mut()
            .ok_or("no list of layers")?
            .truncate(2);
        text["num_hidden_layers"] = json!(2);
    }
    if part == TinyPart::WholeWithEqualExperts {
        let text = &mut config["text_config"];
        text["shared_expert_intermediate_size"] = text["moe_intermediate_size"].clone();
    }
    Ok(config.to_string())
}

/// The part as a server takes a model whose kernels run one step a request: a prompt goes in token
/// by token.
///
/// # Errors
/// What the model's reader or the graph refuses.
pub fn model(part: TinyPart) -> Result<TokenModel, String> {
    let said = |e: &dyn std::fmt::Debug| format!("{e:?}");
    let text = config(part)?;
    let whole = Qwen36.read(crate::config(&text)?).map_err(|e| said(&e))?;
    let whole = TokenModel {
        prompt: PromptForm::OneToken,
        ..whole
    };
    if part != TinyPart::TwoLayersNoExperts {
        return Ok(whole);
    }
    Ok(TokenModel {
        prompt: PromptForm::OneToken,
        ..mixers_alone(&text)?
    })
}

/// The model in the `config.json` `text` without its experts: each layer is its norm, its recurrent
/// half or its attention, and the sum with its input. No model of the family.
///
/// # Errors
/// What the model's configuration or the graph refuses.
pub fn mixers_alone(text: &str) -> Result<TokenModel, String> {
    let said = |e: &dyn std::fmt::Debug| format!("{e:?}");
    let whole = Qwen36.read(crate::config(text)?).map_err(|e| said(&e))?;
    let m = Qwen36Model::new(Qwen36Config::read(&mut crate::config(text)?).map_err(|e| said(&e))?)?;
    without(
        &whole,
        &m.step(),
        &m.layers
            .iter()
            .map(|l| (l.sum_experts.0, l.sum_mixer))
            .collect(),
    )
}

/// The first `layers` layers of the model in the `config.json` `text` without their first half:
/// each layer is its norm, its experts and the sum with its input. Nothing outlives a step. No
/// model of the family.
///
/// # Errors
/// What the model's configuration or the graph refuses, and more layers than the model has.
pub fn experts_alone(text: &str, layers: usize) -> Result<TokenModel, String> {
    let said = |e: &dyn std::fmt::Debug| format!("{e:?}");
    let config = Qwen36Config::read(&mut crate::config(text)?).map_err(|e| said(&e))?;
    let m = Qwen36Model::new(config)?;
    let step = m.step();
    let data = ModelWire {
        graph: step.graph_data(&m.graph).map_err(|e| said(&e))?,
        ops: m.graph.registered_specs(),
        decode: vec![],
        weights: m.weight_sources(),
        leaves: step.leaf_codecs(),
    };
    let whole = TokenModel {
        region_of: vec![None; m.graph.nodes.len()],
        graph: m.graph.clone(),
        reference: ReferenceModelWire {
            data,
            codecs: codec_specs(),
        },
        stores: vec![],
        regions: vec![],
        max_context_tokens: 64,
        prompt: PromptForm::Pieces,
    };
    let last = layers
        .checked_sub(1)
        .and_then(|l| m.layers.get(l))
        .ok_or("the model has fewer layers")?;
    // A layer's experts read what the layer before them gave, and the last norm what the last layer
    // of these gave.
    let given = std::iter::once(m.embed).chain(m.layers.iter().map(|l| l.sum_experts));
    let mut passed: BTreeMap<u64, NodeIxWire> =
        m.layers.iter().map(|l| l.sum_mixer.0).zip(given).collect();
    passed.extend(
        m.layers[layers..]
            .iter()
            .map(|l| (l.sum_experts.0, last.sum_experts)),
    );
    without(&whole, &step, &passed)
}

/// The model `m` whose nodes `passed` are left out: who reads one reads the node beside it. What
/// the sampled token no longer needs goes too.
pub(crate) fn without(
    m: &TokenModel,
    step: &TokenStep,
    passed: &BTreeMap<u64, NodeIxWire>,
) -> Result<TokenModel, String> {
    let through = |n: NodeIxWire| *passed.get(&n.0).unwrap_or(&n);
    let mut used = vec![false; m.graph.nodes.len()];
    let mut todo = vec![step.sample];
    while let Some(n) = todo.pop() {
        if !std::mem::replace(&mut used[n.0 as usize], true) {
            todo.extend(
                m.graph.nodes[n.0 as usize]
                    .inputs
                    .iter()
                    .map(|(s, _)| through(*s)),
            );
        }
    }
    let (mut g, mut to, mut weights, mut region_of) =
        (ModelGraph::default(), BTreeMap::new(), vec![], vec![]);
    for (old, node) in m.graph.nodes.iter().enumerate().filter(|(n, _)| used[*n]) {
        let row = &m.graph.ops[node.op];
        let new = NodeIxWire(g.nodes.len() as u64);
        to.insert(old as u64, new);
        let mut words = row.attributes.clone();
        if row.kind == Kind::Weight {
            // A weight's first word is its place among the checkpoint's tensors.
            let stored = m
                .reference
                .data
                .weights
                .get(words[0] as usize)
                .ok_or("a weight leaf without its tensor")?;
            words[0] = weights.len() as u64;
            weights.push(WeightSourceWire {
                node: new,
                ..stored.clone()
            });
        }
        let inputs: Vec<_> = node
            .inputs
            .iter()
            .map(|(s, r)| (to[&through(*s).0], *r))
            .collect();
        let op = g.op_index(&row.id, &words, row.kind)?;
        g.node(op, &inputs, node.len)?;
        region_of.push(m.region_of[old]);
    }
    let at = |n: NodeIxWire| {
        to.get(&n.0)
            .copied()
            .ok_or(format!("node {} is left out", n.0))
    };
    let step = TokenStep {
        token: at(step.token)?,
        position: at(step.position)?,
        settings: at(step.settings)?,
        logits: at(step.logits)?,
        sample: at(step.sample)?,
        vocab: step.vocab,
    };
    g.emitting = vec![step.logits, step.sample];
    let data = ModelWire {
        graph: step.graph_data(&g).map_err(|e| format!("{e:?}"))?,
        ops: g.registered_specs(),
        decode: vec![RegisteredSpecWire {
            id: ops::SAMPLE_ONE.to_string(),
            attributes: step.rule_words(),
        }],
        weights,
        leaves: step.leaf_codecs(),
    };
    Ok(TokenModel {
        graph: g,
        reference: ReferenceModelWire {
            data,
            codecs: m.reference.codecs.clone(),
        },
        region_of,
        ..m.clone()
    })
}

/// The CPU's kernels for `classes`.
pub fn kernels(classes: &[BatchBucketWire]) -> KernelCatalogWire {
    catalog_for(classes)
}

/// The plans of `m` for `classes`, or why there are none. Their contracts bound their parameters
/// ([`state_ranges`]).
///
/// # Errors
/// What the builder refuses.
pub fn build_plans(m: &TokenModel, classes: &[BatchBucketWire]) -> Result<ReadPlans, String> {
    build_plans_with(m, classes, None)
}

/// The same with `recurrent_states` units in the store of states; `None`: as many as the requests
/// need.
///
/// # Errors
/// What the builder refuses.
pub fn build_plans_with(
    m: &TokenModel,
    classes: &[BatchBucketWire],
    recurrent_states: Option<u64>,
) -> Result<ReadPlans, String> {
    let mut plans: ReadPlans =
        plans_of(m, &kernels(classes), TABLE.0 as u64, recurrent_states)?.into();
    state_ranges(&mut plans.deployment);
    Ok(plans)
}

/// Where the plans run: the one device, and the room that a session of the tests has.
pub fn placement() -> Placement {
    Placement {
        device_kind: TARGET.to_string(),
        backend: TARGET.to_string(),
        devices: vec![DEVICE],
        rows_per_page: PAGE_ROWS,
        pages: vec![PAGES],
        slots: TABLE.0 as u64,
        recurrent_states: None,
        copy_digest: COPY_DIGEST.to_vec(),
        host_copy_digest: HOST_COPY_DIGEST.to_vec(),
        host_read_digest: HOST_READ_DIGEST.to_vec(),
        host_slice_digest: vec![6; 32],
    }
}

/// [`build_plans`] from the kernels and for the classes of a catalog.
///
/// # Errors
/// What the builder refuses.
pub fn plans_from(m: &TokenModel, kernels: &KernelCatalogWire) -> Result<ReadPlans, String> {
    let mut plans: ReadPlans = plans_of(m, kernels, TABLE.0 as u64, None)?.into();
    state_ranges(&mut plans.deployment);
    Ok(plans)
}

/// The builder's plans of `m` from the kernels, for `slots` requests held and `recurrent_states`
/// units in the store of states; `None`: as many as they need.
///
/// # Errors
/// What the builder refuses.
pub fn plans_of(
    m: &TokenModel,
    kernels: &KernelCatalogWire,
    slots: u64,
    recurrent_states: Option<u64>,
) -> Result<Plans, String> {
    plans_in(m, kernels, slots, recurrent_states, PAGES)
}

/// The same with `pages` pages in the pool.
///
/// # Errors
/// What the builder refuses.
pub fn plans_in(
    m: &TokenModel,
    kernels: &KernelCatalogWire,
    slots: u64,
    recurrent_states: Option<u64>,
    pages: u64,
) -> Result<Plans, String> {
    let at = Placement {
        slots,
        recurrent_states,
        pages: vec![pages],
        ..placement()
    };
    plans_on_gpus(m, &Parallelism::ONE, kernels, &at).map_err(|e| format!("{e:?}"))
}

/// The checkpoint of `part`: number `i` of a tensor is a hash of its name and `i`, in [-0.5, 0.5),
/// as `tiny_checkpoint.py` makes it for the published code; the table of angles is the one that the
/// model makes for a server.
///
/// # Errors
/// As [`model`].
pub fn weights(part: TinyPart) -> Result<Vec<StoredTensor>, String> {
    let tables = Qwen36.tables(crate::config(&config(part)?)?)?;
    let stored = model(part)?
        .reference
        .data
        .weights
        .into_iter()
        .map(|source| {
            let name = one_name(&source.tensors);
            let values = match tables.iter().find(|t| t.name == name) {
                Some(made) => made
                    .bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect(),
                None => numbers(&name, source.tensors[0].shape.iter().product()),
            };
            StoredTensor {
                name,
                node: source.node.0,
                values,
            }
        });
    Ok(stored.collect())
}

fn numbers(name: &str, n: u64) -> Vec<f32> {
    let hash = |h: u64, b: u8| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    let seed = name.bytes().fold(0xcbf2_9ce4_8422_2325, hash);
    let number = |i: u64| {
        let mut x = seed ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        ((x % 1_000_000) as f64 / 1_000_000.0 - 0.5) as f32
    };
    (0..n).map(number).collect()
}
