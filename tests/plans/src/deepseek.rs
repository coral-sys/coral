//! DeepSeek-V2-Lite at small sizes with made-up weights, for the CPU: its plans, for several
//! requests whose latents and keys lie in pages. The graph is the model's own
//! (`coral-model-deepseek2`), the kernels are `coral-cpu-kernels`'. They are checked under the
//! served library.
use crate::read::ReadPlans;
use crate::tiny::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST};
use crate::tiny::paged::state_ranges;
use crate::tiny::plan::DEVICE;
use crate::tiny::StoredTensor;
use coral_cpu_kernels::{catalog, TARGET};
use coral_model_deepseek2::graph::SHARED_HALVES;
use coral_model_deepseek2::{DeepSeek, DeepSeekModel};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::{BuildError, Plans};
use coral_plan_schema::config::{reference_of, ConfigReader};
use coral_plan_schema::kernel::{BatchBucketListWire, KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::model::{ReferenceModelWire, CheckpointTensorWire};
use coral_plan_schema::token_step::{PromptForm, TokenFamily, TokenModel};

/// Rows a page holds.
pub const PAGE_ROWS: u64 = 4;
/// Pages in the pool.
pub const PAGES: u64 = 161;
/// The rows of the block table and the entries of one, as the CPU's kernels read it.
pub const TABLE: (usize, usize) = (32, 16);
/// The record classes, one plan each: a token of each of up to 8 requests, prompts of them, and
/// both for one request alone.
pub const CLASSES: [BatchBucketWire; 4] = [
    BatchBucketWire {
        requests: 8,
        tokens: 8,
    },
    BatchBucketWire {
        requests: 8,
        tokens: 64,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 1,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 8,
    },
];

/// One class alone: one request, one token a step, its prompt too.
pub const ONE: [BatchBucketWire; 1] = [CLASSES[2]];
/// One class alone, of up to two requests with one token each. A request alone has a row of padding
/// after its own.
pub const TWO: [BatchBucketWire; 1] = [BatchBucketWire {
    requests: 2,
    tokens: 2,
}];

/// The published settings of DeepSeek-V2-Lite that Coral reads (`std/models/configs/README.md`).
pub const LITE: &str = include_str!("../../../std/models/configs/deepseek_v2_lite.config.json");
/// The same with the settings of its trained draft head in it, as `tools/drafters/make_drafter.py`
/// puts them there.
pub const LITE_EAGLE: &str =
    include_str!("../../../std/models/configs/deepseek_v2_lite_eagle.config.json");
/// The layers.
pub const LAYERS: u64 = 3;

/// The configuration at small sizes, those of the tiny model in the model's own reference test
/// (`tiny_deepseek.json`). The first `dense` layers have one feed-forward block each, the ones
/// after them experts.
///
/// # Errors
/// A key that the published file does not have so.
pub fn config(dense: u64) -> Result<ConfigReader, String> {
    let numbers = [
        ("hidden_size", "2048", 10),
        ("intermediate_size", "10944", 14),
        ("num_attention_heads", "16", 2),
        ("num_key_value_heads", "16", 2),
        ("num_hidden_layers", "27", LAYERS),
        ("first_k_dense_replace", "1", dense),
        ("qk_nope_head_dim", "128", 4),
        ("qk_rope_head_dim", "64", 8),
        ("kv_lora_rank", "512", 6),
        ("v_head_dim", "128", 5),
        ("n_routed_experts", "64", 5),
        ("num_experts_per_tok", "6", 2),
        ("moe_intermediate_size", "1408", 3),
        ("vocab_size", "102400", 32),
        ("max_position_embeddings", "163840", 64),
    ];
    let texts = [
        (
            "\"routed_scaling_factor\":1.0",
            "\"routed_scaling_factor\":2.5".to_string(),
        ),
        (
            "\"rms_norm_eps\":1e-06",
            "\"rms_norm_eps\":0.01".to_string(),
        ),
        ("\"bfloat16\"", "\"float32\"".to_string()),
    ];
    let named = |(key, old, new): (&str, &str, u64)| {
        (format!("\"{key}\":{old}"), format!("\"{key}\":{new}"))
    };
    let swaps = numbers
        .into_iter()
        .map(named)
        .chain(texts.into_iter().map(|(a, b)| (a.to_string(), b)));
    let mut text = LITE.to_string();
    for (old, new) in swaps {
        // A number ends at its key's comma or brace, so 1 is not the start of 16.
        let at = text.match_indices(&old).map(|(at, _)| at).find(|at| {
            !text[at + old.len()..].starts_with(|c: char| c.is_ascii_digit() || c == '.')
        });
        let at = at.ok_or_else(|| format!("the published configuration has no {old}"))?;
        text.replace_range(at..at + old.len(), &new);
    }
    crate::config(&text)
}

/// The model's graph, its rows, its checkpoint tensors and its rule.
///
/// # Errors
/// What the model's reader refuses.
pub fn reference(dense: u64) -> Result<ReferenceModelWire, String> {
    reference_at(config(dense)?)
}

/// [`reference()`] of the model that `config` describes.
///
/// # Errors
/// What the model's reader refuses.
pub fn reference_at(mut config: ConfigReader) -> Result<ReferenceModelWire, String> {
    reference_of(&DeepSeek, &mut config).map_err(|e| format!("{e:?}"))
}

/// The plans, one for each of `classes` and those that load and store the table, or why there are
/// none. Their contracts bound their parameters ([`state_ranges`]).
///
/// # Errors
/// What the builder refuses.
pub fn plans(dense: u64, classes: &[BatchBucketWire]) -> Result<ReadPlans, String> {
    plans_of(config(dense)?, classes)
}

/// The published configuration, whose numbers these kernels hold in 32 bits. For the plan check
/// alone: no test has a memory for its 59 GiB.
///
/// # Errors
/// A published file that does not read.
pub fn published_sizes() -> Result<ConfigReader, String> {
    crate::config(&LITE.replacen("\"bfloat16\"", "\"float32\"", 1))
}

/// [`plans`] of the model that `config` describes.
///
/// # Errors
/// What the reader or the builder refuses.
pub fn plans_of(config: ConfigReader, classes: &[BatchBucketWire]) -> Result<ReadPlans, String> {
    plans_with(config, classes, &|_| {})
}

/// [`plans_of`] with the kernels as `change` leaves them.
///
/// # Errors
/// As [`plans_of`].
pub fn plans_with(
    config: ConfigReader,
    classes: &[BatchBucketWire],
    change: &dyn Fn(&mut KernelCatalogWire),
) -> Result<ReadPlans, String> {
    built(config, classes, change, &|m, kernels, at| {
        plans_on_gpus(m, &Parallelism::ONE, kernels, at)
    })
}

/// [`plans_of`] with the shared experts in two halves, each as wide as a routed expert, both on the
/// one device.
///
/// # Errors
/// As [`plans_of`].
pub fn plans_in_halves(
    config: ConfigReader,
    classes: &[BatchBucketWire],
) -> Result<ReadPlans, String> {
    let shared = DeepSeekModel::shared_experts(config.clone())?;
    built(config, classes, &|_| {}, &|m, kernels, at| {
        plans_on_gpus(
            m,
            &Parallelism::in_halves(&SHARED_HALVES, &shared),
            kernels,
            at,
        )
    })
}

type Builder<'a> =
    &'a dyn Fn(&TokenModel, &KernelCatalogWire, &Placement) -> Result<Plans, BuildError>;

fn built(
    config: ConfigReader,
    classes: &[BatchBucketWire],
    change: &dyn Fn(&mut KernelCatalogWire),
    build: Builder<'_>,
) -> Result<ReadPlans, String> {
    // A step of one token a request may then give no token: the tests send prompts in pieces and
    // token by token.
    let model = DeepSeek.read(config).map_err(|e| format!("{e:?}"))?;
    let model = TokenModel {
        prompt: PromptForm::OneToken,
        ..model
    };
    let at = Placement {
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
    };
    // The CPU's kernels take any number of rows; their entries list the classes that other tests
    // use.
    let mut kernels = catalog();
    kernels.batch_buckets = vec![BatchBucketListWire {
        devices: 1,
        buckets: classes.to_vec(),
    }];
    for e in &mut kernels.entries {
        e.covers.buckets = classes.to_vec();
    }
    change(&mut kernels);
    let mut plans: ReadPlans = build(&model, &kernels, &at)
        .map_err(|e| format!("{e:?}"))?
        .into();
    state_ranges(&mut plans.deployment);
    Ok(plans)
}

/// The checkpoint, tensor by tensor, with another number in every place: `x`, a hash of the
/// tensor's name and the index in [-0.5, 0.5), as the model's own reference test has it, then
/// `1 + x / 2` for a norm and `3 x` for the others. With `x` alone the largest logits are so close
/// that a wrong plan gives the same tokens. The frequencies of the turning are the table that the
/// model makes for a server.
///
/// # Errors
/// As [`plans`].
pub fn weights(dense: u64) -> Result<Vec<StoredTensor>, String> {
    let tables = DeepSeek.tables(config(dense)?)?;
    let value = |seed: u64, i: u64| {
        let mut x = seed ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        (x % 1_000_000) as f64 / 1_000_000.0 - 0.5
    };
    let tensor = |(CheckpointTensorWire { name, shape }, node): (CheckpointTensorWire, u64)| {
        let step = |h: u64, b: u8| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        let seed = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, step);
        let values = match tables.iter().find(|t| t.name == name) {
            Some(made) => made
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            None => {
                let stretched = |x: f64| {
                    if name.contains("norm") {
                        1.0 + x / 2.0
                    } else {
                        3.0 * x
                    }
                };
                (0..shape.iter().product())
                    .map(|i| stretched(value(seed, i)) as f32)
                    .collect()
            }
        };
        StoredTensor { name, node, values }
    };
    let sources = reference(dense)?.data.weights;
    Ok(sources
        .iter()
        .flat_map(|source| {
            source
                .tensors
                .iter()
                .map(move |t| (t.clone(), source.node.0))
        })
        .map(tensor)
        .collect())
}
