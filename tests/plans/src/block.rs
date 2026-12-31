//! A two-layer block-diffusion model with small sizes and fixed weights, for running a graph with
//! no token order on the CPU. The graph is `coral-model-diffusion`'s, the plans are made by
//! `coral-planner-block-diffusion` and the kernels are `coral-cpu-kernels`'.

use crate::checkpoint::one_name;
use crate::read::{checked, model, ReadBlockPlan};
use crate::tiny::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST};
use coral_cpu_kernels::TARGET;
use coral_cpu_kernels::catalog;
use coral_model_diffusion::graph::{BlockConfig, BlockDiffusion};
use coral_planner_block_diffusion::plan::{build, BlockPlan, BlockPlanRefusal, BlockTarget};
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::model::ModelData;
use coral_plan_schema::config::{reference_of, ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::model::WeightSourceWire;

/// Places of the block.
pub const BLOCK: usize = 5;
/// Token ids, the mask id included.
pub const VOCAB: usize = 11;
/// The mask id.
pub const MASK: i64 = 10;
/// The least number of filled places after each round.
pub const SCHEDULE: [usize; 3] = [2, 3, 5];
/// Numbers a place.
pub const HIDDEN: usize = 16;
/// Numbers a place inside the feed-forward block.
pub const FFN: usize = 24;
/// Attention heads.
pub const HEADS: usize = 2;
/// Requests that may be under way at once.
pub const REQUESTS: u64 = 3;
/// Layers.
pub const LAYERS: usize = 2;

pub use coral_block_diffusion_plugins::{BlockLibrary, Rounds};

/// The model's configuration, for prompts of up to `context` tokens.
pub fn config(context: i64) -> ConfigReader {
    of_sizes(
        context,
        [BLOCK, VOCAB, LAYERS, HIDDEN, FFN, HEADS],
        &SCHEDULE,
    )
}

/// The smallest model that has a plan: prompts of one token, a block of three places, one token id
/// and the mask's, no layer.
pub fn smallest() -> ConfigReader {
    of_sizes(1, [3, 2, 0, 1, 1, 1], &[1, 2, 3])
}

/// A configuration for prompts of up to `context` tokens. The last token id is the mask's.
fn of_sizes(context: i64, sizes: [usize; 6], schedule: &[usize]) -> ConfigReader {
    let [block, vocab, layers, hidden, ffn, heads] = sizes;
    let int = |k: &str, n: usize| (k.to_string(), ConfigValue::Int(n as i64));
    let text = |k: &str, s: &str| (k.to_string(), ConfigValue::Text(s.to_string()));
    let schedule = schedule
        .iter()
        .map(|n| ConfigValue::Int(*n as i64))
        .collect();
    let entries = [
        text("model_type", "block_diffusion"),
        text("hidden_act", "silu"),
        text("torch_dtype", "float32"),
        ("max_prompt_words".to_string(), ConfigValue::Int(context)),
        int("block_length", block),
        int("vocab_size", vocab),
        (
            "mask_token_id".to_string(),
            ConfigValue::Int(vocab as i64 - 1),
        ),
        (
            "filled_after_round".to_string(),
            ConfigValue::List(schedule),
        ),
        int("num_hidden_layers", layers),
        int("hidden_size", hidden),
        int("intermediate_size", ffn),
        int("num_attention_heads", heads),
        int("rms_norm_eps_numerator", 1),
        int("rms_norm_eps_denominator", 100_000),
    ];
    ConfigReader::new(entries.into_iter().collect())
}

/// The CPU.
pub fn target() -> BlockTarget {
    BlockTarget {
        device_kind: TARGET.to_string(),
        backend: TARGET.to_string(),
        copy_digest: COPY_DIGEST.to_vec(),
        host_copy_digest: HOST_COPY_DIGEST.to_vec(),
        host_read_digest: HOST_READ_DIGEST.to_vec(),
        requests: REQUESTS,
    }
}

/// The plan of the configuration `config` on `t`, with kernels from `catalog`.
///
/// # Errors
/// The model or the plan builder refuses it.
pub fn plan(
    config: &mut ConfigReader,
    catalog: &KernelCatalogWire,
    t: &BlockTarget,
) -> Result<BlockPlan, BlockPlanRefusal> {
    let c = BlockConfig::read(config).map_err(BlockPlanRefusal::Model)?;
    let reference = BlockDiffusion
        .reference(config)
        .map_err(BlockPlanRefusal::Model)?;
    build(reference, catalog, t, c.context)
}

/// The plans of `config`'s model, on the CPU ([`target`]).
///
/// # Errors
/// The plan builder refuses the model.
pub fn plans(mut config: ConfigReader) -> Result<ReadBlockPlan, String> {
    plan(&mut config, &catalog(), &target())
        .map(ReadBlockPlan::from)
        .map_err(|e| format!("the plans: {e:?}"))
}

/// **The smallest deployment that a session could serve**: the model with no layer, and its plans
/// for one device of target `backend`, whose copies carry `copy_digest`. The kernels are the CPU's:
/// no device but the CPU runs them. With the origins that [`crate::made_up`] gives its contracts,
/// `verify_deployment` accepts it.
///
/// # Errors
/// The model or the plan builder refuses it.
pub fn without_layers(
    backend: &str,
    copy_digest: Vec<u8>,
) -> Result<(ModelData, DeploymentData), String> {
    let model = model(&BlockDiffusion, smallest()).map_err(|e| format!("the model: {e}"))?;
    let at = BlockTarget {
        backend: backend.to_string(),
        copy_digest,
        ..target()
    };
    let plans = plan(&mut smallest(), &catalog(), &at).map_err(|e| format!("the plans: {e:?}"))?;
    Ok((model, checked(&plans.data)))
}

/// One checkpoint tensor.
pub struct BlockWeight {
    /// Its name.
    pub name: String,
    /// Its leaf in the graph.
    pub node: u64,
    /// Its numbers.
    pub values: Vec<f32>,
}

/// The checkpoint: small numbers from a fixed formula, a norm's around 1. A longer context adds
/// rows to the table of places and changes no other number.
pub fn weights(context: i64) -> Result<Vec<BlockWeight>, ModelError> {
    let sources = reference_of(&BlockDiffusion, &mut config(context))?
        .data
        .weights;
    let tensor = |(n, source): (usize, WeightSourceWire)| {
        let name = one_name(&source.tensors);
        let norm = name.contains("norm");
        let len = source.tensors[0].shape.iter().product();
        let values = (0..len).map(|i| number(n as u64, i, norm)).collect();
        BlockWeight {
            values,
            name,
            node: source.node.0,
        }
    };
    Ok(sources.into_iter().enumerate().map(tensor).collect())
}

/// Number `i` of checkpoint tensor `n`.
fn number(n: u64, i: u64, norm: bool) -> f32 {
    let mixed = (n * 7919 + i * 104_729 + 577) * 2_654_435_761 % (1 << 32);
    let v = ((mixed >> 16) % 129) as f32 / 32.0 - 2.0;
    if norm {
        1.0 + v / 8.0
    } else {
        v / 2.0
    }
}
