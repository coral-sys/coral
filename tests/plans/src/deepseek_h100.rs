//! The plans of the real DeepSeek-V2-Lite on one H100, for the tests that read them
//! (`tests/deepseek_h100*.rs` here, and tests of the fake driver).
use crate::config;
use crate::deepseek::LITE;
use crate::h100::placement;
use crate::read::ReadPlans;
use coral_kernel_h100::catalog::by_vocab::vocab_102400;
use coral_model_deepseek2::graph::SHARED_HALVES;
use coral_model_deepseek2::{DeepSeek, DeepSeekModel};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::family::{BatchBucketRange, KernelChoice};
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::TokenFamily;

/// The pages of the pool in these tests, of 16 rows each: six requests of the model's whole
/// context. The target counts its own, which are more. No contract says them.
pub const PAGES: u64 = 61_440;

/// Step sizes without draft tokens at which this model has all of its kernels: a token of each
/// request, and prompts of up to 4,096 rows.
#[rustfmt::skip]
const PLAIN: [BatchBucketWire; 15] = [
    size(1, 1), size(2, 2), size(3, 3), size(4, 4), size(8, 8), size(16, 16), size(24, 24), size(32, 32),
    size(32, 256), size(32, 512), size(32, 768), size(32, 1024), size(32, 1536), size(32, 2048), size(32, 4096),
];

const fn size(requests: u64, rows: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests,
        tokens: rows,
    }
}

/// A token of each request on the attention without a causal mask, as the target has it.
pub const WITHOUT_A_MASK: &[(&str, BatchBucketRange)] = &[
    ("latent_split_4", BatchBucketRange::ANY),
    ("latent_split_8", BatchBucketRange::ANY),
    ("latent_split_16", BatchBucketRange::ANY),
    ("latent_split_24", BatchBucketRange::ANY),
];

/// Those step sizes.
#[must_use]
pub fn plain_sizes() -> &'static [BatchBucketWire] {
    &PLAIN
}

/// The card's catalog for this model with [`plain_sizes`] as its step sizes, of which the server
/// names some. It has none of the ten sizes for draft tokens.
#[must_use]
pub fn at_every_step() -> KernelCatalogWire {
    vocab_102400::catalog_for(KernelChoice {
        classes: plain_sizes(),
        preferences: WITHOUT_A_MASK,
    })
}

/// The plans of the published model from the kernels of `catalog`, with `pages` pages: the shared
/// experts in two halves, which one kernel takes as two experts more, as the target has them. The
/// model is read without draft tokens, which the target's steps have room for: the plans that a
/// start has are [`crate::start::started`]'s.
///
/// # Errors
/// The model or the plan builder refuses.
pub fn plans_in_halves(catalog: &KernelCatalogWire, pages: u64) -> Result<ReadPlans, String> {
    let model = DeepSeek.read(config(LITE)?).map_err(|e| format!("{e:?}"))?;
    let shared = DeepSeekModel::shared_experts(config(LITE)?)?;
    let plans = plans_on_gpus(
        &model,
        &Parallelism::in_halves(&SHARED_HALVES, &shared),
        catalog,
        &placement(pages),
    );
    plans
        .map(ReadPlans::from)
        .map_err(|e| format!("plan builder: {e:?}"))
}
