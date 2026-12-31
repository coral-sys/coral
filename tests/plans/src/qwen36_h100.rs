//! The plans of the real Qwen3.6-35B-A3B on one H100 without draft tokens, from its 16-bit and its
//! FP8 checkpoint, for the tests that read them (`tests/qwen36_h100`,
//! `tests/qwen36_h100_fp8_plan`). Without a class for pieces in the catalog, a prompt goes in token
//! by token.
use crate::config;
use crate::read::ReadPlans;
use coral_kernel_h100::pools::{HEADS_16_2, STATES_113};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_model_qwen36::{Qwen36, Qwen36Fp8};
use coral_plan_schema::kernel::{BatchBucketListWire, KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::{PromptForm, TokenFamily};

/// The published `config.json`.
pub const PUBLISHED: &str = include_str!("../../../std/models/configs/qwen36_35b_a3b.config.json");

/// The published `config.json` of its checkpoint in 8-bit floats.
pub const PUBLISHED_FP8: &str =
    include_str!("../../../std/models/configs/qwen36_35b_a3b_fp8.config.json");

/// The pages of the pool, of 64 rows each, as the 16-bit checkpoint's target has them: one request
/// of the model's whole context beside others.
pub const PAGES: u64 = 4_736;

/// `catalog` with the classes of 2, 4 and 8 requests up to `most`, a row each. A request alone
/// takes one row of two.
#[must_use]
pub fn with_classes_up_to(most: u64, mut catalog: KernelCatalogWire) -> KernelCatalogWire {
    let classes = [2, 4, 8]
        .into_iter()
        .filter(|n| *n <= most)
        .map(|n| BatchBucketWire {
            requests: n,
            tokens: n,
        })
        .collect();
    catalog.batch_buckets = vec![BatchBucketListWire {
        devices: 1,
        buckets: classes,
    }];
    catalog
}

/// One H100 with `pages` pages, and as many recurrent states as its kernels are built for.
#[must_use]
pub fn placement(pages: u64) -> Placement {
    Placement {
        rows_per_page: HEADS_16_2.PAGE as u64,
        recurrent_states: Some(STATES_113 as u64),
        ..crate::h100::placement(pages)
    }
}

/// The plans of the model in `text`, the 16-bit checkpoint's, from the kernels of `catalog`, with
/// `pages` pages.
///
/// # Errors
/// The model or the plan builder refuses.
pub fn plans_of(text: &str, catalog: &KernelCatalogWire, pages: u64) -> Result<ReadPlans, String> {
    plans_by(&Qwen36, text, catalog, pages)
}

/// The same of the 8-bit checkpoint.
///
/// # Errors
/// The model or the plan builder refuses.
pub fn fp8_plans_of(
    text: &str,
    catalog: &KernelCatalogWire,
    pages: u64,
) -> Result<ReadPlans, String> {
    plans_by(&Qwen36Fp8, text, catalog, pages)
}

fn plans_by(
    by: &dyn TokenFamily,
    text: &str,
    catalog: &KernelCatalogWire,
    pages: u64,
) -> Result<ReadPlans, String> {
    let mut model = by.read(config(text)?).map_err(|e| format!("{e:?}"))?;
    // Without a class of pieces a target says that a prompt goes in word by word.
    if catalog
        .batch_buckets
        .iter()
        .flat_map(|l| &l.buckets)
        .all(|c| c.tokens <= c.requests)
    {
        model.prompt = PromptForm::OneToken;
    }
    plans_on_gpus(&model, &Parallelism::ONE, catalog, &placement(pages))
        .map(ReadPlans::from)
        .map_err(|e| format!("plan builder: {e:?}"))
}
