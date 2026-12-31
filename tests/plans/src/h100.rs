//! The plans of Llama 3.1 8B on one H100, for the tests that check them and those that open them on
//! a fake driver.
use crate::config;
use crate::llama::EIGHT_B;
use crate::read::ReadPlans;
use coral_model_llama31::Llama31;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_device_h100::constants;
use coral_plan_schema::family::BatchBucketRange;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::token_step::TokenFamily;

/// The pool that one H100 starts with: 28,672 pages of [`PAGE_ROWS`] rows.
pub const PAGES: u64 = 28_672;

/// The rows of a page, which the target fixes and not the card.
pub const PAGE_ROWS: u64 = 16;

/// Llama's attention at the step sizes of a test: with a request's keys in several parts where
/// there is such a kernel, else on the build with room for fewer requests. The target has those of
/// these lines that decide at a size of its own.
pub const IN_PARTS: &[(&str, BatchBucketRange)] = &[
    ("fa3_prepare_varlen_w1_split", BatchBucketRange::ANY),
    ("fa3_prepare_varlen_w1_split_8", BatchBucketRange::ANY),
    ("fa3_prepare_varlen_w2_split", BatchBucketRange::ANY),
    ("fa3_prepare_varlen_w1", BatchBucketRange::ANY),
    ("fa3_prepare_varlen_w1_half", BatchBucketRange::ANY),
];

/// One H100 as its startup fixes it ([`constants`]), with a pool of `pages` pages.
#[must_use]
pub fn placement(pages: u64) -> Placement {
    let at = constants();
    Placement {
        device_kind: at.device_kind,
        backend: at.backend,
        devices: vec![at.first_gpu],
        rows_per_page: PAGE_ROWS,
        pages: vec![pages],
        slots: at.max_requests,
        recurrent_states: None,
        copy_digest: at.copy_digest,
        host_copy_digest: at.host_copy_digest.to_vec(),
        host_read_digest: at.host_read_digest.to_vec(),
        host_slice_digest: at.host_slice_digest.to_vec(),
    }
}

/// The `config.json` of the same model with `layers` layers.
///
/// # Errors
/// The published file does not say its layers as this reads them.
pub fn cut(layers: usize) -> Result<String, String> {
    let old = "\"num_hidden_layers\":32";
    let one = EIGHT_B.matches(old).count() == 1;
    one.then(|| EIGHT_B.replace(old, &format!("\"num_hidden_layers\":{layers}")))
        .ok_or_else(|| format!("no {old}"))
}

/// The plans of the model in `text` from the kernels of `catalog`, with `pages` pages, by the
/// builder that a one-card target calls.
///
/// # Errors
/// The model or the plan builder refuses.
pub fn plans_of(text: &str, catalog: &KernelCatalogWire, pages: u64) -> Result<ReadPlans, String> {
    let model = Llama31.read(config(text)?).map_err(|e| format!("{e:?}"))?;
    plans_on_gpus(&model, &Parallelism::ONE, catalog, &placement(pages))
        .map(ReadPlans::from)
        .map_err(|e| format!("plan builder: {e:?}"))
}
