//! The plans of the real Gemma 3 27B on two MI210s, for the tests that read them
//! (`tests/gemma3_27b`): one placement and the published configuration. They are checked under the
//! served library.
use crate::config;
use crate::read::ReadPlans;
use coral_gemma3_mi210::kernels;
use coral_model_gemma3::graph::{Gemma3Window, HALVES};
use coral_planner_lm::plan::halves::{plans_on_gpus_with_steps_kept, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::one_card::StepsKept;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::token_step::{TokenFamily as _, TokenModel};
use coral_server_startup::WithDraftTokens;
use std::num::NonZeroU64;
use std::sync::LazyLock;

/// The published settings of Gemma 3 27B that Coral reads (`std/models/configs/README.md`).
pub const TWENTY_SEVEN_B: &str = include_str!("../../../std/models/configs/gemma3_27b.config.json");

/// The pages of the two stores, of the layers that see all words and of the sliding-window ones,
/// that both cards have room for.
pub const PAGES: [u64; 2] = [3_000, 1_000];

/// The plans of the whole model, built once a test process: a control that needs a wrong plan
/// changes a copy.
static WHOLE: LazyLock<Result<ReadPlans, String>> = LazyLock::new(served);

/// The most draft tokens of a request in a step, as its target has them.
pub(crate) const DRAFTS: u64 = 5;
/// The steps of a request in a record: that of its last token, and of up to five draft tokens
/// behind it.
pub(crate) const SIX: StepsKept = StepsKept {
    width: NonZeroU64::MIN.saturating_add(DRAFTS),
    fresh: None,
};

/// The model as its target reads it: a request may have five draft tokens in a step.
pub const JUDGED: WithDraftTokens<Gemma3Window> = WithDraftTokens(Gemma3Window, DRAFTS);

/// [`JUDGED`] of the configuration in `text`.
fn judged(text: &str) -> Result<TokenModel, String> {
    JUDGED.read(config(text)?).map_err(|e| format!("{e:?}"))
}

/// The plans that the target serves: one of each size.
fn served() -> Result<ReadPlans, String> {
    let model = judged(TWENTY_SEVEN_B)?;
    plans_on_gpus_with_steps_kept(
        &model,
        &Parallelism::of(&[2], &HALVES),
        &kernels::text(),
        &placement(PAGES),
        SIX,
    )
    .map(ReadPlans::from)
    .map_err(|e| format!("plan builder: {e:?}"))
}

/// The plans of the whole model with [`PAGES`] pages.
///
/// # Errors
/// As [`plans_of`].
pub fn whole() -> Result<&'static ReadPlans, String> {
    WHOLE.as_ref().map_err(Clone::clone)
}

/// Two MI210s with stores of `pages` pages of 16 rows and 32 slots. The digests of the copies are
/// made up.
#[must_use]
pub fn placement(pages: [u64; 2]) -> Placement {
    Placement {
        pages: pages.to_vec(),
        ..crate::llama::placement(2)
    }
}

/// The `config.json` of the same model with two layers of its width, the first with a window and
/// the second without.
///
/// # Errors
/// The published file does not say its layers as this reads them.
pub fn two_layers() -> Result<String, String> {
    let mut text = TWENTY_SEVEN_B.to_string();
    for (old, new) in [
        ("\"num_hidden_layers\": 62,", "\"num_hidden_layers\": 2,"),
        (
            "\"sliding_window_pattern\": 6,",
            "\"sliding_window_pattern\": 2,",
        ),
    ] {
        if text.matches(old).count() != 1 {
            return Err(format!("no single {old}"));
        }
        text = text.replace(old, new);
    }
    Ok(text)
}

/// The plans of the model in `text` from the kernels of `catalog`, with stores of `pages` pages.
///
/// # Errors
/// The model or the plan builder refuses.
pub fn plans_of(
    text: &str,
    catalog: &KernelCatalogWire,
    pages: [u64; 2],
) -> Result<ReadPlans, String> {
    plans_on_gpus_with_steps_kept(
        &judged(text)?,
        &Parallelism::of(&[2], &HALVES),
        catalog,
        &placement(pages),
        SIX,
    )
    .map(ReadPlans::from)
    .map_err(|e| format!("plan builder: {e:?}"))
}
