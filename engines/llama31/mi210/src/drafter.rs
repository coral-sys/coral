//! **Llama 3.1 on two MI210s with draft tokens from a drafter of its own**, one layer of a
//! published EAGLE-3 checkpoint ([`coral_model_llama31::drafter`]). A client gets the tokens that
//! the model itself gives: a rejected draft token is discarded. Three things differ
//! from [`crate::MI210`]: the model's graph has the row that the drafter starts from, its
//! checkpoint the drafter's tensors, and the plans of the drafter's passes run behind its steps.
use crate::kernels::{ONE_GPU, TWO_GPUS_DRAFT_HEAD};
use crate::llama::{DRAFTS, LLAMA, ON_TWO};
use crate::policy::BesideDrafter;
use coral_kernel_mi210::catalog::catalog_with_passes;
use coral_model_llama31::speculative::{drafter_angles, read_with_drafter};
use coral_model_llama31::{tp2::HALVES, Llama31};
use coral_planner_lm::plan::halves::{plans_on_gpus_with_drafter, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::one_card::StepsKept;
use coral_planner_lm::plan::{DrafterSpec, Plans};
use coral_planner_lm::with_drafter::WithTrainedDrafter;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::token_step::TokenModel;
use coral_server_startup::{Application, BootConfig};
use std::num::NonZeroU64;

/// The number of GPUs.
const GPUS: usize = 2;

/// How many tokens back the drafter attends. COUNTED with the exact model along 53 recorded
/// answers, up to five draft tokens a step and none from the text, two halves of the answers: 2.42
/// and 2.25 tokens a step with 512, 2.56 and 2.46 with 1,024, 2.68 and 2.60 with 2,048, 2.70 and
/// 2.59 with 4,096.
const WINDOW: u64 = 2_048;

/// **How many draft tokens the drafter makes behind a step**, whatever its size. COUNTED on
/// recorded answers, beside a search of the text that gives up to five: 2.23, 2.59 and 2.81 tokens
/// a step at one, two and three. SIMULATED on recorded plays of the server without the drafter,
/// with a pass as measured on two MI210s (0.58 to 0.79 ms): three give whole answers 1.11, 1.12,
/// 1.05 and 1.04 times as fast at 1, 3, 12 and 32 users, two 1.08, 1.10, 1.04 and 1.04.
const DRAFTS_BEHIND: u64 = 3;

/// The model of this target. Its token rule takes as many draft tokens as that of [`crate::MI210`],
/// since the text can give more than the drafter.
pub const BOTH: WithTrainedDrafter<Llama31> = WithTrainedDrafter {
    model: Llama31,
    read: read_with_drafter,
    angles: drafter_angles,
    window: WINDOW,
    draft_tokens: DRAFTS,
    cards: GPUS as u64,
    how: &HALVES,
};

/// What `then` makes of the two cards, the steps kept and the drafter's plans: behind each step
/// size one that keeps the drafter's rows and makes three draft tokens, and one that only keeps the
/// rows, for a step in which nobody wants a draft token of it.
///
/// # Errors
/// What [`WithTrainedDrafter::both`] refuses, a catalog without step sizes for these cards, and
/// what `then` refuses.
pub fn with_drafter<R>(
    source: &ConfigReader,
    kernels: &KernelCatalogWire,
    then: impl FnOnce(&Parallelism<'_>, StepsKept, DrafterSpec<'_>) -> Result<R, String>,
) -> Result<R, String> {
    let (_, network) = BOTH
        .both(source)
        .map_err(|e| format!("the drafter: {e:?}"))?;
    let sizes = kernels
        .classes_on(GPUS as u64)
        .ok_or("the catalog has no step sizes for two GPUs")?;
    let passes_after = vec![1 + DRAFTS_BEHIND; sizes.len()];
    let alone = vec![true; sizes.len()];
    let kept = StepsKept {
        width: NonZeroU64::MIN.saturating_add(DRAFTS),
        fresh: None,
    };
    let drafter = DrafterSpec {
        network: &network,
        kernels,
        passes_after: &passes_after,
        alone: &alone,
        keeps_first: &[],
    };
    then(&Parallelism::of(&[GPUS], &HALVES), kept, drafter)
}

/// Its plans: the model's in halves, and behind each step the passes of its drafter.
///
/// # Errors
/// The builder's own word.
pub fn plans(
    source: ConfigReader,
    m: &TokenModel,
    kernels: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    with_drafter(&source, kernels, |on, kept, drafter| {
        plans_on_gpus_with_drafter(m, on, kernels, at, kept, drafter)
            .map_err(|e| format!("plan builder: {e:?}"))
    })
}

/// **Llama 3.1 with its drafter on two MI210s.**
pub const MI210_DRAFTER: Application = Application {
    name: "mi210-drafter",
    model: &BOTH,
    catalog: || catalog_with_passes(&ONE_GPU, &TWO_GPUS_DRAFT_HEAD),
    plans: |source, m, kernels, at, copies| plans(source, m, kernels, at)?.planned(copies),
    config: BootConfig {
        world: ON_TWO,
        ..LLAMA.config
    },
    policy: || Box::new(BesideDrafter),
    stand_ins: &[],
    ..LLAMA
};

const _: () = assert!(ON_TWO.devices == GPUS);
const _: () = assert!(MI210_DRAFTER.config.right_for(&MI210_DRAFTER.card));
