//! **DeepSeek-V2-Lite on one H100 with draft tokens from a drafter of its own**, one layer of a
//! published EAGLE checkpoint ([`coral_model_deepseek2::with_drafter`]). A client gets the tokens
//! that the model itself gives: a rejected draft token is discarded. Two things differ
//! from [`crate::H100_DEEPSEEK`]: the checkpoint has the drafter's tensors too, and the plans of
//! the drafter's passes run behind the steps of the model.
//!
//! **It is not served.** MEASURED on one H100: two draft tokens and the kept rows add 0.680 to
//! 0.735 ms behind a step for 1 to 32 requests with short texts. On 20 chats, one at a time,
//! made-up questions and public licence texts, the model took 2,920 of its draft tokens where the
//! published code, fed the same rows, has 2,927 right.
use crate::deepseek::{H100_DEEPSEEK, SIZES};
use crate::policy::DeepSeek2Policy;
use coral_kernel_h100::catalog::by_vocab::vocab_102400_draft_head;
use coral_model_deepseek2::graph::SHARED_HALVES;
use coral_model_deepseek2::with_drafter::{drafter_angles, read_with_drafter};
use coral_model_deepseek2::{DeepSeek, DeepSeekModel};
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{TokenModel, PROPOSER_PREFIX};
use coral_planner_lm::plan::halves::{plans_on_gpus_with_drafter, Parallelism};
use coral_planner_lm::plan::one_card::StepsKept;
use coral_planner_lm::plan::{DrafterSpec, Plans};
use coral_planner_lm::with_drafter::WithTrainedDrafter;
use coral_server_startup::Application;
use std::num::NonZeroU64;

/// How many tokens back the drafter attends. COUNTED with the exact model along 575 recorded
/// answers of 88 coding sessions, up to five draft tokens a step, beside a search of the text that
/// goes first where four tokens or more match: 2.808 tokens a step with 256, 2.824 with 512, 2.823
/// with 1,024, 2.824 with 2,048, 2.472 with the whole text, and 2.217 without the drafter.
const WINDOW: u64 = 512;

/// **How many draft tokens the drafter makes behind a step.** COUNTED on the same answers, with a
/// window of 2,048: 2.38, 2.65, 2.77, 2.82 and 2.85 tokens a step at one to five. Two: replayed
/// over recorded answers, two give whole answers as quick as three where a pass takes 0.5 ms and
/// quicker ones where it takes 0.8, and the next step has fewer rows. A third is worth it at 0.35
/// ms a pass, and was not timed.
pub const DRAFTS_BEHIND: u64 = 2;

/// The most draft tokens behind a request's last token in a step: what is COUNTED here was counted
/// with so many.
const DRAFTS: u64 = 5;

/// From how long a match on an answer takes its draft tokens from its own text, up to five of them,
/// and not from the drafter. All that is COUNTED above was counted with this number.
const TEXT_BEFORE_DRAFTER: u32 = 4;

/// The model of this target. Its token rule takes more draft tokens than the drafter proposes,
/// since the text can give more.
pub const BOTH: WithTrainedDrafter<DeepSeek> = WithTrainedDrafter {
    model: DeepSeek,
    read: read_with_drafter,
    angles: drafter_angles,
    window: WINDOW,
    draft_tokens: DRAFTS,
    cards: 1,
    how: &[],
};

/// The kernels of the drafter's passes, for a plan behind each of the server's step sizes. They
/// stand apart from the model's, whose kernels its steps choose from.
#[must_use]
pub fn catalog_of_passes() -> KernelCatalogWire {
    vocab_102400_draft_head::catalog_of_passes_for(&SIZES)
}

/// What `then` makes of the card, the steps kept and the drafter's plans: behind each step size one
/// that keeps the drafter's rows and makes [`DRAFTS_BEHIND`] draft tokens, and one that only keeps
/// the rows. Without the second the drafter would have no key of a step in which nobody wants a
/// draft token of it, such as the last of an answer.
///
/// # Errors
/// What [`WithTrainedDrafter::both`] refuses, a catalog without step sizes for one GPU, and what
/// `then` refuses.
pub fn with_drafter<R>(
    source: &ConfigReader,
    kernels: &KernelCatalogWire,
    then: impl FnOnce(&Parallelism<'_>, StepsKept, DrafterSpec<'_>) -> Result<R, String>,
) -> Result<R, String> {
    let (_, network) = BOTH
        .both(source)
        .map_err(|e| format!("the drafter: {e:?}"))?;
    let shared = DeepSeekModel::shared_experts(source.clone().without(PROPOSER_PREFIX))?;
    let sizes = kernels
        .classes_on(1)
        .ok_or("the catalog has no step sizes for one GPU")?
        .len();
    // The first pass keeps the rows and proposes nothing.
    let (passes_after, alone) = (vec![1 + DRAFTS_BEHIND; sizes], vec![true; sizes]);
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
    then(
        &Parallelism::in_halves(&SHARED_HALVES, &shared),
        kept,
        drafter,
    )
}

/// Its plans: the model's, and behind each step the passes of its drafter.
///
/// # Errors
/// The builder's own word.
pub fn plans(
    source: ConfigReader,
    m: &TokenModel,
    kernels: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    with_drafter(&source, &catalog_of_passes(), |on, kept, drafter| {
        plans_on_gpus_with_drafter(m, on, kernels, at, kept, drafter)
            .map_err(|e| format!("plan builder: {e:?}"))
    })
}

/// **DeepSeek-V2-Lite with its drafter on one H100.** A page of the pool has the drafter's keys and
/// values too, 8,192 bytes a token beside the 31,104 of the model's 27 layers; the start adds up
/// what its plans need, and refuses more than the card's limit.
pub const H100_DEEPSEEK_DRAFTER: Application = Application {
    name: "h100-deepseek-v2-drafter",
    model: &BOTH,
    plans: |source, m, kernels, at, copies| plans(source, m, kernels, at)?.planned(copies),
    policy: || Box::new(DeepSeek2Policy::beside_drafter(TEXT_BEFORE_DRAFTER)),
    stand_ins: &[],
    ..H100_DEEPSEEK
};

const _: () = assert!(H100_DEEPSEEK_DRAFTER
    .config
    .right_for(&H100_DEEPSEEK_DRAFTER.card));
