//! DeepSeek-V2-Lite on the H100: the shared card settings with this model, and the settings
//! specific to the pair. `coral serve h100-deepseek-v2` serves it.
use coral_kernel_h100::pools::LATENT_16;
use crate::CARD;
use coral_kernel_h100::catalog::by_vocab::vocab_102400;
use coral_model_deepseek2::graph::SHARED_HALVES;
use coral_model_deepseek2::{DeepSeek, DeepSeekModel};
use coral_planner_lm::plan::halves::{plans_on_gpus_with_steps_kept, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::one_card::StepsKept;
use coral_planner_lm::plan::Plans;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::family::{BatchBucketRange, KernelChoice};
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::{ops::SAMPLE_ONE, vocab_of, TokenModel};
use coral_server_device_h100::NOT_MEASURED;
use coral_server_startup::{
    AcceptancePrior, Application, BootConfig, token_settings, DecodeRule, Measured, OwnHostCache,
    WithDraftTokens, WorldConfig,
};
use std::num::NonZeroU64;

/// The most draft tokens after a request's last token in a step. The catalog has a row for each.
/// Seven is the limit: the largest build of the model's head takes 256 rows, which is eight for
/// each of 32 requests.
const DRAFTS: u64 = 7;

// One step size holds 32 requests with all their draft tokens, so every draft token gets a row.
const _: () = {
    let mut i = 0;
    while SIZES[i].requests != 32 || SIZES[i].tokens != 32 * (1 + DRAFTS) {
        i += 1;
    }
};

/// The step sizes to plan for, among those that the card has kernels for, in ascending row order:
/// - one token for each of up to 1, 2, 3, 8, 16, 24 or 32 requests;
/// - ten sizes of 2 to 128 rows, in which a request may have draft tokens; the small ones take one
///   request fewer than they have rows;
/// - 256, 512, 1,024, 2,048, 4,096, 8,192 or 16,384 rows for 32 requests with prompts in pieces.
///
/// A chat's next message mostly has 512 to 1,024 rows, including the tokens beside it. In a load of
/// coding questions, a third or more of the prompt steps had up to 256 rows.
pub(crate) const SIZES: [BatchBucketWire; 24] = [
    size(1, 1),
    size(1, 2),
    size(2, 2),
    size(3, 3),
    size(3, 4),
    size(7, 8),
    size(8, 8),
    size(15, 16),
    size(16, 16),
    size(23, 24),
    size(24, 24),
    size(31, 32),
    size(32, 32),
    size(32, 48),
    size(32, 64),
    size(32, 96),
    size(32, 128),
    size(32, 256),
    size(32, 512),
    size(32, 1_024),
    size(32, 2_048),
    size(32, 4_096),
    size(32, 8_192),
    size(32, 16_384),
];

/// **Which attention kernel runs at those sizes.** With one token per request two kernels are
/// right, and the one without a causal mask runs: it takes exactly one row per request. The kernel
/// for draft tokens takes any number of rows per request and has the mask. At the other sizes only
/// one kernel is right. No step of this model was timed.
const KERNELS: KernelChoice<'static> = vocab_102400::checked(KernelChoice {
    classes: &SIZES,
    preferences: &[
        ("latent_split_8", BatchBucketRange::ANY),
        ("latent_split_16", BatchBucketRange::ANY),
        ("latent_split_24", BatchBucketRange::ANY),
    ],
});

/// A step of `steps` rows for up to `rows` requests.
const fn size(rows: u64, steps: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests: rows,
        tokens: steps,
    }
}

/// **DeepSeek-V2-Lite on one H100**: what `coral serve h100-deepseek-v2` runs.
///
/// Each step proposes up to `DRAFTS` draft tokens per request, as many as are worth the longer
/// step. They are found in the request's own text and in the answers of all requests.
/// `--draft-tokens-from own` leaves out the others' answers; `--draft-tokens 0,1` turns drafts off.
pub const H100_DEEPSEEK: Application = Application {
    name: "h100-deepseek-v2",
    card: CARD,
    model: &WithDraftTokens(DeepSeek, DRAFTS),
    catalog: || vocab_102400::catalog_for(KERNELS),
    plans: |source, m, kernels, at, copies| plans(source, m, kernels, at)?.planned(copies),
    pictures: None,
    stand_ins: &[],
    outside_plugins: &[],
    config: BootConfig {
        world: WorldConfig {
            gpus: 1,
            // Counted at startup: as many as the plans leave room for under the card's limit
            // (`DEVICE_LIMIT` of coral-device-h100). In 32 starts on 29 December 2026, with 29 to
            // 31 plans on an H100, at most 0.75 GB lay beside the plans.
            max_pages: None,
            page_rows: LATENT_16.PAGE as u64,
            max_in_flight_batches: 1,
            recurrent_states: None,
            window_kept_pages: None,
            host_cache_pages: OwnHostCache::NONE,
            prompt_ends_offloaded: false,
            tokens_per_host_state: None,
        },
        rules: &[DecodeRule {
            id: SAMPLE_ONE,
            vocab: vocab_of,
            settings: token_settings,
        }],
        // Llama's limit: no step of this model was timed.
        step_limit_secs: 60,
    },
    // How much of its allowance a right attention result can use was calculated: see
    // 05k-target-h100-deepseek-v2.md of the guarantee, which names the steps left out.
    policy: || Box::new(crate::policy::DeepSeek2Policy::default()),
    measured: Measured {
        draft_prior: Some(&DRAFT_PRIOR),
        ..NOT_MEASURED
    },
};

/// How often draft tokens from a request's own text were accepted.
///
/// **Counted on 24 recorded coding sessions**: 292 answers of 55,610 tokens in total, which
/// DeepSeek-V2-Lite-Chat gave on this server without draft tokens. A look-up beside the answers
/// counted them, without a GPU. Each of two starts by itself lies within 0.03 of these rates.
///
/// The rates weigh as much as 50 submitted draft tokens at each position. That number is from
/// Llama's target and was not measured with this model.
const DRAFT_PRIOR: AcceptancePrior = AcceptancePrior {
    drafter: &[],
    rates: [
        [0.22, 0.09, 0.06, 0.04, 0.03],
        [0.38, 0.21, 0.16, 0.12, 0.09],
        [0.54, 0.37, 0.28, 0.21, 0.17],
        [0.72, 0.55, 0.43, 0.33, 0.27],
        [0.79, 0.63, 0.50, 0.42, 0.35],
        [0.84, 0.71, 0.62, 0.54, 0.48],
        [0.90, 0.80, 0.71, 0.63, 0.57],
        [0.93, 0.85, 0.78, 0.74, 0.70],
        [0.95, 0.90, 0.86, 0.81, 0.77],
    ],
    submitted: 50.0,
};

/// Builds the model's plans. Each layer's shared experts are cut into two halves of a routed
/// expert's width, which one unit computes as two more routed experts. Each plan has room
/// for a token from every row of a request.
///
/// # Errors
/// The plan builder's error.
pub fn plans(
    source: ConfigReader,
    m: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    let shared = DeepSeekModel::shared_experts(source)?;
    let kept = StepsKept {
        width: NonZeroU64::MIN.saturating_add(DRAFTS),
        fresh: None,
    };
    plans_on_gpus_with_steps_kept(
        m,
        &Parallelism::in_halves(&SHARED_HALVES, &shared),
        catalog,
        at,
        kept,
    )
    .map_err(|e| format!("plan builder: {e:?}"))
}

const _: () = assert!(H100_DEEPSEEK.config.right_for(&H100_DEEPSEEK.card));
