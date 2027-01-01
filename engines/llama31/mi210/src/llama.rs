//! Llama 3.1 on one MI210 and on two: what `coral serve mi210` runs. [`STAND_INS`] names every
//! stand-in, which coral-server-command prints first.
use coral_kernel_mi210::pools::{HEADS_16_4, HEADS_32_8};
use crate::kernels::{ONE_GPU, TWO_GPUS};
use coral_kernel_mi210::catalog::catalog;
use coral_model_llama31::{tp2::HALVES, Llama31};
use coral_planner_lm::plan::halves::{plans_on_gpus_with_steps_kept, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::one_card::StepsKept;
use coral_planner_lm::plan::Plans;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::token_step::{ops::SAMPLE_ONE, vocab_of, TokenModel};
use coral_server_device_mi210::{CARD, FIRST_COPIES};
use coral_server_startup::{
    AcceptancePrior, Application, BootConfig, token_settings, DecodeRule, Measured,
    WithDraftTokens, OwnHostCache, WorldConfig,
};
use std::num::NonZeroU64;

/// The most draft tokens behind a request's last token in a step: the catalog has room for the
/// token of each.
pub(crate) const DRAFTS: u64 = 5;

/// Llama 3.1 on the card, as [`crate::MI210`] takes it: all but the card, which that constant names
/// itself.
pub(crate) const LLAMA: Application = Application {
    name: "mi210",
    card: CARD,
    model: &WithDraftTokens(Llama31, DRAFTS),
    catalog: || catalog(&ONE_GPU, &TWO_GPUS),
    plans: |source, m, kernels, at, copies| plans(source, m, kernels, at)?.planned(copies),
    pictures: None,
    stand_ins: STAND_INS,
    config: BootConfig {
        world: WorldConfig {
            devices: 1,
            ranks: 1,
            max_pages: Some(21_056),
            page_rows: HEADS_32_8.PAGE as u64,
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
        // The longest right step seen took 1.57 s: a prompt of 32,768 tokens.
        step_limit_secs: 60,
    },
    // Startup does not ask for this measurement. Llama's attention on one GPU, and each half of it
    // on two: right kernels were held against one unit and 5/1024 of the terms on text of up to
    // 8,192 words, in calculation. A head's results have a bound of their own there, so the 32
    // heads of the one are the measurement of the other's 16 as well.
    policy: || Box::new(crate::policy::OneGpu::default()),
    measured: Measured {
        initial_copy_pacing: FIRST_COPIES,
        draft_prior: Some(&DRAFT_PRIOR),
        side_by_side_tokens: 0,
    },
};

/// How it runs on two of the cards: each holds the half of a page.
pub(crate) const ON_TWO: WorldConfig = WorldConfig {
    devices: 2,
    ranks: 2,
    page_rows: HEADS_16_4.PAGE as u64,
    ..LLAMA.config.world
};

/// How often draft tokens from a request's own text were accepted with this model's tokenizer:
/// **counted on 24 recorded coding sessions**, by a look-up beside the recorded answers, without a
/// GPU. It counts as 50 submitted draft tokens at each place: replayed on those sessions, a
/// request's own counts behind so many cost 0.1 % of the time at the most beside counts over all
/// requests, and behind 5 up to 2.6 %.
const DRAFT_PRIOR: AcceptancePrior = AcceptancePrior {
    drafter: &[],
    rates: [
        [0.26, 0.13, 0.08, 0.05, 0.03],
        [0.40, 0.22, 0.14, 0.10, 0.08],
        [0.51, 0.34, 0.23, 0.16, 0.12],
        [0.60, 0.41, 0.28, 0.21, 0.17],
        [0.76, 0.59, 0.49, 0.43, 0.40],
        [0.81, 0.68, 0.60, 0.52, 0.46],
        [0.91, 0.83, 0.76, 0.72, 0.69],
        [0.94, 0.90, 0.86, 0.82, 0.80],
        [0.88, 0.80, 0.76, 0.72, 0.68],
    ],
    submitted: 50.0,
};

/// Its plans on one card, which computes everything whole, or on two, its operators halved as the
/// model's crate says. Each has room for a token from every row of a request.
///
/// # Errors
/// The builder's own word.
pub fn plans(
    _: ConfigReader,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    let kept = StepsKept {
        width: NonZeroU64::MIN.saturating_add(DRAFTS),
        fresh: None,
    };
    plans_on_gpus_with_steps_kept(model, &Parallelism::of(&[1, 2], &HALVES), catalog, at, kept)
        .map_err(|e| format!("plan builder: {e:?}"))
}

/// **Every stand-in of this target**: code of it that runs in place of a verified piece, one row
/// each. There is none. A change that adds one adds its row, and `coral serve` then refuses the
/// target.
pub const STAND_INS: &[&str] = &[];
