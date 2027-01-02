//! **Qwen3.6-35B-A3B on its FP8 weights, on one H100, with speculative decoding**: the checkpoint's
//! own drafter proposes up to three draft tokens behind each step, up to five of the request's own
//! text go on behind them, and the next step verifies them. A client gets the tokens that the model
//! itself gives: a draft token that is not that token is rejected. What differs from the plain
//! target is the number of steps in the model's token rule ([`WithDrafter`]), the sizes of a step,
//! and the plans of the drafter's passes behind them. The card and its root are the same.
use crate::kernels::PREFERENCES_WITH_DRAFTS;
use crate::{size, H100_QWEN36_FP8};
use coral_format_fp8_copies::WithFp8Copies;
use coral_qwen36_h100_kernels::fp8_with_drafts::{catalog_for, catalog_of_passes_for, checked};
use coral_planner_lm::plan::halves::plans_on_one_gpu_with_drafter;
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::one_card::StepsKept;
use coral_planner_lm::plan::{DrafterSpec, Plans};
use coral_model_qwen36::with_drafter::{HasDrafter, WithDrafter, DRAFT_TOKENS, VERIFIED_DRAFT_TOKENS};
use coral_model_qwen36::Qwen36Fp8;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::family::KernelChoice;
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::TokenModel;
use coral_qwen36_defaults::SPECULATIVE_STATES;
use coral_server_startup::{
    AcceptancePrior, Application, BootConfig, Measured, OwnHostCache, WorldConfig,
};
use std::num::NonZeroU64;

/// The sizes of a step that it has a plan for, of those that the card has kernels for, rising by
/// their rows, then by their requests: 1, 2, 4, 8, 16, 24 and 32 requests with as many rows as
/// their last tokens and three draft tokens each, a token of each of 32 requests, for a step in
/// which no request has a draft token, and prompts. A step counts its rows over all requests, so
/// one request with eight draft tokens has a step of 16 rows, and two or three such requests one
/// of 32.
const SIZES: [BatchBucketWire; 20] = [
    size(1, 4),
    size(2, 8),
    size(4, 16),
    size(8, 32),
    size(32, 32),
    size(16, 64),
    size(32, 64),
    size(24, 96),
    size(32, 96),
    size(32, 128),
    size(32, 512),
    size(32, 768),
    size(32, 1_024),
    size(32, 1_280),
    size(32, 2_048),
    size(32, 4_096),
    size(32, 6_144),
    size(32, 8_192),
    size(32, 12_288),
    size(32, 16_384),
];

/// What this server says of the card's kernels.
const KERNELS: KernelChoice<'static> = checked(KernelChoice {
    classes: &SIZES,
    preferences: PREFERENCES_WITH_DRAFTS,
});

/// How many tokens the drafter proposes behind a step of each of [`SIZES`], in their order: three,
/// what the checkpoint's authors serve it with, and one behind a token of each of 32 requests, for
/// a step in which nobody has a draft token. That pass fills the drafter's cache with the step's
/// rows, and gives each request that goes on a draft token.
const DRAFT_TOKENS_BEHIND: [u64; SIZES.len()] =
    [3, 3, 3, 3, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3];

/// Those of [`SIZES`], in their order, behind which a plan of the first pass alone stands beside
/// that of three: each of those. A further pass goes on from a draft token, so behind a step in
/// which nobody wants one the three have nothing to do, and the drafter's cache would lack the
/// step's rows.
const ALONE_BEHIND: [bool; SIZES.len()] = {
    let mut alone = [true; SIZES.len()];
    alone[4] = false;
    alone
};

/// Those of [`SIZES`], in their order, behind which the drafter's first pass only keeps keys and
/// values: the steps with room for more of a prompt than each request's last token and the draft
/// tokens that a step verifies. Of such a step few rows get a draft token, and of the others nobody
/// reads what the drafter's attention and experts would give. The draft tokens then come from
/// passes with one row a request, one more than there are draft tokens in all.
const KEEPS_FIRST: [bool; SIZES.len()] = {
    let (mut keeps, mut i) = ([false; SIZES.len()], 0);
    while i < SIZES.len() {
        keeps[i] = SIZES[i].tokens > SIZES[i].requests * (1 + VERIFIED_DRAFT_TOKENS);
        i += 1;
    }
    keeps
};

/// How many passes the drafter runs behind a step of each of [`SIZES`]: one for each draft token,
/// and the one that only keeps.
const PASSES_BEHIND: [u64; SIZES.len()] = {
    let (mut passes, mut i) = (DRAFT_TOKENS_BEHIND, 0);
    while i < SIZES.len() {
        passes[i] += KEEPS_FIRST[i] as u64;
        i += 1;
    }
    passes
};

const _: () = assert!(DRAFT_TOKENS_BEHIND[0] == DRAFT_TOKENS);

/// The states that are set aside for a record beside those that it reads: one for each request of
/// the largest class with draft tokens. With the 32 requests that are let in and number 0 these are
/// 65 of this server's 241 units. A step leaves a state behind each of its rows, up to nine for a
/// request. The scheduler asks for the places of those behind draft tokens before the step, and a
/// chat between its turns gives up its place for one if the host's memory has its state too.
const FRESH: u64 = {
    let (mut most, mut i) = (0, 0);
    while i < SIZES.len() {
        let of = SIZES[i];
        if of.tokens == of.requests * (1 + DRAFT_TOKENS) && of.requests > most {
            most = of.requests;
        }
        i += 1;
    }
    most
};
const _: () = assert!(FRESH == 32);

/// The plans of the model `m` from `kernels`, and behind each class one of its network from
/// `passes`. Refused: a configuration without such a network, and what the plan builder refuses.
///
/// # Errors
/// The builder's own word.
pub fn plans_with(
    source: ConfigReader,
    m: &TokenModel,
    (kernels, passes): (&KernelCatalogWire, &KernelCatalogWire),
    at: &Placement,
) -> Result<Plans, String> {
    let (_, network) = Qwen36Fp8
        .read_with_drafter(source)
        .map_err(|e| format!("the drafter: {e:?}"))?;
    let kept = StepsKept {
        width: NonZeroU64::MIN.saturating_add(VERIFIED_DRAFT_TOKENS),
        fresh: Some(FRESH),
    };
    let drafter = DrafterSpec {
        network: &network,
        kernels: passes,
        passes_after: &PASSES_BEHIND,
        alone: &ALONE_BEHIND,
        keeps_first: &KEEPS_FIRST,
    };
    plans_on_one_gpu_with_drafter(m, kernels, at, kept, drafter)
        .map_err(|e| format!("plan builder: {e:?}"))
}

/// The kernels of the model's steps, for a plan of each of [`SIZES`].
fn catalog() -> KernelCatalogWire {
    catalog_for(KERNELS)
}

/// The kernels of the drafter's passes, for a plan behind each of the server's step sizes.
#[must_use]
pub fn catalog_of_passes() -> KernelCatalogWire {
    catalog_of_passes_for(KERNELS)
}

/// [`plans_with`] the catalog of the passes.
///
/// # Errors
/// The builder's own word.
pub fn plans_with_drafter(
    source: ConfigReader,
    m: &TokenModel,
    kernels: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    plans_with(source, m, (kernels, &catalog_of_passes()), at)
}

/// **Qwen3.6-35B-A3B, text, from its published FP8 checkpoint on one H100, with up to eight draft
/// tokens a step**, three of its drafter and five of the request's own text: what
/// `coral serve h100-qwen36-fp8-mtp` runs.
///
/// Up to 32 requests run at once, as in the plain target. While none has a prompt in the step, they
/// have their draft tokens in a step of 4, 8, 16, 32, 64, 96 or 128 rows. A step with a prompt has
/// 64 to 16,384 rows, and from 96 on each of the others has its draft tokens verified beside it.
/// Its time limit is the plain target's.
pub const H100_QWEN36_FP8_SPECULATIVE: Application = Application {
    name: "h100-qwen36-fp8-mtp",
    card: H100_QWEN36_FP8.card,
    model: &WithFp8Copies(WithDrafter(Qwen36Fp8)),
    catalog,
    plans: |source, m, kernels, at, copies| {
        plans_with_drafter(source, m, kernels, at)?.planned(copies)
    },
    pictures: None,
    stand_ins: &[],
    outside_plugins: &[],
    config: BootConfig {
        world: WorldConfig {
            max_pages: Some(MAX_PAGES),
            recurrent_states: Some(SPECULATIVE_STATES),
            // **The start by itself is the one that was measured beside vLLM** on 28 December 2026:
            // 72,000 pages with 1,000 states, 168 GB. A host with less keeps fewer, down to as many
            // pages as the GPU has.
            host_cache_pages: OwnHostCache {
                most: &[72_000],
                least: &[MAX_PAGES as u32],
                window_kept_pages: None,
            },
            ..H100_QWEN36_FP8.config.world
        },
        ..H100_QWEN36_FP8.config
    },
    // Its attention has the plain target's shape, and that of the drafter (MTP head) was calculated
    // with these weights beside the ten layers.
    policy: || Box::new(crate::policy::Fp8DraftsPolicy),
    measured: Measured {
        draft_prior: Some(&DRAFT_PRIOR),
        ..H100_QWEN36_FP8.measured
    },
};

/// How often draft tokens were accepted: **counted at 6,996 places of 59 answers of recorded coding
/// sessions**, by the exact model and its own drafter, without a server. The drafter's three over
/// all places; the text's where all three stood and the text had a match, 227 to 1,129 places a
/// line. It counts as 50 submitted draft tokens at each place, as Llama's target has it: that
/// number was not measured with this model.
const DRAFT_PRIOR: AcceptancePrior = AcceptancePrior {
    drafter: &[0.95, 0.89, 0.82],
    rates: [
        [0.73, 0.56, 0.46, 0.37, 0.33],
        [0.76, 0.62, 0.50, 0.44, 0.42],
        [0.80, 0.65, 0.57, 0.54, 0.51],
        [0.85, 0.79, 0.75, 0.66, 0.56],
        [0.94, 0.81, 0.69, 0.63, 0.56],
        [0.85, 0.75, 0.67, 0.60, 0.56],
        [0.89, 0.82, 0.76, 0.73, 0.70],
        [0.95, 0.90, 0.85, 0.80, 0.75],
        [0.92, 0.84, 0.78, 0.72, 0.67],
    ],
    submitted: 50.0,
};
const _: () = assert!(DRAFT_PRIOR.drafter.len() as u64 == DRAFT_TOKENS);

/// The most pages of 64 rows. **Counted, not measured**: fewer than the plain target's, since the
/// states after each draft token, the drafter's weights, its layer of the pages and the plans of
/// its passes stand beside them. 1.25 million tokens of chats.
const MAX_PAGES: u64 = 19_456;

const _: () = assert!(H100_QWEN36_FP8_SPECULATIVE
    .config
    .right_for(&H100_QWEN36_FP8_SPECULATIVE.card));
