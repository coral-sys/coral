//! Llama 3.1 on one H100: what `coral serve h100` runs.
use coral_kernel_h100::pools::HEADS_32_8;
use crate::CARD;
use coral_kernel_h100::catalog::{catalog_for, checked};
use coral_model_llama31::Llama31;
use coral_plan_schema::family::{BatchBucketRange, KernelChoice};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::token_step::{ops::SAMPLE_ONE, vocab_of};
use coral_server_device_h100::NOT_MEASURED;
use coral_planner_lm::plan::on_one_gpu;
use coral_server_startup::{
    policy::ByArrival, BootConfig, Application, token_settings, DecodeRule, OwnHostCache,
    WorldConfig,
};

/// The step sizes that it has a plan for, of those that the card has kernels for: a token of each
/// of 1, of up to 8 and of up to 32 requests, and 32 requests with prompts in up to 512 rows.
const SIZES: [BatchBucketWire; 4] = [size(1, 1), size(8, 8), size(32, 32), size(32, 512)];

/// **Which kernel of the attention runs at those sizes**: the one that has a request's keys in
/// several parts wherever there is one, as vLLM takes it where we have its form. The step with
/// prompts has them in one part. The last line is for the half of the attention that each of two
/// GPUs computes, which this server never runs and whose entries the card's list has too.
const KERNELS: KernelChoice<'static> = checked(KernelChoice {
    classes: &SIZES,
    preferences: &[
        ("fa3_prepare_varlen_w1_split", BatchBucketRange::ANY),
        ("fa3_prepare_varlen_w1_split_8", BatchBucketRange::ANY),
        ("fa3_prepare_varlen_w2_split", BatchBucketRange::ANY),
        ("fa3_prepare_varlen_w1_half", BatchBucketRange::ANY),
    ],
});

/// A step of `steps` rows for up to `rows` requests.
pub(crate) const fn size(rows: u64, steps: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests: rows,
        tokens: steps,
    }
}

/// Llama 3.1 on the card, as [`crate::H100`] takes it: all but the card, which that constant names
/// itself.
pub(crate) const LLAMA: Application = Application {
    name: "h100",
    card: CARD,
    model: &Llama31,
    catalog: || catalog_for(1, KERNELS),
    plans: |source, m, kernels, at, copies| on_one_gpu(source, m, kernels, at)?.planned(copies),
    pictures: None,
    stand_ins: STAND_INS,
    outside_plugins: &[],
    config: BootConfig {
        // 56 GiB, 458,752 rows for all requests together. The memory limit has room for some 32,000
        // pages beside what the plans need (std/devices/h100, `DEVICE_LIMIT`); what is left stays
        // free. A layer's part is 1.75 GiB: above 32,767 pages it would pass 2 GiB, for which no
        // kernel here was tried.
        world: WorldConfig {
            gpus: 1,
            max_pages: Some(28_672),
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
        // No step was timed on an H100: the MI210's limit.
        step_limit_secs: 60,
    },
    // Startup does not ask for this measurement. Llama's attention on one GPU: calculated in
    // FlashAttention-3's order on six public texts of 8,192 words, all 32 layers, none of 6.4
    // billion results is over one unit and 5/1024 of the terms, and the nearest has 0.77 of it,
    // 0.93 with every rounding at its worst. The keys and values are those of the authors' model in
    // 16 bits; no compiled kernel ran. It was calculated with a request's keys in one run, as the
    // plan for 512 rows takes them, and not in the parts that the plans for 1, 8 and 32 rows cut
    // them into. The half of it that each of two GPUs computes was not calculated under this rule.
    policy: || Box::new(ByArrival),
    measured: NOT_MEASURED,
};

/// **Every stand-in of this target**: code of it that runs in place of a verified piece, one row
/// each. There is none. A change that adds one adds its row, and `coral serve` then refuses the
/// target.
pub const STAND_INS: &[&str] = &[];
