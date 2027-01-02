//! Qwen3.6-35B-A3B on the H100: the same card with a third model, and what holds for the two
//! together. It is the target `h100-qwen36`.
use crate::CARD;
use coral_qwen36_h100_kernels::bf16::catalog_for;
use coral_model_qwen36::Qwen36;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::token_step::{ops::SAMPLE_ONE, vocab_of};
use coral_qwen36_defaults::on_one_h100;
use coral_server_device_h100::NOT_MEASURED;
use coral_planner_lm::plan::on_one_gpu;
use coral_server_startup::{policy::ByArrival, Application, BootConfig, token_settings, DecodeRule};

/// The step sizes that it has a plan for, on one GPU and on two, of those that the card has kernels
/// for: a token of each of 1, 2, 4, 8 and 32 requests, and 32 requests with prompts in pieces, in
/// 512 or 2,048 rows. A step takes the smallest that holds it.
pub(crate) const SIZES: [BatchBucketWire; 7] = [
    size(1, 1),
    size(2, 2),
    size(4, 4),
    size(8, 8),
    size(32, 32),
    size(32, 512),
    size(32, 2_048),
];

/// A step of `steps` rows for up to `rows` requests.
const fn size(rows: u64, steps: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests: rows,
        tokens: steps,
    }
}

/// **Qwen3.6-35B-A3B, text, on one H100**: the target `h100-qwen36`.
///
/// A prompt goes in by pieces, which end where a page does, in its two wide steps; up to 32
/// requests run at once. Its recurrent layers make a state of the one before, and what its store
/// has beside those of the requests stays for later ones with an equal beginning. One record is on
/// its way at once, and no step is fed by the step before it.
pub const H100_QWEN36: Application = Application {
    name: "h100-qwen36",
    card: CARD,
    model: &Qwen36,
    catalog: || catalog_for(&SIZES),
    plans: |source, m, kernels, at, copies| on_one_gpu(source, m, kernels, at)?.planned(copies),
    pictures: None,
    stand_ins: &[],
    outside_plugins: &[],
    config: BootConfig {
        world: on_one_h100(MAX_PAGES),
        rules: &[DecodeRule {
            id: SAMPLE_ONE,
            vocab: vocab_of,
            settings: token_settings,
        }],
        // No step of this model was timed: the limit of Llama's target.
        step_limit_secs: 60,
    },
    // Startup does not ask for this measurement. Its attention on one GPU, all ten layers of it:
    // calculated in FlashAttention-3's order on six texts of 2,048 tokens, two of them ours, on six
    // public ones of 8,192, and on four public ones one behind the other, 32,768, and in the split
    // pair's order on the longer ones, no result is over one unit and 5/1024 of the terms, and the
    // nearest has 0.90 of it with every rounding at its worst. With the 16-bit weights; no compiled
    // kernel ran.
    policy: || Box::new(ByArrival),
    measured: NOT_MEASURED,
};

const _: () = assert!(H100_QWEN36.config.right_for(&H100_QWEN36.card));

/// The most pages: one request of the model's whole context, 4,096 pages of 64 rows, beside others;
/// a second one of that length waits. 32 requests have 9,472 rows each. **Counted from the model's
/// sizes, not measured.** The weights are 69,354,775,808 bytes, the 113 recurrent states
/// 7,275,970,560 and a page of the ten layers that attend 1,310,720, so the plans' limit of
/// 83,373,326,336 leaves room for 4,900 pages beside what its plans need themselves, which a test
/// holds. Fewer are taken, since a wider step needs room for its own values. The start adds it up
/// too, and refuses more than the limit.
const MAX_PAGES: u64 = 4_736;
