//! **Qwen3.6-35B-A3B on its FP8 weights, on one H100** (plain Rust, no proof). The card, its
//! driver's list and the vendor's files are coral-server-device-h100's; here is what differs: the
//! serving root, which links the library of 8-bit weights (`coral_qwen36_h100_fp8_session`), and
//! that root's own lists of kernels. It is a crate of its own so that the server of a dense model
//! links no quantizer.
//!
//! `coral serve h100-qwen36-fp8` serves it, and `coral serve h100-qwen36-fp8-mtp` the same model
//! with draft tokens of its own drafter ([`H100_QWEN36_FP8_SPECULATIVE`]), over the same root.
#![forbid(unsafe_code)]

use coral_qwen36_h100_fp8_session as root;
use coral_model_qwen36::Qwen36Fp8;
use coral_plan_schema::family::KernelChoice;
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::{ops::SAMPLE_ONE, vocab_of};
use coral_qwen36_defaults::on_one_h100;
use coral_planner_lm::plan::on_one_gpu;
use coral_qwen36_h100_kernels::fp8;
use coral_server_startup::{
    policy::ByArrival, Application, BootConfig, Card, CopyPacing, token_settings, DecodeRule,
    Files, CardKernels, Measured, Root, TargetGroup,
};
use coral_server_device_h100::{CUBLASLT, CUDA_RUNTIME, NOT_MEASURED, untested};
use std::time::Duration;

pub mod kernels;
mod speculative;
mod policy;
mod session;

pub use speculative::{catalog_of_passes, plans_with, plans_with_drafter, H100_QWEN36_FP8_SPECULATIVE};

/// **The card with the lists and the root of a model on FP8 weights.** The lists name what the
/// model's plans launch, at every size of a step.
pub const CARD: Card = Card {
    kernels: CardKernels {
        manifests: Files::CommittedList(root::kernels()),
        ..coral_server_device_h100::CARD.kernels
    },
    groups: &[
        TargetGroup {
            name: "pick manifests",
            files: Files::CommittedList(root::picks()),
        },
        TargetGroup {
            name: "struct tables",
            files: Files::CommittedList(root::structs()),
        },
        CUDA_RUNTIME,
        CUBLASLT,
    ],
    root: Root {
        constants: root::constants,
        runtime: root::cuda_runtime,
        operator_descriptions: root::operator_descriptions(),
        // One GPU opens no collective library, so no variable of one is asked for.
        look_first: |_| Ok(()),
        open: session::open_and_start::<false>,
        untested_driver: untested(session::open_and_start::<true>),
        ..coral_server_device_h100::CARD.root
    },
    ..coral_server_device_h100::CARD
};

/// **Qwen3.6-35B-A3B, text, from its published FP8 checkpoint on one H100**: the target
/// `h100-qwen36-fp8`.
///
/// The recurrent states are the BF16 target's (`H100_QWEN36` of coral-qwen36-h100). Up to 32
/// requests run at once. A step has one of 12 sizes: seven with a token of each request, and five
/// of 512 to 8,192 rows, in which prompts go in by pieces.
pub const H100_QWEN36_FP8: Application = Application {
    name: "h100-qwen36-fp8",
    card: CARD,
    // It takes the FP8 checkpoint alone. The 16-bit one is refused in words, as the BF16 target
    // refuses this one.
    model: &Qwen36Fp8,
    catalog,
    plans: |source, m, kernels, at, copies| on_one_gpu(source, m, kernels, at)?.planned(copies),
    pictures: None,
    stand_ins: &[],
    outside_plugins: &[],
    config: BootConfig {
        // The BF16 target's own but for the pages: these weights leave room for more.
        world: on_one_h100(MAX_PAGES),
        rules: &[DecodeRule {
            id: SAMPLE_ONE,
            vocab: vocab_of,
            settings: token_settings,
        }],
        // No step of this model was timed: the limit of Llama's target.
        step_limit_secs: 60,
    },
    // Startup does not ask for this measurement. Its attention, all ten layers of it: calculated
    // with the FP8 weights in FlashAttention-3's order and in the split pair's, on six public texts
    // of 8,192 tokens and on four one behind the other, 32,768, no result is over one unit and
    // 5/1024 of the terms, and the nearest has 0.94 of it with every rounding at its worst. No
    // compiled kernel ran. With as much time for answers as for reading a token takes a quarter
    // less with 8 chats, 3.3 and 3.6 ms for 4.6, and a whole answer as long; but with 12 a token
    // takes 5.3 and 5.9 ms for 6.0 and 6.1, the first one 390 and 407 ms for 210 and 249 in the
    // middle, and a whole answer some 3 % longer (MEASURED on one H100, two starts each). So it
    // goes by arrival alone.
    policy: || Box::new(ByArrival),
    measured: Measured {
        // MEASURED on one H100, 32 users: with 512 pages at once 894 steps were held up by 24 to 40
        // ms each, with 64 there were 59; and 512 pages took 40 to 47 ms, 78 to 92 us each. At the
        // end of four loads a page cost the card 24 to 65 us and the scheduler's thread 14 to 99.
        initial_copy_pacing: CopyPacing {
            pages: 64,
            page_time: Duration::from_micros(90),
        },
        ..NOT_MEASURED
    },
};

/// The sizes of a step that it has a plan for, of those that the card has kernels for: a token of
/// each of 1, 2, 4, 8, 16, 24 and 32 requests, and prompts in five sizes. The steps of 6,144 and
/// 8,192 rows are there for long prompts, since each step that reads has a cost of its own whatever
/// its length.
const SIZES: [BatchBucketWire; 12] = [
    size(1, 1),
    size(2, 2),
    size(4, 4),
    size(8, 8),
    size(16, 16),
    size(24, 24),
    size(32, 32),
    size(32, 512),
    size(32, 2_048),
    size(32, 4_096),
    size(32, 6_144),
    size(32, 8_192),
];

/// A step of `steps` rows for up to `rows` requests.
const fn size(rows: u64, steps: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests: rows,
        tokens: steps,
    }
}

/// What this server says of the card's kernels.
const KERNELS: KernelChoice<'static> = fp8::checked(KernelChoice {
    classes: &SIZES,
    preferences: kernels::PREFERENCES,
});

/// The kernels of the FP8 checkpoint, for a plan of each of [`SIZES`].
fn catalog() -> KernelCatalogWire {
    fp8::catalog_for(KERNELS)
}

/// The most pages of 64 rows. So many fit beside these weights, the 113 states and what the plans
/// keep: a test build with the same step sizes opened with them on an H100, by its own count with
/// 80.5 GB of the 83 that a start may plan. That is 1.8 million tokens of chats.
const MAX_PAGES: u64 = 27_648;

const _: () = assert!(H100_QWEN36_FP8.config.right_for(&H100_QWEN36_FP8.card));

#[cfg(test)]
mod tests;
