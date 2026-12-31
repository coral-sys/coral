//! **Llama 3.1 on the MI210** (plain Rust, no proof): what `coral serve mi210` runs, on one GPU or
//! on two. The startup is coral-server-startup's, which every GPU application shares. The card is
//! coral-server-device-mi210's; its checked startup holds the pins and does every check that
//! counts. This crate gives what is particular to the model on that card: its plans, its settings
//! and what was measured. It holds no certified plan, no device and no pin.
#![forbid(unsafe_code)]

use coral_server_startup::{Application, BootConfig, CopyPacing, Measured, OwnHostCache, WorldConfig};
use coral_server_device_mi210::{CARD, FIRST_COPIES};

pub mod drafter;
pub mod kernels;
mod llama;
mod policy;

pub use llama::{plans, STAND_INS};

/// **Llama 3.1 on the MI210**: what `coral serve mi210` runs. It looks for draft tokens in each
/// request's own text, and submits as many as are worth the longer step. `--draft-tokens <most>`
/// limits their number. `--draft-tokens <most>,<least>` submits `most` of them whenever at least
/// `least` tokens match before them. `--draft-tokens 0,1` tries none, and the decode rule then
/// takes one token of a request a step.
///
/// The card is named here and overrides whatever `llama.rs` says.
pub const MI210: Application = Application {
    name: "mi210",
    card: CARD,
    config: BootConfig {
        world: WorldConfig {
            host_cache_pages: CHATS_THAT_REST,
            ..llama::LLAMA.config.world
        },
        ..llama::LLAMA.config
    },
    measured: Measured {
        initial_copy_pacing: COPIES,
        ..llama::LLAMA.measured
    },
    ..llama::LLAMA
};

/// **The host's memory that a start on one GPU takes for chats that rest**: 42,000 pages of 2 MiB,
/// 88 GB, twice what the GPU holds. MEASURED on one MI210 with this number, recorded talk with 32
/// users whose texts overfill the GPU, beside the same server without: whole requests were done
/// twice as fast, for it read 0.83 million prompt tokens in place of 2.05. A host with less gets
/// fewer, down to as many pages as the GPU has.
const CHATS_THAT_REST: OwnHostCache = OwnHostCache {
    most: &[42_000],
    least: &[21_056],
    window_kept_pages: None,
};

/// How many pages are on their way at once. The copies have a queue of their own here, and nothing
/// else limits them. A step of 2,048 prompt tokens fills 128 pages. With 64 at once new pages were
/// asked for sooner than old ones had been copied: some 840 steps of a load left a request out for
/// want of a page, and answers stood for up to 2.5 s; with 1,024 it was some 40 steps, and none
/// stood longer than without the host's memory (MEASURED on one MI210).
const COPIES: CopyPacing = CopyPacing {
    pages: 1_024,
    page_time: FIRST_COPIES.page_time,
};

const _: () = assert!(MI210.config.right_for(&MI210.card));

/// **The same on two MI210s**: what `coral serve mi210 --gpus 0,1` runs. The command has the two
/// under one name, and takes the one that serves on as many GPUs as a start names
/// (`cli/src/by_gpus.rs`). Beside many answers too a step takes as many prompt tokens as fit; one
/// GPU has a limit there. The longest step is for many waiting prompt tokens (`src/policy.rs`).
pub const MI210_TWO: Application = Application {
    name: "mi210",
    card: CARD,
    config: BootConfig {
        world: llama::ON_TWO,
        ..llama::LLAMA.config
    },
    policy: || Box::new(policy::TwoGpus),
    ..llama::LLAMA
};

const _: () = assert!(MI210_TWO.config.right_for(&MI210_TWO.card));

#[cfg(test)]
mod tests;
