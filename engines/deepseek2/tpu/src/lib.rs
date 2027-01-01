//! **DeepSeek-V2-Lite-Chat, on 16-bit weights on a mesh of eight TPU v6e chips, cut over the chips
//! by its model graph** (plain Rust, no proof). The plan has a rank for each chip, all on the one
//! device, so Coral checks how the model is cut; a whole step is merged into one program. The mesh
//! is coral-server-device-tpu's and the startup coral-server-startup's. This crate gives what is
//! particular to the model there: its settings, its plans ([`served_plans`]), and the pin of its
//! programs.
#![forbid(unsafe_code)]

use coral_kernel_tpu::pools::dealt;
use coral_plan_schema::token_step::{ops::SAMPLE_ONE, vocab_of};
use coral_server_startup::{token_settings, BootConfig, DecodeRule, OwnHostCache, WorldConfig};

mod model;
mod pins_v6e;
mod plans;
mod policy;
mod published;
mod target;

pub use model::OnMesh;
pub use plans::{
    both_choices, made_once, over_ranks, plans, plans_choosing, served_plans, whole_steps,
    ProgramOfStep, PARTS, STEP_SIZES,
};
pub use published::published;
pub use target::{tpu_deepseek2, STAND_INS};

/// The pages of the pool, for all requests together. An eighth of them lies on each chip.
pub const MAX_PAGES: u64 = dealt::PAGES as u64;

/// The positions of a page: the programs read pages of this length.
pub const PAGE_ROWS: u64 = dealt::PAGE as u64;

/// **How the model runs on the mesh**: up to 256 requests at once, two steps in flight, the second
/// with its tokens from the picks of the first, no draft tokens, and no copy of a page to the
/// host's memory.
pub(crate) const CONFIG: BootConfig = BootConfig {
    world: WorldConfig {
        // The mesh is one device, and each chip has a rank of the plan.
        devices: 1,
        ranks: plans::PARTS,
        max_pages: Some(MAX_PAGES),
        page_rows: PAGE_ROWS,
        max_in_flight_batches: 2,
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
    // No step of this model was timed here: the limit of the H100's server.
    step_limit_secs: 60,
};

#[cfg(test)]
mod tests;
