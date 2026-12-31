//! The card itself.
use crate::card::Target;
use crate::drive::Drive;
use crate::model::{self, CARD, PINS};
use coral_plan_schema::open::OpenConfig;
use coral_server_command::{ServeTarget, Options, Say};
use coral_server_startup::Application;

/// The tokens of a prompt, as the model's file has them.
pub const PROMPT_TOKENS: (u32, u32, usize) = model::PROMPT_TOKENS;

/// How far the control moves a pointer.
pub const ROW: u64 = model::ROW;

/// Whether kernels run.
pub const KERNELS_RUN: bool = true;

/// The server's target.
pub fn card() -> &'static Application {
    &CARD
}

/// The server's own look for the GPU.
pub fn find_device(options: &Options<'_>, say: &mut Say<'_>) -> Result<(), String> {
    CARD.find_device(options, say)
}

/// The target that the root opens.
pub type Inner = Target;

/// The served target with its own pins. The config stays as the server reads it.
pub fn inner(_config: &mut OpenConfig) -> Result<Inner, String> {
    Ok(Target::pinned(PINS))
}

/// The launch digest by which this GPU has the kernel that the served tables launch as `served`.
pub fn launched_as(served: &[u8]) -> Option<Vec<u8>> {
    Some(served.to_vec())
}

/// The server's boot order over `args`, those of `coral`.
pub fn boot(args: &[String]) -> Result<i32, String> {
    coral_server_command::run(args, &[&Drive], &mut std::io::stdout()).map_err(|e| e.to_string())
}
