//! **Llama 3.1 on the H100** (plain Rust, no proof): [`H100`], which `coral serve h100` runs on one
//! GPU, and [`H100_TWO`], which is not served. The startup is coral-server-startup's, which every
//! GPU application shares. The card is coral-server-device-h100's; its checked startup holds the
//! pins, does every check that counts, and requires that each contract of a plan is one that the
//! card's own kernels declare. This crate holds no certified plan, no device and no pin.
#![forbid(unsafe_code)]

use coral_server_startup::Application;
use coral_server_device_h100::CARD;

mod llama;
mod two;

pub use llama::STAND_INS;
pub use two::{plans_on_two, H100_TWO, TWO_STAND_INS};

/// **Llama 3.1 on one H100**: what `coral serve h100` runs.
///
/// The card is named here and overrides whatever `llama.rs` says.
pub const H100: Application = Application {
    name: "h100",
    card: CARD,
    ..llama::LLAMA
};

const _: () = assert!(H100.config.right_for(&H100.card));

#[cfg(test)]
mod tests;
