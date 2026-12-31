//! **DeepSeek-V2-Lite on the H100** (plain Rust, no proof): the model, the card, and the settings
//! for the two together. `coral serve h100-deepseek-v2` serves it. The card, its files and its
//! serving root come from coral-server-device-h100, the startup from coral-server-startup.
#![forbid(unsafe_code)]

use coral_server_device_h100::CARD;

mod deepseek;
pub mod drafter;
mod policy;

pub use deepseek::{plans, H100_DEEPSEEK};

#[cfg(test)]
mod tests;
