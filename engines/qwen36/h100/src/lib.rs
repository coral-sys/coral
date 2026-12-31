//! **Qwen3.6-35B-A3B, text, on 16-bit weights on an H100** (plain Rust, no proof): the model, the
//! card, and the settings for the two together. `coral serve h100-qwen36` serves it on one GPU
//! ([`H100_QWEN36`]). The card, its files and its
//! serving root come from coral-server-device-h100, the startup from coral-server-startup.
#![forbid(unsafe_code)]

use coral_server_device_h100::CARD;

mod qwen36;

pub use qwen36::H100_QWEN36;

#[cfg(test)]
mod tests;
