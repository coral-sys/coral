//! **Gemma 3 on two MI210s** (plain Rust, no proof). [`MI210_GEMMA3`] serves text: `coral serve
//! mi210-gemma3`. [`MI210_GEMMA3_PICTURES`] also takes the pictures of a request: `coral serve
//! mi210-gemma3-pictures`. The startup is coral-server-startup's, which every GPU application
//! shares; the card is coral-server-device-mi210's. This crate holds no certified plan, no device
//! and no pin.
#![forbid(unsafe_code)]

mod gemma3;
mod gemma3_pictures;
mod pictures_session;
pub mod kernels;
pub use gemma3::{plans, MI210_GEMMA3};
pub use gemma3_pictures::{plans_with_pictures, MI210_GEMMA3_PICTURES};

#[cfg(test)]
mod tests;
