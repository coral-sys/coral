//! The caller of the H100's root for models with 8-bit weights.
use coral_qwen36_h100_fp8_session as root;
/// What this root picks.
pub use coral_qwen36_h100_fp8_session::H100Qwen36Fp8 as Picks;

#[path = "calls.rs"]
pub mod calls;
