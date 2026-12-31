//! The caller of the root for DeepSeek-V4 on H100s.
use coral_deepseek4_h100_session as root;
/// What this root picks.
pub use coral_deepseek4_h100_session::H100DeepSeek4 as Picks;

#[path = "calls.rs"]
pub mod calls;
