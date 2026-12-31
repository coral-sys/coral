//! The caller of the H100's root.
use coral_shared_h100 as root;
/// What this root picks.
pub use coral_shared_h100::H100Lm as Picks;

#[path = "calls.rs"]
pub mod calls;
