//! The caller of the MI210's root for Gemma 3 with pictures.
use coral_gemma3_mi210_session as root;
/// What this root picks.
pub use coral_gemma3_mi210_session::Mi210Pictures as Picks;

#[path = "calls.rs"]
pub mod calls;
