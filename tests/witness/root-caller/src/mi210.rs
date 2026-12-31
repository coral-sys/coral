//! The caller of the MI210's root.
use coral_shared_mi210 as root;
/// What this root picks.
pub use coral_shared_mi210::Mi210Lm as Picks;

#[path = "calls.rs"]
pub mod calls;
