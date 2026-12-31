//! What the physical safety theorem says (`holds`) and what ownership is stated with (`ownership`).
pub mod ownership;
pub mod holds;

#[cfg(verus_keep_ghost)]
pub use ownership::{
    entry_facts_at_exits, entry_params_fixed, in_exits, param_fixed, entry_facts_hold_below,
};
#[cfg(verus_keep_ghost)]
pub use holds::{op_entry_facts_hold, physical_safety_holds};
