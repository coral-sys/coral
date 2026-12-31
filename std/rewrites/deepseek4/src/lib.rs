//! coral-rewrite-deepseek4: the split of DeepSeek-V4's operators over several GPUs. `law`:
//! [`law::PartitionDeepSeek4`], one row of a deployment's partition table. `lists`: the operators
//! and the laws as lists, for a serving root. A file for each operator that is the model's own, or
//! that no other law splits.
#![forbid(unsafe_code)]
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for enum variants that carry data; plain cargo still checks every written item"
    )
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod attend_block;
pub mod attend_blocks;
mod by_rows;
pub mod choice_names;
pub mod cut;
pub mod gate;
pub mod grouped;
pub mod law;
pub mod lists;
pub mod quant_mx;
pub mod refusal;
pub mod rms;
pub mod unrotate;
