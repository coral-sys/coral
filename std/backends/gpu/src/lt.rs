//! **What a manifest says of a BLASLt library call** (cuBLASLt or hipBLASLt): the plain types
//! (`types`) and the one verified reader of a pick's `family lt-*` and `rows` lines ([`lines`]),
//! over the byte-span and decimal readers of `coral_kernel_manifest`. The backend's load of a pick
//! ([`crate::table::pick_parts`]) and the generator of the launch digests
//! (`tools/contract-scaffold`) both read a pick through it.

pub mod lines;
mod types;
pub use types::*;
