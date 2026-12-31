//! **How big a record of the builder's deployment is.** One block has all that the client gives,
//! each value in a part of 256 bytes, in the order in which the kernels first read them.
#[cfg(verus_keep_ghost)]
pub use crate::size::{rule_name, rule_width};
pub use crate::size::{rule_id, ROWS};
use vstd::prelude::*;

verus! {

/// The token's first byte in a block of client values.
pub const TOKEN_AT: i64 = 0;

/// The settings' first byte.
pub const SETTINGS_AT: i64 = 256;

/// The position's first byte.
pub const POSITION_AT: i64 = 512;

/// The entry facts of the token plan that say where a record's position, its token and its settings
/// are.
pub const LEAF_FACTS: (usize, usize, usize) = (3, 1, 2);

/// The formats of a position, a token and a setting: `i64`, `i32`, `u32`.
pub const LEAF_FORMATS: (u64, u64, u64) = (2, 1, 3);

/// The words of 4 bytes of a block.
pub const BLOCK_WORDS: i64 = 192;

} // verus!
