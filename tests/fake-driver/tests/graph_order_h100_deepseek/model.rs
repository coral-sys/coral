//! **The served target whose steps this program compares**: DeepSeek-V2-Lite on one H100.
/// The model that the fake driver holds: three of its layers.
#[cfg(coral_fake_driver)]
pub use coral_fake_driver::h100::deepseek as on_fake;
/// What `coral serve` runs.
pub use coral_deepseek2_h100::H100_DEEPSEEK as CARD;

/// Whether a page holds one row after the other, so that its first half is the first half of its
/// rows. Else it holds K of all its rows, then V.
pub const PAGE_BY_ROWS: bool = true;

/// The stores that hold an entry for a block of tokens, or the rows that wait to become one: a step
/// in which no block ends may leave them unread.
pub const STORES_OF_BLOCKS: &[usize] = &[];

/// The library of its root, which takes the card's kernels, and how that chooses a token.
pub use coral_test_plans::libraries::{
    host_kernel, LmHost as Host, H100LmLibrary as Library, LmRule as Rule,
};

/// The pins of the files that its startup reads: its own lists of kernels among them.
pub use coral_device_h100::pins::H100 as PINS;

/// The tokens of a prompt: the first, the least of the others, and how many of them there are.
pub const PROMPT_TOKENS: (u32, u32, usize) = (1000, 1000, 90_000);

/// The bytes of one row of hidden values: how far the control moves a pointer.
pub const ROW: u64 = 4096;
