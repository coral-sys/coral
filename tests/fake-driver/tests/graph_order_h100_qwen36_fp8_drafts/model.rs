//! **The served target whose steps this program compares**: Qwen3.6-35B-A3B with FP8 weights and
//! speculative decoding on one H100.
/// The model that the fake driver holds: two of its layers and the drafter.
#[cfg(coral_fake_driver)]
pub use coral_fake_driver::h100::qwen36_fp8_speculative as on_fake;
/// What `coral serve` runs.
pub use coral_qwen36_h100_fp8::H100_QWEN36_FP8_SPECULATIVE as CARD;

/// The library of its root, which takes the card's kernels, and how that chooses a token.
pub use coral_test_plans::libraries::{
    host_kernel, Fp8Library as Library, Fp8Rule as Rule, LmHost as Host,
};

/// The pins of the files that its startup reads: its own lists of kernels among them.
pub use coral_qwen36_h100_fp8_pins::H100_QWEN36_FP8 as PINS;

/// Whether a page holds one row after the other, so that its first half is the first half of its
/// rows. Else it holds K of all its rows, then V.
pub const PAGE_BY_ROWS: bool = false;

/// The stores that hold an entry for a block of tokens, or the rows that wait to become one: a step
/// in which no block ends may leave them unread.
pub const STORES_OF_BLOCKS: &[usize] = &[];

/// The tokens of a prompt: the first, the least of the others, and how many of them there are.
pub const PROMPT_TOKENS: (u32, u32, usize) = (1000, 1000, 90_000);

/// The bytes of one row of hidden values: how far the control moves a pointer.
pub const ROW: u64 = 4096;
