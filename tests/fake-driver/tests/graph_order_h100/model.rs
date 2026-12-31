//! **The served target whose steps this program compares**: Llama 3.1 8B on one H100. A further
//! model on the card has a `main.rs` and a file like this one (`tests/graph_order_h100_qwen36`).
/// The model that the fake driver holds.
#[cfg(coral_fake_driver)]
pub use coral_fake_driver::h100::llama as on_fake;
/// What `coral serve` runs.
pub use coral_llama31_h100::H100 as CARD;

/// Whether a page holds one row after the other, so that its first half is the first half of its
/// rows. Else it holds K of all its rows, then V.
pub const PAGE_BY_ROWS: bool = false;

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
#[cfg(not(coral_fake_driver))]
pub const PROMPT_TOKENS: (u32, u32, usize) = (128_000, 1000, 90_000);
/// The same for the small model of the fake GPU, which has 832.
#[cfg(coral_fake_driver)]
pub const PROMPT_TOKENS: (u32, u32, usize) = (0, 1, 800);

/// How far the control moves a pointer: the bytes of one row of hidden values.
#[cfg(not(coral_fake_driver))]
pub const ROW: u64 = 8192;
/// The small model's rows are short, and so is a step's storage.
#[cfg(coral_fake_driver)]
pub const ROW: u64 = 256;
