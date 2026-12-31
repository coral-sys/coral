//! **The served target whose steps this program compares**: Llama 3.1 8B on the MI210. A further
//! model on the card has a `main.rs` and a file like this one (`tests/graph_order_gemma3`).
/// What `coral serve` runs.
pub use coral_llama31_mi210::MI210 as CARD;

/// Whether a page holds one row after the other, so that its first half is the first half of its
/// rows. Else it holds K of all its rows, then V.
pub const PAGE_BY_ROWS: bool = false;

/// The stores that hold an entry for a block of tokens, or the rows that wait to become one: a step
/// in which no block ends may leave them unread.
pub const STORES_OF_BLOCKS: &[usize] = &[];

/// The library of its root, which takes the card's kernels, and how that chooses a word.
pub use coral_test_plans::libraries::{
    host_kernel, LmLibrary as Library, LmRule as Rule, LmHost as Host,
};

/// The pins of the files that its startup reads: its own lists of kernels among them.
pub use coral_device_mi210::pins::MI210 as PINS;

/// The tokens of a prompt: the first, the least of the others, and how many of them there are.
pub const PROMPT_TOKENS: (u32, u32, usize) = (128_000, 1000, 90_000);

/// The bytes of one row of hidden values: how far the control moves a pointer.
pub const ROW: u64 = 8192;

/// The `config.json` of the run on the fake GPU: the published settings, with every layer.
#[cfg(coral_fake_driver)]
pub fn config() -> Result<String, String> {
    Ok(include_str!("../../../../std/models/configs/llama31_8b.config.json").to_string())
}
