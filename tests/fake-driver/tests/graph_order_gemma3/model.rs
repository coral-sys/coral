//! **The served target whose steps this program compares**: Gemma 3 27B on two MI210s.
/// What `coral serve` runs.
pub use coral_gemma3_mi210::MI210_GEMMA3 as CARD;

/// Whether a page holds one row after the other, so that its first half is the first half of its
/// rows. Else it holds K of all its rows, then V.
pub const PAGE_BY_ROWS: bool = false;

/// The stores that hold an entry for a block of tokens, or the rows that wait to become one: a step
/// in which no block ends may leave them unread.
pub const STORES_OF_BLOCKS: &[usize] = &[];

/// The library of its root, which takes the card's kernels, and how that chooses a token.
pub use coral_test_plans::libraries::{
    host_kernel, LmHost as Host, LmLibrary as Library, LmRule as Rule,
};

/// The pins of the files that its startup reads: its own lists of kernels among them.
pub use coral_device_mi210::pins::MI210 as PINS;

/// The tokens of a prompt: the first, the least of the others, and how many of them there are.
pub const PROMPT_TOKENS: (u32, u32, usize) = (2, 1000, 90_000);

/// The bytes of one row of hidden values: how far the control moves a pointer.
pub const ROW: u64 = 10_752;

/// The `config.json` of the run on the fake GPU: the published settings with 12 of the 62 layers,
/// two of them with no window. The fake keeps all weights in the host's memory, and those of the
/// whole model are 55 GB.
#[cfg(coral_fake_driver)]
pub fn config() -> Result<String, String> {
    let whole = include_str!("../../../../std/models/configs/gemma3_27b.config.json");
    match whole
        .split("\"num_hidden_layers\": 62,")
        .collect::<Vec<_>>()[..]
    {
        [before, after] => Ok(format!("{before}\"num_hidden_layers\": 12,{after}")),
        _ => Err("the published config.json does not give 62 layers once".into()),
    }
}
