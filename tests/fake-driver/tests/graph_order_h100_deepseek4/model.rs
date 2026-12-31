//! **The target whose steps this program compares**: DeepSeek-V4-Flash cut to one GPU of four, an
//! experiment that nobody serves: a layer of each kind, with the heads, groups and experts that a
//! GPU of four has. Its texts are too short for the index, and nothing is summed between GPUs, so
//! no contract of either is asked here.
use coral_server_startup::Application;
use std::sync::LazyLock;

#[allow(
    dead_code,
    unused_imports,
    reason = "the file holds the target on four GPUs too, and tests that this program leaves out"
)]
#[path = "../support/v4_target.rs"]
mod target;

/// The same model on the fake driver, at its own widths.
#[cfg(coral_fake_driver)]
pub fn on_fake() -> Result<coral_fake_driver::h100::SmallServed, String> {
    coral_fake_driver::h100::of_its_launches(target::one_of_four(), target::one_of_four_config()?)
}

/// What a start for tests runs: `coral serve` does not list the target.
pub static CARD: LazyLock<Application> = LazyLock::new(target::one_of_four);

/// The library of its root, which takes the card's kernels, and how that chooses a word.
pub use coral_kernel_host::weights::fp4_weight_kernels as host_kernel;
/// The host's kernels, as the root picks them.
pub type Host =
    <coral_deepseek4_h100_session::H100DeepSeek4 as coral_runtime_serving::RootPicks>::Kernel;
pub use coral_test_plans::libraries::{V4Library as Library, V4Rule as Rule};
/// The pins of the files that its startup reads: its own lists of kernels among them.
pub use coral_deepseek4_h100_pins::H100_DEEPSEEK4 as PINS;

/// Whether a page holds one row behind the other, so that its first half is the first half of its
/// rows. It is so for the numbers of the window's rows; their scales lie behind them all, and a
/// page of raw rows holds the values and then the gates. `qualify` does not ask it.
pub const PAGE_BY_ROWS: bool = true;

/// The stores that hold an entry for a block of tokens, or the rows that wait to become one: a step
/// in which no block ends may leave them unread.
pub const STORES_OF_BLOCKS: &[usize] = &[0, 2];

/// The words of a prompt: the first, the least of the others, and how many of them there are.
pub const PROMPT_TOKENS: (u32, u32, usize) = (1000, 1000, 90_000);

/// The bytes of one row of hidden values: how far the control moves a pointer.
pub const ROW: u64 = 8192;
