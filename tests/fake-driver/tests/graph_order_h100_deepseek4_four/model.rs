//! **The target whose steps this program compares**: DeepSeek-V4-Flash on four H100s, by the
//! server's own plans. On cards it takes the layers that the checkpoint's `config.json` says; on
//! the fake driver one of each make, at the published widths.
/// What a start for tests runs: `coral serve` does not list the target.
pub use coral_deepseek4_h100::H100_DEEPSEEK4 as CARD;

/// The target with one layer of each make, four: the published layers 0, 2, 3 and 4.
///
/// # Errors
/// The published configuration is not as this reads it, or the plans were not built: why.
#[cfg(coral_fake_driver)]
pub fn on_fake() -> Result<coral_fake_driver::h100::SmallServed, String> {
    use coral_deepseek4_h100::GPUS;
    coral_fake_driver::h100::of_its_launches_on(
        GPUS,
        CARD,
        coral_test_plans::v4_slice::one_of_each_make()?,
    )
}

/// The library of its root, which takes the card's kernels, and how that chooses a word.
pub use coral_kernel_host::weights::fp4_weight_kernels as host_kernel;
/// The host's kernels, as the root picks them.
pub type Host =
    <coral_deepseek4_h100_session::H100DeepSeek4 as coral_runtime_serving::RootPicks>::Kernel;
pub use coral_test_plans::libraries::{V4Library as Library, V4Rule as Rule};
/// The pins of the files that its opening reads: its own lists of kernels among them.
pub use coral_deepseek4_h100_pins::H100_DEEPSEEK4 as PINS;

/// Nobody asks it here: the stores' pages have parts of other sizes, and each part is compared
/// whole.
pub const PAGE_BY_ROWS: bool = true;

/// The stores that hold an entry for a block of tokens, or the rows that wait to become one: a step
/// in which no block ends may leave them unread.
pub const STORES_OF_BLOCKS: &[usize] = &[0, 2];

/// The words of a prompt: the first, the least of the others, and how many of them there are.
pub const PROMPT_TOKENS: (u32, u32, usize) = (1000, 1000, 90_000);

/// The bytes of one row of hidden values: how far the control moves a pointer.
pub const ROW: u64 = 8192;
