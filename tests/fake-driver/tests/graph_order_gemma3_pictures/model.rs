//! **The served target whose steps this program compares**: Gemma 3 27B on two MI210s, whose
//! requests may bring pictures.
/// What `coral serve` runs.
pub use coral_gemma3_mi210::MI210_GEMMA3_PICTURES as CARD;

/// The pins of the files that its startup reads: the card's own.
pub use coral_device_mi210::pins::MI210 as PINS;

/// All else is the text model's.
#[allow(unused_imports, reason = "its own target is another program's")]
#[path = "../graph_order_gemma3/model.rs"]
mod text;
#[cfg(coral_fake_driver)]
pub use text::config;
pub use text::{host_kernel, Host, Library, Rule, PAGE_BY_ROWS, STORES_OF_BLOCKS, ROW, PROMPT_TOKENS};
