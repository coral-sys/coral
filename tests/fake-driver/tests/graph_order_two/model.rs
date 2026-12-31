//! **The served target whose steps this program compares**: Llama 3.1 8B on two MI210s.
/// What `coral serve mi210 --gpus 0,1` runs.
pub use coral_llama31_mi210::MI210_TWO as CARD;

/// All else is as on one.
#[allow(unused_imports, reason = "its own target is another program's")]
#[path = "../graph_order/model.rs"]
mod on_one;

#[cfg(coral_fake_driver)]
pub use on_one::config;
pub use on_one::{
    host_kernel, Host, Library, Rule, PAGE_BY_ROWS, PINS, PROMPT_TOKENS, ROW, STORES_OF_BLOCKS,
};
