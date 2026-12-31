//! **The served target whose steps this program compares**: Llama 3.1 8B with a drafter from
//! another checkpoint on two MI210s, its steps and the passes behind them.
/// What `coral serve` runs.
pub use coral_llama31_mi210::drafter::MI210_DRAFTER as CARD;

/// All else but the published settings is as without a drafter.
#[allow(
    dead_code,
    unused_imports,
    reason = "its own target and settings are another program's"
)]
#[path = "../graph_order/model.rs"]
mod without;

pub use without::{
    host_kernel, Host, Library, Rule, PAGE_BY_ROWS, PINS, PROMPT_TOKENS, ROW, STORES_OF_BLOCKS,
};

/// The `config.json` of the run on the fake GPUs: the published settings with those of the drafter,
/// and 8 of the model's 32 layers. The fake keeps all weights and pages in the host's memory, and
/// those of the whole model on two GPUs are some 88 GB. The drafter reads three layers, so it wants
/// at least 6.
#[cfg(coral_fake_driver)]
pub fn config() -> Result<String, String> {
    let whole = include_str!("../../../../std/models/configs/llama31_8b_eagle3.config.json");
    let layers = "\"num_hidden_layers\":32";
    if whole.matches(layers).count() != 1 {
        return Err("the published config.json does not give 32 layers once".into());
    }
    Ok(whole.replace(layers, "\"num_hidden_layers\":8"))
}
