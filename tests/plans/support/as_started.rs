//! The plans of each served target, built as a start builds them from the target's own numbers.
// It stands beside `tests/`, not in it: `tools/needs_sign.py` names it in its lock, and a file
// under `tests/` is judged by the rules for tests alone.
#[cfg(test)]
#[path = "../tests/support/planner_of.rs"]
mod planner_of;

use coral_plan_schema::planned::{CopyPages, PlannedDeployment};
use coral_planner_lm::plan::Plans;
use planner_of::planner_of;
use coral_plan_schema::model::ModelWire;
use coral_server_startup::{Application, Options};
use coral_deepseek2_h100::{drafter::H100_DEEPSEEK_DRAFTER, H100_DEEPSEEK};
use coral_llama31_h100::{H100, H100_TWO};
use coral_qwen36_h100::H100_QWEN36;
use coral_deepseek4_h100::{H100_DEEPSEEK4, H100_DEEPSEEK4_DRAFTS};
use coral_qwen36_h100_fp8::{H100_QWEN36_FP8, H100_QWEN36_FP8_SPECULATIVE};
use coral_gemma3_mi210::{MI210_GEMMA3, MI210_GEMMA3_PICTURES};
use coral_llama31_mi210::{drafter::MI210_DRAFTER, MI210, MI210_TWO};

/// The published settings of each model that Coral reads (`std/models/configs/README.md`).
const EIGHT_B: &str = include_str!("../../../std/models/configs/llama31_8b.config.json");
/// Llama's, with the settings of its drafter in it as `tools/drafters/make_drafter.py` puts them
/// there.
const EIGHT_B_EAGLE3: &str =
    include_str!("../../../std/models/configs/llama31_8b_eagle3.config.json");
const TWENTY_SEVEN_B: &str = include_str!("../../../std/models/configs/gemma3_27b.config.json");
const QWEN36: &str = include_str!("../../../std/models/configs/qwen36_35b_a3b.config.json");
const QWEN36_FP8: &str = include_str!("../../../std/models/configs/qwen36_35b_a3b_fp8.config.json");
const LITE: &str = include_str!("../../../std/models/configs/deepseek_v2_lite.config.json");
const LITE_EAGLE: &str =
    include_str!("../../../std/models/configs/deepseek_v2_lite_eagle.config.json");
const FLASH: &str = include_str!("../../../std/models/configs/deepseek_v4_flash.config.json");

/// Each target with its model's published `config.json`, those that `coral serve` lists and those
/// that it does not.
pub const TARGETS: &[(&Application, &str)] = &[
    (&MI210, EIGHT_B),
    (&MI210_TWO, EIGHT_B),
    (&MI210_DRAFTER, EIGHT_B_EAGLE3),
    (&MI210_GEMMA3, TWENTY_SEVEN_B),
    (&H100, EIGHT_B),
    (&H100_QWEN36, QWEN36),
    (&H100_DEEPSEEK, LITE),
    (&H100_DEEPSEEK_DRAFTER, LITE_EAGLE),
    (&H100_QWEN36_FP8, QWEN36_FP8),
    (&H100_QWEN36_FP8_SPECULATIVE, QWEN36_FP8),
    (&H100_TWO, EIGHT_B),
    (&MI210_GEMMA3_PICTURES, TWENTY_SEVEN_B),
    (&H100_DEEPSEEK4, FLASH),
    (&H100_DEEPSEEK4_DRAFTS, FLASH),
];

/// Whether `t` has plans that propose tokens by a small network of the checkpoint.
#[allow(dead_code, reason = "one program asks it")]
pub fn has_a_drafter(t: &Application) -> bool {
    [
        H100_DEEPSEEK_DRAFTER.name,
        H100_QWEN36_FP8_SPECULATIVE.name,
        H100_DEEPSEEK4_DRAFTS.name,
    ]
    .contains(&t.name)
}

/// Each of [`TARGETS`] on the card whose targets' names begin with `card`, with a `config.json`
/// whose plans a check can build in its time. DeepSeek-V4 has 43 layers of four makes, and its
/// plans take minutes: here it has one layer of each make.
pub fn on_card(card: &str) -> Result<Vec<(&'static Application, String)>, String> {
    let of = |(t, text): &(&'static Application, &str)| Ok((*t, quick(text)?));
    let here = |(t, _): &&(&'static Application, &str)| t.name.starts_with(card);
    let all = TARGETS
        .iter()
        .filter(here)
        .map(of)
        .collect::<Result<Vec<_>, String>>()?;
    if all.len() < 3 {
        Err(format!("{} targets on {card}", all.len()))
    } else {
        Ok(all)
    }
}

/// The published `text`, or in the place of DeepSeek-V4's one with a layer of each make
/// ([`on_card`]).
pub fn quick(text: &str) -> Result<String, String> {
    if text == FLASH {
        coral_test_plans::v4_slice::one_of_each_make()
    } else {
        Ok(text.into())
    }
}

/// DeepSeek-V4's targets with all its layers.
pub fn deepseek_v4_whole() -> Vec<(&'static Application, String)> {
    TARGETS
        .iter()
        .filter(|(_, text)| *text == FLASH)
        .map(|(t, text)| (*t, (*text).into()))
        .collect()
}

/// What a start hands verified startup.
pub struct AsStarted {
    pub model: ModelWire,
    pub plans: Plans,
}

/// The model and the plans of `target` as a start without options has them
/// ([`coral_test_plans::start::started`]).
pub fn started(target: &Application, config: &str) -> Result<AsStarted, String> {
    let of = coral_test_plans::start::started(target, planner_of(target)?, config)?;
    Ok(AsStarted {
        model: of.model.reference.data,
        plans: of.plans,
    })
}

/// The plans that a start gets from `target`, and those of the planner that [`planner_of`] names,
/// with as many pages as the longest request has: for the two smallest steps, or for all of a
/// target that [`has_a_drafter`], whose numbers of passes are one for each step size.
#[allow(dead_code, reason = "one program compares them")]
pub fn both_ways(target: &Application, config: &str) -> Result<(PlannedDeployment, Plans), String> {
    let options = Options::default();
    let mut sizing = target.sizing(config.as_bytes(), &options, None)?;
    if !has_a_drafter(target) {
        for list in &mut sizing.catalog.batch_buckets {
            list.buckets.truncate(2);
        }
    }
    let world = &target.config.world;
    let pages = sizing.model.max_context_tokens.div_ceil(world.page_rows);
    let at = sizing.placement(pages.next_multiple_of(world.gpus as u64), false)?;
    let (source, model, catalog) = (sizing.source, sizing.model, sizing.catalog);
    let start = (target.plans)(source.clone(), &model, &catalog, &at, &CopyPages::default())?;
    let own = planner_of(target)?(source, &model, &catalog, &at)?;
    Ok((start, own))
}
