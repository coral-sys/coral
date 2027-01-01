//! The function by which each served target on GPUs has its plans made, for a test that asks more
//! of them than a start does: a start gets the plans of `Application::plans`, without the planner's
//! roles, homes and kernels. `tests/planners_are_the_targets.rs` holds the two to the same plans.
use coral_deepseek4_h100::LINES;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::{on_one_gpu, ModelPlans, Plans};
use coral_server_startup::Application;

/// The planner function of the target with the name of `target`.
///
/// # Errors
/// No target here has that name.
pub fn planner_of(target: &Application) -> Result<ModelPlans, String> {
    Ok(match target.name {
        "mi210" => coral_llama31_mi210::plans,
        "mi210-drafter" => coral_llama31_mi210::drafter::plans,
        "mi210-gemma3" => coral_gemma3_mi210::plans,
        "mi210-gemma3-pictures" => coral_gemma3_mi210::plans_with_pictures,
        "h100" | "h100-qwen36" | "h100-qwen36-fp8" => on_one_gpu,
        "h100-two" => coral_llama31_h100::plans_on_two,
        "h100-qwen36-fp8-mtp" => coral_qwen36_h100_fp8::plans_with_drafter,
        "h100-deepseek-v2" => coral_deepseek2_h100::plans,
        "h100-deepseek-v2-drafter" => coral_deepseek2_h100::drafter::plans,
        "h100-deepseek4" => coral_deepseek4_h100::plans,
        "h100-deepseek4-drafts" => coral_deepseek4_h100::plans_with_drafter,
        "h100-deepseek4-one-of-four-experiment" => v4_on_one_or_four,
        name => return Err(format!("{name}: planner_of names no planner for it")),
    })
}

/// The plans over V4's own contracts, by the model's own lines for one GPU and for four: those of
/// the experiment that has one GPU of the four.
///
/// # Errors
/// The builder's own word.
pub fn v4_on_one_or_four(
    _: ConfigReader,
    m: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    plans_on_gpus(m, &Parallelism::of(&[1, 4], LINES), catalog, at)
        .map_err(|e| format!("plan builder: {e:?}"))
}
