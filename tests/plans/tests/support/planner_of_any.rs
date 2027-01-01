//! [`planner_of`] for every served target: those on GPUs, which `planner_of.rs` names for the tests
//! on the fake GPU too, and those on a TPU.
#[path = "planner_of.rs"]
mod on_gpus;

use coral_planner_lm::plan::ModelPlans;
use coral_server_startup::Application;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::plan::Plans;

/// The planner function of the target with the name of `target`.
///
/// # Errors
/// No target has that name.
pub fn planner_of(target: &Application) -> Result<ModelPlans, String> {
    match target.name {
        "tpu" => Ok(coral_llama31_tpu::served_plans::<coral_llama31_tpu::Tpu>),
        "tpu-v6e" => Ok(coral_llama31_tpu::served_plans::<coral_llama31_tpu::TpuV6e>),
        "tpu-deepseek2" => Ok(coral_deepseek2_tpu::served_plans),
        "tpu-gemma3" => Ok(coral_gemma3_tpu::served_plans),
        "tpu-gemma3-pictures" => Ok(coral_gemma3_tpu::plans_with_pictures),
        "tpu-deepseek4" => Ok(of_deepseek4),
        _ => on_gpus::planner_of(target),
    }
}

/// How many layers DeepSeek-V4-Flash has as it is published.
const DEEPSEEK4_LAYERS: u64 = 43;

/// **DeepSeek-V4's plans on the mesh**: the target's own, whose steps are one program each, for the
/// model as it is published; and with a unit an operator for a model with fewer layers
/// (`as_started::quick`), since no program is compiled for one. Every contract is the target's in
/// both.
fn of_deepseek4(
    mut source: ConfigReader,
    model: &TokenModel,
    kernels: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    let layers = source.size("num_hidden_layers");
    let layers = layers.map_err(|e| format!("{e:?}"))?;
    if layers < DEEPSEEK4_LAYERS {
        coral_deepseek4_tpu::plans(model, kernels, at)
    } else {
        coral_deepseek4_tpu::served_plans(model, kernels, at)
    }
}
