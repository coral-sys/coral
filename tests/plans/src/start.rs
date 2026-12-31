//! **What a server's start asks of plans**, of those that the language-model planner made: each
//! function here is the start's own (`coral_server_startup`) under the same name, over what the
//! planner says of its plans ([`Plans::uses`]). A start gets the same by an application's `plans`;
//! a test has the planner's own [`Plans`], with every buffer's home.
use coral_plan_schema::model::WeightSourceWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::plan::{check_draft_tokens, check_prompts, BuildError, ModelPlans, Plans};
use coral_server_startup::{Application, Dearest, Drafting, LoadTakes, Options, PlannedMemory};
use coral_server_worker::wire::PlanLimits;
use coral_server_worker::AuxInputPlans;

/// `coral_server_startup::check_placement`.
///
/// # Errors
/// The planner's word, or the start's.
pub fn check_placement(
    p: &Plans,
    sizing: &[i64],
    dev: u64,
    limit: u64,
) -> Result<PlannedMemory, String> {
    coral_server_startup::check_placement(&p.deployment, &p.uses()?, sizing, dev, limit)
}

/// `coral_server_startup::load_takes`.
///
/// # Errors
/// The planner's word, or the start's.
pub fn load_takes(
    p: &Plans,
    sizing: &[i64],
    gpus: &[u64],
    weights: &[WeightSourceWire],
    host_cache_sizes: (&[u64], u64),
) -> Result<LoadTakes, String> {
    let uses = p.uses()?;
    coral_server_startup::load_takes(
        &p.deployment,
        &uses,
        sizing,
        gpus,
        weights,
        host_cache_sizes,
    )
}

/// `coral_server_startup::check_points`.
///
/// # Errors
/// The planner's word, or the start's.
pub fn check_points(p: &Plans, most: u64) -> Result<Option<Dearest>, String> {
    coral_server_startup::check_points(&p.deployment, &p.uses()?, most)
}

/// `coral_server_startup::points_allowed`.
///
/// # Panics
/// The planner refuses to say what its plans are for.
pub fn points_allowed(p: &Plans) -> u64 {
    coral_server_startup::points_allowed(&p.uses().unwrap_or_else(|why| panic!("{why}")))
}

/// `coral_server_startup::sizes`. What the planner checks first is told apart from every other
/// refusal.
///
/// # Errors
/// A plan is said to take more draft tokens than it can, or tokens of a prompt that it cannot take.
///
/// # Panics
/// The planner refuses for another reason.
pub fn sizes(p: &Plans) -> Result<Vec<Option<PlanLimits>>, BuildError> {
    let d = &p.deployment;
    check_draft_tokens(&d.plans, &p.plans)?;
    check_prompts(&d.plans, &d.contracts, &p.plans)?;
    let uses = p.uses().unwrap_or_else(|why| panic!("{why}"));
    Ok(coral_server_startup::sizes(&uses))
}

/// `coral_server_startup::step_size` of each plan.
///
/// # Panics
/// The planner refuses to say what its plans are for.
pub fn step_sizes(p: &Plans) -> Vec<Option<(u64, u64)>> {
    let uses = p.uses().unwrap_or_else(|why| panic!("{why}"));
    (0..uses.plans.len())
        .map(|q| coral_server_startup::step_size(&uses.plans, q))
        .collect()
}

/// `coral_server_startup::drafts::of`.
///
/// # Errors
/// The planner's word, or the start's.
pub fn drafter(p: &Plans) -> Result<Option<Drafting>, String> {
    coral_server_startup::drafts::of(&p.deployment, &p.uses()?)
}

/// `coral_server_startup::value_plans`.
///
/// # Errors
/// The planner's word, or the start's.
pub fn value_plans(p: &Plans, tokens_per_value: u32) -> Result<AuxInputPlans, String> {
    coral_server_startup::value_plans(&p.deployment, &p.uses()?, tokens_per_value)
}

/// The model, the place and the plans of a target, as its start has them.
pub struct StartedPlans {
    /// The model.
    pub model: TokenModel,
    /// Where the plans run, with the pages of each store.
    pub at: Placement,
    /// The plans.
    pub plans: Plans,
}

/// **The plans of `target` as a start without options builds them**
/// ([`coral_server_startup::Sizing`]), over the model of `text`: with its kernels, on a card with
/// the memory that the target names and a host with room for the target's whole host cache. The
/// plans that copy pages to that cache and back stand behind the others, as a start has them; a
/// target without a host cache of its own has none. `planner` is the function that makes the
/// target's plans.
///
/// # Errors
/// The start's word, or the planner's.
pub fn started(
    target: &Application,
    planner: ModelPlans,
    text: &str,
) -> Result<StartedPlans, String> {
    let options = Options::default();
    let sizing = target.sizing(text.as_bytes(), &options, None)?;
    let (at, copies) = sizing.placed()?;
    let plans =
        planner(sizing.source, &sizing.model, &sizing.catalog, &at)?.with_copies(&copies)?;
    Ok(StartedPlans {
        model: sizing.model,
        at,
        plans,
    })
}
