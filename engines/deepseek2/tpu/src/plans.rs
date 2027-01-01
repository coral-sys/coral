//! **The plans of DeepSeek-V2-Lite on the mesh**, and the step sizes that they have.
use crate::published::is_published;
use crate::MAX_PAGES;
use coral_kernel_tpu::catalog::{head_choice_v6e, HeadChoice};
use coral_kernel_tpu::pools::dealt;
use coral_kernel_tpu::programs::{digest_for, question_of, V6E};
use coral_model_deepseek2::ranks::{output_products, whole_attention, LINES};
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::{BatchBucketWire, KernelCatalogWire};
use coral_plan_schema::origin::JoinOriginWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::merge::{in_programs, Merging, NoPrograms};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::Plans;
use coral_planner_lm::twins::{with_twins, without};

/// The step sizes, those that the programs are made for: a token of each of up to 256 requests, in
/// steps of 32 to 256 rows, and up to 512, 1,024 or 2,048 rows of answers and of prompts in pieces,
/// these with page lists for all requests or for a few. A step costs its whole size however few
/// rows it has.
pub const STEP_SIZES: &[BatchBucketWire] = dealt::STEPS;

/// The ranks of the plan: the chips of the mesh, a part of each pool on each.
pub const PARTS: usize = dealt::PARTS;

/// The nodes that no rank has a part of though a line would cut them: the attention, what it is
/// made of, and the product of its output.
#[must_use]
pub fn made_once(g: &ModelGraph) -> Vec<NodeIxWire> {
    let read = whole_attention(g).into_iter();
    read.chain(output_products(g)).collect()
}

/// How the ranks share the work: by the model's own lines, each cut in eight. What no line cuts,
/// and the nodes `whole`, are made once, and all ranks read that one value.
#[must_use]
pub fn over_ranks(whole: &[NodeIxWire]) -> Parallelism<'_> {
    // Two arrays of this device share no storage, and it has no graphs.
    Parallelism::of(&[PARTS], &LINES)
        .on_one_device(whole, &[])
        .made_once()
        .on_whole_arrays()
}

/// Its plans with a program an operator, from which [`served_plans`] starts: eight ranks on the one
/// device. The attention is one node with all its heads, over one pool of latents and turned keys
/// whose pages are dealt to the chips.
///
/// # Errors
/// Another number of pages than the programs are made for, and the builder's own word: an operator
/// for which `catalog` has no program is refused by its name.
pub fn plans(
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    // The arrays of a program have the pool's own size, and nothing before the first launch would
    // tell another one.
    if at.pages != [MAX_PAGES] {
        return Err(format!(
            "{:?} pages: the programs of this target are made for a pool of {MAX_PAGES} pages and take no other; leave --pages out",
            at.pages
        ));
    }
    let whole = made_once(&model.graph);
    plans_on_gpus(model, &over_ranks(&whole), catalog, at)
        .map_err(|e| format!("plan builder: {e:?}"))
}

/// [`plans`] whose steps choose their tokens as `choice` alone.
///
/// # Errors
/// Those of [`plans`].
pub fn plans_choosing(
    choice: HeadChoice,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    let other = |e: &_| head_choice_v6e(e).is_some_and(|c| c != choice);
    plans(model, &without(catalog, other), at)
}

/// **Two plans for each step size**: one for any request, and behind it its twin for steps in which
/// nobody draws, whose head takes the largest logit.
///
/// # Errors
/// Those of [`plans`].
pub fn both_choices(
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    let of = |choice| plans_choosing(choice, model, catalog, at);
    with_twins(of(HeadChoice::Sampled)?, of(HeadChoice::Greedy)?)
}

/// The digest of the program for a merged unit, in a plan of so many buffers.
pub type ProgramOfStep<'a> = &'a dyn Fn(&JoinOriginWire, u64) -> Option<[u8; 32]>;

/// The program that the mesh's table has for a merged unit, if it has one.
fn program_of(unit: &JoinOriginWire, buffers: u64) -> Option<[u8; 32]> {
    digest_for(V6E, &question_of(unit, buffers)?)
}

/// **The plans that the target runs**: those of [`both_choices`] with every step one program, as
/// far as its units join, by the programs of the mesh's table.
///
/// # Errors
/// A model with another configuration than the published one, before a plan is made; what [`plans`]
/// refuses; and a merged unit for which the table has no program.
pub fn served_plans(
    source: ConfigReader,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    is_published(source)?;
    whole_steps(both_choices(model, catalog, at)?, &program_of).map_err(|e| match e {
        NoPrograms::Unknown { plan, unit, parts } => format!(
            "the mesh's table has no program for unit {unit} of plan {plan}, which does the work of {parts} kernels"
        ),
        NoPrograms::Place(why) => format!("the merge of units: {why:?}"),
    })
}

/// `plans` with the units of each step merged into one program, each merged unit with the program
/// that `program_of` gives.
///
/// # Errors
/// A unit without a program.
pub fn whole_steps(plans: Plans, program_of: ProgramOfStep<'_>) -> Result<Plans, NoPrograms> {
    in_programs(plans, &|_| Merging::WholeStep, program_of)
}
