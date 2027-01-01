//! **Gemma's plans on the mesh**, and the step sizes and pages that they have.
use coral_kernel_tpu::catalog::{catalog_ranks_5376_fed, catalog_without, HeadChoice};
use coral_kernel_tpu::pools::PAGE;
use coral_kernel_tpu::programs::{digest_for, question_of};
use coral_model_gemma3::graph::HALVES;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::kernel::{BatchBucketWire, KernelCatalogWire};
use coral_plan_schema::origin::JoinOriginWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_server_device_tpu::MeshKind;
use coral_planner_lm::merge::{in_programs, Merging, NoPrograms};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::{with_twins, PlanRole, Plans};

/// A step of up to so many requests and rows.
pub(crate) const fn step(requests: u64, tokens: u64) -> BatchBucketWire {
    BatchBucketWire { requests, tokens }
}

/// The step sizes: a token of each of up to 32 or 64 requests, and up to 128 to 1,024 rows of
/// answers and prompts, where a table names the rows that give a token. A step costs its whole size
/// however few rows it has.
pub const STEP_SIZES: &[BatchBucketWire] = &[
    step(32, 32),
    step(REQUESTS, 64),
    step(REQUESTS, 128),
    step(REQUESTS, 256),
    step(REQUESTS, 512),
    step(REQUESTS, 1_024),
];

/// The positions of a page.
pub const PAGE_ROWS: u64 = PAGE as u64;

/// The most requests at once: the lists of the tables of pages.
pub const REQUESTS: u64 = 64;

/// The pages of the two stores, for all requests together: of the layers that see the whole text,
/// and of those with a window. No other line says them: the catalog and the programs take them from
/// here.
pub const PAGES: [u64; 2] = [11_264, 1_408];

/// Whether each step size has a second plan, whose programs choose the largest logit alone, for
/// steps in which nobody draws.
pub const GREEDY_TWINS: bool = true;

/// The kind of the mesh's chips: its programs are compiled for no other.
pub const KIND: MeshKind = MeshKind::V6e;

/// The ranks of the plan: the chips of the mesh.
pub const PARTS: usize = 8;

/// **The kernels that its plans take**: those of the mesh at this width whose tokens are fed on the
/// chips, for the step sizes `sizes` and the target's stores.
#[must_use]
pub fn kernels_of(sizes: &[BatchBucketWire]) -> KernelCatalogWire {
    catalog_ranks_5376_fed::<{ PAGES[0] as usize }, { PAGES[1] as usize }>(sizes)
}

/// The two options of a start that belong together, for each number of steps under way.
fn kept_by_steps() -> String {
    let options = |n| {
        let kept = crate::window_kept(n);
        format!("--max-in-flight {n} with --window-kept-pages {kept}")
    };
    let each: Vec<String> = (1..=crate::IN_FLIGHT).map(options).collect();
    each.join(", ")
}

/// Those for the target's own step sizes.
pub(crate) fn kernels() -> KernelCatalogWire {
    kernels_of(STEP_SIZES)
}

/// Its plans with a unit an operator, from which [`served_plans`] starts: those of
/// [`plans_that_choose`] with the sampler, and behind them their greedy twins ([`GREEDY_TWINS`]).
///
/// # Errors
/// Those of [`plans_that_choose`].
pub fn plans(
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    let of = |choice| plans_that_choose(choice, model, catalog, at);
    twinned(&of)
}

/// The plans of `of` that sample, and behind them the greedy twin of each ([`GREEDY_TWINS`]).
pub(crate) fn twinned(of: &dyn Fn(HeadChoice) -> Result<Plans, String>) -> Result<Plans, String> {
    let sampled = of(HeadChoice::Sampled)?;
    if GREEDY_TWINS {
        with_twins(sampled, of(HeadChoice::Greedy)?)
    } else {
        Ok(sampled)
    }
}

/// Its plans whose tokens are chosen as `choice` says: eight ranks on the one device, cut by the
/// model's own lines, each with its part of both stores.
///
/// # Errors
/// Other numbers of pages than [`PAGES`] or of requests than [`REQUESTS`], and the builder's own
/// word: an operator for which `catalog` has no kernel is refused by its name.
pub fn plans_that_choose(
    choice: HeadChoice,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    // The arrays of a program have the pool's own size, and nothing before the first launch would
    // tell another one.
    if at.pages != PAGES {
        return Err(format!(
            "{:?} pages: the programs of this target are made for stores of {PAGES:?} pages and take no other; leave --pages out, and give the pages that the steps under way leave: {}",
            at.pages,
            kept_by_steps()
        ));
    }
    if at.slots != REQUESTS {
        return Err(format!(
            "tables of pages with {} lists: the programs of this target are made for {REQUESTS} requests and take no other",
            at.slots
        ));
    }
    // Two arrays of this device share no storage, and it has no graphs. The first rank alone
    // chooses the tokens, by the program of all, and each rank gets them in the next step.
    let cut = Parallelism::of(&[PARTS], &HALVES)
        .on_whole_arrays()
        .on_one_device(&[], &[]);
    plans_on_gpus(model, &cut, &catalog_without(catalog, choice.other()), at)
        .map_err(|e| format!("plan builder: {e:?}"))
}

/// **The plans that the target is to run**: those of [`plans`] with the units of a step merged into
/// one, by the programs of the mesh's table. Where the merge ends a unit before the step is over,
/// the table is asked for each piece.
///
/// # Errors
/// Those of [`plans`], and a merged unit for which the table has no program.
pub fn served_plans(
    _: ConfigReader,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    merged(plans(model, catalog, at)?, &|_| Merging::WholeStep)
}

/// `all` with neighbouring units merged as far as `far` says, by the programs of the mesh's table.
pub(crate) fn merged(all: Plans, far: &dyn Fn(&PlanRole) -> Merging) -> Result<Plans, String> {
    let program_of =
        |unit: &JoinOriginWire, buffers| digest_for(KIND.target(), &question_of(unit, buffers)?);
    in_programs(all, far, &program_of).map_err(|e| match e {
        NoPrograms::Unknown { plan, unit, parts } => format!(
            "the mesh's table has no program for unit {unit} of plan {plan}, which does the work of {parts} kernels"
        ),
        NoPrograms::Place(why) => format!("the merge of units: {why:?}"),
    })
}
