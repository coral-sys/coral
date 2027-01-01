//! **The plans of V4 on the mesh**, and the step sizes that they have.
use crate::{whole_for_a_choice, LINES, PAGES, PARTS, REQUESTS};
use coral_kernel_tpu::catalog::catalog_ranks_v4;
use coral_kernel_tpu::programs::{digest_for, question_of};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::{BatchBucketWire, KernelCatalogWire};
use coral_plan_schema::origin::JoinOriginWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::merge::{in_programs, Merging, NoPrograms};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::Plans;
use coral_server_device_tpu::MeshKind;

/// The kind of the mesh's chips: its programs are compiled for no other.
pub const KIND: MeshKind = MeshKind::V6e;

/// The step sizes: a token of each request, and 1,024 rows of answers and of prompts in pieces. A
/// step costs its whole size however few rows it has. The larger one reads a request's pages once
/// for a run of its rows; how many runs a step may have, the lengths of the plan's own tables say,
/// and the batcher asks the session for them.
pub const STEP_SIZES: &[BatchBucketWire] = &[of(32), of(1_024)];

/// A step of `tokens` rows for all requests.
const fn of(tokens: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests: REQUESTS,
        tokens,
    }
}

/// The kernels of the mesh for V4: the contracts over all eight chips, for the two step sizes. A
/// merged unit of them runs as one of the target's three built programs (`src/pins_v6e.rs`).
#[must_use]
pub fn catalog() -> KernelCatalogWire {
    catalog_ranks_v4(STEP_SIZES)
}

/// **How the chips share the plans**: eight ranks on the one device, cut by the model's own lines,
/// where `whole` ([`whole_for_a_choice`]) is computed whole on each. Two arrays of this device
/// share no storage, and it has no graphs.
#[must_use]
pub const fn shared_by(whole: &[NodeIxWire]) -> Parallelism<'_> {
    Parallelism::of(&[PARTS], LINES)
        .on_whole_arrays()
        .on_one_device(whole, &[])
}

/// **Its plans with a unit an operator**, from which [`served_plans`] starts: eight ranks on the
/// one device, cut by the model's own lines, each with every page.
///
/// # Errors
/// Other numbers of pages than [`PAGES`] or of requests than [`REQUESTS`], and the builder's own
/// word: an operator for which `catalog` has no kernel is refused by its name.
pub fn plans(
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    // The arrays of a program have the store's own size, and nothing before the first launch would
    // tell another one.
    if at.pages != PAGES {
        return Err(format!(
            "{:?} pages: the programs of this target are made for stores of {PAGES:?} pages and take no other; leave --pages and --window-kept-pages out",
            at.pages
        ));
    }
    if at.slots != REQUESTS {
        return Err(format!(
            "tables of pages with {} lists: the programs of this target are made for {REQUESTS} requests and take no other",
            at.slots
        ));
    }
    let whole = whole_for_a_choice(&model.graph);
    plans_on_gpus(model, &shared_by(&whole), catalog, at)
        .map_err(|e| format!("plan builder: {e:?}"))
}

/// **The plans that the target is to run**: those of [`plans`] with the units of a step merged as
/// far as they go, by the programs of the mesh's table. Where the merge ends a unit before the step
/// is over, the table is asked for each piece.
///
/// # Errors
/// Those of [`plans`], and a merged unit for which the table has no program.
pub fn served_plans(
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    let program_of =
        |unit: &JoinOriginWire, buffers| digest_for(KIND.target(), &question_of(unit, buffers)?);
    in_programs(plans(model, catalog, at)?, &|_| Merging::WholeStep, &program_of).map_err(|e| match e {
        NoPrograms::Unknown { plan, unit, parts } => format!(
            "the mesh's table has no program for unit {unit} of plan {plan}, which does the work of {parts} kernels"
        ),
        NoPrograms::Place(why) => format!("the merge of units: {why:?}"),
    })
}
