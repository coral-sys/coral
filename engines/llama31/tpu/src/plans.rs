//! **Llama's plans on the mesh**, for each target of this crate ([`Form`]).
use crate::forms::Form;
use coral_kernel_tpu::catalog::{head_choice_v6e, HeadChoice};
use coral_kernel_tpu::programs::{digest_for, question_of};
use coral_model_llama31::tp2::HALVES;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::ids::ContractIxWire;
use coral_plan_schema::kernel::{KernelCatalogWire, KernelEntryWire};
use coral_plan_schema::origin::JoinOriginWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::merge::in_programs;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::{PlanRole, Plans};

/// The ranks of the plan: the chips of the mesh.
pub const PARTS: usize = 8;

/// Its plans with a program an operator, from which [`served_plans`] starts: eight ranks on the one
/// device, cut by the model's own lines.
///
/// # Errors
/// Another number of pages or of requests than the programs are made for, and the builder's own
/// word.
pub fn plans<F: Form>(
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    // The arrays of a program have the pool's own size, and nothing before the first launch would
    // tell another one.
    if at.pages != [F::PAGES] {
        return Err(format!(
            "{:?} pages: the programs of this target are made for a pool of {} pages and take no other; leave --pages out",
            at.pages,
            F::PAGES
        ));
    }
    if at.slots != F::REQUESTS {
        return Err(format!(
            "a block table of {} lists: the programs of this target are made for {} requests and take no other",
            at.slots,
            F::REQUESTS
        ));
    }
    // Two arrays of this device share no storage, and it has no graphs.
    let cut = Parallelism::of(&[PARTS], &HALVES).on_whole_arrays();
    let cut = if F::FED {
        cut.on_one_device(&[], &[])
    } else {
        cut
    };
    plans_on_gpus(model, &cut, catalog, at).map_err(|e| format!("plan builder: {e:?}"))
}

/// The digest of the program for a merged unit, in a plan of so many buffers.
pub type ProgramOf<'a> = &'a dyn Fn(&JoinOriginWire, u64) -> Option<[u8; 32]>;

/// The program that the table of the target's chips has for a merged unit, if it has one.
pub(crate) fn program_of<F: Form>(unit: &JoinOriginWire, buffers: u64) -> Option<[u8; 32]> {
    digest_for(F::KIND.target(), &question_of(unit, buffers)?)
}

/// **The plans that the target runs**: `merged_plans` with the programs of the mesh's table.
///
/// # Errors
/// Those of [`plans`], and a merged unit for which the table has no program.
pub fn served_plans<F: Form>(
    _: ConfigReader,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    merged_plans::<F>(model, catalog, at, &program_of::<F>)
}

/// [`plans`] with neighbouring units merged, each plan as far as the target says
/// ([`Form::merging`]).
///
/// # Errors
/// Those of [`plans`], and a merged unit for which `program_of` has no program.
pub fn merged_plans<F: Form>(
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
    program_of: ProgramOf<'_>,
) -> Result<Plans, String> {
    let plans = if F::GREEDY_TWINS {
        let sampled = plans::<F>(model, &without(catalog, HeadChoice::Greedy), at)?;
        let greedy = plans::<F>(model, &without(catalog, HeadChoice::Sampled), at)?;
        with_twins(sampled, greedy)?
    } else {
        plans::<F>(model, catalog, at)?
    };
    in_programs(plans, &F::merging, program_of).map_err(|e| format!("the merge of units: {e:?}"))
}

/// `catalog` where no entry that chooses tokens as `choice` offers a step size: two entries for the
/// same operators would leave the planner to take one by its place. Each entry keeps its own
/// place, by which a plan names its kernel.
#[must_use]
pub fn without(catalog: &KernelCatalogWire, choice: HeadChoice) -> KernelCatalogWire {
    let mut left = catalog.clone();
    let its = |e: &&mut KernelEntryWire| head_choice_v6e(e) == Some(choice);
    for e in left.entries.iter_mut().filter(its) {
        e.covers.buckets.clear();
    }
    left
}

/// **`sampled`, and behind them the serving plans of `greedy`**, each the twin of the plan of its
/// size: it takes the same batches, has the same stores, picks and tables, and asks that nobody
/// draws. What the two have in common, down to the contract, is there once.
///
/// # Errors
/// The two are not plans of one model in one place: their stores or what outlives a step differ.
pub fn with_twins(mut sampled: Plans, greedy: Plans) -> Result<Plans, String> {
    let same = sampled.stores == greedy.stores
        && sampled.store_of == greedy.store_of
        && sampled.regions == greedy.regions
        && sampled.deployment.plans.len() == greedy.deployment.plans.len();
    if !same {
        return Err("the greedy plans have other stores than the others".into());
    }
    let mut now: Vec<Option<ContractIxWire>> = vec![None; greedy.deployment.contracts.len()];
    for (mut plan, out) in greedy.deployment.plans.into_iter().zip(greedy.plans) {
        if !matches!(out.role, PlanRole::Serving(_)) {
            continue;
        }
        for unit in &mut plan.units {
            let at = unit.contract.0 as usize;
            let to = now[at].unwrap_or_else(|| {
                let (own, origin) = (&greedy.deployment.contracts[at], &greedy.origins[at]);
                let all = sampled.deployment.contracts.iter().zip(&sampled.origins);
                let there = all.enumerate().find(|(_, x)| *x == (own, origin));
                let to = there.map_or(sampled.origins.len(), |(i, _)| i);
                if to == sampled.origins.len() {
                    sampled.deployment.contracts.push(own.clone());
                    sampled.origins.push(origin.clone());
                }
                ContractIxWire(to as u64)
            });
            now[at] = Some(to);
            unit.contract = to;
        }
        sampled.deployment.plans.push(plan);
        sampled.plans.push(out);
    }
    Ok(sampled)
}
