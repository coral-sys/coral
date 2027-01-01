//! **Two plans for each step size**, one for any request and behind it its twin for steps in which
//! nobody draws, where a catalog has two kernels that choose the token ([`with_twins`],
//! [`without`]). It names no kernel: whoever calls says which entries are left out.
use crate::plan::{PlanRole, Plans};
use coral_plan_schema::ids::ContractIxWire;
use coral_plan_schema::kernel::{KernelCatalogWire, KernelEntryWire};

/// `catalog` where no entry for which `left_out` holds offers a step size: two entries for the same
/// operators would leave the planner to take one by its place. Each entry keeps its own place, by
/// which a plan names its kernel.
#[must_use]
pub fn without(
    catalog: &KernelCatalogWire,
    left_out: impl Fn(&KernelEntryWire) -> bool,
) -> KernelCatalogWire {
    let mut left = catalog.clone();
    for e in left.entries.iter_mut().filter(|e| left_out(e)) {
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
