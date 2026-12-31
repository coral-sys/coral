//! The homes of a deployment for tests: on the GPUs the engine's own placement
//! (`place_allocation_ranges`), and on the host rows one home for each allocation of each plan.
use coral_runtime_execution::session::homes::kept::Ragged;
use coral_runtime_execution::session::homes::pools::{check_pools, PoolRefused};
use coral_runtime_execution::session::homes::{AllocationRange, AllocationRangeKind};
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_plan_ir::data::{DeploymentData, PlanData, VarData};
use coral_plan_dataflow::kept_cache_writes::caches_of;
use std::collections::BTreeMap;

/// Row `p`, entry `a` is the home number of allocation `a` of plan `p`: the GPUs' homes first,
/// numbered as `place_allocation_ranges` does. On a host row each plan has homes of its own: a
/// weight's file and another plan's staging slot may have one number and size.
///
/// # Panics
/// An allocation of `d` has no size.
#[allow(clippy::panic, reason = "a test helper fails the test loudly")]
pub fn shared_allocation_ranges(d: &DeploymentData) -> Ragged<usize> {
    let (homes, of) =
        place_allocation_ranges(d).unwrap_or_else(|why| panic!("the homes on the GPUs: {why:?}"));
    let mut next = homes.len()..;
    // A number past the last home: the allocation is on a host row.
    let mut home = |h: &usize| {
        if *h < homes.len() {
            Some(*h)
        } else {
            next.next()
        }
    };
    of.iter()
        .map(|row| row.iter().filter_map(&mut home).collect::<Vec<_>>())
        .collect()
}

/// The number of homes of a session that has those that `of` names and no other.
pub fn homes_named(of: &Ragged<usize>) -> usize {
    of.items().iter().max().map_or(0, |h| h + 1)
}

/// The allocation of plan `p` on row `device` that the most buffers lie in: in a serving plan, what
/// the values of a record share.
pub fn storage(p: &PlanData, device: u64) -> Option<usize> {
    let held = |a: &usize| {
        p.frame
            .buffers
            .iter()
            .filter(|b| b.alloc == *a as u64)
            .count()
    };
    (0..p.frame.allocs.len())
        .filter(|a| p.frame.allocs[*a].device == device)
        .max_by_key(held)
}

/// The homes of [`shared_allocation_ranges`], end to end from 4096 on, each as large as its largest
/// allocation at the parameters' least values.
///
/// # Panics
/// `of` has not one row for each plan of `d`.
pub fn allocation_range_list(d: &DeploymentData, of: &Ragged<usize>) -> Vec<AllocationRange> {
    assert_eq!(
        of.rows(),
        d.plans.len(),
        "the homes table has one row for each plan"
    );
    let mut list: BTreeMap<usize, AllocationRange> = BTreeMap::new();
    for (plan, homes) in d.plans.iter().zip(of.iter()) {
        let least = |v: &VarData| match v {
            VarData::Param(p) => plan.frame.params[p.0 as usize].0,
            _ => 0,
        };
        for (x, h) in plan.frame.allocs.iter().zip(homes) {
            let size: i64 = x
                .tiles
                .iter()
                .map(|t| t.constant + t.terms.iter().map(|(k, v)| k * least(v)).sum::<i64>())
                .sum();
            // A size below 0 gives an empty home, which the check at open refuses.
            let size = u64::try_from(size).unwrap_or(0);
            let home = list.entry(*h).or_insert(AllocationRange {
                device: x.device,
                first: 0,
                size,
                kind: AllocationRangeKind::Memory,
            });
            home.size = home.size.max(size);
        }
    }
    let mut list: Vec<AllocationRange> = list.into_values().collect();
    let mut end = 4096;
    for h in &mut list {
        h.first = end;
        end += h.size.next_multiple_of(256);
    }
    list
}

/// The number of kept caches of `d`, each checked with a store of `units` units (`check_pools`),
/// and the first refusal.
///
/// # Panics
/// An entry fact of `d` finds its rows by a table and has not the paged form.
#[allow(clippy::panic, reason = "a test helper fails the test loudly")]
pub fn pools_checked(d: &DeploymentData, units: u32) -> (usize, Result<(), PoolRefused>) {
    let Ok(caches) = caches_of(d, &mut 0) else {
        panic!("every paged fact has the paged form")
    };
    let ps: Vec<_> = caches.into_iter().map(|c| (c, units)).collect();
    (ps.len(), check_pools(d, &ps))
}
