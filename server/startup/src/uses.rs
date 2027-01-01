//! **Whether what a plan builder says of its plans fits them** ([`check_uses`]), and what the start
//! reads off the plans instead of being told. Nothing proved rests on it: the plan verifier and the
//! session's own start judge the plans by their data.
use coral_plan_schema::data::{DeploymentWire, DeviceKindWire, LinearWire, PlanWire, VarWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::planned::{
    fact_buffers, BufferContent, PagedStore, PlanPurpose, PlanUse, PlanUses, StepLimits,
};
use coral_server_worker::wire::PlanLimits;
use std::collections::{BTreeMap, BTreeSet};

/// The value of `l`, whose only variables are frame parameters.
pub(crate) fn value(l: &LinearWire, params: &[i64]) -> i64 {
    let term = |(k, v): &(i64, VarWire)| match v {
        VarWire::Param(p) => k * params.get(p.0 as usize).copied().unwrap_or(0),
        _ => 0,
    };
    l.constant + l.terms.iter().map(term).sum::<i64>()
}

/// The device of a buffer and its bytes, at frame parameters `params`. `None`: the frame has no
/// such buffer.
pub(crate) fn buffer_bytes(p: &PlanWire, b: BufferIxWire, params: &[i64]) -> Option<(u64, u64)> {
    let b = p.frame.buffers.get(b.0 as usize)?;
    let alloc = p.frame.allocs.get(b.alloc as usize)?;
    let tiles = alloc
        .tiles
        .get(b.first as usize..b.first.checked_add(b.count)? as usize)?;
    let bytes = tiles.iter().map(|t| value(t, params) as u64).sum();
    Some((alloc.device, bytes))
}

/// The least value of each frame parameter of a plan.
pub(crate) fn least_params(p: &PlanWire) -> Vec<i64> {
    p.frame.params.iter().map(|(least, _)| *least).collect()
}

/// The buffers that the units of plan `q` write.
fn written(d: &DeploymentWire, q: usize) -> BTreeSet<u64> {
    let units = d.plans.get(q).into_iter().flat_map(|p| &p.units);
    units
        .filter_map(|u| d.contracts.get(u.contract.0 as usize))
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.writes)
        .flat_map(|v| &v.cells)
        .map(|c| c.buffer.0)
        .collect()
}

/// The plans that run between steps and write some buffer for which `is` holds, but for the load
/// plan, which fills everything once.
fn writers<'a>(
    d: &'a DeploymentWire,
    uses: &'a PlanUses,
    is: impl Fn(BufferContent) -> bool + 'a,
) -> impl Iterator<Item = usize> + 'a {
    let between = |(q, u): (usize, &PlanUse)| {
        (u.purpose == PlanPurpose::BetweenSteps && q as u64 != uses.load_plan).then_some(q)
    };
    let plans = uses.plans.iter().enumerate().filter_map(between);
    plans.filter(move |q| {
        let written = written(d, *q);
        uses.plans[*q]
            .buffers
            .iter()
            .any(|b| is(b.holds) && written.contains(&b.buffer.0))
    })
}

/// The plans that write the block table of store `s`, by their indices.
pub(crate) fn table_writers(d: &DeploymentWire, uses: &PlanUses, s: &PagedStore) -> Vec<u64> {
    writers(d, uses, |h| h == BufferContent::BlockTable(s.store))
        .map(|q| q as u64)
        .collect()
}

/// The bytes in host memory of one page or state of the store that `is` picks: those of the plan
/// that brings the fewest back. 0: no plan brings one back.
pub(crate) fn restored_bytes(
    d: &DeploymentWire,
    uses: &PlanUses,
    is: impl Fn(BufferContent) -> bool,
) -> u64 {
    let on_host = |q: usize| -> u64 {
        let (plan, buffers) = (&d.plans[q], &uses.plans[q].buffers);
        buffers
            .iter()
            .filter(|b| b.holds == BufferContent::HostCache)
            .filter_map(|b| buffer_bytes(plan, b.buffer, &[]))
            .map(|(_, bytes)| bytes)
            .sum()
    };
    writers(d, uses, is).map(on_host).min().unwrap_or(0)
}

/// The most requests and steps of plan `q`, for its line among the step plans. `None`: it runs
/// once, or between steps, launch by launch. A plan that runs after another has that one's size: it
/// may be a captured graph as that one is, so its replays are to be heard of too.
pub fn step_size(plans: &[PlanUse], q: usize) -> Option<(u64, u64)> {
    let of = |q: usize| match plans.get(q)?.purpose {
        PlanPurpose::Steps(l) | PlanPurpose::StepsWithAuxiliaryInput(l) => {
            Some((l.requests, l.steps))
        }
        _ => None,
    };
    match plans.get(q)?.purpose {
        PlanPurpose::RunsAfter(other) => of(usize::try_from(other).ok()?),
        _ => of(q),
    }
}

/// What the scheduler is told of a plan that runs steps, if `of` picks its kind.
fn limits_of(u: &PlanUse, auxiliary: bool) -> Option<PlanLimits> {
    let l = match u.purpose {
        PlanPurpose::Steps(l) if !auxiliary => l,
        PlanPurpose::StepsWithAuxiliaryInput(l) if auxiliary => l,
        _ => return None,
    };
    Some(PlanLimits {
        max_requests: l.requests,
        max_steps: l.steps,
        takes_silent_steps: l.takes_silent_steps,
        max_proposed_tokens: l.proposed_tokens,
        takes_prompts: l.takes_prompts,
        takes_answers: l.takes_answers,
    })
}

/// The batches that each plan takes; `None` for a plan that runs no step of a request, or steps
/// that read an auxiliary input.
pub fn sizes(uses: &PlanUses) -> Vec<Option<PlanLimits>> {
    uses.plans.iter().map(|u| limits_of(u, false)).collect()
}

/// **Each plan that has a greedy twin, and that twin**, for a target whose step plans come in
/// twins: two that take the very same batches, first the one that takes any request, behind it the
/// one for steps whose every token is the likeliest. Nothing in the plans' words says which is
/// which, so a target's test has to hold its order. With the two the wrong way round the session
/// refuses who draws, by what the greedy plan's contract asks of the settings, and no wrong token
/// comes of it. Steps that read an auxiliary input come in twins of their own.
///
/// # Errors
/// A plan of steps that is alone, or a third one, with the same limits.
pub(crate) fn greedy_twins(uses: &PlanUses) -> Result<Vec<(u32, u32)>, String> {
    let mut alike: Vec<((bool, StepLimits), Vec<u32>)> = vec![];
    for (q, u) in (0..).zip(&uses.plans) {
        let of = match u.purpose {
            PlanPurpose::Steps(l) => (false, l),
            PlanPurpose::StepsWithAuxiliaryInput(l) => (true, l),
            _ => continue,
        };
        match alike.iter_mut().find(|(had, _)| *had == of) {
            Some((_, plans)) => plans.push(q),
            None => alike.push((of, vec![q])),
        }
    }
    let twins = alike.into_iter().map(|((_, l), plans)| match plans[..] {
        [any, greedy] => Ok((any, greedy)),
        _ => Err(format!(
            "the target's plans come in twins, and there are {} for steps of {} requests and {} tokens: plans {plans:?}",
            plans.len(),
            l.requests,
            l.steps
        )),
    });
    twins.collect()
}

/// The same for the plans whose steps read an auxiliary input.
pub(crate) fn sizes_with_input(uses: &PlanUses) -> Vec<Option<PlanLimits>> {
    uses.plans.iter().map(|u| limits_of(u, true)).collect()
}

/// **Checks what a plan builder says of its plans against the plans.**
///
/// # Errors
/// - There is not one use for each plan, or a use names a buffer that its plan does not have.
/// - The load plan is not there, or is not one that runs between steps.
/// - A plan is to run after itself, after a plan that is not there, or after one that runs no
///   steps.
/// - The plans that run after another are not those that are said to propose.
/// - No plan writes a store's block table.
/// - A buffer holds pages or a block table of a store that no one counts, or the bytes of a store's
///   pages or of its table are not those of the buffers.
/// - An entry fact names a buffer of a GPU of which nothing is said, so the memory check would take
///   it for one that a plan invocation has for itself.
pub fn check_uses(d: &DeploymentWire, uses: &PlanUses) -> Result<(), String> {
    if d.plans.len() != uses.plans.len() {
        return Err(format!(
            "the builder made {} plans and says of {} what they are for",
            d.plans.len(),
            uses.plans.len()
        ));
    }
    let kind = |q: u64| Some(uses.plans.get(usize::try_from(q).ok()?)?.purpose);
    if kind(uses.load_plan) != Some(PlanPurpose::BetweenSteps) {
        return Err(format!(
            "plan {} is to load the weights, and is not a plan that runs between steps",
            uses.load_plan
        ));
    }
    for (q, u) in (0..).zip(&uses.plans) {
        let PlanPurpose::RunsAfter(other) = u.purpose else {
            continue;
        };
        if other == q {
            return Err(format!("plan {q} is to run after itself"));
        }
        if !matches!(kind(other), Some(PlanPurpose::Steps(_))) {
            return Err(format!(
                "plan {q} is to run after plan {other}, which is no plan that runs steps"
            ));
        }
    }
    check_drafts(uses)?;
    for (q, (p, u)) in d.plans.iter().zip(&uses.plans).enumerate() {
        check_buffers(d, uses, q, p, u)?;
    }
    for s in &uses.stores {
        if table_writers(d, uses, s).is_empty() {
            return Err(format!(
                "the builder made no plan that writes the block table \"{}\"",
                s.table
            ));
        }
    }
    Ok(())
}

/// Checks that the plans that propose are those that run after another.
fn check_drafts(uses: &PlanUses) -> Result<(), String> {
    let after: Vec<u64> = (0..)
        .zip(&uses.plans)
        .filter(|(_, u)| matches!(u.purpose, PlanPurpose::RunsAfter(_)))
        .map(|(q, _)| q)
        .collect();
    let drafts: Vec<u64> = uses.proposing.iter().flatten().map(|b| b.plan).collect();
    if uses.proposing.as_ref().is_some_and(Vec::is_empty) {
        return Err("the builder has plans that propose tokens, and names none".into());
    }
    if after != drafts {
        return Err(format!(
            "plans {after:?} run after another, and the builder says of plans {drafts:?} what they propose"
        ));
    }
    Ok(())
}

/// Checks the buffers of plan `q`.
fn check_buffers(
    d: &DeploymentWire,
    uses: &PlanUses,
    q: usize,
    p: &PlanWire,
    u: &PlanUse,
) -> Result<(), String> {
    let params = least_params(p);
    let on_gpu = |device: u64| {
        let row = d.devices.get(device as usize);
        row.is_some_and(|r| matches!(r.kind, DeviceKindWire::Device { .. }))
    };
    let store = |n: u64| uses.stores.iter().find(|s| s.store == n);
    let uncounted = |b: BufferIxWire, what: &str, n: u64| {
        format!(
            "buffer {} of plan {q} holds {what} of store {n}, which the builder does not count",
            b.0
        )
    };
    // The bytes of each store's pages on each GPU.
    let mut pages: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    for b in &u.buffers {
        let (device, bytes) = buffer_bytes(p, b.buffer, &params)
            .ok_or_else(|| format!("plan {q} has no buffer {}, {}", b.buffer.0, b.name))?;
        match b.holds {
            BufferContent::Pages(n) => {
                store(n).ok_or_else(|| uncounted(b.buffer, "pages", n))?;
                *pages.entry((n, device)).or_default() += bytes;
            }
            BufferContent::BlockTable(n) if on_gpu(device) => {
                let s = store(n).ok_or_else(|| uncounted(b.buffer, "the block table", n))?;
                if bytes != s.table_bytes {
                    return Err(format!(
                        "the block table \"{}\" has {} bytes by the builder's word, and {bytes} in plan {q}",
                        s.table, s.table_bytes
                    ));
                }
            }
            _ => {}
        }
    }
    for ((n, device), bytes) in pages {
        let said = store(n).map_or(0, |s| s.units.saturating_mul(s.unit_bytes));
        if bytes > said || bytes < said && matches!(u.purpose, PlanPurpose::Steps(_)) {
            return Err(format!(
                "the pages of store {n} have {said} bytes on a GPU by the builder's word, and {bytes} on device {device} in plan {q}"
            ));
        }
    }
    let said: BTreeSet<u64> = u.buffers.iter().map(|b| b.buffer.0).collect();
    if matches!(u.purpose, PlanPurpose::RunsAfter(_)) {
        return Ok(());
    }
    for b in p.entry.iter().flat_map(fact_buffers) {
        let (device, _) = buffer_bytes(p, b, &params).ok_or_else(|| {
            format!(
                "plan {q} finds something in buffer {} at its start, and the plan has no such buffer",
                b.0
            )
        })?;
        if on_gpu(device) && !said.contains(&b.0) {
            return Err(format!(
                "plan {q} finds something in buffer {} at its start, and the builder does not say what",
                b.0
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
