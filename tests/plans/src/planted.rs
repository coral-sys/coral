//! Faults planted into a plan's data, for tests that ask which rule of the plan check refuses each.
//! A fault changes a copy of right plans.
use crate::h100_files::{kernels_of, products_of};
use crate::read::ReadPlans;
use coral_backend_gpu::backend::marks::asked_of;
use coral_kernel_h100::launch_digests::LAUNCH_DIGESTS;
use coral_plan_ir::data::{AssertData, DeploymentData, SrcData, VarData};
use coral_plan_ir::model::ModelData;
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::verify::verify_plan;

/// The digest of the launches of the H100's kernel `entry`, if the card's library has it.
fn digest(entry: &str) -> Option<Vec<u8>> {
    let hex = LAUNCH_DIGESTS.iter().find(|d| d.0 == entry)?.1;
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok())
        .collect()
}

/// The event of contract `c` that launches `entry`.
#[must_use]
pub fn launched(d: &DeploymentData, c: usize, entry: &str) -> Option<usize> {
    let of = digest(entry)?;
    let events = &d.contracts.get(c)?.events;
    events
        .iter()
        .position(|e| e.launches.iter().any(|l| l.digest == of))
}

/// The units of plan `q` that launch `entry`, each with its contract.
#[must_use]
pub fn units_with(d: &DeploymentData, q: usize, entry: &str) -> Vec<(usize, usize)> {
    let units = d.plans.get(q).map_or(&[][..], |p| &p.units);
    let numbered = units.iter().map(|u| u.contract.0 as usize).enumerate();
    numbered
        .filter(|(_, c)| launched(d, *c, entry).is_some())
        .collect()
}

/// Takes event `e` out of contract `c`: who ran behind it runs behind those that it ran behind, and
/// no unit names it any more. A fact that was its own is said by nobody.
pub fn leave_out(d: &mut DeploymentData, c: usize, e: usize) {
    let events = &mut d.contracts[c].events;
    let before = events.remove(e).preds;
    for behind in events.iter_mut() {
        if behind.preds.contains(&(e as u64)) {
            behind.preds.retain(|p| *p as usize != e);
            behind.preds.extend(&before);
            behind.preds.sort_unstable();
            behind.preds.dedup();
        }
        let later = behind.preds.iter_mut().filter(|p| **p as usize > e);
        later.for_each(|p| *p -= 1);
    }
    for plan in &mut d.plans {
        let runs: Vec<bool> = plan
            .units
            .iter()
            .map(|u| u.contract.0 as usize == c)
            .collect();
        for (unit, _) in plan.units.iter_mut().zip(&runs).filter(|(_, is)| **is) {
            unit.int_srcs.remove(e);
        }
        let all = plan.units.iter_mut().flat_map(|u| &mut u.int_srcs);
        for src in all.flat_map(|x| &mut x.srcs).chain(&mut plan.exit_srcs) {
            if let SrcData::Post { unit, event, .. } = src {
                if runs[*unit as usize] && *event as usize > e {
                    *event -= 1;
                }
            }
        }
    }
}

/// Has event `behind` of contract `c` no longer wait for event `first`.
pub fn does_not_wait(d: &mut DeploymentData, c: usize, behind: usize, first: usize) {
    d.contracts[c].events[behind]
        .preds
        .retain(|p| *p as usize != first);
}

/// Every unit of contract `c` runs `other`.
pub fn each_unit_runs(d: &mut DeploymentData, c: usize, other: usize) {
    let units = d.plans.iter_mut().flat_map(|p| &mut p.units);
    units
        .filter(|u| u.contract.0 as usize == c)
        .for_each(|u| u.contract.0 = other as u64);
}

/// `d` with plan `q` alone. Its contracts keep their numbers.
#[must_use]
pub fn alone(d: &DeploymentData, q: usize) -> DeploymentData {
    DeploymentData {
        plans: vec![d.plans[q].clone()],
        ..d.clone()
    }
}

/// What the plan check says of `d`: the rule that refuses it and its cause. Whose kernels the units
/// run is not asked here, so what refuses a changed contract is a rule of the plan and not that
/// nobody declares it.
///
/// # Errors
/// The plan check refuses in a form that names no rule.
pub fn said<L: ServedLibrary>(
    model: &ModelData,
    d: &DeploymentData,
) -> Result<Option<(Rule, &'static str)>, String> {
    match verify_plan::<L>(model, d).err() {
        None => Ok(None),
        Some(Refusal::Failed { rule, cause, .. }) => Ok(Some((rule, cause))),
        Some(other) => Err(format!("{other:?}")),
    }
}

/// A fault: its name, the change of the plans, the rule that refuses it and words of the cause.
pub type PlanFault<'a> = (&'a str, &'a dyn Fn(&mut DeploymentData), Rule, &'a str);

/// Asks plan `q` of `plans` as it is, which has to be taken, and with each of `faults`, which its
/// own rule has to refuse in its own words. Tells every one that went otherwise.
///
/// # Errors
/// One line for each answer that is not the one it has to be.
pub fn each_is_refused<L: ServedLibrary>(
    model: &ModelData,
    plans: &ReadPlans,
    q: usize,
    faults: &[PlanFault<'_>],
) -> Result<(), String> {
    let whole = &plans.deployment;
    let mut wrong = vec![];
    if let Some(why) = said::<L>(model, &alone(whole, q))? {
        wrong.push(format!("plan {q}, the right plan: {why:?}"));
    }
    for (name, plant, rule, cause) in faults {
        let mut d = alone(whole, q);
        plant(&mut d);
        let got = said::<L>(model, &d)?;
        if !got.is_some_and(|(r, why)| r == *rule && why.contains(cause)) {
            wrong.push(format!(
                "plan {q}, {name}: {got:?}, and not {rule:?} {cause:?}"
            ));
        }
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(wrong.join("\n"))
    }
}

/// The shared memory of an H100's block, in bytes, and the most blocks of a cluster.
const MOST_SHARED: u32 = 232_448;
const MOST_TOGETHER: u32 = 8;

/// Asks startup for the files of `d`'s kernels, which it has to take; and once more without that of
/// each of `entries`, which it has to refuse for that reason.
///
/// # Errors
/// What was answered otherwise.
pub fn startup_asks_for(d: &DeploymentData, entries: &[&str]) -> Result<(), String> {
    let (kernels, products) = (kernels_of(d)?, products_of(d)?);
    asked_of(&kernels, &products, d, MOST_SHARED, MOST_TOGETHER)?;
    for entry in entries {
        let name = format!("{entry}.manifest");
        let mut less = kernels.clone();
        less.retain(|k| k.manifest != name);
        if less.len() + 1 != kernels.len() {
            return Err(format!("no plan launches {entry}, once"));
        }
        match asked_of(&less, &products, d, MOST_SHARED, MOST_TOGETHER) {
            Err(why) if why.contains("no file that was opened has the code of a launch") => {}
            other => return Err(format!("without {entry}: {other:?}")),
        }
    }
    Ok(())
}

/// A fault in the fact that a store into the page pool asks of its slots: that no slot which a live
/// row writes holds an old position of a request of the step.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SlotFault {
    /// The old positions are looked up in another table than the pages': the one of the lengths,
    /// which the fact's own guard reads.
    OtherTable,
    /// They are looked up in the page table, a request's pages from the back: words that are all in
    /// the table, and are not its old pages.
    OtherPages,
    /// The old positions are the first request's alone.
    FirstRequest,
}

/// Whether the fact is that one: the slots in use, against the places that three numbers count,
/// request, page and row.
#[must_use]
pub fn says_slots_are_free(a: &AssertData) -> bool {
    matches!(a, AssertData::Apart { left, right } if left.guards.len() == 1 && left.rank == 1 && right.rank == 3)
}

/// Puts `fault` into the fact, if it is that one. Says whether it did.
pub fn wrong_slots(a: &mut AssertData, fault: SlotFault) -> bool {
    if !says_slots_are_free(a) {
        return false;
    }
    let AssertData::Apart { right, .. } = a else {
        return false;
    };
    match fault {
        SlotFault::OtherTable => {
            let lengths = right.guards.iter().find_map(|g| g.words.first());
            let (Some((_, of)), Some((_, page))) = (lengths, right.value.words.first_mut()) else {
                return false;
            };
            let was = (page.buffer.0, page.index.constant);
            (page.buffer, page.index.constant) = (of.buffer, of.index.constant);
            was != (page.buffer.0, page.index.constant)
        }
        SlotFault::OtherPages => {
            let pages = right.bounds[1].constant;
            let Some((_, page)) = right.value.words.first_mut() else {
                return false;
            };
            // `row * pages + page` is `row * pages + pages - 1 - page` now.
            let by_page = |t: &&mut (i64, VarData)| matches!(t.1, VarData::Dim(1));
            let Some(term) = page.index.terms.iter_mut().find(by_page) else {
                return false;
            };
            let was = std::mem::replace(&mut term.0, -1);
            page.index.constant += pages - 1;
            was == 1 && pages > 1
        }
        SlotFault::FirstRequest => {
            right.bounds[0].terms.clear();
            right.bounds[0].constant = 1;
            true
        }
    }
}
