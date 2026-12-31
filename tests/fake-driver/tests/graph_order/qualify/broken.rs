//! **Broken kernels after the right ones, in one start** (`BROKEN`): the weights of a large model
//! go in once. When the right kernels of the run's one step were asked and their logs are on the
//! disk, the step's units run once more in their order, and at the first unit of each contract that
//! launches the right kernel of a broken one, that one stands in its place and the checks of the
//! command, or the one that it names, are asked. Each has to be refused by one of them.
use super::decide::{refused, Answer, Check, Try, CHECKS};
use super::{answered, Around, R};
use crate::engine::planted::load_all;
use crate::engine::ranges::{joined, Span};
use crate::engine::unit::Unit;
use crate::engine::{Bytes, Engine, Setting};
use crate::gpu;
use crate::shared::Handle;
use coral_plan_ir::data::DeploymentData;
use std::collections::{BTreeMap, BTreeSet};

/// Whether the command names any.
pub fn asked() -> bool {
    std::env::var_os("BROKEN").is_some()
}

/// What the checks answered, and why one broke off.
type Said = (Vec<(Check, Answer)>, Option<String>);

/// The answers of the checks `asked` for the unit `u`. After each, `kept` goes back.
fn asked_of(
    e: &mut Engine<'_, '_>,
    at: &Setting,
    u: &Unit,
    around: &Around,
    asked: &[Check],
    kept: &[Bytes],
) -> R<Said> {
    let (mut answers, mut ended) = (vec![], None);
    for &check in asked {
        match answered(check, e, at, u, around) {
            Ok(a) => answers.push((check, a)),
            // It may have left what the check cannot go on with. That is said, and is no refusal.
            Err(why) => ended = Some(format!("{check:?} broke off: {why}")),
        }
        e.put(kept)?;
    }
    Ok((answers, ended))
}

/// **Asks each of them**, and says which nothing refused, or which no unit of the step launches.
/// `right` gives what was said of a contract of the plan with its right kernels: a check that was
/// not whole there has shown nothing ([`refused`]). `asked` has the places of the units that the
/// run asks ([`super::decide::asked_units`]): a broken kernel stands at one of those alone, since
/// of the others nothing is there to judge by.
#[allow(
    clippy::too_many_arguments,
    reason = "one call, with what the walk of the step has"
)]
pub fn ask<'t>(
    e: &mut Engine<'_, '_>,
    (d, gpus): (&DeploymentData, &[Handle]),
    at: &mut Setting,
    (units, asked): (&[Unit], &BTreeMap<usize, usize>),
    around: &mut Around,
    storage: &[Span],
    checks: &[Check],
    right: &dyn Fn(usize) -> Option<&'t Try>,
    tell: &mut dyn FnMut(String) -> R<()>,
) -> R<Vec<String>> {
    let mut left = load_all(gpus)?;
    let names: Vec<String> = left.iter().map(|b| b.entry.clone()).collect();
    let mut open: BTreeSet<String> = names.iter().cloned().collect();
    let (mut seen, mut passed) = (BTreeSet::new(), BTreeSet::new());
    // The right kernels' walk has run every unit. Each is to find again what it found then, and no
    // result of theirs in the place of one that a broken kernel does not write.
    e.fresh(at, units)?;
    for (place, u) in units.iter().enumerate() {
        e.ask(at, u)
            .map_err(|why| format!("unit {} is not run again: {why}", u.unit))?;
        let launches: Vec<&[u8]> = u
            .contract()
            .events
            .iter()
            .flat_map(|x| &x.launches)
            .map(|l| l.digest.as_slice())
            .collect();
        let here = left.iter().any(|b| launches.contains(&b.right.as_slice()));
        let in_turn;
        let u = if asked.contains_key(&place) && here {
            in_turn = around.in_its_turn(e, at, u)?;
            &in_turn
        } else {
            u
        };
        for i in 0..left.len() {
            let here = launches.contains(&left[i].right.as_slice());
            let contract = usize::try_from(d.plans[at.plan].units[u.unit].contract.0)
                .map_err(|e| e.to_string())?;
            if !here {
                continue;
            }
            if !asked.contains_key(&place) {
                passed.insert(left[i].entry.clone());
                continue;
            }
            seen.insert(left[i].entry.clone());
            let one = left.remove(i);
            let (entry, before) = (one.entry.clone(), one.calls());
            let own = |c: &Check| match &one.check {
                Some(name) => format!("{c:?}").to_lowercase() == *name,
                None => checks.contains(c),
            };
            let by_checks: Vec<Check> = CHECKS.into_iter().filter(own).collect();
            if by_checks.is_empty() {
                return Err(format!("BROKEN {entry}: no check is named {:?}", one.check));
            }
            tell(format!(
                "BROKEN {entry}: begins at unit {}, asked by {by_checks:?}",
                u.unit
            ))?;
            // The storage, and what a unit of the step may write beside it: pages, states and
            // tables.
            let kept = e.get(&joined([storage, &around.near].concat()))?;
            let start = std::time::Instant::now();
            e.stand(Some(one));
            let said = asked_of(e, at, u, around, &by_checks, &kept);
            // Whatever came of it, from here on the right one stands again.
            let one = e
                .stand(None)
                .ok_or("the broken kernel that stood is gone")?;
            let (answers, ended) = said?;
            let calls = one.calls() - before;
            left.insert(i, one);
            let (by, believed) = refused(right(contract), &answers);
            let took = start.elapsed().as_secs_f64();
            let word = match (gpu::KERNELS_RUN, calls, by.is_empty()) {
                (_, 0, _) => "NEVER LAUNCHED",
                (false, ..) => "NOT ASKED, no kernel runs on this GPU",
                (true, _, false) if !believed => {
                    "NOT SHOWN, that check was not whole on the right kernel"
                }
                (true, _, false) => "REFUSED",
                (true, _, true) => "NOT REFUSED",
            };
            if word == "REFUSED" {
                open.remove(&entry);
            }
            tell(format!(
                "BROKEN {entry}: {word}, unit {}, {calls} calls, {} faults, {took:.1} s",
                u.unit,
                by.len()
            ))?;
            for x in by.iter().take(6).chain(&ended) {
                tell(format!("BROKEN {entry}: by {x}"))?;
            }
            for (c, a) in &answers {
                if let Answer::NotAsked(why) = a {
                    tell(format!("BROKEN {entry}: {c:?} not asked: {why}"))?;
                }
            }
        }
        e.pass(at, u)?;
    }
    for x in names.iter().filter(|n| !seen.contains(*n)) {
        let why = if passed.contains(x) {
            "the contracts that launch its right kernel are not among those that the run asks"
        } else {
            "no unit of this step launches its right kernel"
        };
        tell(format!("BROKEN {x}: {why}"))?;
    }
    tell(format!(
        "BROKEN: {} of {} refused, left: {open:?}",
        names.len() - open.len(),
        names.len()
    ))?;
    // Without kernels each is open, and that says nothing.
    Ok(if gpu::KERNELS_RUN {
        open.into_iter().collect()
    } else {
        vec![]
    })
}
