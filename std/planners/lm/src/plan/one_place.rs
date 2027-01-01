//! **A plan that leaves its rows in a store of ONE place**, as a picture's encoder does for a card
//! that keeps one picture (plain Rust, no proof).
//!
//! A launch of a TPU's program hands over no number, and an array begins at a fixed byte. So the
//! launch points at the store's first byte, where the planner has the place as a parameter. With
//! one place the parameter has the one value 0, and it stays in the contract's views and in the
//! plan's exit fact: a start reads the number of places from it. The kernel that declares such a
//! contract is another than the one that a catalog offers, since the planner moves the buffer by
//! the parameter itself, so it is put in here. The start holds the contract whole against its
//! declaration.
use coral_plan_schema::contract_form::at_the_first_place;
use coral_plan_schema::data::{AssertWire, ContractWire, LinearWire, SrcWire, VarWire};
use coral_plan_schema::declared::DeclaredWire;
use coral_plan_schema::ids::ParamIxWire;
use crate::plan::Plans;
use std::collections::BTreeSet;

/// A table of kernels, as a start asks it: a kernel's name, its row and its sizes.
pub type Declares<'a> = &'a dyn Fn(&str, u64, &[i64]) -> Option<DeclaredWire>;

/// Lets the launch of plan `at` of `plans` that leaves its rows in a store of one place point at
/// that place, by the kernel that declares it so. `kernels`: the one that the planner took, and the
/// one whose views have the place, both in the table `declares`.
///
/// # Errors
/// Not one launch alone points at a place by a parameter, the parameter has another value than 0,
/// or the kernel of that launch is another than the first of `kernels`.
pub fn point_at_the_one_place(
    plans: &mut Plans,
    at: usize,
    kernels: [&str; 2],
    declares: Declares<'_>,
) -> Result<(), String> {
    let plan = plans.deployment.plans.get(at).ok_or("no such plan")?;
    let units: BTreeSet<usize> = plan.units.iter().map(|u| u.contract.0 as usize).collect();
    let mut by: BTreeSet<VarWire> = BTreeSet::new();
    let mut changed = vec![];
    for c in units {
        let own = at_the_first_place(&mut plans.deployment.contracts[c]);
        if !own.is_empty() {
            changed.push(c);
        }
        by.extend(own);
    }
    let ranges = &plans.deployment.plans[at].frame.params;
    let by: Vec<VarWire> = by.into_iter().collect();
    match (&changed[..], &by[..]) {
        ([c], [VarWire::Param(p)]) if ranges.get(p.0 as usize) == Some(&(0, 0)) => {
            declare_the_place(plans, at, (*c, *p), kernels, declares)
        }
        _ => Err(format!(
            "the plan leaves its rows by {by:?} in {} launches: not at the one place of a store of one",
            changed.len()
        )),
    }
}

/// Contract `c`, whose views have the place `p` and whose launch has it no more, as the kernel
/// `kept` declares it: with the facts that it asks of the place, and an origin that says so.
/// Each of these facts holds at every number that the plan allows the place, and the unit says so.
fn declare_the_place(
    plans: &mut Plans,
    at: usize,
    (c, p): (usize, ParamIxWire),
    [taken, kept]: [&str; 2],
    declares: Declares<'_>,
) -> Result<(), String> {
    let origin = plans.origins[c].as_mut().ok_or("no origin")?;
    if origin.name != taken || origin.params.len() != 1 {
        return Err(format!(
            "the rows are left by {}, not by {taken}",
            origin.name
        ));
    }
    let of = |name| {
        let of = declares(name, origin.variant, &origin.sizes);
        of.ok_or_else(|| format!("{name} is not declared"))
    };
    let (was, now) = (of(taken)?.contract, of(kept)?.contract);
    let to = [origin.params[0], p];
    let asked = ask_the_place(&mut plans.deployment.contracts[c], &was, now, to)
        .ok_or_else(|| format!("{kept} asks not what {taken} asks and the place besides"))?;
    let units = &mut plans.deployment.plans[at].units;
    for unit in units.iter_mut().filter(|u| u.contract.0 as usize == c) {
        let [of] = &mut unit.int_srcs[..] else {
            return Err("the unit has another number of events".into());
        };
        for i in &asked {
            of.srcs.insert(*i, SrcWire::Args);
        }
    }
    origin.name = kept.into();
    origin.params = to.to_vec();
    // The place is in the declared views now, not in where the buffers begin.
    for place in &mut origin.places {
        place.offset.terms.clear();
    }
    Ok(())
}

/// Puts the facts that `now` has beyond `was` into `c`, at their places in its lists, with the
/// plan's parameters `to` for the declared ones. Gives their places; `None` where `now` does not
/// ask all that `was` asks, or another fact than one of parameters.
fn ask_the_place(
    c: &mut ContractWire,
    was: &ContractWire,
    now: ContractWire,
    to: [ParamIxWire; 2],
) -> Option<Vec<usize>> {
    if [c.events.len(), was.events.len(), now.events.len()] != [1; 3] {
        return None;
    }
    let old = &was.events[0].int_pre;
    let (mut seen, mut asked) = (0, vec![]);
    for (i, fact) in now.events.into_iter().flat_map(|e| e.int_pre).enumerate() {
        if old.get(seen) == Some(&fact) {
            seen += 1;
            continue;
        }
        let fact = of_the_plan(fact, to)?;
        if i > c.events[0].int_pre.len() {
            return None;
        }
        c.events[0].int_pre.insert(i, fact);
        asked.push(i);
    }
    (seen == old.len()).then_some(asked)
}

/// `fact`, which is of parameters alone, with the plan's in the place of the declared ones.
fn of_the_plan(mut fact: AssertWire, to: [ParamIxWire; 2]) -> Option<AssertWire> {
    let AssertWire::AllHold {
        rank: 0,
        bounds,
        guards,
        conclusion,
    } = &mut fact
    else {
        return None;
    };
    if !bounds.is_empty() || !guards.is_empty() || !conclusion.words.is_empty() {
        return None;
    }
    let of: &mut LinearWire = &mut conclusion.linear;
    for (_, v) in &mut of.terms {
        let VarWire::Param(p) = v else { return None };
        *p = *to.get(p.0 as usize)?;
    }
    Some(fact)
}
