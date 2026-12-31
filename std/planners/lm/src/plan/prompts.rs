//! **Whether a plan can take tokens of a request's input**, read from what the plan and its
//! contracts say about the recurrent states that requests keep. A plan takes none for either of two
//! reasons:
//! - A kernel needs the state of the step before from each request ([`needs_previous_state`]). A
//!   request's first tokens have none.
//! - The plan starts from a state and does not leave the one after a row's last step
//!   ([`leaves_the_last`]). It may keep only the states after the first steps, or leave the last
//!   one for some rows and say nothing about the others. An input with more tokens would then leave
//!   no state to continue from.
use super::draft_tokens::{state_slots_per_request, number, word};
use super::names::one_step_back;
use super::{BuildError, PlanOut, PlanRole};
use coral_plan_schema::data::{
    PINNED_DIM, AffineWire, AssertWire, ContractWire, LinearWire, PlanWire, TargetWire, UnitWire,
    VarWire, ViewWire,
};

/// The conclusion of the fact that `flag`, the number of values that a port finds, is at least 1:
/// `flag - 1 >= 0`.
fn at_least_one(flag: &AffineWire) -> AffineWire {
    let mut a = flag.clone();
    a.linear.constant -= 1;
    let of = |v: &mut VarWire| {
        if *v == VarWire::Dim(PINNED_DIM) {
            *v = VarWire::Dim(0);
        }
    };
    a.words
        .iter_mut()
        .flat_map(|(_, w)| &mut w.index.terms)
        .for_each(|(_, v)| of(v));
    a
}

/// Whether `unit` reads the recurrent state of the step before and its contract `c` needs one from
/// each request. That is so if the port finds one whatever the words in memory say, or if it goes
/// by a flag for each request and `c` requires that no flag is 0.
fn needs_previous_state(unit: &UnitWire, c: &ContractWire) -> bool {
    let flags = c
        .inputs
        .iter()
        .zip(&unit.binding.inputs)
        .filter(|(_, t)| one_step_back(t))
        .map(|(p, _)| &p.members);
    let mut flags = flags.filter(|f| f.linear.constant > 0 || !f.words.is_empty());
    flags.any(|f| {
        let asked = at_least_one(f);
        let says = |a: &AssertWire| {
            matches!(a, AssertWire::AllHold { rank: 1, guards, conclusion, .. } if guards.is_empty() && *conclusion == asked)
        };
        f.words.is_empty() || c.events.iter().flat_map(|e| &e.int_pre).any(says)
    })
}

/// Whether `plan` leaves the state after the last step of every row, for the state that a plan
/// invocation finds as `found`, in `view`. A state named by its row alone belongs to rows of one
/// step, whose first step is also their last.
fn leaves_the_last(plan: &PlanWire, (view, found): (&ViewWire, &TargetWire)) -> bool {
    let Some(start) = word(found, 0) else {
        return true;
    };
    // The row's last step is the one before the next row's first. The plan invocation finds the
    // table in the host's block and leaves it in the device's, at the same place in the block.
    let next = LinearWire {
        constant: start.index.constant + 1,
        ..start.index.clone()
    };
    let every = plan.exit.iter().any(|a| match a {
        AssertWire::Stores { view, target } => {
            let own = target.node == found.node
                && target.group
                    == AffineWire {
                        linear: number(-2),
                        words: vec![],
                    };
            // A guard would leave some rows out.
            own && view.guards.is_empty()
                && word(target, -1).is_some_and(|w| (&w.index, &w.kind) == (&next, &start.kind))
        }
        _ => false,
    });
    every || state_slots_per_request(plan, (view, found)).is_some()
}

/// Whether input tokens may run in `plan`, whose units name contracts in `contracts`.
pub(super) fn takes_prompts(plan: &PlanWire, contracts: &[ContractWire]) -> bool {
    let wants = |u: &UnitWire| {
        contracts
            .get(u.contract.0 as usize)
            .is_some_and(|c| needs_previous_state(u, c))
    };
    let mut found = plan.entry.iter().filter_map(|a| match a {
        AssertWire::Stores { view, target } if one_step_back(target) => Some((view, target)),
        _ => None,
    });
    found.all(|t| leaves_the_last(plan, t)) && !plan.units.iter().any(wants)
}

/// Checks what `out` says about prompts against `plans` and `contracts`. Refused: a serving plan
/// that is said to take input tokens and does not, and a list of plans that is not as long as
/// `out`. A plan that is said to take none although it could costs time and nothing else.
pub fn check_prompts(
    plans: &[PlanWire],
    contracts: &[ContractWire],
    out: &[PlanOut],
) -> Result<(), BuildError> {
    if plans.len() != out.len() {
        return Err(BuildError::PlanCount {
            plans: plans.len(),
            out: out.len(),
        });
    }
    let wrong = |(p, o): (&PlanWire, &PlanOut)| {
        matches!(o.role, PlanRole::Serving(_)) && o.takes_prompts && !takes_prompts(p, contracts)
    };
    match plans.iter().zip(out).position(wrong) {
        Some(plan) => Err(BuildError::Prompts { plan }),
        None => Ok(()),
    }
}
