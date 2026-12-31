//! **The same three faults in a plan: the plan check refuses each.** A kernel says in its contract
//! whose state it reads, of which step, and where each number lies, and the check holds that
//! against the model's graph. Here each of the three is changed in every unit of a serving plan
//! that reads a state. A test run of a proved check.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_ir::data::{
    AffineData, DeploymentData, MultipliersData, OperandData, ProofHint, ValSrcData,
};
use coral_plan_verifier::model_wire::model_of;
use coral_test_plans::made_up;
use mamba2_run::Mamba;
use coral_plan_schema::token_step::PromptForm;
use rwkv7_run::plans_for;
use rwkv7_run::served::Tiny;

/// The key's group of a value of the step before the row's own (`rwkv7_kernels::contract`).
const BEFORE: i64 = -3;

/// What the plan check says of the plans after `change`, and in how many units it changed
/// something. The made-up kernels are declared from the changed plans, so they are not what refuses
/// them.
fn checked(change: impl Fn(&mut DeploymentData, usize, usize)) -> (Result<(), String>, usize) {
    checked_for(PromptForm::OneToken, change)
}

/// [`checked`] of the plans whose prompts go in as `prompt` says.
fn checked_for(
    prompt: PromptForm,
    change: impl Fn(&mut DeploymentData, usize, usize),
) -> (Result<(), String>, usize) {
    let m = Mamba::model().expect("a model");
    let mut d = plans_for(&m, Mamba::catalog, 3, prompt)
        .unwrap_or_else(|e| panic!("the plans: {e}"))
        .deployment;
    let units = |(p, plan): (usize, &coral_plan_ir::data::PlanData)| -> Vec<(usize, usize)> {
        let reads = |u: &coral_plan_ir::data::UnitData| {
            u.binding
                .inputs
                .first()
                .is_some_and(|t| t.group.words.is_empty() && t.group.linear.constant == BEFORE)
        };
        plan.units
            .iter()
            .enumerate()
            .filter(|(_, u)| reads(u))
            .map(|(u, _)| (p, u))
            .collect()
    };
    let at: Vec<_> = d.plans.iter().enumerate().flat_map(units).collect();
    for (p, u) in &at {
        change(&mut d, *p, *u);
    }
    let data = model_of(m.reference.data);
    let refusal = made_up::refusal::<<Mamba as Tiny>::Library>(&data, &d)
        .unwrap_or_else(|e| panic!("the made-up kernels: {e}"));
    let said = refusal.map_or(Ok(()), |e| Err(format!("{e:?}")));
    println!("{} units: {said:?}", at.len());
    (said, at.len())
}

/// Refused for what the kernel says that it reads, and for nothing else.
fn names_another(said: &Result<(), String>) -> bool {
    said.as_ref()
        .is_err_and(|e| e.contains("does not name the source's member and element"))
}

/// Two values in each of two layers, in two plans.
const UNITS: usize = 8;

#[test]
fn the_plans_as_they_are_pass() {
    assert_eq!(checked(|_, _, _| ()), (Ok(()), UNITS));
}

#[test]
fn another_requests_state_is_refused() {
    let (said, n) =
        checked(|d, p, u| d.plans[p].units[u].binding.inputs[0].index.linear.constant += 1);
    assert!(names_another(&said) && n == UNITS);
}

#[test]
fn a_state_one_step_old_is_refused() {
    let (said, n) =
        checked(|d, p, u| d.plans[p].units[u].binding.inputs[0].group.linear.constant -= 1);
    assert!(names_another(&said) && n == UNITS);
}

/// [`checked`], where each kernel with a state reads one row of its inputs in front of the right
/// place: it says so by the number's name, or by its place, and there for the units above 0 alone.
fn off(name: bool, place: bool, above: bool) -> (Result<(), String>, usize) {
    let done = std::cell::RefCell::new(std::collections::BTreeSet::new());
    checked(|d, p, u| {
        let k = d.plans[p].units[u].contract.0 as usize;
        // The convolution's input after the state is a row of its channels.
        let channels = d.contracts[k].inputs[1].view.bounds[2].constant;
        if name {
            d.plans[p].units[u].binding.inputs[0]
                .element
                .linear
                .constant += channels;
        }
        if !done.borrow_mut().insert(k) {
            return;
        }
        let c = &mut d.contracts[k];
        for view in [&mut c.inputs[0].view, &mut c.events[0].reads[0]] {
            if place {
                view.cells[0].offset.linear.constant -= 4 * channels;
            }
            if above {
                // The second guard says that the row's unit is 0 or more; no request has unit 0,
                // and the kernel asks for that.
                assert_eq!(
                    (view.guards[1].linear.constant, view.guards[1].words.len()),
                    (0, 1)
                );
                view.guards[1].linear.constant = -1;
            }
        }
    })
}

/// The convolution's window one token off, in the three ways that a contract could say it. **By
/// name**: number `i` of the read is number `i` of the state and no other, so there is no form for
/// it. **By place**: unit 0 has nothing in front of it. **By place, for the units above 0 alone**:
/// this read stays inside the buffer, and the test asks only that it is refused.
#[test]
fn a_window_one_token_off_is_refused() {
    for (way, why) in [
        ((true, false, false), "do not have the contract's form"),
        ((false, true, false), "may leave the buffer it names"),
        ((false, true, true), ""),
    ] {
        let (said, n) = off(way.0, way.1, way.2);
        assert!(
            said.is_err_and(|e| e.contains(why)) && n == UNITS,
            "{way:?}"
        );
    }
    // The guard alone changes nothing that the kernel reads.
    println!("the guard alone: {:?}", off(false, false, true));
}

/// Refused, and for this cause.
fn for_cause(said: &Result<(), String>, cause: &str) -> bool {
    said.as_ref().is_err_and(|e| e.contains(cause))
}

/// Two values in each of two layers, in three plans: one row a request, and two sizes of pieces.
const IN_PIECES: usize = 12;

#[test]
fn the_plans_in_pieces_pass() {
    let said = checked_for(PromptForm::Pieces, |_, _, _| ());
    assert_eq!(said, (Ok(()), IN_PIECES));
}

/// A kernel that says of each piece that it leaves the state after the row in front of the last
/// one, while the plan promises the state after the last.
#[test]
fn a_state_from_the_middle_of_a_piece_is_refused() {
    let done = std::cell::RefCell::new(std::collections::BTreeSet::new());
    let (said, n) = checked_for(PromptForm::Pieces, |d, p, u| {
        let k = d.plans[p].units[u].contract.0 as usize;
        let state = &mut d.contracts[k].outputs[0];
        if state.live.is_empty() || !done.borrow_mut().insert(k) {
            return;
        }
        // The view says it first too: the row is the last one, a constant of 1.
        let last = [&state.live[0], &state.view.guards[0]].map(|g| g.linear.constant);
        assert_eq!(last, [1, 1]);
        state.live[0].linear.constant += 1;
        state.view.guards[0].linear.constant += 1;
    });
    assert!(
        for_cause(
            &said,
            "two elements of an output may be stored in one place"
        ) && n == IN_PIECES
    );
}

/// The plans in pieces whose kernels say that they leave the state after row `end - back` ALONE, by
/// two terms: `row + back - end >= 0` and `end - back - row >= 0`. Each place that takes the state
/// from there gets the hint that the new term asks for.
fn left_alone(back: i64) -> (Result<(), String>, usize) {
    let done = std::cell::RefCell::new(std::collections::BTreeSet::new());
    let given = std::cell::Cell::new(0);
    let said = checked_for(PromptForm::Pieces, |d, p, u| {
        let k = d.plans[p].units[u].contract.0 as usize;
        let state = &mut d.contracts[k].outputs[0];
        if state.live.is_empty() {
            return;
        }
        // One list of multipliers for each bound's two sides, then one a guard: the live term, and
        // behind it the pin's. The new term is `end - 1 - row >= 0` or less, and the pin says that
        // of each row already: its list is the best that there is.
        let ends = |g: &AffineData| g.linear.constant == -1 && g.words.len() == 1;
        let pin = &state.pin.as_ref().expect("the pin of the state").guards;
        let same = pin
            .iter()
            .position(ends)
            .expect("a row lies before the end");
        let new = 2 * state.view.rank as usize + 1;
        let stored =
            |x: &ValSrcData| matches!(x, ValSrcData::Out { unit, output: 0 } if unit.0 == u as u64);
        for ProofHint::Pieces { pieces, .. } in &mut d.plans[p].hints {
            for piece in pieces.iter_mut().filter(|x| stored(&x.src)) {
                let hints = &mut piece.reindex.hints;
                let pairs = hints[new + same].pairs.clone();
                hints.insert(new, MultipliersData { pairs });
                given.set(given.get() + 1);
            }
        }
        // Two units may have one contract.
        if !done.borrow_mut().insert(k) {
            return;
        }
        let mut from = state.live[0].clone();
        assert_eq!(from.linear.constant, 1);
        from.linear.constant = back;
        let mut to = from.clone();
        to.linear.constant = -back;
        to.linear.terms.iter_mut().for_each(|(k, _)| *k = -*k);
        to.words.iter_mut().for_each(|(k, _)| *k = -*k);
        state.live[0] = from.clone();
        state.live.insert(1, to.clone());
        state.view.guards[0] = from;
        state.view.guards.insert(1, to);
    });
    assert!(given.get() > 0, "nobody reads the state");
    said
}

/// A kernel that leaves the state after the row in front of the last one, and that alone. No two
/// rows meet in one place, so the check of what a unit stores has nothing against it: it asks where
/// a value goes, not which rows ought to be kept. The plan promises the state after the last row,
/// and finds that nobody stores it. The last row, said in the same two terms, passes.
#[test]
fn a_state_from_in_front_of_the_last_row_alone_is_refused() {
    assert_eq!(left_alone(1), (Ok(()), IN_PIECES));
    let (said, n) = left_alone(2);
    assert!(
        for_cause(
            &said,
            "the hints do not show that every slice point maps into the source's box and meets its guards"
        ) && said.is_err_and(|e| e.contains("rule: ReachingDefs"))
            && n == IN_PIECES
    );
}

/// A kernel that reads the state of the request after its own: by the name that it gives what it
/// reads, and by the request that it says a row belongs to.
#[test]
fn the_next_requests_state_is_refused_in_pieces() {
    let next = |a: &mut AffineData| a.words.iter_mut().for_each(|(_, w)| w.index.constant += 1);
    let (by_name, n) = checked_for(PromptForm::Pieces, |d, p, u| {
        let name = &mut d.plans[p].units[u].binding.inputs[0];
        if name.pin.is_some() {
            next(&mut name.index);
        }
    });
    assert!(
        for_cause(
            &by_name,
            "the name of a port's member reads more than the item, the member and the item's pinned coordinate, or is not one for all tokens of a request"
        ) && n == IN_PIECES
    );
    let done = std::cell::RefCell::new(std::collections::BTreeSet::new());
    let (by_pin, n) = checked_for(PromptForm::Pieces, |d, p, u| {
        let unit = &mut d.plans[p].units[u];
        let Some(pin) = &mut unit.binding.inputs[0].pin else {
            return;
        };
        pin.guards.iter_mut().for_each(next);
        let k = unit.contract.0 as usize;
        if done.borrow_mut().insert(k) {
            let port = &mut d.contracts[k].inputs[0];
            let pin = port.pin.as_mut().expect("the kernel's own pin");
            pin.guards.iter_mut().for_each(next);
            port.view.guards.iter_mut().take(2).for_each(next);
        }
    });
    assert!(
        for_cause(
            &by_pin,
            "by another term than that the item is not the first token of its request's piece"
        ) && n == IN_PIECES
    );
}

/// A piece that goes on from the store at its second row too, where the row before it made the
/// state.
#[test]
fn a_row_that_goes_on_from_the_store_inside_a_piece_is_refused() {
    let (said, n) = checked_for(PromptForm::Pieces, |d, p, u| {
        let k = d.plans[p].units[u].contract.0 as usize;
        for arg in d.contracts[k].body.iter_mut().flat_map(|b| &mut b.args) {
            if let OperandData::Carry { init, .. } = arg {
                *arg = OperandData::Input(*init);
            }
        }
    });
    assert!(
        for_cause(
            &said,
            "a port's key does not name the steps through which the graph reads its node"
        ) && n == IN_PIECES
    );
}
