//! **No request goes on from another one's state where prompts go in in pieces**, for any tiny
//! model ([`Tiny`]): runs with a planted fault ([`crate::watch`]), and plans that are changed
//! before they are judged. More of both is in [`crate::pieces`]. A test run, not verified.
use crate::pieces::Case;
use crate::plans_for;
use crate::served::{Client, Server, Tiny};
use crate::watch::{self, Fault};
use coral_plan_ir::data::{AssertData, DeploymentData, TargetData, ViewData};
use coral_plan_ir::refusal::Refusal;
use coral_plan_schema::token_step::PromptForm;
use coral_plan_verifier::model_wire::model_of;
use coral_test_plans::made_up;
use std::collections::BTreeSet;

/// The key's group of a value of the step before the row's own (`rwkv7_kernels::contract`).
const BEFORE: i64 = -3;

fn right(client: &Client, c: &Case) -> bool {
    client.heard() == (c.tokens.clone(), true)
}

/// Runs `cases` at once with `fault` planted. Whether each heard its own tokens, and in how many
/// launches the fault struck.
///
/// # Panics
/// Where the session has no room for one, or one does not end.
pub fn together_with<M: Tiny>(
    mut server: Server<M>,
    cases: &[&Case],
    fault: Fault,
) -> (Vec<bool>, usize) {
    watch::plant(fault);
    let ask = |c: &&Case| server.ask_until_let_in(&c.prompt, c.tokens.len() as u32);
    let mut asked: Vec<Client> = cases.iter().map(ask).collect();
    server.whole(&mut asked);
    server.close();
    let heard = asked.iter().zip(cases).map(|(a, c)| right(a, c)).collect();
    (heard, watch::plant(Fault::None))
}

/// With room for two, the client of `long` leaves in the middle of its prompt, and `next`, which
/// waited, gets its unit with `fault` planted from then on. Whether `answers`, which ran beside
/// both, and `next` heard their own tokens, and in how many launches the fault struck.
///
/// # Panics
/// Where nobody leaves in the middle, or a request does not end.
pub fn after_one_left<M: Tiny>(
    mut server: Server<M>,
    answers: &Case,
    [long, next]: [&Case; 2],
    fault: Fault,
) -> ([bool; 2], usize) {
    let mut ask = |c: &Case| server.ask_until_let_in(&c.prompt, c.tokens.len() as u32);
    let (first, leaver, mut waits) = (ask(answers), ask(long), ask(next));
    watch::pieces();
    for _ in 0..4 {
        server.schedule();
    }
    let gone: u32 = (watch::pieces().iter())
        .filter_map(|r| r.get(1))
        .copied()
        .max()
        .unwrap_or(0);
    assert!(gone > 1 && leaver.heard().0.is_empty(), "in its prompt");
    // It is let in and has no unit yet: with one it would have answered by now.
    waits.read();
    assert!(waits.heard().0.is_empty(), "no unit is free");
    server.leave(leaver);
    watch::plant(fault);
    let mut asked = [first, waits];
    server.whole(&mut asked);
    server.close();
    let heard = [right(&asked[0], answers), right(&asked[1], next)];
    (heard, watch::plant(Fault::None))
}

/// What a plan for pieces says wrongly of where a piece finds its state: that of the next request
/// in the record.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Wrong {
    /// Nothing.
    Nothing,
    /// The kernel's key names the step before the next request's piece.
    Name,
    /// The same, and what the plan starts from has that name too.
    NameAgreed,
    /// The kernel reads the next request's unit, under the right name.
    Place,
    /// The same, and what the plan starts from lies there too.
    PlaceAgreed,
}

fn before(t: &TargetData) -> bool {
    let g = &t.group;
    g.words.is_empty() && g.linear.terms.is_empty() && g.linear.constant == BEFORE
}

/// The word by which `t` names its request's piece, one request further.
fn next_name(t: &mut TargetData) {
    t.index.words[0].1.index.constant += 1;
}

/// The word that says the unit, one request further.
fn next_unit(v: &mut ViewData) {
    v.cells[0].offset.words[0].1.index.constant += 1;
}

/// What the plan verifier says of the plans of `M` for pieces with `wrong` in them, and in how many
/// units and facts it was planted. The made-up kernels are declared from the changed plans, so they
/// are not what is refused.
///
/// # Panics
/// Where there are no plans.
pub fn judged<M: Tiny>(wrong: Wrong) -> (Option<Refusal>, usize, usize) {
    let m = M::model().unwrap_or_else(|e| panic!("the model: {e}"));
    let mut d: DeploymentData = plans_for(&m, M::catalog, 3, PromptForm::Pieces)
        .unwrap_or_else(|e| panic!("the plans: {e}"))
        .deployment;
    let (mut units, mut facts, mut seen) = (0, 0, BTreeSet::new());
    for plan in &mut d.plans {
        let mut has_pieces = false;
        for u in &mut plan.units {
            let k = u.contract.0 as usize;
            for (at, t) in u.binding.inputs.iter_mut().enumerate() {
                if !before(t) || t.pin.is_none() {
                    continue;
                }
                has_pieces = true;
                units += 1;
                match wrong {
                    Wrong::Name | Wrong::NameAgreed => next_name(t),
                    // Two units may have one contract.
                    Wrong::Place | Wrong::PlaceAgreed if seen.insert(k) => {
                        let c = &mut d.contracts[k];
                        next_unit(&mut c.inputs[at].view);
                        next_unit(&mut c.events[0].reads[0]);
                    }
                    _ => {}
                }
            }
        }
        if !has_pieces {
            continue;
        }
        for a in &mut plan.entry {
            if let AssertData::Stores { view, target } = a {
                if before(target) {
                    facts += 1;
                    match wrong {
                        Wrong::NameAgreed => next_name(target),
                        Wrong::PlaceAgreed => next_unit(view),
                        _ => {}
                    }
                }
            }
        }
    }
    let said = made_up::refusal::<M::Library>(&model_of(m.reference.data), &d);
    let said = said.unwrap_or_else(|e| panic!("the made-up kernels: {e}"));
    println!("{} {wrong:?}: {said:?}", M::NAME);
    (said, units, facts)
}
