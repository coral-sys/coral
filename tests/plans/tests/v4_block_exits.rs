//! **A block that DeepSeek-V4's one unit closes is stored in the step that closes it**, or the plan
//! is refused at its exit fact. The unit reads the older blocks alone, and the plan verifier asks
//! such a read for no earlier unit that stores the step's own (`closed_block_reads::stored_port`).
//! So the exit fact is what asks for them, and the next step finds no block by it that nobody
//! stored.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_schema::data::*;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::plan::{PlanOut, PlanRole, Plans};

#[allow(dead_code, reason = "another test has the rest")]
#[path = "support/v4_eight_plan.rs"]
mod v4_eight_plan;
use v4_eight_plan::{model, placement, plans_of, refused, STEP};
#[path = "support/v4_eight_real.rs"]
mod v4_eight_real;
use v4_eight_real::{with_contracts, PAGES};
#[allow(dead_code, reason = "another test has the rest")]
#[path = "support/v4_eight_stand_ins.rs"]
mod v4_eight_stand_ins;
use v4_eight_stand_ins::{catalog, whole_steps};

/// The step of 32 rows as one unit, and which plan it is.
fn one_unit(m: &TokenModel) -> (usize, Plans) {
    let at = Placement {
        pages: PAGES.to_vec(),
        ..placement()
    };
    let one = plans_of(m, &at, &with_contracts(catalog(&at, &[STEP]), &at));
    let serving = |p: &PlanOut| matches!(p.role, PlanRole::Serving(_));
    let at = one.plans.iter().position(serving).expect("a serving plan");
    (at, whole_steps(one).plans)
}

/// An exit fact about a value kept once a block of `k` positions, and the output that stores it.
#[derive(Clone, Copy, Debug)]
struct Kept {
    fact: usize,
    k: i64,
    unit: usize,
    output: usize,
}

/// The exit facts about values kept once a block, each with the one output that its hint names.
fn block_exits(plan: &PlanWire) -> Vec<Kept> {
    let by_block = |(fact, a): (usize, &AssertWire)| match a {
        AssertWire::Stores { target, .. } => match target.index.linear.terms[..] {
            [(k, VarWire::Dim(0))] if k >= 2 => Some((fact, k)),
            _ => None,
        },
        _ => None,
    };
    let of = |(fact, k): (usize, i64)| {
        let pieces = plan.hints.iter().filter_map(|h| {
            let ProofHintWire::Pieces {
                unit, port, pieces, ..
            } = h;
            (unit.is_none() && *port == fact as u64).then_some(pieces)
        });
        let outs: Vec<_> = pieces.flatten().filter_map(|p| out_of(&p.src)).collect();
        let [(unit, output)] = outs[..] else {
            panic!("the outputs of exit fact {fact}: {outs:?}")
        };
        Kept {
            fact,
            k,
            unit,
            output,
        }
    };
    let facts = plan.exit.iter().enumerate();
    facts.filter_map(by_block).map(of).collect()
}

fn out_of(src: &ValSrcWire) -> Option<(usize, usize)> {
    match src {
        ValSrcWire::Out { unit, output } => Some((unit.0 as usize, *output as usize)),
        ValSrcWire::Entry(_) => None,
    }
}

/// The plan `p` is refused at an exit fact of plan `at`: which one, and why.
fn at_the_exit(m: &TokenModel, at: usize, p: &Plans) -> (usize, &'static str) {
    let said = refused(m, p);
    println!("PLANTED {said:?}");
    let Some(Refusal::Failed {
        rule, cause, site, ..
    }) = said
    else {
        panic!("{said:?}")
    };
    assert_eq!(rule, Rule::ReachingDefs, "{cause}");
    assert_eq!((site.plan, site.unit), (Some(at as u64), None), "{cause}");
    (site.port.expect("the exit fact") as usize, cause)
}

/// A block of each length: the first exit fact of each.
fn one_of_each(all: &[Kept]) -> [Kept; 2] {
    [4, 128].map(|k| *all.iter().find(|x| x.k == k).expect("blocks of it"))
}

/// **A block that is closed and never stored.** The output is gone from the contract, from what it
/// writes and from the names; all others keep their place in the hints.
#[test]
fn a_block_that_nobody_stores_is_refused_at_the_exit() {
    let m = model();
    let (at, mut p) = one_unit(&m);
    assert_eq!(refused(&m, &p).map(|e| format!("{e:?}")), None);
    let honest = p.deployment.clone();
    let all = block_exits(&honest.plans[at]);
    println!("{} values are kept once a block", all.len());
    for kept in one_of_each(&all) {
        p.deployment = honest.clone();
        let d = &mut p.deployment;
        let plan = &mut d.plans[at];
        let contract = plan.units[kept.unit].contract.0 as usize;
        let gone = d.contracts[contract].outputs.remove(kept.output);
        plan.units[kept.unit].binding.outputs.remove(kept.output);
        let writes = &mut d.contracts[contract]
            .events
            .last_mut()
            .expect("an event")
            .writes;
        let before = writes.len();
        writes.retain(|w| w.cells != gone.view.cells || w.guards != gone.view.guards);
        println!(
            "{kept:?}: {} of {before} writes gone",
            before - writes.len()
        );
        for ProofHintWire::Pieces { pieces, .. } in &mut plan.hints {
            for piece in pieces {
                if let ValSrcWire::Out { unit, output } = &mut piece.src {
                    if unit.0 as usize == kept.unit && *output as usize > kept.output {
                        *output -= 1;
                    }
                }
            }
        }
        let (fact, cause) = at_the_exit(&m, at, &p);
        assert_eq!(fact, kept.fact, "{cause}");
    }
}

/// `a` with the row that closes block `b` at place `k * b` and not at `k * b - 1`: the guards of a
/// store say `place + 1 = k * b` by two terms, each with the place's word.
fn one_late(a: &mut AffineWire) {
    let by = match a.words[..] {
        [(1, _)] if a.linear.terms.iter().any(|t| t.0 < 0) => -1,
        [(-1, _)] => 1,
        _ => return,
    };
    a.linear.constant += by;
}

/// The plan `p` with the store of `kept` one row late: by the first row behind the block.
fn stored_late(p: &mut Plans, at: usize, kept: Kept) {
    let d = &mut p.deployment;
    let unit = &mut d.plans[at].units[kept.unit];
    let k = &mut d.contracts[unit.contract.0 as usize];
    let was = k.outputs[kept.output].view.clone();
    let writes = k.events.iter_mut().flat_map(|e| &mut e.writes);
    let same = writes.filter(|w| w.cells == was.cells && w.guards == was.guards);
    let o = &mut k.outputs[kept.output];
    let pins = [&mut o.pin, &mut unit.binding.outputs[kept.output].pin];
    let pins = pins.into_iter().flatten().flat_map(|p| &mut p.guards);
    let all = same.flat_map(|w| &mut w.guards);
    let all = all.chain(&mut o.view.guards).chain(&mut o.live).chain(pins);
    all.for_each(one_late);
}

/// **A block that is stored one row too late is no store of a block**: the rule of the unit's own
/// outputs refuses it, before the exit fact is asked.
#[test]
fn a_block_that_is_stored_a_row_late_is_refused_at_its_output() {
    let m = model();
    let (at, mut p) = one_unit(&m);
    let honest = p.deployment.clone();
    for kept in one_of_each(&block_exits(&honest.plans[at])) {
        p.deployment = honest.clone();
        stored_late(&mut p, at, kept);
        let said = refused(&m, &p);
        println!("PLANTED {said:?}");
        let Some(Refusal::Failed {
            rule, site, values, ..
        }) = said
        else {
            panic!("{said:?}")
        };
        assert_eq!(rule, Rule::Bindings);
        let unit = site.unit.map(|u| u.0 as usize);
        assert_eq!((site.plan, unit), (Some(at as u64), Some(kept.unit)));
        assert_eq!(values, [kept.output as i64]);
    }
}

/// **A block that the next step is told of and that this one has not stored yet**: the exit fact
/// speaks of one block more than are closed, which a later step stores. It is refused there.
#[test]
fn a_block_that_is_stored_by_the_next_step_is_refused_at_the_exit() {
    let m = model();
    let (at, mut p) = one_unit(&m);
    let honest = p.deployment.clone();
    for kept in one_of_each(&block_exits(&honest.plans[at])) {
        p.deployment = honest.clone();
        let fact = &mut p.deployment.plans[at].exit[kept.fact];
        let AssertWire::Stores { view, .. } = fact else {
            panic!("{fact:?}")
        };
        // `len[r] - k * j - k >= 0`, the guard that ends the closed blocks.
        let ends = &mut view.guards[0].linear;
        assert_eq!(ends.terms, [(-kept.k, VarWire::Dim(0))]);
        assert_eq!(ends.constant, -kept.k);
        ends.constant = 0;
        let (fact, cause) = at_the_exit(&m, at, &p);
        assert_eq!(fact, kept.fact, "{cause}");
    }
}
