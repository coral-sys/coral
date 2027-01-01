//! **A store into the page pool has to ask that its slots hold no old row of a request of the
//! step.** `verify_plan` takes the plans of the small Llama, whose stores ask it, and refuses each
//! plan whose stores do not: the fact left out, about other words than the page table's, or about
//! the first request alone. The wrong fact stands in the stores alone, where nobody gives it, and
//! then in every unit that hands it on, so that no missing source is the reason.
use crate::accepted::refusal;
use coral_plan_ir::data::{AssertData, DeploymentData, ProofHint, SrcData};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::kept_covers::paged_x;
use coral_plan_dataflow::values_facts::UNSUPPORTED_FACT_KIND;
use coral_plan_dataflow::values_src::CAUSE_WRITER_BETWEEN;
use coral_test_plans::planted::{says_slots_are_free, wrong_slots, SlotFault};
use coral_test_plans::tiny::paged::build_paged;
use std::collections::BTreeSet;

/// No unit gives the store this fact.
const NOT_GIVEN: &str = "the fact's post source int_post is not this fact";
/// The fact reads words that lie past its buffer.
const OUTSIDE: &str = "an event names a view, word or fact outside its buffer";

fn right() -> DeploymentData {
    build_paged().expect("plans").deployment
}

/// The contracts of the units that store into a pool.
fn stores(d: &DeploymentData) -> BTreeSet<usize> {
    let mut all = BTreeSet::new();
    for p in &d.plans {
        let pools: BTreeSet<u64> = p
            .entry
            .iter()
            .filter(|a| paged_x(a))
            .filter_map(|a| match a {
                AssertData::Stores { view, .. } => Some(view.cells[0].buffer.0),
                _ => None,
            })
            .collect();
        for u in &p.units {
            let c = u.contract.0 as usize;
            let mut cells = d.contracts[c]
                .events
                .iter()
                .flat_map(|e| &e.writes)
                .flat_map(|v| &v.cells);
            if cells.any(|x| pools.contains(&x.buffer.0)) {
                all.insert(c);
            }
        }
    }
    all
}

/// Takes the fact out of the stores, and gives back what gave it to each: the plan, the unit and
/// the source.
fn left_out(d: &mut DeploymentData) -> Vec<(usize, usize, SrcData)> {
    let mut gave = vec![];
    for c in stores(d) {
        for e in 0..d.contracts[c].events.len() {
            let facts = &mut d.contracts[c].events[e].int_pre;
            let Some(i) = facts.iter().position(says_slots_are_free) else {
                continue;
            };
            facts.remove(i);
            assert!(!facts.iter().any(says_slots_are_free), "one such fact");
            for (q, p) in d.plans.iter_mut().enumerate() {
                let of =
                    |u: &(usize, &mut coral_plan_ir::data::UnitData)| u.1.contract.0 as usize == c;
                for (u, unit) in p.units.iter_mut().enumerate().filter(of) {
                    gave.push((q, u, unit.int_srcs[e].srcs.remove(i)));
                }
            }
        }
    }
    gave
}

/// The rule, the words of the refusal and the unit.
fn said(d: &DeploymentData) -> Option<(Rule, &'static str, Option<u64>)> {
    refusal(d).map(|r| match r {
        Refusal::Failed {
            rule, cause, site, ..
        } => (rule, cause, site.unit.map(|u| u.0)),
        other => panic!("{other:?}"),
    })
}

#[test]
fn a_store_that_asks_for_free_slots_is_taken() {
    let d = right();
    assert!(!stores(&d).is_empty());
    assert_eq!(said(&d), None);
}

#[test]
fn a_store_that_does_not_ask_for_free_slots_is_refused() {
    let mut d = right();
    assert!(!left_out(&mut d).is_empty(), "a store asks it");
    let bare = said(&d);
    println!("left out: {bare:?}");
    // The same, and each read of older rows carries the fact from where the store had it.
    let mut d = right();
    let gave = left_out(&mut d);
    for (q, p) in d.plans.iter_mut().enumerate() {
        let Some((_, _, src)) = gave.iter().find(|g| g.0 == q) else {
            continue;
        };
        for ProofHint::Pieces { pieces, .. } in &mut p.hints {
            pieces[0].facts.push(src.clone());
        }
    }
    let carried = refusal(&d);
    println!("left out, and carried by the reader: {carried:?}");
    let reader = Some((Rule::ReachingDefs, CAUSE_WRITER_BETWEEN));
    assert_eq!(bare.map(|x| (x.0, x.1)), reader);
    // A read carries facts of one kind only, and this is none.
    assert_eq!(carried, Some(Refusal::Unsupported(UNSUPPORTED_FACT_KIND)));
}

#[test]
fn a_store_that_asks_for_other_slots_is_refused() {
    let faults = [
        SlotFault::OtherTable,
        SlotFault::OtherPages,
        SlotFault::FirstRequest,
    ];
    let mut all_said = vec![];
    for fault in faults {
        let mut d = right();
        let mut changed = 0;
        for c in stores(&d) {
            for a in d.contracts[c]
                .events
                .iter_mut()
                .flat_map(|e| &mut e.int_pre)
            {
                changed += usize::from(wrong_slots(a, fault));
            }
        }
        assert!(changed > 0, "{fault:?} changes a store's fact");
        let alone = said(&d);
        println!("{fault:?} in the {changed} stores alone: {alone:?}");
        let mut d = right();
        let mut all = 0;
        let events = d.contracts.iter_mut().flat_map(|k| &mut k.events);
        for a in events.flat_map(|e| e.int_pre.iter_mut().chain(&mut e.int_post)) {
            all += usize::from(wrong_slots(a, fault));
        }
        let ends = d.plans.iter_mut();
        for a in ends.flat_map(|p| p.entry.iter_mut().chain(&mut p.exit)) {
            all += usize::from(wrong_slots(a, fault));
        }
        assert!(all > changed, "somebody gives it to the stores");
        let handed_on = said(&d);
        println!("{fault:?} in all {all} places: {handed_on:?}");
        all_said.push((fault, alone, handed_on));
    }
    let words = |x: Option<(Rule, &'static str, _)>| x.map(|x| (x.0, x.1));
    let not_given = Some((Rule::ReachingDefs, NOT_GIVEN));
    let over_rows = Some((Rule::ReachingDefs, CAUSE_WRITER_BETWEEN));
    let outside = Some((Rule::Conflicts, OUTSIDE));
    for (fault, alone, handed_on) in all_said {
        // The table of the lengths is shorter than the pages', so the fact reads past its buffer
        // before anybody asks what it says.
        let wanted = match fault {
            SlotFault::OtherTable => (outside, outside),
            SlotFault::OtherPages | SlotFault::FirstRequest => (not_given, over_rows),
        };
        assert_eq!((words(alone), words(handed_on)), wanted, "{fault:?}");
    }
}
