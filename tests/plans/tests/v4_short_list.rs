//! **A list of a step's rows that has too few places is refused when a session opens, and by
//! nothing before it.** DeepSeek-V4's one unit reads the rows that each end a block off a list,
//! which the host writes anew for each step. Its facts bound the list by its places and say nothing
//! of how many rows a step can need: that is the step's own size, which the plan verifier does not
//! hold against them. So a plan whose facts all speak of a shorter list is right as a plan, and a
//! step that closes more blocks than it has places has no room to say so. The opening counts
//! (`BlockBuilder::open`).
//!
//! Not asked here: the check of declarations, which holds each contract against the kernel's own.
//! It would refuse these contracts, unless a kernel were declared with so short a list.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_plan_schema::data::*;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::plan::{PlanOut, PlanRole, Plans};
use coral_runtime_table_checks::staged_facts::kept_block::entries::EntryList;
use coral_runtime_table_checks::staged_facts::kept_block::step::BlockBuilderFault;
use coral_runtime_table_checks::staged_facts::record_numbers::NumberWord;
use coral_test_plans::libraries::{V4Codecs, V4Library};
use coral_test_plans::read::checked;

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
#[path = "support/written.rs"]
mod written;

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

/// A list of the rows that close a block of `k`: the entry of the block that it begins with, in
/// words, and its places.
#[derive(Clone, Copy, Debug)]
struct Closing {
    k: u32,
    at: i64,
    places: u32,
}

/// The plan's lists, as its writer finds them; or why the opening refuses the plan.
fn opened(d: &DeploymentWire, q: usize) -> Result<Vec<Closing>, BlockBuilderFault> {
    let d = checked(d);
    let all = written::of_all_plans::<V4Library>(&d).expect("what all plans share");
    let mut lists = vec![];
    let r = written::side_with::<V4Library, V4Codecs>(&d, q, &all, |w| {
        lists = w
            .numbers_plan
            .iter()
            .filter_map(|n| match &n.what {
                NumberWord::List(EntryList::Closing(k)) => Some(Closing {
                    k: *k,
                    at: (n.at / 4) as i64,
                    places: n.words,
                }),
                _ => None,
            })
            .collect();
    });
    // Whatever an opening asks before that holds.
    r.unwrap_or_else(|e| panic!("the tables of the plan: {e}"))
        .map(|_| lists)
}

/// Where in `list` the sums `all` begin to load: its first entry, or a later one.
fn begins<'a>(all: impl Iterator<Item = &'a AffineWire>, list: Closing) -> Vec<i64> {
    let words = all.flat_map(|a| &a.words);
    let at = words.map(|(_, w)| w.index.constant - list.at);
    at.filter(|x| (0..i64::from(list.places)).contains(x))
        .collect()
}

/// Each fact of `d`, of its plans and of their contracts.
fn all_facts(d: &mut DeploymentWire) -> Vec<&mut AssertWire> {
    let asked = d.contracts.iter_mut().flat_map(|k| &mut k.events);
    let asked = asked.flat_map(|e| e.int_pre.iter_mut().chain(&mut e.int_post));
    let plans = d.plans.iter_mut();
    let of_plans = plans.flat_map(|p| p.entry.iter_mut().chain(&mut p.exit));
    asked.chain(of_plans).collect()
}

/// Each view of `d`: what its contracts read, write and take.
fn all_views(d: &mut DeploymentWire) -> Vec<&mut ViewWire> {
    let mut all = vec![];
    for k in &mut d.contracts {
        for e in &mut k.events {
            all.extend(e.reads.iter_mut().chain(&mut e.writes));
        }
        all.extend(k.inputs.iter_mut().map(|p| &mut p.view));
        all.extend(k.outputs.iter_mut().map(|o| &mut o.view));
    }
    all
}

/// `d` with `list` of `places` places in all that its facts and views say: how far the list goes,
/// and the place in it that a row has (the table whose words are bounded by the last place).
fn with_places(d: &DeploymentWire, list: Closing, places: u32) -> (DeploymentWire, usize) {
    let mut d = d.clone();
    let (was, now) = (i64::from(list.places), i64::from(places));
    // The tables of places in the list: a fact has one of them beside the list.
    let (mut of_rows, mut blocks) = (vec![], vec![]);
    for a in all_facts(&mut d) {
        if let AssertWire::AllHold {
            guards, conclusion, ..
        } = a
        {
            let all = || guards.iter().chain([&*conclusion]);
            if !begins(all(), list).is_empty() {
                let words = || all().flat_map(|x| &x.words);
                of_rows.extend(words().map(|(_, w)| w.index.constant));
                blocks.extend(words().map(|(_, w)| w.buffer));
            }
        }
    }
    let mut changed = 0;
    // Who loads from entry `x` of the list on goes over `places - x` values, up to its last one.
    let mut shorten = |bounds: &mut Vec<LinearWire>, from: &[i64]| {
        for b in bounds.iter_mut().filter(|b| b.terms.is_empty()) {
            if from.iter().any(|x| x + b.constant == was) {
                b.constant += now - was;
                changed += 1;
            }
        }
    };
    // A launch is given the whole list, as the bytes of its block.
    for v in all_views(&mut d) {
        let its =
            |c: &CellWire| blocks.contains(&c.buffer) && c.offset.linear.constant == 4 * list.at;
        if v.cells.iter().any(its) {
            shorten(&mut v.bounds, &[0]);
        }
    }
    let mut lasts = vec![];
    for a in all_facts(&mut d) {
        let AssertWire::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = a
        else {
            continue;
        };
        let from = begins(guards.iter().chain([&*conclusion]), list);
        shorten(bounds, &from);
        // `places - 1 - word >= 0`, of a row's place in the list.
        let last = matches!(&conclusion.words[..], [(-1, w)]
            if w.index.constant != list.at && of_rows.contains(&w.index.constant));
        if last && conclusion.linear.constant == was - 1 && conclusion.linear.terms.is_empty() {
            lasts.push(&mut conclusion.linear.constant);
        }
    }
    changed += lasts.len();
    lasts.into_iter().for_each(|c| *c = now - 1);
    (d, changed)
}

#[test]
fn a_list_with_too_few_places_is_refused_by_the_opening_alone() {
    let m = model();
    let (q, mut p) = one_unit(&m);
    let honest = p.deployment.clone();
    assert_eq!(refused(&m, &p).map(|e| format!("{e:?}")), None);
    let lists = opened(&honest, q).expect("the honest plan opens");
    println!("LISTS {lists:?}");
    assert_eq!(lists.iter().map(|l| l.k).collect::<Vec<_>>(), [4, 128]);
    for list in lists {
        // A step of 32 rows, each of another request, closes as many blocks at most.
        for (places, fits) in [(32, true), (31, false)] {
            let (d, changed) = with_places(&honest, list, places);
            assert!(changed > 0, "{list:?}: nothing is changed");
            p.deployment = d;
            let said = refused(&m, &p).map(|e| format!("{e:?}"));
            let opens = opened(&p.deployment, q);
            println!(
                "{list:?} with {places} places, {changed} facts changed: the verifier {said:?}, \
                 the opening {:?}",
                opens.as_ref().map(|l| l.len())
            );
            assert_eq!(said, None, "the plan verifier takes it");
            match opens {
                Ok(now) => {
                    assert!(fits, "{places} places are opened");
                    let its = now.iter().find(|l| l.k == list.k).expect("the list");
                    assert_eq!(its.places, places);
                }
                Err(BlockBuilderFault::ShortList {
                    places: has,
                    needed,
                }) => {
                    assert!(!fits, "{places} places are refused");
                    assert_eq!((has, needed), (31, 32));
                }
                Err(other) => panic!("{other:?}"),
            }
        }
    }
}
