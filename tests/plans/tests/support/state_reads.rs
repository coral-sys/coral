//! What the events of a deployment's serving plans declare to read and to write of the units of its
//! state stores, as the views say it: the guards and the word of each form that occurs, once.
#![allow(clippy::panic, reason = "a test's helper fails the test loudly")]
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData, LinearData, VarData, ViewData};
use coral_plan_units::paged_read::TableAt;
use coral_plan_dataflow::kept_covers::paged_x;
use coral_plan_dataflow::pool_reads::{reads_units_x, UnitRead};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::read::ReadPlans;
use std::collections::{BTreeMap, BTreeSet};

fn linear(l: &LinearData) -> String {
    let term = |(k, v): &(i64, VarData)| match v {
        VarData::Dim(d) => format!("{k}*d{d}"),
        VarData::Param(p) => format!("{k}*p{}", p.0),
        VarData::ItemDiv(m) => format!("{k}*(i/{m})"),
        VarData::ItemMod(m) => format!("{k}*(i%{m})"),
    };
    format!(
        "{} {}",
        l.constant,
        l.terms.iter().map(term).collect::<Vec<_>>().join(" ")
    )
}

fn affine(a: &AffineData) -> String {
    let word = |(k, w): &(i64, coral_plan_ir::data::WordData)| {
        format!("{k}*b{}[{}]", w.buffer.0, linear(&w.index))
    };
    format!(
        "{} + {}",
        linear(&a.linear),
        a.words.iter().map(word).collect::<Vec<_>>().join(" + ")
    )
}

fn view(v: &ViewData) -> String {
    let all = |xs: Vec<String>| xs.join("; ");
    format!(
        "box [{}] where [{}] cells [{}] writes [{}]",
        all(v.bounds.iter().map(linear).collect()),
        all(v.guards.iter().map(affine).collect()),
        all(v.cells.iter().map(|c| affine(&c.offset)).collect()),
        all(v.write_units.iter().map(|c| affine(&c.offset)).collect())
    )
}

/// The buffers of plan `q` whose cells an entry fact finds by a word that is no page's: the units
/// of a store of states.
fn state_buffers(d: &DeploymentData, q: usize) -> BTreeSet<u64> {
    let of = |a: &AssertData| match a {
        AssertData::Stores { view, .. } if !paged_x(a) => view
            .cells
            .iter()
            .filter(|c| !c.offset.words.is_empty())
            .map(|c| c.buffer.0)
            .collect(),
        _ => vec![],
    };
    d.plans[q].entry.iter().flat_map(of).collect()
}

/// Each form of a read, by its plan, its kind and its text: how many reads have it, and where the
/// first one stands.
type Forms = BTreeMap<(usize, &'static str, String), (usize, (usize, usize))>;

/// Each form of a view on such a buffer, with how often it occurs and where first: the plan, the
/// unit, the event, and whether it reads or writes.
pub fn forms(d: &DeploymentData, serves: &[usize]) -> Forms {
    let mut out = BTreeMap::new();
    for &q in serves {
        let at = state_buffers(d, q);
        for (u, unit) in d.plans[q].units.iter().enumerate() {
            for (j, e) in d.contracts[unit.contract.0 as usize]
                .events
                .iter()
                .enumerate()
            {
                for (way, v) in e
                    .reads
                    .iter()
                    .map(|v| ("reads", v))
                    .chain(e.writes.iter().map(|v| ("writes", v)))
                {
                    if v.cells
                        .iter()
                        .chain(&v.write_units)
                        .any(|c| at.contains(&c.buffer.0))
                    {
                        out.entry((q, way, view(v))).or_insert((0, (u, j))).0 += 1;
                    }
                }
            }
        }
    }
    out
}

/// The view of an entry or exit fact about a state, if it is one: it has a cell with one word.
fn state_view(a: &AssertData) -> Option<&ViewData> {
    match a {
        AssertData::Stores { view, .. } if !paged_x(a) => view
            .cells
            .iter()
            .any(|c| c.offset.words.len() == 1)
            .then_some(view),
        _ => None,
    }
}

/// The units' cells of plan `q` as its entry facts and exit facts about a state say them: the view,
/// which has one cell with one word.
fn state_facts(d: &DeploymentData, q: usize) -> Vec<&ViewData> {
    let p = &d.plans[q];
    p.entry
        .iter()
        .chain(&p.exit)
        .filter_map(state_view)
        .collect()
}

/// Every read of a state's unit is of the unit that the word of a live request names, and the
/// plan's own facts about that state speak of the same table of words; four planted faults are
/// refused: the words of the next request, words another number apart from one request to the next,
/// a count of requests that is another parameter, and units that lie a byte further apart. How many
/// reads there are, and how many of them take one of **several words of a request**: the units of
/// its states behind each of its rows, side by side in the table.
pub fn check(d: &DeploymentData, serves: &[usize]) -> (usize, usize) {
    let (mut n, mut several) = (0, 0);
    for &q in serves {
        let (p, facts) = (&d.plans[q], state_facts(d, q));
        let events = p
            .units
            .iter()
            .flat_map(|u| &d.contracts[u.contract.0 as usize].events);
        for v in events.flat_map(|e| &e.reads) {
            let Some(fact) = facts
                .iter()
                .find(|f| v.cells.iter().any(|c| c.buffer.0 == f.cells[0].buffer.0))
            else {
                continue;
            };
            let ((page, _), lo) = (
                &fact.cells[0].offset.words[0],
                fact.cells[0].offset.linear.constant,
            );
            let (word, live) = (&v.cells[0].offset.words[0].1, &fact.bounds[0].terms[0].1);
            let VarData::Param(live) = live else {
                panic!("a state's fact counts its requests by no parameter")
            };
            let same = |f: &&&ViewData| f.cells[0].offset.words[0].1.buffer.0 == word.buffer.0;
            assert!(
                facts.iter().any(|f| same(&f)),
                "plan {q} reads a state by a table of which no fact speaks: {}",
                view(v)
            );
            let words = TableAt {
                buf: word.buffer.0,
                at: word.index.constant,
            };
            let [(per, VarData::Dim(_))] = word.index.terms[..] else {
                panic!("plan {q}: {}", view(v))
            };
            let w = UnitRead {
                pool: fact.cells[0].buffer,
                page: *page,
                lo,
                hi: lo + page,
                words,
                per,
                kind: word.kind,
                live: live.0,
            };
            assert!(reads_units_x(&p.frame, v, &w), "plan {q}: {}", view(v));
            let faults = [
                UnitRead {
                    words: TableAt {
                        at: words.at + 1,
                        ..words
                    },
                    ..w
                },
                UnitRead {
                    per: if per == 1 { 4 } else { 1 },
                    ..w
                },
                UnitRead {
                    live: w.live + 1,
                    ..w
                },
                UnitRead {
                    page: w.page + 1,
                    ..w
                },
            ];
            for (i, w) in faults.iter().enumerate() {
                assert!(
                    !reads_units_x(&p.frame, v, w),
                    "fault {i} passed in plan {q}: {}",
                    view(v)
                );
            }
            n += 1;
            several += usize::from(per > 1);
        }
    }
    (n, several)
}

/// The same of every plan whose records have rows, each by itself, with its forms printed; and no
/// plan without rows but a copy names a unit of a state. The plans with reads by one of several
/// words a request, by their sizes, and how many each has.
pub fn check_all(p: &ReadPlans) -> Vec<(BatchBucketWire, usize)> {
    let mut several = vec![];
    let d = &p.deployment;
    let serves: Vec<usize> = (0..p.plans.len())
        .filter(|q| matches!(p.plans[*q].role, PlanRole::Serving(_)))
        .collect();
    let units: BTreeSet<u64> = serves.iter().flat_map(|q| state_buffers(d, *q)).collect();
    assert!(!units.is_empty(), "no store of states");
    for (q, plan) in p.plans.iter().enumerate() {
        match &plan.role {
            PlanRole::Serving(class) => {
                for ((_, way, v), (n, at)) in forms(d, &[q]) {
                    println!("plan {q} {way} {n} times, first at {at:?}: {v}");
                }
                let (n, more) = check(d, &[q]);
                assert!(n > 0, "plan {q} reads no state");
                println!("plan {q}, {class:?}: {n} reads of a state, and {more} by one of several words a request");
                several.extend((more > 0).then_some((*class, more)));
            }
            PlanRole::MovesPages { .. } | PlanRole::MovesState { .. } => {}
            role => {
                let events = d.plans[q]
                    .units
                    .iter()
                    .flat_map(|u| &d.contracts[u.contract.0 as usize].events);
                let mut cells = events
                    .flat_map(|e| e.reads.iter().chain(&e.writes))
                    .flat_map(|v| v.cells.iter().chain(&v.write_units));
                assert!(
                    cells.all(|c| !units.contains(&c.buffer.0)),
                    "plan {q} has no rows and names a state: {role:?}"
                );
            }
        }
    }
    several
}
