//! The engine's block table against every plan, as a session compares them when it opens
//! (`check_table_reads`), on Llama 3.1 8B on one and on two GPUs and on the tiny plans: accepted
//! with the table that the plans were built for. Controls, each refused by its own fault: a table
//! one word wider; one of the same bytes with rows half as many and twice as long; two units of one
//! plan that read it with two widths; one word of an entry fact, of a fact of the new rows or of a
//! write with another width; a word of another kind; more batched requests than the table has rows.
//! That each cache finds its pages in a table at all, and in its own store's, is `table_of`.
//!
//! And who writes it (`check_table_writers`): the updates and the load alone; with any of them left
//! out of the list it is refused.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_analysis::event_tiles::list_events;
use coral_plan_ir::each_part::Sequential;
use coral_runtime_table_checks::staged_facts::table_words::{
    check_table_reads, check_table_writers, ReadFault, ReadRefused, TableShape, WriteRefused,
};
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData, WordData};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::BufferIx;
use coral_test_plans::llama::plans;
use coral_test_plans::read::{only, ReadPlans};
use coral_test_plans::tiny::paged::build_paged;
use std::sync::LazyLock;

/// The tiny plans, built once.
static SMALL: LazyLock<Result<ReadPlans, String>> = LazyLock::new(build_paged);

/// A deployment, with its table's rows and words a row, and its GPUs, whose copies are buffers 0
/// and on in every plan.
struct Case {
    name: &'static str,
    d: &'static DeploymentData,
    /// The plans that write the table: the load and the updates.
    writers: Vec<usize>,
    size: (usize, usize),
    gpus: u64,
}

fn cases() -> [Case; 3] {
    let of = |name, p: &'static ReadPlans, size, gpus| {
        let writes = |r: &PlanRole| matches!(r, PlanRole::Load | PlanRole::Update { .. });
        let writers = p
            .plans
            .iter()
            .enumerate()
            .filter(|(_, o)| writes(&o.role))
            .map(|(q, _)| q)
            .collect();
        Case {
            name,
            d: &p.deployment,
            writers,
            size,
            gpus,
        }
    };
    [
        of("8B, one GPU", plans(1).expect("plans"), (32, 8192), 1),
        of("8B, two GPUs", plans(2).expect("plans"), (32, 8192), 2),
        of("tiny", SMALL.as_ref().expect("plans"), (32, 16), 1),
    ]
}

impl Case {
    /// The deployment for a control to change: its first two plans, which are of steps. It passes
    /// as it is, so what refuses it is the change.
    fn small(&self) -> DeploymentData {
        let d = only(self.d, &[0, 1]);
        assert_eq!(
            checked(&d, self.gpus, self.size),
            Ok(()),
            "{}: as it is",
            self.name
        );
        d
    }
}

fn checked(
    d: &DeploymentData,
    gpus: u64,
    (rows, width): (usize, usize),
) -> Result<(), ReadRefused> {
    check_table_reads(
        d,
        &TableShape {
            buffers: (0..gpus).map(BufferIx).collect(),
            rows,
            width,
        },
    )
}

fn refused(plan: usize, why: ReadFault) -> Result<(), ReadRefused> {
    Err(ReadRefused { plan, why })
}

#[test]
fn every_plan_reads_the_table_as_the_engine_writes_it() {
    for c in cases() {
        assert_eq!(checked(c.d, c.gpus, c.size), Ok(()), "{}", c.name);
    }
}

/// A table with other rows: its words lie elsewhere than where the plans look, whatever its size.
#[test]
fn a_table_of_another_width_is_refused() {
    for Case {
        name,
        d,
        size: (rows, width),
        gpus,
        ..
    } in cases()
    {
        for other in [
            (rows, width + 1),
            (rows / 2, 2 * width),
            (2 * rows, width / 2),
        ] {
            assert_eq!(
                checked(d, gpus, other),
                refused(0, ReadFault::Width),
                "{name}: {other:?}"
            );
        }
    }
}

/// The first word of `a` that loads GPU 0's table by row and page, changed.
fn change(a: &mut AffineData, by: fn(&mut WordData)) -> bool {
    let word = a
        .words
        .iter_mut()
        .find(|(_, w)| w.buffer.0 == 0 && w.index.terms.len() == 2);
    word.map(|(_, w)| by(w)).is_some()
}

fn wider(w: &mut WordData) {
    w.index.terms[0].0 += 1;
}

/// Changes one word of the last unit of plan 1 that reads the table: of its cache fact, or of its
/// facts of the new rows. The other units keep theirs, so two units of one plan read one table in
/// two ways.
fn change_unit(d: &mut DeploymentData, cache: bool, by: fn(&mut WordData)) -> bool {
    let units: Vec<usize> = d.plans[1]
        .units
        .iter()
        .map(|u| u.contract.0 as usize)
        .collect();
    units.iter().rev().any(|k| {
        d.contracts[*k]
            .events
            .iter_mut()
            .flat_map(|e| e.int_pre.iter_mut())
            .any(|a| match a {
                AssertData::Apart { right, .. } if cache => {
                    // Its bound of the pages goes with the width, or it is no cache fact.
                    let done = change(&mut right.value, by);
                    right.bounds[1].constant = right.value.words[0].1.index.terms[0].0;
                    done
                }
                AssertData::AllHold {
                    guards, conclusion, ..
                } if !cache => guards.iter_mut().any(|g| change(g, by)) || change(conclusion, by),
                _ => false,
            })
    })
}

#[test]
fn two_units_that_read_the_table_with_two_widths_are_refused() {
    for c in cases() {
        for cache in [true, false] {
            let mut d = c.small();
            assert!(
                change_unit(&mut d, cache, wider),
                "{}: a unit that reads the table",
                c.name
            );
            assert_eq!(
                checked(&d, c.gpus, c.size),
                refused(1, ReadFault::Width),
                "{}: cache fact {cache}",
                c.name
            );
        }
    }
}

/// One entry fact finds its pages by another width, or reads them as words of another kind.
#[test]
fn one_entry_fact_that_reads_the_table_otherwise_is_refused() {
    let unsigned: fn(&mut WordData) = |w| w.kind = WordKindData::U32;
    for c in cases() {
        for by in [wider, unsigned] {
            let mut d = c.small();
            let done = d.plans[1].entry.iter_mut().any(|a| match a {
                AssertData::Stores { view, .. } => {
                    view.cells.iter_mut().any(|x| change(&mut x.offset, by))
                }
                _ => false,
            });
            assert!(done, "{}: a paged entry fact", c.name);
            assert_eq!(
                checked(&d, c.gpus, c.size),
                refused(1, ReadFault::Width),
                "{}",
                c.name
            );
        }
    }
}

/// A write that finds its page by the table, as one that places new rows by page would. The plans
/// here write by the slots that the record brings, so the word is put there: the page word of the
/// plan's own entry fact, first as it is and then with another width, once in the cell of a write
/// and once in its write unit.
#[test]
fn a_write_that_finds_its_page_by_another_width_is_refused() {
    for c in cases() {
        let page = c.d.plans[1].entry.iter().find_map(|a| match a {
            AssertData::Stores { view, .. } => view.cells[0].offset.words.first().cloned(),
            _ => None,
        });
        let page = page.expect("a paged entry fact");
        for (unit, wide, want) in [
            (false, false, Ok(())),
            (false, true, refused(1, ReadFault::Width)),
            (true, false, Ok(())),
            (true, true, refused(1, ReadFault::Width)),
        ] {
            let mut d = c.small();
            // The last unit that writes: its contract is no other plan's before plan 1.
            let units: Vec<usize> = d.plans[1]
                .units
                .iter()
                .map(|u| u.contract.0 as usize)
                .collect();
            let shared = |k: &usize| {
                c.d.plans[0]
                    .units
                    .iter()
                    .any(|u| u.contract.0 as usize == *k)
            };
            let k = units
                .iter()
                .rev()
                .find(|k| !shared(k) && !c.d.contracts[**k].events[0].writes.is_empty());
            let write = &mut d.contracts[*k.expect("a unit that writes")].events[0].writes[0];
            let cells = if unit {
                &mut write.write_units
            } else {
                &mut write.cells
            };
            let mut word = page.clone();
            if wide {
                wider(&mut word.1);
            }
            cells[0].offset.words.push(word);
            assert_eq!(
                checked(&d, c.gpus, c.size),
                want,
                "{}: write unit {unit}, wider {wide}",
                c.name
            );
        }
    }
}

/// The plan's own range of its batched requests goes past the table's last row.
#[test]
fn more_batched_requests_than_rows_are_refused() {
    for c in cases() {
        let mut d = c.small();
        d.plans[0].frame.params[2].1 = c.size.0 as i64 + 1;
        assert_eq!(
            checked(&d, c.gpus, c.size),
            refused(0, ReadFault::Rows),
            "{}",
            c.name
        );
    }
}

/// The updates and the load write the table, and no other plan does.
#[test]
fn only_the_listed_plans_write_the_table() {
    for c in cases() {
        let t = TableShape {
            buffers: (0..c.gpus).map(BufferIx).collect(),
            rows: c.size.0,
            width: c.size.1,
        };
        let checked = |writers: &[usize]| {
            check_table_writers(
                c.d,
                &t,
                writers,
                &list_events(c.d, &Sequential, &mut 0).expect("each event of the plans has a list"),
                &mut 0,
            )
        };
        assert!(c.writers.len() >= 2, "{}: the load and an update", c.name);
        assert_eq!(checked(&c.writers), Ok(()), "{}", c.name);
        for q in &c.writers {
            let others: Vec<usize> = c.writers.iter().copied().filter(|w| w != q).collect();
            let refused = Err(WriteRefused {
                plan: *q,
                buffer: 0,
            });
            assert_eq!(checked(&others), refused, "{}: plan {q} not listed", c.name);
        }
    }
}
