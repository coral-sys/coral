//! The plans that update the block table, as a session reads them when it opens (`open_table`), on
//! Llama 3.1 8B on one and on two GPUs and on the tiny plans: accepted with the table that the
//! plans were built for, with a plan for each length that a run may have. Controls, each refused by
//! its own fault: a table one word wider or one row longer; a length without a plan; the length of
//! a run and its first word in each other's place; an upload that begins one word late, or whose
//! place counts bytes; a fill of another length; a staging slot longer than its run; a first word
//! whose range leaves out the last run; a second value for a parameter that no run sets; two
//! uploads to one GPU; a copy between devices outside a unit's one launch; a length that goes to
//! another buffer; a serving plan in the list, or an update plan left out of it; an update that
//! calls a collective; a second GPU's run that is not the first one's; and a second writer of the
//! table. And what an update plan states of the table holds of every run of the pool's pages
//! (`table_facts`): a page past the plan's count, a fact that some page breaks (at either end,
//! between them after a guard, on the last GPU alone), one that the upload's start does not have,
//! and a fill that does not say what it copies are refused. And what the load plan states of the
//! table holds of the zeros that it copies there (`load_ints`): a false fact, and the table's block
//! taken for a weight's, and a fill that does not say what it copies, are refused.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_execution::session::opened::load_ints::{check_load_ints, LoadIntsCause};
use coral_plan_analysis::event_tiles::list_events;
use coral_plan_ir::each_part::Sequential;
use coral_runtime_table_checks::staged_facts::block_table::BlockTable;
use coral_runtime_table_checks::staged_facts::carried::table_facts::{CopyRefused, RunFactCause};
use coral_runtime_table_checks::staged_facts::table_open::{open_table, TableFault, UpdatePlan};
use coral_runtime_table_checks::staged_facts::table_words::WriteRefused;
use coral_runtime_runner::loader::entry::ArrayLayout;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{
    AffineData, ArgData, AssertData, DeploymentData, EventData, LinearData, VarData,
};
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_test_plans::llama::{pages, plans};
use coral_test_plans::read::{only, ReadPlans};
use coral_test_plans::tiny::paged::{build_paged, PAGES};
use std::sync::LazyLock;

/// The tiny plans, built once.
static SMALL: LazyLock<Result<ReadPlans, String>> = LazyLock::new(build_paged);

/// A deployment, with its table's rows and words a row, and its GPUs.
pub(super) struct Case {
    pub(super) name: &'static str,
    pub(super) deployment: &'static DeploymentData,
    /// The plans that update the table, the shortest run first.
    updates: Vec<usize>,
    load: usize,
    pub(super) size: (usize, usize),
    pub(super) gpus: usize,
    /// The pages of its pool.
    pool: u32,
}

fn case(
    name: &'static str,
    p: &'static ReadPlans,
    size: (usize, usize),
    gpus: usize,
    pool: u32,
) -> Case {
    let at = |f: fn(&PlanRole) -> bool| -> Vec<usize> {
        p.plans
            .iter()
            .enumerate()
            .filter(|(_, o)| f(&o.role))
            .map(|(q, _)| q)
            .collect()
    };
    let load = at(|r| matches!(r, PlanRole::Load))[0];
    Case {
        name,
        deployment: &p.deployment,
        updates: at(|r| matches!(r, PlanRole::Update { .. })),
        load,
        size,
        gpus,
        pool,
    }
}

/// The tiny plans alone: a test of these does not wait for the 8B's.
pub(super) fn tiny() -> Case {
    case(
        "tiny",
        SMALL.as_ref().expect("plans"),
        (32, 16),
        1,
        PAGES as u32,
    )
}

pub(super) fn cases() -> [Case; 3] {
    [
        case(
            "8B, one GPU",
            plans(1).expect("plans"),
            (32, 8192),
            1,
            pages(1),
        ),
        case(
            "8B, two GPUs",
            plans(2).expect("plans"),
            (32, 8192),
            2,
            pages(2),
        ),
        tiny(),
    ]
}

impl Case {
    fn opened(
        &self,
        d: &DeploymentData,
        qs: &[usize],
        size: (usize, usize),
    ) -> Result<Vec<UpdatePlan>, TableFault> {
        let t = BlockTable::open(self.pool, size.0, size.1).expect("a table");
        open_table(
            d,
            Some((qs, &t)),
            self.load,
            &list_events(d, &Sequential, &mut 0).expect("each event of the plans has a list"),
            &mut 0,
        )
    }

    /// Why `d` is refused with the case's own table and update plans.
    fn why(&self, d: &DeploymentData) -> Option<TableFault> {
        self.opened(d, &self.updates, self.size).err()
    }

    /// The deployment for a control to change: the updates, the load and the first plan, which is
    /// of steps. It opens as it is, so what refuses it is the change.
    fn small(&self) -> DeploymentData {
        let keep: Vec<usize> = self.updates.iter().copied().chain([self.load, 0]).collect();
        let d = only(self.deployment, &keep);
        assert_eq!(self.why(&d), None, "{}: as it is", self.name);
        d
    }

    /// [`Case::small`] with one thing changed.
    fn with(&self, change: impl FnOnce(&mut DeploymentData)) -> DeploymentData {
        let mut d = self.small();
        change(&mut d);
        d
    }
}

/// Argument `at` of the copy that unit `u` of plan `q` launches: 1 is where the bytes go, 2 is how
/// many.
fn term(d: &mut DeploymentData, q: usize, u: usize, at: usize) -> &mut AffineData {
    let k = d.plans[q].units[u].contract.0 as usize;
    match &mut d.contracts[k].events[0].launches[0].args[at] {
        ArgData::Ptr { offset: a, .. } | ArgData::Scalar { value: a, .. } => a,
        _ => panic!("a copy's argument"),
    }
}

#[test]
fn each_run_length_has_a_plan_that_sends_it_to_every_gpu() {
    for c in cases() {
        let us = c
            .opened(c.deployment, &c.updates, c.size)
            .unwrap_or_else(|e| panic!("{}: {e:?}", c.name));
        assert_eq!(
            us.iter().map(|u| u.rows).collect::<Vec<_>>(),
            [1, 2, 4, 8, 16, 32],
            "{}",
            c.name
        );
        for (u, q) in us.iter().zip(&c.updates) {
            assert_eq!(
                (u.plan, u.first, u.copies.len()),
                (*q, ParamIx(1), c.gpus),
                "{}",
                c.name
            );
            // Each GPU's copy has its own slot and its own inbox: a record has one part for each.
            for (i, x) in u.copies.iter().enumerate() {
                assert_eq!(
                    (x.table.0, x.fill, x.upload),
                    (i as u64, 2 * i, 2 * i + 1),
                    "{}",
                    c.name
                );
                assert!(
                    u.copies[..i]
                        .iter()
                        .all(|b| b.inbox != x.inbox && b.slot != x.slot),
                    "{}",
                    c.name
                );
            }
        }
    }
}

#[test]
fn a_table_of_another_size_is_refused() {
    for c in cases() {
        let q = c.updates[0];
        for size in [(c.size.0, c.size.1 + 1), (c.size.0 + 1, c.size.1)] {
            let why = c.opened(c.deployment, &c.updates, size).err();
            assert_eq!(
                why,
                Some(TableFault::Size { plan: q, unit: 1 }),
                "{}: {size:?}",
                c.name
            );
        }
        // The same bytes with rows twice as long: the shortest run is half a row.
        let why = c
            .opened(c.deployment, &c.updates, (c.size.0 / 2, 2 * c.size.1))
            .err();
        assert_eq!(why, Some(TableFault::Rows { plan: q }), "{}", c.name);
        // And with rows half as long: the shortest run is two rows, and none sends one.
        let why = c
            .opened(c.deployment, &c.updates, (2 * c.size.0, c.size.1 / 2))
            .err();
        assert_eq!(why, Some(TableFault::NoLength(1)), "{}", c.name);
    }
}

/// The upload's place and its length in each other's place, a place one word late or counted in
/// bytes, and a fill of another length.
#[test]
fn a_launch_that_moves_another_run_is_refused() {
    let longer = |a: &mut AffineData| a.linear.constant *= 2;
    for c in cases() {
        let q = c.updates[0];
        let upload = Some(TableFault::Upload { plan: q, unit: 1 });
        let swapped = c.with(|d| {
            let place = term(d, q, 1, 1).clone();
            let length = std::mem::replace(term(d, q, 1, 2), place);
            *term(d, q, 1, 1) = length;
        });
        assert_eq!(c.why(&swapped), upload, "{}: swapped", c.name);
        assert_eq!(
            c.why(&c.with(|d| term(d, q, 1, 1).linear.constant = 4)),
            upload,
            "{}: one word late",
            c.name
        );
        assert_eq!(
            c.why(&c.with(|d| term(d, q, 1, 1).linear.terms[0].0 = 1)),
            upload,
            "{}: in bytes",
            c.name
        );
        let fill = Some(TableFault::Fill { plan: q, unit: 1 });
        assert_eq!(
            c.why(&c.with(|d| longer(term(d, q, 0, 2)))),
            fill,
            "{}: a longer fill",
            c.name
        );
    }
}

/// An update goes out right before a step and is not waited for, so it may not call the other GPUs:
/// neither its fill nor its upload.
#[test]
fn an_update_with_a_collective_is_refused() {
    for c in cases() {
        let q = c.updates[0];
        for unit in [0, 1] {
            let joined = c.with(|d| {
                let k = d.plans[q].units[unit].contract.0 as usize;
                d.contracts[k].events[0].launches[0].comm = Some(0);
            });
            assert_eq!(
                c.why(&joined),
                Some(TableFault::Collective { plan: q, unit }),
                "{}",
                c.name
            );
        }
    }
}

/// A slot of a run's length and more: the runner refuses an upload that leaves a part of its slot,
/// so the session would refuse the step.
#[test]
fn a_slot_longer_than_its_run_is_refused() {
    for c in cases() {
        let q = c.updates[0];
        let us = c
            .opened(c.deployment, &c.updates, c.size)
            .expect("the plans");
        let d = c.with(|d| {
            let f = &mut d.plans[q].frame;
            let a = f.buffers[us[0].copies[0].slot.0 as usize].alloc as usize;
            f.allocs[a].tiles.push(LinearData {
                constant: 4,
                terms: vec![],
                stride_terms: vec![],
            });
            f.buffers[us[0].copies[0].slot.0 as usize].count += 1;
        });
        assert_eq!(
            c.why(&d),
            Some(TableFault::Fill { plan: q, unit: 1 }),
            "{}",
            c.name
        );
    }
}

/// A range that leaves out the last place of a run, and a second value for a parameter that no run
/// sets.
#[test]
fn ranges_that_leave_out_a_run_are_refused() {
    for c in cases() {
        let q = c.updates[0];
        let short = c.with(|d| d.plans[q].frame.params[1].1 -= 1);
        assert_eq!(
            c.why(&short),
            Some(TableFault::Param { plan: q, param: 1 }),
            "{}",
            c.name
        );
        let loose = c.with(|d| d.plans[q].frame.params[2].1 = 1);
        assert_eq!(
            c.why(&loose),
            Some(TableFault::Param { plan: q, param: 2 }),
            "{}",
            c.name
        );
    }
}

/// On two GPUs the second upload has to send the run that the first one sends, and to the other
/// GPU: another place or length is refused, and so is the first GPU's table.
#[test]
fn each_gpu_gets_the_run_once() {
    let [_, c, _] = cases();
    let q = c.updates[0];
    let us = c
        .opened(c.deployment, &c.updates, c.size)
        .expect("the plans");
    let (gpu1, other) = (
        us[0].copies[1],
        Some(TableFault::OtherRun { plan: q, unit: 3 }),
    );
    let place = c.with(|d| term(d, q, 3, 1).linear.terms[0].1 = VarData::Param(ParamIx(2)));
    assert_eq!(c.why(&place), other, "its place from another parameter");
    // Twice the rows, with a fill, a slot and an inbox of that length: a run in itself, but not the
    // first GPU's.
    let longer = c.with(|d| {
        for unit in [gpu1.fill, gpu1.upload] {
            term(d, q, unit, 2).linear.constant *= 2;
        }
        let f = &mut d.plans[q].frame;
        for b in [gpu1.slot, gpu1.inbox] {
            let b = &mut f.buffers[b.0 as usize];
            let constant = (4 * us[0].rows * c.size.1) as i64;
            f.allocs[b.alloc as usize].tiles.push(LinearData {
                constant,
                terms: vec![],
                stride_terms: vec![],
            });
            b.count += 1;
        }
    });
    assert_eq!(c.why(&longer), other, "twice as long");
    let twice = c.with(|d| {
        // Both tables on the first GPU.
        let f = &mut d.plans[q].frame;
        let (a, b) = (f.buffers[0].alloc as usize, f.buffers[1].alloc as usize);
        f.allocs[b].device = f.allocs[a].device;
    });
    assert_eq!(c.why(&twice), Some(TableFault::OneGpu { plan: q, unit: 3 }));
}

/// A unit more that copies from another device, not in its first launch: whatever it moves, no run
/// accounts for it.
#[test]
fn a_copy_outside_a_units_one_launch_is_refused() {
    for c in cases() {
        let q = c.updates[0];
        let unit = c.deployment.plans[q].units.len();
        let d = c.with(|d| {
            let mut u = d.plans[q].units[1].clone();
            let mut k = d.contracts[u.contract.0 as usize].clone();
            let e = &mut k.events[0];
            // It writes nothing, so that only the copy itself is there to find.
            e.reads.clear();
            e.writes.clear();
            let mut first = e.launches[0].clone();
            first.peer = None;
            e.launches.insert(0, first);
            u.contract.0 = d.contracts.len() as u64;
            d.contracts.push(k);
            d.plans[q].units.push(u);
        });
        assert_eq!(
            c.why(&d),
            Some(TableFault::Upload { plan: q, unit }),
            "{}",
            c.name
        );
    }
}

/// The plan of one length sends its run to another buffer than the others, on the last GPU: a copy
/// of the table that nobody reads.
#[test]
fn every_length_goes_to_the_same_tables() {
    for c in cases() {
        let (q, unit, table) = (c.updates[2], 2 * c.gpus - 1, c.gpus - 1);
        let d = c.with(|d| {
            let f = &mut d.plans[q].frame;
            let (mut buffer, new) = (f.buffers[table].clone(), BufferIx(f.buffers.len() as u64));
            let place = f.allocs[buffer.alloc as usize].clone();
            buffer.alloc = f.allocs.len() as u64;
            f.allocs.push(place);
            f.buffers.push(buffer);
            let k = d.plans[q].units[unit].contract.0 as usize;
            let e = &mut d.contracts[k].events[0];
            if let ArgData::Ptr { buffer, .. } = &mut e.launches[0].args[1] {
                *buffer = new;
            }
            let write = &mut e.writes[0];
            write
                .cells
                .iter_mut()
                .chain(&mut write.write_units)
                .for_each(|x| x.buffer = new);
        });
        assert_eq!(
            c.why(&d),
            Some(TableFault::OtherCopies { plan: q }),
            "{}",
            c.name
        );
    }
}

/// The list of the update plans: a length left out, a serving plan among them, none, or a number
/// past the last plan.
#[test]
fn the_list_must_have_the_update_plans_and_all_of_them() {
    for c in cases() {
        let of = |qs: &[usize]| c.opened(c.deployment, qs, c.size).err();
        for (i, rows) in [1, 2, 4, 8, 16, 32].into_iter().enumerate() {
            let mut qs = c.updates.clone();
            qs.remove(i);
            assert_eq!(of(&qs), Some(TableFault::NoLength(rows)), "{}", c.name);
        }
        assert!(
            matches!(of(&[0]), Some(TableFault::Upload { plan: 0, .. })),
            "{}: {:?}",
            c.name,
            of(&[0])
        );
        assert_eq!(of(&[]), Some(TableFault::NoCopy), "{}", c.name);
        let n = c.deployment.plans.len();
        assert_eq!(of(&[n]), Some(TableFault::NoPlan(n)), "{}", c.name);
    }
}

/// The check of `table_words`, as `open_table` hands its refusals on: a second writer.
#[test]
fn a_second_writer_is_refused() {
    for c in cases() {
        let t = BlockTable::open(c.pool, c.size.0, c.size.1).expect("a table");
        let written = open_table(
            c.deployment,
            Some((&c.updates, &t)),
            0,
            &list_events(c.deployment, &Sequential, &mut 0)
                .expect("each event of the plans has a list"),
            &mut 0,
        )
        .err();
        let why = WriteRefused {
            plan: c.load,
            buffer: 0,
        };
        assert_eq!(
            written,
            Some(TableFault::Written(why)),
            "{}: the load is not the load",
            c.name
        );
    }
}

/// The one event of unit `u` of plan `q`.
fn event(d: &mut DeploymentData, q: usize, u: usize) -> &mut EventData {
    let k = d.plans[q].units[u].contract.0 as usize;
    &mut d.contracts[k].events[0]
}

/// The fact that the upload `e` states of the table, with `constant + factor * word` as its
/// conclusion.
fn table_fact(e: &EventData, constant: i64, factor: i64) -> AssertData {
    let mut f = e.int_post[0].clone();
    match &mut f {
        AssertData::AllHold { conclusion, .. } => {
            conclusion.linear = LinearData {
                constant,
                terms: vec![],
                stride_terms: vec![],
            };
            conclusion.words[0].0 = factor;
        }
        _ => panic!("the table's fact"),
    }
    f
}

/// Facts that a run of the pool's pages may break, stated by the first and by the last update plan,
/// on each GPU alone.
#[test]
fn a_fact_that_some_page_breaks_is_refused() {
    for c in cases() {
        let last = c.pool as i64 - 1;
        let mut d = c.small();
        for q in [c.updates[0], c.updates[5]] {
            for unit in (0..c.gpus).map(|g| 2 * g + 1) {
                let at = event(&mut d, q, unit).int_post.len();
                // `f` stated before and after the upload, or after it alone; then the plans are as
                // they were.
                let mut with = |before: bool, f: &dyn Fn(&EventData) -> AssertData| {
                    let e = event(&mut d, q, unit);
                    let f = f(e);
                    if before {
                        e.int_pre.push(f.clone());
                    }
                    e.int_post.push(f);
                    let why = c.why(&d);
                    let e = event(&mut d, q, unit);
                    if before {
                        e.int_pre.pop();
                    }
                    e.int_post.pop();
                    why
                };
                let no = |why| {
                    Some(TableFault::States {
                        plan: q,
                        unit,
                        why: CopyRefused::Fact(at, why),
                    })
                };
                let name = format!("{}, plan {q}, unit {unit}", c.name);
                // Each word is at least 0 and at most the last page: every page meets both.
                assert_eq!(with(true, &|e| table_fact(e, 0, 1)), None, "{name}");
                assert_eq!(with(true, &|e| table_fact(e, last, -1)), None, "{name}");
                // At least 1, which page 0 breaks; and below the last page, which that page breaks.
                assert_eq!(
                    with(true, &|e| table_fact(e, -1, 1)),
                    no(RunFactCause::Page),
                    "{name}"
                );
                assert_eq!(
                    with(true, &|e| table_fact(e, last - 1, -1)),
                    no(RunFactCause::Page),
                    "{name}"
                );
                // The upload's start does not have it, so a word that the run leaves alone may
                // break it.
                assert_eq!(
                    with(false, &|e| table_fact(e, -1, 1)),
                    no(RunFactCause::Before),
                    "{name}"
                );
                assert_eq!(
                    with(false, &|e| table_fact(e, last + 5, -1)),
                    no(RunFactCause::Before),
                    "{name}"
                );
                // It holds of page 0 and of the last page, where its guard fails, and of no page
                // between.
                let guarded = with(true, &|e| {
                    let (low, high) = (table_fact(e, -1, 1), table_fact(e, last - 1, -1));
                    let mut f = table_fact(e, -1, 0);
                    if let (
                        AssertData::AllHold { guards, .. },
                        AssertData::AllHold {
                            conclusion: low, ..
                        },
                        AssertData::AllHold {
                            conclusion: high, ..
                        },
                    ) = (&mut f, low, high)
                    {
                        *guards = vec![low, high];
                    }
                    f
                });
                assert_eq!(guarded, no(RunFactCause::Before), "{name}");
                // The word twice: the two factors are not one.
                let twice = with(true, &|e| {
                    let mut f = table_fact(e, 0, 1);
                    if let AssertData::AllHold { conclusion, .. } = &mut f {
                        conclusion.words.push(conclusion.words[0].clone());
                    }
                    f
                });
                assert_eq!(twice, no(RunFactCause::Form), "{name}");
            }
        }
    }
}

/// A pool of one page more than the plans count: the plans state that each word is below their
/// count.
#[test]
fn a_pool_past_the_plans_page_count_is_refused() {
    for c in cases() {
        let plan = c.updates[0];
        let t = BlockTable::open(c.pool + 1, c.size.0, c.size.1).expect("a table");
        let why = open_table(
            c.deployment,
            Some((&c.updates, &t)),
            c.load,
            &list_events(c.deployment, &Sequential, &mut 0)
                .expect("each event of the plans has a list"),
            &mut 0,
        )
        .err();
        let page = |fact| {
            Some(TableFault::States {
                plan,
                unit: 1,
                why: CopyRefused::Fact(fact, RunFactCause::Page),
            })
        };
        assert!((0..2).any(|i| why == page(i)), "{}: {why:?}", c.name);
    }
}

/// A fill that does not state that the slot has the inbox's words, on each GPU alone.
#[test]
fn a_fill_that_does_not_say_what_it_copies_is_refused() {
    for c in cases() {
        let q = c.updates[3];
        for unit in (0..c.gpus).map(|g| 2 * g) {
            let no = Some(TableFault::States {
                plan: q,
                unit,
                why: CopyRefused::Fill,
            });
            assert_eq!(
                c.why(&c.with(|d| event(d, q, unit).int_post.clear())),
                no,
                "{}: nothing",
                c.name
            );
            let one = c.with(|d| drop(event(d, q, unit).int_post.pop()));
            assert_eq!(c.why(&one), no, "{}: one side of the equality", c.name);
            let short = c.with(|d| {
                for f in &mut event(d, q, unit).int_post {
                    if let AssertData::AllHold { bounds, .. } = f {
                        bounds[0].constant -= 1;
                    }
                }
            });
            assert_eq!(c.why(&short), no, "{}: all words but the last", c.name);
            // Its fact names the inbox, and it reads the slot.
            let other = c.with(|d| {
                let e = event(d, q, unit);
                let slot = e.writes[0].write_units[0].buffer;
                e.reads[0].cells[0].buffer = slot;
            });
            assert_eq!(c.why(&other), no, "{}: it reads another buffer", c.name);
        }
    }
}

/// The host buffers that get a weight's bytes: those that the load plan's entry facts are about.
fn weights(d: &DeploymentData, load: usize) -> Vec<(usize, ArrayLayout)> {
    let of = |(i, a): (usize, &AssertData)| match a {
        AssertData::Stores { view, .. } => (
            i,
            ArrayLayout {
                buffer: view.cells[0].buffer.0,
                width: 1,
                count: 1,
                codec: 0,
                key: (0, 0),
                scales: None,
            },
        ),
        _ => panic!("an entry fact of the load plan that is no weight"),
    };
    d.plans[load].entry.iter().enumerate().map(of).collect()
}

#[test]
fn what_the_load_states_of_the_table_holds_of_its_zeros() {
    for case in cases() {
        let found = weights(case.deployment, case.load);
        assert_eq!(
            check_load_ints(case.deployment, case.load, &found),
            Ok(()),
            "{}",
            case.name
        );
        // The units that state such a fact: one upload a GPU, or this test shows nothing.
        let states = |d: &DeploymentData, u: usize| {
            let e = &d.contracts[d.plans[case.load].units[u].contract.0 as usize].events[0];
            !e.int_post.is_empty() && e.launches.iter().any(|l| l.peer.is_some())
        };
        let units: Vec<usize> = (0..case.deployment.plans[case.load].units.len())
            .filter(|u| states(case.deployment, *u))
            .collect();
        assert_eq!(units.len(), case.gpus, "{}", case.name);
        let at = units[0];
        let contract = case.deployment.plans[case.load].units[at].contract.0 as usize;
        // One more fact, which is false whatever the words are.
        let wrong = case.with(|d| {
            let less = AffineData {
                linear: LinearData {
                    constant: -1,
                    terms: vec![],
                    stride_terms: vec![],
                },
                words: vec![],
            };
            let fact = AssertData::AllHold {
                rank: 0,
                bounds: vec![],
                guards: vec![],
                conclusion: less,
            };
            d.contracts[contract].events[0].int_post.push(fact);
        });
        assert_eq!(
            check_load_ints(&wrong, case.load, &found),
            Err((at, LoadIntsCause::Fact)),
            "{}",
            case.name
        );
        // The slot that the upload reads, and the fill that writes it.
        let slot = case.deployment.contracts[contract].events[0].reads[0].cells[0].buffer;
        let fills = case.deployment.plans[case.load]
            .units
            .iter()
            .map(|u| &case.deployment.contracts[u.contract.0 as usize].events[0]);
        let fill = fills
            .clone()
            .find(|e| e.writes.iter().any(|v| v.cells[0].buffer == slot))
            .expect("a fill");
        // The fill does not say what it copies: nothing then ties the slot to the block of zeros.
        let mut filled = case.deployment.plans[case.load]
            .units
            .iter()
            .map(|u| u.contract.0 as usize);
        let by = filled
            .find(|c| {
                case.deployment.contracts[*c].events[0]
                    .writes
                    .iter()
                    .any(|v| v.cells[0].buffer == slot)
            })
            .expect("a fill");
        let silent = case.with(|d| d.contracts[by].events[0].int_post.clear());
        assert_eq!(
            check_load_ints(&silent, case.load, &found),
            Err((at, LoadIntsCause::Fill)),
            "{}",
            case.name
        );
        // The block of zeros taken for a weight's file: the fill reads it.
        let mut more = found;
        more.push((
            0,
            ArrayLayout {
                buffer: fill.reads[0].cells[0].buffer.0,
                width: 1,
                count: 1,
                codec: 0,
                key: (0, 0),
                scales: None,
            },
        ));
        assert_eq!(
            check_load_ints(case.deployment, case.load, &more),
            Err((at, LoadIntsCause::Weight)),
            "{}",
            case.name
        );
    }
}
