//! The plans that update the block table, one for each length of a run, on Llama 3.1 8B on one and
//! on two GPUs and on the tiny plans: the lengths are the engine's, each plan's slot and inbox are
//! exactly as long as its copies, and its run stays in the table wherever it may start. Over homes
//! as the session opens them, a record of every length has its arguments placed (`records_placed`)
//! from every row it may start at. Controls, each refused by its own name: a slot one row longer
//! than the run, two lengths under one home, two plans of one name, a range one row longer, a
//! record that starts outside its range, and a slot's home one byte shorter than the run.
use crate::names::{names_above, ranges_at_open};
use crate::plans;
use coral_runtime_execution::session::homes::opened::{AllocationRangesRefusal, SessionAllocations};
use coral_runtime_execution::session::homes::FrameFault;
use coral_runtime_table_checks::staged_facts::table_runs::slot_length_ok;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{check_runs, run_lengths, BuildError, PlanOut, PlanRole, Plans};
use coral_plan_verifier::accesses_in_frame::check_accesses_in_frame;
use coral_plan_ir::refusal::Refusal;
use coral_plan_schema::data::{ArgWire, DeploymentWire, DeviceKindWire, VarWire};
use coral_plan_schema::ids::ParamIxWire;
use coral_test_plans::homes::{allocation_range_list, shared_allocation_ranges};
use coral_test_plans::read::{checked, ReadPlans};
use coral_test_plans::tiny::paged::build_paged;
use std::collections::BTreeSet;
use std::sync::LazyLock;

/// The table's rows in every deployment here.
const ROWS: u64 = 32;

static SMALL: LazyLock<Result<ReadPlans, String>> = LazyLock::new(build_paged);

/// The deployments as the builder wrote them, each with its name, the words of a table's row and
/// its GPUs.
fn deployments() -> [(&'static str, &'static Plans, u64, usize); 3] {
    let small = SMALL.as_ref().expect("plans");
    [
        ("8B, one GPU", &plans(1).expect("plans").built, 8192, 1),
        ("8B, two GPUs", &plans(2).expect("plans").built, 8192, 2),
        ("tiny", &small.built, 16, 1),
    ]
}

/// The number of the update plan of runs of `rows` rows.
fn update(p: &Plans, rows: u64) -> usize {
    let role = PlanRole::Update {
        table: "table".into(),
        rows,
    };
    p.plans
        .iter()
        .position(|o| o.role == role)
        .expect("an update plan of this length")
}

fn runs_hold(d: &DeploymentWire, out: &[PlanOut]) -> Result<(), BuildError> {
    check_runs(&d.plans, &d.contracts, out)
}

#[test]
fn the_lengths_are_the_engines() {
    for rows in [1, 2, 12, 32, 128] {
        let engines: Vec<u64> = (0..=2 * rows)
            .filter(|n| slot_length_ok(*n, rows))
            .map(|n| n as u64)
            .collect();
        assert_eq!(run_lengths(rows as u64), engines, "{rows} rows");
    }
    assert!(
        !slot_length_ok(3, 32) && !run_lengths(32).contains(&3),
        "three rows are no length"
    );
}

#[test]
fn each_length_has_one_plan_whose_slot_is_its_upload() {
    for (name, p, width, gpus) in deployments() {
        let d = &p.deployment;
        assert_eq!(runs_hold(d, &p.plans), Ok(()), "{name}");
        let updates = p
            .plans
            .iter()
            .filter(|o| matches!(o.role, PlanRole::Update { .. }))
            .count();
        assert_eq!(updates, run_lengths(ROWS).len(), "{name}");
        let mut homes = BTreeSet::new();
        for rows in run_lengths(ROWS) {
            let at = update(p, rows);
            let (plan, bytes) = (&d.plans[at], (4 * width * rows) as i64);
            let pages = plan.frame.params[0];
            let start = (0, (width * (ROWS - rows)) as i64);
            assert_eq!(
                plan.frame.params,
                [pages, start, (0, 0), (0, 0), (ROWS as i64, ROWS as i64)],
                "{name}, {rows} rows"
            );
            assert_eq!(pages.0, pages.1, "{name}: one pool");
            // A fill, then its upload, for each GPU: each moves the whole run, the upload to the
            // run's first word.
            assert_eq!(plan.units.len(), 2 * gpus);
            for (u, unit) in plan.units.iter().enumerate() {
                let [event] = &d.contracts[unit.contract.0 as usize].events[..] else {
                    panic!("one event")
                };
                let [launch] = &event.launches[..] else {
                    panic!("one launch")
                };
                let on_host =
                    matches!(d.devices[launch.device as usize].kind, DeviceKindWire::Host);
                assert_eq!(on_host, u % 2 == 0, "{name}: unit {u}");
                let [ArgWire::Ptr { offset: from, .. }, ArgWire::Ptr { buffer, offset: to }, ArgWire::Scalar { value, .. }] =
                    &launch.args[..]
                else {
                    panic!("a copy's arguments")
                };
                assert!(
                    from.linear.constant == 0
                        && from.linear.terms.is_empty()
                        && from.words.is_empty()
                );
                assert!(
                    value.linear.constant == bytes
                        && value.linear.terms.is_empty()
                        && value.words.is_empty()
                );
                assert!(to.linear.constant == 0 && to.words.is_empty());
                match &to.linear.terms[..] {
                    [] => assert!(on_host),
                    [(4, VarWire::Param(x))] => {
                        assert_eq!((x.0, on_host, buffer.0), (1, false, u as u64 / 2))
                    }
                    _ => panic!("{name}: another place than the run's"),
                }
            }
            let staged = p.plans[at]
                .homes
                .iter()
                .filter(|(_, h, _)| matches!(h, Home::Slot(_) | Home::Inbox(_)));
            let mine: Vec<_> = staged.map(|(r, h, _)| (*r, h.clone())).collect();
            assert_eq!(
                mine.len(),
                2 * gpus,
                "{name}: a slot and an inbox for each GPU"
            );
            assert!(
                mine.into_iter().all(|h| homes.insert(h)),
                "{name}: {rows} rows share a home with another length"
            );
        }
    }
}

/// Control: the slot, or the inbox, of the one-row plan holds a row more than its copies move.
#[test]
fn a_slot_one_row_longer_than_its_run_is_refused() {
    for (name, p, width, _) in deployments() {
        let at = update(p, 1);
        for (rank, home, b) in p.plans[at]
            .homes
            .iter()
            .filter(|(_, h, _)| matches!(h, Home::Slot(_) | Home::Inbox(_)))
        {
            let mut d = p.deployment.clone();
            let alloc = d.plans[at].frame.buffers[b.0 as usize].alloc as usize;
            d.plans[at].frame.allocs[alloc].tiles[0].constant += 4 * width as i64;
            let why = BuildError::RunBytes {
                rank: *rank,
                home: format!("{home:?}"),
                bytes: Some(8 * width as i64),
            };
            assert_eq!(runs_hold(&d, &p.plans), Err(why), "{name}");
        }
    }
}

/// Controls on the one-row plan of the tiny deployment, one part wrong at a time: a slot's size, or
/// a copy's byte count, that is no one number; an allocation that is not there; no units, a unit
/// without its contract, no slot and no inbox; and a list of plans one longer than the list beside
/// it.
#[test]
fn a_run_that_is_not_known_whole_is_refused() {
    let p = &SMALL.as_ref().expect("plans").built;
    let at = update(p, 1);
    let fault = |change: &dyn Fn(&mut DeploymentWire, &mut Vec<PlanOut>)| {
        let (mut d, mut out) = (p.deployment.clone(), p.plans.clone());
        change(&mut d, &mut out);
        runs_hold(&d, &out)
    };
    assert_eq!(fault(&|_, _| ()), Ok(()));
    let (_, home, b) = p.plans[at]
        .homes
        .iter()
        .find(|(_, h, _)| matches!(h, Home::Slot(_)))
        .expect("a slot");
    let alloc = p.deployment.plans[at].frame.buffers[b.0 as usize].alloc as usize;
    let first = p.deployment.plans[at].units[0].contract.0 as usize;
    let bytes = |home: &Home, bytes| {
        Err(BuildError::RunBytes {
            rank: 0,
            home: format!("{home:?}"),
            bytes,
        })
    };
    let vary = (4, VarWire::Param(ParamIxWire(1)));
    let term = fault(&|d, _| {
        d.plans[at].frame.allocs[alloc].tiles[0]
            .terms
            .push(vary.clone())
    });
    assert_eq!(term, bytes(home, None), "a term in the slot's size");
    let stride = fault(&|d, _| {
        d.plans[at].frame.allocs[alloc].tiles[0]
            .stride_terms
            .push((0, 1))
    });
    assert_eq!(
        stride,
        bytes(home, None),
        "a stride term in the slot's size"
    );
    let gone = fault(&|d, _| d.plans[at].frame.buffers[b.0 as usize].alloc = u64::MAX);
    assert_eq!(gone, bytes(home, None), "no allocation");
    let count = fault(
        &|d, _| match &mut d.contracts[first].events[0].launches[0].args[2] {
            ArgWire::Scalar { value, .. } => value.linear.stride_terms.push((0, 1)),
            _ => panic!("a byte count"),
        },
    );
    let staged = p.plans[at]
        .homes
        .iter()
        .find(|(_, h, _)| matches!(h, Home::Slot(_) | Home::Inbox(_)));
    assert_eq!(
        count,
        bytes(&staged.expect("a slot").1, Some(64)),
        "a stride term in the count"
    );
    let copies = Err(BuildError::RunCopies {
        table: "table".into(),
        tokens: 1,
    });
    assert_eq!(fault(&|d, _| d.plans[at].units.clear()), copies, "no units");
    assert_eq!(
        fault(&|d, _| d.plans[at].units[0].contract.0 = u64::MAX),
        copies,
        "no contract"
    );
    let no_homes = |out: &mut Vec<PlanOut>| {
        out[at]
            .homes
            .retain(|(_, h, _)| !matches!(h, Home::Slot(_) | Home::Inbox(_)))
    };
    assert_eq!(
        fault(&|_, out| no_homes(out)),
        copies,
        "no slot and no inbox"
    );
    let n = p.plans.len();
    assert_eq!(
        fault(&|_, out| out.truncate(n - 1)),
        Err(BuildError::PlanCount {
            plans: n,
            out: n - 1
        })
    );
}

/// Control: the plan of two rows names its slots or its inboxes as the plan of one row does.
#[test]
fn two_lengths_under_one_home_are_refused() {
    let run = |rows| {
        Box::new(Home::Run {
            table: "table".into(),
            tokens: rows,
        })
    };
    for (name, p, ..) in deployments() {
        for (one, two) in [
            (Home::Slot(run(1)), Home::Slot(run(2))),
            (Home::Inbox(run(1)), Home::Inbox(run(2))),
        ] {
            let mut out = p.plans.clone();
            let homes = &mut out[update(p, 2)].homes;
            homes
                .iter_mut()
                .filter(|(_, h, _)| *h == two)
                .for_each(|x| x.1 = one.clone());
            let why = BuildError::RunHome {
                rank: 0,
                home: format!("{one:?}"),
            };
            assert_eq!(runs_hold(&p.deployment, &out), Err(why), "{name}");
        }
    }
}

/// Control: two lengths given one name.
#[test]
fn two_plans_of_one_name_are_refused() {
    for (name, p, ..) in deployments() {
        let mut out = p.plans.clone();
        out[update(p, 2)].role = PlanRole::Update {
            table: "table".into(),
            rows: 1,
        };
        let why = BuildError::DuplicateUpdatePlan {
            table: "table".into(),
            rows: 1,
        };
        assert_eq!(runs_hold(&p.deployment, &out), Err(why), "{name}");
    }
}

/// Every update plan, the whole table's with its one first word too, writes inside the table at
/// every first word of its range. Control: with a range that ends one row further, the plan
/// verifier refuses the plan.
#[test]
fn a_run_that_may_start_one_row_further_is_refused() {
    for (name, p, width, _) in deployments() {
        assert_eq!(
            check_accesses_in_frame(&checked(&p.deployment), &mut 0),
            Ok(()),
            "{name}"
        );
        for rows in [1, ROWS] {
            let (at, mut d) = (update(p, rows), p.deployment.clone());
            d.plans[at].frame.params[1].1 += width as i64;
            match check_accesses_in_frame(&checked(&d), &mut 0) {
                Err(Refusal::Failed { site, .. }) => {
                    assert_eq!(site.plan, Some(at as u64), "{name}, {rows} rows")
                }
                r => panic!("{name}, {rows} rows: not refused: {r:?}"),
            }
        }
    }
}

/// Every update record's arguments are placed over the session's homes (`SessionAllocations::frame`
/// answers only then), whichever row its run starts at, and its slot's home is exactly as long as
/// its upload. Control: a first word before the table, or one word past the last run's, is refused
/// as parameter 1.
#[test]
fn a_record_of_every_length_is_placed_from_every_row() {
    for (name, p, width, gpus) in deployments() {
        let d = checked(&p.deployment);
        let (of, homes) = (
            shared_allocation_ranges(&d),
            ranges_at_open(&d).expect("homes"),
        );
        let list = allocation_range_list(&d, &of);
        for rows in run_lengths(ROWS) {
            let at = update(p, rows);
            let pages = d.plans[at].frame.params[0].0;
            let record = |start: i64| homes.frame(&d, at, &[pages, start, 0, 0, ROWS as i64]);
            let slots = p.plans[at]
                .homes
                .iter()
                .filter(|(_, h, _)| matches!(h, Home::Slot(_)));
            let sizes: Vec<u64> = slots
                .map(|(_, _, b)| {
                    list[of.row(at)[d.plans[at].frame.buffers[b.0 as usize].alloc as usize]].size
                })
                .collect();
            assert_eq!(
                sizes,
                vec![4 * width * rows; gpus],
                "{name}: a slot is as long as its upload"
            );
            for row in 0..=ROWS - rows {
                let x = record((width * row) as i64)
                    .unwrap_or_else(|e| panic!("{name}, {rows} rows at {row}: {e:?}"));
                assert_eq!(
                    x.bases.len(),
                    d.plans[at].frame.buffers.len(),
                    "{name}: every buffer has its place"
                );
            }
            for start in [-1, (width * (ROWS - rows)) as i64 + 1] {
                assert_eq!(
                    record(start).err(),
                    Some(FrameFault::Param(1)),
                    "{name}, {rows} rows at word {start}"
                );
            }
        }
    }
}

/// Control: a slot's home one byte shorter than its upload is refused when the session opens, at
/// the update plan and that slot.
#[test]
fn a_slot_shorter_than_its_run_is_refused() {
    for (name, p, ..) in deployments() {
        let d = checked(&p.deployment);
        for rows in [1, ROWS] {
            let at = update(p, rows);
            let (_, _, b) = p.plans[at]
                .homes
                .iter()
                .find(|(_, h, _)| matches!(h, Home::Slot(_)))
                .expect("a slot");
            let alloc = d.plans[at].frame.buffers[b.0 as usize].alloc as usize;
            let of = shared_allocation_ranges(&d);
            let mut list = allocation_range_list(&d, &of);
            list[of.row(at)[alloc]].size -= 1;
            let end = list.iter().map(|h| h.first + h.size).max().expect("homes");
            let (_, names) = names_above(end).expect("names");
            let why = AllocationRangesRefusal::Plan {
                plan: at,
                why: FrameFault::Outgrown(alloc),
            };
            assert_eq!(
                SessionAllocations::open(&d, list, of, &names, 1).err(),
                Some(why),
                "{name}, {rows} rows"
            );
        }
    }
}
