//! What the path to the GPUs asks of each plan's list when it opens, over the real plans: Llama 3.1
//! 8B on one GPU and on two, the tiny plans and the block-diffusion plans, each with the plan's own
//! list and with the one that has each GPU's launches together.
use crate::sources_placed::{load_plan, sources};
use crate::staged_alone::{deployments, events, host_reads};
use coral_runtime_execution::session::path::prepare::fills_last_first;
use coral_runtime_runner::runner::plan_events::grouped::by_gpu;
use coral_runtime_runner::runner::plan_events::sources::{lengths, plan_sources, HostSource};
use coral_runtime_runner::runner::plan_events::{Doing, PlanEvent, PlanEvents, PlanOwner, UploadFrom};
use coral_plan_ir::data::DeploymentData;
use std::collections::{BTreeMap, BTreeSet};
use vstd::prelude::Ghost;

/// The plan's own list, and the one with each GPU's launches together.
fn both(d: &DeploymentData, q: usize) -> [PlanEvents; 2] {
    [
        events(d, q),
        by_gpu(d, q, Ghost::assume_new(), events(d, q)),
    ]
}

/// The table's row of host buffer `b` of plan `q`.
fn row_of(d: &DeploymentData, q: usize, b: u64) -> u64 {
    let f = &d.plans[q].frame;
    f.allocs[f.buffers[b as usize].alloc as usize].device
}

fn gpu(e: &PlanEvent) -> u64 {
    match e.owner {
        PlanOwner::Device(x) => x,
        PlanOwner::Host(x) => panic!("a copy on host row {x}"),
    }
}

/// Prints what failed, and fails.
fn assert_none_wrong(what: &str, name: &str, count: usize, bad: &[String]) {
    eprintln!("{what}, {name}: {count} looked at, {} wrong", bad.len());
    bad.iter().take(4).for_each(|x| eprintln!("  {x}"));
    assert!(bad.is_empty(), "{what}, {name}: {} wrong", bad.len());
}

/// The slot that a fill left on top is the one that its upload takes: the runner asks it of every
/// record.
#[test]
fn each_upload_takes_the_slot_filled_last() {
    for (name, d) in deployments() {
        let (mut fills, mut bad) = (0, Vec::new());
        for q in 0..d.plans.len() {
            for pe in both(&d, q) {
                fills += pe
                    .events
                    .iter()
                    .filter(|e| matches!(e.doing, Doing::Host { .. }))
                    .count();
                if let Err((k, j)) = fills_last_first(&pe.events) {
                    let e = |i: usize| (pe.events[i].unit, pe.events[i].owner, pe.events[i].doing);
                    bad.push(format!(
                        "plan {q}: fill {k} {:?}, then event {j} {:?}",
                        e(k),
                        e(j)
                    ));
                }
            }
        }
        assert_none_wrong("last fill first", name, fills, &bad);
    }
}

/// A fill that feeds event `feeds`.
fn fill(feeds: usize) -> PlanEvent {
    PlanEvent {
        unit: 0,
        local: 0,
        owner: PlanOwner::Host(0),
        doing: Doing::Host { buffer: 0, feeds },
    }
}

fn upload(on: u64, event: usize) -> PlanEvent {
    PlanEvent {
        unit: 0,
        local: 0,
        owner: PlanOwner::Device(on),
        doing: Doing::Upload {
            buffer: 0,
            from: UploadFrom::Unit { event },
        },
    }
}

/// Two fills for one GPU before the first one's upload are refused; for two GPUs they are not.
#[test]
fn two_fills_of_one_gpu_before_an_upload_are_refused() {
    let list = |b| [fill(2), fill(3), upload(1, 0), upload(b, 1)];
    assert_eq!(fills_last_first(&list(1)), Err((0, 1)));
    assert_eq!(fills_last_first(&list(2)), Ok(()));
    assert_eq!(
        fills_last_first(&[fill(3), fill(2), upload(1, 1), upload(1, 0)]),
        Err((0, 1))
    );
}

/// Each fill lies on the row of the buffer that it reads, and the fills for one GPU, of every plan,
/// all lie on one row: its home.
#[test]
fn every_fill_lies_on_its_gpus_home_row() {
    for (name, d) in deployments() {
        let (mut fills, mut bad) = (0, Vec::new());
        let mut homes: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
        for q in 0..d.plans.len() {
            let own = events(&d, q).events;
            for pe in both(&d, q) {
                let from = plan_sources(&d, q, Ghost::assume_new(), &pe.events, &[])
                    .expect("the plan's sources");
                assert_eq!(
                    from.of,
                    plan_sources(&d, q, Ghost::assume_new(), &own, &[])
                        .expect("sources")
                        .of,
                    "{name} plan {q}"
                );
                for (i, e) in pe.events.iter().enumerate() {
                    let (Doing::Host { feeds, .. }, PlanOwner::Host(on)) = (e.doing, e.owner)
                    else {
                        continue;
                    };
                    let HostSource::Host { buffer } = from.of[i] else {
                        panic!("{name} plan {q}: fill {i} reads nothing")
                    };
                    let read = row_of(&d, q, buffer);
                    if read != on {
                        bad.push(format!("plan {q}: fill {i} on row {on} reads row {read}"));
                    }
                    homes.entry(gpu(&pe.events[feeds])).or_default().insert(on);
                    fills += 1;
                }
            }
        }
        eprintln!("home rows, {name}: {homes:?}");
        bad.extend(
            homes
                .iter()
                .filter(|x| x.1.len() > 1)
                .map(|x| format!("GPU {} is filled from rows {:?}", x.0, x.1)),
        );
        assert_none_wrong("home row", name, fills, &bad);
    }
}

/// The slots of one length and direction that a GPU takes, over all plans, lie on one host row.
#[test]
fn a_gpus_slots_of_one_length_lie_on_one_row() {
    for (name, d) in deployments() {
        let mut rows: BTreeMap<(u64, bool, u64), BTreeMap<u64, Vec<usize>>> = BTreeMap::new();
        for q in 0..d.plans.len() {
            let (pe, from) = (events(&d, q).events, sources(&d, q));
            let low: Vec<(u64, i64)> = d.plans[q]
                .frame
                .params
                .iter()
                .enumerate()
                .map(|(i, p)| (i as u64, p.0))
                .collect();
            let n = lengths(&d, q, Ghost::assume_new(), &pe, &from, &low)
                .expect("each copy has a length");
            for (back, at, len) in [
                (false, &from.slots, &n.slots),
                (true, &from.outboxes, &n.outboxes),
            ] {
                for (i, len) in at.iter().zip(len) {
                    let (Doing::Upload { buffer, .. } | Doing::Read { buffer }) = pe[*i].doing
                    else {
                        panic!("no copy")
                    };
                    rows.entry((gpu(&pe[*i]), back, *len))
                        .or_default()
                        .entry(row_of(&d, q, buffer))
                        .or_default()
                        .push(q);
                }
            }
        }
        for back in [false, true] {
            let on: BTreeSet<u64> = rows
                .iter()
                .filter(|x| x.0 .1 == back)
                .flat_map(|x| x.1.keys().copied())
                .collect();
            eprintln!("slot rows, {name}, back {back}: {on:?}");
        }
        let bad: Vec<String> = rows
            .iter()
            .filter(|x| x.1.len() > 1)
            .map(|x| format!("(GPU, back, bytes) {:?}: plans by row {:?}", x.0, x.1))
            .collect();
        assert_none_wrong("one row a length", name, rows.len(), &bad);
    }
}

/// The load reads nothing back.
#[test]
fn the_load_reads_nothing_back() {
    let mut loads = 0;
    for (name, d) in deployments() {
        let Some(q) = load_plan(&d) else { continue };
        loads += 1;
        let backs = sources(&d, q).outboxes;
        assert!(
            backs.is_empty(),
            "{name}: load plan {q} reads back at {backs:?}"
        );
    }
    assert!(loads >= 2, "the load plans of one and of two GPUs: {loads}");
}

/// A plan's list has as many readbacks as the plan has units that read an exit fact, and each such
/// unit runs on a row that is no GPU's home: no plan fills from there.
#[test]
fn a_plan_reads_back_what_its_host_reads() {
    for (name, d) in deployments() {
        let (mut reading, mut bad) = (0, Vec::new());
        let (mut homes, mut rows) = (BTreeSet::new(), BTreeSet::new());
        for q in 0..d.plans.len() {
            let reads = host_reads(&d, q);
            reading += reads.len();
            for (unit, _) in &reads {
                let k = &d.contracts[d.plans[q].units[*unit].contract.0 as usize];
                rows.extend(
                    k.events
                        .iter()
                        .flat_map(|e| e.launches.iter().map(|l| l.device)),
                );
            }
            for pe in both(&d, q) {
                homes.extend(pe.events.iter().filter_map(|e| match (e.doing, e.owner) {
                    (Doing::Host { .. }, PlanOwner::Host(x)) => Some(x),
                    _ => None,
                }));
                let backs = pe
                    .events
                    .iter()
                    .filter(|e| matches!(e.doing, Doing::Read { .. }))
                    .count();
                if backs != reads.len() || reads.len() > 1 {
                    bad.push(format!(
                        "plan {q}: {backs} readbacks, {} host reads",
                        reads.len()
                    ));
                }
            }
        }
        eprintln!(
            "read rows, {name}: {} plans, reads on {rows:?}, fills on {homes:?}",
            d.plans.len()
        );
        bad.extend(
            rows.intersection(&homes)
                .map(|x| format!("row {x} is read and filled")),
        );
        assert_none_wrong("readbacks", name, reading, &bad);
    }
}
