//! What a session checks of a plan's readbacks when it opens (`check_readbacks`), on every
//! deployment that is served or tested: as many readbacks as reads of exit facts, and each read
//! waits on the one that copies its bytes. No plan is refused. Controls, each on a changed plan: a
//! second readback of the read's row, a readback that no read is for, and a read paired with what
//! lands nothing it reads.
use crate::plan_events::host_reads;
use crate::plans;
use coral_runtime_execution::session::opened_plans::{check_orders, check_readbacks, OpenRefusal};
use coral_runtime_runner::host_units::PlanRead;
use coral_runtime_runner::runner::plan_events::{events_of, Doing, PlanEvents};
use coral_runtime_runner::runner::plan_meet::readbacks::{check_reads_paired, count_readbacks};
use coral_plan_ir::data::DeploymentData;
use coral_test_plans::block;
use coral_test_plans::tiny::paged::build_paged;

fn events(d: &DeploymentData, q: usize) -> (Vec<PlanRead>, PlanEvents) {
    let reads = host_reads(d, q);
    let pe = events_of(d, q, &reads).unwrap_or_else(|e| panic!("plan {q}: {e:?}"));
    (reads, pe)
}

/// Every plan of `d` passes; returns its plans and their readbacks.
fn passes(name: &str, d: &DeploymentData) -> (usize, usize) {
    let mut n = 0;
    for q in 0..d.plans.len() {
        let (reads, pe) = events(d, q);
        assert_eq!(
            check_readbacks(d, q, &reads, &pe, false),
            Ok(()),
            "{name}: plan {q}"
        );
        n += count_readbacks(&pe.events);
    }
    eprintln!("{name}: {} plans, {n} readbacks", d.plans.len());
    (d.plans.len(), n)
}

#[test]
fn every_read_waits_on_its_one_readback() -> Result<(), String> {
    let of = |x| block::plans(block::config(x)).map_err(|e| format!("{e:?}"));
    let all = [
        passes("llama tp1", &plans(1)?.deployment),
        passes("llama tp2", &plans(2)?.deployment),
        passes("tiny", &coral_test_plans::tiny::embed::deployment()?.data),
        passes("tiny paged", &build_paged()?.deployment),
        passes("block", &of(6)?.data),
        passes(
            "block without layers",
            &block::without_layers("cpu", vec![0; 32])?.1,
        ),
    ];
    assert!(
        all.iter().all(|n| n.1 > 0),
        "a deployment without a readback shows nothing: {all:?}"
    );
    Ok(())
}

/// The first of the tiny paged plans that reads something back: the plan, the unit of the readback
/// and the unit of the read.
fn read_back(d: &DeploymentData) -> (usize, usize, usize) {
    let found = (0..d.plans.len()).find_map(|q| {
        let pe = events(d, q).1;
        pe.reads
            .first()
            .map(|r| (q, pe.events[r.readback].unit, r.unit))
    });
    found.expect("a plan that reads something back")
}

/// The unit of the readback copies twice. The runner orders the plan, so without this check the
/// session could wait on either copy.
#[test]
fn a_second_readback_of_the_reads_row_is_refused() -> Result<(), String> {
    let mut d = build_paged()?.deployment;
    let (q, unit, read) = read_back(&d);
    // Taken before the change: the plan verifier's own check finds no read after a copy of two
    // events.
    let reads = host_reads(&d, q);
    let k = d.plans[q].units[unit].contract.0 as usize;
    let mut twice = build_paged()?.deployment.contracts.swap_remove(k);
    twice
        .events
        .extend(build_paged()?.deployment.contracts.swap_remove(k).events);
    d.plans[q].units[unit].contract.0 = d.contracts.len() as u64;
    d.contracts.push(twice);
    let mut pe = events_of(&d, q, &reads).unwrap_or_else(|e| panic!("plan {q}: {e:?}"));
    assert_eq!(check_orders(&d, q, &reads), Ok(()));
    assert_eq!(
        check_readbacks(&d, q, &reads, &pe, false),
        Err(OpenRefusal::Readbacks { plan: q, have: 2 })
    );
    // Paired with the one or with the other, the read could wait on the wrong one.
    let copies: Vec<usize> = (0..pe.events.len())
        .filter(|i| matches!(pe.events[*i].doing, Doing::Read { .. }))
        .collect();
    assert_eq!(copies.len(), 2);
    for i in copies {
        pe.reads[0].readback = i;
        assert_eq!(
            check_reads_paired(&d, q, &reads, &pe),
            Err((read, unit)),
            "paired with entry {i}"
        );
    }
    Ok(())
}

#[test]
fn a_readback_that_no_read_is_for_is_refused() -> Result<(), String> {
    let d = build_paged()?.deployment;
    let (q, _, _) = read_back(&d);
    let mut pe = events(&d, q).1;
    pe.reads.clear();
    assert_eq!(
        check_readbacks(&d, q, &[], &pe, false),
        Err(OpenRefusal::Readbacks { plan: q, have: 1 })
    );
    Ok(())
}

/// What a copy's record brings to the host is for a later record: its plan is taken without a read,
/// and refused with one.
#[test]
fn a_copys_readbacks_are_nobodys_in_its_record() -> Result<(), String> {
    let d = build_paged()?.deployment;
    let (q, _, _) = read_back(&d);
    let (reads, mut pe) = events(&d, q);
    assert_eq!(
        check_readbacks(&d, q, &reads, &pe, true),
        Err(OpenRefusal::Readbacks { plan: q, have: 1 })
    );
    pe.reads.clear();
    assert_eq!(check_readbacks(&d, q, &[], &pe, true), Ok(()));
    Ok(())
}

#[test]
fn a_read_paired_with_what_lands_nothing_it_reads_is_refused() -> Result<(), String> {
    let mut d = build_paged()?.deployment;
    let (q, unit, read) = read_back(&d);
    let (reads, mut pe) = events(&d, q);
    let refused = |unit| {
        Err(OpenRefusal::ReadWait {
            plan: q,
            read,
            unit,
        })
    };
    // Paired with an entry that is no readback, with none, and with the right one that the read
    // does not name in its waits.
    let own = pe.reads[0].readback;
    pe.reads[0].readback = 0;
    assert_eq!(check_readbacks(&d, q, &reads, &pe, false), refused(read));
    pe.reads[0].readback = pe.events.len();
    assert_eq!(check_readbacks(&d, q, &reads, &pe, false), refused(read));
    pe.reads[0].readback = own;
    assert_eq!(check_readbacks(&d, q, &reads, &pe, false), Ok(()));
    d.plans[q].units[read].waits.retain(|w| w.0 != unit as u64);
    assert_eq!(check_readbacks(&d, q, &reads, &pe, false), refused(unit));
    Ok(())
}
