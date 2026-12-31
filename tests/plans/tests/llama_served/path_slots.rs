//! What the path's startup asks of the buffers that its slots stand for, over the real plans: Llama
//! 3.1 8B on one GPU and on two, the tiny plans and the block-diffusion plans. Each has a length
//! that no record changes, stands for one copy, and a staging slot lies on the home row of its GPU,
//! where the runner fills it.
use crate::sources_placed::sources;
use crate::staged_alone::{deployments, events};
use coral_runtime_table_checks::staged_facts::record_open::find_const_len;
use coral_runtime_runner::runner::plan_events::{Doing, PlanEvents, PlanOwner};
use coral_plan_ir::data::DeploymentData;
use std::collections::BTreeMap;

/// One slot that each record of a plan takes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Slot {
    gpu: u64,
    buffer: u64,
    back: bool,
}

/// The slots of plan `q`: its uploads', then its readbacks'.
fn slots(d: &DeploymentData, q: usize) -> Vec<Slot> {
    let (PlanEvents { events, .. }, from) = (events(d, q), sources(d, q));
    let slot = |i: usize, back: bool| {
        let (PlanOwner::Device(gpu), Doing::Upload { buffer, .. } | Doing::Read { buffer }) =
            (events[i].owner, events[i].doing)
        else {
            panic!("plan {q}: event {i} is no copy on a GPU")
        };
        Slot { gpu, buffer, back }
    };
    from.slots
        .iter()
        .map(|&i| slot(i, false))
        .chain(from.outboxes.iter().map(|&i| slot(i, true)))
        .collect()
}

/// The host row that buffer `b` of plan `q` lies on.
fn row_of(d: &DeploymentData, q: usize, b: u64) -> u64 {
    let f = &d.plans[q].frame;
    f.allocs[f.buffers[b as usize].alloc as usize].device
}

/// What verified startup would refuse of plan `q`'s slots. `homes`: each GPU's home row.
fn wrong(d: &DeploymentData, q: usize, homes: &BTreeMap<u64, u64>) -> Vec<String> {
    let all = slots(d, q);
    let mut bad = Vec::new();
    for (i, s) in all.iter().enumerate() {
        match find_const_len(&d.plans[q].frame, s.buffer as usize) {
            Some(n) if n > 0 => {}
            n => bad.push(format!("plan {q}: {s:?} has the length {n:?}")),
        }
        if all[..i].iter().any(|t| t.buffer == s.buffer) {
            bad.push(format!("plan {q}: {s:?} is taken twice"));
        }
        if !s.back && homes.get(&s.gpu) != Some(&row_of(d, q, s.buffer)) {
            bad.push(format!(
                "plan {q}: {s:?} lies off the home row {:?}",
                homes.get(&s.gpu)
            ));
        }
    }
    bad
}

/// Each GPU's home row: the one that its first fill of any plan runs on
/// (`every_fill_lies_on_its_gpus_home_row` says that all do).
fn homes(d: &DeploymentData) -> BTreeMap<u64, u64> {
    let mut homes = BTreeMap::new();
    for q in 0..d.plans.len() {
        let pe = events(d, q).events;
        for e in &pe {
            if let (Doing::Host { feeds, .. }, PlanOwner::Host(on)) = (e.doing, e.owner) {
                let PlanOwner::Device(gpu) = pe[feeds].owner else {
                    panic!("plan {q}: a fill feeds no GPU")
                };
                homes.entry(gpu).or_insert(on);
            }
        }
    }
    homes
}

#[test]
fn every_slot_of_a_real_plan_is_one_the_path_can_make() {
    for (name, d) in deployments() {
        let at = homes(&d);
        let (mut count, mut bad) = (0, Vec::new());
        for q in 0..d.plans.len() {
            count += slots(&d, q).len();
            bad.extend(wrong(&d, q, &at));
        }
        eprintln!("slots, {name}: {count} looked at, {} wrong", bad.len());
        assert!(bad.is_empty(), "{name}: {:?}", &bad[..bad.len().min(4)]);
    }
}

/// A plan with a slot, with its deployment: what the cases below break.
fn with_a_slot() -> (DeploymentData, usize, Slot, BTreeMap<u64, u64>) {
    let (_, d) = deployments().into_iter().next().expect("a deployment");
    let (q, s) = (0..d.plans.len())
        .find_map(|q| slots(&d, q).into_iter().find(|s| !s.back).map(|s| (q, s)))
        .expect("a plan that uploads");
    let at = homes(&d);
    assert!(
        wrong(&d, q, &at).is_empty(),
        "the plan is right before it is broken"
    );
    (d, q, s, at)
}

#[test]
fn a_slot_whose_length_a_parameter_sets_is_refused() {
    let (mut d, q, s, at) = with_a_slot();
    let f = &mut d.plans[q].frame;
    let x = &f.buffers[s.buffer as usize];
    let (alloc, tile) = (x.alloc as usize, x.first as usize);
    let varied = f
        .allocs
        .iter()
        .flat_map(|a| &a.tiles)
        .find(|t| !t.terms.is_empty())
        .cloned();
    let Some(varied) = varied else {
        panic!("no tile of the plan has a parameter in it")
    };
    f.allocs[alloc].tiles[tile] = varied;
    assert_eq!(find_const_len(&d.plans[q].frame, s.buffer as usize), None);
    assert!(wrong(&d, q, &at)
        .iter()
        .any(|x| x.contains("has the length None")));
}

#[test]
fn a_staging_slot_off_its_gpus_home_row_is_refused() {
    let (d, q, s, mut at) = with_a_slot();
    *at.get_mut(&s.gpu).expect("its home row") += 1;
    assert!(wrong(&d, q, &at)
        .iter()
        .any(|x| x.contains("lies off the home row")));
}
