//! **A launch is waited for by the whole of every buffer that it points to, whatever its contract
//! says of that buffer.** Two launches of one GPU may run side by side where the plan gives them no
//! order. A contract that names too little of what its kernel reads would then let another launch
//! write there first. The core keeps the order by the memory of each buffer that is named, all of
//! it, so a contract that names any piece has the whole. Here that is asked of the plans of every
//! served target: for each launch and each buffer among its pointers, each launch that writes on
//! that buffer's memory, by whatever name, stands in the order that a captured graph has to keep,
//! and none is beside it once the backend has laid the launches on two streams. Only DeepSeek-V4 is
//! served on two today; the others are asked as if they were.
//!
//! The control: a launch that names no read of a buffer that it points to. Then a launch that
//! writes there has to be found without an order.
//!
//! **What it does not ask**: the copies between the host and a GPU, whose launches name a peer; a
//! kernel that goes past the buffer it points into; whether a GPU keeps the order of the graph. No
//! card runs.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_gpu::capture::lay::{laid, OpSize};
use coral_runtime_runner::runner::plan_events::{Doing, PlanEvent, PlanOwner};
use coral_runtime_runner::runner::run_order::{first_lost, run_needs, PlanClocks};
use coral_plan_ir::data::{
    ArgData, CellData, DeploymentData, DeviceKindData, EventData, FrameData, ViewData,
};
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_server_startup::Application;
use std::collections::{BTreeMap, BTreeSet};

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "the list of targets")]
mod as_started;

/// A tile of an allocation: a piece of memory that the plan gives out whole.
type Tile = (u64, u64);

/// A launch of a plan: its unit, and its event in the unit.
type Launch = (usize, usize);

/// The tiles of these buffers that lie on the card.
fn tiles(f: &FrameData, buffers: &BTreeSet<u64>, card: u64) -> BTreeSet<Tile> {
    buffers
        .iter()
        .map(|b| &f.buffers[*b as usize])
        .filter(|b| f.allocs[b.alloc as usize].device == card)
        .flat_map(|b| (b.first..b.first + b.count).map(|t| (b.alloc, t)))
        .collect()
}

fn cells(v: &ViewData) -> impl Iterator<Item = &CellData> {
    v.cells.iter().chain(&v.write_units)
}

/// The buffers that the event writes, by its contract.
fn written(e: &EventData) -> BTreeSet<u64> {
    let all = e.writes.iter().flat_map(cells);
    all.map(|c| c.buffer.0).collect()
}

/// The buffers that the event's launches on the card have a pointer to.
fn pointed(e: &EventData, card: u64) -> BTreeSet<u64> {
    let here = e.launches.iter().filter(|l| l.device == card);
    here.flat_map(|l| &l.args)
        .filter_map(|a| match a {
            ArgData::Ptr { buffer, .. } => Some(buffer.0),
            _ => None,
        })
        .collect()
}

/// The launches of plan `q` on one card, in the plan's order, and the order that a graph of them
/// keeps.
struct OnCard {
    card: u64,
    events: Vec<Launch>,
    /// `a * n + b`: event `b` has to come behind event `a`.
    needed: Vec<bool>,
    /// `a * n + b`: laid on two streams, the two may run at one time.
    beside: Vec<bool>,
}

fn on_card(d: &DeploymentData, q: usize, card: u64) -> OnCard {
    let (mut events, mut calls, mut sizes) = (vec![], vec![], vec![]);
    for (unit, x) in d.plans[q].units.iter().enumerate() {
        let all = &d.contracts[x.contract.0 as usize].events;
        for (local, e) in all.iter().enumerate() {
            let here = e.launches.iter().filter(|l| l.device == card).count();
            if here == 0 || e.launches.iter().any(|l| l.peer.is_some()) {
                continue;
            }
            // A call over several GPUs stays on the first stream, as a library's does, and nothing
            // runs beside it.
            let joint = e.launches.len() > 1;
            events.push((unit, local));
            calls.push(PlanEvent {
                unit,
                local,
                owner: PlanOwner::Device(card),
                doing: Doing::Launch { lo: 0, hi: here },
            });
            sizes.push(OpSize {
                calls: here,
                library: joint,
                sum: joint,
            });
        }
    }
    let n = events.len();
    let needs = run_needs(d, q, &calls, 0, n, &PlanClocks::of(d, q));
    let order = laid(needs.as_ref(), &sizes, 2);
    assert_eq!(first_lost(needs.as_ref(), &order), None, "plan {q}");
    let (mut needed, mut beside) = (vec![false; n * n], vec![false; n * n]);
    for b in 0..n {
        for a in needs.row(b) {
            needed[a * n + b] = true;
        }
        for a in 0..b {
            beside[a * n + b] = !order.is_before(a, b);
        }
    }
    OnCard {
        card,
        events,
        needed,
        beside,
    }
}

/// What was asked, and what was found.
#[derive(Default)]
struct Found {
    launches: usize,
    pointers: usize,
    pairs: usize,
    beside: usize,
    /// Two launches without an order, one of which writes on a buffer that the other points to: the
    /// plan and the two.
    without: Vec<(usize, Launch, Launch)>,
    /// A launch that reads a buffer and does not write it, and one of another unit that writes that
    /// buffer: what the control takes.
    readers: Vec<(Launch, u64)>,
}

/// Each launch of plan `q` against each that writes on the memory of a buffer that it points to.
fn ask(d: &DeploymentData, q: usize, found: &mut Found) {
    let p = &d.plans[q];
    let event = |(u, j): Launch| &d.contracts[p.units[u].contract.0 as usize].events[j];
    let gpus = (0u64..)
        .zip(&d.devices)
        .filter(|(_, x)| matches!(x.kind, DeviceKindData::Device { .. }));
    for (card, _) in gpus {
        let on = on_card(d, q, card);
        let n = on.events.len();
        let (mut writers, mut users) = (BTreeMap::new(), BTreeMap::new());
        let mut writes: BTreeMap<u64, usize> = BTreeMap::new();
        for (k, at) in on.events.iter().enumerate() {
            let e = event(*at);
            let (into, to) = (written(e), pointed(e, on.card));
            for t in tiles(&p.frame, &into, card) {
                writers.entry(t).or_insert_with(Vec::new).push(k);
            }
            for t in tiles(&p.frame, &to, card) {
                users.entry(t).or_insert_with(Vec::new).push(k);
            }
            found.pointers += to.len();
            for b in to.difference(&into) {
                if writes.get(b).is_some_and(|w| on.events[*w].0 != at.0) {
                    found.readers.push((*at, *b));
                }
            }
            writes.extend(into.into_iter().map(|b| (b, k)));
        }
        found.launches += n;
        let mut seen = vec![false; n * n];
        for (t, all) in &writers {
            for w in all {
                for u in users.get(t).into_iter().flatten() {
                    let (a, b) = (*w.min(u), *w.max(u));
                    if a == b || std::mem::replace(&mut seen[a * n + b], true) {
                        continue;
                    }
                    found.pairs += 1;
                    found.beside += usize::from(on.beside[a * n + b]);
                    if !on.needed[a * n + b] {
                        found.without.push((q, on.events[a], on.events[b]));
                    }
                }
            }
        }
    }
}

/// How many launches the control may try: one whose other buffers lie on the same memory still has
/// its order by them.
const TRIED: usize = 40;

/// The control: a launch of plan `q` that names no read of a buffer which it points to and another
/// unit writes. It has to be found, by its unit and event.
fn control(d: &mut DeploymentData, q: usize, readers: &[(Launch, u64)]) -> String {
    for ((unit, local), buffer) in readers.iter().take(TRIED) {
        let c = d.plans[q].units[*unit].contract.0 as usize;
        let e = &mut d.contracts[c].events[*local];
        let was = (e.reads.clone(), e.int_pre.clone());
        e.reads.retain(|v| cells(v).all(|x| x.buffer.0 != *buffer));
        e.int_pre.clear();
        let mut found = Found::default();
        ask(d, q, &mut found);
        let e = &mut d.contracts[c].events[*local];
        (e.reads, e.int_pre) = was;
        let at = (*unit, *local);
        if found.without.iter().any(|(_, a, b)| *a == at || *b == at) {
            return format!(
                "unit {unit} event {local} without buffer {buffer}: {} pairs",
                found.without.len()
            );
        }
    }
    panic!("plan {q}: no launch that hides a read was found");
}

/// Every plan of a server: no launch without its order, and the control of the first plan that has
/// a reader.
fn every_pointer(target: &Application, config: &str) {
    let made = as_started::started(target, config).expect("the plans");
    let mut d = deployment_of(made.plans.deployment);
    let name: Vec<String> = origins_of(made.plans.origins)
        .into_iter()
        .map(|o| o.map_or("a launch of no kernel".into(), |o| o.name))
        .collect();
    let (mut all, mut hidden) = (Found::default(), None);
    for q in 0..d.plans.len() {
        let mut found = Found::default();
        ask(&d, q, &mut found);
        if let Some((q, a, b)) = found.without.first() {
            let of = |(u, j): Launch| {
                let c = d.plans[*q].units[u].contract.0 as usize;
                format!("unit {u} ({}) event {j}", name[c])
            };
            panic!(
                "{} plan {q}: one of {} and {} writes on a buffer that the other points to, and no order stands between them; {} such pairs",
                target.name,
                of(*a),
                of(*b),
                found.without.len()
            );
        }
        assert_eq!(found.beside, 0, "{} plan {q}: side by side", target.name);
        if hidden.is_none() && !found.readers.is_empty() {
            hidden = Some(control(&mut d, q, &found.readers));
        }
        all.launches += found.launches;
        all.pointers += found.pointers;
        all.pairs += found.pairs;
    }
    let hidden = hidden.expect("a launch that reads what another unit writes");
    println!(
        "POINTERS {} on {} GPUs: {} pairs of launches in order, {} pointers of {} launches in {} plans; a hidden read is found: {hidden}",
        target.name,
        target.config.world.devices,
        all.pairs,
        all.pointers,
        all.launches,
        d.plans.len()
    );
    assert!(
        all.pairs > 0 && all.pointers > all.launches,
        "{}: nothing was asked",
        target.name
    );
}

/// The targets on `card` but DeepSeek-V4, whose plans are asked whole by tests of their own.
fn all_on(card: &str, targets: usize) {
    let v4: Vec<&str> = as_started::deepseek_v4_whole()
        .iter()
        .map(|(t, _)| t.name)
        .collect();
    let here: Vec<_> = as_started::TARGETS
        .iter()
        .filter(|(t, _)| t.name.starts_with(card) && !v4.contains(&t.name))
        .collect();
    assert_eq!(here.len(), targets, "the served targets on {card}");
    for (target, config) in here {
        every_pointer(target, config);
    }
}

#[test]
#[ignore = "minutes: every plan of every target, coral-main-daily"]
fn each_buffer_of_an_mi210_launch_is_waited_for() {
    all_on("mi210", 5);
}

#[test]
#[ignore = "minutes: every plan of every target, coral-main-daily"]
fn each_buffer_of_an_h100_launch_is_waited_for() {
    all_on("h100", 7);
}

/// One of DeepSeek-V4's two servers with all its layers.
fn deepseek_v4(server: usize) {
    let all = as_started::deepseek_v4_whole();
    assert_eq!(all.len(), 2, "V4's servers");
    let (target, config) = &all[server];
    every_pointer(target, config);
}

#[test]
#[ignore = "minutes: all layers and sizes, coral-main-daily"]
fn each_buffer_of_a_deepseek_v4_launch_is_waited_for() {
    deepseek_v4(0);
}

#[test]
#[ignore = "minutes: all layers and sizes, coral-main-daily"]
fn each_buffer_of_a_deepseek_v4_launch_with_the_drafter_is_waited_for() {
    deepseek_v4(1);
}
