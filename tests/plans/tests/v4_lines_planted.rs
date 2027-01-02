//! **What a start refuses before two launches of one card may run side by side**, planted into
//! DeepSeek-V4's own plans for four GPUs, one layer of each kind and the two smallest steps. The
//! plan verifier takes them as they are; then
//!
//! - **a sum over the GPUs that no wait puts behind the one before it** is refused: on one card the
//!   two could run in the other order than on the others, and each would wait for ever;
//! - **a wait that is left out of a card's order** is found, by the two launches that meet: each
//!   wait of the order that the backend lays for a step, one after the other;
//! - **a pointer among a launch's arguments that its contract does not name** is refused: nobody
//!   could say what else may run beside that launch.
//!
//! What it does not show: that the driver records what it was told, which `capture_lanes` of the
//! fake driver plants; a contract that names a buffer and says too short a range of it. No card
//! runs.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_gpu::capture::apart::first_overlap;
use coral_backend_gpu::capture::lay::{laid, OpSize};
use coral_deepseek4_h100::H100_DEEPSEEK4;
use coral_runtime_runner::runner::plan_events::{Doing, PlanEvent, PlanOwner};
use coral_runtime_runner::runner::run_order::{first_lost, run_needs, PlanClocks};
use coral_device_h100::H100Kernels;
use coral_plan_ir::data::{AffineData, ArgData, DeploymentData, EventData, LinearData, UnitData};
use coral_plan_ir::ids::{BufferIx, ContractIx, PlanIx, StreamIx, UnitIx};
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::{Refusal, Site};
use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_plan_devices::launch_args::{check_args, STRAY_POINTER};
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_verifier::conflicts_ordered::check_conflicts;
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_plan_verifier::joints_ordered::{check_joints_ordered, CAUSE_JOINTS};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_server_startup::Application;
use coral_runtime_plugin::device_order::{LaneCall, LaneOrder};
use coral_test_plans::listed::lists_of;
use coral_test_plans::libraries::V4Library;
use coral_test_plans::v4_slice::one_of_each_kind;
use std::collections::BTreeSet;
use std::sync::LazyLock;

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "the list of targets")]
mod as_started;

/// A server's plans, as its verified startup is given them.
struct Built {
    m: ModelData,
    d: DeploymentData,
    origins: Vec<Option<OriginData>>,
}

/// The server without the drafter, with its two smallest steps: one row, and eight of eight
/// requests. These are steps of answers, whose launches may run side by side.
const OF_TWO_SIZES: Application = Application {
    catalog: of_two_sizes,
    ..H100_DEEPSEEK4
};

fn of_two_sizes() -> KernelCatalogWire {
    let mut all = (H100_DEEPSEEK4.catalog)();
    all.batch_buckets[0].buckets.truncate(2);
    all
}

static SMALL: LazyLock<Built> = LazyLock::new(|| {
    let made = as_started::started(&OF_TWO_SIZES, &one_of_each_kind().expect("the cut"));
    let made = made.expect("the plans");
    Built {
        m: model_of(made.model),
        d: deployment_of(made.plans.deployment),
        origins: origins_of(made.plans.origins),
    }
});

/// What verified startup says of these plans: the cause of its refusal, and the numbers.
fn start(d: &DeploymentData) -> Option<(&'static str, Vec<i64>)> {
    verify_deployment::<V4Library<H100Kernels>>(&SMALL.m, d, &SMALL.origins)
        .err()
        .map(said)
}

fn said(why: Refusal) -> (&'static str, Vec<i64>) {
    match why {
        Refusal::Failed { cause, values, .. } => (cause, values),
        other => panic!("a refusal without a cause: {other:?}"),
    }
}

/// The control of both plants: a start takes the plans as they are.
#[test]
fn a_start_takes_the_plans_as_they_are() {
    assert_eq!(start(&SMALL.d), None);
}

/// Whether the event is a sum, or another call that starts on several GPUs.
fn joint(e: &EventData) -> bool {
    e.launches.len() > 1
}

/// Unit `v` of plan `q` on a line of its own, behind what stands before unit `u` and not behind
/// `u`; what came behind `v` still does.
fn beside(d: &mut DeploymentData, q: usize, u: usize, v: usize) {
    let p = &mut d.plans[q];
    let own = StreamIx(p.streams);
    p.streams += 1;
    let was = p.units[v].stream;
    p.units[v].stream = own;
    p.units[v].waits = (0..u).map(|w| UnitIx(w as u64)).collect();
    if let Some(next) = p.units[v + 1..].iter_mut().find(|x| x.stream == was) {
        next.waits.push(UnitIx(v as u64));
    }
}

/// **PLANTED: two sums in no order.** In a plan that a start takes, the second of two sums over the
/// four GPUs loses its place behind the first, and nothing else changes. Card 1 may then begin with
/// the second while the others begin with the first. Asked of each two sums that follow one another
/// in each plan: the rule of the sums' order refuses them all, by the two units.
///
/// **A start refuses them by another rule first**: in this model each sum also works on bytes that
/// the one before it wrote, and the rule about bytes is asked earlier. So here the sums' own rule
/// is the second lock.
#[test]
fn two_sums_that_may_be_crossed_on_a_card_are_refused() {
    let d = &SMALL.d;
    let mut pairs = 0;
    for (q, p) in d.plans.iter().enumerate() {
        let sums = |x: &UnitData| d.contracts[x.contract.0 as usize].events.iter().any(joint);
        let sums: Vec<usize> = (0..p.units.len()).filter(|u| sums(&p.units[*u])).collect();
        for (k, w) in sums.windows(2).enumerate() {
            let mut planted = d.clone();
            beside(&mut planted, q, w[0], w[1]);
            let (cause, at) = said(check_joints_ordered(&planted, &mut 0).expect_err("refused"));
            assert_eq!(cause, CAUSE_JOINTS, "plan {q}, units {w:?}");
            assert_eq!(at[..3], [q as i64, w[0] as i64, w[1] as i64]);
            let bytes = said(
                check_conflicts(
                    &planted,
                    &lists_of(&planted),
                    &coral_plan_ir::each_part::Sequential,
                    &mut 0,
                )
                .expect_err("they share bytes"),
            );
            if k == 0 {
                println!("CROSSED plan {q}, units {w:?}: {cause}; a start says first: {bytes:?}");
                assert_eq!(start(&planted), Some(bytes), "plan {q}");
            }
            pairs += 1;
        }
    }
    println!("CROSSED {pairs} pairs of sums, each refused by both rules");
    assert!(pairs > 0, "no plan has two sums");
}

/// The card whose order is asked.
const CARD: u64 = 1;

/// The events of plan `q` with a launch of a kernel on the card, in the plan's order, and how many
/// each has there.
fn on_the_card(d: &DeploymentData, q: usize) -> (Vec<PlanEvent>, Vec<OpSize>) {
    let mut all = (vec![], vec![]);
    for (unit, x) in d.plans[q].units.iter().enumerate() {
        let events = &d.contracts[x.contract.0 as usize].events;
        for (local, e) in events.iter().enumerate() {
            let here = e.launches.iter().filter(|l| l.device == CARD);
            let calls = here.clone().count();
            if calls == 0 || here.clone().any(|l| l.peer.is_some()) {
                continue;
            }
            all.0.push(PlanEvent {
                unit,
                local,
                owner: PlanOwner::Device(CARD),
                doing: Doing::Launch { lo: 0, hi: calls },
            });
            // A call over several GPUs stays on stream 0, as a library's does, and nothing runs
            // beside it.
            all.1.push(OpSize {
                calls,
                library: joint(e),
                sum: joint(e),
            });
        }
    }
    all
}

/// The order of `calls`, as it is or without the waits of call `without`.
fn order_of(calls: &[LaneCall], without: Option<usize>) -> LaneOrder {
    let mut all = LaneOrder::new(2);
    for (k, call) in calls.iter().enumerate() {
        let e = LaneCall {
            lane: call.lane,
            after: if without == Some(k) {
                vec![]
            } else {
                call.after.clone()
            },
        };
        let c = all.clock_for(&e);
        all.add(e, c);
    }
    all
}

/// **PLANTED: a wait that is left out.** The backend lays each step's launches on two lines of a
/// card; the runner takes the order, for every two launches that meet have a place in it. Then each
/// wait is left out alone. The runner names two launches that need each other and have lost their
/// order: a start ends with them (`PlansNotCaptured::Order`).
///
/// The backend also puts each sum over the GPUs behind all before it and in front of all after it,
/// where no need asks for that. Such a wait may go unseen by the runner, for no order that somebody
/// needs is lost with it: these are counted apart, each has a sum at one of its ends, and the
/// backend refuses the order before it captures (`capture::apart`). Every other wait has to be
/// named.
#[test]
fn a_wait_that_is_left_out_is_named() {
    let d = &SMALL.d;
    let mut steps = 0;
    for q in 0..d.plans.len() {
        let (events, sizes) = on_the_card(d, q);
        // The plans that move pages between the host and the cards launch nothing.
        if events.is_empty() {
            continue;
        }
        steps += 1;
        let needs = run_needs(d, q, &events, 0, events.len(), &PlanClocks::of(d, q));
        let order = laid(needs.as_ref(), &sizes, 2);
        assert_eq!(first_lost(needs.as_ref(), &order), None, "clean: plan {q}");
        assert_eq!(first_overlap(&sizes, &order), None, "clean: plan {q}");
        let beside = order.calls().iter().filter(|c| c.lane == 1).count();
        let waits: Vec<usize> = (0..order.calls().len())
            .filter(|k| !order.calls()[*k].after.is_empty())
            .collect();
        let at_a_sum =
            |k: usize| sizes[k].sum || order.calls()[k].after.iter().any(|w| sizes[*w].sum);
        let (mut unseen, mut fences) = (vec![], 0);
        let mut example = None;
        for k in &waits {
            let planted = order_of(order.calls(), Some(*k));
            match first_lost(needs.as_ref(), &planted) {
                None if at_a_sum(*k) => {
                    fences += 1;
                    let (a, b) = first_overlap(&sizes, &planted).expect("the capture refuses it");
                    assert!(sizes[a].sum || sizes[b].sum, "wait {k}: {a}, {b}");
                }
                None => unseen.push(*k),
                Some((first, event)) => {
                    assert!(first < event && *k <= event, "wait {k}: {first}, {event}");
                    example.get_or_insert((*k, first, event));
                }
            }
        }
        println!(
            "LOST plan {q}: {} launches' events, {beside} on stream 1, {} waits, each left out alone: {} named, {fences} at a sum that nothing needs, unseen {unseen:?}; the first {example:?}",
            events.len(),
            waits.len(),
            waits.len() - unseen.len() - fences
        );
        assert!(beside > 0 && waits.len() > 10, "plan {q} has one line");
        assert_eq!(unseen, Vec::<usize>::new(), "plan {q}");
        assert!(fences < waits.len(), "plan {q}: no wait was named");
    }
    assert_eq!(steps, 2, "the two sizes of a step");
}

/// **PLANTED: a pointer that no contract names.** One launch is given one pointer more, to a buffer
/// that stands in the plan for this alone. Asked of the first launch of every contract of every
/// plan; a start refuses the first of each plan.
#[test]
fn a_pointer_that_no_contract_names_is_refused() {
    let mut d = SMALL.d.clone();
    let (mut asked, mut seen) = (0, BTreeSet::new());
    for q in 0..d.plans.len() {
        // One buffer more, on the storage of the first: no contract can name it.
        let one = d.plans[q].frame.buffers[0].clone();
        let other = d.plans[q].frame.buffers.len() as u64;
        d.plans[q].frame.buffers.push(one);
        let mut first = true;
        for u in 0..d.plans[q].units.len() {
            let c = d.plans[q].units[u].contract.0 as usize;
            // A copy has no arguments.
            let Some(j) = d.contracts[c].events.iter().position(|e| {
                e.launches
                    .iter()
                    .all(|l| l.peer.is_none() && !l.args.is_empty())
            }) else {
                continue;
            };
            if !seen.insert(c) {
                continue;
            }
            let at = (PlanIx(q as u64), UnitIx(u as u64));
            let site = Site {
                plan: Some(at.0 .0),
                unit: Some(at.1),
                contract: Some(ContractIx(c as u64)),
                ..Site::none()
            };
            assert_eq!(
                check_args(&d.devices, &d.plans[q].frame, &d.contracts[c], site, &mut 0),
                Ok(()),
                "clean: {at:?}"
            );
            let args = &mut d.contracts[c].events[j].launches[0].args;
            args.push(ArgData::Ptr {
                buffer: BufferIx(other),
                offset: AffineData {
                    linear: LinearData {
                        constant: 0,
                        terms: vec![],
                        stride_terms: vec![],
                    },
                    words: vec![],
                },
            });
            let place = vec![j as i64, 0, args.len() as i64 - 1, other as i64];
            let why = check_args(&d.devices, &d.plans[q].frame, &d.contracts[c], site, &mut 0)
                .map_err(said);
            assert_eq!(why, Err((STRAY_POINTER, place.clone())), "{at:?}");
            if std::mem::take(&mut first) {
                println!("STRAY by the start, plan {q} unit {u}: {place:?}");
                assert_eq!(start(&d), Some((STRAY_POINTER, place)), "plan {q}");
            }
            d.contracts[c].events[j].launches[0].args.pop();
            asked += 1;
        }
        d.plans[q].frame.buffers.pop();
    }
    println!("STRAY {asked} contracts, each with one pointer more");
    assert!(asked > 100, "{asked} contracts were asked");
}
