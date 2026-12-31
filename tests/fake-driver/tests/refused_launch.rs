//! **A launch that its GPU takes in no record ends the path's startup**
//! (`session/path/capture.rs`), on one fake GPU and on two. One launch of the small Llama's plans
//! is changed, in the plan that is captured last of those that have a launch of their own, on the
//! last GPU:
//!
//! - The block of its kernel is another, or its grid has no item: startup says which plan, which
//!   event and the backend's code. The graphs captured before are gone, and every GPU is closed.
//! - On two GPUs, a launch of the same plan on the first GPU reads a parameter besides: the refusal
//!   is the same.
//! - The plan is an eager one, which gets no graph: the refusal is the same, at startup.
//!
//! A plan whose launch only reads a parameter opens: `replay_record.rs` has it.
//!
//! No kernel runs. Compiled only with `--cfg coral_fake_driver`.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_gpu::backend::{refused_at, REFUSED_BLOCK};
use coral_runtime_plugin::plugin::backend::{Fault, FaultKind, FaultOrigin};
use coral_runtime_runner::runner::plan_events::grouped::by_gpu;
use coral_runtime_runner::runner::plan_events::{Doing, PlanEvents, PlanOwner};
use coral_fake_driver::all_without_loader_variables;
use coral_ffi_fakes::graph::live_graphs;
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{
    AffineData, AssertData, DeploymentData, LaunchData, LinearData, SrcData, VarData,
};
use coral_plan_ir::ids::ParamIx;
use std::collections::BTreeSet;
use std::sync::{Mutex, PoisonError};
use two_gpus::path::Driven;
use two_gpus::{small_on, Small};
use vstd::prelude::Ghost;

#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

/// The fake's records are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// One launch of the plans: launch `launch` of event `local` of contract `contract`. Plan `plan` is
/// the first that has it, at event `event` of its list with each GPU's launches together.
#[derive(Clone, Copy, Debug)]
struct Site {
    plan: usize,
    event: usize,
    contract: usize,
    local: usize,
    launch: usize,
}

fn to_usize(x: u64) -> usize {
    usize::try_from(x).expect("an index")
}

/// A kernel's launch on GPU `gpu` that no earlier plan has, in the last serving plan that has one.
/// `x` is a path over the same plans.
fn last_new_launch(small: &Small, x: &mut Driven<'_>, gpu: u64) -> Site {
    let d = small.data();
    let (mut seen, mut last) = (BTreeSet::new(), None);
    for (plan, out) in small.plans().plans.iter().enumerate() {
        let own = x
            .path()
            .startup_ref()
            .plans()
            .plan(plan)
            .events()
            .events
            .clone();
        let list = by_gpu(
            d,
            plan,
            Ghost::assume_new(),
            PlanEvents {
                events: own,
                reads: vec![],
            },
        );
        for (event, e) in list.events.iter().enumerate() {
            if e.owner != PlanOwner::Device(gpu) || !matches!(e.doing, Doing::Launch { .. }) {
                continue;
            }
            let (contract, local) = (to_usize(d.plans[plan].units[e.unit].contract.0), e.local);
            let mine = |l: &LaunchData| l.device == gpu && l.comm.is_none() && l.block.len() == 3;
            let launch = d.contracts[contract].events[local]
                .launches
                .iter()
                .position(mine);
            if let (true, Some(launch), PlanRole::Serving(_)) =
                (seen.insert((contract, local)), launch, &out.role)
            {
                last = Some(Site {
                    plan,
                    event,
                    contract,
                    local,
                    launch,
                });
            }
        }
    }
    last.expect("a launch of a serving plan")
}

fn sum(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: LinearData {
            constant,
            terms,
            stride_terms: vec![],
        },
        words: vec![],
    }
}

fn launch(d: &mut DeploymentData, s: Site) -> &mut LaunchData {
    &mut d.contracts[s.contract].events[s.local].launches[s.launch]
}

/// The block of the launch at `s` is another than its kernel's.
fn other_block(d: &mut DeploymentData, s: Site) {
    launch(d, s).block[0].linear.constant += 1;
}

/// The grid of the launch at `s` has no item.
fn no_item(d: &mut DeploymentData, s: Site) {
    launch(d, s).grid[0] = sum(0, vec![]);
}

/// The grid of the launch at `s` reads parameter 0. Its contract is also given the parameter's
/// range as a precondition, without which the plans would not be taken.
fn reads_a_parameter(d: &mut DeploymentData, s: Site) {
    let read = |constant, k| sum(constant, vec![(k, VarData::Param(ParamIx(0)))]);
    launch(d, s).grid[0] = read(1, 1);
    let mut ranges = vec![];
    for p in &mut d.plans {
        for u in p
            .units
            .iter_mut()
            .filter(|u| to_usize(u.contract.0) == s.contract)
        {
            ranges.push(p.frame.params[0]);
            u.int_srcs[0].srcs.extend([SrcData::Args, SrcData::Args]);
        }
    }
    let (lo, hi) = ranges
        .into_iter()
        .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
        .expect("a plan has it");
    let holds = |conclusion| AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    };
    d.contracts[s.contract].events[0]
        .int_pre
        .extend([holds(read(-lo, 1)), holds(read(hi, -1))]);
}

/// The plan of the launch at `s` is not captured.
fn eager(d: &mut DeploymentData, s: Site) {
    d.plans[s.plan].captured = None;
}

type Edit = fn(&mut DeploymentData, Site);

/// The path over the plans with `edits` is refused for the last edit's launch with `fault`, and
/// leaves nothing behind. Gives `small` back as it was.
fn refused(small: Small, what: &str, edits: &[(Edit, Site)], fault: &str) -> Small {
    let (gpus, s, was) = (
        small.gpus().len(),
        edits.last().expect("an edit").1,
        small.data().clone(),
    );
    let changed = small.changed(|d, _| edits.iter().for_each(|(edit, s)| edit(d, *s)));
    let changed = changed.unwrap_or_else(|e| panic!("{gpus} GPUs, {what}: {e}"));
    let _before = take_calls();
    let why = Driven::opened(&changed, 1).err();
    let want = format!(
        "Capture(Refused {{ plan: {}, event: {}, fault: {fault} }})",
        s.plan, s.event
    );
    assert_eq!(
        why,
        Some(format!("the path: {want}, its teardown: Ok(())")),
        "{gpus} GPUs, {what}"
    );
    let ended = take_calls()
        .iter()
        .filter(|c| matches!(c, Call::GraphDestroy { .. }))
        .count();
    assert!(
        ended >= gpus,
        "{gpus} GPUs, {what}: {ended} graphs were captured before and ended"
    );
    assert_eq!(live_graphs(), BTreeSet::new(), "{gpus} GPUs, {what}");
    changed
        .changed(|d, _| *d = was)
        .unwrap_or_else(|e| panic!("{gpus} GPUs: {e}"))
}

/// What the refusal of a launch at `s` with no item says: the resolver's cause, and the launch's
/// place in its event.
fn no_items(s: Site) -> String {
    let place = Some(u32::try_from(s.launch).expect("a place"));
    let why = "a dimension of a launch is 0 or too large";
    format!(
        "{:?}",
        Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Contract, why, place)
    )
}

fn refusals(gpus: usize) {
    let small = small_on(gpus).unwrap_or_else(|e| panic!("{gpus} GPUs: {e}"));
    let mut x = Driven::opened(&small, 1)
        .unwrap_or_else(|e| panic!("{gpus} GPUs, the plans unchanged: {e}"));
    let [first, s] =
        [small.gpus()[0], small.gpus()[gpus - 1]].map(|gpu| last_new_launch(&small, &mut x, gpu));
    x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
    println!("{gpus} GPUs: {s:?}");

    let block = format!("{:?}", refused_at(REFUSED_BLOCK, 0));
    let small = refused(small, "another block", &[(other_block, s)], &block);
    let small = refused(
        small,
        "another block in an eager plan",
        &[(eager, s), (other_block, s)],
        &block,
    );
    if gpus > 1 {
        assert_eq!(first.plan, s.plan, "the two GPUs' launches are one plan's");
        refused(
            small,
            "no item, and a parameter on GPU 0",
            &[(reads_a_parameter, first), (no_item, s)],
            &no_items(s),
        );
    } else {
        refused(small, "no item", &[(no_item, s)], &no_items(s));
    }
}

/// Runs the body of the test `name` alone and without the loader's variables.
fn alone(name: &str, body: impl FnOnce()) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        body();
    }
}

#[test]
fn one_gpu_refuses_a_launch_that_no_record_can_send() {
    alone("one_gpu_refuses_a_launch_that_no_record_can_send", || {
        refusals(1)
    });
}

#[test]
fn two_gpus_refuse_a_launch_that_no_record_can_send() {
    alone("two_gpus_refuse_a_launch_that_no_record_can_send", || {
        refusals(2)
    });
}
