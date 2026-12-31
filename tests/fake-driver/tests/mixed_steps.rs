//! **One session with captured and with eager plans** (compiled only with
//! `--cfg coral_fake_driver`): the engine's path (`support/two_gpus/path.rs`) on one and on two
//! fake GPUs. A plan says which it is (`PlanData::captured`), and startup makes a graph of a
//! captured one alone.
//!
//! The plans are the small Llama's as they are built, and after them an eager twin of each step's
//! plan, equal but for that word (`small_with_eager_twins`).
//!
//! - Each step's plan as it is built has one graph a GPU, which its steps replay. The load plan and
//!   the plans that update the block table say `None` and have no graph, and the twins have none.
//! - Steps of both, one at a time, and on one GPU on the way together: the captured ones are
//!   replays, the eager ones launches, every GPU gets the same launches, and the words are right.
//! - On two GPUs the plans have collectives, and an eager step's would be called plainly beside
//!   those of a replay. So with more than one step on its way such plans are refused by name, also
//!   one that says it is captured and of which one launch cannot be.
//! - A plan that says it is captured and has a collective that no graph takes is refused by name
//!   with one step on its way too.
//!
//! A launch of an eager plan that its GPU takes in no record is refused at startup:
//! `refused_launch.rs` has it. No kernel runs.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_fake_driver::all_without_loader_variables;
use coral_ffi_fakes::graph::live_graphs;
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_planner_lm::plan::PlanRole;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{LazyLock, Mutex, PoisonError};
use two_gpus::path::Driven;
use two_gpus::pick::{self, check_tokens};
use two_gpus::run::Part;
use two_gpus::{
    small_on, small_with_eager_twins, small_with_loose_calls, small_with_twins, Small, HOST,
};

#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

static ONE: LazyLock<Small> =
    LazyLock::new(|| small_with_eager_twins(1).unwrap_or_else(|e| panic!("one GPU: {e}")));
static TWO: LazyLock<Small> =
    LazyLock::new(|| small_with_eager_twins(2).unwrap_or_else(|e| panic!("two GPUs: {e}")));

/// The fake's records and the sampler are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// Runs `body`, the body of the test `name`, on one GPU and on two, alone and without the loader's
/// variables.
fn on_both(name: &str, body: impl Fn(&'static Small)) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        // Making one takes seconds, so both are made at once.
        std::thread::scope(|s| {
            s.spawn(|| LazyLock::force(&TWO));
            LazyLock::force(&ONE);
        });
        body(&ONE);
        body(&TWO);
    }
}

/// The steps' plans, each with its most requests and steps.
fn step_plans(small: &Small) -> Vec<(usize, u64, u64)> {
    let of = |(p, role): (usize, &PlanRole)| match role {
        PlanRole::Serving(c) => Some((p, c.requests, c.tokens)),
        _ => None,
    };
    small
        .plans()
        .plans
        .iter()
        .map(|out| &out.role)
        .enumerate()
        .filter_map(of)
        .collect()
}

/// The steps' plans as they are built, and their eager twins, in the same order.
fn built_and_eager(small: &Small) -> [Vec<(usize, u64, u64)>; 2] {
    let mut built = step_plans(small);
    let eager = built.split_off(built.len() / 2);
    assert!(!built.is_empty() && built.iter().all(|c| captured(small, c.0)));
    assert!(eager.len() == built.len() && eager.iter().all(|c| !captured(small, c.0)));
    [built, eager]
}

fn captured(small: &Small, plan: usize) -> bool {
    small.data().plans[plan].captured.is_some()
}

/// Submits a step of plan `plan`: a token of each of its requests, or a prompt of one. A class has
/// pages of its own, so the block table changes from one class to another.
fn submit(x: &mut Driven<'_>, (plan, requests, steps): (usize, u64, u64)) {
    let n = |n: u64| u32::try_from(n).expect("a few");
    let (many, prompt): (Vec<u32>, Vec<u32>) = ((1..=16).collect(), (0..n(steps)).collect());
    let pages: Vec<[u32; 1]> = (0..n(requests)).map(|r| [1 + r + n(requests)]).collect();
    let parts: Vec<Part<'_>> = if requests == steps {
        pages
            .iter()
            .map(|p| Part {
                pages: p,
                start: 3,
                tokens: &[7],
            })
            .collect()
    } else {
        vec![Part {
            pages: &many,
            start: 0,
            tokens: &prompt,
        }]
    };
    x.step_in(plan, &parts)
        .unwrap_or_else(|e| panic!("plan {plan}, {requests} requests, {steps} steps: {e:?}"));
}

/// What a step asked of the GPUs.
#[derive(Debug, Default, PartialEq, Eq)]
struct Asked {
    /// The graphs launched, in order.
    graphs: Vec<u64>,
    /// The kernels, the products and the collectives of each stream, in order: a graph's too, as
    /// the driver ran them.
    work: BTreeMap<u64, Vec<Call>>,
}

fn asked(calls: Vec<Call>) -> Asked {
    let mut out = Asked::default();
    for c in calls {
        let stream = match &c {
            Call::GraphLaunch(graph, _) => {
                out.graphs.push(*graph);
                continue;
            }
            Call::Launch { stream, .. } => *stream,
            Call::Matmul(m) => m.stream,
            Call::Coll(m) => m.stream,
            _ => continue,
        };
        out.work.entry(stream).or_default().push(c);
    }
    out
}

fn tokens(x: &mut Driven<'_>) -> Vec<i64> {
    x.tokens()
        .unwrap_or_else(|e| panic!("{e:?}"))
        .expect("a step is on its way")
}

/// A path of depth `depth` on `small`, loaded, and the graphs that its startup made.
fn open(small: &Small, depth: usize) -> (Driven<'_>, BTreeSet<u64>) {
    let others = live_graphs();
    let _before = take_calls();
    let x =
        Driven::open(small, depth).unwrap_or_else(|e| panic!("{} GPUs: {e}", small.gpus().len()));
    assert_eq!(asked(take_calls()).graphs, Vec::<u64>::new(), "the load");
    let made = live_graphs().difference(&others).copied().collect();
    pick::install();
    (x, made)
}

#[test]
fn startup_makes_the_graphs_of_the_captured_plans_alone() {
    on_both(
        "startup_makes_the_graphs_of_the_captured_plans_alone",
        |small| {
            let (gpus, d, [built, eager]) =
                (small.gpus().len(), small.data(), built_and_eager(small));
            // What the plans that say `None` launch on a GPU: copies from the host, and in the load
            // of two GPUs one kernel, which stores weights a second time (`qualify_covers.rs` says
            // which).
            for (p, out) in small.plans().plans.iter().enumerate() {
                let step = matches!(out.role, PlanRole::Serving(_));
                assert_eq!(
                    captured(small, p),
                    step && eager.iter().all(|c| c.0 != p),
                    "{gpus} GPUs, plan {p}, {:?}",
                    out.role
                );
                if !step {
                    let contracts = d.plans[p]
                        .units
                        .iter()
                        .map(|u| &d.contracts[usize::try_from(u.contract.0).expect("one")]);
                    let launches = contracts.flat_map(|c| &c.events).flat_map(|e| &e.launches);
                    let on_a_gpu: Vec<_> = launches.filter(|l| l.device != HOST).collect();
                    let (copies, others): (Vec<_>, Vec<_>) =
                        on_a_gpu.into_iter().partition(|l| l.peer == Some(HOST));
                    let kernels: BTreeSet<_> = others.iter().map(|l| &l.digest).collect();
                    let stores = usize::from(gpus == 2 && matches!(out.role, PlanRole::Load));
                    assert!(
                        !copies.is_empty() && kernels.len() == stores,
                        "{gpus} GPUs, plan {p}: {} kernels",
                        kernels.len()
                    );
                    assert!(
                        others.iter().all(|l| l.peer.is_none() && l.comm.is_none()),
                        "{gpus} GPUs, plan {p}: a launch is no kernel's"
                    );
                    println!(
                    "{gpus} GPUs, plan {p}, {:?}: {} copies from the host, {} launches of {stores} kernels",
                    out.role,
                    copies.len(),
                    others.len()
                );
                }
            }
            let (mut x, made) = open(small, 1);
            let mut of_steps = BTreeSet::new();
            for (step, class) in (0..).zip(built) {
                submit(&mut x, class);
                let graphs = asked(take_calls()).graphs;
                assert_eq!(
                    check_tokens(step, &tokens(&mut x)),
                    Ok(()),
                    "{gpus} GPUs, {class:?}"
                );
                println!("{gpus} GPUs, step plan {class:?}: graphs {graphs:x?}");
                assert_eq!(graphs.len(), gpus, "{class:?}: a graph a GPU");
                let _the_wait = take_calls();
                assert!(
                    graphs.into_iter().all(|g| of_steps.insert(g)),
                    "{class:?}: a graph of another plan"
                );
            }
            assert_eq!(
                made, of_steps,
                "{gpus} GPUs: startup made a graph that is no step plan's"
            );
            x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
        },
    );
}

#[test]
fn captured_steps_replay_and_eager_ones_launch_in_one_session() {
    on_both(
        "captured_steps_replay_and_eager_ones_launch_in_one_session",
        |small| {
            let (gpus, [whole, eager]) = (small.gpus().len(), built_and_eager(small));
            // Two GPUs' steps have collectives, so there one is on its way at a time.
            let together = gpus == 1;
            let (mut x, made) = open(small, if together { 4 } else { 1 });
            assert_eq!(
                made.len(),
                whole.len() * gpus,
                "{gpus} GPUs: a graph a GPU of each captured plan, and no other"
            );

            // Each step alone, in both of its plans.
            let mut step = 0;
            for (c, e) in whole.iter().zip(&eager) {
                assert_eq!((c.1, c.2), (e.1, e.2));
                let [replayed, launched] = [c, e].map(|class| {
                    submit(&mut x, *class);
                    let got = asked(take_calls());
                    assert_eq!(
                        check_tokens(step, &tokens(&mut x)),
                        Ok(()),
                        "{gpus} GPUs, {class:?}"
                    );
                    let _the_wait = take_calls();
                    step += 1;
                    got
                });
                assert_eq!(
                    (replayed.graphs.len(), launched.graphs.len()),
                    (gpus, 0),
                    "{gpus} GPUs, {c:?}: the replays"
                );
                assert_eq!(
                    launched.work.len(),
                    gpus,
                    "{gpus} GPUs, {c:?}: every GPU launches"
                );
                assert!(
                    replayed.work == launched.work,
                    "{gpus} GPUs, {c:?}: a GPU got other launches"
                );
            }

            if !together {
                return x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
            }
            // Four on the way, a captured one and an eager one by turns, each of another class than
            // the one before.
            let turns: Vec<_> = (0..3 * whole.len())
                .map(|i| if i % 2 == 0 { &whole } else { &eager }[i % whole.len()])
                .collect();
            for (i, class) in turns.iter().enumerate() {
                if i >= 4 {
                    assert_eq!(
                        check_tokens(step, &tokens(&mut x)),
                        Ok(()),
                        "{gpus} GPUs, {:?}",
                        turns[i - 4]
                    );
                    step += 1;
                }
                let _before = take_calls();
                submit(&mut x, *class);
                let graphs = asked(take_calls()).graphs.len();
                assert_eq!(
                    graphs,
                    if captured(small, class.0) { gpus } else { 0 },
                    "{gpus} GPUs, {class:?}: the replays"
                );
            }
            for class in &turns[turns.len() - 4..] {
                assert_eq!(
                    check_tokens(step, &tokens(&mut x)),
                    Ok(()),
                    "{gpus} GPUs, {class:?}"
                );
                step += 1;
            }
            x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
        },
    );
}

/// What refuses a path of depth `depth` on `small`; `None`: it opened, and closed again.
fn refused(small: &Small, depth: usize) -> Option<String> {
    match Driven::opened(small, depth) {
        Err(why) => Some(why),
        Ok(x) => {
            x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
            None
        }
    }
}

/// **Where two submissions may be on their way, a plan with a collective has its graphs or no path
/// opens**: an eager one, and one that is to be captured and has a launch that no capture takes.
/// The refusal names the first such plan and the GPUs are closed. One submission at a time takes
/// both, and so does one GPU, whose plans have no collective. The plans as they are built open with
/// two.
#[test]
fn a_collective_without_a_graph_is_refused_where_two_steps_may_be_on_their_way() {
    const NAME: &str =
        "a_collective_without_a_graph_is_refused_where_two_steps_may_be_on_their_way";
    if !all_without_loader_variables(NAME).unwrap_or_else(|e| panic!("{e}")) {
        return;
    }
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let of = |s: Result<Small, String>| s.unwrap_or_else(|e| panic!("{e}"));
    let (built, uncaptured) = (of(small_on(2)), of(small_with_twins(2)));
    let first = built.plans().plans.len();
    assert_eq!(
        refused(&built, 2),
        None,
        "each plan as it is built has its graphs"
    );
    for (what, small) in [
        ("an eager plan", &*TWO),
        ("a plan with a launch that is not captured", &uncaptured),
    ] {
        let why = refused(small, 2).unwrap_or_else(|| panic!("{what} opened at depth 2"));
        println!("{what}: {why}");
        assert!(
            why.contains(&format!("Capture(LooseCollective {{ plan: {first} }})")),
            "{what}: {why}"
        );
        assert!(why.ends_with("its teardown: Ok(())"), "{what}: {why}");
        assert_eq!(refused(small, 1), None, "{what}: one submission at a time");
    }
    assert_eq!(refused(&ONE, 2), None, "one GPU has no collective");
}

/// **A plan that is to be captured and has a collective that no graph takes opens no path, with one
/// submission on its way neither**: its steps would call the collective plainly, a new one each
/// time, and nobody would be told. The refusal names the plan and the GPUs are closed. The plans as
/// they are built open.
#[test]
fn a_collective_that_no_graph_takes_is_refused_with_one_step_on_its_way_too() {
    const NAME: &str = "a_collective_that_no_graph_takes_is_refused_with_one_step_on_its_way_too";
    if !all_without_loader_variables(NAME).unwrap_or_else(|e| panic!("{e}")) {
        return;
    }
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let of = |s: Result<Small, String>| s.unwrap_or_else(|e| panic!("{e}"));
    let (built, loose) = (of(small_on(2)), of(small_with_loose_calls()));
    let first = built.plans().plans.len();
    assert_eq!(
        refused(&built, 1),
        None,
        "each plan as it is built has its graphs"
    );
    for depth in [1, 2] {
        let why = refused(&loose, depth).unwrap_or_else(|| panic!("it opened at depth {depth}"));
        assert!(
            why.contains(&format!("Capture(LooseCollective {{ plan: {first} }})")),
            "depth {depth}: {why}"
        );
        assert!(
            why.ends_with("its teardown: Ok(())"),
            "depth {depth}: {why}"
        );
    }
}
