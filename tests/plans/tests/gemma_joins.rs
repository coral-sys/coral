//! **Gemma 3 27B over eight ranks on the mesh's own contracts: each merged unit is the join of its
//! declared parts** (`coral_plan_devices::declared::is_joined`), at each step size of the target,
//! in the plans that draw and in the greedy ones. 10 layers see the whole text and 52 a window, in
//! one contract, so both go on by the one rule. In each unit the first or the last operand through
//! a window is told wrong, and each lie is refused for its own cause. Nothing runs. A program of
//! its own beside `mesh`: a process has made-up kernels of one backend.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "merged/cpu_open.rs"]
#[allow(dead_code, unused_imports, reason = "nothing runs here")]
mod cpu_open;
#[path = "mesh/gemma_on_mesh.rs"]
mod gemma_on_mesh;
#[path = "merged/stand_in.rs"]
#[allow(dead_code, reason = "nothing runs here")]
mod stand_in;

use coral_gemma3_tpu::STEP_SIZES;
use coral_kernel_tpu::catalog::HeadChoice;
use coral_plan_devices::declared::{other_ports, reads_written};
use coral_plan_schema::data::*;
use coral_planner_lm::merge::Merging;
use coral_planner_lm::plan::PlanRole;
use stand_in::{is_join, joins, merged_as, Join};
use std::time::Instant;

/// An operand that goes on with the unit's own rows: its port, its node and its place there.
#[derive(Clone, Copy, PartialEq)]
struct GoesOn {
    port: usize,
    node: usize,
    arg: usize,
}

/// Those of `k`.
fn go_on(k: &ContractWire) -> Vec<GoesOn> {
    let mut all = vec![];
    for (node, n) in k.body.iter().enumerate() {
        for (arg, a) in n.args.iter().enumerate() {
            if let OperandWire::Extended { init, .. } = a {
                let port = *init as usize;
                all.push(GoesOn { port, node, arg });
            }
        }
    }
    all
}

/// Those through a window, by the words of their port's count: the length, the end and the
/// beginning of the request's rows, and `low[t]`.
fn through_a_window(k: &ContractWire) -> Vec<GoesOn> {
    let mut all = go_on(k);
    all.retain(|at| k.inputs[at.port].members.words.len() == 4);
    all
}

fn count(k: &mut ContractWire, at: GoesOn) -> &mut AffineWire {
    match &mut k.body[at.node].args[at.arg] {
        OperandWire::Extended { count, .. } => count,
        other => panic!("{other:?}"),
    }
}

/// `low` of the row before.
fn row_before(a: &mut AffineWire) {
    a.words.last_mut().expect("low").1.index.constant -= 1;
}

type Lie = (&'static str, fn(&mut ContractWire, GoesOn));

/// What a merge could get wrong at one operand through a window.
const LIES: [Lie; 8] = [
    ("the operand's count without low", |k, at| {
        count(k, at).words.pop().expect("low");
    }),
    (
        "the operand's count with the low of the row before",
        |k, at| row_before(count(k, at)),
    ),
    ("the port without low", |k, at| {
        k.inputs[at.port].members.words.truncate(3);
        k.inputs[at.port].view.guards[2].words.truncate(3);
    }),
    ("the port's count alone without low", |k, at| {
        k.inputs[at.port].members.words.pop().expect("low");
    }),
    ("the port with the low of the row before", |k, at| {
        row_before(&mut k.inputs[at.port].members);
        row_before(&mut k.inputs[at.port].view.guards[2]);
    }),
    (
        "the port's guard alone with the low of the row before",
        |k, at| row_before(&mut k.inputs[at.port].view.guards[2]),
    ),
    ("the first row taken away twice", |k, at| {
        let words = &mut k.inputs[at.port].members.words;
        let first = words[2].clone();
        words.push(first);
    }),
    ("the port as it was before the merge", |k, at| {
        k.inputs[at.port].members = count(k, at).clone();
    }),
];

/// `j` whose parts say that a step may have one row more than the window of the port `at`.
fn a_step_past_the_window(j: &Join, at: GoesOn) -> Join {
    let bounds = &j.contract.inputs[at.port].view.bounds;
    let (rows, most) = (bounds[0].terms[0].1.clone(), bounds[1].constant);
    assert_eq!(most, 1_024);
    let mut past = Join {
        at: j.at,
        contract: j.contract.clone(),
        parts: j.parts.clone(),
        buffers: j.buffers,
    };
    let mut changed = 0;
    for f in past.parts.iter_mut().flat_map(|k| &mut k.events[0].int_pre) {
        if let AssertWire::AllHold {
            rank: 0,
            conclusion,
            ..
        } = f
        {
            let l = &mut conclusion.linear;
            if l.terms.len() == 1 && l.terms[0] == (-1, rows.clone()) {
                l.constant = most + 1;
                changed += 1;
            }
        }
    }
    assert!(changed > 0, "no part says how many rows it takes");
    past
}

/// What one merged unit answered.
#[derive(Default)]
struct Answer {
    right: usize,
    whole: usize,
    window: usize,
    lies: usize,
}

/// Whether `j` is the join of its parts, and that each lie told of it is refused for its cause.
fn asked(name: &str, j: &Join) -> Answer {
    let (on, slid) = (go_on(&j.contract).len(), through_a_window(&j.contract));
    let began = Instant::now();
    let said = is_join(j, &j.contract);
    println!(
        "GEMMA {name}, unit {}: {} parts, {} go on by the whole text, {} through a window: {said:?} in {:?}",
        j.at.1,
        j.parts.len(),
        on - slid.len(),
        slid.len(),
        began.elapsed()
    );
    let mut answer = Answer {
        right: usize::from(said.is_ok()),
        whole: on - slid.len(),
        window: slid.len(),
        lies: 0,
    };
    if let [first, .., last] = slid[..] {
        for (n, (lie, plant)) in LIES.iter().enumerate() {
            let at = if n % 2 == 0 { first } else { last };
            let mut wrong = j.contract.clone();
            plant(&mut wrong, at);
            assert!(wrong != j.contract, "{lie}: nothing is planted");
            let why = is_join(j, &wrong).err().map(|(_, why)| why);
            assert_eq!(why, Some(other_ports()), "{name}, port {}: {lie}", at.port);
            answer.lies += 1;
        }
        let past = a_step_past_the_window(j, first);
        let why = is_join(&past, &j.contract).err().map(|(_, why)| why);
        assert_eq!(why, Some(reads_written()), "{name}: a step past the window");
        answer.lies += 1;
    }
    answer
}

#[test]
fn whole_steps_of_gemma_are_joins() {
    are_joins(HeadChoice::Sampled);
}

/// The same of the plans for a step in which nobody draws.
#[test]
fn whole_steps_of_gemma_that_take_the_largest_logit_are_joins() {
    are_joins(HeadChoice::Greedy);
}

fn are_joins(choice: HeadChoice) {
    let plans = gemma_on_mesh::plans_by(choice, &gemma_on_mesh::model(), STEP_SIZES);
    let old = plans.deployment.clone();
    let m = merged_as(plans, Merging::WholeStep);
    let all = joins(&old, &m);
    let sizes = m.plans.plans.iter();
    let sizes = sizes
        .filter(|p| matches!(p.role, PlanRole::Serving(_)))
        .count();
    let layers = all
        .iter()
        .filter(|j| !go_on(&j.contract).is_empty())
        .count();
    assert!(
        sizes > 0 && layers == sizes,
        "one unit of all layers a step size"
    );
    let sum = std::thread::scope(|s| {
        let each: Vec<_> = all
            .iter()
            .map(|j| {
                let name = format!("{:?}", m.plans.plans[j.at.0].role);
                s.spawn(move || asked(&name, j))
            })
            .collect();
        let mut sum = Answer::default();
        for a in each {
            let a = a.join().expect("an answer");
            sum.right += a.right;
            sum.whole += a.whole;
            sum.window += a.window;
            sum.lies += a.lies;
        }
        sum
    });
    println!(
        "GEMMA {choice:?}: {} of {} merged units are the join of their parts; {} operands of the whole text and {} through a window; {} lies refused",
        sum.right,
        all.len(),
        sum.whole,
        sum.window,
        sum.lies
    );
    // 16 operands a layer, over eight ranks.
    assert_eq!(sum.right, all.len());
    assert_eq!([sum.whole, sum.window], [10 * 16 * sizes, 52 * 16 * sizes]);
    assert_eq!(sum.lies, (LIES.len() + 1) * sizes);
}
