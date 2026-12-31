//! **An engine that lacks an operator of the model is refused by that operator's name**, before any
//! device is open, and the engine that has it takes the same plans. A test run of a proved check.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, and the test ends with it"
)]
use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
use coral_plan_ir::refusal::Refusal;
use coral_plan_schema::open::OpenRefusedWire;
use coral_test_plans::made_up;
use external_composed_engine::parts::{without_square_relu, Rule};
use external_composed_engine::{compose, NoPrefixes, NotComposed};
use external_composed_engine_run::config::{checks, opens};
use external_composed_engine_run::tiny::{Tiny, MAMBA2, RWKV7};
use external_composed_engine_run::{open, Parts};

/// The engine that lacks it.
type Lacks = without_square_relu::Engine<made_up::Kernels>;
type LacksRule = without_square_relu::Rule;

/// What it lacks.
const LACKING: &str = "external.rwkv7/square-relu";

fn composed(tiny: &Tiny) -> Result<(), NotComposed> {
    let c = checks(tiny, 2);
    compose::<Parts, Rule, _>(&c.model, &c.plan, &c.origins).map(|_| ())
}

fn composed_without(tiny: &Tiny) -> Result<(), NotComposed> {
    let c = checks(tiny, 2);
    compose::<Lacks, LacksRule, _>(&c.model, &c.plan, &c.origins).map(|_| ())
}

/// The row of the plans' table of operators that names what it lacks.
fn row() -> usize {
    let plan = checks(&RWKV7, 2).plan;
    plan.policy
        .ops
        .iter()
        .position(|op| op.id == LACKING)
        .expect("RWKV-7 uses the operator")
}

#[test]
fn the_whole_engine_takes_both_models() {
    for tiny in [&RWKV7, &MAMBA2] {
        composed(tiny).unwrap_or_else(|e| panic!("{}: {e:?}", tiny.name));
    }
}

#[test]
fn without_an_operator_of_the_model_the_check_refuses_the_plan() {
    let Err(NotComposed::Plan(why)) = composed_without(&RWKV7) else {
        panic!("it is not refused by the check")
    };
    println!("RWKV-7 on the engine without {LACKING}: {why:?}");
    assert_eq!(
        why,
        Refusal::Library(LibraryRefusal::UnknownId(
            SpecKind::Op,
            row(),
            LACKING.to_string()
        ))
    );
}

/// Mamba-2 has no such operator, so the refusal above is about what a model uses, and nothing else
/// is wrong with that engine.
#[test]
fn the_same_engine_takes_a_model_that_does_not_use_it() {
    composed_without(&MAMBA2).unwrap_or_else(|e| panic!("{e:?}"));
}

/// The start of a server says the same, in the words of its own answer, and leaves no device open.
#[test]
fn the_start_refuses_it_too() {
    let Err(refused) = open::<Lacks, LacksRule, NoPrefixes, _, _>(opens(&RWKV7, 2), Some(()))
    else {
        panic!("it started")
    };
    let lacks = OpenRefusedWire::Library {
        why: "no plugin has the spec's id".into(),
        kind: "op".into(),
        id: LACKING.into(),
        numbers: vec![row() as u64],
    };
    assert_eq!((refused.why, refused.at_rest), (lacks, true));
}
