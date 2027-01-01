//! **The store that promises the compiler that no slot comes twice**, in the small twin of the v6e
//! server. A compiler does not look whether the promise holds, and the simulated chips do: a store
//! with two equal slots is refused, those of rows that store nothing too.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{said, EmittedPrograms, Programs};
use coral_tpu_sim::client::{reached, start_for};
use coral_tpu_sim::small::TwinWhole as Model;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::{all_of, Emitted};
use std::sync::Mutex;

/// What a store says that makes the promise.
const PROMISE: &str = "unique_indices = true";

/// The operands of the line that makes `name`.
fn operands<'a>(text: &'a str, name: &str) -> Vec<&'a str> {
    let line = text.lines().find_map(|l| {
        let (made, rest) = l.trim().split_once(" = ")?;
        (made == name).then_some(rest)
    });
    let given = line.and_then(|l| l.split_once("\"(")?.1.split_once(')'));
    given.map_or(vec![], |(all, _)| all.split(", ").collect())
}

/// The text of `p` whose rows without a slot all keep -1, and how many stores have the fault. The
/// slots of a store are a choice between a number for each such row and the slots as they came;
/// here they are the latter alone.
fn left_at_minus_one(p: &Emitted) -> (String, usize) {
    let (mut out, mut changed) = (String::new(), 0);
    for line in p.text.split_inclusive('\n') {
        let mut now = line.to_string();
        if line.contains(PROMISE) {
            let given = line.split_once("\"(").and_then(|l| l.1.split_once(')'));
            let given = given.expect("a store's operands").0;
            let at = given.split(", ").nth(1).expect("its slots");
            let choice = operands(&p.text, at);
            let [_, _, came] = choice[..] else {
                panic!("{}: the slots {at} are no choice", p.name)
            };
            now = line.replacen(&format!(", {at}, "), &format!(", {came}, "), 1);
            changed += usize::from(now != line);
        }
        out.push_str(&now);
    }
    (out, changed)
}

/// The programs whose rows without a slot all keep -1.
struct LeftAtMinusOne;

impl Programs for LeftAtMinusOne {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        (p.wire.clone(), left_at_minus_one(p).0)
    }
}

/// A server is ended by a signal, which ends every one of the process: so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// **The honest store keeps its promise in steps with free rows**, and the words are right.
#[test]
fn a_store_that_keeps_its_promise_is_taken() {
    let _turn = TURN.lock();
    let promising: Vec<_> = all_of::<Model>()
        .iter()
        .filter(|p| p.text.contains(PROMISE))
        .collect();
    let stores: usize = promising
        .iter()
        .map(|p| p.text.matches(PROMISE).count())
        .sum();
    let all = Sure::found::<Model>(3_100_000, &[5, 9, 40, 70], 8, 6);
    let server =
        start_for::<Model, EmittedPrograms>("twin-store").unwrap_or_else(|e| panic!("{e:#?}"));
    server.right(&all);
    assert_eq!(said::<EmittedPrograms>().all(), Vec::<String>::new());
    let runs = said::<EmittedPrograms>().runs();
    let had: u64 = promising.iter().filter_map(|p| runs.get(p.name)).sum();
    println!(
        "{} of {} programs promise it, in {stores} stores; {had} runs of them",
        promising.len(),
        all_of::<Model>().len()
    );
    assert!(stores > 0 && had > 0, "no store with the promise ran");
}

/// **Rows without a slot that are all left at -1 make the promise false**, and the run is refused
/// by that name. They store nothing, so no word would tell it.
#[test]
fn rows_without_a_slot_left_at_one_number_are_refused() {
    let _turn = TURN.lock();
    let changed: usize = all_of::<Model>()
        .iter()
        .map(|p| left_at_minus_one(p).1)
        .sum();
    println!("{changed} stores have the fault");
    assert!(changed > 0);
    let all = Sure::found::<Model>(3_200_000, &[5], 1, 4);
    let server =
        start_for::<Model, LeftAtMinusOne>("twin-store-left").unwrap_or_else(|e| panic!("{e:#?}"));
    let reply = server.ask(&all[0].prompt, 4);
    reached::<Model, LeftAtMinusOne>();
    assert_eq!(reply.words(), None, "the fault is not seen");
    let why = server.why::<LeftAtMinusOne>(&reply);
    println!("{why}");
    assert!(
        why.contains("both go to entry -1, and the text promises that no two indices are equal"),
        "{why}"
    );
}
