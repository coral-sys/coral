//! **Faults of the small Gemma 3's step that nothing refuses, and that the words tell**: an
//! attention that reads its pages before the step has stored its rows, and a layer whose rows are
//! not kept. Each is planted in chips of its own. And one that no word tells: a store whose promise
//! that no slot comes twice is false.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{EmittedPrograms, Programs};
use coral_tpu_sim::client::{reached, start_for};
use coral_tpu_sim::gemma::GemmaWhole as Model;
use coral_tpu_sim::otherwise::{planted, Lasting, Otherwise};
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::{all_of, Emitted};
use std::sync::Mutex;

/// A server is ended by a signal, which ends every one of the process: so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

macro_rules! otherwise {
    ($($name:ident, $how:expr;)*) => {$(
        struct $name;
        impl Programs for $name {
            fn of(p: &Emitted) -> (ProgramWire, String) {
                let (wire, text) = EmittedPrograms::of(p);
                let (other, lines) = planted(p, $how);
                (wire, if lines > 0 { other } else { text })
            }
        }
    )*};
}
otherwise! {
    ReadsBeforeTheStore, Otherwise::ReadsBefore;
    LeavesAStoreOut, Otherwise::KeepsNothing(Lasting::Pool);
}

/// Holds that of 16 requests some have other words, or none, on chips with the fault `P`.
fn seen<P: Programs>(name: &'static str) {
    let _turn = TURN.lock();
    let server = start_for::<Model, P>(name).unwrap_or_else(|e| panic!("{e:#?}"));
    let all = Sure::found::<Model>(300_000, &[5, 30, 12, 50], 16, 5);
    let replies = server.asked(&all);
    let right = all.iter().zip(&replies);
    let right = right.filter(|(one, reply)| reply.words().as_ref() == Some(&one.words));
    let right = right.count();
    reached::<Model, P>();
    println!("{name}: {right} of {} requests have their words", all.len());
    assert!(right < all.len(), "the fault is not seen");
}

#[test]
fn an_attention_that_reads_before_the_store_changes_the_words() {
    seen::<ReadsBeforeTheStore>("gemma-before");
}

#[test]
fn a_layer_whose_store_is_left_out_changes_the_words() {
    seen::<LeavesAStoreOut>("gemma-no-store");
}

/// What a store says that promises the compiler that no slot comes twice.
const PROMISE: &str = "unique_indices = true";

/// The operands of the operation in `line`.
fn operands(line: &str) -> Vec<&str> {
    let given = line.split_once("\"(").and_then(|l| l.1.split_once(')'));
    given.map_or(vec![], |(all, _)| all.split(", ").collect())
}

/// The text of `p` whose rows without a slot all keep -1, and in how many stores. The slots of a
/// store are a choice between a number for each such row and the slots as they came; here they are
/// the latter alone.
fn left_at_minus_one(p: &Emitted) -> (String, usize) {
    let mut changed = 0;
    let of = |name: &str| {
        let line = p
            .text
            .lines()
            .find(|l| l.trim().starts_with(&format!("{name} = ")));
        operands(line.unwrap_or_else(|| panic!("{}: nothing makes {name}", p.name)))
    };
    let one = |line: &str| {
        if !line.contains(PROMISE) {
            return line.to_string();
        }
        let at = operands(line)[1];
        let [_, _, came] = of(at)[..] else {
            panic!("{}: the slots {at} are no choice", p.name)
        };
        changed += 1;
        line.replacen(&format!(", {at}, "), &format!(", {came}, "), 1)
    };
    let text = p.text.split_inclusive('\n').map(one).collect();
    (text, changed)
}

struct LeftAtMinusOne;
impl Programs for LeftAtMinusOne {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (wire, _) = EmittedPrograms::of(p);
        (wire, left_at_minus_one(p).0)
    }
}

/// **A store whose promise is false is refused by the promise's own name.** Its rows without a slot
/// store nothing, so no word would tell it. The chips here hold every promise; a compiler does not.
#[test]
fn a_store_whose_promise_is_false_is_refused() {
    let _turn = TURN.lock();
    let changed = all_of::<Model>().iter().map(|p| left_at_minus_one(p).1);
    println!("{} stores have the fault", changed.sum::<usize>());
    let one = Sure::found::<Model>(320_000, &[5], 1, 4).remove(0);
    let server =
        start_for::<Model, LeftAtMinusOne>("gemma-left").unwrap_or_else(|e| panic!("{e:#?}"));
    let reply = server.ask(&one.prompt, 4);
    reached::<Model, LeftAtMinusOne>();
    assert_eq!(reply.words(), None, "the fault is not seen");
    let why = server.why::<LeftAtMinusOne>(&reply);
    println!("{why}");
    assert!(
        why.contains("both go to entry -1, and the text promises that no two indices are equal"),
        "{why}"
    );
}
