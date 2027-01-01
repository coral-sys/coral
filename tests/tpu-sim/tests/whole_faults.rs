//! **What goes wrong inside a step of one program, and who sees it.** The attention of a whole step
//! has to see the rows that the same program stores. A program whose attention reads the pages as
//! they came in is a right text with right arrays, so no look at its data can see it: the words do.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{EmittedPrograms, Programs};
use coral_tpu_sim::client::{reached, start_for};
use coral_tpu_sim::model::prompt;
use coral_tpu_sim::otherwise::{planted, Lasting, Otherwise};
use coral_tpu_sim::small::WholeInRanks as Model;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::{all_of, Emitted};
use std::sync::Mutex;

/// Programs with the fault `$how`, only where a step is one program.
macro_rules! otherwise {
    ($($name:ident, $how:expr;)*) => {$(
        struct $name;
        impl Programs for $name {
            fn of(p: &Emitted) -> (ProgramWire, String) {
                let (wire, text) = EmittedPrograms::of(p);
                // Only a whole step reads a pool that it has stored itself.
                let whole = planted(p, Otherwise::ReadsBefore).1 > 0;
                (wire, if whole { planted(p, $how).0 } else { text })
            }
        }
    )*};
}
otherwise! {
    ReadsBeforeTheStore, Otherwise::ReadsBefore;
    ReadsBeforeTheStoreOnOldPages, Otherwise::ReadsBefore;
    LeavesAStoreOut, Otherwise::KeepsNothing(Lasting::Pool);
}

/// Holds that a server with the fault of `P` gives other words, or none.
fn seen_in_the_words<P: Programs>(name: &'static str, how: Otherwise) {
    for p in all_of::<Model>() {
        let [reads, lines] = [Otherwise::ReadsBefore, how].map(|h| planted(p, h).1);
        println!(
            "{name}, {}: a whole step {}, {lines} lines are others",
            p.name,
            reads > 0
        );
    }
    let right = (0..2_000)
        .find_map(|s| Sure::by::<Model>(prompt(s, 5), 8).ok())
        .expect("a prompt that may be asked");
    let server = start_for::<Model, P>(name).unwrap_or_else(|e| panic!("{e:#?}"));
    server.wrong::<Model, P>(&right);
}

/// A server is ended by a signal, which ends every one of the process: so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// **An attention that reads the pages before the step has stored its rows is seen**: other words,
/// or none.
#[test]
fn an_attention_that_reads_before_the_store_changes_the_words() {
    let _turn = TURN.lock();
    seen_in_the_words::<ReadsBeforeTheStore>("whole-before", Otherwise::ReadsBefore);
}

/// **And so is a layer whose rows of the step are not kept.**
#[test]
fn a_layer_whose_store_is_left_out_changes_the_words() {
    let _turn = TURN.lock();
    seen_in_the_words::<LeavesAStoreOut>("whole-no-store", Otherwise::KeepsNothing(Lasting::Pool));
}

/// **The same where the pages have the numbers of earlier requests**, as on real chips after a
/// while. 24 prompts go through every page first, by programs without the fault. Then the attention
/// that reads before the store takes old numbers for its own row, and no request ends: the words
/// alone tell it.
#[test]
fn old_numbers_in_the_pages_change_the_words_too() {
    let _turn = TURN.lock();
    let server = start_for::<Model, ReadsBeforeTheStoreOnOldPages>("whole-old")
        .unwrap_or_else(|e| panic!("{e:#?}"));
    for s in 0..24 {
        assert!(server.ask(&prompt(90_000 + s, 40), 1).words().is_some());
    }
    let (mut others, mut none, mut right) = (0, 0, 0);
    for one in (0..2_000)
        .filter_map(|s| Sure::by::<Model>(prompt(s, 5), 8).ok())
        .take(6)
    {
        let words = server.ask(&one.prompt, 8).words();
        println!("right {:?}, with the fault {words:?}", one.words);
        match words {
            None => none += 1,
            Some(w) if w == one.words => right += 1,
            Some(_) => others += 1,
        }
    }
    reached::<Model, ReadsBeforeTheStoreOnOldPages>();
    println!("{others} have other words, {none} have none, {right} are right by chance");
    assert!(others > 0 && right == 0);
}
