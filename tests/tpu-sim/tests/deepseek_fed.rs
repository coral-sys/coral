//! **A token that the chips feed themselves**, in the small DeepSeek's server for eight v6e chips.
//! Two steps are under way, so the host does not have the word of a row where the next step
//! begins: the row takes it from the picks of the step before, which each chip kept. The answers
//! are right, and rows were fed. Then the same server runs programs that differ in one thing: they
//! never look at the kept picks. Their first words are right, which no row was fed for, and the
//! ones behind them are not: what the host says of a fed row is not its word. So the right words
//! came by the feed.
//!
//! A step takes pieces of prompts and answers' rows by the same program here, so no program can be
//! told to feed every row, as `twin_fed.rs` does.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{said, EmittedPrograms, Programs};
use coral_tpu_sim::client::{reached, start_for};
use coral_tpu_sim::deepseek::WholeDeepSeek as Model;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::{all_of, Emitted};
use std::collections::BTreeSet;

/// The emitted programs, but for the word that says which rows are fed: no row is.
struct NeverFed;

/// The text of `p` where the table of the fed rows is held to be below 0, which it never is, in the
/// place of other than 0. `None`: it has no such table.
fn never_fed(p: &Emitted) -> Option<String> {
    let at = p.tables.iter().find(|t| t.0 == "fed")?.1;
    let begins = p.text.find("@main(").expect("a main function");
    let (before, main) = p.text.split_at(begins);
    let (main, after) = main.split_at(main.find("func.return").expect("its end"));
    // The table, and what is made of it by its shape alone.
    let mut own = BTreeSet::from([format!("%arg{at}")]);
    let (mut text, mut changed) = (String::new(), 0);
    for line in main.split_inclusive('\n') {
        let mut now = line.to_string();
        if let Some((made, rest)) = line.trim().split_once(" = ") {
            let first = rest
                .split_once("\"(")
                .and_then(|r| r.1.split([',', ')']).next());
            if first.is_some_and(|f| own.contains(f)) {
                if rest.starts_with("\"stablehlo.compare\"") {
                    now = line.replace("comparison_direction NE", "comparison_direction LT");
                    changed += usize::from(now != line);
                } else {
                    own.insert(made.to_string());
                }
            }
        }
        text.push_str(&now);
    }
    assert_eq!(changed, 1, "{} asks once which rows are fed", p.name);
    Some([before, &text, after].concat())
}

impl Programs for NeverFed {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (wire, text) = EmittedPrograms::of(p);
        (wire, never_fed(p).unwrap_or(text))
    }
}

/// The rows that took their token from the picks, in all steps that the chips with `P` had.
fn fed<P: Programs>() -> usize {
    let steps = said::<P>().steps();
    steps
        .iter()
        .map(|s| s.fed.expect("a step with the feed"))
        .sum()
}

/// **Eight requests, one after the other, have their words, and not without the feed.**
#[test]
fn a_token_that_only_the_chips_have_is_the_right_one() {
    const WORDS: usize = 8;
    let of = all_of::<Model>();
    let changed = of.iter().filter(|p| never_fed(p).is_some()).count();
    println!(
        "{changed} of {} programs never look at the kept picks",
        of.len()
    );
    let all = Sure::found::<Model>(2_400_000, &[3, 5, 8, 13, 21, 30, 40, 50], 8, WORDS);

    let server = start_for::<Model, EmittedPrograms>("deepseek-fed");
    let server = server.unwrap_or_else(|e| panic!("{e:#?}"));
    for one in &all {
        server.right(std::slice::from_ref(one));
    }
    let rows = fed::<EmittedPrograms>();
    println!("{rows} rows were fed on the chips");
    assert!(rows > 0, "no row was fed");

    let server = start_for::<Model, NeverFed>("deepseek-never-fed");
    let server = server.unwrap_or_else(|e| panic!("{e:#?}"));
    let (mut first, mut whole) = (0, 0);
    for one in &all {
        let reply = &server.asked(std::slice::from_ref(one))[0];
        let words = reply.words().unwrap_or_else(|| panic!("{}", reply.0));
        assert_eq!(words.len(), WORDS, "{}", reply.0);
        first += usize::from(words[0] == one.words[0]);
        whole += usize::from(words == one.words);
    }
    reached::<Model, NeverFed>();
    println!("without the feed {first} of 8 first words are right, and {whole} of 8 answers");
    assert_eq!((first, whole), (all.len(), 0));
}
