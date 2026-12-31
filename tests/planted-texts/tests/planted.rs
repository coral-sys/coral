//! Every planted fault is refused for its own reason, and the program that says so is red where it
//! has to be.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_plan_schema::declared::DeclaredWire;
use coral_test_contract_answers::{contracts, each, said, AskedRow, ContractText};
use coral_test_planted_texts::faults::faults_in;
use coral_test_planted_texts::{tried, FaultyText, PLANTED};
use std::collections::BTreeMap;

fn text_of(card: &str, name: &str) -> &'static ContractText {
    let mut all = contracts::ALL.iter().filter(|t| t.0 == card && t.1 == name);
    all.next()
        .unwrap_or_else(|| panic!("no list has the contract {card}/{name}"))
}

/// What the honest texts of the contracts `of` say, each at its rows and sizes.
fn honest(
    of: &[(&'static str, &'static str)],
) -> BTreeMap<(&'static str, &'static str), Vec<AskedRow>> {
    let asked = each(of, |(card, name)| {
        said(text_of(card, name))
            .expect("the honest text answers")
            .asked
    });
    of.iter().copied().zip(asked).collect()
}

#[test]
fn every_planted_fault_is_refused_for_its_own_reason() {
    let mut of: Vec<_> = PLANTED.iter().map(|p| (p.card, p.name)).collect();
    of.sort_unstable();
    of.dedup();
    let honest = honest(&of);
    let found = each(PLANTED, |p: &FaultyText| {
        tried(
            p.card,
            (p.says, p.none_at),
            p.said,
            &honest[&(p.card, p.name)],
        )
    });
    let mut red = 0;
    for (p, f) in PLANTED.iter().zip(&found) {
        red += usize::from(f.red());
        if !f.red() {
            println!(
                "NOT REFUSED {} {}/{}: {} for its reason, {} the same: {:?}",
                p.at, p.card, p.name, f.refused, f.same, f.wrong
            );
        }
    }
    println!(
        "PLANTED refused {red} of {} over {} contracts",
        PLANTED.len(),
        of.len()
    );
    assert!(
        !PLANTED.is_empty(),
        "no fault is planted: nothing was shown"
    );
    assert_eq!(red, PLANTED.len());
}

/// A text that is honest: today's own.
fn untouched(row: u64, args: &[i64]) -> Result<DeclaredWire, &'static str> {
    (text_of("H100", "kv_write").2)(row, args).ok_or("refused")
}

/// One that says one byte more of its first buffer.
fn other(row: u64, args: &[i64]) -> Result<DeclaredWire, &'static str> {
    let mut d = untouched(row, args)?;
    d.contract
        .events
        .first_mut()
        .ok_or("no event")?
        .writes
        .pop();
    Ok(d)
}

fn refuses(_: u64, _: &[i64]) -> Result<DeclaredWire, &'static str> {
    Err("a slot is missing: key")
}

#[test]
fn a_fault_that_is_taken_or_refused_for_another_reason_is_told() {
    let all = honest(&[("H100", "kv_write")]);
    let honest = &all[&("H100", "kv_write")];
    assert!(tried("H100", ("missing: key", None), refuses, honest).red());
    let another = tried("H100", ("missing: value", None), refuses, honest);
    assert!(
        !another.red() && another.wrong[0].contains("for another reason"),
        "{another:?}"
    );
    let same = tried("H100", ("missing: key", None), untouched, honest);
    assert!(
        !same.red() && same.same > 0 && same.wrong.is_empty(),
        "a text that nothing changed is no refused fault: {same:?}"
    );
    let taken = tried("H100", ("missing: key", None), other, honest);
    assert!(
        !taken.red() && taken.wrong[0].contains("TAKEN"),
        "{taken:?}"
    );
}

#[test]
fn a_file_of_faults_is_read_whole_or_refused() {
    let one = "# two exchanged\nfault a, b\nin part row\n- x\n-  y\n+ z\nsays a slot\n";
    let all = faults_in(one).expect("a fault");
    assert_eq!(
        (
            all.len(),
            all[0].line,
            all[0].names.len(),
            all[0].part.as_deref()
        ),
        (1, 2, 2, Some("row"))
    );
    assert_eq!(
        (
            all[0].old.as_str(),
            all[0].new.as_str(),
            all[0].says.as_str()
        ),
        ("x\n y", "z", "a slot")
    );
    for (text, why) in [
        ("", "no fault"),
        ("fault a\n- x\n+ y\n", "without `says`"),
        ("fault a\nsays b\n", "no line of a fault"),
        ("fault a\n- x \n", "a blank at the end"),
        ("fault a\nin tests/x\n", "only a part"),
        ("fault a\n- x\n+ y\nnone at 0\n", "the size is not named"),
        ("fault a\nwith const X: usize = 1;\n", "no line of a fault"),
        ("- x\n", "no line of a fault"),
    ] {
        let said = faults_in(text).expect_err(text);
        assert!(said.contains(why), "{text:?}: {said}");
    }
}

/// Refuses at each size but 0 requests, where it says something else than the honest text.
fn refuses_requests(row: u64, args: &[i64]) -> Result<DeclaredWire, &'static str> {
    if args[1] == 0 {
        other(row, args)
    } else {
        Err("the list is not tied to its tables")
    }
}

#[test]
fn a_fault_that_says_nothing_at_0_is_taken_there_alone() {
    let all = honest(&[("H100", "kv_write")]);
    let honest = &all[&("H100", "kv_write")];
    let says = "the list is not tied";
    // The sizes of kv_write are ROWS, REQS and PAGES.
    let named = tried("H100", (says, Some(1)), refuses_requests, honest);
    assert!(named.red() && named.empty > 0, "{named:?}");
    let unnamed = tried("H100", (says, None), refuses_requests, honest);
    assert!(
        !unnamed.red() && unnamed.wrong[0].contains("TAKEN"),
        "{unnamed:?}"
    );
    let another = tried("H100", (says, Some(0)), refuses_requests, honest);
    assert!(
        !another.red(),
        "another size than the one that is 0: {another:?}"
    );
    let needless = tried("H100", ("missing: key", Some(1)), refuses, honest);
    assert!(
        !needless.red() && needless.wrong[0].contains("take the line out"),
        "{needless:?}"
    );
}
