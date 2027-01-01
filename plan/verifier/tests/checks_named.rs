//! **Which checks `verify_plan` makes, by name**: those that its source calls are those of
//! `checks_named.txt`. Where the checks are asked one by one, over plans that are too many for one
//! run, each list is held against the same file (`coral/tests/plans/tests/lists_of_checks.rs`). So
//! a check that comes here is red until it stands in all of them.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use std::collections::BTreeSet;

const TEXT: &str = include_str!("../src/verify.rs");

/// The checks of `verify_plan`, sorted. `check_all` is that of the library's stores. Its own check,
/// `L::check`, has no name here.
const CHECKS: &str = include_str!("checks_named.txt");

#[test]
fn a_new_check_is_asked_check_by_check_too() {
    let from = TEXT
        .split_once("pub fn verify_plan_by<")
        .expect("verify_plan_by")
        .1;
    let body = from.split_once("\n}\n").expect("its end").0;
    let code = body.lines().filter(|l| !l.trim_start().starts_with("//"));
    assert_eq!(
        code.clone().filter(|l| l.contains("::check(")).count(),
        1,
        "the library's own check, `L::check`, alone has no name here"
    );
    let word = |c: char| !(c.is_alphanumeric() || c == '_');
    let made: BTreeSet<&str> = code
        .flat_map(|l| l.split(word))
        .filter(|w| w.starts_with("check_"))
        .collect();
    let named: BTreeSet<&str> = CHECKS.lines().collect();
    assert_eq!(made, named, "the source, and tests/checks_named.txt");
}
