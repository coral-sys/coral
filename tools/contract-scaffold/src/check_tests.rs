//! `check` is red at the step that fails, by its name, with the line that runs it alone, and runs
//! no step behind it.

use super::*;

fn std_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std")
}

/// `check` of the served norm where cargo refuses the step whose arguments hold `bad`: what it
/// said, how it ended, and how many steps ran.
fn with(bad: &str) -> (Vec<String>, Result<(), String>, usize) {
    let (mut said, ran) = (vec![], std::cell::Cell::new(0));
    let cargo = |args: &[&str]| {
        ran.set(ran.get() + 1);
        let refused = !bad.is_empty() && args.contains(&bad);
        Ok((
            !refused,
            "   Checking coral-x v0.1.0\nerror: planted\n".to_string(),
        ))
    };
    let end = steps(
        &std_dir(),
        "ind_86034d73",
        &mut |l| said.push(l.to_string()),
        &cargo,
    );
    (said, end, ran.get())
}

#[test]
fn every_step_is_said_and_the_first_failure_ends_it() {
    let (said, end, ran) = with("");
    assert_eq!(
        (end, ran, said.len()),
        (Ok(()), STEPS.len(), STEPS.len() + 2)
    );
    assert_eq!(
        said[..2],
        [
            "ind_86034d73: rows/norm.rs::norm",
            "ok: the generated files are current"
        ]
    );

    let (said, end, ran) = with("clippy");
    let why = end.unwrap_err();
    assert!(
        why.starts_with("FAILED: the contracts and the parts compile\nerror: planted\n"),
        "{why}"
    );
    assert!(
        why.ends_with(
            "alone: cd coral && cargo clippy -p coral-kernel-mi210 -p coral-kernel-contract-parts --all-targets -- -D warnings"
        ),
        "{why}"
    );
    assert_eq!((said.len(), ran), (2, 1));

    let (_, end, ran) = with("--tests");
    assert!(end.unwrap_err().starts_with(
        "FAILED: each contract is the one that is served, or its text says otherwise\n"
    ));
    assert_eq!(ran, 2);
}

/// A build that no contract is written over is no success; a name is taken whole.
#[test]
fn a_build_without_a_contract_is_refused() {
    let none = |entry: &str| run(&std_dir(), entry, |_| ()).unwrap_err();
    assert_eq!(
        none("ind_86034d7"),
        "no contract of the MI210 is written over ind_86034d7"
    );
}
