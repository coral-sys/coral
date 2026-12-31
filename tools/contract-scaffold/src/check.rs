//! **Everything about a contract that needs no GPU** ([`run`]): the commands that the bar runs for
//! its files, one after the other, each with its name and its time. A step that fails names itself
//! and the line that runs it alone.

use super::sync;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

/// A step: what it holds, and cargo's arguments, from `coral/`.
type Step = (&'static str, &'static [&'static str]);

/// The steps behind the generated files, in this order: a later one says little when an earlier one
/// fails, so the first failure ends it.
const STEPS: [Step; 2] = [
    (
        "the contracts and the parts compile",
        &[
            "clippy",
            "-p",
            "coral-kernel-mi210",
            "-p",
            "coral-kernel-contract-parts",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
    ),
    (
        "each contract is the one that is served, or its text says otherwise",
        &[
            "test",
            "-p",
            "coral-kernel-mi210",
            "-p",
            "coral-kernel-contract-parts",
            "--tests",
        ],
    ),
];

/// Cargo with these arguments: whether it passed, and what it said.
type Cargo<'a> = &'a dyn Fn(&[&str]) -> Result<(bool, String), String>;

/// The command that runs a step alone.
fn alone(args: &[&str]) -> String {
    format!("cd coral && cargo {}", args.join(" "))
}

/// Which contracts under `dir` (`src/contracts`) are written over `entry`: `group/file.rs::name`.
fn over(dir: &Path, entry: &str) -> Result<Vec<String>, String> {
    let name = sync::ident(entry);
    let whole = |text: &str| {
        text.split(|c: char| !c.is_alphanumeric() && c != '_')
            .any(|w| w == name)
    };
    let all = super::written::contracts(dir)?;
    Ok(all
        .into_iter()
        .filter(|c| whole(&c.rows))
        .map(|c| c.name)
        .collect())
}

/// Runs cargo with `args` in the workspace that `std` is in: whether it passed, and what it said.
pub(super) fn cargo(std: &Path, args: &[&str]) -> Result<(bool, String), String> {
    let out = Command::new(env!("CARGO"))
        .args(args)
        .current_dir(std.join(".."))
        .output();
    let out = out.map_err(|e| format!("cargo: {e}"))?;
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    Ok((out.status.success(), said))
}

/// **Checks the contracts over `entry`, and all that stands beside them**, and says each step as it
/// ends. `std` is `coral/std`.
///
/// # Errors
/// What failed, by its step, with its own words and the line that runs it alone.
pub fn run(std: &Path, entry: &str, mut say: impl FnMut(&str)) -> Result<(), String> {
    steps(std, entry, &mut say, &|args| cargo(std, args))
}

/// [`run`], with cargo as `cargo`.
fn steps(std: &Path, entry: &str, say: &mut dyn FnMut(&str), cargo: Cargo) -> Result<(), String> {
    let found = over(&std.join("kernels/mi210/src/contracts"), entry)?;
    if found.is_empty() {
        return Err(format!("no contract of the MI210 is written over {entry}"));
    }
    say(&format!("{entry}: {}", found.join(", ")));
    let old = sync::stale(std)?;
    if !old.is_empty() {
        return Err(format!(
            "FAILED: the generated files are current. Out of date: {}\nwrite them: cd coral && {}",
            old.join(", "),
            sync::COMMAND
        ));
    }
    say("ok: the generated files are current");
    for (what, args) in STEPS {
        let from = Instant::now();
        let (passed, said) = cargo(args)?;
        if !passed {
            let built = |l: &&str| {
                ["Compiling ", "Checking "]
                    .iter()
                    .any(|b| l.trim_start().starts_with(b))
            };
            let told: Vec<&str> = said.lines().filter(|l| !built(l)).collect();
            let why = format!("FAILED: {what}\n{}\n", told.join("\n"));
            return Err(format!("{why}alone: {}", alone(args)));
        }
        say(&format!("ok: {what} ({} s)", from.elapsed().as_secs()));
    }
    Ok(())
}

#[cfg(test)]
#[path = "check_tests.rs"]
mod tests;
