//! **The contract scaffold's command** (`coral_contract_scaffold`). Run it from `coral/`:
//! `cargo run -p coral-contract-scaffold -- VERB ..`.
//!
//! - `sync` writes the generated files of the kernel crates from the manifests and the contracts,
//!   and names each one it changed. The tester's tests fail until the files are current. `sync DIR`
//!   does the same for another copy of `coral/std`, for a checkout that cannot be written.
//! - `check ENTRY` runs everything about the contracts over a build that needs no GPU.
#![forbid(unsafe_code)]

use coral_contract_scaffold::{check, sync};
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: contract-scaffold sync [DIR]
       contract-scaffold check ENTRY";

/// Runs the command that `args` are; none when they are none.
fn run(args: &[String]) -> Option<Result<(), String>> {
    let own = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std");
    let (verb, rest) = args.split_first()?;
    Some(match (verb.as_str(), rest) {
        ("sync", [] | [_]) => {
            sync::write(rest.first().map_or(own.as_path(), Path::new)).map(|changed| {
                for path in &changed {
                    println!("wrote std/{path}");
                }
                println!("{} files changed", changed.len());
            })
        }
        ("check", [entry]) => check::run(&own, entry, |line| println!("{line}")),
        _ => return None,
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Some(Ok(())) => ExitCode::SUCCESS,
        Some(Err(e)) => {
            eprintln!("contract-scaffold: {e}");
            ExitCode::FAILURE
        }
        None => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
