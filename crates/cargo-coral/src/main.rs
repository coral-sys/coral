//! Cargo subcommand for verifying and linting Coral engines.

#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;

fn print_help() {
    println!("cargo-coral {}", env!("CARGO_PKG_VERSION"));
    println!("Verify and lint Coral verified LLM serving engines.");
    println!();
    println!("USAGE:");
    println!("    cargo coral <SUBCOMMAND>");
    println!();
    println!("SUBCOMMANDS:");
    println!("    version     Print cargo-coral version");
    println!("    help        Print this help message");
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let first = args.next();
    let cmd = match first.as_deref() {
        Some("coral") => args.next(),
        _ => first,
    };

    match cmd.as_deref() {
        Some("version" | "--version" | "-V") => {
            println!("cargo-coral {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        None | Some("help" | "--help" | "-h") => {
            print_help();
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("error: unknown subcommand '{other}' (run `cargo coral help`)");
            ExitCode::FAILURE
        }
    }
}
