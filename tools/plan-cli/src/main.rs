//! The `coral-plan` binary: the plan verifier's command line over this tree's targets (`list`,
//! `verify <target>`, `deploy <target>`). The server is another program, `coral` (`cli`), and does
//! not link this one.
#![forbid(unsafe_code)]

use coral_plan_cli::{run, Check};

/// Every target this tree checks. None yet: no model here is paired with a plan builder, so every
/// name is refused.
const TARGETS: &[&dyn Check] = &[];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = run(&args, TARGETS, &mut std::io::stdout()).map(|e| e.code());
    std::process::exit(code.unwrap_or_else(|e| {
        eprintln!("coral-plan: cannot write to standard output: {e}");
        2
    }));
}
