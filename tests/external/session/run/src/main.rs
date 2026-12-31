//! Two requests side by side, and their tokens beside those of the rule alone.
#![forbid(unsafe_code)]
use external_session_run::kernels::Kernel;
use external_session_run::model::by_the_rule;
use external_session_run::{opens, run, Ask};
use std::process::ExitCode;

fn main() -> ExitCode {
    let asked = [
        Ask {
            prompt: vec![7, 1, 2],
            most: 5,
        },
        Ask {
            prompt: vec![0, 9],
            most: 6,
        },
    ];
    let got = match run(opens(), Kernel::Lookup.work(), &asked) {
        Ok(got) => got,
        Err(refused) => {
            println!("no session: {:?}", refused.why);
            return ExitCode::FAILURE;
        }
    };
    let mut right = true;
    for (a, tokens) in asked.iter().zip(&got) {
        let same = *tokens == by_the_rule(&a.prompt, a.most as usize);
        right &= same;
        println!(
            "{:?} -> {tokens:?}, {}",
            a.prompt,
            if same { "as the rule says" } else { "WRONG" }
        );
    }
    if right {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
