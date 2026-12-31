//! The engine at work, for a reader: three requests on each model, the tokens given to each client,
//! and who ended when.
#![forbid(unsafe_code)]
use external_composed_engine_run::tiny::{MAMBA2, RWKV7};
use external_composed_engine_run::{run, Received, Wave};
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut right = true;
    for tiny in [&RWKV7, &MAMBA2] {
        let all = tiny.cases();
        let cases = vec![all[2].clone(), all[5].clone(), all[0].clone()];
        let lengths: Vec<usize> = cases
            .iter()
            .map(|c| c.prompt.len() + c.tokens.len())
            .collect();
        println!(
            "{}: three requests, of {lengths:?} rows, one request slot",
            tiny.name
        );
        let ran = run(
            tiny,
            &[Wave {
                before: 0,
                cases: cases.clone(),
            }],
            1,
        );
        println!("  they ended in the order {:?}", ran.ended);
        for (at, (c, received)) in cases.iter().zip(&ran.received).enumerate() {
            let same = *received == Received::right(c);
            right &= same;
            let said = if same { "as the reference" } else { "WRONG" };
            println!("  {at}: {:?} -> {:?}, {said}", c.prompt, received.tokens);
        }
    }
    println!(
        "simulated: the device is the CPU, and what its kernels are declared to be is made up"
    );
    if right {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
