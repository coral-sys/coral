//! **What one of the four cards of DeepSeek-V4 is asked for in a step, written down** (compiled
//! only with `--cfg coral_fake_driver`): the server of `fake_serve_h100_deepseek4_four`, one layer
//! of each make, answers 32 chats that end at three times, and for each graph that card 0 has
//! replayed often enough it writes what that graph was captured from, what the plan says that each
//! launch reads and writes, and what of the card's memory is not zero just before it. A program on
//! a real card (`tests/hardware/pairs`) runs the kernels of that list side by side.
//!
//! It asks nothing by itself but that every pointer of a launch is where the plan has its buffer,
//! in one place for each allocation, and so that the plan's list and the graph's stand in one
//! order.
//!
//! **By hand, never at a merge**: it stands in a folder, where `run.sh` collects no program.
//! `RUSTFLAGS="--cfg coral_fake_driver" cargo test --features only-by-run-sh --test
//! record_h100_deepseek4 -- <folder>`: `<folder>/steps.txt` and `<folder>/memory.bin`. Without a
//! folder it does nothing. Some 40 GB of memory.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(coral_fake_driver)]
extern crate coral_device_h100 as real_h100;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_h100;

// What the root names of its opening, and takes from this program.
#[cfg(coral_fake_driver)]
pub use h100_server::H100Target;
#[cfg(coral_fake_driver)]
pub use real_h100::{a_step_is_late, constants, pins};
/// The kernels that the root names: made up from its plans, whose stand-ins no card declares.
#[cfg(coral_fake_driver)]
pub use coral_test_plans::made_up::Kernels as H100Kernels;

/// The root that this program's server runs, by its own source, whose opening hands the plans to
/// [`record`] first.
#[cfg(coral_fake_driver)]
#[path = "../support/root_h100_deepseek4.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a root's calls and names that this program does not use"
)]
mod served_root;
#[cfg(coral_fake_driver)]
#[allow(
    dead_code,
    unused_imports,
    reason = "a root's calls and names that this program does not use"
)]
mod root {
    pub use crate::served_root::*;
    /// The root's own opening.
    #[allow(clippy::result_large_err, reason = "the root's own signature")]
    pub fn open(
        c: coral_plan_schema::open::OpenConfig,
    ) -> Result<LmSession<H100DeepSeek4>, LmNotOpened> {
        crate::record::sees(&c.plan);
        crate::served_root::open(c)
    }
}

#[cfg(coral_fake_driver)]
#[path = "../support/fake_server.rs"]
mod fake_server;
#[cfg(coral_fake_driver)]
#[path = "../support/h100_server.rs"]
#[allow(dead_code, reason = "the faults of a start on one GPU")]
mod h100_server;
#[cfg(coral_fake_driver)]
#[path = "../support/own_server.rs"]
#[allow(dead_code, reason = "the starts that are not refused by a plant")]
mod own_server;
#[cfg(coral_fake_driver)]
#[path = "../support/record_steps.rs"]
mod record;
#[cfg(coral_fake_driver)]
#[path = "../support/recorded_sizes.rs"]
mod recorded_sizes;

/// The target with one layer of each make, four, and the drafter behind them.
#[cfg(coral_fake_driver)]
fn small() -> Result<coral_fake_driver::h100::SmallServed, String> {
    use coral_deepseek4_h100::{GPUS, H100_DEEPSEEK4_DRAFTS};
    use coral_test_plans::v4_slice::one_of_each_make;
    let of = coral_fake_driver::h100::of_its_launches_on(
        GPUS,
        H100_DEEPSEEK4_DRAFTS,
        one_of_each_make()?,
    )?;
    record::names(&of.small.made);
    Ok(of)
}

/// The variable that names the folder, for the server that this program starts.
#[cfg(coral_fake_driver)]
const FOLDER: &str = "CORAL_RECORD_STEPS";

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    let words: Vec<String> = std::env::args().skip(1).collect();
    if words.first().is_some_and(|w| w.starts_with("--serve")) {
        return own_server::main(&[], |words| {
            h100_server::IN_FRONT
                .set(record::in_front)
                .map_err(|_| "set before")?;
            h100_server::serve(words)
        });
    }
    let Some(folder) = words.first().filter(|w| !w.starts_with("--")) else {
        println!("running 0 tests: no folder, nothing is written");
        return std::process::ExitCode::SUCCESS;
    };
    println!("running 1 test");
    // SAFETY: no other thread runs yet.
    unsafe { std::env::set_var(FOLDER, folder) };
    match requests() {
        Ok(()) => {
            println!("test the_steps_of_card_0_are_written ... ok");
            std::process::ExitCode::SUCCESS
        }
        Err(why) => {
            println!("test the_steps_of_card_0_are_written ... FAILED: {why}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(not(coral_fake_driver))]
fn main() {}

/// The rows of a prompt's last step, behind one of 4,096: each step size that has more rows than 32
/// requests with their draft tokens.
#[cfg(coral_fake_driver)]
const LAST: [usize; 3] = [400, 900, 1_900];

/// One request behind the other for each size of [`LAST`], as often as the record needs a step's
/// graph; then 32 at once, of which 24 have short answers, so steps of 32 and of 8 follow each
/// other; and one more when all have ended, for the steps of 1. Which of the 32 ends last hangs on
/// the order in which they come in, and it may be alone for fewer steps than the record needs. Each
/// is long enough that an index chooses among its entries.
#[cfg(coral_fake_driver)]
fn requests() -> Result<(), std::io::Error> {
    use std::io::Error;
    // As many pages as the server takes by itself: the tensor map of the index's kernel has a fixed
    // number of them (35,840, its manifest), and a smaller pool is refused.
    let running = own_server::start(&["--gpus", "0,1,2,3"])?;
    let at = &running.at;
    let request = |first: usize, prompt_tokens: usize, output_tokens: usize| {
        let prompt = (first..first + prompt_tokens)
            .map(|token| token.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let body = format!(
            r#"{{"prompt":[{prompt}],"max_tokens":{output_tokens},"temperature":0,"ignore_eos":true}}"#
        );
        let answer = fake_server::ask(at, &body)?;
        if answer.starts_with("HTTP/1.1 200") {
            Ok(())
        } else {
            Err(Error::other(format!(
                "{prompt_tokens} prompt tokens: {answer}"
            )))
        }
    };
    let mut alone = LAST
        .iter()
        .flat_map(|rows| std::iter::repeat_n(4_096 + rows, record::REPLAY_TO_RECORD))
        .enumerate();
    let alone = alone.try_for_each(|(k, prompt_tokens)| request(1_000 + 31 * k, prompt_tokens, 1));
    let one = |k: usize| {
        let output_tokens = match k {
            0..24 => 40,
            _ => 80,
        };
        request(3_900 * k, 2_100 + 37 * k, output_tokens)
    };
    let answers = std::thread::scope(|s| {
        let asked: Vec<_> = (0..32).map(|k| s.spawn(move || one(k))).collect();
        asked.into_iter().try_for_each(|t| {
            t.join()
                .unwrap_or_else(|_| Err(Error::other("a client fell")))
        })
    });
    // With five draft tokens a step gives six tokens at the most, so this answer takes 14 steps or
    // more.
    let last = request(2_000, 2_100, 80);
    let (closing, code, log) = running.ended()?;
    for l in log
        .lines()
        .filter(|l| l.contains("RECORD") || l.contains("refused"))
    {
        println!("{l}");
    }
    let refused = log.contains("RECORD refused");
    println!("the server ended with {code:?}: {:?}", closing.last());
    alone?;
    answers?;
    last?;
    let folder = std::env::var(FOLDER).map_err(Error::other)?;
    let steps = std::fs::read_to_string(std::path::Path::new(&folder).join("steps.txt"))?;
    // Plan 0 is that of the first size.
    let sizes = coral_deepseek4_h100::DRAFTS_CLASSES
        .iter()
        .map(|c| format!("{} requests with {} rows", c.requests, c.tokens))
        .collect::<Vec<_>>();
    let lacking = recorded_sizes::lacking(&steps, &sizes);
    if !lacking.is_empty() {
        return Err(Error::other(format!(
            "no step was written of {}: fewer than {} steps had that size",
            lacking.join(", nor of "),
            record::REPLAY_TO_RECORD
        )));
    }
    if refused || code != Some(coral_server_command::CLEAN) {
        return Err(Error::other(format!(
            "the server ended with {code:?}, or a step was refused"
        )));
    }
    Ok(())
}
