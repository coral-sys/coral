//! **DeepSeek-V4 whose four GPUs each choose their experts, served on the fake NVIDIA driver**
//! (compiled only with `--cfg coral_fake_driver`): the served target `h100-deepseek4-drafts` over
//! the source of V4's root, three layers, one of each kind, of which two choose, and the drafter
//! behind them. The kernel that counts where the GPUs' lists differ has a body here: it leaves 0,
//! or 1 while a file says so. So the test sees that every count is looked at before a token goes
//! out: one that is not 0 ends the server, also where nobody waits for the step any more.
//!
//! What it does not show: that the kernel counts right, that the GPUs choose alike, or eight lists
//! at once, for which the model has too few layers here (`tests/plans/tests/v4_own_choice.rs` has
//! all 43).
//!
//! It is its own server (`support/own_server.rs`), of some 60 GB of memory: `RUSTFLAGS="--cfg
//! coral_fake_driver" cargo test --features only-by-run-sh --test
//! fake_serve_h100_deepseek4_own_choice [part of a name]`. **Asked by hand, never at a merge**: a
//! start takes minutes.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(coral_fake_driver)]
extern crate coral_device_h100 as real_h100;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_h100;

// What the root names of its startup, and takes from this program.
#[cfg(coral_fake_driver)]
pub use h100_server::H100Target;
#[cfg(coral_fake_driver)]
pub use real_h100::{a_step_is_late, constants, pins};
/// The kernels that the root names: made up from its plans, whose stand-ins no card declares.
#[cfg(coral_fake_driver)]
pub use coral_test_plans::made_up::Kernels as H100Kernels;

/// The root that this program's server runs, by its own source.
#[cfg(coral_fake_driver)]
#[path = "../support/root_h100_deepseek4.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a root's calls and names that this program does not use"
)]
mod root;

#[cfg(coral_fake_driver)]
#[path = "../support/fake_server.rs"]
mod fake_server;
#[cfg(coral_fake_driver)]
#[path = "../support/h100_server.rs"]
#[allow(dead_code, reason = "the faults of a start on one GPU")]
mod h100_server;
#[cfg(coral_fake_driver)]
#[path = "../support/own_server.rs"]
#[allow(dead_code, reason = "the starts that are refused")]
mod own_server;

/// The served target with one layer of each kind, and its drafter.
#[cfg(coral_fake_driver)]
fn small() -> Result<coral_fake_driver::h100::SmallServed, String> {
    use coral_deepseek4_h100::{GPUS, H100_DEEPSEEK4_DRAFTS};
    use coral_test_plans::v4_slice::cut_with_drafter;
    coral_fake_driver::h100::of_its_launches_on(GPUS, H100_DEEPSEEK4_DRAFTS, cut_with_drafter()?)
}

/// The kernel that counts, as the pretend GPU runs it.
#[cfg(coral_fake_driver)]
mod counting {
    use coral_ffi_fakes::bodies::{give_body, write, Launched};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::OnceLock;

    /// The symbol in its code object (`v4_lists_unlike_i32.manifest`; the entry has another name),
    /// and the place of the count among its arguments.
    const SYMBOL: &str = "coral_v4_lists_unlike";
    const COUNT: usize = 2;
    /// The counts of a step: the layers that choose.
    pub const A_STEP: usize = 2;
    /// The line of each launch: which count of the step, and what was left there.
    pub const LINE: &str = "COUNTED ";
    /// The option that names the file. While it is there it says which count of each step is 1.
    pub const OPTION: &str = "--one-at";
    static FILE: OnceLock<String> = OnceLock::new();
    static LAUNCHES: AtomicUsize = AtomicUsize::new(0);

    fn body(l: &Launched<'_>) -> Result<(), String> {
        let which = LAUNCHES.fetch_add(1, Ordering::SeqCst) % A_STEP;
        let wrong = FILE
            .get()
            .and_then(|f| std::fs::read_to_string(f).ok())
            .and_then(|t| t.trim().parse().ok());
        let left = i32::from(wrong == Some(which));
        eprintln!("{LINE}{which} {left}");
        write(
            l.device,
            l.word(COUNT).ok_or("the count's place is no pointer")?,
            &left.to_le_bytes(),
        )
    }

    /// The server that `words` ask for, `--one-at <file>` in front of them.
    pub fn serve(words: &[String]) -> Result<i32, String> {
        let [name, file, more @ ..] = words else {
            return Err(format!("{OPTION} <file>, and options"));
        };
        if name != OPTION {
            return Err(format!("{name}: {OPTION} stands first"));
        }
        FILE.set(file.clone()).map_err(|_| "one start a process")?;
        give_body(SYMBOL, body);
        crate::h100_server::serve(more)
    }
}

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    const ALL: &[(&str, own_server::Test)] = &[
        ("steps_whose_counts_are_0_are_served", tests::served),
        (
            "a_first_count_of_1_ends_the_server_before_its_token",
            || tests::ended_by(0),
        ),
        ("a_last_count_of_1_ends_the_server_before_its_token", || {
            tests::ended_by(counting::A_STEP - 1)
        }),
        (
            "a_count_of_1_ends_the_server_when_its_client_has_left",
            tests::nobody_waits,
        ),
    ];
    own_server::first_or_named(ALL, counting::serve)
}

#[cfg(not(coral_fake_driver))]
fn main() {}

#[cfg(coral_fake_driver)]
mod tests {
    use crate::counting::{A_STEP, LINE, OPTION};
    use crate::fake_server::{ask, Running};
    use crate::own_server;
    use std::io::{Error, Write};
    use std::net::TcpStream;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    /// What the server says of a step whose GPUs did not decide alike.
    const PARTED: &str = "did not decide alike";
    const TOKENS: usize = 8;
    /// The answers that [`served`] asks for one behind the other: each has a step of its own at the
    /// least.
    const ANSWERS: usize = 3;

    /// A name of this test's own for a file that is not there yet.
    fn file(of: &str) -> String {
        std::env::temp_dir()
            .join(format!("coral-own-choice-{of}-{}", std::process::id()))
            .to_string_lossy()
            .into_owned()
    }

    fn start(one_at: &str, more: &[&str]) -> Result<Running, Error> {
        own_server::start(&[&[OPTION, one_at], more, &["--gpus", "0,1,2,3"]].concat())
    }

    fn body(first: usize, words: usize, stream: bool) -> String {
        let prompt = (first..first + words)
            .map(|w| w.to_string())
            .collect::<Vec<_>>()
            .join(",");
        format!(
            r#"{{"prompt":[{prompt}],"max_tokens":{TOKENS},"stream":{stream},"temperature":0,"ignore_eos":true}}"#
        )
    }

    /// How many pieces of text a stream has: one a line of data, of a token or more.
    fn pieces(answer: &str) -> usize {
        answer
            .lines()
            .filter(|l| l.starts_with("data: {") && l.contains(r#""text""#))
            .count()
    }

    /// The lines of the counts: how many, and how many of them are of a 1.
    fn counted(log: &str) -> (usize, usize) {
        let of: Vec<&str> = log.lines().filter(|l| l.starts_with(LINE)).collect();
        (of.len(), of.iter().filter(|l| l.ends_with(" 1")).count())
    }

    /// What a server that ends by itself says from then on, its exit code and its log. `None`: it
    /// is still there after `limit`.
    fn ends(
        mut running: Running,
        limit: Duration,
    ) -> Result<Option<(String, Option<i32>, String)>, Error> {
        let begun = Instant::now();
        while running.server.0.try_wait()?.is_none() {
            if begun.elapsed() > limit {
                return Ok(None);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let code = running.server.0.wait()?.code();
        let said = running
            .lines
            .by_ref()
            .collect::<Result<Vec<_>, _>>()?
            .join("\n");
        let log = running
            .log
            .join()
            .map_err(|_| Error::other("the log's reader panicked"))??;
        Ok(Some((said, code, log)))
    }

    /// The server `running` ends by itself, says why, and a count of 1 was left.
    fn ended_for_it(running: Running) -> Result<(), Error> {
        let (said, code, log) =
            ends(running, Duration::from_secs(60))?.ok_or(Error::other("the server goes on"))?;
        let (all, ones) = counted(&log);
        println!("the server ended with {code:?}, {all} counts, {ones} of them 1: {said}");
        let why: Vec<&str> = said
            .lines()
            .chain(log.lines())
            .filter(|l| l.contains(PARTED))
            .collect();
        println!("why: {why:?}");
        if ones > 0 && !why.is_empty() && code != Some(coral_server_command::CLEAN) {
            Ok(())
        } else {
            Err(Error::other(format!(
                "it did not end for its counts: {}",
                log.lines().rev().take(20).collect::<Vec<_>>().join("\n")
            )))
        }
    }

    /// Prompts of a few words, over a page, and four at once: all answered, each step had its
    /// counts, and the server ends in order.
    pub fn served() -> Result<(), Error> {
        let running = start(&file("none"), &[])?;
        let whole = |first: usize, words: usize| -> Result<(), Error> {
            let got = ask(&running.at, &body(first, words, false))?;
            let all = format!(r#""completion_tokens":{TOKENS}"#);
            if got.starts_with("HTTP/1.1 200") && got.contains(&all) {
                Ok(())
            } else {
                Err(Error::other(format!("{words} words: {got}")))
            }
        };
        let alone = [(100, 3), (200, 9), (400, 130)]
            .into_iter()
            .try_for_each(|(first, words)| whole(first, words));
        let whole = &whole;
        let together = std::thread::scope(|s| {
            let asked: Vec<_> = (0..4)
                .map(|k| s.spawn(move || whole(1_000 * (k + 1), 5 + 40 * k)))
                .collect();
            asked.into_iter().try_for_each(|t| {
                t.join()
                    .unwrap_or_else(|_| Err(Error::other("a client fell")))
            })
        });
        let records = running.records.load(Ordering::Relaxed);
        let (last, code, log) = running.stop()?;
        let (all, ones) = counted(&log);
        println!(
            "{records} records in the log, {all} counts, {ones} of them 1; the server ended with {code:?}: {last}"
        );
        alone.and(together)?;
        if code == Some(coral_server_command::CLEAN)
            && all >= A_STEP * ANSWERS
            && all % A_STEP == 0
            && ones == 0
        {
            Ok(())
        } else {
            Err(Error::other(
                "not every step had its counts, or the end was not in order",
            ))
        }
    }

    /// A chat is answered; then count `which` of each step is 1, and the next chat gets no token
    /// and the server ends.
    pub fn ended_by(which: usize) -> Result<(), Error> {
        let one_at = file(&format!("one-{which}"));
        let running = start(&one_at, &[])?;
        let before = pieces(&ask(&running.at, &body(100, 9, true))?);
        std::fs::write(&one_at, which.to_string())?;
        let got = ask(&running.at, &body(5_000, 9, true))
            .unwrap_or_else(|why| format!("no answer: {why}"));
        println!("{before} pieces before; with a 1: {got}");
        let ended = ended_for_it(running);
        std::fs::remove_file(&one_at)?;
        ended?;
        if before > 0 && pieces(&got) == 0 {
            Ok(())
        } else {
            Err(Error::other(format!(
                "{before} pieces before, {} of the step that parted",
                pieces(&got)
            )))
        }
    }

    /// The one client leaves while its step is held on the GPUs; the step has a count of 1 and ends
    /// when nobody waits for it.
    pub fn nobody_waits() -> Result<(), Error> {
        let (one_at, hold) = (file("left"), file("hold"));
        let running = start(&one_at, &["--hold", &hold])?;
        let before = pieces(&ask(&running.at, &body(100, 9, true))?);
        let went = running.records.load(Ordering::Relaxed);
        std::fs::write(&one_at, "0")?;
        std::fs::write(&hold, "")?;
        let mut client = TcpStream::connect(&running.at)?;
        let asks = body(5_000, 9, true);
        let head = "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nConnection: close";
        write!(
            client,
            "{head}\r\nContent-Length: {}\r\n\r\n{asks}",
            asks.len()
        )?;
        let begun = Instant::now();
        while running.records.load(Ordering::Relaxed) <= went {
            if begun.elapsed() > Duration::from_secs(60) {
                return Err(Error::other("no step of the second chat was sent"));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(client);
        // The server hears of it while the step is held.
        std::thread::sleep(Duration::from_secs(2));
        std::fs::remove_file(&hold)?;
        let ended = ended_for_it(running);
        std::fs::remove_file(&one_at)?;
        println!("{before} pieces before");
        if before == 0 {
            return Err(Error::other("the first chat got no text"));
        }
        ended
    }
}
