//! **A test program that is its own server**: a test starts the program again with [`SERVE`] first,
//! since a server's exit code is part of what is asked. So it has no harness; it says what it ran
//! as `cargo test` does, which `run.sh` counts by, and takes a part of a test's name.
use crate::fake_server::{Running, Server};
use std::io::{Error, Read};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// The first word of the command line of a server.
const SERVE: &str = "--serve";

pub type Test = fn() -> Result<(), Error>;

/// Before the words of a test whose load did not come about, so that it could not ask what it is
/// for. It has no verdict: it is not red, it is not counted among those that passed, and its line
/// says why.
pub const NOT_ASKED: &str = "not asked: ";

/// The most servers that a program runs side by side. One of Qwen3.6 on FP8 weights takes 12 GB of
/// memory.
const AT_ONCE: usize = 2;

/// The program: the server that `serve` makes of the words after [`SERVE`], or those of `tests`
/// that the words name, [`AT_ONCE`] at a time.
#[allow(
    dead_code,
    reason = "a program with large servers runs them one behind the other"
)]
pub fn main(tests: &[(&str, Test)], serve: fn(&[String]) -> Result<i32, String>) -> ExitCode {
    side_by_side(AT_ONCE, tests, serve)
}

/// The same with one server behind the other, for a program whose tests a bar runs and whose
/// servers are large.
#[allow(dead_code, reason = "most programs run two at a time")]
pub fn one_behind_the_other(
    tests: &[(&str, Test)],
    serve: fn(&[String]) -> Result<i32, String>,
) -> ExitCode {
    side_by_side(1, tests, serve)
}

/// The same for a program whose starts take minutes: a run that names no test and does not say
/// `--all` has the first alone, and says which tests it leaves out.
#[allow(dead_code, reason = "for DeepSeek-V4's programs")]
pub fn first_or_named(
    tests: &[(&str, Test)],
    serve: fn(&[String]) -> Result<i32, String>,
) -> ExitCode {
    let named = std::env::args()
        .skip(1)
        .any(|a| a == SERVE || a == "--all" || !a.starts_with("--"));
    let (asked, others) = tests.split_at(if named {
        tests.len()
    } else {
        tests.len().min(1)
    });
    if !others.is_empty() {
        let names: Vec<&str> = others.iter().map(|(name, _)| *name).collect();
        println!("left to a run with --all or a name: {}", names.join(", "));
    }
    side_by_side(1, asked, serve)
}

/// The same, `at_once` tests at a time; one with `FAKE_DRIVER_SERVERS=1`, for a machine without the
/// memory for more (`run.sh`).
pub fn side_by_side(
    at_once: usize,
    tests: &[(&str, Test)],
    serve: fn(&[String]) -> Result<i32, String>,
) -> ExitCode {
    let words: Vec<String> = std::env::args().skip(1).collect();
    if words.first().is_some_and(|w| w == SERVE) {
        let code = serve(&words[1..]).unwrap_or_else(|why| {
            eprintln!("the server on the fake H100: {why}");
            coral_server_command::REFUSED
        });
        coral_server_command::end(code, |code| {
            coral_driver_ffi::process_end::end_at_once(code)
        });
    }
    let part = words
        .iter()
        .find(|w| !w.starts_with("--"))
        .map_or("", String::as_str);
    let some: Vec<_> = tests
        .iter()
        .filter(|(name, _)| name.contains(part))
        .collect();
    let alone = std::env::var("FAKE_DRIVER_SERVERS").is_ok_and(|n| n == "1");
    let at_once = if alone { 1 } else { at_once };
    println!("running {} tests", some.len());
    let next = AtomicUsize::new(0);
    let one_by_one = || {
        let (mut failed, mut not_asked) = (0, 0);
        while let Some((name, test)) = some.get(next.fetch_add(1, Ordering::Relaxed)) {
            let begun = Instant::now();
            let why = match std::panic::catch_unwind(test) {
                Ok(Ok(())) => None,
                Ok(Err(why)) => Some(why.to_string()),
                Err(_) => Some("it panicked, as said above".to_string()),
            };
            let asked = why.as_ref().is_none_or(|why| !why.starts_with(NOT_ASKED));
            let said = why.as_ref().map(|why| {
                if asked {
                    format!("FAILED: {why}")
                } else {
                    why.clone()
                }
            });
            println!("test {name} ... {}", said.unwrap_or("ok".to_string()));
            println!("seconds of {name}: {:.1}", begun.elapsed().as_secs_f64());
            failed += usize::from(asked && why.is_some());
            not_asked += usize::from(!asked);
        }
        (failed, not_asked)
    };
    let (failed, not_asked) = std::thread::scope(|s| {
        let all: Vec<_> = (0..at_once).map(|_| s.spawn(one_by_one)).collect();
        // A thread that fell itself counts as a test that failed.
        all.into_iter()
            .map(|t| t.join().unwrap_or((1, 0)))
            .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    });
    let went = if failed == 0 && !some.is_empty() {
        "ok"
    } else {
        "FAILED"
    };
    let without = if not_asked == 0 {
        String::new()
    } else {
        format!("; {not_asked} not asked")
    };
    println!(
        "test result: {went}. {} passed; {failed} failed{without}",
        some.len() - failed - not_asked
    );
    ExitCode::from(u8::from(went != "ok"))
}

/// This program as the server that `args` ask for.
pub fn command(args: &[&str]) -> Result<Command, Error> {
    let mut c = Command::new(std::env::current_exe()?);
    // cargo test sets this one for its children; the target refuses a library path of the
    // environment's, as it should.
    c.arg(SERVE).args(args).env_remove("LD_LIBRARY_PATH");
    Ok(c)
}

/// The server that `args` ask for, once it listens. Its record log is read from the start on.
pub fn start(args: &[&str]) -> Result<Running, Error> {
    listening(command(args)?)
}

/// The same of `server`.
pub fn listening(server: Command) -> Result<Running, Error> {
    let running = Running::of(server, "1")?;
    running
        .reads
        .send(())
        .map_err(|_| Error::other("the log's reader is gone"))?;
    Ok(running)
}

/// What a start with the fault `plant` says, and its exit code. A server that listens in spite of
/// it is stopped, and is a fault of this test.
pub fn refused(plant: &str) -> Result<(Option<i32>, String), Error> {
    refused_with(&["--plant", plant])
}

/// [`refused`], of a start with the words `args`.
pub fn refused_with(args: &[&str]) -> Result<(Option<i32>, String), Error> {
    let mut child = command(args)?;
    let mut server = Server(child.stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?);
    let mut out = server.0.stdout.take().ok_or(Error::other("no output"))?;
    let (mut said, mut part) = (String::new(), [0; 4096]);
    loop {
        match out.read(&mut part)? {
            0 => return Ok((server.0.wait()?.code(), said)),
            n => said.push_str(&String::from_utf8_lossy(&part[..n])),
        }
        if said.contains("coral-server: ready, listening") {
            return Err(Error::other(format!(
                "{args:?}: the server listens: {said}"
            )));
        }
    }
}
