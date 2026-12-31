//! **The least between the end of a step and the launch of the next one, held** ([`no_more_than`]):
//! how often the thread of the steps asks the heap from the return of its wait to the launch, and
//! how often it calls the driver. The GPU stands idle for all of it, so whoever adds a list or a
//! call there is red here. The fake GPU counts (`coral_ffi_fakes::host_time::AfterWait`); the
//! server has no line for it.
use crate::fake_server::{ask, Running};
use crate::own_server::{command, listening};
use coral_ffi_fakes::host_time::{begin, each_step_waits, steps, AfterWait};
use std::io::Error;
use std::time::Duration;

/// How long a step takes on the fake GPU, in microseconds; and it lasts until the host waits for it
/// (`each_step_waits`), so a slow machine has as many steps with a number as a quick one.
const STEP_US: (&str, &str) = ("CORAL_HOST_STEP_US", "10000");
/// What stands before the numbers of all steps, on one line: heap requests and calls, or nothing
/// where no wait lasted.
const HEAD: &str = "after the wait: ";
/// The tokens that each client asks for, and the tokens of its prompt.
const TOKENS: usize = 120;
const PROMPT: usize = 24;
/// So many steps with all clients in them are enough for a middle one: each step asks for the same,
/// but for one at a page's edge.
const ENOUGH: usize = 10;

/// The server that `serve` makes of `words`, its heap requests and calls counted and told at its
/// end, if this start has a GPU that takes time.
pub fn watched(
    words: &[String],
    serve: fn(&[String]) -> Result<i32, String>,
) -> Result<i32, String> {
    let takes = std::env::var(STEP_US.0).ok().and_then(|us| us.parse().ok());
    if let Some(us) = takes {
        begin(Duration::from_micros(us), crate::heap_at_steps::asked);
        each_step_waits();
    }
    let code = serve(words);
    if takes.is_some() {
        eprintln!("{}", told());
    }
    code
}

/// The line of all steps.
pub fn told() -> String {
    let one =
        |b: Option<AfterWait>| b.map_or("-".to_string(), |b| format!("{},{}", b.asked, b.calls));
    format!(
        "{HEAD}{}",
        steps()
            .iter()
            .map(|s| one(s.after_wait))
            .collect::<Vec<_>>()
            .join(" ")
    )
}

/// The numbers of the steps that had `clients` rows, as the one before them had: heap requests and
/// calls. The first record has no number.
fn steady(written: &str, clients: usize) -> Result<Vec<(u64, u64)>, Error> {
    let line = written
        .lines()
        .find_map(|l| l.strip_prefix(HEAD))
        .ok_or(Error::other("no counts"))?;
    let each: Vec<&str> = line.split(' ').collect();
    let rows: Vec<usize> = written
        .lines()
        .filter(|l| l.starts_with("REC "))
        .map(|r| r.split(' ').skip(3).count())
        .collect();
    if each.len() + 1 != rows.len() {
        return Err(Error::other(format!(
            "{} counts between {} records",
            each.len(),
            rows.len()
        )));
    }
    let these = (0..each.len())
        .filter(|k| rows[*k] == clients && rows[k + 1] == clients)
        .map(|k| each[k]);
    these
        .filter_map(|of| of.split_once(','))
        .map(|(asked, calls)| {
            Ok((
                asked.parse().map_err(Error::other)?,
                calls.parse().map_err(Error::other)?,
            ))
        })
        .collect()
}

/// `clients` ask at once, each with a prompt of its own.
fn at_once(running: &Running, clients: usize) -> Result<(), Error> {
    let body = |c: usize| {
        let prompt: Vec<String> = (0..PROMPT)
            .map(|i| (1 + (i + c * 7) % 800).to_string())
            .collect();
        format!(
            r#"{{"prompt":[{}],"max_tokens":{TOKENS},"temperature":0,"ignore_eos":true}}"#,
            prompt.join(",")
        )
    };
    let all: Vec<Result<String, Error>> = std::thread::scope(|s| {
        let sent: Vec<_> = (0..clients)
            .map(|c| s.spawn(move || ask(&running.at, &body(c))))
            .collect();
        sent.into_iter()
            .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
            .collect()
    });
    for got in all {
        let got = got?;
        if !got.starts_with("HTTP/1.1 200") {
            return Err(Error::other(got.chars().take(600).collect::<String>()));
        }
    }
    Ok(())
}

/// **While clients go on from token to token no step asks the heap or the driver for more after the
/// wait than `most` says**: for each number of clients, the heap requests and the calls of the
/// middle step, the launch among them. Fewer is told, for whoever writes the new number down.
/// `args`: the server's words.
///
/// # Errors
/// More than that; a server that does not start or answer; fewer than [`ENOUGH`] steps with a
/// number.
pub fn no_more_than(args: &[&str], most: &[(usize, u64, u64)]) -> Result<(), Error> {
    let mut c = command(args)?;
    c.env(STEP_US.0, STEP_US.1);
    let running = listening(c)?;
    for (clients, ..) in most {
        at_once(&running, *clients)?;
    }
    let (last, code, written) = running.stop()?;
    if code != Some(0) {
        return Err(Error::other(format!("{code:?}: {last}")));
    }
    let mut more = Vec::new();
    for &(clients, heap, calls) in most {
        let these = steady(&written, clients)?;
        if these.len() < ENOUGH {
            more.push(format!(
                "{clients} clients: {} steps with a number, too few to say",
                these.len()
            ));
            continue;
        }
        let middle = |of: fn(&(u64, u64)) -> u64| {
            let mut all: Vec<u64> = these.iter().map(of).collect();
            all.sort_unstable();
            all[all.len() / 2]
        };
        let now = (middle(|s| s.0), middle(|s| s.1));
        println!(
            "{clients} clients, {} steps: {} heap requests and {} calls behind the wait, at most {heap} and {calls}",
            these.len(),
            now.0,
            now.1
        );
        if now.0 > heap || now.1 > calls {
            more.push(format!(
                "{clients} clients: {} heap requests and {} calls behind the wait, at most {heap} and {calls} before",
                now.0, now.1
            ));
        }
    }
    if more.is_empty() {
        Ok(())
    } else {
        Err(Error::other(more.join("; ")))
    }
}
