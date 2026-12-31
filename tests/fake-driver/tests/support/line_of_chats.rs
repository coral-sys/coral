//! **A short question behind many long prompts**: long prompts come at once, and once the server
//! has all of them a short one of a few tokens is asked. In the order of arrival it has its first
//! token when all in front of it have theirs. Where the server lets those with few new tokens go
//! first, it goes before those that still wait.
//!
//! Asked by the server's own record log: how many that came before the short question had their
//! first token in a later record. That goes by the order of the records alone. The store of pages
//! has room for all texts, so who comes when, and how busy the host is, takes nobody's pages.
//!
//! It asks only where many still wait as it comes ([`WAIT`]), and that too is read from the log. A
//! host so busy that they came late or are answered by then gives no verdict ([`NOT_ASKED`]).
//!
//! What it does not show: a time, and that a chat finds its text again in a store that runs full.
//! The order does not promise that.
use crate::chats_again::{answered, count, questions};
use crate::own_server::{command, listening, NOT_ASKED};
use std::io::Error;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::Duration;

/// The tokens that each question asks for, and those of the short one.
const ANSWER: u64 = 3;
const SHORT: u64 = 60;
/// So many long prompts have to wait for their first token as the short question comes: more than
/// the 12 beyond which the server orders its line, and some more that may be in a record on its
/// way.
const WAIT: usize = 18;
/// How long a step takes on the fake GPU, in microseconds: the long prompts need some 40 steps, so
/// most of them wait when the short question comes, on a busy host too.
const STEP_US: &str = "100000";

/// The tokens of question `who`. No two have the same first one.
fn says(who: u64, n: u64) -> Vec<u64> {
    (0..n)
        .map(|k| 1 + (who * 37 + 11 + k * 5 + k * k * (who % 7 + 1)) % 800)
        .collect()
}

/// **The short question goes before at least `least` that came sooner**, of `long` long prompts, at
/// the server of `args`, which orders its line while many wait.
pub fn a_short_question_goes_first(args: &[&str], long: u64, least: usize) -> Result<(), Error> {
    match overtaken(args, long)? {
        (n, _) if n >= least => Ok(()),
        (_, said) => Err(Error::other(format!(
            "not before {least} that came sooner: {said}"
        ))),
    }
}

/// **In the order of arrival it goes before nobody**: the same load at a server that reads by
/// arrival. So [`a_short_question_goes_first`] sees the order, and not the load.
pub fn by_who_came_first_it_waits(args: &[&str], long: u64) -> Result<(), Error> {
    match overtaken(args, long)? {
        (0, _) => Ok(()),
        (_, said) => Err(Error::other(format!(
            "not after all that came sooner: {said}"
        ))),
    }
}

/// How many of the `long` long prompts came before the short question, and had their first token in
/// a later record than it; and the same in words, with where in the log it came. `Err`,
/// with [`NOT_ASKED`]: fewer than [`WAIT`] of them waited as it came.
fn overtaken(args: &[&str], long: u64) -> Result<(usize, String), Error> {
    let mut server = command(args)?;
    server.env("CORAL_HOST_STEP_US", STEP_US);
    let running = listening(server)?;
    let (at, requests) = (&running.at, &running.requests);
    let answers: Vec<Result<(), Error>> = std::thread::scope(|s| {
        let (over, first) = channel();
        let mut all: Vec<_> = (0..long)
            .map(|who| {
                let over = over.clone();
                s.spawn(move || {
                    let got = answered(at, &says(who, 2_400 + 11 * who), ANSWER);
                    // Nobody listens any more once the short question went.
                    let _heard = over.send(());
                    got.map(|_| ())
                })
            })
            .collect();
        all.push(s.spawn(move || {
            // All of them are in, or one is answered already: then the log says below whether
            // enough still waited.
            while requests.load(Relaxed) < long {
                match first.recv_timeout(Duration::from_millis(5)) {
                    Err(RecvTimeoutError::Timeout) => {}
                    Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            answered(at, &says(long, SHORT), ANSWER).map(|_| ())
        }));
        all.into_iter()
            .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
            .collect()
    });
    let (said, code, written) = running.ended()?;
    answers.into_iter().collect::<Result<(), Error>>()?;
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(Error::other("no counts"))?;
    if code != Some(0) || count(counts, "records_refused") != Some(0) {
        return Err(Error::other(format!("{code:?}: {counts}")));
    }
    let asked = questions(&written, false)?;
    // How many records were written when each came, and the record that gave its first token.
    let mut records = 0;
    let came: Vec<usize> = written
        .lines()
        .filter_map(|l| {
            records += usize::from(l.starts_with("REC "));
            l.starts_with("REQ ").then_some(records)
        })
        .collect();
    let first: Vec<usize> = came
        .iter()
        .zip(&asked)
        .map(|(came, q)| came + q.steps)
        .collect();
    let place = asked
        .iter()
        .position(|q| q.tokens == SHORT)
        .ok_or(Error::other("no short question in the log"))?;
    let later = first[..place]
        .iter()
        .filter(|of| **of > first[place])
        .count();
    let waited = first[..place]
        .iter()
        .filter(|of| **of > came[place])
        .count();
    let last = first.iter().max().copied().unwrap_or(0);
    let said = format!(
        "the short question came behind {} records and after {place} of {long} long prompts, of which {waited} still waited; it had its first token {} later, and {later} of them had theirs after it, the last at {last}",
        came[place], asked[place].steps
    );
    println!("   {said}");
    if waited < WAIT {
        return Err(Error::other(format!(
            "{NOT_ASKED}fewer than {WAIT} waited: {said}"
        )));
    }
    Ok((later, said))
}
