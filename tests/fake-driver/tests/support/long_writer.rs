//! **Who comes while others write long answers is read soon** ([`newcomers_are_read`]). One request
//! writes [`LONG`] tokens; once it has been writing for a while one more comes, and then eight
//! together. Seven more begin long answers, and the same is asked beside all eight. The server's
//! record log says of each how many steps went from when it came until its prompt was in.
//!
//! The bound comes from the prompts alone: a step for every [`PIECE`] prompt tokens that came with
//! it, a fraction of what the smallest prompt step of any server takes, and [`BESIDE`] more. How
//! long the others still write is not in it, so a scheduler that lets them write to their end first
//! is over it by thousands of steps. **A round in which nobody waited for long, and a long answer
//! was over before the newcomers had theirs, shows nothing and is refused.**
//!
//! What it does not show: how long a step takes on a card, or who goes first where more prompts
//! wait than answers are being written.
use crate::chats_again::{answered, questions};
use crate::own_server::{command, listening};
use std::io::Error;
use std::sync::atomic::Ordering;
use std::thread::{Scope, ScopedJoinHandle};
use std::time::{Duration, Instant};

/// How long a step takes on the fake GPU, in microseconds: a client is quicker than a few of them.
const STEP_US: &str = "2000";
/// The tokens of the first long answer, those of the seven others, and those of a newcomer's.
const LONG: u64 = 12_000;
const OTHERS: u64 = 5_000;
const SHORT: u64 = 8;
/// The steps that the first one has been writing for when the first newcomer comes: longer than any
/// time that a rule remembers.
const BEFORE: u64 = 1_000;
const PIECE: u64 = 64;
const BESIDE: u64 = 8;

/// The prompts of a round: how many, and the tokens of the first one. Each has 25 more than the one
/// before it.
struct Round {
    what: &'static str,
    prompts: u64,
    tokens: u64,
}

/// The rounds in their order. The two of long answers count as newcomers too: they are read like
/// any other.
const ROUNDS: [Round; 6] = [
    Round {
        what: "the first long answer",
        prompts: 1,
        tokens: 100,
    },
    Round {
        what: "one beside a long answer",
        prompts: 1,
        tokens: 300,
    },
    Round {
        what: "eight beside a long answer",
        prompts: 8,
        tokens: 40,
    },
    Round {
        what: "seven long answers more",
        prompts: 7,
        tokens: 90,
    },
    Round {
        what: "one beside eight long answers",
        prompts: 1,
        tokens: 300,
    },
    Round {
        what: "eight beside eight long answers",
        prompts: 8,
        tokens: 40,
    },
];

impl Round {
    fn lengths(&self) -> impl Iterator<Item = u64> + '_ {
        (0..self.prompts).map(|i| self.tokens + 25 * i)
    }

    /// The most steps from when one of them came until its prompt is in.
    fn soon(&self) -> u64 {
        self.lengths().sum::<u64>().div_ceil(PIECE) + BESIDE
    }
}

/// The prompt of request `i` of round `round`, `n` tokens. No two begin alike.
fn prompt(round: usize, i: u64, n: u64) -> Vec<u64> {
    (0..n)
        .map(|k| 1 + ((round as u64 * 40 + i) * 97 + k * k % 787 + k / 5) % 800)
        .collect()
}

type Answer<'s> = ScopedJoinHandle<'s, Result<(), Error>>;

/// The requests of round `r`, each on its way with `more` tokens to get.
fn asks<'s>(s: &'s Scope<'s, '_>, at: &'s str, r: usize, more: u64) -> Vec<Answer<'s>> {
    let one = |(i, n): (u64, u64)| s.spawn(move || answered(at, &prompt(r, i, n), more).map(drop));
    (0..).zip(ROUNDS[r].lengths()).map(one).collect()
}

fn all(of: Vec<Answer<'_>>) -> Result<(), Error> {
    of.into_iter().try_for_each(|t| {
        t.join()
            .unwrap_or_else(|_| Err(Error::other("a client panicked")))
    })
}

/// Each newcomer's prompt is in within [`Round::soon`] steps, on the server `args`. Every answer is
/// the model's.
pub fn newcomers_are_read(args: &[&str]) -> Result<(), Error> {
    newcomers_are_read_beside(args, 1)
}

/// The same with long answers `times` as long, for a server that writes many tokens of an answer in
/// a step: they have to go on until the newcomers have theirs.
pub fn newcomers_are_read_beside(args: &[&str], times: u64) -> Result<(), Error> {
    let mut server = command(args)?;
    server.env("CORAL_HOST_STEP_US", STEP_US);
    let running = listening(server)?;
    let (at, records) = (running.at.as_str(), &running.records);
    // The rounds in which a long answer was over before the newcomers had theirs: by a newcomer
    // that waited for its end, or since it was too short.
    let mut over = vec![];
    std::thread::scope(|s| {
        // Until so many steps more have gone.
        let steps = |n: u64| {
            let (from, begun) = (records.load(Ordering::Relaxed), Instant::now());
            while records.load(Ordering::Relaxed) < from + n {
                if begun.elapsed() > Duration::from_secs(120) {
                    return Err(Error::other(format!("no {n} steps in two minutes")));
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(())
        };
        let mut long = asks(s, at, 0, LONG * times);
        steps(BEFORE)?;
        for r in [1, 2] {
            all(asks(s, at, r, SHORT))?;
            over.extend(
                long.iter()
                    .any(|t| t.is_finished())
                    .then_some(ROUNDS[r].what),
            );
        }
        long.extend(asks(s, at, 3, OTHERS * times));
        steps(100)?;
        for r in [4, 5] {
            all(asks(s, at, r, SHORT))?;
            over.extend(
                long.iter()
                    .any(|t| t.is_finished())
                    .then_some(ROUNDS[r].what),
            );
        }
        all(long)
    })?;
    let (last, _code, log) = running.ended()?;
    println!("{args:?}: the server's last lines: {last:?}");
    if !last.iter().any(|l| l.contains(" requests_unserved=0 ")) {
        return Err(Error::other(format!("somebody was not served: {last:?}")));
    }
    let came = questions(&log, false)?;
    if came.len() as u64 != ROUNDS.iter().map(|r| r.prompts).sum::<u64>() {
        return Err(Error::other(format!(
            "{} requests in the record log",
            came.len()
        )));
    }
    let (mut came, mut late) = (came.iter(), vec![]);
    for r in &ROUNDS {
        let prompts = usize::try_from(r.prompts).map_err(Error::other)?;
        let waited: Vec<usize> = came.by_ref().take(prompts).map(|q| q.steps).collect();
        println!(
            "{args:?}: {}: steps until the prompt was in {waited:?}, at the most {}",
            r.what,
            r.soon()
        );
        if waited.iter().any(|n| *n as u64 > r.soon()) {
            late.push(format!(
                "{}: {waited:?} steps, {} are enough",
                r.what,
                r.soon()
            ));
        }
    }
    if !late.is_empty() {
        return Err(Error::other(format!(
            "a newcomer waited behind long answers: {late:?}"
        )));
    }
    if !over.is_empty() {
        return Err(Error::other(format!(
            "NOT SHOWN: a long answer was over before the newcomers had theirs: {over:?}"
        )));
    }
    Ok(())
}
