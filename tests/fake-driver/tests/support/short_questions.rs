//! **Short questions that come while a long prompt is read**, where the target lets short prompts
//! pass longer ones: a server on fake GPUs, one prompt of 40,000 tokens, and 16 and then 31
//! questions of some 40 tokens that are asked at once as soon as the long one's first tokens are
//! in. Each has its first token a step or two after it was let in, all answers are the model's, and
//! nobody is unserved. Control: without the rule they wait until the long prompt is in. The record
//! log says of each how much of the long prompt was still to be read when it came, and a run in
//! which none came early enough shows nothing and is refused.
//!
//! The control asks the first round alone, whose store is empty. In the second one it is full of
//! the pages that the first left to the prefix cache: where a piece of the long prompt has to wait
//! until some of them are free, the step is given to who came behind it, with the rule or without
//! it.
//!
//! What it does not show: the time of such a step on a card, or that a row reads its own pages, for
//! no kernel computes.
use crate::chats_again::{answered, questions};
use crate::own_server::{command, listening};
use std::io::Error;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

/// The long prompt's tokens: some twenty steps.
const LONG: u64 = 40_000;
/// How long a step takes, in microseconds: long enough that all short ones come while the long
/// prompt is read.
const STEP_US: &str = "60000";
/// How many short ones come in each round. **In the first, which the control asks, no more than
/// seven prompts wait with the long one**: from eight on Gemma's target reads short prompts first
/// by another rule of its own (its `GemmaText::order`), and none would wait with this one or
/// without it.
const ROUNDS: [u64; 2] = [6, 31];

/// The most steps that a short question waits for its first token with the rule.
const SOON: usize = 2;

/// A short question: the steps from when it was let in to its first token, and those to the end of
/// the long prompt beside it.
struct Short {
    steps: usize,
    left: usize,
}

/// The tokens of prompt `i` of round `round`, `n` of them. No two begin alike.
fn prompt(round: u64, i: u64, n: u64) -> Vec<u64> {
    (0..n)
        .map(|k| 1 + ((40 * round + i) * 97 + k * k % 787 + k / 5) % 800)
        .collect()
}

/// The rounds on the server `args`, and the short questions of each. In every round one at least
/// came while more than [`SOON`] steps of the long prompt were left.
fn waits(args: &[&str]) -> Result<Vec<Vec<Short>>, Error> {
    let mut server = command(args)?;
    server.env("CORAL_HOST_STEP_US", STEP_US);
    let running = listening(server)?;
    let (at, records) = (&running.at, &running.records);
    for (round, shorts) in (0u64..).zip(ROUNDS) {
        let before = records.load(Ordering::Relaxed);
        std::thread::scope(|s| {
            let long = s.spawn(move || answered(at, &prompt(round, 0, LONG + round), 4));
            let begun = Instant::now();
            while records.load(Ordering::Relaxed) == before {
                if begun.elapsed() > Duration::from_secs(60) {
                    return Err(Error::other("the long prompt did not begin in a minute"));
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            let short =
                |i: u64| s.spawn(move || answered(at, &prompt(round, i, 28 + i), 4 + i % 7));
            let all: Vec<_> = std::iter::once(long)
                .chain((1..=shorts).map(short))
                .collect();
            all.into_iter()
                .try_for_each(|t| t.join().map_err(|_| Error::other("a panic"))?.map(drop))
        })?;
    }
    let (last, _code, log) = running.ended()?;
    if !last.iter().any(|l| l.contains(" requests_unserved=0 ")) {
        return Err(Error::other(format!("somebody was not served: {last:?}")));
    }
    let most = log
        .lines()
        .filter(|l| l.starts_with("REC "))
        .map(|l| l.matches(":0:").count())
        .max();
    // A round begins with its long prompt, for the short ones are asked when that one's first
    // tokens are in.
    let mut rounds: Vec<(usize, Vec<Short>)> = vec![];
    for q in questions(&log, false)? {
        if q.tokens >= LONG {
            rounds.push((q.came + q.steps, vec![]));
        } else {
            let (end, shorts) = rounds
                .last_mut()
                .ok_or_else(|| Error::other("a short question came first"))?;
            shorts.push(Short {
                steps: q.steps,
                left: end.saturating_sub(q.came),
            });
        }
    }
    let rounds: Vec<Vec<Short>> = rounds.into_iter().map(|(_, shorts)| shorts).collect();
    for shorts in &rounds {
        let told: Vec<_> = shorts.iter().map(|q| (q.steps, q.left)).collect();
        println!("{args:?}: steps of {} short questions to the first token, and to the long prompt's end: {told:?}; the most that began in one step: {most:?}", told.len());
    }
    if rounds.iter().map(|shorts| shorts.len() as u64).ne(ROUNDS) {
        return Err(Error::other(
            "not every short question is in the record log",
        ));
    }
    // Were all late, none would wait with the rule or without it, and its answers would say
    // nothing.
    if !rounds
        .iter()
        .all(|shorts| shorts.iter().any(|q| q.left > SOON))
    {
        return Err(Error::other(
            "NOT SHOWN: in one round every short question came when the long prompt was nearly in",
        ));
    }
    Ok(rounds)
}

/// The rounds on the server `with` the rule and on the same one `without` it.
pub fn pass(with: &[&str], without: &[&str]) -> Result<(), Error> {
    let (on, off) = (waits(with)?, waits(without)?);
    if on.iter().flatten().any(|q| q.steps > SOON) {
        return Err(Error::other(
            "a short question waited behind the long prompt",
        ));
    }
    // Without the rule none has its first token before the long prompt is in, while the store has a
    // page for each of its steps.
    if off[0].iter().any(|q| q.steps < q.left) {
        return Err(Error::other(
            "without the rule a short question passed the long prompt in an empty store",
        ));
    }
    Ok(())
}
