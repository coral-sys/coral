//! **A conversation whose next question waits keeps its text, however many wait before it**: it
//! asks once; then more short questions than the server used to take in at once come and fill every
//! request slot; then it asks again, with all that was said. Behind them by arrival its text is
//! gone from the cache when its turn comes, and is read whole again. In the engine's line it is
//! seen that its text is still there, so it gets the next slot.
//!
//! Asked by the server's own word: how many of the second question's tokens the cache had. The
//! others leave room in the store of pages for that text and for some ten texts of theirs that are
//! over, so it is there as the question comes and gone once two rounds of the slots are through.
//!
//! What it does not show: a time, and how a real card's load falls.
use crate::fake_server::{ask, inside};
use crate::own_server::{command, listening, NOT_ASKED};
use std::io::Error;
use std::time::Duration;

/// The short questions: two rounds of the 32 request slots more than 256.
const OTHERS: usize = 320;
/// Their tokens, and those of each answer: a round of the slots lasts some 45 steps.
const SHORT: usize = 300;
const ANSWER: usize = 40;
/// The tokens of the conversation's first question.
const TEXT: usize = 2_000;
/// How long a step takes on the fake GPU, in microseconds.
const STEP_US: &str = "40000";

/// `n` tokens that no other text of the load begins with.
fn text(who: usize, n: usize) -> Vec<usize> {
    (0..n)
        .map(|k| 1 + (who * 7 + k * (who % 11 + 1) + k * k) % 800)
        .map(|w| (w + who / 800) % 3_000 + 1)
        .collect()
}

/// Asks for `answer` tokens behind `prompt`: how many of its tokens the cache had.
fn cached(at: &str, prompt: &[usize], answer: usize) -> Result<usize, Error> {
    let body = format!(
        r#"{{"prompt":{prompt:?},"max_tokens":{answer},"temperature":0,"ignore_eos":true}}"#
    );
    let got = ask(at, &body)?;
    let of = got.split_once(r#""cached_tokens":"#).map(|(_, n)| n);
    of.and_then(|n| n.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok())
        .filter(|_| got.starts_with("HTTP/1.1 200"))
        .ok_or(Error::other(got.chars().take(600).collect::<String>()))
}

/// The test over the server of `args`, whose store has 1,024 pages of 16 tokens.
///
/// # Errors
/// A question without its answer, or a text that was read again.
pub fn keeps_its_text(args: &[&str]) -> Result<(), Error> {
    let mut server = command(args)?;
    server.env("CORAL_HOST_STEP_US", STEP_US);
    let running = listening(server)?;
    let at = running.at.as_str();
    let first = text(OTHERS, TEXT);
    let none = cached(at, &first, 3)?;
    let (found, waited) = std::thread::scope(|s| {
        let others: Vec<_> = (0..OTHERS)
            .map(|who| s.spawn(move || cached(at, &text(who, SHORT), ANSWER)))
            .collect();
        // Until all are in, or the first of them are through.
        while inside(at)? < OTHERS && !others.iter().any(|o| o.is_finished()) {
            std::thread::sleep(Duration::from_millis(5));
        }
        let waited = inside(at)?;
        let again = [&first[..], &text(OTHERS + 1, 20)].concat();
        let found = cached(at, &again, 3);
        for o in others {
            o.join().unwrap_or_else(|_| Err(Error::other("a panic")))?;
        }
        Ok::<_, Error>((found?, waited))
    })?;
    let (last, code, _) = running.stop()?;
    println!("   the first question found {none} tokens, the second {found} of {TEXT}, with {waited} requests in front of it");
    if code != Some(0) || none != 0 {
        return Err(Error::other(format!("{code:?}: {last}")));
    }
    if waited < OTHERS {
        return Err(Error::other(format!(
            "{NOT_ASKED}only {waited} were in as it came"
        )));
    }
    if found + 100 < TEXT {
        return Err(Error::other(format!(
            "its text was read again: {found} of {TEXT} tokens found"
        )));
    }
    Ok(())
}
