//! **The draft model's first pass only keeps keys and values behind the steps that have room for a
//! piece of a prompt** ([`behind_every_step_size`]): prompts of all lengths come beside four that
//! write and by themselves, one is asked twice, and one chat goes on. `drafter_keeps.rs` says what
//! is asked of each pass. Here is asked that a step of each size had the pass that only keeps, with
//! the passes of one row behind it and by itself, that no row of a prompt went to the draft model's
//! attention or experts, that each row which a later pass read was kept for that chat's own token
//! and place, that each pass read all of them, and that every client has the model's words.
//!
//! [`each_fault_is_heard`]: a server with one fault, for each of six, and the fault is heard by its
//! name.
//!
//! What it does not show: that a kernel computes a key, how many draft tokens a real network gets
//! right, or any time.
use super::{prompt, served, tokens, writers, Error, Server, SHORT};
use crate::chats_again::answered;
use crate::kept_places;
use crate::own_server::{command, listening};
use crate::sampler::{HOW, KINDS};
use crate::states_followed::keeps::{judged, Did, OPTION, PLANTS};
use std::collections::BTreeSet;

/// The rows of the steps behind which the first pass only keeps.
const SIZES: [usize; 10] = [
    512, 768, 1_024, 1_280, 2_048, 4_096, 6_144, 8_192, 12_288, 16_384,
];
/// The words of the prompts, each read by a step of the size at the same place in [`SIZES`] but for
/// the last, which takes several, and for the rest behind a last whole page, which has a small step
/// of its own. No two of them, nor of those a word longer, are alike by [`ALIKE_BY`]: one that
/// begins as an earlier one has less left to read.
const PROMPTS: [u64; 11] = [
    480, 700, 1_000, 1_250, 2_000, 3_000, 5_510, 7_500, 11_010, 15_520, 40_000,
];
/// [`prompt`] makes one text of two numbers of words that differ by a multiple of this.
const ALIKE_BY: u64 = 800;
/// So many write beside a prompt.
const WRITE: u64 = 4;

/// Four write, and each of `prompts` comes behind the one before.
fn beside(server: &Server<'_>, load: usize, prompts: &[Vec<u64>]) -> Result<(), Error> {
    for (i, asked) in prompts.iter().enumerate() {
        let (write, more): (Vec<_>, Vec<_>) = writers(load + i, WRITE)
            .into_iter()
            .map(|(words, more)| (prompt(words), more))
            .unzip();
        server.load(&write, &more, std::slice::from_ref(asked), None)?;
    }
    Ok(())
}

/// Each of `prompts` by itself: nobody writes beside it, so behind a piece in its middle nobody
/// gets a draft token.
fn alone(server: &Server<'_>, prompts: &[Vec<u64>]) -> Result<(), Error> {
    prompts
        .iter()
        .try_for_each(|asked| answered(server.at, asked, SHORT).map(|_| ()))
}

/// The next question of the chat whose first one was `first`.
fn again(first: &[u64], more: u64) -> Vec<u64> {
    let mut all = first.to_vec();
    all.extend(tokens(first, SHORT));
    all.extend(prompt(more));
    all
}

pub fn behind_every_step_size() -> Result<(), Error> {
    let fresh = |by: u64| -> Vec<Vec<u64>> { PROMPTS.iter().map(|n| prompt(n + by)).collect() };
    let (first, other) = (fresh(0), fresh(1));
    let texts: BTreeSet<u64> = PROMPTS
        .iter()
        .flat_map(|n| [n % ALIKE_BY, (n + 1) % ALIKE_BY])
        .collect();
    assert_eq!(texts.len(), 2 * PROMPTS.len(), "two prompts begin alike");
    let words = [kept_places::OPTION, kept_places::NONE, HOW, KINDS[1]];
    let (written, _, clients) = served(&words, 0, &|server| {
        beside(server, 0, &first)?;
        alone(server, &other)?;
        // The same question again, whose pages are all there, and chats that go on: beside writers
        // and by themselves.
        beside(server, 20, &[first[5].clone(), again(&first[6], 3_300)])?;
        alone(server, &[other[5].clone(), again(&other[6], 5_600)])
    })?;
    clients?;
    let did: Did = judged(&written).map_err(Error::other)?;
    println!("KEEPS: by rows, the steps with a first pass that only keeps, with others behind it and alone: {did:?}");
    let looks = |right: &str| {
        written
            .lines()
            .filter(|l| l.starts_with("DRAFTS ") && l.split(' ').nth(4) == Some(right))
            .count()
    };
    println!(
        "KEEPS: {} looks at rows of its own chat, {} at others",
        looks("1"),
        looks("0")
    );
    if looks("1") == 0 || looks("0") > 0 {
        return Err(Error::other(
            "a look at rows that are not the chat's own, or none",
        ));
    }
    if let Some(line) = written.lines().find(|l| l.starts_with("PLACE ")) {
        return Err(Error::other(line));
    }
    // Each size with both plans, and steps of few rows, whose first pass attends as before.
    let without = SIZES.iter().find(|n| {
        did.sizes
            .get(n)
            .is_none_or(|(more, alone)| *more == 0 || *alone == 0)
    });
    if let Some(rows) = without {
        return Err(Error::other(format!(
            "behind steps of {rows} rows not both plans ran: {:?}",
            did.sizes
        )));
    }
    if did.sizes.len() != SIZES.len() || did.few == 0 {
        return Err(Error::other(format!("other sizes than {SIZES:?}: {did:?}")));
    }
    Ok(())
}

pub fn each_fault_is_heard() -> Result<(), Error> {
    for (fault, heard) in PLANTS {
        let words = [
            kept_places::OPTION,
            kept_places::NONE,
            OPTION,
            fault,
            HOW,
            KINDS[1],
        ];
        let running = listening(command(&words)?)?;
        let server = Server {
            at: &running.at,
            farthest: &running.farthest,
        };
        // A prompt beside writers, one by itself, whose large step has the first pass alone, and
        // the chat of that one, whose later passes read what was kept of it.
        let clients = beside(&server, 0, &[prompt(3_000)])
            .and_then(|()| alone(&server, &[prompt(3_001), again(&prompt(3_001), 700)]));
        let (_, code, written) = running.ended()?;
        let made = written.lines().filter(|l| l.starts_with("MADE ")).count();
        let said = judged(&written).map_or_else(|why| why, |did| format!("nothing: {did:?}"));
        println!(
            "KEEPS {fault}: made {made} times, exit {code:?}, the clients: {clients:?}: {said}"
        );
        if made == 0 || !said.contains(heard) {
            return Err(Error::other(format!(
                "{fault} was made {made} times and not heard as `{heard}`: {said}"
            )));
        }
    }
    Ok(())
}
