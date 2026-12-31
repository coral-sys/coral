//! **A load that is known by its lengths alone**, on Gemma 3 with places for both stores in the
//! host's memory: every question is answered, nobody is ended, each step reads its own chat's
//! pages, and pages go out and come back. By itself it is a small one, made up here. By hand it is
//! the load that a file names, with 24 and with 32 users: `CORAL_LENGTHS=FILE RUSTFLAGS="--cfg
//! coral_fake_driver" cargo test --features only-by-run-sh --test
//! fake_serve_mi210_two_host_cache_loads a_load_by_its_lengths`.
//!
//! What it does not show: a time. A step here takes as long as it is told to.
use crate::chats_again::{answered, count, nobody_for_a_while};
use crate::mi210_server::{GEMMA3, MODEL};
use crate::own_server::{command, listening};
use crate::window_pages::{JUDGES, NONE, OPTION};
use crate::window_transfers::{both, is_right, lines, long_word};
use std::collections::BTreeMap;
use std::io::Error;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Names a file with one question a line: its chat, the words of the prompt, those of the answer,
/// and the milliseconds before the next question. Each prompt holds the one before and its answer.
const LENGTHS: &str = "CORAL_LENGTHS";
/// The users of the file's load: one run each. The next chat begins when one has ended.
const USERS: [usize; 2] = [24, 32];
/// The places of the two stores for it, or those that this variable says.
const PLACES: &str = "CORAL_FAR_PLACES";
const MANY_PLACES: &str = "24000,3072";
/// The chats of the small load, their users, and the server's own numbers for it: fewer pages than
/// its chats have words for, on the card and behind the windows.
const SMALL: u64 = 16;
const SMALL_USERS: usize = 8;
const SMALL_PLACES: &str = "4096,768";
const FEW_PLACES: &str = "256,96";
const SMALL_ROOM: [&str; 8] = [
    "--pages",
    "1200",
    "--host-cache-pages",
    SMALL_PLACES,
    "--offload-free-divisor",
    "0",
    "--window-kept-pages",
    "0",
];

/// The tokens of a page of both stores.
const PAGE: u64 = 16;
/// Of 100 tokens that later questions could find again they find so many at the least.
const SHARE: usize = 95;

/// The questions of each chat: words of the prompt, words of the answer, milliseconds behind it.
type Load = Vec<Vec<[u64; 3]>>;

/// The load of the file, where one is named.
fn of_the_file() -> Result<Option<Load>, String> {
    let Ok(path) = std::env::var(LENGTHS) else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{LENGTHS} {path}: {e}"))?;
    let mut all: BTreeMap<u64, Vec<[u64; 3]>> = BTreeMap::new();
    for l in text.lines() {
        let [chat, prompt, answer, behind] = l
            .split(' ')
            .filter_map(|x| x.parse().ok())
            .collect::<Vec<_>>()[..]
        else {
            return Err(format!("{LENGTHS} {path}: not four numbers: {l}"));
        };
        all.entry(chat).or_default().push([prompt, answer, behind]);
    }
    Ok(Some(all.into_values().collect()))
}

/// Chats of one to six windows with three questions each, whose answers and new words are short.
fn small() -> Load {
    let chat = |i: u64| {
        let mut words = 900 + 1_024 * (i * 5 % 6) + 37 * i;
        let question = |turn: u64| {
            let (prompt, answer) = (words, 8 + (i * 7 + turn * 11) % 30);
            words += answer + 60 + (i * 13 + turn * 41) % 300;
            [prompt, answer, 20 * (i % 4)]
        };
        (0..3).map(question).collect()
    };
    (0..SMALL).map(chat).collect()
}

/// Chat `i`, whose questions are so long: its whole text, for the model's words follow from those
/// before.
fn said(i: usize, turns: &[[u64; 3]]) -> Vec<u64> {
    let mut text = vec![];
    for [prompt, answer, _] in turns {
        text.extend((text.len() as u64..*prompt).map(|k| long_word(i as u64, k)));
        let last = crate::sampler::tokens(&text, *answer);
        text.extend(last);
    }
    text
}

/// The texts of the load that this process judges.
pub fn texts() -> Result<Vec<Vec<u64>>, String> {
    let load = of_the_file()?.unwrap_or_else(small);
    Ok(load
        .iter()
        .enumerate()
        .map(|(i, turns)| said(i, turns))
        .collect())
}

/// **The load by its lengths**, the small one or the file's with each number of users.
pub fn a_load_by_its_lengths() -> Result<(), Error> {
    match of_the_file().map_err(Error::other)? {
        None => small_load(),
        Some(load) => {
            let places = std::env::var(PLACES).unwrap_or(MANY_PLACES.to_string());
            USERS.into_iter().try_for_each(|users| {
                one(&load, users, &["--host-cache-pages", &places]).and_then(some_came_back)
            })
        }
    }
}

/// Pages of both stores came back.
fn some_came_back(found: Found) -> Result<(), Error> {
    if found.back.contains(&0) {
        return Err(Error::other(format!(
            "no page of one of the stores came back: {found:?}"
        )));
    }
    Ok(())
}

/// The small load finds again at least [`SHARE`] of 100 tokens that it could.
///
/// **Control**: with places in the host's memory for a few of its chats alone it stays under that,
/// so the load needs what comes back, and a server that loses it would be seen.
fn small_load() -> Result<(), Error> {
    let few = SMALL_ROOM.map(|word| {
        if word == SMALL_PLACES {
            FEW_PLACES
        } else {
            word
        }
    });
    let load = |room| one(&small(), SMALL_USERS, room);
    let (found, without) = both(|| load(&SMALL_ROOM), || load(&few))?;
    if found.share >= SHARE && !found.back.contains(&0) && without.share < SHARE {
        Ok(())
    } else {
        Err(Error::other(format!(
            "of 100 tokens that could be found again at least {SHARE} have to be, with pages of both stores back, and fewer with few places: {found:?}, {without:?}"
        )))
    }
}

/// What a load found: of 100 tokens that it could find again so many, and the copies of pages that
/// came back, for the store that keeps every page and for the one behind the window.
#[derive(Debug)]
struct Found {
    share: usize,
    back: [usize; 2],
}

/// The load once. Of 100 tokens that its later questions could find again, how many they found:
/// each holds the prompt before it and its answer, and could go on behind the last whole page of
/// that prompt at the least.
fn one(load: &Load, users: usize, more: &[&str]) -> Result<Found, Error> {
    let mut server = command(&[&[OPTION, NONE, MODEL, GEMMA3, JUDGES, "16"], more].concat())?;
    server.env("CORAL_HOST_STEP_US", "10000");
    let running = listening(server)?;
    let (at, begun) = (&running.at, Instant::now());
    let (next, done) = (&AtomicUsize::new(0), &AtomicUsize::new(0));
    let user = || -> Result<(), Error> {
        while let Some((i, turns)) =
            Some(next.fetch_add(1, Relaxed)).and_then(|i| Some((i, load.get(i)?)))
        {
            let text = said(i, turns);
            for [prompt, answer, behind] in turns {
                let asked = usize::try_from(*prompt).ok().and_then(|n| text.get(..n));
                // Why, and never the prompt: of a load nothing is said but counts.
                answered(
                    at,
                    asked.ok_or(Error::other("a prompt past its text"))?,
                    *answer,
                )
                .map_err(|_| {
                    Error::other(format!(
                        "a question of {prompt} words has no answer, or another one"
                    ))
                })?;
                done.fetch_add(1, Relaxed);
                std::thread::sleep(Duration::from_millis(*behind));
            }
        }
        Ok(())
    };
    let all: Vec<Result<(), Error>> = std::thread::scope(|s| {
        let sent: Vec<_> = (0..users).map(|_| s.spawn(user)).collect();
        sent.into_iter()
            .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
            .collect()
    });
    let took = begun.elapsed().as_secs();
    nobody_for_a_while();
    let (last, _code, written) = running.ended()?;
    let counts = last
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(Error::other("no counts"))?;
    println!(
        "{users} users, {more:?}: {} of {} questions of {} chats answered in {took} s",
        done.load(Relaxed),
        load.iter().map(Vec::len).sum::<usize>(),
        load.len()
    );
    is_right(&written, counts)?;
    all.into_iter().collect::<Result<(), Error>>()?;
    let back = [
        lines(&written, "COPY back whole"),
        lines(&written, "COPY back window"),
    ];
    let pages = |words: u64| (words - 1) / PAGE * PAGE;
    let before = || {
        load.iter()
            .flat_map(|turns| turns.windows(2))
            .map(|two| two[0])
    };
    let could: u64 = before().map(|[prompt, ..]| pages(prompt)).sum();
    let found = count(counts, "prompt_tokens_cached")
        .ok_or(Error::other("no count of the tokens found"))?;
    let share = found * 100 / usize::try_from(could).map_err(Error::other)?.max(1);
    println!("{users} users, {more:?}: found again {found} tokens, and {could} could be: {share} of 100; pages back {back:?}");
    // Behind the answer too, and no further: a request that was set aside and counted its own text
    // as found would hide what others lost.
    let most: u64 = before()
        .map(|[prompt, answer, _]| pages(prompt + answer))
        .sum();
    if found as u64 > most {
        return Err(Error::other(format!(
            "{found} tokens were counted as found again, and {most} at the most could be"
        )));
    }
    Ok(Found { share, back })
}
