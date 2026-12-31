//! **Chats that share beginnings, over the request slots' prefix cache on fake GPUs, one and two**:
//! questions that come at random, many after the same first tokens and each later one behind the
//! tokens that its chat was told, over a pool with room for all and over a short one. Some end by a
//! stop token or a fault, some lose their client, some read seldom, and now and then the session
//! refuses a record. Every client hears the tokens that follow from its own prompt, nobody is ended
//! for want of anything, and **every page that a request reads holds its own text**
//! (`support/followed_pages.rs`): none that another one wrote over, and none of a request that
//! ended in a fault. Compiled only with `--cfg coral_fake_driver`.
//!
//! It says how often each kind of thing happened, and a run in which one never did fails: it would
//! answer nothing.
//!
//! What it does not see: no kernel runs, so whether a kernel reads the page that it is told is not
//! asked here. More seeds: `SEEDS=500 SEED_FROM=100 cargo test ..`.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

extern crate coral_kernel_host as real_host;

use coral_plan_schema::open::OpenConfig;
use coral_runtime_requests::{EndWire, CallRefusalWire};
use random_runs::{misheard, Asked, Faults};
use scheduler_run::{alone, Pages, Serves, ONE};
use served_session::followed::{Events, Plant};
use served_session::PAGE;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::LazyLock;
use two_gpus::{small_and_config, story, Small, LAYERS, PAGES};

#[path = "support/fill.rs"]
mod fill;
#[path = "support/random_runs.rs"]
mod random_runs;
#[path = "support/scheduler_run.rs"]
mod scheduler_run;
#[path = "support/served_session.rs"]
mod served_session;
#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

/// The small model on two GPUs and what opens it, made once: its weights are hashed.
static TWO: LazyLock<(Small, OpenConfig)> =
    LazyLock::new(|| small_and_config(2, LAYERS).unwrap_or_else(|e| panic!("{e}")));

/// The chats of a script, and the questions of each.
const CHATS: u32 = 12;
const QUESTIONS: usize = 3;
/// How many turns lie between a chat's questions, at the least.
const BETWEEN: usize = 45;

fn number(name: &str, or: u64) -> u64 {
    std::env::var(name).map_or(or, |x| {
        x.parse().unwrap_or_else(|e| panic!("{name}={x}: {e}"))
    })
}

/// The questions by `seed`. Four beginnings of up to three pages are shared, and one chat in four
/// asks what another one asks, at the same time. `long`: they have more pages than the pool.
fn chats(mut seed: u64, long: bool) -> (Vec<Asked>, Faults) {
    let mut below = |n: u32| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) % u64::from(n)) as u32
    };
    let (mut asked, mut faults): (Vec<Asked>, _) = (vec![], Faults::new());
    for chat in 0..CHATS {
        if chat % 4 == 3 {
            // The first question of the chat before, by another client in the same turn.
            let of = &asked[asked.len() - QUESTIONS];
            let (at, prompt, most) = (of.at, of.prompt.clone(), of.most);
            asked.push(Asked {
                at,
                prompt,
                most,
                stop: None,
                leaves: None,
                every: 1,
            });
            continue;
        }
        let (group, pages) = (below(4), below(4));
        let mut prompt: Vec<u32> = (0..PAGE * pages).map(|i| 100 + 200 * group + i).collect();
        prompt
            .extend((0..1 + below(20) + if long { 6 * PAGE } else { 0 }).map(|_| 1 + below(3000)));
        let mut at = below(30) as usize;
        for _ in 0..QUESTIONS {
            let most = 1 + below(24);
            let tokens = story::story(&prompt, most as usize);
            let mut a = Asked {
                at,
                prompt: prompt.clone(),
                most,
                stop: None,
                leaves: None,
                every: 1,
            };
            let on = below(most) as usize;
            match below(9) {
                0 => a.stop = Some(u32::try_from(tokens[on]).expect("a token")),
                1 => {
                    let token = if on == 0 { a.last().0 } else { tokens[on - 1] };
                    let _new = faults.insert((token, (a.prompt.len() + on) as i64 - 1));
                }
                2 => a.leaves = Some(on),
                3 => a.every = 3 + below(9) as usize,
                _ => {}
            }
            asked.push(a);
            prompt.extend(tokens.iter().map(|w| u32::try_from(*w).expect("a token")));
            prompt.extend((0..1 + below(5)).map(|_| 1 + below(3000)));
            at += BETWEEN + below(20) as usize;
        }
    }
    (asked, faults)
}

/// Serves the script of `seed` on `s`, whose session refuses one record on the way. What was wrong:
/// tokens that a client did not hear as they follow from its prompt, and pages with another text.
fn wrong(s: &mut Serves, seed: u64, long: bool) -> Vec<String> {
    let (asked, faults) = chats(seed, long);
    let after = 11 + usize::try_from(seed % 7).expect("a small number");
    (s.s.refuses, s.s.refuses_after) = (
        Some(CallRefusalWire::Full),
        s.s.submitted_batches.len() + after,
    );
    let heard = s.hears(&asked, &faults, seed.is_multiple_of(2));
    s.s.refuses_after = 0;
    assert!(s.s.refuses.is_none(), "no record was refused");
    let mut wrong: Vec<String> = misheard(&asked, &faults, &heard)
        .into_iter()
        .map(|w| w.1)
        .collect();
    let unserved = heard
        .iter()
        .enumerate()
        .filter(|(_, h)| h.1 == Some(EndWire::Unserved));
    wrong.extend(unserved.map(|(i, _)| format!("request {i} was ended for want of something")));
    wrong.append(&mut s.s.pages.wrong);
    wrong
}

/// The scripts of some seeds, one after the other in one session, and what happened in them.
fn serve(on: &'static (Small, OpenConfig), long: bool) {
    let (from, n) = (number("SEED_FROM", 0), number("SEEDS", 3));
    let mut s = Serves::open(on, Pages::Cached);
    for seed in from..from + n {
        let wrong = wrong(&mut s, 0xc4a7 + seed, long);
        assert!(wrong.is_empty(), "seed {seed}, long {long}: {wrong:#?}");
    }
    let (saw, told, found): (Events, _, _) = (s.s.pages.saw, s.told(), s.s.found);
    let went = s.close();
    println!(
        "{} GPUs, long {long}: {found} tokens found, {saw:?}; {went:?}; {told}",
        on.0.gpus().len()
    );
    assert_eq!(went.undelivered, 0, "a token came back and reached nobody");
    let kinds = [
        saw.hits,
        saw.half_hits,
        saw.after_answers,
        saw.side_by_side,
        saw.taken_back,
        saw.faults,
    ];
    assert!(
        kinds.iter().all(|n| *n > 0),
        "something never happened, so this asks nothing of it: {saw:?}"
    );
    // Nobody waits for a page that only the cache has, so what it let go says that the pool was
    // short.
    let short = told.contains("cache_pages_let_go=") && !told.contains("cache_pages_let_go=0 ");
    assert!(short || !long, "the pool was never short: {told}");
}

/// **Every chat hears its own tokens, and reads its own pages**, with room for all.
#[test]
fn chats_that_share_beginnings_hear_their_tokens() {
    alone("chats_that_share_beginnings_hear_their_tokens", || {
        serve(&ONE, false)
    });
}

/// **The same over a short pool**: what the cache keeps goes for those who run, and they wait for
/// each other's pages.
#[test]
fn chats_that_share_beginnings_hear_their_tokens_over_a_short_pool() {
    let questions = u64::from(CHATS) * QUESTIONS as u64 * 7;
    assert!(questions > PAGES, "the pool has room for {questions} pages");
    alone(
        "chats_that_share_beginnings_hear_their_tokens_over_a_short_pool",
        || serve(&ONE, true),
    );
}

/// The same on two GPUs.
#[test]
fn on_two_gpus_chats_that_share_beginnings_hear_their_tokens() {
    alone(
        "on_two_gpus_chats_that_share_beginnings_hear_their_tokens",
        || serve(&TWO, true),
    );
}

/// What a run with one mistake says of it.
fn planted(plant: impl FnOnce(&mut Serves)) -> Vec<String> {
    let mut s = Serves::open(&ONE, Pages::Cached);
    // The first script leaves something to be found.
    let before = wrong(&mut s, 0xc4a7, false);
    assert!(before.is_empty(), "{before:#?}");
    plant(&mut s);
    // A request that never ends is a mistake that was heard too.
    match catch_unwind(AssertUnwindSafe(|| wrong(&mut s, 0xc4a7, false))) {
        Ok(wrong) => wrong,
        Err(why) => vec![why
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_else(|| "a panic".into())],
    }
}

/// Planted, one for each kind of question: **a page that a request reads gets another text, a page
/// of a fault is found, a row writes into a page that another one reads, and a request begins a
/// page after what it has.** Each is heard, and says which it is.
#[test]
fn each_mistake_with_a_page_is_heard() {
    alone("each_mistake_with_a_page_is_heard", || {
        for (plant, says) in [
            (Plant::Foreign, "reads another text"),
            (Plant::Broken, "which broke"),
            (Plant::Taken, "which was taken"),
        ] {
            let went = |s: &Serves| s.s.submitted_batches.len() + 5;
            let said = planted(|s| s.s.pages.plant = Some((plant, went(s))));
            println!("{plant:?}: {:?}", said.first());
            assert!(
                said.iter().any(|w| w.contains(says)),
                "{plant:?} was not heard: {said:#?}"
            );
        }
        let said = planted(|s| s.s.too_far = true);
        println!("a page too far: {:?}", said.first());
        assert!(!said.is_empty(), "nobody heard it");
    });
}
