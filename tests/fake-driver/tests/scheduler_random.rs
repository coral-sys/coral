//! **Random runs of the server's scheduler by request slots over the whole session, on one fake
//! GPU**: 40 requests that come at random and end by their length, a stop token, a fault or since
//! their client left. Every client hears the tokens that follow from its own prompt, and its right
//! end; in the end every page of the pool can be had. Compiled only with `--cfg coral_fake_driver`.
//!
//! What it does not: no kernel runs, so a token does not depend on what a page holds, and nothing
//! here is about a kernel or about time. Requests share pages only where the request slots have a
//! prefix cache ([`Pages::Cached`]).
//!
//! More seeds: `SEEDS=500 SEED_FROM=100 cargo test ..`.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

extern crate coral_kernel_host as real_host;

use coral_server_scheduling_policy::Knobs;
use random_runs::{misheard, script, Asked, Faults};
use scheduler_run::{alone, five, Pages, Serves, EVERY_SIZE, ONE};
use served_session::PAGE;
use coral_server_scheduling_policy::active_requests::ByTimes;
use coral_server_scheduling_policy::{NextStep, SchedulingPolicy};
use coral_runtime_requests::PlanLimits;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;
use two_gpus::{story, PAGES};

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

fn number(name: &str, or: u64) -> u64 {
    std::env::var(name).map_or(or, |x| {
        x.parse().unwrap_or_else(|e| panic!("{name}={x}: {e}"))
    })
}

fn seeds(long: bool) {
    let (from, n) = (number("SEED_FROM", 0), number("SEEDS", 2));
    for pages in [Pages::OwnedByRequests, Pages::Cached] {
        let mut s = Serves::open(&ONE, pages);
        for seed in from..from + n {
            let (asked, faults) = script(0x5eed + seed, long);
            let heard = s.all_served(&asked, &faults, (seed % 2 == 0) != long);
            let wrong = misheard(&asked, &faults, &heard);
            assert!(wrong.is_empty(), "seed {seed}, {pages:?}: {wrong:#?}");
        }
        println!("{pages:?}, long prompts {long}: {} tokens found", s.s.found);
        assert_eq!(
            s.s.found > 0,
            pages == Pages::Cached,
            "{pages:?}: {} tokens found",
            s.s.found
        );
        let (told, went) = (s.told(), s.close());
        println!("{went:?} {told}");
        // Some of the clients read seldom, and an operator sees that records went without them.
        assert!(told.contains("records_put_off[ClientsFull]="), "{told}");
        assert_eq!(went.undelivered, 0, "a token came back and reached nobody");
        assert!(
            went.ready > 0 && went.ready < went.batches,
            "records of both kinds: {went:?}"
        );
    }
}

/// **Every client hears the tokens of its own prompt**, however it ends and whoever ends beside it.
#[test]
fn clients_of_random_runs_receive_their_tokens() {
    alone("clients_of_random_runs_receive_their_tokens", || {
        seeds(false)
    });
}

/// Prompts are cut by the times of the steps that went.
struct CutByTimes(ByTimes);

impl SchedulingPolicy for CutByTimes {
    fn describe(&self) -> Vec<String> {
        vec![]
    }
    fn deal(&mut self, step: &NextStep<'_>, dealt: &mut Vec<u32>) -> Option<u32> {
        self.0.share(
            step.requests,
            step.request,
            (step.plans, step.dealing),
            dealt,
        )
    }
    fn observe_step_time(&mut self, plan: &PlanLimits, us: u64, before: u32) {
        self.0.observe_step_time(plan, us, before);
    }
}

/// **The same where the policy cuts prompts by the times of the records**, with a clock that jumps
/// about: no choice of the rule can cost a client a token.
#[test]
fn random_runs_with_prompts_cut_by_times_hear_their_tokens() {
    alone(
        "random_runs_with_prompts_cut_by_times_hear_their_tokens",
        || {
            for pages in [Pages::OwnedByRequests, Pages::Cached] {
                let mut s = Serves::open(&EVERY_SIZE, pages);
                let (at, draw) = (AtomicU64::new(0), AtomicU64::new(7));
                s.scheduler = s.scheduler.timing(move || {
                    let x = draw
                        .load(Relaxed)
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    draw.store(x, Relaxed);
                    Duration::from_micros(at.fetch_add(10 + (x >> 33) % 3_000, Relaxed))
                });
                s.scheduler = s
                    .scheduler
                    .with_policy(Box::new(CutByTimes(ByTimes::new(NonZeroU32::new(1_000)))));
                for seed in 0..4 {
                    let (asked, faults) = script(0xc057 + seed, seed % 2 == 0);
                    let heard = s.all_served(&asked, &faults, seed % 2 == 0);
                    let wrong = misheard(&asked, &faults, &heard);
                    assert!(wrong.is_empty(), "seed {seed}, {pages:?}: {wrong:#?}");
                }
                let (told, went) = (s.told(), s.close());
                println!("{pages:?}: {went:?} {told}");
                assert_eq!(went.undelivered, 0, "a token came back and reached nobody");
                // It has timed the prompt classes that it chooses among.
                assert!(told.matches("step_us[").count() > 1, "{told}");
            }
        },
    );
}

/// **Who comes while a record runs finds the pages that it fills**, over the real session: the
/// second one begins with two pages of the first one's prompt, and comes one iteration after it. So
/// the session has to say that pages came in as the record came back, or the scheduler holds on to
/// what it found for the second one before.
#[test]
fn who_comes_a_record_later_finds_the_common_pages() {
    alone("who_comes_a_record_later_finds_the_common_pages", || {
        let mut s = Serves::open(&ONE, Pages::Cached);
        let asked: Vec<Asked> = (0..2u32)
            .map(|i| Asked {
                at: i as usize,
                prompt: (100..132)
                    .chain((0..5).map(|k| 1_000 * (i + 1) + k))
                    .collect(),
                most: 8,
                stop: None,
                leaves: None,
                every: 1,
            })
            .collect();
        let none = Faults::new();
        let heard = s.all_served(&asked, &none, false);
        assert!(misheard(&asked, &none, &heard).is_empty(), "{heard:?}");
        assert_eq!(s.s.found, 32);
        s.close();
    });
}

/// **The same when the pool is short**: requests wait for a slot until those before them gave their
/// pages back.
#[test]
fn clients_of_random_runs_with_a_short_pool_receive_their_tokens() {
    alone(
        "clients_of_random_runs_with_a_short_pool_receive_their_tokens",
        || seeds(true),
    );
}

/// **Requests that name no answer length run side by side**: each may come to more than a third of
/// the pool, and all four have request slots at once, since each holds what it has. Then one comes
/// to its longest answer, and those that a stop token ends give their pages back for it.
#[test]
fn requests_that_may_become_long_run_together() {
    alone("requests_that_may_become_long_run_together", || {
        let places = u32::try_from(PAGES).expect("a pool") * PAGE / 2;
        let asked: Vec<Asked> = (0..4u32)
            .map(|c| {
                let prompt: Vec<u32> = (0..20 + c).map(|i| 300 * (c + 1) + i).collect();
                let most = places - 24;
                let tokens = story::story(&prompt, most as usize);
                let stop =
                    (c > 0).then(|| u32::try_from(tokens[40 + c as usize]).expect("a token"));
                Asked {
                    at: 0,
                    prompt,
                    most,
                    stop,
                    leaves: None,
                    every: 1,
                }
            })
            .collect();
        for pages in [Pages::OwnedByRequests, Pages::Cached] {
            let mut s = Serves::open(&ONE, pages);
            let heard = s.all_served(&asked, &Faults::new(), false);
            assert_eq!(s.scheduler.went().request_slots, 4, "four sit at once");
            assert!(
                s.told().contains("records_short_of_pages=0 "),
                "{}",
                s.told()
            );
            // Three who go on to their longest answers, of three eighths of the pool each: the
            // youngest has to wait for a page, and an operator sees that.
            let of = |a: &Asked| Asked {
                prompt: a.prompt.clone(),
                most: places * 3 / 4,
                stop: None,
                ..five().remove(0)
            };
            let three: Vec<Asked> = asked[..3].iter().map(of).collect();
            let long = s.all_served(&three, &Faults::new(), false);
            let wrong = misheard(&three, &Faults::new(), &long);
            assert!(wrong.is_empty(), "{pages:?}, three: {wrong:#?}");
            let (told, went) = (s.told(), s.close());
            assert!(!told.contains("records_short_of_pages=0 "), "{told}");
            println!("{pages:?}: {went:?}");
            let wrong = misheard(&asked, &Faults::new(), &heard);
            assert!(wrong.is_empty(), "{pages:?}: {wrong:#?}");
            assert_eq!(went.request_slots, 4, "four sit at once");
        }
    });
}

/// **While four go on from token to token, nearly every record was written before the wait for the
/// one in front of it** and had its tokens alone put in after it. One that is made anew is as
/// right, so no other test would see it, and the devices would wait for it.
#[test]
fn steady_records_are_written_before_the_wait() {
    alone("steady_records_are_written_before_the_wait", || {
        let one = |c: u32| {
            let prompt = (0..20 + c).map(|i| 300 * (c + 1) + i).collect();
            Asked {
                at: 0,
                prompt,
                most: 120,
                stop: None,
                leaves: None,
                every: 1,
            }
        };
        let asked: Vec<Asked> = (0..4).map(one).collect();
        for pages in [Pages::OwnedByRequests, Pages::Cached] {
            let mut s = Serves::open(&ONE, pages);
            let heard = s.all_served(&asked, &Faults::new(), false);
            let wrong = misheard(&asked, &Faults::new(), &heard);
            assert!(wrong.is_empty(), "{pages:?}: {wrong:#?}");
            let told = s.told();
            let (closed, sent) = (
                count(&told, "records_made[Closed]"),
                count(&told, "records_sent"),
            );
            println!("{pages:?}: {closed} of {sent} records were written before the wait: {told}");
            assert!(
                sent > 100 && closed * 100 >= sent * 95,
                "{pages:?}: {closed} of {sent}: {told}"
            );
            // Each that went right after the wait was, and none was written twice.
            assert!(!told.contains("records_made[Anew"), "{pages:?}: {told}");
            assert_eq!(closed, s.close().ready, "{pages:?}: {told}");
        }
    });
}

/// What the closing line says of `name`.
fn count(told: &str, name: &str) -> u64 {
    let (_, n) = told.split_once(&format!("{name}=")).unwrap_or(("", "0"));
    n.split(' ')
        .next()
        .and_then(|n| n.parse::<u64>().ok())
        .expect("a number")
}

/// **Who waits for pages, or is paused for one, keeps nobody's record from being made ahead**,
/// though most request slots are free: until somebody ends nothing changes for those who run.
#[test]
fn records_are_written_before_the_wait_beside_one_without_pages() {
    alone(
        "records_are_written_before_the_wait_beside_one_without_pages",
        || {
            let of = |c: u32, n: u32, most: u32| {
                let prompt = (0..n).map(|i| 300 * (c + 1) + i).collect();
                Asked {
                    at: 0,
                    prompt,
                    most,
                    stop: None,
                    leaves: None,
                    every: 1,
                }
            };
            // A request for 400 tokens behind 20 holds two pages from the start on and comes to 27.
            // Of 28 a prompt of 27 never finds its own free beside it, by what it holds or by what
            // it may come to, and waits until it is over. Of 33 the second one has some, and then
            // has to do without until the first one is over.
            let waits = (28, vec![of(0, 20, 400), of(1, 26 * PAGE + 1, 2)]);
            let waits_for_pages = (33, vec![of(0, 20, 400), of(1, 20, 400)]);
            for ((pool, asked), pages) in [&waits, &waits_for_pages]
                .into_iter()
                .flat_map(|x| [(x, Pages::OwnedByRequests), (x, Pages::Cached)])
            {
                let mut s = Serves::open_with(&ONE, pages, |k| Knobs {
                    pages: *pool,
                    places: 27 * PAGE,
                    ..k
                });
                let heard = s.all_served(asked, &Faults::new(), false);
                let wrong = misheard(asked, &Faults::new(), &heard);
                assert!(wrong.is_empty(), "{pages:?} of {pool}: {wrong:#?}");
                let told = s.told();
                let (closed, sent) = (
                    count(&told, "records_made[Closed]"),
                    count(&told, "records_sent"),
                );
                println!("{pages:?}, {pool} pages: {closed} of {sent} records were written before the wait: {told}");
                assert!(
                    sent > 400 && closed * 100 >= sent * 95,
                    "{pages:?} of {pool}: {closed} of {sent}: {told}"
                );
                // Every one that was ready was, those too in which a request that gave its pages
                // back takes in the tokens that its client has already.
                assert_eq!(s.close().ready, closed, "{pages:?} of {pool}: {told}");
            }
        },
    );
}

/// **A request for a single token gets it, and one that fills all its places gets its last token**:
/// the last token takes no place, so a request may be given one more than it has places behind its
/// prompt.
#[test]
fn requests_for_few_tokens_and_to_the_last_place_are_served() {
    alone(
        "requests_for_few_tokens_and_to_the_last_place_are_served",
        || {
            let places = u32::try_from(PAGES).expect("a pool") * PAGE / 2;
            let of = |c: u32, n: u32, most: u32| {
                let prompt = (0..n).map(|i| 300 * (c + 1) + i).collect();
                Asked {
                    at: 0,
                    prompt,
                    most,
                    stop: None,
                    leaves: None,
                    every: 1,
                }
            };
            let asked = [
                of(0, 1, 1),
                of(1, PAGE, 1),
                of(2, PAGE + 1, 2),
                of(3, 2 * PAGE - 1, 3),
                of(4, places - 1, 2),
            ];
            for pages in [Pages::OwnedByRequests, Pages::Cached] {
                let mut s = Serves::open(&ONE, pages);
                let heard = s.all_served(&asked, &Faults::new(), false);
                println!("{pages:?}: {:?}", s.close());
                let wrong = misheard(&asked, &Faults::new(), &heard);
                assert!(wrong.is_empty(), "{pages:?}: {wrong:#?}");
                assert_eq!(
                    heard.iter().map(|h| h.0.len()).collect::<Vec<_>>(),
                    [1, 1, 2, 3, 2],
                    "{pages:?}"
                );
            }
        },
    );
}

/// **Prompts go in one token a record**, side by side with requests that go on from their tokens:
/// as many records as the longest prompt has tokens, and one for each of its later tokens.
#[test]
fn prompts_go_in_one_token_a_record() {
    alone("prompts_go_in_one_token_a_record", || {
        let asked = five();
        let mut s = Serves::open_with(&ONE, Pages::OwnedByRequests, |k| Knobs {
            chunk: 1,
            grain: 1,
            ..k
        });
        let heard = s.all_served(&asked, &Faults::new(), false);
        let wrong = misheard(&asked, &Faults::new(), &heard);
        assert!(wrong.is_empty(), "{wrong:#?}");
        let longest = asked
            .iter()
            .map(|a| a.prompt.len())
            .max()
            .expect("a prompt") as u64;
        assert_eq!(s.close().batches, longest + 29);
    });
}
