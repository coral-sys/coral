//! **The server's scheduler over request slots with several records on their way**, over the whole
//! session on one fake GPU and on two: the scripts of `scheduler_random.rs`, 40 requests that come
//! at random and end by their length, a stop token, a fault or since their client left, with 1, 2,
//! 4 and 8 records out, without the prefix cache and with it, with room and over a short pool. A
//! row whose token the host has not read takes it on the GPU, and the fake sampler's token follows
//! from the token that its row computed on: so a row that was fed another one's token is heard.
//! Compiled only with `--cfg coral_fake_driver`.
//!
//! The scheduler over a scripted session is tested in coral-server-worker. What this one does not
//! show: no kernel runs, so nothing here is about a page's content, a GPU's order or time. The
//! found tokens are printed and not compared: a script says in which iteration of the loop a client
//! comes, and with more records on their way an iteration is another one.
//!
//! More seeds: `SEEDS=20 SEED_FROM=2 cargo test ..`.
#![cfg(coral_fake_driver)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "a test: it fails loudly, and its counts are read"
)]

extern crate coral_kernel_host as real_host;

use coral_driver_hip::RCCL_INT32;
use coral_ffi_fakes::rccl::move_gathers;
use coral_plan_schema::open::OpenConfig;
use random_runs::{misheard, script};
use scheduler_run::{alone, Pages, Serves, REQUEST_SLOTS};
use std::sync::LazyLock;
use two_gpus::feed::{self, Took};
use two_gpus::{small_that_feeds_and_config, Small, LAYERS};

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

/// The small model whose plans can take a row's token on the GPU, for one GPU and for two.
static ONE: LazyLock<(Small, OpenConfig)> = LazyLock::new(|| fed(1));
static TWO: LazyLock<(Small, OpenConfig)> = LazyLock::new(|| fed(2));

fn fed(gpus: usize) -> (Small, OpenConfig) {
    small_that_feeds_and_config(gpus, LAYERS).unwrap_or_else(|e| panic!("{e}"))
}

fn number(name: &str, or: u64) -> u64 {
    std::env::var(name).map_or(or, |x| {
        x.parse().unwrap_or_else(|e| panic!("{name}={x}: {e}"))
    })
}

/// The fake's token kernel, and on two GPUs the fake RCCL moves the bytes of the picks' gather: by
/// itself it moves none, and each GPU would find the token 0.
fn feeds() {
    move_gathers(RCCL_INT32);
    feed::install();
}

/// The rows since the last call that took their token on the GPU, and all rows that ran.
fn on_the_gpu() -> (usize, usize) {
    let all: Vec<Took> = feed::taken()
        .into_iter()
        .flat_map(|(_, rows)| rows)
        .collect();
    (
        all.iter().filter(|t| matches!(t, Took::Pick(..))).count(),
        all.len(),
    )
}

/// Every client of the scripts hears the tokens of its own prompt with `depth` records on their
/// way, and no record is refused. Over one, some rows took their token on the GPU, and with one
/// none did.
fn hear_their_tokens(on: &'static (Small, OpenConfig), depth: usize, seeds: u64) {
    let from = number("SEED_FROM", 0);
    for pages in [Pages::OwnedByRequests, Pages::Cached] {
        let mut s = Serves::open_deep(on, pages, depth, 0);
        feeds();
        for seed in from..from + number("SEEDS", seeds) {
            for long in [false, true] {
                let (asked, faults) = script(0x5eed + seed, long);
                let before = s.s.found;
                let heard = s.all_served(&asked, &faults, (seed % 2 == 0) != long);
                let wrong = misheard(&asked, &faults, &heard);
                assert!(
                    wrong.is_empty(),
                    "{depth} records, seed {seed}, {pages:?}, long prompts {long}: {wrong:#?}"
                );
                println!(
                    "{depth} records, seed {seed}, {pages:?}, long prompts {long}: {} tokens found",
                    s.s.found - before
                );
            }
        }
        let (gpu, all) = on_the_gpu();
        assert_eq!(
            gpu > 0,
            depth > 1,
            "{gpu} of {all} rows took their token on the GPU with {depth} records"
        );
        let went = s.close();
        println!(
            "{depth} records, {pages:?}: {gpu} of {all} rows took their token on the GPU, {went:?}"
        );
        assert_eq!(went.undelivered, 0, "a token came back and reached nobody");
    }
}

#[test]
fn with_one_record_the_model_that_feeds_is_served_as_ever() {
    alone(
        "with_one_record_the_model_that_feeds_is_served_as_ever",
        || hear_their_tokens(&ONE, 1, 1),
    );
}

#[test]
fn with_two_records_on_their_way_all_hear_their_tokens() {
    alone(
        "with_two_records_on_their_way_all_hear_their_tokens",
        || hear_their_tokens(&ONE, 2, 2),
    );
}

#[test]
fn with_four_records_on_their_way_all_hear_their_tokens() {
    alone(
        "with_four_records_on_their_way_all_hear_their_tokens",
        || hear_their_tokens(&ONE, 4, 1),
    );
}

#[test]
fn with_eight_records_on_their_way_all_hear_their_tokens() {
    alone(
        "with_eight_records_on_their_way_all_hear_their_tokens",
        || hear_their_tokens(&ONE, 8, 1),
    );
}

/// Two GPUs, each of which has to take the same token.
#[test]
fn on_two_gpus_with_two_records_and_with_eight_all_hear_their_tokens() {
    alone(
        "on_two_gpus_with_two_records_and_with_eight_all_hear_their_tokens",
        || {
            for depth in [2, 8] {
                hear_their_tokens(&TWO, depth, 1);
            }
        },
    );
}

/// **With eight request slots more than a record has rows**: forty clients who come nearly at once,
/// so that somebody has a spare request slot while another one's last step is on its way. All hear
/// their tokens.
#[test]
fn with_spare_request_slots_all_hear_their_tokens() {
    alone("with_spare_request_slots_all_hear_their_tokens", || {
        for depth in [2, 8] {
            for pages in [Pages::OwnedByRequests, Pages::Cached] {
                let mut s = Serves::open_deep(&ONE, pages, depth, 8);
                feeds();
                let (mut asked, faults) = script(0x5eed, false);
                asked.iter_mut().for_each(|a| a.at /= 10);
                let heard = s.all_served(&asked, &faults, false);
                let wrong = misheard(&asked, &faults, &heard);
                assert!(wrong.is_empty(), "{depth} records, {pages:?}: {wrong:#?}");
                let went = s.close();
                println!("{depth} records, {pages:?}, eight spare request slots: {went:?}");
                assert!(
                    went.request_slots > usize::from(REQUEST_SLOTS),
                    "nobody sat in a spare request slot: {went:?}"
                );
            }
        }
    });
}

/// **Control**: where the GPU gives each row its neighbour's token, somebody hears a wrong one.
#[test]
fn a_neighbours_token_is_heard() {
    alone("a_neighbours_token_is_heard", || {
        for depth in [2, 8] {
            let mut s = Serves::open_deep(&ONE, Pages::Cached, depth, 0);
            move_gathers(RCCL_INT32);
            feed::install_with_neighbours();
            let (asked, faults) = script(0x5eed, false);
            let heard = s.hears(&asked, &faults, false);
            assert!(
                !misheard(&asked, &faults, &heard).is_empty(),
                "{depth} records: nobody heard a neighbour's token"
            );
            feeds();
        }
    });
}
