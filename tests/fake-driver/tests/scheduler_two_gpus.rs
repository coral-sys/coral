//! **The server's scheduler by request slots over the whole session, on two fake GPUs**: the
//! scripts of `scheduler_random.rs` for a model that is split over two GPUs. Every client hears the
//! tokens that follow from its own prompt, and its right end, and a control shows that a wrong
//! token is heard. Compiled only with `--cfg coral_fake_driver`.
//!
//! What it does not: no kernel runs, so a token does not depend on what a page holds, and nothing
//! here is about a kernel, a collective's numbers or time.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

extern crate coral_kernel_host as real_host;

use coral_fake_driver::all_without_loader_variables;
use coral_plan_schema::open::OpenConfig;
use random_runs::{hears, misheard, script};
use scheduler_run::{Pages, Serves};
use std::sync::{LazyLock, Mutex, PoisonError};
use two_gpus::story::{self, spoil, Spoil};
use two_gpus::{small_and_config, Small, LAYERS};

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

/// The fakes are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

fn alone(name: &str, body: impl FnOnce()) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        // A control that ended before it took its fault out would leave it to the next test.
        let _left = spoil(Spoil::Nothing);
        body();
    }
}

/// **Every client hears the tokens of its own prompt on two GPUs**, however it ends and whoever
/// ends beside it, with room for all and with a short pool, and every page comes back.
#[test]
fn on_two_gpus_clients_of_random_runs_receive_their_tokens() {
    alone(
        "on_two_gpus_clients_of_random_runs_receive_their_tokens",
        || {
            let mut s = Serves::open(&TWO, Pages::OwnedByRequests);
            for long in [false, true] {
                let (asked, faults) = script(0x5eed, long);
                let heard = s.all_served(&asked, &faults, true);
                let wrong = misheard(&asked, &faults, &heard);
                assert!(wrong.is_empty(), "long prompts {long}: {wrong:#?}");
            }
            let went = s.close();
            assert!(went.batches > 0 && went.undelivered == 0, "{went:?}");
        },
    );
}

/// Control: one wrong token on a client's row is heard on two GPUs too.
#[test]
fn on_two_gpus_a_wrong_token_is_noticed() {
    alone("on_two_gpus_a_wrong_token_is_noticed", || {
        let (asked, faults) = script(0x5eed, false);
        let a = asked
            .iter()
            .find(|a| a.leaves.is_none() && hears(a, &faults).0.len() > 1)
            .expect("one");
        let token = story::story(&a.prompt, 1)
            .first()
            .copied()
            .expect("a token");
        let mut s = Serves::open(&TWO, Pages::OwnedByRequests);
        let _none = spoil(Spoil::On(token, a.last().1 + 1));
        let heard = s.all_served(&asked, &faults, false);
        assert!(spoil(Spoil::Nothing) > 0, "no token was spoiled");
        let _went = s.close();
        assert!(
            !misheard(&asked, &faults, &heard).is_empty(),
            "nobody heard it"
        );
    });
}
