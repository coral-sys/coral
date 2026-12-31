//! **The server's scheduler by request slots over Gemma 3's own plans, on two fake GPUs**: those
//! that the target `mi210-gemma3` makes for the 27B's widths, with two layers, one with a sliding
//! window of 1,024 tokens and one that sees all, and few tokens. As served, each of the two has a
//! store of pages of its own, and in the window's the session takes a page back that no later step
//! reads. The same clients come to the server's scheduler without the prefix cache and with it. No
//! text here is longer than the window, so no page leaves for that. Compiled only with
//! `--cfg coral_fake_driver`.
//!
//! What it does not: no kernel runs, so a token does not depend on what a page holds, and nothing
//! here is about a kernel, the mask, a collective's numbers or time. That the tokens are Gemma's is
//! asked of the tiny one on the CPU's kernels (`tests/plans/tests/gemma3/batch_session.rs`).
#![cfg(coral_fake_driver)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "a test: it fails loudly, and its counts are read"
)]

extern crate coral_kernel_host as real_host;

use coral_fake_driver::all_without_loader_variables;
use coral_plan_schema::open::OpenConfig;
use random_runs::{hears, misheard, script, Asked, Faults, Heard};
use scheduler_run::{Pages, Serves};
use std::sync::LazyLock;
use two_gpus::story::{self, spoil, Spoil};
use two_gpus::{small_gemma_and_config, Small};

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

/// The small Gemma and what opens it, made once: its weights are hashed.
static GEMMA: LazyLock<(Small, OpenConfig)> =
    LazyLock::new(|| small_gemma_and_config().unwrap_or_else(|e| panic!("{e}")));

/// Every client heard the tokens of its own prompt and its right end. How many tokens that were.
fn all_right(asked: &[Asked], faults: &Faults, heard: &[Heard], what: &str) -> usize {
    let wrong = misheard(asked, faults, heard);
    assert!(wrong.is_empty(), "{what}: {wrong:#?}");
    heard.iter().map(|h| h.0.len()).sum()
}

/// **Gemma's clients hear the tokens of their own prompts**, with room for all and with a short
/// pool, however they end; no record is refused, and equal beginnings are found. Both scripts come
/// to one session, so the second also finds what the first one left. After it a control over the
/// same session: one wrong token on a client's row is heard.
#[test]
fn gemmas_clients_hear_the_tokens_of_their_own_prompts() {
    if !all_without_loader_variables("gemmas_clients_hear_the_tokens_of_their_own_prompts")
        .unwrap_or_else(|e| panic!("{e}"))
    {
        return;
    }
    let _none = spoil(Spoil::Nothing);
    let scripts = [false, true].map(|long| script(0x5eed, long));
    println!("{} plans", GEMMA.0.plans().built.plans.len());
    for pages in [Pages::OwnedByRequests, Pages::Cached] {
        let mut s = Serves::open(&GEMMA, pages);
        for (long, (asked, faults)) in [false, true].into_iter().zip(&scripts) {
            let before = s.s.found;
            let heard = s.all_served(asked, faults, long);
            let tokens = all_right(asked, faults, &heard, "by the scheduler");
            let found = s.s.found - before;
            println!(
                "{pages:?}, long prompts {long}: {tokens} tokens of {} clients right, {found} tokens found",
                asked.len()
            );
            assert_eq!(
                found > 0,
                pages == Pages::Cached,
                "{pages:?}: {found} tokens found"
            );
        }
        let (asked, faults) = &scripts[0];
        let a = asked
            .iter()
            .find(|a| a.leaves.is_none() && hears(a, faults).0.len() > 1)
            .expect("one");
        let token = story::story(&a.prompt, 1)
            .first()
            .copied()
            .expect("a token");
        let _none = spoil(Spoil::On(token, a.last().1 + 1));
        let heard = s.all_served(asked, faults, false);
        assert!(spoil(Spoil::Nothing) > 0, "no token was spoiled");
        assert!(
            !misheard(asked, faults, &heard).is_empty(),
            "{pages:?}: nobody heard the wrong token"
        );
        let went = s.close();
        assert!(went.batches > 0 && went.undelivered == 0, "{went:?}");
    }
}
