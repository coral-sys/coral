//! **Chats that are preempted and go on later**, over the whole session on one fake GPU: a store
//! too small for all of them, a chat that is preempted twice, and an old run of one that is asked
//! for a row more. Each client hears the tokens that follow from its own prompt, each once.
//! Compiled only with `--cfg coral_fake_driver`.
//!
//! The token of a row follows from the token and the place that it computed on (`two_gpus::story`),
//! so a later run that took in another token than its client has, or one too few, is heard.
//!
//! What it does not: no kernel runs, so a token does not depend on what a page holds. That each row
//! reads its own text the pages' follower says ([`served_session::followed`]).
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

extern crate coral_kernel_host as real_host;

use coral_plan_schema::kernel::BatchBucketWire;
use coral_server_worker::{Executor, BatchExecutor};
use coral_runtime_requests::{
    EndWire, BatchRefusedWire, PlanLimits, ServerEndReason, StoreIdWire, CallRefusalWire,
};
use driven::batch_session::{Guest, DrivenRequests, REQUEST_SLOTS};
use driven::{heard, request, Driven};
use random_runs::{Asked, Faults};
use scheduler_run::{alone, hear_all, Pages, Serves, ONE};
use served_session::{sizes, Settings, Spied, PAGE};
use two_gpus::{story, PAGES};

#[path = "support/driven.rs"]
mod driven;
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

// ---------------------------------------------------------------- By the server's scheduler
/// What the closing line says of `name`.
fn count(told: &str, name: &str) -> u64 {
    let (_, n) = told.split_once(&format!(" {name}=")).unwrap_or(("", "0"));
    n.split(' ')
        .next()
        .and_then(|n| n.parse::<u64>().ok())
        .expect("a number")
}

/// A chat for `most` tokens with a prompt of its own.
fn chat(c: u32, most: u32) -> Asked {
    Asked {
        at: 0,
        prompt: (0..20 + c).map(|i| 300 * (c + 1) + i).collect(),
        most,
        stop: None,
        leaves: None,
        every: 1,
    }
}

/// **Three chats in a store too small for their texts hear what each hears alone.** Each may come
/// to three eighths of the store, so one has to be preempted behind hundreds of tokens. Once each
/// goes on to the end of its answer, and once a stop token ends the youngest behind the place where
/// it was preempted.
#[test]
fn chats_in_a_store_too_small_hear_the_same_tokens() {
    alone("chats_in_a_store_too_small_hear_the_same_tokens", || {
        let most = u32::try_from(PAGES).expect("a pool") * PAGE * 3 / 8;
        let none = Faults::new();
        for (pages, stop) in [
            (Pages::OwnedByRequests, None),
            (Pages::Cached, None),
            (Pages::Cached, Some(most as usize - 20)),
        ] {
            let when = format!("{pages:?}, a stop token at {stop:?}");
            let mut asked = [chat(0, most), chat(1, most), chat(2, most)];
            asked[2].stop = stop
                .map(|n| u32::try_from(story::story(&asked[2].prompt, n)[n - 1]).expect("a token"));
            // One behind the other: the store is large for one.
            let mut large = Serves::open(&ONE, pages);
            let alone: Vec<_> = asked
                .iter()
                .flat_map(|a| large.all_served(std::slice::from_ref(a), &none, false))
                .collect();
            assert_eq!(
                count(&large.told(), "requests_set_aside"),
                0,
                "{when}: alone, and one gave way"
            );
            let _went = large.close();
            let mut small = Serves::open(&ONE, pages);
            let together = small.all_served(&asked, &none, false);
            let told = small.told();
            println!("{when}: {told}");
            assert!(
                count(&told, "requests_set_aside") > 0,
                "{when}: nobody gave way: {told}"
            );
            assert_eq!(together, alone, "{when}: together, and alone");
            hear_all(&asked, &together, 0..3, &when);
            let went = small.close();
            assert_eq!(
                went.undelivered, 0,
                "{when}: a token came back and reached nobody"
            );
        }
    });
}

/// **A client that leaves as its chat is preempted takes nothing with it**: the two others hear all
/// their tokens, and every page can be had again. A first run, which nobody leaves and which goes
/// the same way up to there, says how many tokens it has when it is preempted. In one case the
/// client leaves behind that many, in the iteration that preempts its chat or right before it, and
/// in the other behind one more, which is the first token of the later run.
#[test]
fn a_client_that_leaves_as_its_chat_is_preempted_takes_nothing_with_it() {
    alone(
        "a_client_that_leaves_as_its_chat_is_preempted_takes_nothing_with_it",
        || {
            let most = u32::try_from(PAGES).expect("a pool") * PAGE * 3 / 8;
            let none = Faults::new();
            let mut asked = [chat(0, most), chat(1, most), chat(2, most)];
            let mut s = Serves::open(&ONE, Pages::OwnedByRequests);
            let heard = s.all_served(&asked, &none, false);
            hear_all(&asked, &heard, 0..3, "nobody leaves");
            // The rows of the youngest: the first one behind which it begins again from its first
            // token.
            let rows =
                s.s.submitted_batches
                    .iter()
                    .flat_map(|r| &r.rows)
                    .filter(|(_, q, ..)| q.number == 2);
            let places: Vec<u32> = rows.map(|(_, _, before, takes)| before + takes).collect();
            let back = places
                .windows(2)
                .find(|w| w[1] < w[0])
                .expect("the youngest gives way")[0];
            let had = back as usize + 1 - asked[2].prompt.len();
            for leaves in [had, had + 1] {
                asked[2].leaves = Some(leaves);
                let preemptions = count(&s.told(), "requests_set_aside");
                let heard = s.all_served(&asked, &none, false);
                let preemptions = count(&s.told(), "requests_set_aside") - preemptions;
                println!("left behind {leaves} tokens: {preemptions} times a chat gave way");
                assert!(
                    leaves == had || preemptions > 0,
                    "it left behind {leaves} tokens, and nobody had given way"
                );
                assert_eq!(
                    (heard[2].0.len(), heard[2].1),
                    (leaves, None),
                    "it left before its end"
                );
                hear_all(
                    &asked,
                    &heard,
                    0..2,
                    &format!("beside one that left behind {leaves} tokens"),
                );
            }
            let went = s.close();
            assert_eq!(went.undelivered, 0, "a token came back and reached nobody");
        },
    );
}

// ---------------------------------------------------------------- By hand
const PROMPT: u32 = 21;
const MOST: u32 = 40;

/// A session whose chats a test gives a request slot and runs itself, and one chat with its prompt
/// in and `tokens` tokens told, with all the tokens that it is to hear.
fn talking(tokens: usize) -> (DrivenRequests<Spied>, Vec<Guest<Spied>>, Vec<i128>) {
    let how = Settings {
        queue: 65,
        live: 8,
        request_slots: REQUEST_SLOTS.into(),
    };
    let s = served_session::open(&ONE.0, ONE.1.clone(), &how);
    story::install();
    let takes = |p: Option<PlanLimits>| {
        p.map(|p| BatchBucketWire {
            requests: p.max_requests,
            tokens: p.max_steps,
        })
    };
    let mut x = DrivenRequests::new(Driven::new(
        s,
        sizes(&ONE.0).into_iter().map(takes).collect(),
        0,
        0,
    ));
    let prompt: Vec<u32> = (0..PROMPT).map(|i| 300 + i).collect();
    x.x.s.pages.expects(0, &prompt);
    let all: Vec<i128> = story::story(&prompt, MOST as usize)
        .into_iter()
        .map(i128::from)
        .collect();
    let mut gs = vec![x.admit(request(&prompt, MOST))];
    assert_eq!(gs[0].name.number, 0, "the first request");
    row(&mut x, &mut gs, PROMPT);
    (1..tokens).for_each(|_| row(&mut x, &mut gs, 1));
    assert_eq!(
        heard(&mut gs[0].stream),
        (all[..tokens].to_vec(), None),
        "before it gives way"
    );
    (x, gs, all)
}

/// The chat makes `n` steps in a record of its own, and the record comes back.
fn row(x: &mut DrivenRequests<Spied>, gs: &mut [Guest<Spied>], n: u32) {
    let went = x.send(gs, &[(0, n)]);
    assert!(went.is_ok(), "a row of {n} steps: {went:?}");
    assert_eq!(x.back().len(), 1, "a row of {n} steps comes back");
}

/// The same of a later run at places whose tokens were told before: nobody hears anything of it.
fn quiet(x: &mut DrivenRequests<Spied>, gs: &mut [Guest<Spied>], n: u32, what: &str) {
    row(x, gs, n);
    let got = heard(&mut gs[0].stream);
    assert_eq!(
        got,
        (vec![], None),
        "a client is told a token that it has, behind {what}"
    );
}

/// The chat is preempted: it gets a request slot again by the root of a later run, which has the
/// prompt and `said` tokens to take in.
fn preempt(x: &mut DrivenRequests<Spied>, gs: &mut Vec<Guest<Spied>>, said: u64) {
    let root = x
        .preempt(&gs[0])
        .expect("a chat with nothing on its way gives way");
    let rows = (
        x.x.s.input_token_count(root),
        BatchExecutor::emitted_token_count(&x.x.s, root),
    );
    assert_eq!(
        rows,
        (Some(PROMPT.into()), Some(said)),
        "what the later run takes in: the prompt, and the tokens told"
    );
    let g = x.again(gs.remove(0), root);
    gs.push(g);
}

/// The chat goes on to its end, behind `had` tokens that its client has.
fn to_the_end(mut x: DrivenRequests<Spied>, mut gs: Vec<Guest<Spied>>, all: &[i128], had: usize) {
    (had..all.len()).for_each(|_| row(&mut x, &mut gs, 1));
    let got = heard(&mut gs[0].stream);
    assert_eq!(
        got,
        (all[had..].to_vec(), Some(EndWire::Done)),
        "the tokens behind those that it had"
    );
    let wrong = &x.x.s.pages.wrong;
    assert!(wrong.is_empty(), "pages with another text: {wrong:#?}");
    let _wake = x.x.s.shutdown(ServerEndReason::Stopped);
    x.x.s.close().expect("the close");
}

/// **A chat is preempted twice, the second time before its later run gave a token**: amid the
/// tokens that it takes in again. The one that goes on has all of them to take in, and its client
/// hears each token once.
///
/// It is red (`a row of 1 steps:`, the row is refused) when `submit::checks` looks for a later
/// run's delivered tokens under the run's own number: no proof sees a right row refused.
#[test]
fn a_chat_that_is_preempted_twice_hears_each_token_once() {
    alone(
        "a_chat_that_is_preempted_twice_hears_each_token_once",
        || {
            let (mut x, mut gs, all) = talking(14);
            preempt(&mut x, &mut gs, 14);
            quiet(&mut x, &mut gs, 16, "a page of the prompt");
            quiet(&mut x, &mut gs, PROMPT - 16, "the prompt's end");
            quiet(&mut x, &mut gs, 6, "six tokens that it was told");
            preempt(&mut x, &mut gs, 14);
            quiet(&mut x, &mut gs, PROMPT, "the prompt, in one piece");
            quiet(&mut x, &mut gs, 9, "nine tokens that it was told");
            // The last five of the 14: the token behind them is the first that it has not.
            row(&mut x, &mut gs, 5);
            assert_eq!(
                heard(&mut gs[0].stream),
                (vec![all[14]], None),
                "the first token of the later run"
            );
            // And once more with tokens of a later run among those that were told.
            (15..20).for_each(|_| row(&mut x, &mut gs, 1));
            assert_eq!(
                heard(&mut gs[0].stream),
                (all[15..20].to_vec(), None),
                "as before it gave way"
            );
            preempt(&mut x, &mut gs, 20);
            quiet(&mut x, &mut gs, PROMPT, "the prompt, the third time");
            row(&mut x, &mut gs, 20);
            assert_eq!(
                heard(&mut gs[0].stream),
                (vec![all[20]], None),
                "the first token of the third run"
            );
            to_the_end(x, gs, &all, 21);
        },
    );
}

/// **No row of an old run goes once a newer one began**: the chat was preempted, and its old
/// request slot is asked for a step more. It is refused by name, and the newer run goes on as if
/// nobody had asked.
#[test]
fn an_old_run_has_no_row_behind_a_newer_one() {
    alone("an_old_run_has_no_row_behind_a_newer_one", || {
        let (mut x, mut gs, all) = talking(14);
        let root = x.preempt(&gs[0]).expect("it gives way");
        let old = x.send(&mut gs, &[(0, 1)]);
        let not_live = Err(BatchRefusedWire::Refused(CallRefusalWire::NotLive));
        assert_eq!(old, not_live, "a row of an old run behind a newer one");
        let g = x.again(gs.remove(0), root);
        gs.push(g);
        quiet(&mut x, &mut gs, PROMPT, "the prompt");
        row(&mut x, &mut gs, 14);
        assert_eq!(
            heard(&mut gs[0].stream),
            (vec![all[14]], None),
            "the first token of the later run"
        );
        to_the_end(x, gs, &all, 15);
    });
}

/// **A client may leave at any place of its later run**: before that one has a request slot, amid
/// the prompt, amid the delivered tokens, and with its first token on its way. Its pages come back,
/// no row of it goes any more, and the next chat has all its tokens.
#[test]
fn a_client_may_leave_at_any_place_of_its_later_run() {
    alone("a_client_may_leave_at_any_place_of_its_later_run", || {
        for (ran, on_the_way) in [
            (None, 0),
            (Some(vec![]), 0),
            (Some(vec![16]), 0),
            (Some(vec![PROMPT, 6]), 0),
            (Some(vec![PROMPT, 9]), 5),
        ] {
            let when = format!("behind {ran:?}, {on_the_way} rows on their way");
            let (mut x, mut gs, _) = talking(14);
            let spare =
                x.x.s.free_page_count(StoreIdWire(0)).expect("pages") + gs[0].pages as usize;
            match &ran {
                None => assert!(x.preempt(&gs[0]).is_some(), "it gives way"),
                Some(_) => preempt(&mut x, &mut gs, 14),
            }
            ran.iter()
                .flatten()
                .for_each(|n| quiet(&mut x, &mut gs, *n, &when));
            if on_the_way > 0 {
                x.send(&mut gs, &[(0, on_the_way)]).expect("a record");
            }
            let _nobody_sleeps = x.x.s.end_request(gs[0].name, ServerEndReason::Cancelled);
            assert!(!x.x.s.is_live(gs[0].name), "{when}: its client left");
            let late = x.send(&mut gs, &[(0, 1)]);
            assert!(
                late.is_err(),
                "{when}: a row of one whose client left went: {late:?}"
            );
            x.release_slot(&gs[0]);
            x.back();
            assert_eq!(
                x.x.s.free_page_count(StoreIdWire(0)),
                Some(spare),
                "{when}: pages that nobody can have"
            );
            // The next one, with a prompt of its own, by the same session.
            let prompt = [5, 6, 7];
            let all: Vec<i128> = story::story(&prompt, 4)
                .into_iter()
                .map(i128::from)
                .collect();
            let mut next = vec![x.admit(request(&prompt, 4))];
            row(&mut x, &mut next, 3);
            assert_eq!(
                heard(&mut next[0].stream),
                (vec![all[0]], None),
                "{when}: the next one's first token"
            );
            to_the_end(x, next, &all, 1);
        }
    });
}

/// **A chat with a token on its way cannot be preempted**, nor one that has said none: the session
/// refuses, and the chat goes on as if nobody had asked.
#[test]
fn a_chat_with_a_token_in_flight_is_not_preempted() {
    alone("a_chat_with_a_token_in_flight_is_not_preempted", || {
        let (mut x, mut gs, all) = talking(3);
        x.send(&mut gs, &[(0, 1)]).expect("a record");
        assert_eq!(x.preempt(&gs[0]), None, "a token is on its way");
        assert_eq!(x.back().len(), 1);
        assert_eq!(
            heard(&mut gs[0].stream),
            (vec![all[3]], None),
            "the token that was on its way"
        );
        let silent = x.admit(request(&[5, 6, 7], 4));
        assert_eq!(x.preempt(&silent), None, "it said no token");
        to_the_end(x, gs, &all, 4);
    });
}
