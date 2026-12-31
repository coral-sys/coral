//! **What one client's end does to the others by request slots**, over the whole session on one
//! fake GPU: the last ones leave, a token is wrong or none at all, a record is refused, a fault
//! comes after pages that the cache would keep. Each script is written down, and runs over the
//! requests' own pages and over the request slots'. Compiled only with `--cfg coral_fake_driver`.
//!
//! What it does not: no kernel runs. The scripts that come at random are in `scheduler_random`.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

extern crate coral_kernel_host as real_host;

use coral_runtime_requests::{EndWire, CallRefusalWire};
use random_runs::{misheard, script, Asked, Faults};
use scheduler_run::{alone, five, hear_all, Pages, Serves, NEVER, ONE};
use served_session::PAGE;
use two_gpus::story::{self, spoil, Spoil};
use two_gpus::widths::VOCAB;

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

/// **Whoever leaves last gives everything back**, though a record of theirs is on its way just
/// then: the server's loop sleeps after that iteration. One alone, and three who leave one after
/// the other or together; each script ends with every page free, or the next one finds too few.
#[test]
fn the_last_ones_leave_while_their_record_runs() {
    alone("the_last_ones_leave_while_their_record_runs", || {
        for pages in [Pages::OwnedByRequests, Pages::Cached] {
            let mut s = Serves::open(&ONE, pages);
            for (n, told) in [
                (1, [1, 0, 0]),
                (1, [9, 0, 0]),
                (3, [2, 5, 9]),
                (3, [4, 4, 4]),
            ] {
                let mut asked = five();
                asked.truncate(n);
                asked
                    .iter_mut()
                    .zip(told)
                    .for_each(|(a, n)| a.leaves = Some(n));
                let heard = s.all_served(&asked, &Faults::new(), false);
                let wrong = misheard(&asked, &Faults::new(), &heard);
                assert!(
                    wrong.is_empty(),
                    "{pages:?}, {n} who leave behind {told:?} tokens: {wrong:#?}"
                );
            }
            // One ends at a stop token, which nobody foresaw, so nothing is on its way after that
            // iteration. The other one reads seldom and leaves about then: in some of these in just
            // the iteration that finds nothing on its way. Another client is busy each time that
            // tokens go out, or none is.
            let stop = u32::try_from(story::story(&five()[0].prompt, 5)[4]).expect("a token");
            for (busy, told, every) in [false, true]
                .into_iter()
                .flat_map(|b| (1..=7).flat_map(move |n| [1, 2, 3].map(|e| (b, n, e))))
            {
                let mut asked = five();
                asked.truncate(2);
                asked[0].stop = Some(stop);
                (asked[1].leaves, asked[1].every) = (Some(told), every);
                s.s.busy = busy;
                let heard = s.all_served(&asked, &Faults::new(), false);
                let wrong = misheard(&asked, &Faults::new(), &heard);
                assert!(
                    wrong.is_empty(),
                    "{pages:?}, busy {busy}, {told} tokens, every {every}: {wrong:#?}"
                );
            }
            let _went = s.close();
        }
    });
}

/// Control: one wrong token on a client's row is heard, so the runs above would hear a token that
/// went to a wrong row.
#[test]
fn a_wrong_token_is_noticed() {
    alone("a_wrong_token_is_noticed", || {
        let (asked, faults) = script(0x5eed, false);
        let a = asked
            .iter()
            .find(|a| a.leaves.is_none() && random_runs::hears(a, &faults).0.len() > 1)
            .expect("one");
        let token = story::story(&a.prompt, 1)
            .first()
            .copied()
            .expect("a token");
        let mut s = Serves::open(&ONE, Pages::OwnedByRequests);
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

/// One request with a prompt of three pages and a few tokens more, for `most` tokens. `c`: whose
/// prompt it is.
fn three_pages(c: u32, most: u32) -> [Asked; 1] {
    let prompt = (0..3 * PAGE + 5).map(|i| 300 * c + i).collect();
    [Asked {
        at: 0,
        prompt,
        most,
        stop: None,
        leaves: None,
        every: 1,
    }]
}

/// **A fault leaves nothing in the cache.** The same prompt comes again after it and nothing is
/// found; after that one it is, so the count would have seen a page. Once the first token is the
/// fault, so the prompt's pages are of the faulted record; once a later one, when the prompt was
/// kept already.
#[test]
fn a_fault_leaves_nothing_in_the_cache() {
    alone("a_fault_leaves_nothing_in_the_cache", || {
        let mut s = Serves::open(&ONE, Pages::Cached);
        for (c, tokens) in [(1, 0), (4, 20)] {
            let asked = three_pages(c, 30);
            // The row of the token behind the first `tokens` ones.
            let mut on = asked[0].last();
            for token in story::story(&asked[0].prompt, tokens) {
                on = (token, on.1 + 1);
            }
            let before = s.s.found;
            let heard = s.all_served(&asked, &Faults::from([on]), false);
            assert_eq!(
                (heard[0].0.len(), heard[0].1),
                (tokens, Some(EndWire::Fault))
            );
            for found in [0, 3 * u64::from(PAGE)] {
                let heard = s.all_served(&asked, &Faults::new(), false);
                hear_all(&asked, &heard, [0], "behind the fault");
                assert_eq!(
                    s.s.found - before,
                    found,
                    "tokens found behind a fault in token {tokens}"
                );
            }
        }
        let _went = s.close();
    });
}

/// **Nor one that nobody heard**: the client leaves behind its second token, while the record of
/// the third runs, and that one is a fault. The prompt was kept already, and the request had read
/// it: the next one finds nothing. Control: the same without the fault costs no page.
#[test]
fn a_fault_after_a_client_that_left_leaves_nothing_in_the_cache() {
    alone(
        "a_fault_after_a_client_that_left_leaves_nothing_in_the_cache",
        || {
            for (fault, found) in [(true, 0), (false, 3 * u64::from(PAGE))] {
                let mut s = Serves::open(&ONE, Pages::Cached);
                s.all_served(&three_pages(1, 1), &Faults::new(), false);
                let [mut leaves] = three_pages(1, 9);
                leaves.leaves = Some(2);
                // The row of the third token computes on the second one.
                let on = (story::story(&leaves.prompt, 2)[1], leaves.last().1 + 2);
                let faults = if fault {
                    Faults::from([on])
                } else {
                    Faults::new()
                };
                let heard = s.all_served(&[leaves], &faults, false);
                assert_eq!(
                    (heard[0].0.len(), heard[0].1),
                    (2, None),
                    "it left before its end"
                );
                assert_eq!(s.s.found, 3 * u64::from(PAGE), "it read the kept prompt");
                let asked = three_pages(1, 3);
                let heard = s.all_served(&asked, &Faults::new(), false);
                hear_all(&asked, &heard, [0], "behind who left");
                assert_eq!(
                    s.s.found,
                    3 * u64::from(PAGE) + found,
                    "tokens found, a fault {fault}"
                );
                let _went = s.close();
            }
        },
    );
}

/// **A request that its stop token ended while its next row ran already leaves nothing there
/// either, if that row breaks**. Nobody hears it: it computes on the stop token. With a good token
/// there the pages stay.
#[test]
fn a_fault_behind_a_stop_token_leaves_nothing_in_the_cache() {
    alone(
        "a_fault_behind_a_stop_token_leaves_nothing_in_the_cache",
        || {
            let mut s = Serves::open(&ONE, Pages::Cached);
            let tokens = 20;
            for (c, breaks, found) in [(5, false, 3 * u64::from(PAGE)), (6, true, 0)] {
                let mut asked = three_pages(c, 30);
                let mut on = asked[0].last();
                for token in story::story(&asked[0].prompt, tokens) {
                    on = (token, on.1 + 1);
                }
                asked[0].stop = Some(u32::try_from(on.0).expect("a token"));
                let faults = if breaks {
                    Faults::from([on])
                } else {
                    Faults::new()
                };
                let before = s.s.found;
                let heard = s.all_served(&asked, &faults, false);
                let wrong = misheard(&asked, &faults, &heard);
                assert!(wrong.is_empty(), "the stop token ends it: {wrong:#?}");
                asked[0].stop = None;
                let heard = s.all_served(&asked, &Faults::new(), false);
                hear_all(&asked, &heard, [0], "behind the stop token");
                assert_eq!(
                    s.s.found - before,
                    found,
                    "tokens found behind a stop token, the row behind it a fault: {breaks}"
                );
            }
            let _went = s.close();
        },
    );
}

/// **Who comes in the very wait that brings a fault finds nothing of it**: the newcomer has the
/// same prompt, asks while the scheduler waits, and is let in with the next one. The pages are out
/// of the cache by the time it is looked up. Control: the same without the fault, where the
/// newcomer finds the three pages.
#[test]
fn who_comes_in_the_wait_that_brings_a_fault_finds_nothing_of_it() {
    alone(
        "who_comes_in_the_wait_that_brings_a_fault_finds_nothing_of_it",
        || {
            let tokens = 20;
            let breaks = |a: &Asked| {
                let mut on = a.last();
                for token in story::story(&a.prompt, tokens) {
                    on = (token, on.1 + 1);
                }
                Faults::from([on])
            };
            let fault_from = |s: &Serves| {
                s.s.batch_results
                    .iter()
                    .position(|js| js.iter().any(|j| j.ended == Some(EndWire::Fault)))
            };
            // One alone, let in the same way, says in which wait the fault comes: an iteration
            // waits for one record, and the one before the first record for none.
            let mut s = Serves::open(&ONE, Pages::Cached);
            let first = three_pages(1, 30);
            let _heard = s.hears_who_wait(&first, &breaks(&first[0]));
            let at = 1 + fault_from(&s).expect("a fault");
            let _went = s.close();
            for (c, breaks_there, found) in [(2, false, 3 * u64::from(PAGE)), (3, true, 0)] {
                let ([one], [mut two]) = (three_pages(c, 30), three_pages(c, 3));
                two.at = at;
                let faults = if breaks_there {
                    breaks(&one)
                } else {
                    Faults::new()
                };
                let mut s = Serves::open(&ONE, Pages::Cached);
                let asked = [one, two];
                let heard = s.hears_who_wait(&asked, &faults);
                hear_all(&asked, &heard, [1], "who came in the wait");
                assert_eq!(
                    heard[0].1,
                    Some(if breaks_there {
                        EndWire::Fault
                    } else {
                        EndWire::Done
                    })
                );
                assert_eq!(
                    fault_from(&s),
                    breaks_there.then_some(at - 1),
                    "the wait of turn {at} brings the fault"
                );
                assert_eq!(
                    s.s.found, found,
                    "tokens found by who came in the wait of turn {at}, a fault: {breaks_there}"
                );
                let _went = s.close();
            }
        },
    );
}

/// **A request that ends with its first token leaves its prompt to the next one**, though it is
/// gone when the scheduler could offer its pages.
#[test]
fn a_request_for_one_token_leaves_its_prompt_in_the_cache() {
    alone(
        "a_request_for_one_token_leaves_its_prompt_in_the_cache",
        || {
            let mut s = Serves::open(&ONE, Pages::Cached);
            let asked = three_pages(1, 1);
            for found in [0, 3 * u64::from(PAGE)] {
                let heard = s.all_served(&asked, &Faults::new(), false);
                hear_all(&asked, &heard, [0], "one token");
                assert_eq!(s.s.found, found);
            }
            let _went = s.close();
        },
    );
}

/// **A refused record ends the request that is why, and no other.** One session serves the four
/// scripts below, one after the other: a refusal that ended the server would end all that comes
/// after it.
#[test]
fn a_refused_record_ends_the_one_that_is_why() {
    alone("a_refused_record_ends_the_one_that_is_why", || {
        for pages in [Pages::OwnedByRequests, Pages::Cached] {
            let mut s = Serves::open(&ONE, pages);
            println!("{pages:?}: the one that is why");
            the_one_that_is_why(&mut s);
            println!("{pages:?}: one refusal");
            one_refusal_ends_nobody(&mut s);
            println!("{pages:?}: a newcomer");
            a_newcomer_ends_nobody_else(&mut s);
            println!("{pages:?}: a suspect without room");
            a_suspect_without_room_holds_nobody_back(&mut s);
            let _went = s.close();
        }
    });
}

/// **A token that the vocabulary has not ends its own request and no other**, whatever number it
/// is: one row of a record of five comes back with it, that client hears the tokens before it and a
/// fault, and the four beside it hear all their tokens. A record that ran on from such a token
/// would be refused as a whole, so the test says how many were.
#[test]
fn a_token_past_the_vocabulary_ends_its_own_request() {
    alone("a_token_past_the_vocabulary_ends_its_own_request", || {
        let past = i64::try_from(VOCAB).expect("a vocabulary");
        for pages in [Pages::OwnedByRequests, Pages::Cached] {
            let mut s = Serves::open(&ONE, pages);
            for (bad, token) in [
                (0, -1),
                (1, past),
                (2, past + 1),
                (3, i64::from(u32::MAX)),
                (4, i64::MAX),
            ] {
                let (asked, before) = (five(), s.s.refused.borrow().len());
                let from = asked[bad].last();
                let third = story::story(&asked[bad].prompt, 3)[2];
                let faults = Faults::from([(third, from.1 + 3)]);
                story::no_token_is(token);
                let heard = s.all_served(&asked, &faults, false);
                let refused = s.s.refused.borrow().len() - before;
                println!(
                    "{pages:?}, token {token} of request {bad}: {refused} records were refused"
                );
                assert_eq!(
                    (heard[bad].0.len(), heard[bad].1),
                    (3, Some(EndWire::Fault)),
                    "token {token}"
                );
                let wrong = misheard(&asked, &faults, &heard);
                assert!(wrong.is_empty(), "{pages:?}, token {token}: {wrong:#?}");
            }
            let _went = s.close();
        }
        story::no_token_is(-1);
    });
}

/// The session refuses each record that runs one of five requests, for whatever reason, and that
/// one hears that it was not served. The four beside it hear all their tokens.
fn the_one_that_is_why(s: &mut Serves) {
    let asked = five();
    for (bad, why) in [
        (0, CallRefusalWire::BadBinding),
        (2, CallRefusalWire::BadBinding),
        (4, CallRefusalWire::NotLive),
    ] {
        let heard = s.refused(&asked, |s, first| {
            s.refuses_each = Some((first + bad as u64, why))
        });
        let when = format!("{why:?} with {bad}");
        assert_eq!(
            heard[bad].1,
            Some(EndWire::Unserved),
            "{when}: {:?}",
            heard[bad]
        );
        hear_all(&asked, &heard, (0..5).filter(|i| *i != bad), &when);
    }
}

/// A record that is refused once, for no lasting reason, costs nobody anything: not five side by
/// side, and not one that is there alone.
fn one_refusal_ends_nobody(s: &mut Serves) {
    let asked = five();
    for (n, why) in [1, 5]
        .into_iter()
        .flat_map(|n| [(n, CallRefusalWire::BadBinding), (n, CallRefusalWire::Full)])
    {
        // The first record, which was picked with nothing on its way, and one that was ready before
        // the one in front of it was over.
        for after in [0, 7] {
            let heard = s.refused(&asked[..n], |s, _| {
                (s.refuses, s.refuses_after) = (Some(why), s.submitted_batches.len() + after);
            });
            hear_all(
                &asked,
                &heard,
                0..n,
                &format!("{why:?} once behind {after} records, {n} requests"),
            );
        }
    }
}

/// Nobody is ended for what a newcomer did: the record of three is refused once, and while two of
/// them are still suspected one comes with whom each record is refused. It alone is ended.
fn a_newcomer_ends_nobody_else(s: &mut Serves) {
    let mut asked = five();
    asked.truncate(4);
    asked[3].at = 1;
    let heard = s.refused(&asked, |s, first| {
        s.refuses = Some(CallRefusalWire::BadBinding);
        s.refuses_each = Some((first + 3, CallRefusalWire::BadBinding));
    });
    assert_eq!(heard[3].1, Some(EndWire::Unserved), "{:?}", heard[3]);
    hear_all(&asked, &heard, 0..3, "beside a newcomer");
}

/// A suspect that cannot go holds nobody back: the record of three is refused once, the first of
/// them goes alone, and from then on the client of the second has no room for a token. The third, a
/// suspect too, hears all its tokens, and so does the first.
fn a_suspect_without_room_holds_nobody_back(s: &mut Serves) {
    let mut asked = five();
    asked.truncate(3);
    asked[1].every = NEVER;
    let heard = s.refused(&asked, |s, first| {
        s.refuses = Some(CallRefusalWire::BadBinding);
        s.full = Some((first + 1, s.submitted_batches.len()));
    });
    hear_all(&asked, &heard, [0, 2], "beside one without room");
}
