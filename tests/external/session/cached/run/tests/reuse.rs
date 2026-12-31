//! What a session with `coral_std::policies::RadixCache` reuses, and that its tokens are those of a
//! session without it and of a plain loop. Test runs, not verified.
#![allow(clippy::expect_used, clippy::panic, reason = "a test fails loudly")]
use external_session_cached_run::When::{AfterTheEndOf, AfterTokens, AtOnce};
use external_session_cached_run::{run, Ran, When};
use external_session_run::kernels::Kernel;
use external_session_run::with_pages::by_a_plain_loop;
use external_session_run::{opens_with_pages, Ask, PAGE};

/// The tokens of an answer.
const MOST: u32 = 7;

fn ask(when: When, prompt: &[u32]) -> (When, Ask) {
    let ask = Ask {
        prompt: prompt.to_vec(),
        most: MOST,
    };
    (when, ask)
}

/// The answers by a plain loop, which a session under `NoReuse` has to give too.
fn without_the_cache(asked: &[(When, Ask)]) -> Vec<Vec<u32>> {
    let asked: Vec<Ask> = asked.iter().map(|(_, a)| a.clone()).collect();
    let none = external_session_run::run(opens_with_pages(), Kernel::Lookup.work(), &asked);
    let none = none.unwrap_or_else(|e| panic!("no session: {:?}", e.why));
    let alone = |a: &Ask| by_a_plain_loop(&a.prompt, a.most as usize);
    assert_eq!(none, asked.iter().map(alone).collect::<Vec<_>>());
    none
}

/// Holds `ran` against the answers to `asked`, and against how many tokens have to be reused.
fn judge(ran: &Ran, asked: &[(When, Ask)], reused: u64) -> Result<(), String> {
    println!("{ran:?}");
    if ran.reused != reused {
        return Err(format!("{} tokens reused, not {reused}", ran.reused));
    }
    if ran.answers != without_the_cache(asked) {
        return Err("other tokens than without the cache".to_string());
    }
    Ok(())
}

/// Two requests that begin with the same two pages. The second comes while the first still runs.
fn one_beginning() -> [(When, Ask); 2] {
    [
        ask(AtOnce, &[1, 2, 3, 4, 5, 6, 7, 8, 9]),
        ask(AfterTokens(0, 1), &[1, 2, 3, 4, 5, 6, 7, 8, 11, 10]),
    ]
}

/// Two requests whose first pages differ. Their second pages have the same tokens, which is not
/// enough: what follows depends on the whole text.
fn two_beginnings() -> [(When, Ask); 2] {
    [
        ask(AtOnce, &[1, 2, 3, 4, 5, 6, 7, 8, 9]),
        ask(AfterTokens(0, 1), &[6, 5, 5, 5, 5, 6, 7, 8, 10]),
    ]
}

#[test]
fn a_shared_beginning_is_reused() {
    let asked = one_beginning();
    assert_eq!(judge(&run(&asked, true), &asked, 2 * PAGE), Ok(()));
}

#[test]
fn another_beginning_is_not() {
    let asked = two_beginnings();
    assert_eq!(judge(&run(&asked, true), &asked, 0), Ok(()));
}

/// Of a beginning of six tokens only the one whole page is reused, by the second request while the
/// first runs and by the third after the first has ended.
#[test]
fn whole_pages_alone_are_reused_and_outlive_their_request() {
    let asked = [
        ask(AtOnce, &[1, 2, 3, 4, 5, 6, 7, 8, 9]),
        ask(AfterTokens(0, 1), &[1, 2, 3, 4, 5, 6, 10, 11, 12]),
        ask(AfterTheEndOf(0), &[1, 2, 3, 4, 5, 6, 13, 14, 15]),
    ];
    assert_eq!(judge(&run(&asked, true), &asked, 2 * PAGE), Ok(()));
}

/// **A planted fault for the first test**: the scheduler is not told of the cache. The tokens are
/// right, and the count shows it.
#[test]
fn a_server_that_does_not_look_for_beginnings_is_caught() {
    let asked = one_beginning();
    let ran = run(&asked, false);
    assert_eq!(ran.answers, without_the_cache(&asked));
    let said = judge(&ran, &asked, 2 * PAGE);
    assert_eq!(said, Err("0 tokens reused, not 8".to_string()));
}

/// **A planted fault for the second test**: the second request is taken to begin as the first one
/// does, which is what a cache would do that mistook one text for another. The count shows it, and
/// so do the tokens.
#[test]
fn a_beginning_taken_for_another_is_caught() {
    let asked = two_beginnings();
    let mut mistaken = asked.clone();
    let page = PAGE as usize;
    mistaken[1].1.prompt[..page].copy_from_slice(&asked[0].1.prompt[..page]);
    let ran = run(&mistaken, true);
    let said = judge(&ran, &asked, 0);
    assert_eq!(said, Err("8 tokens reused, not 0".to_string()));
    let said = judge(&ran, &asked, 2 * PAGE);
    assert_eq!(said, Err("other tokens than without the cache".to_string()));
}
