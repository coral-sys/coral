//! **No request of a step writes a page that another request of the step lists**
//! (`written_pages_exclusive` in `coral_runtime_session_tables::cell_log`), held against every step
//! of the engine's own session with the tiny model on the CPU backend, with one step under way and
//! with two.
//!
//! The session proves this of each launch and compares no pages while it runs: a launch is given
//! request slots, never pages. So the watcher here reads the session's own lists right before each
//! launch. That it can see an overlap is shown twice: on lists made up here, and by the same tests
//! on a pool that gives one page twice (the planted fault `mut-page-given-twice`), where each of
//! them has to end with the rule's name.
//!
//! **A test run, not verified.**
use crate::cpu_session::prefix::{written_pages_exclusive, Listed, Watched};
use crate::fed_chats::{as_is, asked, fed};
use crate::reference::greedy;
use coral_test_plans::tiny::paged::PAGE_ROWS;
use coral_test_plans::tiny::CLIENTS;

/// 13 tokens: three whole pages and one token.
const PROMPT: usize = 3;
/// The length of each answer.
const ANSWER: usize = 6;

/// A row of a step: its pages, how many positions it had, and how many it writes.
fn row(list: &[u32], old: u32, new: u32) -> Listed {
    Listed {
        list: list.to_vec(),
        old,
        new,
    }
}

/// **A writes into a page that stands in the list of B**: refused by the rule's name. The same step
/// without the overlap is taken, also where both list a page that both only read.
#[test]
fn an_overlap_is_refused_and_the_same_step_without_it_is_taken() {
    let ask = |rows: &[Listed]| written_pages_exclusive(rows, 4);
    let a = row(&[5], 3, 1);
    assert_eq!(
        ask(&[a.clone(), row(&[5, 7], 4, 1)]),
        Err("written_pages_exclusive: row 0 writes page 5, which row 1 lists".into())
    );
    assert_eq!(ask(&[a, row(&[6, 7], 4, 1)]), Ok((2, 0)));
    assert_eq!(ask(&[row(&[5, 8], 4, 1), row(&[5, 7], 4, 1)]), Ok((2, 1)));
    assert_eq!(
        ask(&[row(&[5, 5], 4, 1), row(&[6, 7], 4, 1)]),
        Err("written_pages_exclusive: row 0 lists a page twice".into())
    );
}

/// Two requests with one prompt go together, with up to `depth` steps under way, and then two more
/// behind what the first two left in the cache. What the watcher saw of each pair.
fn two_pairs(depth: usize, late: bool) -> [Watched; 2] {
    let mut saw = [Watched::default(); 2];
    fed(depth, |mut live| {
        let mut text = CLIENTS[PROMPT].prompt.to_vec();
        for (pair, saw) in saw.iter_mut().enumerate() {
            let (a, b) = (
                asked(&mut live, &text, ANSWER, &[]),
                asked(&mut live, &text, ANSWER, &[]),
            );
            assert_eq!(a.found, b.found);
            assert_eq!(a.found > 0, pair > 0, "only the second pair finds pages");
            let mut both = [a.client, b.client];
            *saw = live
                .run_watched(&mut both, PAGE_ROWS as u32, depth, late)
                .unwrap_or_else(|e| panic!("{e}"));
            let want = greedy(&text, ANSWER, &as_is);
            for one in &mut both {
                assert_eq!(one.heard(), (want.clone(), true));
            }
            text.extend(want.into_iter().chain([9, 4]));
        }
        live.nothing_is_lost().expect("every page is there again");
        live.close();
    });
    saw
}

/// Both read pages of the cache and write only into their own.
fn right(saw: [Watched; 2], under_way: bool) {
    println!("watched: {saw:?}");
    let [first, second] = saw;
    assert_eq!(first.shared, 0, "the first two find nothing: {first:?}");
    assert!(second.shared > 0, "the others share pages: {second:?}");
    for one in saw {
        assert!(one.written > one.steps, "{one:?}");
        assert_eq!(one.under_way > 0, under_way, "{one:?}");
    }
}

#[test]
fn no_row_writes_a_page_of_another_with_one_step_under_way() {
    right(two_pairs(1, false), false);
}

#[test]
fn no_row_writes_a_page_of_another_with_two_steps_under_way() {
    right(two_pairs(2, false), true);
}

/// The second request comes while a step of the first is under way.
#[test]
fn no_row_writes_a_page_of_one_whose_step_is_still_under_way() {
    right(two_pairs(2, true), true);
}
