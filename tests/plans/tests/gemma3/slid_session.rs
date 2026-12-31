//! **The two stores of the tiny Gemma 3 in the engine's own session on the CPU backend**
//! ([`crate::session::opened`]): the one with a sliding window gives old pages back, and the pages
//! that a request holds there are counted. The words are those that the published code says. And
//! faults in what verified startup is told of the stores.
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_session::{Client, Live, Store};
use crate::session::{admit, all, heard, opened};
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_test_plans::gemma3::{PAGES, PAGE_ROWS};
use coral_test_plans::made_up::Kernels;

/// The steps that a windowed layer reads, the row's own among them.
const STEPS: u32 = 3;
/// The most rows that one record takes, and the rows of a page, as the counts below use them.
const MOST: u32 = 8;
const CELLS: u32 = PAGE_ROWS as u32;
/// The pages of the sliding-window store that a request holds at the most, once its record has
/// finished: those of `STEPS - 1` older steps wherever they start, and the page that its next step
/// opens.
const HELD: u32 = (STEPS - 1).div_ceil(CELLS) + 2;
/// The pages that one record's own steps take beside those, once for all requests of it.
const ONCE: u32 = MOST.div_ceil(CELLS);

type Session<'a> = Live<'a, LmLibrary<Kernels>, LmRule>;

/// [`opened`] over [`PAGES`] pages and `few` behind the window.
fn tiny(few: u32, run: impl FnOnce(Session<'_>)) {
    opened([PAGES, few.into()], |_| (), |_| (), run);
}

/// Each request alone, its prompt by 8 and by 3 tokens a record: the published tokens. Behind the
/// window it never holds more than [`HELD`] pages and those of one record, though the longest fills
/// 13 pages of the other store; and both stores are empty after it.
#[test]
fn a_request_hears_the_published_tokens_and_holds_a_windows_pages() {
    for n in [8, 3] {
        tiny(PAGES as u32, |mut live| {
            for (p, at) in all().iter().enumerate() {
                let mut alone = [admit(&mut live, at)];
                live.held = vec![(0, 0); 2];
                live.whole(&mut alone, n)
                    .unwrap_or_else(|e| panic!("prompt {p}, {n} a record: {e}"));
                assert_eq!(
                    heard(&mut alone),
                    [(at.tokens.clone(), true)],
                    "prompt {p}, {n} a record"
                );
                let rows = at.prompt.len() + at.tokens.len() - 1;
                let [(0, window), (0, full)] = live.held[..] else {
                    panic!("pages are still out: {:?}", live.held)
                };
                assert_eq!(
                    full,
                    rows.div_ceil(CELLS as usize),
                    "prompt {p}: every page of the store that keeps all"
                );
                assert!(
                    window <= (HELD + ONCE) as usize,
                    "prompt {p}: {window} pages behind a window of {STEPS}"
                );
            }
            live.close();
        });
    }
}

/// **A store of one window's pages**: the longest prompt, which fills 13 pages of the other store,
/// runs to its published tokens. In a store with fewer pages than a window takes it finds none
/// left, and says no wrong token: it has those for one step a record, which is all that verified
/// startup asks, and not for a piece of the prompt.
#[test]
fn the_longest_prompt_fits_a_store_of_one_window() {
    let run = |pages: u32| {
        let mut out = None;
        tiny(pages, |mut live| {
            let at = &all()[5];
            let mut alone = [admit(&mut live, at)];
            let ran = live.whole(&mut alone, MOST);
            out = Some((ran, heard(&mut alone), at.tokens.clone()));
        });
        out.expect("a run")
    };
    let (ran, heard, tokens) = run(HELD + ONCE);
    assert_eq!((ran, heard), (Ok(()), vec![(tokens, true)]));
    let (short, heard, tokens) = run(ONCE);
    assert!(
        short.as_ref().is_err_and(|e| e.ends_with(" is free")),
        "not for want of a page: {short:?}"
    );
    assert!(tokens.starts_with(&heard[0].0) && !heard[0].1, "{heard:?}");
}

/// **A store that lets old pages go and has too few of them for one window does not open**, where
/// verified startup is told of it.
#[test]
#[should_panic(expected = "store 0 has too few pages for 3 steps: One")]
fn a_store_with_too_few_pages_for_a_window_does_not_open() {
    tiny(1, |live| live.close());
}

/// A store of just the pages that three requests may hold: they run side by side to their published
/// tokens, none is refused a page. The table has rows for more, which is no fault: who gives the
/// request slots lets them wait.
#[test]
fn three_requests_run_in_a_store_of_three_windows() {
    let room = 3 * HELD + ONCE;
    tiny(room, |mut live| {
        let all = all();
        let mut cs = [0, 3, 5].map(|p| admit(&mut live, &all[p]));
        live.whole(&mut cs, 2).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            heard(&mut cs),
            [0, 3, 5].map(|p| (all[p].tokens.clone(), true))
        );
        assert!(
            live.held[0].1 <= room as usize && live.held[0].1 < live.held[1].1,
            "{:?}",
            live.held
        );
        live.close();
    });
}

/// **Pages come from both stores or from none**: where the one with a sliding window has fewer than
/// are needed at least, the other gives none either; and where it has fewer than are wanted, each
/// gives as many as it has.
#[test]
fn pages_come_from_both_stores_or_from_none() {
    tiny(HELD + ONCE, |mut live| {
        let mut c: Client = admit(&mut live, &all()[0]);
        let free = live.spare();
        let small = *free.iter().min().expect("two stores");
        assert!(
            free.len() == 2 && small < *free.iter().max().expect("two stores"),
            "{free:?}"
        );
        assert_eq!(
            live.asks_pages(&mut c, (small as u32 + 1, small as u32 + 3)),
            0,
            "more than the small store has"
        );
        assert_eq!(live.spare(), free, "a refusal took a page");
        assert_eq!(live.asks_pages(&mut c, (1, small as u32 + 3)), small as u32);
        assert_eq!(
            live.spare(),
            free.iter().map(|n| n - small).collect::<Vec<_>>()
        );
        live.cancel(&mut c).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(live.spare(), free, "its pages came back");
        live.close();
    });
}

/// Pages that the first prompt with its answer does not fit into: 14 rows, 4 a page.
const SHORT: u64 = 3;

/// The store that keeps every page bounds the length of a request: one that does not fit is refused
/// before it runs.
#[test]
#[should_panic(expected = "the request was refused")]
fn a_request_that_the_store_of_all_pages_cannot_keep_is_refused_before_it_runs() {
    opened(
        [SHORT, PAGES],
        |_| (),
        |_| (),
        |mut live| drop(admit(&mut live, &all()[0])),
    );
}

/// The store that keeps every page has [`SHORT`] of them and is said to let old ones go after the
/// last step, and the graph reads it back to the first one.
fn wrongly(told: bool, run: impl FnOnce(Session<'_>)) {
    let say = |stores: &mut [Store]| {
        stores.iter_mut().for_each(|s| s.told = told);
        stores
            .iter_mut()
            .find(|s| s.pages == SHORT)
            .expect("the store of all pages")
            .back = Some(1);
    };
    opened([SHORT, PAGES], |_| (), say, run);
}

/// **Planted: that store is said to let old pages go, and it does not.** Told so, the session does
/// not open.
#[test]
#[should_panic(expected = "keeps 1 steps, and the graph reads None")]
fn a_store_wrongly_said_to_let_pages_go_does_not_open() {
    wrongly(true, |live| live.close());
}

/// The same where verified startup is not told: the request gets in, says the published tokens as
/// far as its pages go, and is then refused a page. It never says another token, and its client is
/// not told that the answer is whole.
#[test]
fn a_store_wrongly_said_to_let_pages_go_cuts_the_answer_short() {
    wrongly(false, |mut live| {
        let at = &all()[0];
        let mut alone = [admit(&mut live, at)];
        let ran = live.whole(&mut alone, 8);
        assert!(
            ran.as_ref().is_err_and(|e| e.ends_with(" is free")),
            "{ran:?}"
        );
        let (tokens, whole) = alone[0].heard();
        assert!(
            !tokens.is_empty()
                && tokens.len() < at.tokens.len()
                && at.tokens.starts_with(&tokens)
                && !whole,
            "{tokens:?}"
        );
        live.cancel(&mut alone[0]).unwrap_or_else(|e| panic!("{e}"));
        live.close();
    });
}

/// Planted: two stores of as many pages whose tables are exchanged. No count tells them apart, so
/// verified startup has to say that a cache's pages are looked up in the other store's table.
#[test]
#[should_panic(expected = "CacheTable")]
fn two_equal_stores_with_their_tables_exchanged_do_not_open() {
    let exchange = |s: &mut [Store]| {
        let (a, b) = s.split_at_mut(1);
        std::mem::swap(&mut a[0].table, &mut b[0].table);
    };
    opened([PAGES, PAGES], |_| (), exchange, |live| live.close());
}
