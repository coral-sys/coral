//! **The tokens behind a state that another request left**: the tiny Qwen3.6 in the engine's own
//! session on the CPU backend, whose kernels compute. A request's state stays for others at the
//! last whole page of its prompt, and later ones with the same prompt go on from it.
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_session::prefix::Sharer;
use crate::session::{admit, cases, right, tiny as opened, tiny_with, Case, Session};
use coral_test_plans::qwen36::PAGE_ROWS;

/// The session with a prefix cache.
fn tiny(run: impl FnOnce(Session<'_>)) {
    opened(|live| run(live.with_a_cache()));
}

fn ok<T>(what: &str, r: Result<T, String>) -> T {
    r.unwrap_or_else(|e| panic!("{what}: {e}"))
}

/// The longest prompt, and the row where its last whole page short of the prompt's end ends.
fn long() -> (Case, u32) {
    let case = cases()
        .into_iter()
        .max_by_key(|(prompt, _)| prompt.len())
        .expect("a prompt");
    let end = (case.0.len() as u32 - 1) / PAGE_ROWS as u32 * PAGE_ROWS as u32;
    assert!(end >= 2 * PAGE_ROWS as u32);
    (case, end)
}

/// The first request runs its prompt up to row `end`, where its state stays if `holds`. It offers
/// its pages to the cache and runs to its end. If `breaks`, one of its later outputs is said to be
/// a fault before that.
fn first(live: &mut Session<'_>, case: &Case, end: u32, holds: bool, breaks: bool) {
    let client = admit(live, case);
    let mut s = ok("the first match", live.after_the_cache(client));
    assert_eq!(s.found, 0, "the cache is empty");
    for _ in 1..end {
        ok("its prompt", live.step(&mut s, 1));
    }
    let last = if holds {
        live.step_and_hold(&mut s, 1)
    } else {
        live.step(&mut s, 1)
    };
    ok("the record that ends with the page", last);
    ok("the record behind the state", live.step(&mut s, 1));
    assert!(live.offer() > 0, "its pages stayed out");
    if breaks {
        ok("the withdrawal", live.invalidate(&s));
    }
    ok("its last words", live.run(&mut s, 1));
    assert_eq!(
        s.client.heard(),
        right(case),
        "it goes on from the state that it left"
    );
}

fn next(live: &mut Session<'_>, case: &Case) -> Sharer {
    let client = admit(live, case);
    ok("a match", live.after_the_cache(client))
}

/// **Two later requests go on from one state, side by side, and say the published tokens**, though
/// the request that left it is gone, and a third one after them. Each writes its own state beside
/// it.
#[test]
fn requests_behind_a_state_say_the_published_tokens() {
    let (case, end) = long();
    tiny(|mut live| {
        first(&mut live, &case, end, true, false);
        let mut two = [next(&mut live, &case), next(&mut live, &case)];
        while two.iter().any(|s| !s.client.over) {
            for s in two.iter_mut().filter(|s| !s.client.over) {
                assert_eq!(s.found, end);
                ok("behind the state", live.step(s, 1));
            }
        }
        for mut s in two {
            assert_eq!(s.client.heard(), right(&case));
        }
        let mut third = next(&mut live, &case);
        assert_eq!(third.found, end);
        ok("behind the state once more", live.run(&mut third, 1));
        assert_eq!(third.client.heard(), right(&case));
        ok("the pages", live.nothing_is_lost());
        live.close();
    });
}

/// **A chat of two turns**: the second turn's prompt is the first one's with the tokens that it was
/// told, so it goes on from the state that the first turn left and says the rest of the published
/// tokens. The same turn without the cache says them too, and runs its whole prompt for them.
#[test]
fn the_second_turn_of_a_chat_goes_on_from_the_first_ones_state() {
    let (case, end) = long();
    let told = case.1.len() / 2;
    let turn: Case = (
        [&case.0[..], &case.1[..told]].concat(),
        case.1[told..].to_vec(),
    );
    assert!(told > 0 && turn.1.len() > 1);
    let mut records = vec![];
    for keeps in [true, false] {
        tiny(|mut live| {
            first(&mut live, &case, end, keeps, false);
            let mut s = next(&mut live, &turn);
            assert_eq!(s.found, if keeps { end } else { 0 });
            let mut n = 0;
            while !s.client.over {
                ok("the second turn", live.step(&mut s, 1));
                n += 1;
            }
            assert_eq!(s.client.heard(), right(&turn), "found {}", s.found);
            records.push(n);
            live.close();
        });
    }
    println!(
        "the second turn, a prompt of {} words: {} records behind the state, {} without",
        turn.0.len(),
        records[0],
        records[1]
    );
    assert_eq!(
        records[1] - records[0],
        end,
        "the prompt up to the state did not run again"
    );
}

/// **After a fault nobody goes on from the state**: a server that sees one in an output takes what
/// the request read and put in out of the cache. A match comes from the cache's pages alone, so the
/// state after them is found by nobody, and the next turn starts at its first token. Control:
/// without the withdrawal it is found.
#[test]
fn a_state_after_a_fault_is_found_by_nobody() {
    let (case, end) = long();
    for withdrawn in [true, false] {
        tiny(|mut live| {
            first(&mut live, &case, end, true, withdrawn);
            let mut s = next(&mut live, &case);
            assert_eq!(s.found, if withdrawn { 0 } else { end });
            ok("the next turn", live.run(&mut s, 1));
            assert_eq!(s.client.heard(), right(&case));
            ok("the pages", live.nothing_is_lost());
            live.close();
        });
    }
}

/// **A chat that was cut goes on from the state on its way**, and says the tokens that it says
/// without one: the prompt left a state at each of its last two whole pages, and the later question
/// is the same prompt but for the end of the last page. With the last state alone kept, that
/// question finds nothing and runs whole.
#[test]
fn a_chat_that_was_cut_goes_on_from_the_state_on_its_way() {
    let ((prompt, tokens), end) = long();
    let page = PAGE_ROWS as u32;
    let cut: Case = (
        [&prompt[..end as usize - 2], &prompt[..4]].concat(),
        tokens.clone(),
    );
    let mut heard = vec![];
    for each in [0, page] {
        opened(|live| {
            let mut live = live.with_states_each(each);
            let client = admit(&mut live, &(prompt.clone(), tokens.clone()));
            let mut s = ok("the first match", live.after_the_cache(client));
            for at in 1..=end {
                let stays = at == end - page || at == end;
                ok(
                    "its prompt",
                    if stays {
                        live.step_and_hold(&mut s, 1)
                    } else {
                        live.step(&mut s, 1)
                    },
                );
            }
            ok("the record behind them", live.step(&mut s, 1));
            assert!(live.offer() > 0, "its pages stayed out");
            ok("its last words", live.run(&mut s, 1));
            assert_eq!(s.client.heard(), right(&(prompt.clone(), tokens.clone())));
            let mut s = next(&mut live, &cut);
            assert_eq!(s.found, if each == 0 { 0 } else { end - page });
            ok("the chat that was cut", live.run(&mut s, 1));
            heard.push(s.client.heard());
            ok("the pages", live.nothing_is_lost());
            live.close();
        });
    }
    assert_eq!(heard[0], heard[1], "behind the state it says other words");
}

/// **The length of a stretch decides whether the state that a turn began after stays on the way**
/// once the turn leaves a later one: whoever comes with the first turn's tokens again finds it or
/// not. The chat's next turn finds the later state in any case.
#[test]
fn the_state_that_a_turn_began_after_goes_or_stays_on_the_way() {
    let ((prompt, tokens), end) = long();
    let page = PAGE_ROWS as u32;
    let short: Case = (prompt[..page as usize + 2].to_vec(), tokens.clone());
    for (each, stays) in [(0, 0), (page, page), (100 * page, 0)] {
        opened(|live| {
            let mut live = live.with_states_each(each);
            for (case, at) in [(&short, page), (&(prompt.clone(), tokens.clone()), end)] {
                let mut s = next(&mut live, case);
                assert_eq!(s.found, if at == page { 0 } else { page }, "each {each}");
                for _ in s.found + 1..at {
                    ok("its prompt", live.step(&mut s, 1));
                }
                ok("the end of its last page", live.step_and_hold(&mut s, 1));
                ok("the record behind it", live.step(&mut s, 1));
                assert!(live.offer() > 0, "its pages stayed out");
                ok("it leaves", live.cancel(&mut s.client));
            }
            for (case, found) in [(&short, stays), (&(prompt.clone(), tokens.clone()), end)] {
                let mut c = admit(&mut live, case);
                assert_eq!(
                    live.found(&c),
                    found,
                    "each {each}, a prompt of {} words",
                    case.0.len()
                );
                ok("it leaves", live.cancel(&mut c));
            }
            live.close();
        });
    }
}

/// The smallest store of states that the plans take: a unit for each of their 32 requests, and one
/// that is nobody's.
const UNITS: u64 = 33;
/// As chat after chat leaves a state, this many stay: a chat holds a unit itself while it leaves
/// its state, and one unit stays free for whoever gets a request slot next.
const MOST: u32 = 30;

/// Chat `i`: a page of its own, and little more.
fn chat(i: u32) -> Case {
    // Its first two tokens say which it is: the tiny model has 32 tokens.
    (
        [i % 32, i / 32]
            .into_iter()
            .chain([3; PAGE_ROWS as usize])
            .collect(),
        vec![0; 2],
    )
}

/// Chat `i` runs its page, leaves its state there and goes.
fn chat_leaves(live: &mut Session<'_>, i: u32) {
    let client = admit(live, &chat(i));
    let mut s = ok("a match", live.after_the_cache(client));
    for _ in 1..PAGE_ROWS {
        ok("its prompt", live.step(&mut s, 1));
    }
    ok("the end of its page", live.step_and_hold(&mut s, 1));
    ok("the record behind it", live.step(&mut s, 1));
    assert!(live.offer() > 0, "its page stayed out");
    ok("it leaves", live.cancel(&mut s.client));
}

/// Those of the first `n` chats whose state is there, asked by one who comes with the same tokens
/// and leaves again.
fn there(live: &mut Session<'_>, n: u32) -> Vec<u32> {
    let has = |i: &u32| {
        let mut c = admit(live, &chat(*i));
        let found = live.found(&c);
        ok("it leaves", live.cancel(&mut c));
        found == PAGE_ROWS as u32
    };
    (0..n).filter(has).collect()
}

/// **On a full store several places are made at once, and the states used longest ago go for
/// them.** Asked again nobody goes, for the places are still there.
#[test]
fn several_places_at_once_take_the_oldest_states() {
    tiny_with(UNITS, |live| {
        let mut live = live.with_a_cache();
        (0..MOST + 3).for_each(|i| chat_leaves(&mut live, i));
        assert_eq!(
            there(&mut live, MOST + 3),
            (3..MOST + 3).collect::<Vec<_>>()
        );
        // The last chat's own unit is one of them.
        for _ in 0..2 {
            assert_eq!(live.places(4), 4);
            assert_eq!(
                there(&mut live, MOST + 3),
                (6..MOST + 3).collect::<Vec<_>>()
            );
        }
        live.close();
    });
}

/// **On a full store a state on the way gives its place first**, though it was left last, and then
/// the last state that was used longest ago.
#[test]
fn two_places_take_a_state_on_the_way_and_then_the_oldest() {
    let page = PAGE_ROWS as u32;
    tiny_with(UNITS, |live| {
        let mut live = live.with_states_each(page);
        (0..MOST - 2).for_each(|i| chat_leaves(&mut live, i));
        // A prompt of two pages leaves a state at the end of each, the first of them on its way.
        let two: Case = (
            (0..2 * page + 2)
                .map(|k| if k < page { 31 } else { 30 })
                .collect(),
            vec![0; 2],
        );
        let cut: Case = (
            [[31; PAGE_ROWS as usize], [29; PAGE_ROWS as usize]].concat(),
            vec![0; 2],
        );
        let mut s = next(&mut live, &two);
        for at in 1..=2 * page {
            ok(
                "its prompt",
                if at % page == 0 {
                    live.step_and_hold(&mut s, 1)
                } else {
                    live.step(&mut s, 1)
                },
            );
        }
        ok("the record behind them", live.step(&mut s, 1));
        assert!(live.offer() > 0, "its pages stayed out");
        ok("it leaves", live.cancel(&mut s.client));
        let found = |live: &mut Session<'_>, case: &Case| {
            let mut c = admit(live, case);
            let found = live.found(&c);
            ok("it leaves", live.cancel(&mut c));
            found
        };
        // Whoever asks counts as a use, so the chat of two pages asks last: it is the youngest.
        assert_eq!(there(&mut live, MOST - 2).len(), MOST as usize - 2);
        assert_eq!(found(&mut live, &two), 2 * page);
        // One place is there, one more takes the state on the way, and the third the oldest chat's.
        assert_eq!(live.places_for_both(1, 1), 2);
        assert_eq!(
            (found(&mut live, &cut), there(&mut live, MOST - 2).len()),
            (0, MOST as usize - 2)
        );
        assert_eq!(found(&mut live, &two), 2 * page);
        assert_eq!(live.places_for_both(3, 0), 3);
        assert_eq!(found(&mut live, &two), 2 * page);
        assert_eq!(
            there(&mut live, MOST - 2),
            (1..MOST - 2).collect::<Vec<_>>()
        );
        live.close();
    });
}

/// **No chat's last state goes for one on the way**: on a full store there is no place for that
/// one. For a last state there is, the oldest one's.
#[test]
fn a_state_on_the_way_takes_no_last_ones_place() {
    tiny_with(UNITS, |live| {
        let mut live = live.with_states_each(PAGE_ROWS as u32);
        (0..MOST).for_each(|i| chat_leaves(&mut live, i));
        // The one unit that is free beside the next one's.
        assert_eq!(live.places_on_the_way(1), 1);
        let mut c = admit(&mut live, &chat(MOST + 5));
        assert_eq!(live.asks_pages(&mut c, (1, 1)), 1);
        assert_eq!(live.places_on_the_way(1), 0);
        assert_eq!(
            there(&mut live, MOST),
            (0..MOST).collect::<Vec<_>>(),
            "a chat lost its last state"
        );
        assert_eq!(live.places(1), 1);
        assert_eq!(there(&mut live, MOST), (1..MOST).collect::<Vec<_>>());
        ok("it leaves", live.cancel(&mut c));
        live.close();
    });
}

/// **A request that is refused a page costs nobody a state**, though without one it would find no
/// unit for its own. Once it has the page, the oldest state goes for it, and that one alone.
#[test]
fn a_refused_page_costs_no_state() {
    tiny_with(UNITS, |live| {
        let mut live = live.with_a_cache();
        (0..MOST).for_each(|i| chat_leaves(&mut live, i));
        // The first two have the units that are free, and the third one finds none.
        let mut three = [5, 6, 7].map(|i| admit(&mut live, &chat(MOST + i)));
        for (c, first) in three.iter_mut().zip([0, 0, 1]) {
            let none = live.spare()[0] as u32 + 1;
            assert_eq!(live.asks_pages(c, (none, none)), 0, "there are not so many");
            assert_eq!(
                there(&mut live, MOST),
                (0..MOST).collect::<Vec<_>>(),
                "a refusal took a state"
            );
            assert_eq!(live.asks_pages(c, (1, 1)), 1);
            assert_eq!(there(&mut live, MOST), (first..MOST).collect::<Vec<_>>());
        }
        for c in &mut three {
            ok("it leaves", live.cancel(c));
        }
        live.close();
    });
}

/// Control: **without a state that stays the pages alone help nobody**. The same request finds
/// nothing, runs its whole prompt and says its tokens.
#[test]
fn pages_without_a_state_are_not_found() {
    let (case, end) = long();
    tiny(|mut live| {
        first(&mut live, &case, end, false, false);
        let mut s = next(&mut live, &case);
        assert_eq!(s.found, 0);
        ok("from the start", live.run(&mut s, 1));
        assert_eq!(s.client.heard(), right(&case));
        live.close();
    });
}

/// **A step that left the cache stays for the request that stands on it, and for it alone.** A
/// later request begins after the kept state and has run nothing when all pages before it leave the
/// cache. The steps at the ends of the other pages go at once; its own goes when its first record
/// went, and it says the published tokens. Nothing waits after the last request.
#[test]
fn a_step_that_left_the_cache_waits_for_who_stands_on_it() {
    let (case, end) = long();
    tiny(|mut live| {
        first(&mut live, &case, end, true, false);
        let mut s = next(&mut live, &case);
        assert_eq!((s.found, live.late()), (end, 0));
        ok("the withdrawal", live.invalidate(&s));
        let left = live.late();
        assert!(
            left > (end / PAGE_ROWS as u32) as usize,
            "{left} steps: those of its pages, and of the pages behind them"
        );
        let _none = live.offer();
        assert_eq!(live.late(), 1, "the step that it goes on from");
        ok("its first record", live.step(&mut s, 1));
        let _none = live.offer();
        assert_eq!(live.late(), 0, "it stands on a step of its own");
        ok("its last words", live.run(&mut s, 1));
        assert_eq!(s.client.heard(), right(&case));
        ok("the pages", live.nothing_is_lost());
        let _none = live.offer();
        assert_eq!(live.late(), 0, "nobody is there");
        live.close();
    });
}
