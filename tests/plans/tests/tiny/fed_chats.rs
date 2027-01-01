//! **A chat finds its own answers in the prefix cache with two records under way.** The second
//! record takes its token from the first on the device, before the host has read it. Once the host
//! has read it the step's text is known and its page goes to the cache, so a later turn finds as
//! much of an answer as with one record under way.
//!
//! The tiny language model with a feed edge, in the engine's own session on the CPU backend. The
//! tokens are compared with the separate program of [`crate::reference`].
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_open::no_numbers_for;
use crate::cpu_session::prefix::Sharer;
use crate::cpu_session::{with_records_under_way, Live, Small, Store, REQUEST_SLOTS};
use crate::reference::greedy;
use coral_plan_verifier::model_wire::model_of;
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_test_plans::made_up::Kernels;
use coral_test_plans::tiny::paged::{build_fed, state_ranges, PAGES, PAGE_ROWS};
use coral_test_plans::tiny::{weights, StoredTensor, CLIENTS};

pub(crate) type Session<'a> = Live<'a, LmLibrary<Kernels>, LmRule>;

/// The first prompt: 13 tokens, three whole pages and one token.
const PROMPT: usize = 3;
/// How many tokens the three turns' answers have. The rows of the first two end at the end of a
/// page: an answer's last token is given and not taken in.
const ANSWERS: [usize; 3] = [4, 6, 5];
/// What the user says after each answer.
const MORE: [u32; 2] = [9, 4];

pub(crate) fn as_is(_: &mut [StoredTensor]) {}

/// Opens the model with a prefix cache and room for `depth` records under way.
pub(crate) fn fed(depth: usize, run: impl FnOnce(Session<'_>)) {
    let stored = weights().expect("weights");
    let numbers = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let (mut plans, reference) = build_fed().expect("plans");
    state_ranges(&mut plans.deployment);
    let small = Small {
        plans,
        model: model_of(reference.data),
        weights: &numbers,
        apart: &[],
        page_rows: PAGE_ROWS,
        stores: Store::one(PAGES, (32, 16)),
        request_slots: REQUEST_SLOTS,
    };
    with_records_under_way::<LmLibrary<Kernels>, LmRule, _, _>(small, false, depth, |live| {
        run(live.with_a_cache());
    });
}

/// A request for `most` tokens after `prompt`, behind what the cache has of it, and what it stops
/// at.
pub(crate) fn asked(live: &mut Session<'_>, prompt: &[u32], most: usize, stop: &[u32]) -> Sharer {
    let mut asked = live.ask_until(prompt, most as u32, stop);
    let client = live.let_in(&mut asked).expect("there is room for it");
    live.after_the_cache(client).expect("the look")
}

/// What a chat of three turns gave: how many tokens each turn found, how many records took their
/// token on the device, and how often a turn lost the text of its steps. Each answer is right.
fn chat(depth: usize) -> (Vec<u32>, usize, u64) {
    let mut gave = (vec![], 0, 0);
    fed(depth, |mut live| {
        let mut text = CLIENTS[PROMPT].prompt.to_vec();
        for most in ANSWERS {
            let mut turn = asked(&mut live, &text, most, &[]);
            gave.0.push(turn.found);
            gave.1 += live
                .run_under_way(&mut turn, 8, depth)
                .unwrap_or_else(|e| panic!("{e}"));
            let want = greedy(&text, most, &as_is);
            assert_eq!(turn.client.heard(), (want.clone(), true));
            text.extend(want.into_iter().chain(MORE));
        }
        gave.2 = live.texts_lost();
        live.nothing_is_lost().expect("every page is there again");
        live.close();
    });
    gave
}

/// **Each turn finds the answers before it, as with one record under way**: all their whole pages,
/// also the last one of an answer that ends at a page's end.
#[test]
fn a_chat_finds_its_answers_with_two_records_under_way() {
    let rows = |turns: usize| {
        let more: usize = ANSWERS[..turns].iter().map(|n| n + MORE.len()).sum();
        CLIENTS[PROMPT].prompt.len() + more
    };
    // The rows of a turn's text that ran: all but its answer's last token and what the user said.
    let ran = |turns: usize| rows(turns) - MORE.len() - 1;
    let whole = |n: usize| (n as u64 / PAGE_ROWS * PAGE_ROWS) as u32;
    let want = vec![0, whole(ran(1)), whole(ran(2))];
    assert!(
        want[1] as usize > CLIENTS[PROMPT].prompt.len(),
        "a page of an answer is among them: {want:?}"
    );
    assert_eq!(chat(1), (want.clone(), 0, 0));
    let (found, on_device, lost) = chat(2);
    assert_eq!((found, lost), (want, 0));
    let most: usize = ANSWERS.iter().map(|n| n - 1).sum();
    assert_eq!(on_device, most, "each token but a turn's first");
}

/// **An answer that ends by its stop token, with a record under way that took that token**: the
/// client hears nothing after it, and the next turn finds at least what it does with one record.
#[test]
fn an_answer_that_stops_leaves_its_pages() {
    let prompt = CLIENTS[PROMPT].prompt;
    let all = greedy(prompt, 12, &as_is);
    // A token that did not come before, so it is the first of its kind.
    let at = (3..all.len())
        .find(|i| !all[..*i].contains(&all[*i]))
        .expect("a new token");
    let found = |depth: usize| {
        let mut n = 0;
        fed(depth, |mut live| {
            let mut first = asked(&mut live, prompt, 12, &[all[at]]);
            live.run_under_way(&mut first, 8, depth)
                .unwrap_or_else(|e| panic!("{e}"));
            let (heard, ended) = first.client.heard();
            assert!(
                ended && all.starts_with(&heard) && heard.len() >= at,
                "{heard:?}"
            );
            let mut text = prompt.to_vec();
            text.extend(all[..=at].iter().copied().chain(MORE));
            let mut next = asked(&mut live, &text, 3, &[]);
            n = next.found;
            live.run_under_way(&mut next, 8, depth)
                .unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(next.client.heard(), (greedy(&text, 3, &as_is), true));
            live.close();
        });
        n
    };
    let (one, two) = (found(1), found(2));
    assert!(one as usize > prompt.len() - prompt.len() % 4, "{one}");
    assert!(two >= one, "{two} words found, and {one} with one record");
}

/// **A client that hangs up with two records under way leaves nothing behind**, and another chat
/// goes on after the pages that were known by then.
#[test]
fn a_client_that_hangs_up_leaves_nothing_behind() {
    fed(2, |mut live| {
        let prompt = CLIENTS[PROMPT].prompt;
        let all = greedy(prompt, 12, &as_is);
        let mut first = asked(&mut live, prompt, 12, &[]);
        live.leaves_under_way(&mut first, 8, 6)
            .unwrap_or_else(|e| panic!("{e}"));
        let mut text = prompt.to_vec();
        text.extend(all.iter().copied().chain(MORE));
        let mut next = asked(&mut live, &text, 3, &[]);
        // Six records came back: two of the prompt and four of its answer. So the host has read the
        // tokens of the page at 13 to 16, and that page is in the cache.
        assert_eq!(next.found, 16);
        live.run_under_way(&mut next, 8, 2)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(next.client.heard(), (greedy(&text, 3, &as_is), true));
        live.nothing_is_lost().expect("every page is there again");
        live.close();
    });
}

/// **A page is found by the tokens that its steps took, also those that the host read later**: a
/// text that differs from an answer in one such token finds the pages before it and no more, for
/// each of the page's three. The very same text finds the page.
#[test]
fn a_learned_token_tells_two_texts_apart() {
    fed(2, |mut live| {
        let prompt = CLIENTS[PROMPT].prompt;
        // The page of rows 12 to 15: the prompt's last token and the answer's first three.
        let answer = greedy(prompt, 4, &as_is);
        let mut first = asked(&mut live, prompt, 4, &[]);
        let on_device = live
            .run_under_way(&mut first, 8, 2)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(on_device, 3, "each of the three was taken on the device");
        let same: Vec<u32> = prompt.iter().chain(&answer).chain(&MORE).copied().collect();
        let mut found = vec![];
        for changed in [Some(0), Some(1), Some(2), None] {
            let mut text = same.clone();
            if let Some(i) = changed {
                let token = &mut text[prompt.len() + i];
                *token = MORE[usize::from(*token == MORE[0])];
            }
            let mut next = asked(&mut live, &text, 3, &[]);
            found.push(next.found);
            live.run_under_way(&mut next, 8, 2)
                .unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(next.client.heard(), (greedy(&text, 3, &as_is), true));
        }
        assert_eq!(found, [12, 12, 12, 16]);
        live.nothing_is_lost().expect("every page is there again");
        live.close();
    });
}

/// **A step that gives no token, with a record under way that took what it gave on the device.**
/// The request ends as a fault with the tokens that it had, and neither the client nor the cache
/// gets anything of the step behind it: a later chat with the same text finds what it finds with
/// one record under way, and is told the right tokens. Planted: a token's row of the embedding
/// holds no numbers, so the step that takes it in has none to pick from.
#[test]
fn a_step_without_a_token_reaches_nobody() {
    let prompt = CLIENTS[PROMPT].prompt;
    let all = greedy(prompt, 12, &as_is);
    // A token of the answer that stands nowhere before it.
    let at = (3..all.len() - 2)
        .find(|i| !all[..*i].contains(&all[*i]) && !prompt.contains(&all[*i]))
        .expect("a new token");
    let found = |depth: usize| {
        let mut n = 0;
        fed(depth, |mut live| {
            no_numbers_for(Some(all[at]));
            let mut first = asked(&mut live, prompt, 12, &[]);
            live.run_under_way(&mut first, 8, depth)
                .unwrap_or_else(|e| panic!("{e}"));
            assert!(first.client.over, "it ends with {depth} under way");
            assert_eq!(first.client.heard(), (all[..=at].to_vec(), false));
            no_numbers_for(None);

            let text = [prompt, &all[..=at], &MORE[..]].concat();
            let mut next = asked(&mut live, &text, 3, &[]);
            n = next.found;
            live.run_under_way(&mut next, 8, depth)
                .unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(next.client.heard(), (greedy(&text, 3, &as_is), true));
            live.nothing_is_lost().expect("every page is there again");
            live.close();
        });
        n
    };
    let (one, two) = (found(1), found(2));
    assert_eq!(two, one, "words found after two under way, and after one");
    // The steps that took a token of the text in: the prompt's and those of the answer up to `at`.
    assert!(two as usize <= prompt.len() + at + 1, "{two}");
}

/// **A launch that is refused between the reading of a record and its delivery changes nothing**:
/// the delivery still learns the tokens that were read, once, though it is asked for twice. The
/// answer is right, no text is lost, and the next turn finds all its whole pages.
#[test]
fn a_refused_launch_before_the_delivery_loses_no_token() {
    let prompt = CLIENTS[PROMPT].prompt;
    let answer = greedy(prompt, ANSWERS[0], &as_is);
    let text = [prompt, &answer, &MORE[..]].concat();
    let ran = prompt.len() + answer.len() - 1;
    fed(2, |mut live| {
        let mut first = asked(&mut live, prompt, ANSWERS[0], &[]);
        let on_device = live
            .run_with_refused_launches(&mut first, 8, 2)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(on_device, answer.len() - 1, "taken on the device");
        assert_eq!(first.client.heard(), (answer.clone(), true));
        let mut next = asked(&mut live, &text, 3, &[]);
        let whole = ran as u64 / PAGE_ROWS * PAGE_ROWS;
        assert_eq!(
            (u64::from(next.found), live.texts_lost()),
            (whole, 0),
            "pages found, texts lost"
        );
        live.run_under_way(&mut next, 8, 2)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(next.client.heard(), (greedy(&text, 3, &as_is), true));
        live.nothing_is_lost().expect("every page is there again");
        live.close();
    });
}

/// **A prompt of two pieces loses no page of its turn.** The first piece's record is delivered
/// when the request's first own step is under way already and waits for its token. That row gives
/// no token, and must not count as one that is lost: the token comes with the next record. The
/// server's loop comes to this with two records under way, since it launches between the reading
/// and the delivery; here three are under way.
#[test]
fn a_prompt_of_two_pieces_loses_no_text() {
    let prompt = CLIENTS[PROMPT].prompt;
    let answer = greedy(prompt, ANSWERS[0], &as_is);
    let text = [prompt, &answer, &MORE[..]].concat();
    let whole = (prompt.len() + answer.len() - 1) as u64 / PAGE_ROWS * PAGE_ROWS;
    // The whole prompt in one record, in two, and in four.
    for piece in [16, 8, 4] {
        fed(3, |mut live| {
            let mut first = asked(&mut live, prompt, ANSWERS[0], &[]);
            live.run_under_way(&mut first, piece, 3)
                .unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(first.client.heard(), (answer.clone(), true));
            let mut next = asked(&mut live, &text, 3, &[]);
            assert_eq!(
                (u64::from(next.found), live.texts_lost()),
                (whole, 0),
                "pages found and texts lost, with pieces of {piece}"
            );
            live.run_under_way(&mut next, 8, 3)
                .unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(next.client.heard(), (greedy(&text, 3, &as_is), true));
            live.nothing_is_lost().expect("every page is there again");
            live.close();
        });
    }
}

/// **The same as the server's loop runs it**: two records under way, and the next goes between the
/// reading of the oldest one and its delivery. A prompt of two pieces and one of three lose no
/// text, and the next turn finds every whole page.
#[test]
fn a_prompt_in_pieces_loses_no_text_when_launches_go_before_deliveries() {
    let prompt = CLIENTS[PROMPT].prompt;
    let answer = greedy(prompt, ANSWERS[0], &as_is);
    let text = [prompt, &answer, &MORE[..]].concat();
    let whole = (prompt.len() + answer.len() - 1) as u64 / PAGE_ROWS * PAGE_ROWS;
    for (pieces, by) in [(2, 8), (3, 5)] {
        assert_eq!(prompt.len().div_ceil(by as usize), pieces);
        fed(2, |mut live| {
            let mut first = asked(&mut live, prompt, ANSWERS[0], &[]);
            let ahead = live
                .run_ahead_of_delivery(&mut first, by)
                .unwrap_or_else(|e| panic!("{e}"));
            assert!(ahead > 0, "a step of its own goes before a delivery");
            assert_eq!(first.client.heard(), (answer.clone(), true));
            let next = asked(&mut live, &text, 3, &[]);
            assert_eq!(
                (u64::from(next.found), live.texts_lost()),
                (whole, 0),
                "pages found and texts lost, with {pieces} pieces"
            );
        });
    }
}
