//! **Draft tokens in the engine's own session on the CPU backend**: the tiny language model's
//! tokens, compared with the separate program of [`crate::reference`], under the token rule with
//! four steps a record. A client cannot tell from its tokens that there were draft tokens.
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_open::no_numbers_for;
use crate::cpu_session::{with_session, Live, Small, Store, REQUEST_SLOTS};
use crate::drafted_rows::{drafted_rows, TestRequest};
use crate::reference::greedy;
use crate::wide_rule::{widened, Wide, WideRule};
use coral_plan_verifier::model_wire::model_of;
use coral_test_plans::tiny::paged::{build_paged, state_ranges, PAGES, PAGE_ROWS};
use coral_test_plans::tiny::{model, weights, StoredTensor, CLIENTS};

/// The tokens of each request.
const TOKENS: usize = 20;
/// Prompts of 3, 13 and 40 tokens.
const PROMPTS: [usize; 3] = [2, 3, 7];

fn as_is(_: &mut [StoredTensor]) {}

/// Opens the tiny model with draft tokens, and gives `run` the session.
fn wide(run: impl FnOnce(Live<'_, Wide, WideRule>)) {
    let stored = weights().expect("weights");
    let numbers = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let mut plans = build_paged().expect("plans");
    state_ranges(&mut plans.deployment);
    let model = model_of(model().expect("a model").data);
    let small = Small {
        plans,
        model,
        weights: &numbers,
        apart: &[],
        page_rows: PAGE_ROWS,
        stores: Store::one(PAGES, (32, 16)),
        request_slots: REQUEST_SLOTS,
    };
    with_session::<Wide, WideRule, _, _>(widened(small), run);
}

/// **A session opens with a rule of four steps a record**, and with no draft token in any row each
/// record gives one token: three clients side by side hear the reference's tokens and their ends.
#[test]
fn a_session_with_the_rule_for_drafts_gives_the_same_tokens() {
    wide(|mut live| {
        let mut cs: Vec<_> = PROMPTS
            .iter()
            .map(|p| live.admit(CLIENTS[*p].prompt, TOKENS as u32))
            .collect();
        live.whole(&mut cs, 8).unwrap_or_else(|e| panic!("{e}"));
        let want: Vec<_> = PROMPTS
            .iter()
            .map(|p| (greedy(CLIENTS[*p].prompt, TOKENS, &as_is), true))
            .collect();
        assert_eq!(cs.iter_mut().map(|c| c.heard()).collect::<Vec<_>>(), want);
        live.close();
    });
}

/// The tokens of prompt `p`, by the reference.
fn reference_tokens(p: usize) -> Vec<u32> {
    greedy(CLIENTS[p].prompt, TOKENS, &as_is)
}

/// The request of prompt `p`, whose rows have a mismatched draft token at place `wrong`.
fn asked(p: usize, wrong: Option<usize>) -> TestRequest {
    TestRequest {
        prompt: CLIENTS[p].prompt.to_vec(),
        want: reference_tokens(p),
        wrong,
    }
}

/// Each place of a row's first mismatched draft token, and how many tokens such a record gives.
const WRONG: [(Option<usize>, usize); 4] = [(None, 4), (Some(0), 1), (Some(1), 2), (Some(2), 3)];

/// **With real draft tokens a client hears the reference's tokens, whatever is drafted**: a record
/// with three right ones gives four tokens, and one with a wrong one gives the tokens up to and
/// including the one that the step before the mismatched draft token gave. What the refused steps
/// wrote is written again by the next record, across the edges of pages of 4 rows.
#[test]
fn draft_tokens_change_how_many_records_and_no_word() {
    wide(|mut live| {
        for p in PROMPTS {
            // One record takes the input in and gives the first token.
            for (wrong, tokens) in WRONG {
                let records = drafted_rows(&mut live, &[asked(p, wrong)], 64);
                assert_eq!(
                    records,
                    1 + (TOKENS - 1).div_ceil(tokens),
                    "prompt {p}, wrong at {wrong:?}"
                );
            }
        }
        live.close();
    });
}

/// **Two requests in one record, and the rule keeps another number of steps of each**: neither
/// changes the other's tokens, and the record count is that of the slower one.
#[test]
fn two_requests_of_a_record_keep_different_steps() {
    wide(|mut live| {
        for (at, (a, tokens_a)) in WRONG.into_iter().enumerate() {
            for (b, tokens_b) in WRONG.into_iter().skip(at) {
                let records =
                    drafted_rows(&mut live, &[asked(PROMPTS[0], a), asked(PROMPTS[1], b)], 64);
                let slower = 1 + (TOKENS - 1).div_ceil(tokens_a.min(tokens_b));
                assert_eq!(records, slower, "wrong at {a:?} and {b:?}");
            }
        }
        live.close();
    });
}

/// **What a row with draft tokens must not do is refused, and the session goes on**: a draft token
/// that is no token, and a draft token beside the input.
#[test]
fn a_wrong_row_with_draft_tokens_is_refused() {
    wide(|mut live| {
        let want = reference_tokens(PROMPTS[0]);
        let mut cs = [live.admit(CLIENTS[PROMPTS[0]].prompt, TOKENS as u32)];
        let no_token = u32::MAX;
        assert_eq!(
            [&want[1..4], &[want[1], no_token, want[3]], &[no_token]]
                .map(|g| live.session().fitting(g)),
            [3, 1, 0]
        );
        let row = live.row_with_drafts(&cs[0], 64, &[want[1]]);
        assert_eq!(
            live.send(&mut cs, &[0], &[row]),
            Err("row 0 cannot make its steps".into()),
            "beside the input"
        );
        live.record(&mut cs, 64).expect("the input");
        let row = live.row_with_drafts(&cs[0], 1, &[want[1], no_token]);
        assert_eq!(
            live.send(&mut cs, &[0], &[row]),
            Err("Refused(TokensDiffer)".into()),
            "a draft token that is no word"
        );
        live.whole(&mut cs, 64).expect("it goes on");
        assert_eq!(cs[0].heard(), (want, true));
        live.close();
    });
}

/// An answer that ends at a stop token which stands nowhere before it, and whose record of four
/// steps begins with a page.
struct StopsInAPage {
    prompt: Vec<u32>,
    /// The answer, the stop token last.
    want: Vec<u32>,
    /// The tokens that went in before the record that brings the last two: whole pages of them.
    before: usize,
}

/// The first such answer of the clients' prompts, by the reference.
fn stops_in_a_page() -> StopsInAPage {
    let page = PAGE_ROWS as usize;
    PROMPTS
        .into_iter()
        .find_map(|p| {
            let (prompt, all) = (CLIENTS[p].prompt.to_vec(), reference_tokens(p));
            (4..=all.len()).find_map(|n| {
                let (before, stop) = (prompt.len() + n - 3, all[n - 1]);
                let new = !prompt.contains(&stop) && !all[..n - 1].contains(&stop);
                (new && before % page == 0 && before >= page).then(|| StopsInAPage {
                    prompt: prompt.clone(),
                    want: all[..n].to_vec(),
                    before,
                })
            })
        })
        .expect("a client whose answer has such a token")
}

/// **A request goes on behind a wrong draft token whose step gave no token.** That step does not
/// count: the record gives the one right token, the next records go on from it, and the client
/// hears its whole answer. A later request with the same beginning finds its pages and is told its
/// own right token. Planted: the draft token's row of the embedding holds no numbers, and it stands
/// in no text here.
#[test]
fn a_wrong_draft_token_without_numbers_holds_nobody_up() {
    let (prompt, want) = (
        CLIENTS[PROMPTS[1]].prompt.to_vec(),
        reference_tokens(PROMPTS[1]),
    );
    let bad = (0..32)
        .find(|t| !prompt.contains(t) && !want.contains(t))
        .expect("a token that stands nowhere");
    no_numbers_for(Some(bad));
    wide(|live| {
        let mut live = live.with_a_cache();
        let mut cs = [live.admit(&prompt, TOKENS as u32)];
        live.record(&mut cs, 64).expect("the prompt");
        for drafts in [vec![bad], vec![want[2], bad, bad], vec![bad, bad, bad]] {
            let row = live.row_with_drafts(&cs[0], 1, &drafts);
            live.send(&mut cs, &[0], &[row])
                .expect("a record with a wrong draft token");
            assert!(!cs[0].over, "it goes on behind {drafts:?}");
            live.offer();
        }
        live.whole(&mut cs, 1).expect("the rest of its answer");
        assert_eq!(cs[0].heard(), (want.clone(), true));
        live.offer();

        let again = [&prompt[..], &want[..TOKENS - 2]].concat();
        let client = live.admit(&again, 1);
        let mut next = live.after_the_cache(client).expect("the look");
        assert_eq!(
            next.found as usize,
            (again.len() - 1) / PAGE_ROWS as usize * PAGE_ROWS as usize,
            "its pages"
        );
        live.run(&mut next, 64).expect("it runs");
        assert_eq!(next.client.heard(), (vec![want[TOKENS - 2]], true));

        // The step of that token gives none indeed: a request that has it in its own text ends as a
        // fault.
        let mut fault = [live.admit(&[&prompt[..], &[bad]].concat(), 2)];
        live.record(&mut fault, 64).expect("the record");
        assert_eq!((fault[0].heard(), fault[0].over), ((vec![], false), true));
        live.nothing_is_lost().expect("every page is there again");
        live.close();
    });
    no_numbers_for(None);
}

/// **A whole answer is finished, though a draft step behind its end gives no token.** The record
/// brings the last two tokens of the answer, the second one the stop token; the draft token behind
/// them is right, so its step counts, and that step gives no token, for the stop token's row of the
/// embedding holds no numbers (planted). The client hears its whole answer and that it is finished.
/// A later request with the same beginning finds the pages from before that record, and none of the
/// record's; and it is told its own right token. A request whose own step gives no token still ends
/// as a fault.
#[test]
fn a_step_without_a_token_behind_a_whole_answer_is_no_fault() {
    let StopsInAPage {
        prompt,
        want,
        before,
    } = stops_in_a_page();
    let (n, stop) = (want.len(), want[want.len() - 1]);
    no_numbers_for(Some(stop));
    wide(|live| {
        let mut live = live.with_a_cache();
        let mut asked = live.ask_until(&prompt, TOKENS as u32, &[stop]);
        let mut cs = [live.let_in(&mut asked).expect("there is room")];
        live.record(&mut cs, 64).expect("the prompt");
        for _ in 1..n - 2 {
            live.record(&mut cs, 1).expect("a token");
        }
        assert_eq!(cs[0].heard(), (want[..n - 2].to_vec(), false));
        assert_eq!(
            live.offer(),
            before / PAGE_ROWS as usize,
            "its pages come into the cache"
        );
        // The last token told, then the two that come, and one behind the answer.
        let behind = (stop + 1) % 32;
        let row = live.row_with_drafts(&cs[0], 1, &[want[n - 2], stop, behind]);
        live.send(&mut cs, &[0], &[row]).expect("the record");
        assert_eq!(
            (cs[0].heard(), cs[0].over),
            ((want[n - 2..].to_vec(), true), true),
            "whole, and finished"
        );
        live.offer();

        // Every token of that record stands in this prompt, and only the pages from before it are
        // found.
        let again = [&prompt[..], &want, &[behind, behind]].concat();
        assert!(again.len() > before + PAGE_ROWS as usize);
        let mut looks = live.admit(&again, 1);
        assert_eq!(
            live.found(&looks) as usize,
            before,
            "the pages from before the record, and none of it"
        );
        live.cancel(&mut looks).expect("it leaves");

        // Who goes on after those pages is told its own token.
        let next = [&prompt[..], &want[..n - 2]].concat();
        let client = live.admit(&next, 1);
        let mut next = live.after_the_cache(client).expect("it begins after them");
        assert_eq!(next.found as usize, before);
        live.run(&mut next, 64).expect("it runs");
        assert_eq!(next.client.heard(), (vec![want[n - 2]], true));

        // A request whose first token is none has no answer: that is a fault, as before.
        let mut fault = [live.admit(&[&prompt[..], &[stop]].concat(), 2)];
        live.record(&mut fault, 64).expect("the record");
        assert_eq!((fault[0].heard(), fault[0].over), ((vec![], false), true));
        live.nothing_is_lost().expect("every page is there again");
        live.close();
    });
    no_numbers_for(None);
}
