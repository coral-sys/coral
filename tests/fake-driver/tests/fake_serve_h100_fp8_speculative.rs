//! **The server of Qwen3.6-35B-A3B on its FP8 weights with draft tokens, on the fake NVIDIA
//! driver** (compiled only with `--cfg coral_fake_driver`): a whole start of the target
//! `h100-qwen36-fp8-mtp` over the source of its root, requests with draft tokens, and the close.
//! Two of the 40 layers, one recurrent and one that attends, and the small network behind them, at
//! the published widths.
//!
//! No kernel runs but the sampler, which has a body here ([`sampler`]): the token after a place is
//! [`token`] of that place, whoever asks. A draft token is the token after its place too, or
//! another one: never in the first server, at every fifth place in the second, always in the third.
//! So each client's tokens are known before it asks, and the server's record log says how many
//! draft tokens each step tried: from those the test counts, step by step, how many tokens each
//! request has to have.
//!
//! What it does not show: that a kernel computes a token or a draft token, how many draft tokens a
//! real network gets right, that a contract was tested on a card, and what `starts_h100.rs` says of
//! the fake.
//!
//! It is its own server (`support/own_server.rs`). A start takes 75 s and 12 GB, nearly all of it
//! to write, hash, check and load the weights. So `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test fake_serve_h100_fp8_speculative` runs one, where some draft
//! tokens stay and some go back; `-- --all` runs the other kinds and the planted faults too, one
//! behind the other for the memory, and `-- <part of a name>` some. Each start of [`ran`] takes
//! requests that leave their length to the server too. The drafts beside a long prompt have a
//! program beside this one, `drafts_beside_h100_fp8.rs`.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(coral_fake_driver)]
extern crate coral_device_h100 as real_h100;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_h100;

#[cfg(coral_fake_driver)]
#[path = "support/served_h100_fp8_speculative.rs"]
#[allow(dead_code, reason = "what the other program of this server asks for")]
mod served;
#[cfg(coral_fake_driver)]
pub use served::*;
#[cfg(coral_fake_driver)]
#[path = "support/long_writer.rs"]
mod long_writer;
#[cfg(coral_fake_driver)]
#[path = "support/request_stalls.rs"]
mod request_stalls;
#[cfg(coral_fake_driver)]
#[path = "support/restored_drafts.rs"]
mod restored_drafts;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    own_server::first_or_named(tests::ALL, serve)
}

#[cfg(not(coral_fake_driver))]
fn main() {}

#[cfg(coral_fake_driver)]
mod tests {
    use crate::fake_server::{ask, takes_the_longest};
    use crate::{restored_drafts, DRAFTS, WITH_TEXT};
    use crate::own_server::{refused, start, Test};
    use crate::sampler::{right, token, HOW, KINDS, ZEROS_FROM};
    use crate::chats_again::cut;
    use crate::request_stalls::{no_request_stalls, OutputLimit, Workload};
    use crate::states_followed::{
        clients_hang_up_behind_a_text, states_are_their_own_chats,
        states_are_their_own_chats_behind_a_text,
    };
    use coral_plan_devices::declared::{not_as_declared, not_made_for};
    use coral_qwen36_h100_fp8::H100_QWEN36_FP8_SPECULATIVE;
    use serde_json::Value;
    use std::collections::BTreeMap;
    use std::io::{Error, Read, Write};
    use std::net::TcpStream;
    use std::time::{Duration, Instant};

    /// Every test, by its name. The first runs always, the others when they are asked for.
    pub const ALL: &[(&str, Test)] = &[
        (
            "some_draft_tokens_stay_and_some_go_back",
            some_draft_tokens_stay_and_some_go_back,
        ),
        (
            "matching_draft_tokens_all_stay",
            matching_draft_tokens_all_stay,
        ),
        (
            "mismatched_draft_tokens_change_no_token",
            mismatched_draft_tokens_change_no_token,
        ),
        (
            "one_fault_a_step_is_refused_by_that_step",
            one_fault_a_step_is_refused_by_that_step,
        ),
        ("chats_go_on_and_the_cards_own_table_is_asked", || {
            crate::card_table::chats(&SPECULATIVE)
        }),
        ("newcomers_beside_long_answers_are_read_soon", || {
            crate::long_writer::newcomers_are_read(&SPECULATIVE)
        }),
        ("long_prompts_are_found_again", long_prompts_are_found_again),
        (
            "a_draft_token_0_behind_another_takes_no_pages",
            a_draft_token_0_behind_another_takes_no_pages,
        ),
        (
            "a_row_without_numbers_takes_its_pages",
            a_row_without_numbers_takes_its_pages,
        ),
        (
            "a_draft_token_that_nobody_wants_takes_no_pages",
            a_draft_token_that_nobody_wants_takes_no_pages,
        ),
        (
            "no_token_behind_a_wrong_draft_ends_nobody",
            no_token_behind_a_wrong_draft_ends_nobody,
        ),
        ("a_full_pool_lets_pages_go", a_full_pool_lets_pages_go),
        (
            "a_text_goes_on_behind_the_drafters_tokens",
            a_text_goes_on_behind_the_drafters_tokens,
        ),
        ("states_are_their_own_chats", || {
            states_are_their_own_chats(&SPECULATIVE, 8, 1, true)
        }),
        ("states_are_their_own_chats_with_forty_clients", || {
            states_are_their_own_chats(&SPECULATIVE, 40, 1, true)
        }),
        ("nine_rows_states_are_their_own_chats", || {
            states_are_their_own_chats_behind_a_text(&WITH_ITS_TEXT, 8, 1)
        }),
        (
            "nine_rows_states_are_their_own_chats_with_forty_clients",
            || states_are_their_own_chats_behind_a_text(&WITH_ITS_TEXT, 40, 1),
        ),
        ("nine_rows_clients_hang_up", || {
            clients_hang_up_behind_a_text(&WITH_ITS_TEXT, 8, 1)
        }),
        ("nine_rows_forty_clients_hang_up", || {
            clients_hang_up_behind_a_text(&WITH_ITS_TEXT, 40, 1)
        }),
        (
            "a_chat_that_was_cut_goes_on_from_the_state_on_its_way",
            || cut(&SPECULATIVE),
        ),
        ("no_request_stalls", || no_request_stalls(NEARLY_FULL)),
        ("no_request_stalls_with_whole_pool_limits", || {
            no_request_stalls(WHOLE_POOL_LIMITS)
        }),
        ("no_request_stalls_with_room", || {
            no_request_stalls(Workload {
                spare: None,
                ..NEARLY_FULL
            })
        }),
        (
            "drafts_stay_without_host_cache_places",
            restored_drafts::on_device,
        ),
        (
            "a_restored_chat_drafts_from_its_own_rows_alone",
            restored_drafts::after_restore,
        ),
        (
            "a_copy_that_ends_while_a_pass_runs_ends_nobody",
            restored_drafts::after_late_copies,
        ),
        (
            "nine_rows_a_restored_chat_drafts_from_its_own_rows_alone",
            restored_drafts::after_restore_with_nine_rows,
        ),
        (
            "nine_rows_a_copy_that_ends_while_a_pass_runs_ends_nobody",
            restored_drafts::after_late_copies_with_nine_rows,
        ),
        (
            "restore_fault_every_row_read",
            restored_drafts::every_row_read_is_red,
        ),
        (
            "restore_fault_no_older_row_read",
            restored_drafts::no_older_row_read_is_red,
        ),
        (
            "drafts_after_a_cancelled_restore",
            restored_drafts::cancelled,
        ),
        (
            "drafts_after_a_restore_with_no_spare_unit",
            restored_drafts::no_spare_unit,
        ),
        (
            "restore_fault_end_told_early",
            restored_drafts::an_end_told_early_is_red,
        ),
        (
            "drafts_take_places_of_copied_states",
            restored_drafts::drafts_take_places_of_copied_states,
        ),
        (
            "drafts_leave_every_state_without_host_memory",
            restored_drafts::drafts_leave_every_state_without_host_memory,
        ),
        (
            "an_answer_and_the_state_before_it_go_in_one_copy",
            restored_drafts::an_answer_and_the_state_before_it_go_in_one_copy,
        ),
        (
            "last_pieces_at_once_find_places",
            restored_drafts::last_pieces_at_once_find_places,
        ),
    ];

    /// Of a server whose every fifth draft token is wrong.
    const SPECULATIVE: [&str; 2] = [HOW, KINDS[1]];
    /// The same, and up to five draft tokens of a request's own text behind the drafter's three.
    const WITH_ITS_TEXT: [&str; 4] = [HOW, KINDS[1], WITH_TEXT[0], WITH_TEXT[1]];
    const NEARLY_FULL: Workload<'static> = Workload {
        args: &SPECULATIVE,
        page: 64,
        prompt: 1,
        long_output: 130,
        short_output: 4,
        limit: OutputLimit::Exact,
        spare: Some(2),
    };
    /// Outputs of fewer tokens than the vocabulary has, for each ends at a token that it did not
    /// have before.
    const WHOLE_POOL_LIMITS: Workload<'static> = Workload {
        long_output: 8,
        short_output: 5,
        limit: OutputLimit::WholePool,
        ..NEARLY_FULL
    };

    /// The sizes of the steps without a prompt, by the most requests, the most rows and the most
    /// draft tokens of a request, rising: its last token, and three draft tokens behind it, or
    /// none.
    const STEPS: [(u64, u64, u64); 8] = [
        (1, 4, 3),
        (2, 8, 3),
        (4, 16, 3),
        (8, 32, 3),
        (32, 32, 0),
        (16, 64, 3),
        (24, 96, 3),
        (32, 128, 3),
    ];

    /// The requests, those of one line at once: how many tokens the prompt of each has, by which
    /// the test knows it again, and how many tokens it asks for. In each line but the first the
    /// requests end one after another, so a further pass has an empty request slot before others,
    /// and a line comes down through the smaller steps.
    const ASKED: [&[(u64, u64)]; LINES] = [
        &[(600, 14)],
        &[
            (1, 40),
            (2, 9),
            (3, 25),
            (65, 31),
            (5, 12),
            (70, 18),
            (7, 36),
            (8, 14),
        ],
        &line::<12>(11),
        &line::<24>(31),
        &line::<32>(101),
    ];
    const LINES: usize = 5;

    /// How many tokens the prompts of the requests before these lines have: the two that
    /// [`takes_the_longest`] sends and leaves, and one that asks for a single token.
    const BEFORE: [u64; 3] = [3, 3, 4];

    /// `N` requests with prompts of `from` tokens and more, a token more each, and one that asks
    /// for two tokens more than the one before it.
    const fn line<const N: usize>(from: u64) -> [(u64, u64); N] {
        let (mut of, mut i) = ([(0, 0); N], 0);
        while i < N {
            of[i] = (from + i as u64, 12 + 2 * i as u64);
            i += 1;
        }
        of
    }

    /// What a client heard: its tokens, and of the draft tokens that its steps tried those that
    /// stood and those that did not, by the usage of its reply.
    type Heard = (Vec<u64>, [u64; 2]);

    /// Asks for `more` tokens behind a prompt of `tokens`: what came.
    fn answered(at: &str, tokens: u64, more: u64) -> Result<Heard, Error> {
        let prompt: Vec<u64> = (0..tokens).map(|i| 1 + (tokens * 31 + i) % 1_000).collect();
        let got = ask(
            at,
            &format!(
                r#"{{"prompt":{prompt:?},"max_tokens":{more},"temperature":0,"seed":3,"ignore_eos":true,"return_token_ids":true}}"#
            ),
        )?;
        let (head, body) = got
            .split_once("\r\n\r\n")
            .ok_or(Error::other(format!("no reply: {got}")))?;
        if !head.starts_with("HTTP/1.1 200") {
            return Err(Error::other(got));
        }
        let said: Value = serde_json::from_str(body).map_err(Error::other)?;
        let ids = said["choices"][0]["token_ids"]
            .as_array()
            .ok_or(Error::other(format!("no tokens: {body}")))?;
        let details = &said["usage"]["completion_tokens_details"];
        let told = |name: &str| {
            details[name]
                .as_u64()
                .ok_or(Error::other(format!("no {name}: {body}")))
        };
        let usage = [
            told("accepted_prediction_tokens")?,
            told("rejected_prediction_tokens")?,
        ];
        Ok((ids.iter().filter_map(Value::as_u64).collect(), usage))
    }

    /// **A prompt that is asked again is found to its last whole page in front of its last token**,
    /// however long it is and however many tokens are asked for, and a chat goes on after it: by
    /// the usage of each reply.
    fn long_prompts_are_found_again() -> Result<(), Error> {
        let running = start(&[HOW, KINDS[1], "--enable-prompt-tokens-details", "on"])?;
        let kept = |tokens: u64| (tokens - 1) / 64 * 64;
        let (mut wrong, mut from) = (vec![], 0);
        let mut asks = |from: u64, tokens: u64, more: u64, want: u64| {
            let prompt: Vec<u64> = (0..tokens).map(|i| 1 + (from * 101 + i) % 1_000).collect();
            let body = format!(
                r#"{{"prompt":{prompt:?},"max_tokens":{more},"temperature":0,"ignore_eos":true}}"#
            );
            let got = ask(&running.at, &body)?;
            let (_, said) = got
                .split_once("\r\n\r\n")
                .ok_or(Error::other(format!("no reply: {got}")))?;
            let said: Value = serde_json::from_str(said).map_err(Error::other)?;
            let found = said["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64();
            if want == kept(tokens) {
                let (target, found) = (H100_QWEN36_FP8_SPECULATIVE.name, found.unwrap_or(0));
                println!("LONG-PROMPT {target}: {tokens} tokens twice, {more} asked, {found} found again");
            }
            if found != Some(want) || said["usage"]["completion_tokens"].as_u64() != Some(more) {
                wrong.push(format!(
                    "{tokens} tokens, {more} asked for: {want} were left: {}",
                    said["usage"]
                ));
            }
            Ok::<_, Error>(())
        };
        for tokens in [300, 8_192, 20_000, 80_000] {
            for more in [1, 9] {
                from += 1;
                asks(from, tokens, more, 0)?;
                asks(from, tokens, more, kept(tokens))?;
            }
        }
        asks(from, 80_300, 1, kept(80_000))?;
        asks(from, 80_600, 9, kept(80_300))?;
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        let (last, code, _) = running.stop()?;
        assert_eq!(code, Some(0), "{last}");
        Ok(())
    }

    /// Three chats begin alike and ask in turn. Only the third has places behind [`ZEROS_FROM`], so
    /// its draft tokens alone are those of kind `kind`. Then the first two ask again: how many
    /// tokens each found, how many it had left, and the server's count of rows whose draft tokens
    /// were taken for numbers that are not finite.
    fn found_after_the_third(kind: &str) -> Result<([u64; 2], [u64; 2], u64), Error> {
        const SHARED: u64 = 5 * 64;
        const OWN: [u64; 3] = [70, 150, 400];
        const AGAIN: u64 = 72;
        const { assert!(SHARED + OWN[1] + AGAIN + 12 < ZEROS_FROM && SHARED + OWN[2] > ZEROS_FROM) };
        let running = start(&[HOW, kind, "--enable-prompt-tokens-details", "on"])?;
        let asks = |i: usize, more: u64| {
            let own = (0..OWN[i] + more).map(|k| 1 + (i as u64 * 211 + 401 + k * 3) % 1_000);
            let prompt: Vec<u64> = (0..SHARED).map(|k| 1 + k * 7 % 1_000).chain(own).collect();
            let body = format!(
                r#"{{"prompt":{prompt:?},"max_tokens":12,"temperature":0,"ignore_eos":true}}"#
            );
            let got = ask(&running.at, &body)?;
            let (_, said) = got
                .split_once("\r\n\r\n")
                .ok_or(Error::other(format!("no reply: {got}")))?;
            let said: Value = serde_json::from_str(said).map_err(Error::other)?;
            assert_eq!(
                said["usage"]["completion_tokens"].as_u64(),
                Some(12),
                "{said}"
            );
            said["usage"]["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .ok_or(Error::other(format!("{said}")))
        };
        (0..OWN.len()).try_for_each(|i| asks(i, 0).map(|_| ()))?;
        let found = [asks(0, AGAIN)?, asks(1, AGAIN)?];
        let (said, code, _) = running.ended()?;
        assert_eq!(code, Some(0), "{said:?}");
        let last = said
            .iter()
            .find(|l| l.starts_with("coral-server: counts "))
            .ok_or(Error::other("no counts"))?;
        let broken = last
            .split(' ')
            .find_map(|c| c.strip_prefix("invalid_draft_rows=")?.parse().ok());
        let left = [0, 1].map(|i| (SHARED + OWN[i] - 1) / 64 * 64);
        println!("ZEROS {kind}: found {found:?} of {left:?}, invalid_draft_rows={broken:?}");
        Ok((
            found,
            left,
            broken.ok_or(Error::other(format!("no such count: {last}")))?,
        ))
    }

    /// **A step that gave no token behind a wrong draft token ends nobody and takes no pages.**
    /// That step was fed a token which its request never had, so nothing of it counts. The third
    /// chat gets all of its answer, and the other two find their text again.
    fn no_token_behind_a_wrong_draft_ends_nobody() -> Result<(), Error> {
        let (found, left, broken) = found_after_the_third("none-behind-a-wrong-draft")?;
        assert_eq!(
            (found, broken),
            (left, 0),
            "what the first two chats found again, and the rows taken for broken"
        );
        Ok(())
    }

    /// **Draft token ID 0 behind another draft token takes nobody's pages**: the first pass had
    /// numbers, and its rows alone stay in the pages.
    fn a_draft_token_0_behind_another_takes_no_pages() -> Result<(), Error> {
        let (found, left, broken) = found_after_the_third("first-then-zeros")?;
        assert_eq!(
            (found, broken),
            (left, 0),
            "what the first two chats found again, and the rows taken for broken"
        );
        Ok(())
    }

    /// **A draft token that nobody wants is not judged.** A prompt runs up to its last whole page
    /// by itself, to keep a state there. Behind that piece no draft token is wanted; the pick takes
    /// one row all the same, and here gives token ID 0. The chat goes on with good draft tokens,
    /// and the others find their text again.
    fn a_draft_token_that_nobody_wants_takes_no_pages() -> Result<(), Error> {
        let (found, left, broken) = found_after_the_third("zero-at-a-page-end")?;
        assert_eq!(
            (found, broken),
            (left, 0),
            "what the chats found again, and the rows taken for broken"
        );
        Ok(())
    }

    /// The other side: where each draft token has ID 0 the first pass may have had no numbers, so
    /// the pages of that chat go, and all behind them. The second chat finds the first one's
    /// beginning without a state there, so it runs its own and leaves one; the third goes on from
    /// that. So the second loses its pages with the third, and the first, whose beginning is a copy
    /// of its own, keeps them.
    fn a_row_without_numbers_takes_its_pages() -> Result<(), Error> {
        let (found, left, broken) = found_after_the_third("all-zeros")?;
        assert!(
            broken > 0 && left.iter().all(|n| *n > 0),
            "no row was taken for broken"
        );
        assert_eq!(found, [left[0], 0], "what the first two chats found again");
        Ok(())
    }

    /// **The pages of prompts that are over are kept until others need them**: more tokens than the
    /// pool holds, each prompt with one token asked for, and the pages of the first ones go.
    fn a_full_pool_lets_pages_go() -> Result<(), Error> {
        let running = start(&[HOW, KINDS[1], "--pages", "600"])?;
        for from in 0..12_u64 {
            let prompt: Vec<u64> = (0..5_000).map(|i| 1 + (from * 101 + i) % 1_000).collect();
            let got = ask(
                &running.at,
                &format!(r#"{{"prompt":{prompt:?},"max_tokens":1,"temperature":0}}"#),
            )?;
            assert!(got.starts_with("HTTP/1.1 200"), "{got}");
        }
        let (said, code, _) = running.ended()?;
        assert_eq!(code, Some(0), "{said:?}");
        let last = said
            .iter()
            .find(|l| l.starts_with("coral-server: counts "))
            .ok_or(Error::other("no counts"))?;
        let went = last
            .split(' ')
            .find_map(|c| c.strip_prefix("cache_pages_let_go=")?.parse::<u64>().ok());
        let went = went.ok_or(Error::other(format!("no such count: {last}")))?;
        println!(
            "FULL-POOL {}: {went} pages let go",
            H100_QWEN36_FP8_SPECULATIVE.name
        );
        // 78 whole pages of each prompt are kept, so 12 of them want 936 of the 600.
        assert!(went >= 12 * 78 - 600, "{went}: {last}");
        Ok(())
    }

    /// **The target as it is by itself: a request's own text goes on behind the drafter's three
    /// tokens, up to nine rows a request.** Each prompt has the tokens that its answer will have,
    /// so the text proposes the right ones from the first few on. One, two, three, twelve and
    /// thirty-two clients at once, then prompts whose first pages are found, so that 5 to 10 tokens
    /// are left to read: nine leave a state each, ten one behind the last. Every client has its
    /// tokens, no step and no pass is refused, and each request has as many tokens as its steps
    /// gave. Control: with the drafter's three alone no step has more than four rows of a request.
    fn a_text_goes_on_behind_the_drafters_tokens() -> Result<(), Error> {
        const MORE: u64 = 90;
        const LINES: [u64; 5] = [1, 2, 3, 12, 32];
        const WHOLE: u64 = 256;
        // The answer behind `n` tokens begins with the token of place `n - 1`, and so does the
        // prompt.
        let prompt = |n: u64| (0..n).map(|i| token(n - 1 + i)).collect::<Vec<_>>();
        // A text that begins as `prompt(WHOLE + 1)` and has `left` tokens behind its last whole
        // page.
        let again = |left: u64| {
            (0..WHOLE + left)
                .map(|i| token(WHOLE + i))
                .collect::<Vec<_>>()
        };
        let asks = |at: &str, prompt: Vec<u64>| {
            let body = format!(
                r#"{{"prompt":{prompt:?},"max_tokens":{MORE},"temperature":0,"seed":3,"ignore_eos":true,"return_token_ids":true}}"#
            );
            let got = ask(at, &body)?;
            let (_, said) = got
                .split_once("\r\n\r\n")
                .ok_or(Error::other(format!("no reply: {got}")))?;
            let said: Value = serde_json::from_str(said).map_err(Error::other)?;
            let ids: Vec<u64> = said["choices"][0]["token_ids"]
                .as_array()
                .ok_or(Error::other(format!("no tokens: {said}")))?
                .iter()
                .filter_map(Value::as_u64)
                .collect();
            let n = prompt.len() as u64;
            let want: Vec<u64> = (0..MORE).map(|i| token(n - 1 + i)).collect();
            assert_eq!(ids, want, "behind {n} tokens");
            Ok::<_, Error>(())
        };
        let mut most = [0, 0];
        for (with, drafts) in most.iter_mut().zip([&WITH_TEXT, &[DRAFTS, "3"]]) {
            let running = start(&[&[HOW, KINDS[0]][..], drafts].concat())?;
            let at = &running.at;
            let at_once = |of: Vec<Vec<u64>>| {
                std::thread::scope(|s| {
                    let sent: Vec<_> = of
                        .into_iter()
                        .map(|p| s.spawn(move || asks(at, p)))
                        .collect();
                    sent.into_iter()
                        .try_for_each(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
                })
            };
            for (line, clients) in (0..).zip(LINES) {
                at_once((0..clients).map(|i| prompt(300 + 40 * line + i)).collect())?;
            }
            asks(at, again(1))?;
            at_once((5..=10).map(again).collect())?;
            let (said, code, written) = running.ended()?;
            assert_eq!(code, Some(0), "{said:#?}");
            let counts = said
                .iter()
                .find(|l| l.starts_with("coral-server: counts "))
                .ok_or(Error::other("no counts"))?;
            for none in [
                "records_refused=0",
                "batches_retried_without_drafts=0",
                "passes_refused=0",
            ] {
                assert!(counts.split(' ').any(|c| c == none), "not {none}: {counts}");
            }
            let (records, prompts) = log_of(&written)?;
            let (mut had, mut rows, mut pieces) = (
                BTreeMap::<u64, u64>::new(),
                BTreeMap::<u64, u64>::new(),
                vec![],
            );
            for r in records.iter().flat_map(|(_, rows)| rows) {
                let of = prompts.get(&r.of).ok_or(Error::other("a row of nobody"))?;
                match r.input {
                    Some(first) if first + r.steps == *of => {
                        *had.entry(r.of).or_default() += 1;
                        pieces.push(r.steps);
                    }
                    Some(_) => {}
                    // Every draft token is right here.
                    None => {
                        *had.entry(r.of).or_default() += r.steps;
                        *rows.entry(r.steps).or_default() += 1;
                    }
                }
            }
            println!("TEXT-BEHIND {drafts:?}: rows of a request in a step, and how often: {rows:?}; the last pieces of prompts: {pieces:?}");
            assert!(had.values().all(|n| *n == MORE), "{had:?}");
            assert!((5..=10).all(|n| pieces.contains(&n)), "{pieces:?}");
            *with = rows.keys().max().copied().unwrap_or(0);
        }
        assert_eq!(
            most,
            [9, 4],
            "the most rows of a request, with its text and without"
        );
        Ok(())
    }

    /// One row of a record: whose, the first input row that it takes or none, and its steps.
    struct Row {
        of: u64,
        input: Option<u64>,
        steps: u64,
    }

    /// What a run did for one line of [`ASKED`].
    #[derive(Debug, Default)]
    struct Counted {
        records: usize,
        tried: u64,
        stayed: u64,
        /// For each of [`STEPS`] its records without a prompt, the draft tokens that they tried,
        /// and the most that one request tried.
        by_step: [(usize, u64, u64); 8],
        /// The rows of the first four of [`STEPS`] in those records: each request once in each
        /// record that has it.
        rows: u64,
        /// The steps that tried any, and how many draft tokens stood at each place behind the last
        /// token.
        drafts: u64,
        places: [u64; 3],
        /// Of the request with each prompt the draft tokens that stood, and those that did not.
        each: BTreeMap<u64, [u64; 2]>,
    }

    /// The records of a log, each with its plan and its rows, and how many tokens the prompt of
    /// each request has.
    type Log = (Vec<(u64, Vec<Row>)>, BTreeMap<u64, u64>);

    /// The log `written`.
    fn log_of(written: &str) -> Result<Log, Error> {
        let number = |x: Option<&str>| {
            x.and_then(|x| x.parse::<u64>().ok())
                .ok_or(Error::other("a log line"))
        };
        let (mut records, mut prompts) = (vec![], BTreeMap::new());
        for l in written.lines() {
            let mut parts = l.split(' ');
            match parts.next() {
                Some("REQ") => {
                    let of = number(parts.next())?;
                    prompts.insert(of, number(parts.nth(1))?);
                }
                Some("REC") => {
                    let plan = number(parts.nth(1))?;
                    let rows = parts.map(|x| {
                        let mut x = x.split(':');
                        let of = number(x.next())?;
                        let input = x.next().and_then(|x| x.parse().ok());
                        Ok(Row {
                            of,
                            input,
                            steps: number(x.next())?,
                        })
                    });
                    records.push((plan, rows.collect::<Result<_, Error>>()?));
                }
                _ => {}
            }
        }
        Ok((records, prompts))
    }

    /// The sizes of the target's steps in the order of its plans, which the log numbers.
    fn sizes() -> Result<Vec<(u64, u64)>, Error> {
        let catalog = (H100_QWEN36_FP8_SPECULATIVE.catalog)();
        let [one_gpu] = &catalog.batch_buckets[..] else {
            return Err(Error::other("one list of sizes, for one GPU"));
        };
        Ok(one_gpu
            .buckets
            .iter()
            .map(|c| (c.requests, c.tokens))
            .collect())
    }

    /// **Follows each request through the records of the log**: a row that ends its prompt gives
    /// one token, and a later one its own and one for each matching draft token before the first
    /// mismatch. No request runs on once it has all, and at the end each has as many as it asked
    /// for. The lines of [`ASKED`] run one after another, so each record is of one. What the
    /// requests of [`BEFORE`] did is left out: nobody says how far the server came with one whose
    /// client left.
    fn counted(written: &str, kind: usize) -> Result<[Counted; LINES], Error> {
        let (mut records, mut prompts) = log_of(written)?;
        for want in BEFORE {
            let (first, prompt) = prompts
                .pop_first()
                .ok_or(Error::other("no request in the log"))?;
            assert_eq!(prompt, want, "request {first} of the log, before the lines");
            records.retain(|(_, rows)| rows.iter().all(|r| r.of != first));
        }
        let line_of = |prompt: u64| ASKED.iter().position(|l| l.iter().any(|x| x.0 == prompt));
        let asked: BTreeMap<u64, u64> = ASKED.concat().into_iter().collect();
        let mut all: [Counted; LINES] = Default::default();
        let sizes = sizes()?;
        let mut given: BTreeMap<u64, u64> = BTreeMap::new();
        for (plan, rows) in &records {
            let size = usize::try_from(*plan)
                .ok()
                .and_then(|q| sizes.get(q))
                .copied();
            // A step without a prompt has the least size that holds its requests with their draft
            // tokens: the one for prompts has a place for 512 rows, and costs as much.
            let tokens: u64 = rows.iter().map(|r| r.steps).sum();
            let tries = rows.iter().map(|r| r.steps - 1).max().unwrap_or(0);
            let step = match rows.iter().all(|r| r.input.is_none()) {
                true => STEPS
                    .iter()
                    .position(|s| rows.len() as u64 <= s.0 && tokens <= s.1 && tries <= s.2),
                false => None,
            };
            let holds = step.map(|s| STEPS[s]);
            assert!(
                holds.is_none_or(|(requests, places, _)| Some((requests, places)) == size),
                "{} requests without a prompt, {tokens} rows, in a step of {size:?}",
                rows.len()
            );
            let most = holds.map_or(4, |(_, _, usage)| usage + 1);
            let mut line = None;
            for r in rows {
                let prompt = *prompts.get(&r.of).ok_or(Error::other("a row of nobody"))?;
                let wants = *asked
                    .get(&prompt)
                    .ok_or(Error::other("a prompt that nobody sent"))?;
                assert!(
                    line.is_none() || line == line_of(prompt),
                    "a record of two lines"
                );
                line = line_of(prompt);
                let c = line
                    .and_then(|l| all.get_mut(l))
                    .ok_or(Error::other("no line"))?;
                let had = given.entry(r.of).or_default();
                assert!(
                    *had < wants,
                    "request {} runs on with all of its {wants} tokens",
                    r.of
                );
                match r.input {
                    Some(first) => *had += u64::from(first + r.steps == prompt),
                    None => {
                        assert!(
                            *had > 0 && r.steps <= most,
                            "request {}: {} rows of {most}",
                            r.of,
                            r.steps
                        );
                        // The place of its first step, which takes in the last token told. Draft
                        // token `j` stands behind place `at + j - 1`.
                        let at = prompt - 1 + *had;
                        let stay =
                            (1..r.steps).take_while(|j| right(at + j - 1, kind)).count() as u64;
                        (c.tried, c.stayed) = (c.tried + r.steps - 1, c.stayed + stay);
                        c.drafts += u64::from(r.steps > 1);
                        c.places
                            .iter_mut()
                            .take(stay as usize)
                            .for_each(|n| *n += 1);
                        let [stood, not] = c.each.entry(prompt).or_default();
                        (*stood, *not) = (*stood + stay, *not + r.steps - 1 - stay);
                        if let Some(s) = step {
                            c.by_step[s].1 += r.steps - 1;
                        }
                        *had += 1 + stay;
                    }
                }
            }
            let c = line
                .and_then(|l| all.get_mut(l))
                .ok_or(Error::other("a record without a row"))?;
            c.records += 1;
            if let Some(s) = step {
                c.by_step[s].0 += 1;
                c.by_step[s].2 = c.by_step[s].2.max(tries);
            }
            if step.is_some_and(|s| s < 4) {
                c.rows += rows.len() as u64;
            }
        }
        for (of, prompt) in &prompts {
            assert_eq!(
                given.get(of),
                asked.get(prompt),
                "the tokens of request {of}, by its records"
            );
        }
        assert_eq!(prompts.len(), asked.len(), "requests in the log");
        Ok(all)
    }

    /// The memory of process `id` in megabytes, without the files that it reads: the fake GPU's
    /// own, for the most part.
    fn memory(id: u32) -> Result<u64, Error> {
        let status = std::fs::read_to_string(format!("/proc/{id}/status"))?;
        let line = status
            .lines()
            .find_map(|l| l.strip_prefix("RssAnon:"))
            .ok_or(Error::other("no RssAnon"))?;
        let kb: u64 = line
            .trim()
            .trim_end_matches(" kB")
            .parse()
            .map_err(Error::other)?;
        Ok(kb / 1_000)
    }

    /// What the server at `at` counts.
    fn metrics(at: &str) -> Result<String, Error> {
        let (mut to, mut got) = (TcpStream::connect(at)?, String::new());
        to.write_all(b"GET /metrics HTTP/1.1\r\nHost: coral\r\nConnection: close\r\n\r\n")?;
        to.read_to_string(&mut got)?;
        Ok(got)
    }

    /// **The server's own numbers of its draft tokens rose by those of `all`, which follow from its
    /// records and the rule of the draft tokens**, from `before` the lines to `after` them: in
    /// `/metrics` by vLLM's names. Its closing line says the same totals under the engine's own
    /// names.
    fn metrics_match(all: &[Counted; LINES], [before, after]: [&str; 2], closing: &str) {
        let sum = |f: fn(&Counted) -> u64| all.iter().map(f).sum::<u64>();
        let name = |n: &str| format!("vllm:spec_decode_num_{n}_total");
        let mut want = vec![
            (name("drafts"), "draft_steps", None, sum(|c| c.drafts)),
            (
                name("draft_tokens"),
                "draft_tokens_submitted",
                None,
                sum(|c| c.tried),
            ),
            (
                name("accepted_tokens"),
                "draft_tokens_accepted",
                None,
                sum(|c| c.stayed),
            ),
        ];
        let places: [fn(&Counted) -> u64; 3] = [|c| c.places[0], |c| c.places[1], |c| c.places[2]];
        want.extend(places.iter().enumerate().map(|(i, f)| {
            (
                name("accepted_tokens_per_pos"),
                "draft_tokens_accepted_at",
                Some(i),
                sum(*f),
            )
        }));
        for (name, own, place, n) in want {
            let label = place.map_or(String::new(), |i| format!(",position=\"{i}\""));
            let of = |metrics: &str| {
                let is = |l: &&str| {
                    l.starts_with(&format!("{name}{{")) && l.contains(&format!("\"{label}}} "))
                };
                metrics
                    .lines()
                    .find(is)?
                    .split_once("} ")?
                    .1
                    .parse::<u64>()
                    .ok()
            };
            let (from, to) = (of(before), of(after));
            assert_eq!(
                to,
                from.map(|from| from + n),
                "{name}{label}: {from:?} before the lines, and {n} more"
            );
            let to = to.unwrap_or_default();
            let said = format!(
                "{own}{}={to}",
                place.map_or(String::new(), |i| format!("[{i}]"))
            );
            assert!(
                closing.split(' ').any(|c| c == said),
                "not {said}: {closing}"
            );
        }
    }

    /// The requests of the server at `at` that run, and those that wait, by vLLM's names for them.
    fn run_and_wait(at: &str) -> Result<(usize, usize), Error> {
        let got = metrics(at)?;
        let of = |name: &str| {
            let line = got.lines().find(|l| l.starts_with(name))?;
            line.split_once("} ")?.1.parse::<usize>().ok()
        };
        let both = of("vllm:num_requests_running{").zip(of("vllm:num_requests_waiting{"));
        both.ok_or(Error::other(got))
    }

    /// The requests that the server at `at` has.
    fn inside(at: &str) -> Result<usize, Error> {
        run_and_wait(at).map(|(run, wait)| run + wait)
    }

    /// A server with speculative decoding of kind `kind`, all of [`ASKED`], and the close: every
    /// client has the model's own tokens, nothing was refused, and what the run did for each line.
    /// **The first step of a line has its first request alone, and does not end before the server
    /// has them all**, so how many run together is no matter of who comes first. Alone, for behind
    /// a step with prompt tokens the target's policy writes answers alone for as long as that step
    /// took, while no more prompts wait than answers are being written: with half of a line in the
    /// held step the others would wait for as long again. **A request that leaves its length to the
    /// server is taken, and one that is as long as the server says**, where a step tries draft
    /// tokens after its last token: these come before the lines, for their clients leave in the
    /// middle. The request behind them has its answer once no step of theirs is on its way, so the
    /// server's numbers stand still until the first line.
    fn ran(kind: usize) -> Result<[Counted; LINES], Error> {
        let begun = Instant::now();
        let hold =
            std::env::temp_dir().join(format!("coral-drafts-hold-{}-{kind}", std::process::id()));
        let details = ["--enable-prompt-tokens-details", "on"];
        let running = start(
            &[
                &[HOW, KINDS[kind], "--hold", &hold.to_string_lossy()][..],
                &details,
            ]
            .concat(),
        )?;
        let mut heard = BTreeMap::new();
        let ready = begun.elapsed().as_secs();
        // An answer goes out before its request is counted off, and one whose client left is on its
        // way out for a while.
        let nobody_inside = || {
            while inside(&running.at)? > 0 {
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok::<_, Error>(())
        };
        takes_the_longest(&running)?;
        nobody_inside()?;
        assert_eq!(
            answered(&running.at, BEFORE[2], 1)?.0,
            [token(BEFORE[2] - 1)],
            "the request before the lines"
        );
        nobody_inside()?;
        let before = metrics(&running.at)?;
        for line in ASKED {
            nobody_inside()?;
            std::fs::write(&hold, b"")?;
            let all: Vec<_> = std::thread::scope(|s| {
                let at = &running.at;
                let mut sent = vec![];
                // A client that is done by now was refused, and says so below.
                let mut here = Ok(0);
                for (i, (n, m)) in line.iter().enumerate() {
                    sent.push(s.spawn(move || answered(at, *n, *m)));
                    while i == 0 && matches!(here, Ok(0)) && !sent[0].is_finished() {
                        std::thread::sleep(Duration::from_millis(2));
                        here = run_and_wait(at).map(|(run, _)| run);
                    }
                }
                while matches!(here, Ok(n) if n < line.len())
                    && !sent.iter().any(|t| t.is_finished())
                {
                    std::thread::sleep(Duration::from_millis(2));
                    here = inside(at);
                }
                std::fs::remove_file(&hold)?;
                let here = here?;
                assert!(
                    here <= line.len(),
                    "{here} requests inside, of {} clients: one is counted twice",
                    line.len()
                );
                Ok::<_, Error>(
                    sent.into_iter()
                        .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
                        .collect(),
                )
            })?;
            for ((prompt, more), got) in line.iter().zip(all) {
                let want: Vec<u64> = (0..*more).map(|i| token(prompt - 1 + i)).collect();
                let (tokens, usage) = got?;
                assert_eq!(
                    tokens, want,
                    "drafts {}: the client with a prompt of {prompt} tokens",
                    KINDS[kind]
                );
                heard.insert(*prompt, usage);
            }
        }
        let held = memory(running.server.0.id())?;
        let metrics = metrics(&running.at)?;
        let (said, code, written) = running.ended()?;
        assert_eq!(code, Some(0), "{said:#?}");
        let counts = said
            .iter()
            .find(|l| l.starts_with("coral-server: counts "))
            .ok_or(Error::other("no counts"))?;
        for none in [
            "records_refused=0",
            "batches_retried_without_drafts=0",
            "passes_refused=0",
        ] {
            assert!(counts.split(' ').any(|c| c == none), "not {none}: {counts}");
        }
        let all = counted(&written, kind)?;
        metrics_match(&all, [&before, &metrics], counts);
        for (prompt, usage) in all.iter().flat_map(|c| &c.each) {
            assert_eq!(
                heard.get(prompt),
                Some(usage),
                "drafts {}: a reply behind {prompt} tokens",
                KINDS[kind]
            );
        }
        for (line, c) in ASKED.iter().zip(&all) {
            println!(
                "drafts {}, {} clients: {c:?}, none refused",
                KINDS[kind],
                line.len()
            );
        }
        println!(
            "drafts {}: ready after {ready} s, closed after {} s, {held} MB held at the end",
            KINDS[kind],
            begun.elapsed().as_secs()
        );
        Ok(all)
    }

    /// What holds of a run of any kind: each line tried draft tokens, and none in the step with a
    /// token of each request. Up to 8 requests ran the four small steps alone, with more than one
    /// draft token each. Of 12, 24 and 32 requests some records had more than 8, and those tried
    /// three draft tokens of a request in the step for so many.
    fn of_any_kind(all: &[Counted; LINES]) {
        for (line, c) in ASKED.iter().zip(all) {
            let small: u64 = c.by_step[..4].iter().map(|s| s.1).sum();
            assert!(
                small > 0 && c.by_step[4].1 == 0,
                "{} clients: {c:?}",
                line.len()
            );
            let Some(wide) = STEPS.iter().skip(5).position(|s| line.len() as u64 <= s.0) else {
                panic!("no step")
            };
            if line.len() > 8 {
                let own = c.by_step[5 + wide];
                assert!(own.0 > 0 && own.2 == 3, "{} clients: {c:?}", line.len());
                continue;
            }
            assert!(
                c.by_step[4..].iter().all(|s| s.0 == 0),
                "{} clients: {c:?}",
                line.len()
            );
            // With one draft token each, no more than the rows. How many clients share a record
            // does not matter.
            assert!(small > c.rows, "{} clients: {c:?}", line.len());
        }
    }

    /// The tokens of the longest request of line `line`: its steps, if no draft token stays.
    fn longest(line: usize) -> usize {
        ASKED[line]
            .iter()
            .filter_map(|x| usize::try_from(x.1).ok())
            .max()
            .unwrap_or(0)
    }

    /// **From the boot to the close, with every fifth draft token wrong**: for one request, for
    /// eight, twelve, twenty-four and thirty-two, who end one after another. Some stay and some go
    /// back, no token is another one, and there are fewer steps than tokens.
    fn some_draft_tokens_stay_and_some_go_back() -> Result<(), Error> {
        let all = ran(1)?;
        of_any_kind(&all);
        for (line, c) in all.iter().enumerate() {
            assert!(
                0 < c.stayed && c.stayed < c.tried && c.records < longest(line),
                "{c:?}"
            );
        }
        Ok(())
    }

    /// The same where no draft token is wrong: none goes back.
    fn matching_draft_tokens_all_stay() -> Result<(), Error> {
        let all = ran(0)?;
        of_any_kind(&all);
        for (line, c) in all.iter().enumerate() {
            assert!(c.stayed == c.tried && c.records < longest(line), "{c:?}");
        }
        Ok(())
    }

    /// The control, where every draft token is wrong: none stays, each client has the same tokens,
    /// and there are as many steps as tokens at least.
    fn mismatched_draft_tokens_change_no_token() -> Result<(), Error> {
        let all = ran(2)?;
        of_any_kind(&all);
        for (line, c) in all.iter().enumerate() {
            assert!(c.stayed == 0 && c.records >= longest(line), "{c:?}");
        }
        Ok(())
    }

    /// **One fault a step, each refused before the server listens, by the step that it is of**: a
    /// kernel with another one's code, a plan without its last unit, and a kernel whose code no
    /// file brings. The control is the starts above, which are the same but for the fault.
    fn one_fault_a_step_is_refused_by_that_step() -> Result<(), Error> {
        let faults = [
            ("contract", not_as_declared()),
            ("undeclared", not_made_for()),
            ("plan", "the H100 did not open: Plan"),
            ("code", "no file that was opened has the code of a launch"),
        ];
        let said: Vec<_> = std::thread::scope(|s| {
            let all: Vec<_> = faults
                .iter()
                .map(|(plant, _)| s.spawn(move || refused(plant)))
                .collect();
            all.into_iter()
                .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
                .collect()
        });
        let mut wrong = vec![];
        for ((plant, words), got) in faults.iter().zip(said) {
            let (code, said) = got?;
            let last = said.lines().last().unwrap_or_default();
            println!("{plant}: {code:?}: {last}");
            if code != Some(coral_server_command::REFUSED) || !last.contains(words) {
                wrong.push(format!(
                    "{plant}: {code:?}: {last}\n    has to say: {words}"
                ));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        Ok(())
    }
}
