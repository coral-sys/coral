//! **The server of Qwen3.6-35B-A3B on its FP8 weights, without draft tokens, on the fake NVIDIA
//! driver** (compiled only with `--cfg coral_fake_driver`): whole starts of its target over the
//! source of its root, chats whose later questions go on from kept pages and a kept state
//! (`support/chats_again.rs`), requests that take every size of a step, planted faults that are
//! each refused by the step that they are of, and the close. Two of the 40 layers, one recurrent
//! and one that attends, at the published widths. The one with draft tokens is
//! `fake_serve_h100_fp8_speculative.rs`.
//!
//! It is its own server (`support/own_server.rs`). Most of a start is to write, hash, check and
//! load the weights. So `RUSTFLAGS="--cfg coral_fake_driver" cargo test --features only-by-run-sh
//! --test fake_serve_h100_fp8` runs the first three tests alone, and `-- --all` all of them, one by
//! one: `-- <part of a name>`. Two more starts of the same server have a program beside this one,
//! `fake_serve_h100_fp8_wait.rs`, so that the starts share out their seconds.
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
#[path = "support/served_h100_fp8.rs"]
#[allow(dead_code, reason = "what the other program of this server asks for")]
mod served;
#[cfg(coral_fake_driver)]
pub use served::*;
#[cfg(coral_fake_driver)]
#[path = "support/kept_judged.rs"]
mod kept_judged;
#[cfg(coral_fake_driver)]
#[path = "support/kept_restores.rs"]
mod kept_restores;
#[cfg(coral_fake_driver)]
#[path = "support/kept_transfers.rs"]
mod kept_transfers;
#[cfg(coral_fake_driver)]
#[path = "support/last_page.rs"]
mod last_page;

#[cfg(coral_fake_driver)]
#[path = "support/long_writer.rs"]
mod long_writer;
#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    use chats_again::{
        cut, go_on, steady, ALIKE_50_MS_APART, ALIKE_5_MS_APART, ALIKE_AT_ONCE, ALIKE_IN_TURNS,
        EACH_ITS_OWN, WITHOUT_A_CACHE,
    };
    use kept_transfers::{a_long_chat_in, two_come_back_in, Beside, First, Two};
    const ALL: &[(&str, own_server::Test)] = &[
        ("it_starts_as_a_served_build_does", || {
            chats_again::as_served(&[])
        }),
        (
            "requests_take_every_size_of_a_step",
            tests::requests_take_every_size_of_a_step,
        ),
        (
            "host_cache_more_places_than_a_driver_pins_buffers",
            tests::more_places_than_a_driver_pins_buffers,
        ),
        ("chats_go_on", || go_on(ALIKE_AT_ONCE, &[])),
        ("newcomers_beside_long_answers_are_read_soon", || {
            long_writer::newcomers_are_read(&[])
        }),
        ("steady_records_are_written_before_the_wait", || steady(&[])),
        ("chats_with_nothing_in_common_go_on", || {
            go_on(EACH_ITS_OWN, &[])
        }),
        ("chats_that_begin_5_ms_apart_go_on", || {
            go_on(ALIKE_5_MS_APART, &[])
        }),
        ("chats_that_begin_50_ms_apart_go_on", || {
            go_on(ALIKE_50_MS_APART, &[])
        }),
        ("chats_that_begin_in_turns_go_on", || {
            go_on(ALIKE_IN_TURNS, &[])
        }),
        ("resting_chats_go_on_from_their_own_places", || {
            kept_transfers::on_device(8)
        }),
        ("device_cache_fault_a_kept_state_of_another_chat", || {
            kept_transfers::device_fault_is_red(8)
        }),
        (
            "device_cache_nothing_is_found_behind_a_fault_at_the_first_word",
            kept_transfers::a_broken_first_token_leaves_nothing,
        ),
        (
            "device_cache_each_chat_goes_on_when_all_places_are_taken",
            kept_transfers::all_places_are_taken,
        ),
        (
            "host_cache_pages_bring_the_plans_that_copy",
            tests::host_cache_pages_bring_the_plans_that_copy,
        ),
        ("host_cache_chats_come_back_with_their_own_places", || {
            kept_transfers::after_restore(8, false)
        }),
        ("host_cache_clients_leave_while_their_places_come", || {
            kept_transfers::after_restore(8, true)
        }),
        (
            "host_cache_one_chat_alone_comes_back_twice_by_slow_copies",
            kept_transfers::comes_back_twice,
        ),
        (
            "host_cache_a_transfer_of_three_records_ends_with_its_last",
            kept_transfers::a_transfer_of_three_records,
        ),
        ("host_cache_two_chats_ask_for_one_text", || {
            kept_transfers::two_come_back(kept_transfers::Two::OneText)
        }),
        ("host_cache_two_chats_and_the_first_one_leaves", || {
            kept_transfers::two_come_back(kept_transfers::Two::Leaves)
        }),
        ("host_cache_two_chats_begin_with_the_same_words", || {
            kept_transfers::two_come_back(kept_transfers::Two::OneBeginning)
        }),
        (
            "host_cache_a_cut_text_goes_on_from_the_host",
            kept_restores::a_cut_text_goes_on_from_the_host,
        ),
        ("host_cache_a_third_chat_brings_the_state_alone", || {
            kept_restores::a_state_comes_alone(false)
        }),
        ("host_cache_who_leaves_while_his_state_comes_alone", || {
            kept_restores::a_state_comes_alone(true)
        }),
        (
            "host_cache_a_state_is_copied_before_its_unit_is_given_on",
            kept_restores::a_state_goes_out_before_its_unit,
        ),
        // The two ends in either order, where the copies have a queue of their own: two restores at
        // once, one of a state alone, one that is given up while its copy runs, and one without a
        // unit to spare.
        ("transfer_order_two_restores_steps_first", || {
            two_come_back_in(Two::OneBeginning, First::Steps)
        }),
        ("transfer_order_two_restores_copies_first", || {
            two_come_back_in(Two::OneBeginning, First::Copies)
        }),
        ("transfer_order_a_state_alone_steps_first", || {
            two_come_back_in(Two::OneText, First::Steps)
        }),
        ("transfer_order_a_state_alone_copies_first", || {
            two_come_back_in(Two::OneText, First::Copies)
        }),
        ("transfer_order_given_up_steps_first", || {
            two_come_back_in(Two::Leaves, First::Steps)
        }),
        ("transfer_order_given_up_copies_first", || {
            two_come_back_in(Two::Leaves, First::Copies)
        }),
        ("transfer_order_no_unit_steps_first", || {
            a_long_chat_in(Beside::FullOfStates, Some(First::Steps))
        }),
        ("transfer_order_no_unit_copies_first", || {
            a_long_chat_in(Beside::FullOfStates, Some(First::Copies))
        }),
        ("host_cache_a_long_chat_alone", || {
            kept_transfers::a_long_chat_comes_back(kept_transfers::Beside::Nobody)
        }),
        ("host_cache_a_long_chat_beside_others", || {
            kept_transfers::a_long_chat_comes_back(kept_transfers::Beside::Short)
        }),
        ("host_cache_a_long_chat_waits_for_room", || {
            kept_transfers::a_long_chat_comes_back(kept_transfers::Beside::Full)
        }),
        (
            "host_cache_a_full_card_waits_for_no_copy_that_will_not_go",
            || kept_transfers::a_long_chat_comes_back(kept_transfers::Beside::FullWithRoom),
        ),
        (
            "host_cache_a_card_whose_units_are_all_taken_goes_on",
            || kept_transfers::a_long_chat_comes_back(kept_transfers::Beside::FullOfStates),
        ),
        (
            "host_cache_both_full_and_a_large_question",
            kept_transfers::both_full_and_a_large_question,
        ),
        ("host_cache_a_last_page_without_a_copy", || {
            last_page::what_it_said_since_its_copy_stays(64, 1)
        }),
        ("host_cache_three_last_pages_without_a_copy", || {
            last_page::what_it_said_since_its_copy_stays(64, 3)
        }),
        ("host_cache_last_page_ring", || {
            last_page::a_ring_of_chats_is_served(64, [3, 3, 3], true, &[])
        }),
        ("host_cache_last_page_ring_with_long_answers", || {
            last_page::a_ring_of_chats_is_served(64, [8, 200, 200], true, &[])
        }),
        ("host_cache_room_3_chats_that_fit_pay_no_copy", || {
            kept_transfers::chats_with_room(3)
        }),
        ("host_cache_room_8_chats_that_fit_pay_no_copy", || {
            kept_transfers::chats_with_room(8)
        }),
        ("host_cache_room_with_32_chats", || {
            kept_transfers::chats_without_room(32)
        }),
        (
            "host_cache_one_page_each_way",
            kept_transfers::one_page_each_way,
        ),
        (
            "host_cache_who_waits_for_his_copy_leaves",
            kept_transfers::host_cache_who_waits_for_his_copy_leaves,
        ),
        ("host_cache_with_32_clients", || {
            kept_transfers::after_restore(32, false)
        }),
        ("host_cache_a_copy_that_fails_back", || {
            kept_transfers::a_copy_fails("copy-fails")
        }),
        ("host_cache_a_copy_that_fails_out", || {
            kept_transfers::a_copy_fails("copy-out-fails")
        }),
        ("host_cache_among_others_a_copy_fails_back", || {
            kept_transfers::a_copy_fails_among_others("copy-fails", 8)
        }),
        ("host_cache_among_others_a_copy_fails_out", || {
            kept_transfers::a_copy_fails_among_others("copy-out-fails", 8)
        }),
        ("host_cache_fault_wrong_source", || {
            kept_transfers::restore_fault_is_red("wrong-source")
        }),
        ("host_cache_fault_never_filled", || {
            kept_transfers::restore_fault_is_red("never-filled")
        }),
        ("host_cache_fault_filled_between", || {
            kept_transfers::restore_fault_is_red("filled-between")
        }),
        ("host_cache_fault_target_twice", || {
            kept_transfers::restore_fault_is_red("target-twice")
        }),
        ("host_cache_fault_nothing_back", || {
            kept_transfers::restore_fault_is_red("nothing-back")
        }),
        ("host_cache_fault_no_memory_back", || {
            kept_transfers::restore_fault_is_red("no-memory-back")
        }),
        ("host_cache_fault_no_convolution_back", || {
            kept_transfers::restore_fault_is_red("no-convolution-back")
        }),
        ("host_cache_fault_no_last_page_back", || {
            kept_transfers::restore_fault_is_red("no-last-page-back")
        }),
        ("host_cache_fault_end_told_early", || {
            kept_transfers::restore_fault_is_red("end-told-early")
        }),
        ("chats_without_a_cache_begin_anew", || {
            go_on(ALIKE_AT_ONCE, &WITHOUT_A_CACHE)
        }),
        (
            "a_chat_that_was_cut_goes_on_from_the_state_on_its_way",
            || cut(&[]),
        ),
        (
            "who_sits_together_holds_no_more_than_the_words_of_the_start",
            tests::who_sits_together_holds_no_more_than_the_words_of_the_start,
        ),
        (
            "one_fault_a_step_is_refused_by_that_step",
            tests::one_fault_a_step_is_refused_by_that_step,
        ),
    ];
    let more = std::env::args()
        .skip(1)
        .any(|a| a == "--all" || !a.starts_with("--"));
    own_server::main(if more { ALL } else { &ALL[..3] }, serve)
}

#[cfg(not(coral_fake_driver))]
fn main() {}

#[cfg(coral_fake_driver)]
mod tests {
    use crate::fake_server::ask;
    use crate::own_server::{command, listening, refused, refused_with, start};
    use coral_plan_devices::declared::{no_origin, not_as_declared};
    use std::collections::BTreeMap;
    use std::io::Error;

    /// The sizes of a step that the target has, in the order of the plans.
    const SIZES: [(u64, u64); 12] = [
        (1, 1),
        (2, 2),
        (4, 4),
        (8, 8),
        (16, 16),
        (24, 24),
        (32, 32),
        (32, 512),
        (32, 2048),
        (32, 4096),
        (32, 6144),
        (32, 8192),
    ];

    /// A request with a prompt of `tokens` tokens, its first one `from`, and `more` tokens asked
    /// for.
    fn asks(from: usize, tokens: usize, more: usize) -> String {
        let prompt: Vec<String> = (0..tokens)
            .map(|i| (1 + (from + i) % 1_000).to_string())
            .collect();
        let head = format!(
            r#"{{"prompt":[{}],"max_tokens":{more},"temperature":0,"#,
            prompt.join(",")
        );
        head + r#""ignore_eos":true,"return_token_ids":true}"#
    }

    /// `n` requests at once, each of `tokens` tokens, whose beginnings are those of no other
    /// length, so nothing of them is found again: each is answered with every token that it asked
    /// for.
    fn answered(at: &str, n: usize, tokens: usize, more: usize) -> Result<(), Error> {
        let all: Vec<_> = std::thread::scope(|s| {
            let sent: Vec<_> = (0..n)
                .map(|i| s.spawn(move || ask(at, &asks(tokens + i, tokens, more))))
                .collect();
            sent.into_iter()
                .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
                .collect()
        });
        for got in all {
            let got = got?;
            let made = format!(r#""completion_tokens":{more}"#);
            if !got.starts_with("HTTP/1.1 200") || !got.contains(&made) {
                return Err(Error::other(format!(
                    "{n} requests of {tokens} tokens: {got}"
                )));
            }
        }
        println!("{n} requests of {tokens} tokens: answered");
        Ok(())
    }

    /// **From the boot to the close, with every one of the 12 step plans run**: prompts of one
    /// token, of one piece and of several, alone, and then 2 to 32 requests at once. The server's
    /// record log says which plan each step ran.
    pub fn requests_take_every_size_of_a_step() -> Result<(), Error> {
        let kernels = (coral_qwen36_h100_fp8::H100_QWEN36_FP8.catalog)();
        let sizes: Vec<_> = kernels
            .classes_on(1)
            .unwrap_or_default()
            .iter()
            .map(|c| (c.requests, c.tokens))
            .collect();
        assert_eq!(sizes, SIZES, "the target's own sizes");
        let running = start(&[])?;
        // None of these begins as another one does: with the state after a prompt kept, the longer
        // one would run the rest alone.
        for tokens in [1, 65, 500, 1_990, 2_700, 5_000, 7_500] {
            answered(&running.at, 1, tokens, 4)?;
        }
        for users in [2, 3, 4, 7, 8, 16, 24, 32] {
            answered(&running.at, users, 20, 6)?;
        }
        // Tokens behind long texts.
        for users in [2, 3, 4, 7, 8, 16, 24] {
            answered(&running.at, users, 2_600, 12)?;
        }
        answered(&running.at, 32, 500, 6)?;
        answered(&running.at, 1, 12_000, 4)?;
        // The end of a prompt alone, and a page of tokens beside those of others.
        std::thread::scope(|s| {
            let others = s.spawn(|| answered(&running.at, 24, 5, 60));
            for _ in 0..4 {
                answered(&running.at, 1, 60, 4)?;
            }
            others
                .join()
                .unwrap_or_else(|_| Err(Error::other("a panic")))
        })?;
        let (last, code, written) = running.stop()?;
        assert_eq!(code, Some(0), "{last}");
        // `REC <record> <plan> ..`: the serving plans come first, in the order of the sizes.
        let mut ran = BTreeMap::<&str, usize>::new();
        for l in written.lines().filter(|l| l.starts_with("REC ")) {
            *ran.entry(l.split(' ').nth(2).unwrap_or_default())
                .or_default() += 1;
        }
        println!("records by plan: {ran:?}");
        for (q, size) in SIZES.iter().enumerate() {
            assert!(
                ran.contains_key(q.to_string().as_str()),
                "no step of {size:?}: {ran:?}"
            );
        }
        Ok(())
    }

    /// **A start with places in the host's memory has the plans that copy, on a queue of their own,
    /// and one without has none.** Beside the plans that every start has these are one that brings
    /// back, two that copy a state, one each way, and those that copy 1, 8 and 32 pages out, of
    /// which a start has the ones that its places can take.
    pub fn host_cache_pages_bring_the_plans_that_copy() -> Result<(), Error> {
        let plans = |args: &[&str]| -> Result<usize, Error> {
            let running = start(args)?;
            // On an H100 a probe saw that such copies read what they should.
            assert!(
                !running
                    .said
                    .iter()
                    .any(|l| l.contains("was seen on a card of another kind only")),
                "{:?}",
                running.said
            );
            // Which queue the copies have is said where there are any, and it is one of their own.
            let queue = |l: &&String| l.contains("offload to the host cache and restore");
            let told: Vec<&String> = running.said.iter().filter(queue).collect();
            let host_cache = args.contains(&"--host-cache-pages");
            let own = |l: &&String| l.ends_with(" have a queue of their own, the copy stream");
            assert!(
                told.len() == usize::from(host_cache) && told.iter().all(own),
                "{host_cache}: {told:?}"
            );
            let line = |l: &String| {
                l.split_once(" plans for 1 GPUs")?
                    .0
                    .rsplit(' ')
                    .next()?
                    .parse()
                    .ok()
            };
            let all = running.said.iter().find_map(line);
            let (last, code, _) = running.stop()?;
            assert_eq!(code, Some(0), "{last}");
            all.ok_or(Error::other("no line says how many plans there are"))
        };
        let without = plans(&["--pages", "40"])?;
        for (places, more) in [("512", 6), ("31", 5), ("1", 4)] {
            let with = plans(&["--pages", "40", "--host-cache-pages", places])?;
            println!("{without} plans, and {with} with {places} places in the host's memory");
            assert_eq!(with, without + more, "{places} places");
        }
        // Without a prefix cache nobody could rest there.
        let (code, said) = refused_with(&[
            "--pages",
            "40",
            "--host-cache-pages",
            "31",
            "--prefix-cache",
            "off",
        ])?;
        let last = said.lines().last().unwrap_or_default();
        assert!(
            code == Some(coral_server_command::REFUSED)
                && last.contains("--host-cache-pages 31: no conversation would be offloaded"),
            "{code:?}: {last}"
        );
        Ok(())
    }

    /// **A start with more places than a driver pins buffers at once** (`recorder::MOST_PINNED`):
    /// it listens, and it ends well. As it stops it says how much of the host's memory goes back,
    /// before its counts and its closing line.
    pub fn more_places_than_a_driver_pins_buffers() -> Result<(), Error> {
        let places = (coral_ffi_fakes::recorder::MOST_PINNED + 1_000).to_string();
        let (mut last, code, _) =
            start(&["--pages", "40", "--host-cache-pages", &places])?.ended()?;
        assert_eq!(code, Some(0), "{last:?}");
        let (Some(closing), Some(counts)) = (last.pop(), last.pop()) else {
            return Err(Error::other(
                "it did not say its counts and its closing line",
            ));
        };
        assert_eq!(closing, "coral-server: received SIGTERM, closing");
        assert!(counts.starts_with("coral-server: counts "), "{counts}");
        let memory = last.pop().unwrap_or_default();
        let gb: u64 = memory
            .strip_prefix("coral-server: nothing is served any more; ")
            .and_then(|l| l.split_once(" GB of the host's memory go back"))
            .and_then(|(gb, _)| gb.parse().ok())
            .ok_or_else(|| {
                Error::other(format!(
                    "before its counts it does not say how much memory goes back: {memory:?}"
                ))
            })?;
        println!("{places} places are {gb} GB");
        assert!(gb > 0, "{memory}");
        Ok(())
    }

    /// **`--running-tokens` bounds how many requests run together**: each of six clients has 320
    /// tokens in all, which are 5 pages, and needs 256 tokens to spare, which are 4 pages. Within
    /// 1,280 tokens, which are 20 pages, no more than two of them run together, and all are
    /// answered. Without the option all six run together, as eight do in
    /// `requests_take_every_size_of_a_step`.
    pub fn who_sits_together_holds_no_more_than_the_words_of_the_start() -> Result<(), Error> {
        // With steps that take a while all six are there before the first one ends.
        let mut server = command(&["--running-tokens", "1280"])?;
        server.env("CORAL_HOST_STEP_US", "5000");
        let running = listening(server)?;
        let told = "a request runs beside others only while all of them hold, with some tokens to spare for each, no more than 1280 tokens";
        assert!(
            running.said.iter().any(|l| l.contains(told)),
            "{:?}",
            running.said
        );
        answered(&running.at, 6, 300, 20)?;
        let (last, code, written) = running.stop()?;
        assert_eq!(code, Some(0), "{last}");
        // `REC <record> <plan> <row>..`: who ran in each step.
        let rows = written
            .lines()
            .filter(|l| l.starts_with("REC "))
            .map(|l| l.split(' ').skip(3).count());
        let most = rows.max();
        println!("within 1280 tokens: {most:?} at once");
        assert_eq!(most, Some(2), "requests in one step");
        Ok(())
    }

    /// **One fault a step, each refused before the server listens, by the step that it is of**: a
    /// kernel with another one's code, a plan without its last unit, and a kernel whose code no
    /// file brings. The control is the start above, which is the same but for the fault.
    pub fn one_fault_a_step_is_refused_by_that_step() -> Result<(), Error> {
        let faults = [
            ("contract", not_as_declared()),
            ("undeclared", no_origin()),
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
