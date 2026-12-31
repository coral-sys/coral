//! **DeepSeek-V4 with tokens that its own drafter proposes, served on four H100s, on the fake
//! NVIDIA driver and the fake NCCL** (compiled only with `--cfg coral_fake_driver`): a whole start
//! of the target `h100-deepseek4-drafts` over the source of its root, with one layer of each kind
//! at the published widths and the drafter's three, chats of 3 to 4,000 tokens, alone and twelve at
//! once, and the close. Prompts go in by pieces. The contracts are let in as in a start for tests,
//! since none was tested.
//!
//! What it does not show: that a kernel computes a token, so whether a draft token is ever right
//! for its reason, that a sum adds the parts of four GPUs, anything of the real NCCL, a weight
//! (each is zero but for the scales), or the load of 43 layers.
//!
//! It is its own server (`support/own_server.rs`), of up to 82 GB of memory: `RUSTFLAGS="--cfg
//! coral_fake_driver" cargo test --features only-by-run-sh --test fake_serve_h100_deepseek4_drafts
//! [part of a name]`. **Asked by hand, never at a merge**: a start takes minutes, most of them to
//! hash the weights and to lay the experts of four layers in tiles, and up to its refusal for
//! memory alone it takes minutes of a processor. So it stands in a folder, where `run.sh` collects
//! no program; `run.sh` compiles it and has clippy look at it. Its tests run one behind the other,
//! for their memory.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]
#![allow(clippy::panic, reason = "a test: it fails loudly")]

#[cfg(coral_fake_driver)]
extern crate coral_device_h100 as real_h100;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_h100;

// What the root names of its startup, and takes from this program.
#[cfg(coral_fake_driver)]
pub use h100_server::H100Target;
#[cfg(coral_fake_driver)]
pub use real_h100::{a_step_is_late, constants, pins};
/// The kernels that the root names: made up from its plans, whose stand-ins no card declares.
#[cfg(coral_fake_driver)]
pub use coral_test_plans::made_up::Kernels as H100Kernels;

/// The root that this program's server runs, by its own source.
#[cfg(coral_fake_driver)]
#[path = "../support/root_h100_deepseek4.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a root's calls and names that this program does not use"
)]
mod root;

#[cfg(coral_fake_driver)]
#[path = "../support/fake_server.rs"]
mod fake_server;
#[cfg(coral_fake_driver)]
#[path = "../support/h100_server.rs"]
#[allow(dead_code, reason = "the faults of a start on one GPU")]
mod h100_server;
#[cfg(coral_fake_driver)]
#[path = "../support/own_server.rs"]
#[allow(dead_code, reason = "the starts that are not refused by a plant")]
mod own_server;

/// The tokens that the fake GPU samples, by which a client knows what it has to read; and the chats
/// that come back.
#[cfg(coral_fake_driver)]
#[path = "../support/token_of_place.rs"]
#[allow(dead_code, reason = "what the servers of other models ask of it")]
mod sampler;
#[cfg(coral_fake_driver)]
#[path = "../support/chats_again.rs"]
#[allow(dead_code, reason = "how else the chats can begin")]
mod chats_again;
#[cfg(coral_fake_driver)]
#[path = "../support/shared_prefixes.rs"]
#[allow(dead_code, reason = "the scripts of other models")]
mod shared_prefixes;

/// Who comes while others write long answers.
#[cfg(coral_fake_driver)]
#[path = "../support/long_writer.rs"]
#[allow(
    dead_code,
    reason = "the servers that write few tokens of an answer in a step"
)]
mod long_writer;

/// The target with one layer of each of its four kinds, and the drafter behind them.
#[cfg(coral_fake_driver)]
fn small() -> Result<coral_fake_driver::h100::SmallServed, String> {
    use coral_deepseek4_h100::{GPUS, H100_DEEPSEEK4_DRAFTS};
    use coral_test_plans::v4_slice::one_of_each_make;
    coral_fake_driver::h100::of_its_launches_on(GPUS, H100_DEEPSEEK4_DRAFTS, one_of_each_make()?)
}

/// How the line begins by which the server says at its end what the fake driver captured.
#[cfg(coral_fake_driver)]
const GRAPHS_LAID: &str = "the captured graphs: ";

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    const ALL: &[(&str, own_server::Test)] = &[
        (
            "a_card_without_memory_ends_the_start_on_all_four",
            tests::without_memory,
        ),
        ("one_client_hears_eight_words", tests::first_words),
        (
            "a_text_goes_on_behind_the_drafters_tokens",
            tests::text_behind_the_drafter,
        ),
        (
            "one_client_takes_its_text_in_the_step_of_twelve",
            tests::one_clients_text,
        ),
        (
            "a_text_behind_a_wrong_draft_token_goes_with_it",
            tests::text_behind_a_wrong_draft_token,
        ),
        (
            "a_drafter_misses_no_step_where_its_pages_leave",
            tests::where_pages_leave,
        ),
        (
            "a_long_prompt_goes_in_by_steps_of_4096_rows",
            tests::long_prompt,
        ),
        ("four_cards_answer_chats_of_3_to_1900_words", tests::answers),
        (
            "chats_come_back_with_every_fifth_draft_token_wrong",
            tests::come_back,
        ),
        (
            "thirty_two_clients_come_back_each_with_a_request_slot",
            tests::many_come_back,
        ),
        (
            "chats_that_come_together_read_a_long_beginning_once",
            tests::concurrent_requests_share_a_prefix_once,
        ),
        (
            "more_clients_than_seats_name_no_length_and_hang_up",
            tests::hang_up,
        ),
        (
            "a_long_answer_beside_many_chats_leaves_its_question_to_be_found",
            tests::found_behind_a_long_answer,
        ),
        ("newcomers_beside_long_answers_are_read_soon", || {
            long_writer::newcomers_are_read_beside(&tests::START, 3)
        }),
    ];
    own_server::one_behind_the_other(ALL, |args| {
        sampler::draft_tokens_by_the_sampler();
        let ended = sampler::serve(args);
        let laid = coral_ffi_fakes::graph::calls_beside();
        let two: Vec<_> = laid.iter().filter(|(_, beside)| *beside > 0).collect();
        eprintln!(
            "{GRAPHS_LAID}{} of {} have calls beside each other: {two:?}",
            two.len(),
            laid.len()
        );
        ended
    })
}

#[cfg(not(coral_fake_driver))]
fn main() {}

#[cfg(coral_fake_driver)]
mod tests {
    use crate::chats_again::{count, go_on, none_refused, went, ALIKE_AT_ONCE, HANG_UP};
    use crate::fake_server::ask;
    use crate::own_server::{refused_with, start};
    use crate::sampler::{token, HOW, KINDS};
    use std::io::Error;

    /// The start: on the four GPUs, with the root's own list of tested contracts, which has none.
    pub const START: [&str; 2] = ["--gpus", "0,1,2,3"];

    /// A server whose every fifth draft token is wrong, with pages behind the window for the ends
    /// that a later question goes on from.
    const COMES_BACK: [&str; 6] = [
        HOW,
        KINDS[1],
        "--gpus",
        "0,1,2,3",
        "--window-kept-pages",
        "64",
    ];
    /// As many clients as the server has request slots.
    const REQUEST_SLOTS: usize = 32;

    /// **Eight clients come back three times each**, and get the model's tokens whatever the draft
    /// tokens are; a later question goes on from the pages that were kept, in the store that keeps
    /// every page and in the two whose old pages leave.
    pub fn come_back() -> Result<(), Error> {
        go_on(ALIKE_AT_ONCE, &COMES_BACK)
    }

    /// **Two chats that come together after one long beginning read it once.**
    pub fn concurrent_requests_share_a_prefix_once() -> Result<(), Error> {
        let of = crate::shared_prefixes::Alike {
            args: &COMES_BACK,
            shared: 13_000,
            recurrent_states: true,
        };
        crate::shared_prefixes::concurrent_requests_share_a_prefix(of, false)
    }

    /// **Thirty-two clients at once do the same**, one in each request slot.
    pub fn many_come_back() -> Result<(), Error> {
        went(
            ALIKE_AT_ONCE,
            &COMES_BACK,
            REQUEST_SLOTS as u64,
            &|_, counts| {
                let most = count(counts, "requests_running_most");
                let went = most == Some(REQUEST_SLOTS)
                    && count(counts, "passes_refused") == Some(0)
                    && count(counts, "draft_tokens_accepted").is_some_and(|n| n > 0);
                went.then_some(()).ok_or_else(|| {
                    Error::other(format!(
                        "not every client had a request slot at once: {counts}"
                    ))
                })
            },
        )
    }

    /// **No client says how long its answer will be**: forty of them, more than the server has
    /// request slots, count their tokens, hang up and come back three times each. Each request slot
    /// that such a client had is given on, and its next question goes on from the pages that its
    /// chat left.
    pub fn hang_up() -> Result<(), Error> {
        HANG_UP.store(true, std::sync::atomic::Ordering::SeqCst);
        went(ALIKE_AT_ONCE, &COMES_BACK, 40, &|_, counts| {
            println!("clients that hang up: {counts}");
            let went = count(counts, "requests_running_most") == Some(REQUEST_SLOTS)
                && none_refused(counts, "passes_refused");
            went.then_some(()).ok_or_else(|| {
                Error::other(format!("not every request slot was given on: {counts}"))
            })
        })
    }

    /// A chat by its first token, its tokens and how many more are asked for. Its tokens follow one
    /// another, so chats with another first token share no beginning.
    type Chat = (usize, usize, usize);

    /// Asked one behind the other: up to the edges of a block of 4, of one of 128 and of a page;
    /// one behind which the pages of the window go back; the same once more, whose beginning is
    /// shared; a long one; and two over 2,051 tokens, where each card chooses among its part of the
    /// entries of 4 tokens.
    const ALONE: [Chat; 9] = [
        (10, 3, 3),
        (100, 9, 2),
        (200, 126, 8),
        (400, 130, 8),
        (5_000, 300, 20),
        (5_000, 300, 20),
        (20_000, 1_900, 100),
        (70_000, 3_000, 20),
        (80_000, 4_000, 20),
    ];
    /// How many are asked at once, each longer than the one before.
    const AT_ONCE: usize = 12;

    /// What the server at `at` says to `chat`: refused if it is not that many tokens behind that
    /// prompt.
    fn answered(at: &str, (first, tokens, more): Chat) -> Result<(), Error> {
        let prompt = (first..first + tokens)
            .map(|w| w.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let asks = format!(
            r#"{{"prompt":[{prompt}],"max_tokens":{more},"temperature":0,"ignore_eos":true}}"#
        );
        let (begun, got) = (std::time::Instant::now(), ask(at, &asks)?);
        let counted = [
            format!(r#""prompt_tokens":{tokens}"#),
            format!(r#""completion_tokens":{more}"#),
        ];
        if !got.starts_with("HTTP/1.1 200") || !counted.iter().all(|c| got.contains(c)) {
            return Err(Error::other(format!(
                "{tokens} tokens and {more} more: {got}"
            )));
        }
        println!(
            "{tokens} tokens and {more} more: {:.1} s",
            begun.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// The chat with the long answer.
    const LONG: Chat = (100_000, 700, 6_000);
    /// The chats that come meanwhile: more than the two stores with a window have pages, 64 for
    /// idle chats and five for each of 32 request slots. Each leaves the page before its prompt's
    /// end.
    const MEANWHILE: usize = 320;
    /// How many of them are asked at once, and the tokens of each question: two whole pages.
    const BESIDE: usize = 8;
    const SHORT: usize = 256;

    /// **A chat's next question goes on from the end of its last prompt, however long the answer
    /// was.** While one chat gets its answer, [`MEANWHILE`] others are asked and answered; then it
    /// asks again, its first question with other tokens behind it. The server finds all whole pages
    /// of that question. Both stores with a window have to have kept the page before its end, for
    /// without one of them nothing is found.
    ///
    /// The test counts only if the others were all answered before the long answer ended, and says
    /// so if not.
    pub fn found_behind_a_long_answer() -> Result<(), Error> {
        const PAGE: usize = 128;
        let running =
            start(&[&COMES_BACK[..], &["--enable-prompt-tokens-details", "on"]].concat())?;
        let at = &running.at;
        let (first, tokens, more) = LONG;
        let went = std::thread::scope(|s| {
            let long = s.spawn(move || answered(at, LONG));
            let others: Vec<_> = (0..BESIDE)
                .map(|k| {
                    s.spawn(move || {
                        (k..MEANWHILE)
                            .step_by(BESIDE)
                            .try_for_each(|chat| answered(at, (chat * SHORT, SHORT, 2)))
                    })
                })
                .collect();
            others.into_iter().try_for_each(|t| {
                t.join()
                    .unwrap_or_else(|_| Err(Error::other("a client fell")))
            })?;
            let over = long.is_finished();
            long.join()
                .unwrap_or_else(|_| Err(Error::other("the long chat's client fell")))?;
            if over {
                return Err(Error::other(format!(
                    "NOT SHOWN: the answer of {more} tokens ended before the other chats"
                )));
            }
            let prompt = (first..first + tokens)
                .chain(90_000..90_020)
                .map(|w| w.to_string())
                .collect::<Vec<_>>();
            let asks = format!(
                r#"{{"prompt":[{}],"max_tokens":2,"temperature":0,"ignore_eos":true}}"#,
                prompt.join(",")
            );
            let got = ask(at, &asks)?;
            let found = got
                .split(r#""cached_tokens":"#)
                .nth(1)
                .and_then(|n| n.split([',', '}']).next()?.parse().ok());
            let whole = tokens / PAGE * PAGE;
            println!(
                "behind an answer of {more} tokens and {MEANWHILE} chats: {found:?} tokens found again of {whole}"
            );
            (found == Some(whole)).then_some(()).ok_or_else(|| {
                Error::other(format!("{found:?} tokens found again, not {whole}: {got}"))
            })
        });
        let (closing, code, _) = running.ended()?;
        println!("the server ended with {code:?}: {closing:?}");
        went?;
        let counts = closing
            .iter()
            .find(|l| l.starts_with("coral-server: counts "))
            .map_or("", String::as_str);
        if code == Some(coral_server_command::CLEAN) && none_refused(counts, "records_refused") {
            Ok(())
        } else {
            Err(Error::other(format!(
                "the server ended with {code:?}: {closing:?}"
            )))
        }
    }

    /// One client, eight tokens, no step and no pass of the drafter refused, and the end of the
    /// server: the least that says that it starts, drafts and answers.
    pub fn first_words() -> Result<(), Error> {
        let running = start(&START)?;
        let said = answered(&running.at, (100, 9, 8));
        let (closing, code, _) = running.ended()?;
        println!("the server ended with {code:?}: {closing:?}");
        said?;
        let counts = closing
            .iter()
            .find(|l| l.starts_with("coral-server: counts "))
            .map_or("", String::as_str);
        let has = |what: &str| counts.split(' ').any(|w| w == what);
        let drafted = counts.contains(" passes_sent=") && !has("passes_sent=0");
        // A request alone with its six draft tokens has seven rows. In the next larger plan, of 48,
        // a step takes half as long again.
        let size = "plan_executions_by_size[1x7]=";
        let smallest = counts.contains(&format!(" {size}")) && !has(&format!("{size}0"));
        if code == Some(coral_server_command::CLEAN)
            && drafted
            && smallest
            && has("records_refused=0")
            && has("passes_refused=0")
        {
            Ok(())
        } else {
            Err(Error::other(format!(
                "the server ended with {code:?}: {closing:?}"
            )))
        }
    }

    /// The tokens of a prompt that has pieces of its answer, and of the answer behind it.
    const PROMPT: u64 = 1_100;
    const ANSWER: u64 = 700;
    /// An answer that repeats itself: the tokens of this pretend model come again after 800.
    const LONG_ANSWER: u64 = 2_000;
    /// The place behind which the answer begins.
    const FROM: u64 = PROMPT - 1;

    /// The prompt of client `i`: tokens that come nowhere else, and the pieces among them.
    fn with_pieces(i: u64, pieces: &[u64]) -> Vec<u64> {
        let own = |k: u64| 10_000 + 5_000 * i + k;
        let before = PROMPT - 20 - pieces.len() as u64;
        (0..before)
            .map(own)
            .chain(pieces.iter().copied())
            .chain((before..before + 20).map(own))
            .collect()
    }

    /// Pieces of ten tokens of the answer with three wrong ones behind them. They begin twelve
    /// tokens apart in the answer, so some step goes on from the first token of every second one:
    /// six draft tokens of a drafter that is always right, three right ones of the text and two
    /// wrong ones.
    fn with_a_wrong_end() -> Vec<u64> {
        let piece = |j: u64| {
            let from = FROM + 12 * j;
            let end = (0..3).map(move |k| 2_000 + 100 * j + k);
            (from..from + 10).map(token).chain(end)
        };
        (0..50).flat_map(piece).collect()
    }

    /// Pieces that say what a drafter says whose every fifth token is wrong: a step goes on from
    /// each fifth place, behind the wrong token of the step before. Behind the drafter's six, the
    /// fifth of them wrong, a piece goes on with the answer's own tokens.
    fn behind_a_wrong_draft_token() -> Vec<u64> {
        let first = FROM.next_multiple_of(5);
        let piece = |j: u64| {
            let from = first + 5 * j;
            (from - 1..from + 11).map(move |at| token(at) + u64::from(at == from + 4))
        };
        (0..50).flat_map(piece).collect()
    }

    /// Asks a server `args` for the answers behind `chats`, all at once, each a prompt and how many
    /// tokens. Every token has to be the model's. Gives the counts of a server that ended in order
    /// and refused no step.
    fn at_once(args: &[&str], chats: Vec<(Vec<u64>, u64)>) -> Result<String, Error> {
        let running = start(args)?;
        let at = &running.at;
        let said = std::thread::scope(|s| {
            let asked: Vec<_> = chats
                .into_iter()
                .map(|(prompt, more)| {
                    s.spawn(move || crate::chats_again::answered(at, &prompt, more).map(drop))
                })
                .collect();
            asked.into_iter().try_for_each(|t| {
                t.join()
                    .unwrap_or_else(|_| Err(Error::other("a client fell")))
            })
        });
        let (closing, code, _) = running.ended()?;
        let counts = closing
            .iter()
            .find(|l| l.starts_with("coral-server: counts "))
            .map_or("", String::as_str);
        let drafts: Vec<&str> = counts
            .split(' ')
            .filter(|w| w.starts_with("draft_"))
            .collect();
        println!("a text behind the drafter, {args:?}: {}", drafts.join(" "));
        said?;
        let refused = ["records_refused", "passes_refused"];
        let in_order = code == Some(coral_server_command::CLEAN)
            && refused.iter().all(|name| none_refused(counts, name));
        in_order
            .then(|| counts.to_owned())
            .ok_or_else(|| Error::other(format!("the server ended with {code:?}: {closing:?}")))
    }

    /// **The request's own text goes on behind the drafter's six tokens**, in a step that checks up
    /// to eleven: four clients at once, so that a step of 48 rows has room for all. Two have pieces
    /// of their answer in the prompt, with a wrong end, so a step takes tokens of the text and
    /// refuses others; two write so long that their answers repeat themselves. The drafter is
    /// always right here, so every refused token is one of the text. Each client gets the model's
    /// tokens, whoever proposed them.
    ///
    /// Red too if the text gave none: at the 7th place, behind the drafter's six, at the 11th, the
    /// last, and among the refused.
    pub fn text_behind_the_drafter() -> Result<(), Error> {
        let long = |i: u64| (0..300).map(|k| 30_000 + 500 * i + k).collect();
        let counts = at_once(
            &START,
            vec![
                (with_pieces(0, &with_a_wrong_end()), ANSWER),
                (with_pieces(1, &with_a_wrong_end()), ANSWER),
                (long(0), LONG_ANSWER),
                (long(1), LONG_ANSWER),
            ],
        )?;
        let of = |name: &str| count(&counts, name).unwrap_or(0);
        let shown = of("draft_tokens_accepted_at[6]") > 0
            && of("draft_tokens_accepted_at[10]") > 0
            && of("draft_tokens_submitted") > of("draft_tokens_accepted");
        shown.then_some(()).ok_or_else(|| {
            Error::other(format!(
                "NOT SHOWN: no token of the text was accepted, or none refused: {counts}"
            ))
        })
    }

    /// **One request alone has its text's tokens in the step of 12 rows**, not in that of 48: its
    /// last token, six draft tokens and five of the text. Its answer repeats itself. It gets the
    /// model's tokens.
    ///
    /// Red too if no such step ran, or the text gave none at the 7th place or at the 11th.
    pub fn one_clients_text() -> Result<(), Error> {
        let prompt = (0..300).map(|k| 30_000 + k).collect();
        let counts = at_once(&START, vec![(prompt, LONG_ANSWER)])?;
        let sizes: Vec<&str> = counts
            .split(' ')
            .filter(|w| w.starts_with("plan_executions_by_size["))
            .collect();
        println!(
            "one request with its text, the steps by size: {}",
            sizes.join(" ")
        );
        let of = |name: &str| count(&counts, name).unwrap_or(0);
        let shown = of("plan_executions_by_size[1x12]") > 0
            && of("draft_tokens_accepted_at[6]") > 0
            && of("draft_tokens_accepted_at[10]") > 0;
        shown.then_some(()).ok_or_else(|| {
            Error::other(format!(
                "NOT SHOWN: no step of 12 rows ran, or no token of the text was accepted: {counts}"
            ))
        })
    }

    /// **Behind a wrong token of the drafter the text's tokens go with it**, though they are the
    /// model's own at their places: every fifth token of this drafter is wrong, and the prompts
    /// have what it says, with the answer's tokens behind it. Red too if the text gave none, so
    /// that no step had more than the drafter's six a request.
    pub fn text_behind_a_wrong_draft_token() -> Result<(), Error> {
        let pieces = behind_a_wrong_draft_token();
        let chats = (0..4).map(|i| (with_pieces(i, &pieces), ANSWER)).collect();
        let counts = at_once(&COMES_BACK, chats)?;
        let of = |name: &str| count(&counts, name).unwrap_or(0);
        let shown = of("draft_tokens_submitted") > 6 * of("draft_steps")
            && of("draft_tokens_accepted") > 0
            && of("draft_tokens_accepted_at[6]") == 0;
        shown.then_some(()).ok_or_else(|| {
            Error::other(format!(
                "NOT SHOWN: no token of the text was sent, or one was accepted behind a wrong one: {counts}"
            ))
        })
    }

    /// Prompts that end right before, at and right behind the end of a page, in the first four
    /// pages.
    const BORDERS: [usize; 12] = [127, 128, 129, 255, 256, 257, 383, 384, 385, 511, 512, 513];
    /// The tokens of each answer, so many that it crosses the end of a page.
    const ACROSS: usize = 200;

    /// **The drafter proposes behind every step, also where its rows' old pages leave**: it is
    /// always right here and each chat is alone, so a step takes in its six draft tokens or as many
    /// as the answer still wants. Behind the prompt's step that gives the first token, an answer of
    /// [`ACROSS`] then takes a step for each seven of the others. One pass that is missing, at
    /// whatever place of a page, leaves fewer draft tokens.
    pub fn where_pages_leave() -> Result<(), Error> {
        const EACH: usize = 6;
        let running = start(&START)?;
        let said = (0..).zip(BORDERS).try_for_each(|(k, tokens)| {
            answered(&running.at, (10_000 + 2_000 * k, tokens, ACROSS))
        });
        let (closing, code, _) = running.ended()?;
        let counts = closing
            .iter()
            .find(|l| l.starts_with("coral-server: counts "))
            .map_or("", String::as_str);
        println!("the server's counts: {counts}");
        said?;
        let steps = (ACROSS - 1).div_ceil(EACH + 1);
        let want = BORDERS.len() * (ACROSS - 1 - steps);
        let of = |name: &str| count(counts, name);
        let went = code == Some(coral_server_command::CLEAN)
            && of("window_pages_given_back").is_some_and(|n| n > 0)
            && ["records_refused", "passes_refused"]
                .iter()
                .all(|name| none_refused(counts, name))
            && of("draft_tokens_submitted") == Some(want)
            && of("draft_tokens_accepted") == Some(want);
        went.then_some(()).ok_or_else(|| {
            Error::other(format!(
                "{want} draft tokens wanted, each accepted, in {steps} steps of each answer; the server ended with {code:?}: {counts}"
            ))
        })
    }

    /// A prompt of 9,000 tokens and one token behind it take three steps, two of 4,096 rows and one
    /// with the rest: with steps of 2,048 rows it would be five.
    pub fn long_prompt() -> Result<(), Error> {
        let running = start(&START)?;
        let said = answered(&running.at, (90_000, 9_000, 1));
        let (closing, code, _) = running.ended()?;
        said?;
        let counts = closing
            .iter()
            .find(|l| l.starts_with("coral-server: counts "))
            .map_or("", String::as_str);
        println!("the server's counts: {counts}");
        let has = |what: &str| counts.split(' ').any(|w| w == what);
        if code == Some(coral_server_command::CLEAN)
            && has("records_sent=3")
            && has("records_refused=0")
        {
            Ok(())
        } else {
            Err(Error::other(format!(
                "the server ended with {code:?}: {closing:?}"
            )))
        }
    }

    /// Each client has its tokens, no step was refused, the drafter ran and no pass of it was
    /// refused, pages of the windows went back, prompts went in by pieces, so in far fewer records
    /// than they have tokens, and the server ends in order.
    pub fn answers() -> Result<(), Error> {
        let running = start(&START)?;
        let at = &running.at;
        let alone = ALONE.iter().try_for_each(|chat| answered(at, *chat));
        let together = std::thread::scope(|s| {
            let asked: Vec<_> = (0..AT_ONCE)
                .map(|k| {
                    s.spawn(move || answered(at, (40_000 + 1_000 * k, 1 + 37 * k, 10 + 13 * k)))
                })
                .collect();
            asked.into_iter().try_for_each(|t| {
                t.join()
                    .unwrap_or_else(|_| Err(Error::other("a client fell")))
            })
        });
        let (closing, code, log) = running.ended()?;
        // The counts stand before or behind the line of the signal.
        let counts = closing
            .iter()
            .find(|l| l.starts_with("coral-server: counts "))
            .cloned()
            .unwrap_or_default();
        println!("the server's counts: {counts}");
        // Two lines of launches in the graphs of the small steps, and in no other: this server has
        // both kinds.
        let mut laid = closing.iter().map(String::as_str).chain(log.lines());
        let laid = laid.find_map(|l| l.strip_prefix(crate::GRAPHS_LAID));
        println!("the server's graphs: {laid:?}");
        let laid: Vec<usize> = laid
            .unwrap_or_default()
            .split(' ')
            .filter_map(|w| w.parse().ok())
            .take(2)
            .collect();
        if !matches!(laid[..], [two, all] if two > 0 && two < all) {
            return Err(Error::other("NOT SHOWN: no graph has two lines, or each"));
        }
        for l in log
            .lines()
            .filter(|l| l.contains("refused: ") || l.contains("follow from no law"))
        {
            println!("the server's log: {l}");
        }
        alone.and(together)?;
        let count = |name: &str| {
            counts.split(' ').find_map(|w| {
                w.strip_prefix(name)?
                    .strip_prefix('=')?
                    .parse::<usize>()
                    .ok()
            })
        };
        let tokens: usize = ALONE.iter().map(|(_, tokens, _)| tokens).sum();
        let went = count("records_refused") == Some(0)
            && count("window_pages_given_back").is_some_and(|n| n > 0)
            && count("records_sent").is_some_and(|n| n < tokens)
            && count("passes_sent").is_some_and(|n| n > 0)
            && count("passes_refused") == Some(0);
        if code == Some(coral_server_command::CLEAN) && went {
            Ok(())
        } else {
            Err(Error::other(format!(
                "the server ended with {code:?}: {closing:?}"
            )))
        }
    }

    /// The third card has room for small buffers alone, as where another process has its memory:
    /// the start is refused when the first two have given theirs, names that card, and ends by
    /// itself with all four closed. (A card that gives nothing at all is refused where the four
    /// join, by the driver's code.)
    pub fn without_memory() -> Result<(), Error> {
        let (code, said) = refused_with(&[&START[..], &["--plant", "room"]].concat())?;
        let last = said.lines().last().unwrap_or_default();
        println!("the server's last line: {last}");
        if code == Some(coral_server_command::REFUSED)
            && last.contains("refused: ")
            && last.contains("GPU 2 did not give the memory")
        {
            Ok(())
        } else {
            Err(Error::other(format!(
                "the server ended with {code:?}: {said}"
            )))
        }
    }
}
