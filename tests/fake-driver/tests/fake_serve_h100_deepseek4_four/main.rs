//! **DeepSeek-V4 served on four H100s, on the fake NVIDIA driver and the fake NCCL** (compiled only
//! with `--cfg coral_fake_driver`): a whole start of the target `h100-deepseek4` over the source of
//! its root, with one layer of each kind at the published widths, texts of up to 524,288 words,
//! chats of 3 to 4,000 words, alone and twelve at once, and the close. Prompts go in by pieces. The
//! contracts are let in as in a start for tests, since none was tested.
//!
//! What it does not show: that a kernel computes a word, that a sum adds the parts of four GPUs,
//! anything of the real NCCL, a weight (each is zero but for the scales), or the load of 43 layers.
//!
//! It is its own server (`support/own_server.rs`), of up to 82 GB of memory: `RUSTFLAGS="--cfg
//! coral_fake_driver" cargo test --features only-by-run-sh --test fake_serve_h100_deepseek4_four
//! [part of a name]`. **Asked by hand, never at a merge**: a start takes minutes, most of them to
//! hash the weights and to lay the experts of four layers in tiles, and minutes too up to its
//! refusal for memory on a loaded host. So it stands in a folder, where `run.sh` collects no
//! program; `run.sh` compiles it and has clippy look at it. Its tests run one behind the other, for
//! their memory.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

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

/// The target with one layer of each of its four kinds.
#[cfg(coral_fake_driver)]
fn small() -> Result<coral_fake_driver::h100::SmallServed, String> {
    use coral_deepseek4_h100::{GPUS, H100_DEEPSEEK4};
    use coral_test_plans::v4_slice::one_of_each_make;
    coral_fake_driver::h100::of_its_launches_on(GPUS, H100_DEEPSEEK4, one_of_each_make()?)
}

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    const ALL: &[(&str, own_server::Test)] = &[
        (
            "a_card_without_memory_ends_the_start_on_all_four",
            tests::without_memory,
        ),
        ("one_client_hears_eight_words", tests::first_words),
        (
            "a_large_step_leaves_a_card_without_rows_and_reads_behind_pages_that_are_gone",
            tests::uneven_steps,
        ),
        ("four_cards_answer_chats_of_3_to_1900_words", tests::answers),
        ("texts_of_half_a_million_words_are_answered", tests::longest),
    ];
    own_server::one_behind_the_other(ALL, h100_server::serve)
}

#[cfg(not(coral_fake_driver))]
fn main() {}

#[cfg(coral_fake_driver)]
mod tests {
    use crate::fake_server::{ask, Running};
    use crate::own_server::{refused_with, start};
    use std::io::Error;

    /// The start: on the four GPUs, with the root's own list of tested contracts, which has none.
    const START: [&str; 2] = ["--gpus", "0,1,2,3"];

    /// A chat by its first word, its words and how many more are asked for. Its words follow one
    /// another, so chats with another first word share no beginning.
    type Chat = (usize, usize, usize);

    /// Asked one behind the other: up to the edges of a block of 4, of one of 128 and of a page;
    /// one behind which the pages of the window go back; the same once more, whose beginning is
    /// shared; a long one; one that goes over 2,051 words, behind which an index chooses among its
    /// entries of 4 words; and one that has it choose from the first word on.
    const ALONE: [Chat; 10] = [
        (10, 3, 3),
        (100, 9, 2),
        (200, 126, 8),
        (400, 130, 8),
        (5_000, 300, 20),
        (5_000, 300, 20),
        (20_000, 1_900, 100),
        (60_000, 2_048, 8),
        (70_000, 3_000, 20),
        (80_000, 4_000, 20),
    ];
    /// How many are asked at once, each longer than the one before.
    const AT_ONCE: usize = 12;
    /// The full steps by which the second chat of [`UNEVEN`] goes in, each of the size 4,096.
    const FULL: usize = 9;
    /// Asked one behind the other. The first goes in by one step of the size 4,096, of which each
    /// card has 1,024 rows, so the fourth has none, and the third's read those of the two before
    /// it. The second goes in by [`FULL`] steps of that size and one of 1,024, and its answer by
    /// the smallest.
    const UNEVEN: [Chat; 2] = [(10, 2_500, 1), (30_000, FULL * 4_096 + 808, 5)];
    /// What the server counts of them by the steps' sizes: the steps, and the prompt words that
    /// they ran. No other split of the two prompts gives the first row: the second fills [`FULL`]
    /// steps at the most, so the first went in by one.
    const UNEVEN_STEPS: [(&str, usize, usize); 2] = [
        ("32x4096", FULL + 1, 2_500 + FULL * 4_096),
        ("32x1024", 1, 808),
    ];
    /// The pages of 128 words of the second chat behind its last full step. A server whose store of
    /// windows has fewer had given back the text's first ones before that step, and before all
    /// behind it.
    const PAGES_BY_THEN: usize = FULL * 4_096 / 128;
    /// The words that a chat is made of. One of more words goes round, so it has no two pages alike
    /// before its word 128,000.
    const WORDS: usize = 128_000;

    /// What a start for long texts says more: the pages behind a window to keep for next turns, and
    /// that an answer says how many words of its prompt were found again.
    const KEEPS: [&str; 4] = [
        "--window-kept-pages",
        "64",
        "--enable-prompt-tokens-details",
        "on",
    ];
    /// Asked one behind the other: a text of the judged load's middle; a next turn that begins with
    /// all of it; its longest one; and one that is as long as a text may be with its answer.
    const LONG_ALONE: [Chat; 4] = [
        (10, 124_000, 30),
        (10, 125_000, 30),
        (20_000, 513_662, 30),
        (30_000, 524_288 - 20, 20),
    ];
    /// Asked at once: texts of the middle beside short ones, so tables of 1,000 pages and of one
    /// stand in a step.
    const LONG_TOGETHER: [Chat; 6] = [
        (40_000, 124_000, 30),
        (50_000, 300, 200),
        (60_000, 124_000, 30),
        (70_000, 9, 200),
        (80_000, 60_000, 30),
        (90_000, 2_052, 200),
    ];
    /// The words of the first of [`LONG_ALONE`] that the second finds again: its whole pages of 128
    /// words.
    const FOUND: usize = 124_000 / 128 * 128;
    /// One word more than a text may have.
    const TOO_LONG: Chat = (10, 524_288, 1);

    /// Asks the server at `at` for `chat`: refused if it does not say that many words behind that
    /// prompt. The words found again, 0 of a server that does not say it.
    fn found_again(at: &str, (first, words, more): Chat) -> Result<usize, Error> {
        let prompt = (first..first + words)
            .map(|w| (w % WORDS).to_string())
            .collect::<Vec<_>>()
            .join(",");
        let asks = format!(
            r#"{{"prompt":[{prompt}],"max_tokens":{more},"temperature":0,"ignore_eos":true}}"#
        );
        let (begun, got) = (std::time::Instant::now(), ask(at, &asks)?);
        let counted = [
            format!(r#""prompt_tokens":{words}"#),
            format!(r#""completion_tokens":{more}"#),
        ];
        if !got.starts_with("HTTP/1.1 200") || !counted.iter().all(|c| got.contains(c)) {
            return Err(Error::other(format!(
                "{words} tokens and {more} more: {got}"
            )));
        }
        let found = got
            .split(r#""cached_tokens":"#)
            .nth(1)
            .and_then(|n| n.split([',', '}']).next()?.parse().ok());
        let found = found.unwrap_or(0);
        println!(
            "{words} tokens, {found} found again, and {more} more: {:.1} s",
            begun.elapsed().as_secs_f64()
        );
        Ok(found)
    }

    fn answered(at: &str, chat: Chat) -> Result<(), Error> {
        found_again(at, chat).map(|_| ())
    }

    /// What the server says to `chats`, each asked by a client of its own at the same time.
    fn answered_together(at: &str, chats: &[Chat]) -> Result<(), Error> {
        std::thread::scope(|s| {
            let asked: Vec<_> = chats
                .iter()
                .map(|chat| s.spawn(move || answered(at, *chat)))
                .collect();
            asked.into_iter().try_for_each(|t| {
                t.join()
                    .unwrap_or_else(|_| Err(Error::other("a client fell")))
            })
        })
    }

    /// The server's line of counts, which stands before or behind that of the signal.
    fn counts_of(closing: &[String]) -> String {
        closing
            .iter()
            .find(|l| l.starts_with("coral-server: counts "))
            .cloned()
            .unwrap_or_default()
    }

    /// The count `name` in that line.
    fn count(counts: &str, name: &str) -> Option<usize> {
        counts
            .split(' ')
            .find_map(|w| w.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
    }

    /// The end of a server whose clients got `answers`, to prompts of `words` words one behind the
    /// other: each client has its words, no step was refused, pages of the windows went back,
    /// prompts went in by pieces, so in far fewer records than they have words, and the server ends
    /// in order.
    fn ended_in_order(
        running: Running,
        answers: Result<(), Error>,
        words: usize,
    ) -> Result<(), Error> {
        let (closing, code, log) = running.ended()?;
        let counts = counts_of(&closing);
        println!("the server's counts: {counts}");
        for l in log
            .lines()
            .filter(|l| l.contains("refused: ") || l.contains("follow from no law"))
        {
            println!("the server's log: {l}");
        }
        answers?;
        let count = |name: &str| count(&counts, name);
        let went = count("records_refused") == Some(0)
            && count("window_pages_given_back").is_some_and(|n| n > 0)
            && count("records_sent").is_some_and(|n| n < words);
        if code == Some(coral_server_command::CLEAN) && went {
            Ok(())
        } else {
            Err(Error::other(format!(
                "the server ended with {code:?}: {closing:?}"
            )))
        }
    }

    /// One client, eight words, no step refused, and the end of the server: the least that says
    /// that it starts and answers.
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
        if code == Some(coral_server_command::CLEAN)
            && counts.split(' ').any(|w| w == "records_refused=0")
        {
            Ok(())
        } else {
            Err(Error::other(format!(
                "the server ended with {code:?}: {closing:?}"
            )))
        }
    }

    /// **Steps whose rows do not lie evenly on the four cards**: one in which the fourth has no
    /// row, and a text whose first pages are gone when a large step reads behind them, and a small
    /// one. Each is answered, no step is refused, and the server's counts say that these steps ran,
    /// so the test is red if the prompts went in by others.
    pub fn uneven_steps() -> Result<(), Error> {
        let running = start(&START)?;
        let answers = UNEVEN
            .iter()
            .try_for_each(|chat| answered(&running.at, *chat));
        let (closing, code, log) = running.ended()?;
        let counts = counts_of(&closing);
        println!("the server's counts: {counts}");
        for l in log.lines().filter(|l| l.contains("refused: ")) {
            println!("the server's log: {l}");
        }
        answers?;
        for (size, steps, words) in UNEVEN_STEPS {
            for (name, due) in [
                ("plan_executions_by_size", steps),
                ("prefill_tokens_by_size", words),
            ] {
                let has = count(&counts, &format!("{name}[{size}]"));
                if has != Some(due) {
                    return Err(Error::other(format!(
                        "{name} of {size}: {has:?}, where the prompts of this test make {due}"
                    )));
                }
            }
        }
        let small = count(&counts, "decode_requests_by_size[1x1]");
        if small.is_none_or(|n| n + 1 < UNEVEN[1].2) {
            return Err(Error::other(format!(
                "the smallest size gave {small:?} words of an answer of {}",
                UNEVEN[1].2
            )));
        }
        let store = count(&counts, "window_pages");
        if store.is_none_or(|n| n == 0 || n >= PAGES_BY_THEN) {
            return Err(Error::other(format!("the store of windows has {store:?} pages: it may hold all {PAGES_BY_THEN} of the text behind its last full step, so none need be gone")));
        }
        if code == Some(coral_server_command::CLEAN) && count(&counts, "records_refused") == Some(0)
        {
            Ok(())
        } else {
            Err(Error::other(format!(
                "the server ended with {code:?}: {closing:?}"
            )))
        }
    }

    pub fn answers() -> Result<(), Error> {
        let running = start(&START)?;
        let at = &running.at;
        let alone = ALONE.iter().try_for_each(|chat| answered(at, *chat));
        let at_once: [Chat; AT_ONCE] =
            std::array::from_fn(|k| (40_000 + 1_000 * k, 1 + 37 * k, 10 + 13 * k));
        let together = answered_together(at, &at_once);
        ended_in_order(
            running,
            alone.and(together),
            ALONE.iter().map(|(_, words, _)| words).sum(),
        )
    }

    /// Texts as long as the start's longest, alone and beside short ones. A next turn reads its new
    /// words alone. One that is a word longer is refused by its client's answer, and the server
    /// goes on.
    pub fn longest() -> Result<(), Error> {
        let running = start(&[&START[..], &KEEPS].concat())?;
        let at = &running.at;
        let alone = LONG_ALONE
            .iter()
            .map(|chat| found_again(at, *chat))
            .collect::<Result<Vec<_>, _>>();
        let alone = alone.and_then(|found| match found[1] {
            FOUND => Ok(()),
            other => Err(Error::other(format!(
                "the next turn found {other} tokens again, not {FOUND}"
            ))),
        });
        let refused = match answered(at, TOO_LONG) {
            Err(why) if why.to_string().contains("HTTP/1.1 4") => Ok(()),
            other => Err(Error::other(format!("a text over the longest: {other:?}"))),
        };
        let together = answered_together(at, &LONG_TOGETHER);
        ended_in_order(
            running,
            alone.and(refused).and(together),
            LONG_ALONE.iter().map(|(_, words, _)| words).sum(),
        )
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
