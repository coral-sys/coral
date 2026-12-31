//! **The server of DeepSeek-V2-Lite on the fake NVIDIA driver** (compiled only with
//! `--cfg coral_fake_driver`): whole starts of its target over the source of its root, chats whose
//! later questions go on from kept pages (`support/chats_again.rs`), one chat whose pages go to the
//! host's memory and come back, and the close. Three of the 27 layers, one dense and two with
//! experts, at the published widths. **The card's own table declares its kernels**, so a start
//! holds each contract of the plans against what a real one asks; `support/card_table.rs` says how
//! many it answered.
//!
//! Its layers launch vLLM's SiLU with blocks of 1,024 and of 176 threads, which is one code under
//! two names, so a start that took the first name for both would be refused here
//! (`served/h100_lists.rs` holds that the plans launch both, `pack_checks.rs` that the order of the
//! names says nothing).
//!
//! The pretend card computes nothing, so no test here says that a page has the right bytes; that a
//! copy moves a page's bytes is asked in `host_cache_copies.rs`, and of the plans in
//! `coral-test-plans`. It is its own server (`support/own_server.rs`); most of a start is to write,
//! hash, check and load the weights. `RUSTFLAGS="--cfg coral_fake_driver" cargo test --features
//! only-by-run-sh --test fake_serve_h100_deepseek` runs the first six tests, and `-- --all` all of
//! them, one by one: `-- <part of a name>`.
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
pub use real_h100::{a_step_is_late, constants, pins, unlisted_driver, untested_driver};
/// The kernels that the root names: the card's own, for the model has its published widths. What
/// each one is declared to be the card's table says, as at a real start; its code is a stand-in.
#[cfg(coral_fake_driver)]
pub type H100Kernels = card_kernels::OfCard<real_h100::H100Kernels>;
#[cfg(coral_fake_driver)]
use coral_test_plans::card_kernels;

/// The root that this program's server runs, by its own source.
#[cfg(coral_fake_driver)]
#[path = "support/root_h100_lm.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a root's calls and names that this program does not use"
)]
mod root;
#[cfg(coral_fake_driver)]
use coral_fake_driver::h100::deepseek as small;

#[cfg(coral_fake_driver)]
#[path = "support/card_table.rs"]
mod card_table;
#[cfg(coral_fake_driver)]
#[path = "support/chats_again.rs"]
mod chats_again;
#[cfg(coral_fake_driver)]
#[path = "support/fake_server.rs"]
mod fake_server;
#[cfg(coral_fake_driver)]
#[path = "support/h100_server.rs"]
#[allow(dead_code, reason = "the faults that starts_h100.rs alone asks for")]
mod h100_server;
#[cfg(coral_fake_driver)]
#[path = "support/long_writer.rs"]
mod long_writer;
#[cfg(coral_fake_driver)]
#[path = "support/last_page.rs"]
mod last_page;
#[cfg(coral_fake_driver)]
#[path = "support/own_server.rs"]
#[allow(dead_code, reason = "the starts that are refused")]
mod own_server;
#[cfg(coral_fake_driver)]
#[path = "support/token_of_place.rs"]
#[allow(
    dead_code,
    reason = "how the draft tokens of a server with speculative decoding are"
)]
mod sampler;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    use chats_again::{go_on, ALIKE_50_MS_APART, ALIKE_5_MS_APART, ALIKE_IN_TURNS, EACH_ITS_OWN};
    const ALL: [(&str, own_server::Test); 15] = [
        ("chats_go_on_and_the_cards_own_table_is_asked", || {
            card_table::chats(&[])
        }),
        (
            "a_kernel_with_another_ones_code_is_refused_by_the_table",
            || chats_again::as_served_refused(&[]),
        ),
        ("newcomers_beside_long_answers_are_read_soon", || {
            long_writer::newcomers_are_read(&[])
        }),
        ("it_starts_as_a_served_build_does", || {
            chats_again::as_served(&[])
        }),
        ("at_most_one_page_is_read_again", || {
            last_page::at_most_one_page_is_read_again(16)
        }),
        // Guesses out of other answers would take the last page of some along
        // (`at_most_one_page_is_read_again`).
        ("last_page_ring_with_long_answers", || {
            last_page::a_ring_of_chats_is_served(
                16,
                [8, 64, 64],
                false,
                &["--draft-tokens-from", "own"],
            )
        }),
        (
            "a_chat_comes_back_from_the_host",
            tests::a_chat_comes_back_from_the_host,
        ),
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
        (
            "long_chats_come_back_on_a_tight_card",
            tests::long_chats_come_back_on_a_tight_card,
        ),
        ("a_last_page_without_a_copy", || {
            last_page::what_it_said_since_its_copy_stays(16, 1)
        }),
        ("three_last_pages_without_a_copy", || {
            last_page::what_it_said_since_its_copy_stays(16, 3)
        }),
        ("last_page_ring", || {
            last_page::a_ring_of_chats_is_served(16, [3, 3, 3], false, &[])
        }),
    ];
    let more = std::env::args()
        .skip(1)
        .any(|a| a == "--all" || !a.starts_with("--"));
    own_server::main(if more { &ALL } else { &ALL[..6] }, |words| {
        card_table::told(sampler::serve(words))
    })
}

#[cfg(coral_fake_driver)]
mod tests {
    use crate::chats_again::{answered, after_the_answers, count, questions, went, Begin, StartsAfter};
    use crate::own_server::{command, listening};
    use crate::sampler::tokens;
    use std::io::Error;

    /// The tokens of a page.
    const PAGE: u64 = 16;
    /// The tokens that each question asks for.
    const ANSWER: u64 = 3;

    /// `n` tokens that begin no other text.
    fn own(i: u64, n: u64) -> Vec<u64> {
        (0..n)
            .map(|k| 1 + (i * 37 + k * 5 + k * k * (i + 1)) % 800)
            .collect()
    }

    /// Eight chats that begin alike, of which the longest question takes two thirds of the card's
    /// 128 pages.
    const TIGHT: Begin = Begin {
        shared: 400,
        each: StartsAfter::Nothing,
        leaves: false,
        says: 0,
    };

    /// **Long chats begin after their last answer on a card that hardly holds one of them**: what
    /// the others need goes to the host's memory first, and who lacks room for all that would come
    /// back waits for that copy. Asked five times, since the clients come as they do.
    pub fn long_chats_come_back_on_a_tight_card() -> Result<(), Error> {
        let args = [
            "--pages",
            "128",
            "--host-cache-pages",
            "1024",
            "--offload-free-divisor",
            "0",
            // Guesses out of other answers would take the last page of some along
            // (`at_most_one_page_is_read_again`).
            "--draft-tokens-from",
            "own",
        ];
        let could = after_the_answers(8, TIGHT, PAGE);
        let short = std::cell::RefCell::new(vec![]);
        for run in 0..5 {
            went(TIGHT, &args, 8, &|written, counts| {
                let of = questions(written, false)?;
                let long = of.iter().filter(|q| q.tokens > 1_024);
                let least = |tokens: u64| could.iter().filter(|c| c.0 == tokens).map(|c| c.1).min();
                let long: Vec<(u64, u64, u64)> = long
                    .filter_map(|q| Some((q.tokens, q.kept, least(q.tokens)?)))
                    .collect();
                let less: Vec<_> = long
                    .iter()
                    .filter(|(_, kept, least)| kept < least)
                    .collect();
                let transfers = ["cache_pages_to_host", "cache_pages_from_host"]
                    .map(|name| count(counts, name));
                println!("run {run}: {} of the {} long later questions began behind the last answer; not so (tokens, began, could) {less:?}; {transfers:?} pages there and back", long.len() - less.len(), long.len());
                short
                    .borrow_mut()
                    .extend(less.into_iter().map(|x| (run, *x)));
                Ok(())
            })?;
        }
        let short = short.into_inner();
        if short.is_empty() {
            Ok(())
        } else {
            Err(Error::other(format!(
                "long chats began before their last answer (run, (tokens, began, could)): {short:?}"
            )))
        }
    }

    /// **A chat rests in the host's memory and comes back**: it asks, seven others of 33 pages fill
    /// the card's 40 one after the other, and it asks again, with its first question and the answer
    /// in front. It has the right tokens, goes on after every whole page of what it said, and by
    /// the server's own counts pages went there and came back. Without places there it finds
    /// nothing: the others took its pages.
    pub fn a_chat_comes_back_from_the_host() -> Result<(), Error> {
        let mut again = own(300, 300);
        let first = again.clone();
        again.extend(tokens(&first, ANSWER));
        again.extend(own(301, 200));
        let others: Vec<Vec<u64>> = (0..7).map(|i| own(i, 520 + i)).collect();
        let card = ["--pages", "40"];
        let host = [
            "--pages",
            "40",
            "--host-cache-pages",
            "512",
            "--offload-free-divisor",
            "0",
        ];
        let mut wrong = vec![];
        for (args, comes_back) in [(&card[..], false), (&host[..], true)] {
            let running = listening(command(args)?)?;
            let asked = [&first].into_iter().chain(&others).chain([&again]);
            let answers: Vec<Result<_, Error>> =
                asked.map(|p| answered(&running.at, p, ANSWER)).collect();
            let (said, code, written) = running.ended()?;
            let counts = said
                .iter()
                .find(|l| l.starts_with("coral-server: counts "))
                .ok_or(Error::other("no counts"))?;
            let kept = questions(&written, false)?
                .into_iter()
                .find(|q| q.tokens == again.len() as u64)
                .map(|q| q.kept);
            let transfers = ["cache_pages_to_host", "cache_pages_from_host"]
                .map(|name| count(counts, name).unwrap_or(0) as u64);
            let unanswered = answers.iter().filter(|a| a.is_err()).count();
            println!("{args:?}: {unanswered} questions had no answer; the last one began behind {kept:?} tokens, {transfers:?} pages there and back; {counts}");
            // Why a request was ended the server says there.
            written
                .lines()
                .filter(|l| l.starts_with("coral: "))
                .for_each(|l| println!("{l}"));
            let pages = first.len() as u64 / PAGE;
            let right = match comes_back {
                true => {
                    kept == Some(pages * PAGE) && transfers[0] >= pages && transfers[1] >= pages
                }
                false => (kept, transfers) == (Some(0), [0, 0]),
            };
            if unanswered > 0 || code != Some(0) || !right {
                wrong.push(format!("{args:?}: {unanswered} without an answer, {kept:?} tokens, {transfers:?} of {pages} pages, exit code {code:?}"));
            }
        }
        match wrong.is_empty() {
            true => Ok(()),
            false => Err(Error::other(wrong.join("; "))),
        }
    }
}

#[cfg(not(coral_fake_driver))]
fn main() {}
