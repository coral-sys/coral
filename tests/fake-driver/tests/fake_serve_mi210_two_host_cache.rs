//! **Gemma 3 27B on two pretend MI210s whose resting chats go to the host's memory** (compiled only
//! with `--cfg coral_fake_driver`): a whole start of the target, with places there for both of its
//! stores of pages. The chats and what is asked of them stand in `support/window_transfers.rs`, a
//! load by its lengths in `support/window_load.rs`, and whose words each step reads is judged by
//! `support/window_pages.rs`.
//!
//! What it does not show: that a kernel computes a word, a collective, or a time.
//!
//! It is its own server (`support/own_server.rs`): `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test fake_serve_mi210_two_host_cache [part of a name]`. Its tests
//! are six programs, the longest first in each, so that they run side by side within the limit of
//! `run.sh`: here those with both stores on the card, in
//! `fake_serve_mi210_two_host_cache_comes_back.rs` those whose chats come back with both stores, in
//! `fake_serve_mi210_two_host_cache_loads.rs` and `.._loads_more.rs` the other loads, in
//! `fake_serve_mi210_two_host_cache_planted.rs` the planted faults of pages that are missing or
//! read too early, and in `fake_serve_mi210_two_host_cache_planted_places.rs` those of pages at a
//! wrong place. Those five take this file in.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(coral_fake_driver)]
extern crate coral_device_mi210 as real_mi210;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_mi210;

// What the root names of its startup, and takes from this program.
#[cfg(coral_fake_driver)]
pub use mi210_server::Mi210Target;
#[cfg(coral_fake_driver)]
pub use real_mi210::{a_step_is_late, constants, look_first, pins};
/// The kernels that the root names: made up from its plans, whose stand-ins no card declares.
pub use coral_test_plans::made_up::Kernels as Mi210Kernels;

/// The root that this program's servers run, by its own source.
#[cfg(coral_fake_driver)]
#[path = "support/root_mi210_lm.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a root's calls and names that this program does not use"
)]
pub(crate) mod root;

#[cfg(coral_fake_driver)]
#[path = "support/chats_again.rs"]
#[allow(dead_code, reason = "how else the chats can begin")]
pub(crate) mod chats_again;
#[cfg(coral_fake_driver)]
#[path = "support/fake_server.rs"]
pub(crate) mod fake_server;
#[cfg(coral_fake_driver)]
#[path = "support/mi210_server.rs"]
#[allow(
    dead_code,
    reason = "the other models of two MI210s, and a start with pictures"
)]
pub(crate) mod mi210_server;
#[cfg(coral_fake_driver)]
#[path = "support/own_server.rs"]
#[allow(dead_code, reason = "the starts that are refused")]
pub(crate) mod own_server;
#[cfg(coral_fake_driver)]
#[path = "support/two_gpus/pick.rs"]
#[allow(
    dead_code,
    reason = "another sampler, of which this program's takes two functions"
)]
pub(crate) mod pick;
#[cfg(coral_fake_driver)]
#[path = "support/two_gpus/story.rs"]
#[allow(dead_code, reason = "the wrong tokens that other tests plant")]
pub(crate) mod story;
#[cfg(coral_fake_driver)]
#[path = "support/two_gpus/widths.rs"]
#[allow(dead_code, reason = "what a checkpoint in memory is made by")]
pub(crate) mod widths;
#[cfg(coral_fake_driver)]
#[path = "support/window_load.rs"]
pub(crate) mod window_load;
#[cfg(coral_fake_driver)]
#[path = "support/window_pages.rs"]
pub(crate) mod window_pages;
#[cfg(coral_fake_driver)]
#[path = "support/window_transfers.rs"]
pub(crate) mod window_transfers;

/// The words that this program's fake GPU samples.
#[cfg(coral_fake_driver)]
pub(crate) mod sampler {
    /// The first `n` tokens behind `prompt`.
    pub fn tokens(prompt: &[u64], n: u64) -> Vec<u64> {
        let prompt: Vec<u32> = prompt
            .iter()
            .filter_map(|w| u32::try_from(*w).ok())
            .collect();
        let tokens = crate::story::story(&prompt, usize::try_from(n).unwrap_or(0));
        tokens
            .into_iter()
            .filter_map(|w| u64::try_from(w).ok())
            .collect()
    }
}

/// The server's process: its fault, and then the words of `server`, which starts it.
#[cfg(coral_fake_driver)]
pub(crate) fn serve_by(
    words: &[String],
    server: fn(&[String]) -> Result<i32, String>,
) -> Result<i32, String> {
    use chats_again::EACH_ITS_OWN;
    use window_transfers::{changed_texts, divided_texts, long_texts, CHATS, LATER_ONES_LONG, MANY};
    let words = window_pages::asked(words)?;
    // Before the server is made: a file of lengths that nobody can read ends it here.
    let mut texts = window_load::texts()?;
    texts.extend(long_texts());
    texts.extend(changed_texts());
    texts.extend(divided_texts());
    static MAX_REQUEST_TOKENS: std::sync::OnceLock<Vec<Vec<u64>>> = std::sync::OnceLock::new();
    MAX_REQUEST_TOKENS
        .set(texts)
        .map_err(|_| "one start a process")?;
    mi210_server::IN_FRONT
        .set(window_pages::edit)
        .map_err(|_| "one start a process")?;
    let eyes = || {
        window_pages::install(
            &[CHATS, EACH_ITS_OWN, LATER_ONES_LONG],
            MANY,
            MAX_REQUEST_TOKENS.get().cloned().unwrap_or_default(),
        )
    };
    mi210_server::BEHIND
        .set(eyes)
        .map_err(|_| "one start a process")?;
    server(&words)
}

/// The cases side by side. A server takes 2 to 3 GB, and one processor for most of its time.
#[cfg(coral_fake_driver)]
const AT_ONCE: usize = 4;

/// Where the servers of the program with the process number `program` keep their tables.
#[cfg(coral_fake_driver)]
fn tables_of(program: u32) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("coral-fake-tables-{program}"))
}

#[cfg(coral_fake_driver)]
pub(crate) fn main() -> std::process::ExitCode {
    use window_transfers as transfers;
    let tests: &[(&str, own_server::Test)] = match env!("CARGO_CRATE_NAME") {
        "fake_serve_mi210_two_host_cache_planted" => &[
            (
                "a_page_left_out_alone_is_known_by_its_number",
                transfers::a_page_left_out_alone_is_known_by_its_number,
            ),
            (
                "a_page_of_one_store_is_missing",
                transfers::a_page_of_one_store_is_missing,
            ),
            (
                "the_heads_first_position_is_forgotten",
                transfers::the_heads_first_position_is_forgotten,
            ),
            (
                "a_step_reads_one_store_before_the_copys_end",
                transfers::a_step_reads_one_store_before_the_copys_end,
            ),
            (
                "a_window_page_is_given_on_before_its_copys_end",
                transfers::a_window_page_is_given_on_before_its_copys_end,
            ),
            (
                "a_step_reads_before_the_copys_end",
                transfers::a_step_reads_before_the_copys_end,
            ),
            (
                "a_page_behind_the_window_is_missing",
                transfers::a_page_behind_the_window_is_missing,
            ),
            (
                "a_page_of_the_whole_store_is_missing",
                transfers::a_page_of_the_whole_store_is_missing,
            ),
        ],
        "fake_serve_mi210_two_host_cache_planted_places" => &[
            (
                "a_page_of_one_store_comes_back_elsewhere",
                transfers::a_page_of_one_store_comes_back_elsewhere,
            ),
            (
                "a_page_behind_the_window_comes_back_elsewhere",
                transfers::a_page_behind_the_window_comes_back_elsewhere,
            ),
            (
                "a_far_window_comes_back_elsewhere",
                transfers::a_far_window_comes_back_elsewhere,
            ),
            (
                "a_page_of_the_whole_store_comes_back_elsewhere",
                transfers::a_page_of_the_whole_store_comes_back_elsewhere,
            ),
            (
                "a_wrong_page_in_a_step_of_1024_rows",
                transfers::a_wrong_page_in_a_step_of_1024_rows,
            ),
            (
                "a_wrong_page_in_a_step_of_2048_rows",
                transfers::a_wrong_page_in_a_step_of_2048_rows,
            ),
            (
                "a_wrong_page_in_a_step_of_2432_rows",
                transfers::a_wrong_page_in_a_step_of_2432_rows,
            ),
        ],
        "fake_serve_mi210_two_host_cache_loads" => &[
            (
                "the_text_is_near_and_the_window_far",
                transfers::the_text_is_near_and_the_window_far,
            ),
            (
                "a_changed_answer_goes_on_behind_the_prompt",
                transfers::a_changed_answer_goes_on_behind_the_prompt,
            ),
            ("a_load_by_its_lengths", window_load::a_load_by_its_lengths),
            (
                "long_prompts_side_by_side",
                transfers::long_prompts_side_by_side,
            ),
            ("one_store_comes_back", transfers::one_store_comes_back),
        ],
        "fake_serve_mi210_two_host_cache_loads_more" => &[
            (
                "an_earlier_question_is_found_again",
                transfers::an_earlier_question_is_found_again,
            ),
            (
                "one_store_comes_back_with_the_heads_rows",
                transfers::one_store_comes_back_with_the_heads_rows,
            ),
            (
                "pools_too_small_for_all",
                transfers::pools_too_small_for_all,
            ),
            (
                "clients_leave_while_their_pages_come",
                transfers::clients_leave_while_their_pages_come,
            ),
        ],
        "fake_serve_mi210_two_host_cache_comes_back" => &[
            (
                "each_place_is_given_again",
                transfers::each_place_is_given_again,
            ),
            (
                "the_window_leaves_with_its_text",
                transfers::the_window_leaves_with_its_text,
            ),
            ("both_stores_come_back", transfers::both_stores_come_back),
        ],
        _ => &[
            (
                "divided_steps_read_their_own_pages",
                transfers::divided_steps_read_their_own_pages,
            ),
            (
                "both_stores_on_the_card",
                transfers::both_stores_on_the_card,
            ),
            ("few_pages_at_once", transfers::few_pages_at_once),
        ],
    };
    let ended = own_server::side_by_side(AT_ONCE, tests, |words| {
        let program = std::os::unix::process::parent_id();
        mi210_server::TABLES
            .set(tables_of(program))
            .map_err(|_| "one start a process")?;
        serve_by(words, mi210_server::serve)
    });
    // No server made any if each case that ran has none.
    let _gone = std::fs::remove_dir_all(tables_of(std::process::id()));
    ended
}

#[cfg(not(coral_fake_driver))]
pub(crate) fn main() {}
