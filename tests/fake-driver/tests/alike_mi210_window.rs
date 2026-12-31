//! **Chats that begin with the same tokens, and the store of pages behind Gemma 3's window**, on
//! two fake MI210s (compiled only with `--cfg coral_fake_driver`): who pays, how often, and what a
//! store does that is full twice (`support/shared_prefixes.rs`), and whether a short question goes
//! before a longer one that came first (`support/line_of_chats.rs`). `alike_mi210.rs` asks what
//! every target is asked.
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
mod root;

#[cfg(coral_fake_driver)]
#[path = "support/chats_again.rs"]
#[allow(dead_code, reason = "the chats of other programs")]
mod chats_again;
#[cfg(coral_fake_driver)]
#[path = "support/fake_server.rs"]
mod fake_server;
#[cfg(coral_fake_driver)]
#[path = "support/mi210_server.rs"]
mod mi210_server;
#[cfg(coral_fake_driver)]
#[path = "support/line_of_chats.rs"]
mod line_of_chats;
#[cfg(coral_fake_driver)]
#[path = "support/shared_prefixes.rs"]
#[allow(dead_code, reason = "what every target is asked")]
mod shared_prefixes;
#[cfg(coral_fake_driver)]
#[path = "support/own_server.rs"]
#[allow(dead_code, reason = "the starts that are refused")]
mod own_server;
#[cfg(coral_fake_driver)]
#[path = "support/two_gpus/pick.rs"]
#[allow(
    dead_code,
    reason = "another sampler, of which this program's takes two functions"
)]
mod pick;
#[cfg(coral_fake_driver)]
#[path = "support/two_gpus/story.rs"]
#[allow(dead_code, reason = "the wrong tokens that other tests plant")]
mod story;
#[cfg(coral_fake_driver)]
#[path = "support/two_gpus/widths.rs"]
#[allow(dead_code, reason = "what a checkpoint in memory is made by")]
mod widths;

/// The tokens that this program's fake GPU samples.
#[cfg(coral_fake_driver)]
mod sampler {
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

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    use mi210_server::{serve, GEMMA3, GEMMA3_BY_ARRIVAL, GEMMA3_IN_LINE, MODEL};
    use line_of_chats::{a_short_question_goes_first, by_who_came_first_it_waits};
    use shared_prefixes::{
        a_full_store_mends_itself, both_find_their_whole_text, ten_begin_like_one, Alike,
    };
    /// Room for all in the store that keeps every page, and few beside the request slots' in the
    /// sliding-window store: so its shared pages are the ones to go.
    const FULL: [&str; 6] = [
        MODEL,
        GEMMA3,
        "--pages",
        "8192",
        "--window-kept-pages",
        "64",
    ];
    /// Room for all in every store. The target's own policy is not asked: a short prompt goes in
    /// beside longer ones by it, whatever the order is.
    const fn roomy(model: &'static str) -> [&'static str; 4] {
        [MODEL, model, "--pages", "8192"]
    }
    const fn alike(shared: u64) -> Alike<'static> {
        Alike {
            args: &FULL,
            shared,
            recurrent_states: false,
        }
    }
    own_server::main(
        &[
            ("gemma3_two_in_turn_find_their_whole_text", || {
                both_find_their_whole_text(alike(200), false)
            }),
            ("gemma3_two_with_the_long_one_last", || {
                both_find_their_whole_text(alike(200), true)
            }),
            ("gemma3_two_after_one_shared_page", || {
                both_find_their_whole_text(alike(16), false)
            }),
            ("gemma3_ten_begin_like_one", || {
                ten_begin_like_one(alike(200))
            }),
            ("gemma3_a_full_store_mends_itself", || {
                a_full_store_mends_itself(alike(200))
            }),
            ("gemma3_a_short_question_goes_first", || {
                a_short_question_goes_first(&roomy(GEMMA3_IN_LINE), 30, 5)
            }),
            ("gemma3_by_who_came_first_it_waits", || {
                by_who_came_first_it_waits(&roomy(GEMMA3_BY_ARRIVAL), 30)
            }),
        ],
        serve,
    )
}

#[cfg(not(coral_fake_driver))]
fn main() {}
