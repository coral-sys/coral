//! **Chats that begin with the same tokens, on the servers of Gemma 3 27B and Llama 3.1 8B on two
//! fake MI210s** (compiled only with `--cfg coral_fake_driver`): `support/shared_prefixes.rs` says
//! what is asked. Beside what every target is asked, two chats of Gemma that share more tokens than
//! its window has: of all tests of the window this one alone sees that the end of a shared part is
//! not kept as one. `alike_mi210_window.rs` has the others.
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
#[path = "support/shared_prefixes.rs"]
#[allow(dead_code, reason = "the scripts of alike_mi210_window.rs")]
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
    use mi210_server::{serve, GEMMA3, LLAMA, MODEL};
    use shared_prefixes::{
        a_cold_start, both_find_their_whole_text, concurrent_requests_share_a_prefix,
        later_chats_find_their_own, Alike,
    };
    const LLAMAS: [&str; 4] = [MODEL, LLAMA, "--pages", "512"];
    /// 13,000 tokens that two chats begin with, with room for both whole.
    const TWINS: Alike<'static> = Alike {
        args: &[MODEL, LLAMA, "--pages", "4096"],
        shared: 13_000,
        recurrent_states: false,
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
    own_server::main(
        &[
            ("gemma3_chats_that_begin_alike_find_their_own", || {
                later_chats_find_their_own(
                    Alike {
                        args: &FULL,
                        shared: 200,
                        recurrent_states: false,
                    },
                    (4, 10_000),
                    true,
                )
            }),
            ("llama_chats_that_begin_alike_find_their_own", || {
                later_chats_find_their_own(
                    Alike {
                        args: &LLAMAS,
                        shared: 200,
                        recurrent_states: false,
                    },
                    (4, 1_000),
                    false,
                )
            }),
            ("llama_concurrent_requests_prefill_it_once", || {
                concurrent_requests_share_a_prefix(TWINS, true)
            }),
            ("llama_the_next_in_line_reads_it_once", || {
                concurrent_requests_share_a_prefix(TWINS, false)
            }),
            ("llama_32_short_questions_at_a_cold_start", || {
                a_cold_start(
                    Alike {
                        args: &LLAMAS,
                        shared: 20,
                        recurrent_states: false,
                    },
                    4,
                )
            }),
            ("gemma3_concurrent_requests_prefill_it_once", || {
                concurrent_requests_share_a_prefix(
                    Alike {
                        args: &FULL,
                        shared: 13_000,
                        recurrent_states: false,
                    },
                    false,
                )
            }),
            ("gemma3_two_after_3000_shared_words", || {
                both_find_their_whole_text(
                    Alike {
                        args: &FULL,
                        shared: 3_000,
                        recurrent_states: false,
                    },
                    false,
                )
            }),
        ],
        serve,
    )
}

#[cfg(not(coral_fake_driver))]
fn main() {}
