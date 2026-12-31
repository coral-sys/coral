//! **32 requests at once on a page pool that is too small for them or just large enough, on the
//! servers of Gemma 3 27B and Llama 3.1 8B on two fake MI210s** (compiled only with
//! `--cfg coral_fake_driver`): none may stall (`support/request_stalls.rs`). A program of its own
//! beside `alike_mi210.rs`: together they take 80 to 100 s, near the limit of `run.sh` on a full
//! machine.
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
#[path = "support/request_stalls.rs"]
mod request_stalls;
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
    use request_stalls::{no_request_stalls, OutputLimit, Workload};
    /// One long answer beside short ones, in a pool with no room for all.
    const LLAMA_NEARLY_FULL: Workload<'static> = Workload {
        args: &[MODEL, LLAMA],
        page: 16,
        prompt: 5,
        long_output: 130,
        short_output: 4,
        limit: OutputLimit::Exact,
        spare: Some(2),
    };
    const LLAMA_LOOSE_LIMITS: Workload<'static> = Workload {
        long_output: 12,
        short_output: 12,
        limit: OutputLimit::Pages(100),
        ..LLAMA_NEARLY_FULL
    };
    const LLAMA_WHOLE_POOL_LIMITS: Workload<'static> = Workload {
        long_output: 40,
        short_output: 12,
        limit: OutputLimit::WholePool,
        ..LLAMA_NEARLY_FULL
    };
    /// Prompts longer than Gemma's attention window. The window layers' own pool has pages for
    /// every active request.
    const GEMMA3_WHOLE_POOL_LIMITS: Workload<'static> = Workload {
        args: &[MODEL, GEMMA3],
        prompt: 70,
        short_output: 40,
        ..LLAMA_WHOLE_POOL_LIMITS
    };
    own_server::main(
        &[
            ("llama_no_request_stalls", || {
                no_request_stalls(LLAMA_NEARLY_FULL)
            }),
            ("llama_no_request_stalls_with_room", || {
                no_request_stalls(Workload {
                    spare: None,
                    ..LLAMA_NEARLY_FULL
                })
            }),
            ("llama_no_request_stalls_with_loose_output_limits", || {
                no_request_stalls(LLAMA_LOOSE_LIMITS)
            }),
            ("llama_no_request_stalls_with_whole_pool_limits", || {
                no_request_stalls(LLAMA_WHOLE_POOL_LIMITS)
            }),
            ("gemma3_no_request_stalls_with_whole_pool_limits", || {
                no_request_stalls(GEMMA3_WHOLE_POOL_LIMITS)
            }),
        ],
        serve,
    )
}

#[cfg(not(coral_fake_driver))]
fn main() {}
