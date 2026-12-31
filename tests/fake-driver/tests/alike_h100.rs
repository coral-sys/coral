//! **Chats that go on from kept pages, on the server of Llama on the fake NVIDIA driver** (compiled
//! only with `--cfg coral_fake_driver`): what `support/chats_again.rs` and
//! `support/shared_prefixes.rs` say, that newcomers beside long answers are read soon
//! (`support/long_writer.rs`), and the server's start as a served build has it, with its planted
//! fault. One layer of small widths. A program of its own beside `fake_serve_h100.rs`, so that the
//! two run side by side: most of its seconds are the server's starts.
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
/// The kernels that the root names: made up from its plans, whose stand-ins no card declares.
pub use coral_test_plans::made_up::Kernels as H100Kernels;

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
use coral_fake_driver::h100::llama as small;

#[cfg(coral_fake_driver)]
#[path = "support/chats_again.rs"]
#[allow(
    dead_code,
    reason = "the servers that keep a state, and the clients of other programs"
)]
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
#[path = "support/shared_prefixes.rs"]
#[allow(dead_code, reason = "what a store behind a window alone is asked")]
mod shared_prefixes;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    use chats_again::{
        go_on, ALIKE_50_MS_APART, ALIKE_5_MS_APART, ALIKE_AT_ONCE, ALIKE_IN_TURNS, EACH_ITS_OWN,
    };
    use shared_prefixes::{concurrent_requests_share_a_prefix, later_chats_find_their_own, Alike};
    own_server::main(
        &[
            ("chats_go_on", || go_on(ALIKE_AT_ONCE, &[])),
            ("newcomers_beside_long_answers_are_read_soon", || {
                long_writer::newcomers_are_read(&[])
            }),
            ("it_starts_as_a_served_build_does", || {
                chats_again::as_served(&[])
            }),
            ("a_kernel_that_is_not_declared_is_refused_as_served", || {
                chats_again::as_served_refused(&[])
            }),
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
            ("chats_that_begin_alike_find_their_own", || {
                later_chats_find_their_own(
                    Alike {
                        args: &[],
                        shared: 200,
                        recurrent_states: false,
                    },
                    (4, 3_000),
                    false,
                )
            }),
            (
                "concurrent_requests_prefill_a_long_shared_prefix_once",
                || {
                    concurrent_requests_share_a_prefix(
                        Alike {
                            args: &[],
                            shared: 13_000,
                            recurrent_states: false,
                        },
                        false,
                    )
                },
            ),
        ],
        sampler::serve,
    )
}

#[cfg(not(coral_fake_driver))]
fn main() {}
