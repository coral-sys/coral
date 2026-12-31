//! **No client hears a token that the host read after an abort began**, on two fake GPUs (compiled
//! only with `--cfg coral_fake_driver`): over the small model of `running_two.rs`, in a process of
//! its own, since each case opens a session. No kernel runs, and nothing here is proved.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

extern crate coral_kernel_host as real_host;

use coral_backend_hip::HipBackend;
use coral_format_tensor::safetensors::Safetensors;
use coral_test_plans::libraries::LmRule;
use coral_policy_prefix_cache::RadixCache;
use coral_ffi_fakes::gpu_time::{self, Blocks, Takes};
use coral_plan_schema::open::SessionConfig;
use coral_server_worker::BatchExecutor;
use coral_runtime_serving::{ServingSession, MultiGpuLimits, TensorCodec, WordKindData};
use coral_runtime_plugin::plugin::backend::DeviceCollective;
use driven::batch_session::{self, DrivenRequests, REQUEST_SLOTS};
use real_host::either::HostKernels;
use real_host::kernel::HostSliceKernel;
use served_two::{alone, cache, config, driving, token, TwoGpus, TWO};
use shared::{after_the_next_read, locked, Handles, Shared};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use two_gpus::{pick, Linked};

/// The card of `graph_order/shared.rs`.
mod card {
    pub use coral_backend_hip::{
        HipBackend as Backend, HipOpener as Opener, HipPendingGroupJoin as PendingGroupJoin,
    };
}
#[path = "support/driven.rs"]
mod driven;
#[path = "support/fill.rs"]
mod fill;
#[path = "support/served_two.rs"]
mod served_two;
#[path = "graph_order/shared.rs"]
mod shared;
#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

/// After how many more good waits of the host an abort begins; 0: never.
static ABORT_AFTER: AtomicU64 = AtomicU64::new(0);

/// The good wait that the count names begins the aborts of the session, as its watch does that
/// found the wait late just before it came back.
fn abort_when_counted(b: &mut HipBackend) {
    if ABORT_AFTER.try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1)) == Ok(1) {
        b.abort_comm().expect("the aborts begin");
    }
}

/// A session on two GPUs of which the test keeps a share, whose request slots have the pages.
fn shared_session() -> (DrivenRequests<impl BatchExecutor>, Handles) {
    shared_records(1)
}

/// The same with at most `depth` records on their way.
fn shared_records(depth: usize) -> (DrivenRequests<impl BatchExecutor>, Handles) {
    pick::install();
    let kernel = HostKernels {
        first: HostSliceKernel,
        second: fill::FillKernel,
    };
    let handles = Handles::default();
    let target = Shared::new(TwoGpus, Handles::clone(&handles), abort_when_counted);
    let open =
        ServingSession::<Linked, LmRule, Safetensors, _, _>::open(TWO.1.clone(), target, kernel);
    let open = open.unwrap_or_else(|why| panic!("they did not open: {why:?}"));
    let rule = MultiGpuLimits { depth, feed: false };
    let s = open.running::<RadixCache>(
        SessionConfig {
            max_submissions_in_flight: depth as u64,
            side_by_side_tokens: 0,
            ..config(65, REQUEST_SLOTS)
        },
        TensorCodec::Int(WordKindData::U32),
        cache(),
        rule,
    );
    (
        DrivenRequests::with_records(
            driving(s.unwrap_or_else(|n| panic!("no session: {:?}", n.why))),
            depth,
        ),
        handles,
    )
}

/// More waits than a step has.
const MANY: u64 = 1 << 20;

/// **No client hears a token that the host read after an abort began** (`HostSide::run_host_read`
/// asks once it has the bytes): it is none of the record's, and its client hears the fault. The
/// abort begins after a good wait of the step, and there are two kinds: one after which another
/// wait is left, which then refuses, and the last, after which nothing but the host's read is left.
/// A step without an abort says how many waits there are, and gives its token.
#[test]
fn a_token_that_the_host_read_after_an_abort_reaches_no_client() {
    alone(
        "a_token_that_the_host_read_after_an_abort_reaches_no_client",
        || {
            let order = |waits| ABORT_AFTER.swap(waits, Ordering::SeqCst);
            let aborted = |at: u64| {
                let (x, _handles) = shared_session();
                let mut left = 0;
                let begun = || {
                    left = order(0);
                    left == 0
                };
                let met = batch_session::an_aborted_step(x, || assert_eq!(order(at), 0), begun);
                (met, left)
            };
            let (met, left) = aborted(MANY);
            let waits = MANY - left;
            assert!(
                !met && waits >= 2,
                "a step on two GPUs has a wait for each, not {waits}"
            );
            assert_eq!([aborted(1), aborted(waits)], [(true, 0); 2]);
        },
    );
}

/// **Nor one that the host had just read as the abort began**: the question stands after the copy.
/// One asked before it would find no abort yet.
#[test]
fn a_token_that_was_just_read_as_an_abort_began_reaches_no_client() {
    alone(
        "a_token_that_was_just_read_as_an_abort_began_reaches_no_client",
        || {
            let (x, handles) = shared_session();
            let abort = move || {
                let gpus = locked(&handles);
                locked(&gpus[0].1)
                    .as_mut()
                    .expect("GPU 0")
                    .abort_comm()
                    .expect("the aborts begin");
            };
            let plant = || {
                assert!(
                    !after_the_next_read(Some(Box::new(abort))),
                    "an order from before"
                )
            };
            let begun = batch_session::an_aborted_step(x, plant, || !after_the_next_read(None));
            assert!(begun, "the host read no slot for the step");
        },
    );
}

/// **Nor a token of a record that was queued behind the aborted one**, although the driver says
/// that it ended well: the fake GPUs finish both records at once. Each is of a request of its own.
/// The abort begins after the first good wait. (The session takes as many as its root allows. How
/// the server's scheduler has two is asked below.)
#[test]
fn a_record_behind_an_aborted_one_gives_no_token() {
    alone("a_record_behind_an_aborted_one_gives_no_token", || {
        let order = |waits| ABORT_AFTER.swap(waits, Ordering::SeqCst);
        let (x, _handles) = shared_records(2);
        batch_session::an_aborted_step_of_two(
            x,
            token,
            false,
            || assert_eq!(order(1), 0),
            || order(0) == 0,
        );
    });
}

/// **Nor when the abort comes in that record's own wait**, the one before it being home and its
/// token with its client. The abort begins after the second record's first good wait, so the driver
/// calls the other GPU's half complete and the session refuses it.
#[test]
fn an_abort_in_the_second_records_wait_takes_its_token_alone() {
    alone(
        "an_abort_in_the_second_records_wait_takes_its_token_alone",
        || {
            let order = |waits| ABORT_AFTER.swap(waits, Ordering::SeqCst);
            let (x, _handles) = shared_records(2);
            // A record runs until the host waits for it: else the fake is done with each one at
            // once, and a wait for one takes in every later one too.
            let us = Duration::from_micros;
            gpu_time::set(Some(Takes {
                graph: us(1000),
                call: us(0),
                blocks: Blocks::Never,
                copy: us(1),
            }));
            batch_session::an_aborted_step_of_two(
                x,
                token,
                true,
                || assert_eq!(order(1), 0),
                || order(0) == 0,
            );
            gpu_time::set(None);
        },
    );
}

/// **As the server's scheduler has it, the next record is ready while it waits for the one that
/// runs**: an abort in that wait takes the tokens of both, and the ready one does not go. Both are
/// of the same two requests.
#[test]
fn an_abort_in_the_wait_lets_no_ready_record_go() {
    alone("an_abort_in_the_wait_lets_no_ready_record_go", || {
        let order = |waits| ABORT_AFTER.swap(waits, Ordering::SeqCst);
        let (x, _handles) = shared_session();
        batch_session::an_abort_with_the_next_one_ready(
            x,
            token,
            false,
            || assert_eq!(order(1), 0),
            || order(0) == 0,
        );
    });
}

/// **And in the wait for the one that went right behind it**: the tokens before are with their
/// clients, and no other one is.
#[test]
fn an_abort_behind_a_record_that_went_at_once_takes_its_tokens_alone() {
    alone(
        "an_abort_behind_a_record_that_went_at_once_takes_its_tokens_alone",
        || {
            let order = |waits| ABORT_AFTER.swap(waits, Ordering::SeqCst);
            let (x, _handles) = shared_session();
            batch_session::an_abort_with_the_next_one_ready(
                x,
                token,
                true,
                || assert_eq!(order(1), 0),
                || order(0) == 0,
            );
        },
    );
}
