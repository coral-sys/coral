//! **The running session of coral-runtime-serving on two fake GPUs** (compiled only with
//! `--cfg coral_fake_driver`): the same requests and refusals as `running.rs`, over a small Llama
//! whose plans are for two GPUs. The target is `support/served_two.rs`'s: it has the small model's
//! files, and gives both GPUs one group. The tokens are the fake sampler's, of rank 0. No kernel
//! runs, and nothing here is proved.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

extern crate coral_kernel_host as real_host;

use coral_format_tensor::safetensors::Safetensors;
use coral_test_plans::libraries::LmRule;
use coral_plan_schema::open::{OpenRefusedWire, SessionConfig};
use coral_policy_prefix_cache::RadixCache;
use coral_runtime_serving::{
    NotStarted, RunningSession, ServingSession, MultiGpuLimits, TargetNotOpened, TensorCodec,
    WordKindData,
};
use coral_runtime_requests::ServerEndReason;
use driven::batch_session::{self, DrivenRequests, REQUEST_SLOTS};
use driven::{Driven, Shares};
use real_host::either::HostKernels;
use real_host::kernel::HostSliceKernel;
use served_two::{alone, cache, config, driving, token, Kernel, TwoGpus, TWO};
use two_gpus::{pick, Linked};
use vstd::prelude::Ghost;

/// The checked caller of coral-runtime-serving, by its own source: the functions run here are the
/// ones that Verus checks there.
#[path = "../../witness/root-caller/src/claimed.rs"]
#[allow(
    dead_code,
    reason = "`reach`, which asks the two clients itself, is for Verus"
)]
mod claimed;
#[path = "support/driven.rs"]
mod driven;
#[path = "support/fill.rs"]
mod fill;
#[path = "support/served_two.rs"]
mod served_two;
#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

type Open = ServingSession<Linked, LmRule, Safetensors, TwoGpus, Kernel>;
type Running = RunningSession<Linked, LmRule, Safetensors, TwoGpus, Kernel, RadixCache>;

impl Shares for Running {
    fn claim_for_stream(&self, x: &driven::StreamOf<Self>) {
        Self::claim_for_stream(self, x);
    }
}

fn try_open() -> Result<Open, TargetNotOpened> {
    let kernel = HostKernels {
        first: HostSliceKernel,
        second: fill::FillKernel,
    };
    ServingSession::open::<_, _>(TWO.1.clone(), TwoGpus, kernel)
}

/// A session of a root that allows two records on their way on several GPUs.
fn started(c: SessionConfig) -> Result<Running, Box<NotStarted>> {
    pick::install();
    let open = try_open().unwrap_or_else(|why| panic!("they did not open: {why:?}"));
    open.running::<RadixCache>(
        c,
        TensorCodec::Int(WordKindData::U32),
        cache(),
        MultiGpuLimits {
            depth: 2,
            feed: false,
        },
    )
    .map_err(Box::new)
}

/// The session, whose request slots have the pages.
fn driven_session(queue: u64) -> DrivenRequests<Running> {
    let s = started(config(queue, REQUEST_SLOTS));
    DrivenRequests::new(driving(s.unwrap_or_else(|n| {
        panic!("no session: {:?}, closed: {:?}", n.why, n.closed.err())
    })))
}

/// A request to its end, one of the most rows, every refusal, and the close.
#[test]
fn two_gpus_serve_and_refuse() {
    alone("two_gpus_serve_and_refuse", || {
        batch_session::one_after_another(driven_session(65), token, pick::install);
    });
}

/// coral-runtime-serving hands each call on to the session's own of its name.
#[test]
fn no_two_calls_of_the_running_session_are_swapped() {
    alone("no_two_calls_of_the_running_session_are_swapped", || {
        batch_session::no_two_calls_are_swapped(driven_session(2));
    });
}

/// Unwinding ends no communicator, since that takes both ranks: they are leaked, and the GPUs stay
/// claimed until the process ends, as the server's does after a panic.
#[test]
fn a_call_that_panics_leaves_no_session_on_two_gpus() {
    alone("a_call_that_panics_leaves_no_session_on_two_gpus", || {
        batch_session::a_panic(driven_session(65), &fill::PANICS);
        let why = try_open().err().map(|n| n.into_parts().0);
        assert!(
            matches!(&why, Some(OpenRefusedWire::Device { why }) if why.contains("Held")),
            "{why:?}"
        );
    });
}

/// **With a depth over the root's no session opens on two GPUs, and the refusal says why.** The
/// GPUs are closed, and a session opens on them after it.
#[test]
fn two_gpus_with_more_records_than_their_root_allows_are_refused_by_name() {
    alone(
        "two_gpus_with_more_records_than_their_root_allows_are_refused_by_name",
        || {
            let n = started(SessionConfig {
                max_submissions_in_flight: 3,
                side_by_side_tokens: 0,
                ..config(65, REQUEST_SLOTS)
            })
            .err()
            .expect("it opened");
            assert!(
                matches!(&n.why, OpenRefusedWire::Startup { why, .. } if why.starts_with("on more than one GPU")),
                "{:?}",
                n.why
            );
            assert!(n.closed.is_ok(), "the GPUs closed, and the refusal says so");
            batch_session::one_after_another(driven_session(65), token, pick::install);
        },
    );
}

/// **What the checked caller promises is not empty**: two clients, served in the same records to
/// their ends, each hold their tokens and the end, and the caller's own functions
/// (`claimed::OneClient`) say of both that the release claim covers them. What they say is proved;
/// that there is something to say it of is what runs here.
#[test]
fn what_two_clients_hold_to_the_end_is_claimed() {
    alone("what_two_clients_hold_to_the_end_is_claimed", || {
        let mut x = driven_session(65);
        let two = batch_session::two_side_by_side(&mut x, token);
        both_are_claimed(x.x, two);
    });
}

/// The two clients of `x` hold what `two` says that each was told, and it is claimed.
fn both_are_claimed(x: Driven<Running>, two: [(driven::StreamOf<Running>, Vec<i128>); 2]) {
    let [(a, for_a), (b, for_b)] = two;
    let mut a = claimed::OneClient::new(a, Ghost::assume_new());
    let mut b = claimed::OneClient::new(b, Ghost::assume_new());
    a.stream.apart(&b.stream);
    for most in [1, 1000] {
        for c in [&mut a, &mut b] {
            c.hear(most);
            assert!(
                c.claims(&x.s, Ghost::assume_new()).is_some(),
                "the session is there"
            );
        }
        assert!(
            most > 1 || (a.got.len() == 1 && b.got.len() == 1),
            "one item each"
        );
    }
    driven::holds_all(&a.got, &for_a);
    driven::holds_all(&b.got, &for_b);
    let mut s = x.s;
    s.shutdown(ServerEndReason::Stopped);
    s.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
}
