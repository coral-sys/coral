//! **The root's running session on the fake GPU** (compiled only with `--cfg coral_fake_driver`):
//! opened, asked, driven by request slots and closed as the serving loop does it, through
//! `LmSession` and `LmRunningSession` of the root coral-shared-mi210. A request runs to its end;
//! one of the most rows runs alone and one row more is refused; a call that panics leaves nothing
//! to go on with; each call refuses a wrong name or number by its own reason, and no reader sees
//! that it was asked.
//!
//! **The root here is its own source file**, `engines/shared/mi210/src/lib.rs`, compiled into this
//! test. A root names its plugins and takes no other, so two crate names are this file's own here:
//! `coral_device_mi210` (the MI210's checks of its files, with the stand-in files' pins and a fake
//! device) and `coral_kernel_host` (its host kernels for weights, of which the one that copies
//! panics when a test says so).
//!
//! The tokens are the fake sampler's. No kernel runs, and nothing here is proved.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

extern crate coral_kernel_host as real_host;
extern crate coral_device_mi210 as real_mi210;
extern crate self as coral_kernel_host;
extern crate self as coral_device_mi210;

use coral_backend_hip::{HipBackend, HipGpu, HipOpener, HipPendingGroupJoin};
use coral_backend_gpu::backend::SimtComm;
use coral_backend_gpu::files::KernelFile;
use coral_runtime_executor::Executor;
use coral_fake_driver::stand_in::{declare, copy_of};
use coral_backend_gpu_init::Pins;
use coral_fake_driver::startup::{pinned_collectives, FakeCollectives};
use coral_fake_driver::small::{self, SmallModel};
use coral_fake_driver::{all_without_loader_variables, fake_device, register_kernels};
use coral_ffi_fakes::recorder::take_calls;
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire, SessionConfig, TableConfigWire};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use coral_runtime_requests::{ServerEndReason, SubmitErrorWire};
use driven::batch_session::{self, DrivenRequests, REQUEST_SLOTS};
use driven::{Driven, Shares};
use real_mi210::Mi210Vendor;
use coral_backend_gpu_init::target::on_fake::FakeTarget;
use coral_backend_gpu_init::target::CheckedDeviceFiles;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{LazyLock, Mutex, PoisonError};
use vstd::prelude::Ghost;

pub use real_mi210::{a_step_is_late, constants, look_first, pins};
/// The kernels that the root names: made up from its plans, whose stand-ins no card declares.
pub use coral_test_plans::made_up::Kernels as Mi210Kernels;

/// The checked caller of the root, by its own source: the functions run here are the ones that
/// Verus checks there.
#[path = "../../witness/root-caller/src/calls.rs"]
#[allow(
    dead_code,
    reason = "this test runs a client's calls; the others are for Verus"
)]
mod calls;
#[path = "support/driven.rs"]
mod driven;
#[path = "support/two_gpus/pick.rs"]
#[allow(dead_code, reason = "the sampler has more than this test uses")]
mod pick;
#[path = "support/root_mi210_lm.rs"]
#[allow(dead_code, reason = "a root's calls that this test does not make")]
mod root;
/// What the root picks, as `calls` names it.
pub use root::Mi210Lm as Picks;

/// The small model's tokens, for the sampler.
pub mod widths {
    pub use coral_fake_driver::small::VOCAB;
}

/// The kernel that copies, which panics when a test says so.
#[path = "support/fill.rs"]
pub mod fill;

/// The host kernels for weights, by the names that the root asks their crate for.
pub mod weights {
    use super::fill::FillKernel;
    use super::real_host::either::HostKernels;
    use super::real_host::weights::{weight_kernels as real, WeightSlices};

    /// The type of [`weight_kernels`].
    pub type WeightKernels = HostKernels<WeightSlices, FillKernel>;

    /// The host's work, with this file's kernel that copies.
    pub fn weight_kernels() -> WeightKernels {
        HostKernels {
            first: real().first,
            second: FillKernel,
        }
    }
}

type Make = fn(i32, &[KernelFile], &[PinnedFile]) -> Result<HipGpu, String>;

fn device(ordinal: i32, kernels: &[KernelFile], matrix: &[PinnedFile]) -> Result<HipGpu, String> {
    register_kernels(kernels);
    fake_device(ordinal, matrix)
}

/// **The MI210 as the root names it, on the fake GPU.** It is given the real pins, which no
/// stand-in file matches, and checks the files against theirs.
pub struct Mi210Target {
    _real: coral_backend_gpu_init::Pins,
}

impl Mi210Target {
    /// As `coral_device_mi210::Mi210Target::pinned`.
    pub const fn pinned(pins: Pins) -> Self {
        Mi210Target { _real: pins }
    }

    fn fake() -> FakeTarget<Mi210Vendor, Make, FakeCollectives> {
        FakeTarget {
            target: real_mi210::Mi210Target::pinned(copy_of(&SMALL.1)),
            device,
            collectives: pinned_collectives as FakeCollectives,
        }
    }
}

impl ServedTarget for Mi210Target {
    type B = HipBackend;
    type Comm = SimtComm;
    type Opener = HipOpener;
    type Join = HipPendingGroupJoin;
    type Files = CheckedDeviceFiles;

    fn check(
        &self,
        given: Vec<NamedGroup>,
        at: &[u32],
    ) -> Result<(CheckedDeviceFiles, Vec<NamedDigest>), TargetRefused> {
        Self::fake().check(given, at)
    }

    fn openers(
        &self,
        f: CheckedDeviceFiles,
        d: &DeploymentData,
        at: &[u32],
        secs: u32,
    ) -> Result<Vec<HipOpener>, TargetRefused> {
        Self::fake().openers(f, d, at, secs)
    }

    fn has_code(b: &HipBackend, l: &LaunchData) -> bool {
        FakeTarget::<Mi210Vendor, Make, FakeCollectives>::has_code(b, l)
    }
}

impl Shares for root::LmRunningSession<root::Mi210Lm> {
    fn claim_for_stream(&self, x: &driven::StreamOf<Self>) {
        Self::claim_for_stream(self, x);
    }
}

/// The small model, and the pins of its files.
static SMALL: LazyLock<(SmallModel, Pins)> = LazyLock::new(|| {
    let made = small::files().unwrap_or_else(|e| panic!("{e}"));
    let mut x = small::all(&made).unwrap_or_else(|e| panic!("{e}"));
    declare(&mut x.open).unwrap_or_else(|e| panic!("{e}"));
    (x, made.pins())
});

/// The fake GPU, its calls and its sampler are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// Runs `body`, the body of the test `name`, alone and without the loader's variables.
fn alone(name: &str, body: impl FnOnce()) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        body();
    }
}

fn opened(c: OpenConfig) -> root::LmSession<root::Mi210Lm> {
    root::open(c).unwrap_or_else(|n| panic!("the MI210 did not open: {:?}", n.into_parts()))
}

/// The block table of the config's one store.
fn table(c: &mut SessionConfig) -> &mut TableConfigWire {
    c.stores[0].table.as_mut().expect("a block table")
}

/// The root's session, started as `edit` leaves the small model's config.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, when the session starts, and ends it"
)]
fn started(
    edit: impl FnOnce(&mut SessionConfig),
) -> Result<root::LmRunningSession<root::Mi210Lm>, root::LmNotStarted> {
    let mut c = SMALL.0.session.clone();
    // Few pages, so that a request soon reaches the most that it may take.
    c.stores[0].units = 6;
    c.max_request_tokens = c.max_request_tokens.min(6 * c.stores[0].cells_per_unit);
    c.request_slots = REQUEST_SLOTS.into();
    edit(&mut c);
    pick::install();
    opened(SMALL.0.open.clone()).running(c)
}

/// The root's session, whose request slots have the pages.
fn driven_session(
    edit: impl FnOnce(&mut SessionConfig),
) -> DrivenRequests<root::LmRunningSession<root::Mi210Lm>> {
    let s = started(edit).unwrap_or_else(|n| {
        let (why, closed) = n.into_parts();
        panic!("no session: {why:?}, closed: {:?}", closed.err())
    });
    let update = table(&mut SMALL.0.session.clone()).update_plans[0];
    DrivenRequests::new(Driven::new(
        s,
        SMALL.0.classes.clone(),
        SMALL.0.open.load_plan,
        update,
    ))
}

fn token(step: u64, row: u64) -> i128 {
    pick::token(0, step, row).into()
}

/// A request to its end, one of the most rows, every refusal, and the close.
#[test]
fn a_session_serves_and_refuses() {
    alone("a_session_serves_and_refuses", || {
        batch_session::one_after_another(driven_session(|_| {}), token, pick::install);
    });
}

/// The root hands each call on to the session's own of its name.
#[test]
fn no_two_calls_of_the_root_are_swapped() {
    alone("no_two_calls_of_the_root_are_swapped", || {
        batch_session::no_two_calls_are_swapped(driven_session(|c| c.max_unread_outputs = 2));
    });
}

#[test]
fn what_a_client_received_may_be_asked_of_any_stream() {
    let name = "what_a_client_received_may_be_asked_of_any_stream";
    alone(name, || {
        batch_session::claim_for_each_stream(driven_session(|_| {}), token)
    });
}

/// A prompt of 5 tokens stays within one page, and one of 18 goes past a page's end.
#[test]
fn a_prompt_goes_in_one_token_a_record() {
    alone("a_prompt_goes_in_one_token_a_record", || {
        let mut x = driven_session(|_| {});
        for rows in [5, 18] {
            pick::install();
            batch_session::a_prompt_token_by_token(&mut x, token, pick::install, rows);
        }
    });
}

/// The GPU is given back while the stack unwinds, so it opens again.
#[test]
fn a_call_that_panics_leaves_no_session() {
    alone("a_call_that_panics_leaves_no_session", || {
        batch_session::a_panic(driven_session(|_| {}), &fill::PANICS);
        assert!(
            opened(SMALL.0.open.clone()).close().is_ok(),
            "the GPU opens again"
        );
    });
}

/// The control: a sampler that writes no token at the first step is heard.
#[test]
fn a_token_that_is_not_the_steps_own_is_noticed() {
    alone("a_token_that_is_not_the_steps_own_is_noticed", || {
        let mut x = driven_session(|_| {});
        pick::plant(0, pick::Mistake::KeepsTheLast);
        let run = catch_unwind(AssertUnwindSafe(|| {
            batch_session::to_its_end(&mut x, token)
        }));
        let why = run.expect_err("the wrong token passes");
        let why = why.downcast_ref::<String>().map_or("", String::as_str);
        assert!(why.contains("token 0"), "{why}");
    });
}

/// **The decode rule refuses a prompt with a token past the vocabulary**, wherever it stands,
/// without the frontend that looks first (`fake_serve.rs`): nobody is let in, no reader sees that
/// it was asked, and no GPU is asked for anything. The last token of the vocabulary is let in, and
/// the next request runs to its end.
#[test]
fn a_token_past_the_vocabulary_is_let_in_by_nobody() {
    alone("a_token_past_the_vocabulary_is_let_in_by_nobody", || {
        let mut x = driven_session(|_| {});
        let past = u32::try_from(small::VOCAB).expect("a small vocabulary");
        for prompt in [
            &[past][..],
            &[past, 1, 2],
            &[1, past, 2],
            &[1, 2, past],
            &[u32::MAX],
        ] {
            let (_, seen) = (take_calls(), x.x.seen());
            let (answer, let_in) = x.x.ask(driven::request(prompt, 2));
            let why = answer.err();
            assert!(
                matches!(why, Some(SubmitErrorWire::Invalid)),
                "{prompt:?}: {why:?}"
            );
            assert!(
                let_in.requests.is_empty() && x.x.seen() == seen,
                "{prompt:?}: a reader sees that it was asked"
            );
            assert!(take_calls().is_empty(), "{prompt:?}: a refusal asks no GPU");
        }
        batch_session::to_its_end(&mut x, token);
        x.x.admit(driven::request(&[1, past - 1], 2));
    });
}

/// **What the checked caller of the root promises is not empty**: two clients of the root, served
/// in the same records to their ends, each hold their tokens and the end, and the caller's own
/// functions (`calls::LmClient`) say of both that the release claim covers them. What they say is
/// proved; that there is something to say it of is what runs here.
#[test]
fn what_two_clients_of_the_root_hold_to_the_end_is_claimed() {
    alone(
        "what_two_clients_of_the_root_hold_to_the_end_is_claimed",
        || {
            let mut x = driven_session(|_| {});
            let two = batch_session::two_side_by_side(&mut x, token);
            both_are_claimed(x.x, two);
        },
    );
}

/// The two clients of `x` hold what `two` says that each was told, and it is claimed.
fn both_are_claimed(
    x: Driven<root::LmRunningSession<root::Mi210Lm>>,
    two: [(
        driven::StreamOf<root::LmRunningSession<root::Mi210Lm>>,
        Vec<i128>,
    ); 2],
) {
    let [(a, for_a), (b, for_b)] = two;
    let mut a = calls::LmClient::new(a, Ghost::assume_new());
    let mut b = calls::LmClient::new(b, Ghost::assume_new());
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

/// A block table whose row is said in bytes, 4 for each entry, is not the one that the plans write.
#[test]
fn a_table_width_in_bytes_is_refused() {
    alone("a_table_width_in_bytes_is_refused", || {
        let (why, closed) = started(|c| table(c).max_units_per_request *= 4)
            .err()
            .expect("it started")
            .into_parts();
        assert!(
            matches!(&why, OpenRefusedWire::Startup { why, .. } if why.contains("is not as long as the plans' own")),
            "{:?}",
            why
        );
        assert!(
            closed.is_ok(),
            "the devices closed, and the refusal says so"
        );
    });
}

/// Two GPUs over a plan for one, and without the collective library, are refused.
#[test]
fn a_second_gpu_is_refused_by_name() {
    alone("a_second_gpu_is_refused_by_name", || {
        let mut c = SMALL.0.open.clone();
        c.devices = vec![0, 1];
        let why = root::open(c).err();
        assert!(why.is_some(), "two GPUs opened over a plan for one");
    });
}
