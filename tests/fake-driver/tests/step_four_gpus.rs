//! **A step over four fake GPUs is over when it is over on every one of them.** The tokens come
//! from the first GPU alone, and its end says nothing of the others: a GPU whose last launch ends
//! with a fault ends the path, and the host reads no token of that step. The engine's path
//! (`coral_runtime_execution::session::path`) on the small Gemma of `support/two_gpus/four.rs`;
//! `path.rs` has the same on one GPU and on two. No kernel runs, and nothing here is proved.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_fake_driver::{all_without_loader_variables, says};
use coral_ffi_fakes::faults::{self, Call as Fault};
use std::sync::{LazyLock, Mutex, PoisonError};
use two_gpus::four;
use two_gpus::path::{fault_name, Driven};
use two_gpus::run::Part;
use two_gpus::Small;

#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

static SMALL: LazyLock<Small> =
    LazyLock::new(|| four::small().unwrap_or_else(|e| panic!("four GPUs: {e}")));

/// The fake's records and faults are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// Runs `body`, the body of the test `name`, alone and without the loader's variables.
fn alone(name: &str, body: impl FnOnce()) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        faults::clear();
        body();
        assert_eq!(faults::left(), [], "a planted fault that no call met");
    }
}

/// A path on the four GPUs, with a step of two requests on its way.
fn stepped() -> Driven<'static> {
    let mut x = Driven::open(&SMALL, 1).unwrap_or_else(|e| panic!("four GPUs: {e}"));
    step(&mut x, 0);
    x
}

fn step(x: &mut Driven<'_>, at: u32) {
    let pages: [[u32; 1]; 2] = [[1], [2]];
    let parts: Vec<Part<'_>> = pages
        .iter()
        .map(|p| Part {
            pages: p,
            start: at,
            tokens: &[7],
        })
        .collect();
    x.step(&parts)
        .unwrap_or_else(|e| panic!("place {at}: {e:?}"));
}

/// More waits than a step has.
const MANY: u32 = 1 << 20;

/// The host asks each GPU for its copies and then for its last launch, and only then the first one
/// for the tokens. So the last wait for any other GPU is for its last launch: that one fails, all
/// before it are good. Control: with every wait good the tokens come, and each GPU was waited for.
#[test]
fn a_step_is_over_when_every_gpu_is_done() {
    alone("a_step_is_over_when_every_gpu_is_done", || {
        let mut x = stepped();
        (0..4).for_each(|gpu| faults::fail(gpu, Fault::EventWait, MANY));
        let tokens = x
            .tokens()
            .unwrap_or_else(|e| panic!("every wait is good: {e:?}"))
            .expect("a step was on its way");
        let waits =
            [0, 1, 2, 3].map(|gpu| MANY - faults::still(gpu, Fault::EventWait).expect("not met"));
        faults::clear();
        assert_eq!(tokens.len(), 2);
        assert!(
            waits.iter().all(|n| *n >= 2),
            "a copy and a launch on each GPU: {waits:?}"
        );
        x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
        for (gpu, n) in (0..).zip(waits).skip(1) {
            let mut x = stepped();
            faults::fail(gpu, Fault::EventWait, n - 1);
            assert_eq!(
                x.tokens(),
                Err(("observe", Some(says(faults::FAILED)))),
                "GPU {gpu}"
            );
            assert_eq!(
                x.path().wait_oldest(false).map_err(|e| fault_name(&e)),
                Err(("ended", None))
            );
            x.close()
                .unwrap_or_else(|f| panic!("GPU {gpu}, the close: {f:?}"));
        }
    });
}
