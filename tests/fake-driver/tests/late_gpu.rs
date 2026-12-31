//! **A GPU whose collective is aborted and faults** (compiled only with `--cfg coral_fake_driver`,
//! on the recording fake vendor and the fake RCCL). On two MI210s a collective that still ran, or
//! started, some half a second after the abort wrote to memory that was not mapped any more, and
//! from then on every call of the process gave 700, on both GPUs.
//!
//! Here GPU `late` stands still in the all-reduce, the watch begins the aborts, and the first
//! question about that GPU's work after them gives 700, as does every driver call of the process
//! from then on. With GPU 1 late, GPU 0 has drained clean by then. In both cases no wait and no
//! question gives evidence, the close says the fault, no memory, graph, module or stream is ended
//! on either GPU, both stay given up, and the process says that it is not healthy. What the server
//! makes of such a close, exit code 4, is in `fake_serve.rs`. Control: without the fault the same
//! session closes whole. It speaks of the process's own word, so this file has one test.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::{c_int, c_uint};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use coral_backend_gpu::backend::REFUSED_ABORTED;
use coral_backend_gpu::device::a_step_is_late;
use coral_fake_driver::says;
use coral_driver_ffi::{CoreSyms, Handle};
use coral_ffi_fakes::rccl::hang::hang_next;
use coral_ffi_fakes::recorder::{recording_syms, Call};
use coral_ffi_fakes::test_support::current_device;
use two_ranks::{alone, session_on, the_teardown, within, Closed};

mod support;
#[path = "support/two_ranks.rs"]
mod two_ranks;

/// `hipErrorIllegalAddress`, which the driver gave.
const LOST: c_int = 700;
/// A step's limit, after which the watch begins the aborts, and how long it then waits: longer than
/// a run.
const SHORT: Duration = Duration::from_millis(100);
const ABORTS: Duration = Duration::from_secs(20);
/// No GPU.
const NONE: c_int = -1;

/// The late GPU, once the aborts have begun.
static LATE: AtomicI32 = AtomicI32::new(NONE);
/// It has faulted.
static FAULTED: AtomicBool = AtomicBool::new(false);
/// What the driver was asked to end or to free since the aborts.
static ENDED: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
/// Whether what is ended is written down.
static CLOSES: AtomicBool = AtomicBool::new(false);

/// Vendor calls that give [`LOST`] once the late GPU has faulted. Those marked `ends` are written
/// down first.
macro_rules! lose {
    ($($name:ident ($($a:ident: $t:ty),*) $($ends:ident)?;)*) => {
        $(unsafe extern "C" fn $name($($a: $t),*) -> c_int {
            $(lose!(@ $ends $name);)?
            if FAULTED.load(Ordering::SeqCst) {
                return LOST;
            }
            // SAFETY: the runtime's own arguments, handed on.
            unsafe { (recording_syms().$name)($($a),*) }
        })*
        /// Every one of them in the runtime's table.
        fn faulting(s: &mut CoreSyms) {
            $(s.$name = $name;)*
            s.event_query = event_query;
        }
    };
    (@ ends $name:ident) => {
        if CLOSES.load(Ordering::SeqCst) {
            ENDED.lock().unwrap_or_else(PoisonError::into_inner).push(stringify!($name));
        }
    };
}

lose! {
    set_device(device: c_int);
    event_create_with_flags(event: *mut Handle, flags: c_uint);
    event_record(event: Handle, stream: Handle);
    event_synchronize(event: Handle);
    event_destroy(event: Handle);
    stream_wait_event(stream: Handle, event: Handle, flags: c_uint);
    stream_synchronize(stream: Handle);
    malloc(p: *mut Handle, len: usize);
    host_alloc(p: *mut Handle, len: usize, flags: c_uint);
    free(p: Handle) ends;
    host_free(p: Handle) ends;
    graph_exec_destroy(graph: Handle) ends;
    graph_destroy(graph: Handle) ends;
    module_unload(module: Handle) ends;
    stream_destroy(stream: Handle) ends;
}

/// The first one about the late GPU's work is the fault.
unsafe extern "C" fn event_query(event: Handle) -> c_int {
    if LATE.load(Ordering::SeqCst) == current_device() {
        FAULTED.store(true, Ordering::SeqCst);
    }
    if FAULTED.load(Ordering::SeqCst) {
        return LOST;
    }
    // SAFETY: the runtime's own event, handed on.
    unsafe { (recording_syms().event_query)(event) }
}

/// The session whose GPU `late` stands still, aborted and closed. `faults`: that GPU then faults.
/// What the close gave, and what was ended.
fn closed_after_the_abort(late: usize, faults: bool) -> (Closed, Vec<&'static str>) {
    let c = within("a session with a late GPU", move || {
        let set = |dev: &mut coral_backend_hip::HipGpu| {
            dev.set_step_limit(SHORT);
            dev.set_abort_limit(ABORTS);
        };
        let mut s = session_on([1, 1], faulting, set);
        hang_next(u32::try_from(late).expect("a rank"));
        assert_eq!(
            [s.half(0), s.half(1)],
            [Ok(()), Ok(())],
            "each GPU has its half"
        );
        let mut word = |d: usize, wait: bool| {
            s.sides
                .observe(d, &s.tickets[d], wait)
                .map(|_| ())
                .map_err(|f| coral_fake_driver::told(&f))
        };
        assert_eq!(
            word(1 - late, true),
            Err(says(REFUSED_ABORTED)),
            "the watch began the aborts"
        );
        for d in [0, 1] {
            assert_eq!(
                [word(d, false), word(d, true)],
                [Err(says(REFUSED_ABORTED)); 2],
                "GPU {d} gives no evidence"
            );
        }
        CLOSES.store(true, Ordering::SeqCst);
        if faults {
            LATE.store(c_int::try_from(late).expect("a GPU"), Ordering::SeqCst);
        }
        s.closed(the_teardown)
    });
    CLOSES.store(false, Ordering::SeqCst);
    LATE.store(NONE, Ordering::SeqCst);
    assert_eq!(
        FAULTED.swap(false, Ordering::SeqCst),
        faults,
        "the fault was met"
    );
    (
        c,
        std::mem::take(&mut *ENDED.lock().unwrap_or_else(PoisonError::into_inner)),
    )
}

#[test]
fn a_late_gpu_that_faults_after_the_abort_gives_no_token_and_frees_nothing() {
    let _alone = alone();
    for late in [0, 1] {
        let (c, ended) = closed_after_the_abort(late, false);
        assert_eq!(
            (c.got, &c.given_up[..]),
            (Ok(()), &[false, false][..]),
            "control: GPU {late} late, no fault"
        );
        for what in ["free", "graph_exec_destroy", "stream_destroy"] {
            assert!(
                ended.contains(&what),
                "control: {what} is seen, of {ended:?}"
            );
        }
        assert!(!a_step_is_late(), "control: the session closed whole");
    }
    for late in [0, 1] {
        let (c, ended) = closed_after_the_abort(late, true);
        assert_eq!(
            (c.got, &c.given_up[..]),
            (Err(says(LOST)), &[true, true][..]),
            "GPU {late} late"
        );
        assert_eq!(ended, [""; 0], "GPU {late} late: nothing is ended or freed");
        let drained = c
            .calls
            .iter()
            .any(|x| matches!(x, Call::StreamSync { device: 0, .. }));
        assert_eq!(
            drained,
            late == 1,
            "GPU 0 drains first, and clean unless it is the late one"
        );
        // A GPU given up counts for good, so this shows something for GPU 0 alone, the first.
        assert!(
            a_step_is_late(),
            "GPU {late} late: the process says that it is healthy"
        );
    }
}
