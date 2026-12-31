//! `DriverRuntime::destroy_graph` against counting fake symbols: each executable is destroyed
//! exactly once, by the call or by teardown, never by both; an unknown or already destroyed graph
//! is refused with no vendor call.
use super::*;
use coral_tcb::digest::sha256;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Mutex, PoisonError};

/// The executables destroyed so far, in call order, and how many templates.
static EXECS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static TEMPLATES: AtomicUsize = AtomicUsize::new(0);
/// When set, the next executable destroy fails with this code (and is not counted).
static FAIL_NEXT: AtomicUsize = AtomicUsize::new(0);
/// Stream syncs so far; when `FAIL_SYNC` is set, the next sync fails with it.
static SYNCS: AtomicUsize = AtomicUsize::new(0);
static FAIL_SYNC: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn sync(_: Handle) -> c_int {
    let code = FAIL_SYNC.swap(0, SeqCst);
    if code != 0 {
        return c_int::try_from(code).unwrap();
    }
    SYNCS.fetch_add(1, SeqCst);
    0
}

unsafe extern "C" fn exec_destroy(e: Handle) -> c_int {
    let code = FAIL_NEXT.swap(0, SeqCst);
    if code != 0 {
        return c_int::try_from(code).unwrap();
    }
    EXECS.lock().unwrap().push(e as usize);
    0
}

unsafe extern "C" fn template_destroy(_: Handle) -> c_int {
    TEMPLATES.fetch_add(1, SeqCst);
    0
}

/// The tests share the counters, so they run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// A runtime whose graph destroys are counted, with the counters reset.
fn counted() -> DriverRuntime {
    EXECS.lock().unwrap().clear();
    TEMPLATES.store(0, SeqCst);
    FAIL_NEXT.store(0, SeqCst);
    SYNCS.store(0, SeqCst);
    FAIL_SYNC.store(0, SeqCst);
    let mut syms = fake();
    (
        syms.graph_exec_destroy,
        syms.graph_destroy,
        syms.stream_synchronize,
    ) = (exec_destroy, template_destroy, sync);
    let rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let code = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    assert!(rt
        .register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
        .is_ok());
    rt
}

/// Capture an empty graph whose executable handle is `h`.
fn capture(rt: &mut DriverRuntime, h: usize) -> GraphHandle {
    assert_eq!(status_of(rt.begin_capture()), 0);
    unsafe {
        rt.end_capture_with(|e, _| {
            *e = h as Handle;
            0
        })
    }
    .unwrap()
}

/// A launched graph's executable is destroyed once by the call (its template was released at the
/// launch, so it is not destroyed again); teardown then destroys only the other graph. Every later
/// use of the destroyed graph is refused with no vendor call.
#[test]
fn a_destroyed_graph_is_destroyed_once_and_never_used_again() {
    let _s = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let mut rt = counted();
    let (a, b) = (capture(&mut rt, 0xa1), capture(&mut rt, 0xb2));
    assert_eq!(status_of(rt.graph_launch(a)), 0);
    assert_eq!(
        TEMPLATES.load(SeqCst),
        1,
        "the first launch released a's template"
    );
    assert_eq!(status_of(unsafe { rt.destroy_graph(a) }), 0);
    assert_eq!(*EXECS.lock().unwrap(), [0xa1]);
    assert_eq!(
        TEMPLATES.load(SeqCst),
        1,
        "a's template is not destroyed twice"
    );
    // Refused, calling nothing: a second destroy, a launch, a read-back.
    assert_eq!(status_of(unsafe { rt.destroy_graph(a) }), ERR_INVALID_VALUE);
    assert_eq!(status_of(rt.graph_launch(a)), ERR_INVALID_VALUE);
    assert_eq!(status_of(rt.graph_edges(a)), ERR_INVALID_VALUE);
    assert_eq!(*EXECS.lock().unwrap(), [0xa1]);
    // The other graph is untouched and still launches.
    assert_eq!(status_of(rt.graph_launch(b)), 0);
    drop(rt);
    assert_eq!(
        *EXECS.lock().unwrap(),
        [0xa1, 0xb2],
        "teardown destroyed only b, and a once in all"
    );
    assert_eq!(TEMPLATES.load(SeqCst), 2);
}

/// A graph never launched: the call destroys its executable and its template, and teardown destroys
/// neither again.
#[test]
fn an_unlaunched_graph_loses_its_template_too() {
    let _s = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let mut rt = counted();
    let a = capture(&mut rt, 0xa1);
    assert_eq!(status_of(unsafe { rt.destroy_graph(a) }), 0);
    assert_eq!(
        (EXECS.lock().unwrap().clone(), TEMPLATES.load(SeqCst)),
        (vec![0xa1], 1)
    );
    drop(rt);
    assert_eq!(
        (EXECS.lock().unwrap().clone(), TEMPLATES.load(SeqCst)),
        (vec![0xa1], 1)
    );
}

/// A graph name that no capture made is refused with no vendor call (negative control for the
/// counts above).
#[test]
fn an_unknown_graph_is_refused() {
    let _s = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let mut rt = counted();
    let none = rt.ids_at(0).1;
    assert_eq!(
        status_of(unsafe { rt.destroy_graph(none) }),
        ERR_INVALID_VALUE
    );
    let a = capture(&mut rt, 0xa1);
    assert_eq!(a, none, "the first capture took place 0");
    for at in [1, usize::MAX] {
        let past = rt.ids_at(at).1;
        assert_eq!(
            status_of(unsafe { rt.destroy_graph(past) }),
            ERR_INVALID_VALUE
        );
    }
    assert!(EXECS.lock().unwrap().is_empty());
    assert_eq!(TEMPLATES.load(SeqCst), 0);
    drop(rt);
    assert_eq!(*EXECS.lock().unwrap(), [0xa1]);
}

/// A failed vendor destroy returns its code and leaves the graph live: it still launches, and
/// teardown destroys it.
#[test]
fn a_failed_destroy_leaves_the_graph_for_teardown() {
    let _s = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let mut rt = counted();
    let a = capture(&mut rt, 0xa1);
    FAIL_NEXT.store(700, SeqCst);
    assert_eq!(status_of(unsafe { rt.destroy_graph(a) }), 700);
    assert!(EXECS.lock().unwrap().is_empty());
    assert_eq!(
        TEMPLATES.load(SeqCst),
        0,
        "nothing of the graph was destroyed"
    );
    assert_eq!(status_of(rt.graph_launch(a)), 0);
    drop(rt);
    assert_eq!(
        *EXECS.lock().unwrap(),
        [0xa1],
        "teardown destroyed it, once"
    );
}

/// **An idle runtime destroys a graph once, with no wait of its own; a wait that failed gives no
/// `Idle`**. Control: after a failed sync the graph still launches and teardown destroys it, once.
#[test]
fn an_idle_runtime_destroys_without_a_second_wait_and_a_failed_wait_gives_none() {
    let _s = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let mut rt = counted();
    let (a, b) = (capture(&mut rt, 0xa1), capture(&mut rt, 0xb2));
    let mut idle = rt.idle().expect("idle");
    assert_eq!(SYNCS.load(SeqCst), 2, "both streams synced");
    assert_eq!(status_of(idle.destroy_graph(a)), 0);
    assert_eq!(SYNCS.load(SeqCst), 2, "the destroy waits for nothing");
    assert_eq!(
        status_of(idle.destroy_graph(a)),
        VendorError::INVALID_VALUE.code(),
        "once"
    );
    assert_eq!(*EXECS.lock().unwrap(), [0xa1]);
    FAIL_SYNC.store(700, SeqCst);
    assert_eq!(
        rt.idle().err().map(|e| e.code()),
        Some(700),
        "a failed sync gives no idle runtime"
    );
    assert_eq!(status_of(rt.graph_launch(b)), 0);
    drop(rt);
    assert_eq!(
        *EXECS.lock().unwrap(),
        [0xa1, 0xb2],
        "teardown destroyed the other, once"
    );
}

/// **The wait with a limit makes no blocking vendor wait, and ends when its caller says so**.
/// Control: events that are done give an idle runtime.
#[test]
fn a_wait_that_its_caller_ends_syncs_no_stream() {
    let _s = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let mut rt = counted();
    let mut asked = 0;
    let stop = || {
        asked += 1;
        Err(VendorError::NOT_FOUND)
    };
    assert_eq!(rt.idle_while(stop).err(), Some(VendorError::NOT_FOUND));
    assert_eq!(asked, 1);
    assert!(
        rt.idle_while(|| Ok(())).is_ok(),
        "control: the events are done"
    );
    assert_eq!(SYNCS.load(SeqCst), 0, "no blocking wait in either");
}
