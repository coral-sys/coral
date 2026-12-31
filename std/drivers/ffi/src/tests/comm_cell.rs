//! The communicator cell on a fake vendor: `ncclCommAbort` records the handles it was called with
//! (each test uses its own handle addresses, so tests running in parallel do not see each other's
//! calls), and the device bind succeeds or fails by test. Checks: the abort runs once, after the
//! bind, with the cell's handle; a later abort and the owner's later drop do nothing; an enqueue
//! after an abort is refused before it runs; an abort from another thread waits for an enqueue in
//! progress; a failed bind is retried once, and a second failure keeps the communicator pending
//! (every enqueue refused) for the next abort or the last drop; the last drop aborts a communicator
//! nobody aborted; only a device that never binds leaks it; the library is kept loaded while any
//! abort handle lives; a later-load check that fails on one communicator refuses every later
//! enqueue and check on every communicator naming the same latch.
use std::ffi::{c_int, c_void};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::{AbortFlag, CommAbortHandle, CommCell, LoadLatch};
use crate::tests::fake_claim;
use crate::mem::{DeviceBind, DeviceFree};
use crate::{Handle, VendorError};

/// The latch of the cells of the tests that never fail a later-load check.
static CLEAN: LoadLatch = LoadLatch::new();

/// Every handle the fake `ncclCommAbort` was called with.
static ABORTED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

unsafe extern "C" fn fake_abort(h: *mut c_void) -> c_int {
    ABORTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(h as usize);
    0
}

/// How many times `h` was aborted.
fn aborts_of(h: usize) -> usize {
    ABORTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|&&x| x == h)
        .count()
}

unsafe extern "C" fn no_free(_: Handle) -> c_int {
    0
}

unsafe extern "C" fn bind_ok(_: c_int) -> c_int {
    0
}

fn bind(f: unsafe extern "C" fn(c_int) -> c_int) -> DeviceBind {
    DeviceBind::new(Arc::new(DeviceFree::new(
        no_free,
        no_free,
        (f, no_get, 3),
        Vec::new(),
        fake_claim(),
    )))
}

fn cell(h: usize, f: unsafe extern "C" fn(c_int) -> c_int, keep: Arc<()>) -> Arc<CommCell> {
    // SAFETY: a fake handle no vendor call reads (the fake abort only records it).
    unsafe {
        CommCell::new(
            std::ptr::without_provenance_mut(h),
            fake_abort,
            bind(f),
            "fake",
            &CLEAN,
            AbortFlag::default(),
            keep,
        )
    }
}

#[test]
fn abort_runs_once_and_later_enqueues_are_refused() {
    let h = 0x1000_0001;
    let c = cell(h, bind_ok, Arc::new(()));
    assert_eq!(c.device(), 3);
    assert_eq!(
        c.with_live(|p| Ok(p as usize)),
        Ok(h),
        "the owner enqueues on its handle"
    );
    let a = CommAbortHandle::of(&c);
    let b = a.clone();
    std::thread::spawn(move || b.abort())
        .join()
        .expect("the abort thread")
        .expect("aborted");
    assert_eq!(aborts_of(h), 1);
    assert!(a.aborted() && c.aborted());
    let mut ran = false;
    let r = c.with_live(|_| {
        ran = true;
        Ok(())
    });
    assert_eq!(r, Err(VendorError::NOT_FOUND), "refused after the abort");
    assert!(!ran, "refused before the call");
    a.abort().expect("aborted");
    c.abort().expect("aborted");
    drop(c);
    assert_eq!(
        aborts_of(h),
        1,
        "a second abort and the owner's teardown do nothing"
    );
}

#[test]
fn an_abort_waits_for_the_enqueue_in_progress() {
    let h = 0x1000_0002;
    let c = cell(h, bind_ok, Arc::new(()));
    let a = CommAbortHandle::of(&c);
    let watcher = c.with_live(|_| {
        let w = std::thread::spawn(move || a.abort());
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(aborts_of(h), 0, "no abort while the enqueue holds the lock");
        Ok(w)
    });
    watcher
        .expect("live")
        .join()
        .expect("the abort thread")
        .expect("aborted");
    assert_eq!(aborts_of(h), 1, "the abort runs once the enqueue is done");
}

/// Bind failures still to come, by device: `bind_flaky` fails while its device's count is above
/// zero.
static FAILS: Mutex<Vec<(c_int, usize)>> = Mutex::new(Vec::new());

unsafe extern "C" fn bind_flaky(dev: c_int) -> c_int {
    let mut f = FAILS.lock().unwrap_or_else(|e| e.into_inner());
    match f.iter_mut().find(|(d, _)| *d == dev) {
        Some((_, n)) if *n > 0 => {
            *n -= 1;
            101
        }
        _ => 0,
    }
}

/// A cell on device `dev` whose bind fails `fails` times first.
fn flaky_cell(h: usize, dev: c_int, fails: usize) -> Arc<CommCell> {
    FAILS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((dev, fails));
    let bind = DeviceBind::new(Arc::new(DeviceFree::new(
        no_free,
        no_free,
        (bind_flaky, no_get, dev),
        Vec::new(),
        fake_claim(),
    )));
    // SAFETY: a fake handle no vendor call reads.
    unsafe {
        CommCell::new(
            std::ptr::without_provenance_mut(h),
            fake_abort,
            bind,
            "fake",
            &CLEAN,
            AbortFlag::default(),
            Arc::new(()),
        )
    }
}

#[test]
fn one_failed_bind_is_retried() {
    let h = 0x1000_0003;
    let c = flaky_cell(h, 103, 1);
    c.abort().expect("aborted");
    assert_eq!(aborts_of(h), 1, "the retry bound the device");
    assert!(c.released());
}

#[test]
fn a_twice_failed_bind_keeps_the_communicator_pending_for_the_next_abort() {
    let h = 0x1000_0005;
    let c = flaky_cell(h, 105, 2);
    assert!(c.abort().is_err(), "a pending abort says so");
    assert_eq!(aborts_of(h), 0, "never aborted with another device current");
    assert!(c.aborted() && !c.released(), "pending, not forgotten");
    assert_eq!(
        c.with_live(|_| Ok(())),
        Err(VendorError::NOT_FOUND),
        "no enqueue once an abort was asked for"
    );
    CommAbortHandle::of(&c).abort().expect("aborted");
    assert_eq!(aborts_of(h), 1, "the next abort releases it");
    assert!(c.released());
}

unsafe extern "C" fn abort_fails(h: *mut c_void) -> c_int {
    // SAFETY: the fake only records the handle.
    unsafe { fake_abort(h) };
    7
}

/// An abort the vendor refused is not called again, and its caller is told: the collectives may not
/// have ended.
#[test]
fn a_failed_vendor_abort_is_reported_and_not_retried() {
    let h = 0x1000_0009;
    let p = std::ptr::without_provenance_mut(h);
    // SAFETY: a fake handle no vendor call reads.
    let c = unsafe {
        CommCell::new(
            p,
            abort_fails,
            bind(bind_ok),
            "fake",
            &CLEAN,
            AbortFlag::default(),
            Arc::new(()),
        )
    };
    assert_eq!(c.abort().map_err(|e| e.code()), Err(7));
    assert!(c.released());
    c.abort().expect("nothing left to abort");
    drop(c);
    assert_eq!(aborts_of(h), 1);
}

/// The group whose flag `abort_reads` reads, and what it read.
const WATCHED: &[u8] = b"the watched group";
static SEEN_UP: Mutex<Vec<bool>> = Mutex::new(Vec::new());

unsafe extern "C" fn abort_reads(_: *mut c_void) -> c_int {
    SEEN_UP
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(AbortFlag::of_group(WATCHED).raised());
    0
}

/// **The group's flag is up before the vendor's abort is called**, whoever aborts, here the owner's
/// last drop: a reader that sees an event the abort completed sees the flag. The other rank of the
/// group reads the same flag; another group's stays down (control).
#[test]
fn the_groups_flag_is_up_before_the_vendor_aborts() {
    let peer = AbortFlag::of_group(WATCHED);
    let p = std::ptr::without_provenance_mut(0x1000_000a);
    // SAFETY: a fake handle no vendor call reads.
    let c = unsafe {
        CommCell::new(
            p,
            abort_reads,
            bind(bind_ok),
            "fake",
            &CLEAN,
            peer.clone(),
            Arc::new(()),
        )
    };
    assert!(!peer.raised(), "control: down until an abort");
    // SAFETY: a fake handle no vendor call reads.
    let other = unsafe {
        let h = std::ptr::without_provenance_mut(0x1000_000b);
        CommCell::new(
            h,
            fake_abort,
            bind(bind_ok),
            "fake",
            &CLEAN,
            peer.clone(),
            Arc::new(()),
        )
    };
    assert_eq!(
        other.with_live(|_| Ok(1)),
        Ok(1),
        "control: the other rank enqueues before the abort"
    );
    drop(c);
    let mut ran = false;
    let r = other.with_live(|_| {
        ran = true;
        Ok(())
    });
    assert_eq!(
        (r, ran),
        (Err(VendorError::NOT_FOUND), false),
        "a peer's enqueue after the abort is refused"
    );
    assert_eq!(*SEEN_UP.lock().unwrap_or_else(|e| e.into_inner()), [true]);
    assert!(peer.raised());
    assert!(
        !AbortFlag::of_group(b"another group").raised(),
        "control: another group's flag"
    );
}

#[test]
fn the_last_drop_aborts_a_live_or_pending_communicator() {
    let (live, pending, stuck) = (0x1000_0006, 0x1000_0007, 0x1000_0008);
    drop(cell(live, bind_ok, Arc::new(())));
    assert_eq!(
        aborts_of(live),
        1,
        "a live communicator nobody aborted is aborted at the last drop"
    );
    let c = flaky_cell(pending, 107, 2);
    assert!(c.abort().is_err());
    drop(c);
    assert_eq!(
        aborts_of(pending),
        1,
        "a pending one is retried at the last drop"
    );
    let c = flaky_cell(stuck, 108, usize::MAX);
    assert!(c.abort().is_err());
    drop(c);
    assert_eq!(
        aborts_of(stuck),
        0,
        "only a device that never binds leaks it (logged)"
    );
}

#[test]
fn the_library_stays_loaded_while_an_abort_handle_lives() {
    let h = 0x1000_0004;
    let keep = Arc::new(());
    let c = cell(h, bind_ok, Arc::clone(&keep));
    let a = CommAbortHandle::of(&c);
    drop(c);
    assert_eq!(
        Arc::strong_count(&keep),
        2,
        "the abort handle keeps the library"
    );
    a.abort().expect("aborted");
    assert_eq!(aborts_of(h), 1);
    drop(a);
    assert_eq!(Arc::strong_count(&keep), 1, "released with the last handle");
}

/// The latch of [`a_failed_check_on_one_communicator_refuses_every_communicator`] only.
static SHARED: LoadLatch = LoadLatch::new();

#[test]
fn a_failed_check_on_one_communicator_refuses_every_communicator() {
    use std::sync::atomic::AtomicBool;
    let (ha, hb) = (0x1000_0015, 0x1000_0016);
    // SAFETY: fake handles no vendor call reads.
    let (a, b) = unsafe {
        let a = CommCell::new(
            std::ptr::without_provenance_mut(ha),
            fake_abort,
            bind(bind_ok),
            "fake",
            &SHARED,
            AbortFlag::default(),
            Arc::new(()),
        );
        let b = CommCell::new(
            std::ptr::without_provenance_mut(hb),
            fake_abort,
            bind(bind_ok),
            "fake",
            &SHARED,
            AbortFlag::default(),
            Arc::new(()),
        );
        (a, b)
    };
    let (scanned_a, scanned_b) = (AtomicBool::new(false), AtomicBool::new(false));
    let pass = || Ok(());
    // Positive control: b's first collective is checked and passes; a later one is not checked
    // again.
    assert_eq!(b.with_live(|_| Ok(())), Ok(()));
    assert_eq!(SHARED.after_call(&scanned_b, Ok(()), pass), Ok(()));
    assert!(
        scanned_b.load(std::sync::atomic::Ordering::Acquire),
        "a pass is recorded on b"
    );
    let mut ran = false;
    let not_run = || {
        ran = true;
        Ok(())
    };
    assert_eq!(
        SHARED.after_call(&scanned_b, Ok(()), not_run),
        Ok(()),
        "b passed once: no second check"
    );
    assert!(!ran);
    // A failed call is returned as is and runs no check.
    assert_eq!(
        SHARED.after_call(
            &scanned_a,
            Err(VendorError::INVALID_VALUE),
            || unreachable!()
        ),
        Err(VendorError::INVALID_VALUE)
    );
    // a's first collective: its later-load check fails.
    assert_eq!(
        SHARED.after_call(&scanned_a, Ok(()), || Err(VendorError::NOT_SUPPORTED)),
        Err(VendorError::NOT_SUPPORTED)
    );
    assert!(SHARED.poisoned() && !scanned_a.load(std::sync::atomic::Ordering::Acquire));
    // Negative control: b, which had passed, is refused before its enqueue runs, and so is a.
    let mut ran = false;
    let r = b.with_live(|_| {
        ran = true;
        Ok(())
    });
    assert_eq!(
        r,
        Err(VendorError::NOT_SUPPORTED),
        "a failure on a refuses b's enqueue"
    );
    assert!(!ran, "refused before the vendor call");
    assert_eq!(a.with_live(|_| Ok(())), Err(VendorError::NOT_SUPPORTED));
    assert_eq!(
        SHARED.after_call(&scanned_b, Ok(()), pass),
        Err(VendorError::NOT_SUPPORTED),
        "b's results too"
    );
    assert_eq!(
        SHARED.check(pass),
        Err(VendorError::NOT_SUPPORTED),
        "no check passes a poisoned latch"
    );
    assert_eq!(
        SHARED.live(),
        Err(VendorError::NOT_SUPPORTED),
        "a new communicator is refused"
    );
    // Aborts still run.
    b.abort().expect("aborted");
    assert_eq!(aborts_of(hb), 1);
}

/// No current-device read: every bind calls `set_device` (the binds these tests count or fail).
unsafe extern "C" fn no_get(_: *mut std::ffi::c_int) -> std::ffi::c_int {
    1
}
