//! **A collective communicator's handle, shared by its owner and its abort handles** (NCCL's and
//! RCCL's, whose `ncclCommAbort` has one C signature). The owner ([`crate::coll_lib::CollComm`])
//! enqueues every collective through [`CommCell::with_live`], under the cell's lock and only while
//! the communicator is live. Any holder of a [`CommAbortHandle`] (another thread's fault watch,
//! say) may abort it with [`CommCell::abort`], which takes the same lock, so an abort never runs
//! during an enqueue and no enqueue follows an abort.
//!
//! The communicator is aborted at most once, by whichever comes first: an abort handle or the
//! owner's drop. An abort whose device bind fails (twice: one retry) keeps the communicator
//! pending, with every enqueue refused, and the next abort, the owner's drop or the cell's last
//! drop retries. Only when the bind still fails at the last drop is the communicator leaked (logged
//! with its handle and device) rather than aborted on another device. The cell keeps the vendor
//! library loaded (`keep`) as long as any owner or abort handle lives, so an abort never calls into
//! an unloaded library.
//!
//! Every cell also names the process's later-load latch ([`LoadLatch`], [`LATER_LOADS`]): once a
//! later-load check fails on any communicator, every enqueue on every communicator of the process
//! is refused.
//!
//! And every cell names its group's [`AbortFlag`]. An abort ends a collective that a peer never
//! joined by letting its device go on, so the events after it complete although the collective did
//! not run. The flag goes up inside the cell, before `ncclCommAbort` is called, whoever aborts. A
//! reader that finds the flag down after an event completed knows that no abort of the group
//! completed that event.
use std::collections::BTreeMap;
use std::any::Any;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{fence, AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::runtime::lock;
use crate::{DeviceBind, VendorError};

/// The vendor's `ncclCommAbort(ncclComm_t)` (NCCL and RCCL share the signature).
pub type CommAbortFn = unsafe extern "C" fn(*mut c_void) -> c_int;

/// **The later-load latch**: poisoned, for good, when a later-load check fails (a vendor
/// communication library loaded an object outside its pinned files after its open, or the pinned
/// closure check fails after its first calls). Once poisoned it refuses every enqueue on every
/// communicator naming it ([`CommCell::with_live`]) and every new communicator, so a failure on one
/// communicator stops all of them: the unpinned object is in the process, whichever communicator's
/// call loaded it. Production uses the one process-wide latch [`LATER_LOADS`]; a test uses its own.
pub struct LoadLatch(AtomicBool);

/// **The process's later-load latch**, shared by NCCL and RCCL.
pub static LATER_LOADS: LoadLatch = LoadLatch::new();

impl LoadLatch {
    /// A latch not poisoned.
    pub const fn new() -> LoadLatch {
        LoadLatch(AtomicBool::new(false))
    }

    /// Whether a later-load check has failed.
    pub fn poisoned(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    /// Refused with `NOT_SUPPORTED` once poisoned.
    pub fn live(&self) -> Result<(), VendorError> {
        if self.poisoned() {
            return Err(VendorError::NOT_SUPPORTED);
        }
        Ok(())
    }

    /// **Run a later-load check**: refused without running it once poisoned; a failure poisons the
    /// latch and is returned.
    pub fn check(
        &self,
        check: impl FnOnce() -> Result<(), VendorError>,
    ) -> Result<(), VendorError> {
        self.live()?;
        let r = check();
        if r.is_err() {
            self.0.store(true, Ordering::Release);
        }
        r
    }

    /// **A collective's result, after the later-load check** on its communicator's first successful
    /// collective (`scanned`, the communicator's flag, set only after a pass): a failed call is
    /// returned as is; once poisoned every result is refused; a failed check poisons the latch and
    /// refuses.
    pub fn after_call(
        &self,
        scanned: &AtomicBool,
        r: Result<(), VendorError>,
        check: impl FnOnce() -> Result<(), VendorError>,
    ) -> Result<(), VendorError> {
        r?;
        self.live()?;
        if !scanned.load(Ordering::Acquire) {
            self.check(check)?;
            scanned.store(true, Ordering::Release);
        }
        Ok(())
    }
}

impl Default for LoadLatch {
    fn default() -> LoadLatch {
        LoadLatch::new()
    }
}

/// **A communicator group's abort flag**: one for all the ranks of this process that joined with
/// one unique id. It goes up before the first abort of any of them reaches the vendor, and never
/// comes down.
#[derive(Clone, Debug, Default)]
pub struct AbortFlag(Arc<AtomicBool>);

/// The flag of every group this process joined, by unique id.
static GROUPS: Mutex<BTreeMap<Vec<u8>, AbortFlag>> = Mutex::new(BTreeMap::new());

impl AbortFlag {
    /// The flag of the group whose unique id is `id`: every rank that joins with it gets the same
    /// one.
    pub fn of_group(id: &[u8]) -> AbortFlag {
        lock(&GROUPS).entry(id.to_vec()).or_default().clone()
    }

    /// Whether an abort of a communicator of the group began. The fence keeps this read after every
    /// earlier one, the driver's read of an event's state among them.
    pub fn raised(&self) -> bool {
        fence(Ordering::SeqCst);
        self.0.load(Ordering::SeqCst)
    }

    fn raise(&self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// A communicator handle not yet aborted.
struct CommPtr(*mut c_void);

// SAFETY: a communicator handle may move between host threads; it is read only under the cell's lock, so one thread
// uses it at a time (NCCL's and RCCL's contract for a communicator), and `ncclCommAbort` runs once, under the lock.
unsafe impl Send for CommPtr {}

/// **Where a communicator is in its life.**
enum State {
    /// Collectives may be enqueued on it.
    Live(CommPtr),
    /// An abort was asked for but its device could not be made current: no collective is enqueued
    /// on it any more, and the next abort (an abort handle, the owner's drop or the cell's last
    /// drop) tries again.
    Pending(CommPtr),
    /// `ncclCommAbort` ran (or, at the cell's last drop with the bind still failing, the handle was
    /// leaked).
    Done,
}

/// **A communicator's handle under one lock.**
pub struct CommCell {
    state: Mutex<State>,
    abort: CommAbortFn,
    bind: DeviceBind,
    /// The library's name in teardown messages.
    vendor: &'static str,
    /// The later-load latch: once it is poisoned, every enqueue is refused ([`LATER_LOADS`] in
    /// production).
    latch: &'static LoadLatch,
    /// The group's abort flag, raised before `abort` is called.
    group: AbortFlag,
    /// The vendor library (and anything else the abort needs loaded), kept while the cell lives.
    _keep: Arc<dyn Any + Send + Sync>,
}

impl CommCell {
    /// **A cell owning communicator `handle`**, made on `bind`'s device by the library `keep` keeps
    /// loaded, whose `ncclCommAbort` is `abort`; every enqueue is refused once `latch` is poisoned.
    /// `group` is its group's abort flag ([`AbortFlag::of_group`]).
    ///
    /// # Safety
    /// `handle` is a live communicator of that library, on that device, owned by nothing else;
    /// `abort` is that library's `ncclCommAbort`.
    pub unsafe fn new(
        handle: *mut c_void,
        abort: CommAbortFn,
        bind: DeviceBind,
        vendor: &'static str,
        latch: &'static LoadLatch,
        group: AbortFlag,
        keep: Arc<dyn Any + Send + Sync>,
    ) -> Arc<CommCell> {
        let state = Mutex::new(State::Live(CommPtr(handle)));
        Arc::new(CommCell {
            state,
            abort,
            bind,
            vendor,
            latch,
            group,
            _keep: keep,
        })
    }

    /// The later-load latch that every enqueue of the cell asks.
    pub fn latch(&self) -> &'static LoadLatch {
        self.latch
    }

    /// Its group's abort flag.
    pub fn group(&self) -> &AbortFlag {
        &self.group
    }

    /// The device the communicator was made on.
    pub fn device(&self) -> i32 {
        self.bind.device()
    }

    /// Whether an abort was asked for (done, or pending on its device bind): no collective is
    /// enqueued on it any more.
    pub fn aborted(&self) -> bool {
        !matches!(*lock(&self.state), State::Live(_))
    }

    /// Whether `ncclCommAbort` has run (or the handle was leaked at the cell's last drop): nothing
    /// is left to abort.
    pub fn released(&self) -> bool {
        matches!(*lock(&self.state), State::Done)
    }

    /// **Run `f` on the live handle**, holding the lock for the whole call (an abort waits for it).
    /// Refused before `f` runs: with `NOT_FOUND`, a communicator for which an abort was asked, and
    /// every communicator of a group in which any abort began; with `NOT_SUPPORTED`, any
    /// communicator once the later-load latch is poisoned.
    pub fn with_live<R>(
        &self,
        f: impl FnOnce(*mut c_void) -> Result<R, VendorError>,
    ) -> Result<R, VendorError> {
        let state = lock(&self.state);
        self.latch.live()?;
        if self.group.raised() {
            return Err(VendorError::NOT_FOUND);
        }
        match &*state {
            State::Live(CommPtr(h)) => f(*h),
            State::Pending(_) | State::Done => Err(VendorError::NOT_FOUND),
        }
    }

    /// **Abort the communicator, once**: under the lock, make its device current on the calling
    /// thread (one retry if the first bind fails) and call `ncclCommAbort`, which ends its
    /// uncompleted collectives and waits on none that a peer would have to finish. With every rank
    /// in one process, the last abort does wait for the library's streams and for captured graphs
    /// still alive. If both binds fail the communicator is kept, pending: every enqueue is refused,
    /// and the next abort retries. Nothing happens once it is released.
    ///
    /// # Errors
    /// The bind's error (the communicator is pending), or a nonzero code of `ncclCommAbort` itself,
    /// which released the handle all the same and is never called on it again: its collectives may
    /// then not have ended. Both are logged.
    pub fn abort(&self) -> Result<(), VendorError> {
        let mut state = lock(&self.state);
        self.abort_locked(&mut state)
    }

    /// [`CommCell::abort`] with the lock held. The one place `ncclCommAbort` is called: the group's
    /// flag is up first.
    fn abort_locked(&self, state: &mut State) -> Result<(), VendorError> {
        let h = match std::mem::replace(state, State::Done) {
            State::Live(CommPtr(h)) | State::Pending(CommPtr(h)) => h,
            State::Done => return Ok(()),
        };
        self.group.raise();
        if let Err(e) = self.bind.bind().or_else(|_| self.bind.bind()) {
            *state = State::Pending(CommPtr(h));
            crate::report(format_args!(
                "coral-ffi: {} communicator {h:p} on device {}: abort pending, set device returned {e:?} twice",
                self.vendor,
                self.device()
            ));
            return Err(e);
        }
        // SAFETY: a communicator of the library `_keep` holds loaded, not aborted before (the state was Live or
        // Pending, now Done, so it is aborted once and never used again); its device is current.
        let rc = self.bind.ended(unsafe { (self.abort)(h) });
        if rc != 0 {
            crate::report(format_args!(
                "coral-ffi: {} ncclCommAbort of {h:p} on device {} returned {rc}",
                self.vendor,
                self.device()
            ));
        }
        VendorError::check(rc)
    }
}

/// **The last chance**: when the last owner or abort handle drops, a communicator still live or
/// pending is aborted (with the bind retry); only if its device still cannot be made current is it
/// leaked, logged with its handle and device, and its GPU stays claimed ([`DeviceBind::keep`]).
impl Drop for CommCell {
    fn drop(&mut self) {
        let state = self
            .state
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut taken = std::mem::replace(state, State::Done);
        // Its error is logged, and a failed bind is the pending state read next.
        let _logged = self.abort_locked(&mut taken).is_ok();
        if let State::Pending(CommPtr(h)) = taken {
            self.bind.keep();
            crate::report(format_args!(
                "coral-ffi: {} communicator {h:p} on device {} leaked: its device cannot be made current",
                self.vendor,
                self.device()
            ));
        }
    }
}

/// **A non-owning abort handle** of one communicator: cloneable and sendable to another thread. It
/// stays usable after the owner is gone, and then does nothing if the owner's drop aborted the
/// communicator. Made only by a communicator ([`crate::coll_lib::CollComm::abort_handle`]).
#[derive(Clone)]
pub struct CommAbortHandle {
    cell: Arc<CommCell>,
}

impl CommAbortHandle {
    /// The abort handle of the communicator in `cell`.
    pub fn of(cell: &Arc<CommCell>) -> CommAbortHandle {
        CommAbortHandle {
            cell: Arc::clone(cell),
        }
    }

    /// **Abort the communicator** ([`CommCell::abort`]): once, from any thread; does nothing once
    /// it is released.
    ///
    /// # Errors
    /// As [`CommCell::abort`].
    pub fn abort(&self) -> Result<(), VendorError> {
        self.cell.abort()
    }

    /// **Raise the group's abort flag at once**, before an abort that runs on another thread: from
    /// here on no reader of the flag takes a completed event of the group as proof that its work
    /// was done.
    pub fn announce(&self) {
        self.cell.group.raise();
    }

    /// Whether an abort was asked for (no collective is enqueued on it any more).
    pub fn aborted(&self) -> bool {
        self.cell.aborted()
    }

    /// Whether `ncclCommAbort` has run (nothing left to abort).
    pub fn released(&self) -> bool {
        self.cell.released()
    }
}

#[cfg(test)]
#[path = "tests/comm_cell.rs"]
mod tests;
