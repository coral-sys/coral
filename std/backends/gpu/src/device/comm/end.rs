//! **How a communicator ends**: its abort, which runs on a thread of its own, the wait for it, and
//! what a device knows of the aborts of its groups.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use coral_driver_ffi::{AbortFlag, CommAbortHandle, VendorError};

use super::super::watch::{EndsWait, Raised};
use super::super::{own_refusal, Gpu, VendorDriver};
use super::super::life::comms::AbortSeen;
use super::{Comm, CommunicatorEndRefusal};

/// **One communicator's abort**: not begun, running on a thread of its own, or ended with a result.
/// The communicator, its device and the watch share it, and only the first to begin it gets the
/// abort handle, so the library's call is made once. With every rank in one process the last rank's
/// abort waits for the library's own streams and for live captured graphs.
#[derive(Clone)]
pub(in crate::device) struct AbortRun(Arc<Mutex<Abort>>);

enum Abort {
    /// Not begun: its handle, and the process's count of communicators joined and not ended.
    Ready(CommAbortHandle, Arc<AtomicU64>),
    Runs,
    Ended(Result<(), VendorError>),
}

impl AbortRun {
    pub(super) fn of(handle: CommAbortHandle, joined: Arc<AtomicU64>) -> AbortRun {
        AbortRun(Arc::new(Mutex::new(Abort::Ready(handle, joined))))
    }
    fn now(&self) -> MutexGuard<'_, Abort> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
    /// How it ended, `None` before that.
    fn outcome(&self) -> Option<Result<(), VendorError>> {
        match *self.now() {
            Abort::Ended(how) => Some(how),
            Abort::Ready(..) | Abort::Runs => None,
        }
    }
    /// Whether it began.
    fn begun(&self) -> bool {
        !matches!(*self.now(), Abort::Ready(..))
    }
}

impl EndsWait for AbortRun {
    /// Raises the group's flag for an abort that is about to begin; one that began has raised it.
    fn announce(&self) {
        if let Abort::Ready(handle, _) = &*self.now() {
            handle.announce();
        }
    }
    /// **Begins it, without waiting**, unless it began already: the group's flag goes up, then a
    /// thread of its own makes the library's call. If that thread does not start, the abort has
    /// failed (`REFUSED_ABORT_UNFINISHED`).
    fn begin(&self, _: &Raised) {
        let mut now = self.now();
        let (handle, joined) = match std::mem::replace(&mut *now, Abort::Runs) {
            Abort::Ready(handle, joined) => (handle, joined),
            begun => {
                *now = begun;
                return;
            }
        };
        handle.announce();
        // Lower this count before the abort: the plugin's own count may drop with the abort, and a
        // join must not see it below ours.
        joined.fetch_sub(1, Ordering::AcqRel);
        let told = self.clone();
        let named = std::thread::Builder::new().name("comm-abort".into());
        let call = move || {
            let how = handle.abort();
            // The handle keeps the GPU claimed. Drop it before the outcome is stored, or a close
            // that reads the outcome could end while this thread still holds the claim.
            drop(handle);
            *told.now() = Abort::Ended(how);
        };
        if named.spawn(call).is_err() {
            *now = Abort::Ended(Err(own_refusal(crate::backend::REFUSED_ABORT_UNFINISHED)));
        }
    }
}

/// **What a device knows of aborts**: the flags of its groups and the aborts of its own
/// communicators. How long a wait goes on is its session's to say
/// ([`WaitLimits`](super::super::WaitLimits)).
#[derive(Default)]
pub(in crate::device) struct Aborts {
    pub(super) flags: Vec<AbortFlag>,
    pub(super) runs: Vec<AbortRun>,
}

/// A check that refuses with `code` once `limit` has passed, counted from this call.
pub(in crate::device) fn for_at_most(
    limit: Duration,
    code: i32,
) -> impl Fn() -> Result<(), VendorError> {
    let start = Instant::now();
    move || {
        if start.elapsed() >= limit {
            Err(own_refusal(code))
        } else {
            Ok(())
        }
    }
}

impl Aborts {
    /// Whether an abort began in a group that this device joined.
    pub(in crate::device) fn any_began(&self) -> bool {
        self.flags.iter().any(AbortFlag::raised)
    }
    /// Whether this device joined a communicator.
    pub(in crate::device) fn joined_any(&self) -> bool {
        !self.runs.is_empty()
    }
    /// The error of an abort of this device's communicators, if one failed.
    fn failed(&self) -> Result<(), VendorError> {
        self.runs.iter().filter_map(AbortRun::outcome).collect()
    }
    /// **Whether a wait after an abort goes on**, counted from this call: refused at once when an
    /// abort of this device's own communicators failed, and with `REFUSED_ABORT_UNFINISHED` once
    /// the limit passed.
    pub(in crate::device) fn until_limit(
        &self,
        limit: Duration,
    ) -> impl Fn() -> Result<(), VendorError> + '_ {
        let in_time = for_at_most(limit, crate::backend::REFUSED_ABORT_UNFINISHED);
        move || {
            self.failed()?;
            in_time()
        }
    }
}

impl<V: VendorDriver> Gpu<V> {
    /// **Ends `comm`, which a refused join leaves**: no capture used it, and no collective but its
    /// first calls. Every abort of the session begins first, a peer's too, so this one's end waits
    /// for no other rank. When it fails or passes its limit, the GPU is given up and the
    /// communicator leaked.
    pub(super) fn end_refused(&mut self, mut comm: Comm<V>) {
        self.watch.session().abort_all();
        if self.ends_now(&comm) {
            drop(comm.inner.take());
        } else {
            self.give_up();
        }
    }

    /// Whether `comm` ends, once its abort was waited for:
    /// [`Life::ends`](super::super::life::Life::ends) decides.
    fn ends_now(&mut self, comm: &Comm<V>) -> bool {
        let abort = self.await_abort(comm);
        self.life.ends(comm.number, abort)
    }

    /// Waits for `comm`'s abort, which has begun, for at most the session's limit. Gives what is
    /// known of it then.
    fn await_abort(&self, comm: &Comm<V>) -> AbortSeen {
        let go_on = self
            .aborts
            .until_limit(self.watch.session().limits().aborts);
        loop {
            match (comm.abort.outcome(), go_on()) {
                (Some(Ok(())), _) => return AbortSeen::EndedOk,
                (Some(Err(_)), _) => return AbortSeen::EndedErr,
                (None, Err(_)) => return AbortSeen::Running,
                (None, Ok(())) => std::thread::sleep(Duration::from_millis(1)),
            }
        }
    }

    /// **Begins the abort of `comm`, and of every communicator of its session, without waiting**:
    /// each group's flag goes up, then a thread of its own calls the library's abort, which ends
    /// the communicator's collectives that miss a half. The thread keeps the communicator and its
    /// library alive for the call. Every handle of the group calls this before any of them waits or
    /// drops anything. A second call, or one after the watch began the abort, begins nothing and
    /// gives the error of the first, if that has failed by then.
    ///
    /// # Errors
    /// `REFUSED_COMM` for another handle's communicator or an ended one, the flag as it was;
    /// `REFUSED_ABORT_UNFINISHED` when the thread did not start, the flag up. Either way no work is
    /// known to have ended.
    pub fn abort_comm(&mut self, comm: &mut Comm<V>) -> Result<(), VendorError> {
        if comm.inner.is_none() || !comm.is_of(self.serial()) {
            return Err(own_refusal(crate::backend::REFUSED_COMM));
        }
        self.watch.session().abort_all();
        comm.abort.outcome().unwrap_or(Ok(()))
    }

    /// **Ends `comm`.** Refused, before any vendor call and handing the communicator back, while a
    /// live captured graph uses it ([`CommunicatorEndRefusal::LiveGraphs`]: destroy those graphs
    /// first) or when another handle joined it. Otherwise, unless its abort already began, this
    /// device's streams are waited for ([`Gpu::drain`]; a failed wait does not stop the end) and
    /// the library's abort begins. Either way the abort is then awaited for at most the session's
    /// limit ([`ABORT_LIMIT`](super::ABORT_LIMIT)). One that failed or did not end by then hands
    /// the communicator back ([`CommunicatorEndRefusal::AbortUnfinished`]).
    ///
    /// The end is an abort too, so after it no handle of the group submits, and none gets evidence:
    /// each takes its evidence before any communicator ends.
    pub fn end_comm(&mut self, comm: Comm<V>) -> Result<(), (CommunicatorEndRefusal, Comm<V>)> {
        if !comm.is_of(self.serial()) {
            return Err((CommunicatorEndRefusal::OtherDevice, comm));
        }
        if let Err(live) = self.life.may_end(comm.number) {
            return Err((CommunicatorEndRefusal::LiveGraphs { live }, comm));
        }
        let mut comm = comm;
        if !comm.abort.begun() {
            // A failed wait still ends it: the abort waits for no collective that a peer would have
            // to finish, and has a limit here.
            let _drained = self.drain().is_ok();
            // If it failed to begin, that is the outcome read next.
            let _begun = self.abort_comm(&mut comm).is_ok();
        }
        if !self.ends_now(&comm) {
            return Err((CommunicatorEndRefusal::AbortUnfinished, comm));
        }
        drop(comm.inner.take());
        Ok(())
    }
}
