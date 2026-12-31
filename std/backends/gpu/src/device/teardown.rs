//! **How a device comes to rest and ends**: the waits before anything is freed, the close, and the
//! device that is given up.
use coral_driver_ffi::{DriverRuntime, Idle, MappedHostAlloc};
use coral_runtime_plugin::plugin::backend::Drained;

use super::{comm, own_refusal, watch, Gpu, VendorDriver, VendorError, WaitLimits};

impl<V: VendorDriver> Gpu<V> {
    /// **Gives a pinned host allocation back while this device is open** ([`Idle::give_back`]).
    /// Both streams are waited for first, as [`Gpu::drain`] waits, so nothing that runs can use it.
    /// When the wait fails, or the device was given up, the allocation is only dropped. Each call
    /// waits, so free many at a time, after their last use.
    pub fn free_host_mem(&mut self, m: MappedHostAlloc) {
        if !self.life.may_free() {
            return;
        }
        if let Ok((mut idle, watch)) = self.idle_watched() {
            watch.under_drain_limit(|| idle.give_back(m));
        }
    }

    /// **Waits until nothing enqueued on either stream runs**: for at most the session's
    /// [`WaitLimits::drain`], or, once an abort has begun in the session, for at most its
    /// [`WaitLimits::aborts`]. The session's flag is read after the wait: when it is up, what ran
    /// need not have done its work ([`Drained::Aborted`]). An Ok says that nothing of this device's
    /// runs, not that its own abort succeeded: that abort may still fail, or have failed, on its
    /// thread.
    ///
    /// # Errors
    /// The wait failed, or the device's own abort did, or the limit passed, or the device was given
    /// up before. The work may still run.
    pub fn drain(&mut self) -> Result<Drained, VendorError> {
        if self.life.is_given_up() {
            return Err(own_refusal(crate::backend::REFUSED_GIVEN_UP));
        }
        self.wait_idle()?;
        Ok(if self.none_began_by_now().is_ok() {
            Drained::Clean
        } else {
            Drained::Aborted
        })
    }

    /// **Waits until nothing is queued or running on either stream**, and lends the runtime in that
    /// state. It waits for at most the drain's limit, or, when an abort had begun in this GPU's
    /// session as the wait began, for at most the abort's limit and only until this device's own
    /// abort fails. The vendor's own wait for each stream follows. The last event of each stream is
    /// done by then, so that wait ends at once, and the watch has a limit for it. Memory is freed
    /// only when it succeeds. It also follows an abort: every close of a group begins with an
    /// abort, and a wait that fails must end the close with a fault.
    pub(super) fn wait_idle(&mut self) -> Result<Idle<'_>, VendorError> {
        self.idle_watched().map(|(idle, _)| idle)
    }

    /// [`Gpu::wait_idle`], together with the GPU's place in its session, for the call that follows.
    pub(super) fn idle_watched(&mut self) -> Result<(Idle<'_>, &mut watch::Watched), VendorError> {
        let mut began = self.none_began().is_err();
        if self.gathered.is_some() {
            began = began || self.sends_what_waits().is_err();
            // Once an abort has begun these copies never go to the driver, and their tickets are
            // never answered. It may have begun since the first look. None waits past here: a wait
            // while copies wait is no rest, and a graph destroyed then would hold its communicators
            // for good.
            if self.gathered.is_some() {
                self.drops_what_waits();
            }
        }
        let Gpu {
            owned,
            aborts,
            watch,
            ..
        } = self;
        let limits = watch.session().limits();
        let rt: &mut DriverRuntime = owned.rt.rt_mut();
        if began {
            watch
                .under_close_limit(|| rt.idle_while(aborts.until_limit(limits.aborts)).map(drop))?;
        } else {
            let in_time = comm::for_at_most(limits.drain, crate::backend::REFUSED_DRAIN_UNFINISHED);
            watch.under_close_limit(|| rt.idle_while(in_time).map(drop))?;
        }
        // The vendor's own wait says whether the work ended well, also after an abort: every close
        // of a group begins with an abort.
        Ok((watch.under_drain_limit(|| rt.idle())?, watch))
    }

    /// **Closes this GPU by name**: the runtime waits for both streams, under the watch, and then
    /// ends and frees everything. The caller drained it before. What may still fail is that last
    /// wait, or making the GPU current. Ok: nothing of it runs. An end that failed after the waits
    /// keeps the GPU claimed until the process ends, and is not reported here.
    ///
    /// # Errors
    /// The fault that made the runtime give the GPU up instead: its work may still run, and nothing
    /// was freed. The process is unhealthy from then on, as after a drop that ends so.
    pub(crate) fn close(self) -> Result<(), VendorError> {
        let how = self.owned.rt.rt().teardown();
        drop(self);
        how.came_to_rest()
    }

    /// **Gives up this device**, whose work may still run: nothing is waited for and nothing freed,
    /// neither here nor when a host allocation of it is dropped later (`DriverRuntime::abandon`).
    /// Its handles, libraries and memory stay with the process.
    pub fn abandon(mut self) {
        self.give_up();
        // The device is forgotten, so it must not keep its session, and with it the watch, alive.
        self.watch = watch::Watched::alone(WaitLimits::DEFAULT, self.ordinal);
        std::mem::forget(self);
    }

    /// Whether the device was given up: nothing of it will come to rest.
    pub(crate) fn is_given_up(&self) -> bool {
        self.life.is_given_up()
    }

    /// Marks the device given up ([`Gpu::abandon`]), so that its drop waits for nothing and frees
    /// nothing.
    pub(super) fn give_up(&mut self) {
        self.rt().abandon();
        self.watch.session().note_gave_up();
        self.life.give_up();
        std::mem::forget(self.lt.take());
    }
}

impl<V: VendorDriver> Drop for Gpu<V> {
    /// The fields drop after this, the runtime first. The runtime's wait for its streams has no
    /// limit of its own, so it runs as a watched call, which ends when the watch drops, after the
    /// runtime.
    fn drop(&mut self) {
        self.watch.go_in_to_the_end(self.owned.rt.rt().teardown());
    }
}
