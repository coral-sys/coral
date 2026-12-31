//! **Event slots and tickets**: which event stands behind a call, and what is asked of it: a wait
//! on the device, a wait of the host, a query, and its return.
use super::{own_refusal, EventHandle, Gpu, Ticket, VendorDriver, VendorError, FENCED};

impl<V: VendorDriver> Gpu<V> {
    /// An event slot, taken from the pool: a free one, else a new event's.
    pub(super) fn slot(&mut self) -> Result<usize, VendorError> {
        if let Some(s) = self.slots.take() {
            return Ok(s);
        }
        let e = self.rt().event_create(FENCED)?;
        self.events.push(e);
        Ok(self.slots.add())
    }

    /// Records a slot's event after the work enqueued on `stream`, and gives a ticket for it. A
    /// failed record says nothing of the event, so its slot is not used again.
    pub(super) fn record(&mut self, stream: u32) -> Result<Ticket, VendorError> {
        // Outside a call under the step's limit, copies may still wait to be handed over.
        self.sends_what_waits()?;
        let slot = self.slot()?;
        let e = self.events[slot];
        self.rt().event_record_on(stream, e)?;
        if !self.slots.recorded(slot) {
            return Err(VendorError::INVALID_VALUE);
        }
        Ok(self.ticket(slot, stream))
    }

    /// The ticket of the event in `slot`, on `stream`, that [`Gpu::slots`] just counted.
    pub(super) fn ticket(&mut self, slot: usize, stream: u32) -> Ticket {
        Ticket {
            ordinal: self.ordinal,
            slot,
            stream,
            serial: self.serial(),
        }
    }

    /// The ticket of a call just enqueued on `stream`, when the call asked for one (`record`).
    /// Otherwise no event is recorded and there is none.
    pub(super) fn record_if(
        &mut self,
        record: bool,
        stream: u32,
    ) -> Result<Option<Ticket>, VendorError> {
        record.then(|| self.record(stream)).transpose()
    }

    /// The event of `t`, or `REFUSED_TICKET` for a ticket of another device or of another handle
    /// over this device, whose slot names nothing here.
    pub(super) fn named_here(&self, t: &Ticket) -> Result<EventHandle, VendorError> {
        let refused = own_refusal(crate::backend::REFUSED_TICKET);
        if !t.is_of(self.ordinal, self.serial()) {
            return Err(refused);
        }
        self.events.get(t.slot).copied().ok_or(refused)
    }

    /// This device's event of `t` ([`Gpu::named_here`]), **recorded by now**. The copies that wait
    /// go first, since the event may be theirs, and a driver reports an event that was never
    /// recorded as done. Every use of a ticket that asks the driver about its event goes through
    /// here: a device wait on another stream, a host wait, a query.
    pub(super) fn own(&mut self, t: &Ticket) -> Result<EventHandle, VendorError> {
        let e = self.named_here(t)?;
        self.sends_what_waits()?;
        Ok(e)
    }

    /// **Makes `stream` wait on the device for `t`'s work**, without a host wait. On `t`'s own
    /// stream nothing is enqueued: stream order already puts later work after it. Refused for a
    /// ticket of another device: a device waits only on its own events. For a wait across GPUs, the
    /// runner has the host wait on the other device's ticket.
    pub fn wait_device(&mut self, stream: u32, t: &Ticket) -> Result<(), VendorError> {
        self.none_began()?;
        // The copies that wait may go on waiting: they and their event will be handed to this same
        // stream.
        if stream == t.stream {
            return self.named_here(t).map(drop);
        }
        let e = self.own(t)?;
        self.watched(|e| e, |gpu| gpu.rt().stream_wait_event(stream, e))
    }

    /// **Waits on the host for `t`'s work.** Refused for a ticket of another device, and once an
    /// abort has begun in its session. The flag is read before the wait, which might not end, and
    /// again after the event completed, since an abort completes the event of a collective that did
    /// not run.
    ///
    /// The vendor's call has no limit, so the watch enforces one (the session's
    /// [`WaitLimits::step`](super::WaitLimits::step), `device/watch.rs`). Past it, the watch begins
    /// the abort of every communicator of the session, and a wait that comes back after that is
    /// refused (`REFUSED_ABORTED`). What holds then is what holds after any failed wait: nothing is
    /// read back, nothing more is sent, and memory is freed only after an Ok [`Gpu::drain`]. A
    /// session without communicators has nothing to abort, and there a wait that comes back late is
    /// good. A wait that still does not come back ends the process. The watch can only take an Ok
    /// away, never give one: it does nothing but raise flags, begin aborts and end the process, and
    /// an Ok needs the vendor's Ok and every flag down after it.
    pub fn wait(&mut self, t: &Ticket) -> Result<(), VendorError> {
        let e = self.own(t)?;
        self.none_began()?;
        self.watched(|e| e, |gpu| gpu.rt().event_sync(e))?;
        self.none_began_by_now()
    }

    /// **Whether `t`'s work has finished**, without waiting. Refused for a ticket of another
    /// device, and, as [`Self::wait`], once an abort has begun: the flag is read before and after
    /// the event.
    pub fn query(&mut self, t: &Ticket) -> Result<bool, VendorError> {
        let e = self.own(t)?;
        self.none_began()?;
        let done = self.rt().event_query(e)?;
        self.none_began_by_now()?;
        Ok(done)
    }

    /// **The device's own time from `from` to `to`**, two tickets whose events are done, in
    /// microseconds, for a hardware probe. No served build sets either cfg.
    ///
    /// # Errors
    /// A ticket of another device, or the vendor's refusal, as of an event that is not done.
    #[cfg(any(coral_event_times, coral_fake_driver))]
    pub fn elapsed(&mut self, from: &Ticket, to: &Ticket) -> Result<f64, VendorError> {
        let a = self.own(from)?;
        let b = self.own(to)?;
        self.rt().event_elapsed(a, b).map(|ms| f64::from(ms) * 1e3)
    }

    /// **Gives `t`'s slot back.** It may then be recorded again, so the caller has seen `t`'s event
    /// complete (trust assumption `simt-launch`): AMD calls a record of an event whose last record
    /// is still pending undefined. A ticket of another device is handed back unchanged, and so is
    /// one whose event is not recorded yet, since nobody can have seen it complete, and any ticket
    /// once this device answers nothing more.
    pub fn recycle(&mut self, t: Ticket) -> Result<(), Ticket> {
        if self.life.is_lost() || self.named_here(&t).is_err() || !self.slots.recycles(t.slot) {
            return Err(t);
        }
        Ok(())
    }
}
