//! **Events**: made, recorded on a stream, asked, waited for and destroyed; each by the one runtime
//! that made it.
use crate::{EventHandle, Handle, VendorError};
use super::{DriverRuntime, STREAMS, idx, lock};

impl DriverRuntime {
    /// The live event `e`, or [`VendorError::INVALID_VALUE`] for one destroyed or never created
    /// here.
    pub(super) fn event(&self, e: EventHandle) -> Result<Handle, VendorError> {
        let events = lock(&self.events);
        let live = events.book.is_live(idx(e.0));
        let handle = events.handles.get(idx(e.0)).filter(|_| live);
        handle.copied().ok_or(VendorError::INVALID_VALUE)
    }

    /// Create an event with the given flags.
    pub fn event_create(&mut self, flags: u32) -> Result<EventHandle, VendorError> {
        let mut event: Handle = std::ptr::null_mut();
        self.bind_device()?;
        // SAFETY: one-pointer output.
        VendorError::check(unsafe { (self.sym.event_create_with_flags)(&mut event, flags) })?;
        let mut events = lock(&self.events);
        events.handles.push(event);
        Ok(EventHandle(events.book.made() as u64))
    }

    /// Record `event` on the stream.
    pub fn event_record(&mut self, event: EventHandle) -> Result<(), VendorError> {
        let h = self.event(event)?;
        self.bind_device()?;
        // SAFETY: the event is live and `self.stream` is live.
        let r = VendorError::check(unsafe { (self.sym.event_record)(h, self.stream) });
        self.set_recorded(event, r.is_ok(), false);
        r
    }

    /// Note whether `event`'s last record call succeeded, and inside a capture whether it was made
    /// there (`side`: on stream 1).
    pub(super) fn set_recorded(&self, event: EventHandle, ok: bool, side: bool) {
        if self.is_capturing() {
            lock(&self.capture).recorded(idx(event.0), side, ok);
        }
        lock(&self.events).book.recorded(idx(event.0), ok);
    }

    /// The live event `e` when its last record call succeeded; [`VendorError::INVALID_VALUE`]
    /// otherwise.
    pub(super) fn recorded_event(&self, e: EventHandle) -> Result<Handle, VendorError> {
        let h = self.event(e)?;
        if lock(&self.events).book.may_wait(idx(e.0)) {
            Ok(h)
        } else {
            Err(VendorError::INVALID_VALUE)
        }
    }

    /// Record `event` on stream `s` (refused as [`DriverRuntime::launch_with_args_on`] refuses a
    /// stream).
    pub fn event_record_on(&mut self, s: u32, event: EventHandle) -> Result<(), VendorError> {
        if s >= STREAMS {
            return Err(VendorError::INVALID_VALUE);
        }
        let h = self.event(event)?;
        self.bind_device()?;
        let stream = self.stream_at(s)?;
        // SAFETY: the event is live and `stream` is one of this runtime's live streams.
        let r = VendorError::check(unsafe { (self.sym.event_record)(h, stream) });
        self.set_recorded(event, r.is_ok(), s == 1);
        r
    }

    /// **Poll `event`** without blocking: `Ok(true)` when every call its last record covered
    /// completed, `Ok(false)` when the vendor reports not ready ([`crate::ERR_NOT_READY`]), any
    /// other status an error. Refused ([`VendorError::INVALID_VALUE`], no vendor call) for an event
    /// whose last record call failed or that was never recorded.
    pub fn event_query(&mut self, event: EventHandle) -> Result<bool, VendorError> {
        let h = self.recorded_event(event)?;
        self.bind_device()?;
        // SAFETY: the event is live.
        match unsafe { (self.sym.event_query)(h) } {
            0 => Ok(true),
            s if s.cast_unsigned() == crate::ERR_NOT_READY => Ok(false),
            s => VendorError::check(s).map(|()| false),
        }
    }

    /// **Block until `event` completes.** Refused ([`VendorError::INVALID_VALUE`], no vendor call)
    /// for an event whose last record call failed or that was never recorded: the vendor reports
    /// such an event complete at once, so the wait would be a silent no-op.
    pub fn event_sync(&mut self, event: EventHandle) -> Result<(), VendorError> {
        let h = self.recorded_event(event)?;
        self.bind_device()?;
        // SAFETY: the event is live.
        VendorError::check(unsafe { (self.sym.event_synchronize)(h) })
    }

    /// Destroy `event`; any later use of it is refused with [`VendorError::INVALID_VALUE`].
    pub fn event_destroy(&mut self, event: EventHandle) -> Result<(), VendorError> {
        self.bind_device()?;
        let h = self.event(event)?;
        if !lock(&self.events).book.end(idx(event.0)) {
            return Err(VendorError::INVALID_VALUE);
        }
        // SAFETY: `h` was live and is destroyed once (`EventBook::end`).
        VendorError::check(
            self.device_free
                .ended(unsafe { (self.sym.event_destroy)(h) }),
        )
    }

    /// Milliseconds between two recorded events.
    pub fn event_elapsed(&self, start: EventHandle, stop: EventHandle) -> Result<f32, VendorError> {
        let (a, b) = (self.event(start)?, self.event(stop)?);
        self.bind_device()?;
        let mut ms: f32 = 0.0;
        // SAFETY: both events are live; `ms` is one writable float.
        VendorError::check(unsafe { (self.sym.event_elapsed_time)(&mut ms, a, b) }).map(|()| ms)
    }
}
