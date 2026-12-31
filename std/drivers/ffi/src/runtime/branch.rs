//! **Branches inside a stream capture** (assumption `std/drivers/ffi`, capture-branch): on CUDA a
//! capture may fork onto stream 1 and join back through event records and waits made inside it.
//! Stream 1 is used inside a capture only once the vendor reports it in the same capture, a wait
//! inside a capture only names an event recorded in it, and the capture ends only once stream 1's
//! last captured operation is joined back. HIP captures stay one stream. The branch structure
//! itself is checked at capture end by the read-back (assumption `graph-edges`), not here.
use std::ffi::c_int;

use super::{idx, lock, EventHandle, GetEdges, Handle, DriverRuntime, STREAMS};
use crate::VendorError;

impl DriverRuntime {
    /// Stream `s`'s handle: stream 0, or stream 1 outside a capture or once it joined the open
    /// capture ([`DriverRuntime::side_in_capture`]); [`VendorError::INVALID_VALUE`] otherwise.
    /// While a capture is open it asks the vendor about both streams, so the caller has made the
    /// device current. Reads; changes nothing.
    pub(super) fn stream_at(&self, s: u32) -> Result<Handle, VendorError> {
        match s {
            0 => Ok(self.stream),
            1 if !self.is_capturing() || self.side_in_capture() => Ok(self.side),
            _ => Err(VendorError::INVALID_VALUE),
        }
    }

    /// **Whether a capture may branch onto stream 1**: only where the edge read-back reports each
    /// edge's type (CUDA, [`GetEdges::WithData`]). HIP's edges read back untyped, so HIP captures
    /// stay one stream (assumption `graph-edges`).
    pub fn branches_read_back(&self) -> bool {
        matches!(self.sym.graph_get_edges, GetEdges::WithData(_))
    }

    /// **Stream 1 is part of the capture open on stream 0**: branching is read back
    /// ([`DriverRuntime::branches_read_back`]) and the vendor reports both streams capturing with
    /// one capture id (stream 1 joined by waiting on an event recorded in this capture). A failed
    /// or unwritten query counts as not joined.
    pub(super) fn side_in_capture(&self) -> bool {
        let id_of = |h: Handle| -> Option<u64> {
            let (mut st, mut id, mut g): (c_int, u64, Handle) = (0, 0, std::ptr::null_mut());
            // SAFETY: `h` is one of this runtime's live streams; output pointers are valid; null skips the dependency
            // arrays.
            let r = unsafe {
                (self.sym.stream_get_capture_info)(
                    h,
                    &mut st,
                    &mut id,
                    &mut g,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            (r == 0 && st == 1 && !g.is_null()).then_some(id)
        };
        self.branches_read_back() && id_of(self.stream).is_some_and(|a| id_of(self.side) == Some(a))
    }

    /// **Make stream `s` wait for `event`** on the device: stream `s`'s work enqueued after this
    /// call starts only after every call `event`'s last record covered completed. Refused as
    /// [`DriverRuntime::launch_with_args_on`] refuses a stream, for an event whose last record call
    /// failed or that was never recorded. While a capture is open the wait becomes a graph edge: it
    /// is refused unless branching is read back (`DriverRuntime::branches_read_back`, so on HIP
    /// always) and `event`'s last record was made inside this capture, so a wait never ties the
    /// capture to work outside it. Such a wait on stream 1 joins it to the capture (a fork); one on
    /// stream 0 for an event recorded on stream 1 after its last captured operation joins the
    /// branch back (a join, which lets the capture end). The vendor's event wait is therefore not
    /// among the symbols that [`crate::CAPTURE_BRANCHING`] refuses: this state guards it.
    pub fn stream_wait_event(&mut self, s: u32, event: EventHandle) -> Result<(), VendorError> {
        let h = self.recorded_event(event)?;
        if !self.is_capturing() {
            let stream = self.stream_at(s)?;
            self.bind_device()?;
            // SAFETY: the event is live and `stream` is one of this runtime's live streams; flags 0.
            return VendorError::check(unsafe { (self.sym.stream_wait_event)(stream, h, 0) });
        }
        let here = lock(&self.capture).may_wait(idx(event.0));
        if !here || !self.branches_read_back() || s >= STREAMS {
            return Err(VendorError::INVALID_VALUE);
        }
        self.bind_device()?;
        let stream = if s == 0 { self.stream } else { self.side };
        // SAFETY: the event is live and `stream` is one of this runtime's live streams; flags 0.
        VendorError::check(unsafe { (self.sym.stream_wait_event)(stream, h, 0) })?;
        if s == 0 {
            lock(&self.capture).main_waited(idx(event.0));
        }
        self.note_side_op(s, &Ok(()));
        Ok(())
    }

    /// **Count a stream-1 operation of the open capture** (a launch or a wait) once it succeeded:
    /// `r` is its result.
    pub(super) fn note_side_op(&self, s: u32, r: &Result<(), VendorError>) {
        if s == 1 && r.is_ok() && self.is_capturing() {
            lock(&self.capture).side_op();
        }
    }
}
