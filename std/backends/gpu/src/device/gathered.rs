//! **Copies between the host and the GPU that go to the driver together.** A page is copied in
//! pieces, one for each layer, and a call of the driver costs the GPU the same time however few
//! bytes it moves. So a copy with a ticket waits in a list (`Way::of` says which do), and the list
//! goes by one call ([`DriverRuntime::copy_batch`](coral_driver_ffi::DriverRuntime::copy_batch))
//! with one event behind it, for which each copy has a ticket. On CUDA, whose call for many gives
//! wrong bytes, the pieces of a page go by one call where its stores stand at one distance
//! (`Gpu::alloc_alike`), each other copy by a call of its own, and the event stands behind them
//! all.
//!
//! **Nothing can tell that they waited.** They go before anything else is handed to the driver
//! (`Gpu::watched`), and before any ticket is queried or waited for (`Gpu::own`), so an event that
//! was not recorded yet is never seen. Only a device wait on the ticket's own stream leaves them
//! waiting: stream order already covers it, so it enqueues nothing. The copies of one list go one
//! way on one stream, and the runtime makes one call of them only where their order does not matter
//! (`in_any_order`). A list that was not sent, or whose event was not recorded, ends the device's
//! use for good (`Life::lose`): its tickets are answered with an error and never as done.
use super::{own_refusal, EventHandle, Gpu, Ticket, VendorDriver, VendorError};
use coral_driver_ffi::{TakenCopy, RawAddr};

/// The largest copy to the host, in bytes, that does not wait for others. The smallest piece of a
/// page has 32 KiB.
const SMALL: usize = 16 << 10;

/// Which way a list's copies go.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Way {
    /// From the host's memory to the GPU's.
    Up,
    /// From the GPU's to the host's.
    Down,
}

impl Way {
    /// The way of a copy `(dst, src, n)` that may wait. `None`: it goes at once, either because
    /// both ends are on one side, or because it brings `SMALL` bytes or fewer to the host: a step's
    /// tokens, which the host waits for next.
    pub(super) fn of(copy: &(RawAddr, RawAddr, usize)) -> Option<Way> {
        match copy {
            (RawAddr::Device(_), RawAddr::MappedHost(_), _) => Some(Way::Up),
            (RawAddr::MappedHost(_), RawAddr::Device(_), n) if *n > SMALL => Some(Way::Down),
            _ => None,
        }
    }
}

/// The copies that wait. Their event's slot is [`Slots::waits`](super::life::slots::Slots::waits).
pub(super) struct Gathered {
    stream: u32,
    way: Way,
    pieces: Vec<TakenCopy>,
}

impl<V: VendorDriver> Gpu<V> {
    /// **Adds the copy `(dst, src, n)` to those that wait to go the same `way` on `stream`**, or
    /// begins a list with it, and gives its ticket. The runtime checks it here, so a wrong copy is
    /// refused in its own call, and one that was accepted is not refused later.
    pub(super) fn gathers(
        &mut self,
        stream: u32,
        way: Way,
        (dst, src, n): (RawAddr, RawAddr, usize),
    ) -> Result<Ticket, VendorError> {
        let piece = self.rt().piece(dst, src, n)?;
        let goes_with =
            |g: &Gathered| g.stream == stream && g.way == way && g.pieces.len() < self.most_copies;
        if self.gathered.as_ref().is_some_and(|g| !goes_with(g)) {
            self.sends_what_waits()?;
        }
        let slot = match self.slots.waits() {
            Some(s) => s,
            None => self.slot()?,
        };
        // Refused where no more tickets can be counted: the copy was not taken.
        if !self.slots.gathers(slot) {
            return Err(VendorError::INVALID_VALUE);
        }
        self.life.gathered();
        let kept = &mut self.kept_list;
        let new = || Gathered {
            stream,
            way,
            pieces: std::mem::take(kept),
        };
        self.gathered.get_or_insert_with(new).pieces.push(piece);
        Ok(self.ticket(slot, stream))
    }

    /// **Sends the copies that wait**: after an `Ok` none waits. Refused once an abort began, as
    /// each call is, and for a device that answers nothing more (`Life::is_lost`).
    pub(super) fn sends_what_waits(&mut self) -> Result<(), VendorError> {
        if self.gathered.is_some() {
            self.none_began()?;
            self.watched(|e| e, |_| Ok(()))?;
        }
        if self.life.is_lost() {
            return Err(own_refusal(crate::backend::REFUSED_GIVEN_UP));
        }
        Ok(())
    }

    /// **Hands the copies that wait to the driver, with their event behind them.** Called only from
    /// within `Gpu::watched`. After a failure the device answers nothing more.
    pub(super) fn hands_over(&mut self) -> Result<(), VendorError> {
        let (
            Some(slot),
            Some(Gathered {
                stream, mut pieces, ..
            }),
        ) = (self.slots.waits(), self.gathered.take())
        else {
            return Ok(());
        };
        self.life.sent();
        let event: EventHandle = self.events[slot];
        let went = self
            .rt()
            .copy_batch(stream, &pieces)
            .and_then(|()| self.rt().event_record_on(stream, event));
        self.slots.handed_over(went.is_ok());
        if went.is_err() {
            self.life.lose();
        }
        pieces.clear();
        self.kept_list = pieces;
        went
    }

    /// **Drops the copies that wait**, once an abort has begun: they never go to the driver, and
    /// their tickets are never answered, so the device answers nothing more.
    pub(super) fn drops_what_waits(&mut self) {
        self.gathered = None;
        self.slots.handed_over(false);
        self.life.dropped();
        self.life.lose();
    }
}
