//! **The upload of a slot for one copy** ([`Gpu::copy_once`]). Its bytes go through a pinned ring,
//! which the device keeps until such a slot is freed, and its memory goes back to the machine
//! before the call returns.
use coral_driver_ffi::{DriverCalls, HostPages, RawAddr, Ring, VendorError};

use super::{own_refusal, CopyFailed, Gpu, Ticket, VendorDriver, FENCED};
use crate::backend::{REFUSED_BARE_UPLOAD, REFUSED_ONE_COPY};

/// The ring: sixteen pieces of 16 MiB. On an MI210 a larger ring only took longer to pin: 16 GB
/// went in 3.7 s, against 18.9 s with each buffer pinned.
const RING: (usize, usize) = (16, 16 << 20);
/// The bytes of the ring, for code that counts how much memory a start pins.
pub const RING_BYTES: u64 = (RING.0 * RING.1) as u64;
/// How many threads write into the ring at once. On a machine with four MI210s a weight was made
/// and sent as fast by eight as by four, and an eighth faster where Linux gave small pages alone;
/// sixteen were slower.
const HANDS: usize = 8;

/// The ring's calls to this GPU's driver, each under a step's limit of its own (`Gpu::watched`).
/// The host's copying between them has no limit, since a host that stalls says nothing about the
/// GPU.
struct WatchedCalls<'a, V: VendorDriver>(&'a mut Gpu<V>);

impl<V: VendorDriver> DriverCalls for WatchedCalls<'_, V> {
    fn call<T>(
        &mut self,
        call: impl FnOnce(&mut coral_driver_ffi::DriverRuntime) -> Result<T, VendorError>,
    ) -> Result<T, VendorError> {
        // The session may have ended while the host copied: then nothing more is sent.
        self.0.none_began()?;
        self.0.watched(|e| e, |gpu| call(gpu.rt()))
    }
}

impl<V: VendorDriver> Gpu<V> {
    /// **Copies all of `from` to the device on `stream`**, with one ticket behind the last piece.
    /// `pairs` must be the one pair that says so. After an `Ok` the bytes of `from` are gone; after
    /// a failure that is not a refusal of ours they may be. The first such copy makes the ring.
    /// Each piece has its event at once, as every upload has (see [`Gpu::copy`]).
    ///
    /// Refused before any vendor call, with `from` as it was: a call without `record`, and any pair
    /// but all of `from` to the device.
    pub fn copy_once(
        &mut self,
        stream: u32,
        pairs: &[(RawAddr, RawAddr, usize)],
        from: &mut HostPages,
        record: bool,
    ) -> Result<Option<Ticket>, CopyFailed> {
        let refused = |err| CopyFailed { err, enqueued: 0 };
        let &[(RawAddr::Device(to), RawAddr::MappedHost(at), len)] = pairs else {
            return Err(refused(own_refusal(REFUSED_ONE_COPY)));
        };
        if (at, len) != (from.addr(), from.bytes().len()) {
            return Err(refused(own_refusal(REFUSED_ONE_COPY)));
        }
        if !record {
            return Err(refused(own_refusal(REFUSED_BARE_UPLOAD)));
        }
        self.none_began().map_err(refused)?;
        let lost = |err| CopyFailed { err, enqueued: 1 };
        let mut ring = self.watched(refused, |gpu| match gpu.ring.take() {
            Some(ring) => Ok(ring),
            None => Ring::new(gpu.rt(), RING, HANDS, FENCED).map_err(lost),
        })?;
        let sent = ring.send(&mut WatchedCalls(self), stream, to, from);
        self.ring = Some(ring);
        sent.map_err(lost)?;
        self.watched(lost, |gpu| gpu.record_if(record, stream).map_err(lost))
    }

    /// **Ends the ring**, once nothing runs: a slot for one copy was freed, so the load is over. A
    /// later upload of such a slot makes a new ring. If the wait fails, the ring's memory stays
    /// until this device closes.
    pub fn end_ring(&mut self) {
        let Some(ring) = self.ring.take().filter(|_| self.life.may_free()) else {
            return;
        };
        if let Ok((mut idle, watch)) = self.idle_watched() {
            watch.under_drain_limit(|| ring.give_back(&mut idle));
        }
    }
}
