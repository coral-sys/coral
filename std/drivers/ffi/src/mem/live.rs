//! **The device ranges a runtime's live allocations cover, and what kind of memory each is**
//! (`DeviceFree::live`): each device buffer and mapped host allocation, by its device address, from
//! when it is made until its owner releases it, and each chunk of device memory at the place where
//! it is mapped, until it is taken away ([`crate::MappedDeviceMemory`]). Once the runtime has ended
//! there is nothing in it, whoever still owns an allocation. A caller that names memory
//! by a raw address says which kind it means ([`RawAddr`]), and [`DriverRuntime::copy_raw`] copies
//! only inside one live allocation of that kind: so a raw-address copy never names memory the
//! runtime does not hold, nor host memory where the caller's record says device, or the other way
//! round. Chunks that stand side by side in one reservation count as one allocation: a page may lie
//! across the border of two.
//!
//! [`DriverRuntime::copy_raw`]: crate::DriverRuntime::copy_raw
//! The look-up and what it knows are checked code ([`crate::checks::span`]); here stand the lock
//! and the count of the chunks that went.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use crate::checks::read::RawAddr;
use crate::checks::span::{LiveKind, LiveSet};
use crate::runtime::lock;

/// The live allocations' device ranges, and what is there.
pub(crate) struct LiveRanges {
    ranges: Mutex<LiveSet>,
    /// What the driver gave, whole, where several allocations of `ranges` are cut from it and one
    /// call of the driver may move bytes of them all ([`rows_at_head`]): each block of host memory,
    /// and each device allocation that was made for a row of buffers
    /// ([`crate::DriverRuntime::malloc_row`]). No other device buffer is here, and no mapped chunk.
    ///
    /// [`rows_at_head`]: crate::checks::rows::rows_at_head
    given: Mutex<LiveSet>,
    /// How many chunks were taken away.
    unmaps: AtomicU64,
}

impl Default for LiveRanges {
    fn default() -> Self {
        LiveRanges {
            ranges: Mutex::new(LiveSet::new()),
            given: Mutex::new(LiveSet::new()),
            unmaps: AtomicU64::new(0),
        }
    }
}

fn hold_in(set: &Mutex<LiveSet>, start: RawAddr, len: usize) {
    let (start, host) = start.parts();
    let kind = if host {
        LiveKind::Host
    } else {
        LiveKind::Buffer
    };
    lock(set).hold(start, len as u64, kind);
}

impl LiveRanges {
    /// Record the allocation of `len` bytes at `start` (nothing for `len == 0` or a range ending
    /// past `u64::MAX`, which no copy can then name).
    pub(crate) fn hold(&self, start: RawAddr, len: usize) {
        hold_in(&self.ranges, start, len);
    }

    /// Record what the driver gave: `len` bytes at `start`, from which allocations are cut.
    pub(crate) fn hold_whole(&self, start: RawAddr, len: usize) {
        hold_in(&self.given, start, len);
    }

    /// Forget what the driver gave at `start`: it goes back.
    pub(super) fn release_whole(&self, start: u64) {
        lock(&self.given).release(start);
    }

    /// What the driver gave, whole, for a look over a list of copies.
    pub(crate) fn wholes(&self) -> MutexGuard<'_, LiveSet> {
        lock(&self.given)
    }

    /// Record the chunk of `len` bytes that is mapped at `start`, in the reservation beginning at
    /// `reservation`.
    pub(super) fn hold_chunk(&self, start: u64, len: usize, reservation: u64) {
        lock(&self.ranges).hold(start, len as u64, LiveKind::Chunk { reservation });
    }

    /// Forget the allocation at device address `start`: its owner released it.
    pub(crate) fn release(&self, start: u64) {
        lock(&self.ranges).release(start);
    }

    /// Forget the chunk at `start`, which is about to be taken away: a copy that was taken before
    /// is asked again ([`LiveRanges::unmaps`]). Whether it was there.
    pub(super) fn unmap(&self, start: u64) -> bool {
        let was = lock(&self.ranges).release(start);
        self.unmaps.fetch_add(1, Ordering::AcqRel);
        was
    }

    /// How many chunks were taken away.
    pub(crate) fn unmaps(&self) -> u64 {
        self.unmaps.load(Ordering::Acquire)
    }

    /// **Forget everything at once**: the runtime has ended, so no copy names memory any more. Then
    /// each allocation that its owner releases later finds an empty list. One by one, out of order,
    /// the tens of thousands of a host cache would take half a minute.
    pub(super) fn forget_all(&self) {
        *lock(&self.ranges) = LiveSet::new();
        *lock(&self.given) = LiveSet::new();
    }

    /// Whether the `n` bytes at `addr` lie inside one live allocation of the kind `addr` names.
    pub(crate) fn covers(&self, addr: RawAddr, n: u64) -> bool {
        self.in_chunks(addr, n).is_some()
    }

    /// [`LiveRanges::covers`], and if so whether they lie in mapped chunks.
    pub(crate) fn in_chunks(&self, addr: RawAddr, n: u64) -> Option<bool> {
        let (addr, host) = addr.parts();
        lock(&self.ranges).covers(host, addr, n)
    }
}
