//! **Device memory that is mapped chunk by chunk** ([`MappedDeviceMemory`]). A runtime reserves
//! addresses and makes **chunks**, pieces of its GPU's memory that all have one size. It maps a
//! chunk at a **place**, a part of a reservation that is as long as a chunk. A chunk can be
//! unmapped and mapped elsewhere, with its bytes, while the GPU works on others. What the driver
//! does with such memory is trusted (trust assumption `std/drivers/cuda`).
//!
//! A mapped chunk is live memory of its runtime (`live`): a copy by raw address may name it, and no
//! copy may name a place where no chunk is mapped. The memory goes back to the driver as a
//! [`DeviceBuffer`]'s does: once it is dropped and its runtime has ended, so after both streams
//! were waited for and the graphs were destroyed.
//!
//! If the driver has no such calls, or the runtime does not use them ([`crate::CoreSyms::mapping`]
//! is `None`), the answer is always [`MapRefused::NotOffered`].
//!
//! [`DeviceBuffer`]: crate::DeviceBuffer
use std::collections::BTreeMap;
use std::ffi::c_int;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use super::{lock, make_current, DeviceFree};
use crate::{DriverRuntime, VendorError};

/// Where memory lies, or who may reach it (`CUmemLocation`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemLocation {
    /// 1: a device (`CU_MEM_LOCATION_TYPE_DEVICE`).
    pub kind: c_int,
    /// The device's ordinal.
    pub id: c_int,
}

/// The properties with which a chunk is made (`CUmemAllocationProp`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkProperties {
    /// 1: memory that stays where it is (`CU_MEM_ALLOCATION_TYPE_PINNED`).
    pub kind: c_int,
    /// 0: it cannot be shared with another process.
    pub shared_as: c_int,
    /// The device whose memory it is.
    pub location: MemLocation,
    /// A pointer that only Windows uses, and 8 bytes of flags: all 0.
    pub unused: [u64; 2],
}

/// Who may do what with a mapped chunk (`CUmemAccessDesc`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkAccess {
    /// The device.
    pub location: MemLocation,
    /// 3: it reads and writes (`CU_MEM_ACCESS_FLAGS_PROT_READWRITE`).
    pub flags: c_int,
}

/// `CU_MEM_LOCATION_TYPE_DEVICE`, and `CU_MEM_ALLOCATION_TYPE_PINNED`.
const DEVICE: c_int = 1;
const PINNED: c_int = 1;
/// `CU_MEM_ACCESS_FLAGS_PROT_READWRITE`.
const READ_WRITE: c_int = 3;
/// `CU_MEM_ALLOC_GRANULARITY_MINIMUM` and `CU_MEM_ALLOC_GRANULARITY_RECOMMENDED`.
const MINIMUM: c_int = 0;
const RECOMMENDED: c_int = 1;

/// **The driver's calls for mapped memory**, all of them or none. Addresses and chunk handles are
/// 64-bit numbers. The `u64` at the end of a call is its flags, always 0.
#[derive(Clone, Copy)]
pub struct MappingCalls {
    /// `cuMemGetAllocationGranularity(size*, properties, which)`.
    pub granularity: unsafe extern "C" fn(*mut usize, *const ChunkProperties, c_int) -> c_int,
    /// `cuMemAddressReserve(address*, size, alignment, wanted, flags)`.
    pub reserve: unsafe extern "C" fn(*mut u64, usize, usize, u64, u64) -> c_int,
    /// `cuMemAddressFree(address, size)`.
    pub free_addresses: unsafe extern "C" fn(u64, usize) -> c_int,
    /// `cuMemCreate(handle*, size, properties, flags)`.
    pub create: unsafe extern "C" fn(*mut u64, usize, *const ChunkProperties, u64) -> c_int,
    /// `cuMemRelease(handle)`.
    pub release: unsafe extern "C" fn(u64) -> c_int,
    /// `cuMemMap(address, size, offset, handle, flags)`.
    pub map: unsafe extern "C" fn(u64, usize, usize, u64, u64) -> c_int,
    /// `cuMemSetAccess(address, size, who*, how many)`.
    pub set_access: unsafe extern "C" fn(u64, usize, *const ChunkAccess, usize) -> c_int,
    /// `cuMemUnmap(address, size)`.
    pub unmap: unsafe extern "C" fn(u64, usize) -> c_int,
}

/// **Why a call on mapped memory was refused.** The call then changed nothing, with one exception
/// that [`MappedDeviceMemory::map`] describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)] // refusal_cover: refusal
pub enum MapRefused {
    /// The driver has no calls for mapped memory, or they are not used for this GPU.
    NotOffered,
    /// Another GPU was named to access the chunks. No trust assumption says what it would read
    /// there.
    PeersNotOffered,
    /// A capture is open on the runtime.
    Capturing,
    /// The size asked for a chunk is not a positive multiple of the driver's unit.
    NoMultiple { bytes: u64, unit: u64 },
    /// No place was asked for, or more than fit in the address space.
    BadLength,
    /// No place of a reservation begins at that address.
    NoPlace,
    /// A chunk is mapped at that place.
    PlaceTaken,
    /// No chunk has that number.
    NoChunk,
    /// The chunk is mapped somewhere.
    ChunkMapped,
    /// No chunk is mapped at that place.
    NothingMapped,
    /// The driver refused, with its own code.
    Driver(VendorError),
}

impl std::fmt::Display for MapRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MapRefused::NotOffered => write!(f, "this card's driver maps no memory"),
            MapRefused::PeersNotOffered => write!(f, "mapped memory is given to no other GPU"),
            MapRefused::Capturing => write!(
                f,
                "no memory is mapped or taken away while a graph is captured"
            ),
            MapRefused::NoMultiple { bytes, unit } => {
                write!(f, "a chunk of {bytes} bytes is no positive multiple of the driver's unit of {unit}")
            }
            MapRefused::BadLength => write!(
                f,
                "a reservation has at least one place, and ends within the addresses"
            ),
            MapRefused::NoPlace => write!(f, "no reserved place begins at this address"),
            MapRefused::PlaceTaken => write!(f, "a chunk is mapped at this place"),
            MapRefused::NoChunk => write!(f, "there is no chunk of this number"),
            MapRefused::ChunkMapped => write!(f, "this chunk is mapped at another place"),
            MapRefused::NothingMapped => write!(f, "nothing is mapped at this place"),
            MapRefused::Driver(e) => write!(f, "the driver refused with {e}"),
        }
    }
}

impl std::error::Error for MapRefused {}

impl From<VendorError> for MapRefused {
    fn from(e: VendorError) -> Self {
        MapRefused::Driver(e)
    }
}

/// The sizes that the driver gives for a chunk, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkSizes {
    /// The smallest. A chunk is a multiple of it.
    pub unit: u64,
    /// The size that the driver recommends.
    pub advised: u64,
}

struct Chunk {
    handle: u64,
    mapped: bool,
}

/// What the driver has given and has not been given back.
#[derive(Default)]
struct Held {
    /// Each reservation: its first address, and its length in bytes.
    reserved: BTreeMap<u64, usize>,
    chunks: Vec<Chunk>,
    /// The number of the chunk that is mapped at an address.
    places: BTreeMap<u64, usize>,
}

/// What a [`MappedDeviceMemory`] held when it was dropped.
pub(super) struct Dropped {
    calls: MappingCalls,
    chunk: usize,
    held: Held,
}

/// **The memory of one runtime's GPU that is mapped chunk by chunk.** It goes back to the driver
/// once this value is dropped and the runtime has ended.
pub struct MappedDeviceMemory {
    owner: Arc<DeviceFree>,
    calls: MappingCalls,
    /// The bytes of a chunk, a multiple of `unit`.
    chunk: usize,
    unit: u64,
    /// Read and write access for the runtime's device.
    access: ChunkAccess,
    held: Held,
}

impl MappedDeviceMemory {
    /// **The sizes that the driver gives for a chunk on `rt`'s device.**
    ///
    /// # Errors
    /// [`MapRefused::NotOffered`]; the driver's own.
    pub fn sizes(rt: &DriverRuntime) -> Result<ChunkSizes, MapRefused> {
        let calls = rt.mapping().ok_or(MapRefused::NotOffered)?;
        rt.bind_device()?;
        let of = |which| {
            let mut bytes = 0;
            // SAFETY: one writable size, and properties that live for the call.
            VendorError::check(unsafe {
                (calls.granularity)(&mut bytes, &properties(rt.device()), which)
            })?;
            Ok::<u64, MapRefused>(bytes as u64)
        };
        Ok(ChunkSizes {
            unit: of(MINIMUM)?,
            advised: of(RECOMMENDED)?,
        })
    }

    /// **Memory of `rt`'s device in chunks of `chunk_bytes`**, with no chunk yet. Only that device
    /// can access a mapped chunk: any peer that is named is refused.
    ///
    /// # Errors
    /// [`MapRefused::NotOffered`]; [`MapRefused::PeersNotOffered`]; [`MapRefused::NoMultiple`]; the
    /// driver's own.
    pub fn open(rt: &DriverRuntime, chunk_bytes: u64, peers: &[i32]) -> Result<Self, MapRefused> {
        let calls = rt.mapping().ok_or(MapRefused::NotOffered)?;
        if !peers.is_empty() {
            return Err(MapRefused::PeersNotOffered);
        }
        let unit = Self::sizes(rt)?.unit;
        let wrong = MapRefused::NoMultiple {
            bytes: chunk_bytes,
            unit,
        };
        if chunk_bytes == 0 || unit == 0 || !chunk_bytes.is_multiple_of(unit) {
            return Err(wrong);
        }
        let chunk = usize::try_from(chunk_bytes).map_err(|_| wrong)?;
        let access = ChunkAccess {
            location: MemLocation {
                kind: DEVICE,
                id: rt.device(),
            },
            flags: READ_WRITE,
        };
        Ok(MappedDeviceMemory {
            owner: rt.device_free(),
            calls,
            chunk,
            unit,
            access,
            held: Held::default(),
        })
    }

    /// The bytes of a chunk.
    pub fn chunk_bytes(&self) -> u64 {
        self.chunk as u64
    }

    /// Makes the device current. Refused while a capture is open.
    fn ready(&self) -> Result<(), MapRefused> {
        if self.owner.capturing.load(Ordering::Acquire) {
            return Err(MapRefused::Capturing);
        }
        Ok(make_current(
            self.owner.bind.0,
            self.owner.bind.1,
            self.owner.bind.2,
        )?)
    }

    /// **Reserve addresses for `places` places**, one after the other, and return the address of
    /// the first. Nothing is mapped there.
    ///
    /// # Errors
    /// [`MapRefused::Capturing`]; [`MapRefused::BadLength`]; the driver's own, and `INVALID_VALUE`
    /// for addresses at which no chunk can be mapped.
    pub fn reserve(&mut self, places: u32) -> Result<u64, MapRefused> {
        self.ready()?;
        let bytes = usize::try_from(places)
            .ok()
            .and_then(|n| n.checked_mul(self.chunk))
            .filter(|n| *n > 0);
        let bytes = bytes.ok_or(MapRefused::BadLength)?;
        let mut base = 0;
        // SAFETY: one writable address; an alignment and a wanted address of 0 leave both to the driver.
        VendorError::check(unsafe { (self.calls.reserve)(&mut base, bytes, 0, 0, 0) })?;
        if base == 0 || !base.is_multiple_of(self.unit) || base.checked_add(bytes as u64).is_none()
        {
            // SAFETY: the reservation just made, given back once.
            self.owner
                .ended(unsafe { (self.calls.free_addresses)(base, bytes) });
            return Err(VendorError::INVALID_VALUE.into());
        }
        self.held.reserved.insert(base, bytes);
        Ok(base)
    }

    /// **Make one more chunk**, which is mapped nowhere. Chunks are numbered from 0. **Its bytes
    /// are whatever was there before**, perhaps another process's: it has no address yet, so unlike
    /// a buffer of [`DriverRuntime::malloc`] it is not set to 0.
    ///
    /// # Errors
    /// [`MapRefused::Capturing`]; the driver's own, as when the GPU's memory is full.
    pub fn create(&mut self) -> Result<(), MapRefused> {
        self.ready()?;
        let mut handle = 0;
        let made_as = properties(self.owner.bind.2);
        // SAFETY: one writable handle, and properties that live for the call.
        VendorError::check(unsafe { (self.calls.create)(&mut handle, self.chunk, &made_as, 0) })?;
        self.held.chunks.push(Chunk {
            handle,
            mapped: false,
        });
        Ok(())
    }

    /// **Map chunk `chunk` at the place at address `at`**, for this device to read and write. From
    /// then on a copy may name it.
    ///
    /// # Errors
    /// [`MapRefused::Capturing`], [`MapRefused::NoPlace`], [`MapRefused::PlaceTaken`],
    /// [`MapRefused::NoChunk`], [`MapRefused::ChunkMapped`]; the driver's own, and then the place
    /// is still empty.
    ///
    /// There is one exception. If the driver maps the chunk, refuses access to it and then also
    /// refuses to unmap it, no copy can name the place, but the place and the chunk stay taken.
    pub fn map(&mut self, at: u64, chunk: u32) -> Result<(), MapRefused> {
        self.ready()?;
        let reservation = self.reservation_of(at).ok_or(MapRefused::NoPlace)?;
        if self.held.places.contains_key(&at) {
            return Err(MapRefused::PlaceTaken);
        }
        let number = usize::try_from(chunk).map_err(|_| MapRefused::NoChunk)?;
        let taken = self
            .held
            .chunks
            .get_mut(number)
            .ok_or(MapRefused::NoChunk)?;
        if taken.mapped {
            return Err(MapRefused::ChunkMapped);
        }
        // SAFETY: a whole chunk at a place of ours where nothing stands.
        VendorError::check(unsafe { (self.calls.map)(at, self.chunk, 0, taken.handle, 0) })?;
        taken.mapped = true;
        self.held.places.insert(at, number);
        // SAFETY: the chunk just mapped, and a list of one entry.
        let open = unsafe { (self.calls.set_access)(at, self.chunk, &self.access, 1) };
        if let Err(e) = VendorError::check(open) {
            // SAFETY: as above; nothing was ever allowed to touch it.
            if unsafe { (self.calls.unmap)(at, self.chunk) } == 0 {
                self.forget(at);
            }
            return Err(e.into());
        }
        self.owner.live.hold_chunk(at, self.chunk, reservation);
        Ok(())
    }

    /// **Unmap the chunk at address `at`**: the place is empty again and the chunk keeps its bytes.
    /// From here on no copy may name the place, not even one that was accepted before and is still
    /// waiting ([`DriverRuntime::piece`]).
    ///
    /// **The caller ensures that nothing on any device uses the chunk any more**: this call waits
    /// for nothing. Work that still used it would cause a GPU fault, or access whatever is mapped
    /// there next.
    ///
    /// # Errors
    /// [`MapRefused::Capturing`]; [`MapRefused::NothingMapped`]; the driver's own, and then the
    /// chunk is still mapped there.
    pub fn unmap(&mut self, at: u64) -> Result<(), MapRefused> {
        self.ready()?;
        if !self.held.places.contains_key(&at) {
            return Err(MapRefused::NothingMapped);
        }
        let was_live = self.owner.live.unmap(at);
        // SAFETY: a whole chunk that stands there, which nothing uses (the caller's word).
        if let Err(e) = VendorError::check(unsafe { (self.calls.unmap)(at, self.chunk) }) {
            if let Some(reservation) = self.reservation_of(at).filter(|_| was_live) {
                self.owner.live.hold_chunk(at, self.chunk, reservation);
            }
            return Err(e.into());
        }
        self.forget(at);
        Ok(())
    }

    /// Records that no chunk is mapped at `at` any more.
    fn forget(&mut self, at: u64) {
        if let Some(chunk) = self
            .held
            .places
            .remove(&at)
            .and_then(|n| self.held.chunks.get_mut(n))
        {
            chunk.mapped = false;
        }
    }

    /// The first address of the reservation that has a place beginning at `at`.
    fn reservation_of(&self, at: u64) -> Option<u64> {
        let (&base, &bytes) = self.held.reserved.range(..=at).next_back()?;
        (at - base < bytes as u64 && (at - base).is_multiple_of(self.chunk as u64)).then_some(base)
    }
}

/// The properties of a chunk of device `id`.
fn properties(id: c_int) -> ChunkProperties {
    ChunkProperties {
        kind: PINNED,
        shared_as: 0,
        location: MemLocation { kind: DEVICE, id },
        unused: [0; 2],
    }
}

impl Drop for MappedDeviceMemory {
    /// From here on no copy may name the memory. The driver gets it back once the runtime has
    /// ended.
    fn drop(&mut self) {
        let held = std::mem::take(&mut self.held);
        self.owner.release_mapped(Dropped {
            calls: self.calls,
            chunk: self.chunk,
            held,
        });
    }
}

impl DeviceFree {
    /// [`DeviceFree::release`], for mapped memory.
    fn release_mapped(&self, dropped: Dropped) {
        for at in dropped.held.places.keys() {
            self.live.release(*at);
        }
        let mut s = lock(&self.state);
        if s.abandoned {
            return;
        }
        if !s.closed {
            s.mapped.push(dropped);
            return;
        }
        drop(s);
        self.end_mapped(dropped);
    }

    /// **Give mapped memory back to the driver**: every chunk is unmapped and released, then the
    /// addresses are given back. Called only once nothing of the runtime runs. If a call fails, the
    /// others are still made, and the GPU stays claimed until the process ends.
    pub(super) fn end_mapped(&self, Dropped { calls, chunk, held }: Dropped) {
        let mut end = make_current(self.bind.0, self.bind.1, self.bind.2);
        if end.is_ok() {
            let mut ended = |status| end = end.and(VendorError::check(status));
            for at in held.places.keys() {
                // SAFETY: a whole chunk that stands there; teardown waited for the streams and ended the graphs.
                ended(unsafe { (calls.unmap)(*at, chunk) });
            }
            for c in &held.chunks {
                // SAFETY: a chunk of ours, released once.
                ended(unsafe { (calls.release)(c.handle) });
            }
            for (base, bytes) in &held.reserved {
                // SAFETY: a reservation of ours with the length that it was made with, given back once.
                ended(unsafe { (calls.free_addresses)(*base, *bytes) });
            }
        }
        if let Err(e) = end {
            self.keep_claim();
            crate::report(format_args!(
                "coral-ffi-common: the end of mapped device memory returned {e}"
            ));
        }
    }
}
