//! **The fake NVIDIA driver's memory that is mapped chunk by chunk** ([`calls`]), as an H100 did
//! it: a chunk keeps its bytes wherever it stands, a place without one is no memory, and an unmap
//! waits for nothing. The unit is the test's own ([`set_unit`]), as a driver may say another one
//! than 2 MiB.
//!
//! What a real driver refuses is refused here with its code, and by name ([`refusals`]), and so are
//! two things that it lets through: a chunk that is mapped twice (no caller of ours may), and,
//! where a test asks for it, a launch that is given an address where nothing stands
//! ([`refuse_unmapped_arguments`]). A new chunk's first page is full of [`JUNK`]: a driver gives
//! memory as its last user left it.
//!
//! The memory is the host's: a chunk is a part of one file without a name, and to map it is to map
//! that part of the file at the place.
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::sync::{Mutex, MutexGuard, PoisonError};

use coral_driver_ffi::{ChunkAccess, ChunkProperties, MappingCalls, MemLocation};

use crate::faults::{fails, Call as Fault, FAILED};
use crate::test_support::current_device;

/// Why a call was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// A size, an address or an offset that is no positive multiple of the unit.
    NoMultiple,
    /// Properties or access rights other than those of plain memory of a device, or flags.
    NotAsked,
    /// No whole range of a reservation, or none of this length.
    NotReserved,
    /// A chunk stands in that range.
    PlaceTaken,
    /// The chunk stands somewhere.
    ChunkMapped,
    /// No chunk has this handle.
    NoChunk,
    /// No chunk of this length stands at that address.
    NothingMapped,
    /// Addresses were given back while a chunk stands there.
    StillMapped,
    /// A copy names a place without a chunk, or one that nobody may reach yet.
    UnmappedCopy,
    /// A launch is given such an address.
    UnmappedArgument,
}

/// The byte that a new chunk's first page is full of.
pub const JUNK: u8 = 0xa5;
const PAGE: usize = 4096;
const MIB: usize = 1 << 20;

/// `CUDA_ERROR_INVALID_VALUE`, `CUDA_ERROR_OUT_OF_MEMORY` and `CUDA_ERROR_ILLEGAL_ADDRESS`.
const INVALID_VALUE: c_int = 1;
const OUT_OF_MEMORY: c_int = 2;
const ILLEGAL_ADDRESS: c_int = 700;

extern "C" {
    // `<sys/mman.h>`, `<unistd.h>` and `<fcntl.h>` of Linux.
    fn mmap(
        at: *mut c_void,
        len: usize,
        protection: c_int,
        flags: c_int,
        file: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn mprotect(at: *mut c_void, len: usize, protection: c_int) -> c_int;
    fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
    fn ftruncate(file: c_int, len: i64) -> c_int;
    fn fallocate(file: c_int, mode: c_int, offset: i64, len: i64) -> c_int;
}
const NO_ACCESS: c_int = 0;
/// `PROT_READ | PROT_WRITE`.
const READ_WRITE: c_int = 1 | 2;
/// `MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE`.
const NOTHING: c_int = 0x02 | 0x20 | 0x4000;
const SHARED: c_int = 0x01;
const FIXED: c_int = 0x10;
/// `FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE`: the bytes go back to the system.
const HOLE: c_int = 1 | 2;

struct Chunk {
    len: usize,
    offset: i64,
    device: c_int,
    at: Option<u64>,
    /// Released while it stood somewhere: it goes with its place.
    released: bool,
}

struct Place {
    handle: u64,
    len: usize,
    /// Somebody may reach it.
    open: bool,
}

#[derive(Default)]
struct State {
    units: BTreeMap<c_int, (usize, usize)>,
    /// Each reservation: its first address, its length and the GPU that was current.
    reserved: BTreeMap<u64, (usize, c_int)>,
    chunks: BTreeMap<u64, Chunk>,
    places: BTreeMap<u64, Place>,
    refused: Vec<(c_int, Refusal)>,
    strict: BTreeSet<c_int>,
    file: Option<c_int>,
    /// The file's length: where the next chunk begins.
    end: i64,
    handles: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

struct Locked(MutexGuard<'static, Option<State>>);

impl Locked {
    fn all(&mut self) -> &mut State {
        self.0.get_or_insert_default()
    }
}

fn state() -> Locked {
    Locked(STATE.lock().unwrap_or_else(PoisonError::into_inner))
}

/// **GPU `device` maps in multiples of `unit` bytes from now on, and advises `advised`**: whole
/// pages of 4 KiB, or 0 for a driver that names no unit. Without this both are 2 MiB.
pub fn set_unit(device: c_int, unit: usize, advised: usize) {
    state().all().units.insert(device, (unit, advised));
}

/// What was refused on GPU `device` since the last such question, in order.
pub fn refusals(device: c_int) -> Vec<Refusal> {
    let mut s = state();
    let (its, others) = std::mem::take(&mut s.all().refused)
        .into_iter()
        .partition(|(d, _)| *d == device);
    s.all().refused = others;
    let its: Vec<(c_int, Refusal)> = its;
    its.into_iter().map(|(_, why)| why).collect()
}

/// **A launch on GPU `device` is refused from now on if an argument of 8 bytes is a reserved
/// address where nothing stands.** Not by itself: a kernel may be given the first address of a pool
/// whose first place is empty, and touch other places alone. For a test whose launches name what
/// they touch.
pub fn refuse_unmapped_arguments(device: c_int) {
    state().all().strict.insert(device);
}

/// What GPU `device` holds: its reservations, its chunks and the places where one stands.
pub fn held(device: c_int) -> (usize, usize, usize) {
    let mut s = state();
    let s = s.all();
    let of = |handle: &u64| s.chunks.get(handle).is_some_and(|c| c.device == device);
    (
        s.reserved.values().filter(|(_, d)| *d == device).count(),
        s.chunks.values().filter(|c| c.device == device).count(),
        s.places.values().filter(|p| of(&p.handle)).count(),
    )
}

impl State {
    fn refuse(&mut self, device: c_int, why: Refusal) -> c_int {
        eprintln!("fake CUDA: GPU {device}: mapped memory: {why:?}");
        self.refused.push((device, why));
        if why == Refusal::UnmappedArgument {
            ILLEGAL_ADDRESS
        } else {
            INVALID_VALUE
        }
    }

    fn unit(&self, device: c_int) -> (usize, usize) {
        self.units
            .get(&device)
            .copied()
            .unwrap_or((2 * MIB, 2 * MIB))
    }

    /// The reservation that holds the whole of `[at, at + len)`, and its GPU.
    fn area(&self, at: u64, len: usize) -> Option<(u64, c_int)> {
        let (base, (held, device)) = self.reserved.range(..=at).next_back()?;
        (at.checked_add(len as u64)? <= base + *held as u64).then_some((*base, *device))
    }

    /// Whether a chunk stands anywhere in `[at, at + len)`.
    fn taken(&self, at: u64, len: usize) -> bool {
        self.places
            .range(..at + len as u64)
            .next_back()
            .is_some_and(|(b, p)| at < b + p.len as u64)
    }

    /// The end of the open places that stand side by side from the one holding `at` on, in the
    /// reservation `area`; `None` if `at` is in none.
    fn reach(&self, at: u64, area: u64) -> Option<u64> {
        let open = |b: u64| {
            self.places
                .get(&b)
                .filter(|p| p.open && self.area(b, 1).is_some_and(|(a, _)| a == area))
        };
        let (first, _) = self.places.range(..=at).next_back()?;
        let mut end = first + open(*first)?.len as u64;
        if at >= end {
            return None;
        }
        while let Some(next) = open(end) {
            end += next.len as u64;
        }
        Some(end)
    }

    /// The bytes of a chunk that nobody has any more go back to the system.
    fn gone(&mut self, handle: u64) {
        if let (Some(c), Some(file)) = (self.chunks.remove(&handle), self.file) {
            // SAFETY: a part of our file that is mapped nowhere. If the system keeps it, it is kept.
            let _kept = unsafe { fallocate(file, HOLE, c.offset, c.len as i64) };
        }
    }
}

/// How `len` bytes from `at` on lie in mapped memory, for a copy: `Some(true)`, all in chunks that
/// stand side by side; `Some(false)`, refused by name; `None`, in no reservation.
pub(crate) fn lies(at: u64, len: usize) -> Option<bool> {
    let mut s = state();
    let s = s.all();
    let end = at.checked_add(len as u64)?;
    let (base, device) = s
        .reserved
        .range(..end)
        .next_back()
        .map(|(b, (held, d))| ((*b, *held), *d))?;
    if at >= base.0 + base.1 as u64 {
        return None;
    }
    let whole = at >= base.0 && s.reach(at, base.0).is_some_and(|e| end <= e);
    if !whole {
        s.refuse(device, Refusal::UnmappedCopy);
    }
    Some(whole)
}

/// The open places that stand side by side around `at`: the first byte, the length and the GPU.
pub(crate) fn around(at: u64) -> Option<(u64, usize, c_int)> {
    let mut s = state();
    let s = s.all();
    let (area, device) = s.area(at, 1)?;
    let end = s.reach(at, area)?;
    let first = s
        .places
        .range(area..=at)
        .rev()
        .map(|(b, _)| *b)
        .take_while(|b| s.reach(*b, area) == Some(end))
        .last()?;
    Some((first, usize::try_from(end - first).ok()?, device))
}

/// Whether a launch with these arguments is refused ([`refuse_unmapped_arguments`]), and with which
/// code.
pub(crate) fn wrong_argument(args: &[Box<[u8]>]) -> Option<c_int> {
    let mut s = state();
    let s = s.all();
    let words = args
        .iter()
        .filter_map(|a| <[u8; 8]>::try_from(&a[..]).ok())
        .map(u64::from_le_bytes);
    for at in words {
        let Some((area, device)) = s.area(at, 1) else {
            continue;
        };
        if s.strict.contains(&device) && s.reach(at, area).is_none() {
            return Some(s.refuse(device, Refusal::UnmappedArgument));
        }
    }
    None
}

/// **The driver's eight calls.**
pub fn calls() -> MappingCalls {
    MappingCalls {
        granularity,
        reserve,
        free_addresses,
        create,
        release,
        map,
        set_access,
        unmap,
    }
}

/// Whether `p` asks for plain memory of a device.
fn plain(p: &ChunkProperties) -> bool {
    let location = MemLocation {
        kind: 1,
        ..p.location
    };
    *p == ChunkProperties {
        kind: 1,
        shared_as: 0,
        location,
        unused: [0; 2],
    }
}

unsafe extern "C" fn granularity(
    size: *mut usize,
    p: *const ChunkProperties,
    which: c_int,
) -> c_int {
    // SAFETY: the runtime passes one writable size and the properties.
    let p = unsafe { *p };
    let mut s = state();
    if !plain(&p) || !(0..=1).contains(&which) {
        return s.all().refuse(p.location.id, Refusal::NotAsked);
    }
    let (unit, advised) = s.all().unit(p.location.id);
    // SAFETY: as above.
    unsafe { *size = if which == 0 { unit } else { advised } };
    0
}

/// `mmap` at an address of its own choice (`at` null) or over a place of ours. `None`: the system
/// refuses.
fn system_map(at: u64, len: usize, flags: c_int, file: c_int, offset: i64) -> Option<u64> {
    // SAFETY: new addresses, or a range inside a reservation, which nobody but this file maps.
    let got = unsafe { mmap(at as *mut c_void, len, NO_ACCESS, flags, file, offset) };
    // `MAP_FAILED` is the address -1.
    (got as isize != -1).then_some(got as u64)
}

unsafe extern "C" fn reserve(
    at: *mut u64,
    len: usize,
    alignment: usize,
    wanted: u64,
    flags: u64,
) -> c_int {
    let device = current_device();
    let mut s = state();
    let s = s.all();
    if (alignment, wanted, flags) != (0, 0, 0) {
        return s.refuse(device, Refusal::NotAsked);
    }
    let unit = s.unit(device).0.max(PAGE);
    if len == 0 || !len.is_multiple_of(unit) {
        return s.refuse(device, Refusal::NoMultiple);
    }
    // A unit more than asked for, so that the first address can be a multiple of it. The addresses
    // are given to nobody again.
    let Some(got) = len
        .checked_add(unit)
        .and_then(|n| system_map(0, n, NOTHING, -1, 0))
    else {
        return OUT_OF_MEMORY;
    };
    let base = got.next_multiple_of(unit as u64);
    s.reserved.insert(base, (len, device));
    // SAFETY: the runtime passes one writable address.
    unsafe { *at = base };
    0
}

unsafe extern "C" fn free_addresses(at: u64, len: usize) -> c_int {
    let device = current_device();
    let mut s = state();
    let s = s.all();
    if s.reserved.get(&at).is_none_or(|(held, _)| *held != len) {
        return s.refuse(device, Refusal::NotReserved);
    }
    if s.taken(at, len) {
        return s.refuse(device, Refusal::StillMapped);
    }
    s.reserved.remove(&at);
    0
}

unsafe extern "C" fn create(
    handle: *mut u64,
    len: usize,
    p: *const ChunkProperties,
    flags: u64,
) -> c_int {
    // SAFETY: the runtime passes one writable handle and the properties.
    let p = unsafe { *p };
    let device = p.location.id;
    if fails(Fault::ChunkCreate) {
        return FAILED;
    }
    let mut s = state();
    let s = s.all();
    if !plain(&p) || flags != 0 {
        return s.refuse(device, Refusal::NotAsked);
    }
    if len == 0 || !len.is_multiple_of(s.unit(device).0) {
        return s.refuse(device, Refusal::NoMultiple);
    }
    // SAFETY: a name that ends in a zero byte.
    let file = *s
        .file
        .get_or_insert_with(|| unsafe { memfd_create(c"coral-fake-gpu".as_ptr(), 1) });
    let offset = s.end;
    // SAFETY: our own file, made longer; then its new part is mapped once, for the junk.
    let made = unsafe { ftruncate(file, offset + len as i64) } == 0;
    let Some(new) = made
        .then(|| system_map(0, PAGE, SHARED, file, offset))
        .flatten()
    else {
        return OUT_OF_MEMORY;
    };
    // SAFETY: a page that was just mapped, and that nobody else knows. It stays mapped without access: 4 KiB of addresses.
    unsafe {
        if mprotect(new as *mut c_void, PAGE, READ_WRITE) != 0 {
            return OUT_OF_MEMORY;
        }
        std::ptr::write_bytes(new as *mut u8, JUNK, PAGE);
        if mmap(new as *mut c_void, PAGE, NO_ACCESS, NOTHING | FIXED, -1, 0) as isize == -1 {
            return OUT_OF_MEMORY;
        }
    }
    s.end += len as i64;
    s.handles += 1;
    s.chunks.insert(
        s.handles,
        Chunk {
            len,
            offset,
            device,
            at: None,
            released: false,
        },
    );
    // SAFETY: as above.
    unsafe { *handle = s.handles };
    0
}

unsafe extern "C" fn release(handle: u64) -> c_int {
    let mut s = state();
    let s = s.all();
    match s.chunks.get_mut(&handle) {
        Some(c) if !c.released && c.at.is_some() => c.released = true,
        Some(c) if !c.released => s.gone(handle),
        _ => return s.refuse(current_device(), Refusal::NoChunk),
    }
    0
}

unsafe extern "C" fn map(at: u64, len: usize, offset: usize, handle: u64, flags: u64) -> c_int {
    if fails(Fault::ChunkMap) {
        return FAILED;
    }
    let mut s = state();
    let s = s.all();
    let Some((chunk, stands, from)) = s
        .chunks
        .get(&handle)
        .filter(|c| !c.released)
        .map(|c| (c.device, c.at, (c.len, c.offset)))
    else {
        return s.refuse(current_device(), Refusal::NoChunk);
    };
    let unit = s.unit(chunk).0;
    let why = if (offset, flags) != (0, 0) {
        Refusal::NotAsked
    } else if len == 0
        || !len.is_multiple_of(unit)
        || !at.is_multiple_of(unit as u64)
        || len != from.0
    {
        Refusal::NoMultiple
    } else if s.area(at, len).is_none() {
        Refusal::NotReserved
    } else if s.taken(at, len) {
        Refusal::PlaceTaken
    } else if stands.is_some() {
        Refusal::ChunkMapped
    } else {
        let file = s.file.unwrap_or(-1);
        if system_map(at, len, SHARED | FIXED, file, from.1).is_none() {
            return OUT_OF_MEMORY;
        }
        s.places.insert(
            at,
            Place {
                handle,
                len,
                open: false,
            },
        );
        if let Some(c) = s.chunks.get_mut(&handle) {
            c.at = Some(at);
        }
        return 0;
    };
    s.refuse(chunk, why)
}

unsafe extern "C" fn set_access(
    at: u64,
    len: usize,
    who: *const ChunkAccess,
    count: usize,
) -> c_int {
    if fails(Fault::ChunkAccess) {
        return FAILED;
    }
    let mut s = state();
    let s = s.all();
    // SAFETY: the runtime passes a list of `count` entries.
    let who = unsafe { std::slice::from_raw_parts(who, count) };
    if who.is_empty()
        || who
            .iter()
            .any(|a| a.location.kind != 1 || a.location.id < 0 || a.flags != 3)
    {
        return s.refuse(current_device(), Refusal::NotAsked);
    }
    match s.places.get_mut(&at).filter(|p| p.len == len) {
        // SAFETY: a chunk that stands there.
        Some(p) if unsafe { mprotect(at as *mut c_void, len, READ_WRITE) } == 0 => p.open = true,
        Some(_) => return OUT_OF_MEMORY,
        None => return s.refuse(current_device(), Refusal::NothingMapped),
    }
    0
}

unsafe extern "C" fn unmap(at: u64, len: usize) -> c_int {
    if fails(Fault::ChunkUnmap) {
        return FAILED;
    }
    let mut s = state();
    let s = s.all();
    let Some(handle) = s.places.get(&at).filter(|p| p.len == len).map(|p| p.handle) else {
        return s.refuse(current_device(), Refusal::NothingMapped);
    };
    if system_map(at, len, NOTHING | FIXED, -1, 0).is_none() {
        return OUT_OF_MEMORY;
    }
    s.places.remove(&at);
    match s.chunks.get_mut(&handle) {
        Some(c) if c.released => s.gone(handle),
        Some(c) => c.at = None,
        None => {}
    }
    0
}
