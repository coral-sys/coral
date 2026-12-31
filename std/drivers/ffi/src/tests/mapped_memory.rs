//! Device memory that is mapped chunk by chunk (`MappedDeviceMemory`): which calls reach the
//! driver, in which order, and what a failed call leaves behind. `tests/mapped_memory.rs` of
//! coral-ffi-fakes tests the bytes and each refusal of a driver, on a fake driver that has memory.
use super::*;
use crate::RawAddr::Device;
use crate::{
    ChunkAccess, ChunkProperties, ChunkSizes, MapRefused, MappedDeviceMemory, MappingCalls,
    MemLocation,
};
use std::cell::RefCell;

/// The unit of the fake driver below, and the first address that it gives.
const UNIT: u64 = UNIT_BYTES as u64;
const UNIT_BYTES: usize = 0x1_0000;
const BASE: u64 = 0x10_0000;

#[derive(Default)]
struct Driver {
    log: Vec<String>,
    /// The calls that are refused with code 9, each by the first word of its log line.
    fails: Vec<&'static str>,
    unit: Option<usize>,
    /// Where the next reservation begins, if not at [`BASE`].
    base: Option<u64>,
    chunks: u64,
}

thread_local!(static DRIVER: RefCell<Driver> = RefCell::default());

/// The fake driver logs `line`, and refuses the call if it was told to.
fn said(line: String) -> c_int {
    DRIVER.with_borrow_mut(|d| {
        let refused = d.fails.iter().any(|f| line.split(' ').next() == Some(*f));
        d.log.push(line);
        if refused {
            9
        } else {
            0
        }
    })
}

/// What reached the driver since the log was last read.
fn log() -> Vec<String> {
    DRIVER.with_borrow_mut(|d| std::mem::take(&mut d.log))
}

fn fail(calls: &[&'static str]) {
    DRIVER.with_borrow_mut(|d| d.fails = calls.to_vec());
}

unsafe extern "C" fn granularity(n: *mut usize, p: *const ChunkProperties, which: c_int) -> c_int {
    let unit = DRIVER.with_borrow(|d| d.unit).unwrap_or(UNIT_BYTES);
    unsafe {
        assert_eq!(
            *p,
            ChunkProperties {
                kind: 1,
                shared_as: 0,
                location: MemLocation { kind: 1, id: 0 },
                unused: [0; 2]
            }
        );
        *n = if which == 0 { unit } else { 4 * unit };
    }
    said(format!("unit {which}"))
}
unsafe extern "C" fn reserve(
    at: *mut u64,
    len: usize,
    alignment: usize,
    wanted: u64,
    flags: u64,
) -> c_int {
    unsafe { *at = DRIVER.with_borrow(|d| d.base).unwrap_or(BASE) };
    said(format!("reserve {len:#x} {alignment} {wanted} {flags}"))
}
unsafe extern "C" fn free_addresses(at: u64, len: usize) -> c_int {
    said(format!("addresses {at:#x} {len:#x}"))
}
unsafe extern "C" fn create(
    h: *mut u64,
    len: usize,
    p: *const ChunkProperties,
    flags: u64,
) -> c_int {
    let n = DRIVER.with_borrow_mut(|d| {
        d.chunks += 1;
        d.chunks
    });
    unsafe {
        *h = 0xc0 + n - 1;
        said(format!("create {len:#x} {} {flags}", (*p).location.id))
    }
}
unsafe extern "C" fn release(h: u64) -> c_int {
    said(format!("release {h:#x}"))
}
unsafe extern "C" fn map(at: u64, len: usize, offset: usize, h: u64, flags: u64) -> c_int {
    said(format!("map {at:#x} {len:#x} {offset} {h:#x} {flags}"))
}
unsafe extern "C" fn set_access(at: u64, len: usize, who: *const ChunkAccess, n: usize) -> c_int {
    let who = unsafe { std::slice::from_raw_parts(who, n) };
    assert!(who.iter().all(|w| (w.location.kind, w.flags) == (1, 3)));
    let ids: Vec<c_int> = who.iter().map(|w| w.location.id).collect();
    said(format!("access {at:#x} {len:#x} {ids:?}"))
}
unsafe extern "C" fn unmap(at: u64, len: usize) -> c_int {
    said(format!("unmap {at:#x} {len:#x}"))
}
unsafe extern "C" fn sync(_: Handle) -> c_int {
    said("wait".into())
}
unsafe extern "C" fn stream_end(_: Handle) -> c_int {
    said("stream".into())
}

const CALLS: MappingCalls = MappingCalls {
    granularity,
    reserve,
    free_addresses,
    create,
    release,
    map,
    set_access,
    unmap,
};

fn open() -> DriverRuntime {
    DRIVER.take();
    let syms = CoreSyms {
        mapping: Some(CALLS),
        stream_synchronize: sync,
        stream_destroy: stream_end,
        ..fake()
    };
    unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap()
}

/// A runtime with two chunks of one unit each and three places, with nothing mapped and an empty
/// log.
fn two_chunks() -> (DriverRuntime, MappedDeviceMemory) {
    let rt = open();
    let mut m = MappedDeviceMemory::open(&rt, UNIT, &[]).unwrap();
    assert_eq!(
        (m.reserve(3), m.create(), m.create()),
        (Ok(BASE), Ok(()), Ok(()))
    );
    log();
    (rt, m)
}

/// The structs have the sizes and offsets of those in cuda.h (CUDA 13.1), since a driver reads them
/// by offset.
#[test]
fn the_structs_are_the_headers() {
    use std::mem::{align_of, offset_of, size_of};
    assert_eq!(
        (size_of::<MemLocation>(), offset_of!(MemLocation, id)),
        (8, 4)
    );
    assert_eq!(
        (size_of::<ChunkProperties>(), align_of::<ChunkProperties>()),
        (32, 8)
    );
    let at = (
        offset_of!(ChunkProperties, shared_as),
        offset_of!(ChunkProperties, location),
        offset_of!(ChunkProperties, unused),
    );
    assert_eq!(at, (4, 8, 16));
    assert_eq!(
        (size_of::<ChunkAccess>(), offset_of!(ChunkAccess, flags)),
        (12, 8)
    );
}

/// **A runtime whose driver has no such calls answers with its own refusal**, and still works.
#[test]
fn a_driver_that_maps_nothing_says_so() {
    let mut rt = unsafe { DriverRuntime::new(fake(), vec![], 0) }.unwrap();
    assert_eq!(MappedDeviceMemory::sizes(&rt), Err(MapRefused::NotOffered));
    assert_eq!(
        MappedDeviceMemory::open(&rt, UNIT, &[]).err(),
        Some(MapRefused::NotOffered)
    );
    assert_eq!(
        MapRefused::NotOffered.to_string(),
        "this card's driver maps no memory"
    );
    assert!(rt.stream_sync().is_ok());
}

/// The calls of a chunk's life, each with all its arguments, for this device alone. At the end
/// nothing is given back before both waits; then the chunks are unmapped and released, and the
/// addresses are given back.
#[test]
fn a_chunks_life_is_these_calls_in_this_order() {
    let rt = open();
    assert_eq!(
        MappedDeviceMemory::sizes(&rt),
        Ok(ChunkSizes {
            unit: UNIT,
            advised: 4 * UNIT
        })
    );
    let mut m = MappedDeviceMemory::open(&rt, 3 * UNIT, &[]).unwrap();
    assert_eq!(m.chunk_bytes(), 3 * UNIT);
    log();
    assert_eq!(m.reserve(2), Ok(BASE));
    assert_eq!((m.create(), m.create()), (Ok(()), Ok(())));
    let second = BASE + 3 * UNIT;
    assert_eq!(
        (
            m.map(second, 0),
            m.unmap(second),
            m.map(BASE, 0),
            m.map(second, 1)
        ),
        (Ok(()), Ok(()), Ok(()), Ok(()))
    );
    let life = [
        "reserve 0x60000 0 0 0",
        "create 0x30000 0 0",
        "create 0x30000 0 0",
        "map 0x130000 0x30000 0 0xc0 0",
        "access 0x130000 0x30000 [0]",
        "unmap 0x130000 0x30000",
        "map 0x100000 0x30000 0 0xc0 0",
        "access 0x100000 0x30000 [0]",
        "map 0x130000 0x30000 0 0xc1 0",
        "access 0x130000 0x30000 [0]",
    ];
    assert_eq!(log(), life);
    drop(m);
    assert_eq!(
        log(),
        [""; 0],
        "the runtime is open: a kernel may still run"
    );
    drop(rt);
    let end = [
        "wait",
        "wait",
        "stream",
        "stream",
        "unmap 0x100000 0x30000",
        "unmap 0x130000 0x30000",
        "release 0xc0",
        "release 0xc1",
        "addresses 0x100000 0x60000",
    ];
    assert_eq!(log(), end);
}

/// Memory that outlives its runtime goes back when it is dropped, without another wait. None goes
/// back if the runtime could not wait for its streams.
#[test]
fn mapped_memory_goes_back_only_once_nothing_runs() {
    let (rt, mut m) = two_chunks();
    m.map(BASE, 1).unwrap();
    drop(rt);
    log();
    drop(m);
    let end = [
        "unmap 0x100000 0x10000",
        "release 0xc0",
        "release 0xc1",
        "addresses 0x100000 0x30000",
    ];
    assert_eq!(log(), end);

    let (rt, queued) = two_chunks();
    let late = MappedDeviceMemory::open(&rt, UNIT, &[]).unwrap();
    drop(queued);
    log();
    fail(&["wait"]);
    drop(rt);
    drop(late);
    assert_eq!(
        log(),
        ["wait", "wait"],
        "memory went back under work that may still run"
    );
}

/// A call that fails at the end does not keep the others from being made.
#[test]
fn the_end_goes_on_behind_a_call_that_fails() {
    let (rt, mut m) = two_chunks();
    m.map(BASE, 1).unwrap();
    drop(rt);
    log();
    fail(&["unmap"]);
    drop(m);
    let end = [
        "unmap 0x100000 0x10000",
        "release 0xc0",
        "release 0xc1",
        "addresses 0x100000 0x30000",
    ];
    assert_eq!(log(), end);
}

/// **A chunk's size is a positive multiple of the unit**, and no call follows a wrong one. Control:
/// one unit, and three.
#[test]
fn a_chunk_is_a_multiple_of_the_unit() {
    let rt = open();
    for bytes in [0, 1, UNIT - 1, UNIT + 1, UNIT / 2] {
        let why = MapRefused::NoMultiple { bytes, unit: UNIT };
        assert_eq!(MappedDeviceMemory::open(&rt, bytes, &[]).err(), Some(why));
    }
    assert!([UNIT, 3 * UNIT]
        .iter()
        .all(|n| MappedDeviceMemory::open(&rt, *n, &[]).is_ok()));
    DRIVER.with_borrow_mut(|d| d.unit = Some(0));
    let why = MapRefused::NoMultiple {
        bytes: UNIT,
        unit: 0,
    };
    assert_eq!(
        MappedDeviceMemory::open(&rt, UNIT, &[]).err(),
        Some(why),
        "a driver that names no unit"
    );
}

/// **No other GPU gets access to mapped memory**: a peer that is named is refused with its own
/// reason, and the driver sees no call. Control: the same without a peer.
#[test]
fn a_named_peer_is_refused() {
    let rt = open();
    assert_eq!(
        MappedDeviceMemory::open(&rt, UNIT, &[1]).err(),
        Some(MapRefused::PeersNotOffered)
    );
    assert_eq!(
        MapRefused::PeersNotOffered.to_string(),
        "mapped memory is given to no other GPU"
    );
    assert_eq!(log(), [""; 0]);
    assert!(MappedDeviceMemory::open(&rt, UNIT, &[]).is_ok(), "control");
}

/// **Each wrong call is refused with its own reason before the driver sees it.** Control: the right
/// calls between them.
#[test]
fn each_wrong_call_is_refused_by_name() {
    let (mut rt, mut m) = two_chunks();
    assert_eq!(m.reserve(0), Err(MapRefused::BadLength));
    let past = BASE + 3 * UNIT;
    for at in [0, BASE - UNIT, BASE + 1, past, u64::MAX] {
        assert_eq!(m.map(at, 0), Err(MapRefused::NoPlace), "{at:#x}");
    }
    assert_eq!(m.map(BASE, 2), Err(MapRefused::NoChunk));
    assert_eq!(m.unmap(BASE), Err(MapRefused::NothingMapped));
    assert_eq!(log(), [""; 0]);
    m.map(BASE, 0).unwrap();
    assert_eq!(log().len(), 2);
    assert_eq!(m.map(BASE, 1), Err(MapRefused::PlaceTaken));
    assert_eq!(m.map(BASE + UNIT, 0), Err(MapRefused::ChunkMapped));
    assert_eq!(m.unmap(BASE + UNIT), Err(MapRefused::NothingMapped));
    assert_eq!(status_of(rt.begin_capture()), 0);
    let calls = [
        m.reserve(1).err(),
        m.create().err(),
        m.map(BASE + UNIT, 1).err(),
        m.unmap(BASE).err(),
    ];
    assert_eq!(calls, [Some(MapRefused::Capturing); 4]);
    assert_eq!(log(), [""; 0]);
    assert_eq!(end_ok(&mut rt), 0);
    assert_eq!(
        (m.map(BASE + UNIT, 1), m.unmap(BASE)),
        (Ok(()), Ok(())),
        "control"
    );
}

/// **A call that the driver refuses changes nothing**: its code comes back, and the same call
/// succeeds afterwards. A mapping whose access is refused is undone. If undoing it is refused too,
/// no copy may name the place, and the place and the chunk are not given out again.
#[test]
fn a_call_that_fails_leaves_everything_as_it_was() {
    let refused = Err(MapRefused::Driver(VendorError::of(9)));
    let (rt, mut m) = two_chunks();
    for (call, fails) in [("reserve", 0), ("create", 1), ("map", 2), ("access", 3)] {
        fail(&[call]);
        let got = match fails {
            0 => m.reserve(1).map(|_| ()),
            1 => m.create(),
            _ => m.map(BASE, 0),
        };
        assert_eq!(got, refused, "{call}");
        assert!(
            !rt.covers_device(BASE, 1),
            "{call}: a copy may name the place"
        );
    }
    let tried = [
        "reserve 0x10000 0 0 0",
        "create 0x10000 0 0",
        "map 0x100000 0x10000 0 0xc0 0",
        "map 0x100000 0x10000 0 0xc0 0",
    ];
    let undone = ["access 0x100000 0x10000 [0]", "unmap 0x100000 0x10000"];
    assert_eq!(log(), [&tried[..], &undone[..]].concat());
    fail(&[]);
    assert_eq!(
        (m.map(BASE, 2), m.map(BASE, 0)),
        (Err(MapRefused::NoChunk), Ok(())),
        "no chunk was made, and place and chunk are free"
    );
    fail(&["unmap"]);
    assert_eq!(m.unmap(BASE), refused);
    assert!(rt.covers_device(BASE, UNIT), "it stands there still");
    fail(&[]);
    assert_eq!(m.unmap(BASE), Ok(()));

    fail(&["access", "unmap"]);
    assert_eq!(m.map(BASE, 0), refused);
    fail(&[]);
    assert!(!rt.covers_device(BASE, 1));
    assert_eq!(
        (m.map(BASE, 1), m.map(BASE + UNIT, 0)),
        (Err(MapRefused::PlaceTaken), Err(MapRefused::ChunkMapped))
    );
}

/// Addresses at which no chunk can be mapped, or that end past the last one, are given back at
/// once.
#[test]
fn addresses_that_are_no_good_go_back() {
    let (_rt, mut m) = two_chunks();
    for base in [0, BASE + 1, u64::MAX - UNIT + 1] {
        DRIVER.with_borrow_mut(|d| d.base = Some(base));
        assert_eq!(
            m.reserve(1),
            Err(MapRefused::Driver(VendorError::INVALID_VALUE)),
            "{base:#x}"
        );
        assert_eq!(
            log(),
            [
                "reserve 0x10000 0 0 0".into(),
                format!("addresses {base:#x} 0x10000")
            ]
        );
        assert_eq!(m.map(base, 0), Err(MapRefused::NoPlace));
    }
}

/// **A copy may name mapped chunks and nothing else of a reservation.** It may cross the border of
/// two neighbouring chunks, but not go from one reservation into the next, nor from a buffer into a
/// chunk, even where they touch. A copy that was accepted and waits is refused once its chunk is
/// unmapped; one that lies elsewhere still runs.
#[test]
fn a_copy_names_only_what_is_mapped() {
    let (mut rt, mut m) = two_chunks();
    let other = unsafe { DeviceBuffer::from_raw(&rt, 0x9000 as Handle, 0x1000) };
    let touching = unsafe { DeviceBuffer::from_raw(&rt, (BASE - 0x100) as Handle, 0x100) };
    let ok =
        |rt: &DriverRuntime, at: u64, n: usize| rt.piece(Device(at), Device(0x9000), n).is_ok();
    assert!(!ok(&rt, BASE, 1), "reserved alone");
    m.map(BASE, 0).unwrap();
    let border = BASE + UNIT - 8;
    assert!(ok(&rt, BASE, 0x1000) && ok(&rt, border, 8), "control");
    assert!(!ok(&rt, border, 9), "into a place where nothing stands");
    assert!(!ok(&rt, BASE - 8, 16), "from a buffer into a chunk");
    m.map(BASE + UNIT, 1).unwrap();
    assert!(ok(&rt, border, 16), "across the border of two chunks");
    assert!(rt.covers_device(BASE, 2 * UNIT) && !rt.covers_device(BASE, 2 * UNIT + 1));

    // A second reservation right after the first: its first place touches the third place of the
    // first.
    DRIVER.with_borrow_mut(|d| d.base = Some(BASE + 3 * UNIT));
    let next = m.reserve(1).unwrap();
    assert_eq!((m.create(), m.create()), (Ok(()), Ok(())));
    assert_eq!(
        (m.map(BASE + 2 * UNIT, 2), m.map(next, 3)),
        (Ok(()), Ok(()))
    );
    assert!(
        ok(&rt, next - 8, 8) && ok(&rt, next, 8) && !ok(&rt, next - 8, 16),
        "from one reservation into the next"
    );

    let waits = [
        rt.piece(Device(BASE), Device(0x9000), 8).unwrap(),
        rt.piece(Device(border), Device(0x9000), 16).unwrap(),
    ];
    let elsewhere = [rt
        .piece(Device(BASE + 2 * UNIT), Device(0x9000), 8)
        .unwrap()];
    let buffers = [rt.piece(Device(BASE - 0x100), Device(0x9000), 8).unwrap()];
    assert!(rt.copy_batch(0, &waits).is_ok(), "control");
    drop(touching);
    m.unmap(BASE + UNIT).unwrap();
    assert!(
        rt.copy_batch(0, &waits[..1]).is_ok() && rt.copy_batch(0, &elsewhere).is_ok(),
        "its own chunk stands"
    );
    assert!(
        rt.copy_batch(0, &buffers).is_ok(),
        "a buffer that was only dropped keeps its memory"
    );
    assert_eq!(rt.copy_batch(0, &waits), Err(VendorError::INVALID_VALUE));
    assert_eq!(
        status_of(rt.copy_raw(0, Device(border), Device(0x9000), 16)),
        ERR_INVALID_VALUE
    );
    drop(m);
    assert!(!ok(&rt, BASE, 8), "no copy names memory that was dropped");
    drop(other);
}
