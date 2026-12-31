//! **Device memory that is mapped chunk by chunk, on the pretend NVIDIA driver** (`mapped`): the
//! binding's `MappedDeviceMemory` on a driver that has memory, in units of three sizes, and each
//! wrong call that the driver refuses, by its name. Each test has a GPU of its own: what the
//! pretend driver holds is the process's.
#![allow(clippy::unwrap_used, reason = "a test: it fails loudly")]

use coral_driver_ffi::RawAddr::{Device, MappedHost};
use coral_driver_ffi::{
    ChunkAccess, ChunkProperties, ChunkSizes, CoreSyms, Handle, MapRefused, MappedDeviceMemory,
    MappingCalls, MemLocation, DriverRuntime, VendorError,
};
use coral_ffi_fakes::cuda::recording_syms;
use coral_ffi_fakes::faults::{fail, left, Call};
use coral_ffi_fakes::graph::register_params;
use coral_ffi_fakes::mapped::{
    calls, held, refusals, refuse_unmapped_arguments, set_unit, Refusal, JUNK,
};
use coral_ffi_fakes::test_support::set_current_device;

const KIB: usize = 1 << 10;
const MIB: usize = 1 << 20;

fn open(sym: CoreSyms, gpu: i32) -> DriverRuntime {
    // SAFETY: the fakes have the vendor's signatures and write only their out-pointers.
    unsafe { DriverRuntime::new(sym, vec![], gpu) }.unwrap()
}

/// `n` bytes from `at` on, read back over the driver; `None` if the runtime takes no such copy.
fn read(rt: &mut DriverRuntime, at: u64, n: usize) -> Option<Vec<u8>> {
    let slot = rt.host_alloc_mapped(n).unwrap();
    rt.copy_raw(0, MappedHost(slot.dev_addr()), Device(at), n)
        .ok()?;
    Some(slot.to_vec(0, n).unwrap())
}

/// Writes `bytes` at `at`.
fn write(rt: &mut DriverRuntime, at: u64, bytes: &[u8]) {
    let mut slot = rt.host_alloc_mapped(bytes.len()).unwrap();
    slot.write(0, bytes);
    rt.copy_raw(0, Device(at), MappedHost(slot.dev_addr()), bytes.len())
        .unwrap();
}

/// **In units of 64 KiB, 2 MiB and 4 MiB, in chunks of one unit and of three, a chunk keeps its
/// bytes wherever it stands**: written across the border of two, taken away, and read at other
/// places in the other order. A new chunk holds what was there. An unmapped place is read by
/// nobody. At the end the driver has everything back.
#[test]
fn chunks_keep_their_bytes_wherever_they_stand() {
    let units = [(100, 64 * KIB), (101, 2 * MIB), (102, 4 * MIB)];
    for ((gpu, unit), times) in units.into_iter().flat_map(|u| [(u, 1), (u, 3)]) {
        set_unit(gpu, unit, 2 * unit);
        let (bytes, chunk) = ((unit * times) as u64, unit * times);
        let mut rt = open(recording_syms(), gpu);
        let sizes = ChunkSizes {
            unit: unit as u64,
            advised: 2 * unit as u64,
        };
        assert_eq!(MappedDeviceMemory::sizes(&rt), Ok(sizes));
        let mut m = MappedDeviceMemory::open(&rt, bytes, &[]).unwrap();
        let (pages, states) = (m.reserve(4).unwrap(), m.reserve(2).unwrap());
        assert_eq!((m.create(), m.create()), (Ok(()), Ok(())));
        assert_eq!(
            (m.map(pages + bytes, 0), m.map(pages + 2 * bytes, 1)),
            (Ok(()), Ok(()))
        );
        assert_eq!(
            read(&mut rt, pages + bytes, 16),
            Some(vec![JUNK; 16]),
            "nobody set a new chunk to 0"
        );

        let border = pages + 2 * bytes - 4;
        write(&mut rt, border, &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(
            (m.unmap(pages + bytes), m.unmap(pages + 2 * bytes)),
            (Ok(()), Ok(()))
        );
        assert_eq!(read(&mut rt, border, 8), None, "nothing stands there");
        assert_eq!(
            (m.map(states, 1), m.map(states + bytes, 0)),
            (Ok(()), Ok(()))
        );
        assert_eq!(read(&mut rt, states, 4), Some(vec![5, 6, 7, 8]));
        assert_eq!(
            read(&mut rt, states + 2 * bytes - 4, 4),
            Some(vec![1, 2, 3, 4])
        );
        assert_eq!(chunk as u64, m.chunk_bytes());

        assert_eq!(held(gpu), (2, 2, 2));
        drop((m, rt));
        assert_eq!(held(gpu), (0, 0, 0), "everything went back");
        assert_eq!(refusals(gpu), [], "the driver was asked for nothing wrong");
    }
}

/// **A call that the driver fails leaves place and chunk as they were, and the next try is good**:
/// making a chunk (as on a full GPU), mapping it, opening access to it, and unmapping it. After a
/// failed mapping or access nothing stands at the place.
#[test]
fn a_call_that_the_driver_fails_leaves_everything_as_it_was() {
    let gpu = 103;
    let rt = open(recording_syms(), gpu);
    let mut m = MappedDeviceMemory::open(&rt, 2 << 20, &[]).unwrap();
    let at = m.reserve(1).unwrap();
    let failed =
        |r: Result<(), MapRefused>| matches!(r, Err(MapRefused::Driver(e)) if e.code() == 719);
    fail(gpu, Call::ChunkCreate, 0);
    assert!(failed(m.create()) && held(gpu) == (1, 0, 0));
    m.create().unwrap();
    for call in [Call::ChunkMap, Call::ChunkAccess] {
        fail(gpu, call, 0);
        assert!(
            failed(m.map(at, 0)) && held(gpu) == (1, 1, 0) && !rt.covers_device(at, 1),
            "{call:?}"
        );
    }
    m.map(at, 0).unwrap();
    fail(gpu, Call::ChunkUnmap, 0);
    assert!(failed(m.unmap(at)) && held(gpu) == (1, 1, 1) && rt.covers_device(at, 1));
    m.unmap(at).unwrap();
    assert!(left().iter().all(|(g, _)| *g != gpu), "each fault came");
    assert_eq!(refusals(gpu), []);
}

/// **The AMD table offers none of it**, in the words that a start prints.
#[test]
fn the_amd_table_maps_nothing() {
    let rt = open(coral_ffi_fakes::recorder::recording_syms(), 104);
    let why = MappedDeviceMemory::open(&rt, 2 << 20, &[]).err().unwrap();
    assert_eq!(
        (why, why.to_string().as_str()),
        (MapRefused::NotOffered, "this card's driver maps no memory")
    );
}

const LEN: usize = 2 * MIB;

/// Plain memory of GPU `gpu`, and the right of that GPU to use it.
fn asks(gpu: i32) -> (ChunkProperties, ChunkAccess) {
    let location = MemLocation { kind: 1, id: gpu };
    (
        ChunkProperties {
            kind: 1,
            shared_as: 0,
            location,
            unused: [0; 2],
        },
        ChunkAccess { location, flags: 3 },
    )
}

/// A reservation of four places and two chunks of 2 MiB on GPU `gpu`, straight from the driver.
fn from_the_driver(gpu: i32) -> (MappingCalls, u64, [u64; 2]) {
    set_current_device(gpu);
    let (m, p) = (calls(), asks(gpu).0);
    let (mut at, mut chunks) = (0, [0; 2]);
    // SAFETY: every out-pointer is a live local.
    unsafe {
        assert_eq!((m.reserve)(&mut at, 4 * LEN, 0, 0, 0), 0);
        assert!(chunks.iter_mut().all(|c| (m.create)(c, LEN, &p, 0) == 0));
    }
    (m, at, chunks)
}

/// **Each wrong call is refused with its own name, and changes nothing.** They go to the driver
/// past the binding, which would refuse most of them itself. Control: the right calls between them.
#[test]
fn each_wrong_call_to_the_driver_has_a_name() {
    let gpu = 105;
    let (m, at, [a, b]) = from_the_driver(gpu);
    let (plain, open) = asks(gpu);
    let wrong = |status: i32, why: Refusal| assert_eq!((status, refusals(gpu)), (1, vec![why]));
    let place = at + LEN as u64;
    let mut out = 0;
    // SAFETY: every out-pointer is a live local, and the fake refuses what it does not know.
    unsafe {
        for len in [0, LEN / 2, LEN + LEN / 2] {
            wrong((m.create)(&mut out, len, &plain, 0), Refusal::NoMultiple);
            wrong((m.reserve)(&mut out, len, 0, 0, 0), Refusal::NoMultiple);
        }
        wrong((m.map)(at + 4096, LEN, 0, a, 0), Refusal::NoMultiple);
        wrong(
            (m.create)(
                &mut out,
                LEN,
                &ChunkProperties {
                    shared_as: 1,
                    ..plain
                },
                0,
            ),
            Refusal::NotAsked,
        );
        wrong((m.map)(at, LEN, LEN, a, 0), Refusal::NotAsked);
        wrong(
            (m.map)(at + 4 * LEN as u64, LEN, 0, a, 0),
            Refusal::NotReserved,
        );
        wrong((m.map)(at, LEN, 0, 999_999, 0), Refusal::NoChunk);
        wrong((m.unmap)(at, LEN), Refusal::NothingMapped);
        wrong((m.set_access)(at, LEN, &open, 1), Refusal::NothingMapped);

        assert_eq!((m.map)(at, LEN, 0, a, 0), 0);
        wrong((m.set_access)(at, LEN, &open, 0), Refusal::NotAsked);
        assert_eq!((m.set_access)(at, LEN, &open, 1), 0);
        wrong((m.map)(at, LEN, 0, b, 0), Refusal::PlaceTaken);
        wrong((m.map)(place, LEN, 0, a, 0), Refusal::ChunkMapped);
        wrong((m.unmap)(place, LEN), Refusal::NothingMapped);
        wrong((m.unmap)(at, 2 * LEN), Refusal::NothingMapped);
        wrong((m.free_addresses)(at, 4 * LEN), Refusal::StillMapped);
        wrong((m.free_addresses)(at, LEN), Refusal::NotReserved);
        assert_eq!(held(gpu), (1, 2, 1), "a refused call changed something");

        // A chunk that is released where it stands goes with its place.
        assert_eq!(((m.release)(a), held(gpu)), (0, (1, 2, 1)));
        assert_eq!(((m.unmap)(at, LEN), held(gpu)), (0, (1, 1, 0)));
        wrong((m.release)(a), Refusal::NoChunk);
        assert_eq!(
            ((m.release)(b), (m.free_addresses)(at, 4 * LEN), held(gpu)),
            (0, 0, (0, 0, 0))
        );
    }
    assert_eq!(refusals(gpu), []);
}

/// **A copy and a set that touch a place without a chunk are refused by name**, also a place that
/// is mapped and not opened yet, and one behind the border of a chunk. Control: the same inside
/// chunks.
#[test]
fn a_copy_of_an_unmapped_place_is_refused_by_the_driver() {
    let gpu = 106;
    let (m, at, [a, b]) = from_the_driver(gpu);
    let (s, open) = (recording_syms(), asks(gpu).1);
    let copy = s.memcpy;
    let mut host = [7u8; 16];
    let next = at + LEN as u64;
    // SAFETY: `host` has 16 bytes, and the fake looks up every other address before it touches it.
    let mut both = |at: u64| unsafe {
        let up = copy(
            at as Handle,
            host.as_ptr().cast(),
            16,
            1,
            std::ptr::null_mut(),
        );
        (
            up,
            copy(
                host.as_mut_ptr().cast(),
                at as Handle,
                16,
                2,
                std::ptr::null_mut(),
            ),
        )
    };
    let refused = ((1, 1), vec![Refusal::UnmappedCopy; 2]);
    assert_eq!((both(at), refusals(gpu)), refused);
    // SAFETY: a chunk of ours at an empty place, then who may reach it.
    unsafe {
        assert_eq!((m.map)(at, LEN, 0, a, 0), 0);
        assert_eq!(
            (both(at), refusals(gpu)),
            refused,
            "nobody may reach it yet"
        );
        assert_eq!((m.set_access)(at, LEN, &open, 1), 0);
        assert_eq!(
            (both(at), both(next - 16), refusals(gpu)),
            ((0, 0), (0, 0), vec![]),
            "control"
        );
        assert_eq!(
            (both(next - 8), refusals(gpu)),
            refused,
            "over the border into nothing"
        );
        assert_eq!(
            (
                (m.map)(next, LEN, 0, b, 0),
                (m.set_access)(next, LEN, &open, 1)
            ),
            (0, 0)
        );
        assert_eq!(
            (both(next - 8), refusals(gpu)),
            ((0, 0), vec![]),
            "over the border of two chunks"
        );
        assert_eq!(
            (s.memset_async)((next - 8) as Handle, 0, 16, std::ptr::null_mut()),
            0
        );
        assert_eq!(((m.unmap)(next, LEN), both(next)), (0, (1, 1)));
        assert_eq!(
            (s.memset_async)(next as Handle, 0, 16, std::ptr::null_mut()),
            1
        );
        assert_eq!(refusals(gpu), [Refusal::UnmappedCopy; 2]);
    }
}

/// **A launch that is given an address where nothing stands is refused by name on a GPU whose test
/// asks for it**, with the code of a fault. Not without the question: a pool's first place may be
/// empty. Control: a mapped address, and a number that is no address.
#[test]
fn a_launch_with_an_unmapped_address_is_refused_where_asked() {
    let gpu = 107;
    let (m, at, [a, _]) = from_the_driver(gpu);
    let (s, open) = (recording_syms(), asks(gpu).1);
    register_params("mapped_memory_touches", &[8, 4]);
    let (mut module, mut kernel): (Handle, Handle) = (std::ptr::null_mut(), std::ptr::null_mut());
    let null = std::ptr::null_mut();
    // SAFETY: every out-pointer is a live local, and the fake reads no code; the chunk is ours and its place empty.
    unsafe {
        assert_eq!((s.module_load_data)(&mut module, null), 0);
        assert_eq!(
            (s.module_get_function)(&mut kernel, module, c"mapped_memory_touches".as_ptr()),
            0
        );
        assert_eq!(
            ((m.map)(at, LEN, 0, a, 0), (m.set_access)(at, LEN, &open, 1)),
            (0, 0)
        );
    }
    let launch = |mut address: u64| {
        let mut rows = 1u32;
        let mut params: [Handle; 2] = [(&raw mut address).cast(), (&raw mut rows).cast()];
        // SAFETY: the kernel's two parameters, at their sizes.
        unsafe {
            (s.launch_kernel)(
                kernel,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                null,
                params.as_mut_ptr(),
                null.cast(),
            )
        }
    };
    let empty = at + LEN as u64;
    assert_eq!(
        (launch(at), launch(empty), refusals(gpu)),
        (0, 0, vec![]),
        "nobody asked"
    );
    refuse_unmapped_arguments(gpu);
    assert_eq!(
        (launch(at), launch(3), refusals(gpu)),
        (0, 0, vec![]),
        "control"
    );
    assert_eq!(
        (launch(empty), refusals(gpu)),
        (700, vec![Refusal::UnmappedArgument])
    );
}

/// The driver's refusal of a size reaches the caller of the binding by the driver's number, though
/// the binding asks for nothing wrong: here the unit grew after it was asked.
#[test]
fn a_refusal_of_the_driver_comes_back_with_its_number() {
    let gpu = 108;
    set_unit(gpu, 64 * KIB, 64 * KIB);
    let rt = open(recording_syms(), gpu);
    let mut m = MappedDeviceMemory::open(&rt, 64 << 10, &[]).unwrap();
    set_unit(gpu, 2 * MIB, 2 * MIB);
    assert_eq!(
        m.create(),
        Err(MapRefused::Driver(VendorError::INVALID_VALUE))
    );
    assert_eq!(refusals(gpu), [Refusal::NoMultiple]);
}
