//! Copies and library products by raw address (`DriverRuntime::copy_raw`,
//! `DriverRuntime::covers_device`, `call_is_live`).
use super::*;
use crate::RawAddr::{Device, MappedHost};

/// A device buffer of `len` bytes at fake address `at` on `rt` (the fake vendor's `free` accepts
/// it).
fn buffer_at(rt: &DriverRuntime, at: usize, len: usize) -> DeviceBuffer {
    // SAFETY: the fake vendor's memory is never touched; its `free` only returns 0.
    unsafe { DeviceBuffer::from_raw(rt, std::ptr::with_exposed_provenance_mut(at), len) }
}

/// A raw-address copy inside live allocations reaches the vendor as `cudaMemcpyAsync` kind 4
/// (`cudaMemcpyDefault`) with both addresses and the length. Negative controls: refused before the
/// vendor call for zero bytes, a null address, a range ending past `u64::MAX`, overlapping ranges,
/// and while a capture is open.
#[test]
fn raw_copies_reach_the_vendor_once_and_refuse_empty_null_overflowing_overlapping_or_capturing() {
    static SEEN: Mutex<Vec<(usize, usize, usize, c_int)>> = Mutex::new(Vec::new());
    unsafe extern "C" fn rec(
        d: Handle,
        s: *const c_void,
        n: usize,
        kind: c_int,
        _: Handle,
    ) -> c_int {
        SEEN.lock().unwrap().push((d as usize, s as usize, n, kind));
        0
    }
    let mut syms = fake();
    syms.memcpy = rec;
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let (_a, _b) = (buffer_at(&rt, 0x2000, 0x100), buffer_at(&rt, 0x3000, 0x100));
    assert_eq!(
        status_of(rt.copy_raw(0, Device(0x2000), Device(0x3000), 32)),
        0
    );
    assert_eq!(
        status_of(rt.copy_raw(0, Device(0x2000), Device(0x2008), 8)),
        0,
        "adjacent ranges"
    );
    assert_eq!(
        *SEEN.lock().unwrap(),
        vec![(0x2000, 0x3000, 32, 4), (0x2000, 0x2008, 8, 4)]
    );
    assert_eq!(
        status_of(rt.copy_raw(0, Device(0x2000), Device(0x3000), 0)),
        ERR_INVALID_VALUE,
        "zero bytes"
    );
    assert_eq!(
        status_of(rt.copy_raw(0, Device(0), Device(0x3000), 8)),
        ERR_INVALID_VALUE,
        "null dst"
    );
    assert_eq!(
        status_of(rt.copy_raw(0, Device(0x2000), Device(0), 8)),
        ERR_INVALID_VALUE,
        "null src"
    );
    assert_eq!(
        status_of(rt.copy_raw(0, Device(u64::MAX - 7), Device(0x3000), 16)),
        ERR_INVALID_VALUE,
        "dst range past u64::MAX"
    );
    assert_eq!(
        status_of(rt.copy_raw(0, Device(0x3000), Device(u64::MAX - 7), 16)),
        ERR_INVALID_VALUE,
        "src range past u64::MAX"
    );
    assert_eq!(
        status_of(rt.copy_raw(0, Device(0x2000), Device(0x2004), 8)),
        ERR_INVALID_VALUE,
        "overlap"
    );
    assert_eq!(
        status_of(rt.copy_raw(0, Device(0x2004), Device(0x2000), 8)),
        ERR_INVALID_VALUE,
        "overlap, reversed"
    );
    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(
        status_of(rt.copy_raw(0, Device(0x2000), Device(0x3000), 8)),
        ERR_INVALID_VALUE,
        "capture open"
    );
    assert_eq!(
        SEEN.lock().unwrap().len(),
        2,
        "no refused copy reached the vendor"
    );
}

/// A raw-address copy names only memory the runtime holds. Negative controls, each refused before
/// the vendor call: an address no allocation of the runtime covers (either side), a range running
/// past its allocation's end, a range spanning two adjacent allocations, another runtime's
/// allocation, and a buffer after its drop. A mapped host allocation's device range is held too,
/// until its drop.
#[test]
fn raw_copies_name_only_live_allocations_of_their_runtime() {
    static SEEN: Mutex<usize> = Mutex::new(0);
    unsafe extern "C" fn rec(_: Handle, _: *const c_void, _: usize, _: c_int, _: Handle) -> c_int {
        *SEEN.lock().unwrap() += 1;
        0
    }
    let mut syms = fake();
    syms.memcpy = rec;
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let other = unsafe { DriverRuntime::new(fake(), vec![], 0) }.unwrap();
    let a = buffer_at(&rt, 0x2000, 0x100);
    let (_b, _c) = (buffer_at(&rt, 0x3000, 0x100), buffer_at(&rt, 0x3100, 0x100));
    let _foreign = buffer_at(&other, 0x5000, 0x100);
    assert_eq!(
        status_of(rt.copy_raw(0, Device(0x2000), Device(0x30f0), 16)),
        0,
        "both ranges end inside their allocations"
    );
    let refused = |rt: &mut DriverRuntime, dst: u64, src: u64, n: usize, why: &str| {
        assert_eq!(
            status_of(rt.copy_raw(0, Device(dst), Device(src), n)),
            ERR_INVALID_VALUE,
            "{why}"
        );
    };
    refused(&mut rt, 0x4000, 0x2000, 8, "dst in no allocation");
    refused(&mut rt, 0x2000, 0x4000, 8, "src in no allocation");
    refused(
        &mut rt,
        0x1ff8,
        0x3000,
        16,
        "dst starting before its allocation",
    );
    refused(
        &mut rt,
        0x20f8,
        0x3000,
        16,
        "dst running past its allocation's end",
    );
    refused(
        &mut rt,
        0x2000,
        0x30f8,
        16,
        "src spanning two adjacent allocations",
    );
    refused(&mut rt, 0x5000, 0x2000, 8, "another runtime's allocation");
    // The check for a collective by raw address (`DriverRuntime::covers_device`), over the same
    // ranges.
    assert!(
        rt.covers_device(0x2000, 0x100) && rt.covers_device(0x20f0, 16),
        "inside one allocation"
    );
    for (at, n) in [
        (0x4000, 8),
        (0x1ff8, 16),
        (0x20f8, 16),
        (0x30f8, 16),
        (0x5000, 8),
        (u64::MAX, 2),
    ] {
        assert!(!rt.covers_device(at, n), "{at:#x}, {n} bytes");
    }
    assert!(rt.covers_device(0, 0), "an operand the call does not touch");
    drop(a);
    assert!(!rt.covers_device(0x2000, 8), "a dropped buffer");
    refused(&mut rt, 0x2000, 0x3000, 8, "a dropped buffer");
    let m = rt.host_alloc_mapped(64).unwrap();
    let dev = m.dev_addr();
    assert_eq!(
        status_of(rt.copy_raw(0, MappedHost(dev), Device(0x3000), 64)),
        0,
        "a mapped allocation's device range"
    );
    // Each side must be of the kind its caller names: both mistakes on both sides, and a library
    // operand in host memory.
    for (d, r, why) in [
        (Device(dev), Device(0x3000), "host memory said to be device"),
        (
            Device(0x3000),
            Device(dev),
            "host memory said to be device, as the source",
        ),
        (
            MappedHost(0x3000),
            MappedHost(dev),
            "device memory said to be host",
        ),
        (
            MappedHost(dev),
            MappedHost(0x3000),
            "device memory said to be host, as the source",
        ),
    ] {
        assert_eq!(
            status_of(rt.copy_raw(0, d, r, 8)),
            ERR_INVALID_VALUE,
            "{why}"
        );
    }
    assert!(
        !rt.covers_device(dev, 8),
        "a collective's or a library call's operand in host memory"
    );
    drop(m);
    assert_eq!(
        status_of(rt.copy_raw(0, MappedHost(dev), Device(0x3000), 8)),
        ERR_INVALID_VALUE,
        "a dropped one"
    );
    assert_eq!(
        *SEEN.lock().unwrap(),
        2,
        "no refused copy reached the vendor"
    );
}

/// A library product by raw address names only memory the runtime holds: `call_is_live`,
/// which both vendor bindings ask before the library call. Negative controls, one at a time: an
/// operand at an address in no allocation, an operand or the workspace reaching one byte past its
/// allocation's end, and a freed buffer.
#[test]
fn a_library_product_names_only_live_allocations_of_its_runtime() {
    let rt = unsafe { DriverRuntime::new(fake(), vec![], 0) }.unwrap();
    // 16 x 16 bf16 matrices, 512 bytes each: A, B and D in allocations of their own, C at D's
    // address (beta 0).
    let m = crate::LibMatrix {
        dtype: 14,
        rows: 16,
        cols: 16,
        ld: 16,
    };
    let call = crate::LibMatmul {
        compute: 68,
        scale: 0,
        trans_a: 1,
        trans_b: 0,
        beta: 0,
        mats: [m; 4],
        addrs: [0x1000, 0x2000, 0x3000, 0x3000],
        batch: crate::LibBatch::ONE,
        algo: [1; 8],
        workspace: 0x4000,
        workspace_len: 64,
    };
    let (a, _b) = (buffer_at(&rt, 0x1000, 512), buffer_at(&rt, 0x2000, 512));
    let (_d, _w) = (buffer_at(&rt, 0x3000, 512), buffer_at(&rt, 0x4000, 64));
    assert!(
        call_is_live(&call, &rt).is_ok(),
        "every span inside its allocation"
    );
    for operand in 0..4 {
        for at in [0x9000, call.addrs[operand] + 1] {
            let mut moved = call;
            moved.addrs[operand] = at;
            assert!(moved.check().is_ok(), "only the live check can refuse it");
            assert!(
                call_is_live(&moved, &rt).is_err(),
                "operand {operand} at {at:#x}"
            );
        }
    }
    let long = crate::LibMatmul {
        workspace_len: 65,
        ..call
    };
    assert!(
        call_is_live(&long, &rt).is_err(),
        "a workspace past its allocation's end"
    );
    let none = crate::LibMatmul {
        workspace: 0,
        workspace_len: 0,
        ..call
    };
    assert!(call_is_live(&none, &rt).is_ok(), "no workspace");
    // Beta 2 is no call of a library, whatever memory it names.
    let odd = crate::LibMatmul { beta: 2, ..call };
    assert!(
        call_is_live(&odd, &rt).is_err(),
        "a call that the check refuses"
    );
    drop(a);
    assert!(call_is_live(&call, &rt).is_err(), "A freed");
}

/// **A list goes to the driver in one call only where its order does not matter**, and else copy by
/// copy, in its order. Negative controls: two copies whose targets share a byte, and one up beside
/// one down.
#[test]
fn a_list_whose_order_matters_goes_copy_by_copy() {
    /// Each call: its first target, and how many copies it has.
    static SEEN: Mutex<Vec<(u64, usize)>> = Mutex::new(Vec::new());
    unsafe extern "C" fn one(d: Handle, _: *const c_void, _: usize, _: c_int, _: Handle) -> c_int {
        SEEN.lock().unwrap().push((d as u64, 1));
        0
    }
    unsafe extern "C" fn many(
        to: *mut Handle,
        _: *mut Handle,
        _: *mut usize,
        count: usize,
        _: *mut crate::CopyAttributes,
        _: *mut usize,
        _: usize,
        _: *mut usize,
        _: Handle,
    ) -> c_int {
        // SAFETY: a list of `count` targets, and no list is empty.
        SEEN.lock().unwrap().push((unsafe { *to } as u64, count));
        0
    }
    let mut syms = fake();
    syms.memcpy = one;
    syms.memcpy_batch = Some(many);
    // SAFETY: the fake vendor's table; device 0.
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let _a = buffer_at(&rt, 0x2000, 0x100);
    let m = rt.host_alloc_mapped(64).unwrap();
    let host = m.dev_addr();
    let up = |at: u64, from: u64| rt.piece(Device(0x2000 + at), MappedHost(host + from), 32);
    let first = up(0, 0).unwrap();
    let apart = [first, up(32, 32).unwrap()];
    let meet = [first, up(31, 32).unwrap()];
    let back = rt.piece(MappedHost(host + 32), Device(0x2040), 32).unwrap();
    for (list, want, why) in [
        (apart, vec![(0x2000, 2)], "control: targets that only touch"),
        (meet, vec![(0x2000, 1), (0x201f, 1)], "a shared byte"),
        (
            [first, back],
            vec![(0x2000, 1), (host + 32, 1)],
            "both ways",
        ),
    ] {
        assert_eq!(status_of(rt.copy_batch(0, &list)), 0, "{why}");
        assert_eq!(std::mem::take(&mut *SEEN.lock().unwrap()), want, "{why}");
    }
}
