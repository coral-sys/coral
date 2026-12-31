//! The blob-argument and parameter-size tests of the launch path.

use coral_tcb::digest::sha256;
use super::*;

/// A blob argument: its bytes are copied into a side buffer that the pointer table points at,
/// 128-byte aligned, and its slot is neither a pointer nor an 8-byte slot.
#[test]
fn a_blob_argument_is_copied_to_aligned_memory() {
    let rt = unsafe { DriverRuntime::new(fake(), vec![], 0) }.unwrap();
    let dp = unsafe { DeviceBuffer::from_raw(&rt, 0x1000 as Handle, 64) };
    let bytes: Vec<u8> = (0..200u8).collect();
    let mut a = KernelArgs::new();
    a.push_u64(1).push_blob(&bytes).push_device_ptr(&dp);
    assert_eq!((a.len(), a.masks()), (3, (0b100, 0b101)));
    let t = a.pointer_table();
    assert_eq!(t[1] as usize % 128, 0);
    assert_eq!(
        unsafe { std::slice::from_raw_parts(t[1].cast::<u8>(), 200) },
        &bytes[..]
    );
    let structs: Vec<_> = a.blobs().iter().map(|b| (b.slot(), b.bytes())).collect();
    assert_eq!(structs, [(1, &bytes[..])]);
}

static BLOB_ACTIVE: AtomicUsize = AtomicUsize::new(0);
static BLOB_NODES: AtomicUsize = AtomicUsize::new(0);
static BLOB_NODE_ARG: Mutex<Vec<u8>> = Mutex::new(Vec::new());

/// A blob launch is refused unless it matches the kernel's parameters slot for slot; a captured
/// blob launch reads back only while the node's bytes are the launch's. Negative controls: a kernel
/// for which the vendor reports no parameter, a length mismatch, a word where the kernel takes a
/// struct, one argument too many, no argument at all, and one flipped byte in the node's copy.
#[test]
fn blob_launch_checks_param_size_and_readback_checks_bytes() {
    unsafe extern "C" fn begin(_: Handle, _: c_int) -> c_int {
        BLOB_ACTIVE.store(1, SeqCst);
        0
    }
    unsafe extern "C" fn end(_: Handle, g: *mut Handle) -> c_int {
        BLOB_ACTIVE.store(0, SeqCst);
        unsafe { *g = 0x77 as Handle };
        0
    }
    unsafe extern "C" fn info(
        _: Handle,
        st: *mut c_int,
        _: *mut u64,
        g: *mut Handle,
        _: *mut *const Handle,
        _: *mut usize,
    ) -> c_int {
        unsafe { (*st, *g) = (c_int::from(BLOB_ACTIVE.load(SeqCst) == 1), 0x77 as Handle) };
        0
    }
    unsafe extern "C" fn nodes(_: Handle, out: *mut Handle, n: *mut usize) -> c_int {
        let k = BLOB_NODES.load(SeqCst);
        unsafe {
            if !out.is_null() {
                for i in 0..k {
                    *out.add(i) = (0x100 + i) as Handle;
                }
            }
            *n = k;
        }
        0
    }
    // The vendor copies the 100 argument bytes of slot 0 into the node it adds.
    unsafe extern "C" fn launch(
        _: Handle,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: Handle,
        params: *mut Handle,
        _: *mut Handle,
    ) -> c_int {
        let b = unsafe { std::slice::from_raw_parts((*params).cast::<u8>(), 100) };
        *BLOB_NODE_ARG.lock().unwrap() = b.to_vec();
        BLOB_NODES.fetch_add(1, SeqCst);
        0
    }
    unsafe extern "C" fn kernel_ty(_: Handle, ty: *mut c_int) -> c_int {
        unsafe { *ty = crate::node::NODE_TYPE_KERNEL };
        0
    }
    // One parameter, a 100-byte struct.
    unsafe extern "C" fn size_100(_: Handle, i: usize, off: *mut usize, size: *mut usize) -> c_int {
        if i > 0 {
            return 1;
        }
        unsafe { (*off, *size) = (0, 100) };
        0
    }
    let mut syms = fake();
    (
        syms.stream_begin_capture,
        syms.stream_end_capture,
        syms.stream_get_capture_info,
    ) = (begin, end, info);
    (
        syms.graph_get_nodes,
        syms.graph_node_get_type,
        syms.launch_kernel,
    ) = (nodes, kernel_ty, launch);
    let no_query = syms;
    syms.func_get_param_info = Some(size_100);
    let ok = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    let mut bare = unsafe { DriverRuntime::new(no_query, vec![], 0) }.unwrap();
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let (k0, k) = (
        bare.register_pinned(&ok, c"k", [1; 3], [1; 3], 0, false)
            .unwrap(),
        rt.register_pinned(&ok, c"k", [1; 3], [1; 3], 0, false)
            .unwrap(),
    );
    let bytes: Vec<u8> = (0..100u8).rev().collect();
    let mut a = KernelArgs::new();
    a.push_blob(&bytes);
    let mut short = KernelArgs::new();
    short.push_blob(&bytes[..99]);
    assert_eq!(
        status_of(bare.launch_with_args_on(0, k0, &a, None)),
        ERR_INVALID_VALUE,
        "no size query"
    );
    assert_eq!(
        status_of(rt.launch_with_args_on(0, k, &short, None)),
        ERR_INVALID_VALUE,
        "length mismatch"
    );
    let mut word = KernelArgs::new();
    word.push_u64(7);
    assert_eq!(
        status_of(rt.launch_with_args_on(0, k, &word, None)),
        ERR_INVALID_VALUE,
        "a word for a struct"
    );
    let mut two = KernelArgs::new();
    two.push_blob(&bytes).push_u64(7);
    assert_eq!(
        status_of(rt.launch_with_args_on(0, k, &two, None)),
        ERR_INVALID_VALUE,
        "a parameter too many"
    );
    assert_eq!(
        status_of(rt.launch(k)),
        ERR_INVALID_VALUE,
        "no argument for the struct"
    );
    assert_eq!(
        BLOB_NODES.load(SeqCst),
        0,
        "a refused launch reaches no vendor launch"
    );
    assert_eq!(status_of(rt.begin_capture()), 0);
    // The captured launch is a recording call: its node is recorded with its call ordinal and its
    // blob's digest.
    assert_eq!(status_of(rt.launch_with_args_on(0, k, &a, None)), 0);
    let exec = unsafe {
        rt.end_capture_with(|e, _| {
            *e = 1 as Handle;
            0
        })
    }
    .unwrap();
    let read = |_: &()| {
        let p = BLOB_NODE_ARG.lock().unwrap().as_mut_ptr();
        let table = Box::leak(Box::new([p.cast::<c_void>()]));
        (table.as_mut_ptr(), std::ptr::null_mut(), [1; 3], [1; 3], 0)
    };
    let info = first_node(&mut rt, exec, read).unwrap();
    assert_eq!(
        (info.kind, info.call),
        (NodeKind::Kernel, Some(0)),
        "the capture's first recording call"
    );
    // The node's parameters read back by the kernel's parameter table: the struct's 100 bytes, as
    // the launch packed them.
    assert_eq!(
        unsafe { rt.graph_node_params(exec, 0, (), read) },
        Ok((vec![100], a.param_bytes()))
    );
    BLOB_NODE_ARG.lock().unwrap()[5] ^= 1;
    assert_eq!(
        first_node(&mut rt, exec, read).err(),
        Some(VendorError::INVALID_VALUE)
    );
    let (_, flipped) = unsafe { rt.graph_node_params(exec, 0, (), read) }.unwrap();
    assert_ne!(
        flipped,
        a.param_bytes(),
        "the node's own bytes, for the verified read-back to compare"
    );
}

/// **A node's parameters read back by its kernel's parameter table**
/// (`DriverRuntime::graph_node_params`): each parameter's bytes in the node, in order, at the sizes
/// that the vendor reports. One kernel takes an `i32`, an `f32`, a 2-byte scalar and a `u64`; the
/// other takes a word and a 4-byte parameter. Negative controls: a node whose function no kernel
/// registered is refused at read-back, and a word pushed for the 4-byte parameter is refused at
/// launch (`Registry::may_launch`).
#[test]
fn node_params_read_back_at_the_kernels_table() {
    unsafe extern "C" fn kernel_ty(_: Handle, ty: *mut c_int) -> c_int {
        unsafe { *ty = crate::node::NODE_TYPE_KERNEL };
        0
    }
    unsafe extern "C" fn word_then_i32(
        _: Handle,
        i: usize,
        off: *mut usize,
        size: *mut usize,
    ) -> c_int {
        if i > 1 {
            return 1;
        }
        unsafe { (*off, *size) = (8 * i, if i == 0 { 8 } else { 4 }) };
        0
    }
    let ok = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    let capture = |rt: &mut DriverRuntime, k: KernelHandle, args: &[&KernelArgs]| {
        assert_eq!(status_of(rt.begin_capture()), 0);
        for a in args {
            assert_eq!(status_of(rt.launch_with_args(k, a, None)), 0);
        }
        unsafe {
            rt.end_capture_with(|e, _| {
                *e = 1 as Handle;
                0
            })
        }
        .unwrap()
    };
    // A node whose argument array is `table` and whose function is `func`.
    let node = |table: *mut *mut c_void, func: usize| {
        move |_: &()| (table, func as Handle, [1; 3], [1; 3], 0)
    };
    unsafe extern "C" fn four_small(
        _: Handle,
        i: usize,
        off: *mut usize,
        size: *mut usize,
    ) -> c_int {
        let sizes = [4, 4, 2, 8];
        if i >= sizes.len() {
            return 1;
        }
        unsafe { (*off, *size) = (sizes[..i].iter().sum(), sizes[i]) };
        0
    }
    let mut syms = fake();
    syms.graph_node_get_type = kernel_ty;
    syms.func_get_param_info = Some(four_small);
    capture_one_node!(syms);

    // Parameters of 4, 4, 2 and 8 bytes.
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let k = rt
        .register_pinned(&ok, c"k", [1; 3], [1; 3], 0, false)
        .unwrap();
    let mut a = KernelArgs::new();
    a.push_i32(-3).push_f32(0.5).push(0x0807, 2).push_u64(9);
    let exec = capture(&mut rt, k, &[&a]);
    let mut table = a.pointer_table();
    let read = node(table.as_mut_ptr(), 0);
    assert_eq!(a.sizes(), &[4, 4, 2, 8]);
    assert_eq!(
        unsafe { rt.graph_node_params(exec, 0, (), read) },
        Ok((a.sizes().to_vec(), a.param_bytes()))
    );
    let foreign = node(table.as_mut_ptr(), 0x5);
    assert_eq!(
        unsafe { rt.graph_node_params(exec, 0, (), foreign) }.err(),
        Some(VendorError::INVALID_VALUE)
    );

    // A word and a 4-byte parameter. A word pushed for the 4-byte parameter is refused at launch.
    syms.func_get_param_info = Some(word_then_i32);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let k = rt
        .register_pinned(&ok, c"k", [1; 3], [1; 3], 0, false)
        .unwrap();
    let mut wide = KernelArgs::new();
    wide.push_u64(1).push_u64(0x1_0000_0002);
    assert_eq!(
        status_of(rt.launch_with_args(k, &wide, None)),
        ERR_INVALID_VALUE,
        "a word for a 4-byte parameter"
    );
    let mut w = KernelArgs::new();
    w.push_u64(1).push_i32(2);
    let exec = capture(&mut rt, k, &[&w]);
    let mut table = w.pointer_table();
    let want = (vec![8, 4], vec![1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0]);
    assert_eq!(
        unsafe { rt.graph_node_params(exec, 0, (), node(table.as_mut_ptr(), 0)) },
        Ok(want)
    );
}

/// Every launch gives exactly its kernel's parameter count when the vendor reports sizes. Negative
/// controls: one argument too few and one too many on a kernel of one word and one 4-byte
/// parameter.
#[test]
fn launches_give_exactly_the_kernels_parameters() {
    unsafe extern "C" fn two_words(
        _: Handle,
        i: usize,
        off: *mut usize,
        size: *mut usize,
    ) -> c_int {
        if i > 1 {
            return 1;
        }
        unsafe { (*off, *size) = (8 * i, if i == 0 { 8 } else { 4 }) };
        0
    }
    let mut syms = fake();
    syms.func_get_param_info = Some(two_words);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let ok = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    let k = rt
        .register_pinned(&ok, c"k", [1; 3], [1; 3], 0, false)
        .unwrap();
    let mut a = KernelArgs::new();
    a.push_u64(1);
    assert_eq!(
        status_of(rt.launch_with_args(k, &a, None)),
        ERR_INVALID_VALUE,
        "one argument too few"
    );
    a.push_i32(2);
    assert_eq!(status_of(rt.launch_with_args(k, &a, None)), 0);
    a.push_i32(3);
    assert_eq!(
        status_of(rt.launch_with_args(k, &a, None)),
        ERR_INVALID_VALUE,
        "one argument too many"
    );
}
