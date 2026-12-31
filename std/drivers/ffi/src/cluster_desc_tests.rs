//! The thread-block-cluster tests of the launch path (assumption `cluster-launch`).

use coral_tcb::digest::sha256;
use super::*;

static CLUSTER_SEEN: Mutex<Vec<(u32, [u64; 2])>> = Mutex::new(Vec::new());
static NODE_CLUSTER: Mutex<[u64; 2]> = Mutex::new([0, 0]);

/// Function 0x20 is kernel "c", compiled with `__cluster_dims__(2, 1, 1)`; any other name is
/// function 0x10, compiled with no cluster shape.
unsafe extern "C" fn get_fn(f: *mut Handle, _: Handle, name: *const c_char) -> c_int {
    let c = unsafe { CStr::from_ptr(name) } == c"c";
    unsafe { *f = if c { 0x20 } else { 0x10 } as Handle };
    0
}

/// `cuFuncGetAttribute`: function 0x20 requires cluster (2, 1, 1); every other attribute reads 0.
unsafe extern "C" fn func_attr(v: *mut c_int, attr: c_int, f: Handle) -> c_int {
    unsafe {
        *v = c_int::from(f as usize == 0x20 && attr == 11) * 2
            + c_int::from(f as usize == 0x20 && attr == 12)
    };
    if f as usize == 0x20 && attr == 13 {
        unsafe { *v = 1 };
    }
    0
}

/// `cuLaunchKernelEx`: records each attribute's id and the first two words of its value.
unsafe extern "C" fn launch_ex(
    c: *const LaunchConfig,
    _: Handle,
    _: *mut Handle,
    _: *mut Handle,
) -> c_int {
    let c = unsafe { &*c };
    for i in 0..c.num_attrs as usize {
        let a = unsafe { &*c.attrs.add(i) };
        CLUSTER_SEEN
            .lock()
            .unwrap()
            .push((a.id, [a.value[0], a.value[1]]));
    }
    0
}

/// Node attribute read-back: the cluster attribute reads [`NODE_CLUSTER`], the cooperative one 0.
unsafe extern "C" fn node_attr(_: Handle, id: c_uint, v: *mut [u64; 8]) -> c_int {
    if id == 4 {
        let c = *NODE_CLUSTER.lock().unwrap();
        unsafe { ((*v)[0], (*v)[1]) = (c[0], c[1]) };
    }
    0
}

unsafe extern "C" fn one_kernel_node(_: Handle, out: *mut Handle, n: *mut usize) -> c_int {
    unsafe {
        if !out.is_null() {
            *out = 0x300 as Handle;
        }
        *n = 1;
    }
    0
}

unsafe extern "C" fn kernel_node_ty(_: Handle, ty: *mut c_int) -> c_int {
    unsafe { *ty = crate::node::NODE_TYPE_KERNEL };
    0
}

/// The cluster value words of shape `c`: x and y in the first, z in the second.
fn shape(c: [u32; 3]) -> [u64; 2] {
    [u64::from(c[0]) | (u64::from(c[1]) << 32), u64::from(c[2])]
}

/// **A cluster kernel** (assumption `cluster-launch`): its compile-time requirement is read at
/// registration; `set_cluster` records a shape that agrees with it (or any shape for a binary with
/// none), and every launch then goes through `cuLaunchKernelEx` with exactly that cluster
/// attribute; node read-back admits its node only with that shape. Negative controls: a binding
/// without the attributed launch refuses a cluster (`NOT_SUPPORTED`); a shape other than the
/// binary's compile-time one, a zero axis and a second set are refused; a cluster kernel's node
/// without its shape is refused at read-back.
#[test]
fn cluster_kernels_launch_and_read_back_with_their_cluster() {
    let code = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    let bare = unsafe { DriverRuntime::new(fake(), vec![], 0) }.unwrap();
    let k0 = bare
        .register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
        .unwrap();
    assert_eq!(
        bare.set_cluster(k0, [2, 1, 1]).err(),
        Some(VendorError::NOT_SUPPORTED),
        "no attributed launch"
    );
    assert_eq!(bare.kernel_cluster_req(k0), None, "no attribute query");

    let mut syms = fake();
    (syms.module_get_function, syms.graph_node_get_type) = (get_fn, kernel_node_ty);
    capture_one_node!(syms);
    syms.launch_ex = Some(launch_ex as LaunchExFn);
    syms.graph_kernel_node_get_attribute = Some(node_attr as NodeAttrFn);
    syms.func_get_attribute = Some(func_attr);
    syms.func_get_param_info = Some(words_4);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let c = rt
        .register_pinned(&code, c"c", [1; 3], [1; 3], 0, false)
        .unwrap();
    let k = rt
        .register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
        .unwrap();
    assert_eq!(
        rt.kernel_cluster_req(c),
        Some(ClusterReq {
            dims: [2, 1, 1],
            must_set: false
        })
    );
    assert_eq!(
        rt.kernel_cluster_req(k),
        Some(ClusterReq {
            dims: [0, 0, 0],
            must_set: false
        })
    );
    assert_eq!(
        rt.set_cluster(c, [1, 1, 2]).err(),
        Some(VendorError::INVALID_VALUE),
        "not the compile-time shape"
    );
    assert_eq!(
        rt.set_cluster(k, [0, 1, 1]).err(),
        Some(VendorError::INVALID_VALUE),
        "a zero axis"
    );
    assert!(rt.set_cluster(c, [2, 1, 1]).is_ok());
    assert_eq!(
        rt.set_cluster(c, [2, 1, 1]).err(),
        Some(VendorError::INVALID_VALUE),
        "set twice"
    );

    let mut args = KernelArgs::new();
    args.push_u64(1).push_u64(2).push_u64(3).push_u64(4);
    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(status_of(rt.launch_with_args(c, &args, Some([4, 1, 1]))), 0);
    assert_eq!(
        *CLUSTER_SEEN.lock().unwrap(),
        vec![(4, shape([2, 1, 1]))],
        "exactly the cluster attribute"
    );
    // The capture holds c's launch only: a recording call must add a node, and k's launch below
    // runs eagerly.
    let exec = unsafe {
        rt.end_capture_with(|e, _| {
            *e = 1 as Handle;
            0
        })
    }
    .unwrap();
    CLUSTER_SEEN.lock().unwrap().clear();
    assert!(
        rt.set_cluster(k, [1, 1, 4]).is_ok(),
        "a runtime cluster on a binary with no compile-time shape"
    );
    assert_eq!(status_of(rt.launch_with_args(k, &args, Some([1, 1, 8]))), 0);
    assert_eq!(*CLUSTER_SEEN.lock().unwrap(), vec![(4, shape([1, 1, 4]))]);
    let mut vals = [7u64; 4];
    let mut table: Vec<Handle> = vals.iter_mut().map(|v| (v as *mut u64).cast()).collect();
    let t = table.as_mut_ptr();
    let mut read = |func: usize, node: [u32; 3]| {
        *NODE_CLUSTER.lock().unwrap() = shape(node);
        status_of(first_node(&mut rt, exec, |_| {
            (t, func as Handle, [1; 3], [1; 3], 0)
        }))
    };
    assert_eq!(
        read(0x20, [2, 1, 1]),
        0,
        "a cluster kernel's node with its shape reads back"
    );
    assert_eq!(
        read(0x20, [1, 1, 1]),
        ERR_INVALID_VALUE,
        "a cluster kernel's node without its shape is refused"
    );
}

/// **No cluster set**: a kernel launches through the plain entry point, and its node reads back
/// with no cluster (a zero or one-block shape), also when the driver reports the cluster attribute
/// not supported. Negative controls: its node with a cluster is refused, and so is its node when
/// the cluster read fails with any other status.
#[test]
fn a_kernel_without_a_cluster_reads_back_only_without_one() {
    static PLAIN: AtomicUsize = AtomicUsize::new(0);
    #[allow(clippy::too_many_arguments, reason = "the vendor's signature")]
    unsafe extern "C" fn plain(
        _: Handle,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: Handle,
        _: *mut Handle,
        _: *mut Handle,
    ) -> c_int {
        PLAIN.fetch_add(1, SeqCst);
        0
    }
    static NODE: Mutex<[u64; 2]> = Mutex::new([0, 0]);
    static CLUSTER_STATUS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
    unsafe extern "C" fn attr(_: Handle, id: c_uint, v: *mut [u64; 8]) -> c_int {
        if id == 4 {
            let c = *NODE.lock().unwrap();
            unsafe { ((*v)[0], (*v)[1]) = (c[0], c[1]) };
            return CLUSTER_STATUS.load(SeqCst);
        }
        0
    }
    let code = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    let mut syms = fake();
    (
        syms.module_get_function,
        syms.graph_node_get_type,
        syms.launch_kernel,
    ) = (get_fn, kernel_node_ty, plain);
    capture_one_node!(syms);
    syms.func_get_param_info = Some(words_4);
    syms.launch_ex = Some(launch_ex as LaunchExFn);
    syms.graph_kernel_node_get_attribute = Some(attr as NodeAttrFn);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let k = rt
        .register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
        .unwrap();
    let mut args = KernelArgs::new();
    args.push_u64(1).push_u64(2).push_u64(3).push_u64(4);
    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(status_of(rt.launch_with_args(k, &args, None)), 0);
    assert_eq!(PLAIN.load(SeqCst), 1, "the plain launch");
    let exec = unsafe {
        rt.end_capture_with(|e, _| {
            *e = 1 as Handle;
            0
        })
    }
    .unwrap();
    let mut vals = [7u64; 4];
    let mut table: Vec<Handle> = vals.iter_mut().map(|v| (v as *mut u64).cast()).collect();
    let t = table.as_mut_ptr();
    let mut read = |node: [u32; 3]| {
        *NODE.lock().unwrap() = shape(node);
        status_of(first_node(&mut rt, exec, |_| {
            (t, 0x10 as Handle, [1; 3], [1; 3], 0)
        }))
    };
    assert_eq!(read([0, 0, 0]), 0);
    assert_eq!(read([1, 1, 1]), 0);
    assert_eq!(
        read([2, 1, 1]),
        ERR_INVALID_VALUE,
        "a node with a cluster its kernel was not set with"
    );
    CLUSTER_STATUS.store(c_int::try_from(ERR_NOT_SUPPORTED).unwrap(), SeqCst);
    assert_eq!(
        read([0, 0, 0]),
        0,
        "a driver without the cluster attribute: no cluster"
    );
    CLUSTER_STATUS.store(700, SeqCst);
    assert_eq!(
        read([0, 0, 0]),
        ERR_INVALID_VALUE,
        "a failed cluster read other than not supported is refused"
    );
}

/// Negative control: a kernel node that no recording launch of this runtime added (here the launch
/// ran outside any capture, so it took no call ordinal) is refused on read-back with
/// `INVALID_VALUE`, whatever its argument words say: a node's identity is the call that added it,
/// never words read from its argument slots.
#[test]
fn an_unattested_kernel_node_is_refused() {
    let code = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    let mut syms = fake();
    (
        syms.module_get_function,
        syms.graph_get_nodes,
        syms.graph_node_get_type,
    ) = (get_fn, one_kernel_node, kernel_node_ty);
    syms.func_get_param_info = Some(words_4);
    syms.launch_ex = Some(launch_ex as LaunchExFn);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let k = rt
        .register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
        .unwrap();
    let mut args = KernelArgs::new();
    args.push_u64(1).push_u64(2).push_u64(3).push_u64(4);
    assert_eq!(status_of(rt.launch_with_args(k, &args, None)), 0);
    let exec = unsafe {
        rt.end_capture_with(|e, _| {
            *e = 1 as Handle;
            0
        })
    }
    .unwrap();
    let mut vals = [1u64, 2, 3, 4];
    let mut table: Vec<Handle> = vals.iter_mut().map(|v| (v as *mut u64).cast()).collect();
    let t = table.as_mut_ptr();
    let r = first_node(&mut rt, exec, |_| (t, 0x10 as Handle, [1; 3], [1; 3], 0));
    assert_eq!(
        r.map(|info| info.call),
        Err(VendorError::INVALID_VALUE),
        "no recording call added this node"
    );
}
