//! The call-identity tests of the graph read-back (a captured node is known by the recording call
//! that added it, never by the values in its argument slots), and the refusal of copies while a
//! capture is open.
use super::*;

static ACTIVE: AtomicUsize = AtomicUsize::new(0);
/// The fake vendor's node enumeration of the open (or last) capture's graph; a test edits it to
/// plant a read-back.
static LIST: Mutex<Vec<usize>> = Mutex::new(Vec::new());

unsafe extern "C" fn begin(_: Handle, _: c_int) -> c_int {
    LIST.lock().unwrap().clear();
    ACTIVE.store(1, SeqCst);
    0
}
unsafe extern "C" fn end(_: Handle, g: *mut Handle) -> c_int {
    ACTIVE.store(0, SeqCst);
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
    unsafe { (*st, *g) = (c_int::from(ACTIVE.load(SeqCst) == 1), 0x77 as Handle) };
    0
}
unsafe extern "C" fn nodes(_: Handle, out: *mut Handle, n: *mut usize) -> c_int {
    let list = LIST.lock().unwrap();
    unsafe {
        if !out.is_null() {
            for (i, &h) in list.iter().enumerate() {
                *out.add(i) = h as Handle;
            }
        }
        *n = list.len();
    }
    0
}
/// Every launch adds one node to the graph, at the next free handle.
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
    _: *mut Handle,
    _: *mut Handle,
) -> c_int {
    let mut list = LIST.lock().unwrap();
    let h = 0x100 + list.len();
    list.push(h);
    0
}
unsafe extern "C" fn kernel_ty(_: Handle, ty: *mut c_int) -> c_int {
    unsafe { *ty = crate::node::NODE_TYPE_KERNEL };
    0
}

/// **Two launches alike in every byte read back as two calls**: the same kernel, grid, block and
/// argument bytes, captured twice, read back as calls 0 and 1, so a read-back that swaps the two
/// nodes shows calls 1, 0 for the verified read-back to refuse against its plan (the enumeration's
/// order is the vendor's, so the swap is not refused here). Negative controls: a read-back that
/// drops one of the two nodes, or lists one twice, is refused.
#[test]
fn identical_launches_read_back_as_two_calls_and_a_dropped_or_doubled_node_is_refused() {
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
    syms.func_get_param_info = Some(words_1);
    let ok = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let k = rt
        .register_pinned(&ok, c"k", [1; 3], [1; 3], 0, false)
        .unwrap();
    let mut a = KernelArgs::new();
    a.push_u64(7);
    let read = |_: &()| {
        let table = Box::leak(Box::new([std::ptr::null_mut::<c_void>()]));
        (table.as_mut_ptr(), std::ptr::null_mut(), [1; 3], [1; 3], 0)
    };
    // Capture the two launches, then let `plant` edit the enumeration the read-back sees.
    let mut capture = |plant: fn(&mut Vec<usize>)| {
        assert_eq!(status_of(rt.begin_capture()), 0);
        assert_eq!(status_of(rt.launch_with_args_on(0, k, &a, None)), 0);
        assert_eq!(status_of(rt.launch_with_args_on(0, k, &a, None)), 0);
        let exec = unsafe {
            rt.end_capture_with(|e, _| {
                *e = 1 as Handle;
                0
            })
        }
        .unwrap();
        plant(&mut LIST.lock().unwrap());
        unsafe { rt.graph_nodes(exec, (), read) }
            .map(|ns| ns.iter().map(|n| (n.kind, n.call)).collect::<Vec<_>>())
    };
    let kernel = |c| (NodeKind::Kernel, Some(c));
    assert_eq!(capture(|_| {}), Ok(vec![kernel(0), kernel(1)]));
    assert_eq!(
        capture(|l| l.swap(0, 1)),
        Ok(vec![kernel(1), kernel(0)]),
        "a swap reads back as calls 1, 0"
    );
    assert_eq!(
        capture(|l| l.truncate(1)),
        Err(VendorError::INVALID_VALUE),
        "a dropped node"
    );
    assert_eq!(
        capture(|l| l[1] = l[0]),
        Err(VendorError::INVALID_VALUE),
        "a node listed twice"
    );
}
