//! **A kernel or a graph of another runtime is refused before any vendor call**, also of one on the
//! same device whose tables hold something at the same place. A call that reaches the vendor binds
//! the device first (`set_device`), so the test counts the binds.
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

static BINDS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn set(_: c_int) -> c_int {
    BINDS.fetch_add(1, SeqCst);
    0
}

/// A runtime on device 0 with one kernel, which takes no argument, and one captured graph.
fn open() -> (DriverRuntime, KernelHandle, GraphHandle) {
    let mut rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                set_device: set,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    let code = PinnedBytes::check(b"ptx\0", &sha256(b"ptx\0")).unwrap();
    let k = rt
        .register_pinned(&code, c"k", [1; 3], [1; 3], 0, false)
        .unwrap();
    assert_eq!((status_of(rt.begin_capture()), end_ok(&mut rt)), (0, 0));
    let g = rt.ids_at(0).1;
    (rt, k, g)
}

#[test]
fn another_runtimes_kernel_and_graph_are_refused_before_any_vendor_call() {
    let ((a, ka, ga), (mut b, kb, gb)) = (open(), open());
    assert_eq!(a.device(), b.device(), "one device");
    assert!(ka != kb && ga != gb, "the same places, two runtimes");
    assert!(ka.is_of(a.serial()) && !ka.is_of(b.serial()));

    let before = BINDS.load(SeqCst);
    let params = |_: &()| {
        (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            [0; 3],
            [0; 3],
            0,
        )
    };
    assert_eq!(b.launch(ka).err(), Some(VendorError::NOT_FOUND));
    assert_eq!(
        b.launch_with_args_on(1, ka, &KernelArgs::new(), None).err(),
        Some(VendorError::NOT_FOUND)
    );
    assert_eq!(
        (
            b.kernel_launch(ka),
            b.kernel_param_sizes(ka),
            b.kernel_cluster_req(ka)
        ),
        (None, None, None)
    );
    assert!(b.set_cluster(ka, [1; 3]).is_err());
    let graph_calls = [
        ("graph_launch", status_of(b.graph_launch(ga))),
        ("destroy_graph", status_of(unsafe { b.destroy_graph(ga) })),
        ("graph_edges", status_of(b.graph_edges(ga))),
        (
            "graph_nodes",
            status_of(unsafe { b.graph_nodes(ga, (), params) }),
        ),
        (
            "graph_node_params",
            status_of(unsafe { b.graph_node_params(ga, 0, (), params) }),
        ),
    ];
    for (call, status) in graph_calls {
        assert_eq!(status, ERR_INVALID_VALUE, "{call}");
    }
    assert_eq!(BINDS.load(SeqCst), before, "nothing reached the vendor");

    // Controls: its own, at the same places.
    assert!(b.kernel_launch(kb).is_some() && b.kernel_param_sizes(kb).is_some());
    assert_eq!(
        (status_of(b.graph_edges(gb)), status_of(b.graph_launch(gb))),
        (0, 0)
    );
    assert_eq!(status_of(unsafe { b.destroy_graph(gb) }), 0);
    assert!(BINDS.load(SeqCst) > before);
}
