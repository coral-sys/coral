//! The graph read-back (`DriverRuntime::graph_nodes`, `DriverRuntime::graph_edges`) and the end of
//! a capture (`DriverRuntime::end_capture_with`).
use super::*;

#[test]
fn graph_nodes_queries_vendor_once() {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn get_nodes(_: Handle, out: *mut Handle, n: *mut usize) -> c_int {
        CALLS.fetch_add(1, SeqCst);
        unsafe {
            if out.is_null() {
                *n = 3;
            } else {
                for i in 0..3 {
                    *out.add(i) = (i + 1) as Handle;
                }
                *n = 3;
            }
        }
        0
    }
    unsafe extern "C" fn node_ty(_: Handle, ty: *mut c_int) -> c_int {
        unsafe {
            *ty = 1;
        }
        0
    }
    let mut syms = fake();
    (syms.graph_get_nodes, syms.graph_node_get_type) = (get_nodes, node_ty);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let exec = unsafe {
        rt.end_capture_with(|e, _| {
            *e = 1 as Handle;
            0
        })
    };
    let exec = exec.unwrap();
    CALLS.store(0, SeqCst);
    let nodes = unsafe {
        rt.graph_nodes(exec, (), |_| {
            (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                [0; 3],
                [0; 3],
                0,
            )
        })
    }
    .unwrap();
    assert_eq!((nodes.len(), CALLS.load(SeqCst)), (3, 2));
    assert!(nodes.iter().all(|n| n.kind == NodeKind::Memcpy));
    assert_eq!(status_of(rt.graph_edges(exec)), 0);
    assert_eq!(CALLS.load(SeqCst), 2);
}

/// A graph of three nodes (handles 1, 2, 3) for the edge tests.
unsafe extern "C" fn three_nodes(_: Handle, out: *mut Handle, n: *mut usize) -> c_int {
    unsafe {
        if !out.is_null() {
            for i in 0..3 {
                *out.add(i) = (i + 1) as Handle;
            }
        }
        *n = 3;
    }
    0
}

/// Fill `from` / `to` with `edges` (node handles), or report their count for a null query.
unsafe fn fill_edges(
    edges: &[(usize, usize)],
    from: *mut Handle,
    to: *mut Handle,
    n: *mut usize,
) -> c_int {
    unsafe {
        if !from.is_null() {
            for (i, &(a, b)) in edges.iter().enumerate().take(*n) {
                (*from.add(i), *to.add(i)) = (a as Handle, b as Handle);
            }
        }
        *n = edges.len();
    }
    0
}

fn edges_of(syms: CoreSyms) -> Result<Vec<EdgeInfo>, VendorError> {
    let mut rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                graph_get_nodes: three_nodes,
                ..syms
            },
            vec![],
            0,
        )
    }
    .unwrap();
    let exec = unsafe {
        rt.end_capture_with(|e, _| {
            *e = 1 as Handle;
            0
        })
    }
    .unwrap();
    rt.graph_edges(exec)
}

/// The fork and join 1 -> 2, 1 -> 3, 2 -> 3 (handles) every edge-data fake below reads back.
const FORK: [(usize, usize); 3] = [(1, 2), (1, 3), (2, 3)];

/// Edge data `(from_port, to_port, type, reserved[0])`.
fn edge_data(from_port: u8, to_port: u8, ty: u8, reserved0: u8) -> CuGraphEdgeData {
    CuGraphEdgeData {
        from_port,
        to_port,
        ty,
        reserved: [reserved0, 0, 0, 0, 0],
    }
}

/// A fake `cuGraphGetEdges_v2` reading back [`FORK`] with edge data `data`: the count query passes
/// `from`, `to` and `edgeData` all null, the read all non-null. A call with only one of `from` and
/// `edgeData` null is refused (status 1).
unsafe fn fill_with_data(
    data: &[CuGraphEdgeData; 3],
    from: *mut Handle,
    to: *mut Handle,
    out: *mut c_void,
    n: *mut usize,
) -> c_int {
    if from.is_null() != out.is_null() {
        return 1;
    }
    unsafe {
        if !out.is_null() {
            for (i, d) in data.iter().enumerate().take(*n) {
                *out.cast::<CuGraphEdgeData>().add(i) = *d;
            }
        }
        fill_edges(&FORK, from, to, n)
    }
}

#[test]
fn graph_edges_are_node_indices_of_the_node_enumeration() {
    // Indices are handle - 1. HIP's query has no edge data: every edge reads as plain.
    unsafe extern "C" fn plain(
        _: Handle,
        from: *mut Handle,
        to: *mut Handle,
        n: *mut usize,
    ) -> c_int {
        unsafe { fill_edges(&FORK, from, to, n) }
    }
    unsafe extern "C" fn with_data(
        _: Handle,
        from: *mut Handle,
        to: *mut Handle,
        d: *mut c_void,
        n: *mut usize,
    ) -> c_int {
        unsafe { fill_with_data(&[edge_data(0, 0, 0, 0); 3], from, to, d, n) }
    }
    let e = |from, to| EdgeInfo {
        from,
        to,
        kind: EdgeType::Plain,
    };
    let want = vec![e(0, 1), e(0, 2), e(1, 2)];
    assert_eq!(
        edges_of(CoreSyms {
            graph_get_edges: GetEdges::Plain(plain),
            ..fake()
        }),
        Ok(want.clone())
    );
    assert_eq!(
        edges_of(CoreSyms {
            graph_get_edges: GetEdges::WithData(with_data),
            ..fake()
        }),
        Ok(want)
    );
    assert_eq!(edges_of(fake()), Ok(vec![]));
}

#[test]
fn graph_edges_read_programmatic_edges_from_edge_data() {
    // 1 -> 3 out of the programmatic port, 2 -> 3 out of the launch-order port: both programmatic.
    unsafe extern "C" fn pdl(
        _: Handle,
        from: *mut Handle,
        to: *mut Handle,
        d: *mut c_void,
        n: *mut usize,
    ) -> c_int {
        unsafe {
            fill_with_data(
                &[
                    edge_data(0, 0, 0, 0),
                    edge_data(1, 0, 1, 0),
                    edge_data(2, 0, 1, 0),
                ],
                from,
                to,
                d,
                n,
            )
        }
    }
    let e = |from, to, kind| EdgeInfo { from, to, kind };
    assert_eq!(
        edges_of(CoreSyms {
            graph_get_edges: GetEdges::WithData(pdl),
            ..fake()
        }),
        Ok(vec![
            e(0, 1, EdgeType::Plain),
            e(0, 2, EdgeType::Programmatic),
            e(1, 2, EdgeType::Programmatic)
        ])
    );
}

#[test]
fn edge_data_of_no_known_kind_is_refused() {
    assert_eq!(edge_data(0, 0, 0, 0).kind(), Some(EdgeType::Plain));
    assert_eq!(edge_data(1, 0, 1, 0).kind(), Some(EdgeType::Programmatic));
    assert_eq!(edge_data(2, 0, 1, 0).kind(), Some(EdgeType::Programmatic));
    // A programmatic type out of the default port, a default type out of a programmatic port, a
    // nonzero incoming port, an unknown type or port, and a nonzero reserved byte.
    for d in [
        edge_data(0, 0, 1, 0),
        edge_data(1, 0, 0, 0),
        edge_data(2, 0, 0, 0),
        edge_data(0, 1, 0, 0),
        edge_data(1, 1, 1, 0),
        edge_data(0, 0, 2, 0),
        edge_data(3, 0, 1, 0),
        edge_data(0, 0, 0, 1),
    ] {
        assert_eq!(d.kind(), None, "{d:?}");
    }
    assert_eq!(std::mem::size_of::<CuGraphEdgeData>(), 8);
    // Through the read: one unknown edge refuses the whole read.
    unsafe extern "C" fn odd(
        _: Handle,
        from: *mut Handle,
        to: *mut Handle,
        d: *mut c_void,
        n: *mut usize,
    ) -> c_int {
        unsafe {
            fill_with_data(
                &[
                    edge_data(0, 0, 0, 0),
                    edge_data(0, 0, 1, 0),
                    edge_data(0, 0, 0, 0),
                ],
                from,
                to,
                d,
                n,
            )
        }
    }
    assert_eq!(
        edges_of(CoreSyms {
            graph_get_edges: GetEdges::WithData(odd),
            ..fake()
        }),
        Err(VendorError::INVALID_VALUE)
    );
}

#[test]
fn graph_edges_refuse_unknown_nodes_short_reads_and_vendor_errors() {
    // An edge naming a node outside the enumeration (handle 9) is an error, never dropped.
    unsafe extern "C" fn stray(
        _: Handle,
        from: *mut Handle,
        to: *mut Handle,
        n: *mut usize,
    ) -> c_int {
        unsafe { fill_edges(&[(1, 2), (9, 3)], from, to, n) }
    }
    // The second query returns fewer edges than the count promised.
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn short(
        _: Handle,
        from: *mut Handle,
        to: *mut Handle,
        n: *mut usize,
    ) -> c_int {
        let edges: &[(usize, usize)] = if CALLS.fetch_add(1, SeqCst) == 0 {
            &[(1, 2), (2, 3)]
        } else {
            &[(1, 2)]
        };
        unsafe { fill_edges(edges, from, to, n) }
    }
    // The vendor refuses (as `CUDA_ERROR_LOSSY_QUERY`, 222).
    unsafe extern "C" fn lossy(
        _: Handle,
        _: *mut Handle,
        _: *mut Handle,
        _: *mut c_void,
        _: *mut usize,
    ) -> c_int {
        222
    }
    assert_eq!(
        edges_of(CoreSyms {
            graph_get_edges: GetEdges::Plain(stray),
            ..fake()
        }),
        Err(VendorError::INVALID_VALUE)
    );
    assert_eq!(
        edges_of(CoreSyms {
            graph_get_edges: GetEdges::Plain(short),
            ..fake()
        }),
        Err(VendorError::INVALID_VALUE)
    );
    assert_eq!(
        edges_of(CoreSyms {
            graph_get_edges: GetEdges::WithData(lossy),
            ..fake()
        })
        .map_err(|e| e.code()),
        Err(222)
    );
}

/// **A capture end that succeeds without writing a graph is refused, and the null graph is never
/// instantiated** (nor destroyed); an instantiation that succeeds without writing an executable is
/// refused and its graph destroyed once. Positive control: an end that writes a graph and an
/// instantiation that writes an executable give executable 0.
#[test]
fn end_capture_refuses_a_null_graph_or_executable() {
    static DESTROYED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    unsafe extern "C" fn no_graph(_: Handle, _: *mut Handle) -> c_int {
        0
    }
    unsafe extern "C" fn destroy(g: Handle) -> c_int {
        DESTROYED.lock().unwrap().push(g as usize);
        0
    }
    let instantiated = AtomicUsize::new(0);
    let mut rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                stream_end_capture: no_graph,
                graph_destroy: destroy,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    assert!(rt.begin_capture().is_ok());
    let r = unsafe {
        rt.end_capture_with(|e, _| {
            instantiated.fetch_add(1, SeqCst);
            *e = 1 as Handle;
            0
        })
    };
    assert_eq!(
        r,
        Err(VendorError::INVALID_VALUE),
        "planted control: a null graph is refused"
    );
    assert_eq!(
        instantiated.load(SeqCst),
        0,
        "the null graph is never instantiated"
    );
    assert!(
        DESTROYED.lock().unwrap().is_empty(),
        "the null graph is never destroyed"
    );

    let mut rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                graph_destroy: destroy,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    assert!(rt.begin_capture().is_ok());
    let r = unsafe { rt.end_capture_with(|_, _| 0) };
    assert_eq!(
        r,
        Err(VendorError::INVALID_VALUE),
        "planted control: a null executable is refused"
    );
    assert_eq!(
        DESTROYED.lock().unwrap().clone(),
        vec![0x6700],
        "its graph is destroyed once"
    );

    assert!(rt.begin_capture().is_ok());
    let r = unsafe {
        rt.end_capture_with(|e, g| {
            assert_eq!(g as usize, 0x6700);
            *e = 1 as Handle;
            0
        })
    };
    assert_eq!(
        r,
        Ok(rt.ids_at(0).1),
        "positive control: a graph and an executable are kept"
    );
}

/// Negative control: an end call after which a stream still reports capturing (here the
/// capture-status query says so) is refused, nothing instantiated, and the runtime still counts as
/// capturing, so copies stay refused. Positive control: the next end call, once both streams report
/// idle, closes the capture and instantiates.
#[test]
fn end_capture_refuses_while_a_stream_still_captures() {
    static STILL: AtomicBool = AtomicBool::new(false);
    unsafe extern "C" fn cap_info(
        _: Handle,
        st: *mut c_int,
        _: *mut u64,
        _: *mut Handle,
        _: *mut *const Handle,
        _: *mut usize,
    ) -> c_int {
        unsafe { *st = c_int::from(STILL.load(SeqCst)) };
        0
    }
    let instantiated = AtomicUsize::new(0);
    let mut rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                stream_get_capture_info: cap_info,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    assert!(rt.begin_capture().is_ok());
    STILL.store(true, SeqCst);
    let r = unsafe {
        rt.end_capture_with(|e, _| {
            instantiated.fetch_add(1, SeqCst);
            *e = 1 as Handle;
            0
        })
    };
    assert_eq!(
        r,
        Err(VendorError::INVALID_VALUE),
        "an end that leaves a stream capturing is refused"
    );
    assert_eq!(instantiated.load(SeqCst), 0, "nothing is instantiated");
    assert!(rt.capturing(), "the runtime still counts as capturing");
    STILL.store(false, SeqCst);
    let r = unsafe {
        rt.end_capture_with(|e, _| {
            instantiated.fetch_add(1, SeqCst);
            *e = 1 as Handle;
            0
        })
    };
    assert_eq!(r, Ok(rt.ids_at(0).1));
    assert_eq!(instantiated.load(SeqCst), 1);
    assert!(!rt.capturing());
}
