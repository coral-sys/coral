//! Which nodes a recording call added to an open capture (`record_capture_nodes`): a launch of ours
//! is told by its stream's last node, without a question about the graph; a library's call by the
//! graph's list before and behind it.
use super::*;
use std::cell::RefCell;

/// The graph of the capture and what its streams say of it.
#[derive(Default)]
struct Vendor {
    nodes: Vec<usize>,
    /// The nodes that the next call of the main stream, and of the side stream, waits for. No list:
    /// that stream does not capture.
    ends: [Option<Vec<Handle>>; 2],
    /// How often the graph was asked for its nodes or their count.
    asked: usize,
    /// The streams made so far. Each test's own, since tests run side by side.
    streams: usize,
}

thread_local! {
    static VENDOR: RefCell<Vendor> = RefCell::default();
}

unsafe extern "C" fn info(
    stream: Handle,
    st: *mut c_int,
    _: *mut u64,
    g: *mut Handle,
    ends: *mut *const Handle,
    n: *mut usize,
) -> c_int {
    VENDOR.with_borrow(|v| {
        let of = v.ends[usize::from(stream as usize == SIDE)].as_ref();
        unsafe {
            (*st, *g) = (c_int::from(of.is_some()), 0x77 as Handle);
            if let (Some(of), false) = (of, ends.is_null()) {
                (*ends, *n) = (of.as_ptr(), of.len());
            }
        }
    });
    0
}

unsafe extern "C" fn nodes(_: Handle, out: *mut Handle, n: *mut usize) -> c_int {
    VENDOR.with_borrow_mut(|v| unsafe {
        v.asked += 1;
        if !out.is_null() {
            for (i, h) in v.nodes.iter().enumerate() {
                *out.add(i) = *h as Handle;
            }
        }
        *n = v.nodes.len();
    });
    0
}

const SIDE: usize = 0x5;

/// The driver makes the main stream first, then the side stream.
unsafe extern "C" fn stream(out: *mut Handle, _: c_uint) -> c_int {
    VENDOR.with_borrow_mut(|v| {
        unsafe { *out = [0x4, SIDE][v.streams % 2] as Handle };
        v.streams += 1;
    });
    0
}

/// A runtime with an open capture of an empty graph.
fn capturing() -> DriverRuntime {
    VENDOR.set(Vendor {
        ends: [Some(vec![]), None],
        ..Vendor::default()
    });
    let mut syms = fake();
    syms.stream_create_with_flags = stream;
    (syms.stream_get_capture_info, syms.graph_get_nodes) = (info, nodes);
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    assert_eq!(status_of(rt.begin_capture()), 0);
    rt
}

/// One recording call, a launch of ours or a library's, that adds `new` and leaves stream `on`
/// behind `ends`: the nodes that it is told to have added.
fn call(rt: &DriverRuntime, ours: bool, new: &[usize], on: usize, ends: &[usize]) -> Vec<usize> {
    let made = || {
        VENDOR.with_borrow_mut(|v| {
            v.nodes.extend(new);
            v.ends[on] = Some(ends.iter().map(|h| *h as Handle).collect());
        });
        Ok(())
    };
    let (added, _) = rt.record_capture_nodes(ours, made).unwrap();
    added.into_iter().map(|h| h as usize).collect()
}

fn asked() -> usize {
    VENDOR.with_borrow(|v| v.asked)
}

/// A capture of a thousand launches asks nothing of its graph.
#[test]
fn a_launch_asks_nothing_of_the_graph() {
    let rt = capturing();
    for h in 0x100..0x100 + 1000 {
        assert_eq!(call(&rt, true, &[h], 0, &[h]), [h]);
    }
    assert_eq!(asked(), 0);
}

/// The side stream's launches are told by its own last node.
#[test]
fn a_launch_on_the_side_stream_is_told_by_that_stream() {
    let rt = capturing();
    assert_eq!(call(&rt, true, &[0x100], 0, &[0x100]), [0x100]);
    assert_eq!(call(&rt, true, &[0x101], 1, &[0x101]), [0x101]);
    assert_eq!(call(&rt, true, &[0x102], 0, &[0x102]), [0x102]);
    assert_eq!(asked(), 0);
}

/// A library's call of two nodes shows its last one alone at the stream's end: the lists have both.
#[test]
fn a_library_call_is_told_by_the_lists() {
    let rt = capturing();
    assert_eq!(call(&rt, true, &[0x100], 0, &[0x100]), [0x100]);
    assert_eq!(
        call(&rt, false, &[0x101, 0x102], 0, &[0x102]),
        [0x101, 0x102]
    );
}

/// A stream that ends in an old node, in several or in none says nothing of a launch's node: the
/// list does.
#[test]
fn an_end_that_is_not_new_is_not_the_node() {
    let rt = capturing();
    assert_eq!(call(&rt, true, &[0x100], 0, &[0x100]), [0x100]);
    assert_eq!(call(&rt, true, &[0x101], 0, &[0x100]), [0x101]);
    assert_eq!(call(&rt, true, &[0x102], 0, &[0x102, 0x100]), [0x102]);
    assert_eq!(call(&rt, true, &[0x103], 0, &[]), [0x103]);
}

/// A node that stands in the graph and is no recording call's is laid to no call behind it.
#[test]
fn a_strange_node_is_not_the_next_calls() {
    let rt = capturing();
    assert_eq!(call(&rt, true, &[0x100], 0, &[0x100]), [0x100]);
    VENDOR.with_borrow_mut(|v| v.nodes.push(0x666));
    assert_eq!(call(&rt, true, &[0x101], 0, &[0x101]), [0x101]);
    assert_eq!(call(&rt, false, &[0x102], 0, &[0x102]), [0x102]);
}
