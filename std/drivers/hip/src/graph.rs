//! HIP graphs: taking edges out of a captured graph (`take_out`), instantiating it and reading its
//! nodes back.
//!
//! The read-back calls `hipGraphGetNodes` on the template graph (kept alive beside the executable),
//! then `hipGraphNodeGetType` and, for kernel nodes, `hipGraphKernelNodeGetParams`. Which launch a
//! kernel node is comes from the call that recorded it, never from its arguments. The graph's
//! dependency edges come from `hipGraphGetEdges`, which has no edge data, so each reads as a plain
//! edge ([`coral_driver_ffi::DriverRuntime::graph_edges`]).

use std::collections::HashMap;
use std::ffi::{c_int, c_uint, c_void};

use coral_driver_ffi::gpu::NeedlessEdgeFilter;
use coral_driver_ffi::{GetEdges, Handle};
pub use coral_driver_ffi::{EdgeInfo, EdgeType, GraphHandle, NodeInfo, NodeKind, UnknownNodeKind};

use crate::{LiveHipFfi, VendorError};

/// `hipGraphRemoveDependencies(graph, from, to, numDependencies)`.
pub type RemoveDependencies =
    unsafe extern "C" fn(Handle, *const Handle, *const Handle, usize) -> c_int;

/// **Takes the edges that `needless` names out of `graph`**, before it is made executable. `calls`
/// says which recording call each node belongs to. An edge that the vendor lists twice is asked for
/// once.
///
/// Afterwards the edges are read again. The result is an error, and the graph must not be made
/// executable, when they are not exactly the earlier edges without the named ones, when a number
/// names no edge, when a named edge is not between two calls, and when the vendor refuses, since it
/// may have taken out some.
///
/// # Safety
/// `graph` is a live captured graph that no executable was made of; `get` and `remove` are its
/// vendor's.
unsafe fn take_out(
    graph: Handle,
    calls: &HashMap<usize, u64>,
    get: GetEdges,
    remove: RemoveDependencies,
    needless: NeedlessEdgeFilter<'_>,
) -> Result<(), VendorError> {
    let read = || -> Result<Vec<(Handle, Handle, bool)>, VendorError> {
        // SAFETY: the caller's live graph, and its vendor's query.
        let listed = unsafe { get.read(graph) }?.into_iter();
        let mut edges: Vec<_> = listed
            .map(|(from, to, kind)| (from, to, kind != EdgeType::Plain))
            .collect();
        edges.sort_unstable();
        Ok(edges)
    };
    let edges = read()?;
    let mut nodes: Vec<Handle> = edges.iter().flat_map(|&(from, to, _)| [from, to]).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let at = |n: Handle| nodes.partition_point(|&m| m < n);
    let call_of: Vec<Option<u64>> = nodes
        .iter()
        .map(|&n| calls.get(&(n as usize)).copied())
        .collect();
    let numbered: Vec<_> = edges
        .iter()
        .map(|&(from, to, typed)| (at(from), at(to), typed))
        .collect();
    let mut out = needless(&call_of, &numbered);
    out.sort_unstable();
    out.dedup();
    if out.is_empty() {
        return Ok(());
    }
    let call = |x: usize| call_of.get(x).copied().flatten();
    let between = |&(from, to, _): &(usize, usize, bool)| {
        call(from).is_some() && call(to).is_some() && call(from) != call(to)
    };
    if !out.iter().all(|&k| numbered.get(k).is_some_and(between)) {
        return Err(VendorError::INVALID_VALUE);
    }
    let mut named: Vec<(Handle, Handle)> = out
        .iter()
        .filter_map(|&k| edges.get(k))
        .map(|&(from, to, _)| (from, to))
        .collect();
    // `edges` is sorted, so the copies of one edge stand side by side.
    named.dedup();
    let (from, to): (Vec<Handle>, Vec<Handle>) = named.into_iter().unzip();
    // SAFETY: a live graph, and two arrays of `from.len()` nodes of it, which the vendor only reads.
    VendorError::check(unsafe { remove(graph, from.as_ptr(), to.as_ptr(), from.len()) })?;
    let left = edges
        .iter()
        .enumerate()
        .filter(|(k, _)| out.binary_search(k).is_err())
        .map(|(_, edge)| *edge);
    if read()? == left.collect::<Vec<_>>() {
        Ok(())
    } else {
        Err(VendorError::INVALID_VALUE)
    }
}

/// Spare bytes after the known fields of the kernel node parameters: room for fields that a later
/// driver release appends.
const TAIL_BYTES: usize = 64;

/// Mirror of `hipKernelNodeParams` (field order of hip_runtime_api.h). `extra` is never read. The
/// spare bytes at the end keep the mirror safe if a later release appends up to [`TAIL_BYTES`] to
/// the struct.
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct HipKernelNodeParams {
    pub(crate) block_dim: [c_uint; 3],
    pub(crate) extra: *mut *mut c_void,
    pub(crate) func: *mut c_void,
    pub(crate) grid_dim: [c_uint; 3],
    pub(crate) kernel_params: *mut *mut c_void,
    pub(crate) shared_mem_bytes: c_uint,
    _tail: [u8; TAIL_BYTES],
}

impl HipKernelNodeParams {
    /// All-null, all-zero parameters: the buffer that the runtime fills when a kernel node's
    /// parameters are read.
    const ZERO: Self = {
        let (n, pp) = (std::ptr::null_mut(), std::ptr::null_mut());
        HipKernelNodeParams {
            block_dim: [0; 3],
            extra: pp,
            func: n,
            grid_dim: [0; 3],
            kernel_params: pp,
            shared_mem_bytes: 0,
            _tail: [0; TAIL_BYTES],
        }
    };
}

impl LiveHipFfi {
    /// Ends the capture, instantiates it unchanged (`hipGraphInstantiate`) and returns the graph.
    /// The template graph stays alive until the first launch, so [`LiveHipFfi::graph_nodes`] can
    /// read its nodes back.
    pub fn end_capture(&mut self) -> Result<GraphHandle, VendorError> {
        self.end_capture_without(&mut |_, _| Vec::new())
    }

    /// [`LiveHipFfi::end_capture`] without the edges that `needless` names (`take_out`). A graph
    /// whose edges could not be taken out is destroyed, never instantiated.
    pub fn end_capture_without(
        &mut self,
        needless: NeedlessEdgeFilter<'_>,
    ) -> Result<GraphHandle, VendorError> {
        let (instantiate, remove, null) = (self.instantiate, self.remove, std::ptr::null_mut());
        let (edges, calls) = (self.rt.edge_query(), self.rt.captured_calls());
        // SAFETY: `graph` is the live graph of the capture just ended, `edges` and `remove` are this runtime's, and
        // `instantiate` is `hipGraphInstantiate` (`exec` a one-pointer output, no error log).
        unsafe {
            self.rt.end_capture_with(|exec, graph| {
                match take_out(graph, &calls, edges, remove, needless) {
                    Ok(()) => instantiate(exec, graph, null, null.cast(), 0),
                    Err(e) => e.code().cast_signed(),
                }
            })
        }
    }

    /// Reads back all nodes of captured graph `exec_id`, in time linear in their number.
    pub fn graph_nodes(&mut self, exec_id: GraphHandle) -> Result<Vec<NodeInfo>, VendorError> {
        unsafe {
            self.rt
                .graph_nodes(exec_id, HipKernelNodeParams::ZERO, |p| {
                    (
                        p.kernel_params,
                        p.func,
                        p.grid_dim,
                        p.block_dim,
                        p.shared_mem_bytes,
                    )
                })
        }
    }
    /// Every parameter of kernel node `i` of graph `exec_id`: the parameter sizes of its kernel,
    /// and the bytes of each parameter in the node, one after another
    /// (`DriverRuntime::graph_node_params`).
    pub fn graph_node_params(
        &mut self,
        exec_id: GraphHandle,
        i: u64,
    ) -> Result<(Vec<u32>, Vec<u8>), VendorError> {
        unsafe {
            self.rt
                .graph_node_params(exec_id, i, HipKernelNodeParams::ZERO, |p| {
                    (
                        p.kernel_params,
                        p.func,
                        p.grid_dim,
                        p.block_dim,
                        p.shared_mem_bytes,
                    )
                })
        }
    }
}

#[cfg(test)]
#[path = "graph_tests.rs"]
mod tests;
