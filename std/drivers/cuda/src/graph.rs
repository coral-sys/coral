//! CUDA graphs: end a capture and instantiate it, and read the captured nodes back.
//!
//! Read-back uses only the driver (`cuGraphGetNodes`, `cuGraphNodeGetType`,
//! `cuGraphKernelNodeGetParams_v2`), which returns the `CUfunction` for module kernels and
//! vendor-library kernels alike. The graph's dependency edges come from `cuGraphGetEdges_v2` with
//! an edge-data array, each typed plain or programmatic
//! ([`coral_driver_ffi::DriverRuntime::graph_edges`]). A graph can be read back only until its
//! first launch, which destroys the captured graph and keeps the executable.

use std::ffi::{c_uint, c_void};

pub use coral_driver_ffi::{EdgeInfo, EdgeType, GraphHandle, NodeInfo, NodeKind, UnknownNodeKind};

use super::{LiveCudaFfi, VendorError};

/// Spare bytes after the known fields of the kernel node parameters, for fields that a later driver
/// may append.
const TAIL_BYTES: usize = 48;

/// `CUDA_KERNEL_NODE_PARAMS_v2` (cuda.h): func, gridDim, blockDim, sharedMemBytes, kernelParams,
/// extra, kern, ctx. The tail padding keeps the mirror safe if a later release grows the struct.
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct CudaKernelNodeParams {
    pub(crate) func: *mut c_void,
    pub(crate) grid_dim: [c_uint; 3],
    pub(crate) block_dim: [c_uint; 3],
    pub(crate) shared_mem_bytes: c_uint,
    pub(crate) kernel_params: *mut *mut c_void,
    pub(crate) extra: *mut *mut c_void,
    pub(crate) kern: *mut c_void,
    pub(crate) ctx: *mut c_void,
    _tail: [u8; TAIL_BYTES],
}

impl CudaKernelNodeParams {
    /// All-null, all-zero parameters: the buffer the driver fills when a kernel node's parameters
    /// are read.
    const ZERO: Self = {
        let (n, pp) = (std::ptr::null_mut(), std::ptr::null_mut());
        CudaKernelNodeParams {
            func: n,
            grid_dim: [0; 3],
            block_dim: [0; 3],
            shared_mem_bytes: 0,
            kernel_params: pp,
            extra: pp,
            kern: n,
            ctx: n,
            _tail: [0; TAIL_BYTES],
        }
    };
}

impl LiveCudaFfi {
    /// End the capture and instantiate it with `cudaGraphInstantiate`. The executable lives until
    /// the graph is destroyed or the runtime drops; the captured graph, which read-back needs, at
    /// most until the first launch.
    pub fn end_capture(&mut self) -> Result<GraphHandle, VendorError> {
        let instantiate = self.instantiate;
        // SAFETY: `instantiate` is `cudaGraphInstantiate` (`exec` a one-pointer output, flags 0).
        unsafe {
            self.rt
                .end_capture_with(|exec, graph| instantiate(exec, graph, 0))
        }
    }

    /// Read back all nodes of the captured graph `exec`, in time linear in their number.
    pub fn graph_nodes(&mut self, exec: GraphHandle) -> Result<Vec<NodeInfo>, VendorError> {
        unsafe {
            self.rt.graph_nodes(exec, CudaKernelNodeParams::ZERO, |p| {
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
    /// Every parameter of kernel node `i` of graph `exec`: the sizes of its kernel's parameters,
    /// and each parameter's bytes in the node, one after the other
    /// (`DriverRuntime::graph_node_params`).
    pub fn graph_node_params(
        &mut self,
        exec: GraphHandle,
        i: u64,
    ) -> Result<(Vec<u32>, Vec<u8>), VendorError> {
        unsafe {
            self.rt
                .graph_node_params(exec, i, CudaKernelNodeParams::ZERO, |p| {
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
