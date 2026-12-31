//! Graph node kinds and read-back, the same for both vendors: `CUgraphNodeType` and
//! `hipGraphNodeType` share their codes, and the two kernel-node param structs differ only in field
//! order.
use std::ffi::{c_int, c_uint};

use vstd::prelude::*;

/// Graph node type code of a kernel launch (the codes follow `CUgraphNodeType` /
/// `hipGraphNodeType`).
pub const NODE_TYPE_KERNEL: c_int = 0;
/// Graph node type code of a memory copy.
pub const NODE_TYPE_MEMCPY: c_int = 1;
/// Graph node type code of a memory set.
pub const NODE_TYPE_MEMSET: c_int = 2;
/// Graph node type code of an event wait.
pub const NODE_TYPE_WAIT_EVENT: c_int = 6;
/// Graph node type code of an event record.
pub const NODE_TYPE_EVENT_RECORD: c_int = 7;

// What a node and an edge say stands inside `verus!`, since the check of a capture reads it there
// (std/backends/gpu/src/capture/read_back.rs). Nothing is proved of it here.
verus! {

/// Graph node type code of a node that does nothing.
pub const NODE_TYPE_EMPTY: c_int = 5;

/// The kind of a node that a stream capture of this crate can make.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]  // refusal_cover: other
pub enum NodeKind {
    Kernel,
    Memcpy,
    Memset,
    /// An event record or wait node.
    Event,
    /// A node that a recorded vendor-library call added (hipBLASLt or cuBLASLt, captured inside
    /// `run_lib_call`), and what the driver says it is.
    Lib(LibNode),
}

/// **What the driver says of a node that a library call added.** The driver is asked only where the
/// vendor can also give a memset node's size (CUDA).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]  // refusal_cover: other
pub enum LibNode {
    /// A kernel. Its parameters are not read: a cuBLASLt kernel's list is NULL.
    Kernel,
    /// A memory set.
    Memset {
        /// Its first address.
        at: u64,
        /// Its size: rows times elements per row times bytes per element.
        bytes: u64,
        /// Its rows. With more than one, the bytes it sets need not be the contiguous range from
        /// `at` on.
        rows: u64,
    },
    /// A node of any other type, by its code.
    Other(c_int),
    /// Not asked (HIP).
    Unread,
}

/// One graph node, read back. `call` is the ordinal, in its capture, of the recording call that
/// added the node (a kernel launch or a trusted library call, recorded by the runtime when the call
/// ran; `None` for a node no recording call added: an event or copy node); a kernel node always has
/// one. `func` is a kernel node's function handle (`CUfunction` / `hipFunction_t`, as
/// [`crate::DriverRuntime::kernel_launch`] gives per registered kernel), then its grid, block and
/// dynamic shared memory bytes; all 0 for a non-kernel node. No argument slot is read as identity:
/// the arguments are read back separately ([`crate::DriverRuntime::graph_node_params`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct NodeInfo {
    pub kind: NodeKind,
    pub call: Option<u64>,
    pub func: u64,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem: u32,
}

/// What a graph edge orders.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]  // refusal_cover: other
pub enum EdgeType {
    /// A completion dependency: the edge's target starts only after its source completed.
    Plain,
    /// A programmatic (PDL) dependency: the target may start once the source triggers it or starts
    /// its last block (`cudaGridDependencySynchronize` in the target waits for the rest), before
    /// the source completed.
    Programmatic,
}

/// One graph edge, read back: `from` and `to` are indices of the node enumeration
/// [`crate::DriverRuntime::graph_nodes`] uses, and `kind` is what the edge orders.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EdgeInfo {
    /// The source node's index.
    pub from: u64,
    /// The target node's index.
    pub to: u64,
    /// What the edge orders.
    pub kind: EdgeType,
}

} // verus!
/// `CUDA_MEMSET_NODE_PARAMS` (cuda.h), as `cuGraphMemsetNodeGetParams` writes it. This is the first
/// version of the struct, without a context, which the entry point without a version suffix takes:
/// a binding to a later version needs that version's struct.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct MemsetNodeParams {
    /// `dst`: the address that it sets.
    pub dst: u64,
    /// `pitch`: bytes from one row to the next.
    pub pitch: usize,
    /// `value`: what it writes.
    pub value: c_uint,
    /// `elementSize`: bytes of an element.
    pub element: c_uint,
    /// `width`: elements of a row.
    pub width: usize,
    /// `height`: rows.
    pub height: usize,
}

impl MemsetNodeParams {
    /// The bytes that it sets; `None` past 64 bits.
    pub fn bytes(&self) -> Option<u64> {
        let of = |n: usize| u64::try_from(n).ok();
        u64::from(self.element)
            .checked_mul(of(self.width)?)?
            .checked_mul(of(self.height)?)
    }
}

/// A node type code that no capture of this crate makes: a host callback, a child graph, an empty
/// node, or a code this crate does not know (a later vendor release).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct UnknownNodeKind(pub c_int);

impl TryFrom<c_int> for NodeKind {
    type Error = UnknownNodeKind;

    /// Fail closed: only the four kinds a capture makes map to a [`NodeKind`].
    fn try_from(code: c_int) -> Result<Self, UnknownNodeKind> {
        match code {
            NODE_TYPE_KERNEL => Ok(NodeKind::Kernel),
            NODE_TYPE_MEMCPY => Ok(NodeKind::Memcpy),
            NODE_TYPE_MEMSET => Ok(NodeKind::Memset),
            NODE_TYPE_WAIT_EVENT | NODE_TYPE_EVENT_RECORD => Ok(NodeKind::Event),
            _ => Err(UnknownNodeKind(code)),
        }
    }
}

/// `CUgraphEdgeData` (cuda.h): outgoing port, incoming port, dependency type, then 5 reserved bytes
/// the driver zeroes.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct CuGraphEdgeData {
    /// `from_port`: `CU_GRAPH_KERNEL_NODE_PORT_*`.
    pub from_port: u8,
    /// `to_port`: 0 (`CU_GRAPH_KERNEL_NODE_PORT_DEFAULT`) is the only incoming port.
    pub to_port: u8,
    /// `type`: `CU_GRAPH_DEPENDENCY_TYPE_*`.
    pub ty: u8,
    /// `reserved`: zero.
    pub reserved: [u8; 5],
}

impl CuGraphEdgeData {
    /// The kind this edge data names: a default dependency on the default ports is
    /// [`EdgeType::Plain`]; a programmatic dependency out of the programmatic or launch-order port
    /// into the default port is [`EdgeType::Programmatic`]. Anything else (a nonzero reserved byte,
    /// a type, port or pairing this crate does not know, such as one a later driver adds) is
    /// `None`, so it is never read as either kind.
    pub fn kind(&self) -> Option<EdgeType> {
        // Types: 0 `CU_GRAPH_DEPENDENCY_TYPE_DEFAULT`, 1 `..._PROGRAMMATIC`. Ports
        // (`CU_GRAPH_KERNEL_NODE_PORT_*`): 0 `DEFAULT` (the source completed), 1 `PROGRAMMATIC`
        // (every block triggered or exited), 2 `LAUNCH_ORDER` (every block started).
        match (self.reserved, self.to_port, self.ty, self.from_port) {
            ([0, 0, 0, 0, 0], 0, 0, 0) => Some(EdgeType::Plain),
            ([0, 0, 0, 0, 0], 0, 1, 1 | 2) => Some(EdgeType::Programmatic),
            _ => None,
        }
    }
}
