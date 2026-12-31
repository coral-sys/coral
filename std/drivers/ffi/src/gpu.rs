//! **What the shared SIMT backend asks of one vendor's driver.** A driver crate implements these
//! traits for its live runtime, and the shared backend names no vendor. A method stands here if the
//! backend asks it of both vendors. What only one vendor has (HIP's pinned closure, CUDA's clusters
//! and driver file) stays in that driver; a form or feature that a driver lacks (tensor maps on
//! HIP) it answers with `None`, which the backend refuses by name.
use vstd::prelude::*;

use crate::blaslt::LtLibrary;
use crate::{FfiErr, GraphHandle, NodeInfo, DriverRuntime, VendorError};

/// The runtime of one open GPU.
pub trait VendorRuntime: Sized + Send + 'static {
    /// The word that starts its refusals' reasons and its target names: `hip`, `cuda`.
    const NAME: &'static str;
    /// The pinned files that its runtime came from, open for the process's life. What a driver
    /// needs to open them is its own (CUDA: a list of driver builds beside the files), so no method
    /// here opens a GPU.
    type Files: Send;
    /// The vendor-neutral runtime that it is built on.
    fn rt(&self) -> &DriverRuntime;
    /// The same runtime, mutable.
    fn rt_mut(&mut self) -> &mut DriverRuntime;
    /// Whether a kernel may take a by-value parameter that holds a tensor map.
    const TENSOR_MAPS: bool;
    /// The digest of the pinned set, for a run's record.
    fn files_digest(files: &Self::Files) -> [u8; 32];
    /// Refuses when a library from outside the pinned files was loaded since they opened.
    fn check_later_loads(files: &Self::Files) -> Result<(), FfiErr>;
    /// The GPU's name as its driver reports it, for a run's record; `None` when it gave none.
    fn device_name(&self) -> Option<&str>;
    /// Device target `[major, minor, stepping]` as the device table spells it.
    fn target_name(t: [u32; 3]) -> String;
}

/// **Chooses the edges of a captured graph that may be removed**, before the graph is made
/// executable. It is given the recording call of each node (`None`: added by none) and the edges,
/// each as source node, target node, and whether it is typed (not [`crate::EdgeType::Plain`]). It
/// returns the indices of the edges that the others imply. The function that the backend passes is
/// proved for the lists that it is given (`std/backends/gpu/src/capture/needless.rs`); that the
/// lists are the graph's is not.
pub type NeedlessEdgeFilter<'a> =
    &'a mut dyn FnMut(&[Option<u64>], &[(usize, usize, bool)]) -> Vec<usize>;

/// Capture and read-back.
pub trait VendorGraph: VendorRuntime {
    /// Whether the read-back says of every node of a library call what it does; if not, such a node
    /// may come back as [`crate::LibNode::Unread`].
    const READS_EVERY_NODE: bool;
    /// Ends the capture and makes the executable.
    fn end_capture(&mut self) -> Result<GraphHandle, VendorError>;
    /// The same, but the vendor may first remove the edges that `needless` names. HIP does, since
    /// there each edge cuts a graph launch into pieces. The default, which CUDA uses, keeps every
    /// edge and does not call `needless`.
    fn end_capture_without(
        &mut self,
        _needless: NeedlessEdgeFilter<'_>,
    ) -> Result<GraphHandle, VendorError> {
        self.end_capture()
    }
    /// Every node, in the vendor's order.
    fn graph_nodes(&mut self, g: GraphHandle) -> Result<Vec<NodeInfo>, VendorError>;
    /// The parameter sizes and bytes of kernel node `i`.
    fn graph_node_params(
        &mut self,
        g: GraphHandle,
        i: u64,
    ) -> Result<(Vec<u32>, Vec<u8>), VendorError>;
}

/// The pinned code of a BLASLt library, as its package pins it.
pub enum MatrixLibraryFiles<'a> {
    /// hipBLASLt: every file of its tree `(path, bytes, SHA-256 pin)`, and the path of its shared
    /// object in the tree.
    Tree {
        /// The tree's files.
        files: &'a [(&'a str, &'a [u8], [u8; 32])],
        /// The shared object's path in the tree.
        so: &'a str,
    },
    /// cuBLASLt: the library's bytes and their SHA-256 pin.
    Bytes {
        /// The bytes.
        code: &'a [u8],
        /// Their pin.
        sha256: [u8; 32],
    },
}

/// The matrix library whose recorded picks a GPU runs, by its handle ([`crate::blaslt::LtHandle`]).
pub trait VendorBlas: VendorRuntime {
    /// The vendor's library.
    type Library: LtLibrary;
    /// Opens the library from pinned code; `None` when `code` is the other vendor's form.
    fn open_blas(code: MatrixLibraryFiles<'_>) -> Option<Result<Self::Library, FfiErr>>;
}

/// **The inputs of one encoding**, as `cuTensorMapEncodeTiled` takes them: `strides[i]` is
/// dimension `i + 1`'s byte stride; `modes` is `[interleave, swizzle, l2, oob]`; entries past the
/// rank are ignored by the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorMapArgs {
    /// `CUtensorMapDataType`.
    pub dtype: u32,
    /// Dimensions, 1 to 5.
    pub rank: u32,
    /// The global address of element 0.
    pub addr: u64,
    /// Elements per dimension.
    pub dims: [u64; 5],
    /// Byte strides of dimensions 1 .. rank.
    pub strides: [u64; 4],
    /// The box, elements per dimension.
    pub box_dims: [u32; 5],
    /// The box traversal's element strides.
    pub elem_strides: [u32; 5],
    /// `CUtensorMapInterleave`, `CUtensorMapSwizzle`, `CUtensorMapL2promotion`,
    /// `CUtensorMapFloatOOBfill`.
    pub modes: [u32; 4],
}

/// The driver's encoder of tensor maps: the 128 bytes by which a GPU's copy unit reads or writes a
/// block of a tensor. A vendor without tensor maps has no value of [`VendorMaps::Maps`].
pub trait VendorMaps: VendorRuntime {
    /// The open encoder. It holds no device and no stream.
    type Maps: Send;
    /// Opens it; `None` for a vendor that has no tensor maps.
    fn open_maps() -> Option<Result<Self::Maps, FfiErr>>;
    /// The driver's bytes for `a`, or its refusal.
    fn encode_map(maps: &Self::Maps, a: &TensorMapArgs) -> Result<[u8; 128], VendorError>;
}

/// The bytes of a group's unique id, for RCCL and NCCL alike.
pub const GROUP_ID_BYTES: usize = 128;

verus! {

/// Which rank of how many a communicator's end is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankOf {
    /// This rank's index, below `nranks`.
    pub rank: u32,
    /// The group size.
    pub nranks: u32,
}

/// **Which collective a raw call runs.**
#[derive(Clone, Copy, PartialEq, Eq, Debug)]  // refusal_cover: other
pub enum CollOp {
    /// `ncclAllReduce` with `ncclSum`.
    AllReduceSum,
    /// `ncclAllGather`.
    AllGather,
    /// `ncclBroadcast` from rank `root`.
    Broadcast {
        /// The rank whose send buffer every rank receives.
        root: u32,
    },
    /// `ncclReduceScatter` with `ncclSum`: `count` is `send`'s elements, one equal block per rank.
    ReduceScatterSum,
    /// One end of a send/receive pair from rank `src` to rank `dst` (`ncclSend` on the sender,
    /// `ncclRecv` on the receiver, each inside `ncclGroupStart`/`ncclGroupEnd`).
    SendRecv {
        /// The sending rank.
        src: u32,
        /// The receiving rank.
        dst: u32,
    },
}

} // verus!
/// One rank's part of one collective: the collective, its device operands and its elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollCall {
    /// The collective.
    pub op: CollOp,
    /// The send operand's device address.
    pub send: u64,
    /// The receive operand's device address.
    pub recv: u64,
    /// Its element count, as the bindings take it per collective.
    pub count: usize,
    /// The library's code of the element type.
    pub dtype: i32,
}

/// **What an open collective library says of itself.** Every launch digest of its collectives and a
/// run's record name it, so it comes from the library's driver, never from a caller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollOpened {
    /// The environment list that the library opened under, to which its driver holds the process
    /// again after each join (`CollEnv::said`).
    pub env: Vec<(String, String)>,
    /// The library's codes of the element types that its binding accepts.
    pub types: Vec<i32>,
    /// Its files in load order, the library and then its tuner plug-in, each with its name and the
    /// SHA-256 of the bytes that were loaded.
    pub files: [(&'static str, [u8; 32]); 2],
}
