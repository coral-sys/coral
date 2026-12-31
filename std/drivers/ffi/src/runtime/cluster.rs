//! **Thread-block clusters** on the shared runtime (assumption `cluster-launch`): a kernel's
//! compile-time cluster requirement, read at registration (`cuFuncGetAttribute`), the shape
//! `DriverRuntime::set_cluster` records for its launches, the launch attributes a launch passes
//! `cuLaunchKernelEx`, and the node read-back check of the shape.
use std::ffi::{c_int, c_uint};

use super::{lock, Handle, KernelHandle, LaunchAttr, NodeAttrFn, DriverRuntime, ATTR_COOPERATIVE};
use crate::VendorError;

/// `CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION` (= `CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_DIMENSION`,
/// cuda.h): three `unsigned` (x, y, z, in blocks) at the start of the value union.
const ATTR_CLUSTER_DIMENSION: c_uint = 4;
/// `CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET` (cuda.h): nonzero when the kernel may launch only
/// with a cluster.
const FUNC_CLUSTER_SIZE_MUST_BE_SET: c_int = 10;
/// `CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH`, then `_HEIGHT` and `_DEPTH` (cuda.h): the
/// compile-time cluster shape (`__cluster_dims__`), 0 when the binary has none.
const FUNC_REQUIRED_CLUSTER_WIDTH: c_int = 11;

/// **The launch attribute for cluster shape `c`**: x and y in the first 8-byte word of the value
/// union, z in the next.
fn cluster_attr(c: [u32; 3]) -> LaunchAttr {
    let value = [
        u64::from(c[0]) | (u64::from(c[1]) << 32),
        u64::from(c[2]),
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    LaunchAttr {
        id: ATTR_CLUSTER_DIMENSION,
        pad: 0,
        value,
    }
}

/// **A kernel binary's compile-time thread-block-cluster requirement**, as the vendor reports it at
/// registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClusterReq {
    /// The `__cluster_dims__` shape the binary was compiled with, x, y and z in blocks; all 0 when
    /// it has none.
    pub dims: [u32; 3],
    /// The binary may launch only with a cluster (`CLUSTER_SIZE_MUST_BE_SET`).
    pub must_set: bool,
}

/// **A registered kernel's clusters**: its compile-time requirement, read at registration (`None`:
/// the vendor has no query), and the thread-block cluster every launch carries
/// (`DriverRuntime::set_cluster`; `None`: no cluster attribute), which every graph node of it must
/// read back with.
#[derive(Clone, Copy)]
pub(super) struct KernelCluster {
    pub(super) req: Option<ClusterReq>,
    pub(super) set: Option<[u32; 3]>,
}

impl KernelCluster {
    /// A kernel just registered with compile-time requirement `req`: no cluster set.
    pub(super) fn registered(req: Option<ClusterReq>) -> KernelCluster {
        KernelCluster { req, set: None }
    }
}

/// **The attributes of a launch**: the cooperative one when `cooperative`, the cluster one when `k`
/// has a cluster, in that order; the count in use.
pub(super) fn launch_attrs(cooperative: bool, k: &KernelCluster) -> ([LaunchAttr; 2], c_uint) {
    let together = || LaunchAttr {
        id: ATTR_COOPERATIVE,
        pad: 0,
        value: [1, 0, 0, 0, 0, 0, 0, 0],
    };
    let mut attrs = [together(), together()];
    let wanted = [cooperative.then(together), k.set.map(cluster_attr)];
    let mut n: usize = 0;
    for a in wanted.into_iter().flatten() {
        attrs[n] = a;
        n += 1;
    }
    (attrs, c_uint::try_from(n).unwrap_or(0))
}

/// **A node carries exactly its kernel's cluster**: a set kernel's node with that shape, any other
/// kernel's node with no cluster (a shape of at most one block), read with the node attribute
/// read-back `get`. A failed read refuses a cluster kernel's node; for any other kernel only the
/// vendor's "not supported" status (a driver with no cluster attribute, so no node of it has a
/// cluster) reads as no cluster, and any other failure refuses the node.
///
/// # Safety
/// `node` is a live kernel node of a graph this runtime holds.
pub(super) unsafe fn node_cluster_ok(
    get: NodeAttrFn,
    node: Handle,
    cluster: Option<[u32; 3]>,
) -> bool {
    let mut c = [0u64; 8];
    // SAFETY: `node` is a live kernel node (the caller's contract); `c` is the vendor's 64-byte value union.
    let read = VendorError::check(unsafe { get(node, ATTR_CLUSTER_DIMENSION, &mut c) });
    let lo32 = |v: u64| u32::try_from(v & 0xffff_ffff).unwrap_or(u32::MAX);
    let shape = [lo32(c[0]), lo32(c[0] >> 32), lo32(c[1])];
    match (cluster, read) {
        (Some(want), Ok(())) => shape == want,
        (Some(_), Err(_)) => false,
        (None, Ok(())) => shape.iter().all(|&a| a <= 1),
        (None, Err(e)) => e == VendorError::NOT_SUPPORTED,
    }
}

impl DriverRuntime {
    /// Loaded function `f`'s compile-time cluster requirement, if the vendor reports it
    /// (`cuFuncGetAttribute`).
    pub(super) fn cluster_req(&self, f: Handle) -> Option<ClusterReq> {
        let get = self.sym.func_get_attribute?;
        let read = |attr: c_int| {
            let mut v: c_int = 0;
            // SAFETY: `f` is a loaded function; one writable `int`.
            (unsafe { get(&mut v, attr, f) } == 0)
                .then(|| u32::try_from(v).ok())
                .flatten()
        };
        let w = read(FUNC_REQUIRED_CLUSTER_WIDTH)?;
        let h = read(FUNC_REQUIRED_CLUSTER_WIDTH + 1)?;
        let d = read(FUNC_REQUIRED_CLUSTER_WIDTH + 2)?;
        let must = read(FUNC_CLUSTER_SIZE_MUST_BE_SET)?;
        Some(ClusterReq {
            dims: [w, h, d],
            must_set: must != 0,
        })
    }

    /// Registered kernel `id`'s compile-time cluster requirement, as read at registration (`None`:
    /// another runtime's kernel, or a vendor without the query, HIP).
    pub fn kernel_cluster_req(&self, id: KernelHandle) -> Option<ClusterReq> {
        lock(&self.kernels)
            .rows
            .get(self.kernel_at(id).ok()?)
            .and_then(|k| k.cluster.req)
    }

    /// **Launch registered kernel `id` with thread-block cluster `dims` from now on** (assumption
    /// `cluster-launch`): every launch, eager or captured, goes through `cuLaunchKernelEx` with the
    /// cluster attribute, and node read-back refuses a node of it without exactly that attribute.
    /// Refused, recording nothing, with [`VendorError::NOT_SUPPORTED`] on a binding without the
    /// attributed launch or the node attribute read-back (HIP), and with
    /// [`VendorError::INVALID_VALUE`] for another runtime's kernel, a cluster already set, a zero
    /// axis, or dims other than a compile-time shape the binary reports.
    pub fn set_cluster(&self, id: KernelHandle, dims: [u32; 3]) -> Result<(), VendorError> {
        if self.sym.launch_ex.is_none() || self.sym.graph_kernel_node_get_attribute.is_none() {
            return Err(VendorError::NOT_SUPPORTED);
        }
        let at = self.kernel_at(id).map_err(|_| VendorError::INVALID_VALUE)?;
        let mut ks = lock(&self.kernels);
        let k = ks.rows.get_mut(at).ok_or(VendorError::INVALID_VALUE)?;
        let fixed = k.cluster.req.map(|r| r.dims).filter(|d| *d != [0; 3]);
        if k.cluster.set.is_some() || dims.contains(&0) || fixed.is_some_and(|d| d != dims) {
            return Err(VendorError::INVALID_VALUE);
        }
        k.cluster.set = Some(dims);
        Ok(())
    }
}
