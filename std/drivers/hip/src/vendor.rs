//! The traits through which the shared SIMT backend uses a GPU, implemented for HIP.
use coral_driver_ffi::gpu::{
    MatrixLibraryFiles, NeedlessEdgeFilter, TensorMapArgs, VendorBlas, VendorGraph, VendorMaps,
    VendorRuntime,
};
use coral_driver_ffi::{FfiErr, GraphHandle, NodeInfo, DriverRuntime, VendorError};

use crate::hipblaslt::HipblasLt;
use crate::{LiveHipFfi, RocmClosure};

impl VendorRuntime for LiveHipFfi {
    const NAME: &'static str = "hip";
    type Files = std::sync::Arc<RocmClosure>;
    fn rt(&self) -> &DriverRuntime {
        self
    }
    fn rt_mut(&mut self) -> &mut DriverRuntime {
        self
    }
    const TENSOR_MAPS: bool = false;
    fn files_digest(files: &Self::Files) -> [u8; 32] {
        files.digest()
    }
    fn check_later_loads(files: &Self::Files) -> Result<(), FfiErr> {
        files.check_later_loads()
    }
    fn device_name(&self) -> Option<&str> {
        self.rt().device_name()
    }
    fn target_name(t: [u32; 3]) -> String {
        format!("hip:gfx{}{:x}{:x}", t[0], t[1], t[2])
    }
}

impl VendorGraph for LiveHipFfi {
    const READS_EVERY_NODE: bool = false;
    fn end_capture(&mut self) -> Result<GraphHandle, VendorError> {
        LiveHipFfi::end_capture(self)
    }
    fn end_capture_without(
        &mut self,
        needless: NeedlessEdgeFilter<'_>,
    ) -> Result<GraphHandle, VendorError> {
        LiveHipFfi::end_capture_without(self, needless)
    }
    fn graph_nodes(&mut self, g: GraphHandle) -> Result<Vec<NodeInfo>, VendorError> {
        LiveHipFfi::graph_nodes(self, g)
    }
    fn graph_node_params(
        &mut self,
        g: GraphHandle,
        i: u64,
    ) -> Result<(Vec<u32>, Vec<u8>), VendorError> {
        LiveHipFfi::graph_node_params(self, g, i)
    }
}

impl VendorBlas for LiveHipFfi {
    type Library = HipblasLt;
    fn open_blas(code: MatrixLibraryFiles<'_>) -> Option<Result<HipblasLt, FfiErr>> {
        let MatrixLibraryFiles::Tree { files, so } = code else {
            return None;
        };
        Some(HipblasLt::require_pinned(files, so))
    }
}

impl VendorMaps for LiveHipFfi {
    type Maps = std::convert::Infallible;
    fn open_maps() -> Option<Result<Self::Maps, FfiErr>> {
        None
    }
    fn encode_map(maps: &Self::Maps, _: &TensorMapArgs) -> Result<[u8; 128], VendorError> {
        match *maps {}
    }
}
