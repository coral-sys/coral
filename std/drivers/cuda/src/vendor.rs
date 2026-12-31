//! The shared GPU backend's vendor traits (`coral_driver_ffi::gpu`), implemented for CUDA.

use coral_driver_ffi::gpu::{
    MatrixLibraryFiles, TensorMapArgs, VendorBlas, VendorGraph, VendorMaps, VendorRuntime,
};
use coral_driver_ffi::{FfiErr, GraphHandle, NodeInfo, DriverRuntime, VendorError};

use crate::{CublasLt, CudaClosure, LiveCudaFfi, TensorMapEncoder};

impl VendorRuntime for LiveCudaFfi {
    const NAME: &'static str = "cuda";
    type Files = std::sync::Arc<CudaClosure>;
    const TENSOR_MAPS: bool = true;
    fn rt(&self) -> &DriverRuntime {
        self
    }
    fn rt_mut(&mut self) -> &mut DriverRuntime {
        self
    }
    fn files_digest(files: &Self::Files) -> [u8; 32] {
        files.digest()
    }
    fn check_later_loads(files: &Self::Files) -> Result<(), FfiErr> {
        files.check_later_loads()
    }
    fn device_name(&self) -> Option<&str> {
        LiveCudaFfi::device_name(self)
    }
    fn target_name(t: [u32; 3]) -> String {
        format!("cuda:sm_{}{}", t[0], t[1])
    }
}

impl VendorGraph for LiveCudaFfi {
    const READS_EVERY_NODE: bool = true;
    fn end_capture(&mut self) -> Result<GraphHandle, VendorError> {
        LiveCudaFfi::end_capture(self)
    }
    fn graph_nodes(&mut self, g: GraphHandle) -> Result<Vec<NodeInfo>, VendorError> {
        LiveCudaFfi::graph_nodes(self, g)
    }
    fn graph_node_params(
        &mut self,
        g: GraphHandle,
        i: u64,
    ) -> Result<(Vec<u32>, Vec<u8>), VendorError> {
        LiveCudaFfi::graph_node_params(self, g, i)
    }
}

impl VendorBlas for LiveCudaFfi {
    type Library = CublasLt;
    fn open_blas(code: MatrixLibraryFiles<'_>) -> Option<Result<CublasLt, FfiErr>> {
        let MatrixLibraryFiles::Bytes { code, sha256 } = code else {
            return None;
        };
        Some(CublasLt::require_pinned(code, &sha256))
    }
}

impl VendorMaps for LiveCudaFfi {
    type Maps = TensorMapEncoder;
    fn open_maps() -> Option<Result<TensorMapEncoder, FfiErr>> {
        Some(TensorMapEncoder::open())
    }
    fn encode_map(maps: &TensorMapEncoder, a: &TensorMapArgs) -> Result<[u8; 128], VendorError> {
        maps.encode_tensor_map_tiled(a)
    }
}
