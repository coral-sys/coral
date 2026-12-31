//! The constants that the H100 fixes for every plan.
use coral_backend_cuda::CudaBackend;
use coral_kernel_host::contract::{HOST_COPY_DIGEST, HOST_SLICE_DIGEST};
use coral_plan_schema::open::TargetConstants;
use coral_runtime_plugin::plugin::backend::Device;
use coral_runtime_plugin::plugin::host::HOST_READ_DIGEST;
use vstd::prelude::*;

verus! {

/// The memory of an H100 as its driver reports it, in bytes: 81,559 MiB.
const DEVICE_MEMORY: u64 = 85_520_809_984;

/// The most device memory that the plans may need, in bytes: the GPU's 81,559 MiB less 2 GiB.
/// Measured on one H100 with driver 580.196.07: the driver keeps 480 MiB of the total; the
/// process's context, cuBLASLt, a step's kernels and two graphs take 551,550,976 bytes; and
/// rounding each of a step's buffers up to 2 MiB costs about 300,000,000 bytes. That is 1.36 GB,
/// and the rest of the 2 GiB is margin.
///
/// For example, two Llama plans that need 16,147,895,300 bytes themselves leave room for 32,055
/// pages of 2 MiB under this limit.
const DEVICE_LIMIT: u64 = 83_373_326_336;

/// **The H100's constants.**
pub fn constants() -> (c: TargetConstants)
    ensures
        c.copy_digest@ == <CudaBackend as Device>::copy_code(),
        c.host_copy_digest == HOST_COPY_DIGEST && c.host_slice_digest == HOST_SLICE_DIGEST,
        c.host_read_digest == HOST_READ_DIGEST,
{
    TargetConstants {
        device_kind: "cuda:sm_90a:32".to_owned(),
        backend: "cuda:sm_90".to_owned(),
        first_gpu: 1,
        max_requests: 32,
        device_memory_bytes: DEVICE_MEMORY,
        max_plan_device_bytes: DEVICE_LIMIT,
        copy_digest: CudaBackend::copy_digest(),
        host_copy_digest: HOST_COPY_DIGEST,
        host_slice_digest: HOST_SLICE_DIGEST,
        host_read_digest: HOST_READ_DIGEST,
    }
}

} // verus!
