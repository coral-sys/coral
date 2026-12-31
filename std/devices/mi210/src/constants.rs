//! The constants that the MI210 fixes for every plan.
use coral_backend_hip::HipBackend;
use coral_kernel_host::contract::{HOST_COPY_DIGEST, HOST_SLICE_DIGEST};
use coral_plan_schema::open::TargetConstants;
use coral_runtime_plugin::plugin::backend::{Device};
use coral_runtime_plugin::plugin::host::HOST_READ_DIGEST;
use vstd::prelude::*;

verus! {

/// The memory of an MI210 as its driver reports it, in bytes.
const DEVICE_MEMORY: u64 = 68_702_699_520;

/// The memory of a GPU that is kept for what no plan names, in bytes. Measured with driver 7.2.3
/// and Gemma 3 27B on two GPUs, with 62.00 GB for the plans: in runs of 16 to 30 minutes with 12 to
/// 24 users, a GPU had at most 63,936,569,344 bytes in use. So 1.94 GB went to what no plan names:
/// the process's contexts, the vendor's libraries, the kernels and the captured graphs. The rest,
/// 0.76 GB, is margin: 1.1 % of the GPU's memory.
const BESIDE_THE_PLANS: u64 = 2_702_699_520;

/// The most device memory that the plans may need, in bytes, on a GPU with [`DEVICE_MEMORY`]. On a
/// GPU with less memory than the plans need, the allocation at startup fails.
const DEVICE_LIMIT: u64 = DEVICE_MEMORY - BESIDE_THE_PLANS;

/// **The MI210's constants.**
pub fn constants() -> (c: TargetConstants)
    ensures
        c.copy_digest@ == <HipBackend as Device>::copy_code(),
        c.host_copy_digest == HOST_COPY_DIGEST && c.host_slice_digest == HOST_SLICE_DIGEST,
        c.host_read_digest == HOST_READ_DIGEST,
{
    TargetConstants {
        device_kind: "hip:gfx90a:64".to_owned(),
        backend: "hip:gfx90a".to_owned(),
        first_gpu: 1,
        max_requests: 32,
        device_memory_bytes: DEVICE_MEMORY,
        max_plan_device_bytes: DEVICE_LIMIT,
        copy_digest: HipBackend::copy_digest(),
        host_copy_digest: HOST_COPY_DIGEST,
        host_slice_digest: HOST_SLICE_DIGEST,
        host_read_digest: HOST_READ_DIGEST,
    }
}

} // verus!
