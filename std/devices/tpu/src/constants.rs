//! The constants that the TPU fixes for every plan.
use crate::vendor::ProgramVendor;
use coral_kernel_tpu_declarations::{ChipKind, V5e, V6e};
use coral_kernel_host::contract::{HOST_COPY_DIGEST, HOST_SLICE_DIGEST};
use coral_plan_schema::open::TargetConstants;
use coral_runtime_plugin::plugin::backend::Device;
use coral_runtime_plugin::plugin::eager::EagerBackend;
use coral_runtime_plugin::plugin::host::HOST_READ_DIGEST;
use vstd::prelude::*;

verus! {

/// **The memory of one chip**, in bytes.
pub struct ChipBytes {
    /// What programs may use, as the driver library reports it.
    pub usable: u64,
    /// What a chip keeps free of it beside the arrays that a plan names: the code of the programs,
    /// their inner values, and what the driver library takes. Every application adds it to its own
    /// model's bytes of one chip.
    pub beside_the_plans: u64,
}

/// **A kind of chip with its memory.**
pub trait Machine: ChipKind {
    /// The memory of one chip of a host with 8 of them.
    fn chip_bytes() -> (b: ChipBytes)
        ensures
            b.beside_the_plans <= b.usable <= u64::MAX / CHIPS,
    ;
}

impl Machine for V5e {
    /// Usable: 16,909,332,480, as libtpu 0.0.55 reports it.
    ///
    /// Beside the plans 1 GiB. What was read, and nothing wider: Llama 3.1 8B uncut, one program an
    /// operator, 512 rows: 26 MB of code and 272 MB reserved for inner values on a chip. No other
    /// form of Llama's plans and no other model was read.
    fn chip_bytes() -> ChipBytes {
        ChipBytes { usable: 16_909_332_480, beside_the_plans: 1_073_741_824 }
    }
}

impl Machine for V6e {
    /// Usable: 33,546,039,296, as libtpu 0.0.55 reported it of each of eight chips.
    ///
    /// Beside the plans 1 GiB, **not measured on v6e**: what v5e keeps.
    fn chip_bytes() -> ChipBytes {
        ChipBytes { usable: 33_546_039_296, beside_the_plans: 1_073_741_824 }
    }
}

/// The chips of the host.
pub const CHIPS: u64 = 8;

/// **The TPU's constants**, for a mesh of 8 chips of the kind `K` that `V` opens. The most device
/// memory that the plans may need is what is left on all chips together: a plan counts each value
/// once, and a value that lies whole on every chip takes its bytes 8 times; the shared boot adds up
/// each chip by itself (`check_chips`), in plain code.
pub fn constants_of<V: ProgramVendor, K: Machine>() -> (c: TargetConstants)
    ensures
        c.copy_digest@ == <EagerBackend<V::D> as Device>::copy_code(),
        c.host_copy_digest == HOST_COPY_DIGEST && c.host_slice_digest == HOST_SLICE_DIGEST,
        c.host_read_digest == HOST_READ_DIGEST,
{
    let chip = K::chip_bytes();
    TargetConstants {
        device_kind: K::target().to_owned().concat(":8"),
        backend: K::target().to_owned(),
        first_gpu: 1,
        max_requests: 32,
        device_memory_bytes: CHIPS * chip.usable,
        max_plan_device_bytes: CHIPS * (chip.usable - chip.beside_the_plans),
        copy_digest: <EagerBackend<V::D> as Device>::copy_digest(),
        host_copy_digest: HOST_COPY_DIGEST,
        host_slice_digest: HOST_SLICE_DIGEST,
        host_read_digest: HOST_READ_DIGEST,
    }
}

} // verus!
