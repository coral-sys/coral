//! **The serving root of a dense language model on a mesh of TPU chips**, for plain Rust to call.
//! It is the root of v5e chips, [`MeshV5e`] with [`open_v5e`]; that of v6e chips is a crate of its
//! own, `coral-shared-tpu-v6e`. The mesh is one device with one memory: a compiled program runs
//! on all its chips, and a plan names no chip. The root only chooses the target, the plugin library
//! and the pins. Every call goes to coral-runtime-serving, which says what it does, and ensures the
//! same of the session that it wraps, under one name (`<call>_says`).
//!
//! What opens the chips is `coral-device-tpu-vendor`'s, checked over the driver of the plugin
//! (`std/backends/pjrt`) and the backend of compiled programs (`std/backends/compiled`). A plan
//! whose programs cut a value over the chips inside themselves is refused.
#![forbid(unsafe_code)]
#![deny(exported_private_dependencies)]

use coral_decode_rules::token::sample_one::SampleOne;
use coral_format_tensor::lists::DenseCodecs;
use coral_kernel_host::weights::{weight_kernels, WeightKernels};
use coral_rewrite_dense::partition::laws::PartitionLaws;
use coral_op_dense::operators::{DenseOperators, DensePositions};
use coral_device_tpu::pins::{MeshPins, LIBTPU};
// The mesh's own programs: startup takes only their word for a plan's contracts.
use coral_device_tpu::TpuKernels as Kernels;
use coral_device_tpu::{MeshTarget, V5e};
use coral_format_tensor::safetensors::Safetensors;
use coral_plan_dataflow::kept_states::KeptStates;
use coral_plan_dataflow::kept_values::KeptValues;
use coral_plan_dataflow::std_stores::{KeptBufferParts, KeptPages, KeptPicks};
use coral_plan_schema::open::{OpenConfig, SessionConfig, TargetConstants};
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_plan_schema::program::ProgramWire;
use coral_device_tpu_vendor::TpuVendor;
use coral_runtime_serving::{
    Cons, LibraryOf, RootPicks, ServingSession, MultiGpuLimits, TargetNotOpened, TensorCodec,
    WordKindData,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::{spec_file_digest, spec_sha256};

pub use coral_runtime_root_session::{
    LmPendingAdmission, LmClosed, LmIntake, LmNotOpened, LmNotStarted, LmRunningSession,
    LmActiveRequests, LmSeen, LmSession, LmStream,
};
#[cfg(verus_keep_ghost)]
pub use coral_runtime_root_session::{ended, started};

verus! {

/// **What a session on more than one device may do.** The mesh is one device, so no session of this
/// root has several: one submission in flight, and no input token taken on the device, are the
/// least that startup can be told.
pub const SEVERAL_DEPTH: usize = 1;

/// Whether a step on more than one device may take its input token there: no.
pub const SEVERAL_FEED: bool = false;

/// What the device holds of a load in the host's memory, by its own word, for a start to compare
/// with what the host has: the most bytes of long copies that are on their way at once, one copy
/// more.
pub const HOLDS_ON_THE_WAY: u64 = coral_device_tpu_vendor::HOST_HOLDS.weights;

/// A copy of a weight with fewer bytes stays on the host for as long as the server runs.
pub const HOLDS_BELOW: u64 = coral_device_tpu_vendor::HOST_HOLDS.keeps_below;

/// The most bytes of empty stores that are on their way at once, behind the last weight.
pub const HOLDS_ZEROS: u64 = coral_device_tpu_vendor::HOST_HOLDS.zeros;

/// The sizes of the prefix cache: by the smallest store that keeps all of a request's pages.
fn cache_of(c: &SessionConfig) -> Option<RadixConfig> {
    // No `?`: what vstd specifies of its trait has an `unwind` clause, which `check-api-safety`
    // refuses.
    let cells = match coral_runtime_serving::page_sizes(c) {
        Some((_, cells)) => cells,
        None => return None,
    };
    RadixConfig::of_tokens(cells)
}

/// **What this root picks for v5e chips.** A value holds the mesh with its pins. Only this crate
/// can make one, in [`open_v5e`].
pub struct MeshV5e {
    /// The mesh, with its pins.
    target: MeshTarget<TpuVendor<V5e>, V5e>,
    /// What the load takes of the host's memory at once.
    takes: Option<u64>,
}

impl RootPicks for MeshV5e {
    type Target = MeshTarget<TpuVendor<V5e>, V5e>;

    type Operators = DenseOperators;

    type Laws = PartitionLaws<DensePositions>;

    type Codecs = DenseCodecs;

    /// The token rule. Its words, which come with the plans, say how many steps a record (a
    /// submitted batch) adds to a request: one, or the last token and as many draft tokens as they
    /// name.
    type Rule = SampleOne<DenseOperators, DensePositions>;

    type Stores = Cons<
        KeptPages,
        Cons<KeptBufferParts, Cons<KeptPicks, Cons<KeptValues, Cons<KeptStates, ()>>>>,
    >;

    type DeviceKernels = Kernels<V5e>;

    type Format = Safetensors;

    type Kernel = WeightKernels;

    type Cache = RadixCache;

    fn cache(c: &SessionConfig) -> Option<RadixConfig> {
        cache_of(c)
    }

    open spec fn row_format() -> TensorCodec {
        TensorCodec::Int(WordKindData::U32)
    }

    fn row_codec() -> TensorCodec {
        TensorCodec::Int(WordKindData::U32)
    }

    open spec fn several() -> MultiGpuLimits {
        MultiGpuLimits { depth: SEVERAL_DEPTH, feed: SEVERAL_FEED }
    }

    fn several_rule() -> MultiGpuLimits {
        MultiGpuLimits { depth: SEVERAL_DEPTH, feed: SEVERAL_FEED }
    }

    closed spec fn target(&self) -> MeshTarget<TpuVendor<V5e>, V5e> {
        self.target
    }

    fn open(self, c: OpenConfig) -> Result<
        ServingSession<LibraryOf<Self>, Self::Rule, Self::Format, Self::Target, Self::Kernel>,
        TargetNotOpened,
    > {
        ServingSession::open_with::<_, _>(c, self.takes, self.target, weight_kernels())
    }
}

/// What a server prints about the operators that the library's laws add to a plan.
pub const fn operator_descriptions() -> &'static [(&'static str, &'static str)] {
    coral_rewrite_dense::partition::laws::operator_descriptions()
}

/// **The pin of the driver library that the mesh opens with**: the SHA-256 of its list, which has
/// the path and the SHA-256 of the one file.
pub fn runtime() -> (r: [u8; 32])
    ensures
        r == LIBTPU,
{
    LIBTPU
}

/// **The SHA-256 digest of `bytes`.**
pub fn sha256(bytes: &[u8]) -> (d: [u8; 32])
    ensures
        d@ == spec_sha256(bytes@),
{
    coral_runtime_serving::sha256(bytes)
}

/// Whether the sums were compiled for processors with AVX2, and run on no other.
pub fn built_for_avx2() -> bool {
    coral_runtime_serving::built_for_avx2()
}

/// **The digest that a checkpoint's file is pinned by**: the SHA-256 of its pieces' SHA-256s.
pub fn file_digest(bytes: &[u8]) -> (d: [u8; 32])
    ensures
        d@ == spec_file_digest(bytes@),
{
    coral_runtime_serving::file_digest(bytes)
}

/// The constants that a plan for v5e chips names.
pub fn constants_v5e() -> TargetConstants {
    coral_device_tpu::constants_of::<TpuVendor<V5e>, V5e>()
}

/// **Whether this process may open so many devices**, asked before anything is opened or read: the
/// mesh is one.
pub fn look_first(devices: u32) -> Result<(), String> {
    coral_device_tpu::look_first(devices)
}

/// What the program whose text has the digest `text` takes and gives, and on which chips, as the
/// opener reads it: from this a start adds up each chip. `None`: the vendor's table has no such
/// program.
pub fn program_data(text: &[u8; 32]) -> Option<ProgramWire> {
    coral_device_tpu_vendor::program_data(text)
}

/// Whether a step has passed its time limit: a server's health says so.
pub fn a_step_is_late() -> bool {
    coral_device_tpu_vendor::a_step_is_late()
}

/// **Opens the mesh of v5e chips for `c`, in one call**, with the pinned driver library of this
/// card and the programs whose manifests have the digest `kernel_manifests`: that is the pin of one
/// model's programs, a constant of its application, and what a session is said to have opened names
/// it. Nothing in `c` changes a pin, and no caller chooses another library. Programs that were
/// compiled for another kind of chip are refused, and so is a machine with other chips. `takes`:
/// what the load takes of the host's memory at once ([`HOLDS_ON_THE_WAY`]), compared with what the
/// host has; without it the load plan's own sum is. **Nothing that is promised below rests on it**:
/// a number that is too small lets a start fail while it loads, one that is too large refuses a
/// start that would do. A refusal says whether the mesh, if it was open, came to rest.
pub fn open_v5e(kernel_manifests: [u8; 32], c: OpenConfig, takes: Option<u64>) -> (r: Result<
    LmSession<MeshV5e>,
    LmNotOpened,
>)
    ensures
        r matches Ok(s) ==> s.whole() && s.opened_for(c) && s.target().pins() == (MeshPins {
            runtime: LIBTPU,
            kernel_manifests,
        }),
{
    let pins = MeshPins { runtime: LIBTPU, kernel_manifests };
    LmSession::open(MeshV5e { target: MeshTarget::pinned(pins), takes }, c)
}

} // verus!
