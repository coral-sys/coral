//! **The serving root of a dense language model on a mesh of eight v6e chips**, for plain Rust to
//! call: [`MeshV6e`] with [`open_v6e`]. It picks what the root of v5e chips picks
//! (`coral-shared-tpu`), for the other kind, and what the two have in common, such as the pin of
//! the driver library and the sums, stands there alone. A root is one kind of chip a crate, since
//! `tools/api_safety.py` lets a crate name other crates' types in one impl of `RootPicks` alone.
//!
//! A plan whose programs cut a value over the chips inside themselves is refused.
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
use coral_device_tpu::{MeshTarget, V6e};
use coral_format_tensor::safetensors::Safetensors;
use coral_plan_dataflow::kept_states::KeptStates;
use coral_plan_dataflow::kept_values::KeptValues;
use coral_plan_dataflow::std_stores::{KeptBufferParts, KeptPages, KeptPicks};
use coral_plan_schema::open::{OpenConfig, SessionConfig, TargetConstants};
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_device_tpu_vendor::TpuVendor;
use coral_runtime_serving::{
    Cons, LibraryOf, RootPicks, ServingSession, MultiGpuLimits, TargetNotOpened, TensorCodec,
    WordKindData,
};
use coral_runtime_root_session::{LmNotOpened, LmSession};
use vstd::prelude::*;

verus! {

/// **What a session on more than one device may do.** The mesh is one device, so no session of this
/// root has several: one submission in flight, and no input token taken on the device, are the
/// least that startup can be told.
pub const SEVERAL_DEPTH: usize = 1;

/// Whether a step on more than one device may take its input token there: no.
pub const SEVERAL_FEED: bool = false;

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

/// **What this root picks for v6e chips.** A value holds the mesh with its pins. Only this crate
/// can make one, in [`open_v6e`].
pub struct MeshV6e {
    /// The mesh, with its pins.
    target: MeshTarget<TpuVendor<V6e>, V6e>,
    /// What the load takes of the host's memory at once.
    takes: Option<u64>,
}

impl RootPicks for MeshV6e {
    type Target = MeshTarget<TpuVendor<V6e>, V6e>;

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

    type DeviceKernels = Kernels<V6e>;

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

    closed spec fn target(&self) -> MeshTarget<TpuVendor<V6e>, V6e> {
        self.target
    }

    fn open(self, c: OpenConfig) -> Result<
        ServingSession<LibraryOf<Self>, Self::Rule, Self::Format, Self::Target, Self::Kernel>,
        TargetNotOpened,
    > {
        ServingSession::open_with::<_, _>(c, self.takes, self.target, weight_kernels())
    }
}

/// The constants that a plan for v6e chips names.
pub fn constants_v6e() -> TargetConstants {
    coral_device_tpu::constants_of::<TpuVendor<V6e>, V6e>()
}

/// **Opens the mesh of v6e chips for `c`, in one call**, with the pinned driver library of this
/// card and the programs whose manifests have the digest `kernel_manifests`: that is the pin of one
/// model's programs, a constant of its application, and what a session is said to have opened names
/// it. Nothing in `c` changes a pin, and no caller chooses another library. Programs that were
/// compiled for another kind of chip are refused, and so is a machine with other chips. `takes`:
/// what the load takes of the host's memory at once (`HOLDS_ON_THE_WAY` of the root of v5e chips),
/// compared with what the host has; without it the load plan's own sum is. **Nothing that is
/// promised below rests on it**: a number that is too small lets a start fail while it loads, one
/// that is too large refuses a start that would do. A refusal says whether the mesh, if it was
/// open, came to rest.
pub fn open_v6e(kernel_manifests: [u8; 32], c: OpenConfig, takes: Option<u64>) -> (r: Result<
    LmSession<MeshV6e>,
    LmNotOpened,
>)
    ensures
        r matches Ok(s) ==> s.whole() && s.opened_for(c) && s.target().pins() == (MeshPins {
            runtime: LIBTPU,
            kernel_manifests,
        }),
{
    let pins = MeshPins { runtime: LIBTPU, kernel_manifests };
    LmSession::open(MeshV6e { target: MeshTarget::pinned(pins), takes }, c)
}

} // verus!
