//! **The serving root of DeepSeek-V4 on a mesh of eight v6e chips**, for plain Rust to call:
//! [`MeshDeepSeek4`] with [`open_deepseek4`]. It picks the mesh as the root of dense models does
//! (`coral-shared-tpu-v6e`), and the model's own library, FP4 weights and prefix cache as the root
//! of the H100 does (`coral-deepseek4-h100-session`). A root is one crate, since
//! `tools/api_safety.py` lets a crate name other crates' types in one impl of `RootPicks` alone.
//!
//! A plan whose programs cut a value over the chips inside themselves is refused.
#![forbid(unsafe_code)]
#![deny(exported_private_dependencies)]

use coral_decode_rules::token::sample_one::SampleOne;
use coral_format_tensor::lists::{DenseCodecs, Fp4ExpertCodecPositions, WithFp4ExpertCodecs};
use coral_kernel_host::weights::{fp4_weight_kernels, Fp4WeightKernels};
use coral_rewrite_deepseek4::lists::{V4MeshHeld, V4MeshLaws, V4MeshOperators};
use coral_device_tpu::pins::{MeshPins, LIBTPU};
// The mesh's own programs: startup takes only their word for a plan's contracts.
use coral_device_tpu::TpuKernels as Kernels;
use coral_device_tpu::{MeshTarget, V6e};
use coral_format_tensor::safetensors::Safetensors;
use coral_plan_dataflow::kept_states::KeptStates;
use coral_plan_dataflow::kept_values::KeptValues;
use coral_plan_dataflow::std_stores::{KeptBufferParts, KeptPages, KeptPicks};
use coral_plan_schema::open::{OpenConfig, SessionConfig, TargetConstants};
use coral_policy_prefix_cache::{AgedByAnswer, RadixCache, RadixConfig};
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

/// **What this root picks.** A value holds the mesh with its pins. Only this crate can make one, in
/// [`open_deepseek4`].
pub struct MeshDeepSeek4 {
    /// The mesh, with its pins.
    target: MeshTarget<TpuVendor<V6e>, V6e>,
    /// What the load takes of the host's memory at once.
    takes: Option<u64>,
}

impl RootPicks for MeshDeepSeek4 {
    type Target = MeshTarget<TpuVendor<V6e>, V6e>;

    type Operators = V4MeshOperators;

    type Laws = V4MeshLaws;

    type Codecs = WithFp4ExpertCodecs<DenseCodecs>;

    /// The token rule. Its words, which come with the plans, say how many steps a record (a
    /// submitted batch) adds to a request: one, or the last token and as many draft tokens as they
    /// name.
    type Rule = SampleOne<V4MeshOperators, V4MeshHeld>;

    type Stores = Cons<
        KeptPages,
        Cons<KeptBufferParts, Cons<KeptPicks, Cons<KeptValues, Cons<KeptStates, ()>>>>,
    >;

    type DeviceKernels = Kernels<V6e>;

    type Format = Safetensors;

    type Kernel = Fp4WeightKernels<V4MeshHeld, Fp4ExpertCodecPositions>;

    /// While an answer is written, the page before its prompt's end stays as young as the answer's
    /// last page. A chat's next question reads it, and the sliding-window stores have few pages for
    /// idle chats: aged by the prompt alone it would be the oldest of them after a long answer.
    type Cache = RadixCache<AgedByAnswer>;

    /// Sizes the prefix cache by the smallest store that keeps all of a request's pages.
    fn cache(c: &SessionConfig) -> Option<RadixConfig> {
        // No `?`: what vstd specifies of its trait has an `unwind` clause, which `check-api-safety`
        // refuses.
        let cells = match coral_runtime_serving::page_sizes(c) {
            Some((_, cells)) => cells,
            None => return None,
        };
        RadixConfig::of_tokens(cells)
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
        ServingSession::open_with::<_, _>(c, self.takes, self.target, fp4_weight_kernels())
    }
}

/// The constants that a plan for this target names.
pub fn constants() -> TargetConstants {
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
pub fn open_deepseek4(kernel_manifests: [u8; 32], c: OpenConfig, takes: Option<u64>) -> (r: Result<
    LmSession<MeshDeepSeek4>,
    LmNotOpened,
>)
    ensures
        r matches Ok(s) ==> s.whole() && s.opened_for(c) && s.target().pins() == (MeshPins {
            runtime: LIBTPU,
            kernel_manifests,
        }),
{
    let pins = MeshPins { runtime: LIBTPU, kernel_manifests };
    LmSession::open(MeshDeepSeek4 { target: MeshTarget::pinned(pins), takes }, c)
}

} // verus!
