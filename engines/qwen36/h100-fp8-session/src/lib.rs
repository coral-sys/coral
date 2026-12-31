//! **The serving root of a language model with FP8 weights on the H100**, for plain Rust to call.
//! It only chooses the target, the plugin library and the pins. Every call goes to
//! coral-runtime-serving, which says what it does, and ensures the same of the session that it
//! wraps, under one name (`<call>_says`).
#![forbid(unsafe_code)]
#![deny(exported_private_dependencies)]

use coral_decode_rules::token::sample_one::SampleOne;
use coral_format_tensor::lists::{DenseCodecs, WithFp8Codecs};
use coral_kernel_host::weights::{weight_kernels, WeightKernels};
use coral_rewrite_quant::fp8::{WithFp8Partition, WithFp8Positions, WithFp8Quantizer};
use coral_rewrite_dense::partition::laws::PartitionLaws;
use coral_op_dense::operators::{DenseOperators, DensePositions};
use coral_qwen36_h100_fp8_pins::{
    H100_QWEN36_FP8, QWEN36_FP8_KERNELS, QWEN36_FP8_PICKS, QWEN36_FP8_STRUCTS,
};
// This card's own kernels: startup takes only their word for a plan's contracts.
use coral_device_h100::H100Kernels as Kernels;
use coral_device_h100::H100Target as Target;
use coral_format_tensor::safetensors::Safetensors;
use coral_plan_dataflow::kept_states::KeptStates;
use coral_plan_dataflow::kept_values::KeptValues;
use coral_plan_dataflow::std_stores::{KeptBufferParts, KeptPages, KeptPicks};
use coral_plan_schema::open::{OpenConfig, SessionConfig, TargetConstants};
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_serving::{
    Cons, LibraryOf, RootPicks, ServingSession, MultiGpuLimits, TargetNotOpened, TensorCodec,
    WordKindData,
};
use vstd::prelude::*;

pub use coral_runtime_root_session::{
    LmPendingAdmission, LmClosed, LmIntake, LmNotOpened, LmNotStarted, LmRunningSession,
    LmActiveRequests, LmSeen, LmSession, LmStream,
};
#[cfg(verus_keep_ghost)]
pub use coral_runtime_root_session::{ended, started};

verus! {

/// **How many submissions may be in flight at once on more than one GPU**: one. This number and
/// [`SEVERAL_FEED`] are defined only here for this root: startup's proved check takes both from
/// here. This root's pins are for one GPU, to which the rule does not apply.
pub const SEVERAL_DEPTH: usize = 1;

/// Whether a step may take its input token on the GPU when there is more than one GPU: no.
pub const SEVERAL_FEED: bool = false;

/// **What this root picks.** A value holds the card with its pins. Only this crate can make one, in
/// `open`.
pub struct H100Qwen36Fp8 {
    /// The card, with its pins.
    target: Target,
}

impl RootPicks for H100Qwen36Fp8 {
    type Target = Target;

    /// The dense operators, and before them the quantizer of FP8's activations.
    type Operators = WithFp8Quantizer<DenseOperators>;

    type Laws = WithFp8Partition<DensePositions, PartitionLaws<WithFp8Positions<DensePositions>>>;

    type Codecs = WithFp8Codecs<DenseCodecs>;

    /// The token rule. Its words, which come with the plans, say how many steps a record (a
    /// submitted batch) adds to a request: one, or the last token and as many draft tokens as they
    /// name.
    type Rule = SampleOne<WithFp8Quantizer<DenseOperators>, WithFp8Positions<DensePositions>>;

    type Stores = Cons<
        KeptPages,
        Cons<KeptBufferParts, Cons<KeptPicks, Cons<KeptValues, Cons<KeptStates, ()>>>>,
    >;

    type DeviceKernels = Kernels;

    type Format = Safetensors;

    type Kernel = WeightKernels;

    type Cache = RadixCache;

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

    closed spec fn target(&self) -> Target {
        self.target
    }

    fn open(self, c: OpenConfig) -> Result<
        ServingSession<LibraryOf<Self>, Self::Rule, Self::Format, Self::Target, Self::Kernel>,
        TargetNotOpened,
    > {
        ServingSession::open::<_, _>(c, self.target, weight_kernels())
    }
}

/// What a server prints about the operators that the library's laws add to a plan.
pub const fn operator_descriptions() -> &'static [(&'static str, &'static str)] {
    coral_rewrite_dense::partition::laws::operator_descriptions()
}

/// The constants that a plan for this target names.
pub fn constants() -> TargetConstants {
    coral_device_h100::constants()
}

/// **The pin of the CUDA runtime's files that this server opens with**: the SHA-256 of their list,
/// which has the path and the SHA-256 of each.
pub fn cuda_runtime() -> (r: [u8; 32])
    ensures
        r == H100_QWEN36_FP8.runtime,
{
    H100_QWEN36_FP8.runtime
}

/// **Whether a step has passed its time limit** on any GPU of this process. It reads memory once,
/// never waits, and may be called from any thread.
pub fn a_step_is_late() -> bool {
    coral_device_h100::a_step_is_late()
}

/// **The manifests of the code objects**, one per line: the entry, its path under the kernels'
/// directory and its SHA-256. Startup pins the files of this list and of the next two.
pub const fn kernels() -> (r: &'static str)
    ensures
        r@ == QWEN36_FP8_KERNELS@,
{
    QWEN36_FP8_KERNELS
}

/// The manifests of cuBLASLt's products, in the same form.
pub const fn picks() -> (r: &'static str)
    ensures
        r@ == QWEN36_FP8_PICKS@,
{
    QWEN36_FP8_PICKS
}

/// The tables of the fields of the kernels' structs, in the same form.
pub const fn structs() -> (r: &'static str)
    ensures
        r@ == QWEN36_FP8_STRUCTS@,
{
    QWEN36_FP8_STRUCTS
}

/// **Opens the H100 for `c`, in one call**, with this root's own pins: nothing in `c` changes them.
/// A refusal says whether every GPU that was open came to rest.
pub fn open(c: OpenConfig) -> (r: Result<LmSession<H100Qwen36Fp8>, LmNotOpened>)
    ensures
        r matches Ok(s) ==> s.whole() && s.opened_for(c) && s.target().pins() == H100_QWEN36_FP8,
{
    LmSession::open(H100Qwen36Fp8 { target: Target::pinned(H100_QWEN36_FP8) }, c)
}

/// **Opens the H100 for `c` on a driver that Coral was not tested on**, if the machine has one, for
/// an operator who allows it. All else is as in [`open`], the pins too. The trust assumptions are
/// about the drivers of the list, so nothing is claimed of a session on another.
pub fn open_with_untested_driver(c: OpenConfig) -> (r: Result<
    LmSession<H100Qwen36Fp8>,
    LmNotOpened,
>)
    ensures
        r matches Ok(s) ==> s.whole() && s.opened_for(c) && s.target().pins() == H100_QWEN36_FP8
            && s.target().untested_driver(),
{
    LmSession::open(H100Qwen36Fp8 { target: Target::with_untested_driver(H100_QWEN36_FP8) }, c)
}

} // verus!
