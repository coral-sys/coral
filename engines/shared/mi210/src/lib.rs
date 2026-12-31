//! **The serving root of a dense language model on the MI210**, for plain Rust to call. It only
//! chooses the target, the plugin library and the pins. Every call goes to coral-runtime-serving,
//! which says what it does, and ensures the same of the session that it wraps, under one name
//! (`<call>_says`).
#![forbid(unsafe_code)]
#![deny(exported_private_dependencies)]

use coral_decode_rules::token::sample_one::SampleOne;
use coral_format_tensor::lists::DenseCodecs;
use coral_kernel_host::weights::{weight_kernels, WeightKernels};
use coral_rewrite_dense::partition::laws::PartitionLaws;
use coral_op_dense::operators::{DenseOperators, DensePositions};
use coral_device_mi210::pins::MI210;
// This card's own kernels: startup takes only their word for a plan's contracts.
use coral_device_mi210::Mi210Kernels as Kernels;
use coral_device_mi210::Mi210Target as Target;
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
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::{spec_file_digest, spec_sha256};

pub use coral_runtime_root_session::{
    LmPendingAdmission, LmClosed, LmIntake, LmNotOpened, LmNotStarted, LmRunningSession,
    LmActiveRequests, LmSeen, LmSession, LmStream,
};
#[cfg(verus_keep_ghost)]
pub use coral_runtime_root_session::{ended, started};

verus! {

/// **How many submissions may be in flight at once on more than one GPU**: two, the most that were
/// tried. On two MI210s, 21 sessions with one or two served steps in flight were aborted. After
/// each abort the session or the process ended, 16 times by a fault with code 4; none hung, and no
/// wait or query answered that a step was done. How many a server uses is set by its application.
/// This number and [`SEVERAL_FEED`] are this root's, and each root says its own: startup's proved
/// check takes both from here, and so does the card in coral-server-device-mi210. Why there is a
/// limit, and why no input token is taken on the GPU: `several.rs` of coral-runtime-session.
pub const SEVERAL_DEPTH: usize = 2;

/// Whether a step may take its input token on the GPU when there is more than one GPU: no.
pub const SEVERAL_FEED: bool = false;

/// **What this root picks.** A value holds the card with its pins. Only this crate can make one, in
/// `open`.
pub struct Mi210Lm {
    /// The card, with its pins.
    target: Target,
}

impl RootPicks for Mi210Lm {
    type Target = Target;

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
    coral_device_mi210::constants()
}

/// **The pin of the ROCm files that the MI210 opens with**: the SHA-256 of their list, which has
/// the path and the SHA-256 of each.
pub fn rocm_closure() -> (r: [u8; 32])
    ensures
        r == MI210.runtime,
{
    MI210.runtime
}

/// **Whether the environment variables of this process allow it to open `gpus` GPUs**, asked before
/// anything is opened or read. The error names the variable. One GPU runs no collective, so nothing
/// is asked for it.
pub fn look_first(gpus: u32) -> Result<(), String> {
    coral_device_mi210::look_first(gpus, MI210.bands)
}

/// **Whether a step has passed its time limit** on any GPU of this process. It reads memory once,
/// never waits, and may be called from any thread.
pub fn a_step_is_late() -> bool {
    coral_device_mi210::a_step_is_late()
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

/// **Opens the MI210s for `c`, in one call**, with the pins of the card's own files: nothing in `c`
/// changes them. A refusal says whether every GPU that was open came to rest.
pub fn open(c: OpenConfig) -> (r: Result<LmSession<Mi210Lm>, LmNotOpened>)
    ensures
        r matches Ok(s) ==> s.whole() && s.opened_for(c) && s.target().pins() == MI210,
{
    LmSession::open(Mi210Lm { target: Target::pinned(MI210) }, c)
}

} // verus!
