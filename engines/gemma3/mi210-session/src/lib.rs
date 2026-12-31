//! **The serving root of Gemma 3 with pictures on the MI210**, for plain Rust to call. It picks
//! what the card's common root does (engines/shared/mi210), but for its prefix cache: while an
//! answer is written, the pages behind a window that stand before its prompt's end stay as young as
//! the answer's last page (`AgedByAnswer`). Every call goes to coral-runtime-serving, which says
//! what it does, and ensures the same of the session that it wraps, under one name (`<call>_says`).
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
use coral_plan_schema::open::{OpenConfig, SessionConfig};
use coral_policy_prefix_cache::{AgedByAnswer, RadixCache, RadixConfig};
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

/// **How many submissions may be in flight at once on more than one GPU**: two, as for the card's
/// common root, whose own number says what was tried (`SEVERAL_DEPTH` of coral-shared-mi210). This
/// number and [`SEVERAL_FEED`] are this root's: startup's proved check takes both from here.
pub const SEVERAL_DEPTH: usize = 2;

/// Whether a step may take its input token on the GPU when there is more than one GPU: no.
pub const SEVERAL_FEED: bool = false;

/// **What this root picks.** A value holds the card with its pins. Only this crate can make one, in
/// `open`.
pub struct Mi210Pictures {
    /// The card, with its pins.
    target: Target,
}

impl RootPicks for Mi210Pictures {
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

    /// Pictures leave few pages behind the window for idle chats. After a long answer, the pages
    /// before its prompt's end would be the oldest of them, and the next question reads them.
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

/// **Whether a step has passed its time limit** on any GPU of this process. It reads memory once,
/// never waits, and may be called from any thread.
pub fn a_step_is_late() -> bool {
    coral_device_mi210::a_step_is_late()
}

/// **Opens the MI210s for `c`, in one call**, with the pins of the card's own files: nothing in `c`
/// changes them. A refusal says whether every GPU that was open came to rest.
pub fn open(c: OpenConfig) -> (r: Result<LmSession<Mi210Pictures>, LmNotOpened>)
    ensures
        r matches Ok(s) ==> s.whole() && s.opened_for(c) && s.target().pins() == MI210,
{
    LmSession::open(Mi210Pictures { target: Target::pinned(MI210) }, c)
}

} // verus!
