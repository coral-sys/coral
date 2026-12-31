//! **A serving root by somebody outside Coral** ([`DenseRoot`]): it names its own plugins, each by
//! a public name, as each root of Coral's does, and `coral_runtime_serving::LibraryOf` makes the
//! library of them. It serves dense language models, whose keys and values lie in pages. The card
//! and what its kernels are declared to be are left to whoever makes one.
use coral_decode_rules::token::sample_one::SampleOne;
use coral_format_tensor::lists::DenseCodecs;
use coral_format_tensor::safetensors::Safetensors;
use coral_kernel_host::either::HostKernels;
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_rewrite_dense::partition::laws::PartitionLaws;
use coral_op_dense::operators::{DenseOperators, DensePositions};
use coral_graph_ir::list;
use coral_plan_ir::plugin::kernels::KernelDeclarations;
use coral_plan_dataflow::kept_states::KeptStates;
use coral_plan_dataflow::kept_values::KeptValues;
use coral_plan_dataflow::std_stores::{KeptBufferParts, KeptPages, KeptPicks};
use coral_plan_schema::open::{OpenConfig, SessionConfig};
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_serving::{
    LibraryOf, RootPicks, ServingSession, MultiGpuLimits, TargetNotOpened, TensorCodec,
    WordKindData,
};
use coral_runtime_plugin::plugin::target::ServedTarget;
use vstd::prelude::*;

verus! {

/// The serving root of dense models, for a card `T` whose kernels are declared to be what `D` says.
/// Its choice of plugins stands in its `RootPicks` impl.
pub struct DenseRoot<T, D> {
    target: T,
    declared: core::marker::PhantomData<D>,
}

impl<T: ServedTarget, D: KernelDeclarations> DenseRoot<T, D> {
    /// The root on `target`.
    pub fn on(target: T) -> (r: Self)
        ensures
            r.target() == target,
    {
        DenseRoot { target, declared: core::marker::PhantomData }
    }
}

impl<T: ServedTarget, D: KernelDeclarations> RootPicks for DenseRoot<T, D> {
    type Target = T;

    type Operators = DenseOperators;

    type Laws = PartitionLaws<DensePositions>;

    type Codecs = DenseCodecs;

    /// One token a step.
    type Rule = SampleOne<DenseOperators, DensePositions>;

    type Stores = list![KeptPages, KeptBufferParts, KeptPicks, KeptValues, KeptStates];

    type DeviceKernels = D;

    type Format = Safetensors;

    type Kernel = HostKernels<HostSliceKernel, FillKernel>;

    type Cache = RadixCache;

    /// The cache's sizes for the pages of the config's stores; `None` where there are none to take.
    fn cache(c: &SessionConfig) -> Option<RadixConfig> {
        let (_, cells) = coral_runtime_serving::page_sizes(c)?;
        RadixConfig::of_tokens(cells)
    }

    open spec fn row_format() -> TensorCodec {
        TensorCodec::Int(WordKindData::U32)
    }

    fn row_codec() -> TensorCodec {
        TensorCodec::Int(WordKindData::U32)
    }

    open spec fn several() -> MultiGpuLimits {
        MultiGpuLimits { depth: 1, feed: false }
    }

    fn several_rule() -> MultiGpuLimits {
        MultiGpuLimits { depth: 1, feed: false }
    }

    closed spec fn target(&self) -> T {
        self.target
    }

    fn open(self, c: OpenConfig) -> Result<
        ServingSession<LibraryOf<Self>, Self::Rule, Self::Format, Self::Target, Self::Kernel>,
        TargetNotOpened,
    > {
        ServingSession::open::<_, _>(
            c,
            self.target,
            HostKernels { first: HostSliceKernel, second: FillKernel },
        )
    }
}

} // verus!
