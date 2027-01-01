//! **A serving root for tests of the TPU mesh** ([`PutInRoot`]), over a target and kernels that a
//! test puts in. It picks what the mesh's served root (`engines/shared/tpu`) picks beside these
//! two. The target's value holds the pins of its files, so a test opens files of its own, and every
//! check of the start is the served one.
//!
//! It is a crate of its own because it is checked: the traits of a root have ghost items, and
//! `tests/tpu-sim`, which uses it, is plain Rust.
#![forbid(unsafe_code)]
use coral_decode_rules::token::sample_one::SampleOne;
use coral_format_tensor::lists::DenseCodecs;
use coral_format_tensor::safetensors::Safetensors;
use coral_kernel_host::weights::{weight_kernels, WeightKernels};
use coral_rewrite_dense::partition::laws::PartitionLaws;
use coral_op_dense::operators::{DenseOperators, DensePositions};
use coral_plan_ir::plugin::kernels::{DeclaredKernel, KernelDeclarations, PartAsked};
use coral_plan_dataflow::kept_states::KeptStates;
use coral_plan_dataflow::kept_values::KeptValues;
use coral_plan_dataflow::std_stores::{KeptBufferParts, KeptPages, KeptPicks};
use coral_plan_schema::open::{OpenConfig, SessionConfig};
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_serving::{
    Cons, LibraryOf, RootPicks, ServingSession, MultiGpuLimits, TargetNotOpened, TensorCodec,
    WordKindData,
};
use coral_runtime_plugin::plugin::target::ServedTarget;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// What the root picks, on the target `T` with the kernels `D`.
pub struct PutInRoot<T, D> {
    target: T,
    declared: core::marker::PhantomData<D>,
}

impl<T: ServedTarget, D: KernelDeclarations> PutInRoot<T, D> {
    /// The root on `target`.
    pub fn on(target: T) -> (r: Self)
        ensures
            r.target() == target,
    {
        PutInRoot { target, declared: core::marker::PhantomData }
    }
}

impl<T: ServedTarget, D: KernelDeclarations> RootPicks for PutInRoot<T, D> {
    type Target = T;

    type Operators = DenseOperators;

    type Laws = PartitionLaws<DensePositions>;

    type Codecs = DenseCodecs;

    /// One token a step.
    type Rule = SampleOne<DenseOperators, DensePositions>;

    type Stores = Cons<
        KeptPages,
        Cons<KeptBufferParts, Cons<KeptPicks, Cons<KeptValues, Cons<KeptStates, ()>>>>,
    >;

    type DeviceKernels = D;

    type Format = Safetensors;

    type Kernel = WeightKernels;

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
        ServingSession::open::<_, _>(c, self.target, weight_kernels())
    }
}

/// What a startup asks of the program of a merged unit.
pub struct ProgramAsked {
    /// The parts, in their order.
    pub parts: Vec<PartAsked>,
    /// For each buffer of the unit whether it stays inside.
    pub inner: Vec<bool>,
}

/// What a test answers: the digest of the program; `None`: it has none.
pub struct ProgramAnswer {
    /// The SHA-256 of the program's text.
    pub digest: Option<Vec<u8>>,
}

/// **The kernels `D` with the programs of merged units that a test puts in**, which answers as `A`.
/// That such a unit does what its parts do is asked of the parts' own declarations, by the served
/// check; only the digest is the test's.
pub struct PutInKernels<D, A> {
    /// Nobody has a value of it: the type alone is named.
    answers: core::marker::PhantomData<(D, A)>,
}

/// The parts once more: a type that a test answers by owns what it is asked.
fn copied(parts: &[PartAsked]) -> Vec<PartAsked> {
    let mut all: Vec<PartAsked> = Vec::new();
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len(),
        decreases parts@.len() - i,
    {
        let p = &parts[i];
        all.push(
            PartAsked {
                name: p.name.as_str().to_owned(),
                row: p.row,
                args: slice_to_vec(p.args.as_slice()),
                wires: slice_to_vec(p.wires.as_slice()),
                params: slice_to_vec(p.params.as_slice()),
            },
        );
        i += 1;
    }
    all
}

impl<
    D: KernelDeclarations,
    A: From<ProgramAsked> + Into<ProgramAnswer> + Send + Sync + 'static,
> KernelDeclarations for PutInKernels<D, A> {
    fn target() -> &'static str {
        D::target()
    }

    closed spec fn is_target(t: Seq<char>) -> bool {
        D::is_target(t)
    }

    closed spec fn answered(name: Seq<char>, row: u64, args: Seq<i64>, x: DeclaredKernel) -> bool {
        D::answered(name, row, args, x)
    }

    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        D::declared(name, row, args)
    }

    /// Nothing is known of what a test answers: with these kernels every digest counts as an
    /// answer, so a proof about them says nothing of a program.
    // verus-lint: allow(bytes): a digest is bytes
    closed spec fn program_answered(
        parts: Seq<PartAsked>,
        inner: Seq<bool>,
        digest: Seq<u8>,
    ) -> bool {
        true
    }

    fn program(parts: &[PartAsked], inner: &[bool]) -> Option<Vec<u8>> {
        let asked = ProgramAsked { parts: copied(parts), inner: slice_to_vec(inner) };
        <A as Into<ProgramAnswer>>::into(<A as From<ProgramAsked>>::from(asked)).digest
    }
}

} // verus!
