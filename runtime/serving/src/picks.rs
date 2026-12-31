//! **What a root picks for its server**, in one place: [`RootPicks`].
use crate::refused::TargetNotOpened;
use crate::session::ServingSession;
use coral_runtime_execution::session::control::PageReusePolicy;
use coral_runtime_table_checks::session_library::SessionStores;
use coral_runtime_session::execution_state::several::MultiGpuLimits;
use coral_plan_ir::plugin::codec::CodecList;
use coral_plan_ir::plugin::kernels::KernelDeclarations;
use coral_graph_ir::plugin::law::LawList;
use coral_graph_ir::plugin::list::Cons;
use coral_graph_ir::plugin::op::OpList;
use coral_plan_ir::plugin::Plugins;
use coral_plan_schema::open::{OpenConfig, SessionConfig};
use coral_runtime_plugin::plugin::backend::HostKernel;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_runtime_plugin::plugin::StepRule;
use coral_spec::model::value::TensorCodec;
use vstd::prelude::*;

verus! {

/// **The picks of one root**: the device with its kernels, the operators, laws, number formats,
/// decode rule and kinds of state, the checkpoint's format, the host's own kernels, the prefix
/// cache, the number format of a request's input tokens, and what a session on more than one GPU
/// may do. The root's session (coral-runtime-root-session) is one text over it. A pick of the
/// library is a type without data, and the check of the plans asks it on several threads: so it is
/// `Send + Sync + 'static`. A value of this trait holds the target with the pins that the root
/// picked. Its field is private to the root, so code without such a value opens nothing.
pub trait RootPicks: Sized {
    /// The device, with the files that it opens.
    type Target: ServedTarget;

    /// The operators that a plan may name.
    type Operators: OpList + Send + Sync + 'static;

    /// The laws by which a plan may rewrite the model's graph.
    type Laws: LawList<Self::Operators> + Send + Sync + 'static;

    /// The number formats of its tensors.
    type Codecs: CodecList + Send + Sync + 'static;

    /// The decode rule: which tokens a step makes. A root has one.
    type Rule: StepRule<Self::Operators> + 'static;

    /// The kinds of state that a deployment keeps between steps.
    type Stores: SessionStores + Send + Sync + 'static;

    /// What the kernels of its device are declared to do.
    type DeviceKernels: KernelDeclarations;

    /// The checkpoint's format.
    type Format: CheckpointFormat;

    /// The host's own kernels.
    type Kernel: HostKernel<<Self::Target as ServedTarget>::B>;

    /// The prefix cache.
    type Cache: PageReusePolicy;

    /// The cache's sizes for a session with the settings `c`. `None`: it has none.
    fn cache(c: &SessionConfig) -> Option<<Self::Cache as PageReusePolicy>::Config>;

    /// The number format of one row of a request's input: for a language model, one 32-bit token
    /// ID.
    spec fn row_format() -> TensorCodec;

    /// The same, for the start.
    fn row_codec() -> (r: TensorCodec)
        ensures
            r == Self::row_format(),
    ;

    /// What a session on more than one GPU may do.
    spec fn several() -> MultiGpuLimits;

    /// The same, for the start.
    fn several_rule() -> (r: MultiGpuLimits)
        ensures
            r == Self::several(),
    ;

    /// The target that this value holds, with its pins.
    spec fn target(&self) -> Self::Target;

    /// [`ServingSession::open`] on that target with the picks: each root's is that one call, so its
    /// promise is proved there and believed nowhere.
    #[allow(clippy::type_complexity, reason = "the session with each of its plugins")]
    fn open(self, c: OpenConfig) -> (r: Result<
        ServingSession<LibraryOf<Self>, Self::Rule, Self::Format, Self::Target, Self::Kernel>,
        TargetNotOpened,
    >)
        ensures
            r matches Ok(s) ==> s.whole() && s.opened_for(c) && s.target() == self.target(),
    ;
}

} // verus!
/// **The library that the picks `P` make**: what a plan is checked against, and what a session of
/// `P` serves with.
pub type LibraryOf<P> = Plugins<
    <P as RootPicks>::Operators,
    <P as RootPicks>::Laws,
    <P as RootPicks>::Codecs,
    Cons<<P as RootPicks>::Rule, ()>,
    <P as RootPicks>::Stores,
    <P as RootPicks>::DeviceKernels,
>;
