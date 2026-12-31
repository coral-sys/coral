//! An engine put together outside Coral, from parts that its author chose: one library with the
//! operators of two outside models ([`parts`]), no prefix cache ([`NoPrefixes`]), and an order of
//! its own for the requests that wait ([`shortest`]). [`compose`] and [`start`] go through Coral's
//! checked entry points; [`root`] is a serving root of the author's own. [`claims`] proves what a
//! user of the engine has from their results.
//!
//! Who runs next is not `PageReusePolicy`'s to say: that trait gives a session its prefix cache.
//! The order is a scheduler's, and `run/` has one that asks [`shortest::ShortestFirst`].
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod claims;
pub mod parts;
pub mod root;
pub mod shortest;

use coral_runtime_execution::session::control::marks::none::NoMarks;
use coral_runtime_execution::session::control::PageReusePolicy;
use coral_runtime_execution::session::{RuleRefusal, Session};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::plugin::decode::DecodeAt;
use coral_plan_ir::refusal::Refusal;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::verified;
use coral_plan_verifier::verify::{verify_deployment, OriginData};
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire, SessionConfig};
use coral_runtime_serving::{
    NotStarted, RunningSession, ServingSession, MultiGpuLimits, TensorCodec, WordKindData,
};
use coral_runtime_plugin::plugin::backend::HostKernelIn;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_runtime_plugin::plugin::StepRule;
use vstd::prelude::*;
use vstd::resource::Loc;

/// The session that runs, for any library, card, host kernel and prefix cache `P`: Coral's.
pub type Running<L, R, F, T, K, P = NoPrefixes> = RunningSession<L, R, F, T, K, P>;

verus! {

/// The engine's cache policy: no text is kept for a later request. Its two models have a state for
/// each request and no page that two could share. A model with pages may have it too: then each
/// request runs its whole prompt.
pub struct NoPrefixes;

impl PageReusePolicy for NoPrefixes {
    type Config = ();

    type CacheMarks = NoMarks;

    fn fresh(config: ()) -> (p: Self) {
        NoPrefixes
    }

    fn marks(&self, bytes: usize, run: Ghost<Loc>) -> (t: Option<NoMarks>) {
        None
    }
}

/// Why no engine was composed.
#[derive(Debug)]
pub enum NotComposed {
    /// The plan verifier refuses the deployment, or its library lacks something that the deployment
    /// names.
    Plan(Refusal),
    /// The deployment was accepted, and does not have this engine's step rule.
    Rule(RuleRefusal),
}

/// **Has the plan checked and puts the engine's policy over it**, with no device: `model` and
/// `plan` as data, and `origins`, which declaration each kernel of the plan is said to be. The
/// session that comes back is over the very plan and model that were given, and the plan verifier
/// accepted them with library `L`.
#[allow(clippy::result_large_err, reason = "a refusal is built once, where an engine is composed, and ends it")]
pub fn compose<'a, L: SessionLibrary, R: StepRule<L::Ops>, I>(
    model: &'a ModelData,
    plan: &'a DeploymentData,
    origins: &[Option<OriginData>],
) -> (r: Result<Session<'a, NoPrefixes, L, R>, NotComposed>) where
    L::Decodes: DecodeAt<L::Ops, R, I>,

    ensures
        r matches Ok(s) ==> s.served().raw() == *plan && s.served().model() == *model,
        r matches Ok(s) ==> verified(s.served().d(), s.served().pe()) && s.served().pe() == L::env(
            *plan,
        ),
{
    match verify_deployment::<L>(model, plan, origins) {
        Err(why) => Err(NotComposed::Plan(why)),
        Ok(accepted) => match Session::<NoPrefixes, L, R>::open::<I>(accepted, ()) {
            Ok(session) => Ok(session),
            Err(why) => Err(NotComposed::Rule(why)),
        },
    }
}

/// Why the engine did not start.
#[derive(Debug)]
pub struct Refused {
    /// What was refused.
    pub why: OpenRefusedWire,
    /// No device was open, or each that was came to rest.
    pub at_rest: bool,
}

/// **Starts the engine for `c`**, on `target`, with the settings `session`: Coral checks the plan,
/// the kernels, the weights and the devices in `ServingSession::open` and the settings in
/// `running`, and gives the session that serves. **What runs was opened for the very `c` that the
/// caller gave** ([`claims::lemma_runs_a_checked_plan`] says what that is worth). `P` is its prefix
/// cache, made from `cache`; it is chosen apart from the scheduler, of which nothing is asked here.
#[allow(clippy::result_large_err, reason = "a refusal is built once, when the engine starts, and ends it")]
pub fn start<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat + Send + 'static,
    T: ServedTarget,
    K: HostKernelIn<T::B, L::Ops, L::Codecs, J>,
    P: PageReusePolicy,
    I,
    J: 'static,
>(c: OpenConfig, target: T, kernel: K, session: SessionConfig, cache: Option<P::Config>) -> (r:
    Result<Running<L, R, F, T, K, P>, Refused>) where L::Decodes: DecodeAt<L::Ops, R, I>
    ensures
        r matches Ok(s) ==> s.opened_for(c),
        r matches Ok(s) ==> s.whole(),
        r matches Ok(s) ==> s.runs_as(session) && s.target() == target && s.all_claimed(),
{
    let opened = match ServingSession::<L, R, F, T, K>::open::<I, J>(c, target, kernel) {
        Ok(opened) => opened,
        Err(not) => {
            let (why, closed) = not.into_parts();
            return Err(Refused { why, at_rest: closed.is_ok() });
        },
    };
    proof {
        reveal(ServingSession::running_says);
    }
    let one = MultiGpuLimits { depth: 1, feed: false };
    match opened.running::<P>(session, TensorCodec::Int(WordKindData::U32), cache, one) {
        Ok(running) => Ok(running),
        Err(NotStarted { why, closed }) => Err(Refused { why, at_rest: closed.is_ok() }),
    }
}

} // verus!
