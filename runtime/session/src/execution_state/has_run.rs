//! **Every state of a session has a run** (`lemma_has_run`), so what `ExecutionState::holds` says
//! of all runs of a session is never vacuous. It rests on `state_holds` alone: no trust assumption,
//! and nothing about how a device behaves.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::released::{lemma_projection, lemma_trace_runs};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::PinnedFiles;
use coral_spec::execution::run::DeviceTrace;
use vstd::prelude::*;

verus! {

/// **A run of the session over any trace `t`**: whatever the devices did, the session can be that
/// run. It is the run that the session's records make of the trace (`lemma_trace_runs`). A witness
/// for the trust assumptions takes the trace that its device model makes.
pub(crate) proof fn lemma_run_over<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, t: DeviceTrace) -> (w: Served)
    requires
        s.state_holds(),
    ensures
        s.is_run(w),
        w.r.trace == t,
{
    let pins = arbitrary::<PinnedFiles>();
    let w = lemma_trace_runs(s, pins, t);
    lemma_projection(s, pins, w);
    w
}

/// **The session has a run**, over any trace: the records of the path's list over it, with the
/// values that the host kernel's own `body` gives each host unit. A plan has one host unit at each
/// of its units, so these values are one choice.
///
/// It asks for no clause about a run, so a call can use it as soon as the clauses without a run
/// hold.
pub(crate) proof fn lemma_has_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        s.state_holds(),
    ensures
        exists|w: Served| #[trigger] s.is_run(w),
{
    let _w = lemma_run_over(s, arbitrary::<DeviceTrace>());
}

/// Control: a session that has no run does not hold its invariant, so no call can return one.
proof fn lemma_no_run_refused<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        forall|w: Served| !#[trigger] s.is_run(w),
    ensures
        !s.holds(),
{
}

} // verus!
