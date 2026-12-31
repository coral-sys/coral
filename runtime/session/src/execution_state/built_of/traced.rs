//! **The trace of an example's parts** (`ExecutionParts::trace`): the session's own trace, by the
//! same definition (`released::trace_from`), and that this trace allows every run of the parts.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "specifications and proofs: plain cargo strips what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::released::trace_from;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    path::{groups::lemma_state, run_half::lemma_path_run_written},
    producer::captures_of,
    session_run::host_values::{inner_of, lemma_inner_named},
};
use coral_spec::execution::session::{PinnedFiles, SessionTrace};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{run_of, executions_match_trace};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::written;

verus! {

impl<O: OpList, R: StepRule<O>, P: PageReusePolicy, B: Backend, K: HostKernel<B>, W> ExecutionParts<
    O,
    R,
    P,
    B,
    K,
    W,
> {
    /// `ExecutionState::trace` at these parts.
    pub closed spec fn trace(self, pins: PinnedFiles) -> SessionTrace {
        let o = self.startup;
        trace_from::<O, R, B, K, W>(
            self.producer_session_parts(),
            (o.d, o.declared, o.rule_index, o.rule),
            (self.took, self.table, self.later),
            (self.delivery, self.own.reads.collected()),
            pins,
        )
    }

    /// **The trace of these parts allows every run of them** whose captured graphs are the ones
    /// that the devices made.
    pub proof fn lemma_run_traced(self, pins: PinnedFiles, w: Served)
        requires
            self.state_holds(),
            self.is_run(w),
            w.r.captured == captures_of(&self.path.sides),
        ensures
            run_of(self.trace(pins), w),
    {
        let (x, h, d) = (self.trace(pins), self.producer_session_parts(), self.startup.d);
        reveal(trace_from);
        let b = lemma_path_run_written(self.path, d, w.r);
        assert(executions_match_trace(x, w.r)) by {
            reveal(executions_match_trace);
            assert(w.r.invocations == written(x.opened.d, x.submitted_invocations, w.r.trace, b));
        }
        lemma_state(self.path, d);
        assert(forall|q: nat, u: int| #[trigger] (x.inner)(q, u) == inner_of(h, q, u));
        lemma_inner_named(h, x.inner, w.r);
        reveal(run_of);
    }

    /// The host's work that the trace names is the work that these parts name.
    pub proof fn lemma_trace_ran(self, pins: PinnedFiles)
        ensures
            self.trace(pins).world.ran == self.producer_session_parts().sides.ran(),
    {
        reveal(trace_from);
    }

    /// The last record that the trace says was read is one of its records.
    pub proof fn lemma_trace_upto(self, pins: PinnedFiles)
        requires
            self.holds() && !self.stopped,
        ensures
            self.trace(pins).upto < self.trace(pins).submitted_invocations.len(),
            self.trace(pins).submitted_invocations == self.path.lists.2,
    {
        reveal(trace_from);
        reveal(clauses::numbers_right);
        self.own.lemma_reads();
        self.lemma_read_lens();
    }
}

/// **The trace of a session allows every run of it over the graphs that its GPUs captured**, and
/// the trace names the session's own host work.
pub proof fn lemma_session_traced<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds() && s.is_run(w) && w.r.captured == captures_of(&s.session().sides),
    ensures
        run_of(s.trace(pins), w),
        s.trace(pins).world.ran == s.session().sides.ran(),
{
    let x = parts_of(s);
    super::lemma_parts_are(s, w);
    lemma_trace_parts(s, pins);
    assert(x.producer_session_parts() == s.session());
    x.lemma_run_traced(pins, w);
    x.lemma_trace_ran(pins);
}

/// **The trace of a session's parts is the session's.**
pub proof fn lemma_trace_parts<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles)
    ensures
        parts_of(s).trace(pins) == s.trace(pins),
{
    s.lemma_trace_from(pins);
    assert(parts_of(s).producer_session_parts() == s.session());
}

} // verus!
