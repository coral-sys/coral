//! **The run that a session speaks of**: that there is one (`lemma_has_run`), and that every clause
//! said of one run of a state is true of every other run of it, so a call shows its clauses of one
//! run only.
//!
//! | Lemma | Where | A false statement that it refuses |
//! | --- | --- | --- |
//! | `lemma_has_run` | proved in `has_run` | an `is_run` that asks a trusted row, or that a unit has two host kernels' values at once |
//! | `lemma_two_alike` | proved in `first` | two runs of one state with other rows, table, outputs, logs or records |
//! | `lemma_path_of_run` | proved in `path` from `path/run_half.rs` | a path that keeps its groups and whose run has another log |
//! | `lemma_slots_of_run` | proved in `slots` | a slot is written while an upload of an earlier record may read it |
//! | `lemma_<clause>_alike` | the clause's own | a clause that reads the trace, a memory or an inner value: it would be true of one run and false of another |
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::proved::slots::lemma_slots_alike;
#[cfg(verus_keep_ghost)]
use super::super::proved::learned_kept::lemma_learned_alike;
#[cfg(verus_keep_ghost)]
use super::super::proved::requests::lemma_requests_alike;
#[cfg(verus_keep_ghost)]
use super::super::proved::records::lemma_records_alike;
#[cfg(verus_keep_ghost)]
use super::super::proved::readouts_run::lemma_emitted_alike;
#[cfg(verus_keep_ghost)]
use super::super::proved::path::lemma_path_of_run;
#[cfg(verus_keep_ghost)]
use super::super::proved::names::lemma_names_alike;
#[cfg(verus_keep_ghost)]
use super::super::proved::host::lemma_sources_alike;
#[cfg(verus_keep_ghost)]
use super::super::proved::first::lemma_two_alike;
#[cfg(verus_keep_ghost)]
use super::super::proved::stitched::lemma_clients_alike;
use super::super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{runs_agree_on_path, same_shape};
use coral_runtime_execution::session::path::view::PathView;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

/// **One call**: the session before and after it, with a run of each. Either run may be any run of
/// its state.
#[verifier::reject_recursive_types(W)]
pub(crate) ghost struct SessionTransition<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> {
    /// The session before the call.
    pub(crate) old: ExecutionState<'a, P, L, R, F, B, K, W>,
    /// The session after it.
    pub(crate) new: ExecutionState<'a, P, L, R, F, B, K, W>,
    /// A run of the state before the call.
    pub(crate) w: Served,
    /// A run of the state after the call. The lemmas on a call that adds steps or requests read it
    /// (`turned`). The contract of a call and a turn of `theorem_session_life` say what the call
    /// did without naming a run after it, and write `w` here.
    pub(crate) w2: Served,
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> SessionTransition<'a, P, L, R, F, B, K, W> {
    /// The invariant held before the call, and `w` is a run of that state.
    pub(in crate::execution_state) open spec fn before(self) -> bool {
        self.old.holds() && self.old.is_run(self.w)
    }

    /// `before` holds, and `w2` is a run of the state after the call. `lemma_has_run` shows that
    /// there is one.
    pub(in crate::execution_state) open spec fn turned(self) -> bool {
        self.before() && self.new.is_run(self.w2)
    }

    /// What is kept of passes is what was kept, or belongs to passes on the old list.
    pub(in crate::execution_state) open spec fn passes_kept(self) -> bool {
        self.new.passes == self.old.passes || passes_right(
            self.new.passes@,
            self.old.path.view().lists.2,
            self.old.path.startup().served().raw(),
        )
    }

    /// The rule's links, which no call changes.
    pub(in crate::execution_state) open spec fn links(self) -> LinksV {
        self.old.links()
    }

    /// What the readouts of the state after the call are judged against.
    pub(in crate::execution_state) open spec fn seen(self) -> SeenOutputs {
        SeenOutputs {
            served: self.new.stitched(self.w2),
            links: self.new.links(),
            schema: self.new.handle.steps().schema(),
        }
    }
}

/// **Two runs of one state differ only in the world**: the trace and what the kernels computed.
/// Their records have the same units and events, which the plans fix.
#[verifier::opaque]
pub(crate) open spec fn alike(a: Served, b: Served) -> bool {
    &&& a.d == b.d && a.sem == b.sem && a.m == b.m
    &&& a.r.step_graph == b.r.step_graph && a.r.ingress == b.r.ingress && a.r.engine_fed
        == b.r.engine_fed && a.r.weights == b.r.weights
    &&& a.r.emitted == b.r.emitted && runs_agree_on_path(a.r, b.r) && same_shape(a.r, b.r)
}

/// **The invariant, from the clauses without a run and those of one run.** Every call ends its
/// proof with this.
pub(in crate::execution_state) proof fn lemma_holds_from_one<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served)
    requires
        s.state_holds(),
        s.is_run(w),
        s.run_holds(w),
    ensures
        s.holds(),
{
    assert forall|b: Served| #[trigger] s.is_run(b) implies s.run_holds(b) by {
        lemma_two_alike::<P, L, R, F, B, K, W>(s, w, b);
        let (p, h, rule) = (s.session(), s.handle, s.path.startup().step_rule());
        assert(h.inv() && h.rule() == rule && path_state(s.path.view(), b.d) && is_run_of_path(
            s.path.view(),
            b.d,
            b.r,
        )) by {
            reveal(ExecutionState::state_holds);
            reveal(ExecutionState::is_run);
            reveal(engine_right);
        }
        reveal(ExecutionState::run_holds);
        lemma_path_of_run::<B, K>(s.path.view(), b.d, b.r);
        lemma_emitted_alike::<B, K>(p, w, b, s.reads.collected());
        lemma_clients_alike::<P, L, R, F, B, K, W>(s, w, b);
        lemma_requests_alike::<L, R>(h, w, b, rule);
        lemma_learned_alike::<P, L, R, F, B, K, W>(s, w, b);
        lemma_records_alike::<B, K>(s.path.view(), w, b);
        super::super::proved::records_upload::past::lemma_tables_alike::<B, K>(
            s.path.view(),
            s.written(),
            w,
            b,
        );
        lemma_names_alike::<B, K>(p, w, b, s.path.view().lists.2.len());
        lemma_slots_alike::<B, K>(p, w, b);
        lemma_sources_alike::<B, K>(p, w, b);
    }
}

} // verus!
