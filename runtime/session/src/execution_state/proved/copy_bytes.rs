//! **Whose record on the copies' queue it is, and which bytes it names**
//! (`concurrent_copies::cross_stream_one_is_copy`), from what the session notes of its records
//! (`pages_named`).
//!
//! What a listed record is noted as is its plan's kind (`names_right`), also for one that failed
//! half way. By that kind either all of its calls on the GPU are copies of host cache slots, or
//! none is. So of two entries on the two queues exactly one is of a record that copies.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::pages_named::{is_copying, pages_named};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    concurrent_copies::{cross_stream_one_is_copy, PageAt},
    names::{in_session::lemma_kinds_lines, items::record_kind},
    rules::replays_match::lemma_session_copies_alone,
    session_run::session_runs,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, Args, DeviceId};
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::is_host;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **Of two entries of a GPU on its two queues, one is of a record that the session notes as a
/// copy, and the other is not.**
pub(in crate::execution_state) proof fn lemma_cross_stream_one_is_copy<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    args: Args,
    own: spec_fn(DeviceId, PageAt) -> ISet<Addr>,
)
    requires
        s.holds() && s.is_run(w),
        session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r),
    ensures
        cross_stream_one_is_copy(w.d, w.r, pages_named(s.copied(), args, own)),
{
    let (h, z, r) = (s.session(), s.copied(), w.r);
    let named = pages_named(z, args, own);
    reveal(cross_stream_one_is_copy);
    assert forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        !is_host(w.d.devices, dev) && #[trigger] logged(r.logs, dev, n1, e1) && #[trigger] logged(
            r.logs,
            dev,
            n2,
            e2,
        ) && entry_stream(r.logs[dev][n1]) != entry_stream(
            r.logs[dev][n2],
        ) implies named.copies.contains(e1.step as int) != named.copies.contains(
        e2.step as int,
    ) by {
        lemma_session_copies_alone(
            h,
            s.path.startup().served().pe(),
            w.d,
            r,
            dev,
            (n1, n2),
            (e1, e2),
        );
        lemma_noted_kind(s, w, e1.step as int);
        lemma_noted_kind(s, w, e2.step as int);
    }
}

/// A listed record is noted as a copy exactly where its plan is one that copies.
pub(super) proof fn lemma_noted_kind<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: int)
    requires
        s.holds() && s.is_run(w),
        0 <= k < s.session().lists.2.len(),
    ensures
        is_copying(s.copied(), k) == (
        s.session().opened.0.spec_plans()[s.session().lists.2[k].plan as int].spec_plan_invocation_kind() is Copies),
{
    let h = s.session();
    assert(s.run_holds(w));
    assert(names_right(h, w, h.lists.2.len())) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_names_right_at(h, w, h.lists.2.len(), k as nat);
    lemma_kinds_lines(h, k as nat);
    assert(record_kind(h.kinds[k])
        == h.opened.0.spec_plans()[h.lists.2[k].plan as int].spec_plan_invocation_kind());
    assert(h.kinds.len() == h.lists.2.len()) by {
        reveal(ExecutionState::state_holds);
        reveal(written_right);
    }
}

} // verus!
