//! **The stitched run of a session, over a call that adds no step and no request.** Its steps and
//! its table are the old ones, so what the readouts and the delivery say of it stays, and so does
//! what the session keeps of its later runs. The clauses about outputs and about delivery are
//! stated of that run (`ExecutionState::stitched`). A call's own lemma shows them of the run before
//! the call, and the lemmas here carry them over.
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
use super::super::preempt::{may_resume, none_preempted, runs_right, delivered_matches_outputs};
use super::super::preempt::Runs;
use super::super::steps::propose::*;
use super::super::steps::quiet::*;
use super::super::steps::run::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::run_later;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::clients::lemma_run_same;
#[cfg(verus_keep_ghost)]
use super::handed::lemma_delivery_later;
#[cfg(verus_keep_ghost)]
use super::passed::lemma_passed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_same_records;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::lemma_outputs_later;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::lemma_table_placed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::step_records::{lemma_in_turn_same, steps_in_turn};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::steps_right;
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::grows::{
    lemma_stitched_steps, lemma_stitched_still,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::stitch::lemma_stitched_none;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::{
    preemption::{kept_noted, lemma_kept_noted_grows},
    later_of, later_right, steps_placed, stitched,
};
use coral_runtime_plugin::plugin::request_map::resumption::ResumedRuns;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{records_extend, requests_kept, run_extends, same_inputs};
use coral_runtime_session_tables::lineage::LineageLog;
use coral_spec::model::eval::CodecEnv;
use coral_runtime_plugin::plugin::step_rule::Deliveries;
use coral_spec::serving::links::LinksV;
use coral_spec::serving::request::{ReqId, ReqInput};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Two runs with the same steps
/// `w2` has the steps and the table of `w`, under a run that goes on: it may only have more records
/// and outputs.
pub(in crate::execution_state) open spec fn same_graph(w: Served, w2: Served) -> bool {
    run_later(w, w2) && w2.m == w.m && w2.r.step_graph == w.r.step_graph
}

/// The stitched run of `w2` has the steps and the table of the stitched run of `w`, and the later
/// runs are right as they were.
pub(in crate::execution_state) proof fn lemma_stitched_on(
    w: Served,
    w2: Served,
    l: LinksV,
    a: ResumedRuns,
)
    requires
        later_right(w, l, a) && steps_placed(w) && same_graph(w, w2),
    ensures
        later_right(w2, l, a) && same_graph(stitched(w, l, a), stitched(w2, l, a)),
{
    reveal(run_later);
    lemma_stitched_still(w, w2, l, a);
    let (z, z2) = (stitched(w, l, a), stitched(w2, l, a));
    assert(run_extends(z.r, z2.r)) by {
        reveal(run_extends);
        reveal(same_inputs);
        lemma_stitched_steps(w, l, a);
        assert(z.r.step_graph.steps.is_prefix_of(z2.r.step_graph.steps));
    }
    assert(requests_kept(z.m, z2.m)) by {
        reveal(requests_kept);
    }
}

/// `outputs_right`, of a run with the same steps and as many records.
pub(in crate::execution_state) proof fn lemma_outputs_same(x: Readouts, v: SeenOutputs, w2: Served)
    requires
        outputs_right(x, v),
        same_graph(v.served, w2) && w2.r.invocations.len() == v.served.r.invocations.len(),
    ensures
        outputs_right(x, SeenOutputs { served: w2, links: v.links, schema: v.schema }),
{
    reveal(run_later);
    assert(steps_in_turn(w2.r)) by {
        reveal(outputs_right);
        reveal(run_extends);
        reveal(records_extend);
        lemma_in_turn_same(v.served.r, w2.r);
    }
    lemma_outputs_later(x, v, w2);
}

/// The records take the stitched run's steps in turn exactly when they take the run's.
pub(in crate::execution_state) proof fn lemma_stitched_turns(w: Served, l: LinksV, a: ResumedRuns)
    ensures
        steps_in_turn(stitched(w, l, a).r) == steps_in_turn(w.r),
{
    let z = stitched(w, l, a);
    lemma_stitched_steps(w, l, a);
    if steps_in_turn(w.r) {
        lemma_in_turn_same(w.r, z.r);
    }
    if steps_in_turn(z.r) {
        lemma_in_turn_same(z.r, w.r);
    }
}

// ---------------------------------------------------------------- Of a session
/// **Each step of the run belongs to at most one request**, and the later runs are right. This is
/// what every lemma here reads of a session.
pub(in crate::execution_state) proof fn lemma_runs_placed<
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
        s.run_holds(w),
    ensures
        steps_placed(w),
        later_right(w, s.links(), s.later()),
{
    let (h, rule) = (s.handle, s.path.startup().step_rule());
    assert(h.inv()) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    h.lemma_steps();
    assert(requests_right(h.steps(), w, rule) && later_right(w, s.links(), s.later())) by {
        reveal(ExecutionState::run_holds);
    }
    reveal(requests_right);
    reveal(steps_right);
    lemma_table_placed(h.steps(), w, s.links());
}

/// **The clauses about outputs, delivery and later runs, of another run of one state.**
pub(in crate::execution_state) proof fn lemma_clients_alike<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, b: Served)
    requires
        s.state_holds(),
        s.run_holds(w),
        alike(w, b),
    ensures
        outputs_right(
            s.reads,
            SeenOutputs {
                served: s.stitched(b),
                links: s.links(),
                schema: s.handle.steps().schema(),
            },
        ),
        delivery_right(s.delivery, s.handle, s.stitched(b)),
        later_right(b, s.links(), s.later()),
{
    let v = SeenOutputs {
        served: s.stitched(w),
        links: s.links(),
        schema: s.handle.steps().schema(),
    };
    lemma_runs_placed::<P, L, R, F, B, K, W>(s, w);
    assert(same_graph(w, b) && b.r.invocations.len() == w.r.invocations.len()) by {
        reveal(alike);
        reveal(run_later);
        lemma_same_records(w.r, b.r);
        lemma_run_same(w.r, b.r);
        reveal(requests_kept);
    }
    lemma_stitched_on(w, b, s.links(), s.later());
    assert(outputs_right(s.reads, v) && delivery_right(s.delivery, s.handle, v.served)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_outputs_same(s.reads, v, s.stitched(b));
    lemma_delivery_later::<L::Ops, R, W>(s.delivery, s.handle, v.served, s.stitched(b));
}

/// **After a call that adds no step and preempts no request**: the stitched run before it goes on
/// to the one after it.
pub(in crate::execution_state) proof fn lemma_same_stitched<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, w2: Served)
    requires
        t.before(),
        same_steps_run(t.w, w2),
        run_later(t.w, w2),
        t.new.links() == t.old.links() && t.new.runs == t.old.runs,
    ensures
        same_graph(t.old.stitched(t.w), t.new.stitched(w2)) && t.new.stitched(
            w2,
        ).r.invocations.len() == t.old.stitched(t.w).r.invocations.len(),
        later_right(w2, t.new.links(), t.new.later()),
{
    assert(t.old.run_holds(t.w));
    lemma_runs_placed::<P, L, R, F, B, K, W>(t.old, t.w);
    reveal(same_steps_run);
    lemma_stitched_on(t.w, w2, t.old.links(), t.old.later());
}

/// The same after a pass, which submits a record that runs no step.
pub(in crate::execution_state) proof fn lemma_passed_stitched<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.turned(),
        passed_out(t, s),
        run_later(t.w, t.w2),
    ensures
        same_graph(t.old.stitched(t.w), t.new.stitched(t.w2)),
        later_right(t.w2, t.new.links(), t.new.later()),
{
    lemma_passed(t, s);
    assert(t.old.run_holds(t.w));
    lemma_runs_placed::<P, L, R, F, B, K, W>(t.old, t.w);
    assert(t.new.runs == t.old.runs && t.new.table == t.old.table) by {
        reveal(passed_out);
    }
    assert(t.w2.m == t.w.m && t.w2.r.step_graph == t.w.r.step_graph) by {
        reveal(ExecutionState::is_run);
    }
    lemma_stitched_on(t.w, t.w2, t.old.links(), t.old.later());
}

/// `lemma_same_stitched` of a call that submits nothing.
pub(in crate::execution_state) proof fn lemma_quiet_stitched<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, w2: Served)
    requires
        t.before(),
        quiet(t),
        same_steps_run(t.w, w2),
        run_later(t.w, w2),
    ensures
        later_right(w2, t.new.links(), t.new.later()),
{
    assert(t.new.links() == t.old.links() && t.new.runs == t.old.runs) by {
        reveal(quiet);
        reveal(quiet_beside);
    }
    lemma_same_stitched::<P, L, R, F, B, K, W>(t, w2);
}

// ---------------------------------------------------------------- The numbers
/// **The numbers of the later runs stay right when more is asked**: a request that was admitted
/// since has a number that had not been drawn before.
proof fn lemma_runs_kept(
    r: Runs,
    whose: Map<u64, u64>,
    allowed: bool,
    asked: Map<ReqId, ReqInput>,
    next: u64,
    asked2: Map<ReqId, ReqInput>,
    next2: u64,
)
    requires
        runs_right(r, whose, allowed, asked, next),
        next <= next2,
        forall|q: ReqId| #[trigger] asked.contains_key(q) ==> asked2.contains_key(q),
        forall|q: ReqId| #[trigger] asked2.contains_key(q) ==> asked.contains_key(q) || next <= q.0,
    ensures
        runs_right(r, whose, allowed, asked2, next2),
{
    reveal(runs_right);
    assert forall|c: ReqId, k: int| 0 <= k < later_of(r.later@, c).len() implies ({
        let p = (#[trigger] later_of(r.later@, c)[k]).run;
        !asked2.contains_key(p) && p.0 < next2 && whose.contains_key(p.0) && whose[p.0] == c.0
    }) by {
        let p = later_of(r.later@, c)[k].run;
        assert(!asked.contains_key(p) && p.0 < next);
    }
}

/// The clause about them, after a call that submits nothing.
pub(in crate::execution_state) proof fn lemma_quiet_later<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.before(),
        quiet(t),
    ensures
        runs_right(
            t.new.runs,
            t.new.handle.outputs().client_by_later_run(),
            may_resume(t.new.links()),
            t.new.delivery.emitter().submitted(),
            t.new.delivery.emitter().next_id(),
        ),
{
    let (e0, e1) = (t.old.delivery.emitter(), t.new.delivery.emitter());
    reveal(quiet);
    reveal(quiet_beside);
    assert(runs_right(
        t.old.runs,
        t.old.handle.outputs().client_by_later_run(),
        may_resume(t.old.links()),
        e0.submitted(),
        e0.next_id(),
    )) by {
        reveal(ExecutionState::state_holds);
    }
    Emitter::lemma_extends_next(&e0, &e1);
    Emitter::lemma_extends_admitted(&e0, &e1);
    lemma_runs_kept(
        t.old.runs,
        t.old.handle.outputs().client_by_later_run(),
        may_resume(t.old.links()),
        e0.submitted(),
        e0.next_id(),
        e1.submitted(),
        e1.next_id(),
    );
}

/// **The tokens of the later runs stay their clients' outputs**: each registered request keeps its
/// line, and a new one is no later run.
pub(in crate::execution_state) proof fn lemma_quiet_delivered<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.before(),
        quiet(t),
    ensures
        delivered_matches_outputs(
            t.new.later(),
            t.new.handle.steps().requests(),
            t.new.path.startup().served().pe().codecs,
        ),
{
    let (a, x, y) = (
        t.old.later(),
        t.old.handle.steps().requests(),
        t.new.handle.steps().requests(),
    );
    lemma_quiet_later::<P, L, R, F, B, K, W>(t);
    reveal(quiet);
    reveal(quiet_beside);
    assert(delivered_matches_outputs(a, x, t.old.path.startup().served().pe().codecs)) by {
        reveal(ExecutionState::state_holds);
    }
    assert forall|c: ReqId, k: int|
        0 <= k < later_of(a, c).len() && y.reqs.contains_key(
            (#[trigger] later_of(a, c)[k]).run,
        ) implies x.reqs.contains_key(later_of(a, c)[k].run) by {
        reveal(runs_right);
    }
    reveal(delivered_matches_outputs);
}

/// **What each later run was noted with stays the beginning of what its client had**: the history
/// only grows.
pub(in crate::execution_state) proof fn lemma_quiet_noted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.before(),
        quiet(t),
    ensures
        kept_noted(t.new.later(), t.new.delivery.history()),
{
    reveal(quiet);
    assert(kept_noted(t.old.later(), t.old.delivery.history())) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_kept_noted_grows(t.old.later(), t.old.delivery.history(), t.new.delivery.history());
}

/// A history is the beginning of itself.
pub(super) proof fn lemma_history_later<S>(h: Deliveries<S>)
    ensures
        h.is_prefix_of(h),
{
}

/// The tokens of the later runs stay their clients' outputs when no request is new and each keeps
/// its delivered tokens.
pub(super) proof fn lemma_delivered_kept(a: ResumedRuns, x: LineageLog, y: LineageLog, cx: CodecEnv)
    requires
        delivered_matches_outputs(a, x, cx),
        forall|q: ReqId| #[trigger]
            y.reqs.contains_key(q) ==> x.reqs.contains_key(q) && y.reqs[q].delivered
                == x.reqs[q].delivered,
    ensures
        delivered_matches_outputs(a, y, cx),
{
    reveal(delivered_matches_outputs);
}

// ---------------------------------------------------------------- No request preempted
/// If no request was preempted, the stitched run is the run.
pub(super) proof fn lemma_none_stitched(w: Served, l: LinksV, r: Runs)
    requires
        none_preempted(r),
    ensures
        stitched(w, l, r.later@) == w,
        later_right(w, l, r.later@),
{
    reveal(none_preempted);
    assert forall|q: ReqId| #[trigger] later_of(r.later@, q).len() == 0 by {}
    lemma_stitched_none(w, l, r.later@);
}

/// If no request was preempted, no number is a later run's.
pub(super) proof fn lemma_none_right(
    r: Runs,
    whose: Map<u64, u64>,
    allowed: bool,
    asked: Map<ReqId, ReqInput>,
    next: u64,
    t: LineageLog,
    cx: CodecEnv,
)
    requires
        none_preempted(r) && whose == Map::<u64, u64>::empty(),
        forall|q: ReqId| !#[trigger] t.reqs.contains_key(q),
    ensures
        runs_right(r, whose, allowed, asked, next),
        delivered_matches_outputs(r.later@, t, cx),
{
    reveal(none_preempted);
    assert forall|q: ReqId| #[trigger] later_of(r.later@, q).len() == 0 by {}
    reveal(runs_right);
    reveal(delivered_matches_outputs);
}

} // verus!
