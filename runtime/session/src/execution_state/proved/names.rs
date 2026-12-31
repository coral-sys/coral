//! **The names of the records, of another run, over a quiet call and at the open**. `names_right`
//! reads the submitted list, the kinds, the opened plans, the schema and the links of the session,
//! and of a run its step graph alone, so a call that submits nothing keeps it (`lemma_names_same`).
//! At the open there is one record, the load, which names the load step.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::open::*;
use super::super::steps::quiet::*;
use super::super::steps::run::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::{
    kinds_opened_to, lemma_ends_lines, lemma_kinds_lines, lemma_names_same, lemma_all_give_lines,
    lemma_recorded_lines, names_recorded, batched_requests_end_right, batched_requests_all_give,
    batched_requests_rows_served, lemma_rows_served_lines,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::plan_takes::opened_kind;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::staged::ends_staged;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    in_session::kept_for, lemma_named_lines, lemma_batched_requests_lines, load_names,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{keys_opened, opened_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::kinds_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_later_parts;
use coral_runtime_execution::session::path::calls::InvocationSteps;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::lemma_load_listed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
use coral_plan_ir::data::DeploymentData;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::plans_run;
use vstd::prelude::*;

verus! {

/// `names_right`, for another run.
pub(in crate::execution_state) proof fn lemma_names_alike<B: Backend, K: HostKernel<B>>(
    p: SessionParts<'static, B, K>,
    a: Served,
    b: Served,
    next: nat,
)
    requires
        alike(a, b),
        names_right(p, a, next),
    ensures
        names_right(p, b, next),
{
    reveal(alike);
    lemma_names_kept(p, p, a, b, next);
}

/// `names_right` of a session with the same records, plans, schema and links, whose run has the
/// same step graph.
proof fn lemma_names_kept<B: Backend, K: HostKernel<B>>(
    p0: SessionParts<'static, B, K>,
    p1: SessionParts<'static, B, K>,
    a: Served,
    b: Served,
    next: nat,
)
    requires
        names_right(p0, a, next),
        p1.lists.2 == p0.lists.2 && p1.kinds == p0.kinds && p1.opened == p0.opened,
        p1.steps.schema() == p0.steps.schema() && p1.links == p0.links,
        b.r.step_graph == a.r.step_graph,
    ensures
        names_right(p1, b, next),
{
    reveal(names_right);
    assert forall|k: nat| k < next implies #[trigger] names_recorded(p1, b.r, k) && kinds_opened_to(
        p1,
        k,
    ) && batched_requests_end_right(p1, b.r, k) && batched_requests_all_give(p1, k)
        && batched_requests_rows_served(p1, b.r, k) by {
        assert(names_recorded(p0, a.r, k));
        lemma_names_same(p0, p1, a.r, b.r, k);
    }
}

/// After a call that submits nothing the names still give the same steps.
pub(in crate::execution_state) proof fn lemma_quiet_names<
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
        t.turned(),
        quiet_beside(t),
        same_steps_run(t.w, t.w2),
    ensures
        names_right(t.new.session(), t.w2, t.new.path.view().lists.2.len()),
{
    let (p0, p1) = (t.old.path.view(), t.new.path.view());
    assert(names_right(t.old.session(), t.w, p0.lists.2.len())) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    reveal(quiet_beside);
    lemma_later_parts(p0, p1);
    assert(t.w2.r.step_graph == t.w.r.step_graph) by {
        reveal(same_steps_run);
    }
    lemma_names_kept(t.old.session(), t.new.session(), t.w, t.w2, p0.lists.2.len());
}

/// The load record names the load step alone.
pub(in crate::execution_state) proof fn lemma_open_names<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, o: OpenedWith<B, K>, w: Served)
    requires
        opened(s, o),
        s.is_run(w),
        path_holds(s.path.view(), w.d, w.r),
    ensures
        names_right(s.session(), w, s.path.view().lists.2.len()),
{
    let (p, h) = (s.path.view(), s.session());
    lemma_one_record(s, o);
    let x = p.lists.2[0];
    lemma_load_kind(p, w);
    lemma_named_lines(x, 0, SubmittedAs::Load, kept_for(h, 0));
    lemma_batched_requests_lines(w.r.step_graph, h.steps.schema(), SubmittedAs::Load);
    assert(ends_staged(w.r.step_graph, h.links, SubmittedAs::Load)) by {
        reveal(ends_staged);
    }
    reveal(coral_runtime_execution::session::names::rows_run);
    lemma_recorded_lines(h, w.r, 0);
    lemma_kinds_lines(h, 0);
    lemma_ends_lines(h, w.r, 0);
    lemma_all_give_lines(h, 0);
    lemma_rows_served_lines(h, w.r, 0);
    reveal(names_right);
}

/// A session that was just opened has one record, whole, with the steps and the names of a load.
pub(in crate::execution_state) proof fn lemma_one_record<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, o: OpenedWith<B, K>)
    requires
        opened(s, o),
    ensures
        s.kinds@ == seq![SubmittedAs::Load],
        s.path.view().next == 1 && s.path.view().lists.2.len() == 1,
        s.path.view().lists.2[0].steps == seq![StepId(0)] && s.path.view().lists.2[0].names
            == load_names(),
{
    reveal(opened);
    lemma_load_listed(
        o.path,
        o.tables,
        InvocationSteps { steps: seq![StepId(0)], names: load_names() },
    );
}

/// Record 0 runs the load plan, which opened to the load kind.
pub(super) proof fn lemma_load_kind<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, w: Served)
    requires
        path_holds(p, w.d, w.r),
        p.lists.2.len() >= 1,
    ensures
        p.opened.0.spec_plans()[p.lists.2[0].plan as int].spec_plan_invocation_kind() is Load,
{
    lemma_path(p, w.d, w.r);
    lemma_state(p, w.d);
    lemma_records_are(p.lists.2, w.r);
    assert(p.lists.2[0].plan == w.r.invocations[0].plan);
    assert(p.lists.2[0].plan < w.d.plans.len()) by {
        reveal(plans_run);
    }
    reveal(opened_ok);
    reveal(keys_opened);
    reveal(kinds_opened);
    let x = p.lists.2[0].plan as int;
    assert(p.opened.1.raw.plans@.len() == w.d.plans.len()) by {
        reveal(DeploymentData::den);
    }
    assert(p.opened.0.spec_plans()[x].spec_plan_invocation_kind() == opened_kind(
        p.opened.1.raw,
        x,
        true,
        p.opened.0.spec_plans()[x].spec_one_request(),
    ));
}

} // verus!
