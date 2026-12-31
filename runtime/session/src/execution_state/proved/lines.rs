//! Which session the open lines speak of, and that the run's values are the ones it knows. The
//! statements are in `steps::lines`.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::lines::*;
use super::super::*;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
use coral_runtime_execution::session::control::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::fed_ingress::fed_at_input;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::leaf_value_rules;
use coral_runtime_execution::session::opened::CheckedLoadPlan;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened::leaf_shapes;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup_gives::lemma_startup_env;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{holds_run, lemma_holds_run_intro};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::serves::opened_with;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::{
    lemma_opened_here_of, lemma_records_are, lemma_session_holds, lemma_session_holds_intro,
    lemma_session_values_of, meaning_stays, opened_here, session_runs, session_values,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::step_records::steps_in_turn;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{lemma_clauses, rows_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::lemma_runs_on;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{record_below, run_matches_log_inputs};
use vstd::prelude::*;

verus! {

/// **The tokens that the run took in are those of the session's lines**, and the engine fed the
/// ones that the lines call fed.
proof fn lemma_rows_known<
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
        s.is_run(w),
        s.run_holds(w),
    ensures
        ({
            let (h, t) = (
                s.session(),
                record_below(s.session().steps.requests(), w.r.step_graph.steps.len()),
            );
            &&& run_matches_log_inputs(w.r, h.links, h.fixed_at_startup.sem.codecs, t)
                && fed_at_input(w.r, h.links, t)
            &&& host_values_named(h, w.r) && w.r.emitted == h.emitted && h.fixed_at_startup.sem
                == w.sem
        }),
{
    let rule = s.path.startup().step_rule();
    assert(requests_right(s.handle.steps(), w, rule)) by {
        reveal(ExecutionState::run_holds);
    }
    reveal(requests_right);
    lemma_clauses::<L::Ops, R>(s.handle.steps(), w, rule);
    reveal(rows_right);
    reveal(ExecutionState::is_run);
}

/// The run's logs, steps and records are what the session's sides and lineage hold.
pub(super) proof fn lemma_run_held<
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
        path_holds(s.path.view(), w.d, w.r),
    ensures
        holds_run(&s.session().sides, &s.session().steps, w.d, w.r),
{
    let (p, h) = (s.path.view(), s.handle);
    lemma_path(p, w.d, w.r);
    lemma_state(p, w.d);
    lemma_runs_on(p.sides, w.d);
    assert(h.inv() && s.ran() <= h.steps().step_graph().steps.len() && h.steps().no_group_crosses(
        s.ran(),
    )) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    h.lemma_steps();
    assert(w.r.step_graph.steps.is_prefix_of(h.steps().step_graph().steps)
        && w.r.step_graph.steps.len() == s.ran() && w.r.step_graph.group
        == h.steps().step_graph().group) by {
        reveal(ExecutionState::is_run);
    }
    lemma_holds_run_intro(&p.sides, &h.steps(), w.d, w.r);
}

/// The plans were opened over this deployment, by the rule whose edges the lineage's graph has.
proof fn lemma_here<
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
        opened_here(s.session(), s.path.startup().served().pe(), s.path.startup().served().d()),
{
    let (h, startup) = (s.session(), s.path.startup());
    let v = startup.served();
    assert(path_state(s.path.view(), v.d()) && engine_right(
        s.handle,
        s.policy,
        startup.step_rule(),
        startup.opened_from().row_shape,
        s.ran(),
    )) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_state(s.path.view(), v.d());
    s.path.lemma_view_opened();
    reveal(engine_right);
    lemma_opened_here_of(h, v.pe(), v.d());
}

/// **What the session submitted is what the run ran**, at the opened weights and meaning, for the
/// session of this startup.
pub(in crate::execution_state) proof fn lemma_session_lines<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        read_at(s, w, k),
        startup_facts(s, ck),
    ensures
        k < w.r.invocations.len(),
        w.d == s.path.startup().served().d(),
        session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r),
        meaning_stays(s.session(), s.path.startup().served().pe(), w.r),
        s.session().fixed_at_startup.sem == w.sem,
        opened_with::<L, R, B, K, F>(
            s.path.startup().served(),
            s.path.startup().step_rule(),
            s.session(),
            (
                s.path.startup().spec_opened_plans().spec_checked_checkpoint(),
                s.path.startup().opened_from().load_plan,
                ck,
            ),
        ),
{
    let (p, h, startup) = (s.path.view(), s.session(), s.path.startup());
    let v = startup.served();
    assert(s.run_holds(w));
    assert(path_holds(p, w.d, w.r) && outputs_right(
        s.reads,
        SeenOutputs { served: s.stitched(w), links: s.links(), schema: s.handle.steps().schema() },
    )) by {
        reveal(ExecutionState::run_holds);
    }
    assert(steps_in_turn(w.r)) by {
        reveal(outputs_right);
        super::stitched::lemma_stitched_turns(w, s.links(), s.later());
    }
    lemma_rows_known(s, w);
    lemma_run_held(s, w);
    lemma_here(s);
    lemma_path(p, w.d, w.r);
    lemma_state(p, w.d);
    lemma_records_are(p.lists.2, w.r);
    lemma_listed_number(p.host, p.sides, p.lists, w.d);
    assert(s.reads.collected() <= p.next) by {
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    s.path.lemma_view_opened();
    lemma_startup_env(v.pe());
    assert(w.d == v.d() && w.r.weights == h.fixed_at_startup.weights) by {
        reveal(ExecutionState::is_run);
    }
    assert(startup.spec_opened_plans().spec_checked_checkpoint().plan()
        == startup.opened_from().load_plan && ck.files == startup.opened_from().files) by {
        reveal(startup_facts);
        reveal(CheckedLoadPlan::checked);
    }
    lemma_session_holds_intro(h, v.pe(), w.d, w.r);
    lemma_session_holds(h, v.pe(), w.d, w.r);
    reveal(opened_with);
}

/// The tokens that the run took in, what its host units computed, and its outputs are the
/// session's.
pub(in crate::execution_state) proof fn lemma_values_lines<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k),
    ensures
        session_values(s.session(), w.r),
{
    assert(s.run_holds(w));
    lemma_rows_known(s, w);
    lemma_session_values_of(s.session(), w.r);
}

} // verus!
