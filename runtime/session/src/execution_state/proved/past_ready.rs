//! **An op of a plan invocation may be read on its own past** (`lemma_reads_log`): what
//! `records_upload::past` asks of a reader, from the session at a read, verified startup's facts,
//! the session's rules and the rows about what ran. And what the op's record was checked with is
//! noted. Nothing here rests on a run in which no two calls race.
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
use super::records_upload::past::Reader;
#[cfg(verus_keep_ghost)]
use super::{
    host_lines::lemma_host_work_fits_session,
    names::lemma_load_kind,
    records::lemma_logged_listed,
    records_upload::past::{noted, path_read, reads_log, runs_steps, tables_kept},
    records_upload_staged::lemma_copies_ask_none,
    slots::lemma_plan_facts,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    concurrent_copies::pre_and_apart,
    log_read::lemma_session_log_readable,
    path::groups::path_holds,
    producer::{open_rules, plans_accepted, ran_physical},
    session_run::session_runs,
    upload_fit::log_there::log_readable,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::off_step_stream;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::is_host;
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{engine_duties, logged, op_ref};
use vstd::prelude::*;

verus! {

/// Op `at.0` as a reader, seen from op `at.1`. `e` is its GPU and its entry in that GPU's log.
pub(in crate::execution_state) open spec fn reader_of<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, at: (int, int), e: (DeviceId, int)) -> Reader {
    Reader {
        ran: s.session().sides.ran(),
        side: s.session().uses,
        i: at.0,
        n: at.1,
        g: e.0,
        m: e.1,
    }
}

/// **The logs of the session's run can be read**, once for all its ops.
pub(in crate::execution_state) proof fn lemma_logs_read<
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
        read_at(s, w, k) && startup_facts(s, ck),
        session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r) && open_rules(
            s.session(),
            w.d,
            w.r,
        ),
        ran_physical(s.session(), w.d, w.r) && engine_duties(w.d, w.r),
    ensures
        log_readable(w.d, w.r, s.session().sides.ran(), s.session().uses),
{
    let (h, pe) = (s.session(), s.path.startup().served().pe());
    lemma_host_work_fits_session(s, w, k, ck);
    s.path.lemma_view_opened();
    assert(plans_accepted(h.opened.1.raw, pe)) by {
        reveal(startup_facts);
    }
    coral_runtime_execution::session::session_run::lemma_session_runs(h, pe, w.d, w.r);
    assert(k < w.r.invocations.len()) by {
        lemma_read_counted(s, w, k);
    }
    lemma_session_log_readable(h, pe, w.d, w.r, k);
}

/// The last record that was read is one of the run's.
proof fn lemma_read_counted<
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
        k < w.r.invocations.len(),
{
    let (p, d, r) = (s.path.view(), w.d, w.r);
    assert(s.state_holds() && s.run_holds(w));
    assert(path_holds(p, d, r)) by {
        reveal(ExecutionState::run_holds);
    }
    coral_runtime_execution::session::path::groups::lemma_path(p, d, r);
    coral_runtime_execution::session::path::groups::lemma_state(p, d);
    coral_runtime_execution::session::session_run::lemma_records_are(p.lists.2, r);
    coral_runtime_runner::runner::record::listed::owners::lemma_listed_number(
        p.host,
        p.sides,
        p.lists,
        d,
    );
    reveal(ExecutionState::state_holds);
    reveal(numbers_right);
}

/// **Op `at.0`, of a record that runs steps, may read its GPU's log, and what its record was
/// checked with is noted.** `at.1`: the op from which it is seen. `e`: its GPU and its entry there,
/// on the steps' queue.
pub(in crate::execution_state) proof fn lemma_reads_log<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, at: (int, int), e: (DeviceId, int))
    requires
        s.holds() && s.is_run(w) && log_readable(
            w.d,
            w.r,
            s.session().sides.ran(),
            s.session().uses,
        ),
        0 <= at.0 <= at.1 < w.r.trace.ops.len() && pre_and_apart(w.d, w.r, at.1),
        logged(w.r.logs, e.0, e.1, op_ref(w.r.trace.ops[at.0])) && !is_host(w.d.devices, e.0)
            && !off_step_stream(w.r.logs[e.0][e.1]),
        runs_steps(
            s.path.view().opened.0.spec_plans()[w.r.invocations[w.r.trace.ops[at.0].step as int].plan as int].spec_plan_invocation_kind(),
        ),
    ensures
        reads_log(s.path.view(), w.d, w.r, reader_of(s, at, e)),
        noted(s.path.view(), s.written(), w.d, w.r, w.r.trace.ops[at.0].step as int),
{
    let (p, d, r) = (s.path.view(), w.d, w.r);
    let (o, k) = (op_ref(r.trace.ops[at.0]), r.trace.ops[at.0].step as int);
    assert(s.state_holds() && s.run_holds(w));
    assert(path_holds(p, d, r) && tables_kept(p, s.written(), d, r)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_plan_facts(s, w);
    assert(readout_facts(p.opened.1.raw) && path_read(p, d, r));
    coral_runtime_execution::session::path::groups::lemma_path(p, d, r);
    lemma_copies_ask_none(p, d);
    lemma_logged_listed(p, d, r, e, o);
    coral_runtime_execution::session::session_run::lemma_records_are(p.lists.2, r);
    assert(p.lists.2[k].plan == r.invocations[k].plan);
    if k == 0 {
        lemma_load_kind(p, w);
    }
    assert(noted(p, s.written(), d, r, k)) by {
        reveal(tables_kept);
        assert(runs_steps(
            p.opened.0.spec_plans()[p.lists.2[k].plan as int].spec_plan_invocation_kind(),
        ));
    }
}

} // verus!
