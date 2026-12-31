//! **A session that went on keeps its past** (`theorem_past_stays`): where the later state is given
//! the results of the earlier one for the earlier one's records (`given_kept`), its run has the
//! earlier run's memory, up to where that one ends.
//!
//! `build::lemma_step_by_step` says it of two jobs that agree event by event. Here: two states of
//! one session do (`theorem_later_job`), the later one `grew` from the earlier.
//!
//! The later state may have done one thing to an event of the earlier one: a host read that had not
//! been made then. It changes no byte.
#[cfg(verus_keep_ghost)]
use super::build::{host_entry, is_staged_entry_of, staged_for, work_for, *};
use super::host::*;
#[cfg(verus_keep_ghost)]
use super::join::{lemma_host_row, lemma_host_trace_setup, lemma_run_facts, *};
use super::received::*;
use super::scene::*;
use super::super::steps::lines::*;
use super::*;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_sources::all_sources_in;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::row_grew;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_hosts_later, lemma_later_parts, lemma_read_ran, lemma_runs_later,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{
    hosts_ran, lemma_state, is_run_of_path, path_state,
};
use coral_runtime_runner::host_units::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::lemma_grew_facts;
use coral_runtime_runner::runner::record::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::held::logs_extended;
use coral_runtime_plugin::plugin::backend::*;
use coral_runtime_plugin::plugin::host::*;
use coral_spec::execution::host::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::records_extend;

verus! {

// ---------------------------------------------------------------- The events
/// The first `n` records of both lists have the same units and events.
pub(super) closed spec fn same_shapes(
    a: Seq<PlanInvocation>,
    b: Seq<PlanInvocation>,
    n: nat,
) -> bool {
    &&& n <= a.len() && n <= b.len()
    &&& forall|k: int| 0 <= k < n ==> (#[trigger] a[k]).units.len() == b[k].units.len()
    &&& forall|k: int, u: int|
        0 <= k < n && 0 <= u < a[k].units.len() ==> (#[trigger] a[k].units[u]).events.len()
            == b[k].units[u].events.len()
}

proof fn lemma_same_record_events(
    a: Seq<PlanInvocation>,
    b: Seq<PlanInvocation>,
    n: nat,
    k: nat,
    u: nat,
)
    requires
        same_shapes(a, b, n) && k < n && u <= a[k as int].units.len(),
    ensures
        record_events(a, k, u) == record_events(b, k, u),
    decreases u,
{
    if u > 0 {
        lemma_same_record_events(a, b, n, k, (u - 1) as nat);
        assert(a[k as int].units[u - 1].events.len() == b[k as int].units[u - 1].events.len());
    }
}

/// The same records give the same events.
proof fn lemma_same_events(a: Seq<PlanInvocation>, b: Seq<PlanInvocation>, n: nat)
    requires
        same_shapes(a, b, n),
    ensures
        run_events(a, n) == run_events(b, n),
    decreases n,
{
    if n > 0 {
        let m = (n - 1) as nat;
        lemma_same_events(a, b, m);
        assert(a[m as int].units.len() == b[m as int].units.len());
        lemma_same_record_events(a, b, n, m, a[m as int].units.len());
    }
}

/// The events of more records begin with those of fewer.
proof fn lemma_more_events(a: Seq<PlanInvocation>, n: nat, m: nat)
    requires
        n <= m <= a.len(),
    ensures
        run_events(a, n).is_prefix_of(run_events(a, m)),
    decreases m,
{
    if n < m {
        lemma_more_events(a, n, (m - 1) as nat);
        let (x, y, z) = (run_events(a, n), run_events(a, (m - 1) as nat), run_events(a, m));
        assert(z.subrange(0, x.len() as int) =~= y.subrange(0, x.len() as int));
    } else {
        assert(run_events(a, n).subrange(0, run_events(a, n).len() as int) =~= run_events(a, n));
    }
}

// ---------------------------------------------------------------- What each state gives
/// What the proof reads of one state.
// verus-lint: allow(no-new-open-spec): opaque, and open in serial/ alone, where later and told read its body.
#[verifier::opaque]
pub(super) open spec fn whole_job(c: SerialRunInputs) -> bool {
    &&& log_rules(c.d, c.r) && host_units_launch_once(c.d)
    &&& forall|e: EventRef| #[trigger]
        any_part(c.r)(e) ==> can_run(c.d, c.r)(
            e,
        )
    // Each entry of a host's log has its work.
    &&& forall|x: DeviceId, n: int, e: EventRef|
        is_host(c.d.devices, x) && #[trigger] logged(c.r.logs, x, n, e) ==> c.ran.contains_key(
            (x, n),
        )
    // Each part on a GPU was handed over.
    &&& forall|e: EventRef, x: DeviceId|
        in_range(c.r.invocations, e) && #[trigger] parts(c.d, c.r, e).contains(x) && !is_host(
            c.d.devices,
            x,
        ) ==> part_logged(
            c.r.logs,
            (e, x),
        )
        // The host's sources are on the host.
    &&& forall|k: (DeviceId, int), a: Addr|
        c.ran.contains_key(k) && #[trigger] source_byte(c.ran[k], a) is Some ==> is_host(
            c.d.devices,
            a.device,
        )
}

/// A state whose last hand-over did not fail gives `whole_job`.
pub(super) proof fn lemma_whole_job<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, ck: Checkpoint<F>, w: Served, given: GivenResults)
    requires
        s.holds() && startup_facts(s, ck) && s.is_run(w) && last_record_placed(s.session().lists.0),
    ensures
        whole_job(job_of(s.session(), w, given)),
        session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r) && session_logs(
            s.session(),
            w.d,
            w.r,
        ),
{
    let (h, pe, d, r) = (s.session(), s.path.startup().served().pe(), w.d, w.r);
    let c = job_of(h, w, given);
    lemma_run_facts::<P, L, R, F, B, K, W>(s, ck, w);
    lemma_host_trace_setup(h, pe, d, r);
    let all = |e: EventRef| true;
    assert(log_rules(d, r)) by {
        reveal(session_logs);
    }
    assert forall|e: EventRef| #[trigger] all(e) && any_part(r)(e) implies all_parts(d, r, e) by {
        lemma_whole_events(h, pe, d, r, e);
    }
    lemma_all_can_run(d, r, all);
    assert forall|e: EventRef| #[trigger] any_part(r)(e) implies can_run(d, r)(e) by {
        assert(all(e));
    }
    assert(host_units_launch_once(d)) by {
        lemma_session_runs(h, pe, d, r);
        reveal(plans_accepted);
    }
    assert forall|e: EventRef, x: DeviceId|
        in_range(r.invocations, e) && #[trigger] parts(d, r, e).contains(x) && !is_host(
            d.devices,
            x,
        ) implies part_logged(r.logs, (e, x)) by {
        assert(steps_written(d, r)) by {
            reveal(session_logs);
        }
        lemma_steps_shape(d, r);
        lemma_gpu_part_logged(h, pe, d, r, e, x);
    }
    assert forall|k: (DeviceId, int), a: Addr|
        c.ran.contains_key(k) && #[trigger] source_byte(c.ran[k], a) is Some implies is_host(
        d.devices,
        a.device,
    ) by {
        reveal(sources_unwritten);
        reveal(all_sources_in);
    }
    reveal(whole_job);
}

// ---------------------------------------------------------------- What grew
/// The second state is given what the first one was, for each unit of the first `n` records.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where told reads its body.
pub(super) open spec fn given_kept(a: GivenResults, b: GivenResults, n: nat) -> bool {
    forall|at: (nat, nat)| at.0 < n ==> #[trigger] a[at] == b[at]
}

/// `c2` is `c` with more records, longer logs, and more of the host's work, and the same results
/// for the records of `c`.
// verus-lint: allow(no-new-open-spec): opaque, and open in serial/ alone, where later and told read its body.
#[verifier::opaque]
pub(super) open spec fn job_grew(c: SerialRunInputs, c2: SerialRunInputs) -> bool {
    &&& given_kept(c.given, c2.given, c.r.invocations.len())
    &&& c.d == c2.d && c.sem == c2.sem && same_shapes(
        c.r.invocations,
        c2.r.invocations,
        c.r.invocations.len(),
    )
    &&& forall|k: int|
        0 <= k < c.r.invocations.len() ==> (#[trigger] c.r.invocations[k]).plan
            == c2.r.invocations[k].plan && c.r.invocations[k].args == c2.r.invocations[k].args
    &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(c.r.logs, x, n, e) ==> logged(c2.r.logs, x, n, e) && c2.r.logs[x][n]
            == c.r.logs[x][n]
    &&& forall|k: (DeviceId, int)| #[trigger]
        c.ran.contains_key(k) ==> c2.ran.contains_key(k) && c2.ran[k] == c.ran[k]
}

/// **All that the later state did to an event of the earlier one, on a host, is a host read.**
#[verifier::opaque]
spec fn only_reads_since(c: SerialRunInputs, c2: SerialRunInputs) -> bool {
    forall|x: DeviceId, n: int, e: EventRef|
        is_host(c.d.devices, x) && #[trigger] logged(c2.r.logs, x, n, e) && e.step
            < c.r.invocations.len() && !part_logged(c.r.logs, (e, x)) ==> c2.ran[(x, n)] is Read
}

pub(super) proof fn lemma_job_grew<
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
    s2: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    w2: Served,
    gs: (GivenResults, GivenResults),
)
    requires
        given_kept(gs.0, gs.1, w.r.invocations.len()),
        s2.grew(&s) && s.is_run(w) && s2.is_run(w2),
        session_logs(s.session(), w.d, w.r) && session_logs(s2.session(), w2.d, w2.r),
    ensures
        job_grew(job_of(s.session(), w, gs.0), job_of(s2.session(), w2, gs.1)),
{
    let (p, p2, c, c2) = (
        s.path.view(),
        s2.path.view(),
        job_of(s.session(), w, gs.0),
        job_of(s2.session(), w2, gs.1),
    );
    assert(w.d == w2.d && w.sem == w2.sem && is_run_of_path(p, w.d, w.r) && is_run_of_path(
        p2,
        w.d,
        w2.r,
    )) by {
        reveal(ExecutionState::is_run);
    }
    lemma_runs_later(p, p2, w.d, w.r, w2.r);
    reveal(records_extend);
    assert(steps_written(w.d, w.r) && steps_written(w.d, w2.r) && p.sides.logs_are(w.r.logs)
        && p2.sides.logs_are(w2.r.logs)) by {
        reveal(session_logs);
    }
    lemma_steps_shape(w.d, w.r);
    lemma_steps_shape(w.d, w2.r);
    let n = c.r.invocations.len();
    assert(same_shapes(c.r.invocations, c2.r.invocations, n)) by {
        assert forall|k: int| 0 <= k < n implies (#[trigger] c.r.invocations[k]).units.len()
            == c2.r.invocations[k].units.len() by {
            assert(invocation_shape_ok(w.d, w.r.invocations[k]) && invocation_shape_ok(
                w.d,
                w2.r.invocations[k],
            ));
        }
        assert forall|k: int, u: int|
            0 <= k < n && 0 <= u < c.r.invocations[k].units.len() implies (
        #[trigger] c.r.invocations[k].units[u]).events.len()
            == c2.r.invocations[k].units[u].events.len() by {
            assert(invocation_shape_ok(w.d, w.r.invocations[k]) && invocation_shape_ok(
                w.d,
                w2.r.invocations[k],
            ));
            assert(w2.r.invocations[k].units[u] == w2.r.invocations[k].units[u]);
        }
    }
    lemma_later_parts(p, p2);
    lemma_grew_facts(p.sides, p2.sides);
    p.sides.lemma_logs_are_logs(w.r.logs);
    p2.sides.lemma_logs_are_logs(w2.r.logs);
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(c.r.logs, x, n, e) implies logged(c2.r.logs, x, n, e) && c2.r.logs[x][n]
        == c.r.logs[x][n] by {
        reveal(logs_extended);
        assert(c.r.logs[x].is_prefix_of(c2.r.logs[x]));
        assert(c2.r.logs[x].subrange(0, c.r.logs[x].len() as int)[n] == c.r.logs[x][n]);
    }
    lemma_hosts_later(p, p2);
    assert forall|k: (DeviceId, int)| #[trigger] c.ran.contains_key(k) implies c2.ran.contains_key(
        k,
    ) && c2.ran[k] == c.ran[k] by {
        let j = p.sides.lemma_ran_only(k);
        assert(row_grew(p.sides, p2.sides, j));
        let (a, b) = (p.sides.hosts()[j], p2.sides.hosts()[j]);
        p.sides.lemma_owner_ran_len(j);
        p2.sides.lemma_owner_ran_len(j);
        p2.sides.lemma_ran_at(j, k.1);
        assert(b.ran().subrange(0, a.ran().len() as int)[k.1] == a.ran()[k.1]);
    }
    reveal(job_grew);
}

proof fn lemma_only_reads_since<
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
    s2: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    w2: Served,
    gs: (GivenResults, GivenResults),
)
    requires
        s.holds() && s2.holds() && s2.grew(&s),
        session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r) && session_runs(
            s2.session(),
            s2.path.startup().served().pe(),
            w2.d,
            w2.r,
        ),
        w.d == w2.d,
    ensures
        only_reads_since(job_of(s.session(), w, gs.0), job_of(s2.session(), w2, gs.1)),
{
    let (h, h2, d) = (s.session(), s2.session(), w.d);
    lemma_session_runs(h, s.path.startup().served().pe(), d, w.r);
    lemma_session_runs(h2, s2.path.startup().served().pe(), d, w2.r);
    lemma_holds_run(&h.sides, &h.steps, d, w.r);
    lemma_holds_run(&h2.sides, &h2.steps, d, w2.r);
    lemma_later_parts(s.path.view(), s2.path.view());
    lemma_hosts_later(s.path.view(), s2.path.view());
    assert(hosts_ran(h2.sides, h2.lists.0, h2.lists.1)) by {
        assert(path_state(s2.path.view(), s2.path.startup().served().d())) by {
            reveal(ExecutionState::state_holds);
        }
        lemma_state(s2.path.view(), s2.path.startup().served().d());
    }
    reveal(only_reads_since);
    assert forall|x: DeviceId, n: int, e: EventRef|
        is_host(d.devices, x) && #[trigger] logged(w2.r.logs, x, n, e) && e.step
            < w.r.invocations.len() && !part_logged(w.r.logs, (e, x)) implies h2.sides.ran()[(
        x,
        n,
    )] is Read by {
        lemma_new_host_entry(h, h2, d, (w.r, w2.r), (x, n), e);
    }
}

/// One host entry that the later state added, at place `at.1` of the log of host `at.0`; `rs` are
/// the two runs.
proof fn lemma_new_host_entry<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    h2: SessionParts<'a, B, K>,
    d: Deployment,
    rs: (Run, Run),
    at: (DeviceId, int),
    e: EventRef,
)
    requires
        listed(h.host, h.sides, h.lists, d) && listed(h2.host, h2.sides, h2.lists, d),
        h.sides.inv() && h.sides.logs_are(rs.0.logs) && rs.0.invocations.len() == h.lists.2.len(),
        h2.sides.inv() && h2.sides.logs_are(rs.1.logs),
        forall|i: int|
            0 <= i < h2.sides.devices().len() ==> is_device(
                d,
                (#[trigger] h2.sides.devices()[i]).view().device,
            ),
        h.lists.0.is_prefix_of(h2.lists.0),
        h2.sides.hosts().len() == h.sides.hosts().len(),
        forall|j: int| 0 <= j < h.sides.hosts().len() ==> #[trigger] row_grew(h.sides, h2.sides, j),
        hosts_ran(h2.sides, h2.lists.0, h2.lists.1),
        is_host(d.devices, at.0) && logged(rs.1.logs, at.0, at.1, e) && e.step
            < rs.0.invocations.len() && !part_logged(rs.0.logs, (e, at.0)),
    ensures
        h2.sides.ran()[at] is Read,
{
    let ((r, r2), (x, n)) = (rs, at);
    let (s, s2, recs, recs2, reads2) = (h.sides, h2.sides, h.lists.0, h2.lists.0, h2.lists.1);
    let j = lemma_host_row(s2, d, r2.logs, x);
    s2.lemma_owners_fit();
    let owner = LogOwner::Host(j as usize);
    lemma_log_of_owners(s);
    lemma_log_of_owners(s2);
    assert(owner_in(s, owner) && owner_in(s2, owner));
    assert(log_of(s2, owner) == s2.hosts()[j].log() && log_of(s, owner) == s.hosts()[j].log());
    assert(row_grew(s, s2, j));
    assert(r2.logs[x] == s2.hosts()[j].log() && r.logs.contains_key(x) && r.logs[x]
        == s.hosts()[j].log()) by {
        reveal(Sides::logs_are);
    }
    s2.lemma_ran_at(j, n);
    lemma_listed_entries(h2.host, s2, h2.lists, d);
    lemma_logged_entry(h2.host, s2, recs2, reads2, owner, n);
    let ent = log_of(s2, owner)[n];
    assert(ent == r2.logs[x][n] && entry_has(ent, e));
    if exists|q: int, i: int|
        #![trigger recs2[q].placed[i]]
        0 <= q < recs2.len() && 0 <= i < recs2[q].placed.len() && recs2[q].placed[i] == (
            owner,
            n as nat,
        ) && i < recs2[q].ws.len() && recs2[q].ws[i].owner == owner && entry_matches_event(
            h2.host,
            (recs2[q].k, recs2[q].frame, recs2[q].ws),
            i,
            (s2.sid(), owner_id(s2, owner), s2.uses_copy_stream()),
            ent,
            recs2[q].held[i],
            recs2[q].left,
        ) {
        let (q, i) = choose|q: int, i: int|
            #![trigger recs2[q].placed[i]]
            0 <= q < recs2.len() && 0 <= i < recs2[q].placed.len() && recs2[q].placed[i] == (
                owner,
                n as nat,
            ) && i < recs2[q].ws.len() && recs2[q].ws[i].owner == owner && entry_matches_event(
                h2.host,
                (recs2[q].k, recs2[q].frame, recs2[q].ws),
                i,
                (s2.sid(), owner_id(s2, owner), s2.uses_copy_stream()),
                ent,
                recs2[q].held[i],
                recs2[q].left,
            );
        let o = occurrence(recs2[q].k, recs2[q].ws[i]);
        assert(entry_has(ent, o)) by {
            reveal(entry_matches_event);
        }
        s2.lemma_logs_kept();
        assert(s2.hosts()[j].log()[n] is Op || s2.hosts()[j].log()[n] is Saw);
        assert(o == e) by {
            reveal(entry_has);
        }
        lemma_listed_logged(h2.host, s2, h2.lists, d);
        lemma_listed_logged(h.host, s, h.lists, d);
        assert(o.step == q) by {
            reveal(submissions_numbered);
            lemma_item_parts(s2, recs2[q].k, recs2[q].ws[i]);
        }
        assert(recs.len() == h.lists.2.len()) by {
            reveal(listed);
            reveal(subs_fit);
        }
        assert(recs2.subrange(0, recs.len() as int)[q] == recs[q]);
        lemma_submission_logged(s, recs, q, i);
        assert(logged(r.logs, x, n, e));
        reveal(part_logged);
        assert(logged(r.logs, (e, x).1, n, (e, x).0));
        assert(false);
    } else if ent is Saw {
        reveal(entry_has);
        assert(false);
    } else {
        let q = choose|q: int|
            #![trigger reads2[q]]
            0 <= q < reads2.len() && owner == LogOwner::Host(reads2[q].j) && n == reads2[q].n;
        lemma_read_ran(s2, recs2, reads2, q);
    }
}

// ---------------------------------------------------------------- Event by event
/// An event that the earlier state had handed over is the same in the later one.
proof fn lemma_had_job(c: SerialRunInputs, c2: SerialRunInputs, e: EventRef, x: DeviceId, n: int)
    requires
        whole_job(c) && whole_job(c2) && job_grew(c, c2) && logged(c.r.logs, x, n, e) && in_range(
            c.r.invocations,
            e,
        ),
    ensures
        runs_agree_on_event(c, c2, can_run(c.d, c.r), can_run(c2.d, c2.r), e),
{
    reveal(whole_job);
    reveal(job_grew);
    assert(logged(c2.r.logs, x, n, e));
    assert(part_logged(c.r.logs, (e, x)) && part_logged(c2.r.logs, (e, x))) by {
        reveal(part_logged);
        assert(logged(c.r.logs, (e, x).1, n, (e, x).0) && logged(c2.r.logs, (e, x).1, n, (e, x).0));
    }
    assert(any_part(c.r)(e) && any_part(c2.r)(e));
    lemma_staged_for(c, e, x, n);
    lemma_staged_for(c2, e, x, n);
    if is_host(c.d.devices, x) {
        assert(host_entry(c, e, (x, n)) && host_entry(c2, e, (x, n)));
        lemma_work_for(c, e, (x, n));
        lemma_work_for(c2, e, (x, n));
    } else {
        lemma_no_host_work(c, e, x, n);
        lemma_no_host_work(c2, e, x, n);
    }
    assert(c.r.invocations[e.step as int].plan == c2.r.invocations[e.step as int].plan);
    let at = (e.step, e.unit);
    assert(at.0 < c.r.invocations.len() && c.given[at] == c2.given[at]);
}

/// An event with a part on a GPU has no host work.
proof fn lemma_no_host_work(c: SerialRunInputs, e: EventRef, x: DeviceId, n: int)
    requires
        log_rules(c.d, c.r) && host_units_launch_once(c.d) && logged(c.r.logs, x, n, e) && !is_host(
            c.d.devices,
            x,
        ),
    ensures
        work_for(c, e) is None,
{
    reveal(work_for);
    if exists|at: (DeviceId, int)| host_entry(c, e, at) {
        let at = choose|at: (DeviceId, int)| host_entry(c, e, at);
        lemma_logged_event(c.d, c.r, x, n, e);
        lemma_logged_part(c.d, c.r, x, n, e);
        lemma_logged_part(c.d, c.r, at.0, at.1, e);
        lemma_host_event_one_part(c.d, c.r, e, x, at.0);
        assert(false);
    }
}

/// An event of which no part was handed over does nothing.
proof fn lemma_idle_job(c: SerialRunInputs, e: EventRef)
    requires
        !any_part(c.r)(e),
    ensures
        !can_run(c.d, c.r)(e) && work_for(c, e) is None && staged_for(c, e) is None,
{
    reveal(work_for);
    reveal(staged_for);
    lemma_can_run_closed(c.d, c.r);
    if can_run(c.d, c.r)(e) {
        assert(all_parts(c.d, c.r, e));
        let x = choose|x: DeviceId| #[trigger] parts(c.d, c.r, e).contains(x);
        assert(part_logged(c.r.logs, (e, x)));
    }
    assert forall|at: (DeviceId, int)| !(#[trigger] logged(c.r.logs, at.0, at.1, e)) by {
        if logged(c.r.logs, at.0, at.1, e) {
            assert(part_logged(c.r.logs, (e, at.0))) by {
                reveal(part_logged);
                assert(logged(c.r.logs, (e, at.0).1, at.1, (e, at.0).0));
            }
        }
    }
    assert forall|at: (DeviceId, int)| !host_entry(c, e, at) && !is_staged_entry_of(c, e, at) by {}
}

/// **Event `e` of the earlier state is the same in the later one**, or is a host read that had not
/// been made in the earlier one.
proof fn lemma_event_job(c: SerialRunInputs, c2: SerialRunInputs, e: EventRef)
    requires
        whole_job(c) && whole_job(c2) && job_grew(c, c2) && only_reads_since(c, c2) && in_range(
            c.r.invocations,
            e,
        ),
    ensures
        runs_agree_on_event(c, c2, can_run(c.d, c.r), can_run(c2.d, c2.r), e),
{
    if any_part(c.r)(e) {
        let x = choose|x: DeviceId| #[trigger] part_logged(c.r.logs, (e, x));
        reveal(part_logged);
        let n = choose|n: int| #[trigger] logged(c.r.logs, x, n, e);
        assert(logged(c.r.logs, x, n, e));
        lemma_had_job(c, c2, e, x, n);
    } else {
        lemma_idle_job(c, e);
        assert(c.r.invocations[e.step as int].plan == c2.r.invocations[e.step as int].plan
            && c.r.invocations[e.step as int].args == c2.r.invocations[e.step as int].args) by {
            reveal(job_grew);
        }
        let at = (e.step, e.unit);
        assert(at.0 < c.r.invocations.len() && c.given[at] == c2.given[at]) by {
            reveal(job_grew);
        }
        if any_part(c2.r)(e) {
            let x = choose|x: DeviceId| #[trigger] part_logged(c2.r.logs, (e, x));
            let n = choose|n: int| #[trigger] logged(c2.r.logs, x, n, e);
            assert(logged(c2.r.logs, x, n, e)) by {
                reveal(part_logged);
            }
            assert(!part_logged(c.r.logs, (e, x)));
            lemma_new_job(c, c2, e, x, n);
        } else {
            lemma_idle_job(c2, e);
        }
    }
}

/// An event that only the later state handed over is a host read.
proof fn lemma_new_job(c: SerialRunInputs, c2: SerialRunInputs, e: EventRef, x: DeviceId, n: int)
    requires
        whole_job(c) && whole_job(c2) && job_grew(c, c2) && only_reads_since(c, c2) && in_range(
            c.r.invocations,
            e,
        ),
        logged(c2.r.logs, x, n, e) && !part_logged(c.r.logs, (e, x)),
    ensures
        work_for(c2, e) matches Some(HostWorkEntry::Read { .. }),
{
    reveal(whole_job);
    reveal(job_grew);
    lemma_logged_part(c2.d, c2.r, x, n, e);
    assert(event_of(c.d, c.r, e) == event_of(c2.d, c2.r, e)) by {
        assert(c.r.invocations[e.step as int].plan == c2.r.invocations[e.step as int].plan);
    }
    assert(parts(c.d, c.r, e).contains(x));
    assert(is_host(c.d.devices, x));
    assert(host_entry(c2, e, (x, n)));
    lemma_work_for(c2, e, (x, n));
    reveal(only_reads_since);
}

// ---------------------------------------------------------------- The answer
/// No GPU byte is given at the start.
proof fn lemma_no_gpu_byte(c: SerialRunInputs)
    requires
        whole_job(c),
    ensures
        gpu_part(c.d, sources_mem(c.ran)) == (Mem { bytes: IMap::empty() }),
{
    reveal(whole_job);
    reveal(sources_mem);
    let g = gpu_part(c.d, sources_mem(c.ran)).bytes;
    assert forall|a: Addr| !#[trigger] g.contains_key(a) by {
        if g.contains_key(a) {
            assert(sources_mem(c.ran).bytes.contains_key(a));
            let k = choose|k: (DeviceId, int)|
                c.ran.contains_key(k) && #[trigger] source_byte(c.ran[k], a) is Some;
            assert(is_host(c.d.devices, a.device));
        }
    }
    assert(g =~= IMap::empty());
}

/// **A session that went on agrees with what it was**, event by event: both states' last hand-overs
/// did not fail.
pub(super) proof fn theorem_later_job<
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
    s2: ExecutionState<'a, P, L, R, F, B, K, W>,
    ck: Checkpoint<F>,
    w: Served,
    w2: Served,
    gs: (GivenResults, GivenResults),
)
    requires
        given_kept(gs.0, gs.1, w.r.invocations.len()),
        s.holds() && s2.holds() && s2.grew(&s) && startup_facts(s, ck),
        s.is_run(w) && s2.is_run(w2),
        last_record_placed(s.session().lists.0) && last_record_placed(s2.session().lists.0),
    ensures
        ({
            let (c, c2) = (job_of(s.session(), w, gs.0), job_of(s2.session(), w2, gs.1));
            &&& c.d == c2.d && c.sem == c2.sem && events_of(c).is_prefix_of(events_of(c2))
            &&& forall|i: int|
                0 <= i < events_of(c).len() ==> runs_agree_on_event(
                    c,
                    c2,
                    can_run(c.d, c.r),
                    can_run(c2.d, c2.r),
                    #[trigger] events_of(c)[i],
                )
            &&& gpu_part(c.d, sources_mem(c.ran)) == gpu_part(c2.d, sources_mem(c2.ran))
        }),
{
    let (c, c2) = (job_of(s.session(), w, gs.0), job_of(s2.session(), w2, gs.1));
    assert(startup_facts(s2, ck)) by {
        reveal(startup_facts);
    }
    lemma_whole_job(s, ck, w, gs.0);
    lemma_whole_job(s2, ck, w2, gs.1);
    lemma_job_grew(s, s2, w, w2, gs);
    assert(c.d == c2.d && c.sem == c2.sem && same_shapes(
        c.r.invocations,
        c2.r.invocations,
        c.r.invocations.len(),
    )) by {
        reveal(job_grew);
    }
    lemma_only_reads_since(s, s2, w, w2, gs);
    let n = c.r.invocations.len();
    lemma_same_events(c.r.invocations, c2.r.invocations, n);
    lemma_more_events(c2.r.invocations, n, c2.r.invocations.len());
    lemma_run_events(c.r.invocations, n);
    assert forall|i: int| 0 <= i < events_of(c).len() implies runs_agree_on_event(
        c,
        c2,
        can_run(c.d, c.r),
        can_run(c2.d, c2.r),
        #[trigger] events_of(c)[i],
    ) by {
        assert(run_events(c.r.invocations, n).contains(events_of(c)[i]));
        lemma_event_job(c, c2, events_of(c)[i]);
    }
    lemma_no_gpu_byte(c);
    lemma_no_gpu_byte(c2);
}

/// **The past stays**: before each event of the earlier state, the later run has the same bytes on
/// every GPU. On a host it differs only by the inputs given since.
pub(super) proof fn theorem_past_stays<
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
    s2: ExecutionState<'a, P, L, R, F, B, K, W>,
    ck: Checkpoint<F>,
    w: Served,
    w2: Served,
    gs: (GivenResults, GivenResults),
    n: nat,
)
    requires
        given_kept(gs.0, gs.1, w.r.invocations.len()),
        s.holds() && s2.holds() && s2.grew(&s) && startup_facts(s, ck),
        s.is_run(w) && s2.is_run(w2),
        last_record_placed(s.session().lists.0) && last_record_placed(s2.session().lists.0),
        n <= events_of(job_of(s.session(), w, gs.0)).len(),
    ensures
        ({
            let (c, c2) = (job_of(s.session(), w, gs.0), job_of(s2.session(), w2, gs.1));
            let (m, m2) = (sources_mem(c.ran), sources_mem(c2.ran));
            &&& gpu_part(c.d, stand_at(c, m, n)) == gpu_part(c.d, stand_at(c2, m2, n))
            &&& forall|x: Addr| #[trigger]
                same_at(m, m2, x) ==> same_at(stand_at(c, m, n), stand_at(c2, m2, n), x)
        }),
{
    let (c, c2) = (job_of(s.session(), w, gs.0), job_of(s2.session(), w2, gs.1));
    let (es, es2) = (events_of(c), events_of(c2));
    theorem_later_job(s, s2, ck, w, w2, gs);
    assert forall|i: int| 0 <= i < n implies #[trigger] es[i] == es2[i] && runs_agree_on_event(
        c,
        c2,
        can_run(c.d, c.r),
        can_run(c2.d, c2.r),
        es[i],
    ) by {
        assert(es2.subrange(0, es.len() as int)[i] == es2[i]);
    }
    lemma_step_by_step(
        c,
        c2,
        es,
        es2,
        (can_run(c.d, c.r), can_run(c2.d, c2.r)),
        (sources_mem(c.ran), sources_mem(c2.ran)),
        n,
    );
}

} // verus!
