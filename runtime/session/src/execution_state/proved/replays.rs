//! `lemma_session_reads_waited`, the plan's order in the logs. The line asks that each host read
//! waits on its own plan's readback (`reads_waited`). The order itself follows from it in the
//! producer (`lemma_session_edges_joined`), with replays too.
//!
//! A listed read names a readback of its record. That this readback is the plan's is shown of one
//! read by `host_read::paired::lemma_listed_reads_copied_block`; here it is said of every read, in
//! the run's words. That each replay is its captured graph's is proved by the producer and is not a
//! line here.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::steps::lines::*;
use super::super::*;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::exits_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::paired::lemma_listed_reads_copied_block;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::log_order_facts::log_order_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_host_reads_kept;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::replays_match::{lemma_reads_waited, reads_waited};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::{lemma_session_runs, session_runs};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::read_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::listed_events;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::edges_logged::{
    lemma_event_data, read_case, reads_wait_named,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{
    lemma_read_listed_terms, lemma_reads_named_at, listed, reads_named,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::reads_planned::{
    lemma_read_planned_terms, lemma_reads_planned_at, reads_planned,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::lemma_item_parts;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::verified;
use coral_spec::execution::plan_verifier::{Deployment, SemanticsEnv};
use coral_spec::execution::run::EventRef;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::is_event;
use vstd::prelude::*;

verus! {

/// Listed read `q` is of a unit that verified startup listed for its record's plan, and the record
/// has as many readbacks as its plan has reads.
spec fn read_of_plan<'a, B: Backend, K: HostKernel<B>>(h: SessionParts<'a, B, K>, q: int) -> bool {
    let n = h.lists.1[q].at.step as int;
    let (xs, ws) = (exits_of(h.opened.0)(h.lists.2[n].plan as int), h.lists.0[n].ws);
    read_of(xs, h.lists.1[q].at.unit as int) && listed_events(ws, true, ws.len() as int).len()
        == xs.len()
}

/// Listed read `q` is of a record on the list, whose plan's reads are the ones that verified
/// startup listed.
proof fn lemma_read_kept<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    q: int,
)
    requires
        listed(h.host, h.sides, h.lists, d),
        0 <= q < h.lists.1.len(),
        forall|n: int|
            0 <= n < h.lists.0.len() ==> listed_events(
                (#[trigger] h.lists.0[n]).ws,
                true,
                h.lists.0[n].ws.len() as int,
            ).len()
                == h.opened.0.spec_plans()[h.lists.2[n].plan as int].spec_plan_host_reads().len(),
        forall|x: int|
            0 <= x < h.lists.1.len() ==> read_of(
                h.opened.0.spec_plans()[h.lists.2[(
                #[trigger] h.lists.1[x]).at.step as int].plan as int].spec_plan_host_reads(),
                h.lists.1[x].at.unit as int,
            ),
    ensures
        read_of_plan(h, q),
{
    let (s, l) = (h.sides, h.lists);
    assert(reads_named(s, l.0, l.1)) by {
        reveal(listed);
    }
    lemma_reads_named_at(s, l.0, l.1, q);
    let (n, i) = lemma_read_listed_terms(s, l.0, l.1[q]);
    lemma_listed_number(h.host, s, l, d);
    assert(l.0[n].k == n && l.1[q].at.step == n);
    let p = l.2[n].plan as int;
    assert(exits_of(h.opened.0)(p) == h.opened.0.spec_plans()[p].spec_plan_host_reads());
}

/// The readback that listed read `q` names is `e1`, an event of the read's record that the plan has
/// as a readback for it.
proof fn lemma_waits_on<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    dr: (Deployment, Run),
    q: int,
    e1: EventRef,
    host: u64,
)
    requires
        session_runs(h, pe, dr.0, dr.1),
        input_bounds_ok(h.opened.1.raw) && copies_ok(h.opened.1.raw),
        verified(dr.0, pe),
        0 <= q < h.lists.1.len() && read_of_plan(h, q),
        is_event(h.opened.1.raw.den(), dr.1, e1) && e1.step == h.lists.1[q].at.step,
        read_case(
            h.opened.1.raw,
            dr.1.invocations[e1.step as int].plan as int,
            exits_of(h.opened.0)(dr.1.invocations[e1.step as int].plan as int),
            (e1.unit as int, e1.local as int),
            (h.lists.1[q].at.unit as int, h.lists.1[q].at.local as int),
            host,
        ),
    ensures
        h.lists.1[q].rb.0 == e1,
{
    let (d, r) = dr;
    let (s, l, x) = (h.sides, h.lists, h.lists.1[q]);
    lemma_session_runs(h, pe, d, r);
    assert(reads_named(s, l.0, l.1) && reads_planned(d, s, l.2, l.1)) by {
        reveal(listed);
    }
    lemma_reads_planned_at(d, s, l.2, l.1, q);
    lemma_read_planned_terms(d, s, l.2, x);
    lemma_reads_named_at(s, l.0, l.1, q);
    let (n, i) = lemma_read_listed_terms(s, l.0, x);
    lemma_item_parts(s, l.0[n].k, l.0[n].ws[i]);
    lemma_event_data(h.opened.1.raw, r, e1);
    lemma_listed_reads_copied_block(h.opened.1, s, h.host, h.opened.0, l, q);
    assert(x.rb.0.step == e1.step && x.rb.0.unit == e1.unit && x.rb.0.local == e1.local);
}

/// **Each host read of the session waits on its plan's readback**, when the path keeps of each read
/// what `read_of_plan` says.
proof fn lemma_each_waits<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r),
        input_bounds_ok(h.opened.1.raw) && copies_ok(h.opened.1.raw),
        verified(d, pe),
        forall|q: int| 0 <= q < h.lists.1.len() ==> #[trigger] read_of_plan(h, q),
    ensures
        reads_waited(h, r),
{
    let (raw, reads, xs) = (h.opened.1.raw, h.lists.1, exits_of(h.opened.0));
    assert(reads_wait_named(raw, r, reads, xs)) by {
        reveal(reads_wait_named);
        assert forall|q: int, e1: EventRef, host: u64|
            0 <= q < reads.len() && is_event(raw.den(), r, e1) && e1.step == reads[q].at.step
                && #[trigger] read_case(
                raw,
                r.invocations[e1.step as int].plan as int,
                xs(r.invocations[e1.step as int].plan as int),
                (e1.unit as int, e1.local as int),
                (reads[q].at.unit as int, reads[q].at.local as int),
                host,
            ) implies (#[trigger] reads[q]).rb.0 == e1 by {
            assert(read_of_plan(h, q));
            lemma_waits_on(h, pe, (d, r), q, e1, host);
        }
    }
    lemma_reads_waited(h, r);
}

/// Each host read waited for the readback of its plan, in a session whose lists and opened plans
/// are the path's.
pub(crate) proof fn lemma_path_reads<'a, B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        path_state(p, d) && h.lists == p.lists && h.opened == p.opened,
        session_runs(h, pe, d, r),
        input_bounds_ok(h.opened.1.raw) && copies_ok(h.opened.1.raw) && verified(d, pe),
    ensures
        log_order_facts(h, r),
{
    lemma_host_reads_kept(p, d);
    lemma_session_runs(h, pe, d, r);
    assert forall|q: int| 0 <= q < h.lists.1.len() implies #[trigger] read_of_plan(h, q) by {
        lemma_read_kept(h, d, q);
    }
    lemma_each_waits(h, pe, d, r);
    reveal(log_order_facts);
}

/// The order of a record's work list in the logs, with a replay as one entry. That a
/// plan's own order points forward and that every unit has a contract comes from verified startup:
/// no clause of the invariant says it.
pub(in crate::execution_state) proof fn lemma_session_reads_waited<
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
        session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r),
    ensures
        log_order_facts(s.session(), w.r),
{
    let (h, p, v) = (s.session(), s.path.view(), s.path.startup().served());
    s.path.lemma_view_opened();
    assert(input_bounds_ok(h.opened.1.raw) && verified(v.d(), v.pe())) by {
        reveal(startup_facts);
    }
    assert(path_state(p, v.d()) && copies_ok(h.opened.1.raw)) by {
        s.lemma_path_state();
        s.lemma_copies_ok();
    }
    lemma_session_runs(h, v.pe(), w.d, w.r);
    lemma_path_reads(p, h, v.pe(), w.d, w.r);
}

/// Control: a session with a host read that waits on a readback other than its plan's does not meet
/// the line.
proof fn lemma_other_readback_refused<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    q: int,
    e1: EventRef,
    host: u64,
)
    requires
        0 <= q < h.lists.1.len() && h.lists.1[q].rb.0 != e1,
        is_event(h.opened.1.raw.den(), r, e1) && e1.step == h.lists.1[q].at.step,
        read_case(
            h.opened.1.raw,
            r.invocations[e1.step as int].plan as int,
            exits_of(h.opened.0)(r.invocations[e1.step as int].plan as int),
            (e1.unit as int, e1.local as int),
            (h.lists.1[q].at.unit as int, h.lists.1[q].at.local as int),
            host,
        ),
    ensures
        !reads_wait_named(h.opened.1.raw, r, h.lists.1, exits_of(h.opened.0)),
{
    reveal(reads_wait_named);
}

} // verus!
