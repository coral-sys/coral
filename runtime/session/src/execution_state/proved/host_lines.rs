//! **The host's own work** (`lemma_host_work_fits_session`, as `steps` states it). Where the host
//! units read and write is a clause of the invariant (`sources_right`), and the trust assumption
//! about which ops ran carries it over to the trace (`lemma_host_works`). `host_filled` proves that
//! each finished upload has its fill, and copies what that left. It takes from here that the bytes
//! of a slot that an upload copies are bytes of its event (`lemma_slot_in_event`).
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
#[cfg(verus_keep_ghost)]
use super::host_filled::lemma_uploads_filled;
#[cfg(verus_keep_ghost)]
use super::{
    slots::lemma_plan_facts,
    slots_order::{lemma_names_unwritten, named_bytes},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_sources::all_sources_in;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{
    lemma_path, lemma_sources_above, lemma_state, path_holds,
};
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_work_facts::{
    host_works_fit, lemma_sources_kept, host_work_physical_facts, sources_kept,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{
    lemma_submission_rules, open_rules, plans_accepted, ran_physical,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::{lemma_records_are, session_runs};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_checks::copy_entry;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::entries::lemma_launches_on_range;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::named::lemma_copy_reads_named;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::plan::lemma_copy_planned;
use coral_plan_ir::data::{DeploymentData, PlanData};
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::copy_sent;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{names_honest, ptr_word, sources_apart};
use coral_spec::execution::host::HostWorkEntry;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{views_footprint, views_write_bytes};
use coral_spec::execution::memory::*;
use coral_spec::execution::run::host_static::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **An upload's call names its slot**: at its record's arguments, from the event's first memory,
/// its launch receives the slot's address and the slot's length (`submitted_launches_ok`).
pub(in crate::execution_state) proof fn lemma_upload_receives(
    d: Deployment,
    r: Run,
    u: (DeviceId, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        submission_prefix_rules(d, r),
        r.logs.contains_key(u.0) && 0 <= u.1 < r.logs[u.0].len(),
        copy_entry(r.logs[u.0][u.1], c.0, c.1, c.2, c.3),
    ensures
        ({
            let e = r.logs[u.0][u.1]->Op_at;
            let m = r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0;
            let words = received(
                event_of(d, r, e).launches[0],
                r.invocations[e.step as int].args,
                m,
            );
            &&& is_event(d, r, e) && event_of(d, r, e).launches.len() == 1 && event_of(
                d,
                r,
                e,
            ).launches[0].peer is Some
            &&& words[0] == SlotWord::Ptr(Some(c.1.addr())) && words[2] == SlotWord::Scalar(
                Some(c.1.len() as int),
                8,
            )
        }),
{
    let s = r.logs[u.0][u.1];
    let e = s->Op_at;
    let call = copy_sent(c.0, seq![(c.1, c.2)]);
    assert(submitted_launches_ok(d, r)) by {
        reveal(submission_prefix_rules);
    }
    assert(is_event(d, r, e) && is_upload(d, r, e) && calls_match_launches(
        d,
        r,
        e,
        u.0,
        s->Op_sent,
    ));
    reveal(is_upload);
    assert(peer_is_host(d, event_of(d, r, e).launches[0]));
    let idx = launches_on(event_of(d, r, e).launches, u.0);
    lemma_launches_on_range(event_of(d, r, e).launches, u.0);
    assert(sent_matches(d, r, e, 0, call)) by {
        reveal(calls_match_launches);
        assert(s->Op_sent[0] == call);
        assert(idx[0] == 0);
    }
    reveal(sent_matches);
    assert(call.words[0] == ptr_word(c.1.addr()) && call.words[2] == SlotWord::Scalar(
        Some(c.1.len() as int),
        8,
    )) by {
        reveal(copy_sent);
        let rs = seq![(c.1, c.2)];
        assert(rs.len() == 1 && rs[0] == (c.1, c.2));
        assert(0int / 3 == 0 && 2int / 3 == 0);
    }
}

/// **The slot that an upload copies from is bytes of its event** (`host_bytes`): the copy reads
/// exactly the range that its call names, each host byte that it reads lies in a host buffer that
/// the event names, and an event states a fact about a host buffer only when it reads or writes it
/// (`host_buffers_have_one_use`), so that buffer is one that it touches.
pub(in crate::execution_state) proof fn lemma_slot_in_event(
    dd: DeploymentData,
    r: Run,
    u: (DeviceId, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        copies_ok(dd) && readout_facts(dd),
        submission_prefix_rules(dd.den(), r),
        invocations_args_ok(dd.den(), r),
        r.logs.contains_key(u.0) && 0 <= u.1 < r.logs[u.0].len(),
        copy_entry(r.logs[u.0][u.1], c.0, c.1, c.2, c.3),
        is_host(dd.den().devices, c.1.device()),
    ensures
        c.1.addrs().subset_of(host_bytes(dd.den(), r, r.logs[u.0][u.1]->Op_at)),
{
    let d = dd.den();
    let e = r.logs[u.0][u.1]->Op_at;
    let st = r.invocations[e.step as int];
    let (q, i, j) = (st.plan, e.unit as int, e.local as int);
    let m = st.units[i].events[j].m0;
    lemma_upload_receives(d, r, u, c);
    assert(invocation_args_ok(d, st));
    assert(q < dd.plans@.len() && i < dd.plans@[q as int].units@.len()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    let (kd, _, _) = lemma_copy_planned(dd, q as int, i, st.args, j);
    let ev = event_of(d, r, e);
    assert(ev == kd.den().events[0]);
    lemma_copy_reads_named(kd, st.args, m, c.1.addr(), c.1.len() as int);
    assert forall|x: Addr| #[trigger] c.1.addrs().contains(x) implies host_bytes(d, r, e).contains(
        x,
    ) by {
        assert(views_footprint(m, st.args, ev.reads).contains(x));
        assert(plan_event(d, q, i, j));
        assert(host_byte_in_buffer(d, q, st.args, ev, m, x)) by {
            reveal(host_bytes_in_buffers);
        }
        lemma_byte_touched(d, r, e, m, x);
    }
}

/// A host byte in a buffer that the event accesses is one of the event's host bytes.
proof fn lemma_byte_touched(d: Deployment, r: Run, e: EventRef, m: Mem, x: Addr)
    requires
        host_buffers_have_one_use(d),
        is_event(d, r, e),
        is_host(d.devices, x.device),
        host_byte_in_buffer(
            d,
            r.invocations[e.step as int].plan,
            r.invocations[e.step as int].args,
            event_of(d, r, e),
            m,
            x,
        ),
    ensures
        host_bytes(d, r, e).contains(x),
{
    let (st, ev) = (r.invocations[e.step as int], event_of(d, r, e));
    let f = d.plans[st.plan as int].frame;
    reveal(host_byte_in_buffer);
    let b = choose|b: BufferId|
        f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b)) && event_accesses(
            ev,
            b,
        ) && #[trigger] buffer_bytes(st.args, f, b).contains(x) && (views_write_bytes(
            m,
            st.args,
            ev.writes,
        ).contains(x) ==> event_writes_buffer(ev, b));
    lemma_access_touches(ev, b);
    assert(names_host_buffer(d, st.plan, e.unit as int, e.local as int, b)) by {
        reveal(names_host_buffer);
    }
    assert(event_touches(ev, b)) by {
        reveal(host_buffers_have_one_use);
        reveal(host_buffer_users);
        assert(host_buffer_users(d, st.plan, b));
    }
    reveal(host_bytes);
}

/// **Where the host's own work reads and writes**: the invariant's clause, at the ops of the trace.
pub(in crate::execution_state) proof fn lemma_host_works<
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
        ran_physical(s.session(), w.d, w.r),
        host_bytes_in_buffers(w.d) && invocations_args_ok(w.d, w.r),
    ensures
        host_works_fit(w.d, w.r, s.session().sides.ran()),
        names_honest(s.session().sides.ran()) && sources_apart(s.session().sides.ran()),
        sources_kept(w.d, w.r, s.session().sides.ran()),
{
    let ran = s.session().sides.ran();
    assert(s.run_holds(w));
    assert(sources_right(s.session(), w)) by {
        reveal(ExecutionState::run_holds);
    }
    reveal(sources_right);
    assert(device_trace_logged(w.d, w.r)) by {
        reveal(ran_physical);
    }
    lemma_host_works_fit(w.d, w.r, ran);
    // The clause gives the entries of the sources, and that no record writes where the names lie,
    // at any memory.
    let p = s.path.view();
    assert(path_holds(p, w.d, w.r) && s.is_run(w)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_plan_facts(s, w);
    lemma_path(p, w.d, w.r);
    s.path.lemma_view_opened();
    let src = named_bytes(w.d, p.placed.start);
    lemma_names_unwritten(p, w.d, w.r);
    lemma_sources_above(p, w.d);
    assert(all_sources_in(w.d, ran, src)) by {
        reveal(sources_unwritten);
        reveal(all_sources_in);
    }
    lemma_sources_kept(w.d, w.r, ran, src);
}

/// What the session's rules and the accepted plans give the lemmas of host work: right arguments,
/// and each host byte of an event in a buffer it names.
proof fn lemma_host_static<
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
        open_rules(s.session(), w.d, w.r),
        ran_physical(s.session(), w.d, w.r),
    ensures
        host_bytes_in_buffers(w.d),
        invocations_args_ok(w.d, w.r),
{
    let (p, h, d, r, pe) = (s.path.view(), s.session(), w.d, w.r, s.path.startup().served().pe());
    assert(s.state_holds() && s.run_holds(w));
    assert(path_holds(p, d, r)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    s.path.lemma_view_opened();
    assert(k < r.invocations.len()) by {
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    assert(plans_accepted(h.opened.1.raw, pe)) by {
        reveal(startup_facts);
    }
    // The run logged the host's work in its order, which the lemmas below require.
    reveal(ran_physical);
    lemma_submission_rules(h, pe, d, r, k);
    assert(s.is_run(w)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_plan_facts(s, w);
    reveal(plans_accepted);
}

/// **The host's own work, from the trust assumptions about what ran and without a word about
/// values**: `works_fit` with `device_trace_logged` gives `host_works_fit`
/// (`lemma_host_works_fit`); the unwritten sources give `sources_kept`; and the submission rules
/// (`producer::lemma_submission_rules`, of `open_rules`) give the staged bytes of each op, so
/// `uploads_filled` (`upload_fit::lemma_entry_staged`).
pub(in crate::execution_state) proof fn lemma_host_work_fits_session<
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
        open_rules(s.session(), w.d, w.r),
        ran_physical(s.session(), w.d, w.r),
    ensures
        host_work_physical_facts(s.session(), w.d, w.r),
{
    lemma_host_static(s, w, k, ck);
    lemma_host_works(s, w, k);
    lemma_uploads_filled(s, w, k, ck);
    reveal(host_work_physical_facts);
}

} // verus!
