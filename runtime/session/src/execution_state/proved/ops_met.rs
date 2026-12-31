//! **Every op of the session's run met its integer entry facts, in the trace's own memory**
//! (`lemma_ops_met`): what the lemmas about values need of the ops, besides what the host's own
//! work did (`host_works_did`).
//!
//! The proof of physical safety shows this of each op on its own past
//! (`producer::lemma_runs_physical`). An op's past and the trace's memory agree on all that its
//! contract consults (`lemma_past_at_device_trace`), so the facts hold in the trace too. This
//! covers every op, also those of a record that is still in flight, which `unfinished_physical`
//! does not say.
//!
//! **No circle**: this rests on the session's lines of physical safety (steps 1 to 3 of
//! `steps::lines`), and none of those uses a value.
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
#[cfg(verus_keep_ghost)]
use super::{
    page_waits::lemma_pages_lines, host_lines::lemma_host_work_fits_session,
    launches::lemma_submitted_launches_match_plans, lines::lemma_session_lines,
    path::lemma_path_lines, readouts_lines::lemma_seen_lines, replays::lemma_session_reads_waited,
    slots::lemma_staging_slots_kept,
};
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::restore_uploads::{
    restore_uploads_send_offloaded_bytes, lemma_session_restore_uploads_send_offloaded_bytes,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::concurrent_copies::copies_off_staged;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{lemma_runs_physical, open_physical, ran_physical};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::serves::{accepted, lemma_opened_for};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::host_entries_own;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::contract_of;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::asserts_footprint;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
use coral_spec::execution::memory::Addr;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{footprint, holds};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::lemma_frame;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_unfinished;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::{past_mem, past_op, past_run};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::lemma_past_at_device_trace;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **The entry facts of every op hold in the trace's memory** if they hold of each op on its own
/// past.
proof fn lemma_met_in_device_trace(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
        engine_duties(d, r) && contracts_apart(d, past_run(d, r)),
        entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int),
    ensures
        entry_facts_hold_below(d, r, r.trace.ops.len() as int),
{
    let (p, len) = (past_run(d, r), r.trace.ops.len() as int);
    lemma_unfinished(d, r, k);
    reveal(entry_facts_hold_below);
    assert forall|i: int| 0 <= i < len implies #[trigger] op_entry_facts_hold(d, r, i) by {
        let o = r.trace.ops[i];
        let (e, args, m) = (
            contract_of(d, o.plan, o.unit as int).events[o.local as int],
            r.invocations[o.step as int].args,
            past_mem(d, r, i),
        );
        assert(p.trace.ops[i] == past_op(d, r, i));
        assert(op_entry_facts_hold(d, p, i));
        lemma_past_at_device_trace(d, r, i);
        assert forall|x: int| 0 <= x < e.int_pre.len() implies !(e.int_pre[x] is Stores) && holds(
            no_codecs(),
            o.event.m0,
            args,
            IMap::empty(),
            #[trigger] e.int_pre[x],
            IMap::empty(),
        ) by {
            let a = e.int_pre[x];
            assert forall|y: Addr| #[trigger]
                footprint(m, args, a).contains(y) implies contract_consults(d, p, i).contains(
                y,
            ) by {
                assert(asserts_footprint(m, args, e.int_pre).contains(y));
            }
            lemma_frame(no_codecs(), m, o.event.m0, args, IMap::empty(), a, IMap::empty());
        }
    }
}

/// **Every op of the run met its entry facts, and each copy out of a host cache slot sent what the
/// copy into it left** (`restore_uploads_send_offloaded_bytes`), from the invariant, verified
/// startup and the rows about what ran.
pub(in crate::execution_state) proof fn lemma_ops_met<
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
        unfinished_physical(w.d, w.r, k),
        ran_physical(s.session(), w.d, w.r),
    ensures
        entry_facts_hold_below(w.d, w.r, w.r.trace.ops.len() as int),
        host_entries_own(w.d, w.r),
        restore_uploads_send_offloaded_bytes(w.d, w.r),
        copies_off_staged(w.d, w.r),
{
    let (h, o, v) = (s.session(), s.path.startup(), s.path.startup().served());
    lemma_session_lines(s, w, k, ck);
    lemma_staging_slots_kept(s, w, k);
    lemma_submitted_launches_match_plans(s, w, k);
    lemma_session_reads_waited(s, w, k, ck);
    lemma_path_lines(s, w, k);
    lemma_pages_lines(s, w, k, ck);
    lemma_host_work_fits_session(s, w, k, ck);
    lemma_seen_lines(s, w, k);
    assert(open_physical(h, w.d, w.r, k)) by {
        reveal(open_physical);
    }
    assert(accepted::<L, R>(v, o.step_rule())
        && o.spec_opened_plans().spec_checked_checkpoint().checked::<F, L::Codecs>(
        v.model(),
        v.raw(),
        o.opened_from().load_plan,
        ck.files,
        ck.pins,
    )) by {
        reveal(startup_facts);
    }
    lemma_opened_for::<L, R, B, K, F>(
        v,
        o.step_rule(),
        h,
        (o.spec_opened_plans().spec_checked_checkpoint(), o.opened_from().load_plan, ck),
        w.r,
    );
    lemma_runs_physical(h, v.pe(), w.d, w.r, k);
    lemma_session_restore_uploads_send_offloaded_bytes(h, v.pe(), w.d, w.r, k);
    lemma_met_in_device_trace(w.d, w.r, k);
}

} // verus!
