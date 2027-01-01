//! **What a running session shows of each of its runs, and the release claim from it**, over the
//! statements of `steps`, each of which has its lemma in `proved/`. The type that a caller has
//! gives the claim: `CheckedExecution::serves`.
//!
//! `run_serves` is what holds of a run for the records that the session has collected, whatever the
//! devices did: the table, what the GPUs were sent, their group, the reference and the weights. No
//! caller sees it: `shown` says it in the core's words, adds what holds on the trust assumptions
//! about the world, and the core's theorem makes `release_claim` of the two. The claim is reached
//! in three ways, each asking less than the one before:
//!
//! | Theorem | Of what | What it asks |
//! | --- | --- | --- |
//! | `shown::theorem_claim` | a session state | its invariant and verified startup's facts |
//! | `theorem_session_life` | the state after an open and any calls | what the open and each call did (`steps`), and verified startup's facts |
//! | `CheckedExecution::serves` | the owner that a caller has | nothing: the owner's type invariant and verified startup's own give the rest |
//!
//! **What is trusted stands in the claim by name**: `execution_assumptions` lists what is assumed
//! of what devices and host did (`ran_physical` here), and `device_ok` what is assumed of the
//! kernels' calls. Physical safety takes the first alone. No open line is left: each comes from the
//! invariant by the lemma that `steps::lines` names.
//!
//! | Lemma called by name | Where | What it gives here |
//! | --- | --- | --- |
//! | `steps_took::lemma_steps_serve` | B | the request map and the rule's leaves of the cut run as it is read (`rule_requests_ok`) |
//! | `steps_took::lemma_steps_leaves` | B | `other_leaves_fit` |
//! | `serves::lemma_physical_sets` | the join | `unfinished_physical`, before anything is known of a value |
//! | `request_inputs::lemma_table_by_runs` | a request computed again | the table, a later run's row by its request's (`lemma_table_right`) |
//! | `serves::lemma_session_serves` | the join | by `theorem_e2e`, the reference link and the checkpoint |
//! | `planned_code::lemma_session_calls_ok` | the submission rules | what the GPUs' logs hold of calls and copies (`calls_ok`) |
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
pub mod answered;
pub mod by_model;
pub mod fault_attribution;
pub mod retained;
mod rows_shown;
mod seen_shown;
mod shown;

#[cfg(verus_keep_ghost)]
use super::clauses::{delivery_right, engine_right, numbers_right, requests_right};
use super::checked_execution::CheckedExecution;
#[cfg(verus_keep_ghost)]
use super::proved::replays::lemma_session_reads_waited;
#[cfg(verus_keep_ghost)]
use super::steps::admit::{lemma_admit_holds, request_admitted};
#[cfg(verus_keep_ghost)]
use super::steps::deliver::{handed, request_ended, lemma_handed_holds, readouts_kept};
#[cfg(verus_keep_ghost)]
use super::steps::engine::engine_only;
use super::steps::lines::*;
#[cfg(verus_keep_ghost)]
use super::proved::readouts_backed::{lemma_backed_lines, lemma_records_sent_and_emissions_read_back};
#[cfg(verus_keep_ghost)]
use super::proved::serving_names::lemma_record_inputs_right;
#[cfg(verus_keep_ghost)]
use super::proved::host_serving::lemma_host_values_right;
#[cfg(verus_keep_ghost)]
use super::proved::slots::lemma_staging_slots_kept;
#[cfg(verus_keep_ghost)]
use super::proved::host_lines::lemma_host_work_fits_session;
#[cfg(verus_keep_ghost)]
use super::proved::launches::lemma_submitted_launches_match_plans;
#[cfg(verus_keep_ghost)]
use super::proved::lines::{lemma_session_lines, lemma_values_lines};
#[cfg(verus_keep_ghost)]
use super::proved::first::lemma_engine_all;
#[cfg(verus_keep_ghost)]
use super::proved::readouts_run::{lemma_dropped_all, lemma_lost_all};
#[cfg(verus_keep_ghost)]
use super::proved::requests::lemma_leaves_ground;
#[cfg(verus_keep_ghost)]
use super::proved::readouts_lines::lemma_seen_lines;
#[cfg(verus_keep_ghost)]
use super::proved::page_waits::lemma_pages_lines;
#[cfg(verus_keep_ghost)]
use super::proved::path::lemma_path_lines;
#[cfg(verus_keep_ghost)]
use super::proved::handed::{lemma_left_all, lemma_put_back_all};
#[cfg(verus_keep_ghost)]
use super::proved::clients::{lemma_claim_lines, lemma_clients_lines};
use super::steps::observe::CameBack;
#[cfg(verus_keep_ghost)]
use super::steps::observe::{dropped, lemma_back_holds, lost, submission_collected};
use super::steps::open::OpenedWith;
#[cfg(verus_keep_ghost)]
use super::steps::open::{lemma_open_holds, opened};
#[cfg(verus_keep_ghost)]
use super::steps::quiet::lemma_small_holds;
use super::steps::run::SessionTransition;
#[cfg(verus_keep_ghost)]
use super::steps::still::{lemma_still_holds, still};
use super::steps::submit::Sending;
#[cfg(verus_keep_ghost)]
use super::steps::submit::{lemma_submit_holds, submitted};
use super::*;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::serves_checkpoint;
use coral_runtime_execution::session::control::deliver::Readout;
use coral_runtime_execution::session::control::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::host_works_did;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::plans_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::joins::group_joined;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::premises::{cut_served, e2e_physical};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::table_whole;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{open_physical, open_serving, ran_physical};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_record_facts::record_physical_facts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    call_planned, calls_ok, entry_planned, invocations_sent_and_emissions_read_back,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::planned_code::{gpu_entry, lemma_session_calls_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::serves::{
    accepted, clients_facts, lemma_accepted_lines, lemma_physical_sets, lemma_session_serves,
    lemma_table_cut, opened_with, physical_facts, serving_facts,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::{
    request_inputs::{request_inputs_by_run, lemma_table_by_runs},
    later_right,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{lemma_steps_leaves, lemma_steps_serve, steps_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::read_requests::reads_tokens_so;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::TokenSources;
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::seen_rule::{seen_of, unfed_depths};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    readouts::emit::outputs_right,
    step_records::{cut_whole::lemma_cut_whole, steps_in_turn},
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::links_ok;
#[cfg(verus_keep_ghost)]
use super::proved::stitched::lemma_stitched_turns;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::request_dependencies_and_leaves_valid;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{
    request_map_ok, rule_place, rule_request, rule_requests_ok, table_admitted,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::stream_reads_sent_chunks;
use coral_runtime_output_streams::stream::Stream;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::claimed_by_any;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
use coral_spec::execution::session::PinnedFiles;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::run_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup_gives::sem_of;
use coral_spec::serving::request::ReqId;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::{reference_names_full, rewrites_keep_reference};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{device_ok, event_of, launches_on, submitted_launches_ok};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The premises, from the invariant
/// **`physical_facts` and `unfinished_physical`**, from the invariant, verified startup and the
/// trust assumptions about what ran: steps 1 to 4 of `steps::lines`. It assumes nothing about a
/// value.
pub(in crate::execution_state) proof fn lemma_session_physical<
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
        ran_physical(s.session(), w.d, w.r),
    ensures
        physical_facts(s.path.startup().served(), s.session(), w, k),
        unfinished_physical(w.d, w.r, k),
        host_works_did(w.d, w.r, s.session().sides.ran()),
{
    let h = s.session();
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_staging_slots_kept::<P, L, R, F, B, K, W>(s, w, k);
    lemma_submitted_launches_match_plans::<P, L, R, F, B, K, W>(s, w, k);
    lemma_session_reads_waited::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_path_lines::<P, L, R, F, B, K, W>(s, w, k);
    lemma_pages_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_host_work_fits_session::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_seen_lines::<P, L, R, F, B, K, W>(s, w, k);
    assert(open_physical(h, w.d, w.r, k)) by {
        reveal(open_physical);
    }
    assert(physical_facts(s.path.startup().served(), h, w, k)) by {
        reveal(ExecutionState::is_run);
        reveal(physical_facts);
    }
    let (o, v) = (s.path.startup(), s.path.startup().served());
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
    lemma_physical_sets::<L, R, B, K, F>(
        v,
        o.step_rule(),
        h,
        (o.spec_opened_plans().spec_checked_checkpoint(), o.opened_from().load_plan, ck),
        w,
        k,
    );
    reveal(e2e_physical);
}

/// **The requests of the cut run are placed right in the run as it is read**, by the engine's
/// `lemma_steps_serve`: it takes no trust assumption about the world. `a` is where the steps of the
/// rule take a token on the device, and `reads_tokens_so` what the session keeps of such steps.
proof fn lemma_session_requests<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, a: TokenSources)
    requires
        read_at(s, w, k),
        startup_facts(s, ck),
        reads_tokens_so(s.handle.steps(), w, s.links(), k, a),
        s.links().feed is Some ==> unfed_depths(
            a,
            rule_place::<L::Ops, R>(s.path.startup().step_rule()),
            rule_request::<L::Ops, R>(s.path.startup().step_rule()),
        ),
    ensures
        rule_requests_ok(seen_of(cut_served(w, k), a), s.path.startup().step_rule()),
{
    let (o, v) = (s.path.startup(), s.path.startup().served());
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_leaves_ground::<P, L, R, F, B, K, W>(s, w, k, ck);
    reveal(startup_facts);
    assert(requests_right(s.handle.steps(), w, o.step_rule())) by {
        reveal(ExecutionState::run_holds);
    }
    reveal(requests_right);
    assert(s.handle.inv()) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    s.handle.lemma_steps();
    // Cutting the run after record `k` splits no group: one record runs all steps that are computed
    // together.
    assert(steps_in_turn(w.r)) by {
        assert(s.run_holds(w));
        reveal(ExecutionState::run_holds);
        reveal(outputs_right);
        lemma_stitched_turns(w, s.links(), s.later());
    }
    assert(w.r.step_graph.steps.is_prefix_of(s.handle.steps().step_graph().steps)) by {
        reveal(steps_right);
    }
    lemma_cut_whole(s.handle.steps(), w.r, k);
    lemma_steps_serve::<L::Ops, R>(s.handle.steps(), w, v.pe(), o.step_rule(), k, a);
}

/// **Every other leaf that the run took in has its length**, from what the session keeps of its
/// steps.
proof fn lemma_session_leaves<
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
        coral_runtime_execution::session::input_ingress::other_leaves_fit(w.d, w.r, s.links()),
{
    let (o, v) = (s.path.startup(), s.path.startup().served());
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_leaves_ground::<P, L, R, F, B, K, W>(s, w, k, ck);
    reveal(startup_facts);
    assert(requests_right(s.handle.steps(), w, o.step_rule())) by {
        reveal(ExecutionState::run_holds);
    }
    reveal(requests_right);
    assert(s.handle.inv()) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    s.handle.lemma_steps();
    lemma_steps_leaves::<L::Ops, R>(
        s.handle.steps(),
        w,
        v.pe(),
        o.step_rule(),
        o.opened_from().row_shape,
    );
}

/// **`serving_facts`**, once the run is physically safe and the kernels computed what their
/// contracts say: steps 5 and 6 of `steps::lines`.
pub(in crate::execution_state) proof fn lemma_session_values_facts<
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
        ran_physical(s.session(), w.d, w.r),
        unfinished_physical(w.d, w.r, k),
        host_works_did(w.d, w.r, s.session().sides.ran()),
        device_ok(w.sem, w.d, w.r),
    ensures
        serving_facts(s.session(), w, k),
{
    let h = s.session();
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_values_lines::<P, L, R, F, B, K, W>(s, w, k);
    lemma_record_inputs_right::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_host_values_right::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_backed_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_session_leaves::<P, L, R, F, B, K, W>(s, w, k, ck);
    assert(open_serving(h, w.d, w.r, k)) by {
        reveal(open_serving);
    }
    reveal(serving_facts);
}

// ---------------------------------------------------------------- What the theorem says
/// The checkpoint that the session was opened from: the model, the files and the digest of each.
pub closed spec fn checkpoint_of<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>) -> Checkpoint<F> {
    let o = s.path.startup();
    Checkpoint {
        model: o.served().model(),
        files: o.opened_from().files,
        pins: o.opened_from().pins,
    }
}

/// The last record that the session has collected. There is one: the open collects the load record.
pub closed spec fn last_collected<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>) -> nat {
    (s.reads.collected() - 1) as nat
}

/// The session has collected a record: the open collects the load record.
pub(super) proof fn lemma_last_collected<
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
        s.holds(),
    ensures
        last_collected(s) + 1 == s.reads.collected(),
{
    reveal(ExecutionState::state_holds);
    reveal(numbers_right);
}

/// **What holds of run `w` of session `s`, for its records `0..=k`, whatever the devices did**:
/// what the release claim's proof (`shown`) takes from the engine as it stands. No line has a
/// condition. That the run was physically safe and the values are the reference's, on the rows
/// about the world, `shown` draws from the premises themselves, by the core's theorems.
///
/// Of each GPU's log: every call is a launch of its plan, one to one, sent under the plan's digest
/// for it; and every copy is one call of the plan's source, destination and length, alone in its
/// entry. Both speak of what was sent, not of what ran. And the GPUs are one group, if a plan runs
/// a collective.
#[verifier::opaque]
spec fn run_serves<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat) -> bool {
    let (o, c) = (s.path.startup(), cut_served(w, k));
    let (rule, asked) = (
        o.step_rule(),
        request_inputs_by_run(s.delivery.emitter().submitted(), s.later()),
    );
    // The table holds what the clients submitted, and the later runs what their requests asked.
    &&& table_admitted::<L::Ops, R>(
        c.m,
        asked,
        rule,
    )
    // What was sent to the GPUs: launches of the plans, each once, and copies that stand alone.
    &&& calls_ok(
        w.d,
        w.r,
    )
    // The records whose results were read were sent whole, and each output came back through a host
    // read of its own record.
    &&& invocations_sent_and_emissions_read_back(
        w.d,
        w.r,
        s.path.view().sides.ran(),
        k,
    )
    // If a plan runs a collective, each of its communicators is one whole vendor group of the GPUs'
    // handles, each at the rank that its launches name. No log shows it: two GPUs in two groups
    // would have the same logs.
    &&& group_joined(
        w.d,
        s.path.view().sides.devices(),
        s.path.view().comms,
    )
    // The deployed graph is the reference's, and the weights are the checkpoint's: no fact of a
    // run.
    &&& rewrites_keep_reference(o.served().pe().policy, w.d.reference_graph, w.d.cert)
    &&& reference_names_full(o.served().pe().policy, w.d.reference_graph, w.d.cert)
    &&& serves_checkpoint::<F, L::Codecs>(w.d, w.r.weights, checkpoint_of(s))
}

/// **The weights that the trace of `s` names are those of the checkpoint's files that `s` was
/// opened from**, each file by its pinned SHA-256. The release claim cannot say it: it names no
/// file's bytes.
pub closed spec fn weights_of_files<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
    forall|pins: PinnedFiles|
        {
            let o = (#[trigger] s.trace(pins)).opened;
            serves_checkpoint::<F, L::Codecs>(o.d, o.weights, checkpoint_of(s))
        }
}

// ---------------------------------------------------------------- The theorem
/// Control of `startup_facts`: a rule that runs several steps in one record but feeds them no
/// tokens is refused.
proof fn lemma_wide_unfed_refused<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, ck: Checkpoint<F>)
    requires
        s.path.startup().step_rule().width() > 1 && !s.links().fed,
    ensures
        !startup_facts(s, ck),
{
    reveal(startup_facts);
}

/// **What the session sent to the GPUs is what its plans say**, from verified startup's facts and
/// the path's lists. It takes no trust assumption about what a device or the host did.
proof fn lemma_session_sent<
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
        calls_ok(w.d, w.r),
        invocations_sent_and_emissions_read_back(w.d, w.r, s.path.view().sides.ran(), k),
{
    let (h, o, v) = (s.session(), s.path.startup(), s.path.startup().served());
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_submitted_launches_match_plans::<P, L, R, F, B, K, W>(s, w, k);
    assert(submitted_launches_ok(w.d, w.r)) by {
        reveal(record_physical_facts);
    }
    assert(accepted::<L, R>(v, o.step_rule())) by {
        reveal(startup_facts);
    }
    lemma_accepted_lines::<L, R>(v, o.step_rule());
    assert(h.opened.1.raw == v.raw()) by {
        reveal(opened_with);
    }
    lemma_session_calls_ok::<B, K>(h, v.pe(), w.r);
    assert(s.path.view().opened.1.raw == v.raw()) by {
        reveal(opened_with);
    }
    lemma_records_sent_and_emissions_read_back::<P, L, R, F, B, K, W>(s, w, k, ck);
}

/// **The GPUs are the deployment's one group**: the path keeps it from the open on.
proof fn lemma_session_group<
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
        s.holds(),
        s.is_run(w),
    ensures
        group_joined(w.d, s.path.view().sides.devices(), s.path.view().comms),
{
    assert(w.d == s.path.startup().served().d()) by {
        reveal(ExecutionState::is_run);
    }
    assert(coral_runtime_execution::session::path::groups::path_state(s.path.view(), w.d)) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_state(s.path.view(), w.d);
}

/// Control of `run_serves`: if a session's GPUs are not their communicators' groups (`path::joins`:
/// a handle that did not join, or two vendor groups), it holds of no run of the session, whatever
/// the logs say.
proof fn lemma_no_group_not_served<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        !group_joined(w.d, s.path.view().sides.devices(), s.path.view().comms),
    ensures
        !run_serves(s, w, k),
{
    reveal(run_serves);
}

/// Control of `run_serves`: it does not hold of a run in which a GPU's log has a call whose digest
/// is that of no launch of its event, whatever the devices did with the call.
proof fn lemma_other_code_not_served<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, dev: DeviceId, n: int, t: int)
    requires
        gpu_entry(w.d, w.r, dev, n),
        w.r.logs[dev][n] is Op && 0 <= t < w.r.logs[dev][n]->Op_sent.len(),
        ({
            let ls = event_of(w.d, w.r, w.r.logs[dev][n]->Op_at).launches;
            forall|l: int|
                0 <= l < ls.len() ==> (#[trigger] ls[l]).digest != w.r.logs[dev][n]->Op_sent[t].code
        }),
    ensures
        !run_serves(s, w, k),
{
    let e = w.r.logs[dev][n]->Op_at;
    if run_serves(s, w, k) {
        assert(calls_ok(w.d, w.r)) by {
            reveal(run_serves);
        }
        reveal(calls_ok);
        reveal(entry_planned);
        let ix = launches_on(event_of(w.d, w.r, e).launches, dev);
        assert(call_planned(w.d, w.r, dev, w.r.logs[dev][n]->Op_sent[t], (e, ix[t])));
    }
}

/// **The run's table holds what its numbers asked for** (`request_inputs_by_run`): the emitter
/// admitted each request that a client submitted, which are those of the stitched run's table, and
/// a later run has the text and the seed of its client's request.
pub(super) proof fn lemma_table_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k),
    ensures
        table_admitted::<L::Ops, R>(
            w.m,
            request_inputs_by_run(s.delivery.emitter().submitted(), s.later()),
            s.path.startup().step_rule(),
        ),
{
    let (rule, emit) = (s.path.startup().step_rule(), s.delivery.emitter());
    lemma_clients_lines::<P, L, R, F, B, K, W>(s, w, k);
    reveal(clients_facts);
    emit.lemma_table_admitted::<L::Ops, R>(&rule, s.stitched(w).m);
    assert(later_right(w, s.links(), s.later())) by {
        assert(s.run_holds(w));
        reveal(ExecutionState::run_holds);
    }
    lemma_table_by_runs::<L::Ops, R>(w, s.links(), s.later(), emit.submitted(), rule);
}

/// **What a running session serves is what the end-to-end theorem says**, of run `w` of it, for its
/// collected records `0..=k`.
proof fn theorem_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k),
        startup_facts(s, checkpoint_of(s)),
    ensures
        run_serves(s, w, k),
{
    let (h, o, v) = (s.session(), s.path.startup(), s.path.startup().served());
    let (rule, asked) = (
        o.step_rule(),
        request_inputs_by_run(s.delivery.emitter().submitted(), s.later()),
    );
    let ck = checkpoint_of(s);
    let startup = (o.spec_opened_plans().spec_checked_checkpoint(), o.opened_from().load_plan, ck);
    lemma_session_lines::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_session_sent::<P, L, R, F, B, K, W>(s, w, k, ck);
    lemma_session_group::<P, L, R, F, B, K, W>(s, w);
    lemma_table_right::<P, L, R, F, B, K, W>(s, w, k);
    lemma_table_cut::<L::Ops, R>(w, rule, k, asked);
    assert(accepted::<L, R>(v, rule) && ck.model == v.model() && startup.0.checked::<F, L::Codecs>(
        v.model(),
        v.raw(),
        startup.1,
        ck.files,
        ck.pins,
    )) by {
        reveal(startup_facts);
    }
    lemma_session_serves::<P, L, R, B, K, F>(v, rule, h, startup, w, k);
    reveal(run_serves);
}

// ---------------------------------------------------------------- The life of a session
/// **One turn of a session**: what a call did, with what the call had in hand. `submit_plan` is a
/// submission; `observe` is collections, then a loss, a drop or a wait that found nothing;
/// `deliver` is a delivery, `readback` and a refused delivery are `ReadoutsKept`; `end_request` and
/// `shutdown` are ends; `give_up` is a loss; `admit_waiting` is admissions; and each call of the
/// engine or its policy is a turn of its own.
#[allow(clippy::large_enum_variant, reason = "a ghost value: it is never stored")]
pub(in crate::execution_state) ghost enum Did<'t, O: OpList, R: StepRule<O>> {
    /// A submission, whatever the devices answered.
    Submitted { s: Sending<'t, O, R> },
    /// A submission that finished was collected.
    Collected { b: CameBack },
    /// The session stopped.
    Lost,
    /// The outputs of requests that are over were dropped.
    Dropped,
    /// A delivery.
    Handed { ids: Seq<u64>, outs: Seq<Readout> },
    /// A request ended.
    Ended { q: ReqId },
    /// The readouts stayed as they were.
    ReadoutsKept,
    /// One admission.
    Admitted,
    /// A call of the engine or its policy.
    Engine,
    /// A wait that found nothing finished, or a submission that was refused after it held places or
    /// built its block.
    Still,
}

/// The transition `t` did `x`.
pub(in crate::execution_state) open spec fn did<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, x: Did<'t, L::Ops, R>) -> bool {
    match x {
        Did::Submitted { s } => submitted(t, s),
        Did::Collected { b } => submission_collected(t, b),
        Did::Lost => lost(t),
        Did::Dropped => dropped(t),
        Did::Handed { ids, outs } => handed(t, ids, outs),
        Did::Ended { q } => request_ended(t, q),
        Did::ReadoutsKept => readouts_kept(t),
        Did::Admitted => request_admitted(t),
        Did::Engine => engine_only(t),
        Did::Still => still(t),
    }
}

/// **A turn keeps the invariant**, whatever it was: every call's join in one place.
proof fn lemma_turn_holds<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, x: Did<'t, L::Ops, R>)
    requires
        t.before(),
        did(t, x),
    ensures
        t.new.holds(),
        t.new.grew(&t.old),
{
    match x {
        Did::Submitted { s } => lemma_submit_holds::<P, L, R, F, B, K, W>(t, s),
        Did::Collected { b } => lemma_back_holds::<P, L, R, F, B, K, W>(t, b),
        Did::Lost => {
            lemma_lost_all::<P, L, R, F, B, K, W>(t);
            lemma_small_holds::<P, L, R, F, B, K, W>(t);
        },
        Did::Dropped => {
            lemma_dropped_all::<P, L, R, F, B, K, W>(t);
            lemma_small_holds::<P, L, R, F, B, K, W>(t);
        },
        Did::Handed { ids, outs } => lemma_handed_holds::<P, L, R, F, B, K, W>(t, ids, outs),
        Did::Ended { q } => {
            lemma_left_all::<P, L, R, F, B, K, W>(t, q);
            lemma_small_holds::<P, L, R, F, B, K, W>(t);
        },
        Did::ReadoutsKept => {
            lemma_put_back_all::<P, L, R, F, B, K, W>(t);
            lemma_small_holds::<P, L, R, F, B, K, W>(t);
        },
        Did::Admitted => lemma_admit_holds::<P, L, R, F, B, K, W>(t),
        Did::Engine => {
            lemma_engine_all::<P, L, R, F, B, K, W>(t);
            lemma_small_holds::<P, L, R, F, B, K, W>(t);
        },
        Did::Still => lemma_still_holds::<P, L, R, F, B, K, W>(t),
    }
}

/// **The states of a session, one turn after another**: `turns[i]` says what led from `sessions[i]`
/// to `sessions[i + 1]`, with a run of the first.
pub(in crate::execution_state) open spec fn went_on<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    sessions: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>,
    turns: Seq<(Served, Did<'t, L::Ops, R>)>,
) -> bool {
    &&& sessions.len() == turns.len() + 1
    &&& forall|i: int|
        0 <= i < turns.len() ==> {
            let (w, x) = #[trigger] turns[i];
            sessions[i].is_run(w) && did(
                SessionTransition { old: sessions[i], new: sessions[i + 1], w, w2: w },
                x,
            )
        }
}

/// The invariant and verified startup's facts after any number of turns.
proof fn lemma_went_on<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(sessions: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>, turns: Seq<(Served, Did<'t, L::Ops, R>)>)
    requires
        went_on(sessions, turns),
        sessions[0].holds(),
        startup_facts(sessions[0], checkpoint_of(sessions[0])),
    ensures
        sessions.last().holds(),
        startup_facts(sessions.last(), checkpoint_of(sessions.last())),
    decreases turns.len(),
{
    if turns.len() > 0 {
        let n = turns.len() - 1;
        let (s0, t0) = (sessions.drop_last(), turns.drop_last());
        assert forall|i: int| 0 <= i < t0.len() implies {
            let (w, x) = #[trigger] t0[i];
            s0[i].is_run(w) && did(SessionTransition { old: s0[i], new: s0[i + 1], w, w2: w }, x)
        } by {
            assert(t0[i] == turns[i] && s0[i] == sessions[i] && s0[i + 1] == sessions[i + 1]);
        }
        lemma_went_on::<P, L, R, F, B, K, W>(s0, t0);
        let (w, x) = turns[n];
        assert(s0.last() == sessions[n] && sessions.last() == sessions[n + 1]);
        lemma_turn_holds::<P, L, R, F, B, K, W>(
            SessionTransition { old: sessions[n], new: sessions[n + 1], w, w2: w },
            x,
        );
        // The verified startup is the one that the session had: no call changes it.
        reveal(startup_facts);
    }
}

/// **The end-to-end theorem, from the open on**: a session that was opened and went on by any turns
/// serves what the theorem says. It rests on every statement of `steps`, and on no invariant that a
/// caller has to hand in.
pub(in crate::execution_state) proof fn theorem_session_life<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(
    sessions: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>,
    turns: Seq<(Served, Did<'t, L::Ops, R>)>,
    o: OpenedWith<B, K>,
)
    requires
        went_on(sessions, turns),
        opened(sessions[0], o),
        startup_facts(sessions[0], checkpoint_of(sessions[0])),
    ensures
        forall|pins: PinnedFiles| release_claim(#[trigger] sessions.last().trace(pins)),
        forall|pins: PinnedFiles| claimed_by_any(#[trigger] sessions.last().trace(pins)),
{
    lemma_open_holds::<P, L, R, F, B, K, W>(sessions[0], o);
    lemma_went_on::<P, L, R, F, B, K, W>(sessions, turns);
    assert forall|pins: PinnedFiles|
        release_claim(#[trigger] sessions.last().trace(pins)) && claimed_by_any(
            sessions.last().trace(pins),
        ) by {
        shown::theorem_claim(sessions.last(), pins);
    }
}

// ---------------------------------------------------------------- Of the owner
/// The emitter of a session that holds its invariant keeps its own, for verified startup's rule,
/// and its history is the session's.
pub(in crate::execution_state) proof fn lemma_emitter_kept<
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
        s.holds(),
    ensures
        s.delivery.emitter().inv::<L::Ops, R>(&s.path.startup().step_rule()),
        s.delivery.emitter().history() == s.delivery.history(),
{
    let w = choose|w: Served| #[trigger] s.is_run(w);
    assert(s.handle.rule() == s.path.startup().step_rule()) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    assert(delivery_right(s.delivery, s.handle, s.stitched(w))) by {
        reveal(ExecutionState::run_holds);
    }
    reveal(delivery_right);
    s.delivery.lemma_emit::<L::Ops, R>(
        &s.handle.outputs(),
        &s.handle.rule(),
        s.handle.steps().schema(),
        s.stitched(w),
    );
}

/// **What the session shows of each run that its trace can be** (`shown`), and what the operators
/// and the number formats of the trace mean: for a proof beside this module.
pub(in crate::execution_state) proof fn lemma_each_run_shown<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles)
    requires
        s.holds(),
        startup_facts(s, checkpoint_of(s)),
    ensures
        s.trace(pins).opened.d == s.path.startup().served().d(),
        s.trace(pins).opened.sem == sem_of(s.path.startup().served().pe()),
        forall|w: Served| #[trigger]
            run_of(s.trace(pins), w) ==> coral_spec::claim::shown(s.trace(pins), w),
{
    shown::lemma_meanings_opened(s, pins);
    assert forall|w: Served| #[trigger] run_of(s.trace(pins), w) implies coral_spec::claim::shown(
        s.trace(pins),
        w,
    ) by {
        shown::lemma_shown(s, pins, w);
    }
}

/// What verified startup gives, of the session's own startup and checkpoint: for a method that
/// lends a theorem to the session's owner. No runtime effect.
pub(in crate::execution_state) fn startup_known<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: &ExecutionState<'a, P, L, R, F, B, K, W>)
    ensures
        startup_facts(*s, checkpoint_of(*s)),
{
    s.path.startup_ref().facts();
    proof {
        reveal(plans_opened);
        reveal(startup_facts);
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// **The release claim, of the session that a caller has**: of what it did
    /// (`ExecutionState::trace`). Nothing is asked: the owner's type invariant and verified
    /// startup's own give all that is known of the session. No runtime effect. It holds by every
    /// measure of what is an acceptable result too, not by the served library's alone
    /// (`claimed_by_any`). And its weights are those of the files that it was opened from
    /// (`weights_of_files`).
    ///
    /// **`pins` is any**: the session does not know which published files it was opened from, so
    /// that they are these is for whoever opened it to say, the server's gate.
    pub fn serves(&self)
        ensures
            forall|pins: PinnedFiles| release_claim(#[trigger] self.execution_state().trace(pins)),
            forall|pins: PinnedFiles| claimed_by_any(#[trigger] self.execution_state().trace(pins)),
            weights_of_files(self.execution_state()),
    {
        let state = self.state_ref();
        state.path.startup_ref().facts();
        proof {
            assert(startup_facts(*state, checkpoint_of(*state))) by {
                reveal(plans_opened);
                reveal(startup_facts);
            }
            assert forall|pins: PinnedFiles|
                release_claim(#[trigger] state.trace(pins)) && claimed_by_any(
                    state.trace(pins),
                ) by {
                shown::theorem_claim(*state, pins);
            }
            assert forall|pins: PinnedFiles|
                {
                    let o = (#[trigger] state.trace(pins)).opened;
                    serves_checkpoint::<F, L::Codecs>(o.d, o.weights, checkpoint_of(*state))
                } by {
                shown::theorem_claim(*state, pins);
            }
        }
    }

    /// **The output of one client**, whose stream is `x`: if it is a stream of this session, that
    /// is the session's history. Nothing is asked: it holds of every stream at every later state,
    /// also of one that has ended. Whose stream it is is a condition, since code cannot ask it. No
    /// runtime effect.
    pub fn serves_stream(&self, x: &Stream<W>)
        ensures
            x.ident().session == self.execution_state().clients_at() ==> stream_reads_sent_chunks(
                *x,
                self.execution_state().submitted(),
                self.execution_state().history(),
            ),
    {
        let known = x.lasting_facts();
        let state = self.state_ref();
        let (rule, emit) = (state.handle.rule_ref(), state.delivery.emit_ref());
        proof {
            lemma_emitter_kept(*state);
            assert(state.handle.rule() == state.path.startup().step_rule()) by {
                reveal(ExecutionState::state_holds);
                reveal(engine_right);
            }
        }
        emit.lemma_client_claim::<L::Ops, R>(rule, Ghost(*x), &known);
    }
}

} // verus!
