//! **What the producer and the claim take of the running session**: for each list of open lines,
//! the lemma that gives it from the invariant. `h` is the session as the producer reads it
//! (`ExecutionState::session`), `w` any run of it, and `k` its last collected record.
//!
//! **The order, which has no circle.** Each step takes only the invariant, the trust assumptions
//! that it names, and the steps above it:
//!
//! | Step | Lemma | Where | Takes beside the invariant | A false run that it refuses |
//! | --- | --- | --- | --- | --- |
//! | 1 | `lemma_session_lines` | proved in `lines` | verified startup's facts | the run has a step that the lineage never linked |
//! | 2 | `lemma_staging_slots_kept` | proved in `slots` | nothing | a slot is written while an upload of an earlier record may read it |
//! | 2 | `lemma_submitted_launches_match_plans` | proved in `launches` | nothing | a record's argument is outside its plan's frame |
//! | 2 | `lemma_session_reads_waited` | proved in `replays` | 1; verified startup's facts | a host read that did not wait for the readback its plan has for it |
//! | 2 | `lemma_path_lines` | proved in `path` | what the three above give | record 1 ran with homes that nobody made at open |
//! | 3 | `lemma_host_work_fits_session` | proved in `host_lines` | 2; `ran_physical` | an upload that finished and copied what no fill left |
//! | 3 | `lemma_seen_lines` | proved in `readouts_lines` | nothing | record `k` was collected with a part that no `Saw` covers |
//! | 4 | none: `serves::lemma_physical_sets`, which is proved | join | 1 to 3 | |
//! | 5 | `lemma_values_lines` | proved in `lines` | nothing | the run fed a row that the lines do not call fed |
//! | 5 | `lemma_record_inputs_right` | proved in `serving_names` | 4; `device_ok` | a cached page read before the record that writes it |
//! | 5 | `lemma_host_values_right` | proved in `host_serving` | 1 and 4; `device_ok` | a weight that no host unit of the load read from the file |
//! | 5 | `lemma_leaves_ground` | proved in `requests` | verified startup's facts | a request with a temperature that the rule does not admit |
//! | 5 | `lemma_backed_lines` | proved in `readouts_backed` | 1 and 4; `device_ok` | an output written down that the record's exit fact does not state |
//! | 5 | `lemma_emitted_lines` | proved in `readouts_lines` | nothing | one step's output written down twice, with two words |
//! | 6 | `lemma_claim_lines` | proved in `clients` | 4 | a delivered output of a record that has not finished |
//! | 6 | `lemma_clients_lines` | proved in `clients` | nothing | the table names a request that the emitter never admitted |
//!
//! Physical safety takes steps 1 to 4 alone. `uploads_filled` and `host_works_fit` come from
//! `lemma_host_work_fits_session`, so they rest on `ran_physical` and never on `device_ok`: the
//! submission rules come from step 2 (`producer::lemma_submission_rules`), and the uploads from the
//! rules.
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
use coral_runtime_plugin::plugin::host::host_works_did;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::askers_admitted;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::entry_kinds::entry_kinds_known;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{states_by_rows::states_named_by_rows, stores::StoreList};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_buffer_parts::buffer_parts_followed;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_whole::{lasting_fits, lasting_stated};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::model::model_matches;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::served_rewrite::operators_linked;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::param_parts::parts_kept;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells_kind::kept_cells;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::cache_writes_at_slots;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{name_facts, readout_facts, verified};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::staging_order_facts::staging_order_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_record_facts::{
    record_physical_facts, record_serving_facts,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_work_facts::{
    host_work_physical_facts, host_work_serving_facts,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::log_order_facts::log_order_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened::{leaf_shapes, leaves_fit};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::{
    kept_apart::one_place_each, states_named_by_record::states_named_by_record,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_rule::no_last_picks;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_picks::picks_followed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::premises::rule_checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup::fed_token::fed_token_ok;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{
    emissions_backed, open_rules, plans_accepted, ran_physical,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::records_seen::seen_upto;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::serves::{accepted, claim_facts, clients_facts, opened_with};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::{meaning_stays, session_runs, session_values};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::steps_ground;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{emitted_once, stages_apart};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::device_ok;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
use vstd::prelude::*;

verus! {

/// The invariant holds, `w` is a run of the session, and `k` is the last collected record.
pub(in crate::execution_state) open spec fn read_at<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat) -> bool {
    s.holds() && s.is_run(w) && k + 1 == s.reads.collected()
}

/// **What verified startup gives, stated of the session's own startup** (`VerifiedStartup::facts`,
/// which exec code calls, since a proof fn cannot ask for a type's invariant). `ck` has the model
/// and the files that verified startup checked.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn startup_facts<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, ck: Checkpoint<F>) -> bool {
    let (o, v) = (s.path.startup(), s.path.startup().served());
    &&& accepted::<L, R>(v, o.step_rule()) && rule_checked::<L::Ops, R>(
        v.d(),
        v.pe(),
        o.step_rule(),
    )
    // The parts of `accepted`, as the lemmas of each step take them.
    &&& verified(v.d(), v.pe()) && readout_facts(v.raw()) && name_facts(v.raw(), v.keys())
        && plans_accepted(
        v.raw(),
        v.pe(),
    )
    // Which parts of a kept value each plan states, that a cache is written one cached position at
    // a time, and that each stored entry fact is of a kind that a session has a source for
    // (`VerifiedDeployment::rule_facts`).
    &&& parts_kept(v.raw()) && buffer_parts_followed(v.raw(), v.keys().parts)
        && cache_writes_at_slots(v.raw()) && kept_cells(v.raw()) && entry_kinds_known::<L::Stores>(
        v.raw(),
    ) && <L::Stores as StoreList>::all_kept(
        v.raw(),
        v.keys().parts,
    )
    // Under a rule without a feed edge, no plan starts from an output kept for the next record,
    // since no earlier record leaves one (`open_rule`).
    &&& s.links().feed is None ==> no_last_picks(
        v.raw(),
    )
    // Under a rule with one, a step that takes its token on the device takes the one that the host
    // reads, and no other value sees where it came from (`check_fed_token`).
    &&& fed_token_ok(
        v.pe().codecs,
        v.d(),
        s.links(),
    )
    // Where the answers are blocks that rounds write, a row of its record names every value of a
    // state, so the state's source is the same whether its request is told by its rounds or by its
    // pages (`names_carry::lemma_state_sourced_renamed`).
    &&& s.links().across != s.links().input_edge ==> states_named_by_rows::<L::Kinds>(
        v.raw(),
    )
    // Some plan computes each output that such a fact is about, and each plan that computes it
    // leaves it where the fact reads it.
    &&& picks_followed(
        v.raw(),
        v.keys().parts,
    )
    // Each value that lasts is stated whole at each exit, and the graph and the weight rows are the
    // model's.
    &&& lasting_stated(v.raw()) && lasting_fits(v.raw()) && model_matches(
        v.model(),
        v.raw(),
    )
    // Each operator number of the plans means what the linked list says under its name.
    &&& operators_linked::<L::Ops>(
        v.raw(),
        v.pe().policy,
    )
    // A rule that may add several steps per record feeds them their tokens: otherwise nothing would
    // say what a step reads that is fed none (`StepRule::lemma_committed_fed`). `open_rule` refuses
    // a rule of several steps that the host does not feed (`width_opens`).
    &&& 1 <= o.step_rule().width() && (o.step_rule().width() > 1
        ==> s.links().fed)
    // `open_rule` refuses a rule whose output stages are not its own, so the step graph shows which
    // steps gave an output.
    &&& stages_apart(s.links())
    &&& ck.model == v.model() && ck.files == o.opened_from().files && ck.pins
        == o.opened_from().pins
    &&& o.spec_opened_plans().spec_checked_checkpoint().checked::<F, L::Codecs>(
        v.model(),
        v.raw(),
        o.opened_from().load_plan,
        ck.files,
        ck.pins,
    )
    &&& leaves_fit(
        v.d(),
        s.links(),
        leaf_shapes::<L::Ops, R>(o.step_rule(), o.opened_from().row_shape),
    )
    // When the copies go to the copy stream, each buffer that keeps pages or states has a place of
    // its own, and a step names states only by its record's words.
    &&& o.spec_opened_plans().spec_uses_copy_stream() ==> one_place_each::<L::Kinds>(v.raw())
        && states_named_by_record::<L::Kinds, K::Unit>(v.raw(), o.spec_opened_plans().spec_plans())
}

} // verus!
