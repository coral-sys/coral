//! **The proof of `lemma_record_inputs_right`**, as `steps` states it. This file joins its parts,
//! and has two of them itself: the words of the staged tables (`lemma_table_words`) and the
//! arrivals (`lemma_arrivals`). `serving_pages` shows where the stored entry facts come from.
//!
//! **Both rest on the block that a record was given** (`lemma_block_stands`). The session gave each
//! part of it to a host unit of the record (`inbox_given`), so the inbox holds it at every event
//! (`block_stays`), and each part arrives at its device block by the copy's channel
//! (`past::chain::lemma_part_arrives`), which `cache_slots::lemma_part_copied` lands at the
//! record's events.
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
use super::host_filled::lemma_filled_by_rules;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_sources::all_sources_in;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::says_no_word;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_open::contract_at;
#[cfg(verus_keep_ghost)]
use super::serving_pages::{
    lemma_ground, lemma_page_lines, lemma_paged_word_arrives, lemma_plan_kind, lemma_sourced_lines,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::block_stays::{
    block_given, in_records, lemma_block_at_ends, lemma_block_stays, lemma_event_op_of, part_given,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::cache_slots::{block_everywhere, part_arrives, parts_arrive};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::concurrent_copies::copies_off_staged;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::load_read::lemma_records_whole;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::rule_checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::channel::Patch;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::copy_peers_host;
#[cfg(verus_keep_ghost)]
use super::records_upload::{copies_ask_none, is_update};
#[cfg(verus_keep_ghost)]
use super::records_upload::past::{lemma_part_arrives, path_read};
#[cfg(verus_keep_ghost)]
use super::records_upload_staged::lemma_copies_ask_none;
#[cfg(verus_keep_ghost)]
use super::slots::lemma_plan_facts;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::inbox_given::{inbox_given, part_item, part_taken};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::fed_ingress::arrivals_hold;
#[cfg(verus_keep_ghost)]
use super::ops_met::lemma_ops_met;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_sources::{lemma_op_stores_miss, writes_miss};
#[cfg(verus_keep_ghost)]
use super::feeds_there::lemma_feed_tokens;
#[cfg(verus_keep_ghost)]
use super::previous_steps_read::lemma_back_words;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::kept_there::{lemma_carried_kept, lemma_leaf_kept};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::leaves::{
    client_fact, leaf_fact_ok, made_env, LeafCheckInputs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::{
    lemma_recorded_lines, lemma_words_lines, names_recorded, words_in_place,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::plan_takes::kind_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::words::names_words;
use coral_runtime_execution::session::names::words_there::SentBlock;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::words_there::{copy_read, lemma_words_held, rows_read};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    as_token_record, items::record_kind, lemma_runs_no_step, plan_takes::opened_kind,
};
#[cfg(verus_keep_ghost)]
use super::copies_named::{copied_value, lemma_by_param_guards, lemma_copy_read};
use coral_runtime_execution::session::leaves_given::LeafValueRules;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::{
    leaf_value_rules, lemma_due_named, leaf_due, leaf_ground, run_leaves, value_due,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::first_lines;
use coral_runtime_execution::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    in_session::kept_for, lemma_named_lines, named_as, batched_requests_of_kind,
    step_across::names_over,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_record_facts::record_serving_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{opened_ok, plan_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::params_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::others_join::{
    lemma_load_reads_weights, lemma_update_no_word, load_reads_weights,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{lemma_placed_whole, lemma_unit_left};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state, path_holds, path_state};
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{lemma_steps_shape, lemma_written_subs, ran_physical};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{inputs_below, rows_right, steps_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_fit::{uploads_filled};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::weights_sourced::lemma_lasting_guards;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::{
    by_request, names_batched_requests, of_batched_request, InvocationKind,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::{
    plan_reads_block_table, record_page_lists,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{byte_in, params_are};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::leaves::{
    lemma_optimized_graph_client_input, lemma_made_ingress, lemma_made_not_arriving,
};
use coral_runtime_table_checks::staged_facts::record_check::{
    InboxPart, InvocationCheckInputs, InvocationPlaces,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::{
    block_checked, block_in, leaves_hold, part_in_memory,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_keys::{earlier_step, lemma_last_earlier_apart};
use coral_plan_verifier::staged_copy::StagedCopy;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::{
    part_copy, fill_states, part_opened, places_opened, slot_whole,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::lemma_submission_logged;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{lemma_listed_logged, lemma_log_of_owners};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::owner_order::lemma_owner_log;
use coral_runtime_runner::runner::record::LogOwner;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{lemma_item_parts, occurrence, owner_in};
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links, schema_links, lemma_agrees_at, lemma_step_graph_links, line, record_below,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::linked_steps::lemma_row_stage;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::plain_lines::lemma_value_stage;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::{copies_ok};
use coral_plan_ir::data::{AssertData, DeploymentData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::derived_links::lemma_client_leaf_kept;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::entry_kinds::{entry_kinds_known, kind_known, updates_only};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::page_copies::{by_param, position_by_param_only};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::is_param;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_covers::paged;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::reads_pages;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_picks::computes_value;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_whole::lasting;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::proposals::{proposes, states_no_value};
use coral_plan_units::key_plans::KeyForms;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_input_kinds_ok, value_leaf_ok, value_stage_ok};
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{leaves_covered, links_ok, stages_ok};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lemma_unit_checked, name_facts, readout_facts, verified};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{frame_args};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{host_entries_own, names_honest, source_byte, sources_apart};
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::{host_works_did, sources_named_ok};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::EventExecution;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    event_chain_ok, event_ok, ints_hold, views_footprint, views_write_bytes,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::input_value;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::lemma_derive_fields;
use coral_spec::model::eval::{CodecEnv, Outcome};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::admissible_data;
use coral_spec::model::graph::{StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{base_id, instantiated, is_pad};
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::{invocations_replay_through, unfinished_physical};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{lemma_finished_invocations, lemma_unfinished};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::staged_tables::only_upload_writes;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{plans_run, written};
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_states::no_store;
use vstd::prelude::*;

verus! {

/// **What the four parts of the serving lines assume**: the premises of
/// `lemma_record_inputs_right`.
pub(super) open spec fn serving_at<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>) -> bool {
    &&& read_at(s, w, k) && startup_facts(s, ck)
    &&& unfinished_physical(w.d, w.r, k)
    &&& host_works_did(w.d, w.r, s.session().sides.ran())
    &&& ran_physical(s.session(), w.d, w.r) && device_ok(w.sem, w.d, w.r)
}

// ---------------------------------------------------------------- 1. An event, and a plan that
// fills a slot
/// The event of the run's record that occurrence `e` names.
pub(super) open spec fn event_at(r: Run, e: EventRef) -> EventExecution {
    r.invocations[e.step as int].units[e.unit as int].events[e.local as int]
}

/// A plan whose unit fills a slot from an inbox states that the two are equal, so it is not the
/// plan of a copy.
pub(super) proof fn lemma_fill_says(
    dd: DeploymentData,
    q: int,
    u: int,
    slot: BufferIx,
    inbox: BufferIx,
    n: int,
)
    requires
        fill_states(dd, q, u, slot, inbox, n),
    ensures
        !says_no_word(dd, q),
{
    reveal(fill_states);
    reveal(says_no_word);
    assert(contract_at(dd, q, u).events@[0].int_post@.len() > 0);
}

// ---------------------------------------------------------------- 2. The block that a record was
// given
/// Part `part` of the block was given to a host unit of the listed record `n`, which was submitted
/// whole.
proof fn lemma_part_given<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    n: int,
    part: InboxPart,
    block: Seq<u8>,
) -> (at: (DeviceId, int, EventRef))
    requires
        path_state(p, d),
        p.sides.logs_are(r.logs) && coral_runtime_execution::session::session_run::records_are(
            p.lists.2,
            r,
        ),
        host_entries_own(d, r),
        0 <= n < p.next,
        part_taken(p.lists.0[n].frame, p.lists.0[n].ws, part, block),
    ensures
        part_given(d, r, p.sides.ran(), n, part, block, at),
{
    let (s, l, y) = (p.sides, p.lists, p.lists.0[n]);
    lemma_state(p, d);
    lemma_placed_whole(p, d, n);
    lemma_listed_number(p.host, s, l, d);
    lemma_listed_logged(p.host, s, l, d);
    lemma_records_are(l.2, r);
    lemma_log_of_owners(s);
    reveal(part_taken);
    let i = choose|i: int| #[trigger] part_item(y.frame, y.ws, part, block, i);
    reveal(part_item);
    lemma_submission_logged(s, l.0, n, i);
    lemma_unit_left(s, l.0, l.1, n, i);
    let owner = y.ws[i].owner;
    let (j, t) = (owner->Host_0 as int, y.placed[i].1 as int);
    lemma_owner_log(s, owner, r.logs);
    lemma_item_parts(s, y.k, y.ws[i]);
    assert(owner_in(s, LogOwner::Host(j as usize)));
    s.lemma_owner_ran_len(j);
    s.lemma_ran_at(j, t);
    let (h, e) = (s.hosts()[j].host(), occurrence(y.k, y.ws[i]));
    assert(is_host(d.devices, h) && logged(r.logs, h, t, e));
    assert(is_event(d, r, e)) by {
        reveal(host_entries_own);
    }
    assert(l.2[n].args == frame_args(y.frame) && r.invocations[n].args == l.2[n].args);
    assert(part_given(d, r, s.ran(), n, part, block, (h, t, e))) by {
        reveal(part_given);
    }
    (h, t, e)
}

/// `block_given` holds of that one part.
pub(super) proof fn lemma_one_given<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    n: int,
    part: InboxPart,
    block: Seq<u8>,
)
    requires
        path_state(p, d),
        p.sides.logs_are(r.logs) && coral_runtime_execution::session::session_run::records_are(
            p.lists.2,
            r,
        ),
        host_entries_own(d, r),
        0 <= n < p.next,
        part_taken(p.lists.0[n].frame, p.lists.0[n].ws, part, block),
    ensures
        block_given(d, r, p.sides.ran(), n, seq![part], block),
{
    let ran = p.sides.ran();
    let at = lemma_part_given(p, d, r, n, part, block);
    assert(seq![part][0] == part && part_given(d, r, ran, n, seq![part][0], block, at));
    reveal(block_given);
}

/// **A part that the record was given stays in its inbox**, in every memory of every record.
pub(super) proof fn lemma_part_stays<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    raw: DeploymentData,
    r: Run,
    at: (nat, int),
    part: InboxPart,
    block: Seq<u8>,
)
    requires
        path_state(p, raw.den()) && p.sides.logs_are(r.logs)
            && coral_runtime_execution::session::session_run::records_are(p.lists.2, r),
        coral_runtime_execution::session::producer::steps_written(raw.den(), r),
        readout_facts(raw),
        unfinished_physical(raw.den(), r, at.0),
        host_work_assumptions(raw.den(), r, p.sides.ran()),
        0 <= at.1 <= at.0 && at.1 < p.next && at.0 < r.invocations.len(),
        part_taken(p.lists.0[at.1].frame, p.lists.0[at.1].ws, part, block),
    ensures
        forall|e: EventRef| #[trigger]
            in_records(r, e) ==> part_in_memory(
                event_at(r, e).m0,
                r.invocations[at.1].args,
                part,
                block,
            ) && part_in_memory(event_at(r, e).m1, r.invocations[at.1].args, part, block),
        part_in_memory(invocation_exit(r.invocations[at.1]), r.invocations[at.1].args, part, block),
{
    let ((k, n), d, ran, one) = (at, raw.den(), p.sides.ran(), seq![part]);
    lemma_one_given(p, d, r, n, part, block);
    assert(plans_run(d, p.lists.2)) by {
        lemma_state(p, d);
    }
    assert(invocations_args_ok(d, r) && seal_physical(d)) by {
        lemma_unfinished(d, r, k);
    }
    let bodies = lemma_written_subs(d, r, p.lists.2);
    lemma_block_stays(d, p.lists.2, bodies, r, ran, at, (one, block));
    lemma_block_at_ends(d, p.lists.2, bodies, r, ran, at, (one, block));
    reveal(block_in);
    assert(one[0] == part);
    assert forall|e: EventRef| #[trigger] in_records(r, e) implies part_in_memory(
        event_at(r, e).m0,
        r.invocations[n].args,
        part,
        block,
    ) && part_in_memory(event_at(r, e).m1, r.invocations[n].args, part, block) by {
        assert(block_in(event_at(r, e).m0, r.invocations[n].args, one, block) && block_in(
            event_at(r, e).m1,
            r.invocations[n].args,
            one,
            block,
        ));
        assert(part_in_memory(event_at(r, e).m0, r.invocations[n].args, one[0], block)
            && part_in_memory(event_at(r, e).m1, r.invocations[n].args, one[0], block));
    }
    assert(part_in_memory(invocation_exit(r.invocations[n]), r.invocations[n].args, one[0], block));
}

/// **No op of the run stores into the source of a host unit**: no record writes one, and each op
/// stayed in its event.
proof fn lemma_sources_stay(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: nat,
)
    requires
        unfinished_physical(d, r, k),
        entry_facts_hold_below(d, r, r.trace.ops.len() as int),
        names_honest(ran) && sources_unwritten(d, r, ran),
    ensures
        sources_named_ok(r, ran),
{
    reveal(sources_unwritten);
    let src = choose|src: ISet<Addr>| #[trigger]
        all_sources_in(d, ran, src) && writes_miss(d, r, src);
    let n = r.trace.ops.len() as int;
    lemma_unfinished(d, r, k);
    reveal(names_honest);
    reveal(sources_named_ok);
    assert forall|x: (DeviceId, int), a: Addr, i: int|
        ran.contains_key(x) && #[trigger] source_byte(ran[x], a) is Some && 0 <= i
            < r.trace.ops.len() implies !(#[trigger] r.trace.ops[i].event.stores.contains(a)) by {
        assert(src.contains(a)) by {
            reveal(all_sources_in);
        }
        assert(op_event_ok(d, r, i)) by {
            reveal(ops_in_events);
        }
        assert(ops_name_events(r)) by {
            reveal(submission_prefix_rules);
        }
        lemma_entry_facts_hold_at(d, r, n, i);
        lemma_op_stores_miss(d, r, src, i, a);
    }
}

/// **What record `k`, of a batch, of one request or of values, was sent.** `m` and `block` are as
/// `record_written` has them, at the places of the record's plan as verified startup checked them.
// verus-lint: allow(bytes): the block that the record was sent, compared whole
pub(super) open spec fn block_known<U>(
    x: Written<U>,
    k: int,
    m: InvocationCheckInputs,
    block: Seq<u8>,
) -> bool {
    let (s, kind, tables) = (x.lists.2[k], x.kinds[k], x.tables);
    let po = x.opened[s.plan as int];
    let at = po.spec_table_places();
    let effects = record_effects(kind);
    // The plan's places, and what its names read there.
    &&& s.plan < x.opened.len() && s.plan < x.raw.plans@.len() && places_opened(
        x.raw,
        s.plan as int,
        at,
    ) && names_words(
        x.raw,
        s.plan as int,
        at,
    )
    // The block, as it was checked.
    &&& block_checked(block, m) && params_are(m.params, s.args)
    &&& m.parts == at.parts@ && m.cells == at.cells@ && m.picks == at.picks && m.feed == at.feed
        && m.every_step == at.every_step
    &&& m.requests_param == at.requests_param && m.picks_param == at.picks_param && m.aux_inputs
        == at.aux_inputs
    &&& units_read(kind, m.token_aux_inputs)
    &&& m.recurrent_states == at.recurrent_states@ && (effects.gets_store_words ==> (x.gave)(
        k,
        m.words,
    ) || no_store(at.recurrent_states@))
    &&& m.leaves.steps == s.steps && names_over(s.names, kind, m.leaves.names, x.kept_at(k))
    &&& m.leaves.facts == x.raw.plans@[s.plan as int].entry@ && m.leaves.graph
        == x.raw.reference_graph.den() && m.leaves.cx == po.spec_plan_entry_facts().cx()
    &&& m.leaves.load == StepId(0) && m.leaves.batch == batched_requests_of_kind(kind) && (
    m.carried.len() > 0 ==> effects.carries)
    &&& m.leaves.names == m.leaves.batch.names(m.leaves.load)
    &&& m.batch == effects.batch
    &&& forall|id: ValueId| #[trigger]
        m.leaves.values.contains_key(id) ==> x.took.values.contains_key(id) && m.leaves.values[id]
            == Outcome::Ok(
            x.took.values[id],
        )
    // The cells, and for each table that the plan reads the update that left their pages in it.
    &&& cells_named(x, m, k)
    &&& k < x.next ==> forall|t: int| #[trigger]
        plan_reads_block_table(m, t) ==> 0 <= t < tables.len() && table_words_noted(
            tables[t].notes,
            k,
            record_page_lists(m, t),
        )
}

/// Record `k` of run `r` is the listed one, and the run took in what the session's steps did.
pub(super) open spec fn listed_run<U>(x: Written<U>, r: Run, k: int) -> bool {
    let (s, st) = (x.lists.2[k], r.invocations[k]);
    st.plan == s.plan && st.args == s.args && st.steps == s.steps && st.names == s.names
        && r.ingress == x.took.values
}

/// The inbox holds the block at every event of record `k` and at its end, and each part arrives at
/// its device block by the copy's channel.
// verus-lint: allow(bytes): the block that the record was sent, compared whole
pub(super) open spec fn block_here(
    raw: DeploymentData,
    r: Run,
    k: int,
    parts: Seq<InboxPart>,
    block: Seq<u8>,
) -> bool {
    &&& block_everywhere(r, k, parts, block) && parts_arrive(raw, r, k, parts, block)
    &&& block_in(invocation_exit(r.invocations[k]), r.invocations[k].args, parts, block)
}

/// **What record `k`, of a batch, of one request or of values, was sent, and that it is in
/// memory.**
// verus-lint: allow(bytes): the block that the record was sent, compared whole
#[verifier::opaque]
pub(super) open spec fn block_stands<U>(
    x: Written<U>,
    r: Run,
    k: int,
    m: InvocationCheckInputs,
    block: Seq<u8>,
) -> bool {
    block_known(x, k, m, block) && listed_run(x, r, k) && block_here(x.raw, r, k, m.parts, block)
}

/// The block that record `n` was given, and what it was checked for.
// verus-lint: allow(bytes): the block that the record was sent, compared whole
pub(super) open spec fn given_block<U>(x: Written<U>, r: Run, n: int) -> (
    InvocationCheckInputs,
    Seq<u8>,
) {
    choose|g: (InvocationCheckInputs, Seq<u8>)| #[trigger] block_stands(x, r, n, g.0, g.1)
}

/// `block_known` follows from the session's clause and verified startup.
pub(super) proof fn lemma_block_known<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    x: Written<K::Unit>,
    n: int,
) -> (g: (InvocationCheckInputs, Seq<u8>))
    requires
        opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0),
        x.raw == p.opened.1.raw && x.opened == p.opened.0.spec_plans(),
        written_right(x),
        0 <= n < x.kinds.len() && (x.kinds[n] is Tokens || x.kinds[n] is OneRequest
            || x.kinds[n] is Values),
        !(x.opened[x.lists.2[n].plan as int].spec_plan_invocation_kind() is Copies),
    ensures
        block_known(x, n, g.0, g.1),
        block_sent(x.lists.0[n], g.0, g.1),
        g.0.leaves.cx == p.opened.1.policy_env.codecs,
{
    let (sub, kind) = (x.lists.2[n], x.kinds[n]);
    let po = x.opened[sub.plan as int];
    let at = po.spec_table_places();
    assert(record_written(x, n)) by {
        reveal(written_right);
    }
    reveal(record_written);
    let q = sub.plan as int;
    assert(plan_ok::<B, K>(
        p.opened.0.spec_plans()[q],
        p.opened.1,
        p.host.0,
        p.opened.0.spec_hosts(),
        q,
    ) && x.opened.len() == x.raw.plans@.len()) by {
        reveal(opened_ok);
    }
    assert(places_opened(x.raw, q, at) && names_words(x.raw, q, at)
        && po.spec_plan_entry_facts().facts() == x.raw.plans@[q].entry@
        && po.spec_plan_entry_facts().graph() == x.raw.reference_graph.den()
        && po.spec_plan_entry_facts().cx() == p.opened.1.policy_env.codecs) by {
        reveal(plan_ok);
    }
    reveal(params_are);
    let (m, block) = choose|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
        block_sent(x.lists.0[n], m, block) && block_known(x, n, m, block);
    (m, block)
}

/// Record `n` has the kind that its plan had when the session opened.
pub(super) proof fn lemma_kind_known<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, n: int)
    requires
        serving_at(s, w, k, ck),
        0 < n <= k,
    ensures
        ({
            let (h, q) = (s.session(), w.r.invocations[n].plan as int);
            let (raw, po) = (h.opened.1.raw, s.written().opened[q]);
            &&& 0 <= q < raw.plans@.len() && s.written().raw == raw && s.written().lists.2[n].plan
                == q && raw.den() == w.d && n < s.kinds@.len() && n < w.r.invocations.len()
            &&& plan_ok::<B, K>(po, h.opened.1, h.host.0, h.opened.0.spec_hosts(), q)
            &&& q < h.opened.0.spec_plans().len() && po == h.opened.0.spec_plans()[q]
                && record_kind(s.kinds@[n]) == po.spec_plan_invocation_kind()
                && po.spec_plan_invocation_kind() == opened_kind(
                raw,
                q,
                false,
                by_request(raw.plans@[q]),
            )
            &&& named_as(h.lists.2[n], n, h.kinds[n], kept_for(h, n)) && h.lists.2[n].names
                == w.r.invocations[n].names && h.lists.2[n].steps == w.r.invocations[n].steps
        }),
{
    let (p, h, r) = (s.path.view(), s.session(), w.r);
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    lemma_plan_kind(h, r, k, n);
    lemma_records_are(p.lists.2, r);
    lemma_recorded_lines(h, r, k);
}

/// `block_here` holds of a block that the record was given.
pub(super) proof fn lemma_block_here<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    raw: DeploymentData,
    r: Run,
    at: (nat, int),
    po: InvocationPlaces,
    block: Seq<u8>,
)
    requires
        path_state(p, raw.den()) && p.sides.logs_are(r.logs)
            && coral_runtime_execution::session::session_run::records_are(p.lists.2, r),
        coral_runtime_execution::session::producer::steps_written(raw.den(), r),
        copies_ok(raw) && readout_facts(raw),
        unfinished_physical(raw.den(), r, at.0),
        host_work_assumptions(raw.den(), r, p.sides.ran()),
        0 < at.1 <= at.0 && at.1 < p.next && at.0 < r.invocations.len(),
        places_opened(raw, r.invocations[at.1].plan as int, po),
        inbox_given(p.lists.0[at.1].frame, p.lists.0[at.1].ws, po.parts@, block),
        raw == p.opened.1.raw && path_read(p, raw.den(), r) && copies_ask_none(p, raw.den())
            && copy_peers_host(raw.den()) && copies_off_staged(raw.den(), r) && !is_update(
            p,
            r,
            at.1,
        ),
    ensures
        block_here(raw, r, at.1, po.parts@, block),
{
    let (k, n) = at;
    let (args, ps, y) = (r.invocations[n].args, po.parts@, p.lists.0[n]);
    assert forall|i: int| 0 <= i < ps.len() implies part_taken(
        y.frame,
        y.ws,
        #[trigger] ps[i],
        block,
    ) by {
        reveal(inbox_given);
    }
    assert forall|e: EventRef| #[trigger] in_records(r, e) implies block_in(
        event_at(r, e).m0,
        args,
        ps,
        block,
    ) && block_in(event_at(r, e).m1, args, ps, block) by {
        reveal(block_in);
        assert forall|i: int| 0 <= i < ps.len() implies part_in_memory(
            event_at(r, e).m0,
            args,
            #[trigger] ps[i],
            block,
        ) && part_in_memory(event_at(r, e).m1, args, ps[i], block) by {
            lemma_part_stays(p, raw, r, at, ps[i], block);
        }
    }
    assert(block_in(invocation_exit(r.invocations[n]), args, ps, block)) by {
        reveal(block_in);
        assert forall|i: int| 0 <= i < ps.len() implies part_in_memory(
            invocation_exit(r.invocations[n]),
            args,
            #[trigger] ps[i],
            block,
        ) by {
            lemma_part_stays(p, raw, r, at, ps[i], block);
        }
    }
    assert(block_everywhere(r, n, ps, block)) by {
        reveal(block_everywhere);
        assert forall|u: int, j: int|
            0 <= u < r.invocations[n].units.len() && 0 <= j
                < r.invocations[n].units[u].events.len() implies block_in(
            (#[trigger] r.invocations[n].units[u].events[j]).m0,
            args,
            ps,
            block,
        ) by {
            assert(in_records(r, EventRef { step: n as nat, unit: u as nat, local: j as nat }));
        }
    }
    assert forall|i: int| 0 <= i < ps.len() implies part_opened(
        raw,
        r.invocations[n].plan as int,
        #[trigger] ps[i],
    ) && ps[i].start <= ps[i].end <= block.len() by {
        reveal(places_opened);
        assert(part_taken(y.frame, y.ws, ps[i], block));
        reveal(part_taken);
        reveal(part_item);
    }
    lemma_records_whole(p, raw.den());
    assert(parts_arrive(raw, r, n, ps, block)) by {
        reveal(parts_arrive);
        assert forall|c: StagedCopy, x: int|
            #![trigger part_copy(raw, r.invocations[n].plan as int, c), ps[x]]
            part_copy(raw, r.invocations[n].plan as int, c) && 0 <= x < ps.len() && ps[x].buffer
                == c.inbox implies exists|m: int, ch: Seq<Patch>| #[trigger]
            part_arrives(raw.den(), r, (n, m), (ps[x], block), (c, ch)) by {
            assert(ps.contains(ps[x]));
            let mp = lemma_part_arrives(p, raw.den(), r, n, c, (ps, ps[x], block));
        }
    }
}

/// The trust assumptions about the host's work, with their premises, and that each upload copied
/// what its fill left.
pub(super) open spec fn host_work_assumptions(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& host_works_did(d, r, ran) && host_entries_own(d, r)
    &&& names_honest(ran) && sources_apart(ran) && sources_named_ok(r, ran) && uploads_filled(
        d,
        r,
        ran,
    )
}

/// **`block_stands` holds of each record that finished**, except the load and the updates.
pub(super) proof fn lemma_block_stands<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, n: int) -> (g: (
    InvocationCheckInputs,
    Seq<u8>,
))
    requires
        serving_at(s, w, k, ck),
        0 < n <= k,
        s.kinds@[n] is Tokens || s.kinds@[n] is OneRequest || s.kinds@[n] is Values,
    ensures
        block_stands(s.written(), w.r, n, g.0, g.1),
        g.0.leaves.cx == s.session().fixed_at_startup.sem.codecs,
{
    let (p, x, d, r) = (s.path.view(), s.written(), w.d, w.r);
    lemma_session_ground(s, w, k, ck);
    lemma_records_are(p.lists.2, r);
    assert(!(x.opened[x.lists.2[n].plan as int].spec_plan_invocation_kind() is Copies)) by {
        lemma_kind_known(s, w, k, ck, n);
    }
    let (m, block) = lemma_block_known(p, x, n);
    let po = x.opened[x.lists.2[n].plan as int].spec_table_places();
    assert(listed_run(x, r, n));
    lemma_arrive_ground(s, w, k, ck);
    assert(!is_update(p, r, n)) by {
        lemma_kind_known(s, w, k, ck, n);
    }
    lemma_block_here(p, x.raw, r, (k, n), po, block);
    assert(block_stands(x, r, n, m, block)) by {
        reveal(block_stands);
    }
    (m, block)
}

/// **What the arrival of a record's block parts reads of the session** (`lemma_part_arrives`).
pub(super) proof fn lemma_arrive_ground<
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
        serving_at(s, w, k, ck),
    ensures
        path_read(s.path.view(), w.d, w.r) && copies_ask_none(s.path.view(), w.d),
        copy_peers_host(w.d) && copies_off_staged(w.d, w.r),
{
    let (p, d, r) = (s.path.view(), w.d, w.r);
    lemma_session_ground(s, w, k, ck);
    lemma_plan_facts(s, w);
    lemma_ops_met(s, w, k, ck);
    assert(s.state_holds() && s.is_run(w) && s.run_holds(w));
    s.lemma_verified();
    s.lemma_raw_is_deployment();
    reveal(ExecutionState::is_run);
    assert(events_touch_own_devices(d)) by {
        reveal(startup_facts);
        reveal(rule_checked);
    }
    assert(path_read(p, d, r));
    lemma_copies_ask_none(p, d);
}

/// What the lemmas here read of the session, in one place.
pub(super) proof fn lemma_session_ground<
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
        serving_at(s, w, k, ck),
    ensures
        ({
            let (p, x, h) = (s.path.view(), s.written(), s.session());
            &&& path_state(p, w.d) && path_holds(p, w.d, w.r) && k < p.next && k
                < w.r.invocations.len()
            &&& p.sides.logs_are(w.r.logs)
                && coral_runtime_execution::session::session_run::records_are(p.lists.2, w.r)
                && coral_runtime_execution::session::producer::steps_written(w.d, w.r)
            &&& written_right(x) && names_right(h, w, p.lists.2.len()) && names_recorded(h, w.r, k)
            &&& x.raw.den() == w.d && copies_ok(x.raw) && readout_facts(x.raw)
            &&& opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0) && x.raw == p.opened.1.raw
                && x.opened == p.opened.0.spec_plans()
            &&& x.lists == p.lists && p.opened.1.policy_env == s.path.startup().served().pe()
                && w.sem == sem_of(s.path.startup().served().pe())
            &&& w.r.ingress == x.took.values
            &&& x.kinds.len() == p.lists.2.len() && x.lists.2.len() == x.lists.0.len()
            &&& host_work_assumptions(w.d, w.r, p.sides.ran())
        }),
{
    let (p, h, d, r) = (s.path.view(), s.session(), w.d, w.r);
    assert(s.state_holds() && s.run_holds(w));
    s.lemma_path_state_and_numbers();
    s.lemma_written_right();
    s.lemma_copies_ok();
    s.lemma_readout_facts();
    s.lemma_raw_is_deployment();
    reveal(ExecutionState::run_holds);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_unfinished(d, r, k);
    s.path.lemma_view_opened();
    assert(k < p.next) by {
        reveal(numbers_right);
    }
    assert(names_recorded(h, r, k)) by {
        reveal(names_right);
    }
    reveal(ExecutionState::is_run);
    reveal(ran_physical);
    assert(names_honest(p.sides.ran()) && sources_apart(p.sides.ran()) && sources_unwritten(
        d,
        r,
        p.sides.ran(),
    )) by {
        reveal(sources_right);
    }
    lemma_ops_met(s, w, k, ck);
    lemma_sources_stay(d, r, p.sides.ran(), k);
    lemma_filled_by_rules(s, w, k);
    reveal(written_right);
}

// ---------------------------------------------------------------- 3. The staged tables' words
/// Batch record `n` with its block, as the proof about the names reads it.
pub(super) open spec fn read_block<U>(x: Written<U>, r: Run, n: int) -> SentBlock {
    let g = given_block(x, r, n);
    SentBlock {
        table_places: x.opened[x.lists.2[n].plan as int].spec_table_places(),
        block: g.1,
        made: g.0,
    }
}

/// Batch record `n` has its block in memory as the proof about the names reads it.
pub(super) proof fn lemma_read_block<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, n: int)
    requires
        serving_at(s, w, k, ck),
        0 <= n <= k,
        s.kinds@[n] is Tokens,
    ensures
        s.kinds@[n]->Tokens_0.wf(),
        rows_read(s.written().raw, w.r, n, read_block(s.written(), w.r, n), s.kinds@[n]->Tokens_0),
{
    let (h, x, r) = (s.session(), s.written(), w.r);
    assert(n != 0 && s.kinds@[n]->Tokens_0.wf()) by {
        lemma_session_ground(s, w, k, ck);
        lemma_records_are(s.path.view().lists.2, r);
        lemma_recorded_lines(h, r, k);
        lemma_named_lines(h.lists.2[n], n, h.kinds[n], kept_for(h, n));
        assert(named_as(h.lists.2[n], n, h.kinds[n], kept_for(h, n)));
    }
    let g = lemma_block_stands(s, w, k, ck, n);
    assert(block_stands(x, r, n, g.0, g.1));
    let b = read_block(x, r, n);
    assert(block_stands(x, r, n, b.made, b.block));
    let (q, bt) = (r.invocations[n].plan as int, s.kinds@[n]->Tokens_0);
    assert(block_known(x, n, b.made, b.block) && listed_run(x, r, n) && block_here(
        x.raw,
        r,
        n,
        b.made.parts,
        b.block,
    )) by {
        reveal(block_stands);
    }
    assert(places_opened(x.raw, q, b.table_places) && names_words(x.raw, q, b.table_places)
        && b.made.parts == b.table_places.parts@);
    assert(b.made.batch == Some(bt));
    reveal(rows_read);
}

/// **The staged tables' words are in memory where a unit reads them.**
proof fn lemma_table_words<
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
        serving_at(s, w, k, ck),
    ensures
        words_in_place(s.session(), w.d, w.r, k),
{
    let (h, x, r) = (s.session(), s.written(), w.r);
    let j = coral_runtime_execution::session::names::in_session::named_run(h);
    let sent = |n: int| read_block(x, r, n);
    let cx = h.fixed_at_startup.sem.codecs;
    lemma_ground(s, w, k, ck);
    assert forall|n: int| 0 <= n <= k && n < r.invocations.len() implies ((
    #[trigger] j.kinds[n]) matches SubmittedAs::Tokens(bt) ==> bt.wf() && (rows_read(
        x.raw,
        r,
        n,
        sent(n),
        bt,
    ) || copy_read(cx, x.raw.den(), r, n, bt))) by {
        assert(j.kinds[n] == as_token_record(h.kinds[n]));
        if let SubmittedAs::Copies(b) = h.kinds[n] {
            lemma_copy_read(s, w, k, ck, n, b);
        } else if h.kinds[n] is Tokens {
            lemma_read_block(s, w, k, ck, n);
        }
    }
    assert forall|n: int, u: int|
        0 <= n <= k && n < r.invocations.len() && 0 <= u < r.invocations[n].units.len() implies (
    #[trigger] r.invocations[n].units[u]).events.len() > 0 by {
        lemma_finished_invocations(w.d, r, k);
        assert(invocation_physical(w.d, r.invocations[n]));
        assert(invocation_shape_ok(w.d, r.invocations[n])) by {
            reveal(invocation_physical);
        }
    }
    assert(x.raw.den() == w.d && coral_plan_ir::bounds::input_bounds_ok(x.raw)) by {
        lemma_session_ground(s, w, k, ck);
    }
    lemma_words_held(h.fixed_at_startup.sem.codecs, x.raw, r, j, k, sent);
    lemma_words_lines(h, w.d, r, k);
}

// ---------------------------------------------------------------- 4. What arrives
/// **Each leaf value that the run took in is a leaf value of the served graph's**: at a step whose
/// stage has the leaf, and no step is padding.
proof fn lemma_values_there(t: Lineage, w: Served, l: LinksV, v: LeafValueRules)
    requires
        t.inv(),
        steps_right(t, w, l, v) && inputs_below(w.r),
        schema_links(t.schema()) == step_graph_links(l) && leaf_ground(w.d, l),
        w.d.reference_graph.padding.pad is None,
    ensures
        forall|id: ValueId| #[trigger]
            w.r.ingress.contains_key(id) ==> leaf_env(w.d, w.r).contains_key(id) && leaf_env(
                w.d,
                w.r,
            )[id] == Outcome::Ok(w.r.ingress[id]),
{
    let (g1, cert, r) = (w.d.reference_graph, w.d.cert, w.r);
    let x = record_below(t.requests(), r.step_graph.steps.len());
    lemma_derive_fields(g1, cert);
    lemma_step_graph_links(l);
    t.lemma_lines();
    reveal(steps_right);
    reveal(rows_right);
    reveal(run_leaves);
    reveal(links_ok);
    reveal(leaf_ground);
    reveal(inputs_below);
    assert forall|id: ValueId| #[trigger] r.ingress.contains_key(id) implies leaf_env(
        w.d,
        r,
    ).contains_key(id) && leaf_env(w.d, r)[id] == Outcome::Ok(r.ingress[id]) by {
        let s = id.step;
        assert(s.0 < r.step_graph.steps.len());
        let st = r.step_graph.steps[s.0 as int].stage;
        assert(st == t.step_graph().steps[s.0 as int].stage) by {
            assert(t.step_graph().steps.subrange(0, r.step_graph.steps.len() as int)[s.0 as int]
                == t.step_graph().steps[s.0 as int]);
        }
        if id.node == l.input_node {
            assert(id == input_value(l, s));
            lemma_agrees_at(r, l, w.sem.codecs, x, s);
            assert(line(x.steps, s) == line(t.requests().steps, s));
            lemma_row_stage(t, s);
            reveal(leaves_covered);
            reveal(stages_ok);
        } else if value_due(l, first_lines(t.requests(), r.step_graph.steps.len()), id) {
            // The leaf of a kind of value, which its stage alone has, and the step is of that
            // stage.
            assert(line(first_lines(t.requests(), r.step_graph.steps.len()).steps, s) == line(
                t.requests().steps,
                s,
            ));
            lemma_value_stage(t, l, s);
            let k = (line(t.requests().steps, s).value->0).kind as int;
            reveal(aux_input_kinds_ok);
            assert(value_leaf_ok(g1, l, l.aux_input_kinds[k]) && value_stage_ok(
                g1,
                l,
                l.aux_input_kinds[k],
            ));
        } else {
            assert(leaf_due(w, l, id));
            lemma_due_named(w, l, id);
        }
        lemma_client_leaf_kept(g1, cert, id.node);
        lemma_optimized_graph_client_input(g1, cert, id.node);
        assert(base_id(id.node) == id.node);
        assert(instantiated(optimized_graph(w.d), r.step_graph, id));
        assert(!is_pad(optimized_graph(w.d), r.step_graph, s));
    }
}

/// At a record without steps, no point of a fact that arrives has guards that hold. So the fact
/// holds, if its guards have values.
proof fn lemma_no_steps_arrive(cx: CodecEnv, d: Deployment, r: Run, n: int, a: MemAssert)
    requires
        r.invocations[n].steps.len() == 0,
        input_node(d, assert_node(a)) && arrives(d, r, n, a),
        a matches MemAssert::Stores { view, .. } && forall|pt: Point| #[trigger]
            in_box(r.invocations[n].args, pt, view.rank, view.bounds) ==> guards_defined(
                invocation_entry(r.invocations[n]),
                r.invocations[n].args,
                pt,
                view.guards,
            ),
    ensures
        holds_for(
            cx,
            invocation_entry(r.invocations[n]),
            r.invocations[n].args,
            r.invocations[n].names,
            a,
            leaf_env(d, r),
            |id: ValueId| true,
        ),
{
    let (m, st) = (invocation_entry(r.invocations[n]), r.invocations[n]);
    if let MemAssert::Stores { view, target } = a {
        assert forall|pt: Point| #[trigger]
            in_box(st.args, pt, view.rank, view.bounds) implies !guards_hold(
            m,
            st.args,
            pt,
            view.guards,
        ) by {
            if guards_hold(m, st.args, pt, view.guards) {
                assert(point_ok(m, st.args, view, pt));
            }
        }
    }
}

/// What `arrivals_hold` asks of record `n`.
spec fn arrives_right(cx: CodecEnv, d: Deployment, r: Run, n: int) -> bool {
    arrives_right_beside(cx, d, r, n, |x: int| false)
}

/// What `arrivals_hold` asks of record `n`, but for the entry facts that `beside` names.
spec fn arrives_right_beside(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    n: int,
    beside: spec_fn(int) -> bool,
) -> bool {
    forall|x: int|
        0 <= x < entry_of(d, r, n).len() && is_ingress_assert(d, #[trigger] entry_of(d, r, n)[x])
            && input_node(d, assert_node(entry_of(d, r, n)[x])) && !beside(x) && arrives(
            d,
            r,
            n,
            entry_of(d, r, n)[x],
        ) ==> holds_for(
            cx,
            invocation_entry(r.invocations[n]),
            r.invocations[n].args,
            r.invocations[n].names,
            entry_of(d, r, n)[x],
            leaf_env(d, r),
            |id: ValueId| true,
        )
}

/// **A record whose block was checked**: each fact about a client's value that the check did not
/// leave to an earlier record holds of the record's start memory, for the values that the run took
/// in. A fact that it did leave names an earlier record's step, so it does not arrive. What lies in
/// the pages it does not look at (`serving_pages::lemma_paged_word_arrives`).
proof fn lemma_checked_arrivals<U>(
    x: Written<U>,
    d: Deployment,
    r: Run,
    n: int,
    m: InvocationCheckInputs,
    block: Seq<u8>,
)
    requires
        block_stands(x, r, n, m, block),
        x.raw.den() == d && admissible_data(d.reference_graph, d.cert),
        0 <= n < r.invocations.len(),
        r.invocations[n].units.len() > 0 && r.invocations[n].units[0].events.len() > 0,
        r.invocations[n].steps == batched_requests_of_kind(x.kinds[n]).steps(),
        x.kinds[n] matches SubmittedAs::OneRequest { last_step, .. } ==> last_step.wf(StepId(0)),
        forall|id: ValueId| #[trigger]
            r.ingress.contains_key(id) ==> leaf_env(d, r).contains_key(id) && leaf_env(d, r)[id]
                == Outcome::Ok(r.ingress[id]),
    ensures
        arrives_right_beside(
            m.leaves.cx,
            d,
            r,
            n,
            |y: int| paged(x.raw.plans@[r.invocations[n].plan as int].entry@[y]),
        ),
{
    reveal(block_stands);
    let (st, l) = (r.invocations[n], m.leaves);
    let facts = x.raw.plans@[st.plan as int].entry@;
    assert(entry_of(d, r, n).len() == facts.len() && forall|y: int|
        0 <= y < facts.len() ==> #[trigger] entry_of(d, r, n)[y] == facts[y].den()) by {
        reveal(PlanData::den);
    }
    assert(leaves_hold(block, m)) by {
        reveal(block_checked);
    }
    assert(block_in(invocation_entry(st), st.args, m.parts, block)) by {
        reveal(block_everywhere);
        assert(invocation_entry(st) == st.units[0].events[0].m0);
    }
    reveal(leaves_hold);
    // The same leaves under the names that the record was sent with.
    let (kind, prev) = (x.kinds[n], x.kept_at(n));
    let l2 = LeafCheckInputs { names: st.names, ..l };
    let e = made_env(l, invocation_entry(st), st.args);
    assert forall|y: int|
        0 <= y < l2.facts.len() && client_fact(l2.graph, l2.facts[y]) && !m.carried.contains(
            y as usize,
        ) implies leaf_fact_ok(
        made_env(l2, invocation_entry(st), st.args),
        #[trigger] l2.facts[y].den(),
    ) by {
        lemma_leaf_kept(e, st.names, StepId(0), kind, prev, l.facts[y].den());
    }
    lemma_made_ingress(d, r, n, l2, m.carried);
    assert forall|y: int|
        0 <= y < entry_of(d, r, n).len() && is_ingress_assert(d, #[trigger] entry_of(d, r, n)[y])
            && input_node(d, assert_node(entry_of(d, r, n)[y])) && !paged(facts[y]) && arrives(
            d,
            r,
            n,
            entry_of(d, r, n)[y],
        ) implies !m.carried.contains(y as usize) by {
        if m.carried.contains(y as usize) {
            let j = choose|j: int| 0 <= j < m.carried.len() && m.carried[j] == y as usize;
            let z = m.carried[j] as int;
            // A list's length fits the machine word that keeps the place.
            assert(facts.len() == x.raw.plans@[st.plan as int].entry.len());
            assert(z == y);
            if let SubmittedAs::OneRequest { last_step, .. } = x.kinds[n] {
                assert forall|s: StepId| #[trigger]
                    earlier_step(l.batch, s) implies !st.steps.contains(s) by {
                    lemma_last_earlier_apart(last_step, StepId(0), s);
                }
            }
            lemma_carried_kept(e, st.names, StepId(0), kind, prev, l.facts[y].den());
            lemma_made_not_arriving(d, r, n, l2, y);
        }
    }
}

/// A node that a unit of some plan computes is no leaf that a client gives (`bodies_not_leaves`).
proof fn lemma_computed_no_input(
    dd: DeploymentData,
    n: KeyForms,
    pe: SemanticsEnv,
    p: int,
    a: AssertData,
)
    requires
        verified(dd.den(), pe) && name_facts(dd, n),
        0 <= p < dd.plans@.len(),
        computes_value(dd, p, a),
        a is Stores,
    ensures
        !input_node(dd.den(), assert_node(a.den())),
{
    let d = dd.den();
    reveal(computes_value);
    reveal(PlanData::den);
    reveal(AssertData::den);
    if let AssertData::Stores { target, .. } = a {
        let (u, b) = choose|u: int, b: int|
            0 <= u < dd.plans@[p].units@.len() && 0 <= b
                < dd.plans@[p].units@[u].binding.body_nodes@.len() && (
            #[trigger] dd.plans@[p].units@[u].binding.body_nodes@[b]).den() == target.node.den();
        assert(d.plans[p].units[u].binding == dd.plans@[p].units@[u].binding.den());
        assert(d.plans[p].units[u].binding.body_nodes[b] == target.node.den());
        lemma_unit_checked(dd, n, p as nat, u);
        assert(b < contract_of(d, p as nat, u).body.len()) by {
            reveal(coral_plan_units::bindings::shape_ok);
        }
    }
}

/// One fact about a client's value in the plan of an update or of a copy. The plan verifier and
/// verified startup leave only two kinds: a value of the load step, whose guards have values, and,
/// for a copy, a value that it copies, which has no guard. And nothing arrives at a record that
/// runs no step.
proof fn lemma_update_fact<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, n: int, x: int)
    requires
        serving_at(s, w, k, ck),
        0 < n <= k,
        s.session().opened.1.raw.den() == w.d && s.session().opened.1.raw
            == s.path.startup().served().raw() && s.session().opened.1.keys
            == s.path.startup().served().keys(),
        w.r.invocations[n].steps.len() == 0 && w.r.invocations[n].plan
            < s.session().opened.1.raw.plans@.len(),
        match kind_of(
            s.session().opened.1.raw.plans@[w.r.invocations[n].plan as int],
            false,
            by_request(s.session().opened.1.raw.plans@[w.r.invocations[n].plan as int]),
        ) {
            InvocationKind::Update => true,
            InvocationKind::Copies => s.kinds@[n] is Copies,
            _ => false,
        },
        0 <= x < s.session().opened.1.raw.plans@[w.r.invocations[n].plan as int].entry@.len(),
        ({
            let a = s.session().opened.1.raw.plans@[w.r.invocations[n].plan as int].entry@[x].den();
            is_ingress_assert(w.d, a) && input_node(w.d, assert_node(a)) && arrives(w.d, w.r, n, a)
        }),
    ensures
        holds_for(
            s.session().fixed_at_startup.sem.codecs,
            invocation_entry(w.r.invocations[n]),
            w.r.invocations[n].args,
            w.r.invocations[n].names,
            s.session().opened.1.raw.plans@[w.r.invocations[n].plan as int].entry@[x].den(),
            leaf_env(w.d, w.r),
            |id: ValueId| true,
        ),
{
    let (h, d, r, raw) = (s.session(), w.d, w.r, s.session().opened.1.raw);
    let q = r.invocations[n].plan as int;
    let a = raw.plans@[q].entry@[x];
    assert(a.den() is Stores && a is Stores) by {
        reveal(AssertData::den);
    }
    assert(kind_known::<L::Stores>(raw, q, a)) by {
        reveal(startup_facts);
        reveal(entry_kinds_known);
    }
    lemma_update_no_word(raw, q, x);
    // No kind keeps a value that such a plan reads, except one that a copy names by the parameter
    // of its batched request. So it is one of the load step.
    assert(updates_only(raw.plans@[q]));
    let st = r.invocations[n];
    if lasting(d, a.den()) {
        if let MemAssert::Stores { view, .. } = a.den() {
            assert forall|pt: Point| #[trigger]
                in_box(st.args, pt, view.rank, view.bounds) implies guards_defined(
                invocation_entry(st),
                st.args,
                pt,
                view.guards,
            ) by {
                lemma_lasting_guards(d, r, k, n, a.den(), invocation_entry(st), pt);
            }
        }
    } else {
        assert(by_param(a) && copied_value(a)) by {
            reveal(position_by_param_only);
        }
        // An update's plan names no batched request by a parameter: with such a fact it would be a
        // copy's.
        assert(of_batched_request(a)) by {
            reveal(is_param);
            assert(a->Stores_target.group.den().linear.terms.len()
                == a->Stores_target.group.linear.terms@.len());
        }
        assert(names_batched_requests(raw.plans@[q])) by {
            reveal(names_batched_requests);
            assert(of_batched_request(raw.plans@[q].entry@[x]));
        }
        assert(s.kinds@[n] is Copies);
        lemma_by_param_guards(s, w, k, ck, (n, x));
    }
    lemma_no_steps_arrive(h.fixed_at_startup.sem.codecs, d, r, n, a.den());
}

/// **A copy brings no client's value**: it runs no step, so the facts about a client's value that
/// its plan states have no step to hold for.
proof fn lemma_copy_arrivals<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, n: int)
    requires
        serving_at(s, w, k, ck),
        0 < n <= k,
        s.kinds@[n] is Copies,
    ensures
        arrives_right(s.session().fixed_at_startup.sem.codecs, w.d, w.r, n),
{
    let (h, d, r, raw) = (s.session(), w.d, w.r, s.session().opened.1.raw);
    let q = r.invocations[n].plan as int;
    lemma_ground(s, w, k, ck);
    lemma_kind_known(s, w, k, ck, n);
    lemma_named_lines(h.lists.2[n], n, h.kinds[n], kept_for(h, n));
    assert(r.invocations[n].steps.len() == 0) by {
        lemma_runs_no_step(h.kinds[n]->Copies_0);
    }
    assert(entry_of(d, r, n).len() == raw.plans@[q].entry@.len() && forall|y: int|
        0 <= y < raw.plans@[q].entry@.len() ==> #[trigger] entry_of(d, r, n)[y]
            == raw.plans@[q].entry@[y].den()) by {
        reveal(PlanData::den);
    }
    assert forall|x: int|
        0 <= x < entry_of(d, r, n).len() && is_ingress_assert(d, #[trigger] entry_of(d, r, n)[x])
            && input_node(d, assert_node(entry_of(d, r, n)[x])) && arrives(
            d,
            r,
            n,
            entry_of(d, r, n)[x],
        ) implies holds_for(
        h.fixed_at_startup.sem.codecs,
        invocation_entry(r.invocations[n]),
        r.invocations[n].args,
        r.invocations[n].names,
        entry_of(d, r, n)[x],
        leaf_env(d, r),
        |id: ValueId| true,
    ) by {
        lemma_update_fact(s, w, k, ck, n, x);
    }
}

/// What `lemma_update_fact` needs to know of an update's record.
proof fn lemma_update_record<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, n: int)
    requires
        serving_at(s, w, k, ck),
        0 < n <= k,
        s.kinds@[n] is Update,
    ensures
        ({
            let (raw, v, q) = (
                s.session().opened.1.raw,
                s.path.startup().served(),
                w.r.invocations[n].plan as int,
            );
            &&& raw.den() == w.d && raw == v.raw() && s.session().opened.1.keys == v.keys()
            &&& w.r.invocations[n].steps.len() == 0 && 0 <= q < raw.plans@.len() && kind_of(
                raw.plans@[q],
                false,
                by_request(raw.plans@[q]),
            ) is Update
        }),
{
    let (p, h, r) = (s.path.view(), s.session(), w.r);
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    lemma_plan_kind(h, r, k, n);
    lemma_records_are(p.lists.2, r);
    lemma_recorded_lines(h, r, k);
    lemma_named_lines(h.lists.2[n], n, h.kinds[n], kept_for(h, n));
    assert(named_as(h.lists.2[n], n, h.kinds[n], kept_for(h, n)));
}

/// **An update of the block table** runs no step, and each fact about a client's value that its
/// plan may state has guards with values.
proof fn lemma_update_arrivals<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, n: int)
    requires
        serving_at(s, w, k, ck),
        0 < n <= k,
        s.kinds@[n] is Update,
    ensures
        arrives_right(s.session().fixed_at_startup.sem.codecs, w.d, w.r, n),
{
    let (h, d, r, raw) = (s.session(), w.d, w.r, s.session().opened.1.raw);
    let q = r.invocations[n].plan as int;
    lemma_update_record(s, w, k, ck, n);
    assert(entry_of(d, r, n).len() == raw.plans@[q].entry@.len() && forall|y: int|
        0 <= y < raw.plans@[q].entry@.len() ==> #[trigger] entry_of(d, r, n)[y]
            == raw.plans@[q].entry@[y].den()) by {
        reveal(PlanData::den);
    }
    assert forall|x: int|
        0 <= x < entry_of(d, r, n).len() && is_ingress_assert(d, #[trigger] entry_of(d, r, n)[x])
            && input_node(d, assert_node(entry_of(d, r, n)[x])) && arrives(
            d,
            r,
            n,
            entry_of(d, r, n)[x],
        ) implies holds_for(
        h.fixed_at_startup.sem.codecs,
        invocation_entry(r.invocations[n]),
        r.invocations[n].args,
        r.invocations[n].names,
        entry_of(d, r, n)[x],
        leaf_env(d, r),
        |id: ValueId| true,
    ) by {
        lemma_update_fact(s, w, k, ck, n, x);
    }
}

/// **Nothing arrives at a pass**: its plan states no value at its start.
proof fn lemma_pass_arrivals<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, n: int)
    requires
        serving_at(s, w, k, ck),
        0 < n <= k,
        s.kinds@[n] is Proposes,
    ensures
        arrives_right(s.session().fixed_at_startup.sem.codecs, w.d, w.r, n),
{
    let (h, d, r, raw) = (s.session(), w.d, w.r, s.session().opened.1.raw);
    let q = r.invocations[n].plan as int;
    lemma_ground(s, w, k, ck);
    lemma_path(s.path.view(), d, r);
    lemma_state(s.path.view(), d);
    lemma_plan_kind(h, r, k, n);
    assert(proposes(raw, q));
    assert forall|x: int| 0 <= x < entry_of(d, r, n).len() implies !is_ingress_assert(
        d,
        #[trigger] entry_of(d, r, n)[x],
    ) by {
        reveal(PlanData::den);
        reveal(AssertData::den);
        reveal(states_no_value);
        assert(entry_of(d, r, n)[x] == raw.plans@[q].entry@[x].den());
    }
}

/// What arrives at record `n` holds there.
proof fn lemma_record_arrivals<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, n: int)
    requires
        serving_at(s, w, k, ck),
        0 <= n <= k,
    ensures
        arrives_right(s.session().fixed_at_startup.sem.codecs, w.d, w.r, n),
{
    let (h, x, d, r) = (s.session(), s.written(), w.d, w.r);
    if n == 0 {
        lemma_load_weights(s, w, k, ck);
        reveal(load_reads_weights);
    } else if h.kinds[n] is Update {
        lemma_update_arrivals(s, w, k, ck, n);
    } else if h.kinds[n] is Proposes {
        lemma_pass_arrivals(s, w, k, ck, n);
    } else if h.kinds[n] is Copies {
        lemma_copy_arrivals(s, w, k, ck, n);
    } else {
        assert(named_as(h.lists.2[n], n, h.kinds[n], kept_for(h, n)) && r.invocations[n].steps
            == h.lists.2[n].steps && x.raw.den() == d && n < r.invocations.len()) by {
            lemma_session_ground(s, w, k, ck);
            lemma_records_are(s.path.view().lists.2, r);
            lemma_recorded_lines(h, r, k);
        }
        lemma_named_lines(h.lists.2[n], n, h.kinds[n], kept_for(h, n));
        let (m, block) = lemma_block_stands(s, w, k, ck, n);
        assert(r.invocations[n].units.len() > 0 && r.invocations[n].units[0].events.len() > 0) by {
            lemma_finished_invocations(d, r, k);
            assert(invocation_physical(d, r.invocations[n]));
            reveal(invocation_physical);
        }
        lemma_session_values(s, w, k, ck);
        lemma_checked_arrivals(x, d, r, n, m, block);
        let cx = s.session().fixed_at_startup.sem.codecs;
        let q = r.invocations[n].plan as int;
        let facts = x.raw.plans@[q].entry@;
        assert(0 <= q < x.raw.plans@.len()) by {
            reveal(block_stands);
            assert(block_known(x, n, m, block) && listed_run(x, r, n));
        }
        assert(x.raw == s.path.view().opened.1.raw) by {
            lemma_session_ground(s, w, k, ck);
        }
        assert(entry_of(d, r, n).len() == facts.len()) by {
            reveal(PlanData::den);
            assert(x.raw.den().plans[q] == x.raw.plans@[q].den());
        }
        assert forall|y: int|
            0 <= y < entry_of(d, r, n).len() && is_ingress_assert(
                d,
                #[trigger] entry_of(d, r, n)[y],
            ) && input_node(d, assert_node(entry_of(d, r, n)[y])) && arrives(
                d,
                r,
                n,
                entry_of(d, r, n)[y],
            ) implies holds_for(
            cx,
            invocation_entry(r.invocations[n]),
            r.invocations[n].args,
            r.invocations[n].names,
            entry_of(d, r, n)[y],
            leaf_env(d, r),
            |id: ValueId| true,
        ) by {
            if paged(facts[y]) {
                lemma_paged_word_arrives(s, w, k, ck, (n, y), cx);
            }
        }
    }
}

/// **Every client's value and every fed token is where the plan says when it arrives.**
proof fn lemma_arrivals<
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
        serving_at(s, w, k, ck),
    ensures
        arrivals_hold(s.session().fixed_at_startup.sem.codecs, w.d, w.r, k),
{
    let (d, r, cx) = (w.d, w.r, s.session().fixed_at_startup.sem.codecs);
    reveal(arrivals_hold);
    assert forall|n: int, y: int|
        0 <= n <= k && n < r.invocations.len() && 0 <= y < entry_of(d, r, n).len()
            && is_ingress_assert(d, #[trigger] entry_of(d, r, n)[y]) && input_node(
            d,
            assert_node(entry_of(d, r, n)[y]),
        ) && arrives(d, r, n, entry_of(d, r, n)[y]) implies holds_for(
        cx,
        invocation_entry(r.invocations[n]),
        r.invocations[n].args,
        r.invocations[n].names,
        entry_of(d, r, n)[y],
        leaf_env(d, r),
        |id: ValueId| true,
    ) by {
        lemma_record_arrivals(s, w, k, ck, n);
    }
}

/// The load record reads weights only, so no client's value arrives there.
proof fn lemma_load_weights<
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
        serving_at(s, w, k, ck),
    ensures
        load_reads_weights(w.d, w.r),
{
    let p = s.path.view();
    lemma_session_ground(s, w, k, ck);
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, w.r);
    lemma_session_values(s, w, k, ck);
    reveal(startup_facts);
    lemma_load_reads_weights::<F, L::Codecs>(
        s.path.startup().spec_opened_plans().spec_checked_checkpoint(),
        p.opened.1.raw,
        p.opened.1.load_plan,
        ck,
        w.r,
    );
}

/// `lemma_values_there`, for the session's run.
proof fn lemma_session_values<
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
        serving_at(s, w, k, ck),
    ensures
        admissible_data(w.d.reference_graph, w.d.cert),
        forall|id: ValueId| #[trigger]
            w.r.ingress.contains_key(id) ==> leaf_env(w.d, w.r).contains_key(id) && leaf_env(
                w.d,
                w.r,
            )[id] == Outcome::Ok(w.r.ingress[id]),
{
    let (t, l, rule) = (s.handle.steps(), s.links(), s.path.startup().step_rule());
    assert(s.state_holds() && s.run_holds(w));
    assert(w.d == s.path.startup().served().d()) by {
        reveal(ExecutionState::is_run);
    }
    assert(leaf_ground(w.d, l) && w.d.reference_graph.padding.pad is None && t.inv()
        && schema_links(t.schema()) == step_graph_links(l)) by {
        s.lemma_engine_and_leaf_ground();
        s.lemma_verified();
        reveal(engine_right);
        s.handle.lemma_steps();
    }
    assert(steps_right(t, w, l, leaf_value_rules::<L::Ops, R>(rule)) && inputs_below(w.r)) by {
        reveal(ExecutionState::run_holds);
        reveal(requests_right);
    }
    lemma_values_there(t, w, l, leaf_value_rules::<L::Ops, R>(rule));
    reveal(leaf_ground);
}

/// **What the values of a submission say**: the names (`names_right`), the words of the staged
/// tables where a unit reads them, where each stored entry fact comes from, and that the client's
/// and the fed values are where the plan says. All of it comes from the bytes that each record was
/// given (`written_right`).
pub(in crate::execution_state) proof fn lemma_record_inputs_right<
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
        host_works_did(w.d, w.r, s.session().sides.ran()),
        ran_physical(s.session(), w.d, w.r),
        device_ok(w.sem, w.d, w.r),
    ensures
        record_serving_facts(s.session(), w.d, w.r, k),
{
    let (p, o) = (s.path.view(), s.session());
    assert(names_right(o, w, p.lists.2.len()) && k < p.lists.2.len()) by {
        lemma_session_ground(s, w, k, ck);
        lemma_records_are(p.lists.2, w.r);
    }
    assert(names_recorded(o, w.r, k)) by {
        reveal(names_right);
    }
    lemma_table_words(s, w, k, ck);
    lemma_feed_tokens(s, w, k, ck);
    lemma_back_words(s, w, k, ck);
    lemma_arrivals(s, w, k, ck);
    lemma_page_lines(s, w, k, ck);
    lemma_sourced_lines(s, w, k, ck);
    reveal(names_right);
    reveal(record_serving_facts);
}

} // verus!
