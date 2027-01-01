//! `pages_ready` and `others_sourced` of `lemma_record_inputs_right`: where each stored entry fact
//! of a finished record comes from.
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
use super::copies_read::lemma_device_read_lines;
#[cfg(verus_keep_ghost)]
use super::own_shown::lemma_own_sourced;
#[cfg(verus_keep_ghost)]
use super::stitched::lemma_stitched_turns;
#[cfg(verus_keep_ghost)]
use super::values_there::lemma_values_there;
#[cfg(verus_keep_ghost)]
use super::serving_names::{block_stands, lemma_block_stands, serving_at};
use super::serving_paged::Paging;
#[cfg(verus_keep_ghost)]
use super::copies_came::lemma_pages_came;
#[cfg(verus_keep_ghost)]
use super::serving_left::{lemma_none_only_reads, lemma_older_left, lemma_rows_ground};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::readers::only_reads;
#[cfg(verus_keep_ghost)]
use super::serving_paged::{
    buffer_read_by_entry, leaves_older, lemma_entry_den, lemma_older_not_run, lemma_own_left,
    lemma_pages_checked, lemma_reads, paged_at, lemma_paged_parts, lemma_store_ready, no_cells,
    paged_run, pages_checked, paging_base, paging_right, tables_hold,
};
#[cfg(verus_keep_ghost)]
use super::records_upload::{
    copies_ask_none, is_update, lemma_bytes_words, lemma_noted_channel, lemma_table_gpu_logged,
    noted_ground, table_read as noted_table_read,
};
#[cfg(verus_keep_ghost)]
use super::records_upload::past::{path_read, spared::lemma_own_spare};
#[cfg(verus_keep_ghost)]
use super::{
    ops_met::lemma_ops_met, records_upload_staged::lemma_copies_ask_none,
    serving_names::lemma_session_ground, slots::lemma_plan_facts,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_meets::planned::logs_there::at_point::lemma_record_unit_region;
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::channel::{content, StagedRegion};
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::record_pos::lemma_record_pos;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_unfinished;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::kept_stated;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::rule_checked;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::entry;
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::channel::{channel, Patch};
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::last_stager::leaves;
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::record_pos::record_pos;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::concurrent_copies::copies_off_staged;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::device_table::holds_words;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::copy_peers_host;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::invocations_ok_through;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_has, EventRef};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::addr_plus;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::events_touch_own_devices;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::entry_words_off_host;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state_table;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::{
    kinds_opened_to, lemma_kinds_lines, lemma_recorded_lines, names_recorded,
    batched_requests_end_right,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::items::record_kind;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::plan_takes::{lemma_proposes_alone, opened_kind};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::name_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    lemma_load_names_are, lemma_named_lines, named_as, batched_requests_of_kind,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{in_session::kept_for, kept_there::lemma_kept_agree};
use coral_runtime_execution::session::opened::CheckedLoadPlan;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened::lasting_off_host;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{
    lemma_opened_keys, lemma_opened_buffer_parts, opened_ok, plan_ok,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::buffer_part::buffer_parts_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_rule::no_last_picks;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::{kinds_opened, params_opened};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::kept_join::{
    kept_sourced, lemma_kept_sourced, lemma_none_sourced,
};
#[cfg(verus_keep_ghost)]
use super::{kept_picked::kept_run, kept_records_match::lemma_kept_records_match};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::others_join::{
    leaves_there, lemma_leaves_there, lemma_load_reads_weights, lemma_others_sourced,
    lemma_buffer_part_sources_known, lemma_client_inputs_arrive, buffer_part_uses_valid,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_notes_kept, lemma_pool_listed, lemma_table_width,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::plans_accepted;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::buffer_part_sources::{
    lemma_buffer_part_record, buffer_part_record, step_of,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
use coral_runtime_execution::session::sources::PagedFactSource;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::sources::{others_sourced, paged_entry, pages_ready};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::paged_store::{
    lemma_entry_fact, lemma_points_older, names_older, store_parts,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells_kind::{facts_are, kept_cells, lemma_facts_there, page_kept};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::kept_placed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::step_records::steps_in_turn;
use coral_runtime_execution::session::weights_sourced::{RunAllocationRanges, RunUpToInvocation};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::weights_sourced::{
    record_ranges_from_open, load_named, weights_ready,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::kind::by_request;
use coral_runtime_table_checks::frame_names::last_step::InvocationBatch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::lemma_last_step_names;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::lemma_load_name;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::device_table::buffer_holds_words;
use coral_runtime_table_checks::staged_facts::leaves::LeafCheckInputs;
use coral_runtime_table_checks::staged_facts::record_check::InvocationCheckInputs;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::places_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_open::{rows_of, table_opened};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_words::{is_table, table_read};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{all_sourced, padded};
use coral_runtime_session_tables::origins::CellContents;
use coral_plan_dataflow::kept_cells_kind::PageFacts;
use coral_runtime_session_tables::lineage::LineageLog;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_buffer_parts::{in_a_part, buffer_part_param};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_whole::{lasting_fits, lasting_stated, load_states};
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayout;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::{all_plans_write_at_slots, stores_cached_positions};
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, invocation_entry, invocation_exit};
use coral_spec::model::graph::StepId;
use coral_spec::execution::memory::ItemKey;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{guards_hold, in_box, point_ok, MemAssert, Point};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{arrives, assert_node, entry_of, holds_for, input_node, leaf_env};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::ValueId;
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells::{key_at, CellPoint};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use super::serving_paged::{found_here, of_store};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_pool_units;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::{
    lemma_caches_tabled, lemma_plans_tabled, rows_list, steps_tabled,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_state_pages, lemma_state_rows};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_of::{
    lemma_cache_table, lemma_cache_written, rows_apart,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_covers::paged;
use coral_plan_dataflow::kept_named::PageKey;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::found_by_page;

verus! {

// ---------------------------------------------------------------- What the lines read of the
// session
/// What `names_right` says of one record `k` on the list.
proof fn lemma_named_at<'a, B: Backend, K: HostKernel<B>>(
    o: SessionParts<'a, B, K>,
    w: Served,
    next: nat,
    k: nat,
)
    requires
        names_right(o, w, next),
        k < next,
    ensures
        names_recorded(o, w.r, k) && kinds_opened_to(o, k) && batched_requests_end_right(o, w.r, k),
{
    reveal(names_right);
    assert(names_recorded(o, w.r, k));
}

/// **What this file reads of the session at a finished record `k`**, clause by clause.
pub(super) proof fn lemma_ground<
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
            let (p, o, v) = (s.path.view(), s.session(), s.path.startup().served());
            &&& p.opened.1.raw == v.raw() && v.d() == w.d && v.raw().den() == w.d
                && p.opened.1.deployment == w.d && p.opened.1.keys == v.keys()
            &&& p.opened.0 == s.path.startup().spec_opened_plans() && p.opened.1.load_plan
                == s.path.startup().opened_from().load_plan
            &&& path_holds(p, w.d, w.r) && opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0)
            &&& k < p.next && k < w.r.invocations.len() && p.lists.2.len() == w.r.invocations.len()
                && s.kinds@.len() == p.lists.2.len()
            &&& written_right(s.written()) && plans_right(v.raw(), p.opened.0.spec_plans())
            &&& request_buffers_right(s.request_buffers, s.kinds@, s.handle.steps().requests())
            &&& names_recorded(o, w.r, k) && kinds_opened_to(o, k) && batched_requests_end_right(
                o,
                w.r,
                k,
            )
            &&& steps_in_turn(w.r)
        }),
{
    let (p, o) = (s.path.view(), s.session());
    let d = s.path.startup().served().d();
    s.path.lemma_view_opened();
    assert(w.d == d) by {
        reveal(ExecutionState::is_run);
    }
    s.lemma_path_state_and_numbers();
    s.lemma_written_right();
    s.lemma_plans_right();
    s.lemma_raw_is_deployment();
    s.lemma_request_buffers_right();
    reveal(ExecutionState::run_holds);
    lemma_state(p, d);
    lemma_path(p, d, w.r);
    lemma_records_are(p.lists.2, w.r);
    assert(k < p.next && k + 1 == s.reads.collected()) by {
        reveal(numbers_right);
    }
    assert(p.lists.0.len() == p.lists.2.len() && s.kinds@.len() == p.lists.2.len()) by {
        reveal(written_right);
    }
    assert(names_right(o, w, p.lists.2.len()));
    lemma_named_at(o, w, p.lists.2.len(), k);
    assert(steps_in_turn(w.r)) by {
        reveal(coral_runtime_execution::session::readouts::emit::outputs_right);
        lemma_stitched_turns(w, s.links(), s.later());
    }
}

/// Every record up to `k` names the load step under the load key.
proof fn lemma_load_keys<'a, B: Backend, K: HostKernel<B>>(
    o: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
)
    requires
        names_recorded(o, r, k),
        coral_runtime_execution::session::session_run::records_are(o.lists.2, r),
    ensures
        forall|n: int|
            0 <= n <= k && n < r.invocations.len() ==> (
            #[trigger] r.invocations[n]).names.contains_key(ItemKey { group: -1, index: 0 })
                && r.invocations[n].names[(ItemKey { group: -1, index: 0 })] == StepId(0),
{
    lemma_records_are(o.lists.2, r);
    lemma_recorded_lines(o, r, k);
    assert forall|n: int| 0 <= n <= k && n < r.invocations.len() implies (
    #[trigger] r.invocations[n]).names.contains_key(ItemKey { group: -1, index: 0 })
        && r.invocations[n].names[ItemKey { group: -1, index: 0 }] == StepId(0) by {
        let (sub, kind) = (o.lists.2[n], o.kinds[n]);
        assert(named_as(sub, n, kind, kept_for(o, n)));
        assert(sub.names == r.invocations[n].names);
        lemma_named_lines(sub, n, kind, kept_for(o, n));
        let (key, own) = (
            ItemKey { group: -1, index: 0 },
            batched_requests_of_kind(kind).names(StepId(0)),
        );
        match batched_requests_of_kind(kind) {
            InvocationBatch::Tokens(b) => lemma_load_name(b, StepId(0)),
            InvocationBatch::Last(x) => lemma_last_step_names(x, StepId(0)),
        }
        assert(own.contains_key(key) && own[key] == StepId(0));
        if kind is Load || kind is Update || kind is Proposes {
            // Those have no batch, and name what an empty one names.
            lemma_load_names_are();
            assert(sub.names == own);
        } else {
            lemma_kept_agree(sub.names, kind, own, kept_for(o, n), key);
        }
        assert(sub.names.contains_key(key) && sub.names[key] == StepId(0));
    }
}

// ---------------------------------------------------------------- A weight
/// The run as the lemmas about weights and buffer parts read it.
pub(super) open spec fn loaded<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    r: Run,
    k: nat,
) -> RunUpToInvocation {
    RunUpToInvocation {
        r,
        last_record: k,
        load_step: StepId(0),
        homes: RunAllocationRanges {
            session_places: p.placed,
            allocation_homes: p.homes.allocation_ranges_of_plans(),
            made: p.homes.at_open(),
        },
    }
}

/// **`weights_ready` of the session's run**: the plans' part is the plan verifier's and verified
/// startup's, and the homes are the path's.
proof fn lemma_weights<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: nat,
    pe: coral_spec::execution::plan_verifier::SemanticsEnv,
)
    requires
        path_holds(p, d, r),
        p.opened.1.raw.den() == d && readout_facts(p.opened.1.raw) && plans_accepted(
            p.opened.1.raw,
            pe,
        ),
        lasting_stated(p.opened.1.raw) && lasting_fits(p.opened.1.raw),
        load_states(p.opened.1.raw, p.opened.1.load_plan) && lasting_off_host(
            p.opened.1.raw,
            p.opened.1.load_plan,
        ),
        unfinished_physical(d, r, k) && k < r.invocations.len(),
        forall|n: int|
            0 <= n <= k && n < r.invocations.len() ==> (
            #[trigger] r.invocations[n]).names.contains_key(ItemKey { group: -1, index: 0 })
                && r.invocations[n].names[(ItemKey { group: -1, index: 0 })] == StepId(0),
    ensures
        weights_ready(p.opened.1.raw, loaded(p, r, k)),
{
    let raw = p.opened.1.raw;
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    assert(r.invocations[0].plan < raw.plans@.len()) by {
        reveal(coral_spec::execution::run::written::plans_run);
        assert(p.lists.2[0].plan < d.plans.len());
        reveal(DeploymentData::den);
    }
    p.homes.lemma_fits(raw, r.invocations[0].plan as int);
    assert(record_ranges_from_open(raw, r, loaded(p, r, k).homes)) by {
        reveal(record_ranges_from_open);
    }
    assert(load_named(d, r, k, StepId(0))) by {
        reveal(load_named);
    }
    assert(coral_plan_dataflow::kept_stated::kept_stated(raw)) by {
        reveal(plans_accepted);
    }
    reveal(weights_ready);
}

// ---------------------------------------------------------------- A record's plan
/// **What a listed record is follows from its plan's kind**: record 0 alone is the load, and a
/// record is of one request exactly if its plan is.
pub(super) proof fn lemma_plan_kind<'a, B: Backend, K: HostKernel<B>>(
    o: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
    n: int,
)
    requires
        opened_ok::<B, K>(o.opened.0, o.opened.1, o.host.0),
        coral_runtime_execution::session::session_run::records_are(o.lists.2, r)
            && coral_spec::execution::run::written::plans_run(o.opened.1.deployment, o.lists.2),
        coral_runtime_execution::session::weights_sourced::loads_first(r, o.opened.1.load_plan)
            && r.invocations[0].plan == o.opened.1.load_plan,
        kinds_opened_to(o, k),
        0 <= n <= k < r.invocations.len(),
    ensures
        ({
            let (raw, q) = (o.opened.1.raw, r.invocations[n].plan as int);
            let po = o.opened.0.spec_plans()[q];
            &&& 0 <= q < raw.plans@.len() && raw.plans@.len() == o.opened.0.spec_plans().len()
                && o.lists.2[n].plan == q
            &&& plan_ok::<B, K>(po, o.opened.1, o.host.0, o.opened.0.spec_hosts(), q)
            &&& record_kind(o.kinds[n]) == po.spec_plan_invocation_kind()
                && po.spec_plan_invocation_kind() == opened_kind(
                raw,
                q,
                n == 0,
                by_request(raw.plans@[q]),
            )
        }),
{
    let q = r.invocations[n].plan as int;
    lemma_records_are(o.lists.2, r);
    lemma_kinds_lines(o, k);
    lemma_opened_keys::<B, K>(o.opened.0, o.opened.1, o.host.0);
    reveal(coral_spec::execution::run::written::plans_run);
    assert(o.lists.2[n].plan == q);
    reveal(opened_ok);
    assert(plan_ok::<B, K>(
        o.opened.0.spec_plans()[q],
        o.opened.1,
        o.host.0,
        o.opened.0.spec_hosts(),
        q,
    ));
    assert(o.opened.0.spec_plans()[q].spec_one_request() == by_request(o.opened.1.raw.plans@[q]))
        by {
        reveal(plan_ok);
    }
    assert((n == 0) == (q == o.opened.1.load_plan)) by {
        reveal(coral_runtime_execution::session::weights_sourced::loads_first);
    }
    reveal(kinds_opened);
    assert(record_kind(o.kinds[n])
        == o.opened.0.spec_plans()[o.lists.2[n].plan as int].spec_plan_invocation_kind());
}

// ---------------------------------------------------------------- A request's buffer part
/// **`buffer_part_uses_valid` of the session's buffer parts and records.**
proof fn lemma_uses<'a, B: Backend, K: HostKernel<B>>(
    o: SessionParts<'a, B, K>,
    x: Written<K::Unit>,
    r: Run,
    k: nat,
    request_buffers: RequestBuffers,
    t: LineageLog,
)
    requires
        opened_ok::<B, K>(o.opened.0, o.opened.1, o.host.0),
        coral_runtime_execution::session::session_run::records_are(o.lists.2, r)
            && coral_spec::execution::run::written::plans_run(o.opened.1.deployment, o.lists.2),
        coral_runtime_execution::session::weights_sourced::loads_first(r, o.opened.1.load_plan)
            && r.invocations[0].plan == o.opened.1.load_plan,
        k < r.invocations.len() && o.kinds.len() == r.invocations.len(),
        names_recorded(o, r, k) && kinds_opened_to(o, k),
        x.raw == o.opened.1.raw && x.opened == o.opened.0.spec_plans() && x.kinds == o.kinds
            && x.lists == o.lists,
        written_right(x) && plans_right(x.raw, x.opened),
        request_buffers_right(request_buffers, o.kinds, t),
        name_facts(o.opened.1.raw, o.opened.1.keys),
    ensures
        buffer_part_uses_valid(
            o.opened.1.raw,
            o.opened.1.keys.parts,
            r,
            buffer_use_history(o.kinds, t),
            o.kinds,
            k,
        ),
{
    let (dx, parts, kinds, w) = (
        o.opened.1.raw,
        o.opened.1.keys.parts,
        o.kinds,
        buffer_use_history(o.kinds, t),
    );
    lemma_records_are(o.lists.2, r);
    lemma_recorded_lines(o, r, k);
    assert forall|m: int| 0 <= m <= k && m < r.invocations.len() implies {
        let p = dx.plans@[(#[trigger] r.invocations[m]).plan as int];
        &&& r.invocations[m].plan < dx.plans@.len() && record_kind(kinds[m]) == opened_kind(
            dx,
            r.invocations[m].plan as int,
            m == 0,
            by_request(p),
        )
        &&& kinds[m] is Proposes ==> !by_request(p)
        &&& w.uses[m] is Some <==> kinds[m] is OneRequest
        &&& w.uses[m] matches Some(u) ==> kinds[m]->last_step.last == step_of(u)
    } by {
        lemma_plan_kind(o, r, k, m);
        assert(w.uses[m] == buffer_use(kinds[m], t, m));
        if kinds[m] is Proposes {
            lemma_proposes_alone(dx, o.opened.1.keys, r.invocations[m].plan as int);
        }
        assert(step_fits(kinds[m])) by {
            reveal(request_buffers_right);
        }
    }
    assert forall|m: int, q: int, f: int|
        0 <= m <= k && m < r.invocations.len() && (#[trigger] w.uses[m]) is Some && 0 <= q
            < dx.plans@.len() && 0 <= f < dx.plans@[q].entry@.len() && in_a_part(
            #[trigger] dx.plans@[q].entry@[f],
        ) implies buffer_part_record(
        r.invocations[m],
        w.uses[m]->0,
        w.last_steps[m],
        w.load_step,
        parts,
        buffer_part_param(dx.plans@[q].entry@[f]),
    ) by {
        assert(w.uses[m] == buffer_use(kinds[m], t, m));
        assert(step_fits(kinds[m])) by {
            reveal(request_buffers_right);
        }
        lemma_buffer_part_counted(o, x, r, k, t, (m, q, f));
    }
    assert forall|m: int|
        0 <= m <= k && ((#[trigger] w.uses[m]) matches Some(u)
            && u.step is Some) implies buffer_part_kept(w, m) by {
        reveal(request_buffers_right);
    }
    reveal(buffer_part_uses_valid);
}

/// The arguments of a one-request record give its counts and name its buffer part, at the
/// parameters by which every plan's facts find them. `at`: the record, and the plan and number of
/// an entry fact about a request's part.
proof fn lemma_buffer_part_counted<'a, B: Backend, K: HostKernel<B>>(
    o: SessionParts<'a, B, K>,
    x: Written<K::Unit>,
    r: Run,
    k: nat,
    t: LineageLog,
    at: (int, int, int),
)
    requires
        opened_ok::<B, K>(o.opened.0, o.opened.1, o.host.0),
        coral_runtime_execution::session::session_run::records_are(o.lists.2, r)
            && coral_spec::execution::run::written::plans_run(o.opened.1.deployment, o.lists.2),
        coral_runtime_execution::session::weights_sourced::loads_first(r, o.opened.1.load_plan)
            && r.invocations[0].plan == o.opened.1.load_plan,
        0 <= at.0 <= k < r.invocations.len() && o.kinds.len() == r.invocations.len(),
        names_recorded(o, r, k) && kinds_opened_to(o, k),
        x.raw == o.opened.1.raw && x.opened == o.opened.0.spec_plans() && x.kinds == o.kinds
            && x.lists == o.lists,
        written_right(x) && plans_right(x.raw, x.opened),
        o.kinds[at.0] is OneRequest && step_fits(o.kinds[at.0]),
        0 <= at.1 < x.raw.plans@.len() && 0 <= at.2 < x.raw.plans@[at.1].entry@.len() && in_a_part(
            x.raw.plans@[at.1].entry@[at.2],
        ),
    ensures
        buffer_part_record(
            r.invocations[at.0],
            buffer_use_history(o.kinds, t).uses[at.0]->0,
            buffer_use_history(o.kinds, t).last_steps[at.0],
            StepId(0),
            o.opened.1.keys.parts,
            buffer_part_param(x.raw.plans@[at.1].entry@[at.2]),
        ),
{
    let (m, q, f) = at;
    let (kind, st, w) = (o.kinds[m], r.invocations[m], buffer_use_history(o.kinds, t));
    let po = x.opened[st.plan as int];
    lemma_records_are(o.lists.2, r);
    lemma_recorded_lines(o, r, k);
    assert(named_as(o.lists.2[m], m, kind, kept_for(o, m)));
    lemma_named_lines(o.lists.2[m], m, kind, kept_for(o, m));
    lemma_plan_kind(o, r, k, m);
    assert(o.lists.2[m].args == st.args && o.lists.2[m].names == st.names);
    assert(record_written(x, m)) by {
        reveal(written_right);
    }
    let ps = po.spec_params()->0;
    assert(po.spec_params() is Some
        && coral_runtime_table_checks::staged_facts::record_params::rows_counted(
        ps.names,
        st.args.ints,
        batched_requests_of_kind(kind),
        0,
        kind->buffer_part,
    )) by {
        reveal(record_written);
    }
    assert(ps.names.counts_keys(o.opened.1.keys.parts)) by {
        reveal(plan_ok);
        reveal(params_opened);
    }
    assert(ps.names.buffer_part == buffer_part_param(x.raw.plans@[q].entry@[f])) by {
        reveal(plans_right);
        assert(coral_runtime_execution::session::opened_plans::buffer_part::buffer_part_opened(
            x.raw,
            x.opened[st.plan as int].spec_params(),
        ));
        reveal(coral_runtime_execution::session::opened_plans::buffer_part::buffer_part_named);
    }
    lemma_buffer_part_record(
        st,
        w.uses[m]->0,
        kind->last_step,
        StepId(0),
        o.opened.1.keys.parts,
        (ps.names, 0),
    );
}

/// **What verified startup checked of the values in a request's buffer part**
/// (`buffer_parts_opened`): they lie on devices, the load plan is no plan of one-request records,
/// and a machine word holds every u64, so the number of a step keeps its value in a buffer part's
/// use. No Llama plan has a value in a buffer part.
proof fn lemma_buffer_parts_opened<B: Backend, K: HostKernel<B>>(p: PathView<B, K>)
    requires
        opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0),
    ensures
        buffer_parts_opened(p.opened.1.raw, p.opened.1.load_plan),
        u64::MAX <= usize::MAX,
{
    lemma_opened_buffer_parts::<B, K>(p.opened.0, p.opened.1, p.host.0);
    reveal(buffer_parts_opened);
}

// ---------------------------------------------------------------- The two lines
/// **Block table `e` of every token record** (`tables_hold`), for each buffer by which a plan finds
/// a page (`lemma_table_at`).
proof fn lemma_tables_hold<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, e: int)
    requires
        serving_at(s, w, k, ck),
        0 <= e < s.path.view().tables.len(),
    ensures
        tables_hold(
            s.written(),
            w.r,
            rows_of(s.path.view().update@[e], Some(s.path.view().tables[e].shape)),
            e,
            k,
        ),
{
    let (p, x, r) = (s.path.view(), s.written(), w.r);
    let (size, notes) = (p.tables[e].shape, x.tables[e].notes);
    let t = rows_of(p.update@[e], Some(size));
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    lemma_state_table(p, w.d, e);
    assert(table_read(x.raw, t)) by {
        reveal(table_opened);
    }
    assert forall|i: int| 0 <= i < notes.0.len() implies (#[trigger] notes.0[i]).update.width
        == t.width by {
        lemma_table_width(notes.0, Some(size), p.tables[e].page_count, i);
    }
    assert forall|i: int, b: BufferIx|
        0 <= i < notes.0.len() && i < notes.1.len() && #[trigger] notes.1[i] <= k
            && x.kinds[notes.1[i] as int] is Tokens && #[trigger] is_table(t, b)
            && buffer_read_by_entry(x.raw, b) implies {
        let st = r.invocations[notes.1[i] as int];
        &&& buffer_holds_words(invocation_entry(st), st.args, b, notes.0[i].update.after)
        &&& buffer_holds_words(invocation_exit(st), st.args, b, notes.0[i].update.after)
        &&& forall|u: int|
            0 <= u < st.units.len() ==> buffer_holds_words(
                entry(#[trigger] st.units[u]),
                st.args,
                b,
                notes.0[i].update.after,
            )
    } by {
        lemma_table_at(s, w, k, ck, (e, b), i);
    }
    reveal(tables_hold);
}

/// **What the walk over the noted updates of table `tb.0` up to token record `n`, note `i`'s, rests
/// on** (`noted_ground`), from the session: every update record up to `n` is a run of a noted
/// update (`updates_noted`), and the next noted update begins after `n`.
proof fn lemma_noted_ground<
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
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    tb: (int, BufferIx),
    i: int,
)
    requires
        serving_at(s, w, k, ck),
        0 <= tb.0 < s.path.view().tables.len(),
        0 <= i < s.path.view().tables[tb.0].notes.0.len() && i
            < s.path.view().tables[tb.0].notes.1.len() && s.path.view().tables[tb.0].notes.1[i] <= k
            && s.kinds@[s.path.view().tables[tb.0].notes.1[i] as int] is Tokens,
        is_table(
            rows_of(s.path.view().update@[tb.0], Some(s.path.view().tables[tb.0].shape)),
            tb.1,
        ),
        buffer_read_by_entry(s.path.view().opened.1.raw, tb.1),
    ensures
        noted_ground(
            tb.0,
            s.path.view(),
            w.d,
            w.r,
            (s.path.view().tables[tb.0].notes.1[i] as int, i + 1),
            tb.1,
        ),
        path_read(s.path.view(), w.d, w.r) && copies_ask_none(s.path.view(), w.d),
{
    let (p, d, r, x) = (s.path.view(), w.d, w.r, s.written());
    let ((e, b), raw) = (tb, p.opened.1.raw);
    let notes = p.tables[e].notes;
    let n = notes.1[i] as int;
    lemma_ground(s, w, k, ck);
    lemma_session_ground(s, w, k, ck);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_notes_kept(p, d, e);
    lemma_records_are(p.lists.2, r);
    lemma_plan_facts(s, w);
    assert(s.state_holds() && s.is_run(w) && s.run_holds(w));
    s.lemma_path_state_and_numbers();
    s.lemma_raw_is_deployment();
    s.lemma_verified();
    s.lemma_readout_facts();
    s.lemma_copies_ok();
    reveal(ExecutionState::is_run);
    s.path.lemma_view_opened();
    assert(events_touch_own_devices(d)) by {
        reveal(startup_facts);
        reveal(rule_checked);
    }
    assert(kept_stated(raw) && entry_words_off_host(d)) by {
        reveal(startup_facts);
        reveal(plans_accepted);
    }
    assert(noted_table_read(raw, b)) by {
        reveal(noted_table_read);
    }
    assert(path_read(p, d, r));
    lemma_copies_ask_none(p, d);
    assert(i + 1 < notes.2.len() ==> n < notes.2[i + 1]) by {
        if i + 1 < notes.2.len() {
            assert(notes.0[i + 1].update.sent.len() >= 0);
        }
    }
    assert(0 < n) by {
        assert(notes.0[i].update.sent.len() >= 0);
    }
    // The record runs no update plan, and each record of an update plan before it is a run of a
    // noted update.
    assert(record_kind(s.kinds@[n])
        == p.opened.0.spec_plans()[r.invocations[n].plan as int].spec_plan_invocation_kind()) by {
        reveal(names_right);
        lemma_kinds_lines(s.session(), k);
    }
    assert forall|q: int| 0 < q <= n && #[trigger] is_update(p, r, q) implies exists|
        t1: int,
        i1: int,
    |
        0 <= t1 < p.tables.len() && #[trigger] run_of_note(
            p.tables[t1].notes,
            i1,
            q,
            p.tables[t1].notes.1[i1] as int,
        ) by {
        assert(record_kind(s.kinds@[q])
            == p.opened.0.spec_plans()[r.invocations[q].plan as int].spec_plan_invocation_kind())
            by {
            reveal(names_right);
            lemma_kinds_lines(s.session(), k);
        }
        assert(q < n && x.kinds[q] is Update && x.kinds[n] is Tokens);
        assert(run_of_some(x.tables, q, n)) by {
            reveal(written_right);
            reveal(updates_noted);
        }
        reveal(run_of_some);
        let (t1, i1) = choose|t1: int, i1: int|
            0 <= t1 < x.tables.len() && #[trigger] run_of_note(x.tables[t1].notes, i1, q, n);
        assert(run_of_note(p.tables[t1].notes, i1, q, p.tables[t1].notes.1[i1] as int));
    }
}

/// **Block table `tb.0` on buffer `tb.1`'s GPU has the words of note `i` at each point of the
/// note's token record**: where it starts, where each of its units does, and where it ends. The
/// table's channel up to where the record stands on that GPU leaves them (`lemma_noted_channel`),
/// and no entry of the record writes the table (`lemma_own_spare`).
proof fn lemma_table_at<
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
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    tb: (int, BufferIx),
    i: int,
)
    requires
        serving_at(s, w, k, ck),
        0 <= tb.0 < s.path.view().tables.len(),
        0 <= i < s.path.view().tables[tb.0].notes.0.len() && i
            < s.path.view().tables[tb.0].notes.1.len() && s.path.view().tables[tb.0].notes.1[i] <= k
            && s.kinds@[s.path.view().tables[tb.0].notes.1[i] as int] is Tokens,
        is_table(
            rows_of(s.path.view().update@[tb.0], Some(s.path.view().tables[tb.0].shape)),
            tb.1,
        ),
        buffer_read_by_entry(s.path.view().opened.1.raw, tb.1),
    ensures
        ({
            let st = w.r.invocations[s.path.view().tables[tb.0].notes.1[i] as int];
            let words = s.path.view().tables[tb.0].notes.0[i].update.after;
            &&& buffer_holds_words(invocation_entry(st), st.args, tb.1, words)
            &&& buffer_holds_words(invocation_exit(st), st.args, tb.1, words)
            &&& forall|u: int|
                0 <= u < st.units.len() ==> buffer_holds_words(
                    entry(#[trigger] st.units[u]),
                    st.args,
                    tb.1,
                    words,
                )
        }),
{
    let (p, d, r) = (s.path.view(), w.d, w.r);
    let (e, b) = tb;
    let n = p.tables[e].notes.1[i] as int;
    let (st, id, words) = (
        r.invocations[n],
        BufferId(b.0 as nat),
        p.tables[e].notes.0[i].update.after,
    );
    let km = (n, i + 1);
    lemma_noted_ground(s, w, k, ck, tb, i);
    lemma_table_gpu_logged(e, p, d, r, km, b);
    let g = st.args.base[id].device;
    lemma_unfinished(d, r, k);
    lemma_ops_met(s, w, k, ck);
    let pos = lemma_record_pos(d, r, g, n as nat);
    let ps = lemma_noted_channel(e, p, d, r, km, b, (g, pos));
    let reg = StagedRegion { gpu: g, at: st.args.base[id], len: (4 * words.len()) as nat };
    lemma_own_spare(p, d, r, n, b, reg);
    lemma_table_landed(d, r, k, (n, b), reg, (pos, ps), words);
}

/// **The words that a channel delivered to buffer `nb.1`'s region, up to where record `nb.0`
/// stands, are in the buffer at each of the record's points**, when no entry of the record writes
/// the region. `ch`: the place and the channel's patches.
proof fn lemma_table_landed(
    d: Deployment,
    r: Run,
    k: nat,
    nb: (int, BufferIx),
    reg: StagedRegion,
    ch: (int, Seq<Patch>),
    words: Seq<u32>,
)
    requires
        unfinished_physical(d, r, k) && copy_peers_host(d) && copies_off_staged(d, r),
        0 <= nb.0 <= k,
        r.invocations[nb.0].args.base.contains_key(BufferId(nb.1.0 as nat)) && reg.at
            == r.invocations[nb.0].args.base[BufferId(nb.1.0 as nat)] && reg.len == 4 * words.len(),
        record_pos(r, reg.gpu, ch.0, nb.0 as nat) && channel(d, r, reg, ch.0, ch.1),
        content(ch.1, reg.len) matches Some(bs) && holds_words(bs, 0, words.len() as int, words),
        forall|t: int, f: EventRef, j: int|
            0 <= t < r.logs[reg.gpu].len() && #[trigger] entry_has(r.logs[reg.gpu][t], f) && f.step
                == nb.0 && 0 <= j < reg.len ==> leaves(
                d,
                r,
                r.logs[reg.gpu][t],
                #[trigger] addr_plus(reg.at, j),
            ),
    ensures
        ({
            let st = r.invocations[nb.0];
            &&& buffer_holds_words(invocation_entry(st), st.args, nb.1, words)
            &&& buffer_holds_words(invocation_exit(st), st.args, nb.1, words)
            &&& forall|u: int|
                0 <= u < st.units.len() ==> buffer_holds_words(
                    entry(#[trigger] st.units[u]),
                    st.args,
                    nb.1,
                    words,
                )
        }),
{
    let ((n, b), (pos, ps)) = (nb, ch);
    let st = r.invocations[n];
    let bs = content(ps, reg.len)->Some_0;
    assert(st.units.len() >= 1) by {
        lemma_unfinished(d, r, k);
        reveal(invocations_ok_through);
    }
    assert forall|u: int| 0 <= u < st.units.len() implies buffer_holds_words(
        entry(#[trigger] st.units[u]),
        st.args,
        b,
        words,
    ) by {
        lemma_record_unit_region(d, r, k, reg, pos, ps, (n as nat, u));
        lemma_bytes_words(entry(st.units[u]), st.args, b, bs, words);
    }
    lemma_record_unit_region(d, r, k, reg, pos, ps, (n as nat, 0));
    lemma_bytes_words(invocation_exit(st), st.args, b, bs, words);
}

/// What the paged facts' parts read of the session, for the store of block table `e`.
pub(super) open spec fn paging_of<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, e: int) -> Paging<K::Unit> {
    let p = s.path.view();
    Paging {
        x: s.written(),
        lw: loaded(p, w.r, k),
        pools: p.pools,
        ts: rows_list(p.update, p.shapes()),
        e,
    }
}

/// **The store of cache `i`** (`of_store`), by the number of its block table: verified startup
/// compared each of the cache's facts, and each event that stores into it, with that table
/// (`pages_tabled`); and the engine takes the cache's pages from that store (`stores_right`).
pub(super) proof fn lemma_cache_store<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, i: int) -> (e:
    int)
    requires
        serving_at(s, w, k, ck),
        0 <= i < s.path.view().pools.len(),
    ensures
        0 <= e < s.path.view().tables.len(),
        of_store(paging_of(s, w, k, e), i),
        e == table_of(s.path.view().stores, i),
{
    let (p, h) = (s.path.view(), s.handle);
    let (dx, ts) = (p.opened.1.raw, rows_list(p.update, p.shapes()));
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, w.r);
    lemma_state(p, w.d);
    lemma_state_pages(p, w.d);
    lemma_state_rows(p);
    let (cs, of) = lemma_caches_tabled(
        dx,
        p.opened.0.spec_plans(),
        (p.pools, p.stores),
        p.update,
        p.shapes(),
    );
    assert(cs[i].den() == p.pools[i].0 && p.stores.0[p.stores.1[i]].table == Some(of[i]));
    lemma_cache_written(dx, cs, of, ts, i);
    let e = of[i] as int;
    let g = paging_of(s, w, k, e);
    assert(g.pools[i].1 == g.x.chain[e].1) by {
        lemma_pool_units(p, w.d);
        s.lemma_stores_right();
        reveal(stores_right);
        reveal(coral_runtime_execution::session::control::units_fit);
        assert(chain_at(h.chain_stores(), table_of(p.stores, i), p.stores.1[i]));
    }
    assert forall|q: int, f: int|
        0 <= q < dx.plans@.len() && 0 <= f < dx.plans@[q].entry@.len() && paged(
            dx.plans@[q].entry@[f],
        ) && stores_cached_positions(
            dx.plans@[q].entry@[f].den(),
            g.pools[i].0,
        ) implies #[trigger] found_here(g, q, f) by {
        let a = dx.plans@[q].entry@[f];
        assert(dx.plans@[q].entry@.contains(a));
        assert forall|key: PageKey| #[trigger] found_by_page(a.den(), key) implies is_table(
            g.ts[g.e],
            BufferIx(key.table),
        ) by {
            lemma_cache_table(dx, q, (cs, of, ts), a, key, i);
        }
    }
    reveal(of_store);
    e
}

/// **`paging_right` of the session**, for each of its stores of pages.
pub(super) proof fn lemma_paging<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, e: int)
    requires
        serving_at(s, w, k, ck),
        0 <= e < s.path.view().tables.len(),
    ensures
        paging_right(paging_of(s, w, k, e)),
{
    let (p, o, x) = (s.path.view(), s.session(), s.written());
    let (dx, r, kinds) = (p.opened.1.raw, w.r, s.kinds@);
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    lemma_records_are(p.lists.2, r);
    lemma_loaded(s, w, k, ck);
    lemma_tables_hold(s, w, k, ck, e);
    lemma_state_rows(p);
    let ts = rows_list(p.update, p.shapes());
    assert(rows_apart(ts) && forall|q: int|
        0 <= q < dx.plans@.len() ==> steps_tabled(#[trigger] x.opened[q], ts)) by {
        lemma_state_pages(p, w.d);
        lemma_plans_tabled(dx, p.opened.0.spec_plans(), (p.pools, p.stores), p.update, p.shapes());
        reveal(opened_ok);
        assert forall|q: int| 0 <= q < dx.plans@.len() implies steps_tabled(
            #[trigger] x.opened[q],
            ts,
        ) by {
            assert(x.opened[q] == p.opened.0.spec_plans()[q]);
        }
    }
    reveal(startup_facts);
    assert(kept_placed(dx)) by {
        reveal(plans_accepted);
    }
    assert forall|n: int| 0 <= n < r.invocations.len() implies (#[trigger] r.invocations[n]).plan
        == x.lists.2[n].plan && r.invocations[n].names == x.lists.2[n].names
        && r.invocations[n].plan < dx.plans@.len() by {
        assert(p.lists.2[n].plan == r.invocations[n].plan);
        reveal(coral_spec::execution::run::written::plans_run);
        reveal(DeploymentData::den);
    }
    assert forall|n: int| 0 <= n <= k implies record_kind(#[trigger] x.kinds[n])
        == x.opened[r.invocations[n].plan as int].spec_plan_invocation_kind() by {
        lemma_plan_kind(o, r, k, n);
    }
    assert forall|q: int| 0 <= q < dx.plans@.len() implies #[trigger] pages_checked(x, q)
        && places_opened(dx, q, x.opened[q].spec_table_places()) by {
        assert(places_opened(dx, q, x.opened[q].spec_table_places())) by {
            reveal(opened_ok);
            assert(plan_ok::<B, K>(
                p.opened.0.spec_plans()[q],
                p.opened.1,
                p.host.0,
                p.opened.0.spec_hosts(),
                q,
            ));
            reveal(plan_ok);
        }
        lemma_pages_checked(x, q);
    }
    assert forall|n: int|
        0 <= n <= k && ((#[trigger] x.kinds[n]) is Tokens
            || x.kinds[n] is OneRequest) implies exists|m: (InvocationCheckInputs, Seq<u8>)|
     #[trigger]
        block_stands(x, r, n, m.0, m.1) by {
        if n == 0 {
            lemma_recorded_lines(o, r, k);
        }
        let m = lemma_block_stands(s, w, k, ck, n);
        assert(block_stands(x, r, n, m.0, m.1));
    }
    assert(all_sourced(padded(x.taken, k + 1 as int, no_cells()))) by {
        s.lemma_engine_right();
        reveal(engine_right);
        s.handle.lemma_sourced(k + 1 as int, no_cells());
    }
    assert(r.step_graph.steps.is_prefix_of(x.step_graph.steps)) by {
        reveal(ExecutionState::is_run);
        s.lemma_engine_right();
        reveal(engine_right);
        assert(r.step_graph.steps =~= x.step_graph.steps.subrange(
            0,
            r.step_graph.steps.len() as int,
        ));
    }
    let g = paging_of(s, w, k, e);
    assert(paging_base(g)) by {
        reveal(paging_base);
    }
    if exists|n: int|
        0 <= n < r.invocations.len() && only_reads(dx, (#[trigger] r.invocations[n]).plan as int) {
        lemma_rows_ground(s, w, k, ck);
        lemma_plan_kind(o, r, k, 0);
        lemma_older_left(g, o);
    } else {
        lemma_none_only_reads(g);
    }
}

/// **Where entry fact `at.1` of record `at.0`, about a value in a page pool, has its cached
/// positions**: the store, by the number `e` of its block table, the numbers of the value's facts,
/// and which step each cell held when the record was linked.
pub(super) proof fn lemma_page_join<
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
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    at: (int, int),
) -> (o: (int, PageFacts, CellContents))
    requires
        serving_at(s, w, k, ck),
        0 <= at.0 <= k && at.0 < w.r.invocations.len() && paged_entry(
            s.path.view().opened.1.raw,
            w.r,
            at.0,
            at.1,
        ),
    ensures
        0 <= o.0 < s.path.view().tables.len() && paging_right(paging_of(s, w, k, o.0)),
        store_parts(
            s.path.view().opened.1.raw,
            w.r,
            paged_run(paging_of(s, w, k, o.0)),
            at,
            o.1,
            o.2,
        ),
        found_here(paging_of(s, w, k, o.0), w.r.invocations[at.0].plan as int, at.1),
        leaves_older(paging_of(s, w, k, o.0), at.0, o.1.entry.c),
{
    let ((p, r), (n, x)) = ((s.path.view(), w.r), at);
    let dx = p.opened.1.raw;
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    assert(kept_cells(dx) && kept_placed(dx)) by {
        reveal(startup_facts);
        reveal(plans_accepted);
    }
    let q = r.invocations[n].plan as int;
    let a = dx.plans@[q].entry@[x];
    // The value's facts in every plan, and the cache that they speak of.
    reveal(kept_cells);
    let c = choose|c: PagedCacheLayout| #[trigger] page_kept(dx, q, a, c);
    let f = lemma_facts_there(dx, q, a, c);
    assert(f.entry.c == c) by {
        reveal(facts_are);
    }
    lemma_entry_fact(dx, a, f);
    assert(all_plans_write_at_slots(dx, c)) by {
        reveal(page_kept);
    }
    let i = lemma_pool_listed(dx, p.pools, q, x, c);
    lemma_entry_den(dx, r, n, x);
    let e = lemma_cache_store(s, w, k, ck, i);
    let g = paging_of(s, w, k, e);
    lemma_paging(s, w, k, ck, e);
    lemma_pages_came(s, w, k, ck, (e, i), n, (q, x));
    let held = lemma_paged_parts(g, (n, x), i);
    assert(f.entry.c == g.pools[i].0);
    lemma_store_ready(g, (n, x), i, f);
    lemma_own_left(g, (n, x), i);
    assert(found_here(g, q, x)) by {
        reveal(of_store);
        assert(stores_cached_positions(a.den(), g.pools[i].0));
    }
    (e, f, held)
}

/// **Each entry fact about a value in a page pool finds the record that computed the cached
/// position that it reads.**
pub(super) proof fn lemma_page_lines<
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
        pages_ready(s.session().opened.1.raw, w.r, k),
{
    let (p, r) = (s.path.view(), w.r);
    let dx = p.opened.1.raw;
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    assert(kept_cells(dx) && kept_placed(dx)) by {
        reveal(startup_facts);
        reveal(plans_accepted);
    }
    assert forall|n: int, x: int|
        0 <= n <= k && n < r.invocations.len() && #[trigger] paged_entry(
            dx,
            r,
            n,
            x,
        ) implies exists|j: PagedFactSource| #[trigger]
        store_parts(dx, r, j.run, (n, x), j.facts, j.held) by {
        let (e, facts, held) = lemma_page_join(s, w, k, ck, (n, x));
        let j = PagedFactSource { run: paged_run(paging_of(s, w, k, e)), facts, held };
        assert(store_parts(dx, r, j.run, (n, x), j.facts, j.held));
    }
    reveal(pages_ready);
}

/// **A client's word that lies in the pages arrives with no record that reads it there**: each step
/// that its fact names is one that the request had before. So a fact of which the core says that it
/// arrives (`arrives`) has no point whose guards hold, and holds. `at`: the record, and its paged
/// entry fact.
pub(super) proof fn lemma_paged_word_arrives<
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
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    at: (int, int),
    cx: CodecEnv,
)
    requires
        serving_at(s, w, k, ck),
        0 <= at.0 <= k && at.0 < w.r.invocations.len() && paged_entry(
            s.path.view().opened.1.raw,
            w.r,
            at.0,
            at.1,
        ),
        input_node(w.d, assert_node(entry_of(w.d, w.r, at.0)[at.1])) && arrives(
            w.d,
            w.r,
            at.0,
            entry_of(w.d, w.r, at.0)[at.1],
        ),
    ensures
        holds_for(
            cx,
            invocation_entry(w.r.invocations[at.0]),
            w.r.invocations[at.0].args,
            w.r.invocations[at.0].names,
            entry_of(w.d, w.r, at.0)[at.1],
            leaf_env(w.d, w.r),
            |id: ValueId| true,
        ),
{
    let (dx, r, (n, x)) = (s.path.view().opened.1.raw, w.r, at);
    let (e, facts, held) = lemma_page_join(s, w, k, ck, at);
    let g = paging_of(s, w, k, e);
    lemma_points_older(dx, r, paged_run(g), at, facts, held);
    lemma_ground(s, w, k, ck);
    lemma_entry_den(dx, r, n, x);
    let (st, m, a) = (r.invocations[n], invocation_entry(r.invocations[n]), entry_of(w.d, r, n)[x]);
    assert(a == dx.plans@[st.plan as int].entry@[x].den());
    lemma_reads(dx, st.plan as int, x);
    let t = paged_at(g, n).taken;
    assert(paged_run(g).records[n].taken == t);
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
                assert(names_older(st, t, a, pt));
                reveal(names_older);
                let step = st.names[key_at(a, CellPoint { m, args: st.args, pt })->Some_0];
                let (b, i) = choose|b: int, i: int|
                    0 <= b < t.requests.len() && 0 <= i < t.requests[b].old
                        && #[trigger] t.requests[b].chain[i] == step;
                lemma_older_not_run(g, n, (b, i));
            }
        }
    }
}

/// **Under a rule without a feed edge no plan of the session starts from an output kept on the
/// device for the next record.**
pub(super) proof fn lemma_no_kept_outputs<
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
        s.links().feed is None,
    ensures
        no_last_picks(s.session().opened.1.raw),
{
    lemma_ground(s, w, k, ck);
    reveal(startup_facts);
}

/// **Each entry fact about outputs that the GPUs keep has its source** (`kept_join`): the last
/// record that wrote them. Under a rule without a feed edge no plan states one.
proof fn lemma_kept_lines<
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
        kept_sourced(s.session().opened.1.raw, w.r, k),
{
    let (dx, r) = (s.session().opened.1.raw, w.r);
    lemma_ground(s, w, k, ck);
    if s.links().feed is Some {
        lemma_loaded(s, w, k, ck);
        lemma_kept_records_match(s, w, k, ck);
        reveal(startup_facts);
        lemma_kept_sourced(dx, loaded(s.path.view(), r, k), kept_run(s));
        return;
    }
    lemma_no_kept_outputs(s, w, k, ck);
    lemma_finished_invocations(w.d, r, k);
    assert forall|m: int| 0 <= m <= k && m < r.invocations.len() implies (
    #[trigger] r.invocations[m]).plan < dx.plans@.len() by {
        assert(invocation_physical(w.d, r.invocations[m]));
        assert(args_ok(dx.den(), r.invocations[m].plan, r.invocations[m].args)) by {
            reveal(invocation_physical);
        }
    }
    lemma_none_sourced(dx, r, k);
}

/// **`weights_ready` of the session.**
pub(super) proof fn lemma_loaded<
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
        weights_ready(s.path.view().opened.1.raw, loaded(s.path.view(), w.r, k)),
{
    let p = s.path.view();
    let (dx, load) = (p.opened.1.raw, p.opened.1.load_plan);
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, w.r);
    lemma_load_keys(s.session(), w.r, k);
    reveal(startup_facts);
    assert(load_states(dx, load) && lasting_off_host(dx, load)) by {
        reveal(CheckedLoadPlan::checked);
    }
    lemma_weights(p, w.d, w.r, k, s.path.startup().served().pe());
}

/// The client leaves of record `n`, which is later than the load, were checked before it was sent
/// (`leaves_there`): those of its block. An update or a pass has none to check.
proof fn lemma_leaves<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, n: int) -> (l:
    LeafCheckInputs)
    requires
        serving_at(s, w, k, ck),
        0 < n <= k,
    ensures
        leaves_there(s.session().opened.1.raw, w.r, n, s.kinds@[n], kept_for(s.session(), n), l),
{
    let (p, o, x) = (s.path.view(), s.session(), s.written());
    let (dx, r, kind) = (p.opened.1.raw, w.r, s.kinds@[n]);
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    lemma_plan_kind(o, r, k, n);
    lemma_recorded_lines(o, r, k);
    lemma_records_are(o.lists.2, r);
    assert(named_as(o.lists.2[n], n, kind, kept_for(o, n)));
    lemma_named_lines(o.lists.2[n], n, kind, kept_for(o, n));
    if kind is Update || kind is Proposes || kind is Copies {
        reveal(leaves_there);
        arbitrary()
    } else {
        assert(!(kind is Load));
        let (m, block) = lemma_block_stands(s, w, k, ck, n);
        reveal(block_stands);
        lemma_finished_invocations(w.d, r, k);
        assert(invocation_physical(w.d, r.invocations[n]));
        assert(r.invocations[n].units.len() > 0 && r.invocations[n].units[0].events.len() > 0) by {
            reveal(invocation_physical);
            reveal(coral_spec::execution::run::written::plans_run);
        }
        reveal(DeploymentData::den);
        lemma_leaves_there(dx, r, n, kind, kept_for(o, n), m, block);
        m.leaves
    }
}

/// **Every other stored entry fact arrives, or an earlier record left it.**
pub(super) proof fn lemma_sourced_lines<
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
        others_sourced(s.session().opened.1.raw, w.r, k),
{
    let (p, o, x) = (s.path.view(), s.session(), s.written());
    let (dx, r, kinds, t) = (p.opened.1.raw, w.r, s.kinds@, s.handle.steps().requests());
    let (load, parts) = (p.opened.1.load_plan, p.opened.1.keys.parts);
    let op = s.path.startup().spec_opened_plans().spec_checked_checkpoint();
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    reveal(startup_facts);
    lemma_loaded(s, w, k, ck);
    assert(coral_spec::optimization::preservation::admissible_data(
        dx.den().reference_graph,
        dx.den().cert,
    ));
    lemma_load_reads_weights::<F, L::Codecs>(op, dx, load, ck, r);
    let leaves = |n: int|
        choose|l: LeafCheckInputs| leaves_there(dx, r, n, kinds[n], kept_for(o, n), l);
    assert forall|n: int| 0 < n <= k && n < r.invocations.len() implies leaves_there(
        dx,
        r,
        n,
        #[trigger] kinds[n],
        kept_for(o, n),
        leaves(n),
    ) by {
        let l = lemma_leaves(s, w, k, ck, n);
        assert(leaves_there(dx, r, n, kinds[n], kept_for(o, n), l));
    }
    lemma_client_inputs_arrive(dx, r, k, kinds, |n: int| kept_for(o, n), leaves);
    lemma_buffer_parts_opened(p);
    lemma_uses(o, x, r, k, s.request_buffers, t);
    lemma_buffer_part_sources_known(
        dx,
        loaded(p, r, k),
        parts,
        buffer_use_history(kinds, t),
        kinds,
    );
    lemma_kept_lines(s, w, k, ck);
    lemma_own_sourced(s, w, k, ck);
    lemma_device_read_lines(s, w, k, ck);
    lemma_values_there(s, w, k, ck);
    lemma_others_sourced::<L>(dx, loaded(p, r, k), parts, buffer_use_history(kinds, t));
}

} // verus!
