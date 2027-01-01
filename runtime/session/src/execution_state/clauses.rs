//! **What a running session keeps true, clause by clause.** Each clause is opaque and takes only
//! what it reads, so a call that leaves those fields alone keeps the clause without a proof.
//! `ExecutionState::state_holds` lists the clauses that say nothing of a run,
//! `ExecutionState::run_holds` those about a run `w` that the session can be.
//!
//! **No clause reads what the devices did.** A run that the session can be has any trace, so a
//! clause about the memory that a unit started from, or about an op, would be false of some run of
//! every session. What such a sentence needs of the session is in `written_right`: the bytes that
//! each record was given. The sentence itself (`words_in_place`, `pages_ready`, `arrivals_hold`,
//! `uploads_filled`, `host_works_fit`, `engine_units_meet`, `submitted_launches_ok`) is a
//! conclusion from that and from the trust assumptions about the trace.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "contracts and clauses: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::decides::Decides;
use super::passes::PassLeft;
use coral_runtime_execution::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_sources::all_sources_in;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    feeds::table_linked, kept_before::prev_in, kept_there::lemma_rows_name_none,
    batched_requests_of_kind, step_across::names_over, value_at,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ItemKey;
use coral_runtime_execution::session::opened_plans::PlanOpened;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    request_cells::states_stamped::recorded_words_stamped, store_served::names_no_number,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::{
    pages::{pages_opened, pool_read},
    buffer_part::{buffer_part_named, buffer_part_opened},
    tables_opened,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::KeyParts;
use coral_runtime_execution::session::readouts::Readouts;
use coral_runtime_execution::session::session_run::SessionParts;
use coral_runtime_execution::session::steps_took::TookIn;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::admission::answer::terms_of,
    control::admission::{one_more_asked, reqs_admitted},
    control::inbox_given::{inbox_given, part_item, part_taken},
    control::intake::serves,
    control::uses_listed,
    control::units_fit,
    host_sources::writes_miss,
    leaves_given::{askers_admitted, leaf_value_rules},
    covers::JudgedTables,
    host_physical::{op_args, op_event, work_fits},
    host_work_facts::host_works_fit,
    names::in_session::{
        kinds_opened_to, names_recorded, batched_requests_end_right, batched_requests_all_give,
        batched_requests_rows_served,
    },
    pinned_ingress::starts_with,
    producer::records_args_ok,
    readouts::emit::output_place,
    rules::slots_kept::{one_entry, slot_cover, staged_reads},
    request_table::{has_first, lemma_table_drawn, table_right, table_whole},
    buffer_part_sources::{buffer_part_held, BufferUseHistory},
    sources::{first_listed_page, page_of, record_batched_requests, PagedInvocation, PagedRun},
    names::values_before::{values_before, values_named},
    steps_took::{inputs_below, reqs_aux_inputs_keyed, steps_ran, steps_right},
    upload_checks::entries_checked,
};
use coral_runtime_plugin::plugin::request_map::resumption::ResumedRuns;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::{
    request_inputs::{
        by_original_request, lemma_by_runs, lemma_by_runs_grows, lemma_stitched_row, runs_apart,
    },
    is_later, later_of, stitched,
};
use coral_runtime_execution::session::control::deliver::Delivery;
use coral_runtime_execution::session::control::intake::SubmissionReceiver;
use coral_runtime_execution::session::control::{
    EngineHandle, OpList, BufferUse, RequestBuffers, StepRule, PageReusePolicy,
};
use coral_runtime_execution::session::path::view::{PathLists, PathTables, PathView, TableNotes};
use coral_runtime_output_streams::emit::{AdmissionRecord, Emitter};
use coral_runtime_table_checks::staged_facts::device_table::TableUpdate;
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::staged_facts::record_aux_inputs::TokenAuxiliaryInput;
use coral_runtime_table_checks::staged_facts::record_check::InvocationCheckInputs;
use coral_runtime_table_checks::staged_facts::record_states::SpecUnitWords;
use coral_collections::lent::LentLists;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::StoreCells;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::ChainStore;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    block_table::pages_there,
    record_check::block_checked,
    record_group::{plan_reads_block_table, record_page_lists},
    record_params::{param_is, rows_counted},
    record_picks::output_count_before,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::OneRequestInvocation;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    frame_names::BatchedRequest,
    served_list::{units_per_request_by_store, PlacedList},
    store_driver::{
        restores_one_state, records_longer, batch_named, keeps_none, skipped, RestoredStateAt,
        StoresWithHistories, RequestStores, StoreDrivers,
    },
};
use coral_runtime_table_checks::staged_facts::record_group::StepTableUpdate;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::host_live::host_parts_ordered;
use coral_runtime_runner::runner::order::buffers::{Touch, Touches, SlotUses};
use coral_runtime_runner::runner::record::kept::InvocationSubmission;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::pairs::{item_touch, sent_item};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::Doing;
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{step_graph_links, schema_links, line};
use coral_runtime_session_tables::lineage::{Lineage, LineageLog, StepSchema};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::told::{told_batch, Telling};
#[cfg(verus_keep_ghost)]
pub(crate) use super::proved::told_names::{telling, told_right};
use coral_runtime_session_tables::ids::StoreShape;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::pass_table_index;
use coral_runtime_session_tables::origins::InvocationCellUse;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::proposals::proposes;
use coral_spec::model::value::RuleIx;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    kept_named::reads_pages,
    kept_buffer_parts::{in_a_part, buffer_part_param},
};
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{names_honest, source_byte, sources_apart};
use coral_spec::serving::request::{ReqId, RequestMap, Served};
use coral_runtime_plugin::plugin::End;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::is_host;
use coral_spec::execution::plan_verifier::{Deployment, PlanInvocation};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::record_below;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Outcome;
use coral_spec::model::graph::StepId;
use coral_spec::model::graph::{EdgeId, StepGraph, ValueId};
use coral_spec::execution::memory::{Addr, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Mem;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    event_of, event_write_bytes, host_bytes, is_event, is_upload, logged, op_ref, parts, staged_at,
    device_trace_logged,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::views_write_bytes;
use coral_spec::execution::run::written::SubmittedInvocation;
use coral_spec::execution::run::{EventRef, Run};
use vstd::multiset::Multiset;
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_states::no_store;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::places::{each_placed, places_cover};

#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::{
    states::{state_cells, states_below},
    states_seen::StatesStoreHalf,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::CellContents;

#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::read_tokens::formed_as_input, tokens_read::learned_was_read,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::{seen::word_at, session::every_word};

mod controls;
mod pass_stores;
#[cfg(verus_keep_ghost)]
pub(crate) use pass_stores::{first_pass_store, pass_cells_match_store, pass_place, pass_store_number};

verus! {

// ---------------------------------------------------------------- 2. The numbers of the records
/// **The readouts and the path count the same records**: the load was collected, what was collected
/// was seen finished, and what was noted was submitted. While nothing stopped the session: the path
/// is live, every record submitted was noted, and what was seen finished was collected, with no
/// outbox left to read. So the next submission to finish starts at the first record that was not
/// collected, and with nothing in flight every record was. A failure stops the session, whichever
/// part it was in.
#[verifier::opaque]
pub(crate) open spec fn numbers_right<B: Backend, K: HostKernel<B>>(
    reads: Readouts,
    p: PathView<B, K>,
    stopped: bool,
) -> bool {
    &&& 1 <= reads.collected() <= p.finished_records && p.finished_records <= p.next
    &&& reads.next_record() <= p.next
    &&& !stopped ==> p.sides.live() && reads.next_record() == p.next
    &&& !stopped ==> p.landed.len() == 0 && reads.collected() == p.finished_records
}

/// **The block tables were sent for lists whose numbers `id` gave**, the issuer of the request
/// slots' lists: so a batched request that comes with the number that its table has still has the
/// same list (`TableState::agrees`).
#[verifier::opaque]
pub(crate) open spec fn tables_vouched(table: PathTables, id: Loc) -> bool {
    table matches Some(t) ==> t.vouched(id)
}

/// **The library's own stores have every record**: `next` of them while the session goes on. After
/// a submission that failed half way they have all its entries, also those of records that never
/// went out. The stores were told of no more ended records than were collected.
pub(crate) open spec fn own_right<S: RequestStores>(
    s: StoresWithHistories<S>,
    next: nat,
    collected: nat,
    stopped: bool,
) -> bool {
    &&& s.right() && next <= s.recorded_actions().len() && (!stopped ==> s.recorded_actions().len()
        == next)
    &&& forall|n: u64| collected <= n ==> #[trigger] s.drivers().frontiers_at_most(n)
}

/// **A call that submits nothing** leaves in the stores what the records did there. It may tell
/// them of records that have ended. `c`: how many records were collected, before and after the
/// call.
pub(crate) open spec fn own_quiet<S: RequestStores>(
    a: StoresWithHistories<S>,
    b: StoresWithHistories<S>,
    c: (nat, nat),
) -> bool {
    &&& c.0 <= c.1
    &&& b == a || {
        &&& (a.right() ==> b.right()) && b.recorded_actions() == a.recorded_actions() && b.records()
            == a.records() && b.plans() == a.plans() && b.drivers().units() == a.drivers().units()
        &&& forall|n: u64| c.1 <= n ==> #[trigger] b.drivers().frontiers_at_most(n)
        &&& forall|x: CellContents| #[trigger] a.follows(x) ==> b.follows(x)
    }
}

/// **The store of the recurrent states has what it last saw of the request slots' units**
/// (`states_seen`). `there` is the session's half of that, `name` the handle's name for it, and `n`
/// the number of the next step. Where the request slots have no units, `there` holds nothing. And
/// no unit forgot a record that was told to write there (`states_stamped`).
pub(crate) open spec fn own_followed<S: RequestStores>(
    s: StoresWithHistories<S>,
    there: StatesStoreHalf,
    name: vstd::resource::Loc,
    n: nat,
) -> bool {
    there.name() == name && (there.seen() matches Some(u) ==> s.follows(state_cells(u))
        && states_below(u, n) && recorded_words_stamped::<S>(s.recorded_actions(), u))
}

/// The batch that the library's own stores are asked about for a record. A record that does not
/// compute batch tokens has none, since no plan of such a record has a store.
pub(crate) open spec fn store_batch(kind: SubmittedAs) -> Seq<BatchedRequest> {
    match kind {
        SubmittedAs::Tokens(b) => b.den(),
        _ => Seq::empty(),
    }
}

/// Record `j` did in the stores what a record of plan `plan` that is noted as `kind` does. `t`: how
/// they are told of it.
pub(crate) open spec fn said_as<S: RequestStores>(
    s: StoresWithHistories<S>,
    j: int,
    kind: SubmittedAs,
    plan: int,
    t: Telling,
) -> bool {
    match kind {
        SubmittedAs::Tokens(_) | SubmittedAs::OneRequest { .. } => match s.recorded_actions()[j] {
            Some(x) => batch_named::<S>(
                x,
                told_batch(t, store_batch(kind)),
                s.keeps(plan),
                s.drivers().units(),
            ) && told_right(t, store_batch(kind), s.keeps(plan)),
            // It touched no store, and its plan has none.
            None => keeps_none(s.keeps(plan)),
        },
        // A record that copies did nothing, or brought one state back into one store.
        SubmittedAs::Copies(_) => s.recorded_actions()[j] matches Some(x) ==> exists|
            b: RestoredStateAt,
        | #[trigger]
            restores_one_state::<S>(x, s.drivers().units(), b),
        _ => s.recorded_actions()[j] is None,
    }
}

/// **Every listed record did in the stores what its own batch asks of them**, under its own plan;
/// the load and the updates of the block table did nothing there, and a copy brought at most one
/// state back.
#[verifier::opaque]
pub(crate) open spec fn own_stores_match_records<S: RequestStores>(
    s: StoresWithHistories<S>,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    t: Telling,
) -> bool {
    &&& kinds.len() <= s.recorded_actions().len()
    &&& forall|j: int|
        0 <= j < kinds.len() ==> said_as(s, j, #[trigger] kinds[j], records[j].plan as int, t)
}

/// Record `k` is on the list, and its plan only proposes tokens: no fact says what its kernels
/// leave, it gives no output of a request, and it states none.
// verus-lint: allow(no-new-open-spec): one record's plan, for the contract of the call that gives a pass's bytes out
pub open spec fn only_proposes(
    records: Seq<SubmittedInvocation>,
    raw: DeploymentData,
    k: int,
) -> bool {
    0 <= k < records.len() && proposes(raw, records[k].plan as int)
}

/// **What is kept for `proposals` is of passes alone**: no bytes of a record that serves are among
/// it, so none of its tokens leaves before its gate.
#[verifier::opaque]
pub(crate) open spec fn passes_right(
    passes: Seq<PassLeft>,
    records: Seq<SubmittedInvocation>,
    raw: DeploymentData,
) -> bool {
    forall|i: int|
        0 <= i < passes.len() ==> only_proposes(records, raw, (#[trigger] passes[i]).of() as int)
}

/// `invocation` is a record on the list whose plan only proposes tokens. It is numbered as in the
/// pools, which count from 1. `None`: no record is named.
// verus-lint: allow(no-new-open-spec): one record's kind
pub(crate) open spec fn is_listed_pass(kinds: Seq<SubmittedAs>, record: Option<nat>) -> bool {
    record matches Some(r) ==> 1 <= r <= kinds.len() && kinds[r - 1] is Proposes
}

/// **Each cached position of a page that counts as a pass's was made by a pass on the list**, in
/// every store whose pages the requests hold.
#[verifier::opaque]
pub(crate) open spec fn pass_positions_by_passes<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    kinds: Seq<SubmittedAs>,
) -> bool {
    forall|e: int, p: int, i: int|
        0 <= e < h.chain_stores().len() && 0 <= p < h.chain_stores()[e].units ==> is_listed_pass(
            kinds,
            #[trigger] h.pages().stores().pass_that_made_position(
                h.chain_stores()[e].store.0 as int,
                p,
                i,
            ),
        )
}

/// `passes_right` stays true when more records are listed.
pub(crate) proof fn lemma_passes_later(
    passes: Seq<PassLeft>,
    l0: Seq<SubmittedInvocation>,
    l1: Seq<SubmittedInvocation>,
    raw: DeploymentData,
)
    requires
        passes_right(passes, l0, raw),
        l0.is_prefix_of(l1),
    ensures
        passes_right(passes, l1, raw),
{
    reveal(passes_right);
    assert forall|i: int| 0 <= i < passes.len() implies only_proposes(
        l1,
        raw,
        (#[trigger] passes[i]).of() as int,
    ) by {
        let k = passes[i].of() as int;
        assert(only_proposes(l0, raw, k));
        assert(l0[k] == l1[k]);
    }
}

/// `passes_right` stays true when one more pass is kept.
pub(crate) proof fn lemma_passes_push(
    passes: Seq<PassLeft>,
    x: PassLeft,
    records: Seq<SubmittedInvocation>,
    raw: DeploymentData,
)
    requires
        passes_right(passes, records, raw),
        only_proposes(records, raw, x.of() as int),
    ensures
        passes_right(passes.push(x), records, raw),
{
    reveal(passes_right);
}

/// Stores that a call leaves alone.
pub(crate) proof fn lemma_own_same<S: RequestStores>(a: StoresWithHistories<S>, c: nat)
    ensures
        own_quiet(a, a, (c, c)),
{
}

/// **A submission**: `updates` records that touch no store, and then one that says what it does.
/// The stores have all of it, also where the path failed. `sent`: how the last record is noted, its
/// plan, and the words that its block was checked for. `asked`: its batch as the stores were told
/// of it.
pub(crate) open spec fn library_stores_after_submission<S: RequestStores>(
    a: StoresWithHistories<S>,
    b: StoresWithHistories<S>,
    updates: nat,
    sent: (SubmittedAs, int, Seq<SpecUnitWords>),
    asked: Seq<BatchedRequest>,
) -> bool {
    &&& (a.right() ==> b.right()) && b.plans() == a.plans() && b.drivers().units()
        == a.drivers().units()
    &&& b.recorded_actions() == (a.recorded_actions() + skipped::<S>(updates)).push(
        b.recorded_actions().last(),
    ) && records_longer(a.records(), b.records())
    &&& match b.recorded_actions().last() {
        Some(x) => batch_named::<S>(x, asked, a.keeps(sent.1), a.drivers().units()) && sent.2
            == S::words_of(x),
        // The record touched no store either, since its plan has none.
        None => keeps_none(a.keeps(sent.1)),
    }
    &&& forall|n: u64| #[trigger]
        b.drivers().frontiers_at_most(n) == a.drivers().frontiers_at_most(n)
}

/// **The stores are those of the list `S`, opened for these plans**: the plans have room for their
/// `units`, a plan has the stores for which it has tables, and writes there as many units for a
/// batched request as they have (`keeps`, `StoresWithHistories::plans`), and the record check has
/// these tables. It reads `units` and `keeps`, which no call changes, and not the stores: what a
/// call keeps is then the same sentence before and after.
#[verifier::opaque]
pub(crate) open spec fn own_opened<S: PlacedList, U>(
    d: DeploymentData,
    n: KeyParts,
    units: Seq<nat>,
    keeps: Ragged<Option<u32>>,
    opened: Seq<PlanOpened<U>>,
) -> bool {
    &&& S::fits(d, n, units) && opened.len() == d.plans@.len() && keeps@.len() == opened.len()
    &&& forall|q: int|
        #![trigger opened[q]]
        #![trigger keeps@[q]]
        0 <= q < opened.len() ==> keeps@[q] == units_per_request_by_store(S::tables(d, n, q))
            && tables_opened::<S, U>(d, n, opened[q], q)
}

/// The stores of a plan are an entry of the list, so a statement about `keeps` is one about
/// `plans`.
pub(crate) proof fn lemma_keeps<S: RequestStores>(s: StoresWithHistories<S>)
    ensures
        forall|q: int| 0 <= q < s.plans()@.len() ==> #[trigger] s.plans()@[q] == s.keeps(q),
{
}

/// How many outputs a record that was submitted as `kind` brings back.
pub(crate) open spec fn outputs_of(kind: SubmittedAs) -> int {
    match kind {
        SubmittedAs::Tokens(b) => output_count_before(b, b.requests@.len() as int),
        SubmittedAs::OneRequest { last_step, .. } => if last_step.last is Some {
            1
        } else {
            0
        },
        _ => 0,
    }
}

/// **Each output owed is of the batched request that gives it**: output `place` of invocation
/// `invocation` is owed under the step that the record's batch has for it, and a record in flight
/// owes as many outputs as its batched requests give, or none if its plan hands none to the host;
/// it is noted with its own plan and the steps that the run has with it. So the bytes of one
/// request's output are never taken for another's step.
#[verifier::opaque]
pub(crate) open spec fn owed_right<U>(
    reads: Readouts,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    opened: Seq<PlanOpened<U>>,
) -> bool {
    &&& forall|x: int|
        0 <= x < reads.owed().len() ==> {
            let o = #[trigger] reads.owed()[x];
            o.record < kinds.len() && output_place(
                kinds[o.record as int],
                o.place as int,
                StepId(o.note.step as nat),
            )
        }
    &&& forall|j: int|
        0 <= j < reads.flights().len() ==> {
            let (f, k) = (#[trigger] reads.flights()[j], reads.collected() + j);
            &&& k < kinds.len() && k < records.len()
            &&& f.output_count as int
                == if opened[records[k].plan as int].spec_plan_host_reads().len() > 0 {
                outputs_of(kinds[k])
            } else {
                0
            }
            &&& f.steps_through as nat == steps_ran(records.take(k + 1))
            &&& match f.plan {
                Some(p) => p as nat == records[k].plan && !(kinds[k] is Update),
                None => kinds[k] is Update,
            }
        }
}

/// **A note is of a step that ran**: a step that a later record will run has none, so the note of a
/// new output overwrites nothing.
#[verifier::opaque]
pub(crate) open spec fn notes_ran(reads: Readouts, ran: nat) -> bool {
    forall|s: nat| #[trigger] reads.notes().contains_key(s) ==> s < ran
}

/// **How the requests that are over ended**: `ends` tells it for each one that still waits for an
/// output, and tells the truth.
#[verifier::opaque]
pub(crate) open spec fn ends_right<S, W>(
    ends: Seq<(u64, End)>,
    emit: Emitter<S, W>,
    waits: Multiset<ReqId>,
) -> bool {
    &&& forall|i: int|
        0 <= i < ends.len() ==> emit.end_of(ReqId((#[trigger] ends[i]).0)) == Some(ends[i].1)
    &&& forall|q: ReqId| #[trigger]
        waits.count(q) > 0 && !emit.request_is_served(q) ==> exists|i: int|
            0 <= i < ends.len() && (#[trigger] ends[i]).0 == q.0
}

/// **The name of an output stands for the output at its place**: output `place` of a collected
/// record, as the record's batched requests number them.
#[verifier::opaque]
pub(crate) open spec fn places_named(reads: Readouts) -> bool {
    forall|k: u64, place: nat|
        (#[trigger] reads.number_at_place(k, place)) matches Some(n) ==> {
            &&& reads.output(n) matches Some(x) && x.invocation.0 == k
            &&& reads.notes().contains_key(reads.output(n)->0.note.step as nat)
                && reads.notes()[reads.output(n)->0.note.step as nat].place == place
        }
}

// ---------------------------------------------------------------- 3. The engine
/// **The engine is verified startup's**: its invariant and its policy's, verified startup's rule, a
/// graph whose edges are the rule's and whose input tokens are integers of verified startup's
/// shape, and never fewer steps than ran, which end where a group of steps ends: steps that are
/// computed together run together. (`rows_right` asks that each input token means something, which
/// one of another format need not; the open refuses it.)
#[verifier::opaque]
pub(crate) open spec fn engine_right<O: OpList, R: StepRule<O>, P: PageReusePolicy>(
    h: EngineHandle<O, R>,
    policy: Decides<P>,
    rule: R,
    row_shape: Seq<nat>,
    ran: nat,
) -> bool {
    let g = h.steps().schema();
    &&& h.inv() && h.rule() == rule && policy.inv(h.name())
    &&& schema_links(g) == step_graph_links(R::links(rule.words())) && g.input_form.codec is Int
        && nats(g.input_form.shape@) == row_shape
    &&& ran <= h.steps().step_graph().steps.len() && h.steps().no_group_crosses(ran)
}

/// **The engine's pages count no record as over that was not collected**, and it knows whether the
/// session stopped. A page or a unit comes free once the last record that used it was collected,
/// and not before: the pages stamp record `r` as `r + 1`, and `collected` records were collected,
/// so the stamps up to it are over.
#[verifier::opaque]
pub(crate) open spec fn watermark_right<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    collected: nat,
    stopped: bool,
) -> bool {
    h.broken() == stopped && h.finished_record_count() <= collected
}

/// **Every step that was linked is in a record**, and no page was taken by a record that was not
/// submitted. Only while nothing stopped the session: the steps of a record are linked, and their
/// cells taken, just before it is submitted. `next`: the number of the next record.
#[verifier::opaque]
pub(crate) open spec fn caught_up<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    ran: nat,
    next: nat,
) -> bool {
    ran == h.steps().step_graph().steps.len() && h.taken().len() <= next
}

/// **The request slots' pages are of the path's own stores**: as many units, store by store. So a
/// page that a request slot has is one of the memory that the path has for the store.
///
/// **And the engine's pages are the caches' own**: the stores whose cells the engine hands out
/// along a chain stand in the order of the block tables, so chain store `e` is the store of every
/// cache whose pages are found by table `e`, with as many cells a unit as each plan's block has a
/// page there. A record takes its pages from each of those stores and writes them into that store's
/// block table, so with another store there a cache would read another one's pages. A session
/// without a cache asks nothing.
#[verifier::opaque]
pub(crate) open spec fn stores_right<O: OpList, R: StepRule<O>, U>(
    h: EngineHandle<O, R>,
    stores: (Seq<StoreShape>, Seq<int>),
    opened: Seq<PlanOpened<U>>,
) -> bool {
    let s = h.chain_stores();
    &&& units_fit(s, stores.0)
    &&& forall|c: int|
        0 <= c < stores.1.len() ==> chain_at(s, table_of(stores, c), #[trigger] stores.1[c])
    &&& forall|p: int|
        0 <= p < opened.len() ==> plan_cells_match_kind(s, stores.0, #[trigger] opened[p])
}

/// The block table that the store of cache `c` names. `pages_tabled` says that it names one.
// verus-lint: allow(no-new-open-spec): one lookup
pub(crate) open spec fn table_of(stores: (Seq<StoreShape>, Seq<int>), c: int) -> int {
    stores.0[stores.1[c]].table->0 as int
}

/// Entry `e` of the chain stores is store `store`.
// verus-lint: allow(no-new-open-spec): one lookup and one equation
pub(crate) open spec fn chain_at(s: Seq<ChainStore>, e: int, store: int) -> bool {
    0 <= e < s.len() && s[e].store.0 == store
}

/// **The cells of the plan `po` are those of the chain stores `s`**: store by store for a plan that
/// runs steps (`plan_cells_match_stores`), and pass by pass for one that only proposes.
// verus-lint: allow(no-new-open-spec): a choice between two opaque facts
pub(crate) open spec fn plan_cells_match_kind<U>(
    s: Seq<ChainStore>,
    shapes: Seq<StoreShape>,
    po: PlanOpened<U>,
) -> bool {
    if po.spec_plan_invocation_kind() is Proposes {
        pass_cells_match_store(s, shapes, po.spec_table_places().cells@)
    } else {
        plan_cells_match_stores(s, po.spec_table_places().cells@)
    }
}

/// A plan that has cells has them for each chain store, with as many cells a page as a unit of the
/// store has. And its block says from which page on it lists a request for each store that the
/// graph reads a window back, whose old pages leave. It may say so for a store that keeps every
/// page too: the word is 0 there, for the store lists each request from its first page.
#[verifier::opaque]
pub(crate) open spec fn plan_cells_match_stores(
    s: Seq<ChainStore>,
    cells: Seq<StoreCells>,
) -> bool {
    cells.len() == 0 || (cells.len() == s.len() && forall|e: int|
        0 <= e < cells.len() ==> (#[trigger] cells[e]).at.cells == s[e].size && (s[e].window is Some
            ==> cells[e].at.window is Some))
}

/// **The clients' queue is this session's**: it serves what the session admits, it is over this
/// emitter, and it takes the requests that name the opened row of the decode table, with values of
/// this rule's kinds under the numbers of this session's ledger. Every request that it let in names
/// that row (`asked_opened_rule`).
#[verifier::opaque]
pub(crate) open spec fn queue_right<O: OpList, R: StepRule<O>, W>(
    intake: SubmissionReceiver<W>,
    emit: Emitter<R::ReqState, W>,
    h: EngineHandle<O, R>,
    rule: RuleIx,
) -> bool {
    &&& intake.rule_index() == rule && intake.session() == emit.emitter_id()
    &&& intake.serves() == serves::<O, R>(terms_of(emit, h), rule)
    &&& intake.links() == R::links(h.rule().words()) && intake.ledger() == h.steps().ledger()
    &&& asked_opened_rule(emit.admitted(), rule)
}

/// **Every request that was admitted asked for the decode rule with the number `rule`**, so the
/// tokens that it got are those of the rule that it asked for. The queue takes no other request,
/// but the emitter alone knows only that its rule admits them, which says nothing of the number.
#[verifier::opaque]
pub(crate) open spec fn asked_opened_rule(
    asked: Map<ReqId, AdmissionRecord>,
    rule: RuleIx,
) -> bool {
    forall|q: ReqId| #[trigger] asked.contains_key(q) ==> asked[q].input.rule == rule
}

// ---------------------------------------------------------------- 4. The places in the clients'
// queues
/// **Each live request holds a place in its client's queue for each output that it waits for**
/// (`Readouts::waits`), and exactly as many while nothing stopped the session. There is no largest
/// number: a request may have as many outputs in flight as its queue has room for.
#[verifier::opaque]
pub(crate) open spec fn places_right<S, W>(
    emit: Emitter<S, W>,
    waits: Multiset<ReqId>,
    stopped: bool,
) -> bool {
    places_cover(emit, waits) && (!stopped ==> each_placed(emit, waits))
}

// ---------------------------------------------------------------- 5. Delivery
/// **The emitter is right for the run** (`Delivery::inv`): its own invariant, the rule's log, each
/// delivered step its own request's, every delivered output ran, and the outputs that requests may
/// go on from.
#[verifier::opaque]
pub(crate) open spec fn delivery_right<O: OpList, R: StepRule<O>, W>(
    out: Delivery<R::ReqState, W>,
    h: EngineHandle<O, R>,
    w: Served,
) -> bool {
    out.inv(&h.outputs(), &h.rule(), h.steps().schema(), w)
}

/// **Every registered request was admitted, or is a noted later run of one that was**: with the
/// input and the seed that admission fixed (`by_original_request`). No registered number is above
/// the next one, and the auxiliary inputs of a request are of it. `a`: the later runs; each is of
/// one request, which was admitted and registered and is no later run.
#[verifier::opaque]
pub(crate) open spec fn requests_admitted<O: OpList, R: StepRule<O>, W>(
    emit: Emitter<R::ReqState, W>,
    h: EngineHandle<O, R>,
    a: ResumedRuns,
) -> bool {
    &&& runs_apart(a) && forall|q: ReqId| #[trigger]
        later_of(a, q).len() > 0 ==> emit.admitted().contains_key(q)
            && h.steps().requests().reqs.contains_key(q) && !is_later(a, q)
    &&& reqs_admitted(by_original_request(emit.admitted(), a), h.steps().requests())
        && emit.next_id() >= h.steps().next_req() && reqs_aux_inputs_keyed(
        R::links(h.rule().words()),
        h.steps().requests(),
    )
}

/// **The clause stays when one more request is admitted** (`one_more_asked`): its number is not
/// that of a later run, since those numbers were all drawn before.
pub(in crate::execution_state) proof fn lemma_more_admitted(
    m: Map<ReqId, AdmissionRecord>,
    m2: Map<ReqId, AdmissionRecord>,
    a: ResumedRuns,
    next: u64,
    t: LineageLog,
    t2: LineageLog,
)
    requires
        runs_apart(a) && forall|q: ReqId| #[trigger] later_of(a, q).len() > 0 ==> m.contains_key(q),
        forall|q: ReqId, k: int|
            0 <= k < later_of(a, q).len() ==> (#[trigger] later_of(a, q)[k]).run.0 < next,
        one_more_asked(m, m2, next, t, t2) && reqs_admitted(by_original_request(m, a), t),
    ensures
        reqs_admitted(by_original_request(m2, a), t2),
{
    reveal(one_more_asked);
    reveal(reqs_admitted);
    reveal(is_later);
    lemma_by_runs_grows(m, m2, a);
    lemma_by_runs(m2, a);
    assert forall|q: ReqId| #[trigger] t2.reqs.contains_key(q) implies by_original_request(
        m2,
        a,
    ).contains_key(q) && by_original_request(m2, a)[q].input == t2.reqs[q].input
        && by_original_request(m2, a)[q].resolved_seed == t2.reqs[q].resolved_seed by {
        if t.reqs.contains_key(q) {
            assert(by_original_request(m, a).contains_key(q));
        } else {
            assert(!is_later(a, q));
        }
    }
}

/// **A later run asks for what its client's request asked for**, with the same seed: both entries
/// of the table state one input.
pub(in crate::execution_state) proof fn lemma_run_asked<O: OpList, R: StepRule<O>, W>(
    emit: Emitter<R::ReqState, W>,
    h: EngineHandle<O, R>,
    a: ResumedRuns,
    c: ReqId,
    k: int,
)
    requires
        requests_admitted(emit, h, a) && 0 <= k < later_of(a, c).len(),
    ensures
        ({
            let (t, p) = (h.steps().requests(), later_of(a, c)[k].run);
            t.reqs.contains_key(c) && (t.reqs.contains_key(p) ==> t.reqs[p].input == t.reqs[c].input
                && t.reqs[p].resolved_seed == t.reqs[c].resolved_seed)
        }),
{
    reveal(requests_admitted);
    reveal(reqs_admitted);
    lemma_by_runs(emit.admitted(), a);
}

/// **The table of the stitched run names admitted requests alone**, each with what admission fixed:
/// no later run is in it.
pub(in crate::execution_state) proof fn lemma_stitched_admitted<O: OpList, R: StepRule<O>, W>(
    emit: Emitter<R::ReqState, W>,
    h: EngineHandle<O, R>,
    a: ResumedRuns,
    w: Served,
    l: LinksV,
)
    requires
        requests_admitted(emit, h, a) && table_right(w, l, h.steps().requests()),
    ensures
        emit.invocations_only_admitted(stitched(w, l, a).m),
{
    let z = stitched(w, l, a);
    reveal(requests_admitted);
    reveal(reqs_admitted);
    lemma_by_runs(emit.admitted(), a);
    lemma_table_drawn(w, l, h.steps().requests());
    assert forall|q: ReqId| #[trigger] z.m.contains_key(q) implies emit.admitted().contains_key(q)
        && z.m[q].input == emit.admitted()[q].input && z.m[q].resolved_seed
        == emit.admitted()[q].resolved_seed by {
        lemma_stitched_row(w, l, a, q);
        assert(by_original_request(emit.admitted(), a).contains_key(q));
    }
    emit.lemma_records(z.m);
}

/// So the rule admits what each registered request asked for.
pub(in crate::execution_state) proof fn lemma_registered_admitted<O: OpList, R: StepRule<O>, W>(
    emit: Emitter<R::ReqState, W>,
    h: EngineHandle<O, R>,
    a: ResumedRuns,
    rule: R,
)
    requires
        requests_admitted(emit, h, a) && emit.inv(&rule),
    ensures
        forall|n: ReqId| #[trigger]
            h.steps().requests().reqs.contains_key(n) ==> rule.admits_ok(
                h.steps().requests().reqs[n].input,
            ),
        askers_admitted::<O, R>(rule, h.steps().requests()),
{
    reveal(requests_admitted);
    reveal(reqs_admitted);
    reveal(askers_admitted);
    reveal(is_later);
    emit.lemma_admits::<O, R>(&rule);
    lemma_by_runs(emit.admitted(), a);
    assert forall|n: ReqId| #[trigger]
        h.steps().requests().reqs.contains_key(n) implies rule.admits_ok(
        h.steps().requests().reqs[n].input,
    ) by {
        assert(by_original_request(emit.admitted(), a).contains_key(n));
        if is_later(a, n) {
            let (q, k) = choose|q: ReqId, k: int|
                0 <= k < later_of(a, q).len() && (#[trigger] later_of(a, q)[k]).run == n;
            assert(later_of(a, q).len() > 0);
        }
    }
}

/// **The numbers of the outputs delivered last**: `gave[q]` has, for each output that request `q`
/// may go on from, the number it came back under and its step. So a batched request that names a
/// delivered output is fed that one, or is refused. A number in it names no output that waits.
#[verifier::opaque]
pub(crate) open spec fn gave_right<O: OpList, R: StepRule<O>>(
    gave: Map<u64, Vec<(u64, usize)>>,
    reads: Readouts,
    h: EngineHandle<O, R>,
) -> bool {
    forall|q: u64, i: int|
        gave.contains_key(q) && 0 <= i < gave[q]@.len() ==> {
            let x = #[trigger] gave[q]@[i];
            &&& x.0 < reads.next_number() && reads.output(x.0) is None
            &&& h.outputs().of_step(ReqId(q), StepId(x.1 as nat)) is Some
        }
}

/// **Which step gave each request its first output**: `begun` is of requests that are served, and
/// `begun[q]` is the step that the request table has for `q`, so a note that is called first is of
/// that step, and a request has one. While nothing stopped the session, a request that is served
/// and has no entry has no first output step in a record yet, so the next one that may be first is.
/// A submission that failed half way is in the table and not here.
#[verifier::opaque]
pub(crate) open spec fn begun_right<S, W>(
    begun: Map<u64, usize>,
    table: RequestMap,
    emit: Emitter<S, W>,
    stopped: bool,
) -> bool {
    &&& forall|q: u64| #[trigger]
        begun.contains_key(q) ==> emit.request_is_served(ReqId(q)) && table.contains_key(ReqId(q))
            && table[ReqId(q)].first_out == begun[q]
    &&& !stopped ==> forall|q: ReqId| #[trigger]
        table.contains_key(q) && emit.request_is_served(q) ==> begun.contains_key(q.0)
}

// ---------------------------------------------------------------- 6. Requests
/// **What each step that ran took in is right** (`steps_right`): the input tokens, the request
/// table and the rule's other values; the run holds no value at a step that has not run. A record
/// that failed half way has run its steps too, so it holds after one.
///
/// And the table has each request whose first output step ran (`table_whole`): the rest is true of
/// a table that lost one.
///
/// Which token the engine fed at a step is not said here. For the steps that a rule committed, the
/// rule's own proof says it (`StepRule::lemma_committed_fed`); for any other step nothing claims
/// it.
#[verifier::opaque]
pub(crate) open spec fn requests_right<O: OpList, R: StepRule<O>>(
    s: Lineage,
    w: Served,
    rule: R,
) -> bool {
    let l = R::links(rule.words());
    steps_right(s, w, l, leaf_value_rules::<O, R>(rule)) && inputs_below(w.r) && table_whole(
        w,
        l,
        s.requests(),
    )
}

/// **Whatever a step learned was read, and is that very token** (`learned_was_read`): what it took
/// on the device is the output of the step before it, as the run wrote that down. Each has the form
/// of an input token.
#[verifier::opaque]
pub(crate) open spec fn learned_right(s: Lineage, w: Served, l: LinksV) -> bool {
    &&& learned_was_read(s, w.r, word_at(w.d, l, every_word()), w.r.emitted, w.sem.codecs)
    &&& forall|x: StepId| #[trigger]
        s.learned().contains(x) ==> (line(s.known_requests().steps, x).token matches Some(t)
            && formed_as_input(s.schema(), t))
}

// ---------------------------------------------------------------- 7. What each record was given
/// Record `x` was given the block `block`, checked for what `m` says: each part of the block is the
/// source of a host unit of the record.
// verus-lint: allow(bytes): the block is host bytes, as the host units take them
pub(crate) open spec fn block_sent(
    x: InvocationSubmission<'static>,
    m: InvocationCheckInputs,
    block: Seq<u8>,
) -> bool {
    block_checked(block, m) && inbox_given(x.frame, x.ws, m.parts, block)
}

/// What `written_right` reads of a session.
pub(crate) ghost struct Written<U> {
    /// The deployment's plans.
    pub(crate) raw: DeploymentData,
    /// The path's lists.
    pub(crate) lists: PathLists,
    /// The plans as they were opened.
    pub(crate) opened: Seq<PlanOpened<U>>,
    /// What each listed record is.
    pub(crate) kinds: Seq<SubmittedAs>,
    /// The block tables. Each has its noted updates, the token record that each update went before,
    /// and the first record of its runs.
    pub(crate) tables: Seq<TableNotes>,
    /// What the steps that ran took in.
    pub(crate) took: TookIn,
    /// The number of the first record that was not submitted whole.
    pub(crate) next: nat,
    /// What each record took of the cells, by its number.
    pub(crate) taken: Seq<InvocationCellUse>,
    /// The step graph, with every step that was linked.
    pub(crate) step_graph: StepGraph,
    /// The edge that a request's chain runs along.
    pub(crate) edge: EdgeId,
    /// The stores that the engine hands out along a chain, in the order of their block tables: the
    /// number of each and its units.
    pub(crate) chain: Seq<(int, int)>,
    /// Whether these are the words that the library's own stores gave for a record
    /// (`StoresWithHistories::gave`).
    pub(crate) gave: spec_fn(int, Seq<SpecUnitWords>) -> bool,
    /// Whether the session stopped.
    pub(crate) stopped: bool,
}

impl<U> Written<U> {
    /// The steps whose outputs the GPU held when record `k` started (`prev_in`).
    pub(crate) open spec fn kept_at(self, k: int) -> Seq<StepId> {
        prev_in(self.kinds, self.lists.2, self.opened, k)
    }
}

/// Record `s` in the form that `record_batched_requests` reads, which takes its names alone. No
/// unit of it is known here.
pub(crate) open spec fn bare(s: SubmittedInvocation) -> PlanInvocation {
    PlanInvocation {
        steps: s.steps,
        plan: s.plan,
        args: s.args,
        names: s.names,
        units: Seq::empty(),
    }
}

/// What the check of a record judged of the store of block table `e`: that store's pages of each
/// batched request, the batch, and where the store's tables lie.
// verus-lint: allow(no-new-open-spec): three lookups
pub(crate) open spec fn judged_at(m: InvocationCheckInputs, e: int) -> JudgedTables {
    JudgedTables { pages: m.pages[e], batch: m.batch->0, cells: m.cells[e].at }
}

/// The stores whose pages go along a chain, in the order of the block tables: the number of each
/// and its units.
// verus-lint: allow(no-new-open-spec): two lookups a store
pub(crate) open spec fn chain_of<O: OpList, R: StepRule<O>>(h: EngineHandle<O, R>) -> Seq<
    (int, int),
> {
    Seq::new(
        h.chain_stores().len(),
        |e: int| (h.chain_stores()[e].store.0 as int, h.chain_stores()[e].units as int),
    )
}

/// **The block of record `k` names the cells that the record took.** For every store of pages, its
/// batched requests are those that the step table has for the record, and each page that the block
/// was checked with for the store is the unit that the batched request's slices hold there. So no
/// batched request reads another request's page. This is said of every listed record, also of a
/// session that stopped: what a finished record read stays a claim. The chain of each batched
/// request ends at a linked step, so the chain stays when more steps are linked.
pub(crate) open spec fn cells_named<U>(x: Written<U>, m: InvocationCheckInputs, k: int) -> bool {
    m.cells.len() > 0 ==> {
        &&& k < x.taken.len() && x.taken[k].leaves && m.batch is Some
        &&& forall|s: int|
            0 <= s < x.taken[k].requests.len() && (#[trigger] x.taken[k].requests[s]).chain.len()
                > 0 ==> x.taken[k].requests[s].chain.last().0
                < x.step_graph.steps.len()
        // The record runs no step that a request of it had before.
        &&& forall|s: int, i: int|
            0 <= s < x.taken[k].requests.len() && 0 <= i < x.taken[k].requests[s].old
                ==> !x.lists.2[k].steps.contains(#[trigger] x.taken[k].requests[s].chain[i])
        &&& m.cells.len() == x.chain.len() && forall|e: int|
            0 <= e < x.chain.len() ==> record_batched_requests(
                x.step_graph,
                bare(x.lists.2[k]),
                PagedInvocation { tables: judged_at(m, e), taken: x.taken[k] },
                PagedRun {
                    records: Seq::empty(),
                    store: (#[trigger] x.chain[e]).0,
                    units: x.chain[e].1,
                    edge: x.edge,
                },
            )
    }
}

/// The number of outputs that the arguments of a record count, and the buffer part that they name,
/// or the unit of the value that the record computes.
pub(crate) open spec fn counted_as(kind: SubmittedAs) -> (int, u32) {
    match kind {
        SubmittedAs::Tokens(_) => (outputs_of(kind), 0),
        SubmittedAs::Values(b) => (0, value_at(b).1 as u32),
        SubmittedAs::OneRequest { buffer_part, .. } => (0, buffer_part),
        _ => (0, 0),
    }
}

/// **Record `k`, which runs batch tokens, runs one request or computes a value, was given a checked
/// block for what it is noted as**: the block was checked at the places of the record's own plan,
/// against the facts that the plan states at its entry, for the record's own arguments, steps,
/// names and batch, with the values that its steps took in and the cells that it took; and the
/// arguments count its batched requests and name its buffer part. For each block table that the
/// plan reads, the update of that table noted before the record left the pages that the block was
/// checked with; that is asked only of a record submitted whole, since the update of one that
/// failed half way is not noted.
#[verifier::opaque]
pub(crate) open spec fn record_written<U>(x: Written<U>, k: int) -> bool {
    let (s, kind) = (x.lists.2[k], x.kinds[k]);
    let po = x.opened[s.plan as int];
    &&& s.plan < x.opened.len() && po.spec_table_places().gives == !(kind is Values)
    &&& po.spec_params() matches Some(ps) && rows_counted(
        ps.names,
        s.args.ints,
        batched_requests_of_kind(kind),
        counted_as(kind).0,
        counted_as(kind).1,
    )
    &&& exists|m: InvocationCheckInputs, block: Seq<u8>| #[trigger] record_made(x, k, m, block)
}

/// **What an invocation finds, leaves and tells**: all that the statements about invocations ask of
/// its kind. A new kind of invocation is a new case of `record_effects`, and no statement changes.
pub(crate) ghost struct InvocationEffects {
    /// The batched requests that it runs, if it runs a batch.
    pub(crate) batch: Option<Batch>,
    /// The values that it finds in the units of the store of kept values, each with the step that
    /// left it there. Its batch tokens may read these.
    pub(crate) finds: Map<(nat, nat), StepId>,
    /// The value that it leaves: its kind and its unit.
    pub(crate) leaves: Option<(nat, nat)>,
    /// Whether the library's own stores give it their words. A record that computes a value has no
    /// entry in any of them.
    pub(crate) gets_store_words: bool,
    /// Whether a leaf of it may be carried from an earlier record.
    pub(crate) carries: bool,
}

/// The effects of each kind of record. This is the only place that lists the kinds. Each is listed
/// by its name, so a new kind has to state its effects.
pub(crate) open spec fn record_effects(kind: SubmittedAs) -> InvocationEffects {
    match kind {
        SubmittedAs::Tokens(b) => InvocationEffects {
            batch: Some(b),
            finds: b.held@,
            leaves: None,
            gets_store_words: true,
            carries: false,
        },
        SubmittedAs::Values(b) => InvocationEffects {
            batch: Some(b),
            finds: Map::empty(),
            leaves: Some(value_at(b)),
            gets_store_words: false,
            carries: false,
        },
        SubmittedAs::OneRequest { .. } => InvocationEffects {
            batch: None,
            finds: Map::empty(),
            leaves: None,
            gets_store_words: true,
            carries: true,
        },
        SubmittedAs::Load
        | SubmittedAs::Update
        | SubmittedAs::Proposes
        | SubmittedAs::Copies(_) => InvocationEffects {
            batch: None,
            finds: Map::empty(),
            leaves: None,
            gets_store_words: true,
            carries: false,
        },
    }
}

/// **A batch token whose entry in a block says that it reads a unit reads one in which its record
/// finds a value.** `tokens`: what the block was checked for.
pub(crate) open spec fn units_read(kind: SubmittedAs, tokens: Seq<TokenAuxiliaryInput>) -> bool {
    forall|i: int|
        0 <= i < tokens.len() ==> ((#[trigger] tokens[i]).unit matches Some(u) ==> record_effects(
            kind,
        ).finds.contains_key((u.0 as nat, u.1 as nat)))
}

/// **What `record_written` says of the block that record `k` was given**, checked for what `m`
/// says. It has a name of its own so that what is said of the record's feed table is said of the
/// same `m`.
// verus-lint: allow(bytes): the block is host bytes, as the host units take them
pub(crate) open spec fn record_made<U>(
    x: Written<U>,
    k: int,
    m: InvocationCheckInputs,
    block: Seq<u8>,
) -> bool {
    let (s, kind, tables) = (x.lists.2[k], x.kinds[k], x.tables);
    let effects = record_effects(kind);
    let po = x.opened[s.plan as int];
    let at = po.spec_table_places();
    &&& block_sent(x.lists.0[k], m, block)
    &&& m.parts == at.parts@ && m.cells == at.cells@ && m.picks == at.picks && m.feed == at.feed
        && m.every_step == at.every_step
    &&& m.requests_param == at.requests_param && m.picks_param == at.picks_param && m.aux_inputs
        == at.aux_inputs
    &&& units_read(
        kind,
        m.token_aux_inputs,
    )
    // The tables of the library's own stores are the plan's, and the words in them are those that
    // the stores told the record. A record of a plan without a table may touch no store.
    &&& m.recurrent_states == at.recurrent_states@ && (effects.gets_store_words ==> (x.gave)(
        k,
        m.words,
    ) || no_store(at.recurrent_states@))
    &&& ints_den(m.params) == s.args.ints && m.leaves.steps == s.steps && names_over(
        s.names,
        kind,
        m.leaves.names,
        x.kept_at(k),
    )
    &&& m.leaves.facts == po.spec_plan_entry_facts().facts() && m.leaves.graph
        == po.spec_plan_entry_facts().graph() && m.leaves.cx == po.spec_plan_entry_facts().cx()
    &&& m.leaves.load == StepId(0) && m.leaves.batch == batched_requests_of_kind(kind) && (
    m.carried.len() > 0
        ==> effects.carries)
    // The leaves were compared under the names of the batched requests alone: none of their keys is
    // of an output that the GPU holds.
    &&& m.leaves.names == m.leaves.batch.names(m.leaves.load)
    &&& m.batch
        == effects.batch
    // A record that leaves a value ran a plan that makes values of that kind
    // (`value_unit::makes_opened`).
    &&& effects.leaves matches Some(u) ==> (po.spec_computed_value_kind() matches Some(made) && made
        == u.0 && u.1 <= u32::MAX)
    &&& forall|id: ValueId| #[trigger]
        m.leaves.values.contains_key(id) ==> x.took.values.contains_key(id) && m.leaves.values[id]
            == Outcome::Ok(x.took.values[id])
    &&& cells_named(x, m, k)
    &&& k < x.next ==> forall|t: int| #[trigger]
        plan_reads_block_table(m, t) ==> 0 <= t < tables.len() && table_words_noted(
            tables[t].notes,
            k,
            record_page_lists(m, t),
        )
}

/// The update of one table that was noted before record `k` left the pages `pages` in it.
#[verifier::opaque]
pub(crate) open spec fn table_words_noted(
    notes: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    k: int,
    pages: LentLists<u32>,
) -> bool {
    exists|i: int|
        0 <= i < notes.0.len() && i < notes.1.len() && #[trigger] notes.1[i] == k && pages_there(
            notes.0[i].update.after,
            notes.0[i].update.width,
            pages,
        )
}

/// **The feed table of every record that has one was checked for the right two lists**: for each
/// token row the parent of its step on the feed edge of the session's schema `g`, and the steps
/// whose outputs the GPU held when the record started. And no step of a record whose plan has no
/// feed table has such a parent, so none takes its token ID in on the GPU.
#[verifier::opaque]
pub(crate) open spec fn feed_tables_checked<U>(x: Written<U>, g: StepSchema) -> bool {
    forall|k: int|
        0 <= k < x.kinds.len() && ((#[trigger] x.kinds[k]) is Tokens || x.kinds[k] is OneRequest)
            ==> feed_table_checked(x, g, k)
}

/// What `feed_tables_checked` says of record `k`, for the `m` and the block that `record_made`
/// holds of.
// verus-lint: allow(bytes): the block is host bytes, as the host units take them
pub(crate) open spec fn feed_table_valid_for_block<U>(
    x: Written<U>,
    g: StepSchema,
    k: int,
    m: InvocationCheckInputs,
    block: Seq<u8>,
) -> bool {
    record_made(x, k, m, block) && table_linked(
        x.step_graph,
        g,
        x.lists.2[k].steps,
        x.kept_at(k),
        m,
    )
}

/// What `feed_tables_checked` says of record `k`, for some `m` and block that `record_made` holds
/// of.
pub(crate) open spec fn feed_table_checked<U>(x: Written<U>, g: StepSchema, k: int) -> bool {
    exists|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
        feed_table_valid_for_block(x, g, k, m, block)
}

/// **Update `u` of a block table went out as the records from `first` on, before record `at`**: one
/// record for each run of words, in order. That each was given its run's words, for the inbox of
/// every GPU's copy of the table, is the path's to say (`update_given`).
#[verifier::opaque]
pub(crate) open spec fn update_written(
    kinds: Seq<SubmittedAs>,
    u: TableUpdate,
    first: nat,
    at: nat,
) -> bool {
    &&& 1 <= first && first + u.sent.len() <= at <= kinds.len()
    &&& forall|q: int| first <= q < first + u.sent.len() ==> (#[trigger] kinds[q]) is Update
}

/// Record `q` is one of the runs of noted update `i` of one table, and the token record of that
/// update is `k` or an earlier one.
pub(crate) open spec fn run_of_note(
    notes: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    i: int,
    q: int,
    k: int,
) -> bool {
    0 <= i < notes.0.len() && i < notes.1.len() && i < notes.2.len() && notes.1[i] <= k
        && notes.2[i] <= q < notes.2[i] + notes.0[i].update.sent.len()
}

/// Record `q` is one of the runs of a noted update of some table.
#[verifier::opaque]
pub(crate) open spec fn run_of_some(tables: Seq<TableNotes>, q: int, k: int) -> bool {
    exists|t: int, i: int| 0 <= t < tables.len() && #[trigger] run_of_note(tables[t].notes, i, q, k)
}

/// **Every noted update of one table went out**, from its own first record on: another table's runs
/// may stand between its last and the token record.
#[verifier::opaque]
pub(crate) open spec fn notes_written(
    kinds: Seq<SubmittedAs>,
    notes: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
) -> bool {
    &&& notes.0.len() == notes.1.len() && notes.0.len() == notes.2.len()
    &&& forall|i: int|
        0 <= i < notes.0.len() ==> update_written(
            kinds,
            (#[trigger] notes.0[i]).update,
            notes.2[i],
            notes.1[i],
        )
}

/// **No update of a block table went out without a note**: each one that stands before a record
/// submitted whole is a run of a noted update of some table. So what the notes say of the tables is
/// all that the GPUs were sent. An update whose token record never went out stands before no such
/// record.
#[verifier::opaque]
pub(crate) open spec fn updates_noted(
    kinds: Seq<SubmittedAs>,
    tables: Seq<TableNotes>,
    next: nat,
) -> bool {
    forall|q: int, k: int|
        0 <= q < k < next && k < kinds.len() && (#[trigger] kinds[q]) is Update && ((
        #[trigger] kinds[k]) is Tokens || kinds[k] is OneRequest) ==> run_of_some(tables, q, k)
}

/// **Every update on the list has its note**: also one with no record after it, of which
/// `updates_noted` says nothing. Else a session could go on after an update that no note has, and
/// the next token record would stand after it. True only while nothing stopped the session: of a
/// submission that failed half way the first updates may be on the list, whole, and none is noted.
#[verifier::opaque]
pub(crate) open spec fn all_noted(kinds: Seq<SubmittedAs>, tables: Seq<TableNotes>) -> bool {
    forall|q: int|
        0 <= q < kinds.len() && (#[trigger] kinds[q]) is Update ==> run_of_some(
            tables,
            q,
            kinds.len() as int,
        )
}

/// **Every listed record is tied to the bytes it was given**: what it is noted as, and what each
/// noted update of the block table is, cannot be another than what went out: the token IDs of batch
/// tokens, and the bytes of an auxiliary input of a request. A record that runs no request's step
/// took no cell.
#[verifier::opaque]
pub(crate) open spec fn written_right<U>(x: Written<U>) -> bool {
    let (n, tables) = (x.kinds.len(), x.tables);
    &&& n == x.lists.2.len() && x.lists.0.len() == x.lists.2.len()
    &&& forall|k: int|
        0 <= k < n && ((#[trigger] x.kinds[k]) is Tokens || x.kinds[k] is OneRequest
            || x.kinds[k] is Values) ==> record_written(x, k)
    &&& forall|k: int|
        0 <= k < n && k < x.taken.len() && ((#[trigger] x.kinds[k]) is Load || x.kinds[k] is Update
            || x.kinds[k] is Proposes || x.kinds[k] is Values) ==> x.taken[k].requests.len()
            == 0
        // The entry of a record that runs steps is not marked as a copy. So no step ran in a record
        // whose entry is marked (`RequestSlotPages::lemma_fills_own`).
    &&& forall|k: int|
        0 <= k < n && k < x.taken.len() && ((#[trigger] x.kinds[k]) is Tokens
            || x.kinds[k] is OneRequest) && x.taken[k].requests.len() > 0 ==> !x.taken[k].is_copy
    &&& forall|t: int|
        0 <= t < tables.len() ==> notes_written(x.kinds, (#[trigger] tables[t]).notes)
    &&& updates_noted(x.kinds, tables, x.next) && (!x.stopped ==> all_noted(x.kinds, tables))
}

/// **What verified startup checked of the plans**, once, for every record: where some plan reads
/// pages, each plan that runs a step of a request does; and a plan of one-request records sets the
/// buffer part at the parameter by which the facts of every plan name it. A plan's parameters are
/// of its own kind. Only a plan that copies names a page by its record's numbers.
///
/// On a deployment with page cells every step runs in a batch record (`SubmittedAs::Tokens`), one
/// request alone being a batch of one batched request. Records of one request
/// (`SubmittedAs::OneRequest`) are for deployments without page cells; the record check refuses
/// them otherwise.
#[verifier::opaque]
pub(crate) open spec fn plans_right<U>(raw: DeploymentData, opened: Seq<PlanOpened<U>>) -> bool {
    opened.len() == raw.plans@.len() && forall|p: int|
        0 <= p < opened.len() ==> {
            &&& pages_opened(raw, p, (#[trigger] opened[p]).spec_params()) && buffer_part_opened(
                raw,
                opened[p].spec_params(),
            )
            &&& opened[p].spec_params() matches Some(ps) ==> ps.kind
                == opened[p].spec_plan_invocation_kind()
            &&& opened[p].spec_table_places().gives == !(
            opened[p].spec_plan_invocation_kind() is TakesValue)
            &&& opened[p].spec_plan_invocation_kind() is Copies || names_no_number(raw, p)
        }
}

/// **A record that ran a step ran a plan that reads the pages**, if any plan does. So the plan
/// wrote into the cells that the record took what the step table says of them.
pub(crate) proof fn lemma_steps_read_pages<U>(x: Written<U>, k: int)
    requires
        plans_right(x.raw, x.opened) && written_right(x),
        0 <= k < x.kinds.len() && (x.kinds[k] is Tokens || x.kinds[k] is OneRequest),
        pool_read(x.raw),
    ensures
        reads_pages(x.raw, x.lists.2[k].plan as int),
{
    reveal(plans_right);
    reveal(written_right);
    assert(record_written(x, k));
    reveal(record_written);
    let po = x.opened[x.lists.2[k].plan as int];
    assert(pages_opened(x.raw, x.lists.2[k].plan as int, po.spec_params()));
}

/// **The arguments of a record of one request name its buffer part at the parameter that entry fact
/// `f` of plan `q` uses to find the buffer part**, whichever plan states the fact.
pub(crate) proof fn lemma_buffer_part_passed<U>(x: Written<U>, k: int, q: int, f: int)
    requires
        plans_right(x.raw, x.opened) && written_right(x),
        0 <= k < x.kinds.len() && x.kinds[k] is OneRequest,
        x.opened[x.lists.2[k].plan as int].spec_plan_invocation_kind() is TakesInput
            || x.opened[x.lists.2[k].plan as int].spec_plan_invocation_kind() is RunsStep,
        0 <= q < x.raw.plans@.len() && 0 <= f < x.raw.plans@[q].entry@.len() && in_a_part(
            x.raw.plans@[q].entry@[f],
        ),
    ensures
        param_is(
            x.lists.2[k].args.ints,
            buffer_part_param(x.raw.plans@[q].entry@[f]),
            x.kinds[k]->buffer_part as int,
        ),
{
    reveal(plans_right);
    reveal(written_right);
    assert(record_written(x, k));
    reveal(record_written);
    reveal(rows_counted);
    reveal(buffer_part_named);
    let po = x.opened[x.lists.2[k].plan as int];
    assert(buffer_part_opened(x.raw, po.spec_params()));
    assert(in_a_part(x.raw.plans@[q].entry@[f]));
}

// ---------------------------------------------------------------- 15. The auxiliary inputs of
// requests
/// **The units of the store of kept values are what the records on the list left there**: each
/// record of batch tokens was named with what they held when it started, and while the session runs
/// the lineage has what they hold after the last one. A record that failed stopped the session, so
/// nobody can name what it wrote.
#[verifier::opaque]
pub(crate) open spec fn values_right(
    steps: Lineage,
    kinds: Seq<SubmittedAs>,
    stopped: bool,
) -> bool {
    values_named(kinds) && (!stopped ==> steps.step_in_unit() == values_before(
        kinds,
        kinds.len() as int,
    ))
}

// ---------------------------------------------------------------- 8. The buffer parts
/// The use of a buffer part by record `k`, which was submitted as `kind`. The request of the use is
/// the one whose input the record reads.
pub(crate) open spec fn buffer_use(kind: SubmittedAs, t: LineageLog, k: int) -> Option<BufferUse> {
    match kind {
        SubmittedAs::OneRequest { last_step, buffer_part } => Some(
            BufferUse {
                buffer_part,
                req: line(t.steps, last_step.input.last()).req->0,
                record: k as u64,
                input_tokens: last_step.input.len() as u32,
                step: match last_step.last {
                    Some(s) => Some(s.0 as usize),
                    None => None,
                },
            },
        ),
        _ => None,
    }
}

/// The records of one request, in the form that the lemmas about buffer parts read.
pub(crate) open spec fn buffer_use_history(
    kinds: Seq<SubmittedAs>,
    t: LineageLog,
) -> BufferUseHistory {
    BufferUseHistory {
        uses: Seq::new(kinds.len(), |k: int| buffer_use(kinds[k], t, k)),
        last_steps: Seq::new(
            kinds.len(),
            |k: int|
                match kinds[k] {
                    SubmittedAs::OneRequest { last_step, .. } => last_step,
                    _ => OneRequestInvocation { input: Seq::empty(), last: None, back: None },
                },
        ),
        load_step: StepId(0),
    }
}

/// **What the buffer part of record `k` held when the record was submitted**: the whole input of
/// its request, and the output of the step that it goes on from. Every record of the request since
/// then reads that input.
pub(crate) open spec fn buffer_part_kept(w: BufferUseHistory, k: int) -> bool {
    exists|by: (int, int)|
        {
            &&& #[trigger] buffer_part_held(w, k, by)
            &&& forall|m: int|
                by.0 <= m <= k && (#[trigger] w.uses[m]) is Some && w.uses[m]->0.req
                    == w.uses[k]->0.req ==> w.last_steps[m].input == w.last_steps[k].input
        }
}

/// **Each record of one request reads the whole input of its request**: the last input step that it
/// reads is the last one that the request has. So two records of a request read the same input, and
/// a later link or admission changes neither.
#[verifier::opaque]
pub(crate) open spec fn inputs_whole(kinds: Seq<SubmittedAs>, t: LineageLog) -> bool {
    forall|k: int|
        0 <= k < kinds.len() ==> ((#[trigger] kinds[k]) matches SubmittedAs::OneRequest {
            last_step,
            ..
        } ==> {
            let q = line(t.steps, last_step.input.last()).req;
            &&& last_step.input.len() > 0 && last_step.input.last().0 < t.steps.len()
            &&& q is Some && t.reqs.contains_key(q->0) && t.reqs[q->0].last == Some(
                last_step.input.last(),
            )
        })
}

/// The number of the step that a record of one request runs fits in a machine word, so the use of
/// its buffer part has exactly that number.
pub(crate) open spec fn step_fits(kind: SubmittedAs) -> bool {
    kind matches SubmittedAs::OneRequest { last_step, .. } ==> (last_step.last matches Some(s)
        ==> s.0 <= usize::MAX)
}

/// **The buffer parts' table is right, and each use that it lists is a record's**: the records of
/// one request, and no other, each with its buffer part, its request and its step. Each reads the
/// whole input of its request. And each record that ran a step had its request's own input and last
/// output in its buffer part: said at the record, so it stays when another request gets the buffer
/// part later.
#[verifier::opaque]
pub(crate) open spec fn request_buffers_right(
    request_buffers: RequestBuffers,
    kinds: Seq<SubmittedAs>,
    t: LineageLog,
) -> bool {
    let w = buffer_use_history(kinds, t);
    &&& request_buffers.inv() && uses_listed(request_buffers.uses(), w.uses) && inputs_whole(
        kinds,
        t,
    )
    &&& forall|k: int|
        0 <= k < kinds.len() && ((#[trigger] w.uses[k]) matches Some(u) && u.step is Some)
            ==> buffer_part_kept(w, k)
    &&& forall|k: int| 0 <= k < kinds.len() ==> step_fits(#[trigger] kinds[k])
}

// ---------------------------------------------------------------- 9. What the records say
/// **What a record says is its plan's**: its arguments fit the plan, and each log entry passed the
/// record's check. That each entry is the plan's launch (`submitted_launches_ok`) is a conclusion,
/// from the path's lists: its text compares the words of a call with memory of the trace, and the
/// lists say it at every memory.
#[verifier::opaque]
pub(crate) open spec fn records_right(w: Served) -> bool {
    records_args_ok(w.d, w.r) && entries_checked(w.d, w.r)
}

/// **Each record is named as its batched requests are**, also one that failed half way: its
/// arguments, steps and names were fixed before its first call. `next`: how many records are on the
/// list.
#[verifier::opaque]
pub(crate) open spec fn names_right<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
    next: nat,
) -> bool {
    forall|k: nat|
        k < next ==> #[trigger] names_recorded(p, w.r, k) && kinds_opened_to(p, k)
            && batched_requests_end_right(p, w.r, k) && batched_requests_all_give(p, k)
            && batched_requests_rows_served(p, w.r, k)
}

/// `names_right` at one record.
pub(crate) proof fn lemma_names_right_at<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
    next: nat,
    k: nat,
)
    requires
        names_right(p, w, next) && k < next,
    ensures
        names_recorded(p, w.r, k) && kinds_opened_to(p, k) && batched_requests_end_right(p, w.r, k)
            && batched_requests_all_give(p, k) && batched_requests_rows_served(p, w.r, k),
{
    reveal(names_right);
}

// ---------------------------------------------------------------- 10. The host's memory
/// **Which part used which staging slot or outbox**, from the path's lists: an upload and a host
/// unit by the record's work list, a host read by its own entry.
pub(crate) open spec fn touch_of(l: PathLists) -> Touches {
    |e: EventRef|
        if exists|q: int, i: int| sent_item(l.0, q, i, e) {
            let (q, i) = choose|q: int, i: int| sent_item(l.0, q, i, e);
            item_touch(l.0[q], i)
        } else if exists|x: int| 0 <= x < l.1.len() && (#[trigger] l.1[x]).at == e {
            let x = choose|x: int| 0 <= x < l.1.len() && (#[trigger] l.1[x]).at == e;
            Some(Touch { range: l.1[x].src.addrs(), writes: false })
        } else {
            None
        }
}

/// The last use of each slot and outbox: one that `one_entry` holds of, if there is any.
pub(crate) open spec fn uses_of<B: Backend>(sides: Sides<B>, t: Touches) -> SlotUses {
    choose|u: SlotUses| one_entry(sides.logs(), t, u)
}

/// Every range that a use names lies on a host of `d`. There the bytes that an event writes are the
/// same at any memory, so the clause about slots cannot depend on the trace.
#[verifier::opaque]
pub(crate) open spec fn uses_on_host(d: Deployment, t: Touches) -> bool {
    forall|e: EventRef, a: Addr|
        (#[trigger] t(e)) is Some && #[trigger] t(e)->Some_0.range.contains(a) ==> is_host(
            d.devices,
            a.device,
        )
}

/// The bytes that event `e` of a record stores to when its unit starts from memory `m`.
pub(crate) open spec fn stores_from(d: Deployment, r: Run, e: EventRef, m: Mem) -> ISet<Addr> {
    views_write_bytes(m, r.invocations[e.step as int].args, event_of(d, r, e).writes)
}

/// **`slot_cover`, at every memory**: whatever a unit starts from, a logged event that stores into
/// a used range is a write of that very use. The other two parts of `slot_cover` read no memory.
#[verifier::opaque]
pub(crate) open spec fn covered_always(d: Deployment, r: Run, t: Touches) -> bool {
    &&& forall|x: DeviceId, n: int, e: EventRef, e2: EventRef, m: Mem|
        #![trigger logged(r.logs, x, n, e2), t(e), stores_from(d, r, e2, m)]
        logged(r.logs, x, n, e2) && t(e) is Some && !stores_from(d, r, e2, m).disjoint(
            t(e)->Some_0.range,
        ) ==> t(e2) is Some && t(e2)->Some_0.writes && t(e2)->Some_0.range == t(e)->Some_0.range
    &&& forall|x: DeviceId, n: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, x, n, e) && is_upload(d, r, e) && (#[trigger] t(e2)) is Some && !host_bytes(
            d,
            r,
            e,
        ).disjoint(t(e2)->Some_0.range) ==> t(e) is Some && !t(e)->Some_0.writes && t(
            e,
        )->Some_0.range == t(e2)->Some_0.range && staged_at(r, x, n)
    &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) ==> is_event(d, r, e) && (t(e) is Some ==> event_of(
            d,
            r,
            e,
        ).launches.len() > 0 && forall|y: DeviceId| #[trigger]
            parts(d, r, e).contains(y) <==> y == x)
}

/// The producer's `slot_cover`, from `covered_always`: the run's own memory is one of the memories.
pub(crate) proof fn lemma_slot_cover(d: Deployment, r: Run, t: Touches)
    requires
        covered_always(d, r, t),
    ensures
        slot_cover(d, r, t),
{
    reveal(covered_always);
    reveal(slot_cover);
    assert forall|x: DeviceId, n: int, e: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, x, n, e2) && (#[trigger] t(e)) is Some && !event_write_bytes(
            d,
            r,
            e2,
        ).disjoint(t(e)->Some_0.range) implies t(e2) is Some && t(e2)->Some_0.writes && t(
        e2,
    )->Some_0.range == t(e)->Some_0.range by {
        let m = r.invocations[e2.step as int].units[e2.unit as int].events[e2.local as int].m0;
        assert(stores_from(d, r, e2, m) =~= event_write_bytes(d, r, e2)) by {
            reveal(event_write_bytes);
        }
    }
}

/// **The slots' history**: which record's part used which staging slot or outbox, one entry for
/// each use, every host byte that a part writes or uploads under the use that names it. That an
/// earlier use is known to be over before the slot is written again (`slots_kept`) is a conclusion:
/// from these, and from what the path keeps of its slots (`slot_uses_knew_earlier`), by
/// `lemma_slots_kept_from`.
#[verifier::opaque]
pub(crate) open spec fn slots_right<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
) -> bool {
    &&& covered_always(w.d, w.r, p.uses.0) && staged_reads(w.d, w.r, p.uses.0)
    &&& one_entry(w.r.logs, p.uses.0, p.uses.1) && uses_on_host(w.d, p.uses.0)
    &&& host_parts_ordered(w.d, w.r)
}

/// **No record writes a byte that a host unit read as its source.** The producer's `sources_kept`
/// says it of the ops of a trace alone, so of a run without ops it says nothing.
#[verifier::opaque]
pub(crate) open spec fn sources_unwritten(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    exists|src: ISet<Addr>| #[trigger] all_sources_in(d, ran, src) && writes_miss(d, r, src)
}

/// **Each host unit's work fits the event that its log entry names, at any memory.** The producer's
/// `host_works_fit` says it of the ops of the trace, and an op names a plan of its own. That this
/// is its record's plan is for trust assumption `device-runs` to say (`device_trace_logged`), and
/// then this gives it (`lemma_host_works_fit`).
#[verifier::opaque]
pub(crate) open spec fn works_fit(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    forall|h: DeviceId, n: int, e: EventRef|
        is_host(d.devices, h) && #[trigger] logged(r.logs, h, n, e) && ran.contains_key((h, n))
            ==> e.step < r.invocations.len() && forall|m: Mem| #[trigger]
            work_fits(ran[(h, n)], event_of(d, r, e), r.invocations[e.step as int].args, m)
}

/// **The producer's `host_works_fit`**, from the session's clause and the trust assumption about
/// which ops ran. It uses no other trust assumption, so physical safety may rest on it.
pub(crate) proof fn lemma_host_works_fit(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
)
    requires
        works_fit(d, r, ran),
        device_trace_logged(d, r),
    ensures
        host_works_fit(d, r, ran),
{
    reveal(works_fit);
    reveal(host_works_fit);
    reveal(device_trace_logged);
    assert forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, n)) implies forall|m: Mem| #[trigger]
        work_fits(ran[(h, n)], op_event(d, r, i), op_args(r, i), m) by {
        let o = r.trace.ops[i];
        assert(o.step < r.invocations.len() && o.plan == r.invocations[o.step as int].plan);
        assert(op_event(d, r, i) == event_of(d, r, op_ref(o)));
    }
}

/// **What the host units did**: each one's work fits its event at any memory; one content for each
/// byte of a source, no slot over a source, no record writes one; and the run starts with the
/// opened weights and the load record.
#[verifier::opaque]
pub(crate) open spec fn sources_right<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
) -> bool {
    &&& names_honest(p.sides.ran()) && sources_apart(p.sides.ran()) && sources_unwritten(
        w.d,
        w.r,
        p.sides.ran(),
    )
    &&& works_fit(w.d, w.r, p.sides.ran()) && starts_with(w.r, p.links, p.loaded_weights)
}

} // verus!
