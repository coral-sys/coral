//! **What a submission shows of each clause**, after an Ok and after a failure that stopped the
//! session. One lemma covers both, since they differ only in how many of the records are on the
//! path's list.
//!
//! `submitted` says what the call did, in six parts, each in the words of the part's own contract:
//! the engine linked the batched requests (`sent_links`), the record check passed the block for
//! them (`sent_record`), the path put the records on its list (`sent_path`), the readouts and the
//! queues took note (`sent_notes`), the session set its own ghosts (`sent_ghosts`), and it noted
//! which requests begin to put out (`sent_begins`).
//!
//! **Which records there are.** On a deployment with page cells every step is a record of batch
//! tokens, and one request is a batch of one. A record of one request (`SubmittedAs::OneRequest`)
//! is for deployments without page cells. The record check refuses it on a plan that has them.
//!
//! | Lemma | Where | A false run that it refuses |
//! | --- | --- | --- |
//! | `lemma_submit_ground` | proved in `requests_sent` | a link gives the request of an older step another input |
//! | `lemma_submit_settled` | proved in `requests_sent` | the token record failed whole, and the table has its steps |
//! | `lemma_submit_run` | proved in `sent` | an older record gets other arguments when the next one goes out |
//! | `lemma_submit_grew` | proved in `sent` | a submission that failed takes an older record off the list |
//! | `lemma_submit_numbers` | proved in `sent` | a record went out and was not noted, and the session goes on |
//! | `lemma_submit_owed` | proved in `readouts_sent` | the outputs of two requests in one record are owed under each other's step |
//! | `lemma_submit_begun` | proved in `requests_sent` | two rounds of one request go on from its input in one record, and the second is called the first |
//! | `lemma_submit_engine` | proved in `sent` | the token record runs a step that was never linked |
//! | `lemma_submit_watermark` | proved in `sent` | the steps of the record on its way count as finished |
//! | `lemma_submit_caught_up` | proved in `sent` | a row was linked, the submission failed, and the session goes on |
//! | `lemma_submit_queue` | proved in `clients` | the client's limit changes with a submission |
//! | `lemma_submit_places` | proved in `clients` | an output is owed and its request holds no place |
//! | `lemma_submit_admitted` | proved in `clients` | a row is linked for a request that nobody admitted |
//! | `lemma_submit_gave` | proved in `sent` | an output that waits has the number of one delivered |
//! | `lemma_submit_written` | proved in `written` | the record goes out with a block that was checked for another batch |
//! | `lemma_submit_request_buffers` | proved in `request_buffers` | a one-request record is noted at another buffer part than it wrote |
//! | `lemma_submit_emitted` | proved in `readouts_sent` | an output written down of a record that was not collected |
//! | `lemma_submit_outputs` | proved in `readouts_noted` | a noted step is of another request than its line, or is called first and is not |
//! | `lemma_submit_delivery` | proved in `clients` | a delivered step leaves its request's own steps |
//! | `lemma_submit_records` | proved in `records_sent` | an upload whose staged bytes do not hold the entry fact |
//! | `lemma_submit_kind` | proved in `kind` | a batch row has the chain of the request in the row above it |
//! | `lemma_submit_names` | proved in `names_sent` | a batch row's key names a step of another row |
//! | `lemma_submit_sources` | proved in `host` | the record writes a byte that an earlier host unit read as its source |
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::copy_conflicts::requests_conflict_free;
#[cfg(verus_keep_ghost)]
use super::super::proved::feeds_kept::lemma_submit_feeds;
#[cfg(verus_keep_ghost)]
use super::super::proved::written::lemma_submit_written;
#[cfg(verus_keep_ghost)]
use super::super::proved::slots::lemma_slots_of_run;
#[cfg(verus_keep_ghost)]
use super::super::proved::sent::{
    lemma_submit_caught_up, lemma_submit_engine, lemma_submit_gave, lemma_submit_grew,
    lemma_submit_numbers, lemma_submit_run, lemma_submit_watermark,
};
#[cfg(verus_keep_ghost)]
use super::super::proved::request_buffers::lemma_submit_request_buffers;
#[cfg(verus_keep_ghost)]
use super::super::proved::own_stores::lemma_submit_own;
#[cfg(verus_keep_ghost)]
use super::super::proved::copies_kept::lemma_submit_copies;
#[cfg(verus_keep_ghost)]
use super::super::proved::kept_outputs::lemma_submit_kept;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::kept_before::left_by;
#[cfg(verus_keep_ghost)]
use super::super::proved::requests_sent::{
    lemma_submit_begun, lemma_submit_ground, lemma_submit_settled,
};
#[cfg(verus_keep_ghost)]
use super::super::proved::records_sent::lemma_submit_records;
#[cfg(verus_keep_ghost)]
use super::super::proved::readouts_sent::{lemma_submit_emitted, lemma_submit_owed};
#[cfg(verus_keep_ghost)]
use super::super::proved::readouts_noted::lemma_submit_outputs;
#[cfg(verus_keep_ghost)]
use super::super::proved::path::lemma_path_of_run;
#[cfg(verus_keep_ghost)]
use super::super::proved::names_sent::lemma_submit_names;
#[cfg(verus_keep_ghost)]
use super::super::proved::kind::lemma_submit_kind;
#[cfg(verus_keep_ghost)]
use super::super::submit::parts::stages_in_plan;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::served::rows_served;
#[cfg(verus_keep_ghost)]
use super::super::proved::host::lemma_submit_sources;
#[cfg(verus_keep_ghost)]
use super::super::proved::clients::{
    lemma_submit_admitted, lemma_submit_delivery, lemma_submit_places, lemma_submit_queue,
};
#[cfg(verus_keep_ghost)]
use super::super::has_run::lemma_has_run;
#[cfg(verus_keep_ghost)]
use super::super::proved::stitched_sent::{lemma_submit_later, lemma_submit_stitched};
use super::super::preempt::GhostResumptions;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::quiet::engine_and_pages_same;
use super::run::*;
use coral_runtime_execution::session::control::deliver::StepNote;
use coral_runtime_execution::session::control::rows::BatchedRequestSteps;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::{next_are, next_chain};
use coral_runtime_execution::session::control::{StepsToLink, OpList, StepHandle};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{last_step_of_link, runs_one};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::places::{each_placed, note_reqs, places_cover};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::{leaf_value_rules, values_mean};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::items::record_kind;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::batched_requests_in_step_graph;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::all_runs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::staged::{ends_staged, gives_as};
use coral_runtime_execution::session::path::calls::TokenInvocationTarget;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::{
    build_asks, build_gives, submit_asks, submit_gives,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    feeds::table_linked,
    previous_steps::carries_chain,
    step_across::{laid_across, Across},
    with_kept,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Names;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::table_kept;
use coral_runtime_execution::session::path::view::PathTables;
use coral_runtime_execution::session::path::PathFault;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::early::feed_checked;
use coral_runtime_execution::session::readouts::notes::{InFlight, OwedRead};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::notes::owed_reqs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::{is_first_out, table_next, table_whole};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{
    inputs_below, lemma_moved, lemma_settled, settled, steps_ground, values_meant, steps_right,
    took_next,
};
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::written::block::env_grows;
use coral_runtime_table_checks::frame_names::last_step::OneRequestInvocation;
use coral_runtime_table_checks::staged_facts::record_group::{CheckedStepInvocations, CheckedStep};
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::taken::cells_of;
use coral_runtime_session_tables::origins::InvocationCellUse;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::padded;
use coral_runtime_session_tables::lineage::{Lineage, LineageLog};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::plain_lines::lemma_linked_plain;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    first_out_ok, lemma_linking_teaches_none, line, linked_in_turn, new_steps, parents_known,
    record_below,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{run_extends, same_inputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::later_of;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::edge_chain;
use coral_spec::serving::request::ReqId;
use coral_spec::model::eval::{Env, Outcome};
use coral_spec::model::graph::{StageId, StepId};
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::all_vouched;
#[cfg(verus_keep_ghost)]
use super::told_rows::{asked_ahead, one_step_at_most};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a submission has in hand
/// **One submission**, as its call has it in hand when the path has answered.
pub(crate) ghost struct Sending<'t, O: OpList, R: StepRule<O>> {
    /// The links of its batched requests, in their order.
    pub(crate) links: Seq<StepsToLink<'t>>,
    /// The engine once they were linked, before a device was asked.
    pub(crate) linked: EngineHandle<O, R>,
    /// Which cells the record took.
    pub(crate) taken: InvocationCellUse,
    /// The steps that each link added.
    pub(crate) tokens: Ragged<StepHandle>,
    /// The batched requests as the record check reads them.
    pub(crate) g: CheckedStep<'t>,
    /// The block, checked for them, and the update of the block table that goes before it.
    pub(crate) c: CheckedStepInvocations,
    /// The plan, the steps and the names of the token record.
    pub(crate) at: TokenInvocationTarget,
    /// The table state before the submission and after it.
    pub(crate) tables: (PathTables, PathTables),
    /// The steps that give an output, in the order of the batched requests, each with the batch
    /// index of its batched request.
    pub(crate) notes: Seq<(StepNote, u32)>,
    /// The requests whose first output step the record runs, each with that step.
    pub(crate) begins: Map<u64, usize>,
    /// What the token record is, for its names.
    pub(crate) kind: SubmittedAs,
    /// What the path answered.
    pub(crate) r: Result<(), PathFault>,
}

impl<'t, O: OpList, R: StepRule<O>> Sending<'t, O, R> {
    /// How many records of the block table go before the token record.
    pub(crate) open spec fn updates(self) -> nat {
        all_runs(self.c.updates()).len()
    }
}

/// The steps `n0` to `n1 - 1`.
pub(crate) open spec fn steps_between(n0: nat, n1: nat) -> Seq<StepId> {
    Seq::new((n1 - n0) as nat, |i: int| StepId((n0 + i) as nat))
}

/// The leaf values that the steps that ran took in, in the form in which the record check compares
/// a list with them.
pub(crate) open spec fn took_env(t: TookIn) -> Env {
    IMap::new(|id: ValueId| t.values.contains_key(id), |id: ValueId| Outcome::Ok(t.values[id]))
}

/// **What the token record is, read off the links of its batched requests before they were made.**
/// The block is checked at that time, with the numbers that the new steps will get
/// (`BatchedRequestSteps`). A batched request with a chain belongs to one link, and has the chain
/// that the link will end. It emits only if the link was found to give an output, and it reads the
/// values that the units hold by the lineage. A record of one request runs its one link: the
/// input's steps, or one step that goes on from them.
pub(crate) open spec fn kind_matches_links(
    a: Lineage,
    links: Seq<StepsToLink>,
    kind: SubmittedAs,
) -> bool {
    match kind {
        SubmittedAs::Tokens(bt) => bt.wf() && bt.load@ == StepId(0) && bt.held@ == a.step_in_unit()
            && exists|at: spec_fn(int) -> (int, BatchedRequestSteps)| #[trigger]
            rows_ahead(a, links, bt, at),
        SubmittedAs::OneRequest { last_step, .. } => links.len() == 1 && last_step.wf(StepId(0))
            && last_step_matches_link(a, links[0], last_step),
        _ => false,
    }
}

/// What a record names that runs link `l` alone, as `single` finds it. The link takes in its
/// request's whole input, or it takes in nothing and goes on from the last step of that input.
/// `single::lemma_one_rows` opens the two names.
pub(crate) open spec fn last_step_matches_link(
    a: Lineage,
    l: StepsToLink,
    last_step: OneRequestInvocation,
) -> bool {
    runs_one(a, l) && last_step == last_step_of_link(a, l) && (last_step.last is Some
        ==> a.ends_in_output(l))
}

/// How many steps the first `i` links add.
pub(crate) open spec fn steps_added_below(a: Lineage, links: Seq<StepsToLink>, i: int) -> nat
    decreases i,
{
    if i <= 0 {
        0
    } else {
        steps_added_below(a, links, i - 1) + new_steps(a.schema(), links[i - 1])
    }
}

/// The last of the first `n` links that begins at new step `t` of the record or before it, counted
/// from the first step that the links add: with all the links, the one that gives the step.
pub(in crate::execution_state) closed spec fn link_at(
    a: Lineage,
    links: Seq<StepsToLink>,
    t: int,
    n: int,
) -> int
    decreases n,
{
    if n <= 1 || steps_added_below(a, links, n - 1) <= t {
        n - 1
    } else {
        link_at(a, links, t, n - 1)
    }
}

/// `link_at` finds link `i` for each step that it adds: the steps of two links do not overlap.
pub(in crate::execution_state) proof fn lemma_link_at(
    a: Lineage,
    links: Seq<StepsToLink>,
    i: int,
    t: int,
    n: int,
)
    requires
        0 <= i < n <= links.len(),
        steps_added_below(a, links, i) <= t < steps_added_below(a, links, i + 1),
    ensures
        link_at(a, links, t, n) == i,
    decreases n,
{
    if i < n - 1 {
        lemma_steps_added_grows(a, links, i + 1, n - 1);
        lemma_link_at(a, links, i, t, n - 1);
    }
}

/// More links add no fewer steps.
pub(in crate::execution_state) proof fn lemma_steps_added_grows(
    a: Lineage,
    links: Seq<StepsToLink>,
    i: int,
    k: int,
)
    requires
        0 <= i <= k,
    ensures
        steps_added_below(a, links, i) <= steps_added_below(a, links, k),
    decreases k - i,
{
    if i < k {
        lemma_steps_added_grows(a, links, i, k - 1);
    }
}

/// **The step before each of the `n` steps that the links will add**, on the edge between records:
/// the link's parent there, as the lineage `a` has it before the links are made. `None`: the rule
/// has one edge for that and for the request's chain, so the batch says it. Once the links are
/// made, the step graph says the same (`kind::lemma_across_linked`).
pub(in crate::execution_state) open(in crate::execution_state) spec fn across_told(
    a: Lineage,
    links: Seq<StepsToLink>,
    n: nat,
) -> Across {
    if carries_chain(a.schema()) {
        None
    } else {
        Some(
            Seq::new(
                n,
                |t: int|
                    a.fact_of(
                        links[link_at(a, links, t, links.len() as int)].parent(
                            a.schema().rule.across as int,
                        ),
                    ).step,
            ),
        )
    }
}

/// **The names that a record of kind `kind` goes out with**: `keys` has the names and the steps of
/// its batched requests, `links` are the links that its launch will add to the lineage of `was`.
pub(in crate::execution_state) open(in crate::execution_state) spec fn names_told<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    was: ExecutionState<'a, P, L, R, F, B, K, W>,
    links: Seq<StepsToLink>,
    kind: SubmittedAs,
    keys: InvocationKeys,
) -> Names {
    let across = across_told(was.handle.steps(), links, keys.steps().len());
    with_kept(kind, laid_across(kind, keys.names(), across), was.kept_now())
}

/// `at` says to which link each batched request with a chain belongs, and the numbers of its steps.
/// They follow those of the links before it (`writes::in_turn`), so two batched requests of one
/// step each cannot have each other's.
pub(crate) open spec fn rows_ahead(
    a: Lineage,
    links: Seq<StepsToLink>,
    bt: Batch,
    at: spec_fn(int) -> (int, BatchedRequestSteps),
) -> bool {
    forall|s: int|
        0 <= s < bt.requests@.len() && (#[trigger] bt.den()[s]).chain.len() > 0 ==> {
            let (i, r) = at(s);
            &&& 0 <= i < links.len() && r.first == a.step_graph().steps.len() + steps_added_below(
                a,
                links,
                i,
            ) && next_are(a, links[i], r.first as int, r) && bt.den()[s].chain == next_chain(
                a,
                links[i],
                r,
            )
            &&& bt.requests@[s].first == r.first && bt.requests@[s].count == r.count && gives_as(
                a,
                links[i],
                bt.requests@[s].gives,
            )
        }
}

/// Control: a batch is refused if a batched request in it has a chain that no link has with the
/// numbers that the link's steps get in their turn. Two batched requests with each other's step are
/// an example. A plan with no cache would not notice them by its cells.
proof fn lemma_crossed_rows_refused(a: Lineage, links: Seq<StepsToLink>, bt: Batch, s: int)
    requires
        0 <= s < bt.requests@.len() && bt.den()[s].chain.len() > 0,
        forall|i: int, r: BatchedRequestSteps|
            0 <= i < links.len() && r.first == a.step_graph().steps.len() + steps_added_below(
                a,
                links,
                i,
            ) ==> bt.den()[s].chain != #[trigger] next_chain(a, links[i], r),
    ensures
        !kind_matches_links(a, links, SubmittedAs::Tokens(bt)),
{
    if kind_matches_links(a, links, SubmittedAs::Tokens(bt)) {
        let at = choose|at: spec_fn(int) -> (int, BatchedRequestSteps)| #[trigger]
            rows_ahead(a, links, bt, at);
        assert(bt.den()[s].chain.len() > 0);
        let (i, r) = at(s);
        assert(bt.den()[s].chain == next_chain(a, links[i], r));
    }
}

/// **Step `x` was noted as the lineage has it.** It is called the request's first output only if it
/// is the oldest step that can be. Where a rule's first round follows the input, two rounds may go
/// on from the same input, and the request table has the older one.
pub(crate) open spec fn note_right(b: Lineage, l: LinksV, x: StepNote) -> bool {
    let (s, t) = (StepId(x.step as nat), b.requests());
    &&& s.0 < b.step_graph().steps.len() && b.step_graph().steps[s.0 as int].stage == StageId(
        x.stage as nat,
    )
    &&& parents_known(b.step_graph(), b.schema(), s, x.parents@)
    &&& line(t.steps, s).req == Some(x.req) && t.reqs.contains_key(x.req)
    &&& x.is_first_output ==> t.reqs[x.req].last is Some && is_first_out(
        t,
        b.step_graph(),
        l,
        x.req,
        t.reqs[x.req].last->0,
        s,
    )
    &&& match x.fed {
        Some(v) => line(t.steps, s).fed && line(t.steps, s).token == Some(v@),
        None => !line(t.steps, s).fed,
    }
}

/// The parents `ps` of a step that took in the last delivered token, as the client's request has
/// them. The step has one step before it, whichever edges lead there. In the client's request the
/// client's last step, `behind`, takes its place.
pub(crate) open spec fn parents_moved_to_client(ps: Seq<Option<usize>>, behind: usize) -> Seq<
    Option<usize>,
> {
    Seq::new(
        ps.len(),
        |k: int|
            if ps[k] is Some {
                Some(behind)
            } else {
                None
            },
    )
}

/// **Step `x` belongs to the later run `q`, and is noted as the client's request has it**: under
/// the client's number, and never as the first. If the run took in the last of the tokens that the
/// client was given, the step goes on from the step that gave that token (`GoesOn::behind`).
/// Otherwise it goes on from the step that it has.
#[verifier::opaque]
pub(crate) open spec fn later_note(
    b: Lineage,
    l: LinksV,
    r: GhostResumptions,
    q: ReqId,
    x: StepNote,
) -> bool {
    let (s, t, c) = (StepId(x.step as nat), b.requests(), r.whose[q.0]);
    let (delivered, at) = (
        later_of(r.later, ReqId(c)).last().before.len(),
        edge_chain(b.step_graph(), l.input_edge, s).len(),
    );
    &&& r.now.contains_key(c) && r.now[c].run == q.0 && t.reqs.contains_key(q)
    &&& s.0 < b.step_graph().steps.len() && b.step_graph().steps[s.0 as int].stage == StageId(
        x.stage as nat,
    )
    &&& x.req == ReqId(c) && !x.is_first_output && delivered < at
    &&& exists|ps: Seq<Option<usize>>| #[trigger]
        parents_known(b.step_graph(), b.schema(), s, ps) && x.parents@ == if at == delivered + 1 {
            parents_moved_to_client(ps, r.now[c].behind)
        } else {
            ps
        }
    &&& !line(t.steps, s).is_client() && match x.fed {
        Some(v) => line(t.steps, s).fed && line(t.steps, s).token == Some(v@),
        // Each step of a later run after its input takes in a token.
        None => false,
    }
}

/// **Step `x` was noted as its request's client has it**: by `later_note` for a step of a later
/// run, and by `note_right` for any other.
pub(crate) open spec fn client_note(
    b: Lineage,
    l: LinksV,
    r: GhostResumptions,
    x: StepNote,
) -> bool {
    line(b.requests().steps, StepId(x.step as nat)).req matches Some(q) && if r.whose.contains_key(
        q.0,
    ) {
        later_note(b, l, r, q, x)
    } else {
        note_right(b, l, x)
    }
}

/// The outputs that the token record owes, as they were noted.
pub(crate) open spec fn new_owed_outputs(record: nat, notes: Seq<(StepNote, u32)>) -> Seq<
    OwedRead,
> {
    notes.map(
        |i: int, x: (StepNote, u32)|
            OwedRead { record: record as u64, place: i as usize, batch_index: x.1, note: x.0 },
    )
}

// ---------------------------------------------------------------- What a submission did
/// **The engine linked the batched requests.** Each could be linked, and feeds nothing or an output
/// that is delivered or back. The steps are new ones at the end of the run, and the record's cells
/// were taken under its number. After that the engine changes only in whether the session stopped.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn sent_links<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> bool {
    let (h, l) = (t.old.handle, s.linked);
    &&& t.old.fault is None && s.links.len() > 0
    &&& forall|i: int|
        0 <= i < s.links.len() ==> h.available(#[trigger] s.links[i])
            && h.steps().inputs_continue_request(s.links[i]) && feed_checked(
            h,
            s.links[i],
            t.old.reads.ready(),
        )
    // No two batched requests take in the last input token of one request (`EngineHandle::resolve`
    // refuses it, `last_input_tokens_once`).
    &&& forall|i: int, j: int|
        0 <= i < j < s.links.len() && h.steps().completed_input_request(
            #[trigger] s.links[i],
        ) is Some ==> h.steps().completed_input_request(s.links[i])
            != h.steps().completed_input_request(#[trigger] s.links[j])
    &&& linked_in_turn(h.steps(), s.links, l.steps(), s.tokens)
    &&& l.inv() && l.same_except_records(h) && l.chain_stores()
        == h.chain_stores()
    // The record's entry is under its number, and the updates of the block table before it took
    // nothing (`EngineHandle::record_batched_requests`).
    &&& l.taken() == padded(
        h.taken(),
        (t.old.path.view().next + s.updates()) as int,
        cells_of(h.chain_stores()),
    ).push(s.taken)
        && !s.taken.is_copy
    // It takes no page that a copy in flight still brings, and writes none that such a copy still
    // names.
    &&& h.pages().apart_from(s.taken)
    &&& t.new.handle.inv() && engine_and_pages_same(l, t.new.handle) && t.new.handle.broken() == (
    s.r is Err)
    &&& t.new.policy == t.old.policy
}

/// The token record is on the path's list, whole or in part.
pub(in crate::execution_state) open spec fn on_list<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> bool {
    t.new.path.view().lists.2.len() == t.old.path.view().next + s.updates() + 1
}

/// **The record check passed the block for the linked batched requests**: they are what the token
/// record is noted as, its steps are the new ones, and what it has for the leaves is what the run
/// takes in.
///
/// It also says that the checked block is of the same batch and, once the token record is on the
/// list, that it names the cells that the engine's record took
/// (`EngineHandle::record_batched_requests`).
#[verifier::opaque]
pub(in crate::execution_state) open spec fn sent_record<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> bool {
    let (p, plan) = (t.old.path.view(), s.at.plan as int);
    &&& *s.g.places == p.opened.0.spec_plans()[plan].spec_table_places() && *s.g.leaves.opened
        == p.opened.0.spec_plans()[plan].spec_plan_entry_facts()
    &&& s.g.uploads.contracts@ == p.opened.1.raw.contracts@ && s.g.uploads.list@
        == p.opened.0.spec_plans()[plan].spec_uploads()
    &&& build_asks(p, s.g, plan) && build_gives((p, p), (s.tables.0, s.tables.0), s.g, Ok(s.c))
    &&& p.opened.0.spec_plans()[plan].spec_params() == Some(*s.g.params)
    &&& s.c.record().made().batch == match s.kind {
        SubmittedAs::Tokens(b) => Some(b),
        _ => None,
    }
    &&& match *s.g.keys {
        InvocationKeys::Tokens(b) => s.kind == SubmittedAs::Tokens(*b),
        InvocationKeys::Last(e) => s.kind == (SubmittedAs::OneRequest {
            last_step: e.den(),
            buffer_part: s.g.buffer_part,
        }),
    }
    &&& s.g.keys.load() == StepId(0) && record_kind(s.kind)
        == p.opened.0.spec_plans()[plan].spec_plan_invocation_kind()
    // The page lists of its batched requests have the numbers of the request slots' lists.
    &&& all_vouched(
        s.c.record().made().pages,
        t.old.handle.issuer(),
    )
    // It names its batched requests, and with them the outputs that the GPU holds. That list is as
    // it stood before the call, since no update of the block table writes an output. The step
    // before each of its steps is the one that its links have.
    &&& s.at.steps@.names == names_told(t.old, s.links, s.kind, *s.g.keys) && s.at.steps@.steps
        == s.g.keys.steps()
    // Its feed table was checked for that list and for the step graph's parents. If its plan has
    // none, no step of it has a parent on the feed edge.
    &&& table_linked(
        s.linked.steps().step_graph(),
        s.linked.steps().schema(),
        s.at.steps@.steps,
        t.old.kept_now(),
        s.c.record().made(),
    )
    // Without a kind of value it says nothing of one.
    &&& s.linked.steps().schema().values@.len() == 0 ==> s.c.record().made().token_aux_inputs.len()
        == 0
    &&& s.at.steps@.steps == steps_between(
        t.old.handle.steps().step_graph().steps.len(),
        s.linked.steps().step_graph().steps.len(),
    )
    &&& kind_matches_links(
        t.old.handle.steps(),
        s.links,
        s.kind,
    )
    // Each new step is of a stage that the plan serves.
    &&& p.opened.0.spec_plans()[plan].spec_plan_invocation_kind() is Tokens ==> stages_in_plan(
        p.opened.1.keys.plans@[plan].stages@,
        t.old.handle.steps(),
        s.links,
    )
    // Once the token record is on the list. If the submission failed before it, no new step ran and
    // nothing was given to the devices.
    &&& on_list(t, s) ==> env_grows(s.g.leaves.env@, took_env(t.new.took@)) && cells_named(
        t.new.written(),
        s.c.record().made(),
        (p.next + s.updates()) as int,
    )
}

/// **Each new step of the token record is of a stage that its plan serves** (`rows_served`), in the
/// step graph with the record's links made.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn kind_served<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> bool {
    s.kind matches SubmittedAs::Tokens(bt) ==> rows_served(
        t.old.path.view().opened.1.keys.plans@[s.at.plan as int].stages@,
        s.linked.steps().step_graph(),
        bt,
    )
}

/// **The path took the records**: `submit`'s own contract, and its invariant after either answer.
/// The table state before the call is the path's own field, which the view leaves out. Its words
/// are those that the last noted update left (`table_kept`).
#[verifier::opaque]
pub(in crate::execution_state) open spec fn sent_path<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> bool {
    let (p0, p1) = (t.old.path.view(), t.new.path.view());
    &&& submit_asks(p0, s.tables.0, s.c) && submit_gives((p0, p1), s.tables, s.c, s.at, s.r)
        && s.tables == (t.old.path.table(), t.new.path.table())
    &&& table_kept(s.tables.0, p0.sides.live(), p0.tables)
    &&& path_state(p1, t.new.path.startup().served().d()) && t.new.path.inv()
        && t.new.path.startup() == t.old.path.startup()
}

/// **The readouts and the queues took note.** If all records went out, there is an entry for each
/// record, and for the token record the steps that give an output. Each of these is of a request
/// that is served, with a place held for it (`Delivery::reserve` says no for a request that is
/// over). After a failure the readouts are the old ones, and places held for the outputs that will
/// not come stay held.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn sent_notes<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> bool {
    let (a, b, d, e) = (t.old.reads, t.new.reads, t.old.delivery, t.new.delivery);
    let new = new_owed_outputs(a.next_record() + s.updates(), s.notes);
    &&& readouts_holds(b)
    &&& b.collected() == a.collected() && b.ready() == a.ready() && b.emitted() == a.emitted()
        && b.next_number() == a.next_number()
    &&& forall|x: u64| #[trigger] b.output(x) == a.output(x)
    &&& if s.r is Ok {
        &&& flights_more(
            a.flights(),
            b.flights(),
            (t.old.ran(), t.new.ran()),
            s.updates(),
            s.at.plan,
            s.notes.len(),
        )
        // A plan that hands no output to the host owes none, whatever its batched requests say.
        &&& s.notes.len()
            == if t.old.path.view().opened.0.spec_plans()[s.at.plan as int].spec_plan_host_reads().len()
            > 0 {
            outputs_of(s.kind)
        } else {
            0
        }
        &&& forall|k: u64, n: nat| #[trigger]
            b.number_at_place(k, n) == a.number_at_place(
                k,
                n,
            )
        // The older notes stay, and the only new ones are of the steps that give an output.
        &&& forall|x: nat| #[trigger]
            b.notes().contains_key(x) == (a.notes().contains_key(x) || exists|i: int|
                0 <= i < s.notes.len() && (#[trigger] s.notes[i]).0.step == x)
        &&& forall|x: nat| a.notes().contains_key(x) ==> #[trigger] b.notes()[x] == a.notes()[x]
        &&& b.next_record() == a.next_record() + s.updates() + 1 && b.owed() == a.owed() + new
            && b.waits() == a.waits().add(owed_reqs(new))
        &&& forall|i: int|
            0 <= i < s.notes.len() ==> d.emitter().request_is_served((#[trigger] s.notes[i]).0.req)
                && client_note(s.linked.steps(), t.links(), t.old.resumptions(), s.notes[i].0)
                && output_of(s.kind, i, s.notes[i].0)
    } else {
        b == a
    }
    // The queues (`Delivery::reserve`, once an output).
    &&& e.inv(
        &t.old.handle.outputs(),
        &t.old.handle.rule(),
        t.old.handle.steps().schema(),
        t.old.stitched(t.w),
    )
    &&& e.history() == d.history() && e.emitter().admitted() == d.emitter().admitted()
        && e.emitter().next_id() == d.emitter().next_id()
    &&& e.emitter().extends(&d.emitter()) && e.emitter().emitter_id() == d.emitter().emitter_id()
        && e.emitter().limit() == d.emitter().limit()
    &&& forall|q: ReqId| #[trigger]
        e.emitter().request_is_served(q) == d.emitter().request_is_served(q)
    &&& forall|q: ReqId| #[trigger] e.emitter().end_of(q) == d.emitter().end_of(q)
    &&& forall|m: Multiset<ReqId>| #[trigger]
        places_cover(d.emitter(), m) ==> places_cover(e.emitter(), m)
    &&& s.r is Ok ==> forall|m: Multiset<ReqId>| #[trigger]
        each_placed(d.emitter(), m) ==> each_placed(e.emitter(), m.add(note_reqs(s.notes)))
}

/// The records in flight, with those of a submission. Each update of the block table runs no step
/// and owes nothing, and the token record runs all the new steps.
pub(crate) open spec fn flights_more(
    old: Seq<InFlight>,
    new: Seq<InFlight>,
    ran: (nat, nat),
    updates: nat,
    plan: usize,
    reads: nat,
) -> bool {
    &&& old.is_prefix_of(new) && new.len() == old.len() + updates + 1
    &&& forall|j: int|
        old.len() <= j < old.len() + updates ==> (#[trigger] new[j]).output_count == 0
            && new[j].plan is None && new[j].steps_through as nat == ran.0
    &&& new.last().output_count as nat == reads && new.last().plan == Some(plan)
        && new.last().steps_through as nat == ran.1
}

/// The record that is noted as `kind` gives the output of step `x` as its output `i`.
pub(crate) open spec fn output_of(kind: SubmittedAs, i: int, x: StepNote) -> bool {
    coral_runtime_execution::session::readouts::emit::output_place(kind, i, StepId(x.step as nat))
}

/// **The steps whose outputs the GPU keeps after the submission**: those of the token record, if it
/// is on the list and its plan writes the buffer, and otherwise the old ones. A record of one
/// request that writes the buffer leaves no list. After a failure the session has stopped. This
/// still says what stands in the field then, and no clause says that it is the old list.
pub(in crate::execution_state) open spec fn picks_after<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> Seq<StepId> {
    if on_list(t, s)
        && t.old.path.view().opened.0.spec_plans()[s.at.plan as int].spec_writes_kept_outputs() {
        left_by(s.kind)
    } else {
        t.old.last_picks.named()
    }
}

/// **The session's own ghosts, set after either answer**: the kinds of the records that are on the
/// list, the table and what the steps took in for the steps that the list runs (`settled`), the use
/// of the buffer part, and why the session stopped, if it did. The rest is as it was.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn sent_ghosts<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> bool {
    let (n, steps) = (t.new.ran(), s.linked.steps());
    let records = t.new.path.view().lists.2.len();
    let k = t.old.kinds@.len();
    &&& t.new.kinds@ == (t.old.kinds@ + Seq::new(s.updates(), |i: int| SubmittedAs::Update).push(
        s.kind,
    )).take(records as int) && t.new.copying == t.old.copying
    &&& t.new.table@ == table_next(
        t.w.m,
        record_below(steps.requests(), n),
        StepGraph { steps: steps.step_graph().steps.take(n as int), ..steps.step_graph() },
        t.links(),
    )
    &&& t.new.took@ == took_next(
        steps,
        t.w,
        t.links(),
        leaf_value_rules::<L::Ops, R>(t.old.handle.rule()),
        n,
    )
    &&& t.new.request_buffers.inv() && t.new.request_buffers.uses() == match buffer_use(
        s.kind,
        steps.requests(),
        (k + s.updates()) as int,
    ) {
        Some(u) if records == k + s.updates() + 1 => t.old.request_buffers.uses().push(u),
        _ => t.old.request_buffers.uses(),
    }
    &&& buffer_part_was_request_owned(t, s.kind, steps.requests())
    &&& t.new.last_picks.named() == picks_after(
        t,
        s,
    )
    // The library's own stores have the updates and the record.
    &&& library_stores_after_submission(
        t.old.own,
        t.new.own,
        s.updates(),
        (s.kind, s.at.plan as int, s.c.record().made().words),
        asked_ahead(t.old.handle.steps(), s.links, store_batch(s.kind)),
    ) && (t.new.own.recorded_actions().last() is Some ==> one_step_at_most(
        t.old.handle.steps(),
        store_batch(s.kind),
        t.old.own.keeps(s.at.plan as int),
    ))
    &&& own_followed(
        t.new.own,
        t.new.recurrent_states,
        s.linked.states_name(),
        s.linked.steps().step_graph().steps.len(),
    )
    // The record names no unit that a copy in flight holds.
    &&& t.new.own.recorded_actions().last() matches Some(x) ==> requests_conflict_free::<
        DriverListOf<L>,
    >(t.old.handle.pages(), x)
    &&& t.new.begun@ == if s.r is Ok {
        t.old.begun@.union_prefer_right(s.begins)
    } else {
        t.old.begun@
    }
    &&& t.new.fault is Some == (s.r is Err)
    &&& t.new.session_num == t.old.session_num && t.new.intake == t.old.intake && t.new.gave
        == t.old.gave && t.new.ends == t.old.ends && t.new.passes
        == t.old.passes
    // No request was preempted.
    &&& t.new.runs == t.old.runs
}

/// **The buffer part of a one-request record was the request's**, as the table of the buffer parts
/// had it. A record that goes on from a step finds there the request's whole input and the output
/// of that step (`RequestBuffers::place_of`). A record that takes the input in has a buffer part
/// that no other request needs (`RequestBuffers::place_for`).
pub(in crate::execution_state) open spec fn buffer_part_was_request_owned<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, kind: SubmittedAs, reqs: LineageLog) -> bool {
    kind matches SubmittedAs::OneRequest { last_step, buffer_part } ==> {
        let q = line(reqs.steps, last_step.input.last()).req->0;
        if last_step.last is Some {
            t.old.request_buffers.has_buffer_part(q, buffer_part)
                && t.old.request_buffers.assignment(buffer_part as int)->0.input_tokens
                == last_step.input.len() && (last_step.back matches Some(b)
                ==> t.old.request_buffers.assignment(buffer_part as int)->0.step == Some(
                b.0 as usize,
            ))
        } else {
            buffer_part < t.old.request_buffers.count() && forall|x: u32|
                t.old.request_buffers.has_buffer_part(q, x) ==> x == buffer_part
        }
    }
}

/// **What a submission did**, after an Ok and after a failure.
pub(in crate::execution_state) open spec fn submitted<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> bool {
    sent_links(t, s) && sent_record(t, s) && sent_path(t, s) && sent_notes(t, s) && sent_ghosts(
        t,
        s,
    ) && sent_begins(t, s)
}

/// **`begins` is right.** Each entry is of a served request that had none before, with the oldest
/// step that may be its first output. No such request is left out if a link of it ended there. The
/// notes do not say this, because a plan that hands no output to the host begins requests too.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn sent_begins<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> bool {
    let (b, l, emit) = (s.linked.steps(), t.links(), t.old.delivery.emitter());
    let reqs = b.requests().reqs;
    &&& forall|q: u64| #[trigger]
        s.begins.contains_key(q) ==> !t.old.begun@.contains_key(q) && emit.request_is_served(
            ReqId(q),
        ) && reqs.contains_key(ReqId(q)) && reqs[ReqId(q)].last is Some && is_first_out(
            b.requests(),
            b.step_graph(),
            l,
            ReqId(q),
            reqs[ReqId(q)].last->0,
            StepId(s.begins[q] as nat),
        )
    &&& forall|i: int|
        0 <= i < s.links.len() ==> (b.fact((#[trigger] s.tokens@[i]).last()) matches Some(f) && (
        f.step is Some && emit.request_is_served(f.req) && !t.old.begun@.contains_key(f.req.0)
            && b.requests().reqs[f.req].last is Some && first_out_ok(
            b.requests(),
            b.step_graph(),
            l,
            f.req,
            b.requests().reqs[f.req].last->0,
            f.step->0,
        ) ==> s.begins.contains_key(f.req.0)))
    &&& forall|i: int|
        0 <= i < s.notes.len() && (#[trigger] s.notes[i]).0.is_first_output
            ==> s.begins.contains_pair(s.notes[i].0.req.0, s.notes[i].0.step)
}

/// **The run goes on with the call**: the earlier steps, records, outputs and requests stay, under
/// the same deployment and the same meaning.
#[verifier::opaque]
pub(crate) open spec fn run_later(w: Served, w2: Served) -> bool {
    w2.d == w.d && w2.sem == w.sem && run_extends(w.r, w2.r) && requests_kept(w.m, w2.m)
}

/// What each step that ran took in is right after the call.
pub(in crate::execution_state) open spec fn took_in_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    steps_right(
        t.new.handle.steps(),
        t.w2,
        t.new.links(),
        leaf_value_rules::<L::Ops, R>(t.new.path.startup().step_rule()),
    ) && inputs_below(t.w2.r)
}

/// What the lemmas of `steps_took` ask of the lineage before the links and after them.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn linked_ground<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> bool {
    let (a, b, l, v) = (
        t.old.handle.steps(),
        s.linked.steps(),
        t.links(),
        leaf_value_rules::<L::Ops, R>(t.old.handle.rule()),
    );
    &&& t.new.handle.steps() == b && t.new.links() == l && t.new.path.startup().step_rule()
        == t.old.handle.rule()
    &&& a.inv() && b.inv() && a.step_graph().steps.is_prefix_of(b.step_graph().steps)
        && a.requests().steps.is_prefix_of(b.requests().steps)
    &&& reqs_later(a.requests(), b.requests()) && steps_ground(a.schema(), t.w.d, l)
        && steps_ground(b.schema(), t.w.d, l)
    &&& b.schema().input_form.codec is Int && values_mean(l, v, b.requests(), t.w.sem.codecs)
    &&& steps_right(a, t.w, l, v) && inputs_below(t.w.r) && t.w.r.step_graph.steps.len()
        == a.step_graph().steps.len() && t.w.r.step_graph.steps.len() <= t.new.ran()
        <= b.step_graph().steps.len()
}

// ---------------------------------------------------------------- The lemmas
// ---------------------------------------------------------------- The joins
/// **What each step that ran took in is right**, the new ones included. The lemmas of `steps_took`
/// show it, first for the links, which run nothing, and then for what the list runs after the call.
/// No request to which the run gave its first output is missing from the table.
pub(in crate::execution_state) proof fn lemma_submit_requests<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned(),
        submitted(t, s),
    ensures
        took_in_right(t),
        run_later(t.w, t.w2),
        table_whole(t.w2, t.new.links(), t.new.handle.steps().requests()),
{
    let (a, b, l, v) = (
        t.old.handle.steps(),
        s.linked.steps(),
        t.links(),
        leaf_value_rules::<L::Ops, R>(t.old.handle.rule()),
    );
    lemma_submit_ground::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_settled::<P, L, R, F, B, K, W>(t, s);
    reveal(linked_ground);
    lemma_moved(a, b, t.w, t.w, l, v);
    assert(values_meant(b, t.w, l, t.new.ran())) by {
        // The batched requests are linked, and none of their steps holds a value. Each step before
        // them ran.
        reveal(sent_links);
        lemma_linked_plain(a, s.links, b, s.tokens);
        a.lemma_lines();
        b.lemma_lines();
        reveal(values_meant);
    }
    lemma_settled(b, t.w, t.w2, l, v, t.new.ran());
    lemma_submit_run::<P, L, R, F, B, K, W>(t, s);
}

/// The clauses without a run, after a submission.
pub(in crate::execution_state) proof fn lemma_submit_state<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        t.new.state_holds(),
{
    lemma_submit_numbers::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_owed::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_begun::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_engine::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_watermark::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_queue::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_places::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_admitted::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_later::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_gave::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_written::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_feeds::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_kind::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_request_buffers::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_kept::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_own::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_copies::<P, L, R, F, B, K, W>(t, s);
    super::super::proved::values_kept::lemma_submit_values::<P, L, R, F, B, K, W>(t, s);
    if s.r is Ok {
        lemma_submit_caught_up::<P, L, R, F, B, K, W>(t, s);
    }
    // The session keeps its number, and the engine its name.

    lemma_submit_grew::<P, L, R, F, B, K, W>(t, s);
    assert(pass_positions_by_passes(t.new.handle, t.new.kinds@)) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
        reveal(sent_links);
        super::super::proved::pass_names::lemma_names_stay(t.old.handle, s.linked);
        super::super::proved::pass_names::lemma_names_same(s.linked, t.new.handle);
        super::super::proved::pass_names::lemma_names_twice(t.old.handle, s.linked, t.new.handle);
        super::super::proved::pass_names::lemma_rows_go_on(
            (t.old.handle, t.new.handle),
            (t.old.kinds@, t.new.kinds@),
            None,
        );
    }
    reveal(sent_path);
    reveal(sent_notes);
    reveal(sent_ghosts);
    assert(passes_right(
        t.new.passes@,
        t.new.path.view().lists.2,
        t.new.path.startup().served().raw(),
    )) by {
        reveal(ExecutionState::state_holds);
        coral_runtime_execution::session::path::calls::given::lemma_later_parts(
            t.old.path.view(),
            t.new.path.view(),
        );
        lemma_passes_later(
            t.old.passes@,
            t.old.path.view().lists.2,
            t.new.path.view().lists.2,
            t.old.path.startup().served().raw(),
        );
    }
    assert(tables_vouched(t.new.path.table(), t.new.handle.issuer())) by {
        reveal(ExecutionState::state_holds);
        reveal(tables_vouched);
        reveal(sent_links);
        reveal(sent_record);
        let id = t.old.handle.issuer();
        coral_runtime_execution::session::path::calls::given::lemma_submit_vouched(
            (t.old.path.view(), t.new.path.view()),
            s.tables,
            s.c,
            s.at,
            s.r,
            id,
        );
    }
    reveal(ExecutionState::state_holds);
}

/// The clauses of one run of the state after a submission.
pub(in crate::execution_state) proof fn lemma_submit_held<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned(),
        submitted(t, s),
        t.new.state_holds(),
    ensures
        t.new.run_holds(t.w2),
{
    let (new, w2) = (t.new, t.w2);
    let (p, d) = (new.path.view(), new.path.startup().served().d());
    assert(path_state(p, d) && w2.d == d && is_run_of_path(p, w2.d, w2.r)) by {
        reveal(ExecutionState::state_holds);
        reveal(ExecutionState::is_run);
    }
    lemma_path_of_run::<B, K>(p, w2.d, w2.r);
    lemma_submit_requests::<P, L, R, F, B, K, W>(t, s);
    assert(requests_right(new.handle.steps(), w2, new.path.startup().step_rule())) by {
        reveal(requests_right);
    }
    lemma_submit_admitted::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_stitched::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_written::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_emitted::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_outputs::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_delivery::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_records::<P, L, R, F, B, K, W>(t, s);
    super::super::proved::records_upload::past::lemma_submit_kept::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_kind::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_names::<P, L, R, F, B, K, W>(t, s);
    lemma_slots_of_run::<P, L, R, F, B, K, W>(t.new, t.w2);
    lemma_submit_sources::<P, L, R, F, B, K, W>(t, s);
    assert(learned_right(new.handle.steps(), w2, new.links())) by {
        assert(new.links() == t.old.links()) by {
            reveal(sent_path);
        }
        reveal(sent_links);
        lemma_linking_teaches_none(t.old.handle.steps(), s.links, s.linked.steps(), s.tokens);
        super::super::proved::learned_kept::lemma_learned_grown(t);
    }
    reveal(ExecutionState::run_holds);
}

/// What `submitted` says does not depend on the run of the state after the call.
proof fn lemma_submitted_same<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, w2: Served)
    requires
        submitted(t, s),
    ensures
        submitted(SessionTransition { w2, ..t }, s),
{
    let t2 = SessionTransition { w2, ..t };
    assert(sent_links(t2, s)) by {
        reveal(sent_links);
    }
    assert(sent_record(t2, s)) by {
        reveal(sent_record);
    }
    assert(sent_path(t2, s)) by {
        reveal(sent_path);
    }
    assert(sent_notes(t2, s)) by {
        reveal(sent_notes);
    }
    assert(sent_ghosts(t2, s)) by {
        reveal(sent_ghosts);
    }
    assert(sent_begins(t2, s)) by {
        reveal(sent_begins);
    }
}

/// **A submission keeps the invariant**, whatever the devices answered: the proof of `submit_plan`
/// calls it once, after the path's answer.
pub(in crate::execution_state) proof fn lemma_submit_holds<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        t.new.holds(),
        t.new.grew(&t.old),
{
    lemma_submit_grew::<P, L, R, F, B, K, W>(t, s);
    lemma_submit_state::<P, L, R, F, B, K, W>(t, s);
    lemma_has_run(t.new);
    let w2 = choose|w2: Served| #[trigger] t.new.is_run(w2);
    lemma_submitted_same(t, s, w2);
    lemma_submit_held::<P, L, R, F, B, K, W>(SessionTransition { w2, ..t }, s);
    lemma_holds_from_one::<P, L, R, F, B, K, W>(t.new, w2);
}

} // verus!
