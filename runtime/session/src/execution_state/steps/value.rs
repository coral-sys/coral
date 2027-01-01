//! **What a record that computes values shows of each clause** (`values_out`). It runs one step,
//! which belongs to no request. So like a pass it takes no page and no state, owes nobody an output
//! and touches no store of the library's own kinds. Like a token record's, its step is a new one of
//! the run. It changes only one thing for others: which step's value each unit holds
//! (`names::values_before`).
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
use super::submit::{run_later, took_in_right};
#[cfg(verus_keep_ghost)]
use super::super::has_run::lemma_has_run;
#[cfg(verus_keep_ghost)]
use super::super::proved::slots::lemma_slots_of_run;
#[cfg(verus_keep_ghost)]
use super::super::proved::path::lemma_path_of_run;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::quiet::engine_same;
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::submit::took_env;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::leaf_value_rules;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{items::record_kind, value_at, is_value_record};
use coral_runtime_execution::session::path::calls::TokenInvocationTarget;
use coral_runtime_table_checks::staged_facts::record_group::CheckedStepInvocations;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    calls::{build_asks, build_gives, submit_asks, submit_gives, InvocationSteps},
};
use coral_runtime_execution::session::path::{view::PathTables, PathFault};
use coral_runtime_execution::session::readouts::notes::InFlight;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::took_next;
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::written::block::env_grows;
use coral_runtime_table_checks::staged_facts::{record_group::CheckedStep, record_keys::InvocationKeys};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{record_below, Lineage};
use coral_runtime_session_tables::lineage::requests::HeldValue;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::table_next;
use coral_spec::model::graph::{StepGraph, StepId};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::CellContents;
use vstd::prelude::*;

verus! {

/// A record that computes values, as its call has it in hand when the path has answered.
pub(crate) ghost struct ValuesSent {
    /// Its plan.
    pub(crate) plan: usize,
    /// Its batch: one entry, which runs one step.
    pub(crate) batch: Batch,
    /// The value that the step holds.
    pub(crate) value: HeldValue,
    /// The unit in which the step leaves the value: the record's own number for it
    /// (`CheckedStep::buffer_part`).
    pub(crate) unit: nat,
    /// What its block was judged for.
    pub(crate) g: CheckedStep<'static>,
    /// The checked block.
    pub(crate) c: CheckedStepInvocations,
    /// How many steps the run had before it.
    pub(crate) ran: u64,
    /// The table state before the call and after it.
    pub(crate) tables: (PathTables, PathTables),
    /// What the path answered.
    pub(crate) r: Result<(), PathFault>,
}

impl ValuesSent {
    /// What the record is noted as.
    pub(crate) open spec fn kind(self) -> SubmittedAs {
        SubmittedAs::Values(self.batch)
    }

    /// Its plan and its steps, as the path has them.
    pub(crate) open spec fn at(self) -> TokenInvocationTarget {
        TokenInvocationTarget {
            plan: self.plan,
            steps: Ghost(
                InvocationSteps { steps: self.g.keys.steps(), names: self.g.keys.names() },
            ),
        }
    }
}

/// The batch is the new step alone, and says that this step leaves its value in the unit that the
/// record writes.
#[verifier::opaque]
pub(crate) open spec fn row_of_value(bt: Batch, v: HeldValue, unit: nat, n0: nat) -> bool {
    &&& bt.wf() && bt.load@ == StepId(0) && is_value_record(bt) && bt.requests@.len() == 1
        && bt.den()[0].first == n0
    &&& bt.steps() == seq![StepId(n0)] && value_at(bt) == (v.kind, unit)
}

/// **Its block was judged** at the plan's own places, for this batch, for the bytes of this value
/// and for its unit. It was built with no pages, so the plan reads no block table, and no update of
/// one goes out before the record. The step makes a value and reads none. The value is of one of
/// the rule's kinds, which is the one that the plan makes, and its bytes have a meaning.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn values_judged<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(old: ExecutionState<'a, P, L, R, F, B, K, W>, s: ValuesSent) -> bool {
    let p = old.path.view();
    let po = p.opened.0.spec_plans()[s.plan as int];
    &&& s.plan < p.opened.0.spec_plans().len() && po.spec_plan_invocation_kind() is TakesValue
        && record_kind(s.kind()) == po.spec_plan_invocation_kind()
    &&& (po.spec_computed_value_kind() matches Some(k) && k == s.value.kind)
    &&& *s.g.places == po.spec_table_places() && *s.g.leaves.opened == po.spec_plan_entry_facts()
        && po.spec_params() == Some(*s.g.params)
    &&& s.g.uploads.contracts@ == p.opened.1.raw.contracts@ && s.g.uploads.list@
        == po.spec_uploads()
    &&& s.g.pages@.len() == 0 && s.g.aux_inputs@.len() == 0 && s.value.kind
        < old.links().aux_input_kinds.len() && s.value.data.meaning(
        old.path.startup().served().pe().codecs,
    ) is Some
    &&& s.value.data.shape == old.links().aux_input_kinds[s.value.kind as int].shape
    &&& build_asks(p, s.g, s.plan as int) && build_gives(
        (p, p),
        (s.tables.0, s.tables.0),
        s.g,
        Ok(s.c),
    )
    &&& *s.g.keys == InvocationKeys::Tokens(&s.batch) && s.c.record().made().batch == Some(s.batch)
    &&& row_of_value(s.batch, s.value, s.unit, old.handle.steps().step_graph().steps.len())
        && s.g.buffer_part == s.unit
}

/// It is on the path's list, whole or in part.
pub(in crate::execution_state) open spec fn values_listed<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    t.new.path.view().lists.2.len() == t.old.path.view().lists.2.len() + 1
}

/// **What a record of values did**, after an Ok and after a failure. The path took it. The run has
/// its step, linked to the load step alone. The step's leaf holds the bytes that its number names.
/// The session noted what the record is, and nobody waits for an output of it.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn values_out<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent) -> bool {
    let (p0, p1) = (t.old.path.view(), t.new.path.view());
    let (a, b, n) = (t.old.reads, t.new.reads, t.new.ran());
    &&& t.old.fault is None && t.new.fault is Some == (s.r is Err) && values_judged(
        t.old,
        s,
    )
    // The path.
    &&& submit_asks(p0, s.tables.0, s.c) && submit_gives((p0, p1), s.tables, s.c, s.at(), s.r)
        && s.tables == (t.old.path.table(), t.new.path.table())
    &&& path_state(p1, t.new.path.startup().served().d()) && t.new.path.inv()
        && t.new.path.startup() == t.old.path.startup()
    &&& t.new == (ExecutionState {
        path: t.new.path,
        reads: b,
        handle: t.new.handle,
        own: t.new.own,
        kinds: t.new.kinds,
        table: t.new.table,
        took: t.new.took,
        fault: t.new.fault,
        ..t.old
    })
    // The engine.
    &&& t.new.handle.inv() && t.new.handle.broken() == (s.r is Err) && t.new.handle.name()
        == t.old.handle.name() && t.new.handle.rule() == t.old.handle.rule()
    &&& t.new.handle.outputs() == t.old.handle.outputs() && t.new.handle.pages()
        == t.old.handle.pages() && t.new.handle.chain_stores() == t.old.handle.chain_stores()
    &&& t.new.handle.issuer() == t.old.handle.issuer() && t.new.handle.taken()
        == t.old.handle.taken() && t.new.handle.states_name() == t.old.handle.states_name()
    &&& t.new.handle.steps().value_linked(
        t.old.handle.steps(),
        s.value,
        s.unit,
    )
    // The ghosts.
    &&& t.new.kinds@ == if values_listed(t) {
        t.old.kinds@.push(s.kind())
    } else {
        t.old.kinds@
    }
    &&& t.new.table@ == table_next(
        t.w.m,
        record_below(t.new.handle.steps().requests(), n),
        StepGraph {
            steps: t.new.handle.steps().step_graph().steps.take(n as int),
            ..t.new.handle.steps().step_graph()
        },
        t.links(),
    )
    &&& t.new.took@ == took_next(
        t.new.handle.steps(),
        t.w,
        t.links(),
        leaf_value_rules::<L::Ops, R>(t.old.handle.rule()),
        n,
    )
    &&& values_listed(t) ==> env_grows(
        s.g.leaves.env@,
        took_env(t.new.took@),
    )
    // The library's own stores: one entry, which is empty.
    &&& (t.old.own.right() ==> t.new.own.right()) && t.new.own.plans() == t.old.own.plans()
        && t.new.own.drivers() == t.old.own.drivers()
    &&& forall|x: CellContents| #[trigger] t.old.own.follows(x) ==> t.new.own.follows(x)
    &&& t.new.own.recorded_actions() == t.old.own.recorded_actions().push(
        None,
    )
    // Its entry among the records in flight. After a failure the readouts are the old ones.
    &&& readouts_holds(b) && if s.r is Ok {
        &&& b.flights() == a.flights().push(
            InFlight { output_count: 0, plan: Some(s.plan), steps_through: s.ran },
        ) && s.ran as nat == t.old.ran() + 1 && b.next_record() == a.next_record() + 1
        &&& b.owed() == a.owed() && b.waits() == a.waits() && b.notes() == a.notes()
            && b.collected() == a.collected() && b.ready() == a.ready()
        &&& b.emitted() == a.emitted() && b.next_number() == a.next_number()
        &&& forall|x: u64| #[trigger] b.output(x) == a.output(x)
        &&& forall|x: u64| #[trigger] b.given(x) == a.given(x)
        &&& forall|k: u64, n: nat| #[trigger] b.number_at_place(k, n) == a.number_at_place(k, n)
    } else {
        b == a
    }
}

/// The readouts count the records of the path's list, and owe what they owed.
proof fn lemma_values_numbers<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        numbers_right(t.new.reads, t.new.path.view(), t.new.fault is Some) && places_named(
            t.new.reads,
        ) && notes_ran(t.new.reads, t.new.ran()),
        owed_right(
            t.new.reads,
            t.new.kinds@,
            t.new.path.view().lists.2,
            t.new.path.view().opened.0.spec_plans(),
        ),
{
    super::super::proved::value_sent::lemma_value_numbers(t, s);
}

/// The engine and its policy, which steps and pages it has, and that the step that the record runs
/// is the run's last.
proof fn lemma_values_engine<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        engine_right(
            t.new.handle,
            t.new.policy,
            t.new.path.startup().step_rule(),
            t.new.path.startup().opened_from().row_shape,
            t.new.ran(),
        ),
        watermark_right(t.new.handle, t.new.reads.collected(), t.new.fault is Some),
        t.new.fault is None ==> caught_up(t.new.handle, t.new.ran(), t.new.path.view().next),
        stores_right(
            t.new.handle,
            t.new.path.view().stores,
            t.new.path.view().opened.0.spec_plans(),
        ) && tables_vouched(t.new.path.table(), t.new.handle.issuer()),
{
    super::super::proved::value_engine::lemma_value_engine(t, s);
}

/// The clients' queue, the places in it, and the requests: no request came, and the table has the
/// same ones.
proof fn lemma_values_queue<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        queue_right(
            t.new.intake,
            t.new.delivery.emitter(),
            t.new.handle,
            t.new.path.startup().spec_rule_index(),
        ),
        places_right(t.new.delivery.emitter(), t.new.reads.waits(), t.new.fault is Some)
            && ends_right(t.new.ends@, t.new.delivery.emitter(), t.new.reads.waits()),
        requests_admitted(t.new.delivery.emitter(), t.new.handle, t.new.later()) && gave_right(
            t.new.gave@,
            t.new.reads,
            t.new.handle,
        ),
        begun_right(t.new.begun@, t.new.table@, t.new.delivery.emitter(), t.new.fault is Some),
{
    super::super::proved::value_queue::lemma_value_queue(t, s);
}

/// What each record was given: the new one a block that was judged for its batch, its bytes and its
/// unit.
proof fn lemma_values_written<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        written_right(t.new.written()),
{
    super::super::proved::value_written::lemma_value_written(t, s);
}

/// What the blocks say of kept outputs and of values: the older records have the steps and the
/// units that they had.
proof fn lemma_values_feeds<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        feed_tables_checked(t.new.written(), t.new.handle.steps().schema()),
{
    super::super::proved::value_feeds::lemma_value_feeds(t, s);
}

/// The buffer parts, the kept outputs and the library's own stores: the record touches none of
/// them.
proof fn lemma_values_stores<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        request_buffers_right(t.new.request_buffers, t.new.kinds@, t.new.handle.steps().requests())
            && kept_right(
            t.new.last_picks,
            t.new.kinds@,
            t.new.path.view().lists.2,
            t.new.path.view().opened.0.spec_plans(),
        ),
        own_right(
            t.new.own,
            t.new.path.view().next as nat,
            t.new.reads.collected() as nat,
            t.new.fault is Some,
        ) && own_stores_match_records(
            t.new.own,
            t.new.kinds@,
            t.new.path.view().lists.2,
            telling(t.new.handle.steps()),
        ),
        own_followed(
            t.new.own,
            t.new.recurrent_states,
            t.new.handle.states_name(),
            t.new.handle.steps().step_graph().steps.len(),
        ),
{
    super::super::proved::value_stores::lemma_value_stores(t, s);
}

/// The records that copied: what each copied is still the request's, and what fills each place in
/// the host's memory.
proof fn lemma_values_copies<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        copies_right(t.new.copied()) && t.new.copying_right() && host_places_filled(
            t.new.copied(),
            t.new.copying,
            t.new.policy.host_cache,
        ) && holds_now(t.new),
{
    super::value_copies_proof::lemma_values_copies_stay(t, s);
}

/// Which step's value each unit holds, by the records and by the lineage: the new one in its unit,
/// and every other as before.
proof fn lemma_values_units<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        values_right(t.new.handle.steps(), t.new.kinds@, t.new.fault is Some),
{
    super::value_units_proof::lemma_values_units_noted(t, s);
}

/// What each step took in is right: the older ones as they were (`lemma_moved`), and the new one
/// the bytes that its number names (`lemma_settled`). No request gets longer by it.
proof fn lemma_values_requests<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.turned(),
        values_out(t, s),
    ensures
        took_in_right(t) && run_later(t.w, t.w2) && requests_right(
            t.new.handle.steps(),
            t.w2,
            t.new.path.startup().step_rule(),
        ),
{
    super::value_requests_proof::lemma_value_took_in(t, s);
}

/// The outputs that were written down, owed and handed out: the record gives none, and no older
/// step took in another token.
proof fn lemma_values_outputs<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.turned() && t.new.state_holds(),
        values_out(t, s),
    ensures
        emitted_right(t.new.session(), t.w2, t.new.reads.collected()) && outputs_right(
            t.new.reads,
            SeenOutputs {
                served: t.new.stitched(t.w2),
                links: t.new.links(),
                schema: t.new.handle.steps().schema(),
            },
        ),
        delivery_right(t.new.delivery, t.new.handle, t.new.stitched(t.w2)),
        later_right(t.w2, t.new.links(), t.new.later()),
{
    lemma_values_requests::<P, L, R, F, B, K, W>(t, s);
    lemma_values_queue::<P, L, R, F, B, K, W>(t, s);
    super::super::proved::stitched_sent::lemma_value_stitched::<P, L, R, F, B, K, W>(t, s);
    super::value_outputs_proof::lemma_value_gives_none::<P, L, R, F, B, K, W>(t, s);
}

/// What the records say, and their names: the new one names the load step and its own step, and
/// leaves no unit but its own to another value.
proof fn lemma_values_names<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.turned(),
        values_out(t, s),
    ensures
        records_right(t.w2) && names_right(t.new.session(), t.w2, t.new.path.view().lists.2.len()),
{
    lemma_values_requests::<P, L, R, F, B, K, W>(t, s);
    super::value_records_proof::lemma_value_records::<P, L, R, F, B, K, W>(t, s);
    super::value_names_proof::lemma_value_names::<P, L, R, F, B, K, W>(t, s);
}

/// The host's memory: the record has slots of its own, and it writes over nothing that a unit of
/// the host read as its source.
proof fn lemma_values_sources<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.turned(),
        values_out(t, s),
    ensures
        sources_right(t.new.session(), t.w2),
{
    lemma_values_requests::<P, L, R, F, B, K, W>(t, s);
    super::value_sources_proof::lemma_value_sources::<P, L, R, F, B, K, W>(t, s);
}

/// What `values_out` says does not depend on the run of the state after the record.
proof fn lemma_values_same<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent, w2: Served)
    requires
        values_out(t, s),
    ensures
        values_out(SessionTransition { w2, ..t }, s),
{
    reveal(values_out);
    let t2 = SessionTransition { w2, ..t };
    assert(values_listed(t2) == values_listed(t));
}

/// The clauses that name no run hold after a record of values.
proof fn lemma_values_state<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        t.new.state_holds(),
{
    // The path's logs only grew.
    lemma_values_grew(t, s);
    lemma_values_numbers::<P, L, R, F, B, K, W>(t, s);
    lemma_values_engine::<P, L, R, F, B, K, W>(t, s);
    lemma_values_queue::<P, L, R, F, B, K, W>(t, s);
    lemma_values_written::<P, L, R, F, B, K, W>(t, s);
    lemma_values_feeds::<P, L, R, F, B, K, W>(t, s);
    lemma_values_stores::<P, L, R, F, B, K, W>(t, s);
    lemma_values_copies::<P, L, R, F, B, K, W>(t, s);
    lemma_values_units::<P, L, R, F, B, K, W>(t, s);
    assert(passes_right(
        t.new.passes@,
        t.new.path.view().lists.2,
        t.new.path.startup().served().raw(),
    )) by {
        reveal(values_out);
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
    super::super::proved::stitched_sent::lemma_value_later::<P, L, R, F, B, K, W>(t, s);
    assert(pass_positions_by_passes(t.new.handle, t.new.kinds@)) by {
        reveal(values_out);
        reveal(ExecutionState::state_holds);
        assert(t.old.kinds@ =~= t.new.kinds@.subrange(0, t.old.kinds@.len() as int));
        super::super::proved::pass_names::lemma_names_same(t.old.handle, t.new.handle);
        super::super::proved::pass_names::lemma_rows_go_on(
            (t.old.handle, t.new.handle),
            (t.old.kinds@, t.new.kinds@),
            None,
        );
    }
    assert(t.new.state_holds()) by {
        reveal(values_out);
        reveal(ExecutionState::state_holds);
        coral_runtime_execution::session::path::calls::given::lemma_later_parts(
            t.old.path.view(),
            t.new.path.view(),
        );
    }
}

/// The clauses of one run, `t.w2`, of the state after a record of values.
proof fn lemma_values_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.turned() && t.new.state_holds(),
        values_out(t, s),
    ensures
        t.new.run_holds(t.w2),
{
    let w2 = t.w2;
    let (new, p, d) = (t.new, t.new.path.view(), t.new.path.startup().served().d());
    assert(path_state(p, d) && w2.d == d && is_run_of_path(p, w2.d, w2.r)) by {
        reveal(ExecutionState::state_holds);
        reveal(ExecutionState::is_run);
    }
    lemma_path_of_run::<B, K>(p, w2.d, w2.r);
    lemma_values_requests::<P, L, R, F, B, K, W>(t, s);
    lemma_values_outputs::<P, L, R, F, B, K, W>(t, s);
    lemma_values_names::<P, L, R, F, B, K, W>(t, s);
    super::super::proved::value_sent::lemma_value_sent(t, s);
    assert(p.lists.2.len() > t.old.path.view().lists.2.len()
        ==> p.opened.0.spec_plans()[p.lists.2.last().plan as int].spec_plan_invocation_kind() is TakesValue)
        by {
        reveal(values_out);
        reveal(values_judged);
    }
    super::super::proved::value_written::lemma_value_goes_on(t, s);
    assert(t.w2.d == t.w.d) by {
        reveal(ExecutionState::is_run);
    }
    super::super::proved::records_upload::past::lemma_turn_kept::<P, L, R, F, B, K, W>(t);
    lemma_values_sources::<P, L, R, F, B, K, W>(t, s);
    lemma_slots_of_run::<P, L, R, F, B, K, W>(new, w2);
    assert(learned_right(new.handle.steps(), w2, new.links())) by {
        let (a, b) = (t.old.handle.steps(), new.handle.steps());
        reveal(values_out);
        Lineage::lemma_value_linked(b, a, s.value, s.unit);
        let n = a.known_requests().steps.len() as int;
        assert(a.known_requests().steps =~= b.known_requests().steps.subrange(0, n));
        super::super::proved::learned_kept::lemma_learned_grown(t);
    }
    assert(new.run_holds(w2)) by {
        reveal(ExecutionState::run_holds);
    }
}

/// **The session goes on**: every clause of `holds` is true after a record of values, whatever the
/// devices answered, and its unit holds what it left.
pub(in crate::execution_state) proof fn lemma_values_hold<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        t.new.holds() && t.new.grew(&t.old) && t.new.same_clients(&t.old),
        s.r is Ok ==> t.new.next_record() == t.old.next_record() + 1 && t.new.in_flight()
            == t.old.in_flight() + 1,
        t.new.handle.steps().step_in_unit() == t.old.handle.steps().step_in_unit().insert(
            (s.value.kind, s.unit),
            StepId(t.old.handle.steps().step_graph().steps.len()),
        ),
{
    lemma_values_grew(t, s);
    lemma_values_state::<P, L, R, F, B, K, W>(t, s);
    lemma_has_run(t.new);
    let w2 = choose|w2: Served| #[trigger] t.new.is_run(w2);
    lemma_values_same(t, s, w2);
    lemma_values_run::<P, L, R, F, B, K, W>(SessionTransition { w2, ..t }, s);
    lemma_holds_from_one::<P, L, R, F, B, K, W>(t.new, w2);
}

/// What a reader outside sees of it: the logs are as long or longer, no request was let in or
/// ended, and one more record is in flight.
proof fn lemma_values_grew<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        t.new.grew(&t.old) && t.new.same_clients(&t.old),
        s.r is Ok ==> t.new.next_record() == t.old.next_record() + 1 && t.new.in_flight()
            == t.old.in_flight() + 1,
        t.new.handle.steps().step_in_unit() == t.old.handle.steps().step_in_unit().insert(
            (s.value.kind, s.unit),
            StepId(t.old.handle.steps().step_graph().steps.len()),
        ),
{
    super::value_grew_proof::lemma_value_grows::<P, L, R, F, B, K, W>(t, s);
}

/// Case: a record of values that owes an output is refused.
proof fn lemma_owing_values_refused<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        s.r is Ok && t.new.reads.owed().len() > t.old.reads.owed().len(),
    ensures
        !values_out(t, s),
{
    reveal(values_out);
}

} // verus!
