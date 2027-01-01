//! **What the open shows**: the state after the load record finished, starting from nothing.
//! `opened` says what the parts gave, in the words of their own contracts: the path (`open_gives`,
//! `load_gives`, `wait_gives`), the engine (`EngineHandle::open`), the readouts (`new`), the
//! delivery (`Delivery::start`), the queue (`pair`) and the buffer parts (`RequestBuffers::new`).
//!
//! | Lemma | Where | A false run that it refuses |
//! | --- | --- | --- |
//! | `lemma_open_state` | proved in `first` | the load record is on its way still when the session is handed out |
//! | `lemma_open_requests` | proved in `requests` | the load step takes in a row |
//! | `lemma_open_clients` | proved in `clients` | an emitter that served another session's requests |
//! | `lemma_open_records` | proved in `records` | the load record copies a weight whose file bytes were never checked |
//! | `lemma_open_names` | proved in `names` | the load record names the load step under another key |
//! | `lemma_open_sources` | proved in `host` | the load record writes over the host bytes of a weight that it still has to read |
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
use super::super::proved::slots::lemma_slots_of_run;
#[cfg(verus_keep_ghost)]
use super::super::proved::requests::lemma_open_requests;
#[cfg(verus_keep_ghost)]
use super::super::proved::records::lemma_open_records;
#[cfg(verus_keep_ghost)]
use super::super::proved::path::lemma_path_of_run;
#[cfg(verus_keep_ghost)]
use super::super::proved::names::lemma_open_names;
#[cfg(verus_keep_ghost)]
use super::super::proved::host::lemma_open_sources;
#[cfg(verus_keep_ghost)]
use super::super::proved::first::lemma_open_state;
#[cfg(verus_keep_ghost)]
use super::super::proved::clients::lemma_open_clients;
#[cfg(verus_keep_ghost)]
use super::super::has_run::lemma_has_run;
#[cfg(verus_keep_ghost)]
use super::super::preempt::none_preempted;
use super::super::*;
use super::run::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::answer::terms_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::intake::serves;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::{leaf_value_rules, leaf_ground};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::load_names;
use coral_runtime_execution::session::homes::opened::AllocationSourceBytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened::load_ints::load_ints_ok;
use coral_runtime_execution::session::path::calls::InvocationSteps;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::{load_asks, load_gives, open_gives};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::pools_on_tables;
use coral_runtime_execution::session::path::view::{PathTables, PathView};
use coral_runtime_execution::session::readouts::notes::OutNote;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::table_next;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::took_next;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::ReqLine;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{step_graph_links, schema_links, load_step, record_below};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{readout_facts, verified};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use coral_spec::serving::request::{ReqId, ReqSpec};
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
use vstd::prelude::*;

verus! {

/// **What an open has in hand** in addition to the session that it hands out.
pub(crate) ghost struct OpenedWith<B: Backend, K: HostKernel<B>> {
    /// The path once it was opened, and once the load was sent.
    pub(crate) path: (PathView<B, K>, PathView<B, K>),
    /// The table state before the load and after it.
    pub(crate) tables: (PathTables, PathTables),
    /// For each block table its rows and the entries of a row, for each the pages that its words
    /// may name, and how many submissions may be in flight.
    pub(crate) shape: (Seq<(int, int)>, Seq<int>, nat),
    /// The bytes that the load was given for each weight, by its host buffer.
    pub(crate) given: Seq<(u64, AllocationSourceBytes<'static>)>,
    /// A run without a step, for an empty table.
    pub(crate) none: Served,
}

/// Nothing ran, nobody asked for anything.
pub(crate) open spec fn none_ran(w: Served) -> bool {
    &&& w.r.step_graph.steps.len() == 0 && w.r.ingress == IMap::<ValueId, Tensor>::empty()
        && w.r.engine_fed == ISet::<ValueId>::empty()
    &&& w.m == Map::<ReqId, ReqSpec>::empty()
}

/// **The readouts of a session that ran the load alone**: that record is collected, no other is in
/// flight, and it left no output.
// verus-lint: allow(no-new-open-spec): equations of the readouts, which the lemmas of the first state read
pub(in crate::execution_state) open spec fn load_alone_read(x: Readouts) -> bool {
    &&& readouts_holds(x) && x.collected() == 1 && x.flights().len() == 0 && x.owed().len() == 0
        && x.ready().len() == 0 && x.emitted().len() == 0
    &&& x.next_record() == x.collected() && x.waits() == Multiset::<ReqId>::empty() && x.notes()
        == Map::<nat, OutNote>::empty()
    &&& forall|n: u64| #[trigger] x.output(n) is None
    &&& forall|k: u64, n: nat| #[trigger] x.number_at_place(k, n) is None
}

/// **What the open did.** The engine's part is what `EngineHandle::open` says of a new handle: it
/// has the load step alone, no request, no output, and no record that took a cell.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn opened<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, o: OpenedWith<B, K>) -> bool {
    let (p, h, d, startup, x) = (s.path.view(), s.handle, s.delivery, s.path.startup(), s.reads);
    let (g, rule, l) = (h.steps().schema(), startup.step_rule(), s.links());
    let d0 = startup.served().d();
    &&& s.copying_right()
    &&& s.fault is None && s.kinds@ == seq![SubmittedAs::Load] && s.gave@ == Map::<
        u64,
        Vec<(u64, usize)>,
    >::empty()
    &&& s.ends@.len() == 0 && s.begun@ == Map::<u64, usize>::empty() && none_preempted(
        s.runs,
    )
    // What the plan verifier found of the plans, and that the load plan is the one that verified
    // startup checked against the files. `readout_facts` has what the host's memory needs: each
    // host byte that a unit names lies in its buffer, at the same place for any memory.
    &&& verified(d0, startup.served().pe()) && startup.served().raw().den() == d0
    &&& readout_facts(startup.served().raw()) && copies_ok(
        startup.served().raw(),
    )
    // What the load plan's uploads state of integers, such as the words of the block tables, holds
    // of the zeros that they copy.
    &&& load_ints_ok(
        startup.served().raw(),
        startup.opened_from().load_plan,
        startup.spec_opened_plans().spec_checked_checkpoint().facts(),
    )
    &&& startup.spec_opened_plans().spec_checked_checkpoint().plan()
        == startup.opened_from().load_plan as nat
    // The path: opened, loaded, and waited for.
    &&& open_gives(
        o.path.0,
        o.tables.0,
        o.shape.0,
        o.shape.1,
        o.shape.2,
    )
    // A word of a block table names a page of its caches' own store, and each of these caches has
    // the units that the words may name.
    &&& pools_on_tables(
        p.pools,
        p.stores,
        o.shape.1,
    )
    // The load was given the opened files' bytes (`CheckedLoadPlan::host_bytes`): no call checks
    // them.
    &&& load_asks(o.path.0, o.given)
    &&& load_gives(
        o.path,
        o.tables,
        InvocationSteps { steps: seq![StepId(0)], names: load_names() },
        Ok(()),
    )
    &&& path_later(o.path.1, p) && path_state(p, d0) && s.path.inv() && p.lists == o.path.1.lists
        && p.tables == o.path.1.tables
    &&& p.next == 1 && p.finished_records == 1 && p.in_flight.len() == 0 && p.landed.len() == 0
        && p.sides.live()
    // The engine, opened with the session's number.
    &&& s.session_num == h.name().number
    &&& h.inv() && h.rule() == rule && s.policy.inv(h.name()) && s.policy.host_cache is None
        && !h.broken()
    &&& schema_links(g) == step_graph_links(l) && g.input_form.codec is Int && nats(
        g.input_form.shape@,
    ) == startup.opened_from().row_shape
    &&& h.steps().step_graph().steps == seq![load_step(g)] && h.steps().requests().reqs == Map::<
        ReqId,
        ReqLine,
    >::empty() && h.steps().learned() == Set::<StepId>::empty() && h.steps().next_req() == 0
        && h.steps().step_in_unit() == Map::<(nat, nat), StepId>::empty()
    &&& h.outputs().table().dom() == Set::<u64>::empty() && h.outputs().client_by_later_run()
        == Map::<u64, u64>::empty() && h.taken().len() == 0 && h.pages().stores().names_none()
        && h.finished_record_count() <= 1 && stores_right(h, p.stores, p.opened.0.spec_plans())
    &&& leaf_ground(d0, l)
    &&& plans_right(
        p.opened.1.raw,
        p.opened.0.spec_plans(),
    )
    // The run's table and what the load step took in.
    &&& none_ran(o.none) && o.none.d == d0 && o.none.sem == sem_of(startup.served().pe())
        && o.none.r.step_graph.group == h.steps().step_graph().group
    &&& s.table@ == table_next(
        o.none.m,
        record_below(h.steps().requests(), 1),
        h.steps().step_graph(),
        l,
    )
    &&& s.took@ == took_next(
        h.steps(),
        o.none,
        l,
        leaf_value_rules::<L::Ops, R>(rule),
        1,
    )
    // The readouts.
    &&& load_alone_read(x)
    // The clients.
    &&& forall|w: Served| w.m == o.none.m ==> #[trigger] d.inv(&h.outputs(), &rule, g, w)
    &&& d.emitter().admitted() == Map::<
        ReqId,
        coral_runtime_output_streams::emit::AdmissionRecord,
    >::empty() && d.history().len() == 0
    &&& forall|q: ReqId| !#[trigger] d.emitter().request_is_served(q)
    &&& s.intake.rule_index() == startup.spec_rule_index() && s.intake.session()
        == d.emitter().emitter_id()
    &&& s.intake.serves() == serves::<L::Ops, R>(
        terms_of(d.emitter(), h),
        startup.spec_rule_index(),
    )
    &&& s.intake.links() == R::links(h.rule().words()) && s.intake.ledger()
        == h.steps().ledger()
    // The buffer parts.
    &&& s.request_buffers.inv() && s.request_buffers.uses().len()
        == 0
    // No record wrote the outputs that the GPU keeps, and the load writes none.
    &&& s.last_picks.named() == Seq::<StepId>::empty() && s.passes@.len()
        == 0
    // The load touched no store.
    &&& own_right(s.own, 1, 1, false) && own_stores_match_records(
        s.own,
        s.kinds@,
        p.lists.2,
        telling(s.handle.steps()),
    )
    &&& own_opened::<L::Kinds, K::Unit>(
        p.opened.1.raw,
        p.opened.1.keys.parts,
        s.own.drivers().units(),
        s.own.plans(),
        p.opened.0.spec_plans(),
    )
    &&& own_followed(
        s.own,
        s.recurrent_states,
        s.handle.states_name(),
        s.handle.steps().step_graph().steps.len(),
    )
}

/// **The first state holds the invariant.**
pub(in crate::execution_state) proof fn lemma_open_holds<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, o: OpenedWith<B, K>)
    requires
        opened(s, o),
    ensures
        s.holds(),
{
    lemma_open_state::<P, L, R, F, B, K, W>(s, o);
    lemma_has_run(s);
    let w = choose|w: Served| #[trigger] s.is_run(w);
    let (p, d) = (s.path.view(), s.path.startup().served().d());
    assert(path_state(p, d) && w.d == d && is_run_of_path(p, w.d, w.r)) by {
        reveal(ExecutionState::state_holds);
        reveal(ExecutionState::is_run);
    }
    lemma_path_of_run::<B, K>(p, w.d, w.r);
    lemma_open_requests::<P, L, R, F, B, K, W>(s, o, w);
    lemma_open_clients::<P, L, R, F, B, K, W>(s, o, w);
    lemma_open_records::<P, L, R, F, B, K, W>(s, o, w);
    super::super::proved::records_upload::past::lemma_open_kept::<P, L, R, F, B, K, W>(s, o, w);
    lemma_open_names::<P, L, R, F, B, K, W>(s, o, w);
    lemma_slots_of_run::<P, L, R, F, B, K, W>(s, w);
    lemma_open_sources::<P, L, R, F, B, K, W>(s, o, w);
    assert(learned_right(s.handle.steps(), w, s.links())) by {
        reveal(opened);
        super::super::proved::learned_kept::lemma_learned_at_open(s.handle.steps(), w, s.links());
    }
    assert(s.run_holds(w)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_holds_from_one::<P, L, R, F, B, K, W>(s, w);
}

} // verus!
