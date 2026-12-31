//! **The clients' part of a submission, of a wait and of the lines**: places, the queue and what
//! was delivered. The statements are in `steps`; each line comes from a contract of `Delivery`, of
//! its emitter or of the engine.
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
use super::super::steps::observe::*;
use super::super::steps::open::*;
use super::super::steps::quiet::*;
use super::super::steps::run::*;
use super::super::steps::submit::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::answer::terms_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::lemma_reqs_admitted;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::places::{
    each_placed, lemma_no_notes, lemma_note_more, lemma_placed_cover, note_reqs, places_cover,
};
use coral_runtime_execution::session::control::deliver::StepNote;
use coral_runtime_execution::session::control::intake::SubmissionReceiver;
use coral_runtime_execution::session::control::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::cut_claim::{lemma_cut_below, lemma_cut_below_same};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::{
    request_inputs::by_original_request, grows::lemma_stitched_steps, later_of,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::delivered::history_ran;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{lemma_load_names_step, load_names};
use coral_runtime_execution::session::path::calls::InvocationSteps;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::lemma_load_listed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_args_fit;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::opened_ok;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::counted::{compared_right, lemma_none_to_see};
#[cfg(verus_keep_ghost)]
use super::names::{lemma_load_kind, lemma_one_record};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::notes::owed_reqs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::table_next;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::serves::{claim_facts, clients_facts};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::step_records::{
    lemma_in_turn_added, lemma_in_turn_none, steps_in_turn,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{reqs_aux_inputs_keyed, steps_ran, steps_right};
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    lemma_linked_in_turn, reqs_later, reqs_same, requests::map::aux_inputs_keyed,
};
use coral_runtime_session_tables::lineage::LineageLog;
use coral_spec::serving::links::LinksV;
use coral_spec::model::value::RuleIx;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{records_extend, run_extends, same_inputs};
use coral_spec::serving::request::{ReqId, ReqSpec};
use coral_spec::model::graph::StepId;
use coral_spec::execution::memory::ItemKey;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::invocations_ok_through;
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
#[cfg(verus_keep_ghost)]
use super::super::steps::propose::*;
#[cfg(verus_keep_ghost)]
use super::passed::lemma_passed;
#[cfg(verus_keep_ghost)]
use super::stitched::{lemma_none_stitched, lemma_passed_stitched, lemma_same_stitched};
use vstd::prelude::*;

verus! {

/// **The queue stays the session's** when the emitter keeps its identity and its terms, and the
/// engine its graph: what a session serves is read off its terms, and the ledger of the values
/// belongs to the graph.
pub(super) proof fn lemma_queue_kept<O: OpList, R: StepRule<O>, W>(
    q: SubmissionReceiver<W>,
    e: (Emitter<R::ReqState, W>, Emitter<R::ReqState, W>),
    h: (EngineHandle<O, R>, EngineHandle<O, R>),
    rule: RuleIx,
)
    requires
        queue_right(q, e.0, h.0, rule),
        e.1.emitter_id() == e.0.emitter_id(),
        terms_of(e.1, h.1) == terms_of(e.0, h.0) && h.1.steps().schema() == h.0.steps().schema(),
        e.1.admitted() == e.0.admitted(),
    ensures
        queue_right(q, e.1, h.1, rule),
{
    reveal(queue_right);
}

/// **What delivery keeps true of a run stays true of a later one** whose table names admitted
/// requests only.
pub(in crate::execution_state) proof fn lemma_kept_later<O: OpList, R: StepRule<O>, W>(
    d: Delivery<R::ReqState, W>,
    h: EngineHandle<O, R>,
    w: Served,
    w2: Served,
)
    requires
        d.inv(&h.outputs(), &h.rule(), h.steps().schema(), w),
        run_later(w, w2),
        d.emitter().invocations_only_admitted(w2.m),
    ensures
        delivery_right(d, h, w2),
{
    reveal(run_later);
    d.lemma_later::<O, R>(&h.outputs(), &h.rule(), h.steps().schema(), w, w2);
    reveal(delivery_right);
}

/// A run whose records were submitted the same, and that took in and wrote down the same, goes on
/// from the other.
pub(super) proof fn lemma_run_same(a: Run, b: Run)
    requires
        a.step_graph == b.step_graph && a.ingress == b.ingress && a.engine_fed == b.engine_fed
            && a.weights == b.weights && a.emitted == b.emitted,
        records_extend(a.invocations, b.invocations),
    ensures
        run_extends(a, b),
{
    reveal(run_extends);
    reveal(same_inputs);
    assert(a.step_graph.steps =~= b.step_graph.steps.subrange(0, a.step_graph.steps.len() as int));
    assert(a.emitted =~= b.emitted.subrange(0, a.emitted.len() as int));
}

/// The outputs that a record owes count for the requests of its notes.
proof fn lemma_notes_owed(record: nat, notes: Seq<(StepNote, u32)>)
    ensures
        owed_reqs(new_owed_outputs(record, notes)) == note_reqs(notes),
    decreases notes.len(),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    let owed = new_owed_outputs(record, notes);
    let reqs = Seq::new(owed.len(), |i: int| owed[i].note.req);
    if notes.len() == 0 {
        lemma_no_notes(notes);
        assert(reqs.to_multiset().len() == 0);
        assert(owed_reqs(owed) =~= Multiset::<ReqId>::empty());
    } else {
        let (less, x) = (notes.drop_last(), notes.last());
        let rest = new_owed_outputs(record, less);
        lemma_notes_owed(record, less);
        lemma_note_more(less, x);
        assert(less.push(x) =~= notes);
        assert(reqs =~= Seq::new(rest.len(), |i: int| rest[i].note.req).push(x.0.req));
        assert(owed_reqs(owed) =~= owed_reqs(rest).insert(x.0.req));
    }
}

/// The clients' queue serves what the session admits.
pub(in crate::execution_state) proof fn lemma_submit_queue<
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
        queue_right(
            t.new.intake,
            t.new.delivery.emitter(),
            t.new.handle,
            t.new.path.startup().spec_rule_index(),
        ),
{
    let (e0, e1, h0, h1) = (
        t.old.delivery.emitter(),
        t.new.delivery.emitter(),
        t.old.handle,
        t.new.handle,
    );
    let rule = t.old.path.startup().spec_rule_index();
    assert(queue_right(t.old.intake, e0, h0, rule)) by {
        reveal(ExecutionState::state_holds);
    }
    assert(h1.rule() == h0.rule() && h1.steps().schema() == h0.steps().schema()) by {
        reveal(sent_links);
    }
    assert(e1.emitter_id() == e0.emitter_id() && e1.limit() == e0.limit() && e1.admitted()
        == e0.admitted()) by {
        reveal(sent_notes);
    }
    assert(t.new.intake == t.old.intake) by {
        reveal(sent_ghosts);
    }
    assert(t.new.path.startup() == t.old.path.startup()) by {
        reveal(sent_path);
    }
    lemma_queue_kept(t.old.intake, (e0, e1), (h0, h1), rule);
}

/// Each output that is owed after the submission has its place.
pub(in crate::execution_state) proof fn lemma_submit_places<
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
        places_right(t.new.delivery.emitter(), t.new.reads.waits(), t.new.fault is Some),
        ends_right(t.new.ends@, t.new.delivery.emitter(), t.new.reads.waits()),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    let (e0, e1, a, b) = (
        t.old.delivery.emitter(),
        t.new.delivery.emitter(),
        t.old.reads,
        t.new.reads,
    );
    let (ends, notes) = (t.old.ends@, s.notes);
    let owed = new_owed_outputs(a.next_record() + s.updates(), notes);
    assert(t.old.fault is None) by {
        reveal(sent_links);
    }
    assert(places_right(e0, a.waits(), false) && ends_right(ends, e0, a.waits())) by {
        reveal(ExecutionState::state_holds);
    }
    assert(t.new.ends@ == ends && (t.new.fault is Some) == (s.r is Err)) by {
        reveal(sent_ghosts);
    }
    reveal(sent_notes);
    reveal(places_right);
    if s.r is Ok {
        lemma_notes_owed(a.next_record() + s.updates(), notes);
        assert(each_placed(e1, a.waits().add(note_reqs(notes))));
        lemma_placed_cover(e1, b.waits());
    }
    // A request that waits and is not served waited before, or an output of it became owed in this
    // call; but then it is served.

    assert(ends_right(ends, e1, b.waits())) by {
        reveal(ends_right);
        assert forall|q: ReqId| #[trigger]
            b.waits().count(q) > 0 && !e1.request_is_served(q) implies exists|i: int|
            0 <= i < ends.len() && (#[trigger] ends[i]).0 == q.0 by {
            assert(!e0.request_is_served(q));
            if a.waits().count(q) == 0 {
                assert(s.r is Ok && owed_reqs(owed).count(q) > 0);
                let reqs = Seq::new(owed.len(), |i: int| owed[i].note.req);
                assert(reqs.contains(q));
                let i = choose|i: int| 0 <= i < reqs.len() && reqs[i] == q;
                assert(e0.request_is_served(notes[i].0.req));
            }
        }
    }
}

/// **What the numbers of a request's line name stays its auxiliary inputs** while its input, its
/// line and what the numbers name stay.
proof fn lemma_aux_inputs_stay(l: LinksV, t: LineageLog, t2: LineageLog)
    requires
        reqs_aux_inputs_keyed(l, t) && reqs_same(t, t2),
    ensures
        reqs_aux_inputs_keyed(l, t2),
{
    reveal(reqs_aux_inputs_keyed);
    reveal(reqs_same);
    assert forall|q: ReqId| #[trigger] t2.reqs.contains_key(q) implies aux_inputs_keyed(
        l,
        t2.reqs[q],
    ) by {
        assert(t.reqs.contains_key(q) && aux_inputs_keyed(l, t.reqs[q]));
        reveal(aux_inputs_keyed);
    }
}

/// Linking registers no request (`lemma_reqs_admitted`), and changes no line of one.
pub(in crate::execution_state) proof fn lemma_submit_admitted<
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
        requests_admitted(t.new.delivery.emitter(), t.new.handle, t.new.later()),
{
    let (e0, e1, h0, h1) = (
        t.old.delivery.emitter(),
        t.new.delivery.emitter(),
        t.old.handle,
        t.new.handle,
    );
    assert(requests_admitted(e0, h0, t.old.later())) by {
        reveal(ExecutionState::state_holds);
    }
    reveal(requests_admitted);
    reveal(sent_links);
    assert(e1.admitted() == e0.admitted() && e1.next_id() == e0.next_id()) by {
        reveal(sent_notes);
    }
    lemma_linked_in_turn(h0.steps(), s.links, s.linked.steps(), s.tokens);
    assert(t.new.runs == t.old.runs) by {
        reveal(sent_ghosts);
    }
    let (m, m2) = (
        by_original_request(e0.admitted(), t.old.later()),
        by_original_request(e1.admitted(), t.new.later()),
    );
    lemma_reqs_admitted(m, m2, h0.steps().requests(), h1.steps().requests());
    let a = t.old.later();
    assert(t.new.later() == a && m2 == m);
    assert forall|q: ReqId| #[trigger]
        later_of(a, q).len() > 0 implies h1.steps().requests().reqs.contains_key(q) by {
        reveal(reqs_later);
        assert(h0.steps().requests().reqs.contains_key(q));
    }
    lemma_aux_inputs_stay(
        R::links(h0.rule().words()),
        h0.steps().requests(),
        h1.steps().requests(),
    );
}

/// The emitter's facts hold of the longer run (`Delivery::lemma_later`), whose table has only
/// admitted requests.
pub(in crate::execution_state) proof fn lemma_submit_delivery<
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
        run_later(t.old.stitched(t.w), t.new.stitched(t.w2)),
        requests_admitted(t.new.delivery.emitter(), t.new.handle, t.new.later()),
        took_in_right(t),
    ensures
        delivery_right(t.new.delivery, t.new.handle, t.new.stitched(t.w2)),
{
    let (d, h0, h1) = (t.new.delivery, t.old.handle, t.new.handle);
    assert(h1.outputs() == h0.outputs() && h1.rule() == h0.rule() && h1.steps().schema()
        == h0.steps().schema()) by {
        reveal(sent_links);
    }
    assert(d.inv(&h1.outputs(), &h1.rule(), h1.steps().schema(), t.old.stitched(t.w))) by {
        reveal(sent_notes);
    }
    // The table names registered requests, and each of those was admitted or is a later run, which
    // the stitched run has not.
    assert(d.emitter().invocations_only_admitted(t.new.stitched(t.w2).m)) by {
        reveal(steps_right);
        lemma_stitched_admitted(d.emitter(), h1, t.new.later(), t.w2, t.new.links());
    }
    lemma_kept_later::<L::Ops, R, W>(d, h1, t.old.stitched(t.w), t.new.stitched(t.w2));
}

/// The emitter's facts hold of the run with more outputs (`Delivery::lemma_later`).
pub(in crate::execution_state) proof fn lemma_back_delivery<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, b: CameBack)
    requires
        t.turned(),
        submission_collected(t, b),
        same_steps_run(t.w, t.w2),
        run_later(t.w, t.w2),
    ensures
        delivery_right(t.new.delivery, t.new.handle, t.new.stitched(t.w2)),
{
    let (d, h0, h1) = (t.old.delivery, t.old.handle, t.new.handle);
    assert(delivery_right(d, h0, t.old.stitched(t.w))) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    reveal(delivery_right);
    assert(t.new.delivery == d && h1.outputs() == h0.outputs() && h1.rule() == h0.rule()
        && h1.steps() == h0.steps()) by {
        reveal(submission_collected);
    }
    d.lemma_records::<L::Ops, R>(
        &h0.outputs(),
        &h0.rule(),
        h0.steps().schema(),
        t.old.stitched(t.w),
    );
    assert(t.new.runs == t.old.runs && t.new.links() == t.old.links()) by {
        reveal(submission_collected);
    }
    lemma_same_stitched::<P, L, R, F, B, K, W>(t, t.w2);
    lemma_kept_later::<L::Ops, R, W>(d, h1, t.old.stitched(t.w), t.new.stitched(t.w2));
}

/// No output was written down, owed or delivered.
pub(in crate::execution_state) proof fn lemma_open_clients<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, o: OpenedWith<B, K>, w: Served)
    requires
        opened(s, o),
        s.is_run(w),
        path_holds(s.path.view(), w.d, w.r),
    ensures
        emitted_right(s.session(), w, s.reads.collected()),
        outputs_right(
            s.reads,
            SeenOutputs {
                served: s.stitched(w),
                links: s.links(),
                schema: s.handle.steps().schema(),
            },
        ),
        delivery_right(s.delivery, s.handle, s.stitched(w)),
        later_right(w, s.links(), s.later()),
{
    reveal(opened);
    lemma_none_stitched(w, s.links(), s.runs);
    reveal(ExecutionState::is_run);
    reveal(emitted_right);
    // Nobody asked for anything, so the table is empty.
    assert(w.m =~= Map::<ReqId, ReqSpec>::empty()) by {
        reveal(table_next);
    }
    assert(delivery_right(s.delivery, s.handle, w)) by {
        assert(s.delivery.inv(
            &s.handle.outputs(),
            &s.path.startup().step_rule(),
            s.handle.steps().schema(),
            w,
        ));
        reveal(delivery_right);
    }
    lemma_opened_in_turn(s, o, w);
    lemma_load_agrees(s, o, w);
    reveal(outputs_right);
}

/// **The load has nothing to compare**, and it is the one record that was taken in.
proof fn lemma_load_agrees<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, o: OpenedWith<B, K>, w: Served)
    requires
        opened(s, o),
        s.is_run(w),
        path_holds(s.path.view(), w.d, w.r),
    ensures
        compared_right(s.session(), w, s.reads.collected()),
{
    let (p, h) = (s.path.view(), s.session());
    lemma_one_record(s, o);
    lemma_load_kind(p, w);
    lemma_path(p, w.d, w.r);
    lemma_records_are(p.lists.2, w.r);
    lemma_state(p, w.d);
    lemma_args_fit(p, w.d, 0);
    reveal(opened);
    reveal(opened_ok);
    assert(w.r.invocations[0].plan < p.opened.0.spec_plans().len()) by {
        reveal(DeploymentData::den);
    }
    lemma_none_to_see(h, w, 0);
    reveal(compared_right);
}

/// The one record of a session that was just opened runs the load step, which is the run's one
/// step.
proof fn lemma_opened_in_turn<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, o: OpenedWith<B, K>, w: Served)
    requires
        opened(s, o),
        s.is_run(w),
        path_holds(s.path.view(), w.d, w.r),
    ensures
        steps_in_turn(w.r),
{
    reveal(opened);
    reveal(ExecutionState::is_run);
    let (p, r) = (s.path.view(), w.r);
    let l = p.lists.2;
    lemma_load_listed(
        o.path,
        o.tables,
        InvocationSteps { steps: seq![StepId(0)], names: load_names() },
    );
    lemma_path(p, w.d, r);
    lemma_records_are(l, r);
    assert(l[0].steps == r.invocations[0].steps && l[0].names == r.invocations[0].names);
    assert(s.ran() == 1) by {
        reveal_with_fuel(steps_ran, 2);
    }
    assert(r.step_graph.steps.len() == 1);
    let none = Run {
        step_graph: StepGraph { steps: Seq::empty(), ..r.step_graph },
        invocations: Seq::empty(),
        ..r
    };
    lemma_in_turn_none(none);
    lemma_load_names_step();
    assert forall|key: ItemKey| #[trigger]
        r.invocations.last().names.contains_key(key) implies r.invocations.last().names[key].0
        < r.step_graph.steps.len() by {
        assert(load_names().contains_key(key));
    }
    // The load step is computed alone.
    assert(r.step_graph.steps[0] == s.handle.steps().step_graph().steps[0]);
    assert(none.step_graph.steps.is_prefix_of(r.step_graph.steps));
    lemma_in_turn_added(none, r);
}

/// **What was delivered is the rule's, each request's own, and of collected records**
/// (`Delivery::lemma_delivered`), whatever a device did; every delivered output ran.
pub(in crate::execution_state) proof fn lemma_claim_lines<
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
        k < w.r.invocations.len(),
        invocations_ok_through(w.d, w.r, k),
    ensures
        claim_facts::<L::Ops, R>(
            s.stitched(w),
            s.delivery.history(),
            s.path.startup().step_rule(),
            k,
        ),
        history_ran(s.stitched(w), s.links().output, s.delivery.history()),
{
    let (d, h) = (s.delivery, s.handle);
    assert(s.run_holds(w));
    assert(delivery_right(d, h, s.stitched(w)) && emitted_right(
        s.session(),
        w,
        s.reads.collected(),
    )) by {
        reveal(ExecutionState::run_holds);
    }
    assert(h.rule() == s.path.startup().step_rule()) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    // Only collected records wrote an output down.
    assert forall|i: int| 0 <= i < w.r.emitted.len() implies (#[trigger] w.r.emitted[i]).invocation
        <= k by {
        assert(w.r.emitted == s.session().emitted) by {
            reveal(ExecutionState::is_run);
        }
        reveal(emitted_right);
        assert(s.session().emitted[i].invocation < s.reads.collected());
    }
    assert(records_extend(w.r.invocations, w.r.invocations)) by {
        reveal(records_extend);
    }
    let z = s.stitched(w);
    lemma_run_same(z.r, z.r);
    lemma_cut_below(w.d, w.r, k);
    lemma_stitched_steps(w, s.links(), s.later());
    lemma_cut_below_same(w.r, z.r, k);
    reveal(delivery_right);
    d.lemma_delivered::<L::Ops, R>(&h.outputs(), &h.rule(), h.steps().schema(), z, z.r, k);
    assert(Served { r: z.r, ..z } == z);
    reveal(claim_facts);
}

/// The emitter keeps its own record, and the stitched table names only requests that it admitted.
pub(in crate::execution_state) proof fn lemma_clients_lines<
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
    ensures
        clients_facts::<L::Ops, R, W>(
            &s.delivery.emitter(),
            s.path.startup().step_rule(),
            s.stitched(w).m,
        ),
{
    let (d, h) = (s.delivery, s.handle);
    assert(s.run_holds(w));
    assert(delivery_right(d, h, s.stitched(w))) by {
        reveal(ExecutionState::run_holds);
    }
    assert(h.rule() == s.path.startup().step_rule()) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    reveal(delivery_right);
    d.lemma_emit::<L::Ops, R>(&h.outputs(), &h.rule(), h.steps().schema(), s.stitched(w));
    d.lemma_records::<L::Ops, R>(&h.outputs(), &h.rule(), h.steps().schema(), s.stitched(w));
    reveal(clients_facts);
}

// ---------------------------------------------------------------- A pass
/// The emitter is the old one, and its facts hold of the longer run.
pub(in crate::execution_state) proof fn lemma_passed_delivery<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.turned(),
        passed_out(t, s),
        run_later(t.w, t.w2),
    ensures
        delivery_right(t.new.delivery, t.new.handle, t.new.stitched(t.w2)),
{
    let (d, h0, h1) = (t.new.delivery, t.old.handle, t.new.handle);
    lemma_passed(t, s);
    assert(delivery_right(t.old.delivery, h0, t.old.stitched(t.w))) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    assert(d == t.old.delivery && h1.outputs() == h0.outputs() && h1.rule() == h0.rule()) by {
        reveal(passed_out);
    }
    reveal(delivery_right);
    d.lemma_records::<L::Ops, R>(
        &h0.outputs(),
        &h0.rule(),
        h0.steps().schema(),
        t.old.stitched(t.w),
    );
    lemma_passed_stitched::<P, L, R, F, B, K, W>(t, s);
    lemma_kept_later::<L::Ops, R, W>(d, h1, t.old.stitched(t.w), t.new.stitched(t.w2));
}

} // verus!
