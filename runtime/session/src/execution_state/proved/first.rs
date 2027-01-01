//! Two runs of one state, what a call that submits nothing leaves of the engine, the engine's own
//! calls, and the first state. The statements are in `steps`.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::engine::*;
use super::super::steps::open::*;
use super::super::steps::quiet::*;
use super::super::steps::run::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::run_later;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::preempt::none_preempted;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::{request_inputs::runs_apart, later_of};
#[cfg(verus_keep_ghost)]
use super::stitched::lemma_history_later;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::answer::terms_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::reqs_admitted;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::places::{
    lemma_none_placed, lemma_placed_cover,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::uses_listed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::load_names;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::reqs_aux_inputs_keyed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::lemma_tables_new;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{lemma_later_parts, lemma_loaded_tables};
use coral_runtime_execution::session::path::calls::InvocationSteps;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::{lemma_later_same, lemma_load_listed};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_state, lemma_two_runs};
use coral_runtime_execution::session::backed::Returned;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::counted::{
    compared_right, counts_seen, lemma_seen_later,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::emitted_from;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::host_values::lemma_host_values_kept;
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
use coral_spec::serving::request::ReqId;
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Two runs of one state
/// **Two runs of one state are alike**: the path fixes the records of both, and the session
/// everything else but the trace.
pub(in crate::execution_state) proof fn lemma_two_alike<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, a: Served, b: Served)
    requires
        s.state_holds(),
        s.is_run(a),
        s.is_run(b),
    ensures
        alike(a, b),
{
    let (p, d) = (s.path.view(), s.path.startup().served().d());
    assert(path_state(p, d)) by {
        s.lemma_path_state();
    }
    lemma_state(p, d);
    reveal(ExecutionState::is_run);
    lemma_two_runs(p, d, a.r, b.r);
    reveal(alike);
}

// ---------------------------------------------------------------- A call that submits nothing
/// The engine is still the one of verified startup.
pub(in crate::execution_state) proof fn lemma_quiet_engine<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.before(),
        quiet_beside(t),
    ensures
        engine_right(
            t.new.handle,
            t.new.policy,
            t.new.path.startup().step_rule(),
            t.new.path.startup().opened_from().row_shape,
            t.new.ran(),
        ),
        stores_right(
            t.new.handle,
            t.new.path.view().stores,
            t.new.path.view().opened.0.spec_plans(),
        ),
{
    reveal(quiet_beside);
    lemma_later_parts(t.old.path.view(), t.new.path.view());
    t.old.lemma_engine_right();
    t.old.lemma_stores_right();
    reveal(engine_right);
    reveal(stores_right);
    let (a, b) = (t.old.handle.steps(), t.new.handle.steps());
    assert(a.step_graph().steps.is_prefix_of(a.step_graph().steps));
    super::whole_groups::lemma_whole_stays(a, b, t.new.ran());
}

/// Every linked step is still in a record.
pub(in crate::execution_state) proof fn lemma_quiet_caught_up<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.before(),
        quiet_beside(t),
        t.new.fault is None,
    ensures
        caught_up(t.new.handle, t.new.ran(), t.new.path.view().next),
{
    reveal(quiet_beside);
    t.old.lemma_caught_up();
    reveal(caught_up);
}

// ---------------------------------------------------------------- A call of the engine
/// A call of the engine submits nothing and takes nothing back.
proof fn lemma_engine_quiet<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.before(),
        engine_only(t),
    ensures
        quiet(t),
        t.new.grew(&t.old),
{
    let (old, new, p) = (t.old, t.new, t.old.path.view());
    let d = old.path.startup().served().d();
    reveal(engine_only);
    t.new.lemma_only_engine(&t.old);
    assert(path_state(p, d) && old.path.inv()) by {
        old.lemma_path_state();
        old.lemma_path_inv();
    }
    lemma_state(p, d);
    lemma_later_same(p);
    assert(reqs_later(old.handle.steps().requests(), new.handle.steps().requests())) by {
        reveal(reqs_later);
    }
    Emitter::lemma_extends_refl(&old.delivery.emitter());
    lemma_history_later(old.delivery.history());
    assert(quiet(t)) by {
        reveal(quiet);
        reveal(quiet_beside);
    }
    let (steps, history) = (old.handle.steps().step_graph().steps, old.delivery.history());
    assert(steps.is_prefix_of(steps) && history.is_prefix_of(history));
    assert(old.kinds@.is_prefix_of(old.kinds@));
    assert(old.reads.emitted().is_prefix_of(old.reads.emitted()));
    assert(requests_kept(old.table@, old.table@)) by {
        reveal(requests_kept);
    }
    assert(took_later(old.took@, old.took@, old.ran())) by {
        reveal(took_later);
    }
}

/// The clauses that a call shows by itself: each reads only what the engine's calls keep.
proof fn lemma_engine_state<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.before(),
        engine_only(t),
    ensures
        own_state(t.new),
{
    let (old, new) = (t.old, t.new);
    let (emit, rule, stopped) = (
        old.delivery.emitter(),
        old.path.startup().spec_rule_index(),
        old.fault is Some,
    );
    reveal(engine_only);
    t.new.lemma_only_engine(&t.old);
    assert(own_state(old)) by {
        super::handed::lemma_own_before(old);
    }
    assert(new.ran() == old.ran());
    assert(watermark_right(new.handle, new.reads.collected(), stopped)) by {
        reveal(watermark_right);
    }
    assert(queue_right(new.intake, emit, new.handle, rule)) by {
        reveal(queue_right);
        assert(terms_of(emit, new.handle) == terms_of(emit, old.handle));
    }
    assert(requests_admitted(emit, new.handle, new.later())) by {
        reveal(requests_admitted);
    }
    assert(gave_right(new.gave@, new.reads, new.handle)) by {
        reveal(gave_right);
    }
}

/// **What was written down stays right in a session with the same lists, sides, kinds and links**:
/// `emitted_right` reads nothing else of it.
proof fn lemma_emitted_same<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    p2: SessionParts<'a, B, K>,
    w: Served,
    collected: nat,
)
    requires
        emitted_right(p, w, collected),
        p2.emitted == p.emitted && p2.lists.1 == p.lists.1 && p2.sides == p.sides && p2.kinds
            == p.kinds && p2.links == p.links && p2.opened == p.opened,
    ensures
        emitted_right(p2, w, collected),
{
    reveal(emitted_right);
    reveal(compared_right);
    assert forall|k: int| 0 <= k < collected implies #[trigger] counts_seen(p2, w, k) by {
        assert(counts_seen(p, w, k));
        lemma_seen_later(p, p2, w, w, k);
    }
    assert forall|i: int| 0 <= i < p2.emitted.len() implies (#[trigger] p2.emitted[i]).invocation
        < collected && exists|q: int, o: Returned| emitted_from(p2, w, p2.emitted[i], q, o) by {
        let (q, o) = choose|q: int, o: Returned| emitted_from(p, w, p.emitted[i], q, o);
        assert(emitted_from(p2, w, p2.emitted[i], q, o)) by {
            reveal(emitted_from);
        }
    }
}

/// **A run of the state after the call was one of the state before it**, so what the invariant said
/// of it still holds.
proof fn lemma_engine_runs<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, w2: Served)
    requires
        t.before(),
        engine_only(t),
        t.new.is_run(w2),
    ensures
        emitted_right(t.new.session(), w2, t.new.reads.collected()),
        outputs_right(
            t.new.reads,
            SeenOutputs {
                served: t.new.stitched(w2),
                links: t.new.links(),
                schema: t.new.handle.steps().schema(),
            },
        ),
        delivery_right(t.new.delivery, t.new.handle, t.new.stitched(w2)),
{
    let (old, new) = (t.old, t.new);
    let (s0, s1) = (old.session(), new.session());
    reveal(engine_only);
    t.new.lemma_only_engine(&t.old);
    assert(new.links() == old.links() && new.ran() == old.ran() && new.stitched(w2) == old.stitched(
        w2,
    ));
    assert(old.is_run(w2)) by {
        reveal(ExecutionState::is_run);
        lemma_host_values_kept(s1, s0, w2.r);
    }
    assert(old.run_holds(w2));
    assert(emitted_right(s0, w2, old.reads.collected()) && delivery_right(
        old.delivery,
        old.handle,
        old.stitched(w2),
    ) && outputs_right(
        old.reads,
        SeenOutputs {
            served: old.stitched(w2),
            links: old.links(),
            schema: old.handle.steps().schema(),
        },
    )) by {
        reveal(ExecutionState::run_holds);
    }
    assert(delivery_right(new.delivery, new.handle, new.stitched(w2))) by {
        reveal(delivery_right);
    }
    // Whether an output that was written down is right is read off the lists, which the engine has
    // no part in.
    lemma_emitted_same(s0, s1, w2, old.reads.collected());
}

/// **A call of the engine keeps every clause.**
pub(in crate::execution_state) proof fn lemma_engine_all<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.before(),
        engine_only(t),
    ensures
        quiet(t) && t.new.grew(&t.old),
        own_state(t.new) && own_runs(t),
{
    lemma_engine_quiet(t);
    lemma_engine_state(t);
    assert forall|w2: Served| #[trigger]
        t.new.is_run(w2) && same_steps_run(t.w, w2) && run_later(t.w, w2) implies {
        &&& emitted_right(t.new.session(), w2, t.new.reads.collected())
        &&& outputs_right(
            t.new.reads,
            SeenOutputs {
                served: t.new.stitched(w2),
                links: t.new.links(),
                schema: t.new.handle.steps().schema(),
            },
        )
        &&& delivery_right(t.new.delivery, t.new.handle, t.new.stitched(w2))
    } by {
        lemma_engine_runs(t, w2);
    }
}

// ---------------------------------------------------------------- The first state
/// The one record runs the one linked step, and it was collected.
proof fn lemma_opened_numbers<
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
        s.path.view().lists.0.len() == 1 && s.path.view().lists.2.len() == 1,
        forall|i: int|
            0 <= i < s.path.view().tables.len() ==> (
            #[trigger] s.path.view().tables[i]).notes.0.len() == 0
                && s.path.view().tables[i].notes.1.len() == 0
                && s.path.view().tables[i].notes.2.len() == 0,
        s.ran() == 1,
{
    reveal(opened);
    let (p, d) = (s.path.view(), s.path.startup().served().d());
    let steps = InvocationSteps { steps: seq![StepId(0)], names: load_names() };
    lemma_load_listed(o.path, o.tables, steps);
    lemma_loaded_tables(o.path, o.tables, o.shape, steps);
    lemma_tables_new(o.shape.0, o.shape.1);
    lemma_state(p, d);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    let l = p.lists.2;
    assert(l.take(1) =~= l);
    assert(steps_ran(l) == 1) by {
        reveal_with_fuel(steps_ran, 2);
    }
}

/// The readouts have nothing in flight, and the engine is new.
proof fn lemma_opened_engine<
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
        ({
            let (p, startup) = (s.path.view(), s.path.startup());
            &&& numbers_right(s.reads, p, false) && owed_right(
                s.reads,
                s.kinds@,
                p.lists.2,
                p.opened.0.spec_plans(),
            )
            &&& places_named(s.reads) && notes_ran(s.reads, s.ran())
            &&& engine_right(
                s.handle,
                s.policy,
                startup.step_rule(),
                startup.opened_from().row_shape,
                s.ran(),
            )
            &&& watermark_right(s.handle, s.reads.collected(), false) && caught_up(
                s.handle,
                s.ran(),
                p.next,
            )
        }),
{
    lemma_opened_numbers(s, o);
    reveal(opened);
    reveal(numbers_right);
    reveal(owed_right);
    reveal(places_named);
    reveal(notes_ran);
    s.handle.lemma_steps();
    super::whole_groups::lemma_whole_now(s.handle.steps());
    reveal(engine_right);
    reveal(watermark_right);
    reveal(caught_up);
}

/// Nobody has asked for anything.
proof fn lemma_opened_clients<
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
        ({
            let emit = s.delivery.emitter();
            &&& queue_right(s.intake, emit, s.handle, s.path.startup().spec_rule_index())
                && places_right(emit, s.reads.waits(), false)
            &&& ends_right(s.ends@, emit, s.reads.waits()) && requests_admitted(
                emit,
                s.handle,
                s.later(),
            ) && gave_right(s.gave@, s.reads, s.handle)
            &&& begun_right(s.begun@, s.table@, emit, false)
        }),
{
    reveal(opened);
    let emit = s.delivery.emitter();
    lemma_none_placed(emit);
    lemma_placed_cover(emit, s.reads.waits());
    reveal(queue_right);
    reveal(asked_opened_rule);
    reveal(places_right);
    reveal(ends_right);
    reveal(gave_right);
    reveal(begun_right);
    assert(requests_admitted(emit, s.handle, s.later())) by {
        reveal(none_preempted);
        assert forall|q: ReqId| #[trigger] later_of(s.later(), q).len() == 0 by {}
        reveal(runs_apart);
        reveal(requests_admitted);
        reveal(reqs_admitted);
        reveal(reqs_aux_inputs_keyed);
    }
}

/// The load took no cell, no buffer part and no word of the block table.
proof fn lemma_opened_records<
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
        written_right(s.written()),
        feed_tables_checked(s.written(), s.handle.steps().schema()),
        request_buffers_right(s.request_buffers, s.kinds@, s.handle.steps().requests()),
{
    lemma_opened_numbers(s, o);
    reveal(opened);
    let (x, kinds, t) = (s.written(), s.kinds@, s.handle.steps().requests());
    assert(kinds.len() == 1 && kinds[0] is Load);
    assert(written_right(x)) by {
        reveal(written_right);
        reveal(notes_written);
        reveal(updates_noted);
        reveal(all_noted);
    }
    // The load is no token record.
    reveal(feed_tables_checked);
    let w = buffer_use_history(kinds, t);
    assert(uses_listed(s.request_buffers.uses(), w.uses)) by {
        reveal(uses_listed);
    }
    assert(inputs_whole(kinds, t)) by {
        reveal(inputs_whole);
    }
    reveal(request_buffers_right);
}

/// **Every clause that does not speak of a run holds of the first state.**
pub(in crate::execution_state) proof fn lemma_open_state<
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
        s.state_holds(),
{
    lemma_opened_engine(s, o);
    lemma_opened_clients(s, o);
    lemma_opened_records(s, o);
    super::values_kept::lemma_opened_values(s, o);
    reveal(opened);
    assert(s.path.view().lists.2.len() == 1) by {
        reveal(written_right);
    }
    super::copies_kept::lemma_opened_copies(s);
    super::super::last_picks::lemma_kept_open(
        s.last_picks,
        s.path.view().lists.2,
        s.path.view().opened.0.spec_plans(),
    );
    assert(tables_vouched(s.path.table(), s.handle.issuer())) by {
        reveal(tables_vouched);
        s.path.lemma_inv_view();
        let steps = InvocationSteps { steps: seq![StepId(0)], names: load_names() };
        coral_runtime_execution::session::path::calls::given::lemma_open_vouched(
            (o.path.0, o.path.1, s.path.view()),
            (o.tables.0, o.tables.1, s.path.table()),
            o.shape,
            steps,
            s.handle.issuer(),
        );
    }
    reveal(passes_right);
    super::pass_names::lemma_rows_none(s.handle, s.kinds@);
    assert(kept_noted(s.later(), s.delivery.history())) by {
        reveal(none_preempted);
        assert forall|q: ReqId| #[trigger] later_of(s.later(), q).len() == 0 by {}
        coral_runtime_plugin::plugin::request_map::resumption::preemption::lemma_none_noted(
            s.later(),
            s.delivery.history(),
        );
    }
    super::stitched::lemma_none_right(
        s.runs,
        s.handle.outputs().client_by_later_run(),
        super::super::preempt::may_resume(s.links()),
        s.delivery.emitter().submitted(),
        s.delivery.emitter().next_id(),
        s.handle.steps().requests(),
        s.path.startup().served().pe().codecs,
    );
    reveal(ExecutionState::state_holds);
}

} // verus!
