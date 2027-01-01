//! **The outputs written down, owed and back, where no record is noted and no output comes**: in
//! another run of the same state, after an admission, after a loss, and after the outputs of
//! requests that are over were dropped. The statements are in `steps::run`, `steps::admit` and
//! `steps::observe`.
//!
//! None of the three calls writes an output down, so `emitted_right` and `outputs_right` stay in a
//! run that goes on (`lemma_outputs_on`). A loss and a drop also leave the records, the steps and
//! the slices alone, which gives `quiet` and `grew` at once (`lemma_collecting_is_quiet`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::tables_stay;
use super::super::clauses::*;
use super::super::steps::admit::*;
use super::super::steps::observe::*;
use super::super::steps::quiet::*;
use super::super::steps::run::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::run_later;
use super::super::*;
use coral_runtime_execution::session::opened_plans::PlanOpened;
#[cfg(verus_keep_ghost)]
use super::handed::{lemma_delivery_later, lemma_own_before, lemma_reqs_same};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::candidates::readout_proved;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::places::lemma_placed_less;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{lemma_hosts_later, lemma_later_parts};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::lemma_later_same;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_same_records, lemma_state};
#[cfg(verus_keep_ghost)]
use super::stitched::{lemma_history_later, lemma_outputs_same, lemma_same_stitched};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::counted::{counts_seen, lemma_seen_later};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::lemma_emitted_later;
#[cfg(verus_keep_ghost)]
use super::counts_seen::lemma_updates_agree;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::{lemma_name_waits, lemma_owed_outputs_awaited};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::steps_ran;
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{records_extend, run_extends};
use coral_spec::serving::request::ReqId;
use coral_spec::execution::run::written::SubmittedInvocation;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Of another run of one state
/// `emitted_right` holds of another run too. It reads the run's plans, arguments and meaning.
pub(crate) proof fn lemma_emitted_alike<B: Backend, K: HostKernel<B>>(
    p: SessionParts<'static, B, K>,
    a: Served,
    b: Served,
    collected: nat,
)
    requires
        alike(a, b),
        emitted_right(p, a, collected),
    ensures
        emitted_right(p, b, collected),
{
    reveal(alike);
    lemma_same_records(a.r, b.r);
    reveal(records_extend);
    assert(p.kinds.is_prefix_of(p.kinds) && p.lists.1.is_prefix_of(p.lists.1));
    lemma_emitted_later(p, p, a, b, collected, collected);
}

// ---------------------------------------------------------------- After a call that writes nothing
// down
/// **What was written down, owed and back stays right of a run that goes on**, when the path only
/// grew and nothing more was written down.
proof fn lemma_outputs_on<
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
        same_steps_run(t.w, w2),
        run_later(t.w, w2),
        path_later(t.old.path.view(), t.new.path.view()),
        t.new.kinds == t.old.kinds && t.new.links() == t.old.links() && t.new.runs == t.old.runs,
        t.new.reads.emitted() == t.old.reads.emitted() && t.old.reads.collected()
            <= t.new.reads.collected(),
        t.old.reads.collected() < t.new.reads.collected() ==> t.new.reads.collected()
            <= t.w.r.invocations.len(),
        forall|k: int|
            t.old.reads.collected() <= k < t.new.reads.collected() ==> #[trigger] counts_seen(
                t.new.session(),
                t.w,
                k,
            ),
    ensures
        emitted_right(t.new.session(), w2, t.new.reads.collected()),
        outputs_right(
            t.old.reads,
            SeenOutputs {
                served: t.new.stitched(w2),
                links: t.old.links(),
                schema: t.old.handle.steps().schema(),
            },
        ),
{
    let (old, new, w) = (t.old, t.new, t.w);
    let v = SeenOutputs {
        served: old.stitched(w),
        links: old.links(),
        schema: old.handle.steps().schema(),
    };
    assert(old.run_holds(w));
    assert(emitted_right(old.session(), w, old.reads.collected()) && outputs_right(old.reads, v))
        by {
        reveal(ExecutionState::run_holds);
    }
    assert(w2.d == w.d && w2.sem == w.sem && w2.r.step_graph == w.r.step_graph
        && w2.r.invocations.len() == w.r.invocations.len()) by {
        reveal(same_steps_run);
    }
    assert(run_extends(w.r, w2.r) && requests_kept(w.m, w2.m)) by {
        reveal(run_later);
    }
    assert(records_extend(w.r.invocations, w2.r.invocations)) by {
        reveal(run_extends);
    }
    lemma_later_parts(old.path.view(), new.path.view());
    lemma_hosts_later(old.path.view(), new.path.view());
    assert(emitted_right(new.session(), w2, new.reads.collected())) by {
        reveal(records_extend);
        assert(old.kinds@.is_prefix_of(old.kinds@));
        assert forall|k: int|
            old.reads.collected() <= k < new.reads.collected() implies #[trigger] counts_seen(
            new.session(),
            w2,
            k,
        ) by {
            assert(counts_seen(new.session(), w, k));
            lemma_seen_later(new.session(), new.session(), w, w2, k);
        }
        lemma_emitted_later(
            old.session(),
            new.session(),
            w,
            w2,
            old.reads.collected(),
            new.reads.collected(),
        );
    }
    lemma_same_stitched::<P, L, R, F, B, K, W>(t, w2);
    lemma_outputs_same(old.reads, v, new.stitched(w2));
}

/// The outputs that still wait came back from their own steps, as before.
proof fn lemma_outputs_less(x: Readouts, y: Readouts, v: SeenOutputs)
    requires
        outputs_right(x, v),
        y.owed() == x.owed(),
        forall|i: int| 0 <= i < y.ready().len() ==> x.ready().contains(#[trigger] y.ready()[i]),
    ensures
        outputs_right(y, v),
{
    reveal(outputs_right);
    assert forall|i: int| 0 <= i < y.ready().len() implies readout_proved(
        v,
        #[trigger] y.ready()[i],
    ) by {
        let j = choose|j: int| 0 <= j < x.ready().len() && x.ready()[j] == y.ready()[i];
        assert(readout_proved(v, x.ready()[j]));
    }
}

/// **A call that at most told the engine what was collected submits nothing and takes nothing
/// back.** The records and the steps are the old ones. Only the path's logs, the readouts, the ends
/// and the reason of a stop may differ.
proof fn lemma_collecting_is_quiet<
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
        t.new == (ExecutionState {
            path: t.new.path,
            reads: t.new.reads,
            ends: t.new.ends,
            handle: t.new.handle,
            fault: t.new.fault,
            late: t.new.late,
            passes: t.new.passes,
            ..t.old
        }),
        t.old.fault is Some ==> t.new.fault == t.old.fault,
        t.new.path.startup() == t.old.path.startup() && path_later(
            t.old.path.view(),
            t.new.path.view(),
        ) && tables_stay(t.old.path.table(), t.new.path.table()),
        path_state(t.new.path.view(), t.new.path.startup().served().d()) && t.new.path.inv(),
        t.new.path.view().lists.0 == t.old.path.view().lists.0 && t.new.path.view().lists.2
            == t.old.path.view().lists.2,
        t.new.path.view().tables == t.old.path.view().tables && t.new.path.view().next
            == t.old.path.view().next,
        t.new.handle.inv() && t.new.handle.steps() == t.old.handle.steps() && t.new.handle.rule()
            == t.old.handle.rule(),
        t.new.handle.name() == t.old.handle.name() && t.new.handle.taken() == t.old.handle.taken(),
        t.new.handle.chain_stores() == t.old.handle.chain_stores() && t.new.handle.issuer()
            == t.old.handle.issuer(),
        t.new.handle.states_name() == t.old.handle.states_name() && t.new.handle.outputs()
            == t.old.handle.outputs(),
        // No end of a copy was told.
        t.old.handle.pages().copy_holds().subset_of(t.new.handle.pages().copy_holds()),
        // And no cached position gets the name of another pass.
        t.new.handle.names_stay(t.old.handle),
        t.new.reads.emitted() == t.old.reads.emitted() && t.old.reads.collected()
            <= t.new.reads.collected(),
        t.passes_kept(),
    ensures
        quiet(t),
        t.new.grew(&t.old),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (old, steps, history) = (
        t.old,
        t.old.handle.steps().step_graph().steps,
        t.old.delivery.history(),
    );
    assert(old.policy.inv(old.handle.name())) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    lemma_reqs_same(old.handle);
    Emitter::lemma_extends_refl(&old.delivery.emitter());
    lemma_history_later(old.delivery.history());
    super::learned_kept::lemma_learned_same(t.old, t.new.handle.steps(), t.w);
    assert(quiet(t)) by {
        reveal(quiet);
        reveal(quiet_beside);
    }
    assert(steps.is_prefix_of(steps));
    assert(old.kinds@.is_prefix_of(old.kinds@));
    assert(old.reads.emitted().is_prefix_of(old.reads.emitted()));
    assert(history.is_prefix_of(history));
    assert(requests_kept(old.table@, old.table@)) by {
        reveal(requests_kept);
    }
    assert(took_later(old.took@, old.took@, old.ran())) by {
        reveal(took_later);
    }
}

/// **The clauses of every run after such a call**: no request got a step, so delivery is right as
/// it was, and each output that waits was waiting before.
proof fn lemma_collecting_keeps_runs<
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
        path_later(t.old.path.view(), t.new.path.view()),
        t.new.path.startup() == t.old.path.startup() && t.new.kinds == t.old.kinds && t.new.delivery
            == t.old.delivery && t.new.runs == t.old.runs,
        t.new.handle.steps() == t.old.handle.steps() && t.new.handle.outputs()
            == t.old.handle.outputs() && t.new.handle.rule() == t.old.handle.rule(),
        t.new.reads.emitted() == t.old.reads.emitted() && t.old.reads.collected()
            <= t.new.reads.collected(),
        t.old.reads.collected() < t.new.reads.collected() ==> t.new.reads.collected()
            <= t.w.r.invocations.len(),
        forall|k: int|
            t.old.reads.collected() <= k < t.new.reads.collected() ==> #[trigger] counts_seen(
                t.new.session(),
                t.w,
                k,
            ),
        t.new.reads.owed() == t.old.reads.owed(),
        forall|i: int|
            0 <= i < t.new.reads.ready().len() ==> t.old.reads.ready().contains(
                #[trigger] t.new.reads.ready()[i],
            ),
    ensures
        own_runs(t),
{
    let (old, new, w) = (t.old, t.new, t.w);
    assert(old.run_holds(w));
    assert(delivery_right(new.delivery, new.handle, old.stitched(w))) by {
        reveal(ExecutionState::run_holds);
        reveal(delivery_right);
    }
    assert forall|w2: Served| #[trigger]
        new.is_run(w2) && same_steps_run(w, w2) && run_later(w, w2) implies {
        &&& emitted_right(new.session(), w2, new.reads.collected())
        &&& outputs_right(
            new.reads,
            SeenOutputs {
                served: new.stitched(w2),
                links: new.links(),
                schema: new.handle.steps().schema(),
            },
        )
        &&& delivery_right(new.delivery, new.handle, new.stitched(w2))
    } by {
        lemma_outputs_on(t, w2);
        lemma_outputs_less(
            old.reads,
            new.reads,
            SeenOutputs {
                served: new.stitched(w2),
                links: new.links(),
                schema: new.handle.steps().schema(),
            },
        );
        lemma_same_stitched::<P, L, R, F, B, K, W>(t, w2);
        lemma_delivery_later::<L::Ops, R, W>(
            new.delivery,
            new.handle,
            old.stitched(w),
            new.stitched(w2),
        );
    }
}

// ---------------------------------------------------------------- An admission
/// The outputs after an admission are the same, in a run with the same steps.
pub(in crate::execution_state) proof fn lemma_admit_outputs<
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
        t.turned(),
        request_admitted(t),
        same_steps_run(t.w, t.w2),
        run_later(t.w, t.w2),
    ensures
        emitted_right(t.new.session(), t.w2, t.new.reads.collected()),
        outputs_right(t.new.reads, t.seen()),
{
    let p = t.old.path.view();
    reveal(request_admitted);
    assert(path_state(p, t.old.path.startup().served().d())) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_state(p, t.old.path.startup().served().d());
    lemma_later_same(p);
    lemma_outputs_on(t, t.w2);
}

/// A loss submits nothing and takes nothing back. The engine knows as finished at least the steps
/// of the records that were collected before.
proof fn lemma_lost_quiet<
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
        lost(t),
    ensures
        quiet(t),
        t.new.grew(&t.old),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (old, new, p1) = (t.old, t.new, t.new.path.view());
    lemma_own_before(old);
    reveal(lost);
    lemma_later_parts(old.path.view(), p1);
    assert(p1.finished_records <= p1.next <= p1.lists.0.len()) by {
        lemma_state(p1, new.path.startup().served().d());
    }
    assert(p1.lists.2.len() == p1.lists.0.len()) by {
        reveal(ExecutionState::state_holds);
        reveal(written_right);
    }
    assert(new.reads.collected() <= p1.finished_records) by {
        reveal(numbers_right);
    }
    assert(old.handle.pages().copy_holds().subset_of(new.handle.pages().copy_holds())) by {
        reveal(coral_runtime_table_checks::request_cells::RequestSlotPages::same_but_completed);
    }
    lemma_collecting_is_quiet(t);
}

/// **What is said of each owed output stays when records that owe nothing were collected**: the
/// list then counts from a later record.
proof fn lemma_owed_less<U>(
    x: Readouts,
    y: Readouts,
    c: nat,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    opened: Seq<PlanOpened<U>>,
)
    requires
        owed_right(x, kinds, records, opened),
        empty_collected(x, y, c),
    ensures
        owed_right(y, kinds, records, opened),
{
    reveal(owed_right);
    assert forall|j: int| 0 <= j < y.flights().len() implies ({
        let (f, k) = (#[trigger] y.flights()[j], y.collected() + j);
        &&& k < kinds.len() && k < records.len()
        &&& f.output_count as int == if opened[records[k].plan as int].spec_plan_host_reads().len()
            > 0 {
            outputs_of(kinds[k])
        } else {
            0
        }
        &&& f.steps_through as nat == steps_ran(records.take(k + 1))
        &&& match f.plan {
            Some(p) => p as nat == records[k].plan && !(kinds[k] is Update),
            None => kinds[k] is Update,
        }
    }) by {
        assert(y.flights()[j] == x.flights()[c + j]);
        assert(y.collected() + j == x.collected() + (c + j));
    }
}

/// The names of the outputs that came back stay too.
proof fn lemma_names_less(x: Readouts, y: Readouts, c: nat)
    requires
        places_named(x),
        empty_collected(x, y, c),
    ensures
        places_named(y),
{
    reveal(places_named);
    assert forall|k: u64, place: nat|
        (#[trigger] y.number_at_place(k, place)) is Some implies x.number_at_place(k, place)
        == y.number_at_place(k, place) && y.output(y.number_at_place(k, place)->0) == x.output(
        y.number_at_place(k, place)->0,
    ) by {}
}

/// What the readouts say of the records after a loss, and that they count no record that the path
/// has not seen finished.
proof fn lemma_lost_reads<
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
        lost(t),
    ensures
        numbers_right(t.new.reads, t.new.path.view(), true),
        places_named(t.new.reads),
        owed_right(
            t.new.reads,
            t.new.kinds@,
            t.new.path.view().lists.2,
            t.new.path.view().opened.0.spec_plans(),
        ),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (x, y, p0, p1) = (t.old.reads, t.new.reads, t.old.path.view(), t.new.path.view());
    lemma_own_before(t.old);
    reveal(lost);
    let c = (y.collected() - x.collected()) as nat;
    assert(p1.opened == p0.opened && p0.finished_records <= p1.finished_records) by {
        lemma_later_parts(p0, p1);
    }
    assert(p1.finished_records <= p1.next) by {
        lemma_state(p1, t.new.path.startup().served().d());
    }
    assert(numbers_right(y, p1, true)) by {
        reveal(numbers_right);
    }
    lemma_names_less(x, y, c);
    lemma_owed_less(x, y, c, t.old.kinds@, p0.lists.2, p0.opened.0.spec_plans());
}

/// The clauses that name no run, after a loss. Of a stopped session's places only one thing is
/// asked: that there are enough.
proof fn lemma_lost_state<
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
        lost(t),
    ensures
        own_state(t.new),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (old, new, y) = (t.old, t.new, t.new.reads);
    let emit = old.delivery.emitter();
    lemma_own_before(old);
    lemma_lost_reads(t);
    reveal(lost);
    assert(new.ran() == old.ran());
    assert(notes_ran(y, new.ran())) by {
        reveal(notes_ran);
    }
    assert(begun_right(new.begun@, new.table@, emit, true)) by {
        reveal(begun_right);
    }
    assert(watermark_right(new.handle, y.collected(), true)) by {
        reveal(watermark_right);
    }
    assert(queue_right(new.intake, emit, new.handle, new.path.startup().spec_rule_index())) by {
        reveal(queue_right);
    }
    assert(places_right(emit, y.waits(), true)) by {
        reveal(places_right);
    }
    assert(requests_admitted(emit, new.handle, new.later())) by {
        reveal(requests_admitted);
    }
    assert(gave_right(new.gave@, y, new.handle)) by {
        reveal(gave_right);
    }
}

/// **A failure keeps every clause.** Of a stopped session the clauses ask only what stays true.
pub(in crate::execution_state) proof fn lemma_lost_all<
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
        lost(t),
    ensures
        quiet(t) && t.new.grew(&t.old),
        own_state(t.new) && own_runs(t),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    lemma_lost_quiet(t);
    lemma_lost_state(t);
    reveal(lost);
    let (x, y) = (t.old.reads, t.new.reads);
    assert forall|i: int| 0 <= i < y.ready().len() implies x.ready().contains(
        #[trigger] y.ready()[i],
    ) by {
        assert(x.ready()[i] == y.ready()[i]);
    }
    // Only updates of the block table were collected, and they have nothing to compare.
    lemma_updates_agree(&t.old, &t.new, t.w, y, (y.collected() - x.collected()) as nat);
    lemma_collecting_keeps_runs(t);
}

// ---------------------------------------------------------------- A drop
/// The path and the engine are untouched by a drop, so it submits nothing and takes nothing back.
proof fn lemma_dropped_quiet<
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
        dropped(t),
    ensures
        quiet(t),
        t.new.grew(&t.old),
        path_later(t.old.path.view(), t.new.path.view()),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (p, d) = (t.old.path.view(), t.old.path.startup().served().d());
    reveal(dropped);
    assert(path_state(p, d) && t.old.path.inv() && t.old.handle.inv()) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    lemma_state(p, d);
    lemma_later_same(p);
    lemma_collecting_is_quiet(t);
}

/// **The places and the ends after a drop**: a request that is served waits for as many outputs as
/// before, and one that is over waits for none.
proof fn lemma_dropped_waits<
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
        dropped(t),
    ensures
        ends_right(t.new.ends@, t.new.delivery.emitter(), t.new.reads.waits()),
        places_right(t.new.delivery.emitter(), t.new.reads.waits(), t.new.fault is Some),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (old, new, x, y, emit) = (t.old, t.new, t.old.reads, t.new.reads, t.old.delivery.emitter());
    lemma_own_before(old);
    reveal(dropped);
    assert forall|q: ReqId| #[trigger] y.waits().count(q) <= x.waits().count(q) by {
        lemma_owed_outputs_awaited(x, q);
    }
    assert(places_right(emit, y.waits(), new.fault is Some)) by {
        reveal(places_right);
        lemma_placed_less(emit, x.waits(), y.waits());
    }
    assert(ends_right(new.ends@, emit, y.waits())) by {
        reveal(ends_right);
        let (e0, e1) = (old.ends@, new.ends@);
        assert forall|i: int| 0 <= i < e1.len() implies emit.end_of(ReqId((#[trigger] e1[i]).0))
            == Some(e1[i].1) by {
            let j = choose|j: int| 0 <= j < e0.len() && e0[j] == e1[i];
            assert(emit.end_of(ReqId(e0[j].0)) == Some(e0[j].1));
        }
        assert forall|q: ReqId| #[trigger]
            y.waits().count(q) > 0 && !emit.request_is_served(q) implies exists|i: int|
            0 <= i < e1.len() && (#[trigger] e1[i]).0 == q.0 by {
            assert(x.waits().count(q) > 0);
            let j = choose|j: int| 0 <= j < e0.len() && (#[trigger] e0[j]).0 == q.0;
            assert(ReqId(e0[j].0) == q);
            assert(e1.contains(e0[j]));
            let i = choose|i: int| 0 <= i < e1.len() && e1[i] == e0[j];
            assert(e1[i].0 == q.0);
        }
    }
}

/// The clauses that name no run, after a drop: a name that is left still stands for the same
/// output.
proof fn lemma_dropped_state<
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
        dropped(t),
    ensures
        own_state(t.new),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (old, new, x, y, p) = (t.old, t.new, t.old.reads, t.new.reads, t.old.path.view());
    lemma_own_before(old);
    lemma_dropped_waits(t);
    reveal(dropped);
    assert(new.ran() == old.ran());
    assert(numbers_right(y, p, new.fault is Some)) by {
        reveal(numbers_right);
    }
    assert(places_named(y)) by {
        reveal(places_named);
        assert forall|k: u64, place: nat|
            (#[trigger] y.number_at_place(k, place)) is Some implies x.number_at_place(k, place)
            == y.number_at_place(k, place) && y.output(y.number_at_place(k, place)->0) is Some
            && x.output(y.number_at_place(k, place)->0) == y.output(
            y.number_at_place(k, place)->0,
        ) by {
            lemma_name_waits(y, k, place);
        }
    }
    assert(notes_ran(y, new.ran())) by {
        reveal(notes_ran);
    }
    assert(owed_right(y, new.kinds@, p.lists.2, p.opened.0.spec_plans())) by {
        reveal(owed_right);
    }
    assert(gave_right(new.gave@, y, new.handle)) by {
        reveal(gave_right);
    }
}

/// **Dropping keeps every clause**: a request that is served waits for the same outputs, and one
/// that is over holds no place.
pub(in crate::execution_state) proof fn lemma_dropped_all<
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
        dropped(t),
    ensures
        quiet(t) && t.new.grew(&t.old),
        own_state(t.new) && own_runs(t),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    lemma_dropped_quiet(t);
    lemma_dropped_state(t);
    reveal(dropped);
    lemma_collecting_keeps_runs(t);
}

} // verus!
