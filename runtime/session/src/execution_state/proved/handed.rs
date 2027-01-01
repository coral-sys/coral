//! **What an admission, a delivery, an end and a refused delivery show**. The statements are in
//! `steps::admit` and `steps::deliver`.
//!
//! The four calls leave the same things alone: the path, the records, the steps with their lines,
//! the slices, and what was written down. That is `calm`, and it gives `quiet`, `grew` and the
//! clauses about the engine at once. `fewer` says the same of the readouts: some of the outputs
//! that waited may be gone. What remains for each call is its clients' part: places, ends and what
//! a request may go on from.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::admit::*;
use super::super::steps::deliver::*;
use super::super::steps::quiet::*;
use super::super::steps::run::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::run_later;
#[cfg(verus_keep_ghost)]
use super::stitched::lemma_same_stitched;
use super::super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::{lemma_more_later, one_more_asked};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::candidates::readout_proved;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::places::{
    each_placed, lemma_no_outs, lemma_out_more, out_reqs, places_cover,
};
use coral_runtime_execution::session::control::deliver::Readout;
use coral_runtime_execution::session::control::{OpList, Outputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::lemma_later_same;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::notes::ready_reqs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::{lemma_name_waits, lemma_output_numbered};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::lemma_table_drawn;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::steps_right;
use coral_runtime_output_streams::emit::Emitter;
use coral_spec::serving::request::ReqId;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the four calls leave alone
/// **What the call left alone**: the path, the session's own lists, the steps with their lines, the
/// slices and what the engine knows has finished. The emitter is the same one, and the lineage
/// still has every request that it had.
spec fn calm<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    let (old, new, h0, h1) = (t.old, t.new, t.old.handle, t.new.handle);
    &&& new.path == old.path && new.policy == old.policy && new.intake == old.intake
        && new.request_buffers == old.request_buffers && new.fault == old.fault && new.last_picks
        == old.last_picks
    &&& new.kinds == old.kinds && new.table == old.table && new.took == old.took && new.session_num
        == old.session_num && new.passes == old.passes && new.recurrent_states
        == old.recurrent_states && new.copying == old.copying && new.runs == old.runs
    &&& own_quiet(old.own, new.own, (old.reads.collected() as nat, new.reads.collected() as nat))
    &&& h1.inv() && h1.name() == h0.name() && h1.states_name() == h0.states_name() && h1.rule()
        == h0.rule() && h1.pages() == h0.pages()
    &&& h1.broken() == h0.broken() && h1.chain_stores() == h0.chain_stores() && h1.issuer()
        == h0.issuer() && h1.outputs().client_by_later_run() == h0.outputs().client_by_later_run()
        && h1.steps().same_steps(h0.steps())
    &&& reqs_later(h0.steps().requests(), h1.steps().requests()) && forall|q: ReqId| #[trigger]
        h0.steps().requests().reqs.contains_key(q) ==> h1.steps().requests().reqs.contains_key(q)
            && h1.steps().requests().reqs[q] == h0.steps().requests().reqs[q]
    &&& new.delivery.emitter().extends(&old.delivery.emitter())
        && old.delivery.history().is_prefix_of(new.delivery.history())
    &&& forall|q: ReqId| #[trigger]
        h1.steps().requests().reqs.contains_key(q) ==> h0.steps().requests().reqs.contains_key(q)
            || new.delivery.emitter().submitted().contains_key(q)
            && h1.steps().requests().reqs[q].delivered.len()
            == 0
        // A request that was admitted in the call names the rule that was opened.
    &&& forall|q: ReqId| #[trigger]
        new.delivery.emitter().admitted().contains_key(q)
            && !old.delivery.emitter().admitted().contains_key(q)
            ==> new.delivery.emitter().admitted()[q].input.rule
            == old.path.startup().spec_rule_index()
}

/// **What the call left of the readouts**: some outputs that waited may be gone, or a name that was
/// given out. Everything else is as it was.
spec fn fewer(x: Readouts, y: Readouts) -> bool {
    &&& readouts_holds(y)
    &&& y.collected() == x.collected() && y.next_record() == x.next_record() && y.flights()
        == x.flights() && y.owed() == x.owed()
    &&& y.emitted() == x.emitted() && y.notes() == x.notes() && y.next_number() == x.next_number()
    &&& forall|n: u64| (#[trigger] y.output(n)) is Some ==> y.output(n) == x.output(n)
    &&& forall|k: u64, p: nat|
        (#[trigger] y.number_at_place(k, p)) is Some ==> y.number_at_place(k, p)
            == x.number_at_place(k, p)
    &&& forall|i: int| 0 <= i < y.ready().len() ==> x.ready().contains(#[trigger] y.ready()[i])
}

/// A lineage has the same requests as itself.
pub(super) proof fn lemma_reqs_same<O: OpList, R: StepRule<O>>(h: EngineHandle<O, R>)
    ensures
        reqs_later(h.steps().requests(), h.steps().requests()),
{
    reveal(reqs_later);
}

/// A path that a call leaves alone is later than itself.
proof fn lemma_path_same<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        p.sides.inv(),
        path_later(p, p),
{
    lemma_state(p, d);
    lemma_later_same(p);
}

/// The clauses that a call shows by itself held before it.
pub(super) proof fn lemma_own_before<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        s.state_holds(),
    ensures
        own_state(s),
{
    s.lemma_readouts_holds();
    s.lemma_numbers_right();
    s.lemma_places_named();
    s.lemma_notes_ran();
    s.lemma_begun_right();
    s.lemma_owed_right();
    s.lemma_ends_right();
    s.lemma_watermark_right();
    s.lemma_queue_right();
    s.lemma_places_right();
    s.lemma_requests_admitted();
    s.lemma_gave_right();
}

/// Such a call submits nothing and takes nothing back.
proof fn lemma_calm_quiet<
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
        calm(t),
        fewer(t.old.reads, t.new.reads),
    ensures
        quiet(t),
        t.new.grew(&t.old),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (old, new, p) = (t.old, t.new, t.old.path.view());
    assert(path_state(p, old.path.startup().served().d()) && old.path.inv() && old.policy.inv(
        old.handle.name(),
    )) by {
        old.lemma_path_state();
        old.lemma_path_inv();
        old.lemma_engine_right();
        reveal(engine_right);
    }
    lemma_path_same(p, old.path.startup().served().d());
    assert(quiet(t)) by {
        reveal(quiet);
        reveal(quiet_beside);
    }
    let steps = old.handle.steps().step_graph().steps;
    assert(steps.is_prefix_of(steps));
    assert(old.kinds@.is_prefix_of(old.kinds@));
    assert(old.reads.emitted().is_prefix_of(old.reads.emitted()));
    assert(requests_kept(old.table@, old.table@)) by {
        reveal(requests_kept);
    }
    assert(took_later(old.took@, old.took@, old.ran())) by {
        reveal(took_later);
    }
}

/// The clauses about the readouts, from the same ones before the call: a name that is still there
/// stands for the same output.
proof fn lemma_fewer_right<B: Backend, K: HostKernel<B>>(
    x: Readouts,
    y: Readouts,
    p: PathView<B, K>,
    kinds: Seq<SubmittedAs>,
    stopped: bool,
)
    requires
        fewer(x, y),
        numbers_right(x, p, stopped),
        places_named(x),
        owed_right(x, kinds, p.lists.2, p.opened.0.spec_plans()),
    ensures
        numbers_right(y, p, stopped),
        places_named(y),
        owed_right(y, kinds, p.lists.2, p.opened.0.spec_plans()),
{
    assert(numbers_right(y, p, stopped)) by {
        reveal(numbers_right);
    }
    assert(owed_right(y, kinds, p.lists.2, p.opened.0.spec_plans())) by {
        reveal(owed_right);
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
}

/// The clauses about the readouts and the engine, and that the clients' queue serves what the
/// session admits.
proof fn lemma_calm_state<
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
        calm(t),
        fewer(t.old.reads, t.new.reads),
    ensures
        ({
            let (s, p, stopped) = (t.new, t.new.path.view(), t.new.fault is Some);
            &&& readouts_holds(s.reads) && numbers_right(s.reads, p, stopped) && places_named(
                s.reads,
            ) && notes_ran(s.reads, s.ran())
            &&& owed_right(s.reads, s.kinds@, p.lists.2, p.opened.0.spec_plans())
            &&& watermark_right(s.handle, s.reads.collected(), stopped)
            &&& queue_right(
                s.intake,
                s.delivery.emitter(),
                s.handle,
                s.path.startup().spec_rule_index(),
            )
        }),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (old, new, p) = (t.old, t.new, t.old.path.view());
    let (e0, e1, rule, stopped) = (
        old.delivery.emitter(),
        new.delivery.emitter(),
        old.path.startup().spec_rule_index(),
        old.fault is Some,
    );
    lemma_own_before(old);
    lemma_fewer_right(old.reads, new.reads, p, old.kinds@, stopped);
    assert(new.ran() == old.ran());
    assert(notes_ran(new.reads, new.ran())) by {
        reveal(notes_ran);
    }
    assert(watermark_right(new.handle, new.reads.collected(), stopped)) by {
        reveal(watermark_right);
    }
    Emitter::lemma_extends_next(&e0, &e1);
    Emitter::lemma_extends_admitted(&e0, &e1);
    assert(queue_right(new.intake, e1, new.handle, rule)) by {
        reveal(queue_right);
        reveal(asked_opened_rule);
    }
}

// ---------------------------------------------------------------- Of a run
/// **What delivery keeps of one run holds of a later one**, when no request got a step.
pub(in crate::execution_state) proof fn lemma_delivery_later<O: OpList, R: StepRule<O>, W>(
    out: Delivery<R::ReqState, W>,
    h: EngineHandle<O, R>,
    w: Served,
    w2: Served,
)
    requires
        delivery_right(out, h, w),
        run_later(w, w2),
        w2.m == w.m,
    ensures
        delivery_right(out, h, w2),
{
    reveal(delivery_right);
    reveal(run_later);
    out.lemma_records::<O, R>(&h.outputs(), &h.rule(), h.steps().schema(), w);
    out.lemma_later::<O, R>(&h.outputs(), &h.rule(), h.steps().schema(), w, w2);
}

/// The outputs that still wait came back from their own steps, as before.
proof fn lemma_outputs_fewer(x: Readouts, y: Readouts, v: SeenOutputs)
    requires
        fewer(x, y),
        outputs_right(x, v),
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

/// **A run of the state after the call was one of the state before it**, so what the invariant said
/// of it is there: the outputs written down, owed and back.
proof fn lemma_run_before<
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
        calm(t),
        fewer(t.old.reads, t.new.reads),
        t.new.handle.steps() == t.old.handle.steps(),
        t.new.is_run(w2),
    ensures
        t.old.is_run(w2),
        emitted_right(t.new.session(), w2, t.new.reads.collected()),
        outputs_right(
            t.new.reads,
            SeenOutputs {
                served: t.new.stitched(w2),
                links: t.new.links(),
                schema: t.new.handle.steps().schema(),
            },
        ),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (old, new) = (t.old, t.new);
    let v = SeenOutputs {
        served: new.stitched(w2),
        links: new.links(),
        schema: new.handle.steps().schema(),
    };
    assert(new.links() == old.links() && new.ran() == old.ran() && new.session() == old.session()
        && new.stitched(w2) == old.stitched(w2));
    assert(old.is_run(w2)) by {
        reveal(ExecutionState::is_run);
    }
    assert(old.run_holds(w2));
    assert(emitted_right(old.session(), w2, old.reads.collected()) && outputs_right(old.reads, v))
        by {
        reveal(ExecutionState::run_holds);
    }
    lemma_outputs_fewer(old.reads, new.reads, v);
}

/// **The clauses of every run after the call**, when delivery is right for the run that the call
/// was told of.
proof fn lemma_calm_runs<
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
        calm(t),
        fewer(t.old.reads, t.new.reads),
        t.new.handle.steps() == t.old.handle.steps(),
        delivery_right(t.new.delivery, t.new.handle, t.old.stitched(t.w)),
    ensures
        own_runs(t),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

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
        lemma_run_before(t, w2);
        lemma_same_stitched::<P, L, R, F, B, K, W>(t, w2);
        lemma_delivery_later::<L::Ops, R, W>(
            t.new.delivery,
            t.new.handle,
            t.old.stitched(t.w),
            t.new.stitched(w2),
        );
    }
}

// ---------------------------------------------------------------- The clients' part
/// The two counts of the requests of `outs` are one: the places' (`out_reqs`) and the readouts'
/// (`ready_reqs`).
pub(in crate::execution_state) proof fn lemma_same_reqs(outs: Seq<Readout>)
    ensures
        out_reqs(outs) == ready_reqs(outs),
    decreases outs.len(),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    let reqs = Seq::new(outs.len(), |i: int| outs[i].note.req);
    if outs.len() == 0 {
        lemma_no_outs(outs);
        assert(reqs.to_multiset().len() == 0);
        assert(ready_reqs(outs) =~= Multiset::<ReqId>::empty());
    } else {
        let (less, x) = (outs.drop_last(), outs.last());
        lemma_same_reqs(less);
        lemma_out_more(less, x);
        assert(less.push(x) =~= outs);
        assert(reqs =~= Seq::new(less.len(), |i: int| less[i].note.req).push(x.note.req));
        assert(ready_reqs(outs) =~= ready_reqs(less).insert(x.note.req));
    }
}

/// **What is noted of how the ended requests ended stays right**: the notes of the others are the
/// old ones, and `q`'s end is noted if an output of it still waits.
proof fn lemma_ends_kept<S, W>(
    ends: (Seq<(u64, End)>, Seq<(u64, End)>),
    e0: Emitter<S, W>,
    e1: Emitter<S, W>,
    x: Readouts,
    y: Readouts,
    q: ReqId,
)
    requires
        ends_right(ends.0, e0, x.waits()),
        request_ends_updated(ends.0, ends.1, e1, y, q),
        forall|p: ReqId| p != q ==> #[trigger] e1.request_is_served(p) == e0.request_is_served(p),
        forall|p: ReqId| #[trigger] e0.end_of(p) is Some ==> e1.end_of(p) == e0.end_of(p),
        forall|p: ReqId| #[trigger] y.waits().count(p) <= x.waits().count(p),
    ensures
        ends_right(ends.1, e1, y.waits()),
{
    reveal(ends_right);
    let (old, new) = ends;
    assert forall|i: int| 0 <= i < new.len() implies e1.end_of(ReqId((#[trigger] new[i]).0))
        == Some(new[i].1) by {
        if old.contains(new[i]) {
            let j = choose|j: int| 0 <= j < old.len() && old[j] == new[i];
            assert(e0.end_of(ReqId(old[j].0)) == Some(old[j].1));
        } else {
            assert(ReqId(new[i].0) == q);
        }
    }
    assert forall|p: ReqId| #[trigger]
        y.waits().count(p) > 0 && !e1.request_is_served(p) implies exists|i: int|
        0 <= i < new.len() && (#[trigger] new[i]).0 == p.0 by {
        if p != q {
            assert(!e0.request_is_served(p) && x.waits().count(p) > 0);
            let j = choose|j: int| 0 <= j < old.len() && (#[trigger] old[j]).0 == p.0;
            assert(ReqId(old[j].0) == p);
            assert(new.contains(old[j]));
            let i = choose|i: int| 0 <= i < new.len() && new[i] == old[j];
            assert(new[i].0 == p.0);
        }
    }
}

/// **A request of the table that is served after the call was served before it**: it was admitted,
/// and one that is over stays over.
proof fn lemma_served_before<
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
        calm(t),
        delivery_right(t.new.delivery, t.new.handle, t.old.stitched(t.w)),
    ensures
        forall|p: ReqId|
            t.old.table@.contains_key(p) && #[trigger] t.new.delivery.emitter().request_is_served(p)
                ==> t.old.delivery.emitter().request_is_served(p),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (d0, d1, h0, h1, w) = (t.old.delivery, t.new.delivery, t.old.handle, t.new.handle, t.w);
    let (e0, e1, rule) = (d0.emitter(), d1.emitter(), t.old.path.startup().step_rule());
    assert(w.m == t.old.table@) by {
        reveal(ExecutionState::is_run);
    }
    assert(t.old.run_holds(w));
    assert(delivery_right(d0, h0, t.old.stitched(w)) && requests_right(h0.steps(), w, rule)) by {
        reveal(ExecutionState::run_holds);
    }
    assert(forall|p: ReqId| #[trigger]
        w.m.contains_key(p) ==> h0.steps().requests().reqs.contains_key(p)) by {
        reveal(requests_right);
        reveal(steps_right);
        lemma_table_drawn(w, R::links(rule.words()), h0.steps().requests());
    }
    lemma_own_before(t.old);
    assert(h0.inv()) by {
        t.old.lemma_engine_right();
        reveal(engine_right);
    }
    // Each number of the table was drawn before the call; so one that is admitted after it was
    // admitted before it.
    assert(forall|p: ReqId| #[trigger] w.m.contains_key(p) ==> p.0 < e0.next_id()) by {
        reveal(requests_admitted);
        h0.lemma_steps();
        h0.steps().lemma_ids_below();
    }
    assert(e1.extends(&e0)) by {
        reveal(calm);
    }
    assert(e0.inv(&h0.rule()) && e1.inv(&h0.rule())) by {
        reveal(delivery_right);
        d0.lemma_emit::<L::Ops, R>(
            &h0.outputs(),
            &h0.rule(),
            h0.steps().schema(),
            t.old.stitched(w),
        );
        d1.lemma_emit::<L::Ops, R>(
            &h1.outputs(),
            &h1.rule(),
            h1.steps().schema(),
            t.old.stitched(w),
        );
    }
    assert forall|p: ReqId|
        t.old.table@.contains_key(p) && #[trigger] e1.request_is_served(
            p,
        ) implies e0.request_is_served(p) by {
        if !e0.request_is_served(p) {
            e1.lemma_live_admitted::<L::Ops, R>(&h0.rule(), p);
            Emitter::lemma_extends_admitted(&e0, &e1);
            e1.lemma_submitted(p);
            assert(e0.submitted().contains_key(p));
            e0.lemma_submitted(p);
            Emitter::lemma_over_stays(&e0, &e1, &h0.rule(), p);
        }
    }
}

/// **The note of which step gave each request its first output stays right**, when the notes left
/// are those of the requests that are still served.
proof fn lemma_begun_kept<S, W>(
    begun: (Map<u64, usize>, Map<u64, usize>),
    table: RequestMap,
    e0: Emitter<S, W>,
    e1: Emitter<S, W>,
    stopped: bool,
)
    requires
        begun_right(begun.0, table, e0, stopped),
        forall|r: u64| #[trigger]
            begun.1.contains_key(r) ==> begun.0.contains_key(r) && begun.1[r] == begun.0[r]
                && e1.request_is_served(ReqId(r)),
        forall|r: u64| #[trigger]
            begun.0.contains_key(r) && e1.request_is_served(ReqId(r)) ==> begun.1.contains_key(r),
        forall|p: ReqId|
            table.contains_key(p) && #[trigger] e1.request_is_served(p) ==> e0.request_is_served(p),
    ensures
        begun_right(begun.1, table, e1, stopped),
{
    reveal(begun_right);
    if !stopped {
        assert forall|p: ReqId| #[trigger]
            table.contains_key(p) && e1.request_is_served(p) implies begun.1.contains_key(p.0) by {
            assert(e0.request_is_served(p) && begun.0.contains_key(p.0));
            assert(ReqId(p.0) == p);
        }
    }
}

/// The same, after a call for request `q` that dropped its note if it is over
/// (`first_output_steps_updated`).
proof fn lemma_begun_after<S, W>(
    d: (Delivery<S, W>, Delivery<S, W>),
    begun: (Map<u64, usize>, Map<u64, usize>),
    table: RequestMap,
    stopped: bool,
    q: ReqId,
)
    requires
        begun_right(begun.0, table, d.0.emitter(), stopped),
        first_output_steps_updated(begun.0, begun.1, d.1.emitter(), q),
        queues_same(d.0, d.1, q),
        forall|p: ReqId|
            table.contains_key(p) && #[trigger] d.1.emitter().request_is_served(p)
                ==> d.0.emitter().request_is_served(p),
    ensures
        begun_right(begun.1, table, d.1.emitter(), stopped),
{
    let (e0, e1) = (d.0.emitter(), d.1.emitter());
    assert forall|r: u64| #[trigger] begun.1.contains_key(r) implies begun.0.contains_key(r)
        && begun.1[r] == begun.0[r] && e1.request_is_served(ReqId(r)) by {
        reveal(begun_right);
        assert(begun.0.contains_key(r) && e0.request_is_served(ReqId(r)));
        assert(ReqId(r) == q <==> r == q.0);
    }
    lemma_begun_kept(begun, table, e0, e1, stopped);
}

/// **What the requests may go on from stays right**: the others' is unchanged, and each number
/// noted for `q` names nothing that waits.
proof fn lemma_gave_kept<O: OpList, R: StepRule<O>>(
    gave: (Map<u64, Vec<(u64, usize)>>, Map<u64, Vec<(u64, usize)>>),
    x: Readouts,
    y: Readouts,
    h0: EngineHandle<O, R>,
    h1: EngineHandle<O, R>,
    q: ReqId,
)
    requires
        gave_right(gave.0, x, h0),
        gave.1.remove(q.0) == gave.0.remove(q.0),
        h1.outputs().table().remove(q.0) == h0.outputs().table().remove(q.0),
        y.next_number() == x.next_number(),
        forall|n: u64| (#[trigger] y.output(n)) is Some ==> y.output(n) == x.output(n),
        gave.1.contains_key(q.0) ==> forall|i: int|
            0 <= i < gave.1[q.0]@.len() ==> {
                let z = #[trigger] gave.1[q.0]@[i];
                z.0 < y.next_number() && y.output(z.0) is None && h1.outputs().of_step(
                    q,
                    StepId(z.1 as nat),
                ) is Some
            },
    ensures
        gave_right(gave.1, y, h1),
{
    reveal(gave_right);
    Outputs::lemma_others_kept(&h1.outputs(), &h0.outputs(), q);
    let (g0, g1) = gave;
    assert forall|r: u64, i: int| g1.contains_key(r) && 0 <= i < g1[r]@.len() implies ({
        let z = #[trigger] g1[r]@[i];
        &&& z.0 < y.next_number() && y.output(z.0) is None
        &&& h1.outputs().of_step(ReqId(r), StepId(z.1 as nat)) is Some
    }) by {
        if r != q.0 {
            assert(g1.remove(q.0).contains_key(r) && g1.remove(q.0)[r] == g1[r]);
            assert(g0.remove(q.0).contains_key(r) && g0.remove(q.0)[r] == g0[r]);
            let z = g0[r]@[i];
            assert(z.0 < x.next_number() && x.output(z.0) is None);
            assert(ReqId(r) != q);
            assert(h1.outputs().of_step(ReqId(r), StepId(z.1 as nat)) == h0.outputs().of_step(
                ReqId(r),
                StepId(z.1 as nat),
            ));
        } else {
            assert(ReqId(r) == q);
        }
    }
}

// ---------------------------------------------------------------- An admission
/// An admission leaves alone what `calm` says. The lineage has the requests that it had, since each
/// one registered was admitted.
proof fn lemma_admit_calm<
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
        request_admitted(t),
    ensures
        calm(t),
        fewer(t.old.reads, t.new.reads),
        delivery_right(t.new.delivery, t.new.handle, t.old.stitched(t.w)),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    reveal(delivery_right);
    lemma_own_before(t.old);
    reveal(request_admitted);
    reveal(requests_admitted);
    let (e0, e1, r0, r1) = (
        t.old.delivery.emitter(),
        t.new.delivery.emitter(),
        t.old.handle.steps().requests(),
        t.new.handle.steps().requests(),
    );
    lemma_more_later(e0.admitted(), e1.admitted(), e0.next_id(), r0, r1);
    reveal(one_more_asked);
    let h = t.old.delivery.history();
    reveal(one_more_asked);
    assert forall|q: ReqId| #[trigger]
        t.new.handle.steps().requests().reqs.contains_key(
            q,
        ) implies t.old.handle.steps().requests().reqs.contains_key(q)
        || t.new.delivery.emitter().submitted().contains_key(q) by {
        t.new.delivery.emitter().lemma_submitted(q);
    }
    assert(h.is_prefix_of(h));
}

/// It submits nothing, and no call takes anything back.
pub(in crate::execution_state) proof fn lemma_admit_quiet<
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
        request_admitted(t),
    ensures
        quiet(t),
        t.new.grew(&t.old),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    lemma_admit_calm(t);
    lemma_calm_quiet(t);
}

/// The readouts are the same, the queue serves the same, and the new request holds no place.
pub(in crate::execution_state) proof fn lemma_admit_state<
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
        request_admitted(t),
    ensures
        own_state(t.new),
{
    let (old, new) = (t.old, t.new);
    let (e0, e1, waits, stopped) = (
        old.delivery.emitter(),
        new.delivery.emitter(),
        old.reads.waits(),
        old.fault is Some,
    );
    lemma_admit_calm(t);
    lemma_calm_state(t);
    lemma_own_before(old);
    reveal(request_admitted);
    // A request that is not served after the call was not served before it, so its end is noted.
    assert(ends_right(new.ends@, e1, waits)) by {
        reveal(ends_right);
        assert forall|i: int| 0 <= i < new.ends@.len() implies e1.end_of(
            ReqId((#[trigger] new.ends@[i]).0),
        ) == Some(new.ends@[i].1) by {
            assert(e0.end_of(ReqId(old.ends@[i].0)) == Some(old.ends@[i].1));
        }
        assert forall|q: ReqId| #[trigger]
            waits.count(q) > 0 && !e1.request_is_served(q) implies exists|i: int|
            0 <= i < new.ends@.len() && (#[trigger] new.ends@[i]).0 == q.0 by {
            assert(!e0.request_is_served(q));
        }
    }
    lemma_served_before(t);
    assert(begun_right(new.begun@, new.table@, e1, stopped)) by {
        assert forall|r: u64| #[trigger] old.begun@.contains_key(r) implies e1.request_is_served(
            ReqId(r),
        ) by {
            reveal(begun_right);
            assert(e0.request_is_served(ReqId(r)));
        }
        lemma_begun_kept((old.begun@, new.begun@), old.table@, e0, e1, stopped);
    }
    assert(places_right(e1, waits, stopped)) by {
        reveal(places_right);
    }
    assert(requests_admitted(e1, new.handle, new.later())) by {
        reveal(requests_admitted);
        assert(preempt::runs_right(
            old.runs,
            old.handle.outputs().client_by_later_run(),
            preempt::may_resume(old.links()),
            e0.submitted(),
            e0.next_id(),
        )) by {
            old.lemma_runs_right();
        }
        reveal(preempt::runs_right);
        reveal(one_more_asked);
        lemma_more_admitted(
            e0.admitted(),
            e1.admitted(),
            old.later(),
            e0.next_id(),
            old.handle.steps().requests(),
            new.handle.steps().requests(),
        );
    }
    assert(gave_right(new.gave@, new.reads, new.handle)) by {
        reveal(gave_right);
    }
}

/// Nothing was delivered to the new request, and the table does not have it.
pub(in crate::execution_state) proof fn lemma_admit_delivery<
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
        delivery_right(t.new.delivery, t.new.handle, t.new.stitched(t.w2)),
{
    lemma_admit_calm(t);
    lemma_same_stitched::<P, L, R, F, B, K, W>(t, t.w2);
    lemma_delivery_later::<L::Ops, R, W>(
        t.new.delivery,
        t.new.handle,
        t.old.stitched(t.w),
        t.new.stitched(t.w2),
    );
}

// ---------------------------------------------------------------- A delivery
/// A delivery leaves alone what `calm` says.
proof fn lemma_handed_calm<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, ids: Seq<u64>, outs: Seq<Readout>)
    requires
        t.before(),
        handed(t, ids, outs),
    ensures
        calm(t),
        fewer(t.old.reads, t.new.reads),
        delivery_right(t.new.delivery, t.new.handle, t.old.stitched(t.w)),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    reveal(delivery_right);
    reveal(handed);
    lemma_reqs_same(t.old.handle);
}

/// A delivery submits nothing, and no call takes anything back.
pub(in crate::execution_state) proof fn lemma_handed_quiet<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, ids: Seq<u64>, outs: Seq<Readout>)
    requires
        t.before(),
        handed(t, ids, outs),
    ensures
        quiet(t),
        t.new.grew(&t.old),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    lemma_handed_calm(t, ids, outs);
    lemma_calm_quiet(t);
}

/// The places of the outputs that left are used or given back; the others' are still held.
proof fn lemma_handed_places<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, ids: Seq<u64>, outs: Seq<Readout>)
    requires
        t.before(),
        handed(t, ids, outs),
    ensures
        places_right(t.new.delivery.emitter(), t.new.reads.waits(), t.new.fault is Some),
{
    let (e0, rest) = (t.old.delivery.emitter(), t.new.reads.waits());
    lemma_own_before(t.old);
    lemma_same_reqs(outs);
    reveal(handed);
    reveal(places_right);
    assert(t.old.reads.waits() == rest.add(out_reqs(outs)));
    assert(places_cover(e0, rest.add(out_reqs(outs))) && each_placed(e0, rest.add(out_reqs(outs))));
}

/// The numbers noted for the request are those of the outputs that left, so they name nothing that
/// waits.
proof fn lemma_handed_gave<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, ids: Seq<u64>, outs: Seq<Readout>)
    requires
        t.before(),
        handed(t, ids, outs),
    ensures
        gave_right(t.new.gave@, t.new.reads, t.new.handle),
{
    let (x, y, h1, q, g1) = (t.old.reads, t.new.reads, t.new.handle, outs[0].note.req, t.new.gave@);
    lemma_own_before(t.old);
    reveal(handed);
    if g1.contains_key(q.0) {
        assert forall|i: int| 0 <= i < g1[q.0]@.len() implies ({
            let z = #[trigger] g1[q.0]@[i];
            z.0 < y.next_number() && y.output(z.0) is None && h1.outputs().of_step(
                q,
                StepId(z.1 as nat),
            ) is Some
        }) by {
            let n = g1[q.0]@[i].0;
            let j = choose|j: int| 0 <= j < ids.len() && ids[j] == n;
            assert(x.output(ids[j]) == Some(outs[j]));
            lemma_output_numbered(x, n);
        }
    }
    lemma_gave_kept((t.old.gave@, g1), x, y, t.old.handle, h1, q);
}

/// **The places of the outputs that left are used or given back** (`lemma_placed_part`), and the
/// numbers of what the request may go on from name nothing that waits.
pub(in crate::execution_state) proof fn lemma_handed_state<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, ids: Seq<u64>, outs: Seq<Readout>)
    requires
        t.before(),
        handed(t, ids, outs),
    ensures
        own_state(t.new),
{
    let (old, new) = (t.old, t.new);
    let (e0, e1, q) = (old.delivery.emitter(), new.delivery.emitter(), outs[0].note.req);
    lemma_handed_calm(t, ids, outs);
    lemma_calm_state(t);
    lemma_handed_places(t, ids, outs);
    lemma_handed_gave(t, ids, outs);
    lemma_own_before(old);
    reveal(handed);
    assert(requests_admitted(e1, new.handle, new.later())) by {
        reveal(requests_admitted);
    }
    assert forall|p: ReqId| #[trigger] new.reads.waits().count(p) <= old.reads.waits().count(p) by {
        assert(old.reads.waits().count(p) == new.reads.waits().count(p) + ready_reqs(outs).count(
            p,
        ));
    }
    lemma_ends_kept((old.ends@, new.ends@), e0, e1, old.reads, new.reads, q);
    lemma_served_before(t);
    lemma_begun_after(
        (old.delivery, new.delivery),
        (old.begun@, new.begun@),
        old.table@,
        old.fault is Some,
        q,
    );
}

/// **The delivery is right for the run**, since every output taken had come back from its own step
/// (`outputs_right` of the state before) and had its place; and the outputs that stay are the old
/// ones.
pub(in crate::execution_state) proof fn lemma_handed_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, ids: Seq<u64>, outs: Seq<Readout>)
    requires
        t.turned(),
        handed(t, ids, outs),
        same_steps_run(t.w, t.w2),
        run_later(t.w, t.w2),
    ensures
        emitted_right(t.new.session(), t.w2, t.new.reads.collected()),
        outputs_right(t.new.reads, t.seen()),
        delivery_right(t.new.delivery, t.new.handle, t.new.stitched(t.w2)),
{
    lemma_handed_calm(t, ids, outs);
    assert(t.new.handle.steps() == t.old.handle.steps()) by {
        reveal(handed);
    }
    lemma_run_before(t, t.w2);
    lemma_same_stitched::<P, L, R, F, B, K, W>(t, t.w2);
    lemma_delivery_later::<L::Ops, R, W>(
        t.new.delivery,
        t.new.handle,
        t.old.stitched(t.w),
        t.new.stitched(t.w2),
    );
}

// ---------------------------------------------------------------- An end
/// The end of a request leaves alone what `calm` says.
proof fn lemma_left_calm<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, q: ReqId)
    requires
        t.before(),
        request_ended(t, q),
    ensures
        calm(t),
        fewer(t.old.reads, t.new.reads),
        delivery_right(t.new.delivery, t.new.handle, t.old.stitched(t.w)),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    reveal(delivery_right);
    lemma_own_before(t.old);
    reveal(request_ended);
    lemma_reqs_same(t.old.handle);
    let h = t.old.delivery.history();
    assert(h.is_prefix_of(h));
}

/// The clauses without a run after the end of a request.
proof fn lemma_left_state<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, q: ReqId)
    requires
        t.before(),
        request_ended(t, q),
    ensures
        own_state(t.new),
{
    let (old, new) = (t.old, t.new);
    let (e0, e1) = (old.delivery.emitter(), new.delivery.emitter());
    lemma_left_calm(t, q);
    lemma_calm_state(t);
    lemma_own_before(old);
    reveal(request_ended);
    assert(places_right(e1, new.reads.waits(), new.fault is Some)) by {
        reveal(places_right);
    }
    assert(requests_admitted(e1, new.handle, new.later())) by {
        reveal(requests_admitted);
    }
    lemma_ends_kept((old.ends@, new.ends@), e0, e1, old.reads, new.reads, q);
    lemma_served_before(t);
    lemma_begun_after(
        (old.delivery, new.delivery),
        (old.begun@, new.begun@),
        old.table@,
        old.fault is Some,
        q,
    );
    assert(new.gave@.remove(q.0) =~= old.gave@.remove(q.0));
    lemma_gave_kept((old.gave@, new.gave@), old.reads, new.reads, old.handle, new.handle, q);
}

/// **The end of a request keeps every clause.** It works after a stop too.
pub(in crate::execution_state) proof fn lemma_left_all<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, q: ReqId)
    requires
        t.before(),
        request_ended(t, q),
    ensures
        quiet(t) && t.new.grew(&t.old),
        own_state(t.new) && own_runs(t),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    lemma_left_calm(t, q);
    lemma_calm_quiet(t);
    lemma_left_state(t, q);
    assert(t.new.handle.steps() == t.old.handle.steps()) by {
        reveal(request_ended);
    }
    lemma_calm_runs(t);
}

// ---------------------------------------------------------------- Outputs that were put back
/// Putting outputs back leaves alone what `calm` says, and so does giving a name out.
proof fn lemma_put_back_calm<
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
        readouts_kept(t),
    ensures
        calm(t),
        fewer(t.old.reads, t.new.reads),
        delivery_right(t.new.delivery, t.new.handle, t.old.stitched(t.w)),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    reveal(delivery_right);
    reveal(readouts_kept);
    lemma_reqs_same(t.old.handle);
    Emitter::lemma_extends_refl(&t.old.delivery.emitter());
    let h = t.old.delivery.history();
    assert(h.is_prefix_of(h));
}

/// The clauses without a run after outputs were put back.
proof fn lemma_put_back_state<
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
        readouts_kept(t),
    ensures
        own_state(t.new),
{
    let (old, new) = (t.old, t.new);
    lemma_put_back_calm(t);
    lemma_calm_state(t);
    lemma_own_before(old);
    reveal(readouts_kept);
    assert(requests_admitted(new.delivery.emitter(), new.handle, new.later())) by {
        reveal(requests_admitted);
    }
    assert(gave_right(new.gave@, new.reads, new.handle)) by {
        reveal(gave_right);
        // The tables are equal, so every request may go on from what it could before.
        Outputs::lemma_others_kept(&new.handle.outputs(), &old.handle.outputs(), ReqId(0));
    }
}

/// **Outputs that were put back, or a name that was given out, keep every clause.**
pub(in crate::execution_state) proof fn lemma_put_back_all<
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
        readouts_kept(t),
    ensures
        quiet(t) && t.new.grew(&t.old),
        own_state(t.new) && own_runs(t),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    lemma_put_back_calm(t);
    lemma_calm_quiet(t);
    lemma_put_back_state(t);
    assert(t.new.handle.steps() == t.old.handle.steps()) by {
        reveal(readouts_kept);
    }
    lemma_calm_runs(t);
}

} // verus!
