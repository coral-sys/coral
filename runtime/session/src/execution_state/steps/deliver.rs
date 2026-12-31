//! **What a delivery and the end of a request show.** The outputs taken out of the readouts go to
//! the client or are given up (`handed`), or a request ends because the caller says so
//! (`request_ended`). A delivery that is refused puts the outputs back, and nothing that a clause
//! reads is different (`readouts_kept`).
//!
//! | Lemma | Where | A false run that it refuses |
//! | --- | --- | --- |
//! | `lemma_handed_quiet` | proved in `handed` | a delivery changes the request table |
//! | `lemma_handed_state` | proved in `handed` | the places of the outputs that were not kept stay held |
//! | `lemma_handed_run` | proved in `handed` | an output is delivered that did not come back from its own step |
//! | `lemma_left_all` | proved in `handed` | the end of one request forgets what another may go on from |
//! | `lemma_put_back_all` | proved in `handed` | a refused delivery loses an output, or exchanges the names of two that stay |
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
use super::super::proved::requests::lemma_quiet_run;
#[cfg(verus_keep_ghost)]
use super::super::proved::handed::{lemma_handed_quiet, lemma_handed_run, lemma_handed_state};
#[cfg(verus_keep_ghost)]
use super::super::has_run::lemma_has_run;
use super::super::*;
use super::quiet::*;
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::submit::run_later;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::candidates::same_request_and_record;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::places::{each_placed, out_reqs, places_cover};
use coral_runtime_execution::session::control::deliver::Readout;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::collect::all_distinct;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::notes::ready_reqs;
use coral_runtime_output_streams::emit::Emitter;
use coral_runtime_plugin::plugin::End;
use coral_spec::serving::request::ReqId;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
use vstd::prelude::*;

verus! {

/// **What the queues keep, whether or not the request goes on**: the emitter is the same one,
/// admits the same requests, and serves no request that it did not serve before.
pub(crate) open spec fn queues_same<S, W>(
    d0: Delivery<S, W>,
    d1: Delivery<S, W>,
    q: ReqId,
) -> bool {
    let (e0, e1) = (d0.emitter(), d1.emitter());
    &&& e1.extends(&e0) && e1.emitter_id() == e0.emitter_id() && e1.limit() == e0.limit()
        && e1.admitted() == e0.admitted() && e1.next_id() >= e0.next_id()
    &&& forall|p: ReqId| p != q ==> #[trigger] e1.request_is_served(p) == e0.request_is_served(p)
    &&& forall|p: ReqId| #[trigger] e0.end_of(p) is Some ==> e1.end_of(p) == e0.end_of(p)
}

/// How request `q` ended is noted while an output of it still waits, and what is noted of the
/// others stays.
pub(crate) open spec fn request_ends_updated<S, W>(
    old: Seq<(u64, End)>,
    new: Seq<(u64, End)>,
    emit: Emitter<S, W>,
    reads: Readouts,
    q: ReqId,
) -> bool {
    &&& forall|i: int|
        0 <= i < new.len() ==> old.contains(#[trigger] new[i]) || new[i].0 == q.0 && emit.end_of(q)
            == Some(new[i].1)
    &&& forall|i: int|
        0 <= i < old.len() && reads.waits().count(ReqId((#[trigger] old[i]).0)) > 0
            ==> new.contains(old[i])
    &&& !emit.request_is_served(q) && reads.waits().count(q) > 0 ==> exists|i: int|
        0 <= i < new.len() && (#[trigger] new[i]).0 == q.0
}

/// The step that gave a request its first output stays noted while the request is served, and
/// request `q`'s note goes once `q` is over. A delivery that comes after the end finds no note, and
/// changes nothing.
pub(crate) open spec fn first_output_steps_updated<S, W>(
    old: Map<u64, usize>,
    new: Map<u64, usize>,
    emit: Emitter<S, W>,
    q: ReqId,
) -> bool {
    new == if emit.request_is_served(q) {
        old
    } else {
        old.remove(q.0)
    }
}

/// What request `q` may go on from is noted by the numbers under which its outputs came back. What
/// the others may go on from is as it was.
pub(crate) open spec fn continuation_outputs_updated(
    old: Map<u64, Vec<(u64, usize)>>,
    new: Map<u64, Vec<(u64, usize)>>,
    ids: Seq<u64>,
    q: ReqId,
    of: spec_fn(StepId) -> bool,
) -> bool {
    &&& new.remove(q.0) == old.remove(q.0)
    &&& new.contains_key(q.0) ==> forall|i: int|
        0 <= i < new[q.0]@.len() ==> ids.contains((#[trigger] new[q.0]@[i]).0) && of(
            StepId(new[q.0]@[i].1 as nat),
        )
}

/// **A delivery was made**: the outputs `outs`, which waited under `ids`, left the readouts
/// (`Readouts::take`) and went through `Delivery::deliver`, which kept some of them, or found the
/// request over.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn handed<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, ids: Seq<u64>, outs: Seq<Readout>) -> bool {
    let (x, y, h0, h1, d0, d1) = (
        t.old.reads,
        t.new.reads,
        t.old.handle,
        t.new.handle,
        t.old.delivery,
        t.new.delivery,
    );
    let q = outs[0].note.req;
    &&& t.old.fault is None && t.new == (ExecutionState {
        reads: y,
        handle: h1,
        delivery: d1,
        gave: t.new.gave,
        begun: t.new.begun,
        ends: t.new.ends,
        own: t.new.own,
        ..t.old
    })
    // A request that is over gave back its places in the library's stores.
    &&& own_quiet(
        t.old.own,
        t.new.own,
        (x.collected() as nat, y.collected() as nat),
    )
    // The readouts.
    &&& ids.len() > 0 && all_distinct(ids) && outs.len() == ids.len() && same_request_and_record(
        outs,
        q,
        outs[0].invocation,
    )
    &&& forall|i: int| 0 <= i < ids.len() ==> x.output(#[trigger] ids[i]) == Some(outs[i])
    &&& forall|i: int| 0 <= i < outs.len() ==> x.ready().contains(#[trigger] outs[i])
    &&& readouts_holds(y) && x.waits() == y.waits().add(ready_reqs(outs))
    &&& forall|n: u64| #[trigger]
        y.output(n) == if ids.contains(n) {
            None
        } else {
            x.output(n)
        }
    &&& forall|i: int| 0 <= i < y.ready().len() ==> x.ready().contains(#[trigger] y.ready()[i])
    &&& y.collected() == x.collected() && y.next_record() == x.next_record() && y.owed() == x.owed()
        && y.emitted() == x.emitted() && y.next_number() == x.next_number()
    &&& y.notes() == x.notes() && y.flights()
        == x.flights()
    // A name that remains stands for the same output as before.
    &&& forall|k: u64, p: nat|
        (#[trigger] y.number_at_place(k, p)) is Some ==> y.number_at_place(k, p)
            == x.number_at_place(
            k,
            p,
        )
    // The delivery, and what it left in the engine's outputs.
    &&& h1.inv() && h1.name() == h0.name() && h1.states_name() == h0.states_name() && h1.rule()
        == h0.rule() && h1.steps() == h0.steps() && h1.pages() == h0.pages()
    &&& h1.broken() == h0.broken() && h1.chain_stores() == h0.chain_stores() && h1.issuer()
        == h0.issuer() && h1.outputs().client_by_later_run() == h0.outputs().client_by_later_run()
    &&& d1.inv(&h1.outputs(), &h1.rule(), h0.steps().schema(), t.old.stitched(t.w))
    &&& queues_same(d0, d1, q) && d0.history().is_prefix_of(d1.history())
        && h1.outputs().table().remove(q.0) == h0.outputs().table().remove(q.0)
    &&& forall|m: Multiset<ReqId>| #[trigger]
        each_placed(d0.emitter(), m.add(out_reqs(outs))) ==> each_placed(d1.emitter(), m)
    &&& forall|m: Multiset<ReqId>| #[trigger]
        places_cover(d0.emitter(), m.add(out_reqs(outs))) ==> places_cover(d1.emitter(), m)
    &&& request_ends_updated(t.old.ends@, t.new.ends@, d1.emitter(), y, q)
        && first_output_steps_updated(t.old.begun@, t.new.begun@, d1.emitter(), q)
    &&& continuation_outputs_updated(
        t.old.gave@,
        t.new.gave@,
        ids,
        q,
        |s: StepId| h1.outputs().of_step(q, s) is Some,
    )
}

/// **Request `q` ended** because the caller said so (`Delivery::end`): the engine forgets what it
/// could go on from. Those of its outputs that came back stay until the next `observe`.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn request_ended<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, q: ReqId) -> bool {
    let (h0, h1, d0, d1) = (t.old.handle, t.new.handle, t.old.delivery, t.new.delivery);
    &&& t.new == (ExecutionState {
        handle: h1,
        delivery: d1,
        gave: t.new.gave,
        begun: t.new.begun,
        ends: t.new.ends,
        own: t.new.own,
        ..t.old
    })
    &&& own_quiet(
        t.old.own,
        t.new.own,
        (t.old.reads.collected() as nat, t.old.reads.collected() as nat),
    )
    &&& request_ends_updated(t.old.ends@, t.new.ends@, d1.emitter(), t.new.reads, q)
        && first_output_steps_updated(t.old.begun@, t.new.begun@, d1.emitter(), q)
    &&& h1.inv() && h1.name() == h0.name() && h1.states_name() == h0.states_name() && h1.rule()
        == h0.rule() && h1.steps() == h0.steps() && h1.pages() == h0.pages()
    &&& h1.broken() == h0.broken() && h1.chain_stores() == h0.chain_stores() && h1.issuer()
        == h0.issuer() && h1.outputs().client_by_later_run() == h0.outputs().client_by_later_run()
    &&& d1.inv(&h1.outputs(), &h1.rule(), h0.steps().schema(), t.old.stitched(t.w))
    &&& queues_same(d0, d1, q) && d1.history() == d0.history() && !d1.emitter().request_is_served(q)
    &&& h1.outputs().table().remove(q.0) == h0.outputs().table().remove(q.0) && t.new.gave@
        == t.old.gave@.remove(q.0)
    &&& forall|m: Multiset<ReqId>| #[trigger]
        each_placed(d0.emitter(), m) ==> each_placed(d1.emitter(), m)
    &&& forall|m: Multiset<ReqId>| #[trigger]
        places_cover(d0.emitter(), m) ==> places_cover(d1.emitter(), m)
}

/// **The readouts have what they had**, in another order or without a name that was given out. This
/// is so after `readback`, and after a delivery that was refused and put its outputs back.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn readouts_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    let (x, y, h0, h1, d0, d1) = (
        t.old.reads,
        t.new.reads,
        t.old.handle,
        t.new.handle,
        t.old.delivery,
        t.new.delivery,
    );
    &&& t.new == (ExecutionState {
        reads: y,
        handle: h1,
        delivery: d1,
        ..t.old
    })
    // The engine and the emitter are as they were: a refused delivery took the request's outputs
    // out and put them back.
    &&& h1.inv() && h1.name() == h0.name() && h1.states_name() == h0.states_name() && h1.rule()
        == h0.rule() && h1.steps() == h0.steps() && h1.pages() == h0.pages()
    &&& h1.broken() == h0.broken() && h1.chain_stores() == h0.chain_stores() && h1.issuer()
        == h0.issuer() && h1.outputs().client_by_later_run() == h0.outputs().client_by_later_run()
        && h1.outputs().table() == h0.outputs().table()
    &&& d1.emitter() == d0.emitter() && d1.history() == d0.history() && d1.inv(
        &h1.outputs(),
        &h1.rule(),
        h0.steps().schema(),
        t.old.stitched(t.w),
    )
    // Not `same_ready`: `readback` gives a name out, so one name fewer is there and its output
    // counts as given.
    &&& readouts_holds(y) && y.collected() == x.collected() && y.next_record() == x.next_record()
        && y.flights() == x.flights() && y.owed() == x.owed()
    &&& y.emitted() == x.emitted() && y.notes() == x.notes() && y.next_number() == x.next_number()
        && y.waits() == x.waits()
    &&& forall|n: u64| #[trigger]
        y.output(n) == x.output(
            n,
        )
    // A name that remains stands for the same output as before.
    &&& forall|k: u64, p: nat|
        (#[trigger] y.number_at_place(k, p)) is Some ==> y.number_at_place(k, p)
            == x.number_at_place(k, p)
    &&& forall|i: int| 0 <= i < y.ready().len() ==> x.ready().contains(#[trigger] y.ready()[i])
}

/// **A delivery keeps the invariant.**
pub(in crate::execution_state) proof fn lemma_handed_holds<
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
        t.new.holds(),
        t.new.grew(&t.old),
{
    lemma_handed_quiet::<P, L, R, F, B, K, W>(t, ids, outs);
    lemma_handed_state::<P, L, R, F, B, K, W>(t, ids, outs);
    lemma_quiet_state::<P, L, R, F, B, K, W>(t);
    lemma_has_run(t.new);
    let w2 = choose|w2: Served| #[trigger] t.new.is_run(w2);
    let t2 = SessionTransition { w2, ..t };
    assert(quiet(t2) && quiet_beside(t2) && handed(t2, ids, outs)) by {
        reveal(quiet);
        reveal(quiet_beside);
        reveal(handed);
    }
    assert(t.old.reads.emitted().is_prefix_of(t.new.reads.emitted())) by {
        reveal(handed);
    }
    lemma_quiet_run::<P, L, R, F, B, K, W>(t2);
    lemma_handed_run::<P, L, R, F, B, K, W>(t2, ids, outs);
    lemma_quiet_holds::<P, L, R, F, B, K, W>(t2);
}

} // verus!
