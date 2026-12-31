//! **What a call shows that changed nothing a reader could see** (`still`), though the state is not
//! equal: the path asked its GPUs or lent its block buffer, or places in the clients' queues were
//! held and given back. Three calls end like this. One is a wait that found nothing finished, which
//! is how every `observe` ends that does not stop. The others are a submission refused after it
//! held places, and one refused after its block was built.
//!
//! | Lemma | Where | A false run that it refuses |
//! | --- | --- | --- |
//! | `lemma_still_all` | proved in `still` | a refused submission keeps a place that no output is owed to |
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
use super::super::proved::still::lemma_still_all;
use super::super::*;
use super::quiet::*;
use super::run::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::places::{each_placed, places_cover};
use coral_spec::serving::request::ReqId;
use vstd::multiset::Multiset;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::tables_stay;
use vstd::prelude::*;

verus! {

/// **Nothing that a clause reads is different**, except that the logs of the GPUs may be longer.
/// The path has the same records, reads, submissions in flight and outboxes to read. The queues
/// serve the same requests, with a place for each output that had one.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn still<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    let (p0, p1, h, d0, d1) = (
        t.old.path.view(),
        t.new.path.view(),
        t.old.handle,
        t.old.delivery,
        t.new.delivery,
    );
    let (e0, e1) = (d0.emitter(), d1.emitter());
    &&& t.new == (ExecutionState {
        path: t.new.path,
        delivery: d1,
        ..t.old
    })
    // The path (`wait_gives` of `Ok(None)`, `build_gives`).
    &&& t.new.path.startup() == t.old.path.startup() && path_later(p0, p1) && path_state(
        p1,
        t.new.path.startup().served().d(),
    ) && t.new.path.inv()
    &&& tables_stay(t.old.path.table(), t.new.path.table())
    &&& p1.lists == p0.lists && p1.tables == p0.tables && p1.next == p0.next && p1.finished_records
        == p0.finished_records
    &&& p1.in_flight == p0.in_flight && p1.landed == p0.landed && p1.sides.live()
        == p0.sides.live()
    // The clients: places were held and given back, and no request was let in, served or ended.
    &&& d1.inv(&h.outputs(), &h.rule(), h.steps().schema(), t.old.stitched(t.w)) && d1.history()
        == d0.history()
    &&& e1.extends(&e0) && e1.emitter_id() == e0.emitter_id() && e1.limit() == e0.limit()
        && e1.admitted() == e0.admitted() && e1.next_id() == e0.next_id()
    &&& forall|q: ReqId| #[trigger] e1.request_is_served(q) == e0.request_is_served(q)
    &&& forall|q: ReqId| #[trigger] e1.end_of(q) == e0.end_of(q)
    &&& forall|m: Multiset<ReqId>| #[trigger] each_placed(e0, m) ==> each_placed(e1, m)
    &&& forall|m: Multiset<ReqId>| #[trigger] places_cover(e0, m) ==> places_cover(e1, m)
}

/// Control: `still` does not hold of a refused submission that ended a request.
proof fn lemma_ended_request_refused<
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
        t.old.delivery.emitter().request_is_served(q)
            && !t.new.delivery.emitter().request_is_served(q),
    ensures
        !still(t),
{
    reveal(still);
}

/// Control: `still` does not hold of a wait that took a submission off the list and says that it
/// found nothing.
proof fn lemma_lost_submission_refused<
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
        t.new.path.view().in_flight.len() < t.old.path.view().in_flight.len(),
    ensures
        !still(t),
{
    reveal(still);
}

/// **A call that changed nothing a reader can see keeps the invariant.**
pub(in crate::execution_state) proof fn lemma_still_holds<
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
        still(t),
    ensures
        t.new.holds(),
        t.new.grew(&t.old),
{
    lemma_still_all::<P, L, R, F, B, K, W>(t);
    lemma_small_holds::<P, L, R, F, B, K, W>(t);
}

} // verus!
