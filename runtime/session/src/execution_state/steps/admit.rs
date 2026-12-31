//! **What an admission shows** in addition to what every call that submits nothing does (`quiet`).
//! `admit_waiting` lets requests in one after another (`SubmissionReceiver::admit_next`), and each
//! is one turn.
//!
//! | Lemma | Where | A false run that it refuses |
//! | --- | --- | --- |
//! | `lemma_admit_quiet` | proved in `handed` | an admission drops a step that a record on its way runs |
//! | `lemma_admit_state` | proved in `handed` | the new request has a place in its queue that no output is owed to |
//! | `lemma_admit_delivery` | proved in `handed` | the new request's number is one that an older request had |
//! | `lemma_admit_outputs` | proved in `readouts_run` | an output that waits is lost while a request is let in |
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
use super::super::proved::readouts_run::lemma_admit_outputs;
#[cfg(verus_keep_ghost)]
use super::super::proved::handed::{lemma_admit_delivery, lemma_admit_quiet, lemma_admit_state};
#[cfg(verus_keep_ghost)]
use super::super::has_run::lemma_has_run;
use super::super::*;
use super::quiet::*;
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::submit::run_later;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::answer::terms_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::one_more_asked;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::places::{each_placed, places_cover};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::reqs_aux_inputs_keyed;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
use vstd::prelude::*;

verus! {

/// **What one admission did**, in the words of `SubmissionReceiver::admit_next`: one more request
/// may be registered, and the steps, the outputs, the pages and the rest of the engine stay.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn request_admitted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    let (h0, h1, d0, d1) = (t.old.handle, t.new.handle, t.old.delivery, t.new.delivery);
    let (e0, e1) = (d0.emitter(), d1.emitter());
    &&& t.new == (ExecutionState {
        handle: h1,
        delivery: d1,
        own: t.new.own,
        ..t.old
    })
    // The new request has its places in the library's stores.
    &&& own_quiet(
        t.old.own,
        t.new.own,
        (t.old.reads.collected() as nat, t.old.reads.collected() as nat),
    )
    &&& h1.inv() && h1.name() == h0.name() && h1.states_name() == h0.states_name() && h1.rule()
        == h0.rule() && h1.outputs() == h0.outputs() && h1.steps().same_steps(h0.steps())
    &&& h1.broken() == h0.broken() && h1.pages() == h0.pages() && h1.chain_stores()
        == h0.chain_stores() && h1.issuer()
        == h0.issuer()
    // The new request is one more. Every old one is as it was, so none gets a first output step
    // that the table does not have.
    &&& forall|q: ReqId| #[trigger]
        h0.steps().requests().reqs.contains_key(q) ==> h1.steps().requests().reqs.contains_key(q)
            && h1.steps().requests().reqs[q] == h0.steps().requests().reqs[q]
    &&& e1.next_id() >= h1.steps().next_req() && (reqs_aux_inputs_keyed(
        R::links(h0.rule().words()),
        h0.steps().requests(),
    ) ==> reqs_aux_inputs_keyed(
        R::links(h0.rule().words()),
        h1.steps().requests(),
    ))
    // It names the row of the decode table that the session was opened for. The queue takes no
    // other.
    &&& forall|q: ReqId| #[trigger]
        e1.admitted().contains_key(q) && !e0.admitted().contains_key(q)
            ==> e1.admitted()[q].input.rule == t.old.path.startup().spec_rule_index()
    &&& one_more_asked(
        e0.admitted(),
        e1.admitted(),
        e0.next_id(),
        h0.steps().requests(),
        h1.steps().requests(),
    )
    // Of the stitched run that the call was told of, as every line of a delivery below: a longer
    // run is `Delivery::lemma_later`'s.
    &&& d1.inv(&h1.outputs(), &h1.rule(), h0.steps().schema(), t.old.stitched(t.w))
    &&& d1.history() == d0.history() && e1.extends(&e0) && e1.emitter_id() == e0.emitter_id()
        && terms_of(e1, h1) == terms_of(e0, h0)
    &&& forall|p: ReqId| #[trigger] e0.request_is_served(p) ==> e1.request_is_served(p)
    &&& forall|p: ReqId| #[trigger] e0.end_of(p) is Some ==> e1.end_of(p) == e0.end_of(p)
    &&& forall|m: Multiset<ReqId>| #[trigger] each_placed(e0, m) ==> each_placed(e1, m)
    &&& forall|m: Multiset<ReqId>| #[trigger] places_cover(e0, m) ==> places_cover(e1, m)
}

/// **An admission keeps the invariant.**
pub(in crate::execution_state) proof fn lemma_admit_holds<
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
        t.new.holds(),
        t.new.grew(&t.old),
{
    lemma_admit_quiet::<P, L, R, F, B, K, W>(t);
    lemma_admit_state::<P, L, R, F, B, K, W>(t);
    lemma_quiet_state::<P, L, R, F, B, K, W>(t);
    lemma_has_run(t.new);
    let w2 = choose|w2: Served| #[trigger] t.new.is_run(w2);
    let t2 = SessionTransition { w2, ..t };
    assert(quiet(t2) && quiet_beside(t2) && request_admitted(t2)) by {
        reveal(quiet);
        reveal(quiet_beside);
        reveal(request_admitted);
    }
    assert(t.old.reads.emitted().is_prefix_of(t.new.reads.emitted())) by {
        reveal(request_admitted);
    }
    lemma_quiet_run::<P, L, R, F, B, K, W>(t2);
    lemma_admit_delivery::<P, L, R, F, B, K, W>(t2);
    lemma_admit_outputs::<P, L, R, F, B, K, W>(t2);
    lemma_quiet_holds::<P, L, R, F, B, K, W>(t2);
}

} // verus!
