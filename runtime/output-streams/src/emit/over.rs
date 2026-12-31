//! **A request that is over**: a later emitter does not serve it, no later delivery is its own, and
//! nothing more is sent to its client.
use super::Emitter;
#[cfg(verus_keep_ghost)]
use crate::stream::{all_chunks, lemma_all_chunks_at};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
use vstd::prelude::*;

verus! {

impl<S, W> Emitter<S, W> {
    /// **A request that is over stays over**: if a request was admitted and is not served any more,
    /// no later emitter serves it.
    pub proof fn lemma_over_stays<O: OpList, R: StepRule<O, ReqState = S>>(
        a: &Self,
        b: &Self,
        rule: &R,
        q: ReqId,
    )
        requires
            a.inv(rule),
            b.inv(rule),
            b.extends(a),
            a.admitted().contains_key(q),
            !a.request_is_served(q),
        ensures
            !b.request_is_served(q),
    {
        a.lemma_ended(rule, q);
        b.lemma_ended(rule, q);
        Self::lemma_extends_ends(a, b);
    }

    /// **The client of a request that is over gets nothing more**: no later delivery is of that
    /// request, and the items sent to it, let out or not, stay as they were.
    pub proof fn lemma_over_silent<O: OpList, R: StepRule<O, ReqState = S>>(
        a: &Self,
        b: &Self,
        rule: &R,
        q: ReqId,
    )
        requires
            a.inv(rule),
            b.inv(rule),
            b.extends(a),
            a.admitted().contains_key(q),
            !a.request_is_served(q),
        ensures
            !b.request_is_served(q),
            a.history().is_prefix_of(b.history()),
            forall|i: int|
                a.history().len() <= i < b.history().len() ==> (#[trigger] b.history()[i]).req != q,
            b.sent_to(q) == a.sent_to(q),
    {
        Self::lemma_over_stays(a, b, rule, q);
        a.lemma_ended(rule, q);
        reveal(Emitter::extends);
        reveal(Emitter::inv);
        reveal(Emitter::book_ok);
        assert(a.book_ok(q) && b.book_ok(q));
        let (x, y) = (a.items@[q], b.items@[q]);
        // The `End` is the last thing sent to a client, and it was already sent.
        assert(x.last() is End && all_chunks(y.drop_last()));
        assert forall|i: int| 0 <= i < x.len() implies x[i] == y[i] by {}
        if x.len() < y.len() {
            lemma_all_chunks_at(y.drop_last(), x.len() - 1);
            assert(y.drop_last()[x.len() - 1] == x.last());
        }
        assert(x =~= y);
    }
}

} // verus!
