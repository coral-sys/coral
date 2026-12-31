//! What stays true of the requests that a move of [`Emitter`] does not touch: their delivery
//! states, their streams, and the history so far.
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::table_admitted;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{*, StepRule};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, RequestMap};
#[cfg(verus_keep_ghost)]
use crate::stream::AdmittedEntry;
#[cfg(verus_keep_ghost)]
use super::admitted_ok;
#[cfg(verus_keep_ghost)]
use super::history::{has_delivery, lemma_none};
use super::Emitter;
use vstd::prelude::*;

verus! {

impl<S, W> Emitter<S, W> {
    /// A later emitter is the same one, and gives no smaller id.
    pub proof fn lemma_extends_next(a: &Self, b: &Self)
        requires
            b.extends(a),
        ensures
            b.next_id() >= a.next_id(),
            b.emitter_id() == a.emitter_id(),
            b.limit() == a.limit() && b.numbers() == a.numbers() && b.gate() == a.gate(),
    {
        reveal(Emitter::extends);
    }

    /// A later emitter has every request admitted before, with the same input and seed. A request
    /// admitted since has an id that was not given out then.
    pub proof fn lemma_extends_admitted(a: &Self, b: &Self)
        requires
            b.extends(a),
        ensures
            forall|q: ReqId| #[trigger]
                a.admitted().contains_key(q) ==> b.admitted().contains_key(q) && b.admitted()[q]
                    == a.admitted()[q],
            forall|q: ReqId| #[trigger]
                a.submitted().contains_key(q) ==> b.submitted().contains_key(q) && b.submitted()[q]
                    == a.submitted()[q],
            forall|q: ReqId| #[trigger]
                b.submitted().contains_key(q) ==> a.submitted().contains_key(q) || a.next_id()
                    <= q.0,
    {
        reveal(Emitter::extends);
    }

    /// Emitters that admitted the same requests say the same of what was submitted.
    pub proof fn lemma_submitted_same(a: &Self, b: &Self)
        requires
            b.admitted() == a.admitted(),
        ensures
            b.submitted() == a.submitted(),
    {
    }

    /// A later emitter has every end that an earlier one had.
    pub proof fn lemma_extends_ends(a: &Self, b: &Self)
        requires
            b.extends(a),
        ensures
            forall|q: ReqId| #[trigger] a.end_of(q) is Some ==> b.end_of(q) == a.end_of(q),
    {
        reveal(Emitter::extends);
    }

    /// A request has an end exactly when it was admitted and is served no more.
    pub proof fn lemma_ended<O: OpList, R: StepRule<O, ReqState = S>>(&self, rule: &R, q: ReqId)
        requires
            self.inv(rule),
        ensures
            self.end_of(q) is Some <==> self.admitted().contains_key(q) && !self.request_is_served(
                q,
            ),
    {
        reveal(Emitter::inv);
        reveal(Emitter::book_ok);
        assert(ReqId(q.0) == q);
        if self.live_requests@.contains_key(q.0) {
            assert(self.delivery_state_ok(rule, ReqId(q.0), self.live_requests@[q.0]));
        }
        if self.admitted@.contains_key(q) {
            assert(self.book_ok(q));
        }
    }

    /// `extends` chains.
    pub proof fn lemma_extends_trans(a: &Self, b: &Self, c: &Self)
        requires
            b.extends(a),
            c.extends(b),
        ensures
            c.extends(a),
    {
        reveal(Emitter::extends);
        assert forall|q: ReqId| #[trigger]
            a.admitted@.contains_key(q) implies a.items@[q].is_prefix_of(c.items@[q]) by {
            let (x, y, z) = (a.items@[q], b.items@[q], c.items@[q]);
            assert(b.admitted@.contains_key(q));
            assert forall|i: int| 0 <= i < x.len() implies x[i] == z[i] by {
                assert(x[i] == y[i]);
            }
        }
        let (h, m, l) = (a.history@, b.history@, c.history@);
        assert(h.is_prefix_of(l)) by {
            assert forall|i: int| 0 <= i < h.len() implies h[i] == l[i] by {
                assert(h[i] == m[i]);
            }
        }
        assert forall|i: int| h.len() <= i < l.len() implies !a.ends@.contains_key(
            (#[trigger] l[i]).req,
        ) by {
            if i < m.len() {
                assert(m[i] == l[i]);
            }
        }
    }

    /// **How a request ended, from the history**: `Done` exactly when some entry of it was ended by
    /// the rule's own cut, with no stop by the gate. What the session's trace says of the end
    /// (`client_output_of`).
    pub proof fn lemma_done<O: OpList, R: StepRule<O, ReqState = S>>(&self, rule: &R, q: ReqId)
        requires
            self.inv(rule),
            self.admitted().contains_key(q),
        ensures
            (self.end_of(q) == Some(End::Done)) == done_in(self.history(), q),
    {
        reveal(Emitter::inv);
        reveal(Emitter::book_ok);
        assert(self.book_ok(q));
    }

    /// The rule admits the input of every request that was admitted.
    pub proof fn lemma_admits<O: OpList, R: StepRule<O, ReqState = S>>(&self, rule: &R)
        requires
            self.inv(rule),
        ensures
            forall|q: ReqId| #[trigger]
                self.admitted().contains_key(q) ==> rule.admits_ok(self.admitted()[q].input),
    {
        reveal(Emitter::inv);
        assert forall|q: ReqId| #[trigger] self.admitted().contains_key(q) implies rule.admits_ok(
            self.admitted()[q].input,
        ) by {
            assert(admitted_ok(rule, self.admitted@[q]));
        }
    }

    /// A table whose requests were all admitted, with the input and seed that admission fixed,
    /// records only those.
    pub proof fn lemma_records(&self, m: RequestMap)
        requires
            forall|q: ReqId| #[trigger]
                m.contains_key(q) ==> self.admitted().contains_key(q) && m[q].input
                    == self.admitted()[q].input && m[q].resolved_seed
                    == self.admitted()[q].resolved_seed,
        ensures
            self.invocations_only_admitted(m),
    {
    }

    /// **The admission premise** (`table_admitted`): a request table that records only what this
    /// emitter admitted holds what the clients submitted, each admitted by the rule, with the
    /// client's seed when the rule finds one.
    pub proof fn lemma_table_admitted<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        m: RequestMap,
    )
        requires
            self.inv(rule),
            self.invocations_only_admitted(m),
        ensures
            table_admitted(m, self.submitted(), *rule),
    {
        reveal(Emitter::inv);
        reveal(table_admitted);
        assert forall|q: ReqId| #[trigger] m.contains_key(q) implies self.submitted().contains_key(
            q,
        ) && m[q].input == self.submitted()[q] && rule.admits_ok(m[q].input) && (rule.client_seed(
            m[q].input,
        ) matches Some(x) ==> m[q].resolved_seed == x) by {
            assert(self.admitted@.contains_key(q));
            assert(admitted_ok(rule, self.admitted@[q]));
        }
    }

    /// The tables are equal except for request `q`'s delivery state, so every other request is
    /// served in both or in neither, and holds as many places.
    pub(super) proof fn lemma_others(a: &Self, b: &Self, q: ReqId)
        requires
            b.live_requests@.remove(q.0) == a.live_requests@.remove(q.0),
        ensures
            forall|p: ReqId| p != q ==> #[trigger] b.request_is_served(p) == a.request_is_served(p),
            forall|p: ReqId| p != q ==> #[trigger] b.reserved_places(p) == a.reserved_places(p),
    {
        assert forall|p: ReqId| p != q implies #[trigger] b.request_is_served(p)
            == a.request_is_served(p) by {
            assert(p.0 != q.0);
            assert(b.live_requests@.remove(q.0).contains_key(p.0) == b.live_requests@.contains_key(
                p.0,
            ));
            assert(a.live_requests@.remove(q.0).contains_key(p.0) == a.live_requests@.contains_key(
                p.0,
            ));
        }
        assert forall|p: ReqId| p != q implies #[trigger] b.reserved_places(p) == a.reserved_places(
            p,
        ) by {
            assert(p.0 != q.0);
            assert(b.live_requests@.remove(q.0).contains_key(p.0) == b.live_requests@.contains_key(
                p.0,
            ));
            assert(a.live_requests@.remove(q.0).contains_key(p.0) == a.live_requests@.contains_key(
                p.0,
            ));
            if b.live_requests@.contains_key(p.0) {
                assert(b.live_requests@.remove(q.0)[p.0] == b.live_requests@[p.0]);
                assert(a.live_requests@.remove(q.0)[p.0] == a.live_requests@[p.0]);
            }
        }
    }

    /// A table that records only admitted requests still does so after more admissions, and after
    /// any change that admits none.
    pub proof fn lemma_records_kept(&self, old: &Self, m: RequestMap)
        requires
            old.invocations_only_admitted(m),
            self.extends(old),
        ensures
            self.invocations_only_admitted(m),
    {
        reveal(Emitter::extends);
        assert forall|q: ReqId| #[trigger] m.contains_key(q) implies self.admitted@.contains_key(q)
            && m[q].input == self.admitted@[q].input && m[q].resolved_seed
            == self.admitted@[q].resolved_seed by {
            assert(old.admitted@.contains_key(q));
        }
    }

    /// A request that was never admitted had no delivery.
    pub proof fn lemma_not_delivered<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        q: ReqId,
    )
        requires
            self.inv(rule),
            !self.admitted().contains_key(q),
        ensures
            !has_delivery(self.history(), q),
    {
        reveal(Emitter::inv);
        reveal(Emitter::book_ok);
        let h = self.history@;
        assert forall|i: int| 0 <= i < h.len() implies (#[trigger] h[i]).req != q by {
            assert(self.admitted@.contains_key(h[i].req));
        }
        lemma_none(h, q);
    }

    /// A live request was admitted, so its id is below the next one.
    pub proof fn lemma_live_admitted<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        q: ReqId,
    )
        requires
            self.inv(rule),
            self.request_is_served(q),
        ensures
            self.admitted().contains_key(q) && q.0 < self.next_id(),
    {
        reveal(Emitter::inv);
        reveal(Emitter::book_ok);
        assert(self.delivery_state_ok(rule, ReqId(q.0), self.live_requests@[q.0]));
        assert(self.book_ok(q));
    }

    /// One more request, with its book and its entry, keeps every other entry right.
    pub(super) proof fn lemma_entry_added(&self, old: &Self, q: ReqId)
        requires
            self.books@ == old.books@.insert(q, self.books@[q]),
            self.admitted@ == old.admitted@.insert(q, self.admitted@[q]),
            self.session@@ == old.session@@.insert(
                q,
                AdmittedEntry { book_id: self.books@[q].id(), input: self.admitted@[q].input },
            ),
        ensures
            self.entry_ok(q),
            forall|p: ReqId| p != q && old.entry_ok(p) ==> #[trigger] self.entry_ok(p),
    {
    }

    /// The next id names no request that was admitted, so none in the list.
    pub(super) proof fn lemma_next_new<O: OpList, R: StepRule<O, ReqState = S>>(&self, rule: &R)
        requires
            self.inv(rule),
        ensures
            !self.admitted@.contains_key(ReqId(self.next)),
            !self.session@@.contains_key(ReqId(self.next)),
    {
        reveal(Emitter::inv);
        reveal(Emitter::book_ok);
        if self.admitted@.contains_key(ReqId(self.next)) {
            assert(self.book_ok(ReqId(self.next)));
        }
    }
}

} // verus!
