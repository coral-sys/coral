//! **The places of the emitter's requests** in the outgoing lists: which request has which place,
//! and what one more item or a new request changes for all others.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo strips what reads them")
)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::handoff::output_queues::queues_of_distinct_requests;

verus! {

impl<S, W> Emitter<S, W> {
    /// No place in use is of a request that was not admitted.
    pub(super) proof fn lemma_places_of_others<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: &R,
        q: ReqId,
    )
        requires
            self.inv(rule) && !self.admitted@.contains_key(q),
        ensures
            self.out.wf(),
            forall|i: int|
                0 <= i < self.out@.len() && active(#[trigger] self.out@[i])
                    ==> self.out@[i].owner.req != q,
    {
        reveal(Emitter::inv);
        reveal(Emitter::out_ok);
        assert forall|i: int|
            0 <= i < self.out@.len() && active(
                #[trigger] self.out@[i],
            ) implies self.out@[i].owner.req != q by {
            assert(self.place_ok(self.out@[i]));
        }
    }

    /// Item `x` was pushed for place `i` and sent to its request, and nothing else changed.
    pub(super) proof fn lemma_place_pushed(&self, old: &Self, i: usize, x: StreamItem)
        requires
            old.out_ok() && i < old.out@.len() && active(old.out@[i as int]) && self.out.wf(),
            self.gate@ == old.gate@ && self.released_items_ids@ == old.released_items_ids@
                && self.admitted@ == old.admitted@,
            forall|q: ReqId| #[trigger]
                old.books@.contains_key(q) ==> self.books@.contains_key(q) && self.books@[q].id()
                    == old.books@[q].id(),
            self.items@ == old.items@.insert(
                old.out@[i as int].owner.req,
                old.items@[old.out@[i as int].owner.req].push(x),
            ),
            self.out@.len() == old.out@.len() && forall|j: int|
                0 <= j < old.out@.len() && j != i ==> #[trigger] self.out@[j] == old.out@[j],
            ({
                let (a, b) = (old.out@[i as int], self.out@[i as int]);
                b.owner == a.owner && b.book_id == a.book_id && b.released_items_id
                    == a.released_items_id && b.shown == a.shown && b.pending == a.pending.push(x)
            }),
        ensures
            self.out_ok(),
    {
        reveal(Emitter::out_ok);
        let (a, b) = (old.out@[i as int], self.out@[i as int]);
        old.out.lemma_apart();
        reveal(queues_of_distinct_requests);
        assert(old.place_ok(a));
        assert(b.shown + b.pending =~= (a.shown + a.pending).push(x));
        assert forall|j: int|
            0 <= j < self.out@.len() && active(#[trigger] self.out@[j]) implies self.place_ok(
            self.out@[j],
        ) by {
            if j != i {
                assert(old.place_ok(old.out@[j]));
                assert(old.out@[j].owner.req != old.out@[i as int].owner.req);
            }
        }
    }

    /// Place `i` was given to the new request `q`, to which nothing was sent.
    pub(super) proof fn lemma_place_given(&self, old: &Self, i: usize, q: ReqId)
        requires
            old.out_ok() && self.out.wf() && i < self.out@.len() && !old.admitted@.contains_key(q),
            self.gate@ == old.gate@ && old.out@.len() <= self.out@.len() <= old.out@.len() + 1 && (
            self.out@.len() > old.out@.len() ==> i == old.out@.len()),
            self.admitted@.contains_key(q) && self.books@.contains_key(q)
                && self.items@.contains_key(q) && self.items@[q] == Seq::<StreamItem>::empty(),
            forall|p: ReqId| #[trigger]
                old.admitted@.contains_key(p) ==> self.admitted@.contains_key(p)
                    && self.books@.contains_key(p) == old.books@.contains_key(p) && self.books@[p]
                    == old.books@[p] && self.items@.contains_key(p) == old.items@.contains_key(p)
                    && self.items@[p] == old.items@[p] && self.released_items_ids@[p]
                    == old.released_items_ids@[p],
            forall|j: int|
                0 <= j < old.out@.len() && j != i ==> #[trigger] self.out@[j] == old.out@[j],
            ({
                let b = self.out@[i as int];
                b.owner == (TokenOwner { gate: self.gate@, req: q }) && b.book_id
                    == self.books@[q].id() && b.released_items_id == self.released_items_ids@[q]
                    && b.shown.len() == 0 && b.pending.len() == 0
            }),
        ensures
            self.out_ok(),
    {
        reveal(Emitter::out_ok);
        let b = self.out@[i as int];
        assert(b.shown + b.pending =~= Seq::<StreamItem>::empty());
        assert forall|j: int|
            0 <= j < self.out@.len() && active(#[trigger] self.out@[j]) implies self.place_ok(
            self.out@[j],
        ) by {
            if j != i {
                assert(old.place_ok(old.out@[j]));
                assert(old.admitted@.contains_key(old.out@[j].owner.req));
            }
        }
    }

    /// The places stay right if what they speak of stays the same.
    pub(super) proof fn lemma_out_same(&self, old: &Self)
        requires
            old.out_ok() && self.out == old.out && self.gate@ == old.gate@,
            forall|q: ReqId| #[trigger]
                old.admitted@.contains_key(q) ==> self.admitted@.contains_key(q)
                    && self.books@.contains_key(q) == old.books@.contains_key(q)
                    && self.books@[q].id() == old.books@[q].id() && self.items@.contains_key(q)
                    == old.items@.contains_key(q) && self.items@[q] == old.items@[q]
                    && self.released_items_ids@[q] == old.released_items_ids@[q],
        ensures
            self.out_ok(),
    {
        reveal(Emitter::out_ok);
        assert forall|i: int|
            0 <= i < self.out@.len() && active(#[trigger] self.out@[i]) implies self.place_ok(
            self.out@[i],
        ) by {
            assert(old.place_ok(old.out@[i]));
            assert(old.admitted@.contains_key(old.out@[i].owner.req));
        }
    }

    /// A place in use holds all that was sent to its request.
    pub(super) proof fn lemma_place_of(&self, i: usize)
        requires
            self.out_ok() && i < self.out@.len() && active(self.out@[i as int]),
        ensures
            self.place_ok(self.out@[i as int]) && self.out.wf(),
            self.items@[self.out@[i as int].owner.req].len() == self.out@[i as int].shown.len()
                + self.out@[i as int].pending.len(),
    {
        reveal(Emitter::out_ok);
    }

    /// Checks every client: whether it left and how, and what room it has now.
    pub(super) fn look<O: OpList, R: StepRule<O, ReqState = S>>(&mut self, rule: &R)
        requires
            old(self).inv(rule),
        ensures
            final(self).inv(rule) && final(self).extends(old(self)),
            final(self).history() == old(self).history() && final(self).admitted() == old(
                self,
            ).admitted() && final(self).next_id() == old(self).next_id(),
            forall|p: ReqId| #[trigger]
                final(self).request_is_served(p) == old(self).request_is_served(p),
            forall|p: ReqId| #[trigger]
                final(self).reserved_places(p) == old(self).reserved_places(p),
    {
        reveal(Emitter::extends);
        reveal(Emitter::inv);
        reveal(Emitter::book_ok);
        reveal(Emitter::out_ok);
        let ghost e0 = *self;
        self.out.look();
        proof {
            assert forall|i: int|
                0 <= i < self.out@.len() && active(#[trigger] self.out@[i]) implies self.place_ok(
                self.out@[i],
            ) by {
                assert(only_room_changed(e0.out@[i], self.out@[i]));
                assert(e0.place_ok(e0.out@[i]));
            }
            assert forall|k: u64| #[trigger]
                self.live_requests@.contains_key(k) implies self.delivery_state_ok(
                rule,
                ReqId(k),
                self.live_requests@[k],
            ) by {
                let delivery_state = e0.live_requests@[k];
                assert(e0.delivery_state_ok(rule, ReqId(k), delivery_state));
                assert(only_room_changed(
                    e0.out@[delivery_state.place as int],
                    self.out@[delivery_state.place as int],
                ));
            }
            assert forall|p: ReqId| #[trigger] self.admitted@.contains_key(p) implies self.book_ok(
                p,
            ) by {
                assert(e0.book_ok(p));
            }
        }
    }
}

} // verus!
