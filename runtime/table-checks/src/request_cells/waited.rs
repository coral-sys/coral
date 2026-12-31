//! **Waiting for a record leaves what was prepared for the next one valid**
//! (`RequestSlotPages::same_but_completed`). When the wait tells the pages that a record is over,
//! pages that waited for it come free, and nothing else moves: each request slot has the steps and
//! the pages that it had. So what was found of the next record's batched requests before the wait
//! still holds after it.
use super::*;

verus! {

impl RequestSlotPages {
    /// **`self` is `was`, except that more records are over**: every request slot has its request,
    /// its steps and its pages as before, the numbers of the lists stand for what they stood for,
    /// each request slot's state is where it was, and there is no less room for states.
    #[verifier::opaque]
    pub open spec fn same_but_completed(self, was: RequestSlotPages) -> bool {
        &&& self.same_sizes(was) && self.all_backs() == was.all_backs() && self.listed()
            == was.listed()
        &&& self.log() == was.log() && self.stores().last_invocations().0
            == was.stores().last_invocations().0
        &&& self.stores().request_slot_holders() == was.stores().request_slot_holders()
            && self.stores().marks() == was.stores().marks()
        &&& forall|q: int|
            0 <= q < was.stores().request_slot_holders().len() ==> #[trigger] self.chain(q)
                == was.chain(q)
        &&& forall|q: int|
            0 <= q < was.stores().request_slot_holders().len() ==> #[trigger] self.judged_to(q)
                == was.judged_to(q)
        &&& forall|q: int| #[trigger] self.last_round(q) == was.last_round(q)
        &&& forall|q: int|
            0 <= q < was.stores().request_slot_holders().len() ==> #[trigger] self.moved(q)
                == was.moved(q)
        &&& forall|q: int|
            0 <= q < was.stores().request_slot_holders().len()
                ==> #[trigger] self.stores().unjudged(q) == was.stores().unjudged(q)
        &&& forall|e: int, q: int|
            0 <= e < was.stores().count() && 0 <= q < was.stores().request_slot_holders().len()
                ==> #[trigger] self.stores().store(e).list(q) == was.stores().store(e).list(q)
        &&& forall|e: int, q: int|
            0 <= e < was.stores().count() && 0 <= q < was.stores().request_slot_holders().len()
                ==> #[trigger] self.first(e, q) == was.first(
                e,
                q,
            )
        // The model keeps units after the wait just if it kept them before: nothing would be known
        // of the room of units that appeared in it.
        &&& self.stores().units() is Some == was.stores().units() is Some
        &&& (was.stores().units(), self.stores().units()) matches (Some(a), Some(b)) ==> b.most()
            == a.most() && b.free_unit_count() >= a.free_unit_count() && b.unchanged_except(a, -1)
            && b.same_unit_states(a)
    }

    /// It holds without a wait.
    pub proof fn lemma_waited_itself(self)
        ensures
            self.same_but_completed(self),
    {
        reveal(RequestSlotPages::same_but_completed);
        self.lemma_shape_itself(self);
        if let Some(u) = self.stores().units() {
            u.lemma_itself(-1);
        }
    }

    /// It holds over two waits.
    pub proof fn lemma_waited_twice(self, mid: RequestSlotPages, was: RequestSlotPages)
        requires
            self.same_but_completed(mid) && mid.same_but_completed(was),
        ensures
            self.same_but_completed(was),
    {
        reveal(RequestSlotPages::same_but_completed);
        reveal(RequestSlotPages::same_pages);
        Self::lemma_sizes_twice(was, mid, self);
        if let (Some(a), Some(m), Some(b)) = (
            was.stores().units(),
            mid.stores().units(),
            self.stores().units(),
        ) {
            b.lemma_but_twice(m, a, -1);
            b.lemma_held_twice(m, a);
        }
        assert forall|q: int|
            0 <= q < was.stores().request_slot_holders().len() implies #[trigger] self.chain(q)
            == was.chain(q) by {
            assert(mid.chain(q) == was.chain(q));
        }
        assert forall|q: int|
            0 <= q < was.stores().request_slot_holders().len() implies #[trigger] self.judged_to(q)
            == was.judged_to(q) by {
            assert(mid.judged_to(q) == was.judged_to(q));
        }
        assert forall|q: int| #[trigger] self.last_round(q) == was.last_round(q) by {
            assert(mid.last_round(q) == was.last_round(q));
        }
        assert forall|q: int|
            0 <= q < was.stores().request_slot_holders().len() implies #[trigger] self.moved(q)
            == was.moved(q) by {
            assert(mid.moved(q) == was.moved(q));
        }
        assert forall|q: int|
            0 <= q
                < was.stores().request_slot_holders().len() implies #[trigger] self.stores().unjudged(
        q) == was.stores().unjudged(q) by {
            assert(mid.stores().unjudged(q) == was.stores().unjudged(q));
        }
        assert forall|e: int, q: int|
            0 <= e < was.stores().count() && 0 <= q
                < was.stores().request_slot_holders().len() implies #[trigger] self.stores().store(
            e,
        ).list(q) == was.stores().store(e).list(q) by {
            assert(mid.stores().store(e).list(q) == was.stores().store(e).list(q));
        }
        assert forall|e: int, q: int|
            0 <= e < was.stores().count() && 0 <= q
                < was.stores().request_slot_holders().len() implies #[trigger] self.first(e, q)
            == was.first(e, q) by {
            assert(mid.first(e, q) == was.first(e, q));
        }
        assert forall|e: int| 0 <= e < was.stores().count() implies (#[trigger] self.stores().store(
            e,
        )).pool().pages() == was.stores().store(e).pool().pages() && self.stores().store(
            e,
        ).pool().reserved_pages() == was.stores().store(e).pool().reserved_pages() by {
            assert(mid.stores().store(e).pool().pages() == was.stores().store(e).pool().pages());
        }
    }

    /// **A batched request that had room still has it.**
    pub proof fn lemma_room_waited(self, was: RequestSlotPages, r: RequestSlotSteps)
        requires
            self.same_but_completed(was) && was.has_room(r),
        ensures
            self.has_room(r),
    {
        reveal(RequestSlotPages::same_but_completed);
        reveal(RequestSlotPages::has_room);
        if r.request_slot >= 0 {
            assert forall|e: int|
                0 <= e < self.stores().count() && 0 < self.sizes()[e] implies self.chain(
                r.request_slot,
            ).len() + r.new.len() <= (self.first(e, r.request_slot) + (
            #[trigger] self.stores().store(e)).list(r.request_slot).len()) * self.sizes()[e] by {
                assert(was.stores().store(e).list(r.request_slot) == self.stores().store(e).list(
                    r.request_slot,
                ) && self.first(e, r.request_slot) == was.first(e, r.request_slot));
            }
        }
    }

    /// **A record takes of the pages what it would have taken before the wait.**
    pub proof fn lemma_requests_waited(self, was: RequestSlotPages, requests: Seq<RequestSlotSteps>)
        requires
            self.same_but_completed(was) && forall|i: int|
                0 <= i < requests.len() ==> (#[trigger] requests[i]).request_slot
                    < was.stores().request_slot_holders().len(),
        ensures
            self.all_with_pages(requests) == was.all_with_pages(requests) && self.sizes()
                == was.sizes(),
    {
        reveal(RequestSlotPages::same_but_completed);
        assert forall|i: int| 0 <= i < requests.len() implies #[trigger] self.all_with_pages(
            requests,
        )[i] == was.all_with_pages(requests)[i] by {
            let r = requests[i];
            assert(self.with_pages_of(r).stores =~= was.with_pages_of(r).stores) by {
                assert forall|e: int|
                    0 <= e < self.stores().count() implies #[trigger] self.with_pages_of(
                    r,
                ).stores[e] == was.with_pages_of(r).stores[e] by {
                    if r.request_slot >= 0 {
                        assert(self.stores().store(e).list(r.request_slot) == was.stores().store(
                            e,
                        ).list(r.request_slot) && self.first(e, r.request_slot) == was.first(
                            e,
                            r.request_slot,
                        ));
                        assert(self.back(e) == was.back(e)) by {
                            reveal(RequestSlotPages::same_read_windows);
                            self.lemma_same_backs(was);
                        }
                    }
                }
            }
        }
        assert(self.all_with_pages(requests) =~= was.all_with_pages(requests));
    }

    /// Control: if a request slot's next record writes another unit, more than a wait happened. A
    /// block that was made before names the old unit.
    proof fn control_another_unit(self, was: RequestSlotPages, q: int)
        requires
            (was.stores().units(), self.stores().units()) matches (Some(a), Some(b)) && 0 <= q
                < a.request_slots() && b.next_unit_words(q) != a.next_unit_words(q),
        ensures
            !self.same_but_completed(was),
    {
        reveal(RequestSlotPages::same_but_completed);
        reveal(coral_memory_pools::units::RecurrentStatePool::unchanged_except);
        if self.same_but_completed(was) {
            assert(self.stores().units()->0.slot_unchanged(was.stores().units()->0, q));
        }
    }

    /// Control: if a request slot got one page more, more than a wait happened, so what was found
    /// of its batched request before is not used afterwards.
    proof fn control_one_page_more(self, was: RequestSlotPages, e: int, q: int)
        requires
            0 <= e < was.stores().count() && 0 <= q < was.stores().request_slot_holders().len(),
            self.stores().store(e).list(q).len() == was.stores().store(e).list(q).len() + 1,
        ensures
            !self.same_but_completed(was),
    {
        reveal(RequestSlotPages::same_but_completed);
    }
}

} // verus!
