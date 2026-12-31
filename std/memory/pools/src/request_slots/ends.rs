//! How a request ends its part in the stores: a record that is over, marks that were judged or
//! dropped, and a slot that is left.
#[cfg(verus_keep_ghost)]
use crate::held::{
    holds_no_pages, holds_pages, moves_on, names, pass_positions_stay, rises, holder_unaffected,
};
#[cfg(verus_keep_ghost)]
use crate::pool::{PagePool, cache_holder};
#[cfg(verus_keep_ghost)]
use crate::units::RecurrentStatePool;
#[cfg(verus_keep_ghost)]
use super::{
    RequestSlotHolder, RequestSlotStore, holder_ids_distinct, lemma_units_but, holder_id_unused,
    same_states, stays_cached, store_after_record, units_stand,
};
#[cfg(verus_keep_ghost)]
use super::marks::{lemma_of_others, marks_of_other_slots};
use super::Stores;
use super::marks::{PageToOffer, drop_of};
use vstd::prelude::*;

verus! {

impl Stores {
    /// **Record `record` is over, and with it every earlier one**: what waited for them is free, in
    /// each store and among the units.
    pub fn finish_invocation_in_stores(&mut self, record: u64)
        requires
            old(self).inv() && old(self).last_invocations().1 <= record <= old(
                self,
            ).last_invocations().0,
        ensures
            final(self).inv() && final(self).last_invocations() == (
                old(self).last_invocations().0,
                record as nat,
            ) && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks(),
            final(self).count() == old(self).count() && final(self).next() == old(self).next(),
            units_stand(old(self).units(), final(self).units(), -1) && same_states(
                old(self).units(),
                final(self).units(),
            ),
            forall|e: int|
                0 <= e < old(self).count() ==> rises(
                    old(self).store(e).pool(),
                    (#[trigger] final(self).store(e)).pool(),
                ),
            forall|e: int, x: int|
                0 <= e < old(self).count() && 0 <= x < old(self).request_slot_holders().len()
                    ==> #[trigger] final(self).store(e).list(x) == old(self).store(e).list(x),
            forall|e: int, x: int|
                0 <= e < old(self).count() && 0 <= x < old(self).request_slot_holders().len()
                    ==> #[trigger] final(self).store(e).first(x) == old(self).store(e).first(x),
            stays_cached(*old(self), *final(self)),
            // What this record was the last to use is free, among the units too, and none of them
            // holds another state.
            (old(self).units(), final(self).units()) matches (Some(a), Some(b))
                ==> b.free_unit_count() >= a.free_unit_count() && b.same_unit_states(a),
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        let n = self.stores.len();
        let mut e: usize = 0;
        while e < n
            invariant
                e <= n && n == was.stores@.len() && self.stores@.len() == n && was.inv()
                    && was.finished_invocation <= record <= was.launched_invocation,
                self.units == was.units && self.launched_invocation == was.launched_invocation
                    && self.finished_invocation == was.finished_invocation
                    && self.request_slot_holders == was.request_slot_holders && self.next
                    == was.next && self.marks == was.marks,
                forall|x: int|
                    0 <= x < e ==> #[trigger] store_after_record(
                        self.store(x),
                        was.store(x),
                        was.request_slot_holders@,
                        x,
                        record,
                    ),
                forall|x: int| e <= x < n ==> #[trigger] self.store(x) == was.store(x),
            decreases n - e,
        {
            proof {
                reveal(PagePool::unchanged_except);
                reveal(Stores::slots_unchanged_except);
                reveal(Stores::pass_positions_stay);
                reveal(holder_ids_distinct);
                reveal(holds_no_pages);
                reveal(names);
                reveal(holder_id_unused);
                reveal(moves_on);
                reveal(pass_positions_stay);
            }
            let ghost before = *self;
            assert(was.store_right(was.request_slot_holders@, e as int));
            assert(self.store(e as int) == was.store(e as int));
            self.stores[e].finish_invocation_in_store(
                record,
                Ghost(was.request_slot_holders@),
                Ghost(e as int),
            );
            assert forall|x: int| 0 <= x < e + 1 implies #[trigger] store_after_record(
                self.store(x),
                was.store(x),
                was.request_slot_holders@,
                x,
                record,
            ) by {
                if x < e {
                    assert(self.store(x) == before.store(x));
                }
            }
            assert forall|x: int| e + 1 <= x < n implies #[trigger] self.store(x) == was.store(
                x,
            ) by {
                assert(self.store(x) == before.store(x));
            }
            e += 1;
        }
        let ghost mid = *self;
        if let Some(u) = &mut self.units {
            u.finish_invocations_in_units(record);
        }
        self.finished_invocation = record;
        proof {
            assert forall|x: int| 0 <= x < was.count() implies rises(
                was.store(x).pool(),
                (#[trigger] self.store(x)).pool(),
            ) by {
                assert(mid.store(x) == self.store(x));
                assert(store_after_record(
                    self.store(x),
                    was.store(x),
                    was.request_slot_holders@,
                    x,
                    record,
                ));
            }
            if was.units is Some {
                reveal(RecurrentStatePool::unchanged_except);
                let (a, b) = (was.units->0, self.units->0);
                assert forall|x: int|
                    0 <= x < was.request_slot_holders@.len() implies #[trigger] b.is_allocated(x)
                    == (was.request_slot_holders@[x] is Some) by {
                    assert(b.slot_unchanged(a, x));
                    assert(a.is_allocated(x) == (was.request_slot_holders@[x] is Some));
                }
            }
            assert forall|x: int| 0 <= x < n implies #[trigger] self.store_right(
                self.request_slot_holders@,
                x,
            ) by {
                assert(mid.store(x) == self.store(x));
                assert(store_after_record(
                    self.store(x),
                    was.store(x),
                    was.request_slot_holders@,
                    x,
                    record,
                ));
                assert(was.store_right(was.request_slot_holders@, x));
            }
            assert forall|x: int, y: int|
                0 <= x < was.count() && 0 <= y
                    < was.request_slot_holders@.len() implies #[trigger] self.store(x).list(y)
                == was.store(x).list(y) by {
                assert(mid.store(x) == self.store(x));
                assert(store_after_record(
                    self.store(x),
                    was.store(x),
                    was.request_slot_holders@,
                    x,
                    record,
                ));
            }
            assert forall|x: int, y: int|
                0 <= x < was.count() && 0 <= y
                    < was.request_slot_holders@.len() implies #[trigger] self.store(x).first(y)
                == was.store(x).first(y) by {
                assert(mid.store(x) == self.store(x));
                assert(store_after_record(
                    self.store(x),
                    was.store(x),
                    was.request_slot_holders@,
                    x,
                    record,
                ));
            }
            assert forall|x: int, p: int|
                0 <= x < was.count() && 0 <= p < was.store(x).pool().pages() && was.store(
                    x,
                ).pool().owner(p) is SoleWriter implies #[trigger] self.store(x).pool().owner(p)
                == was.store(x).pool().owner(p) by {
                assert(mid.store(x) == self.store(x));
                assert(store_after_record(
                    self.store(x),
                    was.store(x),
                    was.request_slot_holders@,
                    x,
                    record,
                ));
            }
            self.lemma_marks_stay(was);
            reveal(stays_cached);
            reveal(holder_unaffected);
            assert forall|x: int| 0 <= x < was.count() implies holder_unaffected(
                was.store(x).pool(),
                (#[trigger] self.store(x)).pool(),
                cache_holder(),
            ) by {
                assert(mid.store(x) == self.store(x));
                assert(store_after_record(
                    self.store(x),
                    was.store(x),
                    was.request_slot_holders@,
                    x,
                    record,
                ));
            }
        }
    }

    /// **Steps of request slot `q` were judged, and all count**: in store `e` the first page with a
    /// step that is not judged is `open[e]`, one that the request slot has or the next one. The
    /// pages before it stay its own until they are offered.
    pub fn judged(&mut self, q: usize, Ghost(open): Ghost<Seq<int>>)
        requires
            old(self).inv() && q < old(self).request_slot_holders().len() && old(
                self,
            ).request_slot_holders()[q as int] is Some && open.len() == old(self).count(),
            forall|e: int|
                0 <= e < open.len() ==> old(
                    self,
                ).request_slot_holders()[q as int]->0.first_open_pages[e] <= #[trigger] open[e]
                    && open[e] <= old(self).store(e).list(q as int).len(),
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), q as int)
                && final(self).marks() == old(self).marks() && final(self).units() == old(
                self,
            ).units(),
            final(self).request_slot_holders()[q as int] == Some(
                RequestSlotHolder {
                    holder_id: old(self).request_slot_holders()[q as int]->0.holder_id,
                    first_open_pages: open,
                },
            ),
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).store(e) == old(self).store(
                    e,
                ),
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        proof {
            let s = RequestSlotHolder {
                holder_id: was.request_slot_holders@[q as int]->0.holder_id,
                first_open_pages: open,
            };
            self.request_slot_holders@ = was.request_slot_holders@.update(q as int, Some(s));
            assert forall|e: int| 0 <= e < self.stores@.len() implies #[trigger] self.store_right(
                self.request_slot_holders@,
                e,
            ) by {
                assert(was.store_right(was.request_slot_holders@, e));
                assert(was.request_slot_holders()[q as int]->0.first_open_pages[e] <= open[e]);
                was.stores@[e].lemma_judged(was.request_slot_holders@, e, q as int, open);
            }
            assert forall|i: int| 0 <= i < self.marks@.len() implies self.mark_right(
                #[trigger] self.marks@[i],
            ) by {
                let m = was.marks@[i];
                assert(was.mark_right(m));
                assert forall|e: int| 0 <= e < self.stores@.len() implies #[trigger] self.may_wait(
                    m,
                    e,
                ) by {
                    assert(was.may_wait(m, e));
                    assert(was.request_slot_holders()[q as int]->0.first_open_pages[e] <= open[e]);
                }
            }
        }
    }

    /// **A page got full, and every step on it is judged and counts**: it waits to be offered to
    /// the prefix cache. It must not wait already.
    pub fn queue_page_for_cache(&mut self, m: PageToOffer)
        requires
            old(self).inv() && !old(self).marks().contains(m),
            m.request_slot < old(self).request_slot_holders().len() && old(
                self,
            ).request_slot_holders()[m.request_slot as int] is Some,
            forall|e: int| 0 <= e < old(self).count() ==> #[trigger] old(self).may_wait(m, e),
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks().push(m),
            final(self).units() == old(self).units(),
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).store(e) == old(self).store(
                    e,
                ),
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        self.marks.push_back(m);
        proof {
            assert forall|e: int| 0 <= e < self.stores@.len() implies #[trigger] self.store_right(
                self.request_slot_holders@,
                e,
            ) by {
                assert(was.store_right(was.request_slot_holders@, e));
            }
            assert forall|i: int| 0 <= i < self.marks@.len() implies self.mark_right(
                #[trigger] self.marks@[i],
            ) by {
                let o = self.marks@[i];
                if i < was.marks@.len() {
                    assert(o == was.marks@[i]);
                    assert(was.mark_right(o));
                }
                assert forall|e: int| 0 <= e < self.stores@.len() implies #[trigger] self.may_wait(
                    o,
                    e,
                ) by {
                    assert(was.may_wait(o, e));
                }
            }
            assert(self.marks@.no_duplicates()) by {
                assert forall|i: int, j: int|
                    0 <= i < self.marks@.len() && 0 <= j < self.marks@.len() && i
                        != j implies self.marks@[i] != self.marks@[j] by {
                    if i == was.marks@.len() {
                        assert(was.marks@.contains(was.marks@[j]));
                    }
                    if j == was.marks@.len() {
                        assert(was.marks@.contains(was.marks@[i]));
                    }
                }
            }
        }
    }

    /// **No page of request slot `q` waits any more, and none was offered**, since a fault may have
    /// touched them. Those of others wait as before, in their order.
    pub fn drop_marks(&mut self, q: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).units() == old(self).units() && final(self).next() == old(
                self,
            ).next(),
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).store(e) == old(self).store(
                    e,
                ),
            final(self).marks() == marks_of_other_slots(old(self).marks(), q as int),
    {
        let ghost was = *self;
        drop_of(&mut self.marks, q);
        proof {
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(moves_on);
            reveal(pass_positions_stay);
            lemma_of_others(was.marks@, q as int);
            assert forall|k: int| 0 <= k < self.marks@.len() implies self.mark_right(
                #[trigger] self.marks@[k],
            ) by {
                let o = self.marks@[k];
                let j = was.marks@.index_of(o);
                assert(was.mark_right(was.marks@[j]));
                assert forall|e: int| 0 <= e < self.stores@.len() implies #[trigger] self.may_wait(
                    o,
                    e,
                ) by {
                    assert(was.may_wait(o, e));
                }
            }
            assert forall|e: int| 0 <= e < self.stores@.len() implies #[trigger] self.store_right(
                self.request_slot_holders@,
                e,
            ) by {
                assert(was.store_right(was.request_slot_holders@, e));
            }
        }
    }

    /// Two marks that wait are for two different pages, in each store.
    pub(super) proof fn lemma_two_marks(self, a: PageToOffer, b: PageToOffer, e: int)
        requires
            self.inv() && self.mark_right(a) && self.mark_right(b) && a != b && 0 <= e
                < self.count(),
        ensures
            self.store(e).list(a.request_slot as int)[self.page_index_in_list(a, e)] != self.store(
                e,
            ).list(b.request_slot as int)[self.page_index_in_list(b, e)],
    {
        reveal(holder_ids_distinct);
        reveal(holds_no_pages);
        reveal(names);
        reveal(holder_id_unused);
        assert(self.may_wait(a, e) && self.may_wait(b, e));
        if a.request_slot == b.request_slot {
            reveal(RequestSlotStore::right);
            reveal(holds_pages);
            assert(self.store_right(self.request_slot_holders@, e));
            assert(self.stores@[e].request_slot_pages_ok(
                self.request_slot_holders@,
                e,
                a.request_slot as int,
            ));
        }
    }

    /// **The request slot gives back everything that it holds: its pages in each store, and its
    /// unit.** Its number holds nothing from here on. Pages of its marks that still wait have to be
    /// offered to the prefix cache before this, since only a holder of a page can offer it.
    pub fn release_whole_request_slot(&mut self, q: usize)
        requires
            old(self).inv() && q < old(self).request_slot_holders().len() && old(
                self,
            ).request_slot_holders()[q as int] is Some,
            forall|i: int|
                0 <= i < old(self).marks().len() ==> (#[trigger] old(self).marks()[i]).request_slot
                    != q,
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), q as int)
                && final(self).marks() == old(self).marks() && final(self).next() == old(
                self,
            ).next(),
            units_stand(old(self).units(), final(self).units(), q as int),
            (old(self).units(), final(self).units()) matches (Some(a), Some(b)) ==> {
                &&& forall|n: nat| #[trigger] b.claimed(n) == a.claimed(n)
                &&& forall|t: int, n: nat| #[trigger]
                    b.unclaimed(t, n) == (a.unclaimed(t, n) && t != q)
            },
            final(self).request_slot_holders()[q as int] is None && final(self).unjudged(q as int)
                == 0,
            forall|e: int|
                0 <= e < old(self).count() ==> (#[trigger] final(self).store(e)).list(
                    q as int,
                ).len() == 0 && final(self).store(e).first(q as int) == 0,
            stays_cached(*old(self), *final(self)),
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        let ghost now = was.request_slot_holders@.update(q as int, None);
        assert forall|i: int| 0 <= i < was.marks@.len() implies (
        #[trigger] was.marks@[i]).request_slot != q by {
            assert(was.marks()[i] == was.marks@[i]);
        }
        let n = self.stores.len();
        let mut e: usize = 0;
        proof {
            reveal(holder_unaffected);
        }
        while e < n
            invariant
                e <= n && n == was.stores@.len() && self.stores@.len() == n && q
                    < was.request_slot_holders@.len(),
                was.inv() && was.request_slot_holders@[q as int] is Some && now
                    == was.request_slot_holders@.update(q as int, None),
                self.units == was.units && self.launched_invocation == was.launched_invocation
                    && self.finished_invocation == was.finished_invocation
                    && self.request_slot_holders == was.request_slot_holders && self.next
                    == was.next && self.marks == was.marks,
                forall|x: int|
                    0 <= x < n ==> rises(was.store(x).pool(), (#[trigger] self.store(x)).pool()),
                forall|x: int|
                    0 <= x < n ==> holder_unaffected(
                        was.store(x).pool(),
                        (#[trigger] self.store(x)).pool(),
                        cache_holder(),
                    ),
                forall|x: int, p: int|
                    0 <= x < n && 0 <= p < was.store(x).pool().pages() && was.store(x).pool().owner(
                        p,
                    ) is SoleWriter && was.store(x).pool().owner(p)->holder
                        != was.request_slot_holders@[q as int]->0.holder_id
                        ==> #[trigger] self.store(x).pool().owner(p) == was.store(x).pool().owner(
                        p,
                    ),
                forall|i: int|
                    0 <= i < was.marks@.len() ==> (#[trigger] was.marks@[i]).request_slot != q,
                forall|x: int| 0 <= x < e ==> #[trigger] self.store_right(now, x),
                forall|x: int| e <= x < n ==> #[trigger] self.stores@[x] == was.stores@[x],
                forall|x: int, y: int|
                    0 <= x < n && 0 <= y < was.request_slot_holders@.len() && y != q
                        ==> #[trigger] self.store(x).list(y) == was.store(x).list(y),
                forall|x: int, y: int|
                    0 <= x < n && 0 <= y < was.request_slot_holders@.len() && y != q
                        ==> #[trigger] self.store(x).first(y) == was.store(x).first(y),
            decreases n - e,
        {
            proof {
                reveal(PagePool::unchanged_except);
                reveal(Stores::slots_unchanged_except);
                reveal(Stores::pass_positions_stay);
                reveal(holder_ids_distinct);
                reveal(holds_no_pages);
                reveal(names);
                reveal(holder_id_unused);
                reveal(moves_on);
                reveal(pass_positions_stay);
            }
            let ghost before = *self;
            assert(was.store_right(was.request_slot_holders@, e as int));
            self.stores[e].leave(q, Ghost(was.request_slot_holders@), Ghost(e as int));
            proof {
                assert forall|x: int| 0 <= x < n implies holder_unaffected(
                    was.store(x).pool(),
                    (#[trigger] self.store(x)).pool(),
                    cache_holder(),
                ) by {
                    assert(holder_unaffected(
                        was.store(x).pool(),
                        before.store(x).pool(),
                        cache_holder(),
                    ));
                    if x == e {
                        reveal(holder_unaffected);
                    } else {
                        assert(self.store(x) == before.store(x));
                    }
                }
                assert forall|x: int| 0 <= x < e + 1 implies #[trigger] self.store_right(
                    now,
                    x,
                ) by {
                    if x < e {
                        assert(before.store_right(now, x));
                    }
                }
                assert forall|x: int, y: int|
                    0 <= x < n && 0 <= y < was.request_slot_holders@.len() && y
                        != q implies #[trigger] self.store(x).list(y) == was.store(x).list(y) by {
                    assert(before.store(x).list(y) == was.store(x).list(y));
                }
                assert forall|x: int, y: int|
                    0 <= x < n && 0 <= y < was.request_slot_holders@.len() && y
                        != q implies #[trigger] self.store(x).first(y) == was.store(x).first(y) by {
                    assert(before.store(x).first(y) == was.store(x).first(y));
                }
                assert forall|x: int| 0 <= x < n implies rises(
                    was.store(x).pool(),
                    (#[trigger] self.store(x)).pool(),
                ) by {
                    assert(rises(was.store(x).pool(), before.store(x).pool()));
                    assert(rises(before.store(x).pool(), self.store(x).pool()));
                }
                assert forall|x: int, p: int|
                    0 <= x < n && 0 <= p < was.store(x).pool().pages() && was.store(x).pool().owner(
                        p,
                    ) is SoleWriter && was.store(x).pool().owner(p)->holder
                        != was.request_slot_holders@[q as int]->0.holder_id implies #[trigger] self.store(
                x).pool().owner(p) == was.store(x).pool().owner(p) by {
                    assert(before.store(x).pool().owner(p) == was.store(x).pool().owner(p));
                }
            }
            e += 1;
        }
        let ghost mid = *self;
        if let Some(u) = &mut self.units {
            u.end(q);
        }
        self.forget_batched_request(q);
        proof {
            self.request_slot_holders@ = now;
            if was.units is Some {
                reveal(RecurrentStatePool::unchanged_except);
                lemma_units_but(
                    was.units->0,
                    self.units->0,
                    was.request_slot_holders@,
                    now,
                    q as int,
                );
            }
            assert forall|i: int| 0 <= i < self.marks@.len() implies self.mark_right(
                #[trigger] self.marks@[i],
            ) by {
                let m = was.marks@[i];
                assert(was.mark_right(m) && m.request_slot != q);
                assert(was.request_slot_holders@[m.request_slot as int]->0.holder_id
                    != was.request_slot_holders@[q as int]->0.holder_id);
                assert forall|e: int| 0 <= e < self.stores@.len() implies #[trigger] self.may_wait(
                    m,
                    e,
                ) by {
                    assert(was.may_wait(m, e));
                    was.lemma_page_there(e, m.request_slot as int, was.page_index_in_list(m, e));
                    assert(mid.store(e) == self.store(e));
                    assert(mid.store(e).list(m.request_slot as int) == was.store(e).list(
                        m.request_slot as int,
                    ));
                    assert(mid.store(e).first(m.request_slot as int) == was.store(e).first(
                        m.request_slot as int,
                    ));
                    let p = was.store(e).list(m.request_slot as int)[was.page_index_in_list(
                        m,
                        e,
                    )] as int;
                    assert(mid.store(e).pool().owner(p) == was.store(e).pool().owner(p));
                }
            }
            assert forall|x: int| 0 <= x < n implies #[trigger] self.store_right(now, x) by {
                assert(mid.store_right(now, x));
                assert(mid.store(x) == self.store(x));
            }
            assert forall|x: int, y: int|
                0 <= x < n && 0 <= y < was.request_slot_holders@.len() && y
                    != q implies #[trigger] self.store(x).list(y) == was.store(x).list(y) by {
                assert(mid.store(x).list(y) == was.store(x).list(y));
                assert(mid.store(x) == self.store(x));
            }
            assert forall|x: int, y: int|
                0 <= x < n && 0 <= y < was.request_slot_holders@.len() && y
                    != q implies #[trigger] self.store(x).first(y) == was.store(x).first(y) by {
                assert(mid.store(x).first(y) == was.store(x).first(y));
                assert(mid.store(x) == self.store(x));
            }
            assert forall|x: int| 0 <= x < n implies rises(
                was.store(x).pool(),
                (#[trigger] self.store(x)).pool(),
            ) by {
                assert(mid.store(x) == self.store(x));
            }
            assert forall|x: int| 0 <= x < self.stores@.len() implies (#[trigger] self.store(
                x,
            )).list(q as int).len() == 0 && self.store(x).first(q as int) == 0 by {
                assert(self.store_right(now, x));
                reveal(RequestSlotStore::right);
                assert(self.stores@[x].request_slot_pages_ok(now, x, q as int));
            }
            reveal(stays_cached);
            reveal(holder_unaffected);
            assert forall|x: int| 0 <= x < was.count() implies holder_unaffected(
                was.store(x).pool(),
                (#[trigger] self.store(x)).pool(),
                cache_holder(),
            ) by {
                assert(mid.store(x) == self.store(x));
            }
        }
    }
}

} // verus!
