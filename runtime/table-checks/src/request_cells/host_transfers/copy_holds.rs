//! **The pages that a copy in flight holds** (`RequestSlotPages::copy_holds`). What a copy brings
//! lies in a request slot from which no batched request goes before the copy's end was told, and
//! what a copy takes out is held by the request slot that is kept for it. So a step that may go
//! reads no page that a copy still brings (`RequestSlotPages::lemma_restored_page_held_alone`), and
//! it writes none that a copy still names (`RequestSlotPages::lemma_named_not_own`). A step may
//! read a page while a copy takes it out.
//!
//! **The same holds of the unit of a recurrent state**, which is listed under store -1
//! (`RequestSlotPages::has_unit`). An offload holds the unit that its request slot begins after,
//! and a copy that brought a state holds the request slot's own unit. No batched request that may
//! go writes a unit that is held, and none names one that a copy brings
//! (`RequestSlotPages::words_conflict_free`).
//!
//! Every call keeps these holds, except the one that tells the end of a copy
//! (`RequestSlotPages::transfer_ended`), which releases only what belongs to that copy
//! (`RequestSlotPages::copy_holds_but`). So whoever tells the end of a copy has to know that each
//! of its records is over: an offload has several.
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::moved::CopiedPages;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cell_log::page_listed,
    origins::{StoreCell, InvocationCellUse},
};
#[cfg(verus_keep_ghost)]
use crate::staged_facts::record_states::SpecUnitWords;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::units::RecurrentStatePool;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::lemma_div_pos_is_pos, mul::lemma_mul_basics};

verus! {

/// The units are the same, or they moved in a way that names no request slot but `t`.
// verus-lint: allow(no-new-open-spec): the units there or not there
pub open spec fn units_same_but(
    was: Option<RecurrentStatePool>,
    now: Option<RecurrentStatePool>,
    t: int,
) -> bool {
    was == now || match (was, now) {
        (Some(a), Some(b)) => b.unchanged_except(a, t),
        _ => false,
    }
}

/// Request slot `q` is the same in both: who holds it, the step that it goes on from, and the units
/// of its next record.
// verus-lint: allow(no-new-open-spec): three equations of one request slot
pub open spec fn unit_same(
    was: Option<RecurrentStatePool>,
    now: Option<RecurrentStatePool>,
    q: int,
) -> bool {
    was == now || match (was, now) {
        (Some(a), Some(b)) => b.is_allocated(q) == a.is_allocated(q) && b.prior_step(q)
            == a.prior_step(q) && b.next_unit_words(q) == a.next_unit_words(q),
        _ => false,
    }
}

/// Page `page` of store `store` is held for copy `copy`, by its number: the request slot of the
/// copy has it in its list.
pub ghost struct CopyHold {
    /// The copy.
    pub copy: u64,
    /// The store of pages; -1 for the units of the states.
    pub store: int,
    /// The page, or the unit.
    pub page: u32,
    /// The page belongs to that request slot alone, as does each page that the copy brings. Others
    /// may also read a page that the copy only reads.
    pub alone: bool,
}

impl RequestSlotPages {
    /// Request slot `q` has page `p` in store `e`, with `alone` where its pages are its own.
    pub(in crate::request_cells) open(in crate::request_cells) spec fn has_page(
        self,
        e: int,
        q: int,
        p: u32,
        alone: bool,
    ) -> bool {
        exists|i: int|
            0 <= i < self.stores().store(e).list(q).len() && #[trigger] self.stores().store(e).list(
                q,
            )[i] == p && (alone ==> self.open_from(e, q) <= i)
    }

    /// Request slot `q` goes on from the state in unit `x`. With `alone` that is its own unit;
    /// otherwise the unit is held for a copy out.
    pub(in crate::request_cells) open(in crate::request_cells) spec fn has_unit(
        self,
        q: int,
        x: int,
        alone: bool,
    ) -> bool {
        &&& self.stores().units() matches Some(u) && u.is_allocated(q) && u.prior_step(q) is Some
            && u.next_unit_words(q).read_unit == x && (alone ==> u.next_unit_words(q).write_unit
            == x)
        &&& !alone ==> self.out(q)
    }

    /// The request slot of the hold `w` is `q`.
    spec fn hold_at(self, w: CopyHold, q: int) -> bool {
        &&& 0 <= q < self.stores.request_slot_holders().len() && self.ran@[q].moved
            && self.transfers@[q].copies@.contains(w.copy)
        &&& if w.store == -1 {
            self.has_unit(q, w.page as int, w.alone)
        } else {
            0 <= w.store < self.stores.count() && self.has_page(w.store, q, w.page, w.alone)
        }
    }

    /// The unit that request slot `q` had, it still has.
    pub(in crate::request_cells) open(in crate::request_cells) spec fn unit_kept(
        self,
        was: RequestSlotPages,
        q: int,
    ) -> bool {
        forall|x: int, alone: bool| #[trigger]
            was.has_unit(q, x, alone) ==> self.has_unit(q, x, alone)
    }

    /// **A move of the units that names request slot `t` alone keeps the unit of every other
    /// request slot**: `units_stand`, or the state that comes into the request slot's own unit.
    pub(in crate::request_cells) proof fn lemma_unit_stays(
        self,
        was: RequestSlotPages,
        t: int,
        q: int,
    )
        requires
            units_same_but(was.stores().units(), self.stores().units(), t) && q != t && self.out(q)
                == was.out(q),
            was.stores().units() matches Some(u) ==> 0 <= q < u.request_slots(),
        ensures
            self.unit_kept(was, q),
    {
        if let (Some(a), Some(b)) = (was.stores().units(), self.stores().units()) {
            if a != b {
                reveal(RecurrentStatePool::unchanged_except);
                assert(b.slot_unchanged(a, q));
            }
        }
    }

    /// The same for a request slot of which the units say what they said before.
    pub(in crate::request_cells) proof fn lemma_unit_same(self, was: RequestSlotPages, q: int)
        requires
            unit_same(was.stores().units(), self.stores().units(), q) && self.out(q) == was.out(q),
        ensures
            self.unit_kept(was, q),
    {
    }

    /// **After a launch the units say what they said of each request slot that has a copy in
    /// flight**, since no batched request went from there. `now`: after the launch.
    pub(in crate::request_cells) open(in crate::request_cells) spec fn units_kept_for_copies(
        self,
        now: RequestSlotPages,
    ) -> bool {
        forall|q: int|
            0 <= q < self.stores().request_slot_holders().len() && self.copies(q).len() > 0
                ==> #[trigger] unit_same(self.stores().units(), now.stores().units(), q)
    }

    /// **What the copies in flight hold.**
    pub closed spec fn copy_holds(self) -> ISet<CopyHold> {
        ISet::new(|w: CopyHold| exists|q: int| #[trigger] self.hold_at(w, q))
    }

    /// **What was held is still held, except by copy `copy`**, whose end was told.
    #[verifier::opaque]
    pub open spec fn copy_holds_but(self, was: RequestSlotPages, copy: u64) -> bool {
        forall|w: CopyHold| #[trigger]
            was.copy_holds().contains(w) && w.copy != copy ==> self.copy_holds().contains(w)
    }

    /// The copies of request slot `q`, except `but`, hold what they held there.
    pub(in crate::request_cells) open(in crate::request_cells) spec fn copy_holds_kept(
        self,
        was: RequestSlotPages,
        q: int,
        but: Option<u64>,
    ) -> bool {
        was.copies(q).len() > 0 ==> {
            &&& self.moved(q) && self.out(q) == was.out(q)
            &&& forall|c: u64| #[trigger]
                was.copies(q).contains(c) && but != Some(c) ==> self.copies(q).contains(c)
            &&& forall|e: int, p: u32, alone: bool|
                0 <= e < was.stores().count() && #[trigger] was.has_page(e, q, p, alone)
                    ==> self.has_page(e, q, p, alone)
            &&& self.unit_kept(was, q)
        }
    }

    /// The same for all request slots together.
    pub(in crate::request_cells) proof fn lemma_copy_holds_kept(
        self,
        was: RequestSlotPages,
        but: Option<u64>,
    )
        requires
            self.stores().count() == was.stores().count()
                && self.stores().request_slot_holders().len()
                == was.stores().request_slot_holders().len(),
            forall|q: int|
                0 <= q < was.stores().request_slot_holders().len()
                    ==> #[trigger] self.copy_holds_kept(was, q, but),
        ensures
            forall|w: CopyHold| #[trigger]
                was.copy_holds().contains(w) && but != Some(w.copy) ==> self.copy_holds().contains(
                    w,
                ),
            but is None ==> was.copy_holds().subset_of(self.copy_holds()),
    {
        assert forall|w: CopyHold| #[trigger]
            was.copy_holds().contains(w) && but != Some(w.copy) implies self.copy_holds().contains(
            w,
        ) by {
            let q = choose|q: int| #[trigger] was.hold_at(w, q);
            assert(was.copies(q).contains(w.copy));
            assert(self.copy_holds_kept(was, q, but));
            if w.store == -1 {
                assert(was.has_unit(q, w.page as int, w.alone));
            } else {
                assert(was.has_page(w.store, q, w.page, w.alone));
            }
            assert(self.hold_at(w, q));
        }
    }

    /// The pages of request slot `q` are where they were, and no copy was started or ended. The
    /// rest of `self` may differ.
    pub(in crate::request_cells) proof fn lemma_copy_holds_itself(
        self,
        was: RequestSlotPages,
        q: int,
    )
        requires
            0 <= q < was.stores().request_slot_holders().len() && self.sizes() == was.sizes()
                && self.stores().request_slot_holders()[q]
                == was.stores().request_slot_holders()[q],
            was.copies(q).len() > 0 ==> self.moved(q) && self.out(q) == was.out(q)
                && self.unit_kept(was, q),
            forall|c: u64| #[trigger] was.copies(q).contains(c) ==> self.copies(q).contains(c),
            forall|e: int|
                0 <= e < was.stores().count() ==> (#[trigger] self.stores().store(e)).list(q)
                    == was.stores().store(e).list(q),
        ensures
            self.copy_holds_kept(was, q, None),
    {
        if was.copies(q).len() > 0 {
            assert forall|e: int, p: u32, alone: bool|
                0 <= e < was.stores().count() && #[trigger] was.has_page(
                    e,
                    q,
                    p,
                    alone,
                ) implies self.has_page(e, q, p, alone) by {
                let i = choose|i: int|
                    0 <= i < was.stores().store(e).list(q).len() && #[trigger] was.stores().store(
                        e,
                    ).list(q)[i] == p && (alone ==> was.open_from(e, q) <= i);
                assert(self.stores().store(e).list(q) == was.stores().store(e).list(q));
                assert(self.open_from(e, q) == was.open_from(e, q));
                assert(self.stores().store(e).list(q)[i] == p);
            }
        }
    }

    /// The same for every request slot but `q`, which has no copy in flight or is treated
    /// separately.
    pub(in crate::request_cells) proof fn lemma_copy_holds_beside(
        self,
        was: RequestSlotPages,
        q: int,
    )
        requires
            self.stores().slots_unchanged_except(was.stores(), q) && self.sizes() == was.sizes(),
            forall|x: int|
                0 <= x < was.stores().request_slot_holders().len() && x != q
                    ==> #[trigger] self.copies(x) == was.copies(x),
            forall|x: int|
                0 <= x < was.stores().request_slot_holders().len() && x != q ==> (
                #[trigger] self.moved(x) || was.copies(x).len() == 0),
            forall|x: int|
                0 <= x < was.stores().request_slot_holders().len() && x != q ==> (
                #[trigger] self.out(x) == was.out(x) || was.copies(x).len() == 0),
            0 <= q < was.stores().request_slot_holders().len() ==> was.copies(q).len() == 0
                || self.copy_holds_kept(was, q, None),
            forall|x: int|
                0 <= x < was.stores().request_slot_holders().len() && x != q ==> (
                #[trigger] self.unit_kept(was, x) || was.copies(x).len() == 0),
        ensures
            was.copy_holds().subset_of(self.copy_holds()),
    {
        reveal(Stores::slots_unchanged_except);
        assert forall|x: int|
            0 <= x
                < was.stores().request_slot_holders().len() implies #[trigger] self.copy_holds_kept(
            was,
            x,
            None,
        ) by {
            if x != q {
                assert(self.copies(x) == was.copies(x));
                assert(self.moved(x) || was.copies(x).len() == 0);
                assert(self.out(x) == was.out(x) || was.copies(x).len() == 0);
                assert(self.unit_kept(was, x) || was.copies(x).len() == 0);
                self.lemma_copy_holds_itself(was, x);
            }
        }
        self.lemma_copy_holds_kept(was, None);
    }

    /// `copy_holds_but`, from the request slots.
    pub(super) proof fn lemma_copy_holds_but(self, was: RequestSlotPages, copy: u64)
        requires
            self.stores().count() == was.stores().count()
                && self.stores().request_slot_holders().len()
                == was.stores().request_slot_holders().len(),
            forall|q: int|
                0 <= q < was.stores().request_slot_holders().len()
                    ==> #[trigger] self.copy_holds_kept(was, q, Some(copy)),
        ensures
            self.copy_holds_but(was, copy),
    {
        reveal(RequestSlotPages::copy_holds_but);
        self.lemma_copy_holds_kept(was, Some(copy));
    }

    /// It still holds after a further move that starts or ends no copy.
    pub proof fn lemma_copy_holds_but_on(
        self,
        mid: RequestSlotPages,
        was: RequestSlotPages,
        copy: u64,
    )
        requires
            mid.copy_holds_but(was, copy) && mid.copy_holds().subset_of(self.copy_holds()),
        ensures
            self.copy_holds_but(was, copy),
    {
        reveal(RequestSlotPages::copy_holds_but);
    }

    /// It also holds if such a move came before.
    pub proof fn lemma_copy_holds_but_before(
        self,
        mid: RequestSlotPages,
        was: RequestSlotPages,
        copy: u64,
    )
        requires
            self.copy_holds_but(mid, copy) && was.copy_holds().subset_of(mid.copy_holds()),
        ensures
            self.copy_holds_but(was, copy),
    {
        reveal(RequestSlotPages::copy_holds_but);
    }

    /// If no copy was started or ended, it holds for any `copy`.
    pub proof fn lemma_copy_holds_but_all(self, was: RequestSlotPages, copy: u64)
        requires
            was.copy_holds().subset_of(self.copy_holds()),
        ensures
            self.copy_holds_but(was, copy),
    {
        reveal(RequestSlotPages::copy_holds_but);
    }

    /// **A page that a copy still brings is in the list of no request slot from which a batched
    /// request may go**: place `i` of request slot `q` in store `w.store` has another page.
    pub proof fn lemma_restored_page_held_alone(self, w: CopyHold, q: int, i: int)
        requires
            self.inv() && self.copy_holds().contains(w) && w.alone && w.store >= 0,
            0 <= q < self.stores().request_slot_holders().len() && !self.moved(q) && 0 <= i
                < self.stores().store(w.store).list(q).len(),
        ensures
            self.stores().store(w.store).list(q)[i] != w.page,
    {
        let (p, j) = self.lemma_way_request_slot(w);
        self.lemma_open_alone(w.store, (p, j), (q, i));
    }

    /// **A page that a copy still names, even if it only reads it, is not such a request slot's
    /// own**, and a batched request writes only into its request slot's own pages (`open_from`).
    pub proof fn lemma_named_not_own(self, w: CopyHold, q: int, i: int)
        requires
            self.inv() && self.copy_holds().contains(w) && w.store >= 0,
            0 <= q < self.stores().request_slot_holders().len() && !self.moved(q) && 0 <= i
                < self.stores().store(w.store).list(q).len() && self.open_from(w.store, q) <= i,
        ensures
            self.stores().store(w.store).list(q)[i] != w.page,
    {
        let (p, j) = self.lemma_way_request_slot(w);
        self.lemma_open_alone(w.store, (q, i), (p, j));
    }

    /// The request slot of the hold, and the page's place in its list.
    proof fn lemma_way_request_slot(self, w: CopyHold) -> (at: (int, int))
        requires
            self.copy_holds().contains(w) && w.store >= 0,
        ensures
            0 <= w.store < self.stores().count() && 0 <= at.0
                < self.stores().request_slot_holders().len() && self.moved(at.0) && 0 <= at.1
                < self.stores().store(w.store).list(at.0).len(),
            self.stores().store(w.store).list(at.0)[at.1] == w.page && (w.alone ==> self.open_from(
                w.store,
                at.0,
            ) <= at.1),
    {
        let p = choose|p: int| #[trigger] self.hold_at(w, p);
        assert(self.has_page(w.store, p, w.page, w.alone));
        let j = choose|j: int|
            0 <= j < self.stores().store(w.store).list(p).len() && #[trigger] self.stores().store(
                w.store,
            ).list(p)[j] == w.page && (w.alone ==> self.open_from(w.store, p) <= j);
        (p, j)
    }

    /// The store of a hold is one of the pools', or the one that stands for the units.
    pub proof fn lemma_hold_store(self, w: CopyHold)
        requires
            self.copy_holds().contains(w),
        ensures
            w.store == -1 || 0 <= w.store < self.stores().count(),
    {
        let q = choose|q: int| #[trigger] self.hold_at(w, q);
        assert(self.hold_at(w, q));
    }

    /// **The unit that the request slot of copy `copy` goes on from is held for the copy**: for a
    /// copy out it is the unit that the copy reads, for a copy that brought the state it is the
    /// request slot's own.
    pub(super) proof fn lemma_hold_unit(self, copy: u64, q: int, x: u32, alone: bool)
        requires
            0 <= q < self.stores().request_slot_holders().len() && self.moved(q) && self.copies(
                q,
            ).contains(copy) && self.has_unit(q, x as int, alone),
        ensures
            self.copy_holds().contains(CopyHold { copy, store: -1, page: x, alone }),
    {
        assert(self.hold_at(CopyHold { copy, store: -1, page: x, alone }, q));
    }

    /// **The words of a record conflict with nothing that the copies hold**: no batched request
    /// writes a unit that is held, and none names one that a copy brings, whether it has a state
    /// there or not, since a kernel may load any unit that it is given.
    #[verifier::opaque]
    pub open spec fn words_conflict_free(self, w: SpecUnitWords) -> bool {
        forall|v: CopyHold| #[trigger]
            self.copy_holds().contains(v) && v.store == -1 ==> self.unit_conflict_free(w, v)
    }

    /// The same for one held unit.
    #[verifier::opaque]
    pub open spec fn unit_conflict_free(self, w: SpecUnitWords, v: CopyHold) -> bool {
        &&& forall|i: int| 0 <= i < w.writes.len() ==> #[trigger] w.writes[i] != v.page
        &&& v.alone ==> forall|b: int|
            0 <= b < w.reads.len() ==> (#[trigger] w.reads[b]).from != v.page
    }

    /// Words that name no unit of a request slot with a copy in flight are free of conflicts. `u`:
    /// the units.
    pub(in crate::request_cells) proof fn lemma_words_conflict_free(self, w: SpecUnitWords)
        requires
            forall|p: int, x: int, alone: bool|
                0 <= p < self.stores().request_slot_holders().len() && self.moved(p)
                    && #[trigger] self.has_unit(p, x, alone) ==> {
                    &&& forall|i: int| 0 <= i < w.writes.len() ==> #[trigger] w.writes[i] != x
                    &&& alone ==> forall|b: int|
                        0 <= b < w.reads.len() ==> (#[trigger] w.reads[b]).from != x
                },
        ensures
            self.words_conflict_free(w),
    {
        reveal(RequestSlotPages::words_conflict_free);
        reveal(RequestSlotPages::unit_conflict_free);
        assert forall|v: CopyHold| #[trigger]
            self.copy_holds().contains(v) && v.store == -1 implies self.unit_conflict_free(
            w,
            v,
        ) by {
            let p = choose|p: int| #[trigger] self.hold_at(v, p);
            assert(self.has_unit(p, v.page as int, v.alone));
        }
    }

    /// Where the model keeps no states, no unit is held.
    pub proof fn lemma_words_conflict_free_no_unit(self, w: SpecUnitWords)
        requires
            self.stores().units() is None || w.writes.len() == 0 && w.reads.len() == 0,
        ensures
            self.words_conflict_free(w),
    {
        self.lemma_words_conflict_free(w);
    }

    /// **Control: words that write a unit which a copy out reads conflict with the copies.**
    proof fn control_writes_what_goes(self, w: SpecUnitWords, v: CopyHold, i: int)
        requires
            self.copy_holds().contains(v) && v.store == -1 && 0 <= i < w.writes.len() && w.writes[i]
                == v.page,
        ensures
            !self.words_conflict_free(w),
    {
        reveal(RequestSlotPages::words_conflict_free);
        reveal(RequestSlotPages::unit_conflict_free);
        if self.words_conflict_free(w) {
            assert(self.unit_conflict_free(w, v));
        }
    }

    /// **Control: so do words that name a unit into which a copy brings a state, even if the
    /// batched request has no state before it.**
    proof fn control_reads_a_unit_that_comes(self, w: SpecUnitWords, v: CopyHold, b: int)
        requires
            self.copy_holds().contains(v) && v.store == -1 && v.alone && 0 <= b < w.reads.len()
                && w.reads[b].from == v.page,
        ensures
            !self.words_conflict_free(w),
    {
        reveal(RequestSlotPages::words_conflict_free);
        reveal(RequestSlotPages::unit_conflict_free);
        if self.words_conflict_free(w) {
            assert(self.unit_conflict_free(w, v));
        }
    }

    /// **What the request slot of copy `copy` has is held for the copy**, and what is the request
    /// slot's own is held alone.
    pub(super) proof fn lemma_hold_has(self, copy: u64, e: int, q: int, i: int)
        requires
            0 <= q < self.stores().request_slot_holders().len() && 0 <= e < self.stores().count()
                && self.moved(q) && self.copies(q).contains(copy) && 0 <= i < self.stores().store(
                e,
            ).list(q).len(),
        ensures
            self.copy_holds().contains(
                CopyHold { copy, store: e, page: self.stores().store(e).list(q)[i], alone: false },
            ),
            self.open_from(e, q) <= i ==> self.copy_holds().contains(
                CopyHold { copy, store: e, page: self.stores().store(e).list(q)[i], alone: true },
            ),
    {
        let page = self.stores().store(e).list(q)[i];
        assert(self.has_page(e, q, page, false));
        assert(self.hold_at(CopyHold { copy, store: e, page, alone: false }, q));
        if self.open_from(e, q) <= i {
            assert(self.has_page(e, q, page, true));
            assert(self.hold_at(CopyHold { copy, store: e, page, alone: true }, q));
        }
    }

    /// **Each page that record `record` lists is held for copy `copy`, and each page that it writes
    /// is held alone.** The record brings those, and names with them the pages after which they
    /// lie.
    #[verifier::opaque]
    pub open spec fn record_pages_held(self, copy: u64, record: int) -> bool {
        let t = self.log().taken[record];
        &&& t.requests.len() > 0
        &&& forall|s: int, x: int, at: StoreCell|
            0 <= s < t.requests.len() && 0 <= x < t.requests[s].chain.len() && #[trigger] t.lies(
                s,
                x,
                at,
            ) ==> {
                &&& 0 <= at.store && 0 <= at.unit <= u32::MAX && self.copy_holds().contains(
                    CopyHold { copy, store: at.store, page: at.unit as u32, alone: false },
                )
                &&& t.is_new_step(s, x) ==> self.copy_holds().contains(
                    CopyHold { copy, store: at.store, page: at.unit as u32, alone: true },
                )
            }
    }

    /// **This is true of the record that brings the piece `p`**: what comes lies after the steps
    /// that the request slot has in that store, so in pages that are the request slot's own. For a
    /// store that gets no page the record lists none.
    pub(super) proof fn lemma_record_pages_held(
        self,
        was: RequestSlotPages,
        copy: u64,
        p: CopiedPages,
        record: u64,
    )
        requires
            was.inv() && 0 < record && self.restore_logged(
                was,
                p.q,
                p.pages,
                p.text,
                p.steps,
                record,
            ) && was.places_for(p.q, p.pages, p.steps),
            0 <= p.q < was.stores().request_slot_holders().len()
                && was.stores().request_slot_holders()[p.q] is Some && !was.out(p.q),
            self.moved(p.q) && !self.out(p.q) && self.copies(p.q).contains(copy)
                && self.stores().request_slot_holders() == was.stores().request_slot_holders()
                && self.sizes() == was.sizes() && self.stores().count() == was.stores().count(),
            forall|e: int, x: int|
                0 <= e < was.stores().count() && 0 <= x < was.stores().request_slot_holders().len()
                    ==> #[trigger] self.stores().store(e).list(x) == was.stores().store(e).list(x),
        ensures
            self.record_pages_held(copy, record - 1),
    {
        reveal(RequestSlotPages::restore_logged);
        reveal(RequestSlotPages::record_pages_held);
        let (q, r) = (p.q, was.request_of_copy(p.q, p.pages, p.text, p.steps));
        let t = takes(seq![r], was.sizes()).copied();
        assert(self.log().taken[record - 1] == t);
        assert(seq![r][0] == r);
        was.lemma_had(q, p.pages);
        assert forall|s: int, x: int, at: StoreCell|
            0 <= s < t.requests.len() && 0 <= x < t.requests[s].chain.len() && #[trigger] t.lies(
                s,
                x,
                at,
            ) implies {
            &&& 0 <= at.store && 0 <= at.unit <= u32::MAX && self.copy_holds().contains(
                CopyHold { copy, store: at.store, page: at.unit as u32, alone: false },
            )
            &&& t.is_new_step(s, x) ==> self.copy_holds().contains(
                CopyHold { copy, store: at.store, page: at.unit as u32, alone: true },
            )
        } by {
            assert(s == 0 && t.requests[0].old == r.old);
            assert(takes(seq![r], was.sizes()).lies(0, x, at));
            let i = was.lemma_copy_lies(p, x, at);
            assert(self.stores().store(at.store).list(q) == was.stores().store(at.store).list(q));
            assert(self.open_from(at.store, q) == was.open_from(at.store, q));
            self.lemma_hold_has(copy, at.store, q, i);
        }
    }

    /// **What a record takes is apart from what the copies hold**: none of its batched requests
    /// lists a page that a copy holds alone, and none has a place for a new step in a page that a
    /// copy holds at all. This covers every page that a batched request lists, also those without a
    /// step yet, because a pass of a network that proposes tokens works in them right after the
    /// record.
    #[verifier::opaque]
    pub open spec fn apart_from(self, t: InvocationCellUse) -> bool {
        forall|s: int, p: int, w: CopyHold|
            0 <= s < t.requests.len() && 0 <= p && #[trigger] self.copy_holds().contains(w)
                && #[trigger] (t.unit)(w.store, s, p) == w.page ==> !w.alone && (p + 1) * (t.cells)(
                w.store,
            ) <= t.requests[s].old
    }

    /// **This is true of a record whose batched requests may go**: each is of a request slot
    /// without a copy in flight.
    pub proof fn lemma_requests_apart(self, requests: Seq<RequestSlotSteps>)
        requires
            self.inv() && forall|s: int|
                0 <= s < requests.len() ==> self.has_room(#[trigger] requests[s]),
        ensures
            self.apart_from(takes(self.all_with_pages(requests), self.sizes())),
    {
        reveal(RequestSlotPages::apart_from);
        let xs = self.all_with_pages(requests);
        let t = takes(xs, self.sizes());
        assert forall|s: int, p: int, w: CopyHold|
            0 <= s < t.requests.len() && 0 <= p && #[trigger] self.copy_holds().contains(w)
                && #[trigger] (t.unit)(w.store, s, p) == w.page implies !w.alone && (p + 1) * (
        t.cells)(w.store) <= t.requests[s].old by {
            let r = requests[s];
            assert(self.has_room(r) && xs[s] == self.with_pages_of(r));
            reveal(RequestSlotPages::has_room);
            let (e, c) = (w.store, (t.cells)(w.store));
            assert(page_listed(xs, self.sizes(), e, s, p) == w.page);
            // The units are no store of pages.
            assert(0 <= e);
            // A batched request that sits out lists nothing.
            assert(r.request_slot >= 0);
            let q = r.request_slot;
            let first = self.first(e, q) as int;
            assert(0 <= p - first < self.stores().store(e).list(q).len() && self.stores().store(
                e,
            ).list(q)[p - first] == w.page);
            if w.alone {
                self.lemma_restored_page_held_alone(w, q, p - first);
            }
            if (p + 1) * c > t.requests[s].old {
                assert(c > 0) by {
                    // A store counts no cells or some.
                    if c <= 0 {
                        assert(c == 0);
                        lemma_mul_basics(p + 1);
                    }
                }
                assert(self.cells_right(e, q) && self.good@[q] <= self.chains@[q].len());
                let open = self.stores().request_slot_holders()[q]->0.first_open_pages[e];
                assert(!self.out(q) && self.open_from(e, q) == open);
                assert((first + open) * c < (p + 1) * c);
                lemma_mul_strict_inequality_converse(first + open, p + 1, c);
                self.lemma_named_not_own(w, q, p - first);
            }
        }
    }

    /// What `apart_from` says of one position of a batched request: no copy holds its page alone,
    /// and no copy at all holds the page of a new step.
    pub proof fn lemma_apart_lies(
        self,
        t: InvocationCellUse,
        p: (int, int),
        at: StoreCell,
        w: CopyHold,
    )
        requires
            self.apart_from(t) && self.copy_holds().contains(w) && w.store == at.store && w.page
                == at.unit,
            0 <= p.0 < t.requests.len() && 0 <= p.1 && t.lies(p.0, p.1, at),
        ensures
            !w.alone && !t.is_new_step(p.0, p.1),
    {
        reveal(RequestSlotPages::apart_from);
        let c = (t.cells)(at.store);
        let q = p.1 / c;
        assert(0 <= q && p.1 < (q + 1) * c) by {
            lemma_div_pos_is_pos(p.1, c);
            lemma_fundamental_div_mod(p.1, c);
            lemma_mod_bound(p.1, c);
            lemma_mul_is_commutative(c, q);
            lemma_mul_is_distributive_add_other_way(c, q, 1);
        }
        assert((t.unit)(w.store, p.0, q) == w.page);
    }

    /// **Control: a record with a batched request in a page that a copy still brings is not apart
    /// from the copies.**
    proof fn control_reads_what_comes(self, t: InvocationCellUse, w: CopyHold)
        requires
            t.requests.len() > 0 && self.copy_holds().contains(w) && w.alone && (t.unit)(
                w.store,
                0,
                0,
            ) == w.page,
        ensures
            !self.apart_from(t),
    {
        reveal(RequestSlotPages::apart_from);
    }

    /// **Control: a page is released once an end is told.** A request slot that runs, and of which
    /// no copy is noted, holds a page as its own; then no copy is known to bring that page. So if
    /// the end of a transfer is told after the first of its records, nothing keeps a step away from
    /// the others.
    proof fn control_copy_dropped_too_early(self, w: CopyHold, q: int, i: int)
        requires
            self.inv() && 0 <= q < self.stores().request_slot_holders().len() && !self.moved(q) && 0
                <= w.store < self.stores().count() && w.alone,
            0 <= i < self.stores().store(w.store).list(q).len() && self.stores().store(
                w.store,
            ).list(q)[i] == w.page,
        ensures
            !self.copy_holds().contains(w),
    {
        if self.copy_holds().contains(w) {
            self.lemma_restored_page_held_alone(w, q, i);
        }
    }
}

} // verus!
