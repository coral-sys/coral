//! **A chat's transfers between the GPU and the host's memory.** Out: a copy reads pages and a
//! state that stay (`RequestSlotPages::launch_offload`). Back: copies bring what a request slot
//! lacks into its own places (`RequestSlotPages::launch_restore`). Once the host has seen their
//! ends, the request slot stands after the last step and runs on
//! (`RequestSlotPages::transfer_ended`). The steps are old ones, those of the chat's own text.
//!
//! **A copy holds its places itself, by its own number, until its own end was seen**, whatever
//! queue it runs on: the clock of the records says nothing of it. A copy back takes a number among
//! the records too, for who wrote a cell. Its places are those of a request slot, and a request
//! slot that a copy is on its way for is not left (`RequestSlotPages::leave` says no). It may be
//! given up (`RequestSlotPages::gives_up`), and is left when its last copy has ended. What goes out
//! is held by a request slot too, which is held there for that alone and takes the piece that the
//! copy reads, in one call.
//!
//! **The request slot's places are named here**, from its own list and its own unit, never by the
//! caller: so no two values come to one place, and none to a place that another chat has. The
//! caller says where each value lies in the host's memory, and the values that are missing decide
//! how many it has to say.
//!
//! **Each store counts for itself.** A model may read one store whole and another a window back, so
//! a request slot begins at another page in each ([`RequestSlotPages::begins_in`]), lacks other
//! pages, and gets them by copies of their own. How many steps lie there is
//! `RequestSlotPages::filled`, and the request slot runs only once every store has them all.
use super::*;
use coral_collections::ragged::Ragged;
use coral_memory_pools::host_cache::HostCachePools;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::request_slots::{
    marked_page_shared, marks_of_other_slots,
    ways::{lemma_but_twice, lemma_cached_twice},
    PageToOffer,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::CellContents;

mod restore;
pub mod copy_holds;
mod offload;
#[cfg(verus_keep_ghost)]
pub use restore::{in_host_cache, device_places_distinct};
#[cfg(verus_keep_ghost)]
pub use copy_holds::CopyHold;
#[cfg(verus_keep_ghost)]
pub use copy_holds::unit_same;
#[cfg(verus_keep_ghost)]
pub use offload::{has_move, lemma_that_move, newly_filled};
pub use why::{RestoreRefused, OffloadRefused};

/// The enums are in a module of their own: Verus generates accessors for the fields, which carry no
/// documentation.
mod why {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Why nothing goes out. Nothing changed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OffloadRefused {
    /// Nobody holds this request slot, or it already has pages, a state or steps, or a copy is
    /// in flight for it.
    NotHere,
    /// Neither a page nor a state is named, or there is not one list for each store.
    Nothing,
    /// The prefix cache does not hold this page.
    NotKept {
        /// The store.
        store: usize,
        /// The page.
        place: u32,
    },
    /// The prefix cache does not hold the state after this step.
    NoState,
    /// Too few places of this kind are free in the host's memory.
    Full {
        /// The kind.
        kind: usize,
    },
}

/// Why no request came back. Nothing changed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RestoreRefused {
    /// Nobody holds the request slot, or it already ran steps of its own, or it was given
    /// up.
    NotHere,
    /// Neither a page nor a state is missing.
    Nothing,
    /// The pages named for this store are not exactly the missing ones.
    Pages {
        /// The store.
        store: usize,
    },
    /// The request slot has too few pages of this store.
    NoPlace {
        /// The store.
        store: usize,
    },
    /// The prefix cache does not hold this place in the host cache: no value lies there.
    NotKept {
        /// The kind.
        kind: usize,
        /// The place.
        place: u32,
    },
    /// The model keeps states and none comes with the last piece, or a state is named that
    /// is not to come.
    State,
}

} // verus!
}

verus! {

/// What a request comes back to.
pub struct RestoreRequest<'a> {
    /// How many steps it has afterwards, in the stores that get a page.
    pub steps: usize,
    /// The number of the last of them.
    pub last: u64,
    /// For each store, the places in the host cache of the next pages that the request slot lacks
    /// there, in the text's order. A store for which nothing is named stays as it is.
    pub pages: &'a Ragged<u32>,
    /// The place in the host cache of the state after the last step, where the model keeps states.
    /// It comes with the last piece.
    pub recurrent_state: Option<u32>,
    /// More pieces follow, in copies of their own. The request slot does not run before the last
    /// one came.
    pub more: bool,
}

/// The two numbers of a copy back.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CopyNumbers {
    /// The number that it takes among the records of the path, though it has no step: it tells who
    /// wrote a cell.
    pub record: u64,
    /// Its own number among the copies: it holds its places by this one until its own end was seen.
    /// The parts on all GPUs share one number: a place's number means its part on each of them.
    pub copy: u64,
}

/// How a transfer stands after the end of one of its copies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TransferProgress {
    /// No copy of this number is in flight for this request slot: the name is an old one. Nothing
    /// changed.
    Unknown,
    /// Other copies are in flight, or are still to go.
    InProgress,
    /// All is there: the request slot stands after the last step, all its steps are judged, and it
    /// may run.
    Runnable,
    /// The request slot is empty: it was given up, a copy failed, or it was held for a copy out,
    /// which has ended. All its places are given back.
    Vacated,
}

/// The copies in flight for a request slot.
pub struct SlotTransfers {
    /// Their numbers.
    pub copies: Vec<u64>,
    /// It was given up, or a copy failed.
    pub failed_or_cancelled: bool,
}

/// One value that a copy takes between the two memories.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KeptMove {
    /// Its kind: the number of its store, or, for a state, the number after the last store's.
    pub kind: usize,
    /// Its place on the GPU: the same number on every GPU, each of which has its own part there.
    pub device_place: u32,
    /// Its place in the host's memory.
    pub host_place: u32,
}

/// How many steps of a request slot's text lie in its pages, store by store.
pub struct StepsThere {
    /// By store.
    pub by_store: Vec<usize>,
}

impl StepsThere {
    /// `to` in each of `n` stores.
    pub(super) fn same(n: usize, to: usize) -> (t: StepsThere)
        ensures
            t.by_store@.len() == n && forall|e: int| 0 <= e < n ==> #[trigger] t.by_store@[e] == to,
    {
        let mut l: Vec<usize> = Vec::with_capacity(n);
        while l.len() < n
            invariant
                l@.len() <= n && forall|e: int| 0 <= e < l@.len() ==> #[trigger] l@[e] == to,
            decreases n - l@.len(),
        {
            l.push(to);
        }
        StepsThere { by_store: l }
    }
}

impl SlotTransfers {
    /// No copy is in flight.
    fn none() -> (t: SlotTransfers)
        ensures
            t.copies@.len() == 0 && !t.failed_or_cancelled,
    {
        SlotTransfers { copies: vec![], failed_or_cancelled: false }
    }

    /// No copy is in flight for any of `request_slots` request slots.
    pub(super) fn none_for(request_slots: usize) -> (l: Vec<SlotTransfers>)
        ensures
            l@.len() == request_slots && forall|q: int|
                0 <= q < request_slots ==> (#[trigger] l@[q]).copies@.len() == 0
                    && !l@[q].failed_or_cancelled,
    {
        let mut l: Vec<SlotTransfers> = Vec::with_capacity(request_slots);
        while l.len() < request_slots
            invariant
                l@.len() <= request_slots && forall|q: int|
                    0 <= q < l@.len() ==> (#[trigger] l@[q]).copies@.len() == 0
                        && !l@[q].failed_or_cancelled,
            decreases request_slots - l@.len(),
        {
            l.push(SlotTransfers::none());
        }
        l
    }
}

impl RequestSlotPages {
    /// **The prefix cache holds page `k` of the text of request slot `q`, which came back, again
    /// too, in all stores or in none** (`Stores::share_restored_page`), for the mark that it stands
    /// at. To be called after `TransferProgress::Runnable` and before the request slot's first new
    /// steps, from the first restored page on, together with the index's own part. Otherwise no
    /// later page of the chat ever goes in, since the cache asks for the one before. `false`: it is
    /// not a judged page that the request slot alone holds, and nothing changed.
    ///
    /// The restored state stays like any other: `RequestSlotPages::keep_state`, then
    /// `Stores::claim_state`.
    pub fn page_stays(&mut self, q: usize, k: usize) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).log() == old(self).log() && final(self).same_sizes(
                *old(self),
            ) && final(self).adds_no_state(*old(self)),
            final(self).stores().marks() == old(self).stores().marks()
                && final(self).stores().request_slot_holders() == old(
                self,
            ).stores().request_slot_holders() && final(self).stores().last_invocations() == old(
                self,
            ).stores().last_invocations() && (!ok ==> *final(self) == *old(self)),
            final(self).sizes() == old(self).sizes() && forall|e: int| #[trigger]
                final(self).back(e) == old(self).back(e),
            forall|x: int| #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int| #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            ok ==> final(self).stores().unchanged_except(old(self).stores(), -1)
                && final(self).units() == old(self).units() && !old(self).moved(q as int),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x)
                    && final(self).judged_to(x) == old(self).judged_to(x) && final(self).moved(x)
                    == old(self).moved(x),
            ok ==> q < old(self).stores().request_slot_holders().len() && forall|e: int|
                0 <= e < old(self).stores().count() ==> marked_page_shared(
                    old(self).stores().store(e),
                    #[trigger] final(self).stores().store(e),
                    PageToOffer { request_slot: q, page_index: k },
                ),
    {
        let ghost was = *self;
        proof {
            self.lemma_sizes_itself(*self);
            self.lemma_no_state_itself();
        }
        let mut e: usize = 0;
        while e < self.cells.len()
            invariant
                *self == was && was.inv() && was == *old(self) && was.same_sizes(was)
                    && was.adds_no_state(was) && e <= self.cells@.len() == was.stores.count(),
                forall|x: int|
                    0 <= x < e ==> was.judged_in(q as int) && k - (#[trigger] was.stores.store(
                        x,
                    )).first(q as int)
                        < was.stores.request_slot_holders()[q as int]->0.first_open_pages[x],
            decreases self.cells@.len() - e,
        {
            if !self.is_judged(e, q, k) {
                return false;
            }
            e += 1;
        }
        if !self.is_assigned(q) || self.ran[q].moved {
            return false;
        }
        let ok = self.stores.share_restored_page(q, k);
        proof {
            if ok {
                self.lemma_stays(was);
            }
        }
        ok
    }

    /// **The same in store `e` alone** (`Stores::share_restored_page_in`): the prefix cache holds
    /// the page there too, and each other store is as it was. This is for a model that reads one
    /// store a window back: there the request slot has only the last pages, and each store's part
    /// of the index says for itself what it holds.
    pub fn page_stays_in(&mut self, e: usize, q: usize, k: usize) -> (ok: bool)
        requires
            old(self).inv() && e < old(self).stores().count(),
        ensures
            final(self).inv() && final(self).log() == old(self).log() && final(self).same_sizes(
                *old(self),
            ) && final(self).adds_no_state(*old(self)),
            final(self).stores().marks() == old(self).stores().marks()
                && final(self).stores().request_slot_holders() == old(
                self,
            ).stores().request_slot_holders() && final(self).stores().last_invocations() == old(
                self,
            ).stores().last_invocations() && (!ok ==> *final(self) == *old(self)),
            final(self).sizes() == old(self).sizes() && forall|e: int| #[trigger]
                final(self).back(e) == old(self).back(e),
            forall|x: int| #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int| #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            ok ==> final(self).stores().unchanged_except(old(self).stores(), -1)
                && final(self).units() == old(self).units() && !old(self).moved(q as int),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x)
                    && final(self).judged_to(x) == old(self).judged_to(x) && final(self).moved(x)
                    == old(self).moved(x),
            // The page is there, full of judged steps, and nobody else had it.
            ok ==> q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is Some && old(
                self,
            ).stores().slot_alone_holds_marked(
                PageToOffer { request_slot: q, page_index: k },
                e as int,
            ) && old(self).stores().page_index_in_list(
                PageToOffer { request_slot: q, page_index: k },
                e as int,
            ) < old(self).stores().request_slot_holders()[q as int]->0.first_open_pages[e as int],
            ok ==> marked_page_shared(
                old(self).stores().store(e as int),
                final(self).stores().store(e as int),
                PageToOffer { request_slot: q, page_index: k },
            ),
            ok ==> forall|x: int|
                0 <= x < old(self).stores().count() && x != e
                    ==> #[trigger] final(self).stores().store(x) == old(self).stores().store(x),
    {
        let ghost was = *self;
        proof {
            self.lemma_sizes_itself(*self);
            self.lemma_no_state_itself();
        }
        if !self.is_judged(e, q, k) {
            return false;
        }
        let ok = self.stores.share_restored_page_in(e, q, k);
        proof {
            if ok {
                self.lemma_stays(was);
            }
        }
        ok
    }

    /// A request holds request slot `q`, and either no copy moved it or its transfer is over.
    spec fn judged_in(self, q: int) -> bool {
        0 <= q < self.stores.request_slot_holders().len()
            && self.stores.request_slot_holders()[q] is Some && !self.moved(q)
    }

    /// Whether all steps of page `k` of request slot `q` in store `e` are judged.
    fn is_judged(&self, e: usize, q: usize, k: usize) -> (b: bool)
        requires
            self.inv() && e < self.stores().count(),
        ensures
            b ==> self.judged_in(q as int) && k - self.stores().store(e as int).first(q as int)
                < self.stores().request_slot_holders()[q as int]->0.first_open_pages[e as int],
    {
        if !self.is_assigned(q) {
            return false;
        }
        let r = self.ran[q];
        proof {
            assert(self.ran_right(r, q as int));
        }
        if r.moved || k == usize::MAX {
            return false;
        }
        let size = self.cells[e];
        assert(size == self.sizes@[e as int]);
        let ends = match (k + 1).checked_mul(size) {
            Some(n) => size > 0 && n <= r.good,
            None => false,
        };
        proof {
            if ends {
                assert(self.cells_right(e as int, q as int));
                let (first, open, s) = (
                    self.first(e as int, q as int) as int,
                    self.stores.request_slot_holders()[q as int]->0.first_open_pages[e as int],
                    size as int,
                );
                lemma_mul_strict_inequality_converse(k + 1, first + open + 1, s);
            }
        }
        ends
    }

    /// The request slots are as they were after the move.
    proof fn lemma_stays(self, was: RequestSlotPages)
        requires
            was.inv() && self == (RequestSlotPages { stores: self.stores, ..was })
                && self.stores.inv() && self.stores.unchanged_except(was.stores, -1)
                && self.stores.request_slot_holders() == was.stores.request_slot_holders()
                && self.units() == was.units(),
        ensures
            self.inv() && self.same_sizes(was) && self.adds_no_state(was)
                && self.stores.last_invocations() == was.stores.last_invocations(),
    {
        was.lemma_state_as_it_was(-1);
        self.lemma_lent(was);
        reveal(Stores::slots_unchanged_except);
    }

    /// **Request slot `q` begins in store `e` with the pages `pages`**, which the prefix cache
    /// holds. The first of them is page `from` of its text, and those before it are not in its list
    /// (a store read a window back has only the last pages). It comes back to the first `to.0`
    /// steps of `text`, of which `to.1` is the number of the last one, and what it lacks of them
    /// comes by copies ([`RequestSlotPages::launch_restore`]). Each store that has pages here is
    /// begun by a call of its own, before the request slot gets places for the others, and none of
    /// the calls asks what lies in another store. `false`: the cache no longer has the pages, or
    /// more hold one of them than can be counted, or the request slot ran steps or is held for a
    /// copy out. Nothing changed then.
    pub fn begins_in(
        &mut self,
        e: usize,
        q: usize,
        from: usize,
        pages: &[u32],
        to: (usize, u64),
        Ghost(text): Ghost<Seq<StepId>>,
    ) -> (ok: bool)
        requires
            old(self).inv() && e < old(self).stores().count() && 0 < old(self).sizes()[e as int],
            // A request holds the slot and has no page of the store yet. That it ran nothing is
            // asked here: it just got the slot, or began in another store.
            q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is Some && old(self).state_units().unjudged(
                q as int,
            ) == 0 && !old(self).copy_in_flight(q as int),
            old(self).stores().store(e as int).list(q as int).len() == 0,
            // The text, as far as the request comes back to it.
            0 < to.0 <= text.len() && text[to.0 - 1].0 == to.1 && old(self).chain(
                q as int,
            ).is_prefix_of(text) && old(self).chain(q as int).len() <= to.0,
            // The pages hold just its steps from there on. A store that is read whole begins with
            // the first page, and where there is only one store the pages are all that the request
            // has.
            pages@.no_duplicates() && window_cells(
                old(self).log().held,
                e as int,
                old(self).sizes()[e as int] as int,
                from as nat,
                pages@,
                text,
                (from + pages@.len()) * old(self).sizes()[e as int],
            ),
            from <= u32::MAX && (old(self).back(e as int) is None ==> from == 0) && (from
                + pages@.len()) * old(self).sizes()[e as int] <= to.0,
            old(self).stores().count() == 1 ==> (from + pages@.len()) * old(self).sizes()[e as int]
                == to.0,
        ensures
            final(self).inv() && final(self).log() == old(self).log() && final(self).same_sizes(
                *old(self),
            ) && final(self).keeps_cache(*old(self)) && final(self).adds_no_state(*old(self)),
            !ok ==> *final(self) == *old(self),
            ok ==> final(self).stores().store(e as int).list(q as int) == pages@
                && final(self).first(e as int, q as int) == from && final(self).filled(
                e as int,
                q as int,
            ) == (from + pages@.len()) * old(self).sizes()[e as int],
            ok ==> forall|x: int|
                0 <= x < old(self).stores().count() && x != e
                    ==> #[trigger] final(self).stores().store(x) == old(self).stores().store(x),
            ok ==> forall|x: int|
                0 <= x < old(self).stores().count() && x != e ==> #[trigger] final(self).filled(
                    x,
                    q as int,
                ) == old(self).filled(x, q as int),
            ok ==> forall|x: int|
                0 <= x < old(self).stores().count() && x != e ==> #[trigger] final(self).first(
                    x,
                    q as int,
                ) == old(self).first(x, q as int),
            ok ==> final(self).chain(q as int) == text.take(to.0 as int) && final(self).moved(
                q as int,
            ) && final(self).bare(q as int) && !final(self).copy_in_flight(q as int),
            final(self).stores().request_slot_holders()[q as int] is Some
                && final(self).state_units().unjudged(q as int) == 0 && (ok ==> !final(self).out(
                q as int,
            )),
            final(self).stores().marks() == old(self).stores().marks()
                && final(self).stores().last_invocations() == old(self).stores().last_invocations(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).moved(x) == old(self).moved(x),
    {
        proof {
            self.lemma_keeps_itself();
            self.lemma_sizes_itself(*self);
            self.lemma_no_state_itself();
        }
        let (steps, last) = to;
        let r = self.ran[q];
        // No copy goes to a request slot that follows rounds.
        if self.by_round || r.out || r.stepped || (if r.moved {
            !r.bare
        } else {
            r.steps > 0
        }) || self.stores.has_list(e, pages).is_err() {
            return false;
        }
        let ghost was = *self;
        let n = self.cells.len();
        let size = self.cells[e];
        proof {
            assert(size == self.sizes@[e as int]);
            assert(was.ran_right(was.ran@[q as int], q as int) && was.transfers_right(
                was.transfers@[q as int],
                q as int,
            ));
            assert(was.cells_right(e as int, q as int));
            // A page that waits stands in each store, so no page of a request slot that has none
            // here waits.
            assert forall|i: int| 0 <= i < was.stores.marks().len() implies (
            #[trigger] was.stores.marks()[i]).request_slot != q by {
                was.stores.lemma_mark(i);
                assert(was.stores.may_wait(was.stores.marks()[i], e as int));
            }
        }
        let mut ends: Vec<usize> = Vec::with_capacity(n);
        while ends.len() < n
            invariant
                self.inv() && *self == was && n == was.stores.count() && ends@.len() <= n && q
                    < was.stores.request_slot_holders().len() && e < n && 0 < size && (from
                    + pages@.len()) * size <= steps && from <= u32::MAX,
                forall|x: int|
                    0 <= x < ends@.len() ==> #[trigger] ends@[x] == if x == e {
                        (from + pages@.len()) * size
                    } else {
                        was.filled(x, q as int)
                    },
            decreases n - ends@.len(),
        {
            let x = ends.len();
            let to = if x == e {
                proof {
                    lemma_mul_inequality(1, size as int, from + pages@.len());
                    lemma_mul_is_commutative(from + pages@.len(), size as int);
                }
                (from + pages.len()) * size
            } else {
                self.filled_of(x, q)
            };
            ends.push(to);
        }
        self.stores.set_first_page(e, q, from);
        let ghost mid = self.stores;
        proof {
            reveal(Stores::slots_unchanged_except);
            was.stores.lemma_request_slot(e as int, q as int);
            assert(mid.holds_exactly_closed_pages(e as int, q as int, Seq::empty())) by {
                assert(mid.store(e as int).list(q as int) =~= Seq::<u32>::empty());
            }
            mid.lemma_list_stays(was.stores, e as int, pages@);
        }
        self.stores.share_list_with_slot(e, q, pages);
        proof {
            lemma_but_twice(was.stores, mid, self.stores, q as int, q as int);
            lemma_cached_twice(was.stores, mid, self.stores);
        }
        self.numbers.moved_all(q, Ghost(was.stores), Ghost(self.stores));
        self.ends.set(q, StepsThere { by_store: ends });
        self.ran.set(
            q,
            RequestProgress {
                here: true,
                steps,
                last,
                good: r.good,
                waits: 0,
                run: 0,
                before: 0,
                moved: true,
                bare: true,
                out: false,
                stepped: false,
            },
        );
        proof {
            self.chains@ = was.chains@.insert(q as int, text.take(steps as int));
            was.lemma_begins_in(*self, (e as int, q as int), from as int, pages@, text);
            assert forall|x: int|
                0 <= x < was.stores().count() && x != e implies #[trigger] self.first(x, q as int)
                == was.first(x, q as int) by {
                assert(self.stores().store(x) == was.stores().store(x));
            }
        }
        true
    }

    /// All is right after the call: `now` is this but for the request slot's places in store
    /// `at.0`, and request slot `at.1` lacks the rest of `text`.
    proof fn lemma_begins_in(
        self,
        now: RequestSlotPages,
        at: (int, int),
        from: int,
        pages: Seq<u32>,
        text: Seq<StepId>,
    )
        requires
            self.inv() && 0 <= at.0 < self.stores.count() && 0 < self.sizes@[at.0] && 0 <= at.1
                < self.stores.request_slot_holders().len()
                && self.stores.request_slot_holders()[at.1] is Some && self.state_units().unjudged(
                at.1,
            ) == 0 && !self.out(at.1) && !self.copy_in_flight(at.1),
            self.moved(at.1) ==> self.bare(at.1),
            !self.moved(at.1) ==> self.chain(at.1).len() == 0,
            !self.by_round,
            now == (RequestSlotPages {
                stores: now.stores,
                numbers: now.numbers,
                ends: now.ends,
                ran: now.ran,
                chains: now.chains,
                ..self
            }) && now.numbers.right(now.stores) && now.numbers.issuer() == self.numbers.issuer(),
            now.stores.inv() && now.stores.unchanged_except(self.stores, at.1) && now.stores.marks()
                == self.stores.marks() && now.units() == self.units() && stays_cached(
                self.stores,
                now.stores,
            ),
            now.stores.request_slot_holders()[at.1] == Some(
                RequestSlotHolder {
                    holder_id: self.stores.request_slot_holders()[at.1]->0.holder_id,
                    first_open_pages:
                        self.stores.request_slot_holders()[at.1]->0.first_open_pages.update(
                        at.0,
                        pages.len() as int,
                    ),
                },
            ),
            now.stores.store(at.0).list(at.1) == pages && now.stores.store(at.0).first(at.1) == from
                && forall|x: int|
                0 <= x < self.stores.count() && x != at.0 ==> #[trigger] now.stores.store(x)
                    == self.stores.store(x),
            ({
                let (b, size) = (now.ran@[at.1], self.sizes@[at.0] as int);
                &&& now.ran@ == self.ran@.update(at.1, b) && b == (RequestProgress {
                    here: true,
                    steps: b.steps,
                    last: b.last,
                    good: self.ran@[at.1].good,
                    waits: 0,
                    run: 0,
                    before: 0,
                    moved: true,
                    bare: true,
                    out: false,
                    stepped: false,
                }) && !self.ran@[at.1].stepped
                &&& 0 < b.steps <= text.len() && b.last == text[b.steps - 1].0 && self.chain(
                    at.1,
                ).is_prefix_of(text) && self.chain(at.1).len() <= b.steps && now.chains@
                    == self.chains@.insert(at.1, text.take(b.steps as int))
                &&& window_cells(
                    self.log@.held,
                    at.0,
                    size,
                    from as nat,
                    pages,
                    text,
                    (from + pages.len()) * size,
                )
                &&& 0 <= from <= u32::MAX && (self.back(at.0) is None ==> from == 0) && (from
                    + pages.len()) * size <= b.steps && (self.stores.count() == 1 ==> (from
                    + pages.len()) * size == b.steps)
                &&& now.ends@ == self.ends@.update(at.1, now.ends@[at.1])
                    && now.ends@[at.1].by_store@.len() == self.stores.count()
                &&& forall|x: int|
                    0 <= x < self.stores.count() ==> #[trigger] now.ends@[at.1].by_store@[x] == if x
                        == at.0 {
                        (from + pages.len()) * size
                    } else {
                        self.filled(x, at.1)
                    }
            }),
        ensures
            now.inv() && now.same_sizes(self) && now.keeps_cache(self) && now.adds_no_state(self)
                && now.stores.last_invocations() == self.stores.last_invocations()
                && now.state_units().unjudged(at.1) == 0,
    {
        let (e, q) = at;
        assert(self.ran_right(self.ran@[q], q) && self.good@[q] <= self.chains@[q].len());
        self.lemma_state_as_it_was(q);
        now.lemma_same_sizes(self, q, -1);
        now.lemma_unjudged_kept(self, q);
        reveal(Stores::slots_unchanged_except);
        now.lemma_ties_stay(self, q);
        self.lemma_no_rounds(now);
        now.lemma_ties_all(q);
        now.lemma_stamps_stay(self);
        now.lemma_only_copies_after_move(self, q);
        lemma_claims_stay(self.units(), now.units());
        now.lemma_keeps_by_log(self);
        assert forall|x: int| 0 <= x < now.transfers@.len() implies now.transfers_right(
            #[trigger] now.transfers@[x],
            x,
        ) by {
            assert(self.transfers_right(self.transfers@[x], x));
        }
        assert forall|x: int| 0 <= x < now.ran@.len() implies now.ran_right(
            #[trigger] now.ran@[x],
            x,
        ) by {
            assert(self.ran_right(self.ran@[x], x));
        }
        assert forall|x: int| 0 <= x < now.ends@.len() implies (
        #[trigger] now.ends@[x]).by_store@.len() == now.stores.count() by {
            assert(self.ends@[x].by_store@.len() == self.stores.count());
        }
        assert forall|x: int| 0 <= x < now.stores.request_slot_holders().len() implies covers(
            #[trigger] now.state_units().unjudged(x) as int,
            now.chains@[x].len() - now.good@[x],
        ) by {
            assert(covers(
                self.state_units().unjudged(x) as int,
                self.chains@[x].len() - self.good@[x],
            ));
        }
        assert forall|d: int, x: int|
            0 <= d < now.stores.count() && 0 <= x
                < now.stores.request_slot_holders().len() implies #[trigger] now.cells_right(
            d,
            x,
        ) by {
            assert(self.cells_right(d, x));
            if x == q && 0 < self.sizes@[d] {
                assert(now.filled(d, q) == now.ends@[q].by_store@[d]);
                if d == e {
                    Self::lemma_text_on(
                        self.log@.held,
                        (d, self.sizes@[d] as int),
                        from as nat,
                        pages,
                        text,
                        now.chains@[q],
                        now.filled(d, q),
                    );
                } else {
                    Self::lemma_text_on(
                        self.log@.held,
                        (d, self.sizes@[d] as int),
                        self.first(d, q),
                        self.stores.store(d).list(q),
                        self.chains@[q],
                        now.chains@[q],
                        self.filled(d, q),
                    );
                }
            }
        }
    }

    /// A list that holds the first `done` steps of a text holds those of any other text that begins
    /// with the same ones. `at`: the store, and the cells of its pages.
    proof fn lemma_text_on(
        held: CellContents,
        at: (int, int),
        first: nat,
        list: Seq<u32>,
        chain: Seq<StepId>,
        more: Seq<StepId>,
        done: int,
    )
        requires
            0 < at.1 && window_cells(held, at.0, at.1, first, list, chain, done) && done
                <= more.len() && forall|j: int| 0 <= j < done ==> #[trigger] more[j] == chain[j],
        ensures
            window_cells(held, at.0, at.1, first, list, more, done),
    {
        let off = first * at.1;
        vstd::arithmetic::mul::lemma_mul_nonnegative(first as int, at.1);
        lemma_chain_goes_on(held, at.0, at.1, list, chain.skip(off), more.skip(off), done - off);
    }

    /// The number of the last step of the request at request slot `q`. `None`: it has none.
    pub fn last_of(&self, q: usize) -> (n: Option<u64>)
        requires
            self.inv() && q < self.stores().request_slot_holders().len(),
        ensures
            n matches Some(n) ==> self.chain(q as int).len() > 0 && self.chain(q as int).last()
                == StepId(n as nat),
    {
        let r = self.ran[q];
        assert(self.ran_right(self.ran@[q as int], q as int));
        if r.steps == 0 {
            None
        } else {
            Some(r.last)
        }
    }

    /// **Nobody wants request slot `q` any more, and a copy is in flight for it**: nothing of the
    /// transfer counts, and the request slot is left at the end of its last copy. `false`: no copy
    /// is in flight, so the request slot can be left at once (`RequestSlotPages::leave`), and
    /// nothing changed.
    pub fn gives_up(&mut self, q: usize) -> (waits: bool)
        requires
            old(self).inv(),
        ensures
            waits ==> final(self).failed_or_cancelled(q as int),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).failed_or_cancelled(x) == old(
                    self,
                ).failed_or_cancelled(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).copies(x) == old(self).copies(x),
            final(self).inv() && waits == old(self).copy_in_flight(q as int) && (!waits
                ==> *final(self) == *old(self)),
            final(self).stores() == old(self).stores() && final(self).log() == old(self).log()
                && final(self).copy_in_flight(q as int) == old(self).copy_in_flight(q as int),
            final(self).same_sizes(*old(self)) && final(self).keeps_cache(*old(self))
                && final(self).adds_no_state(*old(self)),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x)
                    && final(self).judged_to(x) == old(self).judged_to(x) && final(self).moved(x)
                    == old(self).moved(x),
    {
        proof {
            self.lemma_keeps_itself();
            self.lemma_sizes_itself(*self);
            self.lemma_no_state_itself();
        }
        if q >= self.transfers.len() || self.transfers[q].copies.is_empty() {
            return false;
        }
        let ghost was = *self;
        self.transfers[q].failed_or_cancelled = true;
        proof {
            assert forall|x: int| 0 <= x < self.transfers@.len() implies self.transfers_right(
                #[trigger] self.transfers@[x],
                x,
            ) by {
                assert(was.transfers_right(was.transfers@[x], x));
            }
            self.lemma_transfers_alone(was);
            assert forall|x: int|
                0 <= x
                    < was.stores().request_slot_holders().len() implies #[trigger] self.copy_holds_kept(
            was, x, None) by {
                self.lemma_copy_holds_itself(was, x);
            }
            self.lemma_copy_holds_kept(was, None);
        }
        true
    }

    /// The transfers play no part in what is right of the pages.
    proof fn lemma_transfers_alone(self, was: RequestSlotPages)
        requires
            was.inv() && self == (RequestSlotPages { transfers: self.transfers, ..was })
                && self.transfers@.len() == was.transfers@.len(),
            forall|x: int|
                0 <= x < self.transfers@.len() ==> self.transfers_right(
                    #[trigger] self.transfers@[x],
                    x,
                ),
        ensures
            self.inv() && self.same_shape(was) && self.adds_no_state(was) && self.keeps_cache(was),
    {
        self.lemma_shape_itself(was);
        lemma_same_cached(was.stores, self.stores);
        lemma_claims_stay(was.units(), self.units());
        self.lemma_keeps_by_log(was);
        self.lemma_ties_stay(was, -1);
        assert forall|x: int| 0 <= x < self.ran@.len() implies self.ran_right(
            #[trigger] self.ran@[x],
            x,
        ) by {
            assert(self.state_units().unjudged(x) == was.state_units().unjudged(x));
            assert(was.ran_right(was.ran@[x], x));
        }
        assert forall|x: int| 0 <= x < self.stores.request_slot_holders().len() implies covers(
            #[trigger] self.state_units().unjudged(x) as int,
            self.chains@[x].len() - self.good@[x],
        ) by {
            assert(self.state_units().unjudged(x) == was.state_units().unjudged(x));
            assert(covers(
                was.state_units().unjudged(x) as int,
                was.chains@[x].len() - was.good@[x],
            ));
        }
        assert forall|e: int, x: int|
            0 <= e < self.stores.count() && 0 <= x
                < self.stores.request_slot_holders().len() implies #[trigger] self.cells_right(
            e,
            x,
        ) by {
            assert(was.cells_right(e, x));
        }
    }

    /// Which of the copies in flight for request slot `q` is copy `copy`.
    fn copy_place(&self, copy: u64, q: usize) -> (place: Option<usize>)
        requires
            q < self.transfers@.len(),
        ensures
            place matches Some(i) ==> i < self.copies(q as int).len() && self.copies(
                q as int,
            )[i as int] == copy,
            place is None ==> !self.copies(q as int).contains(copy),
    {
        let copies = &self.transfers[q].copies;
        let mut i: usize = 0;
        while i < copies.len()
            invariant
                copies@ == self.copies(q as int) && i <= copies@.len(),
                forall|j: int| 0 <= j < i ==> #[trigger] copies@[j] != copy,
            decreases copies@.len() - i,
        {
            if copies[i] == copy {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// The other request slots keep their steps over two changes, and which of them were moved.
    proof fn lemma_others_twice(
        self,
        mid: RequestSlotPages,
        was: RequestSlotPages,
        q: int,
        slots: int,
    )
        requires
            forall|x: int|
                0 <= x < slots && x != q ==> #[trigger] mid.chain(x) == was.chain(x) && mid.moved(x)
                    == was.moved(x),
            forall|x: int| 0 <= x < slots && x != q ==> #[trigger] self.chain(x) == mid.chain(x),
            forall|x: int| 0 <= x < slots && x != q ==> #[trigger] self.moved(x) == mid.moved(x),
        ensures
            forall|x: int| 0 <= x < slots && x != q ==> #[trigger] self.chain(x) == was.chain(x),
            forall|x: int| 0 <= x < slots && x != q ==> #[trigger] self.moved(x) == was.moved(x),
    {
        assert forall|x: int| 0 <= x < slots && x != q implies #[trigger] self.moved(x)
            == was.moved(x) by {
            assert(self.moved(x) == mid.moved(x) && mid.chain(x) == was.chain(x));
        }
    }

    /// **The host has seen the end of copy `copy`, which was in flight for request slot `q`**:
    /// `good` says whether it did its work, and the result how the transfer stands
    /// (`TransferProgress`). The caller tells the places in the host cache too
    /// (`HostCachePools::finish_copies`), but not by this number: that call names the last copy up
    /// to which ALL copies are over, for they may end in any order (the engine's `HostCache::frees`
    /// does so, and is the only right caller). To be told once, when the parts of all GPUs have
    /// ended, and with `good` only if each of them did its work.
    pub fn transfer_ended(&mut self, copy: u64, q: usize, good: bool) -> (t: TransferProgress)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).log() == old(self).log(),
            t is Unknown ==> *final(self) == *old(self) && (q < old(
                self,
            ).stores().request_slot_holders().len() ==> !old(self).copies(q as int).contains(copy)),
            // **Nothing ends before the last copy**: this was the only one still in flight. The
            // next transfer of the request slot knows nothing of this one.
            t is Runnable || t is Vacated ==> old(self).copies(q as int) == seq![copy]
                && final(self).copies(q as int).len() == 0 && !final(self).failed_or_cancelled(
                q as int,
            ),
            // **The request slot runs only if all that it needs was handed in and ended well**: the
            // last piece went (`bare` until then, `launch_restore`), and no copy of this transfer
            // failed, neither this one nor an earlier one.
            t is Runnable ==> good && !old(self).failed_or_cancelled(q as int) && !old(self).bare(
                q as int,
            ),
            // And each store has all steps of its text.
            t is Runnable ==> !final(self).bare(q as int) && forall|e: int|
                0 <= e < old(self).stores().count() ==> #[trigger] final(self).filled(e, q as int)
                    == final(self).chain(q as int).len(),
            t is InProgress ==> final(self).failed_or_cancelled(q as int) == (old(
                self,
            ).failed_or_cancelled(q as int) || !good) && final(self).bare(q as int) == old(
                self,
            ).bare(q as int),
            t is InProgress ==> exists|i: int|
                0 <= i < old(self).copies(q as int).len() && #[trigger] old(self).copies(
                    q as int,
                )[i] == copy && final(self).copies(q as int) == old(self).copies(q as int).remove(
                    i,
                ),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).copies(x) == old(self).copies(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).failed_or_cancelled(x) == old(
                    self,
                ).failed_or_cancelled(x),
            // **Every other copy holds what it held**: only the pages of this one are let go
            // (`ways`).
            final(self).copy_holds_but(*old(self), copy),
            t is Unknown ==> old(self).copy_holds().subset_of(final(self).copy_holds()),
            // What a caller that keeps something beside the request slots goes on with, as `leave`
            // and `judge_to` say it.
            final(self).same_shape(*old(self)) && final(self).stores().last_invocations() == old(
                self,
            ).stores().last_invocations() && final(self).keeps_cache(*old(self))
                && final(self).adds_no_state(*old(self)),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            t is InProgress ==> final(self).judged_to(q as int) == old(self).judged_to(q as int),
            t is Vacated ==> q < old(self).stores().request_slot_holders().len()
                && final(self).chain(q as int).len() == 0,
            t is Vacated ==> final(self).stores().marks() == if old(
                self,
            ).stores().request_slot_holders()[q as int] is Some {
                marks_of_other_slots(old(self).stores().marks(), q as int)
            } else {
                old(self).stores().marks()
            },
            t is Runnable || t is InProgress ==> final(self).stores().marks() == old(
                self,
            ).stores().marks() && final(self).chain(q as int) == old(self).chain(q as int),
            t is Runnable ==> good && !final(self).moved(q as int) && !final(self).copy_in_flight(
                q as int,
            ) && final(self).chain(q as int) == old(self).chain(q as int) && final(self).judged_to(
                q as int,
            ) == final(self).chain(q as int).len() && final(self).goes_on(q as int),
            t is Vacated ==> final(self).stores().request_slot_holders()[q as int] is None
                && !final(self).copy_in_flight(q as int),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).moved(x) == old(self).moved(x),
    {
        proof {
            self.lemma_keeps_itself();
            self.lemma_sizes_itself(*self);
            self.lemma_no_state_itself();
            self.lemma_copy_holds_but_all(*self, copy);
        }
        if q >= self.transfers.len() {
            return TransferProgress::Unknown;
        }
        let ghost was = *self;
        let n = self.transfers[q].copies.len();
        let Some(i) = self.copy_place(copy, q) else {
            return TransferProgress::Unknown;
        };
        proof {
            // So the request slot is held, and a copy moved it.
            assert(was.transfers_right(was.transfers@[q as int], q as int) && was.ran_right(
                was.ran@[q as int],
                q as int,
            ));
        }
        let (bad, r) = (!good || self.transfers[q].failed_or_cancelled, self.ran[q]);
        if n > 1 || !bad && !r.out && r.bare {
            let _copy = self.transfers[q].copies.remove(i);
            self.transfers[q].failed_or_cancelled = bad;
            proof {
                assert(was.copies(q as int)[i as int] == copy && self.copies(q as int)
                    == was.copies(q as int).remove(i as int));
                assert forall|x: int| 0 <= x < self.transfers@.len() implies self.transfers_right(
                    #[trigger] self.transfers@[x],
                    x,
                ) by {
                    assert(was.transfers_right(was.transfers@[x], x));
                }
                self.lemma_copy_dropped(was, copy, q as int, i as int);
            }
            return TransferProgress::InProgress;
        }
        assert(was.copies(q as int) =~= seq![copy]);
        self.transfers.set(q, SlotTransfers::none());
        proof {
            assert forall|x: int| 0 <= x < self.transfers@.len() implies self.transfers_right(
                #[trigger] self.transfers@[x],
                x,
            ) by {
                assert(was.transfers_right(was.transfers@[x], x));
            }
            self.lemma_copy_dropped(was, copy, q as int, 0);
        }
        let ghost none = *self;
        if bad || r.out {
            let _left = self.leave(q);
            proof {
                Self::lemma_all_twice(was, none, *self);
                self.lemma_copy_holds_but_on(none, was, copy);
                self.lemma_others_twice(
                    none,
                    was,
                    q as int,
                    was.stores().request_slot_holders().len() as int,
                );
            }
            return TransferProgress::Vacated;
        }
        self.stands(q);
        proof {
            Self::lemma_all_twice(was, none, *self);
            self.lemma_copy_holds_but_on(none, was, copy);
            self.lemma_others_twice(
                none,
                was,
                q as int,
                was.stores().request_slot_holders().len() as int,
            );
        }
        TransferProgress::Runnable
    }

    /// Only this changed: copy `copy`, number `i` of those of request slot `q`, is gone from its
    /// list.
    proof fn lemma_copy_dropped(self, was: RequestSlotPages, copy: u64, q: int, i: int)
        requires
            was.inv() && self == (RequestSlotPages { transfers: self.transfers, ..was })
                && self.transfers@.len() == was.transfers@.len() && 0 <= q < was.transfers@.len(),
            0 <= i < was.copies(q).len() && was.copies(q)[i] == copy && self.copies(q)
                =~= was.copies(q).remove(i),
            forall|x: int|
                0 <= x < was.transfers@.len() && x != q ==> #[trigger] self.transfers@[x]
                    == was.transfers@[x],
            self.transfers_right(self.transfers@[q], q),
        ensures
            self.copy_holds_but(was, copy),
            self.inv() && self.same_shape(was) && self.adds_no_state(was) && self.keeps_cache(was),
    {
        assert forall|x: int| 0 <= x < self.transfers@.len() implies self.transfers_right(
            #[trigger] self.transfers@[x],
            x,
        ) by {
            assert(was.transfers_right(was.transfers@[x], x));
        }
        self.lemma_transfers_alone(was);
        assert forall|x: int|
            0 <= x
                < was.stores().request_slot_holders().len() implies #[trigger] self.copy_holds_kept(
            was,
            x,
            Some(copy),
        ) by {
            assert(was.transfers_right(was.transfers@[x], x));
            assert forall|c: u64| #[trigger]
                was.copies(x).contains(c) && c != copy implies self.copies(x).contains(c) by {
                let j = choose|j: int| 0 <= j < was.copies(x).len() && was.copies(x)[j] == c;
                if x == q {
                    assert(self.copies(q)[if j < i {
                        j
                    } else {
                        j - 1
                    }] == c);
                } else {
                    assert(self.transfers@[x] == was.transfers@[x]);
                }
            }
            assert forall|e: int, p: u32, alone: bool|
                0 <= e < was.stores().count() && #[trigger] was.has_page(
                    e,
                    x,
                    p,
                    alone,
                ) implies self.has_page(e, x, p, alone) by {
                let j = choose|j: int|
                    0 <= j < was.stores().store(e).list(x).len() && #[trigger] was.stores().store(
                        e,
                    ).list(x)[j] == p && (alone ==> was.open_from(e, x) <= j);
                assert(self.open_from(e, x) == was.open_from(e, x) && self.stores().store(e).list(
                    x,
                )[j] == p);
            }
        }
        self.lemma_copy_holds_but(was, copy);
    }

    /// **All that request slot `q` lacked is there**: its steps are judged, as they were for the
    /// request that ran them, and it may run.
    fn stands(&mut self, q: usize)
        requires
            old(self).inv() && q < old(self).stores().request_slot_holders().len() && old(
                self,
            ).stores().request_slot_holders()[q as int] is Some && !old(self).copy_in_flight(
                q as int,
            ) && !old(self).ran@[q as int].bare && old(self).moved(q as int),
        ensures
            forall|x: int| #[trigger] final(self).copies(x) == old(self).copies(x),
            forall|x: int| #[trigger]
                final(self).failed_or_cancelled(x) == old(self).failed_or_cancelled(x),
            final(self).inv() && final(self).log() == old(self).log() && !final(self).moved(
                q as int,
            ) && !final(self).copy_in_flight(q as int) && final(self).chain(q as int) == old(
                self,
            ).chain(q as int),
            final(self).judged_to(q as int) == final(self).chain(q as int).len()
                && final(self).goes_on(q as int) && !final(self).bare(q as int) && !final(self).out(
                q as int,
            ),
            final(self).same_sizes(*old(self)) && final(self).stores().last_invocations() == old(
                self,
            ).stores().last_invocations() && final(self).keeps_cache(*old(self))
                && final(self).adds_no_state(*old(self)) && final(self).stores().marks() == old(
                self,
            ).stores().marks(),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).judged_to(x) == old(self).judged_to(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).moved(x) == old(self).moved(x),
    {
        let ghost was = *self;
        let n = self.ran[q].steps;
        let ghost open = Seq::new(
            was.stores().count(),
            |e: int|
                if was.sizes()[e] > 0 {
                    n as int / was.sizes()[e] as int - was.first(e, q as int)
                } else {
                    was.stores().request_slot_holders()[q as int]->0.first_open_pages[e]
                },
        );
        proof {
            // A copy moved the request slot, so none here follows rounds.
            was.lemma_moved_follows_none(q as int);
            assert(was.ran_right(was.ran@[q as int], q as int));
            assert(was.good@[q as int] <= was.chains@[q as int].len());
            assert forall|e: int|
                0 <= e
                    < open.len() implies was.stores().request_slot_holders()[q as int]->0.first_open_pages[e]
                <= #[trigger] open[e] && open[e] <= was.stores().store(e).list(q as int).len() by {
                was.lemma_open_at(e, q as int, n as int);
            }
            assert forall|e: int| 0 <= e < open.len() && 0 < was.sizes()[e] implies (was.first(
                e,
                q as int,
            ) + #[trigger] open[e]) * was.sizes()[e] <= n < (was.first(e, q as int) + open[e] + 1)
                * was.sizes()[e] by {
                was.lemma_open_at(e, q as int, n as int);
            }
        }
        self.judged(q, n, Ghost(open));
        proof {
            reveal(Stores::slots_unchanged_except);
            // `judged` says of the request slot that it is not `moved`, so by `ran_right` its
            // numbers say that it lacks nothing.
            assert(!self.moved(q as int));
            assert(self.ran_right(self.ran@[q as int], q as int));
            self.lemma_state_step(q as int);
        }
    }

    /// Where the model keeps states, the next step of request slot `q` reads the state after its
    /// last step.
    // verus-lint: allow(no-new-open-spec): one equality of one request slot
    pub open spec fn goes_on(self, q: int) -> bool {
        self.units() matches Some(u) ==> self.chain(q).len() > 0 ==> u.prior_step(q) == Some(
            self.chain(q).last().0,
        )
    }

    /// Two moves, one after the other, that each leave the pages' numbers, the cache's hold and the
    /// states as they were.
    proof fn lemma_all_twice(a: RequestSlotPages, b: RequestSlotPages, c: RequestSlotPages)
        requires
            b.same_shape(a) && b.keeps_cache(a) && b.adds_no_state(a) && c.same_shape(b)
                && c.keeps_cache(b) && c.adds_no_state(b),
        ensures
            c.same_shape(a) && c.keeps_cache(a) && c.adds_no_state(a),
    {
        Self::lemma_shape_twice(a, b, c);
        Self::lemma_keeps_twice(a, b, c);
        Self::lemma_no_state_twice(a, b, c);
    }
}

} // verus!
#[cfg(test)]
#[path = "host_transfers_tests.rs"]
mod tests;
