//! **A request slot takes a piece of the prefix cache's pages** ([`Stores::takes_piece`]): any
//! pages of each store, for a copy that reads them. All of them are checked first
//! ([`Stores::has_piece`]), so a piece is taken whole or not at all.
use super::*;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use super::ways::{lemma_but_twice, lemma_cached_twice};

verus! {

/// Page `p` of the pool is the prefix cache's, and one more can hold it.
// verus-lint: allow(no-new-open-spec): the look at one page, for the proofs here
pub(crate) open spec fn may_have(pool: PagePool, p: int) -> bool {
    p < pool.pages() && pool.owner(p) is SharedPage && pool.owner(p).holders().contains(
        cache_holder(),
    ) && pool.owner(p).holders().len() < u32::MAX
}

impl Stores {
    /// Whether every record that wrote page `p` of store `e`, which the prefix cache holds, is over
    /// (`PagePool::is_settled`).
    pub fn is_settled(&self, e: usize, p: u32) -> (b: bool)
        requires
            self.inv() && e < self.count() && p < self.store(e as int).pool().pages(),
        ensures
            b ==> self.store(e as int).pool().last_write_of(p as int) <= self.last_invocations().1,
    {
        proof {
            self.lemma_records();
            assert(self.store(e as int).pool().inv());
        }
        self.stores[e].pages.is_settled(p)
    }

    /// Page `i` of store `e` in the piece may be taken.
    pub closed spec fn piece_page(self, pages: Ragged<u32>, e: int, i: int) -> bool {
        0 <= e < pages@.len() && 0 <= i < pages@[e].len() ==> may_have(
            self.store(e).pool(),
            pages@[e][i] as int,
        )
    }

    /// **Every record that wrote a page of the piece is over** (`PagePool::last_write_of`).
    #[verifier::opaque]
    pub open spec fn piece_settled(self, pages: Ragged<u32>) -> bool {
        forall|e: int, i: int|
            0 <= e < pages@.len() && 0 <= i < pages@[e].len() ==> self.store(
                e,
            ).pool().last_write_of(#[trigger] pages@[e][i] as int) <= self.last_invocations().1
    }

    /// Every page of the piece may be taken.
    #[verifier::opaque]
    pub open spec fn piece_there(self, pages: Ragged<u32>) -> bool {
        forall|e: int, i: int| #[trigger] self.piece_page(pages, e, i)
    }

    /// **Whether all pages of the piece may be taken**, or the first that may not: its store and
    /// its number. A page that a record in flight may have written may not be taken, because a copy
    /// reads it on a queue of its own.
    pub fn has_piece(&self, pages: &Ragged<u32>) -> (r: Result<(), (usize, u32)>)
        requires
            self.inv() && pages@.len() == self.count(),
        ensures
            r is Ok ==> self.piece_there(*pages) && self.piece_settled(*pages),
    {
        let n = pages.rows();
        let mut e: usize = 0;
        while e < n
            invariant
                self.inv() && e <= n == pages@.len() == self.count(),
                forall|x: int, y: int| x < e ==> #[trigger] self.piece_page(*pages, x, y),
                forall|x: int, y: int|
                    0 <= x < e && 0 <= y < pages@[x].len() ==> self.store(x).pool().last_write_of(
                        #[trigger] pages@[x][y] as int,
                    ) <= self.last_invocations().1,
            decreases n - e,
        {
            if let Err(p) = self.has_list(e, pages.row(e)) {
                return Err((e, p));
            }
            if let Err(p) = self.are_settled(e, pages.row(e)) {
                return Err((e, p));
            }
            assert forall|x: int, y: int| x < e + 1 implies #[trigger] self.piece_page(
                *pages,
                x,
                y,
            ) by {
                if x == e && 0 <= y < pages@[e as int].len() {
                    assert(may_have(self.store(e as int).pool(), pages@[e as int][y] as int));
                }
            }
            assert forall|x: int, y: int|
                0 <= x < e + 1 && 0 <= y < pages@[x].len() implies self.store(
                x,
            ).pool().last_write_of(#[trigger] pages@[x][y] as int)
                <= self.last_invocations().1 by {}
            e += 1;
        }
        proof {
            reveal(Stores::piece_there);
            reveal(Stores::piece_settled);
        }
        Ok(())
    }

    /// The piece can still be taken as long as its stores are as they were.
    pub proof fn lemma_piece_stays(self, was: Stores, pages: Ragged<u32>)
        requires
            was.piece_there(pages) && pages@.len() == was.count() && forall|e: int|
                0 <= e < was.count() ==> #[trigger] self.store(e) == was.store(e),
        ensures
            self.piece_there(pages),
    {
        reveal(Stores::piece_there);
        assert forall|e: int, i: int| #[trigger] self.piece_page(pages, e, i) by {
            assert(was.piece_page(pages, e, i));
        }
    }

    /// How many units there are. 0: the model keeps no states.
    pub fn all_units(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == (match self.units() {
                Some(u) => u.units(),
                None => 0,
            }),
    {
        proof {
            self.lemma_records();
        }
        match &self.units {
            Some(u) => u.all_units(),
            None => 0,
        }
    }

    /// Whether each unit's number fits into 32 bits, as a copy names it. The model may have none.
    pub fn units_fit(&self) -> (b: bool)
        requires
            self.inv(),
        ensures
            b == (self.units() matches Some(u) ==> u.units() <= u32::MAX),
    {
        proof {
            self.lemma_records();
        }
        match &self.units {
            Some(u) => u.all_units() <= u32::MAX as usize,
            None => true,
        }
    }

    /// The unit that request slot `q` goes on from, if its number fits 32 bits. `None`: the model
    /// keeps no states.
    #[allow(clippy::manual_map, reason = "Verus reads a plain match; Option::map takes a closure it does not specify")]
    pub fn read_unit(&self, q: usize) -> (u: Option<u32>)
        requires
            self.inv() && q < self.request_slot_holders().len()
                && self.request_slot_holders()[q as int] is Some && (self.units() matches Some(u)
                ==> u.units() <= u32::MAX),
        ensures
            u is Some == self.units() is Some && (u matches Some(n) ==> n == (
            self.units()->0).next_unit_words(q as int).read_unit),
    {
        proof {
            self.lemma_records();
        }
        match &self.units {
            Some(u) => {
                assert(self.units()->0.is_allocated(q as int));
                Some(u.read_next_unit_words(q).read_unit as u32)
            },
            None => None,
        }
    }

    /// What taking a piece leaves as it was.
    spec fn takes(self, was: Stores, q: int) -> bool {
        &&& self.inv() && self.unchanged_except(was, q) && self.marks() == was.marks()
            && self.units() == was.units() && stays_cached(was, self)
        &&& self.request_slot_holders()[q] is Some && self.request_slot_holders()[q]->0.holder_id
            == was.request_slot_holders()[q]->0.holder_id && (was.count() > 0
            ==> self.request_slot_holders()[q]->0.first_open_pages.len() == was.count())
        &&& forall|x: int|
            0 <= x < was.count() ==> (#[trigger] self.store(x)).first(q) == was.store(x).first(q)
    }

    /// **Whether each page of `list` is one of store `e` that the prefix cache holds and one more
    /// can**, or the first that is not.
    pub fn has_list(&self, e: usize, list: &[u32]) -> (r: Result<(), u32>)
        requires
            self.inv() && e < self.count(),
        ensures
            r is Ok ==> self.list_there(e as int, list@),
    {
        proof {
            self.lemma_records();
            assert(self.store(e as int).pool().inv());
        }
        let mut i: usize = 0;
        while i < list.len()
            invariant
                self.store(e as int).pool().inv() && e < self.stores@.len() && i <= list@.len()
                    && forall|y: int|
                    0 <= y < i ==> may_have(
                        self.store(e as int).pool(),
                        #[trigger] list@[y] as int,
                    ),
            decreases list@.len() - i,
        {
            if !self.stores[e].pages.may_join(list[i]) {
                return Err(list[i]);
            }
            i += 1;
        }
        Ok(())
    }

    /// **Whether every record that wrote a page of `list` in store `e` is over**, or the first page
    /// that one may still write. Checked for a copy out, which reads the page on a queue of its
    /// own. A request that begins after the pages does not check it: its steps read them after
    /// their writer.
    pub fn are_settled(&self, e: usize, list: &[u32]) -> (r: Result<(), u32>)
        requires
            self.inv() && e < self.count() && self.list_there(e as int, list@),
        ensures
            r is Ok ==> forall|i: int|
                0 <= i < list@.len() ==> self.store(e as int).pool().last_write_of(
                    #[trigger] list@[i] as int,
                ) <= self.last_invocations().1,
    {
        let mut i: usize = 0;
        while i < list.len()
            invariant
                self.inv() && e < self.count() && self.list_there(e as int, list@) && i
                    <= list@.len() && forall|y: int|
                    0 <= y < i ==> self.store(e as int).pool().last_write_of(
                        #[trigger] list@[y] as int,
                    ) <= self.last_invocations().1,
            decreases list@.len() - i,
        {
            assert(may_have(self.store(e as int).pool(), list@[i as int] as int));
            if !self.is_settled(e, list[i]) {
                return Err(list[i]);
            }
            i += 1;
        }
        Ok(())
    }

    /// Each page of the list may be taken in store `e`.
    pub closed spec fn list_there(self, e: int, list: Seq<u32>) -> bool {
        forall|y: int|
            0 <= y < list.len() ==> may_have(self.store(e).pool(), #[trigger] list[y] as int)
    }

    /// They still may as long as the pool of the store is as it was.
    pub proof fn lemma_list_stays(self, was: Stores, e: int, list: Seq<u32>)
        requires
            was.list_there(e, list) && self.store(e).pool() == was.store(e).pool(),
        ensures
            self.list_there(e, list),
    {
        assert forall|y: int| 0 <= y < list.len() implies may_have(
            self.store(e).pool(),
            #[trigger] list[y] as int,
        ) by {
            assert(may_have(was.store(e).pool(), list[y] as int));
        }
    }

    /// **The pages of `list` become request slot `q`'s in store `e`**, where it had none. It holds
    /// them together with the prefix cache and any other holder. No other store moved.
    pub fn share_list_with_slot(&mut self, e: usize, q: usize, list: &[u32])
        requires
            old(self).inv() && e < old(self).count() && q < old(self).request_slot_holders().len()
                && old(self).request_slot_holders()[q as int] is Some && old(
                self,
            ).request_slot_holders()[q as int]->0.first_open_pages.len() == old(self).count(),
            old(self).holds_exactly_closed_pages(e as int, q as int, Seq::empty())
                && list@.no_duplicates() && old(self).list_there(e as int, list@),
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), q as int)
                && final(self).marks() == old(self).marks() && final(self).units() == old(
                self,
            ).units() && stays_cached(*old(self), *final(self)),
            final(self).request_slot_holders()[q as int] == Some(
                RequestSlotHolder {
                    holder_id: old(self).request_slot_holders()[q as int]->0.holder_id,
                    first_open_pages: old(
                        self,
                    ).request_slot_holders()[q as int]->0.first_open_pages.update(
                        e as int,
                        list@.len() as int,
                    ),
                },
            ),
            final(self).holds_exactly_closed_pages(e as int, q as int, list@),
            forall|x: int|
                0 <= x < old(self).count() && x != e ==> #[trigger] final(self).store(x) == old(
                    self,
                ).store(x),
            final(self).store(e as int).first(q as int) == old(self).store(e as int).first(
                q as int,
            ),
    {
        let ghost was = *self;
        let ghost s = was.request_slot_holders()[q as int]->0;
        let mut i: usize = 0;
        proof {
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(moves_on);
            reveal(pass_positions_stay);
            reveal(stays_cached);
            reveal(holder_unaffected);
            assert(list@.take(0) =~= Seq::<u32>::empty());
            assert(s.first_open_pages.update(e as int, 0) =~= s.first_open_pages);
        }
        while i < list.len()
            invariant
                was.inv() && e < was.count() && q < was.request_slot_holders().len() && i
                    <= list@.len() && list@.no_duplicates() && self.takes(was, q as int)
                    && self.count() == was.count() && self.request_slot_holders().len()
                    == was.request_slot_holders().len(),
                s == was.request_slot_holders()[q as int]->0 && s.first_open_pages.len()
                    == was.count() && self.request_slot_holders()[q as int] == Some(
                    RequestSlotHolder {
                        holder_id: s.holder_id,
                        first_open_pages: s.first_open_pages.update(e as int, i as int),
                    },
                ),
                self.store(e as int).list(q as int) == list@.take(i as int),
                forall|y: int|
                    i <= y < list@.len() ==> may_have(
                        self.store(e as int).pool(),
                        #[trigger] list@[y] as int,
                    ),
                forall|x: int|
                    0 <= x < was.count() && x != e ==> #[trigger] self.store(x) == was.store(x),
            decreases list@.len() - i,
        {
            let ghost before = *self;
            let p = list[i];
            proof {
                before.lemma_not_mine(q as int, e as int, list@, i as int);
            }
            let _joined = self.begin(e, q, p);
            proof {
                assert(_joined);
                lemma_but_twice(was, before, *self, q as int, q as int);
                assert(self.count() == was.count() && self.request_slot_holders().len()
                    == was.request_slot_holders().len()) by {
                    reveal(Stores::slots_unchanged_except);
                    reveal(Stores::pass_positions_stay);
                }
                assert(stays_cached(before, *self)) by {
                    reveal(stays_cached);
                }
                lemma_cached_twice(was, before, *self);
                assert(list@.take(i as int).push(p) =~= list@.take(i + 1));
                assert(s.first_open_pages.update(e as int, i as int).update(e as int, i + 1)
                    =~= s.first_open_pages.update(e as int, i + 1));
                assert forall|y: int| i + 1 <= y < list@.len() implies may_have(
                    self.store(e as int).pool(),
                    #[trigger] list@[y] as int,
                ) by {
                    assert(list@[y] != list@[i as int]);
                    assert(may_have(before.store(e as int).pool(), list@[y] as int));
                    before.lemma_records();
                    assert(self.store(e as int).pool().pages() == before.store(
                        e as int,
                    ).pool().pages()) by {
                        reveal(Stores::slots_unchanged_except);
                        reveal(Stores::pass_positions_stay);
                        reveal(moves_on);
                        reveal(pass_positions_stay);
                    }
                }
            }
            i += 1;
        }
        proof {
            assert(list@.take(list@.len() as int) =~= list@);
        }
    }

    /// **The pages of the piece become request slot `q`'s**, which had none: `share_list_with_slot`
    /// for each store.
    pub fn takes_piece(&mut self, q: usize, pages: &Ragged<u32>)
        requires
            old(self).inv() && pages@.len() == old(self).count() && old(self).piece_there(*pages),
            q < old(self).request_slot_holders().len() && old(
                self,
            ).request_slot_holders()[q as int] is Some && (old(self).count() > 0 ==> old(
                self,
            ).request_slot_holders()[q as int]->0.first_open_pages.len() == old(self).count()),
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] old(self).holds_exactly_closed_pages(
                    e,
                    q as int,
                    Seq::empty(),
                ),
            forall|e: int| 0 <= e < pages@.len() ==> (#[trigger] pages@[e]).no_duplicates(),
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), q as int)
                && final(self).marks() == old(self).marks() && final(self).units() == old(
                self,
            ).units() && stays_cached(*old(self), *final(self)),
            final(self).request_slot_holders()[q as int] is Some
                && final(self).request_slot_holders()[q as int]->0.holder_id == old(
                self,
            ).request_slot_holders()[q as int]->0.holder_id && (old(self).count() > 0
                ==> final(self).request_slot_holders()[q as int]->0.first_open_pages.len() == old(
                self,
            ).count()),
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).holds_exactly_closed_pages(
                    e,
                    q as int,
                    pages@[e],
                ),
            forall|e: int|
                0 <= e < old(self).count() ==> (#[trigger] final(self).store(e)).first(q as int)
                    == old(self).store(e).first(q as int),
    {
        let ghost was = *self;
        let n = pages.rows();
        let mut e: usize = 0;
        proof {
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(moves_on);
            reveal(pass_positions_stay);
            reveal(stays_cached);
            reveal(holder_unaffected);
            assert forall|x: int|
                0 <= x
                    < n implies #[trigger] self.request_slot_holders()[q as int]->0.first_open_pages[x]
                == 0 by {
                assert(was.holds_exactly_closed_pages(x, q as int, Seq::empty()));
            }
        }
        while e < n
            invariant
                e <= n && n == pages@.len() == was.count() && q < was.request_slot_holders().len()
                    && was.inv() && self.takes(was, q as int) && self.count() == was.count()
                    && self.request_slot_holders().len() == was.request_slot_holders().len(),
                forall|x: int| 0 <= x < n ==> (#[trigger] pages@[x]).no_duplicates(),
                was.piece_there(*pages) && forall|x: int|
                    0 <= x < n ==> #[trigger] was.holds_exactly_closed_pages(
                        x,
                        q as int,
                        Seq::empty(),
                    ),
                forall|x: int|
                    0 <= x < e ==> #[trigger] self.holds_exactly_closed_pages(
                        x,
                        q as int,
                        pages@[x],
                    ),
                forall|x: int| e <= x < n ==> #[trigger] self.store(x) == was.store(x),
                forall|x: int|
                    e <= x < n
                        ==> #[trigger] self.request_slot_holders()[q as int]->0.first_open_pages[x]
                        == 0,
            decreases n - e,
        {
            let ghost before = *self;
            proof {
                assert(was.holds_exactly_closed_pages(e as int, q as int, Seq::empty())
                    && self.store(e as int) == was.store(e as int));
                assert(self.list_there(e as int, pages@[e as int])) by {
                    reveal(Stores::piece_there);
                    assert forall|y: int| 0 <= y < pages@[e as int].len() implies may_have(
                        self.store(e as int).pool(),
                        #[trigger] pages@[e as int][y] as int,
                    ) by {
                        assert(was.piece_page(*pages, e as int, y));
                    }
                }
            }
            self.share_list_with_slot(e, q, pages.row(e));
            proof {
                lemma_but_twice(was, before, *self, q as int, q as int);
                lemma_cached_twice(was, before, *self);
                assert(self.count() == was.count() && self.request_slot_holders().len()
                    == was.request_slot_holders().len()) by {
                    reveal(Stores::slots_unchanged_except);
                    reveal(Stores::pass_positions_stay);
                }
                assert forall|x: int| 0 <= x < was.count() implies (#[trigger] self.store(x)).first(
                    q as int,
                ) == was.store(x).first(q as int) by {
                    assert(before.store(x).first(q as int) == was.store(x).first(q as int));
                }
                assert forall|x: int|
                    0 <= x < e + 1 implies #[trigger] self.holds_exactly_closed_pages(
                    x,
                    q as int,
                    pages@[x],
                ) by {
                    if x < e {
                        assert(before.holds_exactly_closed_pages(x, q as int, pages@[x])
                            && self.store(x) == before.store(x));
                    }
                }
                assert forall|x: int| e + 1 <= x < n implies #[trigger] self.store(x) == was.store(
                    x,
                ) by {
                    assert(before.store(x) == was.store(x));
                }
                assert forall|x: int|
                    e + 1 <= x
                        < n implies #[trigger] self.request_slot_holders()[q as int]->0.first_open_pages[x]
                    == 0 by {
                    assert(before.request_slot_holders()[q as int]->0.first_open_pages[x] == 0);
                }
            }
            e += 1;
        }
    }

    /// The request slot does not hold the next page of the piece already.
    proof fn lemma_not_mine(self, q: int, e: int, list: Seq<u32>, i: int)
        requires
            self.inv() && 0 <= e < self.count() && 0 <= q < self.request_slot_holders().len()
                && self.request_slot_holders()[q] is Some,
            0 <= i < list.len() && list.no_duplicates() && self.store(e).list(q) == list.take(i)
                && list[i] < self.store(e).pool().pages(),
        ensures
            !self.store(e).pool().owner(list[i] as int).holders().contains(
                self.request_slot_holders()[q]->0.holder_id,
            ),
    {
        self.lemma_request_slot(e, q);
        reveal(holds_pages);
        reveal(names);
        if self.store(e).pool().owner(list[i] as int).holders().contains(
            self.request_slot_holders()[q]->0.holder_id,
        ) {
            assert(names(list.take(i), list[i] as int));
            let j = choose|j: int| 0 <= j < i && #[trigger] list.take(i)[j] == list[i];
            assert(list[j] == list[i]);
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    /// **A copy takes no page that a record in flight may have written**, though the prefix cache
    /// holds it already. Once that record is over it may, and it may take a page beside a record
    /// that only reads it.
    #[test]
    fn a_page_is_offloaded_after_its_last_writer() {
        let mut p = PagePool::new(1);
        let page = p.take(Ghost::assume_new()).expect("a page");
        p.launch(1, Ghost::assume_new());
        assert!(!p.is_settled(page), "a page of a request slot never is");
        assert!(p.keep(page, None, Ghost::assume_new()));
        assert!(!p.is_settled(page), "record 1 may write still");
        p.done_with(1);
        assert!(p.is_settled(page));
        // A chat begins after the page and reads it: a copy may go beside that.
        p.launch(2, Ghost::assume_new());
        assert!(p.is_settled(page));
        p.uncache(page);
        assert!(!p.is_settled(page), "and only what the cache holds");
    }

    /// The same for a whole piece, by the stores' own calls: it is refused with its page, and taken
    /// once the record is over.
    #[test]
    fn a_piece_waits_for_the_record_that_wrote_it() {
        let mut s = Stores::new(&[4], 2, 4, None);
        assert!(s.try_assign_request_slot(0) && s.grow(0, 0));
        let page = s.pages_of(0, 0)[0];
        s.launch(1, &[], &mut vec![], Ghost::assume_new());
        s.judged(0, Ghost::assume_new());
        s.queue_page_for_cache(PageToOffer {
            request_slot: 0,
            page_index: 0,
        });
        assert!(s.offer(1));
        let piece = Ragged::from_rows(&[&[page]]);
        assert_eq!(s.has_piece(&piece), Err((0, page)));
        assert!(!s.is_settled(0, page));
        s.finish_invocation_in_stores(1);
        assert!(s.has_piece(&piece).is_ok() && s.is_settled(0, page));
    }
}
