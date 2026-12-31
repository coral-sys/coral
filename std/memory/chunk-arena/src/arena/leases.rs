//! **Leases**: a region gets places with a chunk under each, and gives them back.
#[cfg(verus_keep_ghost)]
use super::kept::{lemma_higher, lemma_popped, lemma_pushed};
#[cfg(verus_keep_ghost)]
use super::{covers, lemma_has, ChunkOwner, LastLaunch, LeaseHolds};
use super::{ChunkArena, Lease, LeaseRefused, MemoryBacking, Region, Span, NONE};
use vstd::prelude::*;

verus! {

impl<B: MemoryBacking> ChunkArena<B> {
    /// A lease with no place yet.
    pub fn lease(&mut self, region: u32) -> (l: Lease)
        requires
            old(self).inv() && region < old(self).regions(),
        ensures
            forall|k: int| #[trigger]
                old(self).granted(k) is Some ==> k != l.key() && final(self).granted(k) == old(
                    self,
                ).granted(k),
            final(self).inv() && final(self).same_frame(*old(self)) && final(self).stays(
                *old(self),
            ),
            final(self).launched() == old(self).launched() && final(self).done() == old(
                self,
            ).done(),
            forall|p: int| #[trigger] old(self).leased(p) ==> final(self).leased(p),
            l.arena() == final(self).id() && l.holds() == (LeaseHolds {
                region: region as int,
                places: Set::empty(),
                first: final(self).first(region as int),
                chunk_bytes: final(self).chunk_bytes(),
            }),
    {
        let ghost was = *self;
        let ghost holds = LeaseHolds {
            region: region as int,
            places: Set::empty(),
            first: self.first(region as int),
            chunk_bytes: self.bytes as nat,
        };
        let ghost k = self.next@;
        proof {
            reveal(ChunkArena::laid);
            assert(self.lease_ok(k));
        }
        let tracked key = self.leases.borrow_mut().insert(k, holds);
        proof {
            self.next@ = k + 1;
            reveal(ChunkArena::stays);
            was.lemma_same_but_leases(*self);
            assert forall|j: int| #[trigger] self.lease_ok(j) by {
                assert(was.lease_ok(j));
            }
            assert forall|p: int, j: int| 0 <= p < self.places() implies #[trigger] self.by_ok(
                p,
                j,
            ) by {
                assert(was.by_ok(p, j));
            }
        }
        let places: Vec<u32> = Vec::new();
        proof {
            assert(places@.map_values(|p: u32| p as int).to_set() =~= Set::<int>::empty());
        }
        Lease { region, places, key: Tracked(key) }
    }

    /// Lease `lease` gets place `at` of its region too, the first one of the region being 0. The
    /// lease comes back either way; `Err`: it holds what it held.
    ///
    /// A chunk that comes to the place is one that no launch in flight touches, and nothing may be
    /// assumed about the bytes in it. A chunk that stood there before the call stays, though a
    /// launch in flight may still touch it.
    pub fn extend(&mut self, lease: Lease, at: u32) -> (r: (Lease, Result<(), LeaseRefused>))
        requires
            old(self).inv() && lease.arena() == old(self).id(),
        ensures
            r.0.key() == lease.key() && final(self).grants_kept(*old(self), lease.key()),
            final(self).inv() && final(self).same_frame(*old(self)) && final(self).stays(
                *old(self),
            ),
            final(self).launched() == old(self).launched() && final(self).done() == old(
                self,
            ).done(),
            forall|p: int| #[trigger] old(self).leased(p) ==> final(self).leased(p),
            r.0.arena() == final(self).id() && r.0.holds() == (LeaseHolds {
                places: r.0.holds().places,
                ..lease.holds()
            }),
            r.1 is Err ==> r.0.holds() == lease.holds(),
            r.1 == Err::<(), LeaseRefused>(LeaseRefused::NoChunk) ==> old(self).free() == 0,
            r.1 == Err::<(), LeaseRefused>(LeaseRefused::Promised) ==> old(self).held(
                lease.holds().region,
            ) >= old(self).floor(lease.holds().region),
            r.1 is Ok ==> ({
                let p = old(self).first(lease.holds().region) + at;
                &&& at < old(self).region_places(lease.holds().region)
                &&& r.0.holds().places == lease.holds().places.insert(p)
                &&& final(self).leased(p) && final(self).chunk_at(p) is Some
                &&& final(self).chunk_at(p) != old(self).chunk_at(p) ==> final(self).bare(p)
                    && final(self).used(final(self).chunk_at(p)->0) <= final(self).done()
            }),
    {
        let ghost was = *self;
        self.check(&lease);
        proof {
            reveal(ChunkArena::laid);
            use_type_invariant(&lease);
        }
        let r = lease.region as usize;
        let region = self.regions[r];
        proof {
            assert(self.region_ok(r as int));
            self.lemma_frame(r as int);
        }
        if at >= region.places {
            return (lease, Err(LeaseRefused::Outside));
        }
        let p = region.first + at;
        let n = lease.places.len();
        if n > 0 {
            let last = lease.places[n - 1];
            if last > p {
                return (lease, Err(LeaseRefused::OutOfOrder));
            }
            if last == p {
                proof {
                    lemma_popped(lease.places@);
                    assert(lease.holds().places.insert(p as int) =~= lease.holds().places);
                    was.lemma_still(*self);
                }
                return (lease, Ok(()));
            }
        }
        if self.holds[p as usize] == u32::MAX {
            return (lease, Err(LeaseRefused::TooMany));
        }
        proof {
            assert(self.place_ok(p as int));
        }
        if self.holds[p as usize] == 0 {
            if region.held >= region.cap {
                return (lease, Err(LeaseRefused::AtCap));
            }
            proof {
                self.lemma_few_back();
            }
            if region.held >= region.floor && self.free.len() as u64 + self.reclaiming
                <= self.promised {
                // If every region has what it was promised, there is simply no chunk.
                return (
                    lease,
                    Err(
                        if self.promised == 0 {
                            LeaseRefused::NoChunk
                        } else {
                            LeaseRefused::Promised
                        },
                    ),
                );
            }
        }
        // A place that is leased has its chunk.

        let came = if self.chunk[p as usize] == NONE {
            self.fill(p)
        } else {
            Ok(())
        };
        let ghost mid = *self;
        proof {
            self.lemma_frame_says(was);
            reveal(ChunkArena::laid);
            assert forall|q: int| #[trigger] was.leased(q) implies mid.leased(q) && mid.chunk_at(
                q,
            ) is Some && mid.chunk_at(q) == was.chunk_at(q) && mid.filled(q) == was.filled(q) by {
                assert(was.place_ok(q));
                assert(mid.holds@ == was.holds@);
                assert(q != p ==> mid.filled@[q] == was.filled@[q]);
            }
            reveal(ChunkArena::stays);
        }
        if came.is_err() {
            return (lease, came);
        }
        let lease = self.count(lease, p);
        proof {
            self.lemma_frames(mid, was);
            assert forall|k: int| #[trigger]
                was.granted(k) is Some && k != lease.key() implies self.granted(k) == was.granted(
                k,
            ) by {
                assert(mid.granted(k) == was.granted(k));
            }
            assert forall|q: int| #[trigger] was.leased(q) implies self.leased(q) && self.chunk_at(
                q,
            ) == was.chunk_at(q) && self.chunk_at(q) is Some && (was.bare(q) || self.filled(q)
                == was.filled(q)) by {
                assert(mid.leased(q) && mid.chunk_at(q) == was.chunk_at(q));
            }
        }
        (lease, Ok(()))
    }

    /// Which of the free chunks is taken: one that stands nowhere, if one is near the front. Any
    /// would be right.
    pub(super) fn pick(&self) -> (i: usize)
        requires
            self.free@.len() > 0,
        ensures
            i < self.free@.len(),
    {
        let mut i: usize = 0;
        while i < self.free.len() && i < 8
            invariant
                self.free@.len() > 0,
            decreases 8 - i,
        {
            let c = self.free[i] as usize;
            if c < self.home.len() && self.home[c] == NONE {
                return i;
            }
            i += 1;
        }
        0
    }

    /// The empty place `p` gets a free chunk, which stays free.
    pub(super) fn fill(&mut self, p: u32) -> (r: Result<(), LeaseRefused>)
        requires
            old(self).inv() && p < old(self).places() && old(self).chunk@[p as int] == NONE,
        ensures
            final(self).inv() && final(self).same_frame(*old(self)) && final(self).regions@ == old(
                self,
            ).regions@ && final(self).leases@ == old(self).leases@,
            final(self).launched() == old(self).launched() && final(self).done() == old(self).done()
                && final(self).holds@ == old(self).holds@,
            forall|q: int| #[trigger]
                old(self).leased(q) ==> final(self).chunk_at(q) == old(self).chunk_at(q),
            r == Err::<(), LeaseRefused>(LeaseRefused::NoChunk) ==> old(self).free() == 0,
            !(r matches Err(LeaseRefused::Promised)),
            final(self).same_accounting(*old(self)),
            final(self).places() == old(self).places() && final(self).filled@.len() == old(
                self,
            ).filled@.len() && (r is Ok ==> final(self).filled@[p as int] is None),
            forall|q: int|
                0 <= q < old(self).places() && q != p ==> #[trigger] final(self).filled@[q] == old(
                    self,
                ).filled@[q],
            r is Ok ==> final(self).chunk@[p as int] != NONE
                && final(self).owner@[final(self).chunk@[p as int] as int] is Free
                && final(self).used(final(self).chunk@[p as int] as int) <= final(self).done(),
    {
        if self.free.is_empty() {
            proof {
                self.lemma_still(*self);
            }
            return Err(LeaseRefused::NoChunk);
        }
        let i = self.pick();
        let c = self.free[i];
        proof {
            reveal(ChunkArena::laid);
            assert(self.free_ok(i as int));
            assert(self.chunk_ok(c as int));
            self.lemma_still(*self);
        }
        if self.home[c as usize] != NONE {
            if let Err(e) = self.cool(c) {
                return Err(LeaseRefused::Driver(e));
            }
        }
        let ghost was = *self;
        proof {
            reveal(ChunkArena::laid);
            assert(self.place_ok(p as int));
            assert(self.chunk_ok(c as int));
            self.lemma_nowhere(c as int);
        }
        let at = self.addr[p as usize];
        let ghost last_use = if self.touched@[p as int] > self.used@[c as int] {
            self.touched@[p as int]
        } else {
            self.used@[c as int]
        };
        if let Err(e) = self.backing.map(at, c, Ghost(last_use), Ghost(self.done as nat)) {
            proof {
                was.lemma_same_but_leases(*self);
                assert forall|j: int| #[trigger] self.lease_ok(j) by {
                    assert(was.lease_ok(j));
                }
                assert forall|q: int, j: int| 0 <= q < self.places() implies #[trigger] self.by_ok(
                    q,
                    j,
                ) by {
                    assert(was.by_ok(q, j));
                }
            }
            return Err(LeaseRefused::Driver(e));
        }
        self.chunk.set(p as usize, c);
        self.home.set(c as usize, p);
        self.filled.set(p as usize, None);
        proof {
            self.last@ = None;
        }
        proof {
            was.lemma_moved(*self, p as int);
        }
        Ok(())
    }

    /// The free chunk `c` is taken from its place.
    pub(super) fn cool(&mut self, c: u32) -> (r: Result<(), i32>)
        requires
            old(self).inv() && c < old(self).chunks() && old(self).owner@[c as int] is Free && old(
                self,
            ).home@[c as int] != NONE,
        ensures
            final(self).inv() && final(self).same_frame(*old(self)) && final(self).regions@ == old(
                self,
            ).regions@ && final(self).leases@ == old(self).leases@,
            final(self).launched() == old(self).launched() && final(self).done() == old(self).done()
                && final(self).holds@ == old(self).holds@,
            final(self).owner@ == old(self).owner@ && final(self).filled@ == old(self).filled@
                && final(self).same_accounting(*old(self)),
            forall|q: int| #[trigger]
                old(self).leased(q) ==> final(self).chunk_at(q) == old(self).chunk_at(q),
            forall|q: int|
                0 <= q < old(self).places() && old(self).chunk@[q] == NONE
                    ==> #[trigger] final(self).chunk@[q] == NONE,
            r is Ok ==> final(self).home@[c as int] == NONE,
    {
        let ghost was = *self;
        proof {
            reveal(ChunkArena::laid);
            assert(self.chunk_ok(c as int));
        }
        let h = self.home[c as usize];
        proof {
            assert(self.place_ok(h as int));
        }
        let at = self.addr[h as usize];
        if let Err(e) = self.backing.unmap(
            at,
            Ghost(self.used@[c as int]),
            Ghost(self.done as nat),
        ) {
            proof {
                was.lemma_same_but_leases(*self);
                assert forall|j: int| #[trigger] self.lease_ok(j) by {
                    assert(was.lease_ok(j));
                }
                assert forall|q: int, j: int| 0 <= q < self.places() implies #[trigger] self.by_ok(
                    q,
                    j,
                ) by {
                    assert(was.by_ok(q, j));
                }
            }
            return Err(e);
        }
        self.chunk.set(h as usize, NONE);
        self.home.set(c as usize, NONE);
        proof {
            self.last@ = None::<LastLaunch>;
            was.lemma_moved(*self, h as int);
        }
        Ok(())
    }

    /// `lease` gets place `p`, higher than all of its own: a lease has it already, or a free chunk
    /// stands there.
    #[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
    pub(super) fn count(&mut self, lease: Lease, p: u32) -> (r: Lease)
        requires
            old(self).inv() && lease.arena() == old(self).id(),
            old(self).in_region(lease.holds().region, p as int) && p < old(self).places() && old(
                self,
            ).holds@[p as int] < u32::MAX,
            forall|i: int| 0 <= i < lease.places@.len() ==> #[trigger] lease.places@[i] < p,
            old(self).chunk@[p as int] != NONE,
            old(self).holds@[p as int] == 0 ==> ({
                let region = old(self).regions@[lease.holds().region];
                region.held < region.cap && (region.held < region.floor || old(self).free@.len()
                    + old(self).reclaiming > old(self).promised)
            }),
        ensures
            r.key() == lease.key() && final(self).grants_kept(*old(self), lease.key()),
            final(self).inv() && final(self).same_frame(*old(self)) && final(self).stays(
                *old(self),
            ),
            final(self).launched() == old(self).launched() && final(self).done() == old(
                self,
            ).done(),
            forall|q: int| #[trigger] old(self).leased(q) ==> final(self).leased(q),
            r.arena() == final(self).id() && r.holds() == (LeaseHolds {
                places: lease.holds().places.insert(p as int),
                ..lease.holds()
            }),
            final(self).leased(p as int) && final(self).chunk_at(p as int) is Some,
            final(self).chunk@ == old(self).chunk@ && final(self).used@ == old(self).used@
                && final(self).filled@ == old(self).filled@,
    {
        let ghost was = *self;
        self.check(&lease);
        proof {
            use_type_invariant(&lease);
            lease.key.borrow().agree(self.leases.borrow());
        }
        let ghost had = lease.holds();
        let ghost k = lease.key@.key();
        let Lease { region, places, key } = lease;
        let mut places = places;
        let ghost places0 = places@;
        let tracked mut key = key.get();
        let c = self.chunk[p as usize];
        proof {
            self.lemma_few_free();
            reveal(ChunkArena::laid);
            reveal(ChunkArena::stays);
            assert(self.place_ok(p as int));
            assert(self.chunk_ok(c as int));
            assert(self.lease_ok(k));
            lemma_higher(places@, p);
            assert(self.by_ok(p as int, k));
        }
        let first = self.holds[p as usize] == 0;
        if first {
            let of = self.regions[region as usize];
            self.regions.set(region as usize, Region { held: of.held + 1, ..of });
            proof {
                was.lemma_may_take(region as int, c as int);
                self.own@ = was.own@.update(
                    region as int,
                    was.own@[region as int].insert(c as int),
                );
                self.back@ = was.back@.remove(c as int);
            }
            if of.held < of.floor {
                self.promised -= 1;
            }
            if self.spot[c as usize] == NONE {
                self.reclaiming -= 1;
            }
        }
        if first && self.spot[c as usize] == NONE {
            proof {
                self.owner@ = was.owner@.update(
                    c as int,
                    ChunkOwner::Leased { region: region as int },
                );
            }
        } else if first {
            let i = self.spot[c as usize] as usize;
            proof {
                assert(was.owner@[c as int] is Free);
                assert(was.free_ok(i as int));
                assert(was.free_ok(was.free@.len() - 1));
            }
            let moved = self.free[self.free.len() - 1];
            self.free.swap_remove(i);
            self.spot.set(moved as usize, i as u32);
            self.spot.set(c as usize, NONE);
            proof {
                self.owner@ = was.owner@.update(
                    moved as int,
                    ChunkOwner::Free { at: i as int },
                ).update(c as int, ChunkOwner::Leased { region: region as int });
            }
        }
        self.holds.set(p as usize, self.holds[p as usize] + 1);
        places.push(p);
        let ghost has = LeaseHolds { places: had.places.insert(p as int), ..had };
        proof {
            self.by@ = was.by@.update(p as int, was.by@[p as int].insert(k));
            key.update(self.leases.borrow_mut(), has);
            assert(self.leases@@ =~= was.leases@@.insert(k, has));
            assert(places@ == places0.push(p));
            lemma_pushed(places0, p);
            assert(key.value() == has);
            assert forall|r: int|
                #![trigger self.first(r)]
                #![trigger self.region_places(r)]
                0 <= r < self.regions() implies self.first(r) == was.first(r) && self.region_places(
                r,
            ) == was.region_places(r) by {}
            if first {
                was.lemma_accounting_taken(*self, c as int, region as int);
            } else {
                self.lemma_accounting_same(was);
            }
            was.lemma_counted(*self, p as int, k, has);
        }
        Lease { region, places, key: Tracked(key) }
    }

    /// The highest place of `lease` goes back.
    #[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
    pub(super) fn drop_last(&mut self, lease: Lease) -> (r: Lease)
        requires
            old(self).inv() && lease.arena() == old(self).id() && lease.places@.len() > 0,
        ensures
            r.key() == lease.key() && final(self).grants_kept(*old(self), lease.key()),
            final(self).inv() && final(self).same_frame(*old(self)) && final(self).stays(
                *old(self),
            ),
            final(self).launched() == old(self).launched() && final(self).done() == old(
                self,
            ).done(),
            forall|q: int| #[trigger] final(self).leased(q) ==> old(self).leased(q),
            forall|q: int| #[trigger]
                old(self).leased(q) && !lease.holds().places.contains(q) ==> final(self).leased(q),
            r.arena() == final(self).id() && r.places@.len() == lease.places@.len() - 1,
            forall|q: int| #[trigger]
                r.holds().places.contains(q) ==> lease.holds().places.contains(q),
    {
        let ghost was = *self;
        self.check(&lease);
        proof {
            use_type_invariant(&lease);
            lease.key.borrow().agree(self.leases.borrow());
            lemma_popped(lease.places@);
        }
        let ghost had = lease.holds();
        let ghost k = lease.key@.key();
        let Lease { region, places, key } = lease;
        let mut places = places;
        let ghost places0 = places@;
        let tracked mut key = key.get();
        let p = places[places.len() - 1];
        places.pop();
        let ghost has = LeaseHolds { places: had.places.remove(p as int), ..had };
        proof {
            assert(had.places.contains(p as int));
            self.lemma_place_held(k, p as int);
            assert(places@ =~= places0.drop_last());
        }
        let c = self.chunk[p as usize];
        let n = self.holds[p as usize];
        self.holds.set(p as usize, n - 1);
        if n == 1 {
            let of = self.regions[region as usize];
            proof {
                was.lemma_few_back();
                was.lemma_whose_chunk(region as int, p as int);
                assert(of.held > 0) by {
                    reveal(ChunkArena::accounted);
                    assert(was.own_ok(region as int) && was.own_has(region as int, c as int));
                    lemma_has(was.own@[region as int], c as int);
                }
            }
            self.regions.set(region as usize, Region { held: of.held - 1, ..of });
            proof {
                self.own@ = was.own@.update(
                    region as int,
                    was.own@[region as int].remove(c as int),
                );
            }
            if of.held <= of.floor {
                self.promised += 1;
            }
            if self.launched == self.done {
                self.spot.set(c as usize, self.free.len() as u32);
                self.free.push(c);
                proof {
                    self.owner@ = was.owner@.update(
                        c as int,
                        ChunkOwner::Free { at: was.free@.len() as int },
                    );
                }
            } else {
                self.going.push_back((c, self.launched));
                self.until.set(c as usize, self.launched);
                self.reclaiming += 1;
                proof {
                    self.back@ = was.back@.insert(c as int);
                    self.owner@ = was.owner@.update(
                        c as int,
                        ChunkOwner::Reclaiming { until: was.launched as nat },
                    );
                }
            }
        }
        proof {
            self.by@ = was.by@.update(p as int, was.by@[p as int].remove(k));
            key.update(self.leases.borrow_mut(), has);
            assert(self.leases@@ =~= was.leases@@.insert(k, has));
            assert forall|r: int|
                #![trigger self.first(r)]
                #![trigger self.region_places(r)]
                0 <= r < self.regions() implies self.first(r) == was.first(r) && self.region_places(
                r,
            ) == was.region_places(r) by {}
            if n == 1 {
                was.lemma_accounting_given(*self, c as int, region as int);
            } else {
                self.lemma_accounting_same(was);
            }
            was.lemma_dropped(*self, p as int, k, has);
        }
        Lease { region, places, key: Tracked(key) }
    }

    /// `lease` goes back. A chunk that no other lease holds is free once each launch up to now is
    /// over, copies too.
    #[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
    pub fn release(&mut self, lease: Lease)
        requires
            old(self).inv() && lease.arena() == old(self).id(),
        ensures
            final(self).grants_kept(*old(self), lease.key()),
            final(self).inv() && final(self).same_frame(*old(self)) && final(self).stays(
                *old(self),
            ),
            final(self).launched() == old(self).launched() && final(self).done() == old(
                self,
            ).done(),
            forall|p: int| #[trigger]
                old(self).leased(p) && !lease.holds().places.contains(p) ==> final(self).leased(p),
    {
        let ghost was = *self;
        proof {
            self.lemma_still(*self);
        }
        let mut lease = lease;
        let ghost had = lease.holds();
        let ghost number = lease.key();
        while !lease.places.is_empty()
            invariant
                self.inv() && lease.arena() == self.id() && self.same_frame(was) && self.stays(was)
                    && lease.key() == number && self.grants_kept(was, number),
                self.launched() == was.launched() && self.done() == was.done(),
                forall|q: int| #[trigger] self.leased(q) ==> was.leased(q),
                forall|q: int| #[trigger]
                    was.leased(q) && !had.places.contains(q) ==> self.leased(q),
                forall|q: int| #[trigger]
                    lease.holds().places.contains(q) ==> had.places.contains(q),
            decreases lease.places@.len(),
        {
            let ghost before = *self;
            lease = self.drop_last(lease);
            proof {
                reveal(ChunkArena::stays);
                self.lemma_frames(before, was);
                assert forall|q: int| #[trigger]
                    was.leased(q) && !had.places.contains(q) implies self.leased(q) by {
                    assert(before.leased(q));
                }
                assert forall|q: int| #[trigger]
                    was.leased(q) && self.leased(q) implies self.chunk_at(q) == was.chunk_at(q)
                    && self.chunk_at(q) is Some && (was.bare(q) || self.filled(q) == was.filled(
                    q,
                )) by {
                    assert(before.leased(q));
                }
            }
        }
        proof {
            use_type_invariant(&lease);
            lease.key.borrow().agree(self.leases.borrow());
        }
        let ghost before = *self;
        let ghost k = lease.key@.key();
        let Lease { region: _, places: _, key } = lease;
        proof {
            self.leases.borrow_mut().delete_points_to(key.get());
            reveal(ChunkArena::laid);
            reveal(ChunkArena::stays);
            assert(before.leases@@[k].places =~= Set::<int>::empty());
            before.lemma_same_but_leases(*self);
            assert forall|j: int| #[trigger] self.lease_ok(j) by {
                assert(before.lease_ok(j));
            }
            assert forall|p: int, j: int| 0 <= p < self.places() implies #[trigger] self.by_ok(
                p,
                j,
            ) by {
                assert(before.by_ok(p, j));
            }
            self.lemma_frames(before, was);
            assert forall|q: int| #[trigger] was.leased(q) && self.leased(q) implies self.chunk_at(
                q,
            ) == was.chunk_at(q) && self.chunk_at(q) is Some && (was.bare(q) || self.filled(q)
                == was.filled(q)) by {
                assert(before.leased(q) && before.chunk_at(q) == self.chunk_at(q));
            }
            assert forall|q: int| #[trigger]
                was.leased(q) && !had.places.contains(q) implies self.leased(q) by {
                assert(before.leased(q));
            }
        }
    }

    /// **A lease of every place that the bytes `spans` of region `region` lie in.** `Err`: nothing
    /// is held, and what was leased is as it was.
    pub fn lease_bytes(&mut self, region: u32, spans: &[Span]) -> (r: Result<Lease, LeaseRefused>)
        requires
            old(self).inv() && region < old(self).regions(),
        ensures
            forall|k: int| #[trigger]
                old(self).granted(k) is Some ==> final(self).granted(k) == old(self).granted(k),
            r matches Ok(l) ==> old(self).granted(l.key()) is None,
            final(self).inv() && final(self).same_frame(*old(self)) && final(self).stays(
                *old(self),
            ),
            final(self).launched() == old(self).launched() && final(self).done() == old(
                self,
            ).done(),
            r is Ok ==> forall|p: int| #[trigger] old(self).leased(p) ==> final(self).leased(p),
            r matches Ok(l) ==> l.arena() == final(self).id() && l.holds().region == region
                && covers(l.holds().places, spans@, l.holds().first, l.holds().chunk_bytes),
    {
        let ghost was = *self;
        let bytes = self.bytes_of_chunk();
        let mut lease = self.lease(region);
        let ghost first = self.first(region as int);
        proof {
            self.lemma_frame_says(was);
        }
        let mut i: usize = 0;
        proof {
            reveal(covers);
        }
        while i < spans.len()
            invariant
                was == *old(self) && was.granted(lease.key()) is None && self.grants_kept(
                    was,
                    lease.key(),
                ) && i <= spans@.len() && bytes == self.chunk_bytes() && bytes > 0 && first
                    == was.first(region as int) && region < was.regions(),
                self.inv() && self.same_frame(was) && self.stays(was) && self.launched()
                    == was.launched() && self.done() == was.done(),
                forall|p: int| #[trigger] was.leased(p) ==> self.leased(p),
                lease.arena() == self.id() && lease.holds().region == region && lease.holds().first
                    == first && lease.holds().chunk_bytes == bytes,
                covers(lease.holds().places, spans@.take(i as int), first, bytes as nat),
            decreases spans@.len() - i,
        {
            let s = spans[i];
            proof {
                reveal(covers);
            }
            if s.from < s.to {
                let mut at = s.from / bytes;
                let end = (s.to - 1) / bytes;
                let ghost from = at;
                proof {
                    vstd::arithmetic::div_mod::lemma_div_is_ordered(
                        s.from as int,
                        s.to - 1,
                        bytes as int,
                    );
                    vstd::arithmetic::div_mod::lemma_div_is_ordered_by_denominator(
                        s.to - 1,
                        1,
                        bytes as int,
                    );
                    vstd::arithmetic::div_mod::lemma_div_basics(s.to - 1);
                }
                while at <= end
                    invariant
                        was == *old(self) && was.granted(lease.key()) is None && self.grants_kept(
                            was,
                            lease.key(),
                        ) && i < spans@.len() && s == spans@[i as int] && s.from < s.to && bytes
                            == self.chunk_bytes() && bytes > 0,
                        from == s.from / bytes && end == (s.to - 1) / bytes as int && from <= at
                            <= end + 1 && end < u64::MAX,
                        first == was.first(region as int) && region < was.regions(),
                        self.inv() && self.same_frame(was) && self.stays(was) && self.launched()
                            == was.launched() && self.done() == was.done(),
                        forall|p: int| #[trigger] was.leased(p) ==> self.leased(p),
                        lease.arena() == self.id() && lease.holds().region == region
                            && lease.holds().first == first && lease.holds().chunk_bytes == bytes,
                        covers(lease.holds().places, spans@.take(i as int), first, bytes as nat),
                        forall|x: int|
                            from <= x < at ==> #[trigger] lease.holds().places.contains(first + x),
                    decreases end - at + 1,
                {
                    let ghost mid = *self;
                    let ghost had = lease.holds().places;
                    proof {
                        reveal(covers);
                    }
                    if at >= NONE as u64 {
                        self.release(lease);
                        proof {
                            self.lemma_after(mid, was);
                        }
                        return Err(LeaseRefused::Outside);
                    }
                    let (l, r) = self.extend(lease, at as u32);
                    lease = l;
                    proof {
                        self.lemma_after(mid, was);
                        self.lemma_frame_says(was);
                    }
                    if let Err(e) = r {
                        let ghost mid = *self;
                        self.release(lease);
                        proof {
                            self.lemma_after(mid, was);
                        }
                        return Err(e);
                    }
                    at += 1;
                }
            }
            proof {
                assert forall|k: int, b: int|
                    0 <= k < i + 1 && (#[trigger] spans@.take(i + 1)[k]).from <= b < spans@.take(
                        i + 1,
                    )[k].to implies lease.holds().places.contains(
                    first + #[trigger] (b / bytes as int),
                ) by {
                    if k < i {
                        assert(spans@.take(i as int)[k] == spans@.take(i + 1)[k]);
                    } else {
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(
                            s.from as int,
                            b,
                            bytes as int,
                        );
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(b, s.to - 1, bytes as int);
                    }
                }
            }
            i += 1;
        }
        proof {
            assert(spans@.take(spans@.len() as int) =~= spans@);
            self.lemma_frame_says(was);
        }
        Ok(lease)
    }
}

} // verus!
