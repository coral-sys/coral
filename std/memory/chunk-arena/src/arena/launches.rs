//! **Launches**: which places one may touch, what it has to fill first, and what is free once it is
//! over.
#[cfg(verus_keep_ghost)]
use super::kept::{lemma_place_of, lemma_range_pushed};
#[cfg(verus_keep_ghost)]
use super::super::backing::places_apart;
#[cfg(verus_keep_ghost)]
use super::{has_range, lemma_has, ChunkOwner};
use super::{ChunkArena, Filled, LastLaunch, Lease, MemoryBacking, Readiness, NONE};
use vstd::prelude::*;

verus! {

impl<B: MemoryBacking> ChunkArena<B> {
    /// Launch `launch_id` goes out on queue `queue`, kernels or a copy, touches the places
    /// `touched` and stores the bytes at the addresses `stored` before it reads any. A lease holds
    /// each place, and it may be used there or is bare and stored whole
    /// ([`ChunkArena::fill_ranges`]), a neighbour's part too; of a place that is not bare the
    /// launch stores its own bytes alone. What it filled counts once it is marked
    /// ([`ChunkArena::mark_filled`]). It costs nothing but the number.
    pub fn launch(
        &mut self,
        launch_id: u64,
        queue: u32,
        Ghost(touched): Ghost<Set<int>>,
        Ghost(stored): Ghost<ISet<int>>,
    )
        requires
            old(self).inv(),
            launch_id > old(self).launched(),
            forall|p: int| #[trigger] touched.contains(p) ==> old(self).leased(p),
            old(self).fit(touched, queue, stored),
        ensures
            forall|k: int| #[trigger] final(self).granted(k) == old(self).granted(k),
            final(self).inv() && final(self).same_frame(*old(self)) && final(self).stays(
                *old(self),
            ),
            final(self).launched() == launch_id && final(self).done() == old(self).done()
                && final(self).id() == old(self).id() && final(self).regions() == old(
                self,
            ).regions(),
            forall|p: int| #[trigger] old(self).leased(p) ==> final(self).leased(p),
            forall|p: int| #[trigger]
                touched.contains(p) ==> final(self).chunk_at(p) is Some && final(self).used(
                    final(self).chunk_at(p)->0,
                ) == launch_id,
            forall|places: Set<int>|
                places.subset_of(touched) ==> #[trigger] final(self).fills(places, queue),
    {
        let ghost was = *self;
        self.launch_any(launch_id, Ghost(touched), Ghost(LastLaunch { queue, touched, stored }));
        proof {
            self.lemma_fit_kept(was, touched, queue, stored);
        }
    }

    /// The places of `lease` were filled by the launch that went out last: from here on they may be
    /// used on its queue, and on any other once it is over.
    pub fn mark_filled(&mut self, lease: &Lease, queue: u32)
        requires
            old(self).inv() && lease.arena() == old(self).id(),
            old(self).fills(lease.holds().places, queue),
        ensures
            forall|k: int| #[trigger] final(self).granted(k) == old(self).granted(k),
            final(self).inv() && final(self).same_frame(*old(self)) && final(self).stays(
                *old(self),
            ),
            final(self).launched() == old(self).launched() && final(self).done() == old(self).done()
                && final(self).id() == old(self).id() && final(self).regions() == old(
                self,
            ).regions(),
            forall|p: int| #[trigger] old(self).leased(p) ==> final(self).leased(p),
            forall|p: int| #[trigger]
                lease.holds().places.contains(p) ==> final(self).usable(p, queue),
            forall|places: Set<int>| #[trigger]
                old(self).fills(places, queue) ==> final(self).fills(places, queue),
    {
        self.check(lease);
        let ghost was = *self;
        let launch_id = self.launched;
        let mut i: usize = 0;
        proof {
            use_type_invariant(lease);
        }
        while i < lease.places.len()
            invariant
                i <= lease.places@.len() && self.filled@.len() == was.filled@.len() && *self == (
                ChunkArena { filled: self.filled, ..was }) && was.inv() && launch_id
                    == was.launched,
                lease.holds().places == lease.places@.map_values(|p: u32| p as int).to_set(),
                forall|p: int| #[trigger] lease.holds().places.contains(p) ==> was.leased(p),
                forall|k: int|
                    0 <= k < i ==> (#[trigger] lease.places@[k]) < was.filled@.len()
                        && self.filled@[lease.places@[k] as int] is Some,
                forall|p: int|
                    0 <= p < was.filled@.len() ==> #[trigger] self.filled@[p] == was.filled@[p]
                        || was.filled@[p] is None && self.filled@[p] == Some(
                        Filled { launch_id, queue },
                    ),
            decreases lease.places@.len() - i,
        {
            let p = lease.places[i] as usize;
            proof {
                assert(lease.places@.map_values(|p: u32| p as int)[i as int] == p);
                assert(lease.holds().places.contains(p as int));
                reveal(ChunkArena::laid);
            }
            if self.filled[p].is_none() {
                self.filled.set(p, Some(Filled { launch_id, queue }));
            }
            i += 1;
        }
        proof {
            self.lemma_marked(was, lease.places@, lease.holds().places, queue);
        }
    }

    /// **What the next launch of a holder has to do** on queue `queue`: go ahead, fill what is
    /// bare, or wait for a launch of another queue that fills a place for a neighbour.
    pub fn readiness(&self, lease: &Lease, queue: u32) -> (r: Readiness)
        requires
            self.inv() && lease.arena() == self.id(),
        ensures
            r is Usable ==> forall|p: int| #[trigger]
                lease.holds().places.contains(p) ==> self.usable(p, queue),
            r is Bare ==> forall|p: int| #[trigger]
                lease.holds().places.contains(p) ==> self.bare(p) || self.usable(p, queue),
            r matches Readiness::Behind { launch_id } ==> launch_id > self.done(),
    {
        self.check(lease);
        proof {
            use_type_invariant(lease);
            reveal(ChunkArena::laid);
        }
        let mut bare = false;
        let mut i: usize = 0;
        while i < lease.places.len()
            invariant
                self.inv() && self.filled@.len() == self.places() && i <= lease.places@.len(),
                lease.holds().places == lease.places@.map_values(|p: u32| p as int).to_set(),
                forall|p: int| #[trigger] lease.holds().places.contains(p) ==> self.leased(p),
                forall|k: int|
                    0 <= k < i ==> self.usable(#[trigger] lease.places@[k] as int, queue) || bare
                        && self.bare(lease.places@[k] as int),
            decreases lease.places@.len() - i,
        {
            proof {
                assert(lease.places@.map_values(|p: u32| p as int)[i as int]
                    == lease.places@[i as int]);
                assert(lease.holds().places.contains(lease.places@[i as int] as int));
            }
            match self.filled[lease.places[i] as usize] {
                None => bare = true,
                Some(f) => if f.launch_id > self.done && f.queue != queue {
                    return Readiness::Behind { launch_id: f.launch_id };
                },
            }
            i += 1;
        }
        proof {
            lemma_place_of(lease.places@, lease.holds().places);
        }
        if bare {
            Readiness::Bare
        } else {
            Readiness::Usable
        }
    }

    /// The clock and the last use of the places `touched`.
    pub(super) fn launch_any(
        &mut self,
        launch_id: u64,
        Ghost(touched): Ghost<Set<int>>,
        Ghost(last): Ghost<LastLaunch>,
    )
        requires
            old(self).inv(),
            launch_id > old(self).launched() && last.touched == touched,
            forall|p: int| #[trigger] touched.contains(p) ==> old(self).leased(p),
        ensures
            forall|k: int| #[trigger] final(self).granted(k) == old(self).granted(k),
            final(self).inv() && final(self).same_frame(*old(self)) && final(self).stays(*old(self))
                && final(self).filled@ == old(self).filled@ && final(self).last@ == Some(last),
            final(self).launched() == launch_id && final(self).done() == old(self).done()
                && final(self).id() == old(self).id() && final(self).regions() == old(
                self,
            ).regions(),
            forall|p: int| #[trigger] old(self).leased(p) ==> final(self).leased(p),
            forall|p: int| #[trigger]
                touched.contains(p) ==> final(self).chunk_at(p) is Some && final(self).used(
                    final(self).chunk_at(p)->0,
                ) == launch_id,
    {
        let ghost was = *self;
        self.launched = launch_id;
        proof {
            self.last@ = Some(last);
            reveal(ChunkArena::laid);
            reveal(ChunkArena::stays);
            self.used@ = Seq::new(
                was.used@.len(),
                |c: int|
                    if was.home@[c] != NONE && touched.contains(was.home@[c] as int) {
                        launch_id as nat
                    } else {
                        was.used@[c]
                    },
            );
            self.touched@ = Seq::new(
                was.touched@.len(),
                |p: int|
                    if touched.contains(p) {
                        launch_id as nat
                    } else {
                        was.touched@[p]
                    },
            );
            assert forall|c: int| 0 <= c < self.chunks() implies #[trigger] self.chunk_ok(c) by {
                assert(was.chunk_ok(c));
                if was.home@[c] != NONE && touched.contains(was.home@[c] as int) {
                    assert(was.leased(was.home@[c] as int));
                    assert(was.place_ok(was.home@[c] as int));
                }
            }
            assert forall|p: int| 0 <= p < self.places() implies #[trigger] self.place_ok(p) by {
                assert(was.place_ok(p));
                assert(touched.contains(p) ==> was.leased(p));
                if was.chunk@[p] != NONE {
                    assert(was.chunk_ok(was.chunk@[p] as int));
                }
            }
            assert forall|p: int| #[trigger] self.last_ok(p) by {
                if touched.contains(p) {
                    assert(was.leased(p) && was.place_ok(p));
                }
            }
            self.lemma_clock(was);
            assert forall|p: int| #[trigger] touched.contains(p) implies self.chunk_at(p) is Some
                && self.used(self.chunk_at(p)->0) == launch_id by {
                assert(was.leased(p));
                assert(was.place_ok(p));
            }
        }
    }

    /// Every launch up to `launch_id` is over, on every queue: the chunks that waited for them are
    /// free.
    #[allow(clippy::len_zero, reason = "vstd has no specification for is_empty of a VecDeque")]
    // verus-lint: allow(planted-checks-run): no server uses the arena yet; the line goes with its first user
    pub fn done_with(&mut self, launch_id: u64)
        requires
            old(self).inv(),
            old(self).done() <= launch_id <= old(self).launched(),
        ensures
            forall|k: int| #[trigger] final(self).granted(k) == old(self).granted(k),
            final(self).inv() && final(self).same_frame(*old(self)) && final(self).stays(
                *old(self),
            ),
            final(self).launched() == old(self).launched() && final(self).done() == launch_id,
            forall|p: int| #[trigger] old(self).leased(p) ==> final(self).leased(p),
            launch_id == final(self).launched() ==> final(self).reclaiming() == 0,
    {
        let ghost was = *self;
        proof {
            self.lemma_few_free();
            reveal(ChunkArena::laid);
        }
        self.done = launch_id;
        proof {
            assert forall|c: int| 0 <= c < self.chunks() implies #[trigger] self.chunk_ok(c) by {
                assert(was.chunk_ok(c));
            }
            assert forall|p: int| 0 <= p < self.places() implies #[trigger] self.place_ok(p) by {
                assert(was.place_ok(p));
            }
            assert forall|p: int| #[trigger] self.last_ok(p) by {
                assert(was.last_ok(p));
            }
            self.lemma_clock(was);
        }
        while self.going.len() > 0 && self.going[0].1 <= launch_id
            invariant
                self.inv() && self.same_frame(was) && self.stays(was) && forall|k: int| #[trigger]
                    self.granted(k) == was.granted(k),
                self.launched() == was.launched() && self.done() == launch_id && self.done
                    == launch_id,
                forall|p: int| #[trigger] was.leased(p) ==> self.leased(p),
            decreases self.going@.len(),
        {
            let ghost before = *self;
            self.one_back();
            proof {
                reveal(ChunkArena::stays);
                self.lemma_frames(before, was);
                assert forall|p: int| #[trigger] was.leased(p) implies self.leased(p) by {
                    assert(before.leased(p));
                }
                assert forall|p: int| #[trigger]
                    was.leased(p) && self.leased(p) implies self.chunk_at(p) == was.chunk_at(p)
                    && self.chunk_at(p) is Some && (was.bare(p) || self.filled(p) == was.filled(
                    p,
                )) by {
                    assert(before.chunk_at(p) == self.chunk_at(p));
                }
            }
        }
        proof {
            if launch_id == self.launched {
                reveal(ChunkArena::accounted);
                assert(self.going@.len() == 0) by {
                    if self.going@.len() > 0 {
                        assert(self.going@[0].1 <= self.launched);
                    }
                }
                assert forall|c: int| !self.back@.contains(c) by {
                    assert(self.back_has(c));
                    if self.back@.contains(c) {
                        assert(self.owner@[c] is Reclaiming && self.waits(c));
                    }
                }
                assert(self.back@ =~= Set::<int>::empty());
            }
        }
    }

    /// The first one of those that were let go is free, unless its region took it back. It stays at
    /// its place.
    pub(super) fn one_back(&mut self)
        requires
            old(self).inv() && old(self).going@.len() > 0 && old(self).going@[0].1 <= old(
                self,
            ).done,
        ensures
            forall|k: int| #[trigger] final(self).granted(k) == old(self).granted(k),
            final(self).inv() && final(self).same_frame(*old(self)) && final(self).done == old(
                self,
            ).done && final(self).launched == old(self).launched,
            final(self).going@.len() == old(self).going@.len() - 1,
            final(self).chunk@ == old(self).chunk@ && final(self).holds@ == old(self).holds@
                && final(self).filled@ == old(self).filled@,
    {
        let ghost was = *self;
        proof {
            self.lemma_few_free();
            reveal(ChunkArena::laid);
            assert(self.going_ok(0));
            assert(self.chunk_ok(self.going@[0].0 as int));
        }
        let Some((c, until)) = self.going.pop_front() else { return };
        proof {
            assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(
                j,
            ) by {
                assert(was.going_ok(j + 1));
                assert(self.going@[j] == was.going@[j + 1]);
            }
        }
        let h = self.home[c as usize];
        proof {
            if h != NONE {
                assert(was.place_ok(h as int));
                assert(self.place_ok(h as int));
            }
        }
        if h != NONE && self.spot[c as usize] == NONE && self.holds[h as usize] == 0
            && self.until[c as usize] == until {
            self.spot.set(c as usize, self.free.len() as u32);
            self.free.push(c);
            proof {
                reveal(ChunkArena::accounted);
                assert(was.back_has(c as int));
                lemma_has(was.back@, c as int);
                self.owner@ = was.owner@.update(
                    c as int,
                    ChunkOwner::Free { at: was.free@.len() as int },
                );
                self.back@ = was.back@.remove(c as int);
            }
            self.reclaiming -= 1;
        }
        proof {
            was.lemma_accounting_back(*self);
            assert forall|d: int| 0 <= d < self.chunks() implies #[trigger] self.chunk_ok(d) by {
                assert(was.chunk_ok(d));
            }
            assert forall|j: int| 0 <= j < self.free@.len() implies #[trigger] self.free_ok(j) by {
                if j < was.free@.len() {
                    assert(was.free_ok(j));
                }
            }
            assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(
                j,
            ) by {
                assert(was.going_ok(j + 1));
                assert(self.going@[j] == was.going@[j + 1]);
            }
            assert forall|p: int| 0 <= p < self.places() implies #[trigger] self.place_ok(p) by {
                assert(was.place_ok(p));
            }
            assert forall|a: int| #[trigger] self.address_ok(a) by {
                assert(was.address_ok(a));
            }
            assert forall|p: int| #[trigger] self.last_ok(p) by {
                assert(was.last_ok(p));
            }
            assert forall|q: int, r: int| 0 <= q < r < self.places() implies places_apart(
                #[trigger] self.address(q),
                #[trigger] self.address(r),
                self.chunk_bytes(),
            ) by {
                assert(places_apart(was.address(q), was.address(r), was.chunk_bytes()));
            }
            assert forall|r: int| 0 <= r < self.regions() implies #[trigger] self.region_ok(r) by {
                was.lemma_region_kept(*self, r);
            }
            assert forall|j: int| #[trigger] self.lease_ok(j) by {
                assert(was.lease_ok(j));
                if self.leases@@.contains_key(j) {
                    assert forall|q: int| #[trigger]
                        self.leases@@[j].places.contains(q) implies self.in_region(
                        self.leases@@[j].region,
                        q,
                    ) && 0 <= q < self.places() && self.by@[q].contains(j) by {
                        assert(was.in_region(was.leases@@[j].region, q));
                    }
                }
            }
            assert forall|p: int, j: int| 0 <= p < self.places() implies #[trigger] self.by_ok(
                p,
                j,
            ) by {
                assert(was.by_ok(p, j));
            }
        }
    }

    /// The bare places of `lease` as addresses, from and to: what a launch has to store that fills
    /// them.
    pub fn fill_ranges(&self, lease: &Lease) -> (v: Vec<(u64, u64)>)
        requires
            self.inv() && lease.arena() == self.id(),
        ensures
            forall|p: int| #[trigger]
                lease.holds().places.contains(p) && self.bare(p) ==> has_range(
                    v@,
                    self.address(p),
                    self.address(p) + self.chunk_bytes(),
                ),
    {
        self.check(lease);
        proof {
            use_type_invariant(lease);
            reveal(ChunkArena::laid);
            lemma_place_of(lease.places@, lease.holds().places);
        }
        let mut v: Vec<(u64, u64)> = Vec::new();
        let mut i: usize = 0;
        while i < lease.places.len()
            invariant
                self.inv() && self.lens() && i <= lease.places@.len(),
                lease.holds().places == lease.places@.map_values(|p: u32| p as int).to_set(),
                forall|p: int| #[trigger] lease.holds().places.contains(p) ==> self.leased(p),
                forall|k: int|
                    0 <= k < i && self.filled@[#[trigger] lease.places@[k] as int] is None
                        ==> has_range(
                        v@,
                        self.address(lease.places@[k] as int),
                        self.address(lease.places@[k] as int) + self.bytes,
                    ),
            decreases lease.places@.len() - i,
        {
            let p = lease.places[i] as usize;
            proof {
                assert(lease.places@.map_values(|p: u32| p as int)[i as int] == p);
                assert(lease.holds().places.contains(p as int));
                self.lemma_address_fits(p as int);
            }
            if self.filled[p].is_none() {
                let x = (self.addr[p], self.addr[p] + self.bytes);
                proof {
                    lemma_range_pushed(v@, x);
                }
                v.push(x);
            }
            i += 1;
        }
        v
    }
}

} // verus!
