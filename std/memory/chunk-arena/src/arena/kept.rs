//! **What each move leaves in its place**, for the proof: that the owners, the places, the regions
//! and the leases are right after it.
#[cfg(verus_keep_ghost)]
use super::super::backing::{place_at, places_apart, MappedMemory};
#[cfg(verus_keep_ghost)]
use super::{has_range, ChunkOwner, Filled, LeaseHolds, NONE};
use super::{ChunkArena, MemoryBacking};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_distributive_add_other_way,
};
use vstd::prelude::*;

verus! {

/// A number higher than all places is none of them, and the list stays in order with that number
/// added at its end.
pub(super) proof fn lemma_higher(places: Seq<u32>, p: u32)
    requires
        forall|i: int| 0 <= i < places.len() ==> #[trigger] places[i] < p,
        forall|i: int, j: int| 0 <= i < j < places.len() ==> places[i] < places[j],
    ensures
        !places.map_values(|q: u32| q as int).to_set().contains(p as int),
        forall|i: int, j: int|
            0 <= i < j < places.push(p).len() ==> places.push(p)[i] < places.push(p)[j],
{
    let s = places.map_values(|q: u32| q as int);
    if s.contains(p as int) {
        let i = choose|i: int| 0 <= i < s.len() && s[i] == p;
        assert(places[i] < p);
    }
}

/// One place more, higher than all others.
pub(super) proof fn lemma_pushed(places: Seq<u32>, p: u32)
    ensures
        places.push(p).map_values(|q: u32| q as int).to_set() == places.map_values(
            |q: u32| q as int,
        ).to_set().insert(p as int),
{
    let f = |q: u32| q as int;
    let (a, b) = (places.push(p).map_values(f), places.map_values(f));
    assert(a =~= b.push(p as int));
    assert forall|x: int|
        a.to_set().contains(x) <==> #[trigger] b.to_set().insert(p as int).contains(x) by {
        if a.contains(x) {
            let i = choose|i: int| 0 <= i < a.len() && a[i] == x;
            assert(i < b.len() ==> b[i] == x);
        }
        if b.contains(x) {
            let i = choose|i: int| 0 <= i < b.len() && b[i] == x;
            assert(a[i] == x);
        }
        assert(a[b.len() as int] == p);
    }
    assert(a.to_set() =~= b.to_set().insert(p as int));
}

/// The places without the last one, which is higher than all others.
pub(super) proof fn lemma_popped(places: Seq<u32>)
    requires
        places.len() > 0,
        forall|i: int, j: int| 0 <= i < j < places.len() ==> places[i] < places[j],
    ensures
        places.drop_last().map_values(|q: u32| q as int).to_set() == places.map_values(
            |q: u32| q as int,
        ).to_set().remove(places.last() as int),
        places.map_values(|q: u32| q as int).to_set().contains(places.last() as int),
{
    let f = |q: u32| q as int;
    let (a, b) = (places.drop_last().map_values(f), places.map_values(f));
    let p = places.last() as int;
    assert(b[places.len() - 1] == p);
    assert forall|x: int|
        a.to_set().contains(x) <==> #[trigger] b.to_set().remove(p).contains(x) by {
        if a.contains(x) {
            let i = choose|i: int| 0 <= i < a.len() && a[i] == x;
            assert(b[i] == x && places[i] < places[places.len() - 1]);
        }
        if b.contains(x) && x != p {
            let i = choose|i: int| 0 <= i < b.len() && b[i] == x;
            assert(i < places.len() - 1);
            assert(a[i] == x);
        }
    }
    assert(a.to_set() =~= b.to_set().remove(p));
}

/// Of two places counted from one base, the later one lies after all of the earlier one, and the
/// next one begins where the earlier one ends.
pub(super) proof fn lemma_steps(base: int, i: int, j: int, bytes: nat)
    requires
        i < j,
    ensures
        place_at(base, i, bytes) + bytes <= place_at(base, j, bytes),
        place_at(base, i + 1, bytes) == place_at(base, i, bytes) + bytes,
{
    lemma_mul_inequality(i + 1, j, bytes as int);
    lemma_mul_is_distributive_add_other_way(bytes as int, i, 1);
    lemma_mul_basics(bytes as int);
}

/// The first place is at the base.
pub(super) proof fn lemma_zero_steps(base: int, bytes: nat)
    ensures
        place_at(base, 0, bytes) == base,
{
    lemma_mul_basics(bytes as int);
}

/// Each number of the set `all` of a list stands in the list.
pub(super) proof fn lemma_place_of(places: Seq<u32>, all: Set<int>)
    requires
        all == places.map_values(|p: u32| p as int).to_set(),
    ensures
        forall|p: int| #[trigger]
            all.contains(p) ==> exists|k: int| 0 <= k < places.len() && #[trigger] places[k] == p,
{
    let v = places.map_values(|p: u32| p as int);
    assert forall|p: int| #[trigger] all.contains(p) implies exists|k: int|
        0 <= k < places.len() && #[trigger] places[k] == p by {
        let k = choose|k: int| 0 <= k < v.len() && v[k] == p;
        assert(places[k] == p);
    }
}

/// A list of ranges with one more at its end has the ranges that it had, and the new one.
pub(super) proof fn lemma_range_pushed(had: Seq<(u64, u64)>, x: (u64, u64))
    ensures
        has_range(had.push(x), x.0 as int, x.1 as int),
        forall|from: int, to: int| #[trigger]
            has_range(had, from, to) ==> has_range(had.push(x), from, to),
{
    reveal(has_range);
    let v = had.push(x);
    assert(v[had.len() as int] == x);
    assert forall|from: int, to: int| #[trigger] has_range(had, from, to) implies has_range(
        v,
        from,
        to,
    ) by {
        let i = choose|i: int|
            0 <= i < had.len() && (#[trigger] had[i]).0 == from && had[i].1 == to;
        assert(v[i] == had[i]);
    }
}

impl<B: MemoryBacking> ChunkArena<B> {
    /// The invariant after `places` places from address `base` on became a region of their own
    /// ([`ChunkArena::add_region`]).
    pub(super) proof fn lemma_region_added(self, new: Self, base: u64, places: u32)
        requires
            self.inv() && self.places() + places < NONE && base + places * self.bytes <= u64::MAX,
            new == (ChunkArena {
                addr: new.addr,
                chunk: new.chunk,
                holds: new.holds,
                filled: new.filled,
                touched: new.touched,
                by: new.by,
                whose: new.whose,
                backing: new.backing,
                regions: new.regions,
                own: new.own,
                promised: new.promised,
                ..self
            }) && new.accounted(),
            new.regions@.len() == self.regions@.len() + 1 && forall|r: int|
                0 <= r < self.regions@.len() ==> #[trigger] new.regions@[r] == self.regions@[r],
            ({
                let r = new.regions@.last();
                r.first == self.places() && r.places == places && r.base == base
            }),
            new.mapped() == (MappedMemory { places: new.mapped().places, ..self.mapped() }),
            forall|a: int| #[trigger]
                new.mapped().places.contains(a) <==> self.mapped().places.contains(a) || exists|
                    i: int,
                |
                    0 <= i < places && a == #[trigger] place_at(base as int, i, self.bytes as nat),
            new.addr@.len() == self.places() + places && new.chunk@.len() == new.addr@.len()
                && new.holds@.len() == new.addr@.len() && new.filled@.len() == new.addr@.len()
                && new.touched@.len() == new.addr@.len() && new.by@.len() == new.addr@.len(),
            forall|p: int| 0 <= p < self.places() ==> #[trigger] new.addr@[p] == self.addr@[p],
            forall|p: int| 0 <= p < self.places() ==> #[trigger] new.chunk@[p] == self.chunk@[p],
            forall|p: int| 0 <= p < self.places() ==> #[trigger] new.holds@[p] == self.holds@[p],
            forall|p: int| 0 <= p < self.places() ==> #[trigger] new.filled@[p] == self.filled@[p],
            forall|p: int|
                0 <= p < self.places() ==> #[trigger] new.touched@[p] == self.touched@[p],
            forall|p: int| 0 <= p < self.places() ==> #[trigger] new.by@[p] == self.by@[p],
            forall|j: int|
                0 <= j < places ==> #[trigger] new.addr@[self.places() + j] == place_at(
                    base as int,
                    j,
                    self.bytes as nat,
                ),
            forall|p: int|
                self.places() <= p < self.places() + places ==> #[trigger] new.chunk@[p] == NONE,
            forall|p: int|
                self.places() <= p < self.places() + places ==> #[trigger] new.holds@[p] == 0,
            forall|p: int|
                self.places() <= p < self.places() + places ==> #[trigger] new.touched@[p] == 0,
            forall|p: int|
                self.places() <= p < self.places() + places ==> #[trigger] new.by@[p] == Set::<
                    int,
                >::empty(),
            forall|x: int| #[trigger]
                self.mapped().places.contains(x) ==> new.whose@.contains_key(x) && new.whose@[x]
                    == self.whose@[x],
            forall|j: int|
                0 <= j < places ==> new.whose@.contains_key(
                    #[trigger] place_at(base as int, j, self.bytes as nat),
                ) && new.whose@[place_at(base as int, j, self.bytes as nat)] == self.places() + j,
            forall|x: int, j: int| #[trigger]
                self.mapped().places.contains(x) && 0 <= j < places ==> places_apart(
                    x,
                    #[trigger] place_at(base as int, j, self.bytes as nat),
                    self.bytes as nat,
                ),
        ensures
            new.inv() && new.stays(self),
            forall|q: int|
                0 <= q < self.regions() ==> #[trigger] new.first(q) == self.first(q)
                    && new.region_places(q) == self.region_places(q) && new.base(q) == self.base(q),
            forall|p: int| #[trigger] self.leased(p) ==> new.leased(p),
    {
        reveal(ChunkArena::laid);
        reveal(ChunkArena::stays);
        let first = self.places() as int;
        let bytes = self.bytes;
        let m0 = self.mapped();
        let m = new.mapped();
        assert forall|c: int| 0 <= c < new.chunks() implies #[trigger] new.chunk_ok(c) by {
            assert(self.chunk_ok(c));
            if new.home@[c] != NONE {
                assert(new.chunk@[new.home@[c] as int] == self.chunk@[new.home@[c] as int]);
            }
            if let ChunkOwner::Leased { region } = new.owner@[c] {
                assert(new.first(region) == self.first(region) && new.region_places(region)
                    == self.region_places(region));
            }
        }
        assert forall|j: int| 0 <= j < new.free@.len() implies #[trigger] new.free_ok(j) by {
            assert(self.free_ok(j));
        }
        assert forall|j: int| 0 <= j < new.going@.len() implies #[trigger] new.going_ok(j) by {
            assert(self.going_ok(j));
        }
        assert forall|p: int| 0 <= p < new.places() implies #[trigger] new.place_ok(p) by {
            if p < first {
                assert(self.place_ok(p));
                assert(m0.places.contains(new.addr@[p] as int));
                assert(m.places.contains(new.addr@[p] as int));
            } else {
                let j = p - first;
                assert(new.addr@[first + j] == place_at(base as int, j, bytes as nat));
                assert(m.places.contains(place_at(base as int, j, bytes as nat)));
                lemma_steps(base as int, j, places as int, bytes as nat);
                if m.at.contains_key(new.addr@[p] as int) {
                    assert(self.address_ok(new.addr@[p] as int));
                    assert(places_apart(
                        new.addr@[p] as int,
                        place_at(base as int, j, bytes as nat),
                        bytes as nat,
                    ));
                }
            }
        }
        assert forall|x: int| #[trigger] new.address_ok(x) by {
            assert(self.address_ok(x));
            if m.places.contains(x) && !m0.places.contains(x) {
                let j = choose|j: int|
                    0 <= j < places && x == #[trigger] place_at(base as int, j, bytes as nat);
                assert(new.addr@[first + j] == x);
            }
        }
        assert forall|p: int, q: int| 0 <= p < q < new.places() implies places_apart(
            #[trigger] new.address(p),
            #[trigger] new.address(q),
            new.chunk_bytes(),
        ) by {
            if q < first {
                assert(new.address(p) == self.address(p) && new.address(q) == self.address(q));
            } else {
                let j = q - first;
                assert(new.addr@[first + j] == place_at(base as int, j, bytes as nat));
                if p < first {
                    assert(self.place_ok(p));
                    assert(new.addr@[p] == self.addr@[p]);
                } else {
                    let l = p - first;
                    assert(new.addr@[first + l] == place_at(base as int, l, bytes as nat));
                    lemma_steps(base as int, l, j, bytes as nat);
                }
            }
        }
        assert forall|p: int| #[trigger] new.last_ok(p) by {
            assert(self.last_ok(p));
        }
        assert forall|r: int| 0 <= r < new.regions() implies #[trigger] new.region_ok(r) by {
            if r < self.regions() {
                assert(self.region_ok(r));
                self.lemma_frame(r);
                assert forall|p: int| new.in_region(r, p) implies #[trigger] new.address(p)
                    == place_at(new.base(r), p - new.first(r), new.chunk_bytes()) by {
                    assert(self.in_region(r, p) && self.address(p) == new.address(p));
                }
            } else {
                assert forall|p: int| new.in_region(r, p) implies #[trigger] new.address(p)
                    == place_at(new.base(r), p - new.first(r), new.chunk_bytes()) by {
                    assert(new.addr@[first + (p - first)] == place_at(
                        base as int,
                        p - first,
                        bytes as nat,
                    ));
                }
            }
        }
        assert forall|j: int| #[trigger] new.lease_ok(j) by {
            assert(self.lease_ok(j));
            if new.leases@@.contains_key(j) {
                let r = new.leases@@[j].region;
                assert(new.first(r) == self.first(r) && new.region_places(r) == self.region_places(
                    r,
                ));
                assert forall|p: int| #[trigger]
                    new.leases@@[j].places.contains(p) implies new.in_region(r, p) && 0 <= p
                    < new.places() && new.by@[p].contains(j) by {
                    assert(self.in_region(r, p) && self.by@[p].contains(j));
                }
            }
        }
        assert forall|p: int, j: int| 0 <= p < new.places() implies #[trigger] new.by_ok(p, j) by {
            if p < first {
                assert(self.by_ok(p, j));
            }
        }
        assert forall|p: int| #[trigger] self.leased(p) && new.leased(p) implies new.chunk_at(p)
            == self.chunk_at(p) && new.chunk_at(p) is Some && (self.bare(p) || new.filled(p)
            == self.filled(p)) by {
            assert(self.place_ok(p));
        }
    }

    /// Nothing but the leases, `next` and `by` changed.
    pub(super) proof fn lemma_same_but_leases(self, new: Self)
        requires
            self.inv(),
            new == (ChunkArena { leases: new.leases, next: new.next, backing: new.backing, ..self })
                && new.mapped() == self.mapped(),
            new.leases@.id() == self.leases@.id(),
        ensures
            new.lens() && new.accounted(),
            new.same_frame(self),
            forall|c: int| 0 <= c < new.chunks() ==> #[trigger] new.chunk_ok(c),
            forall|i: int| 0 <= i < new.free@.len() ==> #[trigger] new.free_ok(i),
            forall|i: int| 0 <= i < new.going@.len() ==> #[trigger] new.going_ok(i),
            forall|p: int| 0 <= p < new.places() ==> #[trigger] new.place_ok(p),
            forall|a: int| #[trigger] new.address_ok(a),
            forall|p: int| #[trigger] new.last_ok(p),
            forall|r: int| 0 <= r < new.regions() ==> #[trigger] new.region_ok(r),
            forall|p: int| new.leased(p) ==> new.chunk_at(p) is Some,
    {
        new.lemma_accounting_same(self);
        reveal(ChunkArena::laid);
        assert forall|c: int| 0 <= c < new.chunks() implies #[trigger] new.chunk_ok(c) by {
            assert(self.chunk_ok(c));
        }
        assert forall|i: int| 0 <= i < new.free@.len() implies #[trigger] new.free_ok(i) by {
            assert(self.free_ok(i));
        }
        assert forall|i: int| 0 <= i < new.going@.len() implies #[trigger] new.going_ok(i) by {
            assert(self.going_ok(i));
        }
        assert forall|p: int| 0 <= p < new.places() implies #[trigger] new.place_ok(p) by {
            assert(self.place_ok(p));
        }
        assert forall|a: int| #[trigger] new.address_ok(a) by {
            assert(self.address_ok(a));
        }
        assert forall|p: int| #[trigger] new.last_ok(p) by {
            assert(self.last_ok(p));
        }
        assert forall|r: int| 0 <= r < new.regions() implies #[trigger] new.region_ok(r) by {
            self.lemma_region_kept(new, r);
        }
        assert forall|p: int| new.leased(p) implies new.chunk_at(p) is Some by {
            assert(self.place_ok(p));
        }
    }

    /// The arena is as it was: what every call that refuses says.
    pub(super) proof fn lemma_still(self, new: Self)
        requires
            self.inv() && new == self,
        ensures
            new.same_frame(self) && new.stays(self),
    {
        reveal(ChunkArena::laid);
        reveal(ChunkArena::stays);
        assert forall|p: int| #[trigger] self.leased(p) implies self.chunk_at(p) is Some by {
            assert(self.place_ok(p));
        }
    }

    /// What the invariant says of lease `k` and of place `p`, one of its places: all that giving
    /// the place back reads of it.
    pub(super) proof fn lemma_place_held(self, k: int, p: int)
        requires
            self.inv() && self.leases@@.contains_key(k) && self.leases@@[k].places.contains(p)
                && self.leased(p),
        ensures
            self.lens() && self.lease_ok(k) && 0 <= p < self.places(),
            self.place_ok(p) && self.by_ok(p, k) && self.chunk@[p] != NONE && self.chunk_ok(
                self.chunk@[p] as int,
            ),
    {
        reveal(ChunkArena::laid);
        assert(self.lease_ok(k));
        assert(self.place_ok(p) && self.by_ok(p, k));
        assert(self.chunk_ok(self.chunk@[p] as int));
    }

    /// An arena that did not change keeps its frame and what its leases hold, for a reader outside
    /// this module.
    pub proof fn lemma_as_it_was(self)
        requires
            self.inv(),
        ensures
            self.same_frame(self) && self.stays(self),
    {
        self.lemma_still(self);
    }

    /// Region `r` lies among the places.
    pub(super) proof fn lemma_frame(self, r: int)
        requires
            self.inv() && 0 <= r < self.regions(),
        ensures
            0 <= self.first(r) && self.first(r) + self.region_places(r) <= self.places() < NONE,
            self.stays(self) && self.same_frame(self),
        decreases self.regions() - r,
    {
        self.lemma_still(self);
        reveal(ChunkArena::laid);
        assert(self.region_ok(r));
        if r + 1 < self.regions() {
            self.lemma_frame(r + 1);
        }
    }

    /// Two regions have no place in common.
    pub(super) proof fn lemma_regions_apart(self, r: int, s: int)
        requires
            self.inv() && 0 <= r < s < self.regions(),
        ensures
            self.first(r) + self.region_places(r) <= self.first(s),
        decreases s - r,
    {
        reveal(ChunkArena::laid);
        assert(self.region_ok(r));
        if r + 1 < s {
            self.lemma_regions_apart(r + 1, s);
        }
    }

    /// The chunk at a leased place of region `r` is that region's.
    pub(super) proof fn lemma_whose_chunk(self, r: int, p: int)
        requires
            self.inv() && 0 <= r < self.regions() && self.in_region(r, p) && 0 <= p < self.places()
                && self.holds@[p] > 0,
        ensures
            self.chunk@[p] != NONE && self.chunk@[p] < self.chunks()
                && self.owner@[self.chunk@[p] as int] == (ChunkOwner::Leased { region: r }),
    {
        reveal(ChunkArena::laid);
        assert(self.place_ok(p));
        let c = self.chunk@[p] as int;
        assert(self.chunk_ok(c));
        let q = self.owner@[c]->region;
        if q < r {
            self.lemma_regions_apart(q, r);
        } else if r < q {
            self.lemma_regions_apart(r, q);
        }
    }

    /// A chunk that has no place is mapped nowhere.
    pub(super) proof fn lemma_nowhere(self, c: int)
        requires
            self.inv() && 0 <= c < self.chunks() && self.home@[c] == NONE,
        ensures
            forall|a: int| #[trigger] self.mapped().at.contains_key(a) ==> self.mapped().at[a] != c,
    {
        reveal(ChunkArena::laid);
        assert forall|a: int| #[trigger]
            self.mapped().at.contains_key(a) implies self.mapped().at[a] != c by {
            assert(self.address_ok(a));
            assert(self.place_ok(self.whose@[a]));
        }
    }

    /// Place `p`, that no lease has, lost its chunk or got one, a free one; the driver did the
    /// same.
    pub(super) proof fn lemma_moved(self, new: Self, p: int)
        requires
            self.inv() && 0 <= p < self.places() && self.holds@[p] == 0,
            new == (ChunkArena {
                backing: new.backing,
                chunk: new.chunk,
                home: new.home,
                filled: new.filled,
                last: new.last,
                ..self
            }) && new.filled@.len() == self.filled@.len() && new.last@ is None,
            ({
                let a = self.addr@[p] as int;
                let c = if self.chunk@[p] == NONE {
                    new.chunk@[p]
                } else {
                    self.chunk@[p]
                };
                &&& c < self.chunks() && self.owner@[c as int] is Free
                &&& new.chunk@ == self.chunk@.update(
                    p,
                    if self.chunk@[p] == NONE {
                        c
                    } else {
                        NONE
                    },
                )
                &&& new.home@ == self.home@.update(
                    c as int,
                    if self.chunk@[p] == NONE {
                        p as u32
                    } else {
                        NONE
                    },
                )
                &&& self.chunk@[p] == NONE ==> self.home@[c as int] == NONE && new.mapped() == (
                MappedMemory { at: self.mapped().at.insert(a, c as int), ..self.mapped() })
                &&& self.chunk@[p] != NONE ==> new.mapped() == (MappedMemory {
                    at: self.mapped().at.remove(a),
                    ..self.mapped()
                })
            }),
        ensures
            new.inv() && new.same_frame(self),
            forall|q: int| #[trigger] self.leased(q) ==> new.chunk_at(q) == self.chunk_at(q),
    {
        new.lemma_accounting_same(self);
        reveal(ChunkArena::laid);
        let c = if self.chunk@[p] == NONE {
            new.chunk@[p]
        } else {
            self.chunk@[p]
        };
        assert(self.place_ok(p) && self.chunk_ok(c as int));
        assert forall|d: int| 0 <= d < new.chunks() implies #[trigger] new.chunk_ok(d) by {
            assert(self.chunk_ok(d));
            if d != c && self.home@[d] != NONE {
                assert(self.home@[d] != p);
            }
        }
        assert forall|j: int| 0 <= j < new.free@.len() implies #[trigger] new.free_ok(j) by {
            assert(self.free_ok(j));
        }
        assert forall|j: int| 0 <= j < new.going@.len() implies #[trigger] new.going_ok(j) by {
            assert(self.going_ok(j));
        }
        assert forall|q: int| 0 <= q < new.places() implies #[trigger] new.place_ok(q) by {
            assert(self.place_ok(q));
            if q != p {
                assert(self.addr@[q] != self.addr@[p]);
                if self.chunk@[q] != NONE {
                    assert(self.chunk@[q] != c);
                }
            }
        }
        assert forall|a: int| #[trigger] new.address_ok(a) by {
            assert(self.address_ok(a));
        }
        assert forall|p: int| #[trigger] new.last_ok(p) by {
            assert(self.last_ok(p));
        }
        assert forall|q: int, r: int| 0 <= q < r < new.places() implies places_apart(
            #[trigger] new.address(q),
            #[trigger] new.address(r),
            new.chunk_bytes(),
        ) by {
            assert(places_apart(self.address(q), self.address(r), self.chunk_bytes()));
        }
        assert forall|r: int| 0 <= r < new.regions() implies #[trigger] new.region_ok(r) by {
            self.lemma_region_kept(new, r);
        }
        assert forall|j: int| #[trigger] new.lease_ok(j) by {
            assert(self.lease_ok(j));
            if new.leases@@.contains_key(j) {
                assert forall|q: int| #[trigger]
                    new.leases@@[j].places.contains(q) implies new.in_region(
                    new.leases@@[j].region,
                    q,
                ) && 0 <= q < new.places() && new.by@[q].contains(j) by {
                    assert(self.in_region(self.leases@@[j].region, q));
                }
            }
        }
        assert forall|q: int, j: int| 0 <= q < new.places() implies #[trigger] new.by_ok(q, j) by {
            assert(self.by_ok(q, j));
        }
    }

    /// The invariant after lease `k` got place `p` ([`ChunkArena::count`]).
    pub(super) proof fn lemma_counted(self, new: Self, p: int, k: int, has: LeaseHolds)
        requires
            self.inv() && 0 <= p < self.places() && self.chunk@[p] != NONE && self.holds@[p]
                < u32::MAX,
            self.leases@@.contains_key(k) && has == (LeaseHolds {
                places: self.leases@@[k].places.insert(p),
                ..self.leases@@[k]
            }) && !self.leases@@[k].places.contains(p),
            self.in_region(has.region, p),
            new == (ChunkArena {
                free: new.free,
                spot: new.spot,
                regions: new.regions,
                owner: new.owner,
                holds: new.holds,
                by: new.by,
                leases: new.leases,
                own: new.own,
                back: new.back,
                reclaiming: new.reclaiming,
                promised: new.promised,
                ..self
            }) && new.accounted(),
            new.same_frame(self),
            new.leases@@ == self.leases@@.insert(k, has),
            new.holds@ == self.holds@.update(p, (self.holds@[p] + 1) as u32) && new.by@
                == self.by@.update(p, self.by@[p].insert(k)),
            self.holds@[p] > 0 ==> new.free@ == self.free@ && new.spot@ == self.spot@ && new.owner@
                == self.owner@,
            self.holds@[p] == 0 && self.spot@[self.chunk@[p] as int] == NONE ==> new.free@
                == self.free@ && new.spot@ == self.spot@ && new.owner@ == self.owner@.update(
                self.chunk@[p] as int,
                ChunkOwner::Leased { region: has.region },
            ),
            self.holds@[p] == 0 && self.spot@[self.chunk@[p] as int] != NONE ==> ({
                let c = self.chunk@[p] as int;
                let i = self.spot@[c] as int;
                let moved = self.free@.last();
                &&& new.free@ == self.free@.update(i, moved).drop_last()
                &&& new.spot@ == self.spot@.update(moved as int, i as u32).update(c, NONE)
                &&& new.owner@ == self.owner@.update(
                    moved as int,
                    ChunkOwner::Free { at: i },
                ).update(c, ChunkOwner::Leased { region: has.region })
            }),
        ensures
            new.inv() && new.stays(self),
            forall|q: int| #[trigger] self.leased(q) ==> new.leased(q),
            new.leased(p) && new.chunk_at(p) is Some,
    {
        self.lemma_few_free();
        reveal(ChunkArena::laid);
        reveal(ChunkArena::stays);
        let c = self.chunk@[p] as int;
        assert(self.place_ok(p));
        assert(self.chunk_ok(c));
        assert(self.lease_ok(k));
        assert(self.by_ok(p, k));
        if self.holds@[p] == 0 && self.spot@[c] != NONE {
            assert(self.owner@[c] is Free);
            assert(self.free_ok(self.free@.len() - 1));
            assert(self.free_ok(self.spot@[c] as int));
        }
        assert forall|d: int| 0 <= d < new.chunks() implies #[trigger] new.chunk_ok(d) by {
            assert(self.chunk_ok(d));
            if let ChunkOwner::Leased { region } = self.owner@[d] {
                assert(new.first(region) == self.first(region) && new.region_places(region)
                    == self.region_places(region));
            }
            if d == c && self.holds@[p] == 0 {
                assert(new.in_region(has.region, p));
            }
        }
        assert forall|j: int| 0 <= j < new.free@.len() implies #[trigger] new.free_ok(j) by {
            assert(self.free_ok(j));
            if self.holds@[p] == 0 && self.spot@[c] == NONE {
                assert(!(self.owner@[c] is Free));
                assert(self.free@[j] != c);
            }
        }
        assert forall|j: int| 0 <= j < new.going@.len() implies #[trigger] new.going_ok(j) by {
            assert(self.going_ok(j));
        }
        assert forall|q: int| 0 <= q < new.places() implies #[trigger] new.place_ok(q) by {
            assert(self.place_ok(q));
            if q != p && self.chunk@[q] != NONE {
                assert(self.chunk@[q] != c);
            }
        }
        assert forall|a: int| #[trigger] new.address_ok(a) by {
            assert(self.address_ok(a));
        }
        assert forall|p: int| #[trigger] new.last_ok(p) by {
            assert(self.last_ok(p));
        }
        assert forall|q: int, r: int| 0 <= q < r < new.places() implies places_apart(
            #[trigger] new.address(q),
            #[trigger] new.address(r),
            new.chunk_bytes(),
        ) by {
            assert(places_apart(self.address(q), self.address(r), self.chunk_bytes()));
        }
        assert forall|r: int| 0 <= r < new.regions() implies #[trigger] new.region_ok(r) by {
            assert forall|q: int|
                #![trigger new.first(q)]
                #![trigger new.region_places(q)]
                #![trigger new.base(q)]
                0 <= q < self.regions() implies new.first(q) == self.first(q) && new.region_places(
                q,
            ) == self.region_places(q) && new.base(q) == self.base(q) by {}
            self.lemma_region_kept(new, r);
        }
        assert forall|j: int| #[trigger] new.lease_ok(j) by {
            assert(self.lease_ok(j));
            if new.leases@@.contains_key(j) {
                let r = new.leases@@[j].region;
                assert(new.first(r) == self.first(r) && new.region_places(r) == self.region_places(
                    r,
                ));
                assert forall|q: int| #[trigger]
                    new.leases@@[j].places.contains(q) implies new.in_region(r, q) && 0 <= q
                    < new.places() && new.by@[q].contains(j) by {
                    if j != k || q != p {
                        assert(self.leases@@[j].places.contains(q));
                        assert(self.in_region(r, q));
                    }
                }
            }
        }
        assert forall|q: int, j: int| 0 <= q < new.places() implies #[trigger] new.by_ok(q, j) by {
            assert(self.by_ok(q, j));
        }
        assert forall|q: int| #[trigger] self.leased(q) && new.leased(q) implies new.chunk_at(q)
            == self.chunk_at(q) && new.chunk_at(q) is Some && (self.bare(q) || new.filled(q)
            == self.filled(q)) by {
            assert(self.place_ok(q));
        }
    }

    /// The invariant after lease `k` gave up place `p` ([`ChunkArena::drop_last`]).
    pub(super) proof fn lemma_dropped(self, new: Self, p: int, k: int, has: LeaseHolds)
        requires
            self.inv() && 0 <= p < self.places(),
            self.leases@@.contains_key(k) && has == (LeaseHolds {
                places: self.leases@@[k].places.remove(p),
                ..self.leases@@[k]
            }) && self.leases@@[k].places.contains(p),
            new == (ChunkArena {
                free: new.free,
                spot: new.spot,
                going: new.going,
                until: new.until,
                regions: new.regions,
                owner: new.owner,
                holds: new.holds,
                by: new.by,
                leases: new.leases,
                own: new.own,
                back: new.back,
                reclaiming: new.reclaiming,
                promised: new.promised,
                ..self
            }) && new.accounted(),
            new.same_frame(self),
            new.leases@@ == self.leases@@.insert(k, has),
            self.holds@[p] > 0 && new.holds@ == self.holds@.update(p, (self.holds@[p] - 1) as u32)
                && new.by@ == self.by@.update(p, self.by@[p].remove(k)),
            self.holds@[p] > 1 ==> new.free@ == self.free@ && new.spot@ == self.spot@ && new.owner@
                == self.owner@ && new.going@ == self.going@ && new.until@ == self.until@,
            self.holds@[p] == 1 && self.launched == self.done ==> ({
                let c = self.chunk@[p] as int;
                &&& new.going@ == self.going@ && new.until@ == self.until@ && new.free@
                    == self.free@.push(c as u32) && new.spot@ == self.spot@.update(
                    c,
                    self.free@.len() as u32,
                )
                &&& new.owner@ == self.owner@.update(
                    c,
                    ChunkOwner::Free { at: self.free@.len() as int },
                )
            }),
            self.holds@[p] == 1 && self.launched != self.done ==> ({
                let c = self.chunk@[p] as int;
                &&& new.free@ == self.free@ && new.spot@ == self.spot@ && new.going@
                    == self.going@.push((c as u32, self.launched)) && new.until@
                    == self.until@.update(c, self.launched)
                &&& new.owner@ == self.owner@.update(
                    c,
                    ChunkOwner::Reclaiming { until: self.launched as nat },
                )
            }),
        ensures
            new.inv() && new.stays(self),
            forall|q: int| #[trigger] new.leased(q) ==> self.leased(q),
            forall|q: int| #[trigger]
                self.leased(q) && !self.leases@@[k].places.contains(q) ==> new.leased(q),
    {
        self.lemma_few_free();
        reveal(ChunkArena::laid);
        reveal(ChunkArena::stays);
        let c = self.chunk@[p] as int;
        assert(self.lease_ok(k));
        assert(self.by@[p].contains(k));
        assert(self.place_ok(p));
        assert(self.chunk_ok(c));
        assert forall|d: int| 0 <= d < new.chunks() implies #[trigger] new.chunk_ok(d) by {
            assert(self.chunk_ok(d));
            if let ChunkOwner::Leased { region } = self.owner@[d] {
                assert(new.first(region) == self.first(region) && new.region_places(region)
                    == self.region_places(region));
            }
        }
        assert forall|j: int| 0 <= j < new.free@.len() implies #[trigger] new.free_ok(j) by {
            if j < self.free@.len() {
                assert(self.free_ok(j));
            }
        }
        assert forall|j: int| 0 <= j < new.going@.len() implies #[trigger] new.going_ok(j) by {
            if j < self.going@.len() {
                assert(self.going_ok(j));
            }
        }
        assert forall|q: int| 0 <= q < new.places() implies #[trigger] new.place_ok(q) by {
            assert(self.place_ok(q));
            if q != p && self.chunk@[q] != NONE {
                assert(self.chunk@[q] != c);
            }
        }
        assert forall|a: int| #[trigger] new.address_ok(a) by {
            assert(self.address_ok(a));
        }
        assert forall|p: int| #[trigger] new.last_ok(p) by {
            assert(self.last_ok(p));
        }
        assert forall|q: int, r: int| 0 <= q < r < new.places() implies places_apart(
            #[trigger] new.address(q),
            #[trigger] new.address(r),
            new.chunk_bytes(),
        ) by {
            assert(places_apart(self.address(q), self.address(r), self.chunk_bytes()));
        }
        assert forall|r: int| 0 <= r < new.regions() implies #[trigger] new.region_ok(r) by {
            assert forall|q: int|
                #![trigger new.first(q)]
                #![trigger new.region_places(q)]
                #![trigger new.base(q)]
                0 <= q < self.regions() implies new.first(q) == self.first(q) && new.region_places(
                q,
            ) == self.region_places(q) && new.base(q) == self.base(q) by {}
            self.lemma_region_kept(new, r);
        }
        assert forall|j: int| #[trigger] new.lease_ok(j) by {
            assert(self.lease_ok(j));
            if new.leases@@.contains_key(j) {
                let r = new.leases@@[j].region;
                assert(new.first(r) == self.first(r) && new.region_places(r) == self.region_places(
                    r,
                ));
                assert forall|q: int| #[trigger]
                    new.leases@@[j].places.contains(q) implies new.in_region(r, q) && 0 <= q
                    < new.places() && new.by@[q].contains(j) by {
                    assert(self.leases@@[j].places.contains(q));
                    assert(self.in_region(r, q));
                }
            }
        }
        assert forall|q: int, j: int| 0 <= q < new.places() implies #[trigger] new.by_ok(q, j) by {
            assert(self.by_ok(q, j));
        }
        assert forall|q: int| #[trigger] new.leased(q) implies self.leased(q) by {}
        assert forall|q: int| #[trigger] self.leased(q) && new.leased(q) implies new.chunk_at(q)
            == self.chunk_at(q) && new.chunk_at(q) is Some && (self.bare(q) || new.filled(q)
            == self.filled(q)) by {
            assert(self.place_ok(q));
        }
    }

    /// What holds of an arena against an earlier one, held through one between the two in which
    /// everything leased was still leased.
    pub(super) proof fn lemma_after(self, mid: Self, was: Self)
        requires
            self.same_frame(mid) && mid.same_frame(was) && self.stays(mid) && mid.stays(was),
            forall|p: int| #[trigger] was.leased(p) ==> mid.leased(p),
        ensures
            self.same_frame(was) && self.stays(was),
    {
        self.lemma_frames(mid, was);
        reveal(ChunkArena::stays);
        assert forall|p: int| #[trigger] was.leased(p) && self.leased(p) implies self.chunk_at(p)
            == was.chunk_at(p) && self.chunk_at(p) is Some && (was.bare(p) || self.filled(p)
            == was.filled(p)) by {
            assert(mid.leased(p) && self.chunk_at(p) == mid.chunk_at(p));
        }
    }

    /// The clock moved, and each chunk is still in its place.
    pub(super) proof fn lemma_clock(self, was: Self)
        requires
            was.inv(),
            self == (ChunkArena {
                launched: self.launched,
                done: self.done,
                used: self.used,
                touched: self.touched,
                filled: self.filled,
                last: self.last,
                ..was
            }) && self.touched@.len() == was.touched@.len() && self.filled@.len()
                == was.filled@.len(),
            forall|p: int|
                0 <= p < was.filled@.len() ==> was.filled@[p] is None || #[trigger] self.filled@[p]
                    == was.filled@[p],
            self.used@.len() == was.used@.len() && self.done <= self.launched,
            self.launched >= was.launched,
            forall|c: int| 0 <= c < self.chunks() ==> #[trigger] self.chunk_ok(c),
            forall|p: int| 0 <= p < self.places() ==> #[trigger] self.place_ok(p),
            forall|p: int| #[trigger] self.last_ok(p),
        ensures
            self.inv() && self.same_frame(was) && self.stays(was),
            forall|p: int| #[trigger] was.leased(p) ==> self.leased(p),
    {
        self.lemma_accounting_same(was);
        reveal(ChunkArena::laid);
        reveal(ChunkArena::stays);
        assert forall|j: int| 0 <= j < self.free@.len() implies #[trigger] self.free_ok(j) by {
            assert(was.free_ok(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(j) by {
            assert(was.going_ok(j));
        }
        assert forall|a: int| #[trigger] self.address_ok(a) by {
            assert(was.address_ok(a));
        }
        assert forall|q: int, r: int| 0 <= q < r < self.places() implies places_apart(
            #[trigger] self.address(q),
            #[trigger] self.address(r),
            self.chunk_bytes(),
        ) by {
            assert(places_apart(was.address(q), was.address(r), was.chunk_bytes()));
        }
        assert forall|r: int| 0 <= r < self.regions() implies #[trigger] self.region_ok(r) by {
            was.lemma_region_kept(self, r);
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
        assert forall|p: int| #[trigger] was.leased(p) implies self.chunk_at(p) is Some by {
            assert(was.place_ok(p));
        }
    }

    /// A region is where it was.
    pub(super) proof fn lemma_region_kept(self, new: Self, r: int)
        requires
            self.region_ok(r) && 0 <= r < self.regions() && new.regions() == self.regions()
                && new.places() == self.places() && new.chunk_bytes() == self.chunk_bytes(),
            new.addr@ == self.addr@,
            forall|q: int|
                #![trigger new.first(q)]
                #![trigger new.region_places(q)]
                #![trigger new.base(q)]
                0 <= q < self.regions() ==> new.first(q) == self.first(q) && new.region_places(q)
                    == self.region_places(q) && new.base(q) == self.base(q),
        ensures
            new.region_ok(r),
    {
        assert(new.first(r) == self.first(r) && new.region_places(r) == self.region_places(r)
            && new.base(r) == self.base(r));
        if r + 1 < self.regions() {
            assert(new.first(r + 1) == self.first(r + 1));
        }
        assert forall|p: int| new.in_region(r, p) implies #[trigger] new.address(p) == place_at(
            new.base(r),
            p - new.first(r),
            new.chunk_bytes(),
        ) by {
            assert(self.in_region(r, p) && self.address(p) == new.address(p));
        }
    }

    /// The bytes of a place end at an address.
    pub(super) proof fn lemma_address_fits(self, p: int)
        requires
            self.inv() && 0 <= p < self.places(),
        ensures
            self.addr@[p] + self.bytes <= u64::MAX,
    {
        reveal(ChunkArena::laid);
        assert(self.place_ok(p));
    }

    /// What fitted a launch still does once the launch went out: the places and what was filled are
    /// as they were.
    pub(super) proof fn lemma_fit_kept(
        self,
        was: Self,
        places: Set<int>,
        queue: u32,
        stored: ISet<int>,
    )
        requires
            was.fit(places, queue, stored) && self.same_frame(was) && self.filled@ == was.filled@
                && self.done() == was.done(),
            was.inv() && forall|p: int| #[trigger] places.contains(p) ==> was.leased(p),
            self.last@ matches Some(l) && l.queue == queue && l.touched == places && l.stored
                == stored,
        ensures
            forall|some: Set<int>| some.subset_of(places) ==> #[trigger] self.fills(some, queue),
    {
        reveal(ChunkArena::fit);
        assert forall|some: Set<int>| some.subset_of(places) implies #[trigger] self.fills(
            some,
            queue,
        ) by {
            assert forall|p: int| #[trigger] some.contains(p) implies self.usable(p, queue)
                || self.bare(p) && forall|a: int|
                self.address(p) <= a < self.address(p) + self.chunk_bytes()
                    ==> #[trigger] stored.contains(a) by {
                assert(places.contains(p) && was.leased(p));
                assert(self.address(p) == was.address(p));
            }
        }
    }

    /// The places of a lease were marked as filled, and nothing else changed.
    pub(super) proof fn lemma_marked(self, was: Self, places: Seq<u32>, all: Set<int>, queue: u32)
        requires
            all == places.map_values(|p: u32| p as int).to_set(),
            was.inv() && self == (ChunkArena { filled: self.filled, ..was }) && self.filled@.len()
                == was.filled@.len(),
            forall|k: int|
                0 <= k < places.len() ==> (#[trigger] places[k]) < was.filled@.len()
                    && self.filled@[places[k] as int] is Some,
            forall|p: int|
                0 <= p < was.filled@.len() ==> #[trigger] self.filled@[p] == was.filled@[p]
                    || was.filled@[p] is None && self.filled@[p] == Some(
                    Filled { launch_id: was.launched, queue },
                ),
            was.fills(all, queue) && forall|p: int| #[trigger] all.contains(p) ==> was.leased(p),
        ensures
            self.inv() && self.same_frame(was) && self.stays(was),
            forall|p: int| #[trigger] was.leased(p) ==> self.leased(p),
            forall|p: int| #[trigger] all.contains(p) ==> self.usable(p, queue),
            forall|some: Set<int>| #[trigger] was.fills(some, queue) ==> self.fills(some, queue),
    {
        reveal(ChunkArena::fit);
        reveal(ChunkArena::laid);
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
        lemma_place_of(places, all);
        assert forall|p: int| #[trigger] all.contains(p) implies self.usable(p, queue) by {
            let k = choose|k: int| 0 <= k < places.len() && #[trigger] places[k] == p;
            assert(was.usable(p, queue) || was.bare(p));
            assert(self.filled@[p] is Some);
        }
        assert forall|some: Set<int>| #[trigger] was.fills(some, queue) implies self.fills(
            some,
            queue,
        ) by {
            let stored = was.last@->0.stored;
            assert forall|p: int| #[trigger] some.contains(p) implies self.usable(p, queue)
                || self.bare(p) && forall|a: int|
                self.address(p) <= a < self.address(p) + self.chunk_bytes()
                    ==> #[trigger] stored.contains(a) by {
                assert(was.last_ok(p) && (was.usable(p, queue) || was.bare(p)));
                assert(self.filled@[p] == was.filled@[p] || self.filled@[p] == Some(
                    Filled { launch_id: was.launched, queue },
                ));
                assert(self.address(p) == was.address(p));
            }
        }
    }
}

} // verus!
