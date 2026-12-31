//! **Whose each chunk of mapped device memory is** ([`ChunkArena`]). Several strategies, one for
//! each kind of state, take chunks from one pool. Each has a **region**: a range of addresses of
//! its own, longer than what it may hold at one time.
//!
//! What it gives, since each chunk has one owner ([`ChunkOwner`]):
//! 1. **No aliasing**: a chunk stands at one place at the most, so two addresses never lead to one
//!    byte (`ChunkArena::lemma_no_alias`).
//! 2. **No unmapped access**: under each place that a lease holds stands a chunk, and it is the
//!    same one until the lease ends (`ChunkArena::stays`). A launch may touch leased places alone
//!    ([`ChunkArena::launch`]).
//! 3. **No old bytes**: a place that a chunk came to is touched by nobody before a launch stored
//!    all of it ([`ChunkArena::launch`]), so nothing reads what another request left there. That
//!    launch stores the bytes of neighbours in the chunk too, so none of theirs may run beside it
//!    on another queue (`ChunkArena::usable`).
//! 4. **No race between strategies**: a chunk that was let go is unmapped, and goes to another
//!    place, only once every launch that touched it is over. A copy to or from the host is a launch
//!    like any other, on whatever queue.
//!
//! A chunk that is free stays where it is until somebody lacks one, so a strategy that lets go and
//! takes again calls the driver for nothing. It may take its own place back at any time; that the
//! old bytes and the new ones there do not race is its own to say ([`super::store::ItemStore`]
//! does).
#[cfg(verus_keep_ghost)]
use super::backing::{place_at, places_apart, MappedMemory};
use super::backing::MemoryBacking;
pub use super::refused::{LeaseRefused, Readiness, RegionRefused};
use std::collections::VecDeque;
use vstd::prelude::*;
use vstd::resource::map::{GhostMapAuth, GhostPointsTo};
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

pub use owner::ChunkOwner;

mod kept;
mod leases;
mod launches;
mod chunk_accounting;

#[cfg(verus_keep_ghost)]
use kept::{lemma_steps, lemma_zero_steps};

mod owner {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Whose a chunk is.
pub ghost enum ChunkOwner {
    /// It is nobody's, and no launch in flight touches it.
    Free {
        /// Its place among the free ones.
        at: int,
    },
    /// Let go, and a launch may still touch it.
    Reclaiming {
        /// The last launch that may touch it.
        until: nat,
    },
    /// A region's: somebody holds a lease of its place.
    Leased {
        /// The region.
        region: int,
    },
}

} // verus!
}

verus! {

/// No chunk, or no place.
const NONE: u32 = u32::MAX;

/// What a lease holds, for the proof: places of one region.
pub ghost struct LeaseHolds {
    /// The region.
    pub region: int,
    /// The numbers of the places in all regions.
    pub places: Set<int>,
    /// The number of the region's first place.
    pub first: int,
    /// The bytes of a place.
    pub chunk_bytes: nat,
}

/// **The right to touch some places of one region**: a chunk stands at each of them until the lease
/// goes back ([`ChunkArena::release`]). There is no copy of it. One that is dropped keeps its
/// chunks for as long as the arena is there.
pub struct Lease {
    region: u32,
    /// The places, each once, the lowest first, numbered in all regions.
    places: Vec<u32>,
    key: Tracked<GhostPointsTo<int, LeaseHolds>>,
}

impl Lease {
    /// The arena that gave it.
    pub closed spec fn arena(self) -> Loc {
        self.key@.id()
    }

    /// Its number in the arena.
    pub closed spec fn key(self) -> int {
        self.key@.key()
    }

    /// What it holds.
    pub closed spec fn holds(self) -> LeaseHolds {
        self.key@.value()
    }

    #[verifier::type_invariant]
    spec fn right(self) -> bool {
        &&& self.key@.value().region == self.region && self.key@.value().places
            == self.places@.map_values(|p: u32| p as int).to_set()
        &&& forall|i: int, j: int|
            0 <= i < j < self.places@.len() ==> self.places@[i] < self.places@[j]
    }

    /// The region.
    pub fn region(&self) -> (r: u32)
        ensures
            r == self.holds().region,
    {
        proof {
            use_type_invariant(self);
        }
        self.region
    }

    /// How many places it has.
    pub fn len(&self) -> (n: usize) {
        self.places.len()
    }

    /// It has no place.
    pub fn is_empty(&self) -> (b: bool) {
        self.places.is_empty()
    }
}

/// The launch that filled a place, and the queue that it went on. Two launches of one queue run one
/// after the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Filled {
    /// The launch.
    pub launch_id: u64,
    /// The queue.
    pub queue: u32,
}

/// What the last launch did, for the proof.
#[allow(dead_code, reason = "the ghost fields are read by specifications alone")]
ghost struct LastLaunch {
    queue: u32,
    /// The places that it touches.
    touched: Set<int>,
    /// The addresses whose bytes it stores before it reads any.
    stored: ISet<int>,
}

/// A region: its places have the numbers `first` to `first + places`.
#[derive(Clone, Copy)]
struct Region {
    first: u32,
    places: u32,
    /// The address of the first one.
    base: u64,
    /// How many chunks it may hold.
    cap: u32,
    /// How many it is sure of: others leave as many as it lacks of them.
    floor: u32,
    /// How many it holds.
    held: u32,
}

/// The chunks of one device, or of several that hold the same.
#[allow(dead_code, reason = "the ghost fields are read by specifications alone")]
pub struct ChunkArena<B: MemoryBacking> {
    backing: B,
    /// The bytes of a chunk.
    bytes: u64,
    /// The free chunks, in no order.
    free: Vec<u32>,
    /// Let go, each with the last launch that may touch it, in the order of those. One that its
    /// region took back stays in here, and counts for nothing.
    going: VecDeque<(u32, u64)>,
    /// The last launch that may touch each chunk that was let go. Of another one it says nothing.
    until: Vec<u64>,
    /// Where each chunk stands in `free`; [`NONE`] if it is not free.
    spot: Vec<u32>,
    /// The place of each chunk; [`NONE`] if it stands nowhere.
    home: Vec<u32>,
    /// The address of each place.
    addr: Vec<u64>,
    /// The chunk at each place; [`NONE`] if none is.
    chunk: Vec<u32>,
    /// How many leases have each place.
    holds: Vec<u32>,
    /// The launch that stored all of the place since its chunk came, and its queue. `None`: none
    /// did, and what lies there may be another request's.
    filled: Vec<Option<Filled>>,
    regions: Vec<Region>,
    /// The last launch, and the last one that is over with all before it.
    launched: u64,
    done: u64,
    /// How many chunks were let go, are nobody's, and wait for a launch.
    reclaiming: u64,
    /// How many chunks all regions together lack of their floors.
    promised: u64,
    /// The last launch, until a chunk is mapped.
    last: Ghost<Option<LastLaunch>>,
    owner: Ghost<Seq<ChunkOwner>>,
    /// The chunks of each region.
    own: Ghost<Seq<Set<int>>>,
    /// The chunks that wait.
    back: Ghost<Set<int>>,
    /// The last launch that touched each chunk.
    used: Ghost<Seq<nat>>,
    /// The last launch that touched each place, whatever chunk stood there.
    touched: Ghost<Seq<nat>>,
    /// The leases that have each place, by their numbers.
    by: Ghost<Seq<Set<int>>>,
    /// The place at each address that was reserved.
    whose: Ghost<Map<int, int>>,
    /// The number of the next lease.
    next: Ghost<int>,
    leases: Tracked<GhostMapAuth<int, LeaseHolds>>,
}

/// Bytes `from` to `to` of a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// The first byte.
    pub from: u64,
    /// The byte after the last one.
    pub to: u64,
}

/// Each byte of the spans lies in one of the places. The first place of the region is `first`.
#[verifier::opaque]
pub open spec fn covers(places: Set<int>, spans: Seq<Span>, first: int, bytes: nat) -> bool {
    forall|k: int, b: int|
        0 <= k < spans.len() && (#[trigger] spans[k]).from <= b < spans[k].to ==> places.contains(
            first + #[trigger] (b / bytes as int),
        )
}

/// What region `r` lacks of what it was promised.
spec fn short(r: Region) -> int {
    if r.held < r.floor {
        r.floor - r.held
    } else {
        0
    }
}

/// What all regions lack.
spec fn unmet(rs: Seq<Region>) -> int
    decreases rs.len(),
{
    if rs.len() == 0 {
        0
    } else {
        unmet(rs.drop_last()) + short(rs.last())
    }
}

/// `from` to `to` is one of `ranges`.
#[verifier::opaque]
pub open spec fn has_range(ranges: Seq<(u64, u64)>, from: int, to: int) -> bool {
    exists|i: int| 0 <= i < ranges.len() && (#[trigger] ranges[i]).0 == from && ranges[i].1 == to
}

/// The addresses in `ranges`, from and to.
#[verifier::opaque]
pub open spec fn bytes_of(ranges: Seq<(u64, u64)>) -> ISet<int> {
    ISet::new(
        |a: int|
            exists|i: int| 0 <= i < ranges.len() && (#[trigger] ranges[i]).0 <= a < ranges[i].1,
    )
}

/// A set that has something is not empty.
pub(super) proof fn lemma_has(s: Set<int>, k: int)
    requires
        s.contains(k),
    ensures
        s.len() > 0,
{
    if s.len() == 0 {
        s.lemma_len0_is_empty();
    }
}

impl<B: MemoryBacking> ChunkArena<B> {
    // ---------------------------------------------------------------- What one reads of it
    /// Which arena it is.
    pub closed spec fn id(self) -> Loc {
        self.leases@.id()
    }

    /// The bytes of a chunk.
    pub closed spec fn chunk_bytes(self) -> nat {
        self.bytes as nat
    }

    /// How many chunks there are.
    pub closed spec fn chunks(self) -> nat {
        self.home@.len()
    }

    /// How many places all regions have.
    pub closed spec fn places(self) -> nat {
        self.chunk@.len()
    }

    /// How many regions there are.
    pub closed spec fn regions(self) -> nat {
        self.regions@.len()
    }

    /// The number of the first place of region `r`.
    pub closed spec fn first(self, r: int) -> int {
        self.regions@[r].first as int
    }

    /// How many places region `r` has.
    pub closed spec fn region_places(self, r: int) -> int {
        self.regions@[r].places as int
    }

    /// Place `p` is one of region `r`.
    // verus-lint: allow(no-new-open-spec): two bounds, by which a lease's places are read
    pub open spec fn in_region(self, r: int, p: int) -> bool {
        self.first(r) <= p < self.first(r) + self.region_places(r)
    }

    /// The address of place `p`.
    pub closed spec fn address(self, p: int) -> int {
        self.addr@[p] as int
    }

    /// The chunk that stands at place `p`.
    pub closed spec fn chunk_at(self, p: int) -> Option<int> {
        if self.chunk@[p] == NONE {
            None
        } else {
            Some(self.chunk@[p] as int)
        }
    }

    /// Whose chunk `c` is.
    pub closed spec fn owner(self, c: int) -> ChunkOwner {
        self.owner@[c]
    }

    /// The last launch that touched chunk `c`.
    pub closed spec fn used(self, c: int) -> nat {
        self.used@[c]
    }

    /// A lease has place `p`.
    pub closed spec fn leased(self, p: int) -> bool {
        0 <= p < self.places() && self.holds@[p] > 0
    }

    /// The launch that stored all of place `p` since its chunk came.
    pub closed spec fn filled(self, p: int) -> Option<Filled> {
        self.filled@[p]
    }

    /// A chunk came to place `p`, and no launch has stored all of it since.
    // verus-lint: allow(no-new-open-spec): the absence of a launch
    pub open spec fn bare(self, p: int) -> bool {
        self.filled(p) is None
    }

    /// **A launch on queue `queue` may use place `p`**: it was filled since its chunk came, and
    /// that launch is over or stands before this one on the same queue. On another queue it could
    /// still store the whole place, a neighbour's bytes too.
    // verus-lint: allow(no-new-open-spec): what a launch asks of the places that it touches
    pub open spec fn usable(self, p: int, queue: u32) -> bool {
        self.filled(p) matches Some(f) && (f.launch_id <= self.done() || f.queue == queue)
    }

    /// **What a launch on queue `queue` that stores the bytes at the addresses `stored` owes the
    /// places `places`**: each may be used there, or a chunk came new to it and the launch stores
    /// every byte of it.
    #[verifier::opaque]
    pub open spec fn fit(self, places: Set<int>, queue: u32, stored: ISet<int>) -> bool {
        forall|p: int| #[trigger]
            places.contains(p) ==> self.usable(p, queue) || self.bare(p) && forall|a: int|
                self.address(p) <= a < self.address(p) + self.chunk_bytes()
                    ==> #[trigger] stored.contains(a)
    }

    /// **The last launch filled the places `places`**: it stored every byte of each that is bare,
    /// the others may be used on its queue, and no chunk was mapped since.
    pub closed spec fn fills(self, places: Set<int>, queue: u32) -> bool {
        self.last@ matches Some(l) && l.queue == queue && places.subset_of(l.touched) && self.fit(
            places,
            queue,
            l.stored,
        )
    }

    /// What the lease of number `k` holds; `None`: there is none now.
    pub closed spec fn granted(self, k: int) -> Option<LeaseHolds> {
        if self.leases@@.contains_key(k) {
            Some(self.leases@@[k])
        } else {
            None
        }
    }

    /// **Every lease but that of number `but` holds what it held**: what each call keeps for those
    /// who were no part of it.
    pub closed spec fn grants_kept(self, was: Self, but: int) -> bool {
        forall|k: int|
            #![trigger was.granted(k)]
            was.granted(k) is Some && k != but ==> self.granted(k) == was.granted(k)
    }

    /// Any lease `k` but that of number `but` holds what it held.
    pub proof fn lemma_grant_kept(self, was: Self, but: int, k: int)
        requires
            self.grants_kept(was, but) && k != but && was.granted(k) is Some,
        ensures
            self.granted(k) == was.granted(k),
    {
    }

    /// The last launch.
    pub closed spec fn launched(self) -> nat {
        self.launched as nat
    }

    /// Every launch up to it is over.
    pub closed spec fn done(self) -> nat {
        self.done as nat
    }

    /// How many chunks are free.
    pub closed spec fn free(self) -> nat {
        self.free@.len()
    }

    /// The address of the first byte of region `r`.
    pub closed spec fn base(self, r: int) -> int {
        self.regions@[r].base as int
    }

    /// How many more are free once the launches in flight are over.
    pub closed spec fn reclaiming(self) -> nat {
        self.reclaiming as nat
    }

    /// How many chunks region `r` holds.
    pub closed spec fn held(self, r: int) -> nat {
        self.regions@[r].held as nat
    }

    /// How many it may hold.
    pub closed spec fn cap(self, r: int) -> nat {
        self.regions@[r].cap as nat
    }

    /// How many it is sure of.
    pub closed spec fn floor(self, r: int) -> nat {
        self.regions@[r].floor as nat
    }

    /// What the driver has mapped.
    pub closed spec fn mapped(self) -> MappedMemory {
        self.backing.mapped()
    }

    /// The regions and the clock are those of `was`, and so are the arena and the size of a chunk.
    pub closed spec fn same_frame(self, was: Self) -> bool {
        &&& self.id() == was.id() && self.chunk_bytes() == was.chunk_bytes() && self.chunks()
            == was.chunks() && self.places() == was.places() && self.regions() == was.regions()
        &&& forall|r: int|
            #![trigger self.first(r)]
            #![trigger self.region_places(r)]
            0 <= r < self.regions() ==> self.first(r) == was.first(r) && self.region_places(r)
                == was.region_places(r)
        &&& forall|r: int| 0 <= r < self.regions() ==> #[trigger] self.base(r) == was.base(r)
        &&& forall|p: int| 0 <= p < self.places() ==> #[trigger] self.address(p) == was.address(p)
    }

    /// The frame of an earlier arena is the frame of this one, if one between the two has it.
    pub proof fn lemma_frames(self, mid: Self, was: Self)
        requires
            self.same_frame(mid) && mid.same_frame(was),
        ensures
            self.same_frame(was),
    {
        assert forall|r: int|
            #![trigger self.first(r)]
            #![trigger self.region_places(r)]
            0 <= r < self.regions() implies self.first(r) == was.first(r) && self.region_places(r)
            == was.region_places(r) by {
            assert(mid.first(r) == was.first(r) && mid.region_places(r) == was.region_places(r));
        }
        assert forall|r: int| 0 <= r < self.regions() implies #[trigger] self.base(r) == was.base(
            r,
        ) by {
            assert(mid.base(r) == was.base(r));
        }
        assert forall|p: int| 0 <= p < self.places() implies #[trigger] self.address(p)
            == was.address(p) by {
            assert(mid.address(p) == was.address(p));
        }
    }

    /// What the frame keeps.
    pub proof fn lemma_frame_says(self, was: Self)
        requires
            self.same_frame(was),
        ensures
            self.id() == was.id() && self.chunk_bytes() == was.chunk_bytes() && self.chunks()
                == was.chunks() && self.places() == was.places() && self.regions() == was.regions(),
            forall|r: int|
                #![trigger self.first(r)]
                #![trigger self.region_places(r)]
                #![trigger self.base(r)]
                0 <= r < self.regions() ==> self.first(r) == was.first(r) && self.region_places(r)
                    == was.region_places(r) && self.base(r) == was.base(r),
    {
    }

    /// **What a lease holds stays**: at each place that is leased before and after, the same chunk
    /// stands, and a place that was filled stays filled.
    #[verifier::opaque]
    pub open spec fn stays(self, was: Self) -> bool {
        forall|p: int| #[trigger]
            was.leased(p) && self.leased(p) ==> self.chunk_at(p) == was.chunk_at(p)
                && self.chunk_at(p) is Some && (was.bare(p) || self.filled(p) == was.filled(p))
    }

    // ---------------------------------------------------------------- The invariant
    /// Chunk `c` stands where its owner says, and where `home` says.
    spec fn chunk_ok(self, c: int) -> bool {
        &&& self.home@[c] != NONE ==> self.home@[c] < self.places()
            && self.chunk@[self.home@[c] as int] == c
        &&& self.used@[c] <= self.launched
        &&& match self.owner@[c] {
            ChunkOwner::Free { at } => 0 <= at < self.free@.len() && self.free@[at] == c
                && self.spot@[c] == at && self.used@[c] <= self.done,
            ChunkOwner::Reclaiming { until } => self.spot@[c] == NONE && self.home@[c] != NONE
                && self.used@[c] <= until <= self.launched && self.until@[c] == until,
            ChunkOwner::Leased { region } => self.spot@[c] == NONE && self.home@[c] != NONE && 0
                <= region < self.regions() && self.in_region(region, self.home@[c] as int),
        }
    }

    spec fn free_ok(self, i: int) -> bool {
        self.free@[i] < self.chunks() && self.owner@[self.free@[i] as int] == (ChunkOwner::Free {
            at: i,
        })
    }

    spec fn going_ok(self, i: int) -> bool {
        self.going@[i].0 < self.chunks()
    }

    /// Place `p` has the chunk that the driver has mapped there, and is held by as many leases as
    /// it counts.
    spec fn place_ok(self, p: int) -> bool {
        &&& self.chunk@[p] != NONE ==> self.chunk@[p] < self.chunks()
            && self.home@[self.chunk@[p] as int] == p
        &&& self.holds@[p] == self.by@[p].len()
        &&& self.touched@[p] <= self.done || self.chunk@[p] != NONE && self.touched@[p]
            <= self.used@[self.chunk@[p] as int]
        &&& self.holds@[p] > 0 <==> self.chunk@[p] != NONE
            && self.owner@[self.chunk@[p] as int] is Leased
        &&& self.addr@[p] + self.bytes <= u64::MAX
        &&& self.whose@.contains_key(self.addr@[p] as int) && self.whose@[self.addr@[p] as int] == p
        &&& self.mapped().places.contains(self.addr@[p] as int)
        &&& self.mapped().at.contains_key(self.addr@[p] as int) <==> self.chunk@[p] != NONE
        &&& self.chunk@[p] != NONE ==> self.mapped().at[self.addr@[p] as int] == self.chunk@[p]
    }

    /// Nothing is mapped or reserved but at the places.
    spec fn address_ok(self, a: int) -> bool {
        &&& self.mapped().at.contains_key(a) ==> self.mapped().places.contains(a)
        &&& self.mapped().places.contains(a) ==> self.whose@.contains_key(a) && 0 <= self.whose@[a]
            < self.places() && self.addr@[self.whose@[a]] == a
    }

    /// At each place that the last launch touched stands the chunk that it touched there.
    spec fn last_ok(self, p: int) -> bool {
        self.last@ matches Some(l) ==> l.touched.contains(p) ==> 0 <= p < self.places()
            && self.chunk@[p] != NONE && self.used@[self.chunk@[p] as int] == self.launched
    }

    /// The regions lie one after the other, and so do the places of each.
    spec fn region_ok(self, r: int) -> bool {
        &&& self.first(r) + self.region_places(r) <= (if r + 1 < self.regions() {
            self.first(r + 1)
        } else {
            self.places() as int
        })
        &&& forall|p: int|
            self.in_region(r, p) ==> #[trigger] self.address(p) == place_at(
                self.base(r),
                p - self.first(r),
                self.chunk_bytes(),
            )
    }

    /// Lease `k` holds places of its region, and each of them counts it.
    spec fn lease_ok(self, k: int) -> bool {
        self.leases@@.contains_key(k) ==> k < self.next@ && 0 <= self.leases@@[k].region
            < self.regions() && self.leases@@[k].first == self.first(self.leases@@[k].region)
            && self.leases@@[k].chunk_bytes == self.bytes && forall|p: int| #[trigger]
            self.leases@@[k].places.contains(p) ==> self.in_region(self.leases@@[k].region, p) && 0
                <= p < self.places() && self.by@[p].contains(k)
    }

    spec fn by_ok(self, p: int, k: int) -> bool {
        self.by@[p].contains(k) ==> self.leases@@.contains_key(k)
            && self.leases@@[k].places.contains(p)
    }

    spec fn lens(self) -> bool {
        &&& self.owner@.len() == self.chunks() && self.used@.len() == self.chunks()
            && self.spot@.len() == self.chunks() && self.until@.len() == self.chunks()
            && self.chunks() < NONE
        &&& self.addr@.len() == self.places() && self.holds@.len() == self.places()
            && self.filled@.len() == self.places() && self.touched@.len() == self.places()
            && self.by@.len() == self.places() && self.places() < NONE
        &&& self.done <= self.launched
        &&& self.bytes > 0 && self.mapped().chunk_bytes == self.bytes && self.mapped().chunks
            == self.chunks()
    }

    /// **Everything is in its place**, and no region has a chunk that another one was promised.
    pub closed spec fn inv(self) -> bool {
        self.laid() && self.accounted()
    }

    /// Region `r` counts the chunks that are its own, and has no more than it may.
    spec fn own_ok(self, r: int) -> bool {
        self.regions@[r].held == self.own@[r].len() && self.regions@[r].held <= self.regions@[r].cap
    }

    spec fn own_has(self, r: int, c: int) -> bool {
        self.own@[r].contains(c) <==> 0 <= c < self.owner@.len() && self.owner@[c] == (
        ChunkOwner::Leased { region: r })
    }

    spec fn back_has(self, c: int) -> bool {
        self.back@.contains(c) <==> 0 <= c < self.owner@.len() && self.owner@[c] is Reclaiming
    }

    /// Chunk `c` waits in `going`.
    spec fn waits(self, c: int) -> bool {
        exists|i: int|
            0 <= i < self.going@.len() && #[trigger] self.going@[i] == (c as u32, self.until@[c])
    }

    /// **The pool**: the chunks that are free, or will be once the launches in flight are over, are
    /// enough for every region that has fewer than it was promised.
    #[verifier::opaque]
    spec fn accounted(self) -> bool {
        &&& self.own@.len() == self.regions@.len() && self.until@.len() == self.owner@.len()
        &&& self.reclaiming == self.back@.len()
        &&& self.promised == unmet(self.regions@) && self.free@.len() + self.reclaiming
            >= self.promised
        &&& forall|r: int| 0 <= r < self.regions@.len() ==> #[trigger] self.own_ok(r)
        &&& forall|r: int, c: int| 0 <= r < self.regions@.len() ==> #[trigger] self.own_has(r, c)
        &&& forall|c: int| #[trigger] self.back_has(c)
        &&& forall|c: int|
            0 <= c < self.owner@.len() && #[trigger] self.owner@[c] is Reclaiming ==> self.waits(c)
        &&& forall|i: int|
            0 <= i < self.going@.len() ==> (#[trigger] self.going@[i]).1 <= self.launched
    }

    /// What the pool is made of is as it was.
    spec fn same_accounting(self, was: Self) -> bool {
        &&& self.owner@ == was.owner@ && self.regions@ == was.regions@ && self.own@ == was.own@
            && self.back@ == was.back@ && self.until@ == was.until@ && self.going@ == was.going@
        &&& self.reclaiming == was.reclaiming && self.promised == was.promised && self.free@.len()
            == was.free@.len()
    }

    #[verifier::opaque]
    spec fn laid(self) -> bool {
        &&& self.lens()
        &&& forall|c: int| 0 <= c < self.chunks() ==> #[trigger] self.chunk_ok(c)
        &&& forall|i: int| 0 <= i < self.free@.len() ==> #[trigger] self.free_ok(i)
        &&& forall|i: int| 0 <= i < self.going@.len() ==> #[trigger] self.going_ok(i)
        &&& forall|p: int| 0 <= p < self.places() ==> #[trigger] self.place_ok(p)
        &&& forall|a: int| #[trigger] self.address_ok(a)
        &&& forall|p: int| #[trigger] self.last_ok(p)
        &&& forall|p: int, q: int|
            0 <= p < q < self.places() ==> places_apart(
                #[trigger] self.address(p),
                #[trigger] self.address(q),
                self.chunk_bytes(),
            )
        &&& forall|r: int| 0 <= r < self.regions() ==> #[trigger] self.region_ok(r)
        &&& forall|k: int| #[trigger] self.lease_ok(k)
        &&& forall|p: int, k: int| 0 <= p < self.places() ==> #[trigger] self.by_ok(p, k)
    }

    // ---------------------------------------------------------------- What the invariant is for
    /// **No aliasing**: two addresses that lead to the same byte of device memory are one address.
    pub proof fn lemma_no_alias(self, a: int, b: int, chunk: int, byte: int)
        requires
            self.inv(),
            self.mapped().leads(a, chunk, byte) && self.mapped().leads(b, chunk, byte),
        ensures
            a == b,
    {
        reveal(MappedMemory::leads);
        reveal(ChunkArena::laid);
        let m = self.mapped();
        let x = choose|at: int| #[trigger] m.covers(at, a) && m.at[at] == chunk && byte == a - at;
        let y = choose|at: int| #[trigger] m.covers(at, b) && m.at[at] == chunk && byte == b - at;
        assert(self.address_ok(x) && self.address_ok(y));
        let (p, q) = (self.whose@[x], self.whose@[y]);
        assert(self.place_ok(p) && self.place_ok(q));
        assert(self.chunk@[p] == self.chunk@[q]);
    }

    /// **No unmapped access**: each byte of a leased place leads to the chunk that stands there.
    pub proof fn lemma_leased_mapped(self, p: int, a: int)
        requires
            self.inv(),
            self.leased(p) && self.address(p) <= a < self.address(p) + self.chunk_bytes(),
        ensures
            self.chunk_at(p) is Some && self.mapped().leads(
                a,
                self.chunk_at(p)->0,
                a - self.address(p),
            ) && self.mapped().has_memory(a),
    {
        reveal(MappedMemory::leads);
        reveal(MappedMemory::has_memory);
        reveal(ChunkArena::laid);
        assert(self.place_ok(p));
        assert(self.mapped().covers(self.address(p), a));
    }

    /// The places of a lease are leased, and there is a chunk at each.
    pub proof fn lemma_granted(self, k: int)
        requires
            self.inv() && self.granted(k) is Some,
        ensures
            0 <= self.granted(k)->0.region < self.regions(),
            forall|p: int| #[trigger]
                self.granted(k)->0.places.contains(p) ==> self.leased(p) && self.chunk_at(
                    p,
                ) is Some,
    {
        reveal(ChunkArena::laid);
        assert(self.lease_ok(k));
        assert forall|p: int| #[trigger] self.granted(k)->0.places.contains(p) implies self.leased(
            p,
        ) && self.chunk_at(p) is Some by {
            assert(self.by@[p].contains(k));
            assert(self.place_ok(p));
            lemma_has(self.by@[p], k);
        }
    }

    /// **No race**: a chunk that a launch in flight may touch is not free, so nobody else is given
    /// it and it is not unmapped.
    pub proof fn lemma_in_use_not_free(self, c: int)
        requires
            self.inv(),
            0 <= c < self.chunks() && self.used(c) > self.done(),
        ensures
            !(self.owner(c) is Free),
    {
        reveal(ChunkArena::laid);
        assert(self.chunk_ok(c));
    }

    /// What holding a lease says of the arena: its places are leased, and lie in its region.
    pub fn check(&self, lease: &Lease)
        requires
            self.inv() && lease.arena() == self.id(),
        ensures
            self.granted(lease.key()) == Some(lease.holds()),
            0 <= lease.holds().region < self.regions() && lease.holds().first == self.first(
                lease.holds().region,
            ) && lease.holds().chunk_bytes == self.chunk_bytes() > 0,
            forall|p: int| #[trigger]
                lease.holds().places.contains(p) ==> self.leased(p) && self.in_region(
                    lease.holds().region,
                    p,
                ) && self.chunk_at(p) is Some,
            forall|p: int| #[trigger]
                lease.holds().places.contains(p) ==> self.address(p) == place_at(
                    self.base(lease.holds().region),
                    p - lease.holds().first,
                    self.chunk_bytes(),
                ) && self.address(p) + self.chunk_bytes() <= u64::MAX,
    {
        proof {
            reveal(ChunkArena::laid);
            use_type_invariant(lease);
            lease.key.borrow().agree(self.leases.borrow());
            let k = lease.key@.key();
            assert(self.lease_ok(k));
            assert(self.region_ok(lease.holds().region));
            assert forall|p: int| #[trigger] lease.holds().places.contains(p) implies self.leased(p)
                && self.chunk_at(p) is Some && self.address(p) + self.chunk_bytes() <= u64::MAX by {
                assert(self.by@[p].contains(k));
                assert(self.place_ok(p));
                lemma_has(self.by@[p], k);
            }
        }
    }

    // ---------------------------------------------------------------- The start
    /// An arena of up to `chunks` chunks, all made now. `Err`: the driver could not make them all.
    pub fn new(backing: B, chunks: u32) -> (r: Result<Self, i32>)
        requires
            chunks < u32::MAX,
            backing.mapped().chunks == 0 && backing.mapped().places == Set::<int>::empty()
                && backing.mapped().at == Map::<int, int>::empty(),
        ensures
            r matches Ok(s) ==> s.inv() && s.chunks() == chunks && s.free() == chunks && s.regions()
                == 0 && s.launched() == 0 && s.done() == 0 && s.chunk_bytes()
                == backing.mapped().chunk_bytes,
    {
        let mut backing = backing;
        let bytes = backing.chunk_bytes();
        let mut free: Vec<u32> = Vec::with_capacity(chunks as usize);
        let mut c: u32 = 0;
        while c < chunks
            invariant
                c <= chunks < u32::MAX && free@.len() == c,
                forall|i: int| 0 <= i < c ==> #[trigger] free@[i] == i,
                backing.mapped().chunks == c && backing.mapped().places == Set::<int>::empty()
                    && backing.mapped().at == Map::<int, int>::empty(),
                bytes > 0 && backing.mapped().chunk_bytes == bytes,
            decreases chunks - c,
        {
            backing.create()?;
            free.push(c);
            c += 1;
        }
        let tracked (leases, _none) = GhostMapAuth::new(Map::<int, LeaseHolds>::empty());
        let spot = free.clone();
        let s = ChunkArena {
            backing,
            bytes,
            free,
            going: VecDeque::with_capacity(chunks as usize),
            spot,
            home: vec![NONE; chunks as usize],
            until: vec![0; chunks as usize],
            addr: Vec::new(),
            chunk: Vec::new(),
            holds: Vec::new(),
            filled: Vec::new(),
            regions: Vec::new(),
            launched: 0,
            done: 0,
            reclaiming: 0,
            promised: 0,
            last: Ghost(None),
            own: Ghost(Seq::empty()),
            back: Ghost(Set::empty()),
            owner: Ghost(Seq::new(chunks as nat, |i: int| ChunkOwner::Free { at: i })),
            used: Ghost(Seq::new(chunks as nat, |i: int| 0nat)),
            touched: Ghost(Seq::empty()),
            by: Ghost(Seq::empty()),
            whose: Ghost(Map::empty()),
            next: Ghost(0),
            leases: Tracked(leases),
        };
        proof {
            reveal(ChunkArena::laid);
            assert forall|i: int| 0 <= i < chunks implies #[trigger] s.spot@[i] == i by {
                assert(cloned(s.free@[i], s.spot@[i]));
            }
            assert forall|i: int| 0 <= i < s.free@.len() implies #[trigger] s.free_ok(i) by {}
            assert forall|i: int| 0 <= i < s.chunks() implies #[trigger] s.chunk_ok(i) by {}
            reveal(ChunkArena::accounted);
        }
        Ok(s)
    }

    /// The first `n` places of a new region at `base` come after those of `was`: without a chunk,
    /// held by nobody, each at its address.
    spec fn laid_behind(self, was: Self, base: int, n: int) -> bool {
        let first = was.places() as int;
        let bytes = was.bytes as nat;
        &&& was.addr@.len() == first && was.holds@.len() == first && was.by@.len() == first
            && was.filled@.len() == first && was.touched@.len() == first
        &&& self.addr@.len() == first + n && self.chunk@.len() == first + n && self.holds@.len()
            == first + n && self.filled@.len() == first + n && self.by@.len() == first + n
            && self.touched@.len() == first + n
        &&& forall|p: int| 0 <= p < first ==> #[trigger] self.touched@[p] == was.touched@[p]
        &&& forall|p: int| 0 <= p < first ==> #[trigger] self.addr@[p] == was.addr@[p]
        &&& forall|p: int| 0 <= p < first ==> #[trigger] self.chunk@[p] == was.chunk@[p]
        &&& forall|p: int| 0 <= p < first ==> #[trigger] self.holds@[p] == was.holds@[p]
        &&& forall|p: int| 0 <= p < first ==> #[trigger] self.by@[p] == was.by@[p]
        &&& forall|p: int| 0 <= p < first ==> #[trigger] self.filled@[p] == was.filled@[p]
        &&& forall|j: int|
            0 <= j < n ==> #[trigger] self.addr@[first + j] == place_at(base, j, bytes)
        &&& forall|p: int| first <= p < first + n ==> #[trigger] self.touched@[p] == 0
        &&& forall|p: int| first <= p < first + n ==> #[trigger] self.chunk@[p] == NONE
        &&& forall|p: int| first <= p < first + n ==> #[trigger] self.holds@[p] == 0
        &&& forall|p: int| first <= p < first + n ==> #[trigger] self.by@[p] == Set::<int>::empty()
        &&& forall|x: int| #[trigger]
            was.mapped().places.contains(x) ==> self.whose@.contains_key(x) && self.whose@[x]
                == was.whose@[x]
        &&& forall|j: int|
            0 <= j < n ==> self.whose@.contains_key(#[trigger] place_at(base, j, bytes))
                && self.whose@[place_at(base, j, bytes)] == first + j
    }

    /// The places of a new region at `base`, `places` of them.
    fn lay_places(&mut self, Ghost(was): Ghost<Self>, base: u64, places: u32)
        requires
            0 < places && was.places() + places < u32::MAX && was.bytes > 0 && base + places
                * was.bytes <= u64::MAX,
            *old(self) == (ChunkArena { backing: old(self).backing, ..was }) && old(
                self,
            ).laid_behind(was, base as int, 0),
            forall|x: int, j: int| #[trigger]
                was.mapped().places.contains(x) && 0 <= j < places ==> places_apart(
                    x,
                    #[trigger] place_at(base as int, j, was.bytes as nat),
                    was.bytes as nat,
                ),
        ensures
            final(self).laid_behind(was, base as int, places as int),
            *final(self) == (ChunkArena {
                addr: final(self).addr,
                chunk: final(self).chunk,
                holds: final(self).holds,
                filled: final(self).filled,
                touched: final(self).touched,
                by: final(self).by,
                whose: final(self).whose,
                ..*old(self)
            }),
    {
        let ghost begun = *self;
        let ghost first = was.places() as int;
        let bytes = self.bytes;
        let mut i: u32 = 0;
        let mut a: u64 = base;
        proof {
            lemma_zero_steps(base as int, bytes as nat);
        }
        while i < places
            invariant
                0 <= i <= places && bytes == was.bytes && bytes > 0 && first == was.places()
                    && first + places < u32::MAX,
                base + places * bytes <= u64::MAX,
                i < places ==> a == place_at(base as int, i as int, bytes as nat),
                self.laid_behind(was, base as int, i as int),
                forall|x: int, j: int| #[trigger]
                    was.mapped().places.contains(x) && 0 <= j < places ==> places_apart(
                        x,
                        #[trigger] place_at(base as int, j, bytes as nat),
                        bytes as nat,
                    ),
                *self == (ChunkArena {
                    addr: self.addr,
                    chunk: self.chunk,
                    holds: self.holds,
                    filled: self.filled,
                    touched: self.touched,
                    by: self.by,
                    whose: self.whose,
                    ..begun
                }),
            decreases places - i,
        {
            self.addr.push(a);
            self.chunk.push(NONE);
            self.holds.push(0);
            self.filled.push(None);
            proof {
                self.by@ = self.by@.push(Set::empty());
                self.touched@ = self.touched@.push(0);
                self.whose@ = self.whose@.insert(a as int, first + i);
                assert forall|j: int| 0 <= j < i implies #[trigger] place_at(
                    base as int,
                    j,
                    bytes as nat,
                ) != a by {
                    lemma_steps(base as int, j, i as int, bytes as nat);
                }
                lemma_steps(base as int, i as int, places as int, bytes as nat);
                if i + 1 < places {
                    lemma_steps(base as int, i + 1, places as int, bytes as nat);
                }
                lemma_steps(base as int, i as int, i + 1, bytes as nat);
            }
            i += 1;
            if i < places {
                a += bytes;
            }
        }
    }

    /// A region of `places` places. At most `cap` of them have a chunk at one time, and it is sure
    /// of `floor` chunks: the others leave as many as it lacks of them. Its addresses are its own
    /// from now on; it takes no memory yet.
    pub fn add_region(&mut self, places: u32, cap: u32, floor: u32) -> (r: Result<
        u32,
        RegionRefused,
    >)
        requires
            old(self).inv(),
        ensures
            forall|k: int| #[trigger]
                old(self).granted(k) is Some ==> final(self).granted(k) == old(self).granted(k),
            final(self).inv(),
            r matches Ok(n) ==> n == old(self).regions() && final(self).regions() == n + 1
                && final(self).region_places(n as int) == places && final(self).first(n as int)
                == old(self).places() && final(self).places() == old(self).places() + places
                && final(self).cap(n as int) == cap && final(self).floor(n as int) == floor
                && final(self).held(n as int) == 0,
            r is Err ==> final(self).same_frame(*old(self)),
            final(self).id() == old(self).id() && final(self).chunks() == old(self).chunks()
                && final(self).chunk_bytes() == old(self).chunk_bytes(),
            final(self).launched() == old(self).launched() && final(self).done() == old(
                self,
            ).done(),
            forall|q: int|
                0 <= q < old(self).regions() ==> #[trigger] final(self).first(q) == old(self).first(
                    q,
                ) && final(self).region_places(q) == old(self).region_places(q) && final(self).base(
                    q,
                ) == old(self).base(q),
            forall|p: int| #[trigger] old(self).leased(p) ==> final(self).leased(p),
            final(self).stays(*old(self)),
    {
        let ghost was = *self;
        proof {
            assert(self.lens()) by {
                reveal(ChunkArena::laid);
            }
        }
        if places == 0 {
            proof {
                self.lemma_still(*self);
            }
            return Err(RegionRefused::Empty);
        }
        if places as usize >= NONE as usize - self.chunk.len() || self.regions.len()
            >= NONE as usize {
            proof {
                self.lemma_still(*self);
            }
            return Err(RegionRefused::TooLarge);
        }
        proof {
            self.lemma_few_back();
        }
        if self.free.len() as u64 + self.reclaiming < self.promised + floor as u64 {
            proof {
                self.lemma_still(*self);
            }
            return Err(RegionRefused::FloorTooHigh);
        }
        let first = self.chunk.len() as u32;
        let base = match self.backing.reserve(places) {
            Ok(base) => base,
            Err(e) => {
                proof {
                    reveal(ChunkArena::laid);
                    reveal(ChunkArena::stays);
                    was.lemma_same_but_leases(*self);
                    assert forall|j: int| #[trigger] self.lease_ok(j) by {
                        assert(was.lease_ok(j));
                    }
                    assert forall|p: int, j: int|
                        0 <= p < self.places() implies #[trigger] self.by_ok(p, j) by {
                        assert(was.by_ok(p, j));
                    }
                }
                return Err(RegionRefused::Driver(e));
            },
        };
        proof {
            assert(self.laid_behind(was, base as int, 0)) by {
                assert forall|x: int| #[trigger]
                    was.mapped().places.contains(x) implies self.whose@.contains_key(x) by {
                    reveal(ChunkArena::laid);
                    assert(was.address_ok(x));
                }
            }
        }
        self.lay_places(Ghost(was), base, places);
        let n = self.regions.len() as u32;
        self.regions.push(Region { first, places, base, cap, floor, held: 0 });
        self.promised += floor as u64;
        proof {
            self.own@ = was.own@.push(Set::empty());
            assert(self.regions@.drop_last() =~= was.regions@);
            was.lemma_accounting_added(*self);
            was.lemma_region_added(*self, base, places);
            assert forall|p: int| #[trigger] was.leased(p) implies self.leased(p) && self.chunk_at(
                p,
            ) == was.chunk_at(p) && self.chunk_at(p) is Some && self.filled(p) == was.filled(p) by {
                reveal(ChunkArena::laid);
                assert(was.place_ok(p));
            }
            assert(self.stays(was)) by {
                reveal(ChunkArena::stays);
            }
        }
        Ok(n)
    }

    // ---------------------------------------------------------------- The launches
    /// The address of the first byte of region `r`: what its kernels and plans take for the buffer.
    pub fn address_of(&self, r: u32) -> (a: u64)
        requires
            r < self.regions(),
        ensures
            a == self.base(r as int),
    {
        self.regions[r as usize].base
    }

    /// The bytes of a chunk.
    pub fn bytes_of_chunk(&self) -> (n: u64)
        requires
            self.inv(),
        ensures
            n == self.chunk_bytes() && n > 0,
    {
        proof {
            reveal(ChunkArena::laid);
        }
        self.bytes
    }

    /// The last launch.
    pub fn last_launched(&self) -> (n: u64)
        ensures
            n == self.launched(),
    {
        self.launched
    }

    /// Every launch up to it is over.
    pub fn last_done(&self) -> (n: u64)
        ensures
            n == self.done(),
    {
        self.done
    }

    /// How many chunks nobody has that still wait for a launch.
    pub fn in_flight(&self) -> (n: u64)
        ensures
            n == self.reclaiming(),
    {
        self.reclaiming
    }

    /// How many chunks are free now.
    pub fn spare(&self) -> (n: usize)
        ensures
            n == self.free(),
    {
        self.free.len()
    }
}

} // verus!
