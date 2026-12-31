//! **One kind of state in the arena** ([`ItemStore`]). Whoever writes a model says how its state
//! lies in memory ([`StateLayout`], most often as plain data: [`Arrays`]) and then takes, shares
//! and gives back **items**: a page of a cache, the state of a request, a window, a picture's
//! features. Chunks come and go behind that, and nothing has to be proved about them.
//!
//! ```text
//! let mut pages  = ItemStore::open(&mut arena, Arrays::pages(layers, page_bytes, most_pages)?, MemoryShare::any())?;            // paged pool
//! let mut states = ItemStore::open(&mut arena, Arrays::items(48 << 10, requests)?, MemoryShare { most: None, sure: 1 << 30 })?;  // one state a request
//!
//! let page = pages.take(&mut arena, page_bytes)?;      // memory is mapped where it lacks
//! let at   = page.addresses(&arena);                   // where a launch reads and writes it; page.number() for a kernel that counts pages
//!
//! match page.next(&arena, queue) {                     // before EACH launch that uses it
//!     NextUse::Go => {}
//!     NextUse::Fill { ranges } => ..                      // this launch stores zeros in all of `ranges` first
//!     NextUse::Wait { launch_id } => ..                      // wait until that launch is over, and ask again
//! }
//! page.launch(&mut arena, launch_id, queue, stored);      // the launch goes out
//! arena.done_with(launch_id);                             // it is over, with all before it on every queue
//!
//! let same = pages.share(&mut arena, &page)?;          // one more holder
//! pages.release(&mut arena, page);                     // the last one gives the memory back, once no launch touches it
//! ```
//!
//! **Nothing may be assumed about the bytes in an item that you take**: they are another item's old
//! bytes, or its last holder's. `next` sees to it that no other KIND's bytes and no other request's
//! chunk are read by chance; that the item itself was written before it is read is its owner's to
//! say.
#[cfg(verus_keep_ghost)]
use super::backing::place_at;
#[cfg(verus_keep_ghost)]
use super::arena::{bytes_of, covers, has_range, lemma_has, LeaseHolds};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
    lemma_mul_nonnegative, lemma_mul_upper_bound,
};
use super::arena::{ChunkArena, Lease, Readiness, RegionRefused, Span};
use super::backing::MemoryBacking;
pub use super::refused::{NextUse, StoreRefused};
use std::collections::VecDeque;
use vstd::prelude::*;
use vstd::resource::{map::GhostMapAuth, map::GhostPointsTo, Loc};

verus! {

/// **How much of the arena's memory one kind of state may have, and how much it is sure of**, in
/// bytes. The default is no limit and no promise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryShare {
    /// It never has more; `None`: no limit.
    pub most: Option<u64>,
    /// The other kinds always leave it so much.
    pub sure: u64,
}

impl MemoryShare {
    /// No limit and no promise.
    pub fn any() -> (s: MemoryShare) {
        MemoryShare { most: None, sure: 0 }
    }

    /// `most` in whole chunks of `bytes` bytes.
    fn cap(self, bytes: u64) -> u32
        requires
            bytes > 0,
    {
        match self.most {
            Some(most) if most / bytes < u32::MAX as u64 => (most / bytes) as u32,
            _ => u32::MAX,
        }
    }

    /// The chunks of `bytes` bytes that `sure` bytes lie in.
    #[allow(clippy::manual_is_multiple_of, reason = "Verus specifies %, which the proofs read")]
    fn floor(self, bytes: u64) -> u32
        requires
            bytes > 0,
    {
        let n = self.sure / bytes;
        if n >= u32::MAX as u64 {
            u32::MAX
        } else if self.sure % bytes == 0 {
            n as u32
        } else {
            n as u32 + 1
        }
    }
}

/// **How one kind of state lies in its region.** To write a new kind, say these three. A span
/// outside the region, or one that begins in an earlier chunk than the span before it, is refused
/// when an item is taken, by name.
pub trait StateLayout {
    /// What the spans of an item say. `true` will do: memory is safe either way, and nothing then
    /// ties the item's addresses to those that a plan names.
    spec fn means(&self, item: int, size: int, spans: Seq<Span>) -> bool;

    /// How many items there may be. Addresses are plenty: take more than can ever have memory at
    /// one time.
    fn items(&self) -> u32;

    /// The bytes of addresses of the region.
    fn region_bytes(&self) -> u64;

    /// Where item `item` lies, the lowest bytes first. `size` is what whoever takes the item asked
    /// for: a kind whose items are of any size gives so many bytes, one with items of one size may
    /// leave it unread.
    fn spans_of(&self, item: u32, size: u64) -> (v: Vec<Span>)
        ensures
            self.means(item as int, size as int, v@),
    ;
}

/// **Items of one size in one array, or a piece of each item in each of several arrays**: pages of
/// a cache whose layers lie one after the other, states of any size, windows, or places for a value
/// of up to so many bytes.
pub struct Arrays {
    arrays: u32,
    /// The bytes of an item in one array.
    piece: u64,
    items: u32,
}

impl Arrays {
    /// The bytes of `n` pieces, for the proof.
    spec fn before(self, n: int) -> int {
        n * self.piece
    }

    #[verifier::type_invariant]
    spec fn right(self) -> bool {
        self.piece > 0 && self.arrays * self.items <= u64::MAX && self.before(
            self.arrays * self.items,
        ) <= u64::MAX
    }

    /// `pages` pages, each with `piece` bytes in each of `arrays` arrays. `None`: nothing at all,
    /// or too many bytes for an address.
    pub fn pages(arrays: u32, piece: u64, pages: u32) -> (r: Option<Arrays>)
        ensures
            r matches Some(a) ==> a.shape() == (arrays, piece, pages),
    {
        proof {
            lemma_mul_upper_bound(arrays as int, u32::MAX as int, pages as int, u32::MAX as int);
        }
        let n = arrays as u64 * pages as u64;
        if piece == 0 || n == 0 {
            return None;
        }
        n.checked_mul(piece)?;
        Some(Arrays { arrays, piece, items: pages })
    }

    /// `items` items of up to `bytes` bytes.
    pub fn items(bytes: u64, items: u32) -> (r: Option<Arrays>)
        ensures
            r matches Some(a) ==> a.shape() == (1u32, bytes, items),
    {
        Arrays::pages(1, bytes, items)
    }

    /// How many arrays, the bytes of a piece, and how many items.
    pub closed spec fn shape(self) -> (u32, u64, u32) {
        (self.arrays, self.piece, self.items)
    }

    /// Piece `item` of array `a`, or its first `size` bytes.
    // verus-lint: allow(no-new-open-spec): what a plan's address of an item is held against
    pub open spec fn span(shape: (u32, u64, u32), a: int, item: int, size: int) -> (int, int) {
        let from = (a * shape.2 + item) * shape.1;
        (
            from,
            from + if size < shape.1 {
                size
            } else {
                shape.1 as int
            },
        )
    }
}

impl StateLayout for Arrays {
    // verus-lint: allow(no-new-open-spec): each piece is where the arrays say
    open spec fn means(&self, item: int, size: int, spans: Seq<Span>) -> bool {
        item < self.shape().2 ==> spans.len() == self.shape().0 && forall|a: int|
            0 <= a < spans.len() ==> (#[trigger] spans[a]).from == Arrays::span(
                self.shape(),
                a,
                item,
                size,
            ).0 && spans[a].to == Arrays::span(self.shape(), a, item, size).1
    }

    fn items(&self) -> u32 {
        self.items
    }

    fn region_bytes(&self) -> u64 {
        proof {
            use_type_invariant(self);
        }
        proof {
            lemma_mul_upper_bound(
                self.arrays as int,
                u32::MAX as int,
                self.items as int,
                u32::MAX as int,
            );
        }
        self.arrays as u64 * self.items as u64 * self.piece
    }

    fn spans_of(&self, item: u32, size: u64) -> (v: Vec<Span>) {
        let mut v: Vec<Span> = Vec::with_capacity(self.arrays as usize);
        if item >= self.items {
            return v;
        }
        proof {
            use_type_invariant(self);
        }
        let len = if size < self.piece {
            size
        } else {
            self.piece
        };
        let mut a: u32 = 0;
        while a < self.arrays
            invariant
                a <= self.arrays && item < self.items && v@.len() == a && len == (if size
                    < self.piece {
                    size
                } else {
                    self.piece
                }),
                self.right(),
                forall|b: int|
                    0 <= b < a ==> (#[trigger] v@[b]).from == Arrays::span(
                        self.shape(),
                        b,
                        item as int,
                        size as int,
                    ).0 && v@[b].to == Arrays::span(self.shape(), b, item as int, size as int).1,
            decreases self.arrays - a,
        {
            proof {
                let (n, k) = (self.arrays as int, self.items as int);
                let x = a * k + item;
                lemma_mul_inequality(a + 1, n, k);
                lemma_mul_is_distributive_add_other_way(k, a as int, 1);
                lemma_mul_nonnegative(a as int, k);
                lemma_mul_inequality(x + 1, n * k, self.piece as int);
                lemma_mul_is_distributive_add_other_way(self.piece as int, x, 1);
                lemma_mul_nonnegative(x, self.piece as int);
            }
            let from = (a as u64 * self.items as u64 + item as u64) * self.piece;
            v.push(Span { from, to: from + len });
            a += 1;
        }
        v
    }
}

/// **The right to use one item**: its bytes have memory until it goes back
/// ([`ItemStore::release`]). There is no copy of it; one more holder is [`ItemStore::share`].
pub struct HeldItem {
    item: u32,
    lease: Lease,
    spans: Vec<Span>,
    key: Tracked<GhostPointsTo<int, int>>,
}

impl HeldItem {
    #[verifier::type_invariant]
    spec fn right(self) -> bool {
        self.key@.value() == self.item && covers(
            self.lease.holds().places,
            self.spans@,
            self.lease.holds().first,
            self.lease.holds().chunk_bytes,
        )
    }

    /// The store that gave it.
    pub closed spec fn store(self) -> Loc {
        self.key@.id()
    }

    /// The arena that its memory is of.
    pub closed spec fn arena(self) -> Loc {
        self.lease.arena()
    }

    /// The number of its lease in the arena.
    pub closed spec fn key(self) -> int {
        self.lease.key()
    }

    /// The item.
    pub closed spec fn item(self) -> int {
        self.item as int
    }

    /// Where it lies in its region.
    pub closed spec fn spans(self) -> Seq<Span> {
        self.spans@
    }

    /// The places that its memory is at.
    pub closed spec fn holds(self) -> LeaseHolds {
        self.lease.holds()
    }

    /// The item's number: what a kernel's table names it by.
    pub fn number(&self) -> (n: u32)
        ensures
            n == self.item(),
    {
        self.item
    }

    /// Where it lies in its region.
    pub fn byte_spans(&self) -> (v: &[Span])
        ensures
            v@ == self.spans(),
    {
        self.spans.as_slice()
    }
}

/// The items of one kind of state.
#[allow(dead_code, reason = "the ghost fields are read by specifications alone")]
pub struct ItemStore<L: StateLayout> {
    layout: L,
    region: u32,
    /// How many hold each item.
    by: Vec<u32>,
    /// Nobody holds the item, and no launch in flight touches it.
    free: Vec<bool>,
    /// No free item is before this one. A wrong number here costs a search.
    low: usize,
    /// Given back, each with the last launch that may touch it.
    going: VecDeque<(u32, u64)>,
    /// The arena.
    of: Ghost<Loc>,
    /// The last launch as the item was given back.
    gone: Ghost<Seq<nat>>,
    /// The holders of each item, by their numbers.
    who: Ghost<Seq<Set<int>>>,
    next: Ghost<int>,
    held: Tracked<GhostMapAuth<int, int>>,
    /// Every launch up to it is over, as the store last saw.
    seen: Ghost<nat>,
}

impl<L: StateLayout> ItemStore<L> {
    /// Which store it is.
    pub closed spec fn id(self) -> Loc {
        self.held@.id()
    }

    /// Its arena.
    pub closed spec fn arena(self) -> Loc {
        self.of@
    }

    /// Its region there.
    pub closed spec fn region(self) -> int {
        self.region as int
    }

    /// How its items lie.
    pub closed spec fn layout(self) -> L {
        self.layout
    }

    /// How many items it has.
    pub closed spec fn items(self) -> nat {
        self.by@.len()
    }

    /// How many hold item `i`.
    pub closed spec fn holders(self, i: int) -> nat {
        self.who@[i].len()
    }

    /// The last launch when the last holder of item `i` gave it back: no later one touches what
    /// that holder had.
    pub closed spec fn gone(self, i: int) -> nat {
        self.gone@[i]
    }

    /// It is a store of this arena: all that a call asks, and what holds for ever after
    /// [`ItemStore::open`], whatever any other store does.
    // verus-lint: allow(no-new-open-spec): what every call asks
    pub open spec fn ready<B: MemoryBacking>(self, arena: ChunkArena<B>) -> bool {
        self.inv() && self.arena() == arena.id() && self.region() < arena.regions() && self.seen()
            <= arena.done()
    }

    /// Every launch up to it is over, as the store last saw.
    pub closed spec fn seen(self) -> nat {
        self.seen@
    }

    spec fn item_ok(self, i: int) -> bool {
        &&& self.by@[i] == self.who@[i].len()
        &&& self.free@[i] ==> self.by@[i] == 0 && self.gone@[i] <= self.seen@
    }

    spec fn going_ok(self, i: int) -> bool {
        let (item, until) = self.going@[i];
        item < self.items() && self.gone@[item as int] <= until && self.by@[item as int] == 0
            && !self.free@[item as int]
    }

    spec fn hold_ok(self, k: int) -> bool {
        self.held@@.contains_key(k) ==> k < self.next@ && 0 <= self.held@@[k] < self.items()
            && self.who@[self.held@@[k]].contains(k)
    }

    spec fn who_ok(self, i: int, k: int) -> bool {
        self.who@[i].contains(k) ==> self.held@@.contains_key(k) && self.held@@[k] == i
    }

    /// **Each item is held by those that it counts, or waits, or is free.**
    #[verifier::opaque]
    pub closed spec fn inv(self) -> bool {
        &&& self.free@.len() == self.items() && self.gone@.len() == self.items() && self.who@.len()
            == self.items() && self.items() <= u32::MAX
        &&& forall|i: int| 0 <= i < self.items() ==> #[trigger] self.item_ok(i)
        &&& forall|i: int| 0 <= i < self.going@.len() ==> #[trigger] self.going_ok(i)
        &&& forall|i: int, j: int|
            0 <= i < j < self.going@.len() ==> (#[trigger] self.going@[i]).0 != (
            #[trigger] self.going@[j]).0
        &&& forall|k: int| #[trigger] self.hold_ok(k)
        &&& forall|i: int, k: int| 0 <= i < self.items() ==> #[trigger] self.who_ok(i, k)
    }

    /// A new region of `arena` for state that lies as `layout` says, with its share of the memory
    /// ([`MemoryShare`]).
    #[allow(clippy::manual_is_multiple_of, reason = "Verus specifies %, which the proofs read")]
    pub fn open<B: MemoryBacking>(arena: &mut ChunkArena<B>, layout: L, share: MemoryShare) -> (r:
        Result<Self, RegionRefused>)
        requires
            old(arena).inv(),
        ensures
            final(arena).inv() && final(arena).id() == old(arena).id() && final(arena).regions()
                >= old(arena).regions() && final(arena).stays(*old(arena)),
            final(arena).launched() == old(arena).launched() && final(arena).done() == old(
                arena,
            ).done(),
            r matches Ok(s) ==> s.ready(*final(arena)) && s.layout() == layout && forall|i: int|
                0 <= i < s.items() ==> #[trigger] s.holders(i) == 0,
    {
        let bytes = arena.bytes_of_chunk();
        let all = layout.region_bytes();
        let ghost was = *arena;
        proof {
            arena.lemma_as_it_was();
        }
        if all / bytes >= u32::MAX as u64 {
            return Err(RegionRefused::TooLarge);
        }
        let places = if all % bytes == 0 {
            all / bytes
        } else {
            all / bytes + 1
        };
        let n = layout.items();
        let region = match arena.add_region(places as u32, share.cap(bytes), share.floor(bytes)) {
            Ok(region) => region,
            Err(e) => {
                proof {
                    arena.lemma_frame_says(was);
                }
                return Err(e);
            },
        };
        let tracked (held, _none) = GhostMapAuth::new(Map::<int, int>::empty());
        let s = ItemStore {
            layout,
            region,
            by: vec![0; n as usize],
            free: vec![true; n as usize],
            low: 0,
            going: VecDeque::new(),
            of: Ghost(arena.id()),
            gone: Ghost(Seq::new(n as nat, |i: int| 0nat)),
            who: Ghost(Seq::new(n as nat, |i: int| Set::empty())),
            next: Ghost(0),
            held: Tracked(held),
            seen: Ghost(0),
        };
        proof {
            reveal(ItemStore::inv);
            assert forall|i: int| 0 <= i < s.items() implies #[trigger] s.item_ok(i) by {}
        }
        Ok(s)
    }

    /// The items whose last launch is over are free.
    #[allow(clippy::len_zero, reason = "vstd has no specification for is_empty of a VecDeque")]
    fn free_items(&mut self, done: u64)
        requires
            old(self).inv() && old(self).seen@ <= done,
        ensures
            final(self).inv() && final(self).seen@ == done && final(self).same_but_free(*old(self)),
    {
        let ghost was = *self;
        proof {
            self.seen@ = done as nat;
            reveal(ItemStore::inv);
            self.lemma_same(was);
        }
        while self.going.len() > 0 && self.going[0].1 <= done
            invariant
                self.inv() && self.seen@ == done && self.same_but_free(was),
            decreases self.going@.len(),
        {
            let ghost before = *self;
            proof {
                reveal(ItemStore::inv);
                assert(self.going_ok(0));
            }
            let Some((i, _)) = self.going.pop_front() else { return };
            self.free.set(i as usize, true);
            if (i as usize) < self.low {
                self.low = i as usize;
            }
            proof {
                assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(
                    j,
                ) by {
                    assert(before.going_ok(j + 1));
                    assert(self.going@[j] == before.going@[j + 1]);
                    assert(before.going@[0].0 != before.going@[j + 1].0);
                }
                assert forall|x: int, y: int| 0 <= x < y < self.going@.len() implies (
                #[trigger] self.going@[x]).0 != (#[trigger] self.going@[y]).0 by {
                    assert(before.going@[x + 1].0 != before.going@[y + 1].0);
                }
                assert forall|j: int| 0 <= j < self.items() implies #[trigger] self.item_ok(j) by {
                    assert(before.item_ok(j));
                }
                assert forall|k: int| #[trigger] self.hold_ok(k) by {
                    assert(before.hold_ok(k));
                }
                assert forall|j: int, k: int| 0 <= j < self.items() implies #[trigger] self.who_ok(
                    j,
                    k,
                ) by {
                    assert(before.who_ok(j, k));
                }
            }
        }
    }

    /// Only which items are free changed.
    spec fn same_but_free(self, was: Self) -> bool {
        self.layout == was.layout && self.region == was.region && self.of@ == was.of@ && self.by@
            == was.by@ && self.gone@ == was.gone@ && self.who@ == was.who@ && self.next@
            == was.next@ && self.held == was.held
    }

    proof fn lemma_same(self, was: Self)
        requires
            was.inv() && self == (ItemStore { seen: self.seen, low: self.low, ..was }) && self.seen@
                >= was.seen@,
        ensures
            self.inv(),
    {
        reveal(ItemStore::inv);
        assert forall|j: int| 0 <= j < self.items() implies #[trigger] self.item_ok(j) by {
            assert(was.item_ok(j));
        }
        assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(j) by {
            assert(was.going_ok(j));
        }
        assert forall|i: int, j: int| 0 <= i < j < self.going@.len() implies (
        #[trigger] self.going@[i]).0 != (#[trigger] self.going@[j]).0 by {
            assert(was.going@[i].0 != was.going@[j].0);
        }
        assert forall|k: int| #[trigger] self.hold_ok(k) by {
            assert(was.hold_ok(k));
        }
        assert forall|j: int, k: int| 0 <= j < self.items() implies #[trigger] self.who_ok(
            j,
            k,
        ) by {
            assert(was.who_ok(j, k));
        }
    }

    /// Item `i`, `size` bytes of it, for one holder. No launch in flight touches what its last
    /// holder had.
    pub fn take_item<B: MemoryBacking>(
        &mut self,
        arena: &mut ChunkArena<B>,
        i: u32,
        size: u64,
    ) -> (r: Result<HeldItem, StoreRefused>)
        requires
            old(arena).inv() && old(self).ready(*old(arena)),
        ensures
            forall|k: int| #[trigger]
                old(arena).granted(k) is Some ==> final(arena).granted(k) == old(arena).granted(k),
            kept(*final(arena), *old(arena)) && final(self).ready(*final(arena))
                && final(self).same_store(*old(self)),
            r is Ok ==> forall|p: int| #[trigger] old(arena).leased(p) ==> final(arena).leased(p),
            r is Err ==> forall|j: int|
                0 <= j < final(self).items() ==> #[trigger] final(self).holders(j) == old(
                    self,
                ).holders(j),
            r matches Ok(h) ==> {
                &&& h.of(*final(self), *final(arena)) && h.item() == i && i < final(self).items()
                &&& final(self).layout().means(i as int, size as int, h.spans())
                &&& old(self).holders(i as int) == 0 && final(self).holders(i as int) == 1 && old(
                    self,
                ).gone(i as int) <= final(arena).done()
                &&& forall|j: int|
                    0 <= j < final(self).items() && j != i ==> #[trigger] final(self).holders(j)
                        == old(self).holders(j)
            },
    {
        let ghost first = *self;
        self.free_items(arena.last_done());
        proof {
            reveal(ItemStore::inv);
        }
        if i as usize >= self.free.len() || !self.free[i as usize] {
            proof {
                arena.lemma_as_it_was();
            }
            return Err(StoreRefused::NoItem);
        }
        let spans = self.layout.spans_of(i, size);
        let ghost was_arena = *arena;
        let lease = match arena.lease_bytes(self.region, spans.as_slice()) {
            Ok(l) => l,
            Err(e) => {
                proof {
                    arena.lemma_frame_says(was_arena);
                }
                return Err(StoreRefused::Memory(e));
            },
        };
        proof {
            arena.lemma_frame_says(was_arena);
        }
        self.unfree(i);
        Ok(self.one_more(i, lease, spans))
    }

    /// The first free item, `size` bytes of it, for one holder. `Err`: none is free, or there is no
    /// memory for that one, and nothing changed. Nothing may be assumed about the bytes in it:
    /// write it before you read it. Items at the front come first, so that the memory of the later
    /// ones becomes free.
    pub fn take<B: MemoryBacking>(&mut self, arena: &mut ChunkArena<B>, size: u64) -> (r: Result<
        HeldItem,
        StoreRefused,
    >)
        requires
            old(arena).inv() && old(self).ready(*old(arena)),
        ensures
            forall|k: int| #[trigger]
                old(arena).granted(k) is Some ==> final(arena).granted(k) == old(arena).granted(k),
            kept(*final(arena), *old(arena)) && final(self).ready(*final(arena))
                && final(self).same_store(*old(self)),
            r is Ok ==> forall|p: int| #[trigger] old(arena).leased(p) ==> final(arena).leased(p),
            r is Err ==> forall|j: int|
                0 <= j < final(self).items() ==> #[trigger] final(self).holders(j) == old(
                    self,
                ).holders(j),
            r matches Ok(h) ==> {
                let i = h.item();
                &&& h.of(*final(self), *final(arena)) && 0 <= i < final(self).items()
                &&& final(self).layout().means(i, size as int, h.spans())
                &&& old(self).holders(i) == 0 && final(self).holders(i) == 1 && old(self).gone(i)
                    <= final(arena).done()
                &&& forall|j: int|
                    0 <= j < final(self).items() && j != i ==> #[trigger] final(self).holders(j)
                        == old(self).holders(j)
            },
    {
        let ghost first = *self;
        self.free_items(arena.last_done());
        proof {
            reveal(ItemStore::inv);
            arena.lemma_as_it_was();
        }
        let ghost settled = *self;
        let mut i = self.low;
        while i < self.free.len() && !self.free[i]
            decreases self.free@.len() - i,
        {
            i += 1;
        }
        self.low = i;
        proof {
            self.lemma_same(settled);
        }
        if i >= self.free.len() {
            return Err(StoreRefused::NoItem);
        }
        self.take_item(arena, i as u32, size)
    }

    /// One more holder of what `h` holds, until it goes back as well.
    pub fn share<B: MemoryBacking>(&mut self, arena: &mut ChunkArena<B>, h: &HeldItem) -> (r:
        Result<HeldItem, StoreRefused>)
        requires
            old(arena).inv() && old(self).ready(*old(arena)) && h.of(*old(self), *old(arena)),
        ensures
            forall|k: int| #[trigger]
                old(arena).granted(k) is Some ==> final(arena).granted(k) == old(arena).granted(k),
            kept(*final(arena), *old(arena)) && final(self).ready(*final(arena))
                && final(self).same_store(*old(self)),
            r is Ok ==> forall|p: int| #[trigger] old(arena).leased(p) ==> final(arena).leased(p),
            r is Err ==> forall|j: int|
                0 <= j < final(self).items() ==> #[trigger] final(self).holders(j) == old(
                    self,
                ).holders(j),
            r matches Ok(n) ==> n.of(*final(self), *final(arena)) && n.item() == h.item()
                && n.spans() == h.spans() && final(self).holders(h.item()) == old(self).holders(
                h.item(),
            ) + 1,
            r matches Ok(n) ==> forall|j: int|
                0 <= j < final(self).items() && j != h.item() ==> #[trigger] final(self).holders(j)
                    == old(self).holders(j),
    {
        self.check(h);
        if self.by[h.item as usize] == u32::MAX {
            proof {
                arena.lemma_as_it_was();
            }
            return Err(StoreRefused::NoItem);
        }
        let ghost was_arena = *arena;
        let mut spans: Vec<Span> = Vec::with_capacity(h.spans.len());
        let mut k: usize = 0;
        while k < h.spans.len()
            invariant
                k <= h.spans@.len() && spans@ == h.spans@.take(k as int),
            decreases h.spans@.len() - k,
        {
            spans.push(h.spans[k]);
            k += 1;
            assert(h.spans@.take(k as int) =~= h.spans@.take(k - 1).push(h.spans@[k - 1]));
        }
        assert(h.spans@.take(h.spans@.len() as int) =~= h.spans@);
        let lease = match arena.lease_bytes(self.region, spans.as_slice()) {
            Ok(l) => l,
            Err(e) => {
                proof {
                    arena.lemma_frame_says(was_arena);
                }
                return Err(StoreRefused::Memory(e));
            },
        };
        proof {
            arena.lemma_frame_says(was_arena);
        }
        Ok(self.one_more(h.item, lease, spans))
    }

    /// `h` goes back. When it was the last holder, the item is given again, and its memory goes to
    /// others, once each launch up to now is over.
    #[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
    pub fn release<B: MemoryBacking>(&mut self, arena: &mut ChunkArena<B>, h: HeldItem)
        requires
            old(arena).inv() && old(self).ready(*old(arena)) && h.of(*old(self), *old(arena)),
        ensures
            final(arena).grants_kept(*old(arena), h.key()),
            kept(*final(arena), *old(arena)) && final(self).ready(*final(arena))
                && final(self).same_store(*old(self)),
            forall|p: int| #[trigger]
                old(arena).leased(p) && !h.holds().places.contains(p) ==> final(arena).leased(p),
            final(self).holders(h.item()) == old(self).holders(h.item()) - 1,
            final(self).holders(h.item()) == 0 ==> final(self).gone(h.item()) == old(
                arena,
            ).launched(),
            forall|j: int|
                0 <= j < final(self).items() && j != h.item() ==> #[trigger] final(self).holders(j)
                    == old(self).holders(j),
    {
        let ghost was = *self;
        let ghost was_arena = *arena;
        self.check(&h);
        proof {
            use_type_invariant(&h);
            h.key.borrow().agree(self.held.borrow());
            reveal(ItemStore::inv);
        }
        let ghost k = h.key@.key();
        let now = arena.last_launched();
        let HeldItem { item, lease, spans: _, key } = h;
        proof {
            assert(self.hold_ok(k));
            assert(self.item_ok(item as int));
        }
        let n = self.by[item as usize];
        self.by.set(item as usize, n - 1);
        if n == 1 {
            self.going.push_back((item, now));
        }
        proof {
            self.held.borrow_mut().delete_points_to(key.get());
            self.who@ = was.who@.update(item as int, was.who@[item as int].remove(k));
            if n == 1 {
                self.gone@ = was.gone@.update(item as int, now as nat);
            }
            assert forall|j: int| 0 <= j < self.items() implies #[trigger] self.item_ok(j) by {
                assert(was.item_ok(j));
            }
            assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(
                j,
            ) by {
                if j < was.going@.len() {
                    assert(was.going_ok(j));
                }
            }
            assert forall|x: int, y: int| 0 <= x < y < self.going@.len() implies (
            #[trigger] self.going@[x]).0 != (#[trigger] self.going@[y]).0 by {
                assert(was.going_ok(x));
                if y < was.going@.len() {
                    assert(was.going@[x].0 != was.going@[y].0);
                }
            }
            assert forall|x: int| #[trigger] self.hold_ok(x) by {
                assert(was.hold_ok(x));
            }
            assert forall|j: int, x: int| 0 <= j < self.items() implies #[trigger] self.who_ok(
                j,
                x,
            ) by {
                assert(was.who_ok(j, x));
            }
        }
        arena.release(lease);
        proof {
            arena.lemma_frame_says(was_arena);
        }
    }

    /// What holding an item says: somebody holds it, and it is one of the store's.
    fn check(&self, h: &HeldItem)
        requires
            self.inv() && h.store() == self.id(),
        ensures
            0 <= h.item() < self.items() && self.holders(h.item()) > 0 && self.by@.len()
                == self.items() && self.by@[h.item()] == self.holders(h.item())
                && !self.free@[h.item()],
    {
        proof {
            use_type_invariant(h);
            h.key.borrow().agree(self.held.borrow());
            reveal(ItemStore::inv);
            let k = h.key@.key();
            assert(self.hold_ok(k));
            lemma_has(self.who@[h.item as int], k);
            assert(self.item_ok(h.item as int));
        }
    }

    /// Item `i` is no longer free, and nobody holds it yet.
    fn unfree(&mut self, i: u32)
        requires
            old(self).inv() && i < old(self).items() && old(self).free@[i as int],
        ensures
            final(self).inv() && final(self).same_store(*old(self)) && final(self).seen@ == old(
                self,
            ).seen@ && final(self).gone@ == old(self).gone@ && final(self).who@ == old(self).who@,
            !final(self).free@[i as int] && final(self).holders(i as int) == 0 && final(self).gone(
                i as int,
            ) <= final(self).seen@,
            forall|j: int|
                0 <= j < final(self).going@.len() ==> (#[trigger] final(self).going@[j]).0 != i,
    {
        let ghost was = *self;
        proof {
            reveal(ItemStore::inv);
        }
        self.free.set(i as usize, false);
        proof {
            assert(was.item_ok(i as int));
            assert forall|j: int| 0 <= j < self.items() implies #[trigger] self.item_ok(j) by {
                assert(was.item_ok(j));
            }
            assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(
                j,
            ) by {
                assert(was.going_ok(j));
            }
            assert forall|j: int| 0 <= j < self.going@.len() implies (#[trigger] self.going@[j]).0
                != i by {
                assert(was.going_ok(j));
            }
            assert forall|x: int| #[trigger] self.hold_ok(x) by {
                assert(was.hold_ok(x));
            }
            assert forall|j: int, x: int| 0 <= j < self.items() implies #[trigger] self.who_ok(
                j,
                x,
            ) by {
                assert(was.who_ok(j, x));
            }
        }
    }

    /// One more counts for item `i`, whose memory `lease` holds.
    fn one_more(&mut self, i: u32, lease: Lease, spans: Vec<Span>) -> (h: HeldItem)
        requires
            old(self).inv() && i < old(self).items() && old(self).holders(i as int) < u32::MAX
                && !old(self).free@[i as int],
            old(self).holders(i as int) > 0 || forall|j: int|
                0 <= j < old(self).going@.len() ==> (#[trigger] old(self).going@[j]).0 != i,
            covers(lease.holds().places, spans@, lease.holds().first, lease.holds().chunk_bytes),
        ensures
            final(self).free@ == old(self).free@ && final(self).seen@ == old(self).seen@
                && final(self).same_store(*old(self)) && final(self).gone@ == old(self).gone@,
            final(self).holders(i as int) == old(self).holders(i as int) + 1,
            forall|j: int|
                0 <= j < final(self).items() && j != i ==> #[trigger] final(self).holders(j) == old(
                    self,
                ).holders(j),
            final(self).inv(),
            h.store() == final(self).id() && h.item() == i && h.spans() == spans@ && h.holds()
                == lease.holds() && h.arena() == lease.arena(),
    {
        let ghost was = *self;
        let ghost k = self.next@;
        proof {
            reveal(ItemStore::inv);
            assert(self.item_ok(i as int) && self.hold_ok(k) && self.who_ok(i as int, k));
        }
        let tracked key = self.held.borrow_mut().insert(k, i as int);
        self.by.set(i as usize, self.by[i as usize] + 1);
        proof {
            self.next@ = k + 1;
            self.who@ = was.who@.update(i as int, was.who@[i as int].insert(k));
            assert forall|j: int| 0 <= j < self.items() implies #[trigger] self.item_ok(j) by {
                assert(was.item_ok(j));
            }
            assert forall|j: int| 0 <= j < self.going@.len() implies #[trigger] self.going_ok(
                j,
            ) by {
                assert(was.going_ok(j));
            }
            assert forall|x: int| #[trigger] self.hold_ok(x) by {
                assert(was.hold_ok(x));
            }
            assert forall|j: int, x: int| 0 <= j < self.items() implies #[trigger] self.who_ok(
                j,
                x,
            ) by {
                assert(was.who_ok(j, x));
            }
        }
        HeldItem { item: i, lease, spans, key: Tracked(key) }
    }

    /// The store, its arena, its region, its layout and the number of its items are those of `was`.
    // verus-lint: allow(no-new-open-spec): what no call changes
    pub open spec fn same_store(self, was: Self) -> bool {
        self.id() == was.id() && self.arena() == was.arena() && self.region() == was.region()
            && self.layout() == was.layout() && self.items() == was.items()
    }
}

impl HeldItem {
    /// It is held of this store, and its memory is of this arena.
    // verus-lint: allow(no-new-open-spec): what a call with a hold asks
    pub open spec fn of<L: StateLayout, B: MemoryBacking>(
        self,
        s: ItemStore<L>,
        arena: ChunkArena<B>,
    ) -> bool {
        self.store() == s.id() && self.arena() == arena.id()
    }

    /// The places of its memory, for a launch that touches many items at once
    /// ([`ChunkArena::launch`]).
    pub fn touches<B: MemoryBacking>(&self, arena: &ChunkArena<B>) -> (p: Ghost<Set<int>>)
        requires
            arena.inv() && self.arena() == arena.id(),
        ensures
            arena.granted(self.key()) == Some(self.holds()),
            p@ == self.holds().places,
            forall|q: int| #[trigger]
                p@.contains(q) ==> arena.leased(q) && arena.chunk_at(q) is Some,
    {
        arena.check(&self.lease);
        Ghost(self.lease.holds().places)
    }

    /// **The addresses of its bytes**, from and to, one range for each span of its layout. There is
    /// memory under each.
    pub fn addresses<B: MemoryBacking>(&self, arena: &ChunkArena<B>) -> (v: Vec<(u64, u64)>)
        requires
            arena.inv() && self.arena() == arena.id(),
        ensures
            v@.len() == self.spans().len(),
            forall|i: int|
                0 <= i < v@.len() && self.spans()[i].from < self.spans()[i].to ==> (
                #[trigger] v@[i]).0 == arena.base(self.holds().region) + self.spans()[i].from
                    && v@[i].1 == arena.base(self.holds().region) + self.spans()[i].to,
            forall|a: int| #[trigger] bytes_of(v@).contains(a) ==> arena.mapped().has_memory(a),
    {
        arena.check(&self.lease);
        proof {
            use_type_invariant(self);
        }
        let base = arena.address_of(self.lease.region());
        let mut v: Vec<(u64, u64)> = Vec::with_capacity(self.spans.len());
        let mut i: usize = 0;
        while i < self.spans.len()
            invariant
                i <= self.spans@.len() && v@.len() == i && arena.inv() && self.arena() == arena.id()
                    && base == arena.base(self.holds().region),
                forall|k: int|
                    0 <= k < i && self.spans@[k].from < self.spans@[k].to ==> (#[trigger] v@[k]).0
                        == base + self.spans@[k].from && v@[k].1 == base + self.spans@[k].to,
                forall|k: int, a: int|
                    0 <= k < i && (#[trigger] v@[k]).0 <= a < v@[k].1
                        ==> #[trigger] arena.mapped().has_memory(a),
            decreases self.spans@.len() - i,
        {
            let s = self.spans[i];
            if s.from < s.to {
                arena.check(&self.lease);
                proof {
                    use_type_invariant(self);
                    assert forall|b: int| s.from <= b < s.to implies base + b < u64::MAX
                        && #[trigger] arena.mapped().has_memory(base + b) by {
                        self.lemma_byte(*arena, i as int, b);
                    }
                    assert(arena.mapped().has_memory(base + (s.to - 1)));
                }
                v.push((base + s.from, base + s.to));
                proof {
                    assert forall|a: int|
                        base + s.from <= a < base
                            + s.to implies #[trigger] arena.mapped().has_memory(a) by {
                        assert(arena.mapped().has_memory(base + (a - base)));
                    }
                }
            } else {
                v.push((base, base));
            }
            i += 1;
        }
        proof {
            reveal(bytes_of);
        }
        v
    }

    /// Byte `b` of its region, in its span `i`, has memory.
    proof fn lemma_byte<B: MemoryBacking>(self, arena: ChunkArena<B>, i: int, b: int)
        requires
            arena.inv() && 0 <= i < self.spans@.len() && self.spans@[i].from <= b
                < self.spans@[i].to,
            covers(
                self.lease.holds().places,
                self.spans@,
                self.lease.holds().first,
                self.lease.holds().chunk_bytes,
            ),
            self.lease.holds().chunk_bytes == arena.chunk_bytes() && arena.chunk_bytes() > 0,
            forall|p: int| #[trigger]
                self.lease.holds().places.contains(p) ==> arena.leased(p) && arena.address(p)
                    == place_at(
                    arena.base(self.lease.holds().region),
                    p - self.lease.holds().first,
                    arena.chunk_bytes(),
                ) && arena.address(p) + arena.chunk_bytes() <= u64::MAX,
        ensures
            arena.base(self.lease.holds().region) + b < u64::MAX && arena.mapped().has_memory(
                arena.base(self.lease.holds().region) + b,
            ),
    {
        reveal(covers);
        let bytes = arena.chunk_bytes() as int;
        let q = b / bytes;
        let p = self.lease.holds().first + q;
        assert(self.lease.holds().places.contains(p));
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(b, bytes);
        vstd::arithmetic::div_mod::lemma_mod_bound(b, bytes);
        lemma_mul_is_commutative(bytes, q);
        arena.lemma_leased_mapped(p, arena.base(self.lease.holds().region) + b);
    }

    /// **What the next launch that uses it has to do**, on queue `queue`: ask before each launch,
    /// and do what the answer says before [`HeldItem::launch`].
    pub fn next<B: MemoryBacking>(&self, arena: &ChunkArena<B>, queue: u32) -> (n: NextUse)
        requires
            arena.inv() && self.arena() == arena.id(),
        ensures
            n is Go ==> forall|stored: ISet<int>| #[trigger]
                arena.fit(self.holds().places, queue, stored),
            n matches NextUse::Fill { ranges } ==> forall|stored: ISet<int>|
                bytes_of(ranges@).subset_of(stored) ==> #[trigger] arena.fit(
                    self.holds().places,
                    queue,
                    stored,
                ),
            n matches NextUse::Wait { launch_id } ==> launch_id > arena.done(),
    {
        match arena.readiness(&self.lease, queue) {
            Readiness::Usable => {
                proof {
                    reveal(ChunkArena::fit);
                }
                NextUse::Go
            },
            Readiness::Bare => {
                let ranges = arena.fill_ranges(&self.lease);
                proof {
                    self.lemma_fill_fits(*arena, ranges@, queue);
                }
                NextUse::Fill { ranges }
            },
            Readiness::Behind { launch_id } => NextUse::Wait { launch_id },
        }
    }

    /// A launch that stores the bytes of `ranges`, which have each bare place of this item, may use
    /// it.
    proof fn lemma_fill_fits<B: MemoryBacking>(
        self,
        arena: ChunkArena<B>,
        ranges: Seq<(u64, u64)>,
        queue: u32,
    )
        requires
            forall|p: int| #[trigger]
                self.holds().places.contains(p) ==> arena.bare(p) || arena.usable(p, queue),
            forall|p: int| #[trigger]
                self.holds().places.contains(p) && arena.bare(p) ==> has_range(
                    ranges,
                    arena.address(p),
                    arena.address(p) + arena.chunk_bytes(),
                ),
        ensures
            forall|stored: ISet<int>|
                bytes_of(ranges).subset_of(stored) ==> #[trigger] arena.fit(
                    self.holds().places,
                    queue,
                    stored,
                ),
    {
        reveal(ChunkArena::fit);
        reveal(bytes_of);
        reveal(has_range);
        assert forall|stored: ISet<int>|
            bytes_of(ranges).subset_of(stored) implies #[trigger] arena.fit(
            self.holds().places,
            queue,
            stored,
        ) by {
            assert forall|p: int| #[trigger] self.holds().places.contains(p) implies arena.usable(
                p,
                queue,
            ) || arena.bare(p) && forall|a: int|
                arena.address(p) <= a < arena.address(p) + arena.chunk_bytes()
                    ==> #[trigger] stored.contains(a) by {
                if !arena.usable(p, queue) {
                    let i = choose|i: int|
                        0 <= i < ranges.len() && (#[trigger] ranges[i]).0 == arena.address(p)
                            && ranges[i].1 == arena.address(p) + arena.chunk_bytes();
                    assert forall|a: int|
                        arena.address(p) <= a < arena.address(p)
                            + arena.chunk_bytes() implies #[trigger] stored.contains(a) by {
                        assert(ranges[i].0 <= a < ranges[i].1);
                        assert(bytes_of(ranges).contains(a));
                    }
                }
            }
        }
    }

    /// **Launch `launch_id` goes out on queue `queue` and uses this item.** `stored`: the addresses
    /// that it stores before it reads any; after [`NextUse::Go`] none are asked, after
    /// [`NextUse::Fill`] all of `ranges`, also what lies beside the item.
    pub fn launch<B: MemoryBacking>(
        &self,
        arena: &mut ChunkArena<B>,
        launch_id: u64,
        queue: u32,
        Ghost(stored): Ghost<ISet<int>>,
    )
        requires
            old(arena).inv() && self.arena() == old(arena).id() && launch_id > old(
                arena,
            ).launched(),
            old(arena).fit(self.holds().places, queue, stored),
        ensures
            forall|k: int| #[trigger] final(arena).granted(k) == old(arena).granted(k),
            final(arena).inv() && final(arena).id() == old(arena).id() && final(arena).regions()
                == old(arena).regions() && final(arena).stays(*old(arena)),
            final(arena).launched() == launch_id && final(arena).done() == old(arena).done(),
            forall|p: int| #[trigger]
                self.holds().places.contains(p) ==> final(arena).usable(p, queue),
    {
        let places = self.touches(arena);
        arena.launch(launch_id, queue, places, Ghost(stored));
        let ghost mid = *arena;
        arena.mark_filled(&self.lease, queue);
        proof {
            reveal(ChunkArena::stays);
            assert forall|p: int| #[trigger]
                old(arena).leased(p) && arena.leased(p) implies arena.chunk_at(p) == old(
                arena,
            ).chunk_at(p) && arena.chunk_at(p) is Some && (old(arena).bare(p) || arena.filled(p)
                == old(arena).filled(p)) by {
                assert(mid.leased(p));
            }
        }
    }

    /// The launch that went out last filled this item, one of many ([`ChunkArena::launch`] with the
    /// places of all, [`HeldItem::touches`]).
    pub fn mark_filled<B: MemoryBacking>(&self, arena: &mut ChunkArena<B>, queue: u32)
        requires
            old(arena).inv() && self.arena() == old(arena).id() && old(arena).fills(
                self.holds().places,
                queue,
            ),
        ensures
            forall|k: int| #[trigger] final(arena).granted(k) == old(arena).granted(k),
            final(arena).inv() && final(arena).id() == old(arena).id() && final(arena).regions()
                == old(arena).regions() && final(arena).stays(*old(arena)),
            final(arena).launched() == old(arena).launched() && final(arena).done() == old(
                arena,
            ).done(),
            forall|p: int| #[trigger]
                self.holds().places.contains(p) ==> final(arena).usable(p, queue),
            forall|places: Set<int>| #[trigger]
                old(arena).fills(places, queue) ==> final(arena).fills(places, queue),
    {
        arena.mark_filled(&self.lease, queue);
    }

    /// The lease of its memory, for [`ChunkArena::readiness`].
    pub fn memory(&self) -> (l: &Lease)
        ensures
            l.holds() == self.holds() && l.arena() == self.arena(),
    {
        &self.lease
    }
}

/// What a store's call leaves of the arena.
// verus-lint: allow(no-new-open-spec): what every call of a store keeps
pub open spec fn kept<B: MemoryBacking>(a: ChunkArena<B>, was: ChunkArena<B>) -> bool {
    &&& a.inv() && a.id() == was.id() && a.regions() == was.regions() && a.stays(was)
    &&& a.launched() == was.launched() && a.done() == was.done()
}

} // verus!
