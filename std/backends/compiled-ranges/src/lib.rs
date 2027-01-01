//! **Which array each byte of a device's allocations belongs to** ([`RangeMap`]).
//!
//! A session names memory by ranges of addresses, and a device that runs compiled programs keeps
//! arrays. The addresses here are made up: nothing lies at them but the arrays that this map says.
//!
//! **The rule: each byte of a range is the byte of the newest array laid over it, and an array is
//! given back when no byte is its own any more.** A session reuses one range for plans of other
//! sizes, so a short array may lie over the front of a long one. The long one then stays, with its
//! tail.
//!
//! The map is pure: no call of a driver, no element types. An array is a number of the caller's
//! ([`LaidId`]), who keeps the array itself. A call that refuses changes nothing.
//!
//! **Every array that a program takes for good comes back in place**: the start of the server
//! refuses a program of another kind. Such an array lies where it lay and keeps its number, so
//! nothing is told here. Once the device took a call, the caller lays each fresh result over its
//! own range ([`RangeMap::lay`]).
//!
//! Before the call the caller asks [`RangeMap::whole`] of every argument.
//!
//! **What is proved** is on each function. A caller in plain Rust gets it too, since none of the
//! map's asks for anything. As a map, a [`RangeMap`] is its view, `RangeView`: from an address to
//! its array.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

use vstd::prelude::*;

mod answers;
mod launch;
mod pieces;
#[cfg(test)]
mod tests;

pub use answers::{Inside, LaidId, LaidOver, Owned, PieceOver, RangeRefusal};
pub use launch::{LaunchRange, LaunchRanges, RangeAdded};
#[cfg(verus_keep_ghost)]
pub use launch::{clash, share};
#[cfg(verus_keep_ghost)]
pub use pieces::{in_part, in_parts, lives, part_of, span};
#[cfg(verus_keep_ghost)]
use pieces::{lemma_byte_of, lemma_lives_at};
use pieces::{Owner, Piece, Pieces};

verus! {

/// Every allocation begins at a multiple of this.
const GRAIN: u64 = 256;

/// One allocation.
#[derive(Clone, Copy, Debug)]
struct Allocation {
    at: u64,
    len: u64,
}

/// What a [`RangeMap`] says.
pub ghost struct RangeView {
    /// The first address and the length of each allocation, in the order in which they were made.
    pub allocations: Seq<(int, int)>,
    /// Each address that belongs to an array, with that array.
    pub of: IMap<int, Owned>,
    /// The highest number that an array had.
    pub newest: Option<LaidId>,
}

impl RangeView {
    /// Whether the `len` bytes from address `at` on lie in one allocation.
    pub closed spec fn inside(self, at: int, len: int) -> bool {
        exists|i: int|
            0 <= i < self.allocations.len() && (#[trigger] self.allocations[i]).0 <= at && at + len
                <= self.allocations[i].0 + self.allocations[i].1
    }

    /// Whether a range lies in an allocation hangs on the allocations alone, whatever is laid
    /// there.
    pub proof fn lemma_same_inside(self, v: RangeView)
        requires
            self.allocations == v.allocations,
        ensures
            forall|at: int, len: int| #[trigger] self.inside(at, len) == v.inside(at, len),
    {
    }

    /// The allocation that a range lies in.
    proof fn lemma_allocation(self, at: int, len: int) -> (i: int)
        requires
            self.inside(at, len),
        ensures
            0 <= i < self.allocations.len(),
            self.allocations[i].0 <= at,
            at + len <= self.allocations[i].0 + self.allocations[i].1,
    {
        choose|i: int|
            0 <= i < self.allocations.len() && (#[trigger] self.allocations[i]).0 <= at && at + len
                <= self.allocations[i].0 + self.allocations[i].1
    }

    /// A byte of no array, or two bytes of two: no array has the whole range.
    proof fn lemma_no_part(self, at: int, len: int)
        requires
            len > 0 && (forall|a: int| at <= a < at + len ==> #[trigger] self.of.contains_key(a))
                ==> exists|a: int|
                at <= a < at + len && (#[trigger] self.of[a]).id != self.of[at].id,
        ensures
            forall|id: LaidId| !#[trigger] self.is_part(at, len, id),
    {
        assert forall|id: LaidId| !#[trigger] self.is_part(at, len, id) by {
            reveal(RangeView::is_part);
            if self.is_part(at, len, id) {
                assert(self.of.contains_key(at));
                let a = choose|a: int|
                    at <= a < at + len && (#[trigger] self.of[a]).id != self.of[at].id;
                assert(self.of.contains_key(a));
            }
        }
    }

    /// Whether `id` is above every number before it.
    // verus-lint: allow(no-new-open-spec): what RangeMap::lay asks of a number, which its caller has to see
    pub open spec fn is_new(self, id: LaidId) -> bool {
        self.newest matches Some(newest) ==> newest.0 < id.0
    }

    /// Whether every byte from `at` on, `len` of them, belongs to the array `id`.
    // verus-lint: allow(no-new-open-spec): what RangeMap::inside_one answers, which its caller has to see
    #[verifier::opaque]
    pub open spec fn is_part(self, at: int, len: int, id: LaidId) -> bool {
        len > 0 && forall|a: int|
            at <= a < at + len ==> #[trigger] self.of.contains_key(a) && self.of[a].id == id
    }

    /// Whether every byte from `at` on, `len` of them, belongs to the array `id`, which was laid
    /// over just these.
    // verus-lint: allow(no-new-open-spec): what RangeMap::whole answers, which its caller has to see
    #[verifier::opaque]
    pub open spec fn is_whole(self, at: int, len: int, id: LaidId) -> bool {
        len > 0 && forall|a: int|
            at <= a < at + len ==> #[trigger] self.of.contains_key(a) && self.of[a].id == id
                && self.of[a].at == at && self.of[a].len == len
    }
}

/// The allocations of one device, and the arrays that lie over them.
#[derive(Debug)]
pub struct RangeMap {
    /// In the order of their addresses, which is the order in which they were made.
    allocations: Vec<Allocation>,
    /// Where the next one begins.
    next: u64,
    /// The bytes that belong to an array.
    pieces: Pieces,
    /// The highest number that an array had.
    newest: Option<LaidId>,
}

impl RangeMap {
    /// What it says.
    pub closed spec fn view(&self) -> RangeView {
        RangeView {
            allocations: self.allocations@.map_values(|a: Allocation| (a.at as int, a.len as int)),
            of: self.pieces@,
            newest: self.newest,
        }
    }

    /// Its own order, which every value of the type has.
    #[verifier::type_invariant]
    spec fn right(&self) -> bool {
        &&& self.pieces.wf()
        &&& self.next >= GRAIN && self.next % GRAIN == 0
        &&& forall|i: int|
            0 <= i < self.allocations@.len() ==> (#[trigger] self.allocations@[i]).at
                + self.allocations@[i].len <= self.next && self.allocations@[i].at < self.next
        &&& forall|i: int, j: int|
            0 <= i < j < self.allocations@.len() ==> (#[trigger] self.allocations@[i]).at
                + self.allocations@[i].len <= (#[trigger] self.allocations@[j]).at
                && self.allocations@[i].at < self.allocations@[j].at
        &&& forall|a: int| #[trigger]
            self.pieces@.contains_key(a) ==> self.newest is Some && self.pieces@[a].id.0 <= (
            self.newest->0).0
    }

    /// A byte lies inside its array, and its array's number is no new one.
    pub proof fn lemma_byte(tracked &self, a: int)
        requires
            self@.of.contains_key(a),
        ensures
            0 <= self@.of[a].at <= a < self@.of[a].at + self@.of[a].len <= u64::MAX,
            !self@.is_new(self@.of[a].id),
    {
        use_type_invariant(self);
        self.pieces.lemma_in(a);
    }

    /// No allocation yet. Address 0 is never given.
    #[allow(clippy::new_without_default, reason = "a type with an invariant has no Default for Verus")]
    pub fn new() -> (r: Self)
        ensures
            r@ == (RangeView { allocations: Seq::empty(), of: IMap::empty(), newest: None }),
    {
        let r = RangeMap {
            allocations: Vec::new(),
            next: GRAIN,
            pieces: Pieces::new(),
            newest: None,
        };
        proof {
            assert(r@.allocations =~= Seq::empty());
        }
        r
    }

    /// `len` bytes that no allocation had before: the first address, a multiple of 256. An
    /// allocation of no bytes has an address of its own too.
    pub fn alloc(&mut self, len: u64) -> (r: Result<u64, RangeRefusal>)
        ensures
            r matches Ok(at) ==> {
                &&& at > 0 && at % 256 == 0 && at + len <= u64::MAX
                &&& forall|i: int|
                    0 <= i < old(self)@.allocations.len() ==> (#[trigger] old(
                        self,
                    )@.allocations[i]).0 < at && old(self)@.allocations[i].0 + old(
                        self,
                    )@.allocations[i].1 <= at
                &&& final(self)@ == RangeView {
                    allocations: old(self)@.allocations.push((at as int, len as int)),
                    ..old(self)@
                }
            },
            r matches Err(why) ==> why == RangeRefusal::NoAddresses && final(self)@ == old(self)@,
    {
        proof {
            use_type_invariant(&*self);
        }
        let at = self.next;
        let grains = if len == 0 {
            1
        } else {
            (len - 1) / GRAIN + 1
        };
        let Some(bytes) = grains.checked_mul(GRAIN) else {
            return Err(RangeRefusal::NoAddresses);
        };
        let Some(next) = at.checked_add(bytes) else {
            return Err(RangeRefusal::NoAddresses);
        };
        let mut had = RangeMap::new();
        core::mem::swap(self, &mut had);
        let mut allocations = had.allocations;
        let ghost before = allocations@;
        allocations.push(Allocation { at, len });
        proof {
            assert(next % 256 == 0) by {
                assert(bytes == grains * 256);
            }
            assert forall|i: int| 0 <= i < before.len() implies allocations@[i]
                == #[trigger] before[i] by {}
        }
        *self = RangeMap { allocations, next, pieces: had.pieces, newest: had.newest };
        proof {
            assert(self@.allocations =~= old(self)@.allocations.push((at as int, len as int)));
        }
        Ok(at)
    }

    /// Whether the `len` bytes from address `at` on lie in one allocation.
    pub fn inside(&self, at: u64, len: u64) -> (r: bool)
        ensures
            r == self@.inside(at as int, len as int),
            r ==> at + len <= u64::MAX,
    {
        self.allocation_of(at, len).is_some()
    }

    /// The same, for one who asks for many ranges in the order of their addresses: allocation
    /// `near` is looked at first, and is then the one behind that which was found. Nothing rests on
    /// it.
    pub fn inside_near(&self, at: u64, len: u64, near: &mut usize) -> (r: bool)
        ensures
            r == self@.inside(at as int, len as int),
            r ==> at + len <= u64::MAX,
    {
        if *near < self.allocations.len() {
            let own = self.allocations[*near];
            if own.at <= at && at - own.at <= own.len && len <= own.len - (at - own.at) {
                proof {
                    use_type_invariant(self);
                    assert(self@.allocations[*near as int] == (own.at as int, own.len as int));
                    assert(own.at + own.len <= self.next);
                }
                *near += 1;
                return true;
            }
        }
        match self.allocation_of(at, len) {
            Some(k) => {
                *near = k.saturating_add(1);
                true
            },
            None => false,
        }
    }

    /// The place of the allocation that the `len` bytes from address `at` on lie in.
    fn allocation_of(&self, at: u64, len: u64) -> (r: Option<usize>)
        ensures
            r is Some == self@.inside(at as int, len as int),
            r is Some ==> at + len <= u64::MAX,
    {
        let ghost l = self.allocations@;
        proof {
            use_type_invariant(self);
            assert forall|i: int| 0 <= i < l.len() implies #[trigger] self@.allocations[i] == (
                l[i].at as int,
                l[i].len as int,
            ) by {}
        }
        // The allocations before `low` begin at `at` or before it, those from `high` on after it.
        let mut low = 0;
        let mut high = self.allocations.len();
        while low < high
            invariant
                l == self.allocations@,
                low <= high <= l.len(),
                forall|i: int| 0 <= i < low ==> (#[trigger] l[i]).at <= at,
                forall|i: int| high <= i < l.len() ==> (#[trigger] l[i]).at > at,
            decreases high - low,
        {
            let middle = low + (high - low) / 2;
            proof {
                use_type_invariant(self);
                let m = middle as int;
                assert forall|i: int| 0 <= i < m implies (#[trigger] l[i]).at < l[m].at by {}
                assert forall|i: int| m < i < l.len() implies l[m].at < (#[trigger] l[i]).at by {}
            }
            if self.allocations[middle].at <= at {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        if low == 0 {
            return None;
        }
        let own = self.allocations[low - 1];
        let before = at - own.at;
        proof {
            let k = low - 1;
            assert(self@.allocations[k] == (own.at as int, own.len as int));
            if self@.inside(at as int, len as int) {
                let i = self@.lemma_allocation(at as int, len as int);
                assert(l[i].at <= at);
                assert(i <= k);
                if i < k {
                    assert(l[i].at + l[i].len <= l[k].at);
                }
            }
        }
        proof {
            use_type_invariant(self);
            assert(own.at + own.len <= self.next);
        }
        if before <= own.len && len <= own.len - before {
            Some(low - 1)
        } else {
            None
        }
    }

    /// Lays the new array `array` over the `len` bytes from address `at` on. It gives the arrays
    /// that have no byte left by this, each once: the caller gives them back to the device.
    pub fn lay(&mut self, at: u64, len: u64, array: LaidId) -> (r: Result<
        Vec<LaidId>,
        RangeRefusal,
    >)
        ensures
            r matches Ok(gone) ==> {
                &&& len > 0 && at + len <= u64::MAX
                &&& old(self)@.inside(at as int, len as int)
                &&& old(self)@.is_new(array)
                &&& final(self)@ == RangeView {
                    of: old(self)@.of.union_prefer_right(
                        span(at as int, at + len, Owned { id: array, at, len }),
                    ),
                    newest: Some(array),
                    ..old(self)@
                }
                &&& gone@.no_duplicates()
                &&& forall|id: LaidId| #[trigger]
                    gone@.contains(id) <==> lives(old(self)@.of, id) && !lives(final(self)@.of, id)
                &&& forall|id: LaidId| #[trigger] gone@.contains(id) ==> id.0 < array.0
            },
            r matches Err(why) ==> final(self)@ == old(self)@ && match why {
                RangeRefusal::Empty => len == 0,
                RangeRefusal::Outside => !old(self)@.inside(at as int, len as int),
                RangeRefusal::UsedId => !old(self)@.is_new(array),
                _ => false,
            },
    {
        if len == 0 {
            return Err(RangeRefusal::Empty);
        }
        if !self.inside(at, len) {
            return Err(RangeRefusal::Outside);
        }
        if !self.is_new(array) {
            return Err(RangeRefusal::UsedId);
        }
        proof {
            (&*self).lemma_inside(at as int, len as int);
        }
        Ok(self.put(at, len, array))
    }

    /// What lies over the `len` bytes from address `at` on. Of a range of no bytes: nothing.
    pub fn whole(&self, at: u64, len: u64) -> (r: LaidOver)
        ensures
            match r {
                LaidOver::One(id) => self@.is_whole(at as int, len as int, id),
                LaidOver::Nothing => forall|a: int|
                    at <= a < at + len ==> !#[trigger] self@.of.contains_key(a),
                LaidOver::Short => (exists|a: int|
                    at <= a < at + len && #[trigger] self@.of.contains_key(a)) && (exists|a: int|
                    at <= a < at + len && !#[trigger] self@.of.contains_key(a)),
                LaidOver::Mixed => len > 0 && (forall|a: int|
                    at <= a < at + len ==> #[trigger] self@.of.contains_key(a)) && forall|
                    id: LaidId,
                |
                    !#[trigger] self@.is_whole(at as int, len as int, id),
            },
    {
        proof {
            reveal(RangeView::is_whole);
            // The first byte tells two arrays from one.
            assert forall|id: LaidId| #[trigger] self@.is_whole(at as int, len as int, id) implies {
                &&& self@.of.contains_key(at as int)
                &&& self@.of[at as int].id == id && self@.of[at as int].at == at
                &&& self@.of[at as int].len == len
                &&& forall|a: int|
                    at <= a < at + len ==> (#[trigger] self@.of[a]).id == self@.of[at as int].id
            } by {
                assert(self@.of.contains_key(at as int));
                assert forall|a: int| at <= a < at + len implies (#[trigger] self@.of[a]).id
                    == self@.of[at as int].id by {
                    assert(self@.of.contains_key(a));
                }
            }
        }
        match self.owner(at, len) {
            Owner::Nobody => LaidOver::Nothing,
            Owner::Partly => LaidOver::Short,
            Owner::One(of) if of.at == at && of.len == len => LaidOver::One(of.id),
            Owner::One(_) | Owner::Several => LaidOver::Mixed,
        }
    }

    /// The one array that all the `len` bytes from address `at` on belong to, and where in it they
    /// begin. `None` when there is no such array, and for a range of no bytes.
    #[allow(clippy::manual_map, reason = "Verus has no specification for Option::map with a closure")]
    pub fn inside_one(&self, at: u64, len: u64) -> (r: Option<Inside>)
        ensures
            r matches Some(i) ==> len > 0 && forall|a: int|
                at <= a < at + len ==> #[trigger] self@.of.contains_key(a) && self@.of[a].id == i.id
                    && self@.of[a].at + i.offset == at && i.offset + len <= self@.of[a].len,
            r is None ==> forall|id: LaidId| !#[trigger] self@.is_part(at as int, len as int, id),
    {
        let whose = self.one(at, len);
        proof {
            if whose is Some {
                assert forall|a: int| at <= a < at + len implies #[trigger] self@.of.contains_key(a)
                    && self@.of[a] == whose->0 by {
                    assert(self@.of.contains_key(a));
                }
            }
        }
        match whose {
            Some(of) => Some(Inside { id: of.id, offset: at - of.at }),
            None => None,
        }
    }

    /// The array that has all of the `len` bytes from address `at` on, as it was laid.
    pub fn one(&self, at: u64, len: u64) -> (r: Option<Owned>)
        ensures
            r matches Some(of) ==> len > 0 && of.at <= at && at + len <= of.at + of.len && forall|
                a: int,
            |
                at <= a < at + len ==> #[trigger] self@.of.contains_key(a) && self@.of[a] == of,
            r is None ==> forall|id: LaidId| !#[trigger] self@.is_part(at as int, len as int, id),
    {
        proof {
            use_type_invariant(self);
        }
        match self.owner(at, len) {
            Owner::One(of) => {
                proof {
                    assert(self@.of.contains_key(at as int));
                    assert(self@.of.contains_key(at + len - 1));
                    self.pieces.lemma_in(at as int);
                    self.pieces.lemma_in(at + len - 1);
                    assert(of.at <= at && at + len <= of.at + of.len);
                }
                Some(of)
            },
            Owner::Nobody => {
                proof {
                    if len > 0 {
                        assert(!self@.of.contains_key(at as int));
                    }
                    self@.lemma_no_part(at as int, len as int);
                }
                None
            },
            Owner::Partly | Owner::Several => {
                proof {
                    self@.lemma_no_part(at as int, len as int);
                }
                None
            },
        }
    }

    /// The parts of the `len` bytes from address `at` on that belong to an array, by their
    /// addresses. Bytes of no array are in none of them.
    pub fn pieces(&self, at: u64, len: u64) -> (parts: Vec<PieceOver>)
        ensures
            forall|k: int|
                0 <= k < parts@.len() ==> part_of(
                    self@.of,
                    at as int,
                    at + len,
                    #[trigger] parts@[k],
                ),
            forall|j: int, k: int|
                0 <= j < k < parts@.len() ==> (#[trigger] parts@[j]).at + parts@[j].len <= (
                #[trigger] parts@[k]).at,
            forall|a: int| #[trigger]
                self@.of.contains_key(a) && at <= a < at + len ==> in_parts(parts@, a),
    {
        proof {
            use_type_invariant(self);
        }
        // No byte past the greatest number belongs to an array.
        let to = at.saturating_add(len);
        let parts = self.pieces.within(at, to);
        proof {
            assert forall|k: int| 0 <= k < parts@.len() implies part_of(
                self@.of,
                at as int,
                at + len,
                #[trigger] parts@[k],
            ) by {
                reveal(part_of);
                assert(part_of(self@.of, at as int, to as int, parts@[k]));
            }
            assert forall|a: int| #[trigger]
                self@.of.contains_key(a) && at <= a < at + len implies in_parts(parts@, a) by {
                self.pieces.lemma_in(a);
            }
        }
        parts
    }

    /// A range inside an allocation ends at a number.
    proof fn lemma_inside(tracked &self, at: int, len: int)
        requires
            self@.inside(at, len),
        ensures
            at + len <= u64::MAX,
    {
        use_type_invariant(self);
        let i = self@.lemma_allocation(at, len);
        assert(self@.allocations[i].0 == self.allocations@[i].at);
        assert(self@.allocations[i].1 == self.allocations@[i].len);
    }

    /// Lays `array` over a range that ends at a number.
    fn put(&mut self, at: u64, len: u64, array: LaidId) -> (gone: Vec<LaidId>)
        requires
            old(self)@.is_new(array),
            len > 0,
            at + len <= u64::MAX,
        ensures
            final(self)@ == (RangeView {
                of: old(self)@.of.union_prefer_right(
                    span(at as int, at + len, Owned { id: array, at, len }),
                ),
                newest: Some(array),
                ..old(self)@
            }),
            gone@.no_duplicates(),
            forall|id: LaidId| #[trigger]
                gone@.contains(id) <==> lives(old(self)@.of, id) && !lives(final(self)@.of, id),
            forall|id: LaidId| #[trigger] gone@.contains(id) ==> id.0 < array.0,
    {
        let to = at + len;
        let ghost m0 = self@.of;
        proof {
            use_type_invariant(&*self);
        }
        let mut had = RangeMap::new();
        core::mem::swap(self, &mut had);
        let mut pieces = had.pieces;
        let of = Owned { id: array, at, len };
        proof {
            if lives(m0, array) {
                let a = lemma_byte_of(m0, array);
            }
        }
        let gone = pieces.lay(Piece { from: at, to, of });
        proof {
            // Every number is still at most the highest one.
            assert forall|a: int| #[trigger] pieces@.contains_key(a) implies pieces@[a].id.0
                <= array.0 by {
                if !(at <= a < to) {
                    assert(m0.contains_key(a) && pieces@[a] == m0[a]);
                }
            }
        }
        *self =
        RangeMap { allocations: had.allocations, next: had.next, pieces, newest: Some(array) };
        proof {
            assert forall|id: LaidId| #[trigger] gone@.contains(id) implies id.0 < array.0 by {
                let a = lemma_byte_of(m0, id);
            }
        }
        gone
    }

    fn is_new(&self, id: LaidId) -> (r: bool)
        ensures
            r == self@.is_new(id),
    {
        match self.newest {
            None => true,
            Some(newest) => newest.0 < id.0,
        }
    }

    fn owner(&self, at: u64, len: u64) -> (r: Owner)
        ensures
            match r {
                Owner::Nobody => forall|a: int|
                    at <= a < at + len ==> !#[trigger] self@.of.contains_key(a),
                Owner::Partly => (exists|a: int|
                    at <= a < at + len && #[trigger] self@.of.contains_key(a)) && (exists|a: int|
                    at <= a < at + len && !#[trigger] self@.of.contains_key(a)),
                Owner::Several => len > 0 && (forall|a: int|
                    at <= a < at + len ==> #[trigger] self@.of.contains_key(a)) && (exists|a: int|
                    at <= a < at + len && (#[trigger] self@.of[a]).id != self@.of[at as int].id),
                Owner::One(of) => len > 0 && at + len <= u64::MAX && forall|a: int|
                    at <= a < at + len ==> #[trigger] self@.of.contains_key(a) && self@.of[a] == of,
            },
    {
        let sum = at.checked_add(len);
        let to = sum.unwrap_or(u64::MAX);
        proof {
            use_type_invariant(self);
            assert forall|a: int| a >= u64::MAX implies !#[trigger] self@.of.contains_key(a) by {
                if self@.of.contains_key(a) {
                    self.pieces.lemma_in(a);
                }
            }
        }
        if at >= to {
            return Owner::Nobody;
        }
        let r = self.pieces.owner(at, to);
        if sum.is_none() {
            // The range has a last byte that no allocation has.
            proof {
                assert(!self@.of.contains_key(u64::MAX as int));
                assert(at <= at as int);
            }
            match r {
                Owner::Nobody => Owner::Nobody,
                _ => {
                    proof {
                        assert(exists|a: int|
                            at <= a < at + len && #[trigger] self@.of.contains_key(a)) by {
                            if !(r is Partly) {
                                assert(self@.of.contains_key(at as int));
                            }
                        }
                    }
                    Owner::Partly
                },
            }
        } else {
            r
        }
    }
}

} // verus!
