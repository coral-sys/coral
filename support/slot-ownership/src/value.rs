//! **What a region is and what it may hold**: an opaque handle (`SlotRegion`) and the logical value
//! of a store (`RegionValue`), with the one order on it that the leases need: a holder may forget a
//! part of a value, never invent one.
use vstd::prelude::*;

verus! {

/// A region of memory that one lease speaks of: one unit of a store in device memory, or one place
/// of a kind of host memory. Its fields are closed, so a region can later become a range that
/// splits and joins with no change to a caller.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub ghost struct SlotRegion {
    space: nat,
    first: int,
    second: int,
}

impl SlotRegion {
    /// Unit `unit` of store `store`, in device memory. Each store of a session has units of its
    /// own, so two stores never name one region.
    pub closed spec fn device(store: int, unit: int) -> SlotRegion {
        SlotRegion { space: 0, first: store, second: unit }
    }

    /// Place `place` of host memory of kind `kind`.
    pub closed spec fn host(kind: int, place: int) -> SlotRegion {
        SlotRegion { space: 1, first: kind, second: place }
    }

    /// The region is in device memory: a launch may use it. No launch uses a host place; only
    /// work on another queue (a copy out, a restore) does.
    pub closed spec fn on_device(self) -> bool {
        self.space == 0
    }

    /// Two regions are one only if they are of the same memory and have the same numbers.
    pub proof fn lemma_apart(s: int, u: int, t: int, v: int)
        ensures
            (SlotRegion::device(s, u) == SlotRegion::device(t, v)) == (s == t && u == v),
            (SlotRegion::host(s, u) == SlotRegion::host(t, v)) == (s == t && u == v),
            SlotRegion::device(s, u) != SlotRegion::host(t, v),
    {
    }

    /// A unit of a store is in device memory, a host place is not.
    pub proof fn lemma_on_device(s: int, u: int)
        ensures
            SlotRegion::device(s, u).on_device(),
            !SlotRegion::host(s, u).on_device(),
    {
    }
}

/// **The logical value of a store's region**, as a lease carries it. `within(larger)`: this value
/// is `larger` with some parts forgotten (a draft step that was rejected). `empty()` is what a
/// region holds when it is given out anew.
pub trait RegionValue: Sized {
    /// What a region holds when it is given out anew: nothing.
    spec fn empty() -> Self;

    /// This value is `larger`, with some parts of it forgotten.
    spec fn within(self, larger: Self) -> bool;

    /// Forgetting nothing is allowed.
    proof fn lemma_within_refl(a: Self)
        ensures
            a.within(a),
    ;

    /// Forgetting twice is forgetting once.
    proof fn lemma_within_trans(a: Self, b: Self, c: Self)
        requires
            a.within(b),
            b.within(c),
        ensures
            a.within(c),
    ;
}

/// **The value of a region of cells**: the step whose value each cell holds. Forgetting drops
/// cells; it never changes the step of a cell that stays.
impl<S> RegionValue for Map<int, S> {
    open spec fn empty() -> Self {
        Map::empty()
    }

    open spec fn within(self, larger: Self) -> bool {
        self <= larger
    }

    proof fn lemma_within_refl(a: Self) {
    }

    proof fn lemma_within_trans(a: Self, b: Self, c: Self) {
        assert forall|k: int| #[trigger] a.dom().contains(k) implies c.dom().contains(k) && a[k]
            == c[k] by {
            assert(b.dom().contains(k));
        }
    }
}

} // verus!
