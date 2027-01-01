//! **Which row of a step puts back which pair of positions**: the store of latents by numbers
//! alone, without a program.
//!
//! The pool of latents lies in pairs of positions, and a store writes whole pairs. So a row brings
//! back the other position of its pair too: as another row of the step stores it, or as it was. Of
//! two rows that have the two positions of one pair the one with the first position puts the pair
//! back for both, and the other stores nothing. So no pair comes twice (`lemma_places_apart`), and
//! behind the store each position has the numbers of the row whose slot it is, or those that it had
//! (`lemma_left_at`).
//!
//! It asks nothing of how many numbers a position has or what they are.
use crate::meaning::num::HloNum;
use vstd::prelude::*;

verus! {

/// One step's store on one chip.
pub ghost struct PairStore {
    /// The rows of the step.
    pub rows: int,
    /// The position at which a row is stored, or a negative number for none.
    pub slot: spec_fn(int) -> int,
    /// Number `e` of what row `r` stores.
    pub new: spec_fn(int, int) -> HloNum,
    /// Number `e` of what position `p` had.
    pub was: spec_fn(int, int) -> HloNum,
}

impl PairStore {
    /// Row `r` is stored at position `p`.
    // verus-lint: allow(no-new-open-spec): the store by numbers, which its proof unfolds
    pub open spec fn has(self, r: int, p: int) -> bool {
        0 <= r < self.rows && (self.slot)(r) == p
    }

    /// No two rows are stored at one position.
    #[verifier::opaque]
    pub open spec fn apart(self) -> bool {
        forall|r: int, q: int, p: int|
            0 <= p && #[trigger] self.has(r, p) && #[trigger] self.has(q, p) ==> r == q
    }

    /// The other position of the pair in which row `r` is stored.
    // verus-lint: allow(no-new-open-spec): the store by numbers, which its proof unfolds
    pub open spec fn beside(self, r: int) -> int {
        if (self.slot)(r) % 2 == 0 {
            (self.slot)(r) + 1
        } else {
            (self.slot)(r) - 1
        }
    }

    /// Some row is stored at position `p`.
    #[verifier::opaque]
    pub open spec fn taken(self, p: int) -> bool {
        exists|r: int| #[trigger] self.has(r, p)
    }

    /// The row that is.
    #[verifier::opaque]
    pub open spec fn whose(self, p: int) -> int {
        self.found(p, self.rows as nat)
    }

    /// The last of the first `n` rows that is stored at position `p`; -1 for none.
    // verus-lint: allow(no-new-open-spec): the store by numbers, which its proof unfolds
    pub open spec fn found(self, p: int, n: nat) -> int
        decreases n,
    {
        if n == 0 {
            -1
        } else if self.has(n - 1, p) {
            n - 1
        } else {
            self.found(p, (n - 1) as nat)
        }
    }

    /// Another row puts back the pair of row `r`: the one with its first position.
    // verus-lint: allow(no-new-open-spec): the store by numbers, which its proof unfolds
    pub open spec fn yields(self, r: int) -> bool {
        (self.slot)(r) % 2 == 1 && self.taken(self.beside(r))
    }

    /// The pair that row `r` puts back, or a negative number of its own for none.
    // verus-lint: allow(no-new-open-spec): the store by numbers, which its proof unfolds
    pub open spec fn place(self, r: int) -> int {
        if (self.slot)(r) < 0 || self.yields(r) {
            -1 - r
        } else {
            (self.slot)(r) / 2
        }
    }

    /// Number `e` that row `r` brings for the first (`half` 0) or the second position of its pair.
    // verus-lint: allow(no-new-open-spec): the store by numbers, which its proof unfolds
    pub open spec fn brings(self, r: int, half: int, e: int) -> HloNum {
        let other = self.beside(r);
        if half == (self.slot)(r) % 2 {
            (self.new)(r, e)
        } else if self.taken(other) {
            (self.new)(self.whose(other), e)
        } else {
            (self.was)(other, e)
        }
    }

    /// **Number `e` of position `p` behind the store.**
    // verus-lint: allow(no-new-open-spec): the store by numbers, which its proof unfolds
    pub open spec fn after(self, p: int, e: int) -> HloNum {
        if self.taken(p) {
            (self.new)(self.whose(p), e)
        } else {
            (self.was)(p, e)
        }
    }
}

/// A row that is stored there is found.
proof fn lemma_found(s: PairStore, r: int, p: int, n: nat)
    requires
        s.has(r, p) && r < n,
    ensures
        s.has(s.found(p, n), p),
    decreases n,
{
    if !s.has(n - 1, p) {
        lemma_found(s, r, p, (n - 1) as nat);
    }
}

/// Where a row is stored, that row is.
pub proof fn lemma_taken(s: PairStore, p: int)
    requires
        s.taken(p),
    ensures
        s.has(s.whose(p), p),
{
    reveal(PairStore::taken);
    reveal(PairStore::whose);
    let r = choose|r: int| #[trigger] s.has(r, p);
    lemma_found(s, r, p, s.rows as nat);
}

/// The row that is stored at a position is the one.
pub proof fn lemma_whose(s: PairStore, r: int, p: int)
    requires
        s.apart() && 0 <= p && s.has(r, p),
    ensures
        s.taken(p) && s.whose(p) == r,
{
    reveal(PairStore::apart);
    assert(s.taken(p)) by {
        reveal(PairStore::taken);
    }
    lemma_taken(s, p);
}

/// **No two rows put back one pair**, and a row that puts none back has a number that no other has.
pub proof fn lemma_places_apart(s: PairStore, r: int, q: int)
    requires
        s.apart(),
        0 <= r < s.rows && 0 <= q < s.rows && r != q,
    ensures
        s.place(r) != s.place(q),
{
    if 0 <= s.place(r) && s.place(r) == s.place(q) {
        let (a, b) = ((s.slot)(r), (s.slot)(q));
        assert(s.has(r, a) && s.has(q, b));
        if a == b {
            lemma_whose(s, r, a);
            lemma_whose(s, q, a);
        } else if a % 2 == 1 {
            assert(b == s.beside(r));
            lemma_whose(s, q, b);
        } else {
            assert(a == s.beside(q));
            lemma_whose(s, r, a);
        }
    }
}

/// **What position `p` has behind the store**, as its pair has it: where a row puts the pair back,
/// what that row brings for the position; where none does, what was there. Both are `after`.
pub proof fn lemma_left_at(s: PairStore, p: int, e: int)
    requires
        s.apart() && 0 <= p,
    ensures
        forall|r: int|
            0 <= r < s.rows && #[trigger] s.place(r) == p / 2 ==> s.brings(r, p % 2, e) == s.after(
                p,
                e,
            ),
        (forall|r: int| 0 <= r < s.rows ==> #[trigger] s.place(r) != p / 2) ==> s.after(p, e) == (
        s.was)(p, e),
{
    assert forall|r: int| 0 <= r < s.rows && #[trigger] s.place(r) == p / 2 implies s.brings(
        r,
        p % 2,
        e,
    ) == s.after(p, e) by {
        let a = (s.slot)(r);
        assert(0 <= a && a / 2 == p / 2);
        if a % 2 == p % 2 {
            assert(a == p);
            assert(s.has(r, p));
            lemma_whose(s, r, p);
        } else {
            assert(p == s.beside(r));
        }
    }
    if s.taken(p) {
        let r = s.whose(p);
        lemma_taken(s, p);
        if s.yields(r) {
            // The row with the pair's first position puts it back.
            let q = s.whose(p - 1);
            lemma_taken(s, p - 1);
            assert((s.slot)(q) % 2 == 0 && s.place(q) == p / 2);
        } else {
            assert(s.place(r) == p / 2);
        }
    }
}

} // verus!
