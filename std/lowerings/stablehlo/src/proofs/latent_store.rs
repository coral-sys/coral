//! **What the calls that store a step's latents make** (`crate::emit::latent::pairs`), and that
//! each position of the pool then has its row's numbers or those that it had
//! ([`crate::proofs::latent_pairs`]).
//!
//! It is said of one chip's part of the pool, as the pairs of positions one behind the other, and
//! of the places in it: an integer for each row, -1 for none. No size is a number here, and it is
//! said of integers, so it holds in both readings of a program.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Fold, Number, Order, Ty};
use crate::ir::Element;
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    greedy::lemma_row_folded,
    latent_pairs::*,
    picked::lemma_row_taken,
    rows::cell,
    store::{
        lemma_back, lemma_flat_four, lemma_flat_more, lemma_flat_one, lemma_put,
        lemma_put_elsewhere, slot_of,
    },
    store_once::own_places,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    mul::{lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_distributive_add_other_way},
    power2::lemma2_to64,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The arrays
/// The sizes of a store into one chip's part of a pool.
pub ghost struct PairSizes {
    /// The rows of the step.
    pub rows: u64,
    /// The pairs of positions that the part has.
    pub pairs: u64,
    /// Numbers that a position has room for.
    pub wide: u64,
    /// Numbers of a row's latent, which are the first.
    pub latent: u64,
    /// Numbers of its key, behind them.
    pub key: u64,
    /// The integers of the pool.
    pub element: Element,
}

/// What the calls are given.
pub ghost struct PairArrays {
    /// The part, `[pairs, 2, wide]`.
    pub flat: HloMeaning,
    /// The place of each row in it, or -1.
    pub at: HloMeaning,
    /// Each row's latent.
    pub latents: HloMeaning,
    /// Each row's key.
    pub keys: HloMeaning,
}

impl PairSizes {
    /// Integers, and few enough that an i32 numbers each row and each position.
    #[verifier::opaque]
    pub open spec fn fit(self) -> bool {
        &&& !float_format(self.element) && self.latent + self.key <= self.wide
        &&& 1 <= self.pairs && 2 * self.pairs <= i32::MAX && self.rows <= i32::MAX
    }

    /// One integer a row.
    // verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
    pub open spec fn list(self) -> Ty {
        Ty { element: Element::I32, shape: seq![self.rows] }
    }

    /// One truth value a row.
    // verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
    pub open spec fn flags(self) -> Ty {
        Ty { element: Element::Bool, shape: seq![self.rows] }
    }

    /// `many` integers of the pool a row.
    // verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
    pub open spec fn line(self, many: u64) -> Ty {
        Ty { element: self.element, shape: seq![self.rows, many] }
    }

    /// One truth value for each number of a row's position.
    // verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
    pub open spec fn marks(self) -> Ty {
        Ty { element: Element::Bool, shape: seq![self.rows, self.wide] }
    }

    /// A value for each two rows.
    // verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
    pub open spec fn table(self, element: Element) -> Ty {
        Ty { element, shape: seq![self.rows, self.rows] }
    }

    /// `many` positions a row.
    // verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
    pub open spec fn halves(self, many: u64) -> Ty {
        Ty { element: self.element, shape: seq![self.rows, many, self.wide] }
    }

    /// The pairs one behind the other.
    // verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
    pub open spec fn flat(self) -> Ty {
        Ty { element: self.element, shape: seq![self.pairs, 2, self.wide] }
    }
}

impl PairArrays {
    /// They have their sizes in run `w`.
    #[verifier::opaque]
    pub open spec fn typed(self, s: PairSizes, w: RunStart) -> bool {
        &&& (self.flat)(w).ty == s.flat() && (self.at)(w).ty == s.list()
        &&& (self.latents)(w).ty == s.line(s.latent) && (self.keys)(w).ty == s.line(s.key)
    }
}

/// **What is asked of the places on chip `c`**: each is a position of the part or -1, and no two
/// rows have one position.
#[verifier::opaque]
pub open spec fn placed_once(at: HloValue, c: int, s: PairSizes) -> bool {
    &&& forall|r: int|
        0 <= r < s.rows ==> (#[trigger] index_at(at, c, r)) is Int && -1 <= slot_of(at, c, r) < 2
            * s.pairs
    &&& forall|r: int, q: int|
        0 <= r < s.rows && 0 <= q < s.rows && r != q && #[trigger] index_at(at, c, r)
            == #[trigger] index_at(at, c, q) ==> slot_of(at, c, r) == -1
}

// ---------------------------------------------------------------- What the calls make
/// One integer everywhere.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn each(n: i64, to: Ty) -> HloMeaning {
    means::constant(Number::Int(n), to)
}

/// Whether a row's place is the second of its pair.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn is_second_by(s: PairSizes, at: HloMeaning) -> HloMeaning {
    let one = each(1i64, s.list());
    means::compare(
        Order::Eq,
        means::binary(BinaryOperation::And, at, one, s.list()),
        one,
        s.flags(),
    )
}

/// The row of the step that is stored at the other position of the pair; -1 where none is.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn other_by(s: PairSizes, at: HloMeaning) -> HloMeaning {
    means::reduce(Fold::Maximum, seq![1usize], whose_by(s, at), s.list())
}

/// For each two rows the second one's number where it is that row, else -1.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn whose_by(s: PairSizes, at: HloMeaning) -> HloMeaning {
    let t = s.table(Element::I32);
    let other = means::binary(BinaryOperation::Xor, at, each(1i64, s.list()), s.list());
    means::select(
        means::compare(
            Order::Eq,
            means::broadcast(seq![1usize], at, t),
            means::broadcast(seq![0usize], other, t),
            s.table(Element::Bool),
        ),
        means::iota(1, t),
        each(-1i64, t),
        t,
    )
}

/// Whether there is one.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn has_other_by(s: PairSizes, at: HloMeaning) -> HloMeaning {
    means::compare(Order::Ge, other_by(s, at), each(0i64, s.list()), s.flags())
}

/// The pair of a row's place.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn pair_by(s: PairSizes, at: HloMeaning) -> HloMeaning {
    means::binary(BinaryOperation::ShiftRightLogical, at, each(1i64, s.list()), s.list())
}

/// What the first (`k` 0) or the second position of that pair had.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn had_by(s: PairSizes, a: PairArrays, k: u64) -> HloMeaning {
    means::reshape(
        means::slice(
            seq![0u64, k, 0u64],
            means::take_rows(a.flat, pair_by(s, a.at), s.halves(2)),
            s.halves(1),
        ),
        s.line(s.wide),
    )
}

/// A row's flag at each number of its position.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn marks_by(s: PairSizes, x: HloMeaning) -> HloMeaning {
    means::broadcast(seq![0usize], x, s.marks())
}

/// What a row's own position had.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn own_by(s: PairSizes, a: PairArrays) -> HloMeaning {
    means::select(
        marks_by(s, is_second_by(s, a.at)),
        had_by(s, a, 1),
        had_by(s, a, 0),
        s.line(s.wide),
    )
}

/// What a row's own position gets: the latent, the key, and behind them what was there.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn line_by(s: PairSizes, a: PairArrays) -> HloMeaning {
    let stored = (s.latent + s.key) as u64;
    let fresh = seq![a.latents, a.keys];
    let parts = if stored < s.wide {
        fresh.push(means::slice(seq![0u64, stored], own_by(s, a), s.line((s.wide - stored) as u64)))
    } else {
        fresh
    };
    means::concatenate(1, parts, s.line(s.wide))
}

/// What the other position gets: another row's numbers, or what was there.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn beside_by(s: PairSizes, a: PairArrays) -> HloMeaning {
    means::select(
        marks_by(s, has_other_by(s, a.at)),
        means::take_rows(line_by(s, a), other_by(s, a.at), s.line(s.wide)),
        means::select(
            marks_by(s, is_second_by(s, a.at)),
            had_by(s, a, 0),
            had_by(s, a, 1),
            s.line(s.wide),
        ),
        s.line(s.wide),
    )
}

/// The pair as a row puts it back.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn both_by(s: PairSizes, a: PairArrays) -> HloMeaning {
    let second = marks_by(s, is_second_by(s, a.at));
    let (own, beside, line) = (line_by(s, a), beside_by(s, a), s.line(s.wide));
    means::concatenate(
        1,
        seq![
            means::reshape(means::select(second, beside, own, line), s.halves(1)),
            means::reshape(means::select(second, own, beside, line), s.halves(1)),
        ],
        s.halves(2),
    )
}

/// The pair that a row puts back; -1 where another row does or the row is stored nowhere.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn puts_by(s: PairSizes, at: HloMeaning) -> HloMeaning {
    let none = each(-1i64, s.list());
    means::select(
        means::binary(BinaryOperation::And, is_second_by(s, at), has_other_by(s, at), s.flags()),
        none,
        means::select(
            means::compare(Order::Ge, at, each(0i64, s.list()), s.flags()),
            pair_by(s, at),
            none,
            s.list(),
        ),
        s.list(),
    )
}

/// **The pairs of the part behind the store.**
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn left_by(s: PairSizes, a: PairArrays) -> HloMeaning {
    means::put_rows_all_differ(
        a.flat,
        own_places(puts_by(s, a.at), s.rows),
        both_by(s, a),
        s.flat(),
    )
}

// ---------------------------------------------------------------- By numbers
/// The store of a run on chip `c`, by numbers.
// verus-lint: allow(no-new-open-spec): the view, which its users unfold
pub open spec fn store_of(s: PairSizes, a: PairArrays, w: RunStart, c: int) -> PairStore {
    PairStore {
        rows: s.rows as int,
        slot: |r: int| slot_of((a.at)(w), c, r),
        new: |r: int, e: int| cell(line_by(s, a)(w), c, r, e),
        was: |p: int, e: int| ((a.flat)(w).at)(c, seq![p / 2, p % 2, e]),
    }
}

/// What is asked of one row in one run.
// verus-lint: allow(no-new-open-spec): the shared premise of the lemmas below
pub(crate) open spec fn asked(
    s: PairSizes,
    a: PairArrays,
    w: RunStart,
    (c, r): (int, int),
) -> bool {
    &&& s.fit() && a.typed(s, w) && placed_once((a.at)(w), c, s) && 0 <= r < s.rows
}

/// No two rows are stored at one position, and each place is known.
pub(crate) proof fn lemma_places_known(s: PairSizes, a: PairArrays, w: RunStart, (c, r): (int, int))
    requires
        asked(s, a, w, (c, r)),
    ensures
        store_of(s, a, w, c).apart(),
        index_at((a.at)(w), c, r) == HloNum::Int((store_of(s, a, w, c).slot)(r)),
        -1 <= (store_of(s, a, w, c).slot)(r) < 2 * s.pairs,
{
    let d = store_of(s, a, w, c);
    reveal(placed_once);
    reveal(PairStore::apart);
    assert(index_at((a.at)(w), c, r) is Int);
    assert forall|r: int, q: int, p: int|
        0 <= p && #[trigger] d.has(r, p) && #[trigger] d.has(q, p) implies r == q by {
        assert(index_at((a.at)(w), c, r) is Int && index_at((a.at)(w), c, q) is Int);
        assert(index_at((a.at)(w), c, r) == index_at((a.at)(w), c, q));
    }
}

/// The three operations on the bits of a place.
proof fn lemma_bits(n: int)
    requires
        -1 <= n <= i32::MAX,
    ensures
        two(BinaryOperation::And, Element::I32, HloNum::Int(n), HloNum::Int(1)) == HloNum::Int(
            n % 2,
        ),
        two(BinaryOperation::Xor, Element::I32, HloNum::Int(n), HloNum::Int(1)) == HloNum::Int(
            if n % 2 == 0 {
                n + 1
            } else {
                n - 1
            },
        ),
        two(BinaryOperation::ShiftRightLogical, Element::I32, HloNum::Int(n), HloNum::Int(1))
            == HloNum::Int(
            if n < 0 {
                i32::MAX as int
            } else {
                n / 2
            },
        ),
{
    reveal(two);
    reveal(two_integers);
    lemma2_to64();
    let p = pattern(Element::I32, n);
    let u = p as u64;
    assert(p == if n < 0 {
        0xFFFF_FFFF
    } else {
        n
    });
    assert(u & 1u64 == u % 2) by (bit_vector);
    assert(u % 2 == 0 ==> u ^ 1u64 == add(u, 1)) by (bit_vector);
    assert(u % 2 == 1 ==> u ^ 1u64 == sub(u, 1)) by (bit_vector);
}

/// A row's place is the second of its pair where it is odd.
proof fn lemma_is_second(s: PairSizes, a: PairArrays, w: RunStart, (c, r): (int, int))
    requires
        asked(s, a, w, (c, r)),
    ensures
        index_at(is_second_by(s, a.at)(w), c, r) == truth((store_of(s, a, w, c).slot)(r) % 2 == 1),
{
    lemma_places_known(s, a, w, (c, r));
    reveal(PairSizes::fit);
    lemma_bits((store_of(s, a, w, c).slot)(r));
    reveal(number);
    reveal(compared);
}

/// The pair of a row's place.
proof fn lemma_pair(s: PairSizes, a: PairArrays, w: RunStart, (c, r): (int, int))
    requires
        asked(s, a, w, (c, r)),
    ensures
        ({
            let n = (store_of(s, a, w, c).slot)(r);
            index_at(pair_by(s, a.at)(w), c, r) == HloNum::Int(
                if n < 0 {
                    i32::MAX as int
                } else {
                    n / 2
                },
            )
        }),
{
    lemma_places_known(s, a, w, (c, r));
    reveal(PairSizes::fit);
    lemma_bits((store_of(s, a, w, c).slot)(r));
    reveal(number);
}

/// The largest of numbers that are -1 but for one, which is its own place.
pub(crate) proof fn lemma_only_one(g: spec_fn(int) -> HloNum, q: int, n: int)
    requires
        1 <= n && -1 <= q,
        forall|k: int|
            0 <= k < n ==> #[trigger] g(k) == HloNum::Int(
                if k == q {
                    q
                } else {
                    -1
                },
            ),
    ensures
        folded(Fold::Maximum, Element::I32, g, n) == HloNum::Int(
            if q < n {
                q
            } else {
                -1
            },
        ),
    decreases n,
{
    assert(g(n - 1) == HloNum::Int(
        if n - 1 == q {
            q
        } else {
            -1
        },
    ));
    if n > 1 {
        lemma_only_one(g, q, n - 1);
        reveal(two);
        reveal(two_integers);
    }
}

/// The row that is stored beside, or -1.
// verus-lint: allow(no-new-open-spec): a name for the lemmas below
pub(crate) open spec fn row_beside(d: PairStore, r: int) -> int {
    if d.taken(d.beside(r)) {
        d.whose(d.beside(r))
    } else {
        -1
    }
}

/// It is one of the step's rows, and it is stored there.
pub(crate) proof fn lemma_row_beside(d: PairStore, r: int, k: int)
    requires
        d.apart() && 0 <= k < d.rows,
        -1 <= (d.slot)(r) && -1 <= (d.slot)(k),
    ensures
        -1 <= row_beside(d, r) < d.rows || !d.taken(d.beside(r)),
        d.taken(d.beside(r)) ==> d.has(row_beside(d, r), d.beside(r)),
        (d.slot)(k) == d.beside(r) <==> k == row_beside(d, r),
{
    let p = d.beside(r);
    if d.taken(p) {
        lemma_taken(d, p);
    }
    if (d.slot)(k) == p {
        assert(d.has(k, p));
        assert(0 <= p);
        lemma_whose(d, k, p);
    }
}

/// Which row of the step has the other position of the pair.
proof fn lemma_other(s: PairSizes, a: PairArrays, w: RunStart, (c, r): (int, int))
    requires
        asked(s, a, w, (c, r)),
    ensures
        index_at(other_by(s, a.at)(w), c, r) == HloNum::Int(row_beside(store_of(s, a, w, c), r)),
{
    let (d, t) = (store_of(s, a, w, c), s.table(Element::I32));
    let q = row_beside(d, r);
    let x = whose_by(s, a.at);
    let g = |k: int| cell(x(w), c, r, k);
    lemma_places_known(s, a, w, (c, r));
    reveal(PairSizes::fit);
    lemma_row_beside(d, r, r);
    assert forall|k: int| 0 <= k < s.rows implies #[trigger] g(k) == HloNum::Int(
        if k == q {
            q
        } else {
            -1
        },
    ) by {
        lemma_places_known(s, a, w, (c, k));
        lemma_row_beside(d, r, k);
        lemma_bits((d.slot)(r));
        let i = seq![r, k];
        assert(Seq::new(1, |j: int| i[seq![1usize][j] as int]) =~= seq![k]);
        assert(Seq::new(1, |j: int| i[seq![0usize][j] as int]) =~= seq![r]);
        assert(i[1] == k);
        reveal(select);
        reveal(compared);
        reveal(converted);
        reveal(number);
    }
    lemma_only_one(g, q, s.rows as int);
    assert(x(w).ty == t) by {
        reveal(select);
    }
    lemma_row_folded(Fold::Maximum, x, s.list(), (s.rows, s.rows), w, (c, r));
}

/// Whether there is one.
proof fn lemma_has_other(s: PairSizes, a: PairArrays, w: RunStart, (c, r): (int, int))
    requires
        asked(s, a, w, (c, r)),
    ensures
        ({
            let d = store_of(s, a, w, c);
            index_at(has_other_by(s, a.at)(w), c, r) == truth(d.taken(d.beside(r)))
        }),
{
    lemma_other(s, a, w, (c, r));
    lemma_places_known(s, a, w, (c, r));
    lemma_row_beside(store_of(s, a, w, c), r, r);
    reveal(compared);
    reveal(number);
}

// ---------------------------------------------------------------- The lines
/// A line of `wide` numbers as one position of three dimensions, and back.
proof fn lemma_one_half(rows: u64, wide: u64, r: int, e: int)
    requires
        0 <= r < rows && 0 <= e < wide,
    ensures
        unflat(seq![rows, 1, wide], flat(seq![rows, wide], seq![r, e])) == seq![r, 0, e],
        unflat(seq![rows, wide], flat(seq![rows, 1, wide], seq![r, 0, e])) == seq![r, e],
{
    let (two, three) = (seq![rows, wide], seq![rows, 1u64, wide]);
    lemma_flat_one(rows, r);
    lemma_flat_more(seq![rows], seq![r], wide, e);
    lemma_flat_more(seq![rows], seq![r], 1, 0);
    lemma_flat_more(seq![rows, 1u64], seq![r, 0int], wide, e);
    lemma_mul_basics(r);
    assert(seq![rows].push(wide) =~= two && seq![r].push(e) =~= seq![r, e]);
    assert(seq![rows].push(1) =~= seq![rows, 1u64] && seq![r].push(0) =~= seq![r, 0int]);
    assert(seq![rows, 1u64].push(wide) =~= three && seq![r, 0int].push(e) =~= seq![r, 0, e]);
    assert(inside(two, seq![r, e]) && inside(three, seq![r, 0, e])) by {
        reveal(inside);
    }
    lemma_back(two, seq![r, e]);
    lemma_back(three, seq![r, 0, e]);
}

/// What the positions of a row's pair had.
proof fn lemma_had(s: PairSizes, a: PairArrays, w: RunStart, (c, r): (int, int), k: u64, e: int)
    requires
        asked(s, a, w, (c, r)),
        k < 2 && 0 <= e < s.wide,
        0 <= (store_of(s, a, w, c).slot)(r),
    ensures
        cell(had_by(s, a, k)(w), c, r, e) == ((a.flat)(w).at)(
            c,
            seq![(store_of(s, a, w, c).slot)(r) / 2, k as int, e],
        ),
{
    let n = (store_of(s, a, w, c).slot)(r);
    lemma_places_known(s, a, w, (c, r));
    lemma_pair(s, a, w, (c, r));
    reveal(PairSizes::fit);
    reveal(PairArrays::typed);
    let (from, at) = ((a.flat)(w), pair_by(s, a.at)(w));
    let taken = take_rows(w, from, at, s.halves(2));
    lemma_one_half(s.rows, s.wide, r, e);
    let i = seq![r, 0, e];
    assert(Seq::new(3, |j: int| i[j] + seq![0u64, k, 0u64][j]) =~= seq![r, k as int, e]);
    lemma_row_taken(w, from, at, s.halves(2), c, r, seq![k as int, e]);
    assert(seq![r] + seq![k as int, e] =~= seq![r, k as int, e]);
    assert(seq![n / 2] + seq![k as int, e] =~= seq![n / 2, k as int, e]);
    assert((taken.at)(c, seq![r, k as int, e]) == (from.at)(c, seq![n / 2, k as int, e]));
}

/// A row's flag stands at each of its numbers.
proof fn lemma_marks(s: PairSizes, x: HloMeaning, w: RunStart, (c, r): (int, int), e: int)
    ensures
        cell(marks_by(s, x)(w), c, r, e) == index_at(x(w), c, r),
{
    let i = seq![r, e];
    assert(Seq::new(1, |j: int| i[seq![0usize][j] as int]) =~= seq![r]);
}

/// **What a row stores at its own position**, number by number.
pub(crate) proof fn lemma_row_stored(
    s: PairSizes,
    a: PairArrays,
    w: RunStart,
    (c, r): (int, int),
    e: int,
)
    requires
        asked(s, a, w, (c, r)),
        0 <= e < s.wide,
        0 <= (store_of(s, a, w, c).slot)(r),
    ensures
        ({
            let d = store_of(s, a, w, c);
            (d.new)(r, e) == if e < s.latent {
                cell((a.latents)(w), c, r, e)
            } else if e < s.latent + s.key {
                cell((a.keys)(w), c, r, e - s.latent)
            } else {
                (d.was)((d.slot)(r), e)
            }
        }),
{
    let (d, stored) = (store_of(s, a, w, c), (s.latent + s.key) as u64);
    let own = own_by(s, a);
    reveal(PairSizes::fit);
    reveal(PairArrays::typed);
    lemma_had(s, a, w, (c, r), 0, e);
    lemma_had(s, a, w, (c, r), 1, e);
    lemma_is_second(s, a, w, (c, r));
    lemma_marks(s, is_second_by(s, a.at), w, (c, r), e);
    assert(cell(own(w), c, r, e) == (d.was)((d.slot)(r), e)) by {
        reveal(select);
    }
    let fresh = seq![a.latents, a.keys];
    let rest = means::slice(seq![0u64, stored], own, s.line((s.wide - stored) as u64));
    let i = seq![r, e];
    reveal_with_fuel(behind, 4);
    assert(i.update(1, e - s.latent) =~= seq![r, e - s.latent]);
    assert(seq![r, e - s.latent].update(1, e - s.latent - s.key) =~= seq![r, e - stored]);
    if stored < s.wide {
        let parts = means::all_in(fresh.push(rest), w);
        assert(parts.drop_first()[0] == (a.keys)(w));
        assert(parts.drop_first().drop_first()[0] == rest(w));
        let j = seq![r, e - stored];
        assert(Seq::new(2, |x: int| j[x] + seq![0u64, stored][x]) =~= seq![r, e]);
        assert((rest(w).at)(c, j) == cell(own(w), c, r, e));
    } else {
        let parts = means::all_in(fresh, w);
        assert(parts.drop_first()[0] == (a.keys)(w));
    }
}

/// What a row brings for the other position of its pair.
proof fn lemma_beside(s: PairSizes, a: PairArrays, w: RunStart, (c, r): (int, int), e: int)
    requires
        asked(s, a, w, (c, r)),
        0 <= e < s.wide,
        0 <= (store_of(s, a, w, c).slot)(r),
    ensures
        ({
            let d = store_of(s, a, w, c);
            cell(beside_by(s, a)(w), c, r, e) == d.brings(r, 1 - (d.slot)(r) % 2, e)
        }),
{
    let d = store_of(s, a, w, c);
    let (n, q) = ((d.slot)(r), row_beside(d, r));
    reveal(PairSizes::fit);
    lemma_places_known(s, a, w, (c, r));
    lemma_had(s, a, w, (c, r), 0, e);
    lemma_had(s, a, w, (c, r), 1, e);
    lemma_is_second(s, a, w, (c, r));
    lemma_has_other(s, a, w, (c, r));
    lemma_other(s, a, w, (c, r));
    lemma_row_beside(d, r, r);
    lemma_marks(s, is_second_by(s, a.at), w, (c, r), e);
    lemma_marks(s, has_other_by(s, a.at), w, (c, r), e);
    assert(d.beside(r) / 2 == n / 2 && d.beside(r) % 2 == 1 - n % 2);
    let line = line_by(s, a)(w);
    assert(other_by(s, a.at)(w).ty == s.list()) by {
        reveal(reduce);
    }
    lemma_row_taken(w, line, other_by(s, a.at)(w), s.line(s.wide), c, r, seq![e]);
    assert(seq![r] + seq![e] =~= seq![r, e] && seq![q] + seq![e] =~= seq![q, e]);
    reveal(select);
}

/// **The pair as a row puts it back** is what it brings for each position.
proof fn lemma_both(s: PairSizes, a: PairArrays, w: RunStart, (c, r): (int, int), h: int, e: int)
    requires
        asked(s, a, w, (c, r)),
        0 <= h < 2 && 0 <= e < s.wide,
        0 <= (store_of(s, a, w, c).slot)(r),
    ensures
        (both_by(s, a)(w).at)(c, seq![r, h, e]) == store_of(s, a, w, c).brings(r, h, e),
{
    let d = store_of(s, a, w, c);
    let second = marks_by(s, is_second_by(s, a.at));
    let (own, beside, line) = (line_by(s, a), beside_by(s, a), s.line(s.wide));
    let (first, last) = (
        means::select(second, beside, own, line),
        means::select(second, own, beside, line),
    );
    reveal(PairSizes::fit);
    lemma_is_second(s, a, w, (c, r));
    lemma_marks(s, is_second_by(s, a.at), w, (c, r), e);
    lemma_beside(s, a, w, (c, r), e);
    lemma_one_half(s.rows, s.wide, r, e);
    reveal(select);
    let parts = seq![means::reshape(first, s.halves(1)), means::reshape(last, s.halves(1))];
    let both = means::all_in(parts, w);
    assert((both[0].at)(c, seq![r, 0, e]) == cell(first(w), c, r, e));
    assert((both[1].at)(c, seq![r, 0, e]) == cell(last(w), c, r, e));
    assert(both.drop_first()[0] == both[1]);
    reveal_with_fuel(behind, 3);
    assert(seq![r, h, e].update(1, h - 1) =~= seq![r, h - 1, e]);
}

// ---------------------------------------------------------------- The scatter
/// The pair that a row puts back, or a negative number of its own.
proof fn lemma_puts(s: PairSizes, a: PairArrays, w: RunStart, (c, r): (int, int))
    requires
        asked(s, a, w, (c, r)),
    ensures
        index_at(own_places(puts_by(s, a.at), s.rows)(w), c, r) == HloNum::Int(
            store_of(s, a, w, c).place(r),
        ),
{
    let d = store_of(s, a, w, c);
    lemma_places_known(s, a, w, (c, r));
    lemma_is_second(s, a, w, (c, r));
    lemma_has_other(s, a, w, (c, r));
    lemma_pair(s, a, w, (c, r));
    lemma_row_beside(d, r, r);
    reveal(PairSizes::fit);
    assert(1u64 & 1u64 == 1 && 1u64 & 0u64 == 0 && 0u64 & 1u64 == 0 && 0u64 & 0u64 == 0)
        by (bit_vector);
    reveal(select);
    reveal(compared);
    reveal(number);
    reveal(converted);
    reveal(two);
    reveal(two_integers);
    if (d.slot)(r) < 0 {
        assert(!d.yields(r)) by {
            if d.taken(d.beside(r)) {
                let q = row_beside(d, r);
                assert(d.has(q, d.beside(r)));
                lemma_places_known(s, a, w, (c, q));
            }
        }
    }
}

/// No two rows put back one pair, so the promise to the compiler is true.
proof fn lemma_puts_differ(s: PairSizes, a: PairArrays, w: RunStart)
    requires
        s.fit() && a.typed(s, w),
        forall|d: int| 0 <= d < w.chips ==> #[trigger] placed_once((a.at)(w), d, s),
    ensures
        all_differ_on_every_chip(own_places(puts_by(s, a.at), s.rows)(w), w.chips),
{
    reveal(all_differ_on_every_chip);
    let at = own_places(puts_by(s, a.at), s.rows)(w);
    assert(at.ty.shape == seq![s.rows]) by {
        reveal(select);
    }
    assert forall|c: int| 0 <= c < w.chips implies #[trigger] all_differ(at, c) by {
        assert(placed_once((a.at)(w), c, s));
        reveal(all_differ);
        assert forall|t: int| 0 <= t < s.rows implies (#[trigger] index_at(at, c, t)) is Int by {
            lemma_puts(s, a, w, (c, t));
        }
        assert forall|t: int, u: int| 0 <= t < u < s.rows implies #[trigger] index_at(at, c, t)
            != #[trigger] index_at(at, c, u) by {
            lemma_puts(s, a, w, (c, t));
            lemma_puts(s, a, w, (c, u));
            lemma_places_known(s, a, w, (c, t));
            lemma_places_apart(store_of(s, a, w, c), t, u);
        }
    }
}

/// **Each position behind the store has its row's numbers, or those that it had.**
pub proof fn lemma_pairs_left(s: PairSizes, a: PairArrays, w: RunStart, c: int, p: int, e: int)
    requires
        s.fit() && a.typed(s, w),
        forall|d: int| 0 <= d < w.chips ==> #[trigger] placed_once((a.at)(w), d, s),
        placed_once((a.at)(w), c, s) && 0 <= p < 2 * s.pairs && 0 <= e < s.wide,
    ensures
        (left_by(s, a)(w).at)(c, seq![p / 2, p % 2, e]) == store_of(s, a, w, c).after(p, e),
{
    let d = store_of(s, a, w, c);
    let (old, at, new) = ((a.flat)(w), own_places(puts_by(s, a.at), s.rows)(w), both_by(s, a)(w));
    let i = seq![p / 2, p % 2, e];
    assert(placed_once((a.at)(w), c, s));
    reveal(PairSizes::fit);
    assert(old.ty == s.flat()) by {
        reveal(PairArrays::typed);
    }
    assert(at.ty.shape == seq![s.rows]) by {
        reveal(select);
    }
    lemma_puts_differ(s, a, w);
    assert((left_by(s, a)(w).at)(c, i) == (put_rows(w, old, at, new, s.flat()).at)(c, i)) by {
        reveal(put_rows_all_differ);
    }
    assert forall|r: int| 0 <= r < s.rows implies #[trigger] index_at(at, c, r) == HloNum::Int(
        d.place(r),
    ) by {
        lemma_puts(s, a, w, (c, r));
    }
    if s.rows > 0 {
        lemma_places_known(s, a, w, (c, 0));
    } else {
        reveal(PairStore::apart);
    }
    lemma_left_at(d, p, e);
    if exists|r: int| 0 <= r < s.rows && #[trigger] d.place(r) == p / 2 {
        let r = choose|r: int| 0 <= r < s.rows && #[trigger] d.place(r) == p / 2;
        assert forall|v: int| #[trigger] goes_to(at, c, v, i[0]) implies v == r by {
            assert(index_at(at, c, v) == HloNum::Int(d.place(v)));
            if v != r {
                lemma_places_apart(d, v, r);
            }
        }
        assert(index_at(at, c, r) == HloNum::Int(d.place(r)));
        assert(goes_to(at, c, r, i[0]));
        lemma_put(w, old, at, new, c, i, r);
        assert(i.update(0, r) =~= seq![r, p % 2, e]);
        assert(0 <= (d.slot)(r));
        lemma_both(s, a, w, (c, r), p % 2, e);
    } else {
        assert forall|v: int| !#[trigger] goes_to(at, c, v, i[0]) by {
            if goes_to(at, c, v, i[0]) {
                assert(index_at(at, c, v) == HloNum::Int(d.place(v)));
            }
        }
        lemma_put_elsewhere(w, old, at, new, c, i);
    }
}

} // verus!
