//! **Two rows in one line of the array, stored by whole lines** (`crate::emit::row_lines`):
//! DeepSeek-V4's turned numbers, 64 a position and 128 a line. Each row puts its whole line back,
//! its own position and the other one; of two rows of one line the one of the front half puts it
//! back for both. That is the store of the rows ([`super::row_store`]).
//!
//! Which row puts back which line is said by numbers in [`super::latent_pairs`], as for the store
//! of latents. Here:
//! - a store of lines that puts back what the numbers say is the store of the rows
//!   (`lemma_line_left`);
//! - what the calls make is what the numbers say: the line that a row puts back (`lemma_puts`), and
//!   what stands in it (`lemma_both`).
#[cfg(verus_keep_ghost)]
use super::{
    greedy::lemma_row_folded,
    latent_pairs::*,
    latent_store::{each, lemma_only_one, lemma_row_beside, row_beside},
    picked::lemma_row_taken,
    row_store::*,
    rows::cell,
    store::*,
};
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Fold, Order, Ty};
use crate::meaning::{HloMeaning, RunStart};
use crate::proofs::{
    latent_pairs::PairStore,
    row_store::{RowArrays, RowPool},
};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::array_places::lemma_place_of;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse, lemma_mod_bound,
        lemma_div_pos_is_pos,
    },
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The lines
/// A pool whose lines have two positions each, and rows that fill their position.
#[verifier::opaque]
pub open spec fn in_lines(k: RowPool, lines: int) -> bool {
    &&& k.fits() && k.block == 1 && k.first == 0 && k.many == k.wide && k.places == 2 * lines
    &&& !float_format(k.t.element) && 0 < lines <= i32::MAX && k.places <= i32::MAX
    &&& 2 * k.wide <= u64::MAX
}

/// The same pool, a line for each of its positions.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn by_line(k: RowPool, lines: int) -> RowPool {
    RowPool { places: lines, wide: 2 * k.wide, many: 2 * k.wide, ..k }
}

/// An element's line, and its place there.
proof fn lemma_in_its_line(k: RowPool, lines: int, i: HloIndex)
    requires
        in_lines(k, lines) && inside(k.t.shape, i),
    ensures
        ({
            let (p, e) = (k.place(i), k.number(i));
            &&& 0 <= p < k.places && 0 <= e < k.wide
            &&& by_line(k, lines).place(i) == p / 2
            &&& by_line(k, lines).number(i) == (p % 2) * k.wide + e
            &&& 0 <= (p % 2) * k.wide + e < 2 * k.wide
        }),
{
    reveal(in_lines);
    lemma_place_in_pool(k, i);
    let (p, e, n) = (k.place(i), k.number(i), flat(k.t.shape, i));
    let (h, l) = (p / 2, p % 2);
    lemma_fundamental_div_mod(p, 2);
    lemma_mul_is_distributive_add_other_way(k.wide, h * 2, l);
    lemma_mul_is_associative(h, 2, k.wide);
    lemma_mul_basics(k.wide);
    assert(l * k.wide == if l == 0 {
        0
    } else {
        k.wide
    });
    lemma_fundamental_div_mod_converse(n, 2 * k.wide, h, l * k.wide + e);
}

/// The store by numbers has each row at its slot, and at -1 where that is below 0.
pub(crate) open spec fn has_slot(d: PairStore, slots: HloValue, c: int, r: int) -> bool {
    index_at(slots, c, r) is Int && (d.slot)(r) == if slot_of(slots, c, r) < 0 {
        -1
    } else {
        slot_of(slots, c, r)
    }
}

/// So it is for each of the step's rows.
#[verifier::opaque]
pub(crate) open spec fn has_slots(d: PairStore, slots: HloValue, c: int, rows: int) -> bool {
    forall|r: int| 0 <= r < rows ==> #[trigger] has_slot(d, slots, c, r)
}

/// The store by lines of one run on one chip, beside the store by numbers.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct LineRun {
    /// The pool.
    pub k: RowPool,
    /// Its lines.
    pub lines: int,
    /// The rows of the step.
    pub rows: u64,
    /// What the store of rows is given.
    pub a: RowArrays,
    /// The line that each row puts back.
    pub puts: HloMeaning,
    /// What stands in it.
    pub both: HloMeaning,
    /// The same by numbers.
    pub d: PairStore,
    /// The run.
    pub w: RunStart,
    /// The chip.
    pub c: int,
}

impl LineRun {
    /// Number `e` that row `r` brings is the numbers'.
    pub(crate) open spec fn brings(self, r: int, e: int) -> bool {
        (self.d.new)(r, e) == cell((self.a.new)(self.w), self.c, r, e)
    }

    /// An element that the pool had is the numbers'.
    pub(crate) open spec fn had(self, i: HloIndex) -> bool {
        (self.d.was)(self.k.place(i), self.k.number(i)) == ((self.a.pool)(self.w).at)(self.c, i)
    }

    /// Row `r` puts back the numbers' line.
    pub(crate) open spec fn puts_back(self, r: int) -> bool {
        puts_line(self.puts, self.d, (self.w, self.c), r)
    }

    /// Number `e` of half `l` of that line is the numbers'.
    pub(crate) open spec fn has_half(self, r: int, l: int, e: int) -> bool {
        has_in_line((self.k, self.both, self.d), (self.w, self.c), (r, l, e))
    }

    /// **The store by lines does what the numbers say**: who is stored where, which line each row
    /// puts back, and what stands in it.
    #[verifier::opaque]
    pub(crate) open spec fn goes_by_numbers(self) -> bool {
        &&& self.d.rows == self.rows && self.d.apart()
        &&& has_slots(self.d, (self.a.slots)(self.w), self.c, self.rows as int)
        &&& forall|r: int, e: int|
            0 <= r < self.rows && 0 <= e < self.k.wide ==> #[trigger] self.brings(r, e)
        &&& forall|i: HloIndex| inside(self.k.t.shape, i) ==> #[trigger] self.had(i)
        &&& forall|r: int| 0 <= r < self.rows ==> #[trigger] self.puts_back(r)
        &&& forall|r: int, l: int, e: int|
            0 <= r < self.rows && 0 <= l < 2 && 0 <= e < self.k.wide && self.d.place(r) >= 0
                ==> #[trigger] self.has_half(r, l, e)
    }
}

/// Row `r` puts back the line that the numbers say, or none.
// verus-lint: allow(no-new-open-spec): the shared words of the lemmas below
pub open spec fn puts_line(
    puts: HloMeaning,
    d: PairStore,
    (w, c): (RunStart, int),
    r: int,
) -> bool {
    index_at(puts(w), c, r) matches HloNum::Int(n) && if d.place(r) < 0 {
        n < 0
    } else {
        n == d.place(r)
    }
}

/// Number `e` of half `l` of the line that row `r` puts back is what the numbers say.
// verus-lint: allow(no-new-open-spec): the shared words of the lemmas below
pub open spec fn has_in_line(
    (k, both, d): (RowPool, HloMeaning, PairStore),
    (w, c): (RunStart, int),
    (r, l, e): (int, int, int),
) -> bool {
    cell(both(w), c, r, l * k.wide + e) == d.brings(r, l, e)
}

/// The line of an element of the pool gets what the numbers say of it.
proof fn lemma_line_gets(x: LineRun, out: HloMeaning, i: HloIndex)
    requires
        in_lines(x.k, x.lines) && inside(x.k.t.shape, i) && x.goes_by_numbers(),
        row_left_at(
            by_line(x.k, x.lines),
            x.rows,
            RowArrays { pool: x.a.pool, slots: x.puts, new: x.both },
            out,
            (x.w, x.c),
            i,
        ),
    ensures
        (out(x.w).at)(x.c, i) == x.d.after(x.k.place(i), x.k.number(i)),
{
    let (one, d, puts) = (by_line(x.k, x.lines), x.d, (x.puts)(x.w));
    let (p, e, left) = (x.k.place(i), x.k.number(i), (out(x.w).at)(x.c, i));
    let (h, l) = (p / 2, p % 2);
    reveal(LineRun::goes_by_numbers);
    lemma_in_its_line(x.k, x.lines, i);
    lemma_left_at(d, p, e);
    assert(one.block == 1 && one.first == 0 && one.many == one.wide && one.wide == 2 * x.k.wide)
        by {
        reveal(in_lines);
    }
    assert(x.had(i));
    reveal(row_left_at);
    assert forall|r: int| 0 <= r < x.rows implies #[trigger] is_stored_at(one, puts, x.c, (r, h))
        == (d.place(r) == h) by {
        assert(x.puts_back(r));
        lemma_stored_at_its_own(one, puts, x.c, (r, h));
    }
    if exists|r: int| 0 <= r < x.rows && #[trigger] is_stored_at(one, puts, x.c, (r, h)) {
        let r = choose|r: int| 0 <= r < x.rows && #[trigger] is_stored_at(one, puts, x.c, (r, h));
        assert(d.place(r) == h && x.has_half(r, l, e));
        assert(left == cell((x.both)(x.w), x.c, r, l * x.k.wide + e));
    } else {
        assert forall|r: int| 0 <= r < d.rows implies #[trigger] d.place(r) != h by {
            assert(!is_stored_at(one, puts, x.c, (r, h)));
        }
    }
}

/// **One number of the pool behind the store by lines**: the row's, if one is stored at its
/// position, and else the one that was there.
proof fn lemma_line_left(x: LineRun, out: HloMeaning, i: HloIndex)
    requires
        in_lines(x.k, x.lines) && inside(x.k.t.shape, i) && x.goes_by_numbers(),
        row_left_at(
            by_line(x.k, x.lines),
            x.rows,
            RowArrays { pool: x.a.pool, slots: x.puts, new: x.both },
            out,
            (x.w, x.c),
            i,
        ),
    ensures
        row_left_at(x.k, x.rows, x.a, out, (x.w, x.c), i),
{
    let (k, d, c, slots) = (x.k, x.d, x.c, (x.a.slots)(x.w));
    let (p, e) = (k.place(i), k.number(i));
    lemma_line_gets(x, out, i);
    lemma_in_its_line(k, x.lines, i);
    reveal(LineRun::goes_by_numbers);
    assert(k.block == 1 && k.first == 0 && k.many == k.wide) by {
        reveal(in_lines);
    }
    assert(x.had(i));
    assert forall|r: int| 0 <= r < x.rows implies #[trigger] is_stored_at(k, slots, c, (r, p))
        == d.has(r, p) by {
        assert(has_slot(d, slots, c, r)) by {
            reveal(has_slots);
        }
        lemma_stored_at_its_own(k, slots, c, (r, p));
    }
    reveal(row_left_at);
    if exists|r: int| 0 <= r < x.rows && #[trigger] is_stored_at(k, slots, c, (r, p)) {
        let r = choose|r: int| 0 <= r < x.rows && #[trigger] is_stored_at(k, slots, c, (r, p));
        assert(d.has(r, p));
        lemma_whose(d, r, p);
        assert(x.brings(r, e));
        assert forall|q: int|
            0 <= q < x.rows && #[trigger] is_stored_at(k, slots, c, (q, p)) implies q == r by {
            assert(d.has(q, p));
            reveal(PairStore::apart);
        }
    } else {
        assert(!d.taken(p)) by {
            reveal(PairStore::taken);
            if d.taken(p) {
                let q = choose|q: int| #[trigger] d.has(q, p);
                assert(is_stored_at(k, slots, c, (q, p)));
            }
        }
    }
}

/// With blocks of one position a row is stored at its slot.
proof fn lemma_stored_at_its_own(k: RowPool, slots: HloValue, c: int, (r, p): (int, int))
    requires
        k.block == 1 && 0 <= p && index_at(slots, c, r) is Int,
    ensures
        is_stored_at(k, slots, c, (r, p)) == (slot_of(slots, c, r) == p),
{
    let s = slot_of(slots, c, r);
    if s >= 0 {
        lemma_fundamental_div_mod(s, 1);
        lemma_mod_bound(s, 1);
    }
}

// ---------------------------------------------------------------- What the calls make
/// The sizes of a store by lines.
pub ghost struct LineSizes {
    /// The rows of the step.
    pub rows: u64,
    /// The lines of the pool.
    pub lines: u64,
    /// Numbers of a position, half a line.
    pub wide: u64,
    /// The pool's whole numbers.
    pub element: Element,
}

impl LineSizes {
    /// Room for two positions in a line, and integers.
    #[verifier::opaque]
    pub open spec fn fit(self) -> bool {
        &&& 0 < self.rows <= i32::MAX && 0 < self.lines && 2 * self.lines <= i32::MAX
        &&& 0 < self.wide && 2 * self.wide <= u64::MAX && !float_format(self.element)
    }

    /// An integer a row.
    // verus-lint: allow(no-new-open-spec): a type of the calls, which their proofs unfold
    pub open spec fn list(self) -> Ty {
        Ty { element: Element::I32, shape: seq![self.rows] }
    }

    /// A truth a row.
    // verus-lint: allow(no-new-open-spec): a type of the calls, which their proofs unfold
    pub open spec fn flags(self) -> Ty {
        Ty { element: Element::Bool, shape: seq![self.rows] }
    }

    /// One thing for each two rows.
    // verus-lint: allow(no-new-open-spec): a type of the calls, which their proofs unfold
    pub open spec fn square(self, element: Element) -> Ty {
        Ty { element, shape: seq![self.rows, self.rows] }
    }

    /// `many` numbers a row.
    // verus-lint: allow(no-new-open-spec): a type of the calls, which their proofs unfold
    pub open spec fn line(self, many: u64) -> Ty {
        Ty { element: self.element, shape: seq![self.rows, many] }
    }

    /// A truth for each number of a position.
    // verus-lint: allow(no-new-open-spec): a type of the calls, which their proofs unfold
    pub open spec fn marks(self) -> Ty {
        Ty { element: Element::Bool, shape: seq![self.rows, self.wide] }
    }

    /// The pool as the list of its lines.
    // verus-lint: allow(no-new-open-spec): a type of the calls, which their proofs unfold
    pub open spec fn flat(self) -> Ty {
        Ty { element: self.element, shape: seq![self.lines, (2 * self.wide) as u64] }
    }
}

/// What the calls are given: the pool as the list of its lines, each row's place or -1, and its
/// numbers.
pub ghost struct LineArrays {
    /// The pool, `[lines, 2 wide]`.
    pub flat: HloMeaning,
    /// The places, `[rows]` in i32.
    pub at: HloMeaning,
    /// The numbers, `[rows, wide]`.
    pub new: HloMeaning,
}

/// A row's line.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn lines_by(s: LineSizes, at: HloMeaning) -> HloMeaning {
    means::binary(BinaryOperation::Divide, at, each(2i64, s.list()), s.list())
}

/// The first position of that line.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn front_by(s: LineSizes, at: HloMeaning) -> HloMeaning {
    means::binary(BinaryOperation::Multiply, lines_by(s, at), each(2i64, s.list()), s.list())
}

/// Which half of it the row has.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn half_by(s: LineSizes, at: HloMeaning) -> HloMeaning {
    means::binary(BinaryOperation::Subtract, at, front_by(s, at), s.list())
}

/// Whether that is the back one.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn is_back_by(s: LineSizes, at: HloMeaning) -> HloMeaning {
    means::compare(Order::Eq, half_by(s, at), each(1i64, s.list()), s.flags())
}

/// The other position of the line.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn beside_by(s: LineSizes, at: HloMeaning) -> HloMeaning {
    means::binary(
        BinaryOperation::Add,
        front_by(s, at),
        means::binary(BinaryOperation::Subtract, each(1i64, s.list()), half_by(s, at), s.list()),
        s.list(),
    )
}

/// For each two rows the second one's number where it is stored there, else -1.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn whose_by(s: LineSizes, at: HloMeaning) -> HloMeaning {
    let t = s.square(Element::I32);
    means::select(
        means::compare(
            Order::Eq,
            means::broadcast(seq![1usize], at, t),
            means::broadcast(seq![0usize], beside_by(s, at), t),
            s.square(Element::Bool),
        ),
        means::iota(1, t),
        each(-1i64, t),
        t,
    )
}

/// The row that is stored at the other position, or -1.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn other_by(s: LineSizes, at: HloMeaning) -> HloMeaning {
    means::reduce(Fold::Maximum, seq![1usize], whose_by(s, at), s.list())
}

/// Whether there is one.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn has_other_by(s: LineSizes, at: HloMeaning) -> HloMeaning {
    means::compare(Order::Ge, other_by(s, at), each(0i64, s.list()), s.flags())
}

/// What the front half (`from` 0) or the back one (`from` a position's numbers) of the line had.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn had_by(s: LineSizes, a: LineArrays, from: u64) -> HloMeaning {
    means::slice(
        seq![0u64, from],
        means::take_rows(a.flat, lines_by(s, a.at), s.line((2 * s.wide) as u64)),
        s.line(s.wide),
    )
}

/// A row's flag at each number of its position.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn marks_by(s: LineSizes, x: HloMeaning) -> HloMeaning {
    means::broadcast(seq![0usize], x, s.marks())
}

/// What the other position gets: another row's numbers, or what was there.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn others_by(s: LineSizes, a: LineArrays) -> HloMeaning {
    let line = s.line(s.wide);
    means::select(
        marks_by(s, has_other_by(s, a.at)),
        means::take_rows(a.new, other_by(s, a.at), line),
        means::select(
            marks_by(s, is_back_by(s, a.at)),
            had_by(s, a, 0),
            had_by(s, a, s.wide),
            line,
        ),
        line,
    )
}

/// The line as a row puts it back.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn both_by(s: LineSizes, a: LineArrays) -> HloMeaning {
    let (back, line) = (marks_by(s, is_back_by(s, a.at)), s.line(s.wide));
    means::concatenate(
        1,
        seq![
            means::select(back, others_by(s, a), a.new, line),
            means::select(back, a.new, others_by(s, a), line),
        ],
        s.line((2 * s.wide) as u64),
    )
}

/// The line that a row puts back; -1 where another row does, or the row is stored nowhere.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn puts_by(s: LineSizes, at: HloMeaning) -> HloMeaning {
    let none = each(-1i64, s.list());
    means::select(
        means::binary(BinaryOperation::And, is_back_by(s, at), has_other_by(s, at), s.flags()),
        none,
        means::select(
            means::compare(Order::Ge, at, each(0i64, s.list()), s.flags()),
            lines_by(s, at),
            none,
            s.list(),
        ),
        s.list(),
    )
}

// ---------------------------------------------------------------- They are what the numbers say
/// The store of a run on chip `c`, by numbers.
// verus-lint: allow(no-new-open-spec): the view, which its users unfold
pub open spec fn store_of(s: LineSizes, a: LineArrays, w: RunStart, c: int) -> PairStore {
    PairStore {
        rows: s.rows as int,
        slot: |r: int| slot_of((a.at)(w), c, r),
        new: |r: int, e: int| cell((a.new)(w), c, r, e),
        was: |p: int, e: int| ((a.flat)(w).at)(c, seq![p / 2, (p % 2) * s.wide + e]),
    }
}

/// The arrays have their types in the run, and on this chip each place is one of the pool or -1,
/// no two rows with one place.
#[verifier::opaque]
pub open spec fn asked(s: LineSizes, a: LineArrays, w: RunStart, c: int) -> bool {
    &&& s.fit() && (a.flat)(w).ty == s.flat() && (a.at)(w).ty == s.list()
    &&& (a.new)(w).ty == s.line(s.wide) && store_of(s, a, w, c).apart()
    &&& forall|r: int|
        0 <= r < s.rows ==> (#[trigger] index_at((a.at)(w), c, r)) is Int && -1 <= slot_of(
            (a.at)(w),
            c,
            r,
        ) < 2 * s.lines
}

/// What is asked, in the open, for one row.
proof fn lemma_asked(s: LineSizes, a: LineArrays, w: RunStart, (c, r): (int, int))
    requires
        asked(s, a, w, c) && 0 <= r < s.rows,
    ensures
        s.fit() && (a.flat)(w).ty == s.flat() && (a.at)(w).ty == s.list(),
        (a.new)(w).ty == s.line(s.wide) && store_of(s, a, w, c).apart(),
        index_at((a.at)(w), c, r) == HloNum::Int((store_of(s, a, w, c).slot)(r)),
        -1 <= (store_of(s, a, w, c).slot)(r) < 2 * s.lines,
{
    reveal(asked);
    assert(index_at((a.at)(w), c, r) is Int);
}

/// An i32 holds it.
pub(crate) open spec fn in_i32(n: int) -> bool {
    -0x8000_0000 <= n < 0x8000_0000
}

/// The whole numbers that one operation on two of i32 gives, where the result is one.
proof fn lemma_i32(op: BinaryOperation, a: int, b: int)
    ensures
        ({
            let n = two_integers(op, Element::I32, a, b);
            &&& op is Add && in_i32(a + b) ==> n == HloNum::Int(a + b)
            &&& op is Subtract && in_i32(a - b) ==> n == HloNum::Int(a - b)
            &&& op is Multiply && in_i32(a * b) ==> n == HloNum::Int(a * b)
        }),
{
    reveal(two_integers);
}

/// Half of one that is at least -1, without the rest.
proof fn lemma_i32_half(a: int)
    requires
        -1 <= a && in_i32(a),
    ensures
        two_integers(BinaryOperation::Divide, Element::I32, a, 2) == HloNum::Int(
            if a < 0 {
                0
            } else {
                a / 2
            },
        ),
{
    assert(vstd::math::abs(2) == 2);
    if a < 0 {
        assert(a == -1 && vstd::math::abs(a) == 1 && 1int / 2 == 0);
        assert(towards_zero(a, 2) == 0);
    } else {
        assert(vstd::math::abs(a) == a);
        assert(towards_zero(a, 2) == a / 2 && 0 <= a / 2 <= a);
    }
    reveal(two_integers);
}

/// Entry `r` of an operation on two lists of integers.
proof fn lemma_at_binary(
    op: BinaryOperation,
    (x, y): (HloMeaning, HloMeaning),
    t: Ty,
    (w, c, r): (RunStart, int, int),
    (a, b): (int, int),
)
    requires
        !float_format(t.element),
        index_at(x(w), c, r) == HloNum::Int(a) && index_at(y(w), c, r) == HloNum::Int(b),
    ensures
        index_at(means::binary(op, x, y, t)(w), c, r) == two_integers(op, t.element, a, b),
{
    reveal(two);
}

/// The same of their comparison.
proof fn lemma_at_compare(
    order: Order,
    (x, y): (HloMeaning, HloMeaning),
    t: Ty,
    (w, c, r): (RunStart, int, int),
    (a, b): (int, int),
)
    requires
        !float_format(t.element),
        index_at(x(w), c, r) == HloNum::Int(a) && index_at(y(w), c, r) == HloNum::Int(b),
    ensures
        order is Eq ==> index_at(means::compare(order, x, y, t)(w), c, r) == truth(a == b),
        order is Ge ==> index_at(means::compare(order, x, y, t)(w), c, r) == truth(a >= b),
{
    reveal(compared);
}

/// And of a choice between them.
proof fn lemma_at_select(
    (on, yes, no): (HloMeaning, HloMeaning, HloMeaning),
    t: Ty,
    (w, c, r): (RunStart, int, int),
    p: bool,
)
    requires
        !float_format(t.element) && index_at(on(w), c, r) == truth(p),
    ensures
        index_at(means::select(on, yes, no, t)(w), c, r) == if p {
            index_at(yes(w), c, r)
        } else {
            index_at(no(w), c, r)
        },
{
    reveal(select);
}

/// The same small number everywhere.
proof fn lemma_at_each(n: i64, t: Ty, (w, c, r): (RunStart, int, int))
    requires
        t.element is I32 && -1 <= n <= 2,
    ensures
        index_at(each(n, t)(w), c, r) == HloNum::Int(n as int),
{
    reveal(number);
}

/// Both of two truths.
proof fn lemma_both_true(x: bool, y: bool)
    ensures
        two_integers(BinaryOperation::And, Element::Bool, truth(x)->Int_0, truth(y)->Int_0)
            == truth(x && y),
{
    assert(1u64 & 1u64 == 1 && 1u64 & 0u64 == 0 && 0u64 & 1u64 == 0 && 0u64 & 0u64 == 0)
        by (bit_vector);
    reveal(two_integers);
}

/// The line of a row that has a place, its first position, and the half that the row has; for a
/// row without a place the line is the first and the half none.
proof fn lemma_its_line(s: LineSizes, a: LineArrays, w: RunStart, (c, r): (int, int))
    requires
        asked(s, a, w, c) && 0 <= r < s.rows,
    ensures
        ({
            let n = (store_of(s, a, w, c).slot)(r);
            let q = if n < 0 {
                0
            } else {
                n / 2
            };
            &&& index_at(lines_by(s, a.at)(w), c, r) == HloNum::Int(q)
            &&& index_at(front_by(s, a.at)(w), c, r) == HloNum::Int(q * 2)
            &&& index_at(half_by(s, a.at)(w), c, r) == HloNum::Int(n - q * 2)
        }),
{
    let (n, t, at) = ((store_of(s, a, w, c).slot)(r), s.list(), (w, c, r));
    let q = if n < 0 {
        0
    } else {
        n / 2
    };
    lemma_asked(s, a, w, (c, r));
    assert(-1 <= n <= i32::MAX) by {
        reveal(LineSizes::fit);
    }
    let two = each(2i64, t);
    lemma_at_each(2, t, at);
    lemma_i32_half(n);
    lemma_at_binary(BinaryOperation::Divide, (a.at, two), t, at, (n, 2));
    lemma_i32(BinaryOperation::Multiply, q, 2);
    lemma_at_binary(BinaryOperation::Multiply, (lines_by(s, a.at), two), t, at, (q, 2));
    lemma_i32(BinaryOperation::Subtract, n, q * 2);
    lemma_at_binary(BinaryOperation::Subtract, (a.at, front_by(s, a.at)), t, at, (n, q * 2));
}

/// The line, the half and the other position of a row that has a place; for a row without one the
/// line is the first and the half none.
proof fn lemma_half(s: LineSizes, a: LineArrays, w: RunStart, (c, r): (int, int))
    requires
        asked(s, a, w, c) && 0 <= r < s.rows,
    ensures
        ({
            let d = store_of(s, a, w, c);
            let n = (d.slot)(r);
            &&& index_at(lines_by(s, a.at)(w), c, r) == HloNum::Int(
                if n < 0 {
                    0
                } else {
                    n / 2
                },
            )
            &&& index_at(is_back_by(s, a.at)(w), c, r) == truth(n >= 0 && n % 2 == 1)
            &&& index_at(beside_by(s, a.at)(w), c, r) == HloNum::Int(
                if n < 0 {
                    2
                } else {
                    d.beside(r)
                },
            )
        }),
{
    let (n, t, at) = ((store_of(s, a, w, c).slot)(r), s.list(), (w, c, r));
    let q = if n < 0 {
        0
    } else {
        n / 2
    };
    let (one, half, front) = (each(1i64, t), half_by(s, a.at), front_by(s, a.at));
    let h = n - q * 2;
    lemma_asked(s, a, w, (c, r));
    assert(-1 <= n < i32::MAX) by {
        reveal(LineSizes::fit);
    }
    lemma_its_line(s, a, w, (c, r));
    lemma_at_each(1, t, at);
    lemma_at_compare(Order::Eq, (half, one), s.flags(), at, (h, 1));
    lemma_i32(BinaryOperation::Subtract, 1, h);
    lemma_at_binary(BinaryOperation::Subtract, (one, half), t, at, (1, h));
    let rest = means::binary(BinaryOperation::Subtract, one, half, t);
    lemma_i32(BinaryOperation::Add, q * 2, 1 - h);
    lemma_at_binary(BinaryOperation::Add, (front, rest), t, at, (q * 2, 1 - h));
}

/// Which row is stored at the other position.
proof fn lemma_other(s: LineSizes, a: LineArrays, w: RunStart, (c, r): (int, int))
    requires
        asked(s, a, w, c) && 0 <= r < s.rows,
        0 <= (store_of(s, a, w, c).slot)(r),
    ensures
        index_at(other_by(s, a.at)(w), c, r) == HloNum::Int(row_beside(store_of(s, a, w, c), r)),
        other_by(s, a.at)(w).ty == s.list(),
{
    let (d, t) = (store_of(s, a, w, c), s.square(Element::I32));
    let q = row_beside(d, r);
    let x = whose_by(s, a.at);
    let g = |k: int| cell(x(w), c, r, k);
    lemma_asked(s, a, w, (c, r));
    lemma_half(s, a, w, (c, r));
    reveal(LineSizes::fit);
    lemma_row_beside(d, r, r);
    assert forall|k: int| 0 <= k < s.rows implies #[trigger] g(k) == HloNum::Int(
        if k == q {
            q
        } else {
            -1
        },
    ) by {
        lemma_asked(s, a, w, (c, k));
        lemma_row_beside(d, r, k);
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
    reveal(reduce);
}

/// Whether there is one.
proof fn lemma_has_other(s: LineSizes, a: LineArrays, w: RunStart, (c, r): (int, int))
    requires
        asked(s, a, w, c) && 0 <= r < s.rows,
        0 <= (store_of(s, a, w, c).slot)(r),
    ensures
        ({
            let d = store_of(s, a, w, c);
            index_at(has_other_by(s, a.at)(w), c, r) == truth(d.taken(d.beside(r)))
        }),
{
    lemma_other(s, a, w, (c, r));
    lemma_asked(s, a, w, (c, r));
    lemma_row_beside(store_of(s, a, w, c), r, r);
    reveal(compared);
    reveal(number);
}

/// **The line that a row puts back** is the one that the numbers say.
pub proof fn lemma_puts(s: LineSizes, a: LineArrays, (w, c): (RunStart, int), r: int)
    requires
        asked(s, a, w, c) && 0 <= r < s.rows,
    ensures
        puts_line(puts_by(s, a.at), store_of(s, a, w, c), (w, c), r),
{
    let (d, at) = (store_of(s, a, w, c), (w, c, r));
    let n = (d.slot)(r);
    let (back, other) = (is_back_by(s, a.at), has_other_by(s, a.at));
    lemma_asked(s, a, w, (c, r));
    lemma_half(s, a, w, (c, r));
    if n >= 0 {
        lemma_has_other(s, a, w, (c, r));
    } else {
        lemma_has_some(s, a, w, (c, r));
    }
    let (x, y) = (n >= 0 && n % 2 == 1, index_at(other(w), c, r) == truth(true));
    assert(index_at(other(w), c, r) == truth(y));
    lemma_both_true(x, y);
    lemma_at_binary(
        BinaryOperation::And,
        (back, other),
        s.flags(),
        at,
        (truth(x)->Int_0, truth(y)->Int_0),
    );
    let (none, zero) = (each(-1i64, s.list()), each(0i64, s.list()));
    let yields = means::binary(BinaryOperation::And, back, other, s.flags());
    let stored = means::compare(Order::Ge, a.at, zero, s.flags());
    let own = means::select(stored, lines_by(s, a.at), none, s.list());
    lemma_at_each(-1i64, s.list(), at);
    lemma_at_each(0, s.list(), at);
    lemma_at_compare(Order::Ge, (a.at, zero), s.flags(), at, (n, 0));
    lemma_at_select((stored, lines_by(s, a.at), none), s.list(), at, n >= 0);
    lemma_at_select((yields, none, own), s.list(), at, x && y);
    if n >= 0 {
        assert(y == d.taken(d.beside(r)));
    }
}

/// Of a row without a place the same flag is a truth, whichever: it is not asked.
proof fn lemma_has_some(s: LineSizes, a: LineArrays, w: RunStart, (c, r): (int, int))
    requires
        asked(s, a, w, c) && 0 <= r < s.rows,
    ensures
        index_at(has_other_by(s, a.at)(w), c, r) == truth(true) || index_at(
            has_other_by(s, a.at)(w),
            c,
            r,
        ) == truth(false),
{
    let x = whose_by(s, a.at);
    let g = |k: int| cell(x(w), c, r, k);
    lemma_half(s, a, w, (c, r));
    lemma_asked(s, a, w, (c, r));
    reveal(LineSizes::fit);
    assert forall|k: int| 0 <= k < s.rows implies (#[trigger] g(k)) is Int by {
        lemma_asked(s, a, w, (c, k));
        let i = seq![r, k];
        assert(Seq::new(1, |j: int| i[seq![1usize][j] as int]) =~= seq![k]);
        assert(Seq::new(1, |j: int| i[seq![0usize][j] as int]) =~= seq![r]);
        assert(i[1] == k);
        reveal(select);
        reveal(compared);
        reveal(number);
        reveal(converted);
    }
    lemma_largest_is_known(g, s.rows as int);
    assert(x(w).ty == s.square(Element::I32)) by {
        reveal(select);
    }
    lemma_row_folded(Fold::Maximum, x, s.list(), (s.rows, s.rows), w, (c, r));
    reveal(compared);
    reveal(number);
}

/// The largest of some integers is one.
proof fn lemma_largest_is_known(g: spec_fn(int) -> HloNum, n: int)
    requires
        1 <= n,
        forall|k: int| 0 <= k < n ==> (#[trigger] g(k)) is Int,
    ensures
        folded(Fold::Maximum, Element::I32, g, n) is Int,
    decreases n,
{
    assert(g(n - 1) is Int);
    if n > 1 {
        lemma_largest_is_known(g, n - 1);
        reveal(two);
        reveal(two_integers);
    }
}

/// A row's flag stands at each of its numbers.
proof fn lemma_marks(s: LineSizes, x: HloMeaning, w: RunStart, (c, r): (int, int), e: int)
    ensures
        cell(marks_by(s, x)(w), c, r, e) == index_at(x(w), c, r),
{
    let i = seq![r, e];
    assert(Seq::new(1, |j: int| i[seq![0usize][j] as int]) =~= seq![r]);
}

/// What a half of a row's line had.
proof fn lemma_had(s: LineSizes, a: LineArrays, w: RunStart, (c, r): (int, int), (l, e): (int, int))
    requires
        asked(s, a, w, c) && 0 <= r < s.rows && 0 <= l < 2 && 0 <= e < s.wide,
        0 <= (store_of(s, a, w, c).slot)(r),
    ensures
        ({
            let from = if l == 0 {
                0u64
            } else {
                s.wide
            };
            cell(had_by(s, a, from)(w), c, r, e) == ((a.flat)(w).at)(
                c,
                seq![(store_of(s, a, w, c).slot)(r) / 2, l * s.wide + e],
            )
        }),
{
    let n = (store_of(s, a, w, c).slot)(r);
    lemma_asked(s, a, w, (c, r));
    lemma_half(s, a, w, (c, r));
    reveal(LineSizes::fit);
    let from = if l == 0 {
        0u64
    } else {
        s.wide
    };
    lemma_mul_basics(s.wide as int);
    assert(l * s.wide == from);
    let (pool, at, to) = ((a.flat)(w), lines_by(s, a.at)(w), s.line((2 * s.wide) as u64));
    let i = seq![r, e];
    assert(Seq::new(2, |j: int| i[j] + seq![0u64, from][j]) =~= seq![r, from + e]);
    lemma_row_taken(w, pool, at, to, c, r, seq![from + e]);
    assert(seq![r] + seq![from + e] =~= seq![r, from + e]);
    assert(seq![n / 2] + seq![from + e] =~= seq![n / 2, from + e]);
}

/// What a row brings for the other position of its line.
proof fn lemma_others(s: LineSizes, a: LineArrays, w: RunStart, (c, r): (int, int), e: int)
    requires
        asked(s, a, w, c) && 0 <= r < s.rows && 0 <= e < s.wide,
        0 <= (store_of(s, a, w, c).slot)(r),
    ensures
        ({
            let d = store_of(s, a, w, c);
            cell(others_by(s, a)(w), c, r, e) == d.brings(r, 1 - (d.slot)(r) % 2, e)
        }),
{
    let d = store_of(s, a, w, c);
    let (n, q) = ((d.slot)(r), row_beside(d, r));
    lemma_asked(s, a, w, (c, r));
    reveal(LineSizes::fit);
    lemma_had(s, a, w, (c, r), (0, e));
    lemma_had(s, a, w, (c, r), (1, e));
    lemma_half(s, a, w, (c, r));
    lemma_has_other(s, a, w, (c, r));
    lemma_other(s, a, w, (c, r));
    lemma_row_beside(d, r, r);
    lemma_marks(s, is_back_by(s, a.at), w, (c, r), e);
    lemma_marks(s, has_other_by(s, a.at), w, (c, r), e);
    assert(d.beside(r) / 2 == n / 2 && d.beside(r) % 2 == 1 - n % 2);
    lemma_row_taken(w, (a.new)(w), other_by(s, a.at)(w), s.line(s.wide), c, r, seq![e]);
    assert(seq![r] + seq![e] =~= seq![r, e] && seq![q] + seq![e] =~= seq![q, e]);
    reveal(select);
}

/// **What stands in the line that a row puts back** is what the numbers say.
pub proof fn lemma_both(
    (s, a): (LineSizes, LineArrays),
    k: RowPool,
    (w, c): (RunStart, int),
    (r, l, e): (int, int, int),
)
    requires
        asked(s, a, w, c) && 0 <= r < s.rows && 0 <= l < 2 && 0 <= e < s.wide && k.wide == s.wide,
        0 <= (store_of(s, a, w, c).slot)(r),
    ensures
        has_in_line((k, both_by(s, a), store_of(s, a, w, c)), (w, c), (r, l, e)),
{
    let d = store_of(s, a, w, c);
    let (back, line) = (marks_by(s, is_back_by(s, a.at)), s.line(s.wide));
    let (front, rest) = (
        means::select(back, others_by(s, a), a.new, line),
        means::select(back, a.new, others_by(s, a), line),
    );
    lemma_asked(s, a, w, (c, r));
    reveal(LineSizes::fit);
    lemma_half(s, a, w, (c, r));
    lemma_marks(s, is_back_by(s, a.at), w, (c, r), e);
    lemma_others(s, a, w, (c, r), e);
    lemma_mul_basics(s.wide as int);
    reveal(select);
    let parts = means::all_in(seq![front, rest], w);
    assert(parts[0] == front(w) && parts[1] == rest(w));
    assert(parts.drop_first()[0] == parts[1]);
    reveal_with_fuel(behind, 3);
    let i = seq![r, l * s.wide + e];
    assert(i.update(1, l * s.wide + e - s.wide) =~= seq![r, l * s.wide + e - s.wide]);
    assert(seq![r, l * s.wide + e - s.wide] =~= seq![r, e] || l == 0);
    assert(i =~= seq![r, e] || l == 1);
}

// ---------------------------------------------------------------- All of it
/// What the store by lines is given, from what the store of rows is.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn line_arrays((s, e): (LineSizes, Element), a: RowArrays) -> LineArrays {
    LineArrays {
        flat: means::reshape(a.pool, s.flat()),
        at: places_of(a.slots, e, s.rows),
        new: a.new,
    }
}

/// The sizes are the pool's, and the arrays have their types in every run.
#[verifier::opaque]
pub open spec fn lines_fit((k, s, e): (RowPool, LineSizes, Element), a: RowArrays) -> bool {
    &&& in_lines(k, s.lines as int) && s.fit() && s.wide == k.wide && s.element == k.t.element
    &&& e is I32 || e is I64
    &&& forall|w: RunStart| (#[trigger] (a.pool)(w)).ty == k.t
    &&& forall|w: RunStart| (#[trigger] (a.slots)(w)).ty == (Ty { element: e, shape: seq![s.rows] })
    &&& forall|w: RunStart| (#[trigger] (a.new)(w)).ty == s.line(s.wide)
}

/// The places are as the store by lines asks them, on a chip whose slots are as a store asks.
proof fn lemma_places_asked(
    (k, s, e): (RowPool, LineSizes, Element),
    a: RowArrays,
    (w, c, live): (RunStart, int, int),
)
    requires
        lines_fit((k, s, e), a) && slots_asked((a.slots)(w), c, live, k.places),
    ensures
        asked(s, line_arrays((s, e), a), w, c),
        has_slots(store_of(s, line_arrays((s, e), a), w, c), (a.slots)(w), c, s.rows as int),
{
    reveal(crate::proofs::store::places_of);
    reveal(lines_fit);
    reveal(in_lines);
    let b = line_arrays((s, e), a);
    let d = store_of(s, b, w, c);
    let slots = (a.slots)(w);
    lemma_all_slots(slots, c, live, k.places);
    reveal(slots_right);
    assert forall|r: int| 0 <= r < s.rows implies #[trigger] index_at((b.at)(w), c, r)
        == HloNum::Int(
        if slot_of(slots, c, r) < 0 {
            -1
        } else {
            slot_of(slots, c, r)
        },
    ) by {
        let n = slot_of(slots, c, r);
        assert(index_at(slots, c, r) == HloNum::Int(n) && n < k.places);
        reveal(LineSizes::fit);
        reveal(number);
        reveal(two);
        reveal(two_integers);
        reveal(converted);
    }
    assert(d.apart()) by {
        reveal(PairStore::apart);
        assert forall|r: int, q: int, p: int|
            0 <= p && #[trigger] d.has(r, p) && #[trigger] d.has(q, p) implies r == q by {
            assert(index_at((b.at)(w), c, r) is Int && index_at((b.at)(w), c, q) is Int);
            assert(index_at(slots, c, r) is Int && index_at(slots, c, q) is Int);
            if r != q {
                assert(index_at(slots, c, r) == index_at(slots, c, q));
            }
        }
    }
    assert((b.at)(w).ty == s.list()) by {
        reveal(converted);
    }
    assert(has_slots(d, slots, c, s.rows as int)) by {
        reveal(has_slots);
        assert forall|r: int| 0 <= r < s.rows implies #[trigger] has_slot(d, slots, c, r) by {
            assert(index_at((b.at)(w), c, r) is Int && index_at(slots, c, r) is Int);
        }
    }
    reveal(asked);
}

/// Number `e` of position `p` stands in the list of lines where the numbers look for it.
proof fn lemma_in_list(
    (k, s, e): (RowPool, LineSizes, Element),
    a: RowArrays,
    (w, c): (RunStart, int),
    i: HloIndex,
)
    requires
        lines_fit((k, s, e), a) && inside(k.t.shape, i),
    ensures
        (store_of(s, line_arrays((s, e), a), w, c).was)(k.place(i), k.number(i)) == ((a.pool)(
            w,
        ).at)(c, i),
{
    reveal(lines_fit);
    let (p, x) = (k.place(i), k.number(i));
    let one = by_line(k, s.lines as int);
    lemma_in_its_line(k, s.lines as int, i);
    assert(one.fits() && one.wide == 2 * s.wide && one.places == s.lines) by {
        reveal(in_lines);
        reveal(RowPool::fits);
        lemma_mul_is_associative(2, s.lines as int, k.wide);
        lemma_mul_is_associative(s.lines as int, 2, k.wide);
        lemma_mul_is_commutative(2, s.lines as int);
    }
    lemma_place_in_pool(one, i);
    let (h, n) = (one.place(i), one.number(i));
    let (t, j) = (s.flat().shape, seq![h, n]);
    lemma_flat_one(s.lines, h);
    lemma_flat_more(seq![s.lines], seq![h], (2 * s.wide) as u64, n);
    reveal(LineSizes::fit);
    assert(seq![s.lines].push((2 * s.wide) as u64) =~= t && seq![h].push(n) =~= j);
    assert(flat(t, j) == flat(k.t.shape, i));
    lemma_back(k.t.shape, i);
}

/// **The pool with its lines put back is the pool with the rows stored**: `out` is any store of the
/// lines that the rows put back.
pub proof fn lemma_lines_store_rows(
    (k, s, e): (RowPool, LineSizes, Element),
    a: RowArrays,
    out: HloMeaning,
)
    requires
        lines_fit((k, s, e), a),
        ({
            let b = line_arrays((s, e), a);
            stores_rows(
                by_line(k, s.lines as int),
                s.rows,
                RowArrays { pool: a.pool, slots: puts_by(s, b.at), new: both_by(s, b) },
                out,
            )
        }),
    ensures
        stores_rows(k, s.rows, a, out),
{
    let b = line_arrays((s, e), a);
    let one = by_line(k, s.lines as int);
    let lined = RowArrays { pool: a.pool, slots: puts_by(s, b.at), new: both_by(s, b) };
    assert(k.block == 1 && one.block == 1 && in_lines(k, s.lines as int)) by {
        reveal(lines_fit);
        reveal(in_lines);
    }
    lemma_mul_basics(k.places);
    lemma_mul_basics(one.places);
    assert forall|w: RunStart, c: int, live: int, i: HloIndex| #[trigger]
        k.asked((a.slots)(w), w.chips, (c, live)) && inside(
            k.t.shape,
            i,
        ) implies #[trigger] row_left_at(k, s.rows, a, out, (w, c), i) by {
        lemma_places_asked((k, s, e), a, (w, c, live));
        let x = line_run((k, s, e), a, w, c);
        lemma_puts_asked(s, b, (w, c));
        assert(slots_asked_everywhere((lined.slots)(w), w.chips, one.places)) by {
            reveal(slots_asked_everywhere);
            assert forall|o: int| 0 <= o < w.chips implies #[trigger] some_live_asked(
                (lined.slots)(w),
                o,
                one.places,
            ) by {
                assert(some_live_asked((a.slots)(w), o, k.places));
                reveal(some_live_asked);
                let n = choose|n: int| #[trigger] slots_asked((a.slots)(w), o, n, k.places);
                lemma_places_asked((k, s, e), a, (w, o, n));
                lemma_puts_asked(s, b, (w, o));
                assert(slots_asked((lined.slots)(w), o, s.rows as int, one.places));
            }
        }
        assert(one.asked((lined.slots)(w), w.chips, (c, s.rows as int)));
        assert(row_left_at(one, s.rows, lined, out, (w, c), i)) by {
            reveal(stores_rows);
        }
        lemma_go_by_numbers((k, s, e), a, w, c);
        lemma_line_left(x, out, i);
    }
    reveal(stores_rows);
}

/// The store by lines of run `w` on chip `c`, as the calls make it.
pub(crate) open spec fn line_run(
    (k, s, e): (RowPool, LineSizes, Element),
    a: RowArrays,
    w: RunStart,
    c: int,
) -> LineRun {
    let b = line_arrays((s, e), a);
    LineRun {
        k,
        lines: s.lines as int,
        rows: s.rows,
        a,
        puts: puts_by(s, b.at),
        both: both_by(s, b),
        d: store_of(s, b, w, c),
        w,
        c,
    }
}

/// All that the step from lines to rows asks of a run.
proof fn lemma_go_by_numbers(
    (k, s, e): (RowPool, LineSizes, Element),
    a: RowArrays,
    w: RunStart,
    c: int,
)
    requires
        lines_fit((k, s, e), a) && asked(s, line_arrays((s, e), a), w, c),
        has_slots(store_of(s, line_arrays((s, e), a), w, c), (a.slots)(w), c, s.rows as int),
    ensures
        line_run((k, s, e), a, w, c).goes_by_numbers(),
{
    let b = line_arrays((s, e), a);
    let (d, x) = (store_of(s, b, w, c), line_run((k, s, e), a, w, c));
    assert(s.wide == k.wide) by {
        reveal(lines_fit);
    }
    assert(d.apart()) by {
        reveal(asked);
    }
    assert forall|i: HloIndex| inside(k.t.shape, i) implies #[trigger] x.had(i) by {
        lemma_in_list((k, s, e), a, (w, c), i);
    }
    assert forall|r: int| 0 <= r < s.rows implies #[trigger] x.puts_back(r) by {
        lemma_puts(s, b, (w, c), r);
    }
    assert forall|r: int, l: int, n: int|
        0 <= r < s.rows && 0 <= l < 2 && 0 <= n < k.wide && d.place(r)
            >= 0 implies #[trigger] x.has_half(r, l, n) by {
        lemma_both((s, b), k, (w, c), (r, l, n));
    }
    assert forall|r: int, n: int| 0 <= r < s.rows && 0 <= n < k.wide implies #[trigger] x.brings(
        r,
        n,
    ) by {}
    reveal(LineRun::goes_by_numbers);
}

/// The lines that the rows put back are slots as a store asks them, one for each line.
proof fn lemma_puts_asked(s: LineSizes, a: LineArrays, (w, c): (RunStart, int))
    requires
        asked(s, a, w, c),
    ensures
        slots_asked(puts_by(s, a.at)(w), c, s.rows as int, s.lines as int),
{
    let (d, puts) = (store_of(s, a, w, c), puts_by(s, a.at)(w));
    assert(puts.ty == s.list()) by {
        reveal(select);
    }
    assert(d.apart()) by {
        reveal(asked);
    }
    assert forall|r: int| 0 <= r < s.rows implies (#[trigger] index_at(puts, c, r)) is Int
        && slot_of(puts, c, r) < s.lines by {
        lemma_puts(s, a, (w, c), r);
        lemma_asked(s, a, w, (c, r));
        reveal(LineSizes::fit);
    }
    assert(slots_known(puts, c)) by {
        reveal(slots_known);
    }
    assert(slots_in_pool(puts, c, s.rows as int, s.lines as int)) by {
        reveal(slots_in_pool);
        assert forall|r: int|
            0 <= r < s.rows && 0 <= #[trigger] slot_of(puts, c, r) implies slot_of(puts, c, r)
            < s.lines by {
            assert(index_at(puts, c, r) is Int);
        }
    }
    assert(slots_apart(puts, c, s.rows as int)) by {
        reveal(slots_apart);
        assert forall|r: int, q: int|
            0 <= r < q < s.rows && 0 <= #[trigger] slot_of(puts, c, r) implies slot_of(puts, c, r)
            != #[trigger] slot_of(puts, c, q) by {
            lemma_puts(s, a, (w, c), r);
            lemma_puts(s, a, (w, c), q);
            super::latent_pairs::lemma_places_apart(d, r, q);
        }
    }
    assert(none_past(puts, c, s.rows as int)) by {
        reveal(none_past);
    }
    reveal(slots_asked);
}

} // verus!
