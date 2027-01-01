//! **A view that has one half of a pool at each row's slot** (`is_half`): a point is a live row,
//! the member 0, a number of the row, a live page and a position in it, and it is there where the
//! row's slot is that place. Both ways are said: what a point is, and that each live row with a
//! slot has its points. The first gives what a view reads or stores, the second that a launch says
//! that it writes there.
//!
//! What a view has of a position is a **run** of its numbers (`PoolRun`): a key or a value of a
//! pool whose positions are both, one behind the other (`is_half`), or some numbers of a position
//! that has room for more.
use super::facts::SlotWords;
use super::flat::{is_param, no_word, word_sum};
#[cfg(verus_keep_ghost)]
use super::flat::{coordinate, lemma_factors, lemma_param, lemma_simple, param_sum, Flat, WordSum};
use crate::compose::dense::rows::is_always;
use crate::compose::formats::bytes;
use super::super::bytes::named::Lies;
#[cfg(verus_keep_ghost)]
use crate::compose::dense::rows::lemma_view_parts;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::ByteReading, num::*, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::stored::{names_rows, StoredRows};
use coral_plan_schema::data::ViewWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_multiply_divide_lt},
    mul::{
        lemma_mul_is_associative, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
    },
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

/// A pool as the contract's bytes have it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PoolBytes {
    /// Where it lies.
    pub at: Lies,
    /// The slots, and the positions of a page.
    pub slots: SlotWords,
    /// The numbers of a key, and of a value.
    pub long: u64,
}

impl PoolBytes {
    /// The byte in the buffer at which number `e` of a half stands, at position `s` of the pool.
    pub(crate) open spec fn byte(self, half: int, s: int, e: int) -> int {
        self.at.first + ((s * 2 + half) * self.long + e) * width(self.at.element)
    }
}

/// So many numbers of each position of a pool, one behind the other.
pub ghost struct PoolRun {
    /// Where the pool lies.
    pub at: Lies,
    /// The slots, and the positions of a page.
    pub slots: SlotWords,
    /// Numbers from one position to the next.
    pub step: int,
    /// Which number of a position is the run's first.
    pub first: int,
    /// How many numbers it has.
    pub many: int,
}

impl PoolRun {
    /// The byte in the buffer at which number `e` of the run stands, at position `s` of the pool.
    pub(crate) open spec fn byte(self, s: int, e: int) -> int {
        self.at.first + (s * self.step + self.first + e) * width(self.at.element)
    }
}

impl PoolBytes {
    /// A half of each position, as a run: 0 the keys, 1 the values.
    pub(crate) open spec fn run(self, half: int) -> PoolRun {
        PoolRun {
            at: self.at,
            slots: self.slots,
            step: 2 * self.long,
            first: half * self.long,
            many: self.long as int,
        }
    }
}

/// A number of a half, by the half and by its run.
proof fn lemma_half_byte(b: PoolBytes, half: int, s: int, e: int)
    ensures
        b.run(half).byte(s, e) == b.byte(half, s, e),
{
    lemma_mul_is_distributive_add_other_way(b.long as int, s * 2, half);
    lemma_mul_is_associative(s, 2, b.long as int);
}

/// The slot that a point is of.
pub(crate) open spec fn slot_at(s: SlotWords, pt: Point) -> int {
    pt[3] * s.positions + pt[4]
}

/// **View `v` has the run `b` of the pool at each row's slot.**
#[verifier::opaque]
pub(crate) open spec fn is_run(v: View, b: PoolRun) -> bool {
    &&& v.rank == 5 && v.bounds.len() == 5 && v.cells.len() == 1
    &&& v.cells[0].buffer == b.at.array().buffer && v.cells[0].dtype.width == width(b.at.element)
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& v.bounds[0] == param_sum(b.slots.rows) && v.bounds[3] == param_sum(b.slots.pages)
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.bounds[1])) == Some(1int)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[2])) == Some(b.many)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[4])) == Some(b.slots.positions as int)
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 5 && pt[1] == 0 ==> #[trigger] eval_affine(m, args, pt, v.cells[0].offset)
            == Some(b.byte(slot_at(b.slots, pt), pt[2]))
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 5 && #[trigger] guards_hold(m, args, pt, v.guards) ==> b.slots.slot(
            m,
            args,
            pt[0],
        ) == HloNum::Int(slot_at(b.slots, pt)) && slot_at(b.slots, pt) >= 0
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 5 && word_there(b.slots, m, args, pt[0]) && b.slots.slot(m, args, pt[0])
            == HloNum::Int(slot_at(b.slots, pt)) && slot_at(b.slots, pt) >= 0
            ==> #[trigger] guards_hold(m, args, pt, v.guards)
}

/// **View `v` has half `half` of the pool at each row's slot**: the run that the half is.
#[verifier::opaque]
pub(crate) open spec fn is_half(v: View, b: PoolBytes, half: int) -> bool {
    &&& is_run(v, b.run(half)) && v.cells.len() == 1
    &&& v.cells[0].buffer == b.at.array().buffer && v.cells[0].dtype.width == width(b.at.element)
}

/// Memory has the word of row `r`, in a buffer that the launch has.
pub(crate) open spec fn word_there(s: SlotWords, m: Mem, args: Args, r: int) -> bool {
    args.base.contains_key(s.table.array().buffer) && s.slot(m, args, r) is Int
}

// ---------------------------------------------------------------- The terms of such a view
/// The place of a number, term by term.
proof fn lemma_place_terms(b: PoolRun, pt: Point)
    ensures
        ({
            let (w, positions) = (width(b.at.element) as int, b.slots.positions as int);
            let one = b.step * w;
            b.byte(slot_at(b.slots, pt), pt[2]) == b.at.first + b.first * w + (positions * one)
                * pt[3] + one * pt[4] + w * pt[2]
        }),
{
    let (w, positions) = (width(b.at.element) as int, b.slots.positions as int);
    let (p, q, e, one) = (pt[3], pt[4], pt[2], b.step * w);
    let s = p * positions + q;
    // The position's numbers, the run's first, and the number's own place in it.
    lemma_mul_is_distributive_add_other_way(w, s * b.step + b.first, e);
    lemma_mul_is_distributive_add_other_way(w, s * b.step, b.first);
    lemma_mul_is_associative(s, b.step, w);
    lemma_mul_is_commutative(e, w);
    // The position, by its page and its place there.
    lemma_mul_is_distributive_add_other_way(one, p * positions, q);
    lemma_mul_is_associative(p, positions, one);
    lemma_mul_is_commutative(p, positions * one);
    lemma_mul_is_commutative(q, one);
}

/// The run of `of.1` numbers from number `of.0` of a position on, `step` of them to the next.
pub(crate) open spec fn run_of(at: Lies, slots: SlotWords, step: u64, of: (u64, u64)) -> PoolRun {
    PoolRun { at, slots, step: step as int, first: of.0 as int, many: of.1 as int }
}

/// The cell's byte, if its factors are those of the run.
fn has_place(v: &ViewWire, (at, slots): (&Lies, &SlotWords), step: u64, of: (u64, u64)) -> (r: bool)
    requires
        v.cells.len() == 1,
    ensures
        r ==> forall|m: Mem, args: Args, pt: Point|
            pt.len() == 5 && pt[1] == 0 ==> #[trigger] eval_affine(
                m,
                args,
                pt,
                read_affine(v.cells@[0].offset),
            ) == Some(run_of(*at, *slots, step, of).byte(slot_at(*slots, pt), pt[2])),
{
    let Some(f) = no_word(&v.cells[0].offset, 5) else {
        return false;
    };
    let wide = bytes(at.element) as i64;
    if step > i64::MAX as u64 || of.0 > i64::MAX as u64 || slots.positions > i64::MAX as u64 {
        return false;
    }
    let Some(one) = (step as i64).checked_mul(wide) else {
        return false;
    };
    let Some(page) = (slots.positions as i64).checked_mul(one) else {
        return false;
    };
    let Some(own) = (of.0 as i64).checked_mul(wide) else {
        return false;
    };
    let Some(first) = at.first.checked_add(own) else {
        return false;
    };
    // The member is 0 at every point, so its factor says nothing.
    if !f.is(first, (0, f.d1, wide), (page, one)) {
        return false;
    }
    proof {
        let b = run_of(*at, *slots, step, of);
        assert forall|m: Mem, args: Args, pt: Point|
            pt.len() == 5 && pt[1] == 0 implies #[trigger] eval_affine(
            m,
            args,
            pt,
            read_affine(v.cells@[0].offset),
        ) == Some(b.byte(slot_at(*slots, pt), pt[2])) by {
            lemma_factors(f, pt);
            lemma_place_terms(b, pt);
            assert(coordinate(pt, 0) == pt[0] && coordinate(pt, 1) == 0 && coordinate(pt, 2)
                == pt[2] && coordinate(pt, 3) == pt[3] && coordinate(pt, 4) == pt[4]);
            assert(f.d1 * coordinate(pt, 1) == 0);
            assert(f.at(args, pt) == Some(b.byte(slot_at(*slots, pt), pt[2])));
        }
    }
    true
}

/// What the coordinates add in the three conditions: nothing, the point's place, and that below 0.
proof fn lemma_three_places(there: Flat, above: Flat, below: Flat, s: SlotWords, pt: Point)
    requires
        pt.len() == 5,
        ({
            let n = s.positions as int;
            &&& there.d0 == 0 && there.d1 == 0 && there.d2 == 0 && there.d3 == 0 && there.d4 == 0
            &&& above.d0 == 0 && above.d1 == 0 && above.d2 == 0 && above.d3 == n && above.d4 == 1
            &&& below.d0 == 0 && below.d1 == 0 && below.d2 == 0 && below.d3 == -n && below.d4 == -1
        }),
    ensures
        there.of_point(pt) == 0,
        above.of_point(pt) == slot_at(s, pt),
        below.of_point(pt) == -slot_at(s, pt),
{
    let n = s.positions as int;
    lemma_factors(there, pt);
    lemma_factors(above, pt);
    lemma_factors(below, pt);
    assert(coordinate(pt, 3) == pt[3] && coordinate(pt, 4) == pt[4]);
    lemma_mul_is_commutative(pt[3], n);
    vstd::arithmetic::mul::lemma_mul_unary_negation(n, pt[3]);
}

/// The sum's word at a point is the slot of the point's row, wherever memory has it.
spec fn reads_slot(f: WordSum, s: SlotWords) -> bool {
    &&& s.words_are(f)
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() > 0 && (#[trigger] f.word(m, args, pt)) is Some ==> args.base.contains_key(
            s.table.array().buffer,
        ) && s.slot(m, args, pt[0]) == HloNum::Int(f.word(m, args, pt)->0)
}

/// What a condition is at a point: `x`, and the row's slot more or less.
spec fn with_slot(s: SlotWords, (m, args, r): (Mem, Args, int), x: int, more: bool) -> Option<int> {
    if !word_there(s, m, args, r) {
        None
    } else if more {
        Some(x + s.slot(m, args, r)->Int_0)
    } else {
        Some(x - s.slot(m, args, r)->Int_0)
    }
}

/// One condition at a point.
proof fn lemma_condition_at(f: WordSum, s: SlotWords, m: Mem, args: Args, pt: Point, x: int)
    requires
        reads_slot(f, s) && pt.len() > 0,
        f.sum.constant == 0 && f.sum.param is None && f.sum.of_point(pt) == x,
        f.times == 1 || f.times == -1,
    ensures
        f.at(m, args, pt) == with_slot(s, (m, args, pt[0]), x, f.times == 1),
{
    lemma_simple(f.times as int, f.word(m, args, pt)->0);
    if word_there(s, m, args, pt[0]) {
        s.lemma_word_there(f, m, args, pt);
    }
}

/// Three conditions hold where each has a value that is not below 0.
proof fn lemma_three_hold(gs: Seq<Affine>, m: Mem, args: Args, pt: Point)
    requires
        gs.len() == 3,
    ensures
        guards_hold(m, args, pt, gs) <==> {
            &&& eval_affine(m, args, pt, gs[0]) matches Some(a) && a >= 0
            &&& eval_affine(m, args, pt, gs[1]) matches Some(b) && b >= 0
            &&& eval_affine(m, args, pt, gs[2]) matches Some(c) && c >= 0
        },
{
    let holds = |k: int| eval_affine(m, args, pt, gs[k]) matches Some(n) && n >= 0;
    if holds(0) && holds(1) && holds(2) {
        assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            gs[k],
        ) matches Some(n) && n >= 0) by {
            assert(k == 0 || k == 1 || k == 2);
        }
    }
}

/// **The three conditions at a point**: the row has a slot, and it is the point's place.
proof fn lemma_slot_conditions(
    gs: Seq<Affine>,
    (there, above, below): (WordSum, WordSum, WordSum),
    s: SlotWords,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        gs.len() == 3 && pt.len() == 5,
        reads_slot(there, s) && reads_slot(above, s) && reads_slot(below, s),
        there.times == 1 && above.times == -1 && below.times == 1,
        there.sum.constant == 0 && above.sum.constant == 0 && below.sum.constant == 0,
        there.sum.param is None && above.sum.param is None && below.sum.param is None,
        there.sum.of_point(pt) == 0,
        above.sum.of_point(pt) == slot_at(s, pt) && below.sum.of_point(pt) == -slot_at(s, pt),
        eval_affine(m, args, pt, gs[0]) == there.at(m, args, pt),
        eval_affine(m, args, pt, gs[1]) == above.at(m, args, pt),
        eval_affine(m, args, pt, gs[2]) == below.at(m, args, pt),
    ensures
        guards_hold(m, args, pt, gs) <==> word_there(s, m, args, pt[0]) && s.slot(m, args, pt[0])
            == HloNum::Int(slot_at(s, pt)) && slot_at(s, pt) >= 0,
{
    let at = slot_at(s, pt);
    lemma_condition_at(there, s, m, args, pt, 0);
    lemma_condition_at(above, s, m, args, pt, at);
    lemma_condition_at(below, s, m, args, pt, -at);
    lemma_three_hold(gs, m, args, pt);
}

/// The three conditions: the row has a slot, and it is no more and no less than the point's place.
fn has_guards(v: &ViewWire, s: &SlotWords) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args, pt: Point|
            pt.len() == 5 && #[trigger] guards_hold(m, args, pt, read_affines(v.guards@))
                ==> s.slot(m, args, pt[0]) == HloNum::Int(slot_at(*s, pt)) && slot_at(*s, pt) >= 0,
        r ==> forall|m: Mem, args: Args, pt: Point|
            pt.len() == 5 && word_there(*s, m, args, pt[0]) && s.slot(m, args, pt[0])
                == HloNum::Int(slot_at(*s, pt)) && slot_at(*s, pt) >= 0 ==> #[trigger] guards_hold(
                m,
                args,
                pt,
                read_affines(v.guards@),
            ),
{
    if v.guards.len() != 3 || s.positions > i64::MAX as u64 {
        return false;
    }
    let n = s.positions as i64;
    let (Some(there), Some(above), Some(below)) = (
        word_sum(&v.guards[0], 5),
        word_sum(&v.guards[1], 5),
        word_sum(&v.guards[2], 5),
    ) else {
        return false;
    };
    let right = there.sum.is(0, (0, 0, 0), (0, 0)) && there.times == 1 && above.sum.is(
        0,
        (0, 0, 0),
        (n, 1),
    ) && above.times == -1 && below.sum.is(0, (0, 0, 0), (-n, -1)) && below.times == 1;
    if !right || !s.is_slot(&there, false) || !s.is_slot(&above, false) || !s.is_slot(
        &below,
        false,
    ) {
        return false;
    }
    proof {
        let gs = read_affines(v.guards@);
        assert(reads_slot(there, *s) && reads_slot(above, *s) && reads_slot(below, *s));
        assert forall|m: Mem, args: Args, pt: Point| pt.len() == 5 implies {
            let is = s.slot(m, args, pt[0]) == HloNum::Int(slot_at(*s, pt)) && slot_at(*s, pt) >= 0;
            &&& #[trigger] guards_hold(m, args, pt, gs) ==> is
            &&& word_there(*s, m, args, pt[0]) && is ==> guards_hold(m, args, pt, gs)
        } by {
            lemma_three_places(there.sum, above.sum, below.sum, *s, pt);
            assert(eval_affine(m, args, pt, gs[0]) == there.at(m, args, pt));
            assert(eval_affine(m, args, pt, gs[1]) == above.at(m, args, pt));
            assert(eval_affine(m, args, pt, gs[2]) == below.at(m, args, pt));
            lemma_slot_conditions(gs, (there, above, below), *s, m, args, pt);
        }
    }
    true
}

/// **Whether the view is that run of the pool**, at the slots of the live rows.
pub(crate) fn check_run(
    v: &ViewWire,
    (at, slots): (&Lies, &SlotWords),
    step: u64,
    of: (u64, u64),
) -> (r: bool)
    ensures
        r ==> is_run(read_view(*v), run_of(*at, *slots, step, of)),
{
    if v.rank != 5 || v.bounds.len() != 5 || v.cells.len() != 1 {
        return false;
    }
    let c = &v.cells[0];
    if c.buffer.0 != at.buffer.0 || c.width != bytes(at.element) || !is_always(&v.lane, 0) {
        return false;
    }
    if of.1 > i64::MAX as u64 || slots.positions > i64::MAX as u64 {
        return false;
    }
    let (Some(rows), Some(pages)) = (is_param(&v.bounds[0]), is_param(&v.bounds[3])) else {
        return false;
    };
    if rows != slots.rows || pages != slots.pages || !is_always(&v.bounds[1], 1) || !is_always(
        &v.bounds[2],
        of.1 as i64,
    ) || !is_always(&v.bounds[4], slots.positions as i64) {
        return false;
    }
    if !has_place(v, (at, slots), step, of) || !has_guards(v, slots) {
        return false;
    }
    proof {
        lemma_view_parts(*v);
        assert(read_view(*v).guards == read_affines(v.guards@)) by {
            reveal(read_view);
        }
        reveal(is_run);
    }
    true
}

/// **Whether the view is that half of the pool**, at the slots of the live rows.
pub(crate) fn check_half(v: &ViewWire, b: &PoolBytes, half: u64) -> (r: bool)
    requires
        half < 2,
    ensures
        r ==> is_half(read_view(*v), *b, half as int),
{
    let Some(step) = b.long.checked_mul(2) else {
        return false;
    };
    let first = if half == 0 {
        0
    } else {
        b.long
    };
    if !check_run(v, (&b.at, &b.slots), step, (first, b.long)) {
        return false;
    }
    proof {
        lemma_simple(half as int, b.long as int);
        assert(run_of(b.at, b.slots, step, (first, b.long)) == b.run(half as int));
        reveal(is_half);
        reveal(is_run);
    }
    true
}

// ---------------------------------------------------------------- What follows of it
/// The pool of the bytes is the store's.
pub(crate) open spec fn is_of(b: PoolBytes, at: StoredRows) -> bool {
    &&& at.pool == b.at.array() && at.table == b.slots.table.array() && at.t.element == b.at.element
    &&& at.t.shape[1] == b.slots.positions && at.long() == b.long
}

/// What a point of the view is.
pub(crate) proof fn lemma_point_of_run(v: View, b: PoolRun, m: Mem, args: Args, pt: Point)
    requires
        is_run(v, b),
        point_ok(m, args, v, pt),
    ensures
        pt.len() == 5 && pt[1] == 0 && 0 <= pt[2] < b.many,
        0 <= pt[3] && 0 <= pt[4] < b.slots.positions,
        b.slots.slot(m, args, pt[0]) == HloNum::Int(slot_at(b.slots, pt)),
        eval_affine(m, args, pt, v.cells[0].offset) == Some(b.byte(slot_at(b.slots, pt), pt[2])),
{
    reveal(is_run);
    assert(eval_linear(args, pt, v.bounds[1]) == Some(1int));
    assert(eval_linear(args, pt, v.bounds[2]) == Some(b.many));
    assert(eval_linear(args, pt, v.bounds[4]) == Some(b.slots.positions as int));
    lemma_param(b.slots.pages, args, pt);
    assert(eval_linear(args, pt, v.bounds[3]) is Some);
}

/// **An output's view of the half names its row's numbers there**, if its codec reads the format.
pub(crate) proof fn lemma_names_rows(
    rd: ByteReading,
    v: View,
    b: PoolBytes,
    at: StoredRows,
    half: int,
)
    requires
        is_half(v, b, half) && is_of(b, at),
        v.codec == (rd.codec)(at.format),
    ensures
        names_rows(rd, v, at, half),
{
    assert forall|m: Mem, args: Args, pt: Point| #[trigger] point_ok(m, args, v, pt) implies {
        let s = pt[3] * at.t.shape[1] + pt[4];
        &&& pt.len() == 5 && pt[1] == 0 && 0 <= pt[2] < at.long()
        &&& 0 <= pt[3] && 0 <= pt[4] < at.t.shape[1]
        &&& at.said(m, args, pt[0]) == HloNum::Int(s)
        &&& eval_affine(m, args, pt, v.cells[0].offset) == Some(
            at.pool.start + at.place(half, s, pt[2]) * width(at.t.element),
        )
    } by {
        assert(is_run(v, b.run(half))) by {
            reveal(is_half);
        }
        lemma_point_of_run(v, b.run(half), m, args, pt);
        lemma_half_byte(b, half, slot_at(b.slots, pt), pt[2]);
    }
    reveal(is_half);
    reveal(is_run);
    reveal(names_rows);
}

/// **A live row with a slot has each of its numbers at a point of the view.**
pub(crate) proof fn lemma_point_in_run(
    v: View,
    b: PoolRun,
    m: Mem,
    args: Args,
    (r, e): (int, int),
    s: int,
) -> (pt: Point)
    requires
        is_run(v, b),
        word_there(b.slots, m, args, r) && b.slots.slot(m, args, r) == HloNum::Int(s),
        args.ints.contains_key(ParamId(b.slots.rows as nat)) && 0 <= r < args.ints[ParamId(
            b.slots.rows as nat,
        )],
        args.ints.contains_key(ParamId(b.slots.pages as nat)) && 0 <= s < b.slots.positions
            * args.ints[ParamId(b.slots.pages as nat)],
        0 <= e < b.many && b.slots.positions > 0,
    ensures
        point_ok(m, args, v, pt),
        eval_affine(m, args, pt, v.cells[0].offset) == Some(b.byte(s, e)),
{
    reveal(is_run);
    let n = b.slots.positions as int;
    let pages = args.ints[ParamId(b.slots.pages as nat)];
    let pt = seq![r, 0, e, s / n, s % n];
    lemma_fundamental_div_mod(s, n);
    lemma_mul_is_commutative(n, s / n);
    lemma_div_pos_is_pos(s, n);
    lemma_multiply_divide_lt(s, n, pages);
    assert(pt.len() == 5 && pt[0] == r && pt[1] == 0 && pt[2] == e && pt[3] == s / n && pt[4] == s
        % n);
    assert(slot_at(b.slots, pt) == s);
    lemma_param(b.slots.rows, args, pt);
    lemma_param(b.slots.pages, args, pt);
    assert forall|k: int| 0 <= k < 5 implies match #[trigger] eval_linear(args, pt, v.bounds[k]) {
        Some(t) => 0 <= pt[k] < t,
        None => false,
    } by {
        assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4);
    }
    assert(guards_hold(m, args, pt, v.guards));
    pt
}

/// The same of a half.
pub(crate) proof fn lemma_point_at_slot(
    v: View,
    b: PoolBytes,
    half: int,
    m: Mem,
    args: Args,
    (r, e): (int, int),
    s: int,
) -> (pt: Point)
    requires
        is_half(v, b, half),
        word_there(b.slots, m, args, r) && b.slots.slot(m, args, r) == HloNum::Int(s),
        args.ints.contains_key(ParamId(b.slots.rows as nat)) && 0 <= r < args.ints[ParamId(
            b.slots.rows as nat,
        )],
        args.ints.contains_key(ParamId(b.slots.pages as nat)) && 0 <= s < b.slots.positions
            * args.ints[ParamId(b.slots.pages as nat)],
        0 <= e < b.long && b.slots.positions > 0,
    ensures
        point_ok(m, args, v, pt),
        eval_affine(m, args, pt, v.cells[0].offset) == Some(b.byte(half, s, e)),
{
    assert(is_run(v, b.run(half))) by {
        reveal(is_half);
    }
    lemma_half_byte(b, half, s, e);
    lemma_point_in_run(v, b.run(half), m, args, (r, e), s)
}

} // verus!
