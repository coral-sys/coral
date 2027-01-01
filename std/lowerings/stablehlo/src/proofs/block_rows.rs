//! `coral/lookup-in-block` and `coral/lookup-back`: a row of a table that the program finds by the
//! position itself, the position's place in its block, or so many places before it.
//!
//! Both are one relation with another number for the row (`takes_row_named`): the row's number is
//! made of the position with whole numbers (`names`), and it is one of the table's whatever the
//! position is. So nothing is asked of a position. **That is what makes a dead row harmless**: its
//! position is whatever the step's table holds there.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Number, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{indices::*, lookup::lemma_flat_of_one, picked::lemma_row_taken, rows::*};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::{Meaning, ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::entry::{row_back, LookupBack, LookupInBlock};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_mod_bound, lemma_mod_mod, lemma_small_mod},
    mul::lemma_mul_basics,
    power2::{lemma2_to64, lemma_pow2_adds, lemma_pow2_pos, pow2},
};
use vstd::prelude::*;

verus! {

/// The sizes of such a lookup.
pub ghost struct NamedRows {
    /// The rows of the items, one position each.
    pub rows: u64,
    /// The rows of the table.
    pub entries: u64,
    /// The numbers of a row.
    pub width: u64,
}

/// **Each item has the table's row that its position names**, on every chip: row `row(p)` for the
/// position `p`. Of a table of integers it is said in both readings, so also of the bits of
/// numbers.
#[verifier::opaque]
pub open spec fn takes_row_named(
    out: HloMeaning,
    pos: HloMeaning,
    table: HloMeaning,
    s: NamedRows,
    row: spec_fn(int) -> int,
) -> bool {
    forall|w: RunStart, c: int, i: int, q: int|
        #![trigger cell(out(w), c, i, q)]
        (w.exact || !float_format(out(w).ty.element)) && 0 <= c < w.chips && 0 <= i < s.rows && 0
            <= q < s.width ==> (cell(pos(w), c, i, 0) matches HloNum::Int(p) ==> cell(
            out(w),
            c,
            i,
            q,
        ) == (table(w).at)(c, seq![row(p), q]))
}

/// `at` has the number `row(p)` where `x` has the number `p`.
#[verifier::opaque]
pub open spec fn names(at: HloMeaning, x: HloMeaning, row: spec_fn(int) -> int) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        (x(w).at)(c, i) matches HloNum::Int(p) ==> #[trigger] (at(w).at)(c, i) == HloNum::Int(
            row(p),
        )
}

/// The place of a position in its block.
// verus-lint: allow(no-new-open-spec): which row a position reads
pub open spec fn place_in(block: u64) -> spec_fn(int) -> int {
    |p: int| p % block as int
}

/// The row so many places before the position, by the operator's own word.
// verus-lint: allow(no-new-open-spec): which row a position reads
pub open spec fn places_back(words: Seq<nat>) -> spec_fn(int) -> int {
    |p: int| row_back(words, p)
}

// ---------------------------------------------------------------- The number of the row
/// The lowest bits of an integer, negative or not, are its remainder by the power of two.
proof fn lemma_low_bits(e: Element, p: int, block: u64, n: nat)
    requires
        e is I32 || e is I64,
        n < 31 && block == pow2(n),
    ensures
        two_integers(BinaryOperation::And, e, p, block - 1) == HloNum::Int(p % block as int),
{
    let (all, bits) = (
        patterns(e),
        if e is I32 {
            32nat
        } else {
            64nat
        },
    );
    lemma2_to64();
    lemma_pow2_pos(n);
    assert(block <= pow2(30)) by {
        lemma_pow2_adds(n, (30 - n) as nat);
        lemma_pow2_pos((30 - n) as nat);
        vstd::arithmetic::mul::lemma_mul_inequality(1, pow2((30 - n) as nat) as int, block as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(pow2((30 - n) as nat) as int, block as int);
    }
    let a = pattern(e, p);
    lemma_mod_bound(p, all);
    lemma_small_mod((block - 1) as nat, all as nat);
    assert(pattern(e, block - 1) == block - 1);
    assert((a as u64) & ((block - 1) as u64) == (a as u64) % block) by {
        vstd::bits::lemma_u64_low_bits_mask_is_mod(a as u64, n);
    }
    // The whole number of patterns is a multiple of the block.
    lemma_pow2_adds(n, (bits - n) as nat);
    lemma_pow2_pos((bits - n) as nat);
    assert(all == pow2(bits) && all == block * pow2((bits - n) as nat));
    lemma_mod_mod(p, block as int, pow2((bits - n) as nat) as int);
    assert(a % block as int == p % block as int);
    lemma_mod_bound(a, block as int);
    reveal(two_integers);
}

/// **The call that finds the place in the block.**
pub(crate) proof fn lemma_place_named(x: HloMeaning, to: Ty, block: u64, n: nat)
    requires
        to.element is I32 || to.element is I64,
        n < 31 && block == pow2(n) && block <= i32::MAX,
    ensures
        names(
            means::binary(
                BinaryOperation::And,
                x,
                means::constant(Number::Int((block - 1) as i64), to),
                to,
            ),
            x,
            place_in(block),
        ),
{
    lemma_pow2_pos(n);
    reveal(names);
    reveal(two);
    reveal(number);
    assert forall|w: RunStart, c: int, i: HloIndex| (x(w).at)(c, i) is Int implies #[trigger] (
    means::binary(
        BinaryOperation::And,
        x,
        means::constant(Number::Int((block - 1) as i64), to),
        to,
    )(w).at)(c, i) == HloNum::Int(place_in(block)((x(w).at)(c, i)->Int_0)) by {
        lemma_low_bits(to.element, (x(w).at)(c, i)->Int_0, block, n);
    }
}

/// The numbers of the three calls that find a row further back, for one position.
proof fn lemma_held_back(e: Element, p: int, (entries, width, back): (u64, u64, u64))
    requires
        e is I32 || e is I64,
        0 < entries && back + entries - 1 <= i32::MAX,
    ensures
        ({
            let last = back + entries - 1;
            let words = seq![entries as nat, width as nat, back as nat];
            let from = two_integers(BinaryOperation::Maximum, e, p, back as int);
            &&& from is Int
            &&& two_integers(BinaryOperation::Minimum, e, from->Int_0, last) matches HloNum::Int(
                held,
            ) && two_integers(BinaryOperation::Subtract, e, held, back as int) == HloNum::Int(
                row_back(words, p),
            )
        }),
{
    reveal(two_integers);
}

/// **The three calls that find the row before the position, held at the table's two ends**: first
/// held from below and from above, and then the places taken away, so that no number on the way is
/// past what the type counts, whatever the position.
pub(crate) proof fn lemma_back_named(x: HloMeaning, to: Ty, (entries, width, back): (u64, u64, u64))
    requires
        to.element is I32 || to.element is I64,
        0 < entries && back + entries - 1 <= i32::MAX,
    ensures
        ({
            let first = means::constant(Number::Int(back as i64), to);
            let last = means::constant(Number::Int((back + entries - 1) as i64), to);
            let from = means::binary(BinaryOperation::Maximum, x, first, to);
            let held = means::binary(BinaryOperation::Minimum, from, last, to);
            names(
                means::binary(BinaryOperation::Subtract, held, first, to),
                x,
                places_back(seq![entries as nat, width as nat, back as nat]),
            )
        }),
{
    let (e, sizes) = (to.element, (entries, width, back));
    let words = seq![entries as nat, width as nat, back as nat];
    let first = means::constant(Number::Int(back as i64), to);
    let last = means::constant(Number::Int((back + entries - 1) as i64), to);
    let from = means::binary(BinaryOperation::Maximum, x, first, to);
    let held = means::binary(BinaryOperation::Minimum, from, last, to);
    let at = means::binary(BinaryOperation::Subtract, held, first, to);
    assert(number(Number::Int(back as i64), e) == HloNum::Int(back as int) && number(
        Number::Int((back + entries - 1) as i64),
        e,
    ) == HloNum::Int(back + entries - 1)) by {
        reveal(number);
    }
    assert forall|w: RunStart, c: int, i: HloIndex| (x(w).at)(c, i) is Int implies #[trigger] (at(
        w,
    ).at)(c, i) == HloNum::Int(places_back(words)((x(w).at)(c, i)->Int_0)) by {
        lemma_held_back(e, (x(w).at)(c, i)->Int_0, sizes);
        reveal(two);
    }
    reveal(names);
}

// ---------------------------------------------------------------- The row
/// The values of such a lookup, in their order.
pub ghost struct NamedValues {
    /// The positions, as they are given.
    pub pos: HloMeaning,
    /// The table.
    pub table: HloMeaning,
    /// The positions, one behind the other.
    pub each: HloMeaning,
    /// The numbers of the rows.
    pub named: HloMeaning,
    /// These as i32.
    pub at: HloMeaning,
    /// The rows.
    pub out: HloMeaning,
}

/// **The calls give each item the row that its position names.**
pub(crate) proof fn lemma_rows_found(
    v: NamedValues,
    s: NamedRows,
    to: (Ty, Ty),
    row: spec_fn(int) -> int,
)
    requires
        s.entries <= i32::MAX && (forall|p: int| 0 <= #[trigger] row(p) < s.entries),
        typed_as(v.pos, to.0) && to.0.shape == seq![s.rows, 1u64],
        to.0.element is I32 || to.0.element is I64,
        typed_as(v.table, to.1) && to.1.shape == seq![s.entries, s.width],
        v.each == means::reshape(v.pos, Ty { element: to.0.element, shape: seq![s.rows] }),
        names(v.named, v.each, row),
        typed_as(v.at, Ty { element: Element::I32, shape: seq![s.rows] }),
        if to.0.element is I32 {
            v.at == v.named
        } else {
            v.at == means::convert(v.named, Ty { element: Element::I32, shape: seq![s.rows] })
        },
        v.out == means::take_rows(
            v.table,
            v.at,
            Ty { element: to.1.element, shape: seq![s.rows, s.width] },
        ),
    ensures
        takes_row_named(v.out, v.pos, v.table, s, row),
{
    let ty = Ty { element: to.1.element, shape: seq![s.rows, s.width] };
    reveal(takes_row_named);
    assert forall|w: RunStart, c: int, i: int, q: int|
        #![trigger cell((v.out)(w), c, i, q)]
        (w.exact || !float_format((v.out)(w).ty.element)) && 0 <= c < w.chips && 0 <= i < s.rows
            && 0 <= q < s.width && cell((v.pos)(w), c, i, 0) is Int implies cell(
        (v.out)(w),
        c,
        i,
        q,
    ) == ((v.table)(w).at)(c, seq![row(cell((v.pos)(w), c, i, 0)->Int_0), q]) by {
        let p = cell((v.pos)(w), c, i, 0)->Int_0;
        let n = row(p);
        lemma_flat_of_one(s.rows, i);
        lemma_two(s.rows, 1, i, 0);
        lemma_mul_basics(i);
        assert(((v.each)(w).at)(c, seq![i]) == HloNum::Int(p)) by {
            reveal(typed_as);
        }
        assert(((v.named)(w).at)(c, seq![i]) == HloNum::Int(n)) by {
            reveal(names);
        }
        assert(((v.at)(w).at)(c, seq![i]) == HloNum::Int(n)) by {
            reveal(converted);
        }
        assert((v.table)(w).ty == to.1 && (v.at)(w).ty.shape == seq![s.rows]) by {
            reveal(typed_as);
        }
        lemma_row_taken(w, (v.table)(w), (v.at)(w), ty, c, i, seq![q]);
        assert(seq![i] + seq![q] =~= seq![i, q] && seq![n] + seq![q] =~= seq![n, q]);
    }
}

// ---------------------------------------------------------------- The operators' values
/// A whole number is its own floor.
proof fn lemma_floor_of_whole(x: real, p: int)
    requires
        x == p as real,
    ensures
        x.floor() == p,
{
}

/// What the operands of such a node are to one item, and what its row has of them.
proof fn lemma_row_named(
    v: (HloMeaning, HloMeaning, HloMeaning),
    s: NamedRows,
    to: (Ty, Ty),
    row: spec_fn(int) -> int,
    of: (RunStart, int, int),
) -> (p: int)
    requires
        takes_row_named(v.2, v.0, v.1, s, row) && (forall|p: int|
            0 <= #[trigger] row(p) < s.entries),
        typed_as(v.0, to.0) && to.0.shape == seq![s.rows, 1u64] && !float_format(to.0.element),
        typed_as(v.1, to.1) && to.1.shape == seq![s.entries, s.width],
        typed_as(v.2, Ty { element: to.1.element, shape: seq![s.rows, s.width] }),
        of.0.exact && 0 <= of.1 < of.0.chips && 0 <= of.2 < s.rows,
        all_known(seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(v.1)], of.0, of.1, of.2),
    ensures
        ({
            let xs = seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(v.1)];
            let ins = tensors_of(xs, of.0, of.1, of.2);
            let got = row_of((v.2)(of.0), of.1, of.2);
            &&& ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1
            &&& ins[0][0].len() == 1 && ins[0][0][0] == p as real
            &&& is_row((v.2)(of.0), of.1, of.2) && got.len() == s.width
            &&& forall|q: int|
                0 <= q < s.width ==> #[trigger] got[q] == ins[1][0][row(p) * s.width + q]
        }),
{
    reveal(tensors_at);
    let (pos, table, out) = v;
    let (w, c, i) = of;
    let xs = seq![OperandMeaning::Rows(pos), OperandMeaning::Flat(table)];
    let ins = tensors_of(xs, w, c, i);
    assert(is_row(pos(w), c, i) && is_flat(table(w), c) && ins[0] == seq![row_of(pos(w), c, i)]
        && ins[1] == seq![flat_of(table(w), c)]) by {
        reveal(all_known);
        reveal(tensor_of);
        assert(tensor_of(xs[0], w, c, i) is Some && tensor_of(xs[1], w, c, i) is Some);
    }
    assert(pos(w).ty == to.0 && table(w).ty == to.1 && out(w).ty == (Ty {
        element: to.1.element,
        shape: seq![s.rows, s.width],
    })) by {
        reveal(typed_as);
    }
    let x = cell(pos(w), c, i, 0);
    assert(x is Int && row_of(pos(w), c, i).len() == 1 && row_of(pos(w), c, i)[0]
        == x->Int_0 as real) by {
        reveal(is_row);
        reveal(row_of);
    }
    let p = x->Int_0;
    assert forall|q: int| 0 <= q < s.width implies is_known(
        to.1.element,
        #[trigger] cell(out(w), c, i, q),
    ) && real_of(cell(out(w), c, i, q)) == flat_of(table(w), c)[row(p) * s.width + q] by {
        reveal(takes_row_named);
        lemma_two(s.entries, s.width, row(p), q);
        reveal(is_flat);
        reveal(flat_of);
        assert(is_known(to.1.element, (table(w).at)(c, unflat(to.1.shape, row(p) * s.width + q))));
    }
    assert(is_row(out(w), c, i)) by {
        reveal(is_row);
    }
    reveal(row_of);
    p
}

/// **The rows at the places in the block are the operator's value.**
pub(crate) proof fn lemma_in_block(
    v: (HloMeaning, HloMeaning, HloMeaning),
    s: NamedRows,
    to: (Ty, Ty),
)
    requires
        0 < s.entries && takes_row_named(v.2, v.0, v.1, s, place_in(s.entries)),
        typed_as(v.0, to.0) && to.0.shape == seq![s.rows, 1u64] && !float_format(to.0.element),
        typed_as(v.1, to.1) && to.1.shape == seq![s.entries, s.width],
        typed_as(v.2, Ty { element: to.1.element, shape: seq![s.rows, s.width] }),
    ensures
        lowers::<ShapedOp<LookupInBlock>>(
            seq![s.entries as nat, s.width as nat],
            s.rows as int,
            seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(v.1)],
            v.2,
        ),
{
    let words = seq![s.entries as nat, s.width as nat];
    let row = place_in(s.entries);
    let xs = seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(v.1)];
    assert forall|p: int| 0 <= #[trigger] row(p) < s.entries by {
        lemma_mod_bound(p, s.entries as int);
    }
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < s.rows implies #[trigger] lowers_at::<
        ShapedOp<LookupInBlock>,
    >(words, xs, v.2, w, c, i) by {
        reveal(lowers_at);
        if all_known(xs, w, c, i) {
            let p = lemma_row_named(v, s, to, row, (w, c, i));
            let ins = tensors_of(xs, w, c, i);
            if let Some(t) = <ShapedOp<LookupInBlock> as OpSpec>::exact(words, ins) {
                let got = row_of((v.2)(w), c, i);
                lemma_floor_of_whole(ins[0][0][0], p);
                assert(t == Seq::new(
                    <LookupInBlock as Meaning>::gives(words),
                    |q: int| <LookupInBlock as Meaning>::at(words, ins, q),
                ));
                assert forall|q: int| 0 <= q < s.width implies got[q] == #[trigger] t[q] by {
                    assert(t[q] == ins[1][0][row(p) * s.width + q]);
                }
                assert(got =~= t);
            }
        }
    }
}

/// **The rows so many places back are the operator's value.**
pub(crate) proof fn lemma_back(
    v: (HloMeaning, HloMeaning, HloMeaning),
    s: NamedRows,
    to: (Ty, Ty),
    back: u64,
)
    requires
        ({
            let words = seq![s.entries as nat, s.width as nat, back as nat];
            0 < s.entries && takes_row_named(v.2, v.0, v.1, s, places_back(words))
        }),
        typed_as(v.0, to.0) && to.0.shape == seq![s.rows, 1u64] && !float_format(to.0.element),
        typed_as(v.1, to.1) && to.1.shape == seq![s.entries, s.width],
        typed_as(v.2, Ty { element: to.1.element, shape: seq![s.rows, s.width] }),
    ensures
        lowers::<ShapedOp<LookupBack>>(
            seq![s.entries as nat, s.width as nat, back as nat],
            s.rows as int,
            seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(v.1)],
            v.2,
        ),
{
    let words = seq![s.entries as nat, s.width as nat, back as nat];
    let row = places_back(words);
    let xs = seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(v.1)];
    assert forall|p: int| 0 <= #[trigger] row(p) < s.entries by {}
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < s.rows implies #[trigger] lowers_at::<
        ShapedOp<LookupBack>,
    >(words, xs, v.2, w, c, i) by {
        reveal(lowers_at);
        if all_known(xs, w, c, i) {
            let p = lemma_row_named(v, s, to, row, (w, c, i));
            let ins = tensors_of(xs, w, c, i);
            if let Some(t) = <ShapedOp<LookupBack> as OpSpec>::exact(words, ins) {
                let got = row_of((v.2)(w), c, i);
                lemma_floor_of_whole(ins[0][0][0], p);
                assert(t == Seq::new(
                    <LookupBack as Meaning>::gives(words),
                    |q: int| <LookupBack as Meaning>::at(words, ins, q),
                ));
                assert forall|q: int| 0 <= q < s.width implies got[q] == #[trigger] t[q] by {
                    assert(t[q] == ins[1][0][row(p) * s.width + q]);
                }
                assert(got =~= t);
            }
        }
    }
}

} // verus!
