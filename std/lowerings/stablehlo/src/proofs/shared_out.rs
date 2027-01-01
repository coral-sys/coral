//! **Rows that the chips share out and gather** (`made_by_the_owner`): each chip makes its own run
//! of a step's rows, and a gather puts them one behind the other on every chip. So a row is made by
//! ONE chip, its owner, of what this chip has of the operands.
//!
//! It is right for what any other chip has too, if the operands of the row are the same numbers on
//! all chips (`taken_alike`, `lemma_right_everywhere`). That is said of exact numbers and believes
//! nothing of bits; that a gather gives all chips the same bits is believed as of every gather
//! (`xla-equal-copies`).
//!
//! What is right of a row is a relation of the operands and the row (`Right`), so one rule serves
//! an operator with one value (`one_value`) and one that chooses.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::layout::Cut;
use crate::meaning::RunStart;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, ops::*, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    rows::*,
    shared_rows::{lemma_holds_own, lemma_run_of, run_of},
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_index_digits};
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What it is
/// The chip that makes row `i` of `rows` that the chips share evenly: the first has the first run
/// of them.
pub(crate) open spec fn owner(rows: int, chips: int, i: int) -> int {
    i / (rows / chips)
}

/// Row `i` of the value on chip `c`, if every element of it is known.
pub(crate) open spec fn row_there(v: HloValue, c: int, i: int) -> Option<Tensor> {
    if is_row(v, c, i) {
        Some(row_of(v, c, i))
    } else {
        None
    }
}

/// What is right for a row in a run: a relation of the operands' tensors and of the row that is
/// there, `None` where it is not known.
pub type Right = spec_fn(RunStart, Seq<Seq<Tensor>>, Option<Tensor>) -> bool;

/// Of an operator with one value: where it has one, the row is that.
pub(crate) open spec fn one_value<A: OpSpec>(words: Seq<nat>) -> Right {
    |w: RunStart, ins: Seq<Seq<Tensor>>, t: Option<Tensor>|
        A::exact(words, ins) is Some ==> t == A::exact(words, ins)
}

/// Row `at.1` of `out` on chip `at.0` is right for what chip `by.1` has of the operands in run
/// `by.0`, if this chip knows them all.
pub(crate) open spec fn right_for(
    right: Right,
    xs: Seq<OperandMeaning>,
    by: (RunStart, int),
    out: HloMeaning,
    at: (int, int),
) -> bool {
    all_known(xs, by.0, by.1, at.1) ==> right(
        by.0,
        tensors_of(xs, by.0, by.1, at.1),
        row_there(out(by.0), at.0, at.1),
    )
}

/// **`out` was shared out**: on every chip each of its `size.1` rows is right for what the row's
/// owner has of the operands. `size.0`: the chips.
#[verifier::opaque]
pub(crate) open spec fn made_by_the_owner(
    right: Right,
    size: (int, int),
    xs: Seq<OperandMeaning>,
    out: HloMeaning,
) -> bool {
    forall|w: RunStart, c: int, i: int|
        w.exact && w.chips == size.0 && 0 <= c < size.0 && 0 <= i < size.1 ==> #[trigger] right_for(
            right,
            xs,
            (w, owner(size.1, size.0, i)),
            out,
            (c, i),
        )
}

/// **Every chip has the same of the operand for row `i`**: the same numbers, or none has them.
#[verifier::opaque]
pub(crate) open spec fn taken_alike(x: OperandMeaning, w: RunStart, i: int) -> bool {
    forall|c: int| 0 <= c < w.chips ==> #[trigger] tensors_at(x, w, c, i) == tensors_at(x, w, 0, i)
}

// ---------------------------------------------------------------- The rule for one row
/// Each row has an owner among the chips, and a place among the owner's rows.
pub(crate) proof fn lemma_owner(rows: int, chips: int, i: int)
    requires
        chips > 0 && rows % chips == 0 && 0 <= i < rows,
    ensures
        0 <= owner(rows, chips, i) < chips,
        0 < rows / chips && rows == chips * (rows / chips),
        0 <= i % (rows / chips) < rows / chips,
        i == owner(rows, chips, i) * (rows / chips) + i % (rows / chips),
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(rows, chips);
    let own = rows / chips;
    assert(own > 0) by {
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(rows, chips);
        vstd::arithmetic::mul::lemma_mul_basics(chips);
    }
    lemma_index_digits(i as nat, chips as nat, own as nat);
}

/// Two chips have the same of the operands, if every chip has.
pub(crate) proof fn lemma_taken_alike(
    xs: Seq<OperandMeaning>,
    w: RunStart,
    (c, d): (int, int),
    i: int,
)
    requires
        0 <= c < w.chips && 0 <= d < w.chips,
        forall|a: int| 0 <= a < xs.len() ==> taken_alike(#[trigger] xs[a], w, i),
    ensures
        all_known(xs, w, c, i) == all_known(xs, w, d, i),
        tensors_of(xs, w, c, i) == tensors_of(xs, w, d, i),
{
    reveal(tensors_at);
    assert forall|a: int| 0 <= a < xs.len() implies #[trigger] tensors_at(xs[a], w, c, i)
        == tensors_at(xs[a], w, d, i) by {
        reveal(taken_alike);
        assert(taken_alike(xs[a], w, i));
        assert(tensors_at(xs[a], w, c, i) == tensors_at(xs[a], w, 0, i));
        assert(tensors_at(xs[a], w, d, i) == tensors_at(xs[a], w, 0, i));
    }
    assert(tensors_of(xs, w, c, i) =~= tensors_of(xs, w, d, i));
    assert(all_known(xs, w, c, i) == all_known(xs, w, d, i)) by {
        reveal(all_known);
        assert forall|a: int| 0 <= a < xs.len() implies (tensors_at(xs[a], w, c, i) is Some) == (
        #[trigger] tensors_at(xs[a], w, d, i) is Some) by {
            assert(tensors_at(xs[a], w, c, i) == tensors_at(xs[a], w, d, i));
        }
    }
}

/// **The row is right for what every chip `d` has**, on every chip `c`, where the operands are
/// alike.
pub(crate) proof fn lemma_right_everywhere(
    right: Right,
    size: (int, int),
    xs: Seq<OperandMeaning>,
    out: HloMeaning,
    w: RunStart,
    (c, d): (int, int),
    i: int,
)
    requires
        made_by_the_owner(right, size, xs, out),
        w.exact && w.chips == size.0 && size.0 > 0 && size.1 % size.0 == 0,
        0 <= c < size.0 && 0 <= d < size.0 && 0 <= i < size.1,
        forall|a: int| 0 <= a < xs.len() ==> taken_alike(#[trigger] xs[a], w, i),
    ensures
        right_for(right, xs, (w, d), out, (c, i)),
{
    lemma_owner(size.1, size.0, i);
    let o = owner(size.1, size.0, i);
    lemma_taken_alike(xs, w, (o, d), i);
    assert(right_for(right, xs, (w, o), out, (c, i))) by {
        reveal(made_by_the_owner);
    }
}

// ---------------------------------------------------------------- From a chip's own rows
/// Row `r` that chip `d` has of `y` is row `d * own + r` that it has of `x`: what a chip takes of
/// an operand for its own rows.
#[verifier::opaque]
pub(crate) open spec fn has_its_rows_of(
    y: OperandMeaning,
    x: OperandMeaning,
    size: (int, int),
) -> bool {
    forall|w: RunStart, d: int, r: int|
        w.exact && w.chips == size.0 && 0 <= d < size.0 && 0 <= r < size.1 / size.0
            ==> #[trigger] tensors_at(y, w, d, r) == tensors_at(x, w, d, d * (size.1 / size.0) + r)
}

/// `made` is right on each chip for the rows that this chip has of the operands.
#[verifier::opaque]
pub(crate) open spec fn right_on_its_own(
    right: Right,
    (chips, own): (int, int),
    ys: Seq<OperandMeaning>,
    made: HloMeaning,
) -> bool {
    forall|w: RunStart, d: int, r: int|
        w.exact && w.chips == chips && 0 <= d < chips && 0 <= r < own ==> #[trigger] right_for(
            right,
            ys,
            (w, d),
            made,
            (d, r),
        )
}

/// On every chip row `i` of `out` is row `i % own` of its owner's `made`.
#[verifier::opaque]
pub(crate) open spec fn gathers(out: HloMeaning, made: HloMeaning, size: (int, int)) -> bool {
    forall|w: RunStart, c: int, i: int|
        w.exact && w.chips == size.0 && 0 <= c < size.0 && 0 <= i < size.1 ==> #[trigger] row_there(
            out(w),
            c,
            i,
        ) == row_there(made(w), owner(size.1, size.0, i), i % (size.1 / size.0))
}

/// An operator's lowering of a chip's own rows is right for them.
pub(crate) proof fn lemma_lowered_on_its_own<A: OpSpec>(
    words: Seq<nat>,
    (chips, own): (int, int),
    ys: Seq<OperandMeaning>,
    made: HloMeaning,
)
    requires
        lowers::<A>(words, own, ys, made),
    ensures
        right_on_its_own(one_value::<A>(words), (chips, own), ys, made),
{
    reveal(right_on_its_own);
    assert forall|w: RunStart, d: int, r: int|
        w.exact && w.chips == chips && 0 <= d < chips && 0 <= r < own implies #[trigger] right_for(
        one_value::<A>(words),
        ys,
        (w, d),
        made,
        (d, r),
    ) by {
        assert(lowers_at::<A>(words, ys, made, w, d, r)) by {
            reveal(lowers);
        }
        reveal(lowers_at);
    }
}

/// **Rows that each chip made right for its own, gathered in the chips' order, were shared out.**
pub(crate) proof fn lemma_gathered_is_shared(
    right: Right,
    size: (int, int),
    (xs, ys): (Seq<OperandMeaning>, Seq<OperandMeaning>),
    (out, made): (HloMeaning, HloMeaning),
)
    requires
        size.0 > 0 && size.1 % size.0 == 0 && xs.len() == ys.len(),
        forall|a: int| 0 <= a < xs.len() ==> has_its_rows_of(#[trigger] ys[a], xs[a], size),
        right_on_its_own(right, (size.0, size.1 / size.0), ys, made),
        gathers(out, made, size),
    ensures
        made_by_the_owner(right, size, xs, out),
{
    reveal(tensors_at);
    reveal(made_by_the_owner);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && w.chips == size.0 && 0 <= c < size.0 && 0 <= i
            < size.1 implies #[trigger] right_for(
        right,
        xs,
        (w, owner(size.1, size.0, i)),
        out,
        (c, i),
    ) by {
        lemma_owner(size.1, size.0, i);
        let own = size.1 / size.0;
        let (o, r) = (owner(size.1, size.0, i), i % own);
        assert forall|a: int| 0 <= a < xs.len() implies #[trigger] tensors_at(xs[a], w, o, i)
            == tensors_at(ys[a], w, o, r) by {
            assert(has_its_rows_of(ys[a], xs[a], size));
            reveal(has_its_rows_of);
            assert(tensors_at(ys[a], w, o, r) == tensors_at(xs[a], w, o, o * own + r));
        }
        assert(tensors_of(xs, w, o, i) =~= tensors_of(ys, w, o, r));
        assert(all_known(xs, w, o, i) ==> all_known(ys, w, o, r)) by {
            reveal(all_known);
            assert forall|a: int| 0 <= a < ys.len() && all_known(xs, w, o, i) implies (
            #[trigger] tensors_at(ys[a], w, o, r)) is Some by {
                assert(tensors_at(xs[a], w, o, i) == tensors_at(ys[a], w, o, r));
            }
        }
        assert(right_for(right, ys, (w, o), made, (o, r))) by {
            reveal(right_on_its_own);
        }
        assert(row_there(out(w), c, i) == row_there(made(w), o, r)) by {
            reveal(gathers);
        }
    }
}

/// The chips' runs of rows one behind the other, by one gather; `made` itself on a mesh of one.
pub(crate) open spec fn one_behind_another(made: HloMeaning, to: Ty, chips: u64) -> HloMeaning {
    if chips == 1 {
        made
    } else {
        means::all_gather(Cut { axis: 0, parts: chips }, made, to)
    }
}

/// Element `e` of row `i` on chip `c` is the owner's, in a run whose numbers the reading speaks of:
/// in an exact one, and of integers in every one.
pub(crate) proof fn lemma_gathered_cell(
    made: HloMeaning,
    (of, to): (Ty, Ty),
    chips: u64,
    w: RunStart,
    (c, i, e): (int, int, int),
)
    requires
        chips > 0 && of.shape.len() == 2 && to.shape.len() == 2,
        to.element == of.element && to.shape[0] == chips * of.shape[0],
        typed_as(made, of) && (w.exact || !float_format(of.element)),
        w.chips == chips && 0 <= c < chips && 0 <= i < to.shape[0],
    ensures
        ({
            let (own, rows) = (of.shape[0] as int, to.shape[0] as int);
            &&& own == rows / chips as int && rows % chips as int == 0
            &&& cell(one_behind_another(made, to, chips)(w), c, i, e) == cell(
                made(w),
                owner(rows, chips as int, i),
                i % own,
                e,
            )
        }),
{
    let (own, rows) = (of.shape[0] as int, to.shape[0] as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(chips as int, own);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(own, chips as int);
    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(own, chips as int);
    lemma_owner(rows, chips as int, i);
    let (o, r) = (owner(rows, chips as int, i), i % own);
    assert(made(w).ty == of) by {
        reveal(typed_as);
    }
    if chips == 1 {
        assert(o == 0 && r == i && c == 0);
    } else {
        lemma_holds_own(chips as int, c, o);
        reveal(all_gather);
        assert(seq![i, e].update(0, r) =~= seq![r, e]);
    }
}

/// **A gather in the chips' order gathers**, of rows of any numbers.
pub(crate) proof fn lemma_gathers(made: HloMeaning, of: Ty, to: Ty, chips: u64)
    requires
        chips > 0 && of.shape.len() == 2 && to.shape.len() == 2,
        to.element == of.element && to.shape[1] == of.shape[1],
        to.shape[0] == chips * of.shape[0],
        typed_as(made, of),
    ensures
        gathers(one_behind_another(made, to, chips), made, (chips as int, to.shape[0] as int)),
{
    let (out, rows) = (one_behind_another(made, to, chips), to.shape[0] as int);
    reveal(gathers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && w.chips == chips && 0 <= c < chips && 0 <= i < rows implies #[trigger] row_there(
        out(w),
        c,
        i,
    ) == row_there(made(w), owner(rows, chips as int, i), i % (rows / chips as int)) by {
        lemma_gathered_cell(made, (of, to), chips, w, (c, i, 0));
        let (o, r) = (owner(rows, chips as int, i), i % (rows / chips as int));
        assert(made(w).ty == of) by {
            reveal(typed_as);
        }
        assert(out(w).ty.shape == to.shape && out(w).ty.element == to.element) by {
            if chips == 1 {
                assert(to.shape =~= of.shape);
            } else {
                reveal(all_gather);
            }
        }
        assert forall|e: int| #[trigger] cell(out(w), c, i, e) == cell(made(w), o, r, e) by {
            lemma_gathered_cell(made, (of, to), chips, w, (c, i, e));
        }
        lemma_same_row((out(w), made(w)), (c, i), (o, r));
    }
}

/// **Each chip's own rows are the ones that the gathered value has in its run**: what a chip made
/// for itself it can take as its rows of what all have.
pub(crate) proof fn lemma_has_its_rows_of(out: HloMeaning, made: HloMeaning, size: (int, int))
    requires
        gathers(out, made, size) && size.0 > 0 && size.1 % size.0 == 0,
    ensures
        has_its_rows_of(OperandMeaning::Rows(made), OperandMeaning::Rows(out), size),
{
    reveal(tensors_at);
    let (y, x, own) = (OperandMeaning::Rows(made), OperandMeaning::Rows(out), size.1 / size.0);
    reveal(has_its_rows_of);
    assert forall|w: RunStart, d: int, r: int|
        w.exact && w.chips == size.0 && 0 <= d < size.0 && 0 <= r
            < own implies #[trigger] tensors_at(y, w, d, r) == tensors_at(x, w, d, d * own + r) by {
        let i = d * own + r;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(size.1, size.0);
        assert(0 <= i < size.1) by {
            vstd::arithmetic::mul::lemma_mul_nonnegative(d, own);
            lemma_digits(d as nat, size.0 as nat, r as nat, own as nat);
        }
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(i, own, d, r);
        assert(owner(size.1, size.0, i) == d && i % own == r);
        assert(row_there(out(w), d, i) == row_there(made(w), d, r)) by {
            reveal(gathers);
        }
        reveal(tensor_of);
    }
}

/// **The run of its rows that a chip cuts out of a value which it has whole** (`own_rows` of the
/// emitter) is its rows of that value.
pub(crate) proof fn lemma_own_rows(x: HloMeaning, of: Ty, (chips, own): (u64, u64))
    requires
        0 < chips <= i32::MAX && of.shape.len() == 2 && of.shape[0] == chips * own,
        typed_as(x, of),
    ensures
        ({
            let runs = Ty { element: of.element, shape: seq![chips, own, of.shape[1]] };
            let to = Ty { element: of.element, shape: seq![own, of.shape[1]] };
            has_its_rows_of(
                OperandMeaning::Rows(run_of(x, runs, to)),
                OperandMeaning::Rows(x),
                (chips as int, of.shape[0] as int),
            )
        }),
{
    reveal(tensors_at);
    let runs = Ty { element: of.element, shape: seq![chips, own, of.shape[1]] };
    let to = Ty { element: of.element, shape: seq![own, of.shape[1]] };
    let (mine, n, rows) = (run_of(x, runs, to), chips as int, of.shape[0] as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(n, own as int);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(own as int, n);
    assert(rows / n == own);
    reveal(has_its_rows_of);
    assert forall|w: RunStart, d: int, r: int|
        w.exact && w.chips == n && 0 <= d < n && 0 <= r < rows / n implies #[trigger] tensors_at(
        OperandMeaning::Rows(mine),
        w,
        d,
        r,
    ) == tensors_at(OperandMeaning::Rows(x), w, d, d * (rows / n) + r) by {
        assert(x(w).ty == of) by {
            reveal(typed_as);
        }
        assert(mine(w).ty == to) by {
            reveal(take_rows);
        }
        assert forall|e: int| 0 <= e < of.shape[1] implies #[trigger] cell(mine(w), d, r, e)
            == cell(x(w), d, d * own + r, e) by {
            lemma_run_of(x, of, (chips, own), w, (d, r, e));
        }
        lemma_same_row((mine(w), x(w)), (d, r), (d, d * own + r));
        reveal(tensor_of);
    }
}

/// An operand that is one for all items, as a weight, is its own rows of itself.
pub(crate) proof fn lemma_flat_has_its_rows(m: HloMeaning, size: (int, int))
    ensures
        has_its_rows_of(OperandMeaning::Flat(m), OperandMeaning::Flat(m), size),
{
    reveal(tensors_at);
    reveal(has_its_rows_of);
    reveal(tensor_of);
}

/// Two rows with the same elements are one row.
proof fn lemma_same_row((x, y): (HloValue, HloValue), (c, i): (int, int), (d, j): (int, int))
    requires
        x.ty.element == y.ty.element && x.ty.shape.len() == 2 && y.ty.shape.len() == 2,
        x.ty.shape[1] == y.ty.shape[1],
        forall|e: int| 0 <= e < x.ty.shape[1] ==> #[trigger] cell(x, c, i, e) == cell(y, d, j, e),
    ensures
        row_there(x, c, i) == row_there(y, d, j),
{
    let e = x.ty.element;
    assert(is_row(x, c, i) == is_row(y, d, j)) by {
        reveal(is_row);
        if is_row(x, c, i) {
            assert forall|k: int| 0 <= k < y.ty.shape[1] implies is_known(
                e,
                #[trigger] cell(y, d, j, k),
            ) by {
                assert(cell(x, c, i, k) == cell(y, d, j, k));
            }
        }
    }
    assert(row_of(x, c, i) =~= row_of(y, d, j)) by {
        reveal(row_of);
    }
}

} // verus!
