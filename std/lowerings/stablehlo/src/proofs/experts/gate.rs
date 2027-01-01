//! **How far a row opens the shared expert** (`shared_gate` in [`crate::emit::experts::fused`]):
//! the sigmoid of the row times one line of weights. The weights come as one array for all rows,
//! and the program sums along them (`is_shared_gate`).
#[cfg(verus_keep_ghost)]
use crate::builder::lengths_left;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::*,
    gated::is_sigmoid,
    indices::{lemma_along, lemma_folded_sum, lemma_length_of_line, lemma_two},
    norm::lemma_one_line_left,
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::sum::sum_range;
#[cfg(verus_keep_ghost)]
use coral_op_dense::recurrent::delta::sigmoid;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_small_mod;
use vstd::prelude::*;

verus! {

/// The row times the line of weights.
pub(crate) open spec fn score_of(x: Tensor, share: Tensor) -> real {
    sum_range(|k: int| x[k] * share[k], 0, x.len() as int)
}

/// **`out` is for each row the sigmoid of its score**, on each chip of what the chip has.
#[verifier::opaque]
pub(crate) open spec fn is_shared_gate(out: HloMeaning, x: HloMeaning, share: HloMeaning) -> bool {
    forall|w: RunStart, c: int, r: int|
        w.exact && is_row(x(w), c, r) && is_flat(share(w), c) ==> #[trigger] cell(out(w), c, r, 0)
            == HloNum::Real(sigmoid(score_of(row_of(x(w), c, r), flat_of(share(w), c))))
}

/// The one line's weights as a column, and the product with it.
pub(crate) open spec fn scores_by(
    row: HloMeaning,
    share: HloMeaning,
    of: Element,
    (rows, width): (u64, u64),
) -> HloMeaning {
    means::dot(
        (Seq::empty(), Seq::empty()),
        (seq![1usize], seq![0usize]),
        row,
        means::reshape(share, Ty { element: of, shape: seq![width, 1] }),
        Ty { element: Element::F32, shape: seq![rows, 1] },
    )
}

/// Folding away dimension 0 of two reads down the column.
pub(crate) proof fn lemma_down(width: u64, k: int, a: int)
    requires
        0 <= k < width,
    ensures
        woven(2, seq![0usize], unflat(seq![width], k), seq![a]) == seq![k, a],
{
    let dims = seq![0usize];
    lemma_column_left();
    reveal_with_fuel(unflat, 2);
    assert(seq![width].drop_last() =~= Seq::<u64>::empty());
    lemma_small_mod(k as nat, width as nat);
    assert(unflat(seq![width], k) =~= seq![k]);
    let left = left_of(2, dims);
    assert(dims[0] == 0usize);
    assert(dims.contains(0usize) && !dims.contains(1usize));
    assert(left[0] == 1int);
    assert(left.contains(1int));
    assert(dims.index_of(0usize) == 0 && left.index_of(1int) == 0);
    assert(woven(2, dims, seq![k], seq![a]) =~= seq![k, a]);
}

/// Of two dimensions the second is left without the first.
pub(crate) proof fn lemma_column_left()
    ensures
        left_of(2, seq![0usize]) == seq![1int],
{
    let dims = seq![0usize];
    reveal_with_fuel(left_of, 3);
    assert(dims[0] == 0usize);
    assert(dims.contains(0usize) && !dims.contains(1usize));
    assert(left_of(1, dims) =~= Seq::<int>::empty());
    assert(left_of(2, dims) =~= seq![1int]);
}

/// The shape of the scores, as the builder says it of the product.
pub(crate) proof fn lemma_scores_shape(rows: u64, width: u64)
    ensures
        lengths_left(seq![width, 1u64], seq![0usize]) == seq![1u64],
        lengths_left(seq![rows, width], seq![1usize]) == seq![rows],
{
    lemma_column_left();
    lemma_one_line_left(rows, width);
    assert(lengths_left(seq![width, 1u64], seq![0usize]) =~= seq![1u64]);
}

/// Number `k` of the column is number `k` of the array.
proof fn lemma_column(share: HloMeaning, of: Element, width: u64, w: RunStart, c: int, k: int)
    requires
        w.exact && 0 <= k < width && share(w).ty == (Ty { element: of, shape: seq![width] }),
        float_format(of) && is_flat(share(w), c),
    ensures
        flat_of(share(w), c).len() == width,
        cell(means::reshape(share, Ty { element: of, shape: seq![width, 1u64] })(w), c, k, 0)
            == HloNum::Real(flat_of(share(w), c)[k]),
{
    let s = seq![width];
    lemma_two(width, 1, k, 0);
    reveal_with_fuel(volume, 2);
    assert(s.drop_last() =~= Seq::<u64>::empty());
    assert(volume(s) == width);
    reveal(is_flat);
    reveal(flat_of);
    assert(is_known(of, (share(w).at)(c, unflat(s, k))));
    assert(k * 1 + 0 == k);
}

/// **The calls of the gate.** `row` is the rows in the format of the weights.
pub(crate) proof fn lemma_shared_gate(
    (x, share): (HloMeaning, HloMeaning),
    (row, out): (HloMeaning, HloMeaning),
    of: (Element, Element),
    (rows, width): (u64, u64),
)
    requires
        float_format(of.0) && float_format(of.1),
        typed_as(x, Ty { element: of.0, shape: seq![rows, width] }),
        typed_as(share, Ty { element: of.1, shape: seq![width] }),
        typed_as(row, Ty { element: of.1, shape: seq![rows, width] }),
        same_numbers(row, x),
        is_sigmoid(out, scores_by(row, share, of.1, (rows, width))),
    ensures
        is_shared_gate(out, x, share),
{
    reveal(is_shared_gate);
    let scores = scores_by(row, share, of.1, (rows, width));
    let column = means::reshape(share, Ty { element: of.1, shape: seq![width, 1] });
    assert forall|w: RunStart, c: int, r: int|
        w.exact && is_row(x(w), c, r) && is_flat(share(w), c) implies #[trigger] cell(
        out(w),
        c,
        r,
        0,
    ) == HloNum::Real(sigmoid(score_of(row_of(x(w), c, r), flat_of(share(w), c)))) by {
        let (l, m) = (row_of(x(w), c, r), flat_of(share(w), c));
        assert(x(w).ty == (Ty { element: of.0, shape: seq![rows, width] }) && row(w).ty == (Ty {
            element: of.1,
            shape: seq![rows, width],
        }) && share(w).ty == (Ty { element: of.1, shape: seq![width] })) by {
            reveal(typed_as);
        }
        let f = |k: int| l[k] * m[k];
        let none = Seq::<usize>::empty();
        let (along, down) = (none + seq![1usize], none + seq![0usize]);
        let i = seq![r, 0int];
        let sizes = lengths(row(w).ty.shape, seq![1usize]);
        let left = left_of(2, along).len() as int;
        let g = |k: int|
            two(
                BinaryOperation::Multiply,
                Element::F32,
                (row(w).at)(c, woven(2, along, i.take(0) + unflat(sizes, k), i.subrange(0, left))),
                (column(w).at)(c, woven(2, down, i.take(0) + unflat(sizes, k), i.skip(left))),
            );
        assert(along =~= seq![1usize] && down =~= seq![0usize]);
        lemma_length_of_line(rows, width);
        assert(left == 1) by {
            lemma_one_line_left(rows, width);
            assert(lengths_left(row(w).ty.shape, along).len() == 1);
        }
        assert(l.len() == width) by {
            reveal(row_of);
        }
        assert(i.subrange(0, left) =~= seq![r] && i.skip(left) =~= seq![0int]);
        assert forall|k: int| 0 <= k < width implies #[trigger] g(k) == HloNum::Real(f(k)) by {
            assert(i.take(0) + unflat(sizes, k) =~= unflat(seq![width], k));
            lemma_along(width, k, r);
            lemma_down(width, k, 0);
            lemma_column(share, of.1, width, w, c, k);
            assert(cell(row(w), c, r, k) == HloNum::Real(l[k])) by {
                reveal(is_row);
                reveal(row_of);
                reveal(same_numbers);
                assert(is_known(of.0, cell(x(w), c, r, k)));
            }
            reveal(two);
            reveal(two_reals);
        }
        lemma_folded_sum(Element::F32, g, f, width as int);
        assert(cell(scores(w), c, r, 0) == HloNum::Real(score_of(l, m))) by {
            reveal(dot);
        }
        reveal(is_sigmoid);
    }
}

} // verus!
