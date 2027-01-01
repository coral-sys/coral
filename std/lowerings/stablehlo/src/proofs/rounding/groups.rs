//! **A row cut into its groups**: number `e` of a row of `groups` times `group` numbers is number
//! `e % group` of group `e / group`. The program lays each group of each row as a line of its own;
//! the largest of a line is the operator's largest size; and a number of each group comes to the
//! group's members by a product with a matrix that says whose number is whose.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Number, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    greedy::{lemma_folded_largest, lemma_row_folded},
    indices::*,
    rows::{cell, real_of},
};
#[cfg(verus_keep_ghost)]
use coral_math::sum::lemma_sum_range_one;
#[cfg(verus_keep_ghost)]
use coral_op_quant::scale::{largest_size, lemma_largest_size, size_of_real};
use vstd::prelude::*;

verus! {

/// The sizes that a row and its groups may have.
pub(crate) open spec fn sizes_fit(rows: u64, groups: u64, group: u64) -> bool {
    &&& groups > 0 && group > 0 && groups * group <= u64::MAX
    &&& rows * (groups * group) <= u64::MAX
}

/// So many lines may be counted.
pub(crate) proof fn lemma_lines_fit(rows: u64, groups: u64, group: u64)
    requires
        sizes_fit(rows, groups, group),
    ensures
        rows * groups <= u64::MAX,
{
    vstd::arithmetic::mul::lemma_mul_is_associative(rows as int, groups as int, group as int);
    vstd::arithmetic::mul::lemma_mul_nonnegative(rows as int, groups as int);
    vstd::arithmetic::mul::lemma_mul_inequality(1, group as int, rows * groups);
    vstd::arithmetic::mul::lemma_mul_is_commutative(rows * groups, group as int);
}

/// **Each group of a row as a line of its own.**
pub(crate) proof fn lemma_line(
    w: RunStart,
    x: HloValue,
    (rows, groups, group): (u64, u64, u64),
    to: Ty,
    (c, i, g, j): (int, int, int, int),
)
    requires
        w.exact && sizes_fit(rows, groups, group),
        x.ty.shape == seq![rows, (groups * group) as u64],
        to.shape == seq![(rows * groups) as u64, group],
        0 <= i < rows && 0 <= g < groups && 0 <= j < group,
    ensures
        cell(reshape(w, x, to), c, i * groups + g, j) == cell(x, c, i, g * group + j),
{
    lemma_lines_fit(rows, groups, group);
    lemma_line_place(rows, groups, group, i, g, j);
}

/// **The largest of a line of sizes is the operator's largest size** of the numbers `s`.
pub(crate) proof fn lemma_largest_of_line(
    w: RunStart,
    size: HloValue,
    (lines, group): (u64, u64),
    to: Ty,
    (c, l): (int, int),
    s: Seq<real>,
)
    requires
        w.exact && group > 0 && float_format(to.element),
        size.ty.shape == seq![lines, group] && s.len() == group,
        forall|j: int|
            0 <= j < group ==> #[trigger] cell(size, c, l, j) == HloNum::Real(size_of_real(s[j])),
    ensures
        (reduce(w, Fold::Maximum, seq![1usize], size, to).at)(c, seq![l]) == HloNum::Real(
            largest_size(s),
        ),
{
    let x: HloMeaning = |v: RunStart| size;
    let f = |k: int| cell(x(w), c, l, k);
    let sizes = Seq::new(group as nat, |j: int| size_of_real(s[j]));
    lemma_row_folded(Fold::Maximum, x, to, (lines, group), w, (c, l));
    assert forall|k: int| 0 <= k < group implies #[trigger] f(k) == HloNum::Real(sizes[k]) by {
        assert(cell(size, c, l, k) == HloNum::Real(size_of_real(s[k])));
    }
    let t = lemma_folded_largest(to.element, f, sizes, group as int);
    lemma_largest_size(s);
    let top = choose|j: int| 0 <= j < s.len() && size_of_real(#[trigger] s[j]) == largest_size(s);
    assert(sizes[top] <= sizes[t] && size_of_real(s[t]) <= largest_size(s));
}

/// An index of one dimension.
proof fn lemma_one_place(n: u64, k: int)
    requires
        0 <= k < n,
    ensures
        unflat(seq![n], k) == seq![k],
{
    reveal_with_fuel(unflat, 2);
    assert(seq![n].drop_last() =~= Seq::<u64>::empty());
    vstd::arithmetic::div_mod::lemma_small_mod(k as nat, n as nat);
    assert(unflat(seq![n], k) =~= seq![k]);
}

/// **A number of each line, by the row and its groups.**
pub(crate) proof fn lemma_by_row(
    w: RunStart,
    v: HloValue,
    (rows, groups): (u64, u64),
    to: Ty,
    (c, i, g): (int, int, int),
)
    requires
        w.exact && rows * groups <= u64::MAX,
        v.ty.shape == seq![(rows * groups) as u64] && to.shape == seq![rows, groups],
        0 <= i < rows && 0 <= g < groups,
    ensures
        cell(reshape(w, v, to), c, i, g) == (v.at)(c, seq![i * groups + g]),
{
    lemma_two(rows, groups, i, g);
    lemma_one_place((rows * groups) as u64, i * groups + g);
}

/// Folding away dimension 0 of two reads down the column.
proof fn lemma_down(rows: u64, k: int, a: int)
    requires
        0 <= k < rows,
    ensures
        woven(2, seq![0usize], unflat(seq![rows], k), seq![a]) == seq![k, a],
{
    let dims = seq![0usize];
    reveal_with_fuel(left_of, 3);
    assert(dims[0] == 0usize);
    assert(dims.contains(0usize) && !dims.contains(1usize));
    let left = left_of(2, dims);
    assert(left =~= seq![1int]);
    assert(left[0] == 1int && left.contains(1int));
    assert(dims.index_of(0usize) == 0 && left.index_of(1int) == 0);
    lemma_one_place(rows, k);
    assert(woven(2, dims, seq![k], seq![a]) =~= seq![k, a]);
}

/// Whose number is whose: 1 at `[h, e]` where number `e` of a row is of group `h`, else 0.
pub(crate) open spec fn whose_by(element: Element, groups: u64, group: u64) -> HloMeaning {
    let shape = seq![groups, (groups * group) as u64];
    let laid = Ty { element: Element::I32, shape };
    let of = means::binary(
        BinaryOperation::Divide,
        means::iota(1, laid),
        means::constant(Number::Int(group as i64), laid),
        laid,
    );
    means::convert(
        means::compare(Order::Eq, of, means::iota(0, laid), Ty { element: Element::Bool, shape }),
        Ty { element, shape },
    )
}

/// One number of it.
proof fn lemma_whose(
    w: RunStart,
    element: Element,
    (groups, group): (u64, u64),
    (c, h, e): (int, int, int),
)
    requires
        w.exact && float_format(element) && group > 0 && groups * group <= i32::MAX,
        0 <= h < groups && 0 <= e < groups * group,
    ensures
        cell(whose_by(element, groups, group)(w), c, h, e) == HloNum::Real(
            if e / group as int == h {
                1real
            } else {
                0real
            },
        ),
{
    lemma_split_row(groups, group, e);
    vstd::arithmetic::mul::lemma_mul_inequality(1, group as int, groups as int);
    vstd::arithmetic::mul::lemma_mul_inequality(1, groups as int, group as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(groups as int, group as int);
    assert(groups <= i32::MAX && group <= i32::MAX);
    assert(group as i64 as int == group as int);
    let i = seq![h, e];
    assert(i[0] == h && i[1] == e);
    assert(towards_zero(e, group as int) == e / group as int);
    reveal(converted);
    reveal(number);
    reveal(two);
    reveal(two_integers);
    reveal(compared);
}

/// **A number of each group comes to each of the group's members.**
pub(crate) proof fn lemma_to_each(
    w: RunStart,
    v: HloValue,
    element: Element,
    (rows, groups, group): (u64, u64, u64),
    to: Ty,
    (c, i, e): (int, int, int),
)
    requires
        w.exact && group > 0 && groups * group <= i32::MAX,
        float_format(element) && float_format(to.element),
        v.ty.shape == seq![rows, groups],
        0 <= e < groups * group,
        forall|h: int| 0 <= h < groups ==> (#[trigger] cell(v, c, i, h)) is Real,
    ensures
        cell(
            dot(
                w,
                (Seq::empty(), Seq::empty()),
                (seq![1usize], seq![0usize]),
                v,
                whose_by(element, groups, group)(w),
                to,
            ),
            c,
            i,
            e,
        ) == cell(v, c, i, e / group as int),
{
    let y = whose_by(element, groups, group)(w);
    let own = e / group as int;
    lemma_split_row(groups, group, e);
    let none = Seq::<usize>::empty();
    let (across, down) = (none + seq![1usize], none + seq![0usize]);
    let at = seq![i, e];
    let sizes = lengths(v.ty.shape, seq![1usize]);
    let (rx, ry) = (v.ty.shape.len(), y.ty.shape.len());
    let n = none.len() as int;
    let left = n + left_of(rx, across).len();
    let g = |k: int|
        two(
            BinaryOperation::Multiply,
            to.element,
            (v.at)(c, woven(rx, across, at.take(n) + unflat(sizes, k), at.subrange(n, left))),
            (y.at)(c, woven(ry, down, at.take(n) + unflat(sizes, k), at.skip(left))),
        );
    let f = |k: int|
        if k == own {
            real_of(cell(v, c, i, k))
        } else {
            0real
        };
    assert(across =~= seq![1usize] && down =~= seq![0usize]);
    lemma_length_of_line(rows, groups);
    assert(left == 1) by {
        crate::proofs::norm::lemma_one_line_left(rows, groups);
        assert(crate::builder::lengths_left(v.ty.shape, across).len() == 1);
    }
    assert(at.subrange(n, left) =~= seq![i] && at.skip(left) =~= seq![e]);
    assert forall|k: int| 0 <= k < groups implies #[trigger] g(k) == HloNum::Real(f(k)) by {
        assert(at.take(n) + unflat(sizes, k) =~= unflat(seq![groups], k));
        lemma_along(groups, k, i);
        lemma_down(groups, k, e);
        lemma_whose(w, element, (groups, group), (c, k, e));
        assert(cell(v, c, i, k) is Real);
        let a = real_of(cell(v, c, i, k));
        assert(a * 1real == a);
        coral_math::real::lemma_none_of(0real, a);
        coral_math::index::lemma_real_mul_comm(0real, a);
        reveal(two);
        reveal(two_reals);
    }
    lemma_folded_sum(to.element, g, f, groups as int);
    lemma_sum_range_one(f, 0, groups as int, own);
    assert(cell(v, c, i, own) is Real);
    reveal(dot);
}

} // verus!
