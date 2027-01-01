//! **The rounded row, put together**: every value of the text by its name, and what the row's
//! numbers, codes and scales are by the operators' own words.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Order, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::lemma_row_is,
    rounding::{
        codes::*, groups::*, is_nearest, parts::*, quarters::*, reals::*, scales::*, text::*,
    },
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::{
    field::pow2_real,
    index::{
        lemma_factor_one, lemma_index_digits, lemma_real_mul_assoc, lemma_real_mul_nonneg,
        lemma_row_in, row,
    },
    vector::{lemma_quotient_multiple, lemma_quotient_sign, lemma_quotient_times},
};
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    grid::*,
    mx::*,
    mx_parts::*,
    scale::{largest_size, lemma_largest_size, size_of_real},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use crate::meaning::HloMeaning;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// No number of the row is past all floats: each is below `2^128`, on both sides of 0.
// verus-lint: allow(no-new-open-spec): the statement of a lowering, which a reader has to see
pub open spec fn fits_floats(x: Tensor) -> bool {
    forall|e: int|
        0 <= e < x.len() ==> size_of_real(#[trigger] x[e])
            < 340282366920938463463374607431768211456real
}

/// The first operand is one such row.
// verus-lint: allow(no-new-open-spec): the statement of a lowering, which a reader has to see
pub open spec fn row_fits(ins: Seq<Seq<Tensor>>) -> bool {
    ins.len() > 0 && ins[0].len() == 1 && fits_floats(ins[0][0])
}

/// **`out` is operator `A` with these words of `xs`, for each item whose row has no number past all
/// floats** (`crate::proofs::rows::lowers`, with this one premise more). No chip holds such a
/// number; over the exact reals one could be there, and the operator would double its scale without
/// end where the text doubles 183 times at most.
#[verifier::opaque]
pub open spec fn lowers_within<A: OpSpec>(
    words: Seq<nat>,
    rows: int,
    xs: Seq<OperandMeaning>,
    out: HloMeaning,
) -> bool {
    forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows && row_fits(tensors_of(xs, w, c, i))
            ==> #[trigger] lowers_at::<A>(words, xs, out, w, c, i)
}

// ---------------------------------------------------------------- The values of the text
/// The values that the text makes of the row `x`, in their order.
pub ghost struct RoundingValues {
    /// What is given.
    pub x: HloMeaning,
    /// The same, each group as a line of its own.
    pub lines: HloMeaning,
    /// Each number there, negated.
    pub minus: HloMeaning,
    /// Its size.
    pub sizes: HloMeaning,
    /// Each group's largest size.
    pub most: HloMeaning,
    /// What the doublings leave of that.
    pub left: HloMeaning,
    /// The group's scale.
    pub scale: HloMeaning,
    /// One over it.
    pub under: HloMeaning,
    /// `2^8`.
    pub finest: HloMeaning,
    /// One over the scale in the format's units.
    pub under_all: HloMeaning,
    /// That, for each number of the group.
    pub spread: HloMeaning,
    /// 0.
    pub none: HloMeaning,
    /// Whether the number is below 0.
    pub below: HloMeaning,
    /// Each number of the row, negated.
    pub other: HloMeaning,
    /// Its size.
    pub size: HloMeaning,
    /// The size in units.
    pub first: HloMeaning,
    /// What the halvings leave of that.
    pub r: HloMeaning,
    /// The unit then, with the sign.
    pub unit: HloMeaning,
    /// The nearest half.
    pub count: HloMeaning,
    /// The format's number.
    pub codes: HloMeaning,
}

/// One number a group, the groups of all rows one behind the other.
pub(crate) open spec fn of_groups(el: Element, n: (u64, u64, u64)) -> Ty {
    Ty { element: el, shape: seq![(n.0 * n.1) as u64] }
}

/// The rows.
pub(crate) open spec fn of_rows(el: Element, n: (u64, u64, u64)) -> Ty {
    Ty { element: el, shape: seq![n.0, (n.1 * n.2) as u64] }
}

/// The groups of all rows as lines.
pub(crate) open spec fn of_lines(el: Element, n: (u64, u64, u64)) -> Ty {
    Ty { element: el, shape: seq![(n.0 * n.1) as u64, n.2] }
}

/// The steps up to the groups' scales. Where a row is one group its lines are the rows themselves.
pub(crate) open spec fn scales_are(
    v: RoundingValues,
    el: Element,
    n: (u64, u64, u64),
    least: nat,
) -> bool {
    let to = of_lines(el, n);
    &&& v.lines == means::reshape(v.x, to) || v.lines == v.x && of_rows(el, n).shape == to.shape
    &&& v.minus == means::unary(UnaryOperation::Negate, v.lines, to)
    &&& v.sizes == means::binary(BinaryOperation::Maximum, v.lines, v.minus, to)
    &&& v.most == means::reduce(Fold::Maximum, seq![1usize], v.sizes, of_groups(el, n))
    &&& are_scaled(v.most, (v.left, v.scale, v.under), least, 0)
}

/// Each number of a row has in `out` what its group has in `v`, in every run in which all groups of
/// that row have a number.
#[verifier::opaque]
pub(crate) open spec fn gives_each(out: HloMeaning, v: HloMeaning, n: (u64, u64, u64)) -> bool {
    forall|w: RunStart, c: int, i: int, e: int|
        w.exact && 0 <= i < n.0 && 0 <= e < n.1 * n.2 && row_has_numbers(v, n, (w, c, i))
            ==> #[trigger] cell(out(w), c, i, e) == of_group(v, n, (w, c, i), e / (n.2 as int))
}

/// What group `g` of row `i` has.
pub(crate) open spec fn of_group(
    v: HloMeaning,
    n: (u64, u64, u64),
    (w, c, i): (RunStart, int, int),
    g: int,
) -> HloNum {
    (v(w).at)(c, seq![i * n.1 + g])
}

/// Each group of the row has a number.
pub(crate) open spec fn row_has_numbers(
    v: HloMeaning,
    n: (u64, u64, u64),
    at: (RunStart, int, int),
) -> bool {
    forall|g: int| 0 <= g < n.1 ==> (#[trigger] of_group(v, n, at, g)) is Real
}

/// **The product with whose number is whose gives it to each.**
pub(crate) proof fn lemma_gives_each(
    v: HloMeaning,
    (by_row, made, out): (HloMeaning, HloMeaning, HloMeaning),
    el: Element,
    n: (u64, u64, u64),
)
    requires
        sizes_fit(n.0, n.1, n.2) && n.1 * n.2 <= i32::MAX && float_format(el),
        typed_as(v, of_groups(el, n)),
        by_row == means::reshape(v, Ty { element: el, shape: seq![n.0, n.1] }),
        made == means::dot(
            (Seq::empty(), Seq::empty()),
            (seq![1usize], seq![0usize]),
            by_row,
            whose_by(el, n.1, n.2),
            of_rows(Element::F32, n),
        ),
        out == made || out == means::convert(made, of_rows(el, n)),
    ensures
        gives_each(out, v, n),
{
    reveal(gives_each);
    reveal(typed_as);
    lemma_lines_fit(n.0, n.1, n.2);
    assert forall|w: RunStart, c: int, i: int, e: int|
        w.exact && 0 <= i < n.0 && 0 <= e < n.1 * n.2 && row_has_numbers(
            v,
            n,
            (w, c, i),
        ) implies #[trigger] cell(out(w), c, i, e) == of_group(
        v,
        n,
        (w, c, i),
        e / (n.2 as int),
    ) by {
        let own = Ty { element: el, shape: seq![n.0, n.1] };
        assert forall|h: int| 0 <= h < n.1 implies (#[trigger] cell(by_row(w), c, i, h)) is Real
            && cell(by_row(w), c, i, h) == of_group(v, n, (w, c, i), h) by {
            lemma_by_row(w, v(w), (n.0, n.1), own, (c, i, h));
            assert(of_group(v, n, (w, c, i), h) is Real);
        }
        lemma_its_group(n.1 as int, n.2 as int, e);
        lemma_to_each(w, by_row(w), el, n, of_rows(Element::F32, n), (c, i, e));
        assert(cell(made(w), c, i, e) == cell(by_row(w), c, i, e / (n.2 as int)));
        reveal(converted);
    }
}

/// The steps from there to the codes.
pub(crate) open spec fn codes_are(v: RoundingValues, el: Element, n: (u64, u64, u64)) -> bool {
    let all = of_rows(el, n);
    &&& is_all(v.finest, 1real * pow2_real(8)) && is_all(v.none, 0real)
    &&& v.under_all == means::binary(BinaryOperation::Multiply, v.under, v.finest, of_groups(el, n))
    &&& gives_each(v.spread, v.under_all, n)
    &&& v.below == means::compare(
        Order::Lt,
        v.x,
        v.none,
        Ty { element: Element::Bool, shape: all.shape },
    )
    &&& v.other == means::unary(UnaryOperation::Negate, v.x, all)
    &&& v.size == means::select(v.below, v.other, v.x, all)
    &&& v.first == means::binary(BinaryOperation::Multiply, v.size, v.spread, all)
    &&& are_counted((v.first, v.below), (v.r, v.unit), 0)
    &&& is_nearest_to(v.count, v.r)
    &&& v.codes == means::binary(BinaryOperation::Multiply, v.count, v.unit, all)
}

/// Row `i` of what is given is `x`, on chip `c`.
pub(crate) open spec fn row_given(
    m: HloMeaning,
    el: Element,
    n: (u64, u64, u64),
    (w, c, i): (RunStart, int, int),
    x: Tensor,
) -> bool {
    &&& w.exact && 0 <= i < n.0 && sizes_fit(n.0, n.1, n.2) && float_format(el)
    &&& m(w).ty == of_rows(el, n)
    &&& x.len() == n.1 * n.2 && fits_floats(x)
    &&& forall|e: int| 0 <= e < x.len() ==> #[trigger] cell(m(w), c, i, e) == HloNum::Real(x[e])
}

// ---------------------------------------------------------------- The scale
/// The scale of group `g` of `x` by the operator.
pub(crate) open spec fn scale_there(x: Tensor, group: u64, g: int, least: nat) -> real {
    mx_scale(largest_size(row(x, group as nat, g as nat)), 8, least)
}

/// Number `j` of group `g` stands in the row.
proof fn lemma_in_row(groups: int, group: int, g: int, j: int)
    requires
        0 <= g < groups && 0 <= j < group,
    ensures
        0 <= g * group && g * group + group <= groups * group,
        0 <= g * group + j < groups * group,
{
    vstd::arithmetic::mul::lemma_mul_nonnegative(g, group);
    vstd::arithmetic::mul::lemma_mul_inequality(g + 1, groups, group);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(group, g, 1);
}

/// Equal factors have equal products, in whole numbers.
proof fn lemma_same_product(a: int, b: int, c: int, d: int)
    requires
        a == b && c == d,
    ensures
        a * c == b * d,
{
}

/// A group of the row, number by number.
proof fn lemma_group_of(x: Tensor, groups: int, group: u64, g: int)
    requires
        x.len() == groups * group && 0 <= g < groups && 0 < group,
    ensures
        ({
            let s = row(x, group as nat, g as nat);
            &&& s.len() == group
            &&& forall|j: int| 0 <= j < group ==> #[trigger] s[j] == x[g * group + j]
        }),
{
    lemma_in_row(groups, group as int, g, 0);
    let (r, cols) = (g as nat, group as nat);
    assert(r as int == g && cols as int == group as int);
    lemma_same_product(r as int, g, cols as int, group as int);
    assert(r * cols + cols <= x.len());
    lemma_row_in(x, cols, r);
}

/// The size of each number, in its group's line.
proof fn lemma_sizes(
    v: RoundingValues,
    el: Element,
    n: (u64, u64, u64),
    (w, c, i): (RunStart, int, int),
    x: Tensor,
    (g, j): (int, int),
    least: nat,
)
    requires
        scales_are(v, el, n, least) && row_given(v.x, el, n, (w, c, i), x),
        0 <= g < n.1 && 0 <= j < n.2,
    ensures
        0 <= g * n.2 + j < x.len(),
        cell((v.sizes)(w), c, i * n.1 + g, j) == HloNum::Real(size_of_real(x[g * n.2 + j])),
        (v.sizes)(w).ty == of_lines(el, n),
{
    let l = i * n.1 + g;
    lemma_in_row(n.1 as int, n.2 as int, g, j);
    if v.lines == means::reshape(v.x, of_lines(el, n)) {
        lemma_line(w, (v.x)(w), n, of_lines(el, n), (c, i, g, j));
    } else {
        // One group a row.
        lemma_lines_fit(n.0, n.1, n.2);
        assert(of_rows(el, n).shape[0] == of_lines(el, n).shape[0]);
        if n.1 >= 2 {
            vstd::arithmetic::mul::lemma_mul_inequality(2, n.1 as int, n.0 as int);
            vstd::arithmetic::mul::lemma_mul_is_commutative(n.0 as int, n.1 as int);
        }
        assert(g == 0);
        lemma_factor_one(n.1 as int, i);
        lemma_same_product(g, 0, n.2 as int, n.2 as int);
        assert(0 * n.2 == 0);
        assert(l == i && g * n.2 + j == j);
    }
    assert(cell((v.x)(w), c, i, g * n.2 + j) == HloNum::Real(x[g * n.2 + j]));
    assert(cell((v.lines)(w), c, l, j) == HloNum::Real(x[g * n.2 + j]));
    reveal(one);
    reveal(two);
    reveal(two_reals);
}

/// **Each group's scale is the operator's**, and what the largest size of the group is of it.
proof fn lemma_scale_of_group(
    v: RoundingValues,
    el: Element,
    n: (u64, u64, u64),
    (w, c, i): (RunStart, int, int),
    x: Tensor,
    g: int,
    least: nat,
) -> (d: nat)
    requires
        scales_are(v, el, n, least) && row_given(v.x, el, n, (w, c, i), x),
        0 <= g < n.1,
    ensures
        d - least <= 120,
        scale_there(x, n.2, g, least) == pow2_real(d - least),
        of_group(v.scale, n, (w, c, i), g) == HloNum::Real(pow2_real(d - least)),
        of_group(v.under, n, (w, c, i), g) == HloNum::Real(pow2_real(least - d)),
        forall|j: int|
            0 <= j < n.2 ==> size_of_real(#[trigger] x[g * n.2 + j]) <= 448real * pow2_real(
                d - least,
            ),
{
    let s = row(x, n.2 as nat, g as nat);
    let (a, l) = (largest_size(s), i * n.1 + g);
    lemma_in_row(n.1 as int, n.2 as int, g, 0);
    lemma_group_of(x, n.1 as int, n.2, g);
    assert forall|j: int| 0 <= j < n.2 implies #[trigger] cell((v.sizes)(w), c, l, j)
        == HloNum::Real(size_of_real(s[j])) by {
        lemma_sizes(v, el, n, (w, c, i), x, (g, j), least);
        assert(s[j] == x[g * n.2 + j]);
    }
    lemma_sizes(v, el, n, (w, c, i), x, (g, 0), least);
    lemma_largest_of_line(w, (v.sizes)(w), ((n.0 * n.1) as u64, n.2), of_groups(el, n), (c, l), s);
    assert(of_group(v.most, n, (w, c, i), g) == HloNum::Real(a));
    lemma_largest_size(s);
    assert(0real <= a < past_floats()) by {
        let j = choose|j: int| 0 <= j < s.len() && size_of_real(#[trigger] s[j]) == a;
        lemma_in_row(n.1 as int, n.2 as int, g, j);
        assert(s[j] == x[g * n.2 + j]);
    }
    let now = (
        of_group(v.left, n, (w, c, i), g),
        of_group(v.scale, n, (w, c, i), g),
        of_group(v.under, n, (w, c, i), g),
    );
    assert(is_scaled(HloNum::Real(a), now, least, 0)) by {
        reveal(are_scaled);
        assert(((v.most)(w).at)(c, seq![l]) == HloNum::Real(a));
    }
    reveal(is_scaled);
    let d = choose|d: nat| #[trigger] scaled_by(a, now, least, 0, d);
    let (y, top) = (now.0->Real_0, least_top(least));
    lemma_scale_is_the_rules(a, least, (y, d));
    lemma_scale_in_range(a, least, (y, d));
    vstd::arithmetic::power2::lemma2_to64();
    assert(pow2_real(0) == 1real);
    lemma_same_factor(pow2_real(0), 1real, top);
    assert(top * 1real == top);
    lemma_twos(-least, d as int);
    lemma_twos(d as int, 0);
    lemma_order_kept(y, top, pow2_real(d as int));
    lemma_comes_in_front(
        top,
        pow2_real(-least),
        448real,
        pow2_real(d as int),
        pow2_real(d - least),
    );
    assert forall|j: int| 0 <= j < n.2 implies size_of_real(#[trigger] x[g * n.2 + j]) <= 448real
        * pow2_real(d - least) by {
        assert(s[j] == x[g * n.2 + j]);
        assert(size_of_real(s[j]) <= a);
    }
    d
}

/// **The scale of each group of a row that is asked has a byte of its own, and it is never 255.**
/// A scale `2^e` is stored as the byte `e + 127`. For a row whose numbers are below `2^128` it lies
/// from `127 - least` to 247; a group of zeros has the least. So 255 is free to say that a row is
/// none, and no row between the two is left out.
pub(crate) proof fn lemma_scales_have_bytes(
    v: RoundingValues,
    el: Element,
    n: (u64, u64, u64),
    (w, c, i): (RunStart, int, int),
    x: Tensor,
    g: int,
    least: nat,
) -> (e: int)
    requires
        scales_are(v, el, n, least) && row_given(v.x, el, n, (w, c, i), x),
        0 <= g < n.1 && least <= 57,
    ensures
        of_group(v.scale, n, (w, c, i), g) == HloNum::Real(pow2_real(e)),
        scale_there(x, n.2, g, least) == pow2_real(e),
        127 - least <= e + 127 <= 247,
        1 <= e + 127 <= 254,
{
    lemma_scale_of_group(v, el, n, (w, c, i), x, g, least) - least
}

/// All groups of the row have a number, in both.
proof fn lemma_all_groups(
    v: RoundingValues,
    el: Element,
    n: (u64, u64, u64),
    at: (RunStart, int, int),
    x: Tensor,
    least: nat,
)
    requires
        scales_are(v, el, n, least) && row_given(v.x, el, n, at, x),
    ensures
        row_has_numbers(v.scale, n, at) && row_has_numbers(v.under, n, at),
{
    assert forall|g: int| 0 <= g < n.1 implies (#[trigger] of_group(v.scale, n, at, g)) is Real by {
        let d = lemma_scale_of_group(v, el, n, at, x, g, least);
    }
    assert forall|g: int| 0 <= g < n.1 implies (#[trigger] of_group(v.under, n, at, g)) is Real by {
        let d = lemma_scale_of_group(v, el, n, at, x, g, least);
    }
}

// ---------------------------------------------------------------- The code
/// **The text's code of a number is the operator's**: `x` over the scale `2^(d1 - least)`, where
/// `y` is what the halvings left of 256 times its size.
proof fn lemma_code_by_rule(x: real, e: int, (y, d): (real, nat))
    requires
        size_of_real(x) <= 448real * pow2_real(e),
        on_the_way(size_of_real(x) * pow2_real(8 - e), (8real, true), 0, (y, d)),
    ensures
        0real <= y < 8real,
        mx_code(x, pow2_real(e), 8) == (halves(y) as real / 2real) * unit_of(x < 0real, d),
{
    let (s, z, n) = (pow2_real(e), size_of_real(x), halves(y));
    let v = z / s;
    vstd::arithmetic::power2::lemma2_to64();
    assert(pow2_real(0) == 1real);
    lemma_twos(8 - e, e);
    lemma_twos(8 - e, -8);
    lemma_twos(d as int, -8);
    lemma_twos(-e, e);
    lemma_twos(e, 0);
    lemma_twos(-1, 0);
    lemma_twos(-1, 1);
    assert(pow2_real(-1) == 0.5real);
    // `v` is `y 2^(d - 8)`.
    let (first, down) = (z * pow2_real(8 - e), pow2_real(-8));
    lemma_one_after_another(first, z, pow2_real(8 - e), down, pow2_real(-e));
    lemma_one_after_another(first, y, pow2_real(d as int), down, pow2_real(d - 8));
    let under = pow2_real(-e);
    lemma_one_after_another(z * under, z, under, s, 1real);
    assert(z * 1real == z);
    lemma_quotient_multiple(z * under, s);
    assert(v == y * pow2_real(d - 8));
    // It is at most 448.
    lemma_quotient_times(z, s);
    lemma_order_kept(v, 448real, s);
    lemma_halves(y);
    lemma_nearest_code(y, d, n);
    let c = 8 * d + n;
    let half = n as real / 2real;
    reveal(e4m3);
    if x < 0real {
        lemma_minus_over(x, s);
        lemma_quotient_sign(-x, s);
        lemma_minus_through(half, pow2_real(d - 8));
    } else {
        lemma_quotient_sign(x, s);
        lemma_same_factor(1real * pow2_real(d - 8), pow2_real(d - 8), half);
    }
}

/// **What the halvings begin with**: the number's size over its group's scale `2^e`, in units, and
/// whether it is below 0.
proof fn lemma_first_of_number(
    v: RoundingValues,
    el: Element,
    n: (u64, u64, u64),
    (w, c, i): (RunStart, int, int),
    x: Tensor,
    (at, e): (int, int),
    least: nat,
)
    requires
        scales_are(v, el, n, least) && codes_are(v, el, n),
        row_given(v.x, el, n, (w, c, i), x) && 0 <= at < x.len(),
        of_group(v.under, n, (w, c, i), at / (n.2 as int)) == HloNum::Real(pow2_real(-e)),
    ensures
        cell((v.first)(w), c, i, at) == HloNum::Real(size_of_real(x[at]) * pow2_real(8 - e)),
        cell((v.below)(w), c, i, at) == truth(x[at] < 0real),
{
    let (g, z) = (at / (n.2 as int), size_of_real(x[at]));
    let near = (w, c, i);
    lemma_its_group(n.1 as int, n.2 as int, at);
    lemma_all_groups(v, el, n, near, x, least);
    lemma_twos(-e, 8);
    reveal(is_all);
    reveal(two);
    reveal(two_reals);
    assert forall|h: int| 0 <= h < n.1 implies (#[trigger] of_group(
        v.under_all,
        n,
        near,
        h,
    )) is Real by {
        assert(((v.finest)(w).at)(c, seq![i * n.1 + h]) == HloNum::Real(1real * pow2_real(8)));
        assert(of_group(v.under, n, near, h) is Real);
    }
    let units = pow2_real(-e) * (1real * pow2_real(8));
    assert(of_group(v.under_all, n, near, g) == HloNum::Real(units)) by {
        assert(((v.finest)(w).at)(c, seq![i * n.1 + g]) == HloNum::Real(1real * pow2_real(8)));
    }
    lemma_same_factor(1real * pow2_real(8), pow2_real(8), pow2_real(-e));
    assert(units == pow2_real(8 - e));
    assert(cell((v.spread)(w), c, i, at) == HloNum::Real(units)) by {
        reveal(gives_each);
    }
    assert(cell((v.x)(w), c, i, at) == HloNum::Real(x[at]));
    assert(cell((v.none)(w), c, i, at) == HloNum::Real(0real));
    reveal(compared);
    reveal(one);
    reveal(select);
    assert(cell((v.below)(w), c, i, at) == truth(x[at] < 0real));
    assert(cell((v.other)(w), c, i, at) == HloNum::Real(-x[at]));
    assert(cell((v.size)(w), c, i, at) == HloNum::Real(z));
    assert(cell((v.first)(w), c, i, at) == HloNum::Real(z * units));
    lemma_same_factor(units, pow2_real(8 - e), z);
}

/// **The code of each number is the operator's.**
proof fn lemma_code_of_number(
    v: RoundingValues,
    el: Element,
    n: (u64, u64, u64),
    (w, c, i): (RunStart, int, int),
    x: Tensor,
    at: int,
    least: nat,
)
    requires
        scales_are(v, el, n, least) && codes_are(v, el, n),
        row_given(v.x, el, n, (w, c, i), x) && 0 <= at < x.len(),
    ensures
        cell((v.codes)(w), c, i, at) == HloNum::Real(
            mx_code(x[at], scale_there(x, n.2, at / (n.2 as int), least), 8),
        ),
        of_group(v.scale, n, (w, c, i), at / (n.2 as int)) == HloNum::Real(
            scale_there(x, n.2, at / (n.2 as int), least),
        ),
{
    let (g, number) = (at / (n.2 as int), x[at]);
    let z = size_of_real(number);
    lemma_its_group(n.1 as int, n.2 as int, at);
    let d1 = lemma_scale_of_group(v, el, n, (w, c, i), x, g, least);
    let e = d1 - least;
    assert(z <= 448real * pow2_real(e)) by {
        let j = at % (n.2 as int);
        assert(x[g * n.2 + j] == number);
    }
    lemma_first_of_number(v, el, n, (w, c, i), x, (at, e), least);
    let first = z * pow2_real(8 - e);
    vstd::arithmetic::power2::lemma2_to64();
    assert(pow2_real(8) == 256real);
    assert(0real <= first < 262144real) by {
        lemma_twos(e, 8 - e);
        lemma_twos(8 - e, 0);
        let up = pow2_real(8 - e);
        lemma_real_mul_nonneg(z, up);
        lemma_in_order(z, 448real * pow2_real(e), up);
        lemma_real_mul_assoc(448real, pow2_real(e), up);
        assert(pow2_real(e) * up == 256real);
        assert(first <= 448real * 256real);
    }
    let (from, now) = (
        (cell((v.first)(w), c, i, at), cell((v.below)(w), c, i, at)),
        (cell((v.r)(w), c, i, at), cell((v.unit)(w), c, i, at)),
    );
    assert(is_counted(from, now, 0)) by {
        reveal(are_counted);
        assert(((v.first)(w).at)(c, seq![i, at]) == from.0);
    }
    reveal(is_counted);
    let below = is_yes(from.1);
    assert(below == (number < 0real));
    let d = choose|d: nat| #[trigger] counted_by((first, below), now, 0, d);
    let y = now.0->Real_0;
    lemma_code_by_rule(number, e, (y, d));
    assert(cell((v.count)(w), c, i, at) == HloNum::Real(halves(y) as real / 2real)) by {
        reveal(is_nearest_to);
    }
    reveal(two);
    reveal(two_reals);
}

// ---------------------------------------------------------------- The three operators
/// The words of a row of `groups` groups of `group` numbers.
pub(crate) open spec fn words_are(words: Seq<nat>, n: (u64, u64, u64), least: nat) -> bool {
    words == seq![(n.1 * n.2) as nat, n.2 as nat, 8, least]
}

/// What an operator's proof starts from: the row that is given, by number.
proof fn lemma_row_given(
    x: HloMeaning,
    el: Element,
    n: (u64, u64, u64),
    (w, c, i): (RunStart, int, int),
)
    requires
        w.exact && 0 <= i < n.0 && sizes_fit(n.0, n.1, n.2) && float_format(el),
        x(w).ty == (Ty { element: el, shape: seq![n.0, (n.1 * n.2) as u64] }),
        all_known(seq![OperandMeaning::Rows(x)], w, c, i),
        row_fits(tensors_of(seq![OperandMeaning::Rows(x)], w, c, i)),
    ensures
        ({
            let ins = tensors_of(seq![OperandMeaning::Rows(x)], w, c, i);
            row_given(x, el, n, (w, c, i), ins[0][0]) && ins.len() == 1 && ins[0].len() == 1
        }),
{
    reveal(tensors_at);
    let xs = seq![OperandMeaning::Rows(x)];
    let ins = tensors_of(xs, w, c, i);
    assert(tensors_at(xs[0], w, c, i) is Some) by {
        reveal(all_known);
    }
    reveal(tensor_of);
    assert(ins[0][0] == row_of(x(w), c, i));
    reveal(row_of);
    assert forall|e: int| 0 <= e < ins[0][0].len() implies #[trigger] cell(x(w), c, i, e)
        == HloNum::Real(ins[0][0][e]) by {
        reveal(is_row);
        assert(is_known(el, cell(x(w), c, i, e)));
    }
}

/// Number `e` stands in group `e / group`, at place `e % group`.
proof fn lemma_its_group(groups: int, group: int, e: int)
    requires
        0 <= e < groups * group && group > 0,
    ensures
        0 <= e / group < groups && 0 <= e % group < group && (e / group) * group + e % group == e,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(e, group);
    if groups <= 0 {
        vstd::arithmetic::mul::lemma_mul_inequality(groups, 0, group);
        assert(0 * group == 0);
    }
    let (many, each) = (groups as nat, group as nat);
    lemma_same_product(many as int, groups, each as int, group);
    lemma_index_digits(e as nat, many, each);
    vstd::arithmetic::mul::lemma_mul_is_commutative(e / group, group);
}

/// What the three lemmas below ask of the values and the sizes.
pub(crate) open spec fn is_made(
    v: RoundingValues,
    el: Element,
    n: (u64, u64, u64),
    (words, least): (Seq<nat>, nat),
) -> bool {
    &&& scales_are(v, el, n, least) && words_are(words, n, least)
    &&& sizes_fit(n.0, n.1, n.2) && float_format(el)
    &&& typed_as(v.x, of_rows(el, n)) && typed_as(v.scale, of_groups(el, n))
}

/// **`coral/quant-mx`**: each code times its group's scale.
pub(crate) proof fn lemma_numbers(
    v: RoundingValues,
    (each, out): (HloMeaning, HloMeaning),
    el: Element,
    n: (u64, u64, u64),
    says: (Seq<nat>, nat),
)
    requires
        is_made(v, el, n, says) && codes_are(v, el, n) && gives_each(each, v.scale, n),
        out == means::binary(BinaryOperation::Multiply, v.codes, each, of_rows(el, n)),
    ensures
        lowers_within::<QuantMx>(says.0, n.0 as int, seq![OperandMeaning::Rows(v.x)], out),
{
    let (words, least) = says;
    let xs = seq![OperandMeaning::Rows(v.x)];
    reveal(lowers_within);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < n.0 && row_fits(
            tensors_of(xs, w, c, i),
        ) implies #[trigger] lowers_at::<QuantMx>(words, xs, out, w, c, i) by {
        reveal(lowers_at);
        reveal(typed_as);
        if all_known(xs, w, c, i) {
            lemma_row_given(v.x, el, n, (w, c, i));
            let x = tensors_of(xs, w, c, i)[0][0];
            let want = mx_row(x, n.2 as nat, 8, least);
            lemma_all_groups(v, el, n, (w, c, i), x, least);
            assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell(out(w), c, i, e)
                == HloNum::Real(want[e]) by {
                lemma_code_of_number(v, el, n, (w, c, i), x, e, least);
                assert(cell(each(w), c, i, e) == of_group(v.scale, n, (w, c, i), e / (n.2 as int)))
                    by {
                    reveal(gives_each);
                }
                reveal(two);
                reveal(two_reals);
            }
            lemma_row_is(out(w), c, i, want);
        }
    }
}

/// **`coral/mx-codes`.**
pub(crate) proof fn lemma_codes(
    v: RoundingValues,
    el: Element,
    n: (u64, u64, u64),
    says: (Seq<nat>, nat),
)
    requires
        is_made(v, el, n, says) && codes_are(v, el, n),
    ensures
        lowers_within::<PartOp<MxCodes>>(
            says.0,
            n.0 as int,
            seq![OperandMeaning::Rows(v.x)],
            v.codes,
        ),
{
    let (words, least) = says;
    let xs = seq![OperandMeaning::Rows(v.x)];
    reveal(lowers_within);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < n.0 && row_fits(
            tensors_of(xs, w, c, i),
        ) implies #[trigger] lowers_at::<PartOp<MxCodes>>(words, xs, v.codes, w, c, i) by {
        reveal(lowers_at);
        reveal(typed_as);
        if all_known(xs, w, c, i) {
            lemma_row_given(v.x, el, n, (w, c, i));
            let x = tensors_of(xs, w, c, i)[0][0];
            let want = Seq::new(MxCodes::count(words), |e: int| MxCodes::at(words, x, e));
            assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell((v.codes)(w), c, i, e)
                == HloNum::Real(want[e]) by {
                lemma_code_of_number(v, el, n, (w, c, i), x, e, least);
                lemma_its_group(n.1 as int, n.2 as int, e);
            }
            lemma_row_is((v.codes)(w), c, i, want);
        }
    }
}

/// **`coral/mx-scales`**: the scales, by the row and its groups.
pub(crate) proof fn lemma_scales(
    v: RoundingValues,
    out: HloMeaning,
    el: Element,
    n: (u64, u64, u64),
    says: (Seq<nat>, nat),
)
    requires
        is_made(v, el, n, says),
        out == means::reshape(v.scale, Ty { element: el, shape: seq![n.0, n.1] }),
    ensures
        lowers_within::<PartOp<MxScales>>(says.0, n.0 as int, seq![OperandMeaning::Rows(v.x)], out),
{
    let (words, least) = says;
    let xs = seq![OperandMeaning::Rows(v.x)];
    let to = Ty { element: el, shape: seq![n.0, n.1] };
    reveal(lowers_within);
    lemma_lines_fit(n.0, n.1, n.2);
    vstd::arithmetic::div_mod::lemma_div_by_multiple(n.1 as int, n.2 as int);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < n.0 && row_fits(
            tensors_of(xs, w, c, i),
        ) implies #[trigger] lowers_at::<PartOp<MxScales>>(words, xs, out, w, c, i) by {
        reveal(lowers_at);
        reveal(typed_as);
        if all_known(xs, w, c, i) {
            lemma_row_given(v.x, el, n, (w, c, i));
            let x = tensors_of(xs, w, c, i)[0][0];
            let want = Seq::new(MxScales::count(words), |e: int| MxScales::at(words, x, e));
            assert forall|g: int| 0 <= g < want.len() implies #[trigger] cell(out(w), c, i, g)
                == HloNum::Real(want[g]) by {
                let d = lemma_scale_of_group(v, el, n, (w, c, i), x, g, least);
                lemma_by_row(w, (v.scale)(w), (n.0, n.1), to, (c, i, g));
            }
            lemma_row_is(out(w), c, i, want);
        }
    }
}

} // verus!
