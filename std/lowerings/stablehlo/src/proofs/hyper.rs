//! `coral/hyper-in` and `coral/hyper-out`: a weighted sum of the copies of the hidden row, and the
//! copies that come out of a layer's half. What the lowerings in [`crate::emit::dense`] make of
//! `[rows, copies, width]` is the operators' value for each item.
use crate::meaning::{HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::builder::sliced_from;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::*,
    experts::places::{lemma_last_of_three, lemma_middle_of_three},
    gated::lemma_given,
    greedy::lemma_folded_same,
    indices::{lemma_folded_sum, lemma_split_row, lemma_two},
    moves::{copies_shape, lemma_columns, lemma_three},
    norm::{lemma_one_place, rows_of, RowPlace},
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::lemma_digits,
    linalg::{lemma_xcol, lemma_xdot, xcol, xdot},
    sum::{lemma_sum_range_empty, lemma_sum_range_ext, lemma_sum_range_last, sum_range},
};
#[cfg(verus_keep_ghost)]
use coral_op_hyper_connections::mixing::{HyperIn, HyperOut};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::{one_tensor_each, ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Values of three dimensions
/// Element `q` of line `p` of item `i`.
pub(crate) open spec fn entry(v: HloValue, c: int, i: int, p: int, q: int) -> HloNum {
    (v.at)(c, seq![i, p, q])
}

/// How many rows, copies and numbers a copy there are.
pub ghost struct CopySizes {
    /// The rows, one an item.
    pub rows: u64,
    /// The copies of the hidden row.
    pub copies: u64,
    /// The numbers of a copy.
    pub width: u64,
}

impl CopySizes {
    /// All copies of all items.
    pub(crate) open spec fn cube(self) -> Ty {
        Ty { element: Element::F32, shape: copies_shape(self.rows, self.copies, self.width) }
    }

    /// `n` numbers for each item.
    pub(crate) open spec fn each(self, n: u64) -> Ty {
        Ty { element: Element::F32, shape: seq![self.rows, n] }
    }

    /// The copies of each item, one behind the other.
    pub(crate) open spec fn all(self) -> Ty {
        Ty { element: Element::F32, shape: rows_of(self.rows, self.copies, self.width) }
    }
}

/// One element of a value of three dimensions, on one chip of a run.
pub ghost struct CubePlace {
    /// What the program started from.
    pub w: RunStart,
    /// The chip.
    pub c: int,
    /// The item.
    pub i: int,
    /// The line.
    pub p: int,
    /// The number in it.
    pub q: int,
}

impl CubePlace {
    /// It is one of `s`.
    pub(crate) open spec fn is_in(self, s: (u64, u64, u64)) -> bool {
        self.w.exact && 0 <= self.i < s.0 && 0 <= self.p < s.1 && 0 <= self.q < s.2
    }

    /// The element of `m` there.
    pub(crate) open spec fn of(self, m: HloMeaning) -> HloNum {
        entry(m(self.w), self.c, self.i, self.p, self.q)
    }
}

/// Rows as lines: line `p` of item `i` begins at number `p * width` of its row.
pub(crate) proof fn lemma_as_lines(x: HloMeaning, to: Ty, s: (u64, u64, u64), at: CubePlace)
    requires
        at.is_in(s) && s.1 * s.2 <= u64::MAX,
        x(at.w).ty.shape == rows_of(s.0, s.1, s.2),
        to.shape == copies_shape(s.0, s.1, s.2),
    ensures
        0 <= at.p * s.2 + at.q < s.1 * s.2,
        at.of(means::reshape(x, to)) == cell(x(at.w), at.c, at.i, at.p * s.2 + at.q),
{
    lemma_three(s.0, s.1, s.2, at.i, at.p, at.q);
    lemma_two(s.0, (s.1 * s.2) as u64, at.i, at.p * s.2 + at.q);
}

/// The same back: lines as one row an item.
pub(crate) proof fn lemma_as_rows(x: HloMeaning, to: Ty, s: (u64, u64, u64), at: CubePlace)
    requires
        at.is_in(s) && s.1 * s.2 <= u64::MAX,
        x(at.w).ty.shape == copies_shape(s.0, s.1, s.2),
        to.shape == rows_of(s.0, s.1, s.2),
    ensures
        cell(means::reshape(x, to)(at.w), at.c, at.i, at.p * s.2 + at.q) == at.of(x),
{
    lemma_three(s.0, s.1, s.2, at.i, at.p, at.q);
}

/// Each number of an item for a whole line.
pub(crate) open spec fn for_lines(x: HloMeaning, to: Ty) -> HloMeaning {
    means::broadcast(seq![0usize, 1usize], x, to)
}

/// The numbers of an item for each line.
pub(crate) open spec fn in_lines(x: HloMeaning, to: Ty) -> HloMeaning {
    means::broadcast(seq![0usize, 2usize], x, to)
}

/// What stands in each of them.
pub(crate) proof fn lemma_spread_out(x: HloMeaning, to: Ty, at: CubePlace)
    requires
        at.w.exact,
    ensures
        at.of(for_lines(x, to)) == cell(x(at.w), at.c, at.i, at.p),
        at.of(in_lines(x, to)) == cell(x(at.w), at.c, at.i, at.q),
{
    let i = seq![at.i, at.p, at.q];
    let (one, two) = (seq![0usize, 1usize], seq![0usize, 2usize]);
    assert(Seq::new(one.len(), |d: int| i[one[d] as int]) =~= seq![at.i, at.p]);
    assert(Seq::new(two.len(), |d: int| i[two[d] as int]) =~= seq![at.i, at.q]);
}

/// The product of two known numbers.
pub(crate) proof fn lemma_times(
    x: HloMeaning,
    y: HloMeaning,
    to: Ty,
    at: CubePlace,
    a: real,
    b: real,
)
    requires
        at.w.exact && at.of(x) == HloNum::Real(a) && at.of(y) == HloNum::Real(b),
    ensures
        at.of(means::binary(BinaryOperation::Multiply, x, y, to)) == HloNum::Real(a * b),
{
    reveal(two);
    reveal(two_reals);
}

/// The sum of two known numbers.
pub(crate) proof fn lemma_plus(
    x: HloMeaning,
    y: HloMeaning,
    to: Ty,
    at: CubePlace,
    a: real,
    b: real,
)
    requires
        at.w.exact && at.of(x) == HloNum::Real(a) && at.of(y) == HloNum::Real(b),
    ensures
        at.of(means::binary(BinaryOperation::Add, x, y, to)) == HloNum::Real(a + b),
{
    reveal(two);
    reveal(two_reals);
}

/// **The sum over the lines of an item**, at number `at.q` of each: `f` has the numbers.
pub(crate) proof fn lemma_sum_of_lines(
    x: HloMeaning,
    to: Ty,
    s: (u64, u64, u64),
    at: CubePlace,
    f: spec_fn(int) -> real,
)
    requires
        at.w.exact && float_format(to.element),
        x(at.w).ty.shape == copies_shape(s.0, s.1, s.2),
        forall|k: int|
            0 <= k < s.1 ==> #[trigger] entry(x(at.w), at.c, at.i, k, at.q) == HloNum::Real(f(k)),
    ensures
        cell(means::reduce(Fold::Add, seq![1usize], x, to)(at.w), at.c, at.i, at.q) == HloNum::Real(
            sum_range(f, 0, s.1 as int),
        ),
{
    let (v, dims, left) = (x(at.w), seq![1usize], seq![at.i, at.q]);
    let sizes = lengths(v.ty.shape, dims);
    let g = |k: int| (v.at)(at.c, woven(v.ty.shape.len(), dims, unflat(sizes, k), left));
    assert(sizes =~= seq![s.1]);
    lemma_volume_of_one(s.1);
    assert forall|k: int| 0 <= k < s.1 implies #[trigger] g(k) == HloNum::Real(f(k)) by {
        lemma_one_place(s.1, k);
        lemma_middle_of_three(at.i, at.q, k);
        assert(g(k) == entry(v, at.c, at.i, k, at.q));
    }
    lemma_folded_sum(to.element, g, f, s.1 as int);
    reveal(reduce);
}

/// A fold along the lines of `[rows, lines, n]`: `g` has the elements of line `at.p` of item
/// `at.i`.
pub(crate) proof fn lemma_line_folded(
    f: Fold,
    x: HloMeaning,
    to: Ty,
    s: (u64, u64, u64),
    at: CubePlace,
    g: spec_fn(int) -> HloNum,
)
    requires
        at.w.exact,
        x(at.w).ty.shape == copies_shape(s.0, s.1, s.2),
        forall|k: int| 0 <= k < s.2 ==> #[trigger] entry(x(at.w), at.c, at.i, at.p, k) == g(k),
    ensures
        cell(means::reduce(f, seq![2usize], x, to)(at.w), at.c, at.i, at.p) == folded(
            f,
            to.element,
            g,
            s.2 as int,
        ),
{
    let (v, dims, left) = (x(at.w), seq![2usize], seq![at.i, at.p]);
    let sizes = lengths(v.ty.shape, dims);
    let h = |k: int| (v.at)(at.c, woven(v.ty.shape.len(), dims, unflat(sizes, k), left));
    assert(sizes =~= seq![s.2]);
    lemma_volume_of_one(s.2);
    assert forall|k: int| 0 <= k < s.2 implies #[trigger] h(k) == g(k) by {
        lemma_one_place(s.2, k);
        lemma_last_of_three(at.i, at.p, k);
        assert(h(k) == entry(v, at.c, at.i, at.p, k));
    }
    lemma_folded_same(f, to.element, h, g, s.2 as int);
    reveal(reduce);
}

/// **The sum over a line of an item.**
pub(crate) proof fn lemma_sum_of_line(
    x: HloMeaning,
    to: Ty,
    s: (u64, u64, u64),
    at: CubePlace,
    f: spec_fn(int) -> real,
)
    requires
        at.w.exact && float_format(to.element),
        x(at.w).ty.shape == copies_shape(s.0, s.1, s.2),
        forall|k: int|
            0 <= k < s.2 ==> #[trigger] entry(x(at.w), at.c, at.i, at.p, k) == HloNum::Real(f(k)),
    ensures
        cell(means::reduce(Fold::Add, seq![2usize], x, to)(at.w), at.c, at.i, at.p) == HloNum::Real(
            sum_range(f, 0, s.2 as int),
        ),
{
    let g = |k: int| HloNum::Real(f(k));
    lemma_line_folded(Fold::Add, x, to, s, at, g);
    lemma_folded_sum(to.element, g, f, s.2 as int);
}

/// The volume of one length.
pub(crate) proof fn lemma_volume_of_one(n: u64)
    ensures
        volume(seq![n]) == n,
{
    reveal_with_fuel(volume, 2);
    assert(seq![n].drop_last() =~= Seq::<u64>::empty());
}

/// A sum of products is a dot product.
pub(crate) proof fn lemma_is_dot(a: Tensor, b: Tensor, f: spec_fn(int) -> real)
    requires
        forall|j: int| 0 <= j < a.len() ==> #[trigger] f(j) == a[j] * b[j],
    ensures
        sum_range(f, 0, a.len() as int) == xdot(a, b),
{
    let g = |j: int| a[j] * b[j];
    lemma_xdot(a, b);
    assert forall|j: int| 0 <= j < a.len() implies #[trigger] f(j) == g(j) by {}
    lemma_sum_range_ext(f, g, 0, a.len() as int);
}

/// What the shapes of an operator's tensors are, where it has a value.
pub(crate) proof fn lemma_has_shapes<M: coral_op_shaped::shaped::Meaning>(
    words: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
)
    requires
        ShapedOp::<M>::exact(words, ins) is Some,
        M::counts(words, ins) ==> one_tensor_each(ins),
    ensures
        ins.len() == M::takes(words).len(),
        forall|a: int| 0 <= a < ins.len() ==> (#[trigger] ins[a])[0].len() == M::takes(words)[a],
        ShapedOp::<M>::exact(words, ins)->0 == Seq::new(
            M::gives(words),
            |i: int| M::at(words, ins, i),
        ),
{
    reveal(one_tensor_each);
    assert forall|a: int| 0 <= a < ins.len() implies (#[trigger] ins[a])[0].len() == M::takes(
        words,
    )[a] by {
        assert(ins[a].len() == 1);
        assert(ins[a][0].len() == M::takes(words)[a]);
    }
}

// ---------------------------------------------------------------- hyper-in
/// The values of `hyper-in`'s lowering that its proof speaks of, in their order.
pub ghost struct InValues {
    /// The copies and their weights, as they are given.
    pub given: (HloMeaning, HloMeaning),
    /// The copies in f32.
    pub x: HloMeaning,
    /// The weights in f32.
    pub weights: HloMeaning,
    /// The result.
    pub out: HloMeaning,
}

/// The copies, each times its weight.
pub(crate) open spec fn weighed(weights: HloMeaning, x: HloMeaning, z: CopySizes) -> HloMeaning {
    means::binary(
        BinaryOperation::Multiply,
        for_lines(weights, z.cube()),
        means::reshape(x, z.cube()),
        z.cube(),
    )
}

impl InValues {
    /// How each value comes from those before it: `types` are those of what is given and of the
    /// result.
    pub(crate) open spec fn come_so(self, z: CopySizes, types: (Ty, Ty, Ty)) -> bool {
        &&& z.copies * z.width <= u64::MAX && float_format(types.2.element)
        &&& typed_as(self.given.0, types.0) && types.0.shape == z.all().shape
        &&& typed_as(self.given.1, types.1) && types.1.shape == seq![z.rows, z.copies]
        &&& typed_as(self.x, z.all())
        &&& typed_as(self.out, types.2) && types.2.shape == seq![z.rows, z.width]
        &&& same_numbers(self.x, self.given.0)
        &&& same_numbers(self.weights, self.given.1)
        &&& same_numbers(
            self.out,
            means::reduce(
                Fold::Add,
                seq![1usize],
                weighed(self.weights, self.x, z),
                z.each(z.width),
            ),
        )
    }
}

/// **The sum of the copies, each times its weight, is the operator's value.**
pub(crate) proof fn lemma_hyper_in(words: Seq<nat>, v: InValues, z: CopySizes, types: (Ty, Ty, Ty))
    requires
        words.len() == 3 && words[0] == z.copies && words[1] == z.width,
        v.come_so(z, types),
    ensures
        lowers::<ShapedOp<HyperIn>>(
            words,
            z.rows as int,
            seq![OperandMeaning::Rows(v.given.0), OperandMeaning::Rows(v.given.1)],
            v.out,
        ),
{
    let xs = seq![OperandMeaning::Rows(v.given.0), OperandMeaning::Rows(v.given.1)];
    let (k, n) = (z.copies as nat, z.width as nat);
    let s = (z.rows, z.copies, z.width);
    let all = weighed(v.weights, v.x, z);
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < z.rows implies #[trigger] lowers_at::<
        ShapedOp<HyperIn>,
    >(words, xs, v.out, w, c, i) by {
        reveal(lowers_at);
        let ins = tensors_of(xs, w, c, i);
        if all_known(xs, w, c, i) && ShapedOp::<HyperIn>::exact(words, ins) is Some {
            let want = ShapedOp::<HyperIn>::exact(words, ins)->0;
            lemma_has_shapes::<HyperIn>(words, ins);
            assert((v.given.0)(w).ty == types.0 && (v.given.1)(w).ty == types.1 && (v.out)(w).ty
                == types.2 && (v.x)(w).ty == z.all()) by {
                reveal(typed_as);
            }
            lemma_given(xs, 0, v.given.0, v.x, w, c, i);
            lemma_given(xs, 1, v.given.1, v.weights, w, c, i);
            let (t, open) = (ins[0][0], ins[1][0]);
            assert(t.len() == k * n && open.len() == k);
            assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell((v.out)(w), c, i, e)
                == HloNum::Real(want[e]) by {
                let column = xcol(t, k, n, e as nat);
                let f = |j: int| open[j] * column[j];
                lemma_xcol(t, k, n, e as nat);
                assert forall|j: int| 0 <= j < k implies #[trigger] entry(all(w), c, i, j, e)
                    == HloNum::Real(f(j)) by {
                    let at = CubePlace { w, c, i, p: j, q: e };
                    lemma_as_lines(v.x, z.cube(), s, at);
                    lemma_spread_out(v.weights, z.cube(), at);
                    assert(column[j as nat as int] == t[(j as nat * n + e as nat) as int]);
                    assert(cell((v.weights)(w), c, i, j) == HloNum::Real(open[j]));
                    assert(cell((v.x)(w), c, i, j * n + e) == HloNum::Real(t[j * n + e]));
                    lemma_times(
                        for_lines(v.weights, z.cube()),
                        means::reshape(v.x, z.cube()),
                        z.cube(),
                        at,
                        open[j],
                        column[j],
                    );
                }
                lemma_sum_of_lines(all, z.each(z.width), s, CubePlace { w, c, i, p: 0, q: e }, f);
                lemma_is_dot(open, column, f);
                let total = means::reduce(Fold::Add, seq![1usize], all, z.each(z.width));
                assert(total(w).ty == z.each(z.width)) by {
                    reveal(reduce);
                }
                reveal(same_numbers);
            }
            lemma_row_is((v.out)(w), c, i, want);
        }
    }
}

// ---------------------------------------------------------------- hyper-out
/// The first `n` numbers of row `i` are known.
#[verifier::opaque]
pub(crate) open spec fn reals(v: HloValue, c: int, i: int, n: int) -> bool {
    forall|e: int| 0 <= e < n ==> (#[trigger] cell(v, c, i, e)) is Real
}

/// Old copy `j` times its number in the matrix, for each new copy: number `q` of new copy `p` gets
/// `m[j, p] * x[j, q]`.
pub(crate) open spec fn share_of(m: HloMeaning, x: HloMeaning, z: CopySizes, j: int) -> HloMeaning {
    means::binary(
        BinaryOperation::Multiply,
        for_lines(
            means::slice(sliced_from(2, 1, (j * z.copies) as u64), m, z.each(z.copies)),
            z.cube(),
        ),
        in_lines(
            means::slice(sliced_from(2, 1, (j * z.width) as u64), x, z.each(z.width)),
            z.cube(),
        ),
        z.cube(),
    )
}

/// What old copy `j` adds to number `q` of new copy `p`.
pub(crate) open spec fn added_by(
    m: HloMeaning,
    x: HloMeaning,
    z: CopySizes,
    at: CubePlace,
) -> spec_fn(int) -> real {
    |j: int|
        real_of(cell(m(at.w), at.c, at.i, j * z.copies + at.p)) * real_of(
            cell(x(at.w), at.c, at.i, j * z.width + at.q),
        )
}

/// **`total` has what the first `n` old copies add**, wherever the matrix and the copies are known.
#[verifier::opaque]
pub(crate) open spec fn mixed_to(
    total: HloMeaning,
    m: HloMeaning,
    x: HloMeaning,
    z: CopySizes,
    n: int,
) -> bool {
    forall|at: CubePlace|
        at.is_in((z.rows, z.copies, z.width)) && reals(m(at.w), at.c, at.i, z.copies * z.copies)
            && reals(x(at.w), at.c, at.i, z.copies * z.width) ==> #[trigger] at.of(total)
            == HloNum::Real(sum_range(added_by(m, x, z, at), 0, n))
}

/// One old copy's share, number by number.
proof fn lemma_share(m: HloMeaning, x: HloMeaning, z: CopySizes, j: int, at: CubePlace)
    requires
        at.is_in((z.rows, z.copies, z.width)) && 0 <= j < z.copies,
        z.copies * z.copies <= u64::MAX && z.copies * z.width <= u64::MAX,
        reals(m(at.w), at.c, at.i, z.copies * z.copies),
        reals(x(at.w), at.c, at.i, z.copies * z.width),
    ensures
        at.of(share_of(m, x, z, j)) == HloNum::Real(added_by(m, x, z, at)(j)),
{
    let (k, n) = (z.copies, z.width);
    let (a, b) = (j * k, j * n);
    lemma_digits(j as nat, k as nat, at.p as nat, k as nat);
    lemma_digits(j as nat, k as nat, at.q as nat, n as nat);
    vstd::arithmetic::mul::lemma_mul_nonnegative(j, k as int);
    vstd::arithmetic::mul::lemma_mul_nonnegative(j, n as int);
    let mine = means::slice(sliced_from(2, 1, a as u64), m, z.each(k));
    let copy = means::slice(sliced_from(2, 1, b as u64), x, z.each(n));
    let row = RowPlace { w: at.w, c: at.c, i: at.i, p: at.i };
    lemma_columns(mine, m, z.each(k), a as u64, row, at.p);
    lemma_columns(copy, x, z.each(n), b as u64, row, at.q);
    lemma_spread_out(mine, z.cube(), at);
    lemma_spread_out(copy, z.cube(), at);
    reveal(reals);
    let (r, t) = (cell(m(at.w), at.c, at.i, a + at.p), cell(x(at.w), at.c, at.i, b + at.q));
    assert(r is Real && t is Real);
    lemma_times(
        for_lines(mine, z.cube()),
        in_lines(copy, z.cube()),
        z.cube(),
        at,
        real_of(r),
        real_of(t),
    );
}

/// The first old copy's share is what one of them adds.
pub(crate) proof fn lemma_first_share(m: HloMeaning, x: HloMeaning, z: CopySizes)
    requires
        z.copies >= 1 && z.copies * z.copies <= u64::MAX && z.copies * z.width <= u64::MAX,
    ensures
        mixed_to(share_of(m, x, z, 0), m, x, z, 1),
{
    let total = share_of(m, x, z, 0);
    reveal(mixed_to);
    assert forall|at: CubePlace|
        at.is_in((z.rows, z.copies, z.width)) && reals(m(at.w), at.c, at.i, z.copies * z.copies)
            && reals(x(at.w), at.c, at.i, z.copies * z.width) implies #[trigger] at.of(total)
        == HloNum::Real(sum_range(added_by(m, x, z, at), 0, 1)) by {
        let f = added_by(m, x, z, at);
        lemma_share(m, x, z, 0, at);
        lemma_sum_range_last(f, 0, 1);
        lemma_sum_range_empty(f, 0, 0);
    }
}

/// One share more.
pub(crate) proof fn lemma_next_share(
    total: HloMeaning,
    m: HloMeaning,
    x: HloMeaning,
    z: CopySizes,
    j: int,
)
    requires
        0 <= j < z.copies && z.copies * z.copies <= u64::MAX && z.copies * z.width <= u64::MAX,
        mixed_to(total, m, x, z, j),
    ensures
        mixed_to(
            means::binary(BinaryOperation::Add, total, share_of(m, x, z, j), z.cube()),
            m,
            x,
            z,
            j + 1,
        ),
{
    let next = means::binary(BinaryOperation::Add, total, share_of(m, x, z, j), z.cube());
    reveal(mixed_to);
    assert forall|at: CubePlace|
        at.is_in((z.rows, z.copies, z.width)) && reals(m(at.w), at.c, at.i, z.copies * z.copies)
            && reals(x(at.w), at.c, at.i, z.copies * z.width) implies #[trigger] at.of(next)
        == HloNum::Real(sum_range(added_by(m, x, z, at), 0, j + 1)) by {
        let f = added_by(m, x, z, at);
        lemma_share(m, x, z, j, at);
        lemma_sum_range_last(f, 0, j + 1);
        assert(at.of(total) == HloNum::Real(sum_range(f, 0, j)));
        lemma_plus(total, share_of(m, x, z, j), z.cube(), at, sum_range(f, 0, j), f(j));
    }
}

/// The values of `hyper-out`'s lowering that its proof speaks of, in their order.
pub ghost struct OutValues {
    /// The half's result, the old copies, the weights and the matrix, as they are given.
    pub given: (HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    /// The same in f32.
    pub f32s: (HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    /// What the old copies add.
    pub total: HloMeaning,
    /// The result.
    pub out: HloMeaning,
}

/// The half's result for each copy, times the copy's weight, and what the old copies add.
pub(crate) open spec fn new_copies(
    y: HloMeaning,
    weights: HloMeaning,
    total: HloMeaning,
    z: CopySizes,
) -> HloMeaning {
    let own = means::binary(
        BinaryOperation::Multiply,
        for_lines(weights, z.cube()),
        in_lines(y, z.cube()),
        z.cube(),
    );
    means::binary(BinaryOperation::Add, own, total, z.cube())
}

impl OutValues {
    /// How each value comes from those before it: `types` are those of what is given, `to` that of
    /// the result.
    pub(crate) open spec fn come_so(self, z: CopySizes, types: (Ty, Ty, Ty, Ty), to: Ty) -> bool {
        &&& z.copies * z.width <= u64::MAX && z.copies * z.copies <= u64::MAX
        &&& typed_as(self.given.0, types.0) && types.0.shape == seq![z.rows, z.width]
        &&& typed_as(self.given.1, types.1) && types.1.shape == z.all().shape
        &&& typed_as(self.given.2, types.2) && types.2.shape == seq![z.rows, z.copies]
        &&& typed_as(self.given.3, types.3) && types.3.shape == rows_of(z.rows, z.copies, z.copies)
        &&& typed_as(self.out, to) && to.shape == z.all().shape && float_format(to.element)
        &&& same_numbers(self.f32s.0, self.given.0)
        &&& same_numbers(self.f32s.1, self.given.1)
        &&& same_numbers(self.f32s.2, self.given.2)
        &&& same_numbers(self.f32s.3, self.given.3)
        &&& mixed_to(self.total, self.f32s.3, self.f32s.1, z, z.copies as int)
        &&& same_numbers(
            self.out,
            means::reshape(new_copies(self.f32s.0, self.f32s.2, self.total, z), z.all()),
        )
    }
}

/// Number `q` of new copy `p` of an item, from the item's tensors.
proof fn lemma_new_number(
    v: OutValues,
    z: CopySizes,
    at: CubePlace,
    (y, x, g, m): (Tensor, Tensor, Tensor, Tensor),
)
    requires
        at.is_in((z.rows, z.copies, z.width)),
        z.copies * z.width <= u64::MAX && z.copies * z.copies <= u64::MAX,
        x.len() == z.copies * z.width && m.len() == z.copies * z.copies,
        mixed_to(v.total, v.f32s.3, v.f32s.1, z, z.copies as int),
        cell((v.f32s.0)(at.w), at.c, at.i, at.q) == HloNum::Real(y[at.q]),
        cell((v.f32s.2)(at.w), at.c, at.i, at.p) == HloNum::Real(g[at.p]),
        forall|e: int|
            0 <= e < x.len() ==> #[trigger] cell((v.f32s.1)(at.w), at.c, at.i, e) == HloNum::Real(
                x[e],
            ),
        forall|e: int|
            0 <= e < m.len() ==> #[trigger] cell((v.f32s.3)(at.w), at.c, at.i, e) == HloNum::Real(
                m[e],
            ),
    ensures
        at.of(new_copies(v.f32s.0, v.f32s.2, v.total, z)) == HloNum::Real(
            g[at.p] * y[at.q] + xdot(
                xcol(m, z.copies as nat, z.copies as nat, at.p as nat),
                xcol(x, z.copies as nat, z.width as nat, at.q as nat),
            ),
        ),
{
    let (k, n) = (z.copies as nat, z.width as nat);
    let (ma, xa) = (v.f32s.3, v.f32s.1);
    let (a, b) = (xcol(m, k, k, at.p as nat), xcol(x, k, n, at.q as nat));
    let f = added_by(ma, xa, z, at);
    lemma_xcol(m, k, k, at.p as nat);
    lemma_xcol(x, k, n, at.q as nat);
    assert(reals(ma(at.w), at.c, at.i, (k * k) as int) && reals(
        xa(at.w),
        at.c,
        at.i,
        (k * n) as int,
    )) by {
        reveal(reals);
    }
    assert forall|j: int| 0 <= j < a.len() implies #[trigger] f(j) == a[j] * b[j] by {
        lemma_digits(j as nat, k, at.p as nat, k);
        lemma_digits(j as nat, k, at.q as nat, n);
        assert(a[j as nat as int] == m[(j as nat * k + at.p as nat) as int]);
        assert(b[j as nat as int] == x[(j as nat * n + at.q as nat) as int]);
        assert(cell(ma(at.w), at.c, at.i, j * k + at.p) == HloNum::Real(m[j * k + at.p]));
        assert(cell(xa(at.w), at.c, at.i, j * n + at.q) == HloNum::Real(x[j * n + at.q]));
    }
    lemma_is_dot(a, b, f);
    assert(at.of(v.total) == HloNum::Real(xdot(a, b))) by {
        reveal(mixed_to);
    }
    lemma_spread_out(v.f32s.2, z.cube(), at);
    lemma_spread_out(v.f32s.0, z.cube(), at);
    let (left, right) = (for_lines(v.f32s.2, z.cube()), in_lines(v.f32s.0, z.cube()));
    lemma_times(left, right, z.cube(), at, g[at.p], y[at.q]);
    let own = means::binary(BinaryOperation::Multiply, left, right, z.cube());
    lemma_plus(own, v.total, z.cube(), at, g[at.p] * y[at.q], xdot(a, b));
}

/// **The half's result times each copy's weight, plus the old copies by the matrix's columns, is
/// the operator's value.**
pub(crate) proof fn lemma_hyper_out(
    words: Seq<nat>,
    v: OutValues,
    z: CopySizes,
    types: (Ty, Ty, Ty, Ty),
    to: Ty,
)
    requires
        words.len() == 3 && words[0] == z.copies && words[1] == z.width,
        v.come_so(z, types, to),
    ensures
        lowers::<ShapedOp<HyperOut>>(
            words,
            z.rows as int,
            seq![
                OperandMeaning::Rows(v.given.0),
                OperandMeaning::Rows(v.given.1),
                OperandMeaning::Rows(v.given.2),
                OperandMeaning::Rows(v.given.3),
            ],
            v.out,
        ),
{
    let xs = seq![
        OperandMeaning::Rows(v.given.0),
        OperandMeaning::Rows(v.given.1),
        OperandMeaning::Rows(v.given.2),
        OperandMeaning::Rows(v.given.3),
    ];
    let made = new_copies(v.f32s.0, v.f32s.2, v.total, z);
    let s = (z.rows, z.copies, z.width);
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < z.rows implies #[trigger] lowers_at::<
        ShapedOp<HyperOut>,
    >(words, xs, v.out, w, c, i) by {
        reveal(lowers_at);
        let ins = tensors_of(xs, w, c, i);
        if all_known(xs, w, c, i) && ShapedOp::<HyperOut>::exact(words, ins) is Some {
            let want = ShapedOp::<HyperOut>::exact(words, ins)->0;
            lemma_has_shapes::<HyperOut>(words, ins);
            assert((v.given.0)(w).ty == types.0 && (v.given.1)(w).ty == types.1 && (v.given.2)(w).ty
                == types.2 && (v.given.3)(w).ty == types.3 && (v.out)(w).ty == to) by {
                reveal(typed_as);
            }
            lemma_given(xs, 0, v.given.0, v.f32s.0, w, c, i);
            lemma_given(xs, 1, v.given.1, v.f32s.1, w, c, i);
            lemma_given(xs, 2, v.given.2, v.f32s.2, w, c, i);
            lemma_given(xs, 3, v.given.3, v.f32s.3, w, c, i);
            let ts = (ins[0][0], ins[1][0], ins[2][0], ins[3][0]);
            assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell((v.out)(w), c, i, e)
                == HloNum::Real(want[e]) by {
                lemma_split_row(z.copies, z.width, e);
                let at = CubePlace { w, c, i, p: e / z.width as int, q: e % z.width as int };
                assert(cell((v.f32s.0)(w), c, i, at.q) == HloNum::Real(ts.0[at.q]));
                assert(cell((v.f32s.2)(w), c, i, at.p) == HloNum::Real(ts.2[at.p]));
                lemma_new_number(v, z, at, ts);
                lemma_as_rows(made, z.all(), s, at);
                reveal(same_numbers);
            }
            lemma_row_is((v.out)(w), c, i, want);
        }
    }
}

} // verus!
