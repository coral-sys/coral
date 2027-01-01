//! `coral/matmul`: the sums of products that the lowering in [`crate::emit::dense`] takes are the
//! operator's, each line of a row with each row of the weight.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::*, indices::*, norm::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_real_mul_comm, lemma_row, row},
    linalg::{lemma_xmv, xmv},
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    linear::{matmul_exact, Matmul},
    places::{lemma_by_row_at, lemma_by_row_len},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// Each of the lines `x` with each of the `out` rows of `weight`.
pub(crate) open spec fn products(
    lines: u64,
    out: u64,
    x: HloMeaning,
    weight: HloMeaning,
) -> HloMeaning {
    means::dot(
        (Seq::empty(), Seq::empty()),
        (seq![1usize], seq![1usize]),
        x,
        weight,
        lines_of(lines, out),
    )
}

/// The words of the operator, and the rows of the step.
pub ghost struct ProductSizes {
    /// The rows of the step.
    pub rows: u64,
    /// The places of a row.
    pub places: u64,
    /// The rows of the weight.
    pub out: u64,
    /// The numbers of a row of the weight, and of a place.
    pub inner: u64,
}

impl ProductSizes {
    /// The lines of all rows.
    pub(crate) open spec fn lines(self) -> u64 {
        (self.rows * self.places) as u64
    }

    /// The rows that are given.
    pub(crate) open spec fn given(self) -> LinedRows {
        LinedRows { rows: self.rows, places: self.places, width: self.inner }
    }

    /// The rows that are made.
    pub(crate) open spec fn made(self) -> LinedRows {
        LinedRows { rows: self.rows, places: self.places, width: self.out }
    }

    /// The shape of the weight.
    pub(crate) open spec fn weight(self) -> Seq<u64> {
        seq![self.out, self.inner]
    }
}

/// **One line with one row of the weight.**
pub(crate) proof fn lemma_line_product(
    s: ProductSizes,
    x: HloMeaning,
    weight: HloMeaning,
    at: OneLine,
    r: int,
    line: Tensor,
    m: Tensor,
)
    requires
        at.w.exact,
        0 <= r < s.out,
        x(at.w).ty.shape == seq![s.lines(), s.inner],
        weight(at.w).ty.shape == s.weight(),
        line.len() == s.inner,
        m.len() == s.out * s.inner,
        forall|k: int|
            0 <= k < s.inner ==> #[trigger] cell(x(at.w), at.c, at.a, k) == HloNum::Real(line[k]),
        forall|k: int|
            0 <= k < s.inner ==> #[trigger] cell(weight(at.w), at.c, r, k) == HloNum::Real(
                m[r * s.inner + k],
            ),
    ensures
        cell(products(s.lines(), s.out, x, weight)(at.w), at.c, at.a, r) == HloNum::Real(
            xmv(m, s.out as nat, s.inner as nat, line)[r],
        ),
{
    let (lines, inner) = (s.lines(), s.inner);
    let (c, a) = (at.c, at.a);
    let (vx, vy) = (x(at.w), weight(at.w));
    let i = seq![a, r];
    let none = Seq::<usize>::empty();
    let along = none + seq![1usize];
    let sizes = lengths(vx.ty.shape, seq![1usize]);
    let (rx, ry) = (vx.ty.shape.len(), vy.ty.shape.len());
    let n = none.len() as int;
    let left = n + left_of(rx, along).len();
    let g = |k: int|
        two(
            BinaryOperation::Multiply,
            Element::F32,
            (vx.at)(c, woven(rx, along, i.take(n) + unflat(sizes, k), i.subrange(n, left))),
            (vy.at)(c, woven(ry, along, i.take(n) + unflat(sizes, k), i.skip(left))),
        );
    let (out, cols, at_row) = (s.out as nat, inner as nat, r as nat);
    let f = |j: int| m[at_row * cols + j] * line[j];
    assert(along =~= seq![1usize]);
    lemma_length_of_line(lines, inner);
    assert(left == 1) by {
        lemma_one_line_left(lines, inner);
        assert(crate::builder::lengths_left(vx.ty.shape, along).len() == 1);
    }
    assert(i.subrange(n, left) =~= seq![a] && i.skip(left) =~= seq![r]);
    assert forall|k: int| 0 <= k < inner implies #[trigger] g(k) == HloNum::Real(f(k)) by {
        assert(i.take(n) + unflat(sizes, k) =~= unflat(seq![inner], k));
        lemma_along(inner, k, a);
        lemma_along(inner, k, r);
        assert(cell(vx, c, a, k) == HloNum::Real(line[k]));
        assert(cell(vy, c, r, k) == HloNum::Real(m[r * inner + k]));
        reveal(two);
        reveal(two_reals);
        lemma_real_mul_comm(line[k], m[r * inner + k]);
    }
    lemma_folded_sum(Element::F32, g, f, inner as int);
    lemma_xmv(m, out, cols, line, at_row);
    reveal(dot);
}

/// The values of the lowering that its proof speaks of, in their order.
pub ghost struct ProductValues {
    /// The rows, as they are given.
    pub x: HloMeaning,
    /// The weight, as it is given.
    pub weight: HloMeaning,
    /// The rows as lines, one a place.
    pub lines: HloMeaning,
    /// The products as lines, in the format that they are stored in.
    pub out_lines: HloMeaning,
    /// The products as rows.
    pub out: HloMeaning,
}

impl ProductValues {
    /// How each value comes from those before it, with the types that they have: `takes` is the
    /// format of the operands, `stored` that of the result.
    pub(crate) open spec fn come_so(
        self,
        s: ProductSizes,
        takes: Element,
        stored: Element,
    ) -> bool {
        let given = rows_of(s.rows, s.places, s.inner);
        let lines = Ty { element: takes, shape: seq![s.lines(), s.inner] };
        let made = Ty { element: stored, shape: rows_of(s.rows, s.places, s.out) };
        &&& float_format(takes) && float_format(stored)
        &&& s.rows * s.places <= u64::MAX
        &&& s.places * s.inner <= u64::MAX
        &&& s.places * s.out <= u64::MAX
        &&& typed_as(self.x, Ty { element: takes, shape: given })
        &&& typed_as(self.weight, Ty { element: takes, shape: s.weight() })
        &&& typed_as(self.lines, lines)
        &&& typed_as(self.out_lines, Ty { element: stored, shape: seq![s.lines(), s.out] })
        &&& typed_as(self.out, made)
        &&& regrouped(self.lines, self.x, given, lines)
        &&& same_numbers(self.out_lines, products(s.lines(), s.out, self.lines, self.weight))
        &&& regrouped(self.out, self.out_lines, seq![s.lines(), s.out], made)
    }
}

/// Row `r` of the weight has the numbers that it has in the whole.
proof fn lemma_weight_given(s: ProductSizes, weight: HloMeaning, w: RunStart, c: int, r: int)
    requires
        float_format(weight(w).ty.element) && weight(w).ty.shape == s.weight(),
        is_flat(weight(w), c),
        0 <= r < s.out,
    ensures
        flat_of(weight(w), c).len() == s.out * s.inner,
        forall|k: int|
            0 <= k < s.inner ==> #[trigger] cell(weight(w), c, r, k) == HloNum::Real(
                flat_of(weight(w), c)[r * s.inner + k],
            ),
{
    lemma_sizes(s.out, s.inner);
    reveal(flat_of);
    assert forall|k: int| 0 <= k < s.inner implies #[trigger] cell(weight(w), c, r, k)
        == HloNum::Real(flat_of(weight(w), c)[r * s.inner + k]) by {
        lemma_two(s.out, s.inner, r, k);
        reveal(is_flat);
        assert(is_known(
            weight(w).ty.element,
            (weight(w).at)(c, unflat(s.weight(), r * s.inner + k)),
        ));
    }
}

/// Element `r` of a place of an item.
proof fn lemma_element(
    v: ProductValues,
    s: ProductSizes,
    takes: Element,
    stored: Element,
    at: RowPlace,
    r: int,
)
    requires
        v.come_so(s, takes, stored),
        at.w.exact,
        0 <= at.i < s.rows,
        0 <= at.p < s.places,
        0 <= r < s.out,
        is_row((v.x)(at.w), at.c, at.i),
        is_flat((v.weight)(at.w), at.c),
    ensures
        cell((v.out)(at.w), at.c, at.i, at.p * s.out + r) == HloNum::Real(
            xmv(
                flat_of((v.weight)(at.w), at.c),
                s.out as nat,
                s.inner as nat,
                row(row_of((v.x)(at.w), at.c, at.i), s.inner as nat, at.p as nat),
            )[r],
        ),
{
    let (w, c, i, p) = (at.w, at.c, at.i, at.p);
    let (t, m) = (row_of((v.x)(w), c, i), flat_of((v.weight)(w), c));
    let line = OneLine { w, c, a: i * s.places + p };
    let numbers = row(t, s.inner as nat, p as nat);
    reveal(typed_as);
    assert((v.lines)(w).ty.shape == seq![s.lines(), s.inner]);
    assert((v.out_lines)(w).ty.shape == seq![s.lines(), s.out]);
    assert(t.len() == s.places * s.inner) by {
        reveal(row_of);
    }
    lemma_row(t, s.places as nat, s.inner as nat, p as nat);
    lemma_same(v.x, Ty { element: takes, shape: rows_of(s.rows, s.places, s.inner) });
    lemma_line_given(s.given(), v.x, v.x, v.lines, at);
    assert forall|k: int| 0 <= k < s.inner implies #[trigger] cell((v.lines)(w), c, line.a, k)
        == HloNum::Real(numbers[k]) by {}
    lemma_weight_given(s, v.weight, w, c, r);
    lemma_line_product(s, v.lines, v.weight, line, r, numbers, m);
    let sums = products(s.lines(), s.out, v.lines, v.weight);
    assert(sums(w).ty == lines_of(s.lines(), s.out)) by {
        reveal(dot);
    }
    assert(cell((v.out_lines)(w), c, line.a, r) == cell(sums(w), c, line.a, r)) by {
        reveal(same_numbers);
    }
    lemma_regrouped(s.made(), v.out, v.out_lines, at, r);
}

/// **The products are the operator's value**, for each item on each chip, of the operands that the
/// chip has. Where these are a chip's part of longer ones, so is the value.
pub(crate) proof fn lemma_matmul(
    words: Seq<nat>,
    v: ProductValues,
    s: ProductSizes,
    takes: Element,
    stored: Element,
)
    requires
        words.len() == 4 && words[0] == s.places && words[1] == s.out && words[2] == s.inner,
        v.come_so(s, takes, stored),
    ensures
        lowers::<Matmul>(
            words,
            s.rows as int,
            seq![OperandMeaning::Rows(v.x), OperandMeaning::Flat(v.weight)],
            v.out,
        ),
{
    reveal(tensors_at);
    let xs = seq![OperandMeaning::Rows(v.x), OperandMeaning::Flat(v.weight)];
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < s.rows implies #[trigger] lowers_at::<Matmul>(
        words,
        xs,
        v.out,
        w,
        c,
        i,
    ) by {
        reveal(lowers_at);
        let ins = tensors_of(xs, w, c, i);
        if all_known(xs, w, c, i) && matmul_exact(words, ins) is Some {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(xs[0], w, c, i) is Some && tensor_of(xs[1], w, c, i) is Some);
            let (places, out, inner) = (words[0], words[1], words[2]);
            let f = |p: nat| xmv(ins[1][0], out, inner, row(ins[0][0], inner, p));
            let want = matmul_exact(words, ins)->0;
            lemma_by_row_len(places, out, f);
            assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell((v.out)(w), c, i, e)
                == HloNum::Real(want[e]) by {
                lemma_split_row(s.places, s.out, e);
                let (p, r) = (e / s.out as int, e % s.out as int);
                lemma_element(v, s, takes, stored, RowPlace { w, c, i, p }, r);
                lemma_by_row_at(places, out, f, p as nat, r as nat);
            }
            assert((v.out)(w).ty == (Ty {
                element: stored,
                shape: rows_of(s.rows, s.places, s.out),
            })) by {
                reveal(typed_as);
            }
            lemma_row_is((v.out)(w), c, i, want);
        }
    }
}

} // verus!
