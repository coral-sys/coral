//! `coral/hyper-last`, and the numbers that it and `coral/hyper-weights` begin with: the products
//! of a weight's rows with all copies of an item, over the root of the copies' mean square, each
//! times a scale and plus an offset. What the lowerings in [`crate::emit::dense`] make of them is
//! what the operators say.
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::builder::sliced_from;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Number, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::*,
    gated::is_sigmoid,
    hyper::lemma_has_shapes,
    indices::lemma_two,
    moves::lemma_columns,
    norm::{
        lemma_gains_given, lemma_mean, lemma_one_place, lemma_sizes, lines_of, one_each,
        one_over_root, LineNorm, OneLine, RowPlace,
    },
    product::{lemma_line_product, products, ProductSizes},
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_real_mul_assoc, row},
    linalg::{xdot, xmv},
    norm::mean_square,
    real::{lemma_root, lemma_root_exists, lemma_square, root},
    vector::{
        lemma_mean_square_nonneg, lemma_quotient_multiple, lemma_quotient_pos, lemma_quotient_times,
    },
};
#[cfg(verus_keep_ghost)]
use coral_op_hyper_connections::mixing::{mix_input, sigmoid, HyperLast};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::{rms_scale::spread, shaped::ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// How many of what the numbers are made of.
pub ghost struct LevelSizes {
    /// The rows, one an item.
    pub rows: u64,
    /// The rows of the weight, and the numbers that come of an item.
    pub many: u64,
    /// The numbers of all copies of an item.
    pub all: u64,
    /// The epsilon's numerator.
    pub over: i64,
    /// The epsilon's denominator.
    pub under: u64,
}

impl LevelSizes {
    /// They are ones that the lowering takes.
    pub(crate) open spec fn fit(self) -> bool {
        0 < self.all <= i64::MAX && self.over > 0 && self.under > 0
    }

    /// The epsilon.
    pub(crate) open spec fn epsilon(self) -> real {
        self.over as real / self.under as real
    }

    /// The product with the weight's rows.
    pub(crate) open spec fn product(self) -> ProductSizes {
        ProductSizes { rows: self.rows, places: 1, out: self.many, inner: self.all }
    }
}

/// The products of the copies `x` with the rows of `f`, over the root of the mean square of `x`,
/// all of it in f32.
pub(crate) open spec fn inputs_of(z: LevelSizes, x: HloMeaning, f: HloMeaning) -> HloMeaning {
    let to = lines_of(z.rows, z.many);
    means::binary(
        BinaryOperation::Multiply,
        products(z.rows, z.many, x, f),
        means::broadcast(seq![0usize], one_over_root(z.rows, z.all, z.over, z.under, x), to),
        to,
    )
}

/// **One over the root is one over the spread**, which is positive.
proof fn lemma_over_spread(n: LineNorm, x: HloMeaning, at: OneLine, line: Tensor)
    requires
        at.w.exact && 0 < n.width <= i64::MAX && n.over > 0 && n.under > 0,
        x(at.w).ty == lines_of(n.lines, n.width) && line.len() == n.width,
        forall|q: int|
            0 <= q < n.width ==> #[trigger] cell(x(at.w), at.c, at.a, q) == HloNum::Real(line[q]),
    ensures
        ({
            let r = spread(line, n.over as real / n.under as real);
            &&& r > 0real
            &&& (one_over_root(n.lines, n.width, n.over, n.under, x)(at.w).at)(at.c, seq![at.a])
                == HloNum::Real(1real / r)
        }),
{
    let eps = n.over as real / n.under as real;
    let q = mean_square(line) + eps;
    lemma_mean(n.lines, n.width, x, at.w, at.c, at.a, line);
    lemma_mean_square_nonneg(line);
    lemma_quotient_pos(n.over as real, n.under as real);
    lemma_root_exists(q);
    let r = root(2, q)->0;
    lemma_root(2, q, r);
    lemma_square(r);
    if r == 0real {
        assert(r * r == 0real);
    }
    reveal(number);
    reveal(two);
    reveal(two_reals);
    reveal(one);
}

/// A number times one over another is their quotient.
proof fn lemma_times_one_over(a: real, r: real)
    requires
        r > 0real,
    ensures
        a * (1real / r) == a / r,
{
    lemma_quotient_times(1real, r);
    lemma_real_mul_assoc(a, 1real / r, r);
    lemma_quotient_multiple(a * (1real / r), r);
}

/// **Number `r` of an item is `mix_input`**: `t` are all copies of the item, `m` is the weight.
proof fn lemma_input(
    z: LevelSizes,
    (x, f): (HloMeaning, HloMeaning),
    at: OneLine,
    r: int,
    (t, m): (Tensor, Tensor),
)
    requires
        z.fit() && at.w.exact && 0 <= r < z.many,
        x(at.w).ty == lines_of(z.rows, z.all) && f(at.w).ty.shape == seq![z.many, z.all],
        t.len() == z.all && m.len() == z.many * z.all,
        forall|k: int|
            0 <= k < z.all ==> #[trigger] cell(x(at.w), at.c, at.a, k) == HloNum::Real(t[k]),
        forall|k: int|
            0 <= k < z.all ==> #[trigger] cell(f(at.w), at.c, r, k) == HloNum::Real(
                m[r * z.all + k],
            ),
    ensures
        cell(inputs_of(z, x, f)(at.w), at.c, at.a, r) == HloNum::Real(
            mix_input(t, m, r, z.epsilon()),
        ),
{
    let s = z.product();
    assert(s.lines() == z.rows);
    lemma_line_product(s, x, f, at, r, t, m);
    let n = LineNorm { lines: z.rows, width: z.all, over: z.over, under: z.under };
    lemma_over_spread(n, x, at, t);
    let d = xdot(row(m, t.len(), r as nat), t);
    assert(xmv(m, z.many as nat, z.all as nat, t)[r] == d) by {
        reveal(xmv);
    }
    lemma_times_one_over(d, spread(t, z.epsilon()));
    let i = seq![at.a, r];
    assert(Seq::new(1, |k: int| i[seq![0usize][k] as int]) =~= seq![at.a]);
    reveal(two);
    reveal(two_reals);
}

/// Row `r` of the weight `f`, widened to f32, has the numbers that it has in the whole.
proof fn lemma_wide_row(
    z: LevelSizes,
    (f, wide): (HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    r: int,
)
    requires
        w.exact && 0 <= r < z.many,
        f(w).ty.shape == seq![z.many, z.all] && is_flat(f(w), c),
        same_numbers(wide, f),
    ensures
        flat_of(f(w), c).len() == z.many * z.all,
        forall|k: int|
            0 <= k < z.all ==> #[trigger] cell(wide(w), c, r, k) == HloNum::Real(
                flat_of(f(w), c)[r * z.all + k],
            ),
{
    lemma_sizes(z.many, z.all);
    vstd::arithmetic::mul::lemma_mul_nonnegative(z.many as int, z.all as int);
    reveal(flat_of);
    assert forall|k: int| 0 <= k < z.all implies #[trigger] cell(wide(w), c, r, k) == HloNum::Real(
        flat_of(f(w), c)[r * z.all + k],
    ) by {
        lemma_two(z.many, z.all, r, k);
        reveal(is_flat);
        assert(is_known(f(w).ty.element, (f(w).at)(c, unflat(f(w).ty.shape, r * z.all + k))));
        reveal(same_numbers);
    }
}

/// What the calls read of one item: the products over the root, the scales and the offsets.
#[verifier::opaque]
pub(crate) open spec fn reads_item(
    (by, scale, base): (HloMeaning, HloMeaning, HloMeaning),
    ins: Seq<Seq<Tensor>>,
    (scales, epsilon): (u64, real),
    many: u64,
    at: OneLine,
) -> bool {
    &&& forall|r: int|
        0 <= r < many ==> #[trigger] cell(by(at.w), at.c, at.a, r) == HloNum::Real(
            mix_input(ins[0][0], ins[1][0], r, epsilon),
        )
    &&& forall|k: int|
        0 <= k < scales ==> #[trigger] (scale(at.w).at)(at.c, seq![k]) == HloNum::Real(ins[2][0][k])
    &&& forall|r: int|
        0 <= r < many ==> #[trigger] (base(at.w).at)(at.c, seq![r]) == HloNum::Real(ins[3][0][r])
}

/// **They do so for every item** whose operands are known.
#[verifier::opaque]
pub(crate) open spec fn reads(
    v: (HloMeaning, HloMeaning, HloMeaning),
    xs: Seq<OperandMeaning>,
    z: LevelSizes,
    scales: u64,
) -> bool {
    forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= i < z.rows && #[trigger] all_known(xs, w, c, i) ==> reads_item(
            v,
            tensors_of(xs, w, c, i),
            (scales, z.epsilon()),
            z.many,
            OneLine { w, c, a: i },
        )
}

/// The operands as they are given and in f32: the copies, the weight, the scales, the offsets.
pub ghost struct LevelValues {
    /// As they are given.
    pub given: (HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    /// The copies in f32.
    pub same: HloMeaning,
    /// The weight in f32.
    pub wide: HloMeaning,
    /// The scales in f32.
    pub scale: HloMeaning,
    /// The offsets in f32.
    pub base: HloMeaning,
}

impl LevelValues {
    /// How each value comes from those before it: `types` are those of what is given.
    pub(crate) open spec fn come_so(
        self,
        z: LevelSizes,
        scales: u64,
        types: (Ty, Ty, Ty, Ty),
    ) -> bool {
        &&& z.fit()
        &&& typed_as(self.given.0, types.0) && types.0.shape == seq![z.rows, z.all]
        &&& typed_as(self.given.1, types.1) && types.1.shape == seq![z.many, z.all]
        &&& typed_as(self.given.2, types.2) && types.2.shape == seq![scales]
        &&& typed_as(self.given.3, types.3) && types.3.shape == seq![z.many]
        &&& typed_as(self.same, lines_of(z.rows, z.all))
        &&& same_numbers(self.same, self.given.0)
        &&& typed_as(self.wide, lines_of(z.many, z.all))
        &&& same_numbers(self.wide, self.given.1)
        &&& same_numbers(self.scale, self.given.2)
        &&& same_numbers(self.base, self.given.3)
    }

    /// The operands, as an operator has them.
    pub(crate) open spec fn operands(self) -> Seq<OperandMeaning> {
        seq![
            OperandMeaning::Rows(self.given.0),
            OperandMeaning::Flat(self.given.1),
            OperandMeaning::Flat(self.given.2),
            OperandMeaning::Flat(self.given.3),
        ]
    }

    /// **What the calls read is what the operator is given.**
    pub(crate) proof fn lemma_reads(self, z: LevelSizes, scales: u64, types: (Ty, Ty, Ty, Ty))
        requires
            self.come_so(z, scales, types),
        ensures
            reads(
                (inputs_of(z, self.same, self.wide), self.scale, self.base),
                self.operands(),
                z,
                scales,
            ),
    {
        reveal(tensors_at);
        let xs = self.operands();
        let (x, f) = (self.given.0, self.given.1);
        let by = inputs_of(z, self.same, self.wide);
        reveal(reads);
        assert forall|w: RunStart, c: int, i: int|
            w.exact && 0 <= i < z.rows && #[trigger] all_known(xs, w, c, i) implies reads_item(
            (by, self.scale, self.base),
            tensors_of(xs, w, c, i),
            (scales, z.epsilon()),
            z.many,
            OneLine { w, c, a: i },
        ) by {
            let ins = tensors_of(xs, w, c, i);
            let at = OneLine { w, c, a: i };
            reveal(typed_as);
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(xs[0], w, c, i) is Some && tensor_of(xs[1], w, c, i) is Some
                && tensor_of(xs[2], w, c, i) is Some && tensor_of(xs[3], w, c, i) is Some);
            let (t, m) = (ins[0][0], ins[1][0]);
            assert(t == row_of(x(w), c, i) && m == flat_of(f(w), c));
            assert(t.len() == z.all) by {
                reveal(row_of);
            }
            assert forall|k: int| 0 <= k < z.all implies #[trigger] cell((self.same)(w), c, i, k)
                == HloNum::Real(t[k]) by {
                reveal(is_row);
                reveal(row_of);
                reveal(same_numbers);
                assert(is_known(x(w).ty.element, cell(x(w), c, i, k)));
            }
            lemma_gains_given(self.given.2, self.scale, scales, w, c);
            lemma_gains_given(self.given.3, self.base, z.many, w, c);
            assert forall|r: int| 0 <= r < z.many implies #[trigger] cell(by(w), c, i, r)
                == HloNum::Real(mix_input(t, m, r, z.epsilon())) by {
                lemma_wide_row(z, (f, self.wide), (w, c), r);
                lemma_input(z, (self.same, self.wide), at, r, (t, m));
            }
            reveal(reads_item);
        }
    }
}

/// `n` of the numbers from `from` on, times scale `part`, plus their offsets.
pub(crate) open spec fn level_of(
    (by, scale, base): (HloMeaning, HloMeaning, HloMeaning),
    rows: u64,
    (part, from, n): (u64, u64, u64),
) -> HloMeaning {
    let to = lines_of(rows, n);
    let one = means::slice(
        sliced_from(1, 0, part),
        scale,
        Ty { element: Element::F32, shape: seq![1u64] },
    );
    let one = means::reshape(one, Ty { element: Element::F32, shape: Seq::empty() });
    let scaled = means::binary(
        BinaryOperation::Multiply,
        means::slice(sliced_from(2, 1, from), by, to),
        means::broadcast(Seq::empty(), one, to),
        to,
    );
    let offsets = means::slice(
        sliced_from(1, 0, from),
        base,
        Ty { element: Element::F32, shape: seq![n] },
    );
    means::binary(BinaryOperation::Add, scaled, means::broadcast(seq![1usize], offsets, to), to)
}

/// **Number `e` of them**, from the item's tensors.
pub(crate) proof fn lemma_level(
    v: (HloMeaning, HloMeaning, HloMeaning),
    ins: Seq<Seq<Tensor>>,
    (scales, epsilon): (u64, real),
    (rows, many): (u64, u64),
    at: OneLine,
    (part, from, n): (u64, u64, u64),
    e: int,
)
    requires
        at.w.exact && reads_item(v, ins, (scales, epsilon), many, at),
        part < scales && 0 <= e < n && from + n <= many,
    ensures
        cell(level_of(v, rows, (part, from, n))(at.w), at.c, at.a, e) == HloNum::Real(
            mix_input(ins[0][0], ins[1][0], from + e, epsilon) * ins[2][0][part as int]
                + ins[3][0][from + e],
        ),
{
    let (by, scale, base) = v;
    let to = lines_of(rows, n);
    let i = seq![at.a, e];
    let none = Seq::<usize>::empty();
    reveal(reads_item);
    assert(cell(by(at.w), at.c, at.a, from + e) == HloNum::Real(
        mix_input(ins[0][0], ins[1][0], from + e, epsilon),
    ));
    let row = RowPlace { w: at.w, c: at.c, i: at.a, p: at.a };
    lemma_columns(means::slice(sliced_from(2, 1, from), by, to), by, to, from, row, e);
    // The scale, as a value of no dimension.
    let there = Seq::new(none.len(), |d: int| i[none[d] as int]);
    let from_scale = sliced_from(1, 0, part);
    assert(there =~= Seq::<int>::empty());
    assert(flat(Seq::<u64>::empty(), there) == 0);
    lemma_one_place(1, 0);
    assert(from_scale =~= seq![part]);
    assert(Seq::new(seq![0int].len(), |d: int| seq![0int][d] + from_scale[d]) =~= seq![
        part as int,
    ]);
    assert((scale(at.w).at)(at.c, seq![part as int]) == HloNum::Real(ins[2][0][part as int]));
    // The offset.
    let from_base = sliced_from(1, 0, from);
    assert(Seq::new(1, |d: int| i[seq![1usize][d] as int]) =~= seq![e]);
    assert(from_base =~= seq![from]);
    assert(Seq::new(seq![e].len(), |d: int| seq![e][d] + from_base[d]) =~= seq![from + e]);
    assert((base(at.w).at)(at.c, seq![from + e]) == HloNum::Real(ins[3][0][from + e]));
    reveal(two);
    reveal(two_reals);
}

/// The sigmoid of each number, plus an epsilon.
pub(crate) open spec fn opened(open: HloMeaning, (over, under): (i64, u64), to: Ty) -> HloMeaning {
    means::binary(BinaryOperation::Add, open, means::constant(Number::Ratio(over, under), to), to)
}

/// One of them, where the sigmoid is of the number `a`.
pub(crate) proof fn lemma_opened(
    (open, level): (HloMeaning, HloMeaning),
    by: (i64, u64),
    to: Ty,
    at: OneLine,
    (e, a): (int, real),
)
    requires
        at.w.exact && by.1 > 0 && float_format(to.element) && is_sigmoid(open, level),
        cell(level(at.w), at.c, at.a, e) == HloNum::Real(a),
    ensures
        cell(open(at.w), at.c, at.a, e) == HloNum::Real(sigmoid(a)),
        cell(opened(open, by, to)(at.w), at.c, at.a, e) == HloNum::Real(
            sigmoid(a) + by.0 as real / by.1 as real,
        ),
{
    reveal(is_sigmoid);
    reveal(number);
    reveal(two);
    reveal(two_reals);
}

/// **The weights of the copies behind the last layer are the operator's value**: `v` is what was
/// read, `open` the sigmoid of the numbers, `by` the second epsilon.
pub(crate) proof fn lemma_hyper_last(
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    z: LevelSizes,
    v: (HloMeaning, HloMeaning, HloMeaning),
    (open, out): (HloMeaning, HloMeaning),
    by: (i64, u64),
    to: Ty,
)
    requires
        words.len() == 7 && words[0] == z.many && words[0] * words[1] == z.all,
        words[2] == z.over && words[3] == z.under && words[4] == by.0 && words[5] == by.1,
        by.1 > 0 && reads(v, xs, z, 1),
        is_sigmoid(open, level_of(v, z.rows, (0, 0, z.many))),
        typed_as(out, to) && float_format(to.element) && to.shape == seq![z.rows, z.many],
        same_numbers(out, opened(open, by, lines_of(z.rows, z.many))),
    ensures
        lowers::<ShapedOp<HyperLast>>(words, z.rows as int, xs, out),
{
    let level = level_of(v, z.rows, (0, 0, z.many));
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < z.rows implies #[trigger] lowers_at::<
        ShapedOp<HyperLast>,
    >(words, xs, out, w, c, i) by {
        reveal(lowers_at);
        let ins = tensors_of(xs, w, c, i);
        if all_known(xs, w, c, i) && ShapedOp::<HyperLast>::exact(words, ins) is Some {
            let want = ShapedOp::<HyperLast>::exact(words, ins)->0;
            let at = OneLine { w, c, a: i };
            lemma_has_shapes::<HyperLast>(words, ins);
            assert(reads_item(v, ins, (1, z.epsilon()), z.many, at)) by {
                reveal(reads);
            }
            assert(out(w).ty == to) by {
                reveal(typed_as);
            }
            assert(z.epsilon() == words[2] as real / words[3] as real);
            assert(by.0 as real / by.1 as real == words[4] as real / words[5] as real);
            assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell(out(w), c, i, e)
                == HloNum::Real(want[e]) by {
                let (t, m) = (ins[0][0], ins[1][0]);
                lemma_level(v, ins, (1, z.epsilon()), (z.rows, z.many), at, (0, 0, z.many), e);
                let a = mix_input(t, m, e, z.epsilon()) * ins[2][0][0] + ins[3][0][e];
                lemma_opened((open, level), by, lines_of(z.rows, z.many), at, (e, a));
                reveal(same_numbers);
            }
            lemma_row_is(out(w), c, i, want);
        }
    }
}

} // verus!
