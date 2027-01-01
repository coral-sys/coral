//! **The program's side of a routed sum**: what each step of [`crate::emit::experts::fused`] makes
//! of a row's numbers, on one chip.
#[cfg(verus_keep_ghost)]
use super::places::*;
#[cfg(verus_keep_ghost)]
use super::{given_to, share_of, ExpertRow};
use super::ExpertMatrixSizes;
#[cfg(verus_keep_ghost)]
use crate::builder::sliced_from;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Number, Order};
use crate::ir::Ty;
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::*, gated::*, indices::*, norm::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::lemma_split_digits,
    sum::{
        lemma_sum_range_blocks, lemma_sum_range_ext, lemma_sum_range_scale, lemma_sum_range_shift,
        sum_range,
    },
    vector::silu,
};
use vstd::prelude::*;

verus! {

/// The element at three places.
pub(crate) open spec fn at3(v: HloValue, c: int, i: int, j: int, k: int) -> HloNum {
    (v.at)(c, seq![i, j, k])
}

/// The integer that an element is.
pub(crate) open spec fn int_of(n: HloNum) -> int {
    match n {
        HloNum::Int(k) => k,
        _ => 0,
    }
}

/// Row `r` of an array of integers.
pub(crate) open spec fn ints_of(v: HloValue, c: int, r: int) -> Seq<int> {
    Seq::new(v.ty.shape[1] as nat, |j: int| int_of(cell(v, c, r, j)))
}

// ---------------------------------------------------------------- The gate
/// `out` is the SiLU of each number of `gate` times that of `up`.
#[verifier::opaque]
pub(crate) open spec fn is_gated(out: HloMeaning, gate: HloMeaning, up: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact && is_known(gate(w).ty.element, (gate(w).at)(c, i)) && is_known(
            up(w).ty.element,
            (up(w).at)(c, i),
        ) ==> (#[trigger] (out(w).at)(c, i)) == HloNum::Real(
            silu(real_of((gate(w).at)(c, i))) * real_of((up(w).at)(c, i)),
        )
}

/// The calls that let `up` through by `gate`, both in f32.
pub(crate) proof fn lemma_is_gated(
    given: (HloMeaning, HloMeaning),
    same: (HloMeaning, HloMeaning),
    open: HloMeaning,
    to: Ty,
)
    requires
        float_format(to.element),
        same_numbers(same.0, given.0) && same_numbers(same.1, given.1),
        is_sigmoid(open, same.0),
    ensures
        is_gated(let_through(same.0, open, same.1, to), given.0, given.1),
{
    reveal(is_gated);
    let out = let_through(same.0, open, same.1, to);
    let (gate, up) = given;
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.exact && is_known(gate(w).ty.element, (gate(w).at)(c, i)) && is_known(
            up(w).ty.element,
            (up(w).at)(c, i),
        ) implies (#[trigger] (out(w).at)(c, i)) == HloNum::Real(
        silu(real_of((gate(w).at)(c, i))) * real_of((up(w).at)(c, i)),
    ) by {
        reveal(same_numbers);
        reveal(is_sigmoid);
        assert((same.0(w).at)(c, i) is Real && (same.1(w).at)(c, i) is Real);
        lemma_silu(real_of((gate(w).at)(c, i)));
        assert((open(w).at)(c, i) is Real);
        reveal(two);
        reveal(two_reals);
    }
}

// ---------------------------------------------------------------- The shares
/// Whether choice `j` of row `r` is expert `e`, for `shape` rows, choices and experts.
pub(crate) open spec fn is_that(ids: HloMeaning, shape: Seq<u64>) -> HloMeaning {
    let to = Ty { element: Element::I32, shape };
    means::compare(
        Order::Eq,
        means::broadcast(seq![0usize, 1usize], ids, to),
        means::iota(2, to),
        Ty { element: Element::Bool, shape },
    )
}

/// `x` where `on` is true, else 0.
pub(crate) open spec fn else_zero(on: HloMeaning, x: HloMeaning, to: Ty) -> HloMeaning {
    means::select(on, x, means::constant(Number::Int(0), to), to)
}

/// `out` is what each row gives to each of `count` experts.
#[verifier::opaque]
pub(crate) open spec fn is_shares(
    out: HloMeaning,
    ids: HloMeaning,
    weights: HloMeaning,
    count: u64,
) -> bool {
    forall|w: RunStart, c: int, r: int, e: int|
        w.exact && is_row(ids(w), c, r) && is_row(weights(w), c, r) && 0 <= e < count
            ==> #[trigger] cell(out(w), c, r, e) == HloNum::Real(
            share_of(ints_of(ids(w), c, r), row_of(weights(w), c, r), e),
        )
}

/// The calls that add up a row's weights by the expert.
pub(crate) proof fn lemma_shares(
    ids: HloMeaning,
    weights: HloMeaning,
    rows: u64,
    chosen: u64,
    count: u64,
)
    requires
        count <= i32::MAX,
        typed_as(ids, Ty { element: Element::I32, shape: seq![rows, chosen] }),
        typed_as(weights, Ty { element: Element::F32, shape: seq![rows, chosen] }),
    ensures
        ({
            let shape = seq![rows, chosen, count];
            let to = Ty { element: Element::F32, shape };
            is_shares(
                means::reduce(
                    Fold::Add,
                    seq![1usize],
                    else_zero(
                        is_that(ids, shape),
                        means::broadcast(seq![0usize, 1usize], weights, to),
                        to,
                    ),
                    Ty { element: Element::F32, shape: seq![rows, count] },
                ),
                ids,
                weights,
                count,
            )
        }),
{
    let (shape, dims) = (seq![rows, chosen, count], seq![1usize]);
    let to = Ty { element: Element::F32, shape };
    let of = Ty { element: Element::F32, shape: seq![rows, count] };
    let each = else_zero(
        is_that(ids, shape),
        means::broadcast(seq![0usize, 1usize], weights, to),
        to,
    );
    let out = means::reduce(Fold::Add, dims, each, of);
    reveal(is_shares);
    reveal(typed_as);
    assert forall|w: RunStart, c: int, r: int, e: int|
        w.exact && is_row(ids(w), c, r) && is_row(weights(w), c, r) && 0 <= e
            < count implies #[trigger] cell(out(w), c, r, e) == HloNum::Real(
        share_of(ints_of(ids(w), c, r), row_of(weights(w), c, r), e),
    ) by {
        let (v, n, p) = (each(w), ints_of(ids(w), c, r), row_of(weights(w), c, r));
        let g = |k: int|
            (v.at)(
                c,
                woven(v.ty.shape.len(), dims, unflat(lengths(v.ty.shape, dims), k), seq![r, e]),
            );
        let f = |j: int| given_to(n, p, j, e);
        assert(v.ty == to) by {
            reveal(select);
        }
        assert(p.len() == chosen) by {
            reveal(row_of);
        }
        assert(lengths(shape, dims) =~= seq![chosen]);
        lemma_length_of_line(rows, chosen);
        assert forall|j: int| 0 <= j < chosen implies #[trigger] g(j) == HloNum::Real(f(j)) by {
            let i = seq![r, j, e];
            lemma_one_place(chosen, j);
            lemma_middle_of_three(r, e, j);
            assert(Seq::new(2, |d: int| i[seq![0usize, 1usize][d] as int]) =~= seq![r, j]);
            assert(cell(ids(w), c, r, j) == HloNum::Int(n[j]) && cell(weights(w), c, r, j)
                == HloNum::Real(p[j])) by {
                reveal(is_row);
                reveal(row_of);
                assert(is_known(Element::I32, cell(ids(w), c, r, j)));
                assert(is_known(Element::F32, cell(weights(w), c, r, j)));
            }
            reveal(converted);
            reveal(compared);
            reveal(select);
            reveal(number);
        }
        lemma_folded_sum(Element::F32, g, f, chosen as int);
        reveal(reduce);
    }
}

// ---------------------------------------------------------------- What the sum takes
/// The values that the sum over the experts is of.
pub ghost struct ExpertValues {
    /// The rows.
    pub x: HloMeaning,
    /// The numbers of each row's experts.
    pub ids: HloMeaning,
    /// Their weights.
    pub weights: HloMeaning,
    /// Of each expert its gate matrix, then its up matrix.
    pub gate_up: HloMeaning,
    /// Of each expert its down matrix.
    pub down: HloMeaning,
}

/// The types that they have.
pub ghost struct ExpertTypes {
    /// The rows'.
    pub x: Ty,
    /// The numbers'.
    pub ids: Ty,
    /// The weights'.
    pub weights: Ty,
    /// The first two matrices'.
    pub gate_up: Ty,
    /// The down matrices'.
    pub down: Ty,
}

/// The shape of the first two matrices, as the product takes them.
pub(crate) open spec fn matrices(s: ExpertMatrixSizes) -> Seq<u64> {
    seq![s.count, (2 * s.inner) as u64, s.width]
}

impl ExpertTypes {
    /// The types fit the sizes, for `rows` rows that each take `chosen` experts.
    pub(crate) open spec fn fit(self, s: ExpertMatrixSizes, rows: u64, chosen: u64) -> bool {
        &&& 2 * s.inner <= u64::MAX && s.count <= i32::MAX
        &&& float_format(self.x.element) && self.x.shape == seq![rows, s.width]
        &&& self.ids == (Ty { element: Element::I32, shape: seq![rows, chosen] })
        &&& self.weights == (Ty { element: Element::F32, shape: seq![rows, chosen] })
        &&& float_format(self.gate_up.element) && volume(self.gate_up.shape) == volume(matrices(s))
        &&& float_format(self.down.element) && self.down.shape == seq![s.count, s.width, s.inner]
    }
}

impl ExpertTypes {
    /// The sizes that the down matrices have.
    pub(crate) open spec fn sizes(self) -> ExpertMatrixSizes {
        ExpertMatrixSizes {
            count: self.down.shape[0],
            width: self.down.shape[1],
            inner: self.down.shape[2],
        }
    }

    /// The types fit each other.
    pub(crate) open spec fn agree(self) -> bool {
        self.x.shape.len() == 2 && self.ids.shape.len() == 2 && self.fit(
            self.sizes(),
            self.x.shape[0],
            self.ids.shape[1],
        )
    }
}

impl ExpertValues {
    /// They have these types.
    pub(crate) open spec fn typed(self, t: ExpertTypes) -> bool {
        &&& typed_as(self.x, t.x) && typed_as(self.ids, t.ids) && typed_as(self.weights, t.weights)
        &&& typed_as(self.gate_up, t.gate_up) && typed_as(self.down, t.down)
    }

    /// All that row `r` needs is known on chip `c`.
    pub(crate) open spec fn known(self, w: RunStart, c: int, r: int) -> bool {
        &&& is_row((self.x)(w), c, r) && is_row((self.ids)(w), c, r) && is_row(
            (self.weights)(w),
            c,
            r,
        )
        &&& is_flat((self.gate_up)(w), c) && is_flat((self.down)(w), c)
    }

    /// Its numbers.
    pub(crate) open spec fn row(self, w: RunStart, c: int, r: int) -> ExpertRow {
        ExpertRow {
            x: row_of((self.x)(w), c, r),
            ids: ints_of((self.ids)(w), c, r),
            weights: row_of((self.weights)(w), c, r),
            gate_up: flat_of((self.gate_up)(w), c),
            down: flat_of((self.down)(w), c),
        }
    }
}

/// **`out` is each chip's sum over all its experts**, for every row that is known there.
#[verifier::opaque]
pub(crate) open spec fn sums_experts(
    out: HloMeaning,
    of: ExpertValues,
    s: ExpertMatrixSizes,
) -> bool {
    forall|w: RunStart, c: int, r: int, d: int|
        w.exact && of.known(w, c, r) && 0 <= d < s.width ==> #[trigger] cell(out(w), c, r, d)
            == HloNum::Real(of.row(w, c, r).over_experts(s, d))
}

// ---------------------------------------------------------------- The steps
/// The numbers inside the experts, `inside`, each times what the row gives to its expert; 0 where
/// that is 0.
pub(crate) open spec fn masked(inside: HloMeaning, share: HloMeaning, to: Ty) -> HloMeaning {
    let each = means::broadcast(seq![0usize, 1usize], share, to);
    let zero = means::constant(Number::Int(0), to);
    let taken = means::compare(
        Order::Ne,
        each,
        zero,
        Ty { element: Element::Bool, shape: to.shape },
    );
    means::select(taken, means::binary(BinaryOperation::Multiply, inside, each, to), zero, to)
}

/// One number of it.
proof fn lemma_masked(
    inside: HloMeaning,
    share: HloMeaning,
    to: Ty,
    at: OneLine,
    i: (int, int),
    n: (real, real),
)
    requires
        at.w.exact,
        float_format(to.element),
        at3(inside(at.w), at.c, at.a, i.0, i.1) == HloNum::Real(n.0),
        cell(share(at.w), at.c, at.a, i.0) == HloNum::Real(n.1),
    ensures
        masked(inside, share, to)(at.w).ty == to,
        at3(masked(inside, share, to)(at.w), at.c, at.a, i.0, i.1) == HloNum::Real(n.0 * n.1),
{
    let place = seq![at.a, i.0, i.1];
    let dims = seq![0usize, 1usize];
    assert(Seq::new(dims.len(), |d: int| place[dims[d] as int]) =~= seq![at.a, i.0]);
    if n.1 == 0real {
        assert(n.0 * n.1 == n.0 * 0real);
    }
    reveal(select);
    reveal(compared);
    reveal(number);
    reveal(two);
    reveal(two_reals);
}

/// The values of the lowering that its proof speaks of, in their order.
pub ghost struct SumValues {
    /// The gate and up matrices, as the product takes them.
    pub gate_up: HloMeaning,
    /// What each row gives to each expert.
    pub share: HloMeaning,
    /// The rows in the matrices' format.
    pub x: HloMeaning,
    /// The rows through the gate and the up matrices, in f32.
    pub both: HloMeaning,
    /// The same as it is stored.
    pub both_stored: HloMeaning,
    /// The part that the gate matrices made.
    pub gate: HloMeaning,
    /// The part that the up matrices made.
    pub up: HloMeaning,
    /// The numbers inside the experts.
    pub inside: HloMeaning,
    /// The same, weighed, in the down matrices' format.
    pub weighed: HloMeaning,
    /// The products back, added up.
    pub made: HloMeaning,
    /// The result.
    pub out: HloMeaning,
}

impl SumValues {
    /// How each value comes from those before it.
    pub(crate) open spec fn come_so(
        self,
        of: ExpertValues,
        t: ExpertTypes,
        s: ExpertMatrixSizes,
        rows: u64,
    ) -> bool {
        let none = Seq::<usize>::empty();
        let blocks = seq![rows, s.count, s.inner];
        let half = Ty { element: t.x.element, shape: blocks };
        let twice = seq![rows, s.count, (2 * s.inner) as u64];
        &&& regrouped(
            self.gate_up,
            of.gate_up,
            t.gate_up.shape,
            Ty { element: t.gate_up.element, shape: matrices(s) },
        )
        &&& is_shares(self.share, of.ids, of.weights, s.count)
        &&& same_numbers(self.x, of.x) && typed_as(
            self.x,
            Ty { element: t.gate_up.element, shape: t.x.shape },
        )
        &&& self.both == means::dot(
            (none, none),
            (seq![1usize], seq![2usize]),
            self.x,
            self.gate_up,
            Ty { element: Element::F32, shape: twice },
        )
        &&& same_numbers(self.both_stored, self.both) && typed_as(
            self.both_stored,
            Ty { element: t.x.element, shape: twice },
        )
        &&& self.gate == means::slice(sliced_from(3, 2, 0), self.both_stored, half)
        &&& self.up == means::slice(sliced_from(3, 2, s.inner), self.both_stored, half)
        &&& is_gated(self.inside, self.gate, self.up)
        &&& same_numbers(
            self.weighed,
            masked(self.inside, self.share, Ty { element: Element::F32, shape: blocks }),
        ) && typed_as(self.weighed, Ty { element: t.down.element, shape: blocks })
        &&& self.made == means::dot(
            (none, none),
            (seq![1usize, 2usize], seq![0usize, 2usize]),
            self.weighed,
            of.down,
            Ty { element: Element::F32, shape: seq![rows, s.width] },
        )
        &&& same_numbers(self.out, self.made)
    }
}

/// What a product of `[R, X, F]` with `[X, D, F]` over `X` and `F` multiplies at place `k` of the
/// two, for row `at.a` and column `d`.
pub(crate) open spec fn back_term(
    of: (HloMeaning, HloMeaning),
    sizes: (u64, u64),
    at: OneLine,
    d: int,
    k: int,
) -> HloNum {
    let place = unflat(seq![sizes.0, sizes.1], k);
    two(
        BinaryOperation::Multiply,
        Element::F32,
        (of.0(at.w).at)(at.c, woven(3, seq![1usize, 2usize], place, seq![at.a])),
        (of.1(at.w).at)(at.c, woven(3, seq![0usize, 2usize], place, seq![d])),
    )
}

/// That product is the sum of what it multiplies.
proof fn lemma_dot_back(
    of: (HloMeaning, HloMeaning),
    to: Ty,
    sizes: (u64, u64),
    at: OneLine,
    d: int,
    f: spec_fn(int) -> real,
)
    requires
        at.w.exact,
        to.element is F32,
        of.0(at.w).ty.shape.len() == 3 && of.1(at.w).ty.shape.len() == 3,
        of.0(at.w).ty.shape[1] == sizes.0 && of.0(at.w).ty.shape[2] == sizes.1,
        forall|k: int|
            0 <= k < sizes.0 * sizes.1 ==> #[trigger] back_term(of, sizes, at, d, k)
                == HloNum::Real(f(k)),
    ensures
        cell(
            means::dot(
                (Seq::empty(), Seq::empty()),
                (seq![1usize, 2usize], seq![0usize, 2usize]),
                of.0,
                of.1,
                to,
            )(at.w),
            at.c,
            at.a,
            d,
        ) == HloNum::Real(sum_range(f, 0, sizes.0 * sizes.1)),
{
    let (c, r, vx, vy) = (at.c, at.a, of.0(at.w), of.1(at.w));
    let i = seq![r, d];
    let none = Seq::<usize>::empty();
    let (dx, dy) = (none + seq![1usize, 2usize], none + seq![0usize, 2usize]);
    let lens = lengths(vx.ty.shape, seq![1usize, 2usize]);
    let (rx, ry) = (vx.ty.shape.len(), vy.ty.shape.len());
    let n = none.len() as int;
    let left = n + left_of(rx, dx).len();
    let g = |k: int|
        two(
            BinaryOperation::Multiply,
            Element::F32,
            (vx.at)(c, woven(rx, dx, i.take(n) + unflat(lens, k), i.subrange(n, left))),
            (vy.at)(c, woven(ry, dy, i.take(n) + unflat(lens, k), i.skip(left))),
        );
    assert(dx =~= seq![1usize, 2usize] && dy =~= seq![0usize, 2usize]);
    assert(lens =~= seq![sizes.0, sizes.1]);
    lemma_sizes(sizes.0, sizes.1);
    lemma_last_two_of_three(r, 0, 0);
    assert(left == 1);
    assert(i.subrange(n, left) =~= seq![r] && i.skip(left) =~= seq![d]);
    assert forall|k: int| 0 <= k < sizes.0 * sizes.1 implies #[trigger] g(k) == HloNum::Real(
        f(k),
    ) by {
        assert(i.take(n) + unflat(lens, k) =~= unflat(lens, k));
        assert(g(k) == back_term(of, sizes, at, d, k));
    }
    lemma_folded_sum(Element::F32, g, f, sizes.0 * sizes.1);
    reveal(dot);
}

/// All that the steps' lemmas take together.
pub ghost struct SumSteps {
    /// The values given.
    pub of: ExpertValues,
    /// Their types.
    pub types: ExpertTypes,
    /// The sizes.
    pub sizes: ExpertMatrixSizes,
    /// The rows.
    pub rows: u64,
    /// How many experts a row takes.
    pub chosen: u64,
    /// The values between.
    pub values: SumValues,
}

impl SumSteps {
    /// The values are what the calls made of those given.
    pub(crate) open spec fn right(self) -> bool {
        &&& self.types.fit(self.sizes, self.rows, self.chosen) && self.of.typed(self.types)
        &&& self.values.come_so(self.of, self.types, self.sizes, self.rows)
    }

    /// Number `k` of row `h` of the matrices of expert `e`.
    proof fn lemma_matrix(self, at: OneLine, e: int, h: int, k: int)
        requires
            self.right(),
            at.w.exact,
            self.of.known(at.w, at.c, at.a),
            0 <= e < self.sizes.count,
            0 <= h < 2 * self.sizes.inner,
            0 <= k < self.sizes.width,
        ensures
            at3((self.values.gate_up)(at.w), at.c, e, h, k) == HloNum::Real(
                self.of.row(at.w, at.c, at.a).gate_up[(e * (2 * self.sizes.inner) + h)
                    * self.sizes.width + k],
            ),
    {
        let (s, given) = (self.sizes, (self.of.gate_up)(at.w));
        let n = (e * (2 * s.inner) + h) * s.width + k;
        lemma_three((s.count, (2 * s.inner) as u64, s.width), (e, h, k));
        reveal(typed_as);
        assert(given.ty == self.types.gate_up);
        reveal(is_flat);
        reveal(flat_of);
        assert(is_known(given.ty.element, (given.at)(at.c, unflat(given.ty.shape, n))));
    }

    /// Term `k` of the first product.
    proof fn lemma_through_term(self, at: OneLine, e: int, h: int, k: int)
        requires
            self.right(),
            at.w.exact,
            self.of.known(at.w, at.c, at.a),
            0 <= e < self.sizes.count,
            0 <= h < 2 * self.sizes.inner,
            0 <= k < self.sizes.width,
        ensures
            ({
                let (s, t) = (self.sizes, self.of.row(at.w, at.c, at.a));
                let place = unflat(seq![s.width], k);
                two(
                    BinaryOperation::Multiply,
                    Element::F32,
                    ((self.values.x)(at.w).at)(at.c, woven(2, seq![1usize], place, seq![at.a])),
                    ((self.values.gate_up)(at.w).at)(
                        at.c,
                        woven(3, seq![2usize], place, seq![e, h]),
                    ),
                ) == HloNum::Real(t.x[k] * t.gate_up[(e * (2 * s.inner) + h) * s.width + k])
            }),
    {
        let (s, w, c, r) = (self.sizes, at.w, at.c, at.a);
        let t = self.of.row(w, c, r);
        lemma_one_place(s.width, k);
        lemma_along(s.width, k, r);
        lemma_last_of_three(e, h, k);
        self.lemma_matrix(at, e, h, k);
        assert(cell((self.values.x)(w), c, r, k) == HloNum::Real(t.x[k])) by {
            reveal(typed_as);
            reveal(is_row);
            reveal(row_of);
            reveal(same_numbers);
            assert(is_known(self.types.x.element, cell((self.of.x)(w), c, r, k)));
        }
        reveal(two);
        reveal(two_reals);
    }

    /// The row through row `h` of the matrices of expert `e`.
    proof fn lemma_through(self, at: OneLine, e: int, h: int)
        requires
            self.right(),
            at.w.exact,
            self.of.known(at.w, at.c, at.a),
            0 <= e < self.sizes.count,
            0 <= h < 2 * self.sizes.inner,
        ensures
            at3((self.values.both_stored)(at.w), at.c, at.a, e, h) == HloNum::Real(
                self.of.row(at.w, at.c, at.a).through(self.sizes, e, h),
            ),
    {
        let (s, w, c, r) = (self.sizes, at.w, at.c, at.a);
        let t = self.of.row(w, c, r);
        let (vx, vy) = ((self.values.x)(w), (self.values.gate_up)(w));
        reveal(typed_as);
        let i = seq![r, e, h];
        let none = Seq::<usize>::empty();
        let (dx, dy) = (none + seq![1usize], none + seq![2usize]);
        let sizes = lengths(vx.ty.shape, seq![1usize]);
        let (rx, ry) = (vx.ty.shape.len(), vy.ty.shape.len());
        let n = none.len() as int;
        let left = n + left_of(rx, dx).len();
        let g = |k: int|
            two(
                BinaryOperation::Multiply,
                Element::F32,
                (vx.at)(c, woven(rx, dx, i.take(n) + unflat(sizes, k), i.subrange(n, left))),
                (vy.at)(c, woven(ry, dy, i.take(n) + unflat(sizes, k), i.skip(left))),
            );
        let f = |k: int| t.x[k] * t.gate_up[(e * (2 * s.inner) + h) * s.width + k];
        assert(dx =~= seq![1usize] && dy =~= seq![2usize]);
        assert(vx.ty.shape == seq![self.rows, s.width] && vy.ty.shape == matrices(s));
        lemma_length_of_line(self.rows, s.width);
        assert(left == 1) by {
            lemma_one_line_left(self.rows, s.width);
            assert(crate::builder::lengths_left(vx.ty.shape, dx).len() == 1);
        }
        assert(i.subrange(n, left) =~= seq![r] && i.skip(left) =~= seq![e, h]);
        assert forall|k: int| 0 <= k < s.width implies #[trigger] g(k) == HloNum::Real(f(k)) by {
            assert(i.take(n) + unflat(sizes, k) =~= unflat(seq![s.width], k));
            self.lemma_through_term(at, e, h, k);
        }
        lemma_folded_sum(Element::F32, g, f, s.width as int);
        reveal(dot);
        assert(at3((self.values.both)(w), c, r, e, h) == HloNum::Real(t.through(s, e, h)));
        reveal(same_numbers);
    }

    /// Number `f` inside expert `e`, times what the row gives to it.
    proof fn lemma_inside(self, at: OneLine, e: int, f: int)
        requires
            self.right(),
            at.w.exact,
            self.of.known(at.w, at.c, at.a),
            0 <= e < self.sizes.count,
            0 <= f < self.sizes.inner,
        ensures
            at3((self.values.weighed)(at.w), at.c, at.a, e, f) == HloNum::Real(
                self.of.row(at.w, at.c, at.a).inside(self.sizes, e, f) * self.of.row(
                    at.w,
                    at.c,
                    at.a,
                ).share(e),
            ),
    {
        let (s, w, c, r, v) = (self.sizes, at.w, at.c, at.a, self.values);
        let t = self.of.row(w, c, r);
        let i = seq![r, e, f];
        self.lemma_through(at, e, f);
        self.lemma_through(at, e, s.inner + f);
        let from = |first: u64| Seq::new(i.len(), |d: int| i[d] + sliced_from(3, 2, first)[d]);
        assert(from(0) =~= seq![r, e, f]);
        assert(from(s.inner) =~= seq![r, e, s.inner + f]);
        assert((v.gate)(w).ty.element == self.types.x.element && (v.up)(w).ty.element
            == self.types.x.element);
        assert(at3((v.gate)(w), c, r, e, f) == HloNum::Real(t.through(s, e, f)));
        assert(at3((v.up)(w), c, r, e, f) == HloNum::Real(t.through(s, e, s.inner + f)));
        assert(at3((v.inside)(w), c, r, e, f) == HloNum::Real(t.inside(s, e, f))) by {
            reveal(is_gated);
        }
        assert(cell((v.share)(w), c, r, e) == HloNum::Real(t.share(e))) by {
            reveal(is_shares);
        }
        let to = Ty { element: Element::F32, shape: seq![self.rows, s.count, s.inner] };
        lemma_masked(v.inside, v.share, to, at, (e, f), (t.inside(s, e, f), t.share(e)));
        reveal(same_numbers);
    }

    /// Number `f` of row `d` of the down matrix of expert `e`.
    proof fn lemma_down(self, at: OneLine, e: int, d: int, f: int)
        requires
            self.right(),
            at.w.exact,
            self.of.known(at.w, at.c, at.a),
            0 <= e < self.sizes.count,
            0 <= d < self.sizes.width,
            0 <= f < self.sizes.inner,
        ensures
            at3((self.of.down)(at.w), at.c, e, d, f) == HloNum::Real(
                self.of.row(at.w, at.c, at.a).down[(e * self.sizes.width + d) * self.sizes.inner
                    + f],
            ),
    {
        let (s, given) = (self.sizes, (self.of.down)(at.w));
        lemma_three((s.count, s.width, s.inner), (e, d, f));
        reveal(typed_as);
        reveal(is_flat);
        reveal(flat_of);
        assert(is_known(
            given.ty.element,
            (given.at)(at.c, unflat(given.ty.shape, (e * s.width + d) * s.inner + f)),
        ));
    }

    /// Term `k` of the last product: number `k % inner` inside expert `k / inner`.
    pub(crate) open spec fn term(self, at: OneLine, d: int, k: int) -> real {
        let (s, t) = (self.sizes, self.of.row(at.w, at.c, at.a));
        let (e, f) = (k / s.inner as int, k % s.inner as int);
        t.inside(s, e, f) * t.share(e) * t.down[(e * s.width + d) * s.inner + f]
    }

    /// It is what the last product multiplies there.
    proof fn lemma_back_term(self, at: OneLine, d: int, k: int)
        requires
            self.right(),
            at.w.exact,
            self.of.known(at.w, at.c, at.a),
            0 <= d < self.sizes.width,
            0 <= k < self.sizes.count * self.sizes.inner,
        ensures
            back_term(
                (self.values.weighed, self.of.down),
                (self.sizes.count, self.sizes.inner),
                at,
                d,
                k,
            ) == HloNum::Real(self.term(at, d, k)),
    {
        let s = self.sizes;
        lemma_split_row(s.count, s.inner, k);
        let (e, q) = (k / s.inner as int, k % s.inner as int);
        lemma_two(s.count, s.inner, e, q);
        lemma_last_two_of_three(at.a, e, q);
        lemma_outer_two_of_three(d, e, q);
        self.lemma_inside(at, e, q);
        self.lemma_down(at, e, d, q);
        reveal(two);
        reveal(two_reals);
    }

    /// The last product is the sum of its terms.
    proof fn lemma_back(self, at: OneLine, d: int)
        requires
            self.right(),
            at.w.exact,
            self.of.known(at.w, at.c, at.a),
            0 <= d < self.sizes.width,
        ensures
            cell((self.values.made)(at.w), at.c, at.a, d) == HloNum::Real(
                sum_range(|k: int| self.term(at, d, k), 0, self.sizes.count * self.sizes.inner),
            ),
    {
        let (s, of) = (self.sizes, (self.values.weighed, self.of.down));
        let f = |k: int| self.term(at, d, k);
        assert forall|k: int| 0 <= k < s.count * s.inner implies #[trigger] back_term(
            of,
            (s.count, s.inner),
            at,
            d,
            k,
        ) == HloNum::Real(f(k)) by {
            self.lemma_back_term(at, d, k);
        }
        assert(of.0(at.w).ty.shape == seq![self.rows, s.count, s.inner] && of.1(at.w).ty.shape
            == seq![s.count, s.width, s.inner]) by {
            reveal(typed_as);
        }
        lemma_dot_back(
            of,
            Ty { element: Element::F32, shape: seq![self.rows, s.width] },
            (s.count, s.inner),
            at,
            d,
            f,
        );
    }

    /// The terms by the expert: each has the row's share as its factor.
    proof fn lemma_by_expert(self, at: OneLine, d: int)
        ensures
            sum_range(|k: int| self.term(at, d, k), 0, self.sizes.count * self.sizes.inner)
                == self.of.row(at.w, at.c, at.a).over_experts(self.sizes, d),
    {
        let (s, t) = (self.sizes, self.of.row(at.w, at.c, at.a));
        let (n, m) = (s.count as nat, s.inner as nat);
        let f = |k: int| self.term(at, d, k);
        let blocks = |e: int| sum_range(f, e * m, e * m + m);
        let said = |e: int| t.share(e) * t.result(s, e, d);
        lemma_sum_range_blocks(f, n, m);
        assert forall|e: int| 0 <= e < n implies #[trigger] blocks(e) == said(e) by {
            let one = |q: int| t.inside(s, e, q) * t.down[(e * s.width + d) * s.inner + q];
            let here = |q: int| f(q + e * m);
            assert forall|q: int| 0 <= q < m implies #[trigger] here(q) == t.share(e) * one(q) by {
                lemma_split_digits(e as nat, q as nat, m);
                let (a, b, z) = (
                    t.inside(s, e, q),
                    t.share(e),
                    t.down[(e * s.width + d) * s.inner + q],
                );
                coral_math::index::lemma_real_mul_comm(a, b);
                coral_math::index::lemma_real_mul_assoc(b, a, z);
            }
            lemma_sum_range_scale(one, here, t.share(e), 0, m as int);
            lemma_sum_range_shift(f, here, e * m, 0, m as int);
        }
        lemma_sum_range_ext(blocks, said, 0, n as int);
    }

    /// **The calls make each chip's sum over its experts.**
    pub(crate) proof fn lemma_sums(self)
        requires
            self.right(),
        ensures
            sums_experts(self.values.out, self.of, self.sizes),
    {
        reveal(sums_experts);
        let (of, s, out) = (self.of, self.sizes, self.values.out);
        assert forall|w: RunStart, c: int, r: int, d: int|
            w.exact && of.known(w, c, r) && 0 <= d < s.width implies #[trigger] cell(
            out(w),
            c,
            r,
            d,
        ) == HloNum::Real(of.row(w, c, r).over_experts(s, d)) by {
            let at = OneLine { w, c, a: r };
            self.lemma_back(at, d);
            self.lemma_by_expert(at, d);
            assert((self.values.made)(w).ty.element is F32) by {
                reveal(dot);
            }
            reveal(same_numbers);
        }
    }
}

} // verus!
