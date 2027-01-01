//! **The whole of a routed sum** (`routes`): on every chip each row's value is what the contract's
//! nodes make of it, the parts of all chips added up and then weighed.
//!
//! All counts are the words'. The matrices are numbers of any float format. Where a model has them
//! as codes of 4 or 8 bits that a scale makes numbers of, this holds of the numbers so made; what
//! the codes lost against the model's own numbers is to be said beside it, and is not in here.
#[cfg(verus_keep_ghost)]
use super::contract::{in_reals, lemma_part_at, lemma_weighed_at, part_of, parts_by_chip, weighed};
#[cfg(verus_keep_ghost)]
use super::contract::RoutedWords;
#[cfg(verus_keep_ghost)]
use super::program::{int_of, ints_of, sums_experts};
use super::program::{ExpertTypes, ExpertValues};
#[cfg(verus_keep_ghost)]
use super::ExpertRow;
use super::ExpertMatrixSizes;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::*,
    experts::program::matrices,
    joins::{lemma_summed, summed},
    norm::OneLine,
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_ext, sum_range};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_digits;
use vstd::prelude::*;

verus! {

/// A row's numbers with the first `z.experts` matrices alone: the nodes read no more of the arrays.
pub(crate) open spec fn first_experts(z: RoutedWords, t: ExpertRow) -> ExpertRow {
    ExpertRow {
        gate_up: t.gate_up.subrange(0, (z.experts * (z.half() * 2)) as int),
        down: t.down.subrange(0, (z.experts * z.half()) as int),
        ..t
    }
}

/// **What the nodes of chip `p` make of row `r`**, of the row, the experts' numbers and the two
/// arrays that this chip has.
pub(crate) open spec fn chip_part(
    z: RoutedWords,
    of: ExpertValues,
    w: RunStart,
    p: int,
    r: int,
) -> Option<Tensor> {
    let t = first_experts(z, of.row(w, p, r));
    part_of(z, t.x, row_of((of.ids)(w), p, r), t.gate_up, t.down)
}

/// Every chip knows what its part of row `r` is of, its nodes have a value, and its weights of the
/// row are those that chip `c` has.
#[verifier::opaque]
pub(crate) open spec fn all_parts(
    z: RoutedWords,
    of: ExpertValues,
    w: RunStart,
    c: int,
    r: int,
) -> bool {
    forall|p: int|
        0 <= p < w.chips ==> #[trigger] of.known(w, p, r) && chip_part(z, of, w, p, r) is Some
            && row_of((of.weights)(w), p, r) == row_of((of.weights)(w), c, r)
}

/// Row `r` of `out` on chip `c` is the chips' parts, added up and weighed.
#[verifier::opaque]
pub(crate) open spec fn routes_at(
    z: RoutedWords,
    of: ExpertValues,
    out: HloMeaning,
    w: RunStart,
    c: int,
    r: int,
) -> bool {
    all_parts(z, of, w, c, r) ==> match weighed(
        z,
        row_of((of.weights)(w), c, r),
        Seq::new(w.chips, |p: int| chip_part(z, of, w, p, r)->0),
    ) {
        Some(t) => is_row(out(w), c, r) && row_of(out(w), c, r) == t,
        None => true,
    }
}

/// **`out` is the routed sum with these words**, of the values `of`, for each of `rows` rows on
/// each of `chips` chips. That all chips have a row's weights to the bit is a condition, which the
/// unit has to show: the program weighs on each chip, and the contract once, behind the sum.
#[verifier::opaque]
pub(crate) open spec fn routes(
    z: RoutedWords,
    chips: int,
    rows: int,
    of: ExpertValues,
    out: HloMeaning,
) -> bool {
    forall|w: RunStart, c: int, r: int|
        w.exact && w.chips == chips && 0 <= c < chips && 0 <= r < rows ==> #[trigger] routes_at(
            z,
            of,
            out,
            w,
            c,
            r,
        )
}

/// The words speak of arrays of these sizes: as many experts, or fewer.
pub(crate) open spec fn words_fit(z: RoutedWords, s: ExpertMatrixSizes, chosen: u64) -> bool {
    z.experts <= s.count && z.chosen == chosen && z.width == s.width && z.inner == s.inner
}

/// The first experts' matrices are inside the arrays, and give the same result.
proof fn lemma_first_result(z: RoutedWords, s: ExpertMatrixSizes, t: ExpertRow, e: int, d: int)
    requires
        z.width == s.width && z.inner == s.inner,
        z.experts * (z.half() * 2) <= t.gate_up.len(),
        z.experts * z.half() <= t.down.len(),
        0 <= e < z.experts,
        0 <= d < s.width,
    ensures
        first_experts(z, t).result(s, e, d) == t.result(s, e, d),
{
    let cut = first_experts(z, t);
    let (n, i, m) = (z.experts, z.inner, z.width);
    lemma_mul_is_commutative((i * m) as int, 2);
    lemma_mul_is_associative(2, i as int, m as int);
    lemma_mul_is_associative(n as int, (2 * i) as int, m as int);
    lemma_mul_is_associative(n as int, m as int, i as int);
    lemma_mul_is_commutative(i as int, m as int);
    assert forall|h: int| 0 <= h < 2 * i implies #[trigger] cut.through(s, e, h) == t.through(
        s,
        e,
        h,
    ) by {
        lemma_digits(e as nat, n, h as nat, 2 * i);
        assert forall|k: int| 0 <= k < m implies cut.x[k] * #[trigger] cut.gate_up[(e * (2 * i) + h)
            * m + k] == t.x[k] * t.gate_up[(e * (2 * i) + h) * m + k] by {
            lemma_digits((e * (2 * i) + h) as nat, n * (2 * i), k as nat, m);
        }
        lemma_sum_range_ext(
            |k: int| cut.x[k] * cut.gate_up[(e * (2 * s.inner) + h) * s.width + k],
            |k: int| t.x[k] * t.gate_up[(e * (2 * s.inner) + h) * s.width + k],
            0,
            s.width as int,
        );
    }
    let own = |f: int| cut.inside(s, e, f) * cut.down[(e * s.width + d) * s.inner + f];
    let said = |f: int| t.inside(s, e, f) * t.down[(e * s.width + d) * s.inner + f];
    assert forall|f: int| 0 <= f < i implies #[trigger] own(f) == said(f) by {
        assert(cut.through(s, e, f) == t.through(s, e, f));
        assert(cut.through(s, e, s.inner + f) == t.through(s, e, s.inner + f));
        lemma_digits(e as nat, n, d as nat, m);
        lemma_digits((e * m + d) as nat, n * m, f as nat, i);
    }
    lemma_sum_range_ext(own, said, 0, s.inner as int);
}

/// The arrays have the first experts' matrices.
pub(crate) proof fn lemma_lengths(z: RoutedWords, s: ExpertMatrixSizes, chosen: u64)
    requires
        words_fit(z, s, chosen),
        2 * s.inner <= u64::MAX,
    ensures
        z.experts * (z.half() * 2) <= volume(matrices(s)),
        z.experts * z.half() <= volume(seq![s.count, s.width, s.inner]),
{
    let (n, i, m) = (s.count as int, s.inner as int, s.width as int);
    reveal_with_fuel(volume, 4);
    let (a, b) = (matrices(s), seq![s.count, s.width, s.inner]);
    assert(a.drop_last() =~= seq![s.count, (2 * s.inner) as u64]);
    assert(b.drop_last() =~= seq![s.count, s.width]);
    assert(seq![s.count, (2 * s.inner) as u64].drop_last() =~= seq![s.count]);
    assert(seq![s.count, s.width].drop_last() =~= seq![s.count]);
    assert(seq![s.count].drop_last() =~= Seq::<u64>::empty());
    assert(volume(a) == (n * (2 * i)) * m && volume(b) == (n * m) * i);
    lemma_mul_is_associative(n, 2 * i, m);
    lemma_mul_is_associative(2, i, m);
    lemma_mul_is_associative(n, m, i);
    lemma_mul_is_commutative(m, i);
    lemma_mul_is_commutative(i * m, 2);
    lemma_mul_inequality(z.experts as int, n, (z.half() * 2) as int);
    lemma_mul_inequality(z.experts as int, n, z.half() as int);
}

/// The values of the lowering that its proof speaks of, in their order.
pub ghost struct RoutedValues {
    /// Each chip's sum over its experts, rounded to the rows' format.
    pub own: HloMeaning,
    /// The sum over the chips.
    pub sum: HloMeaning,
    /// The result.
    pub out: HloMeaning,
}

/// All that the proof of the whole takes together.
pub ghost struct RoutedSteps {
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
    pub values: RoutedValues,
}

/// **A chip's part, computed in f32 and rounded once**: of the rows `x` in f32 (`same`) it is the
/// chip's sum over its experts, and so it is of the rows themselves, in whatever float format it is
/// kept.
pub(crate) proof fn lemma_part_kept(
    of: ExpertValues,
    types: ExpertTypes,
    s: ExpertMatrixSizes,
    (same, made, own): (HloMeaning, HloMeaning, HloMeaning),
    to: Ty,
)
    requires
        of.typed(types) && types.x.shape == seq![to.shape[0], s.width],
        to.element is F32 && to.shape == types.x.shape,
        typed_as(same, to) && same_numbers(same, of.x),
        typed_as(made, to) && sums_experts(made, ExpertValues { x: same, ..of }, s),
        same_numbers(own, made),
    ensures
        sums_experts(own, of, s),
{
    let wide = ExpertValues { x: same, ..of };
    reveal(sums_experts);
    assert forall|w: RunStart, c: int, r: int, d: int|
        w.exact && of.known(w, c, r) && 0 <= d < s.width implies #[trigger] cell(own(w), c, r, d)
        == HloNum::Real(of.row(w, c, r).over_experts(s, d)) by {
        let (x, y) = ((of.x)(w), same(w));
        let full = row_of(x, c, r);
        assert(x.ty == types.x && y.ty == to && made(w).ty == to) by {
            reveal(typed_as);
        }
        assert(is_row(y, c, r) && row_of(y, c, r) == full) by {
            reveal(is_row);
            reveal(row_of);
            assert forall|e: int| 0 <= e < full.len() implies #[trigger] cell(y, c, r, e)
                == HloNum::Real(full[e]) by {
                reveal(same_numbers);
                assert(is_known(x.ty.element, cell(x, c, r, e)));
            }
            lemma_row_is(y, c, r, full);
        }
        assert(wide.known(w, c, r) && wide.row(w, c, r) == of.row(w, c, r));
        assert(cell(made(w), c, r, d) == HloNum::Real(of.row(w, c, r).over_experts(s, d)));
        reveal(same_numbers);
    }
}

impl RoutedSteps {
    /// The values are what the calls made of those given, for `chips` chips. The chips' parts are
    /// added in the rows' own format, as every sum of the chips' parts is.
    pub(crate) open spec fn right(self, chips: int) -> bool {
        let (v, to) = (self.values, self.types.x);
        &&& self.types.fit(self.sizes, self.rows, self.chosen) && self.of.typed(self.types)
        &&& sums_experts(v.own, self.of, self.sizes)
        &&& typed_as(v.sum, to) && summed(v.sum, v.own, chips, to)
        &&& same_numbers(v.out, v.sum) && typed_as(v.out, to)
    }

    /// The experts' numbers as the contract takes them.
    proof fn lemma_ids(self, at: OneLine)
        requires
            self.types.fit(self.sizes, self.rows, self.chosen) && self.of.typed(self.types),
            self.of.known(at.w, at.c, at.a),
        ensures
            in_reals(self.of.row(at.w, at.c, at.a).ids) == row_of((self.of.ids)(at.w), at.c, at.a),
            self.of.row(at.w, at.c, at.a).ids.len() == self.chosen,
    {
        let (ids, c, r) = ((self.of.ids)(at.w), at.c, at.a);
        assert(ids.ty == self.types.ids) by {
            reveal(typed_as);
        }
        reveal(is_row);
        reveal(row_of);
        assert forall|j: int| 0 <= j < self.chosen implies real_of(#[trigger] cell(ids, c, r, j))
            == int_of(cell(ids, c, r, j)) as real by {
            assert(is_known(Element::I32, cell(ids, c, r, j)));
        }
        assert(in_reals(ints_of(ids, c, r)) =~= row_of(ids, c, r));
    }

    /// Where a chip's nodes have a value, each choice of the row is an expert of the arrays.
    pub(crate) proof fn lemma_choices(self, z: RoutedWords, at: OneLine)
        requires
            self.types.fit(self.sizes, self.rows, self.chosen) && self.of.typed(self.types),
            words_fit(z, self.sizes, self.chosen) && 0 < self.sizes.width,
            self.of.known(at.w, at.c, at.a),
            chip_part(z, self.of, at.w, at.c, at.a) is Some,
        ensures
            self.of.row(at.w, at.c, at.a).chosen_from(self.sizes),
    {
        let full = self.of.row(at.w, at.c, at.a);
        let t = first_experts(z, full);
        self.lemma_ids(at);
        assert forall|j: int| 0 <= j < full.ids.len() implies 0 <= #[trigger] full.ids[j]
            < self.sizes.count by {
            lemma_part_at(z, self.sizes, t, j as nat, 0);
        }
    }

    /// Chip `p`'s own sum over its experts, by the row's choices and with the first experts alone.
    proof fn lemma_own(self, z: RoutedWords, chips: int, at: OneLine, d: int)
        requires
            self.right(chips),
            words_fit(z, self.sizes, self.chosen),
            at.w.exact,
            self.of.known(at.w, at.c, at.a),
            chip_part(z, self.of, at.w, at.c, at.a) is Some,
            0 <= d < self.sizes.width,
        ensures
            ({
                let t = first_experts(z, self.of.row(at.w, at.c, at.a));
                &&& in_reals(t.ids) == row_of((self.of.ids)(at.w), at.c, at.a)
                &&& t.ids.len() == z.chosen
                &&& cell((self.values.own)(at.w), at.c, at.a, d) == HloNum::Real(
                    t.over_choices(self.sizes, d),
                )
            }),
    {
        let (w, c, r, s, of, v) = (at.w, at.c, at.a, self.sizes, self.of, self.values);
        let full = of.row(w, c, r);
        let t = first_experts(z, full);
        reveal(typed_as);
        assert((of.ids)(w).ty == self.types.ids && (of.x)(w).ty == self.types.x);
        assert(cell((v.own)(w), c, r, d) == HloNum::Real(full.over_experts(s, d))) by {
            reveal(sums_experts);
        }
        self.lemma_ids(at);
        assert forall|j: int| 0 <= j < full.ids.len() implies 0 <= #[trigger] full.ids[j]
            < z.experts by {
            lemma_part_at(z, s, t, j as nat, d as nat);
        }
        full.lemma_over_choices(s, d);
        lemma_lengths(z, s, self.chosen);
        assert(full.gate_up.len() == volume(self.types.gate_up.shape) && full.down.len() == volume(
            self.types.down.shape,
        )) by {
            reveal(flat_of);
            reveal(is_flat);
        }
        let own = |j: int| full.weights[j] * full.result(s, full.ids[j], d);
        let said = |j: int| t.weights[j] * t.result(s, t.ids[j], d);
        assert forall|j: int| 0 <= j < full.ids.len() implies #[trigger] own(j) == said(j) by {
            lemma_first_result(z, s, full, full.ids[j], d);
        }
        lemma_sum_range_ext(own, said, 0, full.ids.len() as int);
    }

    /// The row's numbers on each chip, with the first experts alone.
    pub(crate) open spec fn first(self, z: RoutedWords, at: OneLine) -> spec_fn(int) -> ExpertRow {
        |p: int| first_experts(z, self.of.row(at.w, p, at.a))
    }

    /// The row's weights, as chip `at.c` has them.
    pub(crate) open spec fn weights(self, at: OneLine) -> Tensor {
        row_of((self.of.weights)(at.w), at.c, at.a)
    }

    /// What the contract has of the row.
    pub(crate) open spec fn wanted(self, z: RoutedWords, at: OneLine) -> Option<Tensor> {
        weighed(
            z,
            self.weights(at),
            Seq::new(at.w.chips, |p: int| chip_part(z, self.of, at.w, p, at.a)->0),
        )
    }

    /// Chip `p` has its part, with the weights that all have.
    pub(crate) proof fn lemma_chip(self, z: RoutedWords, chips: int, at: OneLine, p: int, d: int)
        requires
            self.right(chips),
            words_fit(z, self.sizes, self.chosen),
            at.w.exact,
            0 <= p < at.w.chips,
            all_parts(z, self.of, at.w, at.c, at.a),
            0 <= d < self.sizes.width,
        ensures
            ({
                let t = self.first(z, at)(p);
                &&& t.ids.len() == z.chosen && t.weights == self.weights(at)
                &&& part_of(z, t.x, in_reals(t.ids), t.gate_up, t.down) == chip_part(
                    z,
                    self.of,
                    at.w,
                    p,
                    at.a,
                )
                &&& chip_part(z, self.of, at.w, p, at.a) is Some
                &&& cell((self.values.own)(at.w), p, at.a, d) == HloNum::Real(
                    t.over_choices(self.sizes, d),
                )
            }),
    {
        reveal(all_parts);
        assert(self.of.known(at.w, p, at.a));
        self.lemma_own(z, chips, OneLine { w: at.w, c: p, a: at.a }, d);
    }

    /// Number `d` of the row that the contract has, as a sum over the chips.
    pub(crate) proof fn lemma_wanted(self, z: RoutedWords, chips: int, at: OneLine, d: int)
        requires
            self.right(chips),
            words_fit(z, self.sizes, self.chosen),
            at.w.exact,
            all_parts(z, self.of, at.w, at.c, at.a),
            self.wanted(z, at) is Some,
            0 <= d < self.sizes.width,
        ensures
            self.wanted(z, at)->0.len() == self.sizes.width,
            self.wanted(z, at)->0[d] == sum_range(
                |p: int| self.first(z, at)(p).over_choices(self.sizes, d),
                0,
                at.w.chips as int,
            ),
    {
        let t = self.first(z, at);
        assert forall|p: int| #![trigger t(p)] 0 <= p < at.w.chips implies t(p).ids.len()
            == z.chosen && t(p).weights == self.weights(at) && part_of(
            z,
            t(p).x,
            in_reals(t(p).ids),
            t(p).gate_up,
            t(p).down,
        ) is Some by {
            self.lemma_chip(z, chips, at, p, d);
        }
        assert(Seq::new(at.w.chips, |p: int| chip_part(z, self.of, at.w, p, at.a)->0)
            =~= parts_by_chip(z, t, at.w.chips)) by {
            assert forall|p: int| 0 <= p < at.w.chips implies #[trigger] parts_by_chip(
                z,
                t,
                at.w.chips,
            )[p] == chip_part(z, self.of, at.w, p, at.a)->0 by {
                self.lemma_chip(z, chips, at, p, d);
            }
        }
        lemma_weighed_at(z, self.sizes, t, self.weights(at), at.w.chips, d as nat);
    }

    /// Number `d` of the row that the program has.
    proof fn lemma_number(self, z: RoutedWords, chips: int, at: OneLine, d: int)
        requires
            self.right(chips),
            words_fit(z, self.sizes, self.chosen),
            at.w.exact,
            at.w.chips == chips,
            0 <= at.c < chips,
            all_parts(z, self.of, at.w, at.c, at.a),
            self.wanted(z, at) is Some,
            0 <= d < self.sizes.width,
        ensures
            self.wanted(z, at)->0.len() == self.sizes.width,
            cell((self.values.out)(at.w), at.c, at.a, d) == HloNum::Real(self.wanted(z, at)->0[d]),
    {
        let (v, i) = (self.values, seq![at.a, d]);
        let f = |p: int| self.first(z, at)(p).over_choices(self.sizes, d);
        assert forall|p: int| 0 <= p < at.w.chips implies (#[trigger] ((v.own)(at.w).at)(p, i))
            == HloNum::Real(f(p)) by {
            self.lemma_chip(z, chips, at, p, d);
        }
        lemma_summed(v.sum, v.own, self.types.x, at.w, at.c, i, f);
        self.lemma_wanted(z, chips, at, d);
        assert((v.sum)(at.w).ty == self.types.x) by {
            reveal(typed_as);
        }
        reveal(same_numbers);
    }

    /// One row on one chip.
    proof fn lemma_row(self, z: RoutedWords, chips: int, at: OneLine)
        requires
            self.right(chips),
            words_fit(z, self.sizes, self.chosen),
            at.w.exact,
            at.w.chips == chips,
            0 <= at.c < chips,
        ensures
            routes_at(z, self.of, self.values.out, at.w, at.c, at.a),
    {
        reveal(routes_at);
        if all_parts(z, self.of, at.w, at.c, at.a) && self.wanted(z, at) is Some {
            let (want, out) = (self.wanted(z, at)->0, (self.values.out)(at.w));
            assert(out.ty == self.types.x) by {
                reveal(typed_as);
            }
            if self.sizes.width == 0 {
                reveal(coral_op_dense::experts::sum::expert_sum_exact);
                reveal(coral_math::linalg::xwsum);
            } else {
                self.lemma_number(z, chips, at, 0);
            }
            assert forall|d: int| 0 <= d < want.len() implies #[trigger] cell(out, at.c, at.a, d)
                == HloNum::Real(want[d]) by {
                self.lemma_number(z, chips, at, d);
            }
            lemma_row_is(out, at.c, at.a, want);
        }
    }

    /// **The program is the contract's nodes**, for all words that fit its arrays.
    pub(crate) proof fn lemma_routes(self, z: RoutedWords, chips: int)
        requires
            self.right(chips),
            words_fit(z, self.sizes, self.chosen),
        ensures
            routes(z, chips, self.rows as int, self.of, self.values.out),
    {
        reveal(routes);
        assert forall|w: RunStart, c: int, r: int|
            w.exact && w.chips == chips && 0 <= c < chips && 0 <= r
                < self.rows implies #[trigger] routes_at(z, self.of, self.values.out, w, c, r) by {
            self.lemma_row(z, chips, OneLine { w, c, a: r });
        }
    }
}

} // verus!
