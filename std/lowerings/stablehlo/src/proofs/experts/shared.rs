//! **The shared expert in the sum of the routed ones** (`routes_with`): it stands last in the two
//! arrays, and the program takes it as one choice more of every row, with the row's gate as its
//! weight. So a chip's part is its routed part plus the gate times what it has of the shared
//! expert's result, and one sum over the chips adds up both.
//!
//! That the routed half is the contract's is [`super::routed`]'s theorem, used as it is: it speaks
//! of any value that is each chip's sum over its experts, and `routed_alone` is one by its
//! definition. What is shown here is the rest: what one more choice adds (`lemma_one_more`), and
//! that a sum of two is two sums.
#[cfg(verus_keep_ghost)]
use super::contract::{weighed, RoutedWords};
#[cfg(verus_keep_ghost)]
use super::program::{int_of, ints_of, sums_experts};
use super::program::{ExpertTypes, ExpertValues};
#[cfg(verus_keep_ghost)]
use super::routed::*;
use super::routed::RoutedValues;
#[cfg(verus_keep_ghost)]
use super::{given_to, ExpertRow};
use super::ExpertMatrixSizes;
#[cfg(verus_keep_ghost)]
use crate::builder::together;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Number, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::*,
    joins::{lemma_summed, summed},
    norm::OneLine,
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::lemma_real_mul_comm,
    sum::{
        lemma_sum_range_add, lemma_sum_range_ext, lemma_sum_range_last, lemma_sum_range_scale,
        sum_range,
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One choice more
/// The row with one choice more, expert `e` of weight `g`.
pub(crate) open spec fn with_one(t: ExpertRow, e: int, g: real) -> ExpertRow {
    ExpertRow { ids: t.ids.push(e), weights: t.weights.push(g), ..t }
}

/// **One choice more adds that expert's result, times its weight.**
proof fn lemma_one_more(t: ExpertRow, s: ExpertMatrixSizes, e: int, g: real, d: int)
    requires
        t.chosen_from(s) && 0 <= e < s.count && t.weights.len() == t.ids.len(),
    ensures
        with_one(t, e, g).over_experts(s, d) == t.over_experts(s, d) + g * t.result(s, e, d),
{
    let more = with_one(t, e, g);
    let n = t.ids.len() as int;
    assert(more.chosen_from(s)) by {
        assert forall|j: int| 0 <= j < more.ids.len() implies 0 <= #[trigger] more.ids[j]
            < s.count by {
            if j < n {
                assert(more.ids[j] == t.ids[j]);
            }
        }
    }
    more.lemma_over_choices(s, d);
    t.lemma_over_choices(s, d);
    let (all, own) = (
        |j: int| more.weights[j] * more.result(s, more.ids[j], d),
        |j: int| t.weights[j] * t.result(s, t.ids[j], d),
    );
    lemma_sum_range_last(all, 0, n + 1);
    assert forall|j: int| 0 <= j < n implies #[trigger] all(j) == own(j) by {
        assert(more.weights[j] == t.weights[j] && more.ids[j] == t.ids[j]);
        lemma_same_result(more, t, s, t.ids[j], d);
    }
    lemma_sum_range_ext(all, own, 0, n);
    lemma_same_result(more, t, s, e, d);
}

/// An expert's result is of the row and the matrices alone, whatever the row's choices are.
proof fn lemma_same_result(a: ExpertRow, b: ExpertRow, s: ExpertMatrixSizes, e: int, d: int)
    requires
        a.x == b.x && a.gate_up == b.gate_up && a.down == b.down,
    ensures
        a.result(s, e, d) == b.result(s, e, d),
{
    let (one, other) = (
        |f: int| a.inside(s, e, f) * a.down[(e * s.width + d) * s.inner + f],
        |f: int| b.inside(s, e, f) * b.down[(e * s.width + d) * s.inner + f],
    );
    assert forall|f: int| 0 <= f < s.inner implies #[trigger] one(f) == other(f) by {
        assert(a.through(s, e, f) == b.through(s, e, f));
        assert(a.through(s, e, s.inner + f) == b.through(s, e, s.inner + f));
    }
    lemma_sum_range_ext(one, other, 0, s.inner as int);
}

// ---------------------------------------------------------------- What it is
/// Number `d` of what all chips have of the shared expert's result, for row `r`.
pub(crate) open spec fn shared_sum(
    of: ExpertValues,
    s: ExpertMatrixSizes,
    w: RunStart,
    r: int,
    d: int,
) -> real {
    sum_range(|p: int| of.row(w, p, r).result(s, s.count - 1, d), 0, w.chips as int)
}

/// All chips know the row's gate, and have the one that chip `c` has.
#[verifier::opaque]
pub(crate) open spec fn one_gate(gate: HloMeaning, w: RunStart, c: int, r: int) -> bool {
    forall|p: int|
        0 <= p < w.chips ==> #[trigger] is_row(gate(w), p, r) && row_of(gate(w), p, r) == row_of(
            gate(w),
            c,
            r,
        )
}

/// Row `r` of `out` on chip `c` is the routed sum plus the gate times the shared expert's result.
#[verifier::opaque]
pub(crate) open spec fn routes_with_at(
    z: RoutedWords,
    s: ExpertMatrixSizes,
    of: ExpertValues,
    gate: HloMeaning,
    out: HloMeaning,
    w: RunStart,
    (c, r): (int, int),
) -> bool {
    all_parts(z, of, w, c, r) && one_gate(gate, w, c, r) ==> match weighed(
        z,
        row_of((of.weights)(w), c, r),
        Seq::new(w.chips, |p: int| chip_part(z, of, w, p, r)->0),
    ) {
        Some(t) => is_row(out(w), c, r) && row_of(out(w), c, r) == Seq::new(
            s.width as nat,
            |d: int| t[d] + row_of(gate(w), c, r)[0] * shared_sum(of, s, w, r, d),
        ),
        None => true,
    }
}

/// **`out` is the sum over a row's experts with these words, and the last expert of the arrays
/// weighed by `gate`**, for each of `rows` rows on each of `chips` chips.
#[verifier::opaque]
pub(crate) open spec fn routes_with(
    z: RoutedWords,
    s: ExpertMatrixSizes,
    (chips, rows): (int, int),
    of: ExpertValues,
    gate: HloMeaning,
    out: HloMeaning,
) -> bool {
    forall|w: RunStart, c: int, r: int|
        w.exact && w.chips == chips && 0 <= c < chips && 0 <= r < rows
            ==> #[trigger] routes_with_at(z, s, of, gate, out, w, (c, r))
}

// ---------------------------------------------------------------- The calls
/// The type of one integer or number for each row.
pub(crate) open spec fn one_each(rows: u64, e: Element) -> Ty {
    Ty { element: e, shape: seq![rows, 1] }
}

/// The rows' experts with the last expert of the arrays behind them, and their weights with the
/// gate behind them.
pub(crate) open spec fn with_the_last(
    of: ExpertValues,
    gate: HloMeaning,
    count: u64,
    (rows, chosen): (u64, u64),
) -> ExpertValues {
    let to = |e: Element| Ty { element: e, shape: seq![rows, (chosen + 1) as u64] };
    let last = means::constant(Number::Int((count - 1) as i64), one_each(rows, Element::I32));
    ExpertValues {
        ids: means::concatenate(1, seq![of.ids, last], to(Element::I32)),
        weights: means::concatenate(1, seq![of.weights, gate], to(Element::F32)),
        ..of
    }
}

/// How long two operands are together: `n` and one for each row.
pub(crate) proof fn lemma_two_beside(a: Ty, b: Ty, rows: u64, n: u64)
    requires
        a.shape == seq![rows, n] && b.shape == seq![rows, 1u64] && n < u64::MAX,
    ensures
        together(seq![a, b], 1) == n + 1,
        a.shape.update(1, (n + 1) as u64) == seq![rows, (n + 1) as u64],
{
    let both = seq![a, b];
    reveal_with_fuel(together, 3);
    assert(both.drop_last() =~= seq![a]);
    assert(seq![a].drop_last() =~= Seq::<Ty>::empty());
    assert(a.shape.update(1, (n + 1) as u64) =~= seq![rows, (n + 1) as u64]);
}

/// All that the proof takes together.
pub ghost struct GatedSteps {
    /// The values given, without the gate.
    pub of: ExpertValues,
    /// Their types.
    pub types: ExpertTypes,
    /// The gate of each row.
    pub gate: HloMeaning,
    /// The sizes of the matrices.
    pub sizes: ExpertMatrixSizes,
    /// The rows.
    pub rows: u64,
    /// How many experts a row takes, without the shared one.
    pub chosen: u64,
    /// The values between: each chip's part, the sum, the result.
    pub values: RoutedValues,
}

impl GatedSteps {
    /// The values that the program's sum is of.
    pub(crate) open spec fn more(self) -> ExpertValues {
        with_the_last(self.of, self.gate, self.sizes.count, (self.rows, self.chosen))
    }

    /// The values are what the calls made of those given, for `chips` chips.
    pub(crate) open spec fn right(self, chips: int) -> bool {
        let (v, to) = (self.values, self.types.x);
        &&& self.types.fit(self.sizes, self.rows, self.chosen) && self.of.typed(self.types)
        &&& typed_as(self.gate, one_each(self.rows, Element::F32))
        &&& 1 <= self.sizes.count && self.chosen < u64::MAX
        &&& sums_experts(v.own, self.more(), self.sizes)
        &&& typed_as(v.sum, to) && summed(v.sum, v.own, chips, to)
        &&& same_numbers(v.out, v.sum) && typed_as(v.out, to)
    }

    /// **The routed half alone**: on each chip what the theorem of the routed sum takes.
    pub(crate) open spec fn routed_alone(self) -> HloMeaning {
        |w: RunStart|
            HloValue {
                ty: self.types.x,
                at: |c: int, i: HloIndex|
                    HloNum::Real(self.of.row(w, c, i[0]).over_experts(self.sizes, i[1])),
            }
    }

    /// That summed over the chips.
    pub(crate) open spec fn routed_whole(self, chips: int) -> HloMeaning {
        if chips == 1 {
            self.routed_alone()
        } else {
            means::all_reduce(chips, self.routed_alone(), self.types.x)
        }
    }

    /// The routed half is the contract's routed sum.
    proof fn lemma_routed_half(self, z: RoutedWords, chips: int)
        requires
            self.right(chips) && words_fit(z, self.sizes, self.chosen),
        ensures
            routes(z, chips, self.rows as int, self.of, self.routed_whole(chips)),
    {
        let whole = self.routed_whole(chips);
        let steps = RoutedSteps {
            of: self.of,
            types: self.types,
            sizes: self.sizes,
            rows: self.rows,
            chosen: self.chosen,
            values: RoutedValues { own: self.routed_alone(), sum: whole, out: whole },
        };
        assert(sums_experts(self.routed_alone(), self.of, self.sizes)) by {
            reveal(sums_experts);
        }
        assert(typed_as(whole, self.types.x)) by {
            reveal(typed_as);
            reveal(all_reduce);
        }
        lemma_same(whole, self.types.x);
        steps.lemma_routes(z, chips);
    }

    /// The row of the program's sum is the row with one choice more.
    proof fn lemma_more(self, chips: int, at: OneLine)
        requires
            self.right(chips) && at.w.exact,
            self.of.known(at.w, at.c, at.a),
            is_row((self.gate)(at.w), at.c, at.a),
        ensures
            self.more().known(at.w, at.c, at.a),
            self.more().row(at.w, at.c, at.a) == with_one(
                self.of.row(at.w, at.c, at.a),
                self.sizes.count - 1,
                row_of((self.gate)(at.w), at.c, at.a)[0],
            ),
            self.of.row(at.w, at.c, at.a).ids.len() == self.chosen,
            self.of.row(at.w, at.c, at.a).weights.len() == self.chosen,
    {
        let (w, c, r, n) = (at.w, at.c, at.a, self.chosen as int);
        let (of, more, last) = (self.of, self.more(), self.sizes.count - 1);
        let gate = (self.gate)(w);
        assert((of.ids)(w).ty == self.types.ids && (of.weights)(w).ty == self.types.weights
            && gate.ty == one_each(self.rows, Element::F32)) by {
            reveal(typed_as);
        }
        reveal(is_row);
        reveal(row_of);
        reveal(number);
        reveal_with_fuel(behind, 3);
        let end = means::constant(
            Number::Int((self.sizes.count - 1) as i64),
            one_each(self.rows, Element::I32),
        );
        assert(means::all_in(seq![of.ids, end], w) =~= seq![(of.ids)(w), end(w)]);
        assert(means::all_in(seq![of.weights, self.gate], w) =~= seq![(of.weights)(w), gate]);
        assert(seq![(of.ids)(w), end(w)].drop_first() =~= seq![end(w)]);
        assert(seq![(of.weights)(w), gate].drop_first() =~= seq![gate]);
        assert(cell(end(w), c, r, 0) == HloNum::Int(last));
        assert forall|j: int| 0 <= j <= n implies #[trigger] cell((more.ids)(w), c, r, j) == if j
            < n {
            cell((of.ids)(w), c, r, j)
        } else {
            HloNum::Int(last)
        } by {
            assert(seq![r, j].update(1, j - n) =~= seq![r, j - n]);
        }
        assert forall|j: int| 0 <= j <= n implies #[trigger] cell((more.weights)(w), c, r, j)
            == if j < n {
            cell((of.weights)(w), c, r, j)
        } else {
            cell(gate, c, r, 0)
        } by {
            assert(seq![r, j].update(1, j - n) =~= seq![r, j - n]);
        }
        assert forall|j: int| 0 <= j < n implies is_known(
            Element::I32,
            #[trigger] cell((of.ids)(w), c, r, j),
        ) by {}
        assert forall|j: int| 0 <= j < n implies is_known(
            Element::F32,
            #[trigger] cell((of.weights)(w), c, r, j),
        ) by {}
        assert(is_known(Element::F32, cell(gate, c, r, 0)));
        assert((more.ids)(w).ty.shape[1] == n + 1 && (more.weights)(w).ty.shape[1] == n + 1);
        assert(is_row((more.ids)(w), c, r));
        assert(is_row((more.weights)(w), c, r));
        assert(ints_of((more.ids)(w), c, r) =~= ints_of((of.ids)(w), c, r).push(last)) by {
            assert forall|j: int| 0 <= j <= n implies #[trigger] ints_of((more.ids)(w), c, r)[j]
                == ints_of((of.ids)(w), c, r).push(last)[j] by {
                assert(cell((more.ids)(w), c, r, j) == if j < n {
                    cell((of.ids)(w), c, r, j)
                } else {
                    HloNum::Int(last)
                });
            }
        }
        assert(row_of((more.weights)(w), c, r) =~= row_of((of.weights)(w), c, r).push(
            row_of(gate, c, r)[0],
        )) by {
            assert forall|j: int| 0 <= j <= n implies #[trigger] row_of((more.weights)(w), c, r)[j]
                == row_of((of.weights)(w), c, r).push(row_of(gate, c, r)[0])[j] by {
                assert(cell((more.weights)(w), c, r, j) == if j < n {
                    cell((of.weights)(w), c, r, j)
                } else {
                    cell(gate, c, r, 0)
                });
            }
        }
    }

    /// Number `d` of chip `p`'s part.
    proof fn lemma_own_part(self, z: RoutedWords, chips: int, at: OneLine, p: int, d: int)
        requires
            self.right(chips) && at.w.exact && words_fit(z, self.sizes, self.chosen),
            0 <= p < at.w.chips && 0 <= d < self.sizes.width,
            all_parts(z, self.of, at.w, at.c, at.a) && one_gate(self.gate, at.w, at.c, at.a),
        ensures
            ({
                let t = self.of.row(at.w, p, at.a);
                let g = row_of((self.gate)(at.w), at.c, at.a)[0];
                &&& cell((self.values.own)(at.w), p, at.a, d) == HloNum::Real(
                    t.over_experts(self.sizes, d) + g * t.result(
                        self.sizes,
                        self.sizes.count - 1,
                        d,
                    ),
                )
            }),
    {
        let here = OneLine { w: at.w, c: p, a: at.a };
        let (t, s, last) = (self.of.row(at.w, p, at.a), self.sizes, self.sizes.count - 1);
        assert(self.of.known(at.w, p, at.a) && chip_part(z, self.of, at.w, p, at.a) is Some) by {
            reveal(all_parts);
        }
        assert(is_row((self.gate)(at.w), p, at.a) && row_of((self.gate)(at.w), p, at.a) == row_of(
            (self.gate)(at.w),
            at.c,
            at.a,
        )) by {
            reveal(one_gate);
        }
        let g = row_of((self.gate)(at.w), p, at.a)[0];
        self.lemma_more(chips, here);
        lemma_chosen_there(z, self.of, self.types, s, (self.rows, self.chosen), here);
        lemma_one_more(t, s, last, g, d);
        assert(self.more().known(at.w, p, at.a));
        reveal(sums_experts);
    }

    /// **One row on one chip.**
    proof fn lemma_row_with(self, z: RoutedWords, chips: int, at: OneLine)
        requires
            self.right(chips) && words_fit(z, self.sizes, self.chosen),
            at.w.exact && at.w.chips == chips && 0 <= at.c < chips && 0 <= at.a < self.rows,
        ensures
            routes_with_at(z, self.sizes, self.of, self.gate, self.values.out, at.w, (at.c, at.a)),
    {
        let (w, c, r, s) = (at.w, at.c, at.a, self.sizes);
        let want = weighed(
            z,
            row_of((self.of.weights)(w), c, r),
            Seq::new(w.chips, |p: int| chip_part(z, self.of, w, p, r)->0),
        );
        reveal(routes_with_at);
        if all_parts(z, self.of, w, c, r) && one_gate(self.gate, w, c, r) && want is Some {
            let (whole, out) = (self.routed_whole(chips), (self.values.out)(w));
            let g = row_of((self.gate)(w), c, r)[0];
            self.lemma_routed_half(z, chips);
            assert(routes_at(z, self.of, whole, w, c, r)) by {
                reveal(routes);
            }
            assert(is_row(whole(w), c, r) && row_of(whole(w), c, r) == want->0) by {
                reveal(routes_at);
            }
            assert(out.ty == self.types.x && whole(w).ty == self.types.x) by {
                reveal(typed_as);
                reveal(all_reduce);
            }
            let said = Seq::new(
                s.width as nat,
                |d: int| want->0[d] + g * shared_sum(self.of, s, w, r, d),
            );
            assert forall|d: int| 0 <= d < said.len() implies #[trigger] cell(out, c, r, d)
                == HloNum::Real(said[d]) by {
                self.lemma_number_with(z, chips, at, d);
                assert(cell(whole(w), c, r, d) == HloNum::Real(want->0[d])) by {
                    reveal(is_row);
                    reveal(row_of);
                    assert(is_known(whole(w).ty.element, cell(whole(w), c, r, d)));
                }
            }
            lemma_row_is(out, c, r, said);
        }
    }

    /// Number `d` of it, beside the routed half's.
    proof fn lemma_number_with(self, z: RoutedWords, chips: int, at: OneLine, d: int)
        requires
            self.right(chips) && words_fit(z, self.sizes, self.chosen),
            at.w.exact && at.w.chips == chips && 0 <= at.c < chips,
            all_parts(z, self.of, at.w, at.c, at.a) && one_gate(self.gate, at.w, at.c, at.a),
            0 <= d < self.sizes.width,
        ensures
            cell(self.routed_whole(chips)(at.w), at.c, at.a, d) is Real,
            cell((self.values.out)(at.w), at.c, at.a, d) == HloNum::Real(
                real_of(cell(self.routed_whole(chips)(at.w), at.c, at.a, d)) + row_of(
                    (self.gate)(at.w),
                    at.c,
                    at.a,
                )[0] * shared_sum(self.of, self.sizes, at.w, at.a, d),
            ),
    {
        let (w, c, r, s, v) = (at.w, at.c, at.a, self.sizes, self.values);
        let (i, g) = (seq![r, d], row_of((self.gate)(w), c, r)[0]);
        let last = s.count - 1;
        let routed = |p: int| self.of.row(w, p, r).over_experts(s, d);
        let own = |p: int| self.of.row(w, p, r).result(s, last, d);
        let times = |p: int| g * own(p);
        let both = |p: int| routed(p) + times(p);
        assert forall|p: int| 0 <= p < w.chips implies (#[trigger] ((v.own)(w).at)(p, i))
            == HloNum::Real(both(p)) by {
            self.lemma_own_part(z, chips, at, p, d);
        }
        lemma_summed(v.sum, v.own, self.types.x, w, c, i, both);
        let alone = self.routed_alone();
        assert forall|p: int| 0 <= p < w.chips implies (#[trigger] (alone(w).at)(p, i))
            == HloNum::Real(routed(p)) by {}
        lemma_summed(self.routed_whole(chips), alone, self.types.x, w, c, i, routed);
        lemma_sum_range_scale(own, times, g, 0, w.chips as int);
        lemma_sum_range_add(routed, times, both, 0, w.chips as int);
        lemma_sum_range_ext(
            own,
            |p: int| self.of.row(w, p, r).result(s, s.count - 1, d),
            0,
            w.chips as int,
        );
        assert((v.sum)(w).ty == self.types.x) by {
            reveal(typed_as);
        }
        reveal(same_numbers);
    }

    /// **The program is the contract's nodes with the shared expert's**, for all words that fit its
    /// arrays.
    pub(crate) proof fn lemma_routes_with(self, z: RoutedWords, chips: int)
        requires
            self.right(chips) && words_fit(z, self.sizes, self.chosen),
        ensures
            routes_with(
                z,
                self.sizes,
                (chips, self.rows as int),
                self.of,
                self.gate,
                self.values.out,
            ),
    {
        reveal(routes_with);
        assert forall|w: RunStart, c: int, r: int|
            w.exact && w.chips == chips && 0 <= c < chips && 0 <= r
                < self.rows implies #[trigger] routes_with_at(
            z,
            self.sizes,
            self.of,
            self.gate,
            self.values.out,
            w,
            (c, r),
        ) by {
            self.lemma_row_with(z, chips, OneLine { w, c, a: r });
        }
    }
}

/// Where a chip's nodes have a value, each choice of the row is an expert of the arrays.
proof fn lemma_chosen_there(
    z: RoutedWords,
    of: ExpertValues,
    types: ExpertTypes,
    s: ExpertMatrixSizes,
    (rows, chosen): (u64, u64),
    at: OneLine,
)
    requires
        types.fit(s, rows, chosen) && of.typed(types) && words_fit(z, s, chosen),
        of.known(at.w, at.c, at.a) && chip_part(z, of, at.w, at.c, at.a) is Some,
        of.row(at.w, at.c, at.a).ids.len() == chosen,
        0 < s.width,
    ensures
        of.row(at.w, at.c, at.a).chosen_from(s),
{
    let steps = RoutedSteps {
        of,
        types,
        sizes: s,
        rows,
        chosen,
        values: RoutedValues { own: of.x, sum: of.x, out: of.x },
    };
    steps.lemma_choices(z, at);
}

} // verus!
