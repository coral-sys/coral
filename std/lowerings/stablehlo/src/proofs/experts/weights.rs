//! `coral/expert-weights` of a softmax (`weights` in [`crate::emit::experts::choice`]): the share
//! of each expert that a row takes, times the factor.
//!
//! The program takes the largest logit off every one first, so that no exponential runs over. That
//! multiplies every exponential by one positive number, `exp(-largest)`, and their sum too, so each
//! share stays as it is (`lemma_powers`). The words say what the shares are of: with `normalized`
//! the exponentials of the taken experts alone are added up, else those of all. Both are one proof
//! here; where the operator divides by the shares' own sum, the softmax's denominator goes out
//! (`lemma_share`).
//!
//! All counts are the words'. The numbers are the logits', and no expert's matrix is read, so the
//! format that the matrices have does not matter here.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Number, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::*,
    greedy::{lemma_folded_largest, lemma_row_folded},
    indices::lemma_folded_sum,
    norm::OneLine,
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::*,
    sum::*,
    vector::{
        lemma_quotient_multiple, lemma_quotient_times, lemma_softmax_den_pos, softmax, softmax_den,
    },
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::experts::{
    names_experts,
    weights::{chosen_scores, expert_weights_exact, ExpertWeights},
};
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_adds, axiom_exp_pos, exp};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The numbers
/// The exponential of each number less `m`.
pub(crate) open spec fn powers(z: Tensor, m: real) -> spec_fn(int) -> real {
    |k: int| exp(z[k] - m)
}

/// Taking `m` off every number multiplies each exponential by one positive number, and their sum.
pub(crate) proof fn lemma_powers(z: Tensor, m: real)
    requires
        z.len() >= 1,
    ensures
        exp(-m) > 0real && softmax_den(z) > 0real,
        forall|k: int| 0 <= k < z.len() ==> #[trigger] powers(z, m)(k) == exp(-m) * exp(z[k]),
        sum_range(powers(z, m), 0, z.len() as int) == exp(-m) * softmax_den(z),
{
    let t = Seq::new(z.len(), |j: int| exp(z[j]));
    let own = |j: int| t[j];
    axiom_exp_pos(-m);
    lemma_softmax_den_pos(z);
    lemma_sum(t);
    assert forall|k: int| 0 <= k < z.len() implies #[trigger] powers(z, m)(k) == exp(-m) * exp(
        z[k],
    ) by {
        axiom_exp_adds(z[k], -m);
        lemma_real_mul_comm(exp(z[k]), exp(-m));
    }
    assert forall|k: int| 0 <= k < z.len() implies #[trigger] powers(z, m)(k) == exp(-m) * own(
        k,
    ) by {
        assert(own(k) == exp(z[k]));
    }
    lemma_sum_range_scale(own, powers(z, m), exp(-m), 0, z.len() as int);
}

/// A factor of both sides of a quotient goes out.
pub(crate) proof fn lemma_cancel(u: real, a: real, d: real)
    requires
        u > 0real && d > 0real,
    ensures
        u * d > 0real,
        (u * a) / (u * d) == a / d,
{
    let q = a / d;
    lemma_real_mul_pos(u, d);
    lemma_quotient_times(a, d);
    lemma_real_mul_left_comm(q, u, d);
    lemma_quotient_multiple(q, u * d);
}

/// A factor of the upper side stands before the quotient.
pub(crate) proof fn lemma_factor_out(f: real, a: real, d: real)
    requires
        d > 0real,
    ensures
        (f * a) / d == (a / d) * f,
{
    let q = a / d;
    lemma_quotient_times(a, d);
    lemma_real_mul_assoc(f, q, d);
    lemma_quotient_multiple(f * q, d);
    lemma_real_mul_comm(f, q);
}

/// The logits that the shares are of: those of the taken experts, or all.
pub(crate) open spec fn among(l: Tensor, ids: Seq<int>, normalized: bool) -> Tensor {
    if normalized {
        Seq::new(ids.len(), |k: int| l[ids[k]])
    } else {
        l
    }
}

/// The softmax's entries of the taken experts.
pub(crate) open spec fn scores(l: Tensor, ids: Seq<int>) -> Tensor {
    Seq::new(ids.len(), |k: int| softmax(l)[ids[k]])
}

/// **The program's share, times the factor, is the operator's.**
proof fn lemma_share(l: Tensor, ids: Seq<int>, normalized: bool, m: real, f: real, j: int)
    requires
        0 <= j < ids.len(),
        forall|k: int| 0 <= k < ids.len() ==> 0 <= #[trigger] ids[k] < l.len(),
    ensures
        ({
            let z = among(l, ids, normalized);
            let (whole, v) = (sum_range(powers(z, m), 0, z.len() as int), scores(l, ids));
            let by = if normalized {
                sum(v)
            } else {
                1real
            };
            &&& whole > 0real
            &&& (exp(l[ids[j]] - m) / whole) * f == (f * v[j]) / by
        }),
{
    let (z, v, u) = (among(l, ids, normalized), scores(l, ids), exp(-m));
    let (e, own) = (exp(l[ids[j]]), softmax_den(z));
    assert(0 <= ids[j] < l.len());
    lemma_powers(z, m);
    lemma_powers(l, m);
    assert(exp(l[ids[j]] - m) == u * e) by {
        assert(powers(l, m)(ids[j]) == exp(l[ids[j]] - m));
    }
    lemma_cancel(u, e, own);
    lemma_factor_out(f, e, own);
    if normalized {
        // Each score is its exponential times one over the softmax's denominator.
        let (d, taken) = (softmax_den(l), Seq::new(z.len(), |k: int| exp(z[k])));
        let c = 1real / d;
        let (one, times) = (|k: int| taken[k], |k: int| v[k]);
        assert(c > 0real) by {
            lemma_quotient_times(1real, d);
            coral_math::vector::lemma_quotient_pos(1real, d);
        }
        assert forall|k: int| 0 <= k < v.len() implies #[trigger] times(k) == c * one(k) by {
            assert(0 <= ids[k] < l.len());
            lemma_factor_out(exp(l[ids[k]]), 1real, d);
            assert(exp(l[ids[k]]) * 1real == exp(l[ids[k]]));
        }
        lemma_sum_range_scale(one, times, c, 0, v.len() as int);
        lemma_sum(taken);
        lemma_sum(v);
        assert(v[j] == times(j) && one(j) == e);
        lemma_real_mul_left_comm(f, c, e);
        lemma_cancel(c, f * e, own);
    } else {
        lemma_cancel(1real, f * v[j], 1real);
        lemma_quotient_multiple(f * v[j], 1real);
        assert(v[j] == e / own);
        lemma_real_mul_comm(f, v[j]);
    }
}

// ---------------------------------------------------------------- The calls
/// How many of what the lowering works on, and the words that say how.
pub ghost struct WeightSizes {
    /// The rows.
    pub rows: u64,
    /// The experts.
    pub experts: u64,
    /// How many a row takes.
    pub chosen: u64,
    /// The shares are of the taken experts, and not of all.
    pub normalized: bool,
    /// The factor.
    pub factor: (i64, u64),
}

/// The exponentials of `x` less its row's `most`.
pub(crate) open spec fn less_most(x: HloMeaning, most: HloMeaning, to: Ty) -> HloMeaning {
    means::unary(
        UnaryOperation::Exponential,
        means::binary(BinaryOperation::Subtract, x, means::broadcast(seq![0usize], most, to), to),
        to,
    )
}

impl WeightSizes {
    /// `n` numbers for each row.
    pub(crate) open spec fn each(self, n: u64) -> Ty {
        Ty { element: Element::F32, shape: seq![self.rows, n] }
    }

    /// One number for each row.
    pub(crate) open spec fn one(self) -> Ty {
        Ty { element: Element::F32, shape: seq![self.rows] }
    }

    /// How many logits a row's shares are of.
    pub(crate) open spec fn many(self) -> u64 {
        if self.normalized {
            self.chosen
        } else {
            self.experts
        }
    }

    /// The logits of the taken experts.
    pub(crate) open spec fn taken(self, logits: HloMeaning, ids: HloMeaning) -> HloMeaning {
        means::take_along(logits, ids, self.each(self.chosen))
    }

    /// Those that the shares are of.
    pub(crate) open spec fn of(self, logits: HloMeaning, ids: HloMeaning) -> HloMeaning {
        if self.normalized {
            self.taken(logits, ids)
        } else {
            logits
        }
    }

    /// The largest of them in each row.
    pub(crate) open spec fn most(self, logits: HloMeaning, ids: HloMeaning) -> HloMeaning {
        means::reduce(Fold::Maximum, seq![1usize], self.of(logits, ids), self.one())
    }

    /// The sum of their exponentials, for each taken expert.
    pub(crate) open spec fn whole(self, logits: HloMeaning, ids: HloMeaning) -> HloMeaning {
        let all = less_most(self.of(logits, ids), self.most(logits, ids), self.each(self.many()));
        means::broadcast(
            seq![0usize],
            means::reduce(Fold::Add, seq![1usize], all, self.one()),
            self.each(self.chosen),
        )
    }

    /// What the calls make of the logits in f32 and of the experts' numbers.
    pub(crate) open spec fn shares(self, logits: HloMeaning, ids: HloMeaning) -> HloMeaning {
        let to = self.each(self.chosen);
        let parts = less_most(self.taken(logits, ids), self.most(logits, ids), to);
        means::binary(
            BinaryOperation::Multiply,
            means::binary(BinaryOperation::Divide, parts, self.whole(logits, ids), to),
            means::constant(Number::Ratio(self.factor.0, self.factor.1), to),
            to,
        )
    }

    /// The sizes are ones that the lowering takes.
    pub(crate) open spec fn fit(self) -> bool {
        1 <= self.chosen <= self.experts && self.factor.1 != 0
    }
}

/// Row `r` of the logits in f32 on chip `c` is `l`, and that of the experts' numbers is `ids`.
#[verifier::opaque]
pub(crate) open spec fn has_row(
    s: WeightSizes,
    logits: HloMeaning,
    numbers: HloMeaning,
    at: OneLine,
    l: Tensor,
    ids: Seq<int>,
) -> bool {
    &&& at.w.exact && l.len() == s.experts && ids.len() == s.chosen
    &&& logits(at.w).ty == s.each(s.experts)
    &&& forall|e: int|
        0 <= e < l.len() ==> #[trigger] cell(logits(at.w), at.c, at.a, e) == HloNum::Real(l[e])
    &&& forall|j: int|
        0 <= j < ids.len() ==> #[trigger] cell(numbers(at.w), at.c, at.a, j) == HloNum::Int(ids[j])
            && 0 <= ids[j] < l.len()
}

impl WeightSizes {
    /// The logits of the row's taken experts, and those that its shares are of.
    pub(crate) proof fn lemma_of(
        self,
        logits: HloMeaning,
        numbers: HloMeaning,
        at: OneLine,
        l: Tensor,
        ids: Seq<int>,
    )
        requires
            has_row(self, logits, numbers, at, l, ids),
        ensures
            among(l, ids, self.normalized).len() == self.many(),
            self.of(logits, numbers)(at.w).ty == self.each(self.many()),
            forall|j: int|
                0 <= j < self.chosen ==> #[trigger] cell(
                    self.taken(logits, numbers)(at.w),
                    at.c,
                    at.a,
                    j,
                ) == HloNum::Real(l[ids[j]]),
            forall|k: int|
                0 <= k < self.many() ==> #[trigger] cell(
                    self.of(logits, numbers)(at.w),
                    at.c,
                    at.a,
                    k,
                ) == HloNum::Real(among(l, ids, self.normalized)[k]),
    {
        reveal(has_row);
        reveal(take_along);
        assert forall|j: int| 0 <= j < self.chosen implies #[trigger] cell(
            self.taken(logits, numbers)(at.w),
            at.c,
            at.a,
            j,
        ) == HloNum::Real(l[ids[j]]) by {
            let i = seq![at.a, j];
            assert(cell(numbers(at.w), at.c, at.a, j) == HloNum::Int(ids[j]));
            assert(i.drop_last().push(ids[j]) =~= seq![at.a, ids[j]]);
            assert(cell(logits(at.w), at.c, at.a, ids[j]) == HloNum::Real(l[ids[j]]));
        }
    }

    /// The largest of these logits, in its row.
    proof fn lemma_most(
        self,
        logits: HloMeaning,
        numbers: HloMeaning,
        at: OneLine,
        l: Tensor,
        ids: Seq<int>,
    ) -> (m: real)
        requires
            self.fit(),
            has_row(self, logits, numbers, at, l, ids),
        ensures
            (self.most(logits, numbers)(at.w).at)(at.c, seq![at.a]) == HloNum::Real(m),
    {
        let (x, z) = (self.of(logits, numbers), among(l, ids, self.normalized));
        self.lemma_of(logits, numbers, at, l, ids);
        assert(at.w.exact) by {
            reveal(has_row);
        }
        let g = |k: int| cell(x(at.w), at.c, at.a, k);
        lemma_row_folded(
            Fold::Maximum,
            x,
            self.one(),
            (self.rows, self.many()),
            at.w,
            (at.c, at.a),
        );
        let t = lemma_folded_largest(Element::F32, g, z, self.many() as int);
        z[t]
    }

    /// An exponential less the row's largest logit.
    proof fn lemma_less_most(
        self,
        (x, most): (HloMeaning, HloMeaning),
        n: u64,
        at: OneLine,
        (k, a, m): (int, real, real),
    )
        requires
            at.w.exact,
            cell(x(at.w), at.c, at.a, k) == HloNum::Real(a),
            (most(at.w).at)(at.c, seq![at.a]) == HloNum::Real(m),
        ensures
            cell(less_most(x, most, self.each(n))(at.w), at.c, at.a, k) == HloNum::Real(exp(a - m)),
    {
        let i = seq![at.a, k];
        assert(Seq::new(1, |d: int| i[seq![0usize][d] as int]) =~= seq![at.a]);
        reveal(two);
        reveal(two_reals);
        reveal(one);
    }

    /// The sum of the exponentials, at any taken expert's place.
    proof fn lemma_whole(
        self,
        logits: HloMeaning,
        numbers: HloMeaning,
        at: OneLine,
        (l, ids): (Tensor, Seq<int>),
        m: real,
        j: int,
    )
        requires
            has_row(self, logits, numbers, at, l, ids),
            (self.most(logits, numbers)(at.w).at)(at.c, seq![at.a]) == HloNum::Real(m),
        ensures
            cell(self.whole(logits, numbers)(at.w), at.c, at.a, j) == HloNum::Real(
                sum_range(powers(among(l, ids, self.normalized), m), 0, self.many() as int),
            ),
    {
        let (x, most, n) = (self.of(logits, numbers), self.most(logits, numbers), self.many());
        let (z, all) = (among(l, ids, self.normalized), less_most(x, most, self.each(n)));
        self.lemma_of(logits, numbers, at, l, ids);
        assert(at.w.exact) by {
            reveal(has_row);
        }
        let g = |k: int| cell(all(at.w), at.c, at.a, k);
        assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == HloNum::Real(
            powers(z, m)(k),
        ) by {
            assert(cell(x(at.w), at.c, at.a, k) == HloNum::Real(z[k]));
            self.lemma_less_most((x, most), n, at, (k, z[k], m));
        }
        lemma_row_folded(Fold::Add, all, self.one(), (self.rows, n), at.w, (at.c, at.a));
        lemma_folded_sum(Element::F32, g, powers(z, m), n as int);
        let i = seq![at.a, j];
        assert(Seq::new(1, |d: int| i[seq![0usize][d] as int]) =~= seq![at.a]);
    }

    /// **Number `j` of a row**, by the row's logits and experts.
    proof fn lemma_number(
        self,
        logits: HloMeaning,
        numbers: HloMeaning,
        at: OneLine,
        (l, ids): (Tensor, Seq<int>),
        j: int,
    )
        requires
            self.fit() && 0 <= j < self.chosen,
            has_row(self, logits, numbers, at, l, ids),
        ensures
            ({
                let (f, v) = (self.factor.0 as real / self.factor.1 as real, scores(l, ids));
                let by = if self.normalized {
                    sum(v)
                } else {
                    1real
                };
                cell(self.shares(logits, numbers)(at.w), at.c, at.a, j) == HloNum::Real(
                    (f * v[j]) / by,
                )
            }),
    {
        let m = self.lemma_most(logits, numbers, at, l, ids);
        let f = self.factor.0 as real / self.factor.1 as real;
        let (taken, most) = (self.taken(logits, numbers), self.most(logits, numbers));
        self.lemma_of(logits, numbers, at, l, ids);
        self.lemma_whole(logits, numbers, at, (l, ids), m, j);
        reveal(has_row);
        assert(cell(taken(at.w), at.c, at.a, j) == HloNum::Real(l[ids[j]]));
        self.lemma_less_most((taken, most), self.chosen, at, (j, l[ids[j]], m));
        assert forall|k: int| 0 <= k < ids.len() implies 0 <= #[trigger] ids[k] < l.len() by {
            assert(cell(numbers(at.w), at.c, at.a, k) == HloNum::Int(ids[k]));
        }
        lemma_share(l, ids, self.normalized, m, f, j);
        reveal(two);
        reveal(two_reals);
        reveal(number);
    }
}

/// The experts' numbers that a row of them has.
pub(crate) open spec fn ids_of(t: Tensor) -> Seq<int> {
    Seq::new(t.len(), |j: int| t[j].floor())
}

/// A row whose logits and experts are known, with the logits in f32.
pub(crate) proof fn lemma_has_row(
    s: WeightSizes,
    given: (HloMeaning, HloMeaning),
    logits: HloMeaning,
    at: OneLine,
)
    requires
        at.w.exact,
        typed_as(given.0, Ty { element: given.0(at.w).ty.element, shape: seq![s.rows, s.experts] }),
        typed_as(given.1, Ty { element: Element::I32, shape: seq![s.rows, s.chosen] }),
        typed_as(logits, s.each(s.experts)) && same_numbers(logits, given.0),
        is_row(given.0(at.w), at.c, at.a) && is_row(given.1(at.w), at.c, at.a),
        names_experts(row_of(given.1(at.w), at.c, at.a), s.experts as nat),
    ensures
        ({
            let (l, t) = (row_of(given.0(at.w), at.c, at.a), row_of(given.1(at.w), at.c, at.a));
            has_row(s, logits, given.1, at, l, ids_of(t))
        }),
{
    let (l, t) = (row_of(given.0(at.w), at.c, at.a), row_of(given.1(at.w), at.c, at.a));
    let ids = ids_of(t);
    reveal(has_row);
    reveal(typed_as);
    reveal(is_row);
    reveal(row_of);
    reveal(names_experts);
    assert forall|e: int| 0 <= e < l.len() implies #[trigger] cell(logits(at.w), at.c, at.a, e)
        == HloNum::Real(l[e]) by {
        reveal(same_numbers);
        assert(is_known(given.0(at.w).ty.element, cell(given.0(at.w), at.c, at.a, e)));
    }
    assert forall|j: int| 0 <= j < ids.len() implies #[trigger] cell(given.1(at.w), at.c, at.a, j)
        == HloNum::Int(ids[j]) && 0 <= ids[j] < l.len() by {
        assert(is_known(Element::I32, cell(given.1(at.w), at.c, at.a, j)));
        assert(0 <= t[j].floor() < s.experts);
    }
}

/// One row, where the operator has a value of it.
proof fn lemma_row(
    words: Seq<nat>,
    s: WeightSizes,
    given: (HloMeaning, HloMeaning),
    (logits, out): (HloMeaning, HloMeaning),
    at: OneLine,
)
    requires
        s.fit() && s.factor.0 >= 0 && at.w.exact,
        words == words_of(s, words.last()),
        typed_as(given.0, Ty { element: given.0(at.w).ty.element, shape: seq![s.rows, s.experts] }),
        typed_as(given.1, Ty { element: Element::I32, shape: seq![s.rows, s.chosen] }),
        typed_as(logits, s.each(s.experts)) && same_numbers(logits, given.0),
        same_numbers(out, s.shares(logits, given.1)),
        float_format(out(at.w).ty.element) && out(at.w).ty.shape == seq![s.rows, s.chosen],
    ensures
        lowers_at::<ExpertWeights>(
            words,
            seq![OperandMeaning::Rows(given.0), OperandMeaning::Rows(given.1)],
            out,
            at.w,
            at.c,
            at.a,
        ),
{
    reveal(tensors_at);
    let xs = seq![OperandMeaning::Rows(given.0), OperandMeaning::Rows(given.1)];
    let ins = tensors_of(xs, at.w, at.c, at.a);
    reveal(lowers_at);
    if all_known(xs, at.w, at.c, at.a) && expert_weights_exact(words, ins) is Some {
        let want = expert_weights_exact(words, ins)->0;
        let (l, t) = (ins[0][0], ins[1][0]);
        let ids = ids_of(t);
        reveal(expert_weights_exact);
        assert(l == row_of(given.0(at.w), at.c, at.a) && t == row_of(given.1(at.w), at.c, at.a)
            && is_row(given.0(at.w), at.c, at.a) && is_row(given.1(at.w), at.c, at.a)) by {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(xs[0], at.w, at.c, at.a) is Some);
            assert(tensor_of(xs[1], at.w, at.c, at.a) is Some);
        }
        lemma_has_row(s, given, logits, at);
        let v = chosen_scores(words, ins);
        assert(v =~= scores(l, ids));
        assert forall|j: int| 0 <= j < want.len() implies #[trigger] cell(out(at.w), at.c, at.a, j)
            == HloNum::Real(want[j]) by {
            s.lemma_number(logits, given.1, at, (l, ids), j);
            reveal(same_numbers);
            assert(cell(s.shares(logits, given.1)(at.w), at.c, at.a, j) is Real);
        }
        lemma_row_is(out(at.w), at.c, at.a, want);
    }
}

/// The operator's words for these sizes, of a softmax, with the format that its result has.
pub(crate) open spec fn words_of(s: WeightSizes, format: nat) -> Seq<nat> {
    seq![
        s.experts as nat,
        s.chosen as nat,
        0,
        if s.normalized {
            1
        } else {
            0
        },
        s.factor.0 as nat,
        s.factor.1 as nat,
        format,
    ]
}

/// **The calls give each row the operator's weights.**
pub(crate) proof fn lemma_weights(
    words: Seq<nat>,
    s: WeightSizes,
    given: (HloMeaning, HloMeaning),
    (logits, out): (HloMeaning, HloMeaning),
    (from, to): (Element, Element),
)
    requires
        s.fit() && s.factor.0 >= 0 && float_format(to),
        words == words_of(s, words.last()),
        typed_as(given.0, Ty { element: from, shape: seq![s.rows, s.experts] }),
        typed_as(given.1, Ty { element: Element::I32, shape: seq![s.rows, s.chosen] }),
        typed_as(logits, s.each(s.experts)) && same_numbers(logits, given.0),
        typed_as(out, Ty { element: to, shape: seq![s.rows, s.chosen] }),
        same_numbers(out, s.shares(logits, given.1)),
    ensures
        lowers::<ExpertWeights>(
            words,
            s.rows as int,
            seq![OperandMeaning::Rows(given.0), OperandMeaning::Rows(given.1)],
            out,
        ),
{
    reveal(lowers);
    let xs = seq![OperandMeaning::Rows(given.0), OperandMeaning::Rows(given.1)];
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < s.rows implies #[trigger] lowers_at::<
        ExpertWeights,
    >(words, xs, out, w, c, i) by {
        assert(given.0(w).ty.element == from && out(w).ty == (Ty {
            element: to,
            shape: seq![s.rows, s.chosen],
        })) by {
            reveal(typed_as);
        }
        lemma_row(words, s, given, (logits, out), OneLine { w, c, a: i });
    }
}

} // verus!
