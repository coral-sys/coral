//! **The score of DeepSeek-V4's router**: the root of the softplus of a logit, as the lowerings in
//! [`crate::emit::experts::routed`] compute it, and the ranking that a choice takes of it.
//!
//! The program computes `ln(1 + exp(x))` as `max(x, 0) + ln(1 + exp(-|x|))`, whose exponential
//! never runs over. Over the reals the two are one number (`lemma_softplus`), since the exponential
//! grows (`lemma_exp_grows`): it does not fall, and if it stood still over some stretch it would
//! over any, and never reach 2. For the same reason each score is above 0 (`lemma_score_pos`), so
//! the sum of some of them can be divided by.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Number, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_math::{index::*, real::*, vector::*};
#[cfg(verus_keep_ghost)]
use coral_real_axioms::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The exponential grows
/// `exp(0)` is 1: it is its own square, and not 0.
proof fn lemma_exp_zero()
    ensures
        exp(0real) == 1real,
{
    let e = exp(0real);
    axiom_exp_pos(0real);
    axiom_exp_adds(0real, 0real);
    assert(0real + 0real == 0real);
    lemma_quotient_multiple(e, e);
    lemma_quotient_multiple(1real, e);
    assert(1real * e == e);
}

/// Steps that change nothing one by one change nothing together.
proof fn lemma_exp_steps(d: real, n: nat)
    requires
        exp(d) == 1real,
    ensures
        exp(n as real * d) == 1real,
    decreases n,
{
    if n == 0 {
        lemma_none_of(0real, d);
        lemma_exp_zero();
    } else {
        let m = (n - 1) as nat;
        lemma_exp_steps(d, m);
        axiom_exp_adds(m as real * d, d);
        lemma_real_distrib(d, m as real, 1real);
        lemma_real_mul_comm(d, m as real);
        lemma_real_mul_comm(d, n as real);
        assert(n as real == m as real + 1real && d * 1real == d);
    }
}

/// **The exponential grows.**
pub(crate) proof fn lemma_exp_grows(a: real, b: real)
    requires
        a < b,
    ensures
        exp(a) < exp(b),
{
    axiom_exp_does_not_fall(a, b);
    if exp(a) == exp(b) {
        let (d, e) = (b - a, exp(a));
        axiom_exp_pos(a);
        axiom_exp_adds(a, d);
        assert(a + d == b);
        assert(exp(d) == 1real) by {
            lemma_real_mul_comm(e, exp(d));
            lemma_quotient_multiple(exp(d), e);
            lemma_quotient_multiple(1real, e);
            assert(1real * e == e);
        }
        axiom_exp_reaches(2real);
        let r = choose|r: real| #[trigger] exp(r) == 2real;
        let q = r / d;
        let over = q.floor() + 1;
        let n = if over > 0 {
            over as nat
        } else {
            0
        };
        let m = n as real;
        assert(m > q);
        lemma_quotient_times(r, d);
        lemma_real_mul_pos(d, m - q);
        lemma_real_distrib(d, m - q, q);
        assert((m - q) + q == m);
        lemma_real_mul_comm(d, q);
        lemma_real_mul_comm(d, m);
        assert(m * d > r);
        lemma_exp_steps(d, n);
        axiom_exp_does_not_fall(r, m * d);
    }
}

/// No two numbers have one exponential.
proof fn lemma_one_exponent(a: real, b: real)
    requires
        exp(a) == exp(b),
    ensures
        a == b,
{
    if a < b {
        lemma_exp_grows(a, b);
    } else if b < a {
        lemma_exp_grows(b, a);
    }
}

// ---------------------------------------------------------------- The score
/// **A number whose exponential is `1 + exp(x)` is the softplus of `x`**, and above 0.
pub(crate) proof fn lemma_is_softplus(x: real, s: real)
    requires
        exp(s) == 1real + exp(x),
    ensures
        s == softplus(x) && s > 0real,
{
    axiom_exp_pos(x);
    lemma_exp_zero();
    if s <= 0real {
        axiom_exp_does_not_fall(s, 0real);
    }
    assert(exp(softplus(x)) == 1real + exp(x));
    lemma_one_exponent(s, softplus(x));
}

/// The softplus of `x` is one.
proof fn lemma_has_softplus(x: real)
    ensures
        exp(softplus(x)) == 1real + exp(x) && softplus(x) > 0real,
{
    axiom_exp_pos(x);
    axiom_exp_reaches(1real + exp(x));
    let s = choose|s: real| #[trigger] exp(s) == 1real + exp(x);
    lemma_is_softplus(x, s);
}

/// What the program takes for the size of `x`, with a minus.
pub(crate) open spec fn below_zero(x: real) -> real {
    if x <= -x {
        x
    } else {
        -x
    }
}

/// And for `x` where it is above 0.
pub(crate) open spec fn above_zero(x: real) -> real {
    if x >= 0real {
        x
    } else {
        0real
    }
}

/// **The two forms are one number.**
proof fn lemma_softplus(x: real)
    ensures
        above_zero(x) + softplus(below_zero(x)) == softplus(x),
{
    let s = softplus(below_zero(x));
    lemma_has_softplus(below_zero(x));
    if x >= 0real {
        axiom_exp_adds(x, s);
        lemma_real_distrib(exp(x), 1real, exp(-x));
        axiom_exp_adds(x, -x);
        lemma_exp_zero();
        assert(x + (-x) == 0real && exp(x) * 1real == exp(x));
        assert(exp(x + s) == 1real + exp(x));
        lemma_is_softplus(x, x + s);
    } else {
        assert(0real + s == s);
    }
}

/// The logarithm of a number that is an exponential.
proof fn lemma_ln(y: real, s: real)
    requires
        exp(s) == y,
    ensures
        ln(y) == HloNum::Real(s),
{
    reveal(ln);
    let r = choose|r: real| #[trigger] exp(r) == y;
    assert(exp(r) == y);
    lemma_one_exponent(r, s);
}

/// The router's score of a logit.
pub(crate) open spec fn score(x: real) -> real {
    root(2, softplus(x))->Some_0
}

/// **Each logit has a score, and it is above 0.** The operator's own page says that this is true
/// and not proved there.
pub(crate) proof fn lemma_score_pos(x: real)
    ensures
        root(2, softplus(x)) == Some(score(x)),
        score(x) > 0real,
{
    let s = softplus(x);
    lemma_has_softplus(x);
    lemma_root_exists(s);
    let r = score(x);
    lemma_root(2, s, r);
    lemma_square(r);
    if r == 0real {
        lemma_none_of(r, r);
    }
}

// ---------------------------------------------------------------- The calls of it
/// The calls that make the score of each number of `x`.
pub(crate) open spec fn scored(x: HloMeaning, to: Ty) -> HloMeaning {
    let over = means::binary(BinaryOperation::Maximum, x, means::constant(Number::Int(0), to), to);
    let away = means::binary(
        BinaryOperation::Minimum,
        x,
        means::unary(UnaryOperation::Negate, x, to),
        to,
    );
    let part = means::unary(
        UnaryOperation::LogPlusOne,
        means::unary(UnaryOperation::Exponential, away, to),
        to,
    );
    means::unary(UnaryOperation::Sqrt, means::binary(BinaryOperation::Add, over, part, to), to)
}

/// **`y` is the score of `x`**, number by number, over the exact reals.
#[verifier::opaque]
pub(crate) open spec fn is_score(y: HloMeaning, x: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact && (x(w).at)(c, i) is Real ==> (#[trigger] (y(w).at)(c, i)) == HloNum::Real(
            score(real_of((x(w).at)(c, i))),
        )
}

/// What the operations make of one number.
proof fn lemma_scored_number(e: Element, x: real)
    requires
        float_format(e),
    ensures
        ({
            let given = HloNum::Real(x);
            let over = two(BinaryOperation::Maximum, e, given, number(Number::Int(0), e));
            let away = two(
                BinaryOperation::Minimum,
                e,
                given,
                one(UnaryOperation::Negate, e, given),
            );
            let part = one(
                UnaryOperation::LogPlusOne,
                e,
                one(UnaryOperation::Exponential, e, away),
            );
            one(UnaryOperation::Sqrt, e, two(BinaryOperation::Add, e, over, part)) == HloNum::Real(
                score(x),
            )
        }),
{
    let (a, s) = (below_zero(x), softplus(below_zero(x)));
    reveal(number);
    reveal(one);
    reveal(two);
    reveal(two_reals);
    assert(0i64 as real == 0real);
    lemma_has_softplus(a);
    lemma_ln(1real + exp(a), s);
    lemma_softplus(x);
    lemma_score_pos(x);
}

/// Those calls give the score.
pub(crate) proof fn lemma_scored(x: HloMeaning, to: Ty)
    requires
        float_format(to.element),
    ensures
        is_score(scored(x, to), x),
{
    reveal(is_score);
    let y = scored(x, to);
    assert forall|w: RunStart, c: int, i: HloIndex| w.exact && (x(w).at)(c, i) is Real implies (
    #[trigger] (y(w).at)(c, i)) == HloNum::Real(score(real_of((x(w).at)(c, i)))) by {
        lemma_scored_number(to.element, real_of((x(w).at)(c, i)));
    }
}

// ---------------------------------------------------------------- The ranking
/// What the experts of a row are ranked by: the score of each logit, and its expert's bias.
pub(crate) open spec fn biased(l: Tensor, by: Tensor) -> Tensor {
    Seq::new(l.len(), |e: int| score(l[e]) + by[e])
}

/// **`y` has the ranking of each row of `logits`**, with the bias that lies the same for all rows.
#[verifier::opaque]
pub(crate) open spec fn is_ranking(y: HloMeaning, logits: HloMeaning, bias: HloMeaning) -> bool {
    forall|w: RunStart, c: int, r: int|
        w.exact && #[trigger] is_row(logits(w), c, r) && is_flat(bias(w), c) ==> is_row(y(w), c, r)
            && row_of(y(w), c, r) == biased(row_of(logits(w), c, r), flat_of(bias(w), c))
}

/// The calls that make the ranking of the scores and the bias.
pub(crate) open spec fn with_bias(scores: HloMeaning, bias: HloMeaning, to: Ty) -> HloMeaning {
    means::binary(BinaryOperation::Add, scores, means::broadcast(seq![1usize], bias, to), to)
}

/// Element `e` of an array of one dimension stands at `e`.
pub(crate) proof fn lemma_only_line(n: u64, e: int)
    requires
        0 <= e < n,
    ensures
        unflat(seq![n], e) == seq![e],
        volume(seq![n]) == n,
{
    reveal_with_fuel(unflat, 2);
    reveal_with_fuel(volume, 2);
    assert(seq![n].drop_last() =~= Seq::<u64>::empty());
    vstd::arithmetic::div_mod::lemma_small_mod(e as nat, n as nat);
    assert(unflat(seq![n], e) =~= seq![e]);
}

/// Those calls give it. `x` and `by` are the logits and the bias in f32, `scores` the scores.
pub(crate) proof fn lemma_ranking(
    (logits, bias): (HloMeaning, HloMeaning),
    (x, scores, by): (HloMeaning, HloMeaning, HloMeaning),
    (rows, experts): (u64, u64),
    (from, of): (Element, Element),
)
    requires
        float_format(from) && float_format(of),
        typed_as(logits, Ty { element: from, shape: seq![rows, experts] }),
        typed_as(bias, Ty { element: of, shape: seq![experts] }),
        same_numbers(x, logits) && is_score(scores, x) && same_numbers(by, bias),
    ensures
        is_ranking(
            with_bias(scores, by, Ty { element: Element::F32, shape: seq![rows, experts] }),
            logits,
            bias,
        ),
{
    reveal(is_ranking);
    let to = Ty { element: Element::F32, shape: seq![rows, experts] };
    let y = with_bias(scores, by, to);
    assert forall|w: RunStart, c: int, r: int|
        w.exact && #[trigger] is_row(logits(w), c, r) && is_flat(bias(w), c) implies is_row(
        y(w),
        c,
        r,
    ) && row_of(y(w), c, r) == biased(row_of(logits(w), c, r), flat_of(bias(w), c)) by {
        let (l, b) = (row_of(logits(w), c, r), flat_of(bias(w), c));
        let want = biased(l, b);
        assert(logits(w).ty.shape == seq![rows, experts] && logits(w).ty.element == from && bias(
            w,
        ).ty.shape == seq![experts] && bias(w).ty.element == of) by {
            reveal(typed_as);
        }
        assert(l.len() == experts) by {
            reveal(row_of);
        }
        assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell(y(w), c, r, e)
            == HloNum::Real(want[e]) by {
            let i = seq![r, e];
            lemma_only_line(experts, e);
            assert((scores(w).at)(c, i) == HloNum::Real(score(l[e]))) by {
                reveal(is_row);
                reveal(row_of);
                assert(is_known(from, cell(logits(w), c, r, e)));
                reveal(same_numbers);
                assert((x(w).at)(c, i) == HloNum::Real(l[e]));
                reveal(is_score);
            }
            assert((by(w).at)(c, seq![e]) == HloNum::Real(b[e])) by {
                reveal(is_flat);
                reveal(flat_of);
                assert(is_known(of, (bias(w).at)(c, unflat(bias(w).ty.shape, e))));
                reveal(same_numbers);
            }
            assert(Seq::new(1, |d: int| i[seq![1usize][d] as int]) =~= seq![e]);
            reveal(two);
            reveal(two_reals);
        }
        lemma_row_is(y(w), c, r, want);
    }
}

} // verus!
