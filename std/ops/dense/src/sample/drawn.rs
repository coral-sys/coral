//! **The cuts as a program computes them keep only tokens that the settings allow**
//! (`theorem_kept_is_allowed`). A program adds the weights up as whole numbers of units, 2^40 to 1,
//! each rounded down, so that no order of adding changes a sum. For at most 2^20 tokens that loses
//! less than 2^-20 in all, of a whole that is at least 1, since the largest logit alone weighs 1;
//! and the operator's band for top-p is 2^-15 of the whole. Min-p and top-k are exact.
//!
//! The words here are open and speak of numbers alone, so that a proof about a program's text needs
//! none of the operator's own. Of the exponential it uses the trusted facts: it is above
//! 0, it does not fall, and it makes sums products, so it is 1 at 0.
#[cfg(verus_keep_ghost)]
use super::always::{lemma_f32_value, lemma_first_max_top, lemma_mass_has};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_math::field::{exp_field, field_val, pow2_real, FieldLayout, Special};
#[cfg(verus_keep_ghost)]
use coral_math::index::{
    lemma_real_distrib, lemma_real_mul_assoc, lemma_real_mul_comm, lemma_real_mul_nonneg,
    lemma_real_mul_pos, lemma_real_mul_shrinks, lemma_zero_over,
};
#[cfg(verus_keep_ghost)]
use coral_math::vector::{lemma_quotient_multiple, lemma_quotient_times};
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_adds, axiom_exp_does_not_fall, axiom_exp_pos, exp};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Scalar, Tensor};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_distributive_add;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, lemma_pow2_pos, lemma_pow2_strictly_increases, pow2};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The words
/// Token `u` is ranked before token `t`: a larger logit, or the same and a lower index.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn is_before(l: Seq<real>, u: int, t: int) -> bool {
    l[u] > l[t] || (l[u] == l[t] && u < t)
}

/// The sum of `measure` over those of the first `n` tokens that are `among` and ranked before `t`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn sum_before(
    l: Seq<real>,
    among: spec_fn(int) -> bool,
    measure: spec_fn(int) -> int,
    t: int,
    n: int,
) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        sum_before(l, among, measure, t, n - 1) + if among(n - 1) && is_before(l, n - 1, t) {
            measure(n - 1)
        } else {
            0
        }
    }
}

/// The sum of `measure` over all of the first `n` tokens that are `among`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn sum_among(among: spec_fn(int) -> bool, measure: spec_fn(int) -> int, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        sum_among(among, measure, n - 1) + if among(n - 1) {
            measure(n - 1)
        } else {
            0
        }
    }
}

/// Token `t` is among them and has less than `limit` before it.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn in_front(
    l: Seq<real>,
    among: spec_fn(int) -> bool,
    measure: spec_fn(int) -> int,
    limit: int,
    t: int,
) -> bool {
    0 <= t < l.len() && among(t) && sum_before(l, among, measure, t, l.len() as int) < limit
}

/// The numbers by which a program cuts one row.
pub ghost struct CutNumbers {
    /// The largest logit.
    pub top: real,
    /// What the logits are divided by.
    pub temp: real,
    /// The least weight that passes min-p; 0 cuts nothing.
    pub least: real,
    /// Fewer than so many tokens stand before one that passes top-k.
    pub most: int,
    /// Top-p.
    pub share: real,
    /// Top-p cuts nothing.
    pub whole: bool,
}

/// The weight of token `t`: 1 for the largest logit.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn weight_at(l: Seq<real>, c: CutNumbers, t: int) -> real {
    exp((l[t] - c.top) / c.temp)
}

/// Min-p: a weight of at least that, or the largest logit.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn by_weight(l: Seq<real>, c: CutNumbers) -> spec_fn(int) -> bool {
    |t: int| weight_at(l, c, t) >= c.least || l[t] == c.top
}

/// Behind it top-k.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn by_count(l: Seq<real>, c: CutNumbers) -> spec_fn(int) -> bool {
    |t: int| in_front(l, by_weight(l, c), one_each_token(), c.most, t)
}

/// A count: each token is one.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn one_each_token() -> spec_fn(int) -> int {
    |t: int| 1int
}

/// The units of a weight, rounded down: 2^40 of them are 1.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn units_at(l: Seq<real>, c: CutNumbers) -> spec_fn(int) -> int {
    |t: int| (weight_at(l, c, t) * 1099511627776real).floor()
}

/// The units of all tokens that top-k left.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn units_in_all(l: Seq<real>, c: CutNumbers) -> int {
    sum_among(by_count(l, c), units_at(l, c), l.len() as int)
}

/// The units below which a token passes top-p, at least 1: the share of all, rounded down.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn units_let(l: Seq<real>, c: CutNumbers) -> int {
    let n = (c.share * (units_in_all(l, c) as real)).floor();
    if c.whole {
        i64::MAX as int
    } else if n >= 1 {
        n
    } else {
        1
    }
}

/// **The tokens that all three cuts keep.**
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn is_kept(l: Seq<real>, c: CutNumbers, t: int) -> bool {
    in_front(l, by_count(l, c), units_at(l, c), units_let(l, c), t)
}

/// Where an f32 keeps its sign, exponent and fraction.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn f32_layout() -> FieldLayout {
    FieldLayout { exp_bits: 8, man_bits: 23, bias: 127, special: Special::Ieee }
}

/// The bits `b` are the f32 `x`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn is_f32(b: int, x: real) -> bool {
    field_val(f32_layout(), b as nat) == Scalar::Finite(x)
}

/// **`c` are the numbers that the first four of a row's settings `b` ask for**, which are the bits
/// of the temperature, top-k, the bits of top-p and those of min-p. The row is not greedy and it
/// has a candidate; its temperature is no number between 0 and 2^-126.
#[verifier::opaque]
pub open spec fn asks_cuts(b: Seq<int>, c: CutNumbers) -> bool {
    &&& 0x80_0000 <= b[0] < 0x7F80_0000 && is_f32(b[0], c.temp)
    &&& b[1] != 1
    &&& c.most == if 1 <= b[1] < 0x8000_0000 {
        b[1]
    } else {
        i32::MAX as int
    }
    &&& 0 < b[2] < 0x7F80_0000 && is_f32(b[2], c.share)
    &&& c.whole == (b[2] >= 0x3F80_0000)
    &&& 0 <= b[3] <= 0x3F80_0000 && is_f32(b[3], c.least) || b[3] >= 0x7F80_0000 && c.least == 0real
}

/// The seven words of a row's settings, as the operator has them: whole numbers among the reals.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn settings_of(b: Seq<int>) -> Tensor {
    Seq::new(7, |j: int| b[j] as real)
}

/// The row's settings are these whole numbers.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn are_words(s: Tensor, b: Seq<int>) -> bool {
    b.len() == SETTINGS_WORDS && s == settings_of(b)
}

// ---------------------------------------------------------------- The numbers of a setting
/// A product of whole numbers is the product of the reals that they are.
proof fn lemma_product_as_real(a: nat, b: nat)
    ensures
        (a * b) as real == a as real * b as real,
    decreases b,
{
    if b == 0 {
        assert(a * b == 0) by {
            vstd::arithmetic::mul::lemma_mul_basics(a as int);
        }
        assert(a as real * 0real == 0real);
    } else {
        let d = (b - 1) as nat;
        lemma_product_as_real(a, d);
        lemma_mul_is_distributive_add(a as int, d as int, 1);
        assert(a * 1 == a) by {
            vstd::arithmetic::mul::lemma_mul_basics(a as int);
        }
        assert(a * b == a * d + a);
        lemma_real_distrib(a as real, d as real, 1real);
        assert(a as real * 1real == a as real);
        assert(b as real == d as real + 1real);
    }
}

/// A product with a part of 1 is the quotient.
proof fn lemma_over(x: real, y: real)
    requires
        y > 0real,
    ensures
        x * (1real / y) == x / y,
{
    let part = 1real / y;
    lemma_quotient_times(1real, y);
    lemma_real_mul_assoc(x, part, y);
    assert((x * part) * y == x * 1real);
    lemma_quotient_multiple(x * part, y);
}

/// **The operator reads the bits of a setting as the format does**, and from the bits of 1 on it is
/// at least 1.
proof fn lemma_f32_read(b: nat)
    requires
        b < 0x7F80_0000,
    ensures
        is_f32(b as int, f32_value(b)),
        b >= 0x3F80_0000 ==> f32_value(b) >= 1real,
{
    lemma2_to64();
    let (e, m) = (b / 0x80_0000, b % 0x80_0000);
    let l = f32_layout();
    assert(b == e * 0x80_0000 + m && e <= 254);
    assert(pow2(l.man_bits) == 0x80_0000 && pow2(l.exp_bits) == 0x100);
    assert(pow2(l.man_bits + l.exp_bits) == 0x8000_0000);
    assert(exp_field(l, b) == e);
    if e == 0 {
        lemma_pow2_pos(149);
        assert(pow2_real(-149) == 1real / (pow2(149) as real));
        lemma_over(m as real, pow2(149) as real);
        if m == 0 {
            lemma_zero_over(pow2(149) as real);
        }
    } else {
        let mant: nat = m + 0x80_0000;
        if e >= 150 {
            let y = pow2((e - 150) as nat);
            lemma_pow2_pos((e - 150) as nat);
            lemma_product_as_real(mant, y);
            let (x, z) = (mant as real, y as real);
            assert(pow2_real(e - 127 - 23) == z);
            // At least `mant`.
            lemma_real_mul_nonneg(x, z - 1real);
            lemma_real_distrib(x, z - 1real, 1real);
            assert(x * z == x * (z - 1real) + x);
        } else {
            let y = pow2((150 - e) as nat);
            lemma_pow2_pos((150 - e) as nat);
            let (x, z) = (mant as real, y as real);
            assert(pow2_real(e - 127 - 23) == 1real / z);
            lemma_over(x, z);
            if b >= 0x3F80_0000 {
                assert(e >= 127);
                if e > 127 {
                    lemma_pow2_strictly_increases((150 - e) as nat, 23);
                }
                assert(x >= z);
                // Were it below 1, so would `mant` be below the divisor.
                lemma_quotient_times(x, z);
                let q = x / z;
                if q < 1real {
                    lemma_real_mul_pos(z, 1real - q);
                    lemma_real_distrib(z, 1real - q, q);
                    lemma_real_mul_comm(q, z);
                    assert(1real - q + q == 1real);
                    assert(z * 1real == z);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- The weights
/// Of two logits the larger has at least the weight of the other.
proof fn lemma_weight_rises(l: Seq<real>, c: CutNumbers, u: int, t: int)
    requires
        c.temp > 0real,
        l[u] >= l[t],
    ensures
        weight_at(l, c, u) >= weight_at(l, c, t),
{
    let (a, b) = (l[u] - c.top, l[t] - c.top);
    let (x, y) = (a / c.temp, b / c.temp);
    lemma_quotient_times(a, c.temp);
    lemma_quotient_times(b, c.temp);
    if y > x {
        lemma_real_mul_pos(y - x, c.temp);
        lemma_real_mul_comm(y - x, c.temp);
        lemma_real_distrib(c.temp, y - x, x);
        lemma_real_mul_comm(y, c.temp);
        lemma_real_mul_comm(x, c.temp);
        assert(y - x + x == y);
    }
    assert(y <= x);
    axiom_exp_does_not_fall(y, x);
}

/// Each weight is above 0 and at most 1, which is the largest logit's.
proof fn lemma_weights(l: Seq<real>, c: CutNumbers)
    requires
        c.temp > 0real,
        forall|u: int| 0 <= u < l.len() ==> #[trigger] l[u] <= c.top,
        exists|m: int| 0 <= m < l.len() && #[trigger] l[m] == c.top,
    ensures
        forall|u: int|
            0 <= u < l.len() ==> 0real < #[trigger] weight_at(l, c, u) <= 1real && (l[u] == c.top
                ==> weight_at(l, c, u) == 1real),
{
    let m = choose|m: int| 0 <= m < l.len() && #[trigger] l[m] == c.top;
    lemma_exp_of_none();
    lemma_zero_over(c.temp);
    assert(l[m] - c.top == 0real);
    assert(weight_at(l, c, m) == 1real);
    assert forall|u: int| 0 <= u < l.len() implies 0real < #[trigger] weight_at(l, c, u) <= 1real
        && (l[u] == c.top ==> weight_at(l, c, u) == 1real) by {
        axiom_exp_pos((l[u] - c.top) / c.temp);
        lemma_weight_rises(l, c, m, u);
    }
}

/// A weight's units: from 0 to 2^40, and less than one of them is lost.
proof fn lemma_units(l: Seq<real>, c: CutNumbers)
    requires
        forall|u: int| 0 <= u < l.len() ==> 0real < #[trigger] weight_at(l, c, u) <= 1real,
    ensures
        forall|u: int|
            0 <= u < l.len() ==> {
                let n = #[trigger] units_at(l, c)(u);
                0 <= n <= 0x100_0000_0000 && n as real <= weight_at(l, c, u) * 1099511627776real
                    && weight_at(l, c, u) * 1099511627776real <= n as real + 1real
            },
{
}

// ---------------------------------------------------------------- Sums over a part of the tokens
/// What stands before an earlier token is no more than before a later one.
proof fn lemma_sum_grows(
    l: Seq<real>,
    among: spec_fn(int) -> bool,
    measure: spec_fn(int) -> int,
    u: int,
    t: int,
    n: int,
)
    requires
        is_before(l, u, t),
        forall|k: int| 0 <= k < n ==> 0 <= #[trigger] measure(k),
    ensures
        sum_before(l, among, measure, u, n) <= sum_before(l, among, measure, t, n),
    decreases n,
{
    if n > 0 {
        lemma_sum_grows(l, among, measure, u, t, n - 1);
        assert(measure(n - 1) >= 0);
        assert(is_before(l, n - 1, u) ==> is_before(l, n - 1, t));
    }
}

/// A sum before a token is not below 0, and no more than the sum of all, which is at most the
/// largest measure for each token. Nothing stands before a token where nothing is ranked before it.
pub proof fn lemma_sums_within(
    l: Seq<real>,
    among: spec_fn(int) -> bool,
    measure: spec_fn(int) -> int,
    t: int,
    n: int,
    most: int,
)
    requires
        0 <= n && 0 <= most,
        forall|k: int| 0 <= k < n ==> 0 <= #[trigger] measure(k) <= most,
    ensures
        0 <= sum_before(l, among, measure, t, n) <= sum_among(among, measure, n) <= n * most,
        (forall|k: int| 0 <= k < n ==> !#[trigger] is_before(l, k, t)) ==> sum_before(
            l,
            among,
            measure,
            t,
            n,
        ) == 0,
    decreases n,
{
    if n > 0 {
        lemma_sums_within(l, among, measure, t, n - 1, most);
        assert(0 <= measure(n - 1) <= most);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(most, n - 1, 1);
        assert(n * most == (n - 1) * most + most);
    } else {
        vstd::arithmetic::mul::lemma_mul_basics(most);
    }
}

/// The tokens `p` are no more than those of `among` before `t`, if each of them is one of these.
proof fn lemma_count_within(
    l: Seq<real>,
    p: spec_fn(int) -> bool,
    among: spec_fn(int) -> bool,
    t: int,
    n: nat,
)
    requires
        forall|u: int| 0 <= u < n && #[trigger] p(u) ==> among(u) && is_before(l, u, t),
    ensures
        count_below(n, p) <= sum_before(l, among, one_each_token(), t, n as int),
    decreases n,
{
    if n > 0 {
        lemma_count_within(l, p, among, t, (n - 1) as nat);
    }
}

/// The weight of a part of the tokens is no more than that of all of them.
proof fn lemma_mass_within(
    n: nat,
    w: spec_fn(int) -> real,
    p: spec_fn(int) -> bool,
    q: spec_fn(int) -> bool,
)
    requires
        forall|u: int| 0 <= u < n ==> #[trigger] w(u) >= 0real,
        forall|u: int| 0 <= u < n && #[trigger] p(u) ==> q(u),
    ensures
        mass_below(n, w, p) <= mass_below(n, w, q),
    decreases n,
{
    if n > 0 {
        lemma_mass_within((n - 1) as nat, w, p, q);
        assert(w(n - 1) >= 0real);
    }
}

/// And it is less by the weight of a token that the part has not.
proof fn lemma_mass_lacks(
    n: nat,
    w: spec_fn(int) -> real,
    p: spec_fn(int) -> bool,
    q: spec_fn(int) -> bool,
    t: int,
)
    requires
        0 <= t < n && q(t) && !p(t),
        forall|u: int| 0 <= u < n ==> #[trigger] w(u) >= 0real,
        forall|u: int| 0 <= u < n && #[trigger] p(u) ==> q(u),
    ensures
        mass_below(n, w, p) + w(t) <= mass_below(n, w, q),
    decreases n,
{
    let d = (n - 1) as nat;
    assert(w(n - 1) >= 0real);
    if t < n - 1 {
        lemma_mass_lacks(d, w, p, q, t);
    } else {
        lemma_mass_within(d, w, p, q);
    }
}

/// The weight before `t` is less than its units and one more a token.
proof fn lemma_units_before(
    l: Seq<real>,
    c: CutNumbers,
    p: spec_fn(int) -> bool,
    among: spec_fn(int) -> bool,
    w: spec_fn(int) -> real,
    t: int,
    n: nat,
)
    requires
        n <= l.len(),
        forall|u: int| 0 <= u < l.len() ==> 0real < #[trigger] weight_at(l, c, u) <= 1real,
        forall|u: int| 0 <= u < n ==> #[trigger] w(u) == weight_at(l, c, u),
        forall|u: int| 0 <= u < n && #[trigger] p(u) ==> among(u) && is_before(l, u, t),
    ensures
        mass_below(n, w, p) * 1099511627776real <= sum_before(
            l,
            among,
            units_at(l, c),
            t,
            n as int,
        ) as real + n as real,
    decreases n,
{
    if n > 0 {
        lemma_units_before(l, c, p, among, w, t, (n - 1) as nat);
        lemma_units(l, c);
        assert(w(n - 1) == weight_at(l, c, n - 1));
        assert(0 <= units_at(l, c)(n - 1));
    }
}

/// The units of some tokens are no more than their weight.
proof fn lemma_units_among(
    l: Seq<real>,
    c: CutNumbers,
    among: spec_fn(int) -> bool,
    w: spec_fn(int) -> real,
    n: nat,
)
    requires
        n <= l.len(),
        forall|u: int| 0 <= u < l.len() ==> 0real < #[trigger] weight_at(l, c, u) <= 1real,
        forall|u: int| 0 <= u < n ==> #[trigger] w(u) == weight_at(l, c, u),
    ensures
        sum_among(among, units_at(l, c), n as int) as real <= mass_below(n, w, among)
            * 1099511627776real,
    decreases n,
{
    if n > 0 {
        lemma_units_among(l, c, among, w, (n - 1) as nat);
        lemma_units(l, c);
        assert(w(n - 1) == weight_at(l, c, n - 1));
        assert(0 <= units_at(l, c)(n - 1));
    }
}

// ---------------------------------------------------------------- The three cuts
/// What the proof knows of one row: the largest logit is `c`'s, and the operator's cuts `o` are
/// read off the same bits.
spec fn same_cuts(l: Seq<real>, c: CutNumbers, o: SampleCuts) -> bool {
    &&& 1 <= l.len() <= 0x10_0000 && o.vocab == l.len()
    &&& c.top == l[first_max(l, l.len()) as int]
    &&& c.temp == o.temp && c.temp > 0real
    &&& 0real <= o.min_p <= 1real && o.min_p <= c.least
    &&& c.most >= 1 && (0real < o.top_k < 2147483648real ==> c.most as real == o.top_k)
    &&& c.share == o.top_p && c.share > 0real && (c.whole ==> c.share >= 1real)
}

/// The operator's weights are these, from 0 to 1.
proof fn lemma_same_weights(l: Seq<real>, c: CutNumbers, o: SampleCuts)
    requires
        same_cuts(l, c, o),
    ensures
        forall|u: int| #[trigger] cut_weight(o, l, u) == weight_at(l, c, u),
        forall|u: int|
            0 <= u < l.len() ==> 0real < #[trigger] weight_at(l, c, u) <= 1real && l[u] <= c.top
                && (l[u] == c.top ==> weight_at(l, c, u) == 1real),
        0 <= first_max(l, l.len()) < l.len(),
{
    lemma_first_max_top(l, l.len());
    lemma_weights(l, c);
}

/// **Min-p.** What passes here may pass by the operator, and so does all that is ranked before it.
proof fn lemma_min_p(l: Seq<real>, c: CutNumbers, o: SampleCuts, t: int)
    requires
        same_cuts(l, c, o),
        0 <= t < l.len() && by_weight(l, c)(t),
    ensures
        may_pass_min_p(o, l, t),
        forall|u: int| 0 <= u < l.len() && #[trigger] is_before(l, u, t) ==> by_weight(l, c)(u),
{
    lemma_same_weights(l, c, o);
    let band = sample_cut_band();
    assert(band == 1real / 32768real);
    lemma_real_mul_comm(o.min_p, 1real - band);
    lemma_real_mul_shrinks(1real - band, o.min_p);
    let least = o.min_p * (1real - band);
    assert(least <= o.min_p);
    assert(cut_weight(o, l, first_max(l, o.vocab) as int) == 1real);
    assert(least * 1real == least);
    assert forall|u: int| 0 <= u < l.len() && #[trigger] is_before(l, u, t) implies by_weight(l, c)(
        u,
    ) by {
        lemma_weight_rises(l, c, u, t);
    }
}

/// **Top-k.** What it leaves here may be left by the operator, and so is all that is ranked before.
proof fn lemma_top_k(l: Seq<real>, c: CutNumbers, o: SampleCuts, t: int)
    requires
        same_cuts(l, c, o),
        0 <= t < l.len() && by_count(l, c)(t),
    ensures
        may_survive(o, l, t),
        forall|u: int| 0 <= u < l.len() && #[trigger] is_before(l, u, t) ==> by_count(l, c)(u),
{
    let (among, ones, n) = (by_weight(l, c), one_each_token(), l.len() as int);
    lemma_min_p(l, c, o, t);
    let above = sure_above(o, l, t);
    assert forall|u: int| 0 <= u < n && #[trigger] above(u) implies among(u) && is_before(
        l,
        u,
        t,
    ) by {
        assert(ranks_above(l, u, t) == is_before(l, u, t));
    }
    lemma_count_within(l, above, among, t, l.len());
    assert forall|u: int| 0 <= u < l.len() && #[trigger] is_before(l, u, t) implies by_count(l, c)(
        u,
    ) by {
        lemma_sum_grows(l, among, ones, u, t, n);
    }
}

/// The first largest logit is kept by all three, and its weight is in what top-p compares with.
proof fn lemma_largest_is_kept(l: Seq<real>, c: CutNumbers, o: SampleCuts)
    requires
        same_cuts(l, c, o),
    ensures
        by_count(l, c)(first_max(l, l.len()) as int),
        is_kept(l, c, first_max(l, l.len()) as int),
{
    let (m, n) = (first_max(l, l.len()) as int, l.len() as int);
    lemma_same_weights(l, c, o);
    lemma_first_max_top(l, l.len());
    assert forall|k: int| 0 <= k < n implies !#[trigger] is_before(l, k, m) by {}
    assert(by_weight(l, c)(m));
    lemma_sums_within(l, by_weight(l, c), one_each_token(), m, n, 1);
    assert(by_count(l, c)(m));
    lemma_units(l, c);
    lemma_sums_within(l, by_count(l, c), units_at(l, c), m, n, 0x100_0000_0000);
}

/// The sums of top-p. Of a weight `all` of at least 1 the units `total` are counted; before a token
/// stand `sum` units, below the limit, and a weight `before`, of which less than a unit is lost for
/// each of `n` tokens. Then `before` is below the share with the band.
proof fn lemma_band(before: real, all: real, share: real, sum: int, total: int, n: int)
    requires
        all >= 1real && share > 0real,
        0 <= sum && 0 <= total && 0 <= n <= 0x10_0000,
        total as real <= all * 1099511627776real,
        before * 1099511627776real <= sum as real + n as real,
        sum < 1 || sum < (share * (total as real)).floor(),
    ensures
        before < (share + sample_cut_band()) * all,
{
    let (t, band) = (total as real, sample_cut_band());
    assert(band == 1real / 32768real);
    lemma_real_mul_nonneg(share, t);
    assert(sum as real <= share * t);
    // `share t` is at most the share of all units, `(share all) 2^40`.
    let units = all * 1099511627776real;
    lemma_real_mul_nonneg(share, units - t);
    lemma_real_distrib(share, units - t, t);
    assert(units - t + t == units);
    lemma_real_mul_assoc(share, all, 1099511627776real);
    let x = share * all;
    assert(sum as real <= x * 1099511627776real);
    // The band of all is at least the band of 1.
    lemma_real_mul_nonneg(band, all - 1real);
    lemma_real_distrib(band, all - 1real, 1real);
    assert(all - 1real + 1real == all);
    assert(band * 1real == band);
    lemma_real_mul_comm(share + band, all);
    lemma_real_distrib(all, share, band);
    lemma_real_mul_comm(all, share);
    lemma_real_mul_comm(all, band);
    assert((share + band) * all == x + band * all);
}

/// **Top-p**, and with it all three.
proof fn lemma_cuts_keep(l: Seq<real>, c: CutNumbers, o: SampleCuts, t: int)
    requires
        same_cuts(l, c, o),
        is_kept(l, c, t),
    ensures
        cuts_keep(o, l, t),
{
    let (n, m) = (l.len(), first_max(l, l.len()) as int);
    let (left, above) = (by_count(l, c), sure_above(o, l, t));
    let (wt, some) = (|u: int| cut_weight(o, l, u), |u: int| may_survive(o, l, u));
    lemma_same_weights(l, c, o);
    lemma_top_k(l, c, o, t);
    lemma_largest_is_kept(l, c, o);
    assert forall|u: int| 0 <= u < n implies #[trigger] wt(u) >= 0real by {}
    assert forall|u: int| 0 <= u < n && #[trigger] left(u) implies some(u) by {
        lemma_top_k(l, c, o, u);
    }
    assert forall|u: int| 0 <= u < n && #[trigger] above(u) implies left(u) && some(u) && is_before(
        l,
        u,
        t,
    ) by {
        assert(ranks_above(l, u, t) == is_before(l, u, t));
    }
    let (before, all) = (mass_below(n, wt, above), mass_below(n, wt, some));
    assert(sample_cut_band() == 1real / 32768real);
    if c.whole {
        assert(some(t) && !above(t));
        lemma_mass_lacks(n, wt, above, some, t);
        lemma_mass_has(n, wt, some, t);
        lemma_real_mul_nonneg(c.share + sample_cut_band() - 1real, all);
        lemma_real_mul_comm(c.share + sample_cut_band() - 1real, all);
        lemma_real_mul_comm(c.share + sample_cut_band(), all);
        lemma_real_distrib(all, c.share + sample_cut_band() - 1real, 1real);
        assert(c.share + sample_cut_band() - 1real + 1real == c.share + sample_cut_band());
    } else {
        let kept = mass_below(n, wt, left);
        lemma_mass_has(n, wt, left, m);
        lemma_mass_within(n, wt, left, some);
        lemma_units(l, c);
        lemma_sums_within(l, left, units_at(l, c), t, n as int, 0x100_0000_0000);
        lemma_units_before(l, c, above, left, wt, t, n);
        lemma_units_among(l, c, left, wt, n);
        let sum = sum_before(l, left, units_at(l, c), t, n as int);
        lemma_band(before, kept, c.share, sum, units_in_all(l, c), n as int);
        lemma_real_mul_nonneg(c.share + sample_cut_band(), all - kept);
        lemma_real_distrib(c.share + sample_cut_band(), all - kept, kept);
        assert(all - kept + kept == all);
    }
}

// ---------------------------------------------------------------- What a program can use
/// The exponential is 1 at 0, since it is above 0 and its own square there.
pub proof fn lemma_exp_of_none()
    ensures
        exp(0real) == 1real,
{
    let x = exp(0real);
    axiom_exp_pos(0real);
    assert(0real + 0real == 0real);
    axiom_exp_adds(0real, 0real);
    assert(x * x == x);
    if x > 1real {
        lemma_real_mul_pos(x, x - 1real);
        lemma_real_distrib(x, x - 1real, 1real);
        assert(x - 1real + 1real == x);
    } else if x < 1real {
        lemma_real_mul_pos(x, 1real - x);
        lemma_real_distrib(x, 1real - x, x);
        assert(1real - x + x == 1real);
    }
}

/// The temperature and top-p are above 0, and where top-p cuts it is at most 1.
pub proof fn lemma_cut_numbers(b: Seq<int>, c: CutNumbers)
    requires
        asks_cuts(b, c),
    ensures
        c.temp > 0real && c.share > 0real,
        !c.whole ==> c.share <= 1real,
{
    reveal(asks_cuts);
    lemma_f32_value(b[0] as nat);
    lemma_f32_value(b[2] as nat);
    lemma_f32_read(b[0] as nat);
    lemma_f32_read(b[2] as nat);
}

/// **There are such numbers** for every row that is not greedy, has a candidate and no temperature
/// between 0 and 2^-126.
pub proof fn lemma_cuts_of(b: Seq<int>, top: real) -> (c: CutNumbers)
    requires
        0x80_0000 <= b[0] < 0x7F80_0000 && b[1] != 1 && 0 < b[2] < 0x7F80_0000,
        0 <= b[3] <= 0x3F80_0000 || b[3] >= 0x7F80_0000,
    ensures
        asks_cuts(b, c) && c.top == top,
{
    reveal(asks_cuts);
    lemma_f32_read(b[0] as nat);
    lemma_f32_read(b[2] as nat);
    let low = b[3] <= 0x3F80_0000;
    if low {
        lemma_f32_read(b[3] as nat);
    }
    CutNumbers {
        top,
        temp: f32_value(b[0] as nat),
        least: if low {
            f32_value(b[3] as nat)
        } else {
            0real
        },
        most: if 1 <= b[1] < 0x8000_0000 {
            b[1]
        } else {
            i32::MAX as int
        },
        share: f32_value(b[2] as nat),
        whole: b[2] >= 0x3F80_0000,
    }
}

/// The operator's cuts for these settings.
proof fn lemma_cuts_asked(l: Seq<real>, s: Tensor, b: Seq<int>, c: CutNumbers) -> (o: SampleCuts)
    requires
        1 <= l.len() <= 0x10_0000 && c.top == l[first_max(l, l.len()) as int],
        are_words(s, b) && asks_cuts(b, c),
    ensures
        same_cuts(l, c, o),
        !greedy(s) && !no_candidate(s),
        forall|t: int| #[trigger] cuts_keep(o, l, t) ==> allowed(l.len(), l, s, t),
{
    reveal(asks_cuts);
    lemma_exp_of_none();
    let (tb, pb, mb) = (b[0] as nat, b[2] as nat, b[3] as nat);
    let o = sample_cuts(l.len(), s, tb, pb, mb);
    assert(s[0] == b[0] as real && s[1] == b[1] as real && s[2] == b[2] as real && s[3]
        == b[3] as real);
    assert(settings_bits(s, tb, pb, mb));
    lemma_f32_value(tb);
    lemma_f32_value(pb);
    lemma_f32_value(mb);
    lemma_f32_read(tb);
    lemma_f32_read(pb);
    if mb < 0x7F80_0000 {
        lemma_f32_read(mb);
    }
    assert forall|t: int| #[trigger] cuts_keep(o, l, t) implies allowed(l.len(), l, s, t) by {
        assert(settings_bits(s, tb, pb, mb) && cuts_keep(
            sample_cuts(l.len(), s, tb, pb, mb),
            l,
            t,
        ));
    }
    o
}

/// **A token that a program's three cuts keep is one that the operator accepts**, for a row that is
/// not greedy and has a candidate. Which of them it is, is not said.
pub proof fn theorem_kept_is_allowed(
    l: Tensor,
    s: Tensor,
    p: Tensor,
    b: Seq<int>,
    c: CutNumbers,
    t: int,
)
    requires
        1 <= l.len() <= 0x10_0000 && c.top == l[first_max(l, l.len()) as int],
        are_words(s, b) && asks_cuts(b, c) && p.len() == 1,
        is_kept(l, c, t),
    ensures
        Sample::decides(seq![l.len()], seq![seq![l], seq![s], seq![p]], seq![t as real]),
{
    let o = lemma_cuts_asked(l, s, b, c);
    lemma_cuts_keep(l, c, o, t);
    let ins = seq![seq![l], seq![s], seq![p]];
    assert(shapes_ok(l.len(), ins));
    assert(Sample::wf(seq![l.len()]));
    assert(allowed(l.len(), l, s, t));
    assert(seq![t as real][0] == t as real);
}

/// **They keep one, the first of the largest logits**, so a race among the kept has a winner.
pub proof fn theorem_one_is_kept(l: Tensor, s: Tensor, b: Seq<int>, c: CutNumbers)
    requires
        1 <= l.len() <= 0x10_0000 && c.top == l[first_max(l, l.len()) as int],
        are_words(s, b) && asks_cuts(b, c),
    ensures
        is_kept(l, c, first_max(l, l.len()) as int),
{
    let o = lemma_cuts_asked(l, s, b, c);
    lemma_largest_is_kept(l, c, o);
}

/// **No number on the way leaves its type**: a weight is from above 0 to 1, its units from 0 to
/// 2^40, and all sums of a row together at most 2^60.
pub proof fn lemma_units_fit(l: Tensor, s: Tensor, b: Seq<int>, c: CutNumbers)
    requires
        1 <= l.len() <= 0x10_0000 && c.top == l[first_max(l, l.len()) as int],
        are_words(s, b) && asks_cuts(b, c),
    ensures
        forall|t: int|
            0 <= t < l.len() ==> 0real < #[trigger] weight_at(l, c, t) <= 1real && 0 <= units_at(
                l,
                c,
            )(t) <= 0x100_0000_0000,
        0 <= units_in_all(l, c) <= 0x1000_0000_0000_0000,
{
    let o = lemma_cuts_asked(l, s, b, c);
    lemma_same_weights(l, c, o);
    lemma_units(l, c);
    assert forall|t: int| 0 <= t < l.len() implies 0real < #[trigger] weight_at(l, c, t) <= 1real
        && 0 <= units_at(l, c)(t) <= 0x100_0000_0000 by {
        assert(units_at(l, c)(t) <= 0x100_0000_0000);
    }
    lemma_sums_within(l, by_count(l, c), units_at(l, c), 0, l.len() as int, 0x100_0000_0000);
}

/// The settings of the worked example: temperature 1, the two first tokens, all of the weight.
spec fn example_words() -> Seq<int> {
    seq![0x3F80_0000, 2, 0x3F80_0000, 0, 0, 0, 0]
}

/// **A worked example**: three equal logits and a top-k of 2. The conditions of the theorem hold
/// together, the first two tokens are kept, and the third is neither kept nor allowed. So a program
/// that keeps one token too many is refused by the operator.
proof fn example_two_of_three(l: Tensor, s: Tensor)
    requires
        l.len() == 3 && l[0] == l[1] && l[1] == l[2],
        are_words(s, example_words()),
    ensures
        ({
            let c = CutNumbers {
                top: l[0],
                temp: 1real,
                least: 0real,
                most: 2,
                share: 1real,
                whole: true,
            };
            &&& c.top == l[first_max(l, l.len()) as int] && asks_cuts(example_words(), c)
            &&& is_kept(l, c, 0) && is_kept(l, c, 1) && !is_kept(l, c, 2)
        }),
        !allowed(3, l, s, 2),
{
    reveal(asks_cuts);
    let b = example_words();
    let one = 0x3F80_0000nat;
    lemma_exp_of_none();
    let c = CutNumbers { top: l[0], temp: 1real, least: 0real, most: 2, share: 1real, whole: true };
    lemma_f32_value(one);
    lemma_f32_read(one);
    lemma_f32_read(0);
    assert(f32_value(one) == 1real && f32_value(0) == 0real);
    reveal_with_fuel(first_max, 3);
    assert(first_max(l, 3) == 0);
    assert(asks_cuts(b, c));
    reveal_with_fuel(sum_before, 4);
    lemma_weights(l, c);
    let first = by_weight(l, c);
    assert(first(0) && first(1) && first(2));
    assert(by_count(l, c)(0) && by_count(l, c)(1) && !by_count(l, c)(2));
    lemma_units(l, c);
    assert(units_at(l, c)(0) <= 0x100_0000_0000);
    assert forall|tb: nat, pb: nat, mb: nat| #[trigger]
        settings_bits(s, tb, pb, mb) implies !cuts_keep(sample_cuts(3, s, tb, pb, mb), l, 2) by {
        assert(s[0] == b[0] as real && s[1] == b[1] as real && s[2] == b[2] as real && s[3]
            == b[3] as real);
        assert(tb == one && pb == one && mb == 0);
        let o = sample_cuts(3, s, tb, pb, mb);
        assert(o.min_p == 0real && o.top_k == 2real);
        assert(0real * (1real + sample_cut_band()) == 0real);
        assert(0real * cut_weight(o, l, 0) == 0real);
        axiom_exp_pos((l[0] - l[0]) / o.temp);
        let above = sure_above(o, l, 2);
        assert(above(0) && above(1));
        reveal_with_fuel(count_below, 4);
        assert(count_below(3, above) == 2);
    }
}

/// **So the operator refuses the third of three equal logits where top-k is 2**, for proofs outside
/// this crate that a program which keeps one token too many is no right one.
pub proof fn lemma_one_too_many_refused(l: Tensor, s: Tensor, p: Tensor)
    requires
        l.len() == 3 && l[0] == l[1] && l[1] == l[2],
        are_words(s, seq![0x3F80_0000, 2, 0x3F80_0000, 0, 0, 0, 0]),
    ensures
        !Sample::decides(seq![3], seq![seq![l], seq![s], seq![p]], seq![2real]),
{
    lemma_exp_of_none();
    let b = example_words();
    example_two_of_three(l, s);
    assert(s[0] == b[0] as real && s[1] == b[1] as real && s[2] == b[2] as real && s[3]
        == b[3] as real);
    let ins = seq![seq![l], seq![s], seq![p]];
    assert(ins[0][0] == l && ins[1][0] == s);
    assert(!greedy(s) && !no_candidate(s));
    if Sample::decides(seq![3], ins, seq![2real]) {
        let t = choose|t: int| #[trigger] allowed(3, l, s, t) && seq![2real][0] == t as real;
        assert(t == 2);
    }
}

} // verus!
