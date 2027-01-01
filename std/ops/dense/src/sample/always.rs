//! **The sampler always has an acceptable result** (`lemma_sample_has`), for every row of logits
//! and any settings that are the numbers of `u32` words, whatever they say. It is -1 where the
//! settings leave no candidate outside greedy decoding, and otherwise the index of the first
//! largest logit. Outside greedy decoding the cuts may keep that token because its weight is the
//! largest, no token ranks above it, and its own weight is part of the weight that top-p compares
//! with. So a contract over `Sample` can be met from every memory in which its inputs have values.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_real_mul_pos, lemma_real_mul_shrinks};
#[cfg(verus_keep_ghost)]
use coral_math::vector::lemma_quotient_sign;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_pos, exp};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_strictly_positive;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, lemma_pow2_pos, lemma_pow2_strictly_increases, pow2};
use vstd::prelude::*;

verus! {

/// The element at `first_max` is a largest one, and the first of them.
pub(super) proof fn lemma_first_max_top(l: Seq<real>, n: nat)
    requires
        1 <= n <= l.len(),
    ensures
        first_max(l, n) < n,
        forall|u: int| 0 <= u < n ==> #[trigger] l[u] <= l[first_max(l, n) as int],
        forall|u: int| 0 <= u < first_max(l, n) ==> #[trigger] l[u] < l[first_max(l, n) as int],
    decreases n,
{
    if n > 1 {
        lemma_first_max_top(l, (n - 1) as nat);
    }
}

/// Where no index satisfies `p`, the count and the weight are 0.
proof fn lemma_none_below(n: nat, w: spec_fn(int) -> real, p: spec_fn(int) -> bool)
    requires
        forall|u: int| 0 <= u < n ==> !#[trigger] p(u),
    ensures
        count_below(n, p) == 0,
        mass_below(n, w, p) == 0real,
    decreases n,
{
    if n > 0 {
        lemma_none_below((n - 1) as nat, w, p);
    }
}

/// The weight of a set is not negative, and is at least that of any of its members.
pub(super) proof fn lemma_mass_has(n: nat, w: spec_fn(int) -> real, p: spec_fn(int) -> bool, t: int)
    requires
        forall|u: int| 0 <= u < n ==> #[trigger] w(u) >= 0real,
    ensures
        mass_below(n, w, p) >= 0real,
        0 <= t < n && p(t) ==> mass_below(n, w, p) >= w(t),
    decreases n,
{
    if n > 0 {
        lemma_mass_has((n - 1) as nat, w, p, t);
        assert(w(n - 1) >= 0real);
    }
}

/// An f32 setting is never negative. One whose bits are at most those of 1 is at most 1, and a
/// positive finite one is above 0.
pub(super) proof fn lemma_f32_value(b: nat)
    ensures
        f32_value(b) >= 0real,
        b <= 0x3f80_0000 ==> f32_value(b) <= 1real,
        0 < b < 0x7f80_0000 ==> f32_value(b) > 0real,
{
    if b < 0x7f80_0000 {
        let (e, m) = (b / 0x80_0000, b % 0x80_0000);
        let mant: nat = if e == 0 {
            m
        } else {
            m + 0x80_0000
        };
        let sh: nat = if e == 0 {
            1
        } else {
            e
        };
        lemma_fundamental_div_mod(b as int, 0x80_0000);
        assert(b == e * 0x80_0000 + m);
        assert(b > 0 ==> mant > 0);
        if sh >= 150 {
            let y = pow2((sh - 150) as nat);
            lemma_pow2_pos((sh - 150) as nat);
            if mant > 0 {
                lemma_mul_strictly_positive(mant as int, y as int);
            }
        } else {
            let y = pow2((150 - sh) as nat);
            lemma_pow2_pos((150 - sh) as nat);
            let (x, z) = (mant as real, y as real);
            assert(z > 0real && x >= 0real);
            lemma_quotient_sign(x, z);
            if b <= 0x3f80_0000 {
                lemma2_to64();
                assert(e <= 127);
                assert(e == 127 ==> m == 0);
                if e < 127 && 150 - sh > 24 {
                    lemma_pow2_strictly_increases(24, (150 - sh) as nat);
                }
                assert(mant <= y);
                assert(x / z <= 1real);
            }
        }
    }
}

/// **The first largest logit is one that the cuts may keep**, at a positive temperature, a top-p of
/// at least 0 and a min-p of at most 1.
proof fn lemma_largest_kept(c: SampleCuts, l: Seq<real>)
    requires
        1 <= c.vocab == l.len(),
        c.temp > 0real && c.top_p >= 0real && 0real <= c.min_p <= 1real,
    ensures
        cuts_keep(c, l, first_max(l, c.vocab) as int),
{
    let (n, t) = (c.vocab, first_max(l, c.vocab) as int);
    lemma_first_max_top(l, n);
    let (above, wt, some) = (
        sure_above(c, l, t),
        |u: int| cut_weight(c, l, u),
        |u: int| may_survive(c, l, u),
    );
    assert forall|u: int| 0 <= u < n implies #[trigger] wt(u) >= 0real by {
        axiom_exp_pos((l[u] - l[t]) / c.temp);
    }
    let w = cut_weight(c, l, t);
    axiom_exp_pos((l[t] - l[t]) / c.temp);
    let (band, k) = (sample_cut_band(), c.min_p * (1real - sample_cut_band()));
    assert(band == 1real / 32768real);
    // `min_p (1 - band)` is at most `1 - band`, and so at most 1.
    lemma_real_mul_shrinks(c.min_p, 1real - band);
    assert(k <= 1real);
    lemma_real_mul_shrinks(k, w);
    assert(may_pass_min_p(c, l, t));
    assert forall|u: int| 0 <= u < n implies !#[trigger] above(u) by {
        assert(!ranks_above(l, u, t));
    }
    lemma_none_below(n, wt, above);
    assert(may_survive(c, l, t));
    lemma_mass_has(n, wt, some, t);
    let (mass, p) = (mass_below(n, wt, some), c.top_p + band);
    assert(some(t) && mass >= w);
    lemma_real_mul_pos(p, mass);
}

/// **The first largest logit is an acceptable result**, under settings that are whole numbers of at
/// least 0 and leave a candidate, or ask for greedy decoding.
proof fn lemma_largest_accepted(vocab: nat, l: Tensor, s: Tensor, p: Tensor)
    requires
        1 <= vocab <= MAX_VOCAB && l.len() == vocab && s.len() == SETTINGS_WORDS && p.len() == 1,
        forall|i: int|
            0 <= i < s.len() ==> #[trigger] s[i] >= 0real && s[i] == s[i].floor() as real,
        greedy(s) || !no_candidate(s),
    ensures
        acceptable::<Sample>(
            seq![vocab],
            seq![seq![l], seq![s], seq![p]],
            seq![first_max(l, vocab) as real],
        ),
{
    assert(shapes_ok(vocab, seq![seq![l], seq![s], seq![p]]));
    if !greedy(s) {
        assert(s[0] >= 0real && s[2] >= 0real && s[3] >= 0real);
        let (tb, pb, mb) = (s[0].floor() as nat, s[2].floor() as nat, s[3].floor() as nat);
        assert(settings_bits(s, tb, pb, mb));
        let c = sample_cuts(vocab, s, tb, pb, mb);
        lemma_f32_value(tb);
        lemma_f32_value(pb);
        lemma_f32_value(mb);
        assert(0 < tb < 0x7f80_0000);
        assert(mb <= 0x3f80_0000 || mb >= 0x7f80_0000);
        lemma_largest_kept(c, l);
        assert(allowed(vocab, l, s, first_max(l, vocab) as int));
    }
}

/// **A token whose logit is the largest, and larger than each one before it, is an acceptable
/// result** under any settings with a top-p above 0 and a min-p of at most 1, by the bits of the
/// two (`s[2]` and `s[3]`, `0x3f80_0000` is 1.0).
pub proof fn lemma_sample_largest(vocab: nat, l: Tensor, s: Tensor, p: Tensor, t: nat)
    requires
        1 <= vocab <= MAX_VOCAB && l.len() == vocab && s.len() == SETTINGS_WORDS && p.len() == 1,
        forall|i: int|
            0 <= i < s.len() ==> #[trigger] s[i] >= 0real && s[i] == s[i].floor() as real,
        1real <= s[2] <= 1065353216real && s[3] <= 1065353216real,
        t < vocab && forall|i: int| 0 <= i < t ==> #[trigger] l[i] < l[t as int],
        forall|i: int| 0 <= i < vocab ==> #[trigger] l[i] <= l[t as int],
    ensures
        acceptable::<Sample>(seq![vocab], seq![seq![l], seq![s], seq![p]], seq![t as real]),
{
    lemma_first_max_is(l, vocab, t);
    lemma_largest_accepted(vocab, l, s, p);
}

/// **Every row of logits has an acceptable result**, under any settings that are whole numbers of
/// at least 0, as those of `u32` words are: a token of the vocabulary, or -1.
pub proof fn lemma_sample_has(vocab: nat, l: Tensor, s: Tensor, p: Tensor) -> (t: int)
    requires
        1 <= vocab <= MAX_VOCAB && l.len() == vocab && s.len() == SETTINGS_WORDS && p.len() == 1,
        forall|i: int|
            0 <= i < s.len() ==> #[trigger] s[i] >= 0real && s[i] == s[i].floor() as real,
    ensures
        -1 <= t < vocab,
        acceptable::<Sample>(seq![vocab], seq![seq![l], seq![s], seq![p]], seq![t as real]),
{
    let ins = seq![seq![l], seq![s], seq![p]];
    assert(shapes_ok(vocab, ins));
    lemma_first_max_top(l, vocab);
    let left_none = no_candidate(s);
    if greedy(s) {
        first_max(l, vocab) as int
    } else if left_none {
        assert((-1int) as real == -1real);
        -1
    } else {
        lemma_largest_accepted(vocab, l, s, p);
        first_max(l, vocab) as int
    }
}

} // verus!
