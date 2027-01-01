//! **The `Sample` op** (`coral/sample`): one token from a row of logits, under the request's
//! sampling settings. Its inputs, in the order the served kernel reads them (`sample_bf16`): the
//! logits row (`vocab` values), the request's seven settings words (temperature as f32 bits, top-k
//! as i32, top-p and min-p as f32 bits, the low and high halves of the random stream's number, the
//! seeded flag), and the step's position. Its output is one number: the token, or `-1` when the
//! settings leave no candidate.
//!
//! - `exact` is greedy decoding: where the settings ask for it (temperature at most 0, or top-k 1;
//!   a temperature whose bits are not finite reads as 0), the first index of the largest logit, and
//!   `decides` admits only that value. Elsewhere the op has no single exact value.
//! - Outside greedy, `decides` is `-1` exactly when the settings leave no candidate (top-p at most
//!   0, or min-p above 1: the largest logit's weight is 1; `sample.cuh:399-424`). Otherwise it is a
//!   token the kernel's cuts may keep, in the kernel's order: min-p, then top-k over min-p's
//!   survivors, then top-p over those. Top-k is exact; top-p and min-p are stated up to
//!   `sample_cut_band` (`2^-15`, relative), which covers the kernel's rounding in the weights, sums
//!   and products that both cuts compare. A token that top-p or min-p excludes by more than the
//!   band never satisfies `decides`.
//! - The band is a tested constant, not proved: the tests hold the served kernel's picks against
//!   it. `decides` says nothing about the random draw: which allowed token is picked, and with what
//!   probability, is not claimed.
//! - The inputs are values, so a non-finite logit is outside the op. The kernel answers one with
//!   `-2`, outside its ports' range, where the contract claims nothing. The engine drops any token
//!   that the decode rule does not accept.
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, attr_words, one_each};
use coral_graph_ir::plugin::op::{unlimited_exec, OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{zero_tensor, Tensor};
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_pos, exp};
use coral_spec::model::graph::OpKind;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, pow2};
use vstd::prelude::*;

pub mod always;
pub mod drawn;

verus! {

/// The `Sample` op family. Attribute words: `[vocab]`.
pub struct Sample;

/// How many settings words the op takes.
pub const SETTINGS_WORDS: u64 = 7;

/// The largest vocabulary, `2^22`: the size `sample_cut_band` was derived for, since the weights
/// below `2^-40` that the kernel drops sum to at most `vocab * 2^-40`. Token ids fit an i32.
pub const MAX_VOCAB: u64 = 0x40_0000;

/// One over the relative band that top-p and min-p are stated with, `sample_cut_band`, which is
/// `2^-15` (`3.05e-5`). It has to cover three errors of the kernel:
///
/// - the error in the weights that it compares, twice `2^-16.2`, which is `2.66e-5`;
/// - the weights below `2^-40` that it drops, at most `vocab * 2^-40`;
/// - the f32 rounding of the threshold products, about `6e-8` each.
///
/// At the 262,208 tokens of Gemma 3, the largest vocabulary among the models of `std/models`, the
/// first two add up to `2.68e-5` and leave `3.7e-6`. At `MAX_VOCAB` they add up to `3.04e-5` and
/// leave `1.4e-7`, about two such roundings, so for a vocabulary near that size the roundings must
/// be counted before it is served. A tested constant: the tests hold the served kernel against it.
pub const SAMPLE_CUT_BAND_INVERSE: u64 = 0x8000;

/// The first index of the largest of `l[0 .. n]`.
pub closed spec fn first_max(l: Seq<real>, n: nat) -> nat
    decreases n,
{
    if n <= 1 {
        0
    } else {
        let a = first_max(l, (n - 1) as nat);
        if l[n - 1] > l[a as int] {
            (n - 1) as nat
        } else {
            a
        }
    }
}

/// `first_max` is an index below `n`, for `n` at least 1.
pub proof fn lemma_first_max_range(l: Seq<real>, n: nat)
    requires
        n >= 1,
    ensures
        first_max(l, n) < n,
    decreases n,
{
    if n > 1 {
        lemma_first_max_range(l, (n - 1) as nat);
    }
}

/// The request asks for greedy decoding: temperature at most 0 (zero or negative bits), a
/// temperature whose f32 bits are infinite or NaN (read as 0), or top-k 1.
pub closed spec fn greedy(s: Seq<real>) -> bool {
    let t = s[0];
    t == 0real || t >= 2139095040real || s[1] == 1real
}

/// An f32 setting's bits stand for a value of at most 0: zero, negative, or not finite (read as 0).
pub closed spec fn f32_at_most_zero(b: real) -> bool {
    b == 0real || b >= 2139095040real
}

/// An f32 setting's bits stand for a finite value above 1 (`0x3f800000` is 1.0).
pub closed spec fn f32_above_one(b: real) -> bool {
    1065353216real < b && b < 2139095040real
}

/// The settings leave no candidate outside greedy: top-p at most 0, or min-p above 1.
pub closed spec fn no_candidate(s: Seq<real>) -> bool {
    f32_at_most_zero(s[2]) || f32_above_one(s[3])
}

/// The relative band that top-p and min-p are stated with, `2^-15`.
pub closed spec fn sample_cut_band() -> real {
    1real / (SAMPLE_CUT_BAND_INVERSE as real)
}

/// The value of an f32 setting's bits `b`, as the kernel reads them: the IEEE-754 value of a
/// positive finite f32 (sign bit 0, exponent field below 255), and 0 for anything else (negative,
/// infinite or NaN).
pub closed spec fn f32_value(b: nat) -> real {
    if b >= 0x7f80_0000 {
        0real
    } else {
        let e: nat = b / 0x80_0000;
        let m: nat = b % 0x80_0000;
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
        if mant == 0 {
            0real
        } else if sh >= 150 {
            (mant * pow2((sh - 150) as nat)) as real
        } else {
            mant as real / pow2((150 - sh) as nat) as real
        }
    }
}

/// Min-p's value. A positive subnormal min-p (bits `1 ..= 0x007fffff`) reads as 0, which cuts
/// nothing: the band is relative and does not cover it. Admission refuses such a request
/// (`params_ok`), so a served step never has one.
pub closed spec fn min_p_value(b: nat) -> real {
    if 1 <= b < 0x80_0000 {
        0real
    } else {
        f32_value(b)
    }
}

/// Token `u` ranks above token `t`: a larger logit, or the same logit and a lower index (the
/// kernel's order).
pub closed spec fn ranks_above(l: Seq<real>, u: int, t: int) -> bool {
    l[u] > l[t] || (l[u] == l[t] && u < t)
}

/// How many of the indices `0 .. n` satisfy `p`.
pub closed spec fn count_below(n: nat, p: spec_fn(int) -> bool) -> nat
    decreases n,
{
    if n == 0 {
        0
    } else {
        count_below((n - 1) as nat, p) + if p(n - 1) {
            1nat
        } else {
            0nat
        }
    }
}

/// The sum of `w` over the indices `0 .. n` that satisfy `p`.
pub closed spec fn mass_below(n: nat, w: spec_fn(int) -> real, p: spec_fn(int) -> bool) -> real
    decreases n,
{
    if n == 0 {
        0real
    } else {
        mass_below((n - 1) as nat, w, p) + if p(n - 1) {
            w(n - 1)
        } else {
            0real
        }
    }
}

/// The cuts a row's settings ask for, decoded: the temperature, the top-k word (an i32's bits),
/// top-p and min-p.
pub struct SampleCuts {
    /// The vocabulary.
    pub vocab: nat,
    /// The temperature, positive outside greedy.
    pub temp: real,
    /// The top-k word: on when it is positive as an i32.
    pub top_k: real,
    /// Top-p.
    pub top_p: real,
    /// Min-p; 0 cuts nothing.
    pub min_p: real,
}

/// Token `u`'s weight under the cuts `c`: the exponential of its logit minus the largest one, over
/// the temperature.
pub closed spec fn cut_weight(c: SampleCuts, l: Seq<real>, u: int) -> real {
    exp((l[u] - l[first_max(l, c.vocab) as int]) / c.temp)
}

/// Token `u` may pass min-p: its weight is at least `min_p (1 - band)` times the largest's.
pub closed spec fn may_pass_min_p(c: SampleCuts, l: Seq<real>, u: int) -> bool {
    cut_weight(c, l, u) >= c.min_p * (1real - sample_cut_band()) * cut_weight(
        c,
        l,
        first_max(l, c.vocab) as int,
    )
}

/// Token `u` surely passes min-p: its weight is at least `min_p (1 + band)` times the largest's.
pub closed spec fn sure_pass_min_p(c: SampleCuts, l: Seq<real>, u: int) -> bool {
    cut_weight(c, l, u) >= c.min_p * (1real + sample_cut_band()) * cut_weight(
        c,
        l,
        first_max(l, c.vocab) as int,
    )
}

/// The tokens that surely pass min-p and rank above `t`.
pub closed spec fn sure_above(c: SampleCuts, l: Seq<real>, t: int) -> spec_fn(int) -> bool {
    |u: int| sure_pass_min_p(c, l, u) && ranks_above(l, u, t)
}

/// Top-k may keep `t`: with top-k on (positive as an i32), fewer than top-k tokens that surely pass
/// min-p rank above it. Exact: the kernel ranks by the logits.
pub closed spec fn top_k_keeps(c: SampleCuts, l: Seq<real>, t: int) -> bool {
    0real < c.top_k < 2147483648real ==> (count_below(c.vocab, sure_above(c, l, t)) as real)
        < c.top_k
}

/// Token `u` may survive min-p and top-k.
pub closed spec fn may_survive(c: SampleCuts, l: Seq<real>, u: int) -> bool {
    may_pass_min_p(c, l, u) && top_k_keeps(c, l, u)
}

/// Top-p may keep `t`: the weight ranked above it, over the tokens that surely pass min-p, is below
/// `top_p + band` times the weight of all the tokens that may survive. With top-p at least 1 this
/// always holds for a token that may survive.
pub closed spec fn top_p_keeps(c: SampleCuts, l: Seq<real>, t: int) -> bool {
    mass_below(c.vocab, |u: int| cut_weight(c, l, u), sure_above(c, l, t)) < (c.top_p
        + sample_cut_band()) * mass_below(
        c.vocab,
        |u: int| cut_weight(c, l, u),
        |u: int| may_survive(c, l, u),
    )
}

/// Token `t` is one the kernel's cuts may keep.
pub closed spec fn cuts_keep(c: SampleCuts, l: Seq<real>, t: int) -> bool {
    &&& 0 <= t < c.vocab
    &&& may_survive(c, l, t)
    &&& top_p_keeps(c, l, t)
}

/// The settings words `s` carry the f32 bits `tb` (temperature), `pb` (top-p) and `mb` (min-p).
pub closed spec fn settings_bits(s: Seq<real>, tb: nat, pb: nat, mb: nat) -> bool {
    s[0] == tb as real && s[2] == pb as real && s[3] == mb as real
}

/// The cuts those bits ask for.
pub closed spec fn sample_cuts(vocab: nat, s: Seq<real>, tb: nat, pb: nat, mb: nat) -> SampleCuts {
    SampleCuts {
        vocab,
        temp: f32_value(tb),
        top_k: s[1],
        top_p: f32_value(pb),
        min_p: min_p_value(mb),
    }
}

/// Token `t` is a choice the settings allow outside greedy, with candidates left.
pub closed spec fn allowed(vocab: nat, l: Seq<real>, s: Seq<real>, t: int) -> bool {
    exists|tb: nat, pb: nat, mb: nat| #[trigger]
        settings_bits(s, tb, pb, mb) && cuts_keep(sample_cuts(vocab, s, tb, pb, mb), l, t)
}

/// The inputs have the op's shapes: a logits row of `vocab` values, seven settings words, one
/// position.
pub closed spec fn shapes_ok(vocab: nat, ins: Seq<Seq<Tensor>>) -> bool {
    &&& ins.len() == 3
    &&& ins[0].len() == 1 && ins[0][0].len() == vocab
    &&& ins[1].len() == 1 && ins[1][0].len() == SETTINGS_WORDS
    &&& ins[2].len() == 1 && ins[2][0].len() == 1
}

impl Named for Sample {
    closed spec fn id() -> Seq<char> {
        "coral/sample"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/sample"
    }
}

impl OpSpec for Sample {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(3), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(3), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Decision
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Decision)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x00,
            0x9e,
            0xef,
            0x65,
            0xe7,
            0x68,
            0xc9,
            0x10,
            0x9c,
            0xe8,
            0x4b,
            0xd1,
            0x1a,
            0x6c,
            0x5e,
            0xed,
            0xfd,
            0x84,
            0x0b,
            0x28,
            0x56,
            0x7a,
            0x6a,
            0x9d,
            0x71,
            0xf1,
            0x7a,
            0x05,
            0xab,
            0x05,
            0x46,
            0x43,
        ]
    }

    closed spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 1 && 1 <= w[0] <= MAX_VOCAB
    }

    closed spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Discrete
    }

    closed spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if Self::wf(w) && shapes_ok(w[0], ins) && greedy(ins[1][0]) {
            Some(seq![first_max(ins[0][0], w[0]) as real])
        } else {
            None
        }
    }

    closed spec fn decides(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
        &&& Self::wf(w) && shapes_ok(w[0], ins)
        &&& out.len() == 1
        &&& if greedy(ins[1][0]) {
            out[0] == first_max(ins[0][0], w[0]) as real
        } else if no_candidate(ins[1][0]) {
            out[0] == -1real
        } else {
            exists|t: int| #[trigger] allowed(w[0], ins[0][0], ins[1][0], t) && out[0] == t as real
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
        if Self::exact(w, ins) is Some {
            lemma_first_max_range(ins[0][0], w[0]);
            lemma_greedy_only(w, ins, Self::exact(w, ins)->0, out);
        }
    }

    /// The result has length 1: the token, or -1 for no choice. The three inputs are `vocab`
    /// logits, the seven settings words and the position. At these lengths the op has a value
    /// (`lemma_zero_witness`), at any other count or length none.
    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() == 1 && 1 <= w[0] && w[0] <= MAX_VOCAB && lens.len() == 3 && lens[0] == w[0]
            && lens[1] == SETTINGS_WORDS && lens[2] == 1 {
            proof {
                let v = w@[0] as nat;
                let ins = seq![seq![zero_tensor(v)], seq![zero_tensor(7)], seq![zero_tensor(1)]];
                lemma_zero_witness(v);
                assert(attr_words(w@) =~= seq![v]);
                reveal(one_each);
                assert(one_each(ins, lens@));
                assert(Self::exact(attr_words(w@), ins) == Some(seq![0real]));
            }
            Some(1)
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 1 && 1 <= w[0] && w[0] <= MAX_VOCAB {
            assert(attr_words(w@)[0] == w@[0] as nat);
            Some(OpKind::Discrete)
        } else {
            None
        }
    }
}

/// **Where `exact` is defined (greedy decoding), it is the only acceptable value.**
pub proof fn lemma_greedy_only(w: Seq<nat>, ins: Seq<Seq<Tensor>>, t: Tensor, out: Tensor)
    requires
        Sample::exact(w, ins) == Some(t),
    ensures
        Sample::decides(w, ins, out) <==> out == t,
{
    if Sample::decides(w, ins, out) {
        assert(out =~= t);
    }
    if out == t {
        lemma_first_max_range(ins[0][0], w[0]);
    }
}

/// The settings of the worked example below: temperature 1, top-k off, top-p 1/4, min-p off.
pub closed spec fn example_settings() -> Seq<real> {
    seq![1065353216real, 0real, 1048576000real, 0real, 0real, 0real, 0real]
}

/// **A worked example of the cuts**, which shows `allowed` is neither empty nor everything: two
/// tokens with the same logit, temperature 1, top-k off, min-p off and top-p 1/4. Token 0 is
/// allowed. Token 1 is not: the weight ranked above it is half the total, not below a quarter of it
/// plus the band.
pub proof fn lemma_top_p_example(l: Seq<real>)
    requires
        l.len() == 2,
        l[0] == l[1],
    ensures
        allowed(2, l, example_settings(), 0),
        !allowed(2, l, example_settings(), 1),
{
    let s = example_settings();
    let c = sample_cuts(2, s, 0x3f80_0000, 0x3e80_0000, 0);
    lemma2_to64();
    lemma_fundamental_div_mod_converse(0x3f80_0000, 0x80_0000, 127, 0);
    lemma_fundamental_div_mod_converse(0x3e80_0000, 0x80_0000, 125, 0);
    assert(pow2(23) == 0x80_0000 && pow2(25) == 0x200_0000);
    assert(f32_value(0x3f80_0000) == 0x80_0000 as real / 0x80_0000 as real);
    assert(f32_value(0x3f80_0000) == 1real);
    assert(f32_value(0x3e80_0000) == 0x80_0000 as real / 0x200_0000 as real);
    assert(f32_value(0x3e80_0000) == 1real / 4real);
    lemma_fundamental_div_mod_converse(0, 0x80_0000, 0, 0);
    assert(f32_value(0) == 0real);
    assert(min_p_value(0) == 0real);
    reveal_with_fuel(first_max, 2);
    assert(first_max(l, 2) == 0);
    let w = exp(0real);
    axiom_exp_pos(0real);
    assert(c.vocab == 2 && c.temp == 1real && c.top_k == 0real && c.min_p == 0real);
    assert((l[0] - l[0]) / 1real == 0real);
    assert((l[1] - l[0]) / 1real == 0real);
    assert(cut_weight(c, l, 0) == w);
    assert(cut_weight(c, l, 1) == w);
    assert(may_survive(c, l, 0) && may_survive(c, l, 1));
    reveal_with_fuel(mass_below, 3);
    let wt = |u: int| cut_weight(c, l, u);
    assert(mass_below(2, wt, |u: int| may_survive(c, l, u)) == w + w);
    assert(mass_below(2, wt, sure_above(c, l, 0)) == 0real);
    assert(mass_below(2, wt, sure_above(c, l, 1)) == w);
    assert(sample_cut_band() == 1real / 32768real);
    assert(c.top_p == 1real / 4real);
    assert(c.top_p + sample_cut_band() == 8193real / 32768real);
    assert((c.top_p + sample_cut_band()) * (w + w) == (8193real / 32768real) * (w + w));
    assert(settings_bits(s, 0x3f80_0000, 0x3e80_0000, 0));
    assert(cuts_keep(c, l, 0));
    assert forall|tb: nat, pb: nat, mb: nat| #[trigger]
        settings_bits(s, tb, pb, mb) implies !cuts_keep(sample_cuts(2, s, tb, pb, mb), l, 1) by {
        assert(tb == 0x3f80_0000 && pb == 0x3e80_0000 && mb == 0);
        assert(sample_cuts(2, s, tb, pb, mb) == c);
    }
}

/// The first largest of all-zero logits is token 0.
proof fn lemma_first_max_zeros(l: Seq<real>, n: nat)
    requires
        n <= l.len(),
        forall|i: int| 0 <= i < l.len() ==> #[trigger] l[i] == 0real,
    ensures
        first_max(l, n) == 0,
    decreases n,
{
    if n > 1 {
        lemma_first_max_zeros(l, (n - 1) as nat);
    }
}

/// **Inputs of the op's lengths have a value of length 1**: all zeros. Temperature 0 is greedy, and
/// the first largest of zero logits is token 0.
pub proof fn lemma_zero_witness(vocab: nat)
    requires
        1 <= vocab <= MAX_VOCAB,
    ensures
        Sample::exact(
            seq![vocab],
            seq![seq![zero_tensor(vocab)], seq![zero_tensor(7)], seq![zero_tensor(1)]],
        ) == Some(seq![0real]),
{
    let ins = seq![seq![zero_tensor(vocab)], seq![zero_tensor(7)], seq![zero_tensor(1)]];
    assert(ins[1][0][0] == 0real);
    assert(shapes_ok(vocab, ins));
    lemma_first_max_zeros(zero_tensor(vocab), vocab);
    assert(seq![first_max(zero_tensor(vocab), vocab) as real] =~= seq![0real]);
}

/// What `Sample::wf` says, for proofs outside this module: one word, a vocabulary of 1 to
/// `MAX_VOCAB` tokens.
pub proof fn lemma_sample_wf(w: Seq<nat>)
    ensures
        Sample::wf(w) <==> w.len() == 1 && 1 <= w[0] <= MAX_VOCAB,
{
}

/// `Sample`'s id, for proofs outside this module.
pub proof fn lemma_sample_id()
    ensures
        Sample::id() == "coral/sample"@,
{
}

/// **Where `exact` has a value the settings ask for greedy decoding**, and it is the first largest
/// logit: by the numbers of the first two settings' words, `0x7f80_0000` for the temperature's.
pub proof fn lemma_exact_is_greedy(vocab: nat, l: Tensor, s: Tensor, p: Tensor)
    ensures
        Sample::exact(seq![vocab], seq![seq![l], seq![s], seq![p]]) matches Some(t) ==> {
            &&& 1 <= vocab == l.len() && s.len() == SETTINGS_WORDS
            &&& s[0] == 0real || s[0] >= 2139095040real || s[1] == 1real
            &&& t == seq![first_max(l, vocab) as real]
        },
{
}

/// **With a temperature whose bits are 0 the operator never chooses**: where it accepts a token at
/// all it has one value.
pub proof fn lemma_cold_is_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>, t: Tensor)
    requires
        Sample::decides(w, ins, t),
        ins[1][0][0] == 0real,
    ensures
        Sample::exact(w, ins) is Some,
{
}

/// **Where the operator accepts a token and has no one value**, the settings ask for a draw: the
/// temperature's bits are not 0 and below those of an infinite one, and top-k is not 1.
pub proof fn lemma_drawn_is_warm(w: Seq<nat>, ins: Seq<Seq<Tensor>>, t: Tensor)
    requires
        Sample::decides(w, ins, t),
        Sample::exact(w, ins) is None,
    ensures
        ins[1][0][0] != 0real && ins[1][0][0] < 2139095040real && ins[1][0][1] != 1real,
{
}

/// What the operator has a value for, or accepts one: one row of logits, one of settings and one
/// position.
pub proof fn lemma_takes_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>, t: Tensor)
    requires
        Sample::exact(w, ins) == Some(t) || Sample::decides(w, ins, t),
    ensures
        ins.len() == 3,
        ins[0].len() == 1 && ins[1].len() == 1 && ins[2].len() == 1,
        ins[1][0].len() == SETTINGS_WORDS && ins[2][0].len() == 1,
{
}

/// `first_max` is `t` if every earlier element is smaller than `l[t]` and no element is larger.
pub proof fn lemma_first_max_is(l: Seq<real>, n: nat, t: nat)
    requires
        t < n,
        forall|i: int| 0 <= i < t ==> #[trigger] l[i] < l[t as int],
        forall|i: int| 0 <= i < n ==> #[trigger] l[i] <= l[t as int],
    ensures
        first_max(l, n) == t,
    decreases n,
{
    if n > 1 {
        if t == n - 1 {
            lemma_first_max_range(l, (n - 1) as nat);
            assert(l[first_max(l, (n - 1) as nat) as int] < l[t as int]);
        } else {
            lemma_first_max_is(l, (n - 1) as nat, t);
            assert(l[n - 1] <= l[t as int]);
        }
    }
}

/// **At temperature 0 the token is the index of the first largest logit**, for proofs outside this
/// module.
pub proof fn lemma_sample_greedy(l: Tensor, s: Tensor, p: Tensor, t: nat)
    requires
        t < l.len() <= MAX_VOCAB,
        s.len() == SETTINGS_WORDS && s[0] == 0real,
        p.len() == 1,
        forall|i: int| 0 <= i < t ==> #[trigger] l[i] < l[t as int],
        forall|i: int| 0 <= i < l.len() ==> #[trigger] l[i] <= l[t as int],
    ensures
        Sample::exact(seq![l.len()], seq![seq![l], seq![s], seq![p]]) == Some(seq![t as real]),
{
    lemma_first_max_is(l, l.len(), t);
}

/// A choice that the settings allow is a token of the vocabulary.
proof fn lemma_allowed_is_token(vocab: nat, l: Seq<real>, s: Seq<real>, t: int)
    requires
        allowed(vocab, l, s, t),
    ensures
        0 <= t < vocab,
{
}

/// Every acceptable result is one number `t`, a token of the vocabulary or -1, for proofs outside
/// this module.
pub proof fn lemma_sample_one_word(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> (t: int)
    requires
        acceptable::<Sample>(w, ins, out),
    ensures
        out.len() == 1,
        -1 <= t < w[0] && out[0] == t as real,
{
    if greedy(ins[1][0]) {
        lemma_first_max_range(ins[0][0], w[0]);
        first_max(ins[0][0], w[0]) as int
    } else if no_candidate(ins[1][0]) {
        assert((-1int) as real == -1real);
        -1
    } else {
        let t = choose|t: int| #[trigger]
            allowed(w[0], ins[0][0], ins[1][0], t) && out[0] == t as real;
        lemma_allowed_is_token(w[0], ins[0][0], ins[1][0], t);
        t
    }
}

} // verus!
