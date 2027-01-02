//! **The places that an element is read from, as linear forms.**
//!
//! What one element of a result is made of depends on where it stands. Its place is given by
//! DIGITS: whole numbers, each in a range `0 .. n`, such as the index in each dimension and the
//! chip. An operand's place is then an index of linear forms of those digits ([`IndexForm`]): a
//! constant, a factor for each digit, and a factor for each WORD, which is a whole number that the
//! program reads from an array. One computation on the forms holds for every element at once.
//!
//! A word is only a number in a list here. The word `w` has the value `words(w, at)`, for any
//! function `words`, and two words are taken to be the same only if they have the same number.
//!
//! [`operators`] says what each operator that only moves elements does to an index.
//!
//! An answer holds at all places. Where the digits are too coarse for one answer, the result is how
//! a digit would have to be divided first ([`DigitNeed`]): that is a proposal, and nothing is
//! proved of it. A refusal does not say that there is no answer.
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{
    lemma_div_nonincreasing, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add, lemma_mul_is_distributive_add_other_way,
    lemma_mul_unary_negation,
};
use vstd::prelude::*;

pub mod operators;

verus! {

// ---------------------------------------------------------------- The words
/// The value of word `w` where the digits are `at`.
pub type WordValues = spec_fn(int, Seq<int>) -> int;

/// One number of an index as a linear form: `constant + steps[0] * digit 0 + .. + words[0] * word
/// 0 + ..`. A digit or a word behind the end of its list has the factor 0.
pub struct IndexForm {
    /// The number that is added to the products.
    pub constant: i64,
    /// The factor of each digit.
    pub steps: Vec<i64>,
    /// The factor of each word.
    pub words: Vec<i64>,
}

/// Factor `i` of a list, 0 behind its end.
#[verifier::opaque]
pub open spec fn nth(ks: Seq<i64>, i: int) -> int {
    if 0 <= i < ks.len() {
        ks[i] as int
    } else {
        0
    }
}

/// `ks[0] f(0) + .. + ks[n - 1] f(n - 1)`.
#[verifier::opaque]
pub open spec fn dot(ks: Seq<i64>, f: spec_fn(int) -> int, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        dot(ks, f, (n - 1) as nat) + nth(ks, n - 1) * f(n - 1)
    }
}

/// The digits `at` as a function of their number.
#[verifier::opaque]
pub open spec fn digits_at(at: Seq<int>) -> spec_fn(int) -> int {
    |i: int| at[i]
}

/// The values of the words at the digits `at`, as a function of their number.
#[verifier::opaque]
pub open spec fn words_at(words: WordValues, at: Seq<int>) -> spec_fn(int) -> int {
    |w: int| words(w, at)
}

impl IndexForm {
    /// The number that the form is, for these words and digits.
    #[verifier::opaque]
    pub open spec fn value(self, words: WordValues, at: Seq<int>) -> int {
        self.constant + dot(self.steps@, digits_at(at), at.len()) + dot(
            self.words@,
            words_at(words, at),
            self.words@.len(),
        )
    }
}

/// The numbers of an index.
#[verifier::opaque]
pub open spec fn values(index: Seq<IndexForm>, words: WordValues, at: Seq<int>) -> Seq<int> {
    Seq::new(index.len(), |d: int| index[d].value(words, at))
}

/// What is known of digits and words: digit `i` is in `0 .. digits[i]`, and word `w` is at least
/// the first and at most the second of the two numbers given for it, if they are given.
pub struct KnownRanges {
    /// How many values each digit has.
    pub digits: Vec<u64>,
    /// The least and the largest value of each word, if known.
    pub words: Vec<Option<(i64, i64)>>,
}

/// Each digit is in its range.
#[verifier::opaque]
pub open spec fn in_digits(digits: Seq<u64>, at: Seq<int>) -> bool {
    at.len() == digits.len() && forall|i: int|
        0 <= i < at.len() ==> 0 <= #[trigger] at[i] < digits[i]
}

/// Digits and words are as `r` says.
#[verifier::opaque]
pub open spec fn within(r: KnownRanges, words: WordValues, at: Seq<int>) -> bool {
    &&& in_digits(r.digits@, at)
    &&& forall|w: int|
        0 <= w < r.words@.len() ==> match #[trigger] r.words@[w] {
            Some(b) => b.0 <= words(w, at) <= b.1,
            None => true,
        }
}

/// Why there is no answer yet: how the digits would have to be divided first.
#[derive(Clone, Copy)]
pub enum DigitNeed {
    /// The digit as two: `inner * first + second`.
    Split {
        /// The number of the digit.
        digit: usize,
        /// How many values the second of the two has.
        inner: u64,
    },
    /// Its range as two: below `at`, and from there on.
    Cut {
        /// The number of the digit.
        digit: usize,
        /// Where the second range begins.
        at: u64,
    },
    /// The walk came to this value, a product, a reduction or a sum over the chips. Those have no
    /// entry.
    Sum(usize),
    /// No finer digits help, or none were found.
    Refused,
}

// ---------------------------------------------------------------- Lemmas on sums of products
/// A list of factors `n a + b` has the sum `n` times that of `a` plus that of `b`.
proof fn lemma_linear(
    (c, n, a, b): (Seq<i64>, int, Seq<i64>, Seq<i64>),
    f: spec_fn(int) -> int,
    m: nat,
)
    requires
        forall|i: int| 0 <= i < m ==> #[trigger] nth(c, i) == n * nth(a, i) + nth(b, i),
    ensures
        dot(c, f, m) == n * dot(a, f, m) + dot(b, f, m),
    decreases m,
{
    reveal(dot);
    if m > 0 {
        let l = (m - 1) as nat;
        lemma_linear((c, n, a, b), f, l);
        let (p, q, x, t) = (nth(a, l as int), nth(b, l as int), f(l as int), dot(a, f, l));
        assert(nth(c, l as int) == n * p + q);
        lemma_mul_is_distributive_add_other_way(x, n * p, q);
        lemma_mul_is_associative(n, p, x);
        lemma_mul_is_distributive_add(n, t, p * x);
    }
}

/// Behind the end of the list nothing is added.
pub proof fn lemma_longer(ks: Seq<i64>, f: spec_fn(int) -> int, n: nat, m: nat)
    requires
        ks.len() <= n <= m,
    ensures
        dot(ks, f, m) == dot(ks, f, n),
    decreases m - n,
{
    reveal(dot);
    reveal(nth);
    if n < m {
        lemma_longer(ks, f, n, (m - 1) as nat);
        assert(0 * f(m - 1) == 0);
    }
}

/// Only the factors and the numbers below `m` matter.
pub proof fn lemma_alike(
    (a, f): (Seq<i64>, spec_fn(int) -> int),
    (b, g): (Seq<i64>, spec_fn(int) -> int),
    m: nat,
)
    requires
        forall|i: int| #![trigger f(i)] 0 <= i < m ==> nth(a, i) * f(i) == nth(b, i) * g(i),
    ensures
        dot(a, f, m) == dot(b, g, m),
    decreases m,
{
    reveal(dot);
    if m > 0 {
        lemma_alike((a, f), (b, g), (m - 1) as nat);
        assert(nth(a, m - 1) * f(m - 1) == nth(b, m - 1) * g(m - 1));
    }
}

proof fn lemma_nothing(ks: Seq<i64>, f: spec_fn(int) -> int, m: nat)
    requires
        forall|i: int| 0 <= i < m ==> #[trigger] nth(ks, i) == 0,
    ensures
        dot(ks, f, m) == 0,
    decreases m,
{
    reveal(dot);
    if m > 0 {
        lemma_nothing(ks, f, (m - 1) as nat);
        assert(nth(ks, m - 1) == 0);
        assert(0 * f(m - 1) == 0);
    }
}

/// One factor alone.
proof fn lemma_one(ks: Seq<i64>, v: int, f: spec_fn(int) -> int, m: nat)
    requires
        0 <= v < m && nth(ks, v) == 1,
        forall|i: int| 0 <= i < m && i != v ==> #[trigger] nth(ks, i) == 0,
    ensures
        dot(ks, f, m) == f(v),
    decreases m,
{
    reveal(dot);
    assert(0 * f(m - 1) == 0 && 1 * f(m - 1) == f(m - 1));
    if v == m - 1 {
        lemma_nothing(ks, f, (m - 1) as nat);
    } else {
        lemma_one(ks, v, f, (m - 1) as nat);
        assert(nth(ks, m - 1) == 0);
    }
}

/// `p = n a + b`, form by form.
proof fn lemma_sum_of_forms(
    (p, n, a, b): (IndexForm, int, IndexForm, IndexForm),
    words: WordValues,
    at: Seq<int>,
)
    requires
        p.constant == n * a.constant + b.constant,
        forall|i: int|
            0 <= i ==> #[trigger] nth(p.steps@, i) == n * nth(a.steps@, i) + nth(b.steps@, i),
        forall|i: int|
            0 <= i ==> #[trigger] nth(p.words@, i) == n * nth(a.words@, i) + nth(b.words@, i),
    ensures
        p.value(words, at) == n * a.value(words, at) + b.value(words, at),
{
    reveal(IndexForm::value);
    let (f, g) = (digits_at(at), words_at(words, at));
    lemma_linear((p.steps@, n, a.steps@, b.steps@), f, at.len());
    let m = p.words@.len() + a.words@.len() + b.words@.len();
    lemma_linear((p.words@, n, a.words@, b.words@), g, m);
    lemma_longer(p.words@, g, p.words@.len(), m);
    lemma_longer(a.words@, g, a.words@.len(), m);
    lemma_longer(b.words@, g, b.words@.len(), m);
    let (c, s, t) = (a.constant as int, dot(a.steps@, f, at.len()), dot(a.words@, g, m));
    lemma_mul_is_distributive_add(n, c + s, t);
    lemma_mul_is_distributive_add(n, c, s);
}

/// **One digit more**, as inside a sum: a form that has no factor for it keeps its number, if its
/// words do.
pub proof fn lemma_one_more(p: IndexForm, words: WordValues, at: Seq<int>, x: int)
    requires
        p.steps@.len() <= at.len(),
        forall|w: int| 0 <= w < p.words@.len() ==> #[trigger] words(w, at.push(x)) == words(w, at),
    ensures
        p.value(words, at.push(x)) == p.value(words, at),
{
    reveal(IndexForm::value);
    reveal(digits_at);
    reveal(words_at);
    let (f, g) = (digits_at(at.push(x)), digits_at(at));
    assert forall|i: int| #![trigger f(i)] 0 <= i < at.len() implies nth(p.steps@, i) * f(i) == nth(
        p.steps@,
        i,
    ) * g(i) by {
        assert(f(i) == g(i));
    }
    lemma_alike((p.steps@, f), (p.steps@, g), at.len());
    lemma_longer(p.steps@, f, at.len(), at.len() + 1);
    let (v, w) = (words_at(words, at.push(x)), words_at(words, at));
    assert forall|i: int| #![trigger v(i)] 0 <= i < p.words@.len() implies nth(p.words@, i) * v(i)
        == nth(p.words@, i) * w(i) by {
        assert(words(i, at.push(x)) == words(i, at));
    }
    lemma_alike((p.words@, v), (p.words@, w), p.words@.len());
}

// ---------------------------------------------------------------- Forms
/// Factor `i` of a list, 0 behind its end.
pub fn nth_of(ks: &[i64], i: usize) -> (r: i64)
    ensures
        r == nth(ks@, i as int),
{
    reveal(nth);
    if i < ks.len() {
        ks[i]
    } else {
        0
    }
}

fn copied_list(ks: &[i64]) -> (r: Vec<i64>)
    ensures
        r@ == ks@,
{
    let mut out: Vec<i64> = Vec::new();
    while out.len() < ks.len()
        invariant
            out.len() <= ks.len(),
            forall|i: int| 0 <= i < out.len() ==> out@[i] == ks@[i],
        decreases ks.len() - out.len(),
    {
        out.push(ks[out.len()]);
    }
    assert(out@ =~= ks@);
    out
}

/// The same form again.
pub fn copied(p: &IndexForm) -> (r: IndexForm)
    ensures
        r.constant == p.constant && r.steps@ == p.steps@ && r.words@ == p.words@,
        forall|words: WordValues, at: Seq<int>| #[trigger] r.value(words, at) == p.value(words, at),
{
    reveal(IndexForm::value);
    IndexForm { constant: p.constant, steps: copied_list(&p.steps), words: copied_list(&p.words) }
}

/// All factors are 0: the form is its constant.
proof fn lemma_constant(r: IndexForm)
    requires
        r.steps@.len() == 0 && r.words@.len() == 0,
    ensures
        forall|words: WordValues, at: Seq<int>| #[trigger] r.value(words, at) == r.constant,
{
    reveal(IndexForm::value);
    reveal(dot);
    reveal(nth);
    assert forall|words: WordValues, at: Seq<int>| #[trigger] r.value(words, at) == r.constant by {
        lemma_nothing(r.steps@, digits_at(at), at.len());
    }
}

/// The form that is the number `n` at all places.
pub fn constant(n: i64) -> (r: IndexForm)
    ensures
        r.constant == n && r.steps@.len() == 0 && r.words@.len() == 0,
        forall|words: WordValues, at: Seq<int>| #[trigger] r.value(words, at) == n,
{
    let r = IndexForm { constant: n, steps: Vec::new(), words: Vec::new() };
    proof {
        lemma_constant(r);
    }
    r
}

fn one_at(v: usize) -> (r: Vec<i64>)
    ensures
        r.len() == v + 1 && nth(r@, v as int) == 1,
        forall|i: int| i != v ==> #[trigger] nth(r@, i) == 0,
{
    reveal(nth);
    let mut ks: Vec<i64> = Vec::new();
    while ks.len() < v
        invariant
            ks.len() <= v,
            forall|i: int| 0 <= i < ks.len() ==> ks@[i] == 0,
        decreases v - ks.len(),
    {
        ks.push(0);
    }
    ks.push(1);
    ks
}

/// The one factor 1 stands at digit `v`.
proof fn lemma_digit(r: IndexForm, v: int)
    requires
        r.constant == 0 && r.words@.len() == 0 && 0 <= v && nth(r.steps@, v) == 1,
        forall|i: int| i != v ==> #[trigger] nth(r.steps@, i) == 0,
    ensures
        forall|words: WordValues, at: Seq<int>|
            v < at.len() ==> #[trigger] r.value(words, at) == at[v],
{
    reveal(IndexForm::value);
    reveal(digits_at);
    reveal(dot);
    assert forall|words: WordValues, at: Seq<int>| v < at.len() implies #[trigger] r.value(
        words,
        at,
    ) == at[v] by {
        lemma_one(r.steps@, v, digits_at(at), at.len());
    }
}

/// Digit `v` alone.
pub fn digit(v: usize) -> (r: IndexForm)
    ensures
        r.steps@.len() == v + 1 && r.words@.len() == 0,
        forall|words: WordValues, at: Seq<int>|
            v < at.len() ==> #[trigger] r.value(words, at) == at[v as int],
{
    let r = IndexForm { constant: 0, steps: one_at(v), words: Vec::new() };
    proof {
        lemma_digit(r, v as int);
    }
    r
}

/// The one factor 1 stands at word `w`.
proof fn lemma_word(r: IndexForm, w: int)
    requires
        r.constant == 0 && r.steps@.len() == 0 && r.words@.len() == w + 1 && 0 <= w,
        nth(r.words@, w) == 1,
        forall|i: int| i != w ==> #[trigger] nth(r.words@, i) == 0,
    ensures
        forall|words: WordValues, at: Seq<int>| #[trigger] r.value(words, at) == words(w, at),
{
    reveal(IndexForm::value);
    reveal(nth);
    reveal(words_at);
    assert forall|words: WordValues, at: Seq<int>| #[trigger]
        r.value(words, at) == words(w, at) by {
        lemma_nothing(r.steps@, digits_at(at), at.len());
        lemma_one(r.words@, w, words_at(words, at), (w + 1) as nat);
    }
}

/// Word `w` alone.
pub fn word(w: usize) -> (r: IndexForm)
    ensures
        r.steps@.len() == 0 && r.words@.len() == w + 1,
        forall|words: WordValues, at: Seq<int>| #[trigger]
            r.value(words, at) == words(w as int, at),
{
    let r = IndexForm { constant: 0, steps: Vec::new(), words: one_at(w) };
    proof {
        lemma_word(r, w as int);
    }
    r
}

/// What holds of each factor of a list holds behind its end too, where all three are 0.
proof fn lemma_all_factors(c: Seq<i64>, n: int, a: Seq<i64>, b: Seq<i64>)
    requires
        a.len() <= c.len() && b.len() <= c.len(),
        forall|i: int| 0 <= i < c.len() ==> #[trigger] c[i] == n * nth(a, i) + nth(b, i),
    ensures
        forall|i: int| 0 <= i ==> #[trigger] nth(c, i) == n * nth(a, i) + nth(b, i),
{
    reveal(nth);
    assert forall|i: int| 0 <= i implies #[trigger] nth(c, i) == n * nth(a, i) + nth(b, i) by {
        if i < c.len() {
            assert(c[i] == n * nth(a, i) + nth(b, i));
        } else {
            assert(n * 0 == 0);
        }
    }
}

/// The factors `n a + b`, if none of them passes 64 bits.
fn combined(a: &[i64], n: i64, b: &[i64]) -> (r: Option<Vec<i64>>)
    ensures
        r matches Some(c) ==> forall|i: int|
            0 <= i ==> #[trigger] nth(c@, i) == n * nth(a@, i) + nth(b@, i),
        r matches Some(c) ==> c.len() == if a.len() < b.len() {
            b.len()
        } else {
            a.len()
        },
{
    let many = if a.len() < b.len() {
        b.len()
    } else {
        a.len()
    };
    let mut ks: Vec<i64> = Vec::new();
    while ks.len() < many
        invariant
            ks.len() <= many,
            many == if a.len() < b.len() {
                b.len()
            } else {
                a.len()
            },
            forall|i: int| 0 <= i < ks.len() ==> #[trigger] ks@[i] == n * nth(a@, i) + nth(b@, i),
        decreases many - ks.len(),
    {
        let i = ks.len();
        let k = n.checked_mul(nth_of(a, i))?.checked_add(nth_of(b, i))?;
        ks.push(k);
    }
    proof {
        lemma_all_factors(ks@, n as int, a@, b@);
    }
    Some(ks)
}

/// **The form `n a + b`**, if none of its numbers passes 64 bits.
pub fn times_plus(a: &IndexForm, n: i64, b: &IndexForm) -> (r: Option<IndexForm>)
    ensures
        r matches Some(c) ==> forall|words: WordValues, at: Seq<int>| #[trigger]
            c.value(words, at) == n * a.value(words, at) + b.value(words, at),
        r matches Some(c) ==> c.steps@.len() == if a.steps@.len() < b.steps@.len() {
            b.steps@.len()
        } else {
            a.steps@.len()
        },
        r matches Some(c) ==> c.words@.len() == if a.words@.len() < b.words@.len() {
            b.words@.len()
        } else {
            a.words@.len()
        },
{
    let c = IndexForm {
        constant: n.checked_mul(a.constant)?.checked_add(b.constant)?,
        steps: combined(&a.steps, n, &b.steps)?,
        words: combined(&a.words, n, &b.words)?,
    };
    proof {
        assert forall|words: WordValues, at: Seq<int>| #[trigger]
            c.value(words, at) == n * a.value(words, at) + b.value(words, at) by {
            lemma_sum_of_forms((c, n as int, *a, *b), words, at);
        }
    }
    Some(c)
}

/// **The rest of `p` by `n`, where word `w` is the quotient**: `p - n * word w`. So the rest needs
/// no word of its own.
pub fn rest_by(p: &IndexForm, n: i64, w: usize) -> (r: Option<IndexForm>)
    requires
        n > i64::MIN,
    ensures
        r matches Some(c) ==> c.words@.len() == if w + 1 < p.words@.len() {
            p.words@.len()
        } else {
            (w + 1) as nat
        },
        r matches Some(c) ==> forall|words: WordValues, at: Seq<int>|
            n > 0 && words(w as int, at) == p.value(words, at) / (n as int) ==> #[trigger] c.value(
                words,
                at,
            ) == p.value(words, at) % (n as int),
{
    let c = times_plus(&word(w), -n, p)?;
    proof {
        assert forall|words: WordValues, at: Seq<int>|
            n > 0 && words(w as int, at) == p.value(words, at) / (
            n as int) implies #[trigger] c.value(words, at) == p.value(words, at) % (n as int) by {
            let (x, m) = (p.value(words, at), n as int);
            lemma_fundamental_div_mod(x, m);
            lemma_mul_unary_negation(m, x / m);
        }
    }
    Some(c)
}

// ---------------------------------------------------------------- What is known of a form
proof fn lemma_mul_ordered(k: int, x: int, y: int)
    requires
        0 <= k && x <= y,
    ensures
        k * x <= k * y,
{
    lemma_mul_inequality(x, y, k);
    lemma_mul_is_commutative(x, k);
    lemma_mul_is_commutative(y, k);
}

/// `b` is the range of `t + k x`, where `t` lies in `so_far` and `x` in `known`.
spec fn is_wider(so_far: (i64, i64), k: int, known: (i64, i64), b: (i64, i64)) -> bool {
    if k >= 0 {
        b.0 == so_far.0 + k * known.0 && b.1 == so_far.1 + k * known.1
    } else {
        b.0 == so_far.0 + k * known.1 && b.1 == so_far.1 + k * known.0
    }
}

proof fn lemma_wider(
    so_far: (i64, i64),
    k: int,
    known: (i64, i64),
    b: (i64, i64),
    (t, x): (int, int),
)
    requires
        is_wider(so_far, k, known, b),
        so_far.0 <= t <= so_far.1 && known.0 <= x <= known.1,
    ensures
        b.0 <= t + k * x <= b.1,
{
    let (low, high) = (known.0 as int, known.1 as int);
    if k >= 0 {
        lemma_mul_ordered(k, low, x);
        lemma_mul_ordered(k, x, high);
    } else {
        lemma_mul_ordered(-k, low, x);
        lemma_mul_ordered(-k, x, high);
        lemma_mul_unary_negation(k, low);
        lemma_mul_unary_negation(k, x);
        lemma_mul_unary_negation(k, high);
    }
}

/// The range with `k x` more, where `x` lies in `known`.
fn wider(so_far: (i64, i64), k: i64, known: (i64, i64)) -> (r: Option<(i64, i64)>)
    ensures
        r matches Some(b) ==> is_wider(so_far, k as int, known, b),
{
    let (a, b) = (k.checked_mul(known.0)?, k.checked_mul(known.1)?);
    Some(
        if k >= 0 {
            (so_far.0.checked_add(a)?, so_far.1.checked_add(b)?)
        } else {
            (so_far.0.checked_add(b)?, so_far.1.checked_add(a)?)
        },
    )
}

/// The form with its first `i` digits and its first `w` words alone.
spec fn partly(p: IndexForm, (i, w): (nat, nat), words: WordValues, at: Seq<int>) -> int {
    p.constant + dot(p.steps@, digits_at(at), i) + dot(p.words@, words_at(words, at), w)
}

/// So far it lies in `b`.
#[verifier::opaque]
spec fn partly_in(p: IndexForm, ranges: KnownRanges, far: (nat, nat), b: (i64, i64)) -> bool {
    forall|words: WordValues, at: Seq<int>| #[trigger]
        within(ranges, words, at) ==> b.0 <= partly(p, far, words, at) <= b.1
}

proof fn lemma_constant_first(p: IndexForm, ranges: KnownRanges)
    ensures
        partly_in(p, ranges, (0, 0), (p.constant, p.constant)),
{
    reveal(dot);
    reveal(partly_in);
}

proof fn lemma_digit_more(
    p: IndexForm,
    ranges: KnownRanges,
    i: int,
    b: (i64, i64),
    next: (i64, i64),
)
    requires
        0 <= i < ranges.digits@.len() && 0 < ranges.digits@[i] <= i64::MAX,
        partly_in(p, ranges, (i as nat, 0), b),
        is_wider(b, nth(p.steps@, i), (0, (ranges.digits@[i] - 1) as i64), next),
    ensures
        partly_in(p, ranges, ((i + 1) as nat, 0), next),
{
    reveal(digits_at);
    reveal(dot);
    reveal(in_digits);
    reveal(partly_in);
    reveal(within);
    let known = (0i64, (ranges.digits@[i] - 1) as i64);
    assert forall|words: WordValues, at: Seq<int>| #[trigger]
        within(ranges, words, at) implies next.0 <= partly(p, ((i + 1) as nat, 0), words, at)
        <= next.1 by {
        assert(0 <= at[i] < ranges.digits@[i]);
        lemma_wider(b, nth(p.steps@, i), known, next, (partly(p, (i as nat, 0), words, at), at[i]));
    }
}

proof fn lemma_word_more(
    p: IndexForm,
    ranges: KnownRanges,
    (i, w): (nat, nat),
    b: (i64, i64),
    next: (i64, i64),
)
    requires
        partly_in(p, ranges, (i, w), b),
        nth(p.words@, w as int) == 0 ==> next == b,
        nth(p.words@, w as int) != 0 ==> w < ranges.words@.len() && (
        ranges.words@[w as int] matches Some(known) && is_wider(
            b,
            nth(p.words@, w as int),
            known,
            next,
        )),
    ensures
        partly_in(p, ranges, (i, w + 1), next),
{
    reveal(dot);
    reveal(partly_in);
    reveal(within);
    reveal(words_at);
    let k = nth(p.words@, w as int);
    assert forall|words: WordValues, at: Seq<int>| #[trigger]
        within(ranges, words, at) implies next.0 <= partly(p, (i, w + 1), words, at) <= next.1 by {
        let x = words(w as int, at);
        if k == 0 {
            assert(0 * x == 0);
        } else {
            let known = ranges.words@[w as int]->0;
            lemma_wider(b, k, known, next, (partly(p, (i, w), words, at), x));
        }
    }
}

proof fn lemma_all_in(p: IndexForm, ranges: KnownRanges, b: (i64, i64))
    requires
        partly_in(p, ranges, (ranges.digits@.len(), p.words@.len()), b),
    ensures
        forall|words: WordValues, at: Seq<int>| #[trigger]
            within(ranges, words, at) ==> b.0 <= p.value(words, at) <= b.1,
{
    reveal(IndexForm::value);
    reveal(in_digits);
    reveal(partly_in);
    reveal(within);
}

/// **Two numbers that the form lies between**, both with it. There are none if a word with a factor
/// has no range, if a digit's range is empty or passes 63 bits, or if a number on the way passes 64
/// bits.
pub fn bounds(p: &IndexForm, ranges: &KnownRanges) -> (r: Option<(i64, i64)>)
    ensures
        r matches Some(b) ==> forall|words: WordValues, at: Seq<int>| #[trigger]
            within(*ranges, words, at) ==> b.0 <= p.value(words, at) <= b.1,
{
    let (mut b, mut i) = ((p.constant, p.constant), 0usize);
    proof {
        lemma_constant_first(*p, *ranges);
    }
    while i < ranges.digits.len()
        invariant
            i <= ranges.digits.len() && partly_in(*p, *ranges, (i as nat, 0), b),
        decreases ranges.digits.len() - i,
    {
        let (k, n) = (nth_of(&p.steps, i), ranges.digits[i]);
        if n == 0 || n > i64::MAX as u64 {
            return None;
        }
        let next = wider(b, k, (0, (n - 1) as i64))?;
        proof {
            lemma_digit_more(*p, *ranges, i as int, b, next);
        }
        b = next;
        i += 1;
    }
    let mut w = 0usize;
    while w < p.words.len()
        invariant
            w <= p.words.len(),
            partly_in(*p, *ranges, (ranges.digits@.len(), w as nat), b),
        decreases p.words.len() - w,
    {
        let k = nth_of(&p.words, w);
        let next = if k == 0 {
            b
        } else if w < ranges.words.len() {
            wider(b, k, ranges.words[w]?)?
        } else {
            return None;
        };
        proof {
            lemma_word_more(*p, *ranges, (ranges.digits@.len(), w as nat), b, next);
        }
        b = next;
        w += 1;
    }
    proof {
        lemma_all_in(*p, *ranges, b);
    }
    Some(b)
}

/// **The form is in `0 .. n` at all places**, by its [`bounds`]. A no does not say that it leaves
/// that range.
pub fn is_inside(p: &IndexForm, n: u64, ranges: &KnownRanges) -> (r: bool)
    ensures
        r ==> forall|words: WordValues, at: Seq<int>| #[trigger]
            within(*ranges, words, at) ==> 0 <= p.value(words, at) < n,
{
    match bounds(p, ranges) {
        Some(b) => b.0 >= 0 && (b.1 as i128) < n as i128,
        None => false,
    }
}

/// Equal factors give equal numbers. A digit with one value is 0, whatever its factor.
proof fn lemma_same_factors(a: IndexForm, b: IndexForm, ranges: KnownRanges, many: nat)
    requires
        a.constant == b.constant && a.words@.len() <= many && b.words@.len() <= many,
        forall|j: int|
            0 <= j < ranges.digits@.len() ==> #[trigger] nth(a.steps@, j) == nth(b.steps@, j)
                || ranges.digits@[j] <= 1,
        forall|j: int| 0 <= j < many ==> #[trigger] nth(a.words@, j) == nth(b.words@, j),
    ensures
        forall|words: WordValues, at: Seq<int>| #[trigger]
            within(ranges, words, at) ==> a.value(words, at) == b.value(words, at),
{
    reveal(IndexForm::value);
    reveal(digits_at);
    reveal(in_digits);
    reveal(within);
    assert forall|words: WordValues, at: Seq<int>| #[trigger]
        within(ranges, words, at) implies a.value(words, at) == b.value(words, at) by {
        let (f, g) = (digits_at(at), words_at(words, at));
        assert forall|j: int| #![trigger f(j)] 0 <= j < at.len() implies nth(a.steps@, j) * f(j)
            == nth(b.steps@, j) * f(j) by {
            assert(0 <= at[j] < ranges.digits@[j]);
            if nth(a.steps@, j) != nth(b.steps@, j) {
                assert(f(j) == 0);
                assert(nth(a.steps@, j) * 0 == 0 && nth(b.steps@, j) * 0 == 0);
            }
        }
        lemma_alike((a.steps@, f), (b.steps@, f), at.len());
        assert forall|j: int| #![trigger g(j)] 0 <= j < many implies nth(a.words@, j) * g(j) == nth(
            b.words@,
            j,
        ) * g(j) by {
            assert(nth(a.words@, j) == nth(b.words@, j));
        }
        lemma_alike((a.words@, g), (b.words@, g), many);
        lemma_longer(a.words@, g, a.words@.len(), many);
        lemma_longer(b.words@, g, b.words@.len(), many);
    }
}

/// **Whether two forms have the same factors**, and so are one number. A digit that has one value
/// alone may have any factor. A no does not say that they differ somewhere.
pub fn same(a: &IndexForm, b: &IndexForm, ranges: &KnownRanges) -> (r: bool)
    ensures
        r ==> forall|words: WordValues, at: Seq<int>| #[trigger]
            within(*ranges, words, at) ==> a.value(words, at) == b.value(words, at),
{
    if a.constant != b.constant {
        return false;
    }
    let mut i = 0usize;
    while i < ranges.digits.len()
        invariant
            i <= ranges.digits.len(),
            forall|j: int|
                0 <= j < i ==> #[trigger] nth(a.steps@, j) == nth(b.steps@, j) || ranges.digits@[j]
                    <= 1,
        decreases ranges.digits.len() - i,
    {
        if nth_of(&a.steps, i) != nth_of(&b.steps, i) && ranges.digits[i] > 1 {
            return false;
        }
        i += 1;
    }
    let many = if a.words.len() < b.words.len() {
        b.words.len()
    } else {
        a.words.len()
    };
    let mut w = 0usize;
    while w < many
        invariant
            w <= many,
            forall|j: int| 0 <= j < w ==> #[trigger] nth(a.words@, j) == nth(b.words@, j),
        decreases many - w,
    {
        if nth_of(&a.words, w) != nth_of(&b.words, w) {
            return false;
        }
        w += 1;
    }
    proof {
        lemma_same_factors(*a, *b, *ranges, many as nat);
    }
    true
}

// ---------------------------------------------------------------- Which finer digits would help
/// Where a digit's range could be cut, so that the form stays below `n` on one side, or not below
/// it on the other. It is a proposal, and nothing is proved of it.
fn cut_for(p: &IndexForm, n: u64, ranges: &KnownRanges) -> Option<DigitNeed> {
    let (low, high) = bounds(p, ranges)?;
    if n > i64::MAX as u64 {
        return None;
    }
    let n = n as i64;
    let (mut best, mut size): (Option<DigitNeed>, u64) = (None, 0);
    let mut i = 0usize;
    while i < ranges.digits.len()
        decreases ranges.digits.len() - i,
    {
        let (k, range) = (nth_of(&p.steps, i), ranges.digits[i]);
        if k != 0 && range > 1 && k > i64::MIN {
            let big = if k > 0 {
                k as u64
            } else {
                (-k) as u64
            };
            // The digit at which the form reaches `n`: with the other digits at one end, or the
            // other.
            let gaps = if k > 0 {
                (
                    n.checked_sub(low)?,
                    n.checked_sub(high)?.checked_add(k.checked_mul((range - 1) as i64)?)?,
                )
            } else {
                (high.checked_sub(n)?.checked_add(1)?, low.checked_sub(n)?.checked_add(1)?)
            };
            let mut which = 0u8;
            while which < 2
                invariant
                    big > 0,
                decreases 2 - which,
            {
                let gap = if which == 0 {
                    gaps.0
                } else {
                    gaps.1
                };
                if gap > 0 {
                    let g = gap as u64;
                    let at = (g - 1) / big + 1;
                    if at < range && big > size {
                        best = Some(DigitNeed::Cut { digit: i, at });
                        size = big;
                    }
                }
                which += 1;
            }
        }
        i += 1;
    }
    best
}

/// How a digit could be divided so that the rest `r` of a division by `n` stays below `n`. It is a
/// proposal too.
fn finer(r: &IndexForm, n: u64, ranges: &KnownRanges) -> DigitNeed {
    let mut i = 0usize;
    while i < ranges.digits.len()
        decreases ranges.digits.len() - i,
    {
        let (k, range) = (nth_of(&r.steps, i), ranges.digits[i]);
        if k > 0 && n.is_multiple_of(k as u64) {
            let inner = n / (k as u64);
            if inner > 1 && range > inner {
                return if range.is_multiple_of(inner) {
                    DigitNeed::Split { digit: i, inner }
                } else {
                    DigitNeed::Cut { digit: i, at: range - range % inner }
                };
            }
        }
        i += 1;
    }
    match cut_for(r, n, ranges) {
        Some(need) => need,
        None => DigitNeed::Refused,
    }
}

// ---------------------------------------------------------------- Quotient and rest
/// Quotient and rest of a number by `n`, the rest in `0 .. n`.
pub fn number_divided(k: i64, n: u64) -> (r: (i64, i64))
    requires
        0 < n <= i64::MAX,
    ensures
        k == n * r.0 + r.1 && 0 <= r.1 < n,
{
    if k >= 0 {
        let u = k as u64;
        proof {
            lemma_fundamental_div_mod(u as int, n as int);
        }
        ((u / n) as i64, (u % n) as i64)
    } else {
        let u = (-(k + 1)) as u64;
        proof {
            let q = u as int / n as int;
            lemma_fundamental_div_mod(u as int, n as int);
            lemma_div_nonincreasing(u as int, n as int);
            lemma_mul_is_distributive_add(n as int, -q, -1);
            lemma_mul_unary_negation(n as int, q);
        }
        (-((u / n) as i64) - 1, (n - 1 - u % n) as i64)
    }
}

/// Quotient and rest of each factor.
fn list_divided(ks: &[i64], n: u64) -> (r: (Vec<i64>, Vec<i64>))
    requires
        0 < n <= i64::MAX,
    ensures
        r.0.len() == ks.len() && r.1.len() == ks.len(),
        forall|i: int| 0 <= i ==> #[trigger] nth(ks@, i) == n * nth(r.0@, i) + nth(r.1@, i),
{
    reveal(nth);
    let (mut q, mut s): (Vec<i64>, Vec<i64>) = (Vec::new(), Vec::new());
    while q.len() < ks.len()
        invariant
            0 < n <= i64::MAX && q.len() == s.len() && q.len() <= ks.len(),
            forall|i: int| 0 <= i < q.len() ==> #[trigger] ks@[i] == n * q@[i] + s@[i],
        decreases ks.len() - q.len(),
    {
        let (a, b) = number_divided(ks[q.len()], n);
        q.push(a);
        s.push(b);
    }
    proof {
        lemma_all_factors(ks@, n as int, q@, s@);
    }
    (q, s)
}

/// `p = n * first + second`, where no factor of the second reaches `n`: what `n` divides is taken
/// out.
pub fn taken_out(p: &IndexForm, n: u64) -> (r: (IndexForm, IndexForm))
    requires
        0 < n <= i64::MAX,
    ensures
        r.0.words@.len() == p.words@.len() && r.1.words@.len() == p.words@.len(),
        r.0.steps@.len() == p.steps@.len() && r.1.steps@.len() == p.steps@.len(),
        forall|words: WordValues, at: Seq<int>| #[trigger]
            p.value(words, at) == n * r.0.value(words, at) + r.1.value(words, at),
{
    let (c, s, w) = (
        number_divided(p.constant, n),
        list_divided(&p.steps, n),
        list_divided(&p.words, n),
    );
    let q = IndexForm { constant: c.0, steps: s.0, words: w.0 };
    let r = IndexForm { constant: c.1, steps: s.1, words: w.1 };
    proof {
        assert forall|words: WordValues, at: Seq<int>| #[trigger]
            p.value(words, at) == n * q.value(words, at) + r.value(words, at) by {
            lemma_sum_of_forms((*p, n as int, q, r), words, at);
        }
    }
    (q, r)
}

/// Quotient and rest are these, if the rest is one.
pub proof fn lemma_quotient_and_rest(x: int, n: int, (a, b): (int, int))
    requires
        x == n * a + b && 0 <= b < n,
    ensures
        a == x / n && b == x % n,
{
    lemma_mul_is_commutative(n, a);
    lemma_fundamental_div_mod_converse(x, n, a, b);
}

/// **Quotient and rest of a form by a number**, as forms. Each factor is divided, and the rests
/// have to stay below `n` together; else the answer is how a digit could be divided.
pub fn divided(p: &IndexForm, n: u64, ranges: &KnownRanges) -> (r: Result<
    (IndexForm, IndexForm),
    DigitNeed,
>)
    ensures
        r matches Ok(qr) ==> n > 0 && qr.0.words@.len() == p.words@.len() && qr.1.words@.len()
            == p.words@.len(),
        r matches Ok(qr) ==> forall|words: WordValues, at: Seq<int>| #[trigger]
            within(*ranges, words, at) ==> qr.0.value(words, at) == p.value(words, at) / (n as int)
                && qr.1.value(words, at) == p.value(words, at) % (n as int),
{
    if n == 0 || n > i64::MAX as u64 {
        return Err(DigitNeed::Refused);
    }
    let (q, r) = taken_out(p, n);
    if !is_inside(&r, n, ranges) {
        return Err(finer(&r, n, ranges));
    }
    proof {
        assert forall|words: WordValues, at: Seq<int>| #[trigger]
            within(*ranges, words, at) implies q.value(words, at) == p.value(words, at) / (n as int)
            && r.value(words, at) == p.value(words, at) % (n as int) by {
            let (a, b) = (q.value(words, at), r.value(words, at));
            assert(p.value(words, at) == n * a + b);
            lemma_quotient_and_rest(p.value(words, at), n as int, (a, b));
        }
    }
    Ok((q, r))
}

/// **Whether the form is below `n`**, the same answer at all places.
pub fn is_below(p: &IndexForm, n: u64, ranges: &KnownRanges) -> (r: Result<bool, DigitNeed>)
    ensures
        r matches Ok(yes) ==> forall|words: WordValues, at: Seq<int>| #[trigger]
            within(*ranges, words, at) ==> (p.value(words, at) < n) == yes,
{
    let Some((low, high)) = bounds(p, ranges) else {
        return Err(DigitNeed::Refused);
    };
    if (high as i128) < n as i128 {
        Ok(true)
    } else if low as i128 >= n as i128 {
        Ok(false)
    } else {
        match cut_for(p, n, ranges) {
            Some(need) => Err(need),
            None => Err(DigitNeed::Refused),
        }
    }
}

} // verus!
