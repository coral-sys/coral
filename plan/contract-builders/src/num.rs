//! Numbers and conditions of a contract. A [`Num`] is a sum of the core ([`Affine`]), and what it
//! says at a point is what the core's `eval_affine` says.
use coral_plan_analysis::copies::copy_affine;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use crate::said::constant;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_div_nonincreasing;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_by_zero_is_zero, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_div_is_ordered_by_denominator;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Why a contract is refused.
pub type WhyNot = &'static str;

/// The first of two refusals.
pub fn first(a: Option<WhyNot>, b: Option<WhyNot>) -> (r: Option<WhyNot>)
    ensures
        r is None <==> a is None && b is None,
{
    if a.is_some() {
        a
    } else {
        b
    }
}

/// The sum of two numbers that both have a value.
// verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
pub open spec fn plus(a: Option<int>, b: Option<int>) -> Option<int> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x + y),
        _ => None,
    }
}

/// `k` times a number that has a value.
// verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
pub open spec fn times(a: Option<int>, k: int) -> Option<int> {
    match a {
        Some(x) => Some(k * x),
        None => None,
    }
}

/// A number of a contract: a sum, or a refusal.
#[derive(Clone)]
pub struct Num {
    sum: AffineData,
    refused: Option<WhyNot>,
}

impl Num {
    /// The core's sum.
    pub closed spec fn sum(self) -> Affine {
        self.sum.den()
    }

    /// It was not refused.
    pub closed spec fn ok(self) -> bool {
        self.refused is None
    }

    /// Its value at the point `pt`.
    // verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
    pub open spec fn says(self, m: Mem, args: Args, pt: Point) -> Option<int> {
        eval_affine(m, args, pt, self.sum())
    }

    /// The same number once more.
    pub fn again(&self) -> (r: Num)
        ensures
            r.ok() == self.ok(),
            r.sum() == self.sum(),
    {
        Num { sum: copy_affine(&self.sum), refused: self.refused }
    }

    /// The sum `d`.
    pub(crate) fn of(d: AffineData) -> (r: Num)
        ensures
            r.ok() && r.sum() == d.den(),
    {
        Num { sum: d, refused: None }
    }

    /// The data, or the refusal.
    pub fn data(self) -> (r: Result<AffineData, WhyNot>)
        ensures
            r is Ok <==> self.ok(),
            r matches Ok(d) ==> d.den() == self.sum(),
    {
        match self.refused {
            None => Ok(self.sum),
            Some(why) => Err(why),
        }
    }

    /// Its value as a size; none for one that was refused.
    pub fn size(&self) -> (r: Option<usize>)
        ensures
            r matches Some(n) ==> self.ok() && forall|m: Mem, args: Args, pt: Point| #[trigger]
                self.says(m, args, pt) == Some(n as int),
    {
        match self.constant() {
            Some(n) => if 0 <= n && n as u128 <= usize::MAX as u128 {
                Some(n as usize)
            } else {
                None
            },
            None => None,
        }
    }

    /// Why it was refused.
    pub fn why(&self) -> (r: Option<WhyNot>)
        ensures
            r is None <==> self.ok(),
    {
        self.refused
    }

    /// It is the number 1, and no sum that only comes to it.
    pub(crate) fn is_one(&self) -> (r: bool)
        ensures
            r ==> self.sum() == constant(1),
    {
        let linear = &self.sum.linear;
        let r = linear.constant == 1 && linear.terms.len() == 0 && linear.stride_terms.len() == 0
            && self.sum.words.len() == 0;
        proof {
            if r {
                assert(self.sum().words =~= Seq::empty());
                assert(self.sum().linear.terms =~= Seq::empty());
                assert(self.sum().linear.stride_terms =~= Seq::empty());
            }
        }
        r
    }

    /// Its value, where it has no variable and no word; none for one that was refused.
    pub fn constant(&self) -> (r: Option<i64>)
        ensures
            r matches Some(n) ==> self.ok() && forall|m: Mem, args: Args, pt: Point| #[trigger]
                self.says(m, args, pt) == Some(n as int),
    {
        if self.refused.is_none() && self.sum.linear.terms.len() == 0
            && self.sum.linear.stride_terms.len() == 0 && self.sum.words.len() == 0 {
            Some(self.sum.linear.constant)
        } else {
            None
        }
    }
}

/// A sum with these parts.
fn made(constant: i64, terms: Vec<(i64, VarData)>, words: Vec<(i64, WordData)>) -> (r: Num)
    ensures
        r.ok(),
        r.sum() == (Affine {
            linear: Linear {
                constant: constant as int,
                terms: terms@.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den())),
                stride_terms: Seq::empty(),
            },
            words: words@.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den())),
        }),
        terms@.len() == 0 && words@.len() == 0 ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.says(m, args, pt) == Some(constant as int),
{
    let stride_terms: Vec<(u64, u64)> = Vec::new();
    let r = Num {
        sum: AffineData { linear: LinearData { constant, terms, stride_terms }, words },
        refused: None,
    };
    assert(r.sum().linear.stride_terms =~= Seq::empty());
    r
}

/// A refused number.
pub fn refused(why: WhyNot) -> (r: Num)
    ensures
        !r.ok(),
{
    let mut r = made(0, Vec::new(), Vec::new());
    r.refused = Some(why);
    r
}

/// What a text may write where a number stands.
pub trait IntoNum: Sized {
    /// Its value at the point `pt`.
    spec fn val(self, m: Mem, args: Args, pt: Point) -> Option<int>;

    /// It was not refused.
    spec fn fine(self) -> bool;

    /// It as a number.
    fn num(self) -> (r: Num)
        ensures
            r.ok() ==> self.fine() && forall|m: Mem, args: Args, pt: Point| #[trigger]
                r.says(m, args, pt) == self.val(m, args, pt),
    ;
}

/// `a` is the constant `n`.
// verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn always<A: IntoNum>(a: A, n: int) -> bool {
    a.fine() && forall|m: Mem, args: Args, pt: Point| #[trigger] a.val(m, args, pt) == Some(n)
}

impl IntoNum for Num {
    // verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
    open spec fn val(self, m: Mem, args: Args, pt: Point) -> Option<int> {
        self.says(m, args, pt)
    }

    // verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
    open spec fn fine(self) -> bool {
        self.ok()
    }

    fn num(self) -> Num {
        self
    }
}

impl IntoNum for usize {
    // verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
    open spec fn val(self, m: Mem, args: Args, pt: Point) -> Option<int> {
        Some(self as int)
    }

    // verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
    open spec fn fine(self) -> bool {
        true
    }

    fn num(self) -> Num {
        if self as u128 <= i64::MAX as u128 {
            made(self as i64, Vec::new(), Vec::new())
        } else {
            refused("a size of 2^63 or more fits no number of the plan")
        }
    }
}

impl IntoNum for i32 {
    // verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
    open spec fn val(self, m: Mem, args: Args, pt: Point) -> Option<int> {
        Some(self as int)
    }

    // verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
    open spec fn fine(self) -> bool {
        true
    }

    fn num(self) -> Num {
        made(self as i64, Vec::new(), Vec::new())
    }
}

impl IntoNum for u32 {
    // verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
    open spec fn val(self, m: Mem, args: Args, pt: Point) -> Option<int> {
        Some(self as int)
    }

    // verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
    open spec fn fine(self) -> bool {
        true
    }

    fn num(self) -> Num {
        made(self as i64, Vec::new(), Vec::new())
    }
}

/// A coordinate of a box ([`crate::boxes::Bounds::below`]).
#[derive(Clone, Copy)]
// verus-lint: allow(newtypes-at-home): a coordinate of a text's own box, which no other crate names
pub struct Coord {
    /// Its place in the box.
    pub place: u64,
}

impl IntoNum for Coord {
    // verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
    open spec fn val(self, m: Mem, args: Args, pt: Point) -> Option<int> {
        var_val(args, pt, Var::Dim(DimId(self.place as nat)))
    }

    // verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
    open spec fn fine(self) -> bool {
        true
    }

    fn num(self) -> Num {
        let mut terms: Vec<(i64, VarData)> = Vec::new();
        terms.push((1, VarData::Dim(self.place)));
        let r = made(0, terms, Vec::new());
        proof {
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                r.says(m, args, pt) == self.val(m, args, pt) by {
                one_term_says(m, args, pt, r.sum());
            }
        }
        r
    }
}

/// A live count, or another number that the plan gives: parameter `param`; `size`: the most that
/// the launch is captured for.
#[derive(Clone, Copy)]
pub struct LiveCount {
    /// Its number in the plan.
    pub param: ParamIx,
    /// The size it is captured at.
    pub size: usize,
    /// The least that it is.
    pub least: usize,
}

impl IntoNum for LiveCount {
    // verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
    open spec fn val(self, m: Mem, args: Args, pt: Point) -> Option<int> {
        var_val(args, pt, Var::Param(ParamId(self.param.0 as nat)))
    }

    // verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
    open spec fn fine(self) -> bool {
        true
    }

    fn num(self) -> Num {
        let mut terms: Vec<(i64, VarData)> = Vec::new();
        terms.push((1, VarData::Param(self.param)));
        let r = made(0, terms, Vec::new());
        proof {
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                r.says(m, args, pt) == self.val(m, args, pt) by {
                one_term_says(m, args, pt, r.sum());
            }
        }
        r
    }
}

/// `x` as a number.
pub fn num<X: IntoNum>(x: X) -> (r: Num)
    ensures
        r.ok() ==> x.fine() && forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.says(m, args, pt) == x.val(m, args, pt),
{
    x.num()
}

impl LiveCount {
    /// The size it is captured at.
    pub fn size(self) -> (r: usize)
        ensures
            r == self.size,
    {
        self.size
    }
}

// ---------------------------------------------------------------- Sums one behind the other, and
// times a constant
/// A sum of one term says what its variable says.
proof fn one_term_says(m: Mem, args: Args, pt: Point, a: Affine)
    requires
        a.linear.constant == 0,
        a.linear.terms.len() == 1,
        a.linear.terms[0].0 == 1,
        a.linear.stride_terms.len() == 0,
        a.words.len() == 0,
    ensures
        eval_affine(m, args, pt, a) == var_val(args, pt, a.linear.terms[0].1),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

proof fn terms_front(args: Args, pt: Point, a: Seq<(int, Var)>, b: Seq<(int, Var)>, n: nat)
    requires
        n <= a.len(),
    ensures
        sum_terms(args, pt, a + b, n) == sum_terms(args, pt, a, n),
    decreases n,
{
    hide(var_val);
    if n > 0 {
        terms_front(args, pt, a, b, (n - 1) as nat);
        assert((a + b)[n - 1] == a[n - 1]);
    }
}

proof fn terms_behind(args: Args, pt: Point, a: Seq<(int, Var)>, b: Seq<(int, Var)>, n: nat)
    requires
        n <= b.len(),
    ensures
        sum_terms(args, pt, a + b, a.len() + n) == plus(
            sum_terms(args, pt, a, a.len()),
            sum_terms(args, pt, b, n),
        ),
    decreases n,
{
    hide(var_val);
    if n > 0 {
        terms_behind(args, pt, a, b, (n - 1) as nat);
        assert((a + b)[a.len() + n - 1] == b[n - 1]);
    } else {
        terms_front(args, pt, a, b, a.len());
    }
}

proof fn words_front(
    m: Mem,
    args: Args,
    pt: Point,
    a: Seq<(int, Word)>,
    b: Seq<(int, Word)>,
    n: nat,
)
    requires
        n <= a.len(),
    ensures
        sum_words(m, args, pt, a + b, n) == sum_words(m, args, pt, a, n),
    decreases n,
{
    hide(word_value);
    if n > 0 {
        words_front(m, args, pt, a, b, (n - 1) as nat);
        assert((a + b)[n - 1] == a[n - 1]);
    }
}

proof fn words_behind(
    m: Mem,
    args: Args,
    pt: Point,
    a: Seq<(int, Word)>,
    b: Seq<(int, Word)>,
    n: nat,
)
    requires
        n <= b.len(),
    ensures
        sum_words(m, args, pt, a + b, a.len() + n) == plus(
            sum_words(m, args, pt, a, a.len()),
            sum_words(m, args, pt, b, n),
        ),
    decreases n,
{
    hide(word_value);
    if n > 0 {
        words_behind(m, args, pt, a, b, (n - 1) as nat);
        assert((a + b)[a.len() + n - 1] == b[n - 1]);
    } else {
        words_front(m, args, pt, a, b, a.len());
    }
}

/// The terms `b` are the terms `a`, each `k` times.
spec fn terms_scaled(a: Seq<(int, Var)>, b: Seq<(int, Var)>, k: int) -> bool {
    &&& a.len() == b.len()
    &&& forall|i: int| 0 <= i < a.len() ==> #[trigger] b[i] == (k * a[i].0, a[i].1)
}

/// The words `b` are the words `a`, each `k` times.
spec fn words_scaled(a: Seq<(int, Word)>, b: Seq<(int, Word)>, k: int) -> bool {
    &&& a.len() == b.len()
    &&& forall|i: int| 0 <= i < a.len() ==> #[trigger] b[i] == (k * a[i].0, a[i].1)
}

proof fn terms_times(args: Args, pt: Point, a: Seq<(int, Var)>, b: Seq<(int, Var)>, k: int, n: nat)
    requires
        terms_scaled(a, b, k),
        n <= a.len(),
    ensures
        sum_terms(args, pt, b, n) == times(sum_terms(args, pt, a, n), k),
    decreases n,
{
    hide(var_val);
    if n > 0 {
        let c = a[n - 1].0;
        terms_times(args, pt, a, b, k, (n - 1) as nat);
        assert(b[n - 1] == (k * c, a[n - 1].1));
        match (sum_terms(args, pt, a, (n - 1) as nat), var_val(args, pt, a[n - 1].1)) {
            (Some(r), Some(x)) => {
                lemma_mul_is_associative(k, c, x);
                lemma_mul_is_distributive_add(k, r, c * x);
                assert(sum_terms(args, pt, a, n) == Some(r + c * x));
                assert(sum_terms(args, pt, b, n) == Some(k * r + (k * c) * x));
            },
            _ => {},
        }
    } else {
        lemma_mul_by_zero_is_zero(k);
    }
}

proof fn words_times(
    m: Mem,
    args: Args,
    pt: Point,
    a: Seq<(int, Word)>,
    b: Seq<(int, Word)>,
    k: int,
    n: nat,
)
    requires
        words_scaled(a, b, k),
        n <= a.len(),
    ensures
        sum_words(m, args, pt, b, n) == times(sum_words(m, args, pt, a, n), k),
    decreases n,
{
    hide(word_value);
    if n > 0 {
        words_times(m, args, pt, a, b, k, (n - 1) as nat);
        assert(b[n - 1] == (k * a[n - 1].0, a[n - 1].1));
        if let (Some(r), Some(x)) = (
            sum_words(m, args, pt, a, (n - 1) as nat),
            word_value(m, args, pt, a[n - 1].1),
        ) {
            let c = a[n - 1].0;
            lemma_mul_is_associative(k, c, x);
            lemma_mul_is_distributive_add(k, r, c * x);
        }
    } else {
        lemma_mul_by_zero_is_zero(k);
    }
}

/// [`joined_says`] of the parts without a word.
proof fn joined_linear_says(args: Args, pt: Point, a: Linear, b: Linear, s: Linear)
    requires
        s.constant == a.constant + b.constant,
        s.terms == a.terms + b.terms,
        ({
            ||| a.stride_terms.len() == 0 && s.stride_terms == b.stride_terms
            ||| b.stride_terms.len() == 0 && s.stride_terms == a.stride_terms
        }),
    ensures
        eval_linear(args, pt, s) == plus(eval_linear(args, pt, a), eval_linear(args, pt, b)),
{
    hide(var_val);
    terms_behind(args, pt, a.terms, b.terms, b.terms.len());
}

/// A sum with the terms of `b` behind those of `a` says the sum of both.
proof fn joined_says(m: Mem, args: Args, pt: Point, a: Affine, b: Affine, s: Affine)
    requires
        s.linear.constant == a.linear.constant + b.linear.constant,
        s.linear.terms == a.linear.terms + b.linear.terms,
        s.words == a.words + b.words,
        ({
            ||| a.linear.stride_terms.len() == 0 && s.linear.stride_terms == b.linear.stride_terms
            ||| b.linear.stride_terms.len() == 0 && s.linear.stride_terms == a.linear.stride_terms
        }),
    ensures
        eval_affine(m, args, pt, s) == plus(
            eval_affine(m, args, pt, a),
            eval_affine(m, args, pt, b),
        ),
{
    hide(eval_linear);
    hide(word_value);
    joined_linear_says(args, pt, a.linear, b.linear, s.linear);
    words_behind(m, args, pt, a.words, b.words, b.words.len());
}

/// A sum whose parts are those of `a`, each `k` times, says `k` times what `a` says.
proof fn scaled_says(m: Mem, args: Args, pt: Point, a: Affine, s: Affine, k: int)
    requires
        s.linear.constant == k * a.linear.constant,
        terms_scaled(a.linear.terms, s.linear.terms, k),
        words_scaled(a.words, s.words, k),
        a.linear.stride_terms.len() == 0 && s.linear.stride_terms.len() == 0,
    ensures
        eval_affine(m, args, pt, s) == times(eval_affine(m, args, pt, a), k),
{
    hide(var_val);
    hide(word_value);
    terms_times(args, pt, a.linear.terms, s.linear.terms, k, a.linear.terms.len());
    words_times(m, args, pt, a.words, s.words, k, a.words.len());
    let c = a.linear.constant;
    if let (Some(x), Some(y)) = (
        sum_terms(args, pt, a.linear.terms, a.linear.terms.len()),
        sum_words(m, args, pt, a.words, a.words.len()),
    ) {
        lemma_mul_is_distributive_add(k, c, x);
        lemma_mul_is_distributive_add(k, c + x, y);
    }
}

const TOO_LARGE: WhyNot = "a number of the contract does not fit 63 bits";

/// The sum of two numbers, with the terms of `b` behind those of `a`.
fn joined(a: Num, b: Num) -> (r: Num)
    ensures
        r.ok() ==> a.ok() && b.ok(),
        r.ok() ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.says(m, args, pt) == plus(a.says(m, args, pt), b.says(m, args, pt)),
{
    let ghost (sa, sb) = (a.sum(), b.sum());
    let why = first(a.why(), b.why());
    let AffineData { linear: LinearData { constant: c, mut terms, stride_terms }, mut words } =
        a.sum;
    let AffineData {
        linear: LinearData { constant: d, terms: mut terms_b, stride_terms: strides_b },
        words: mut words_b,
    } = b.sum;
    if let Some(why) = why {
        return refused(why);
    }
    if stride_terms.len() > 0 && strides_b.len() > 0 {
        return refused("two products of a coordinate and a live count in one sum");
    }
    let constant = match c.checked_add(d) {
        Some(n) => n,
        None => return refused(TOO_LARGE),
    };
    terms.append(&mut terms_b);
    words.append(&mut words_b);
    let stride_terms = if strides_b.len() > 0 {
        strides_b
    } else {
        stride_terms
    };
    let r = Num {
        sum: AffineData { linear: LinearData { constant, terms, stride_terms }, words },
        refused: None,
    };
    proof {
        let s = r.sum();
        assert(s.linear.terms =~= sa.linear.terms + sb.linear.terms);
        assert(s.words =~= sa.words + sb.words);
        assert(s.linear.stride_terms =~= if sb.linear.stride_terms.len() > 0 {
            sb.linear.stride_terms
        } else {
            sa.linear.stride_terms
        });
        assert forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.says(m, args, pt) == plus(a.says(m, args, pt), b.says(m, args, pt)) by {
            joined_says(m, args, pt, sa, sb, s);
        }
    }
    r
}

/// `k` times `a`.
fn scaled(a: Num, k: i64) -> (r: Num)
    ensures
        r.ok() ==> a.ok(),
        r.ok() ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.says(m, args, pt) == times(a.says(m, args, pt), k as int),
{
    let ghost sa = a.sum();
    let AffineData { linear: LinearData { constant, terms, stride_terms }, words } = a.sum;
    if let Some(why) = a.refused {
        return refused(why);
    }
    if stride_terms.len() > 0 {
        return refused("a product of a coordinate and a live count is not multiplied");
    }
    let constant = match constant.checked_mul(k) {
        Some(n) => n,
        None => return refused(TOO_LARGE),
    };
    let mut out: Vec<(i64, VarData)> = Vec::new();
    let mut out_words: Vec<(i64, WordData)> = Vec::new();
    let ghost all = terms@;
    let ghost all_words = words@;
    for t in it: terms
        invariant
            it.seq() == all,
            out@.len() == it.index@,
            forall|i: int|
                0 <= i < it.index@ ==> (#[trigger] out@[i]).0 as int == k as int * all[i].0 as int
                    && out@[i].1.den() == all[i].1.den(),
    {
        let (c, v) = t;
        match c.checked_mul(k) {
            Some(n) => {
                proof {
                    lemma_mul_is_commutative(k as int, c as int);
                }
                out.push((n, v));
            },
            None => return refused(TOO_LARGE),
        }
    }
    for w in it: words
        invariant
            it.seq() == all_words,
            out_words@.len() == it.index@,
            forall|i: int|
                0 <= i < it.index@ ==> (#[trigger] out_words@[i]).0 as int == k as int
                    * all_words[i].0 as int && out_words@[i].1.den() == all_words[i].1.den(),
    {
        let (c, v) = w;
        match c.checked_mul(k) {
            Some(n) => {
                proof {
                    lemma_mul_is_commutative(k as int, c as int);
                }
                out_words.push((n, v));
            },
            None => return refused(TOO_LARGE),
        }
    }
    let r = made(constant, out, out_words);
    proof {
        let s = r.sum();
        assert(terms_scaled(sa.linear.terms, s.linear.terms, k as int));
        assert(words_scaled(sa.words, s.words, k as int));
        assert(sa.linear.stride_terms.len() == 0);
        lemma_mul_is_commutative(k as int, sa.linear.constant);
        assert forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.says(m, args, pt) == times(a.says(m, args, pt), k as int) by {
            scaled_says(m, args, pt, sa, s, k as int);
        }
    }
    r
}

/// The product of two numbers that both have a value.
// verus-lint: allow(no-new-open-spec): the meaning of a number, which a reader of a contract reads
pub open spec fn product(a: Option<int>, b: Option<int>) -> Option<int> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x * y),
        _ => None,
    }
}

/// `a + b`.
pub fn add<A: IntoNum, B: IntoNum>(a: A, b: B) -> (r: Num)
    ensures
        r.ok() ==> a.fine() && b.fine() && forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.says(m, args, pt) == plus(a.val(m, args, pt), b.val(m, args, pt)),
{
    joined(a.num(), b.num())
}

/// `-a`.
pub fn neg<A: IntoNum>(a: A) -> (r: Num)
    ensures
        r.ok() ==> a.fine() && forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.says(m, args, pt) == times(a.val(m, args, pt), -1),
{
    scaled(a.num(), -1)
}

/// `a - b`.
pub fn sub<A: IntoNum, B: IntoNum>(a: A, b: B) -> (r: Num)
    ensures
        r.ok() ==> a.fine() && b.fine() && forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.says(m, args, pt) == plus(a.val(m, args, pt), times(b.val(m, args, pt), -1)),
{
    let a = a.num();
    let less = scaled(b.num(), -1);
    joined(a, less)
}

/// `a * b`, where one of them is a constant.
pub fn mul<A: IntoNum, B: IntoNum>(a: A, b: B) -> (r: Num)
    ensures
        r.ok() ==> a.fine() && b.fine() && forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.says(m, args, pt) == product(a.val(m, args, pt), b.val(m, args, pt)),
{
    let (x, y) = (a.num(), b.num());
    if x.refused.is_some() {
        return x;
    }
    if y.refused.is_some() {
        return y;
    }
    match x.constant() {
        Some(k) => {
            let r = scaled(y, k);
            proof {
                if r.ok() {
                    assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                        r.says(m, args, pt) == product(a.val(m, args, pt), b.val(m, args, pt)) by {
                        assert(x.says(m, args, pt) == Some(k as int));
                        assert(y.says(m, args, pt) == b.val(m, args, pt));
                    }
                }
            }
            r
        },
        None => match y.constant() {
            Some(k) => {
                let r = scaled(x, k);
                proof {
                    if r.ok() {
                        assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                            r.says(m, args, pt) == product(
                                a.val(m, args, pt),
                                b.val(m, args, pt),
                            ) by {
                            assert(y.says(m, args, pt) == Some(k as int));
                            assert(x.says(m, args, pt) == a.val(m, args, pt));
                            if let Some(v) = x.says(m, args, pt) {
                                lemma_mul_is_commutative(k as int, v);
                            }
                        }
                    }
                }
                r
            },
            None => refused("a product of two numbers that are no constants"),
        },
    }
}

/// `a / b` of two constants that leaves no rest.
pub fn div<A: IntoNum, B: IntoNum>(a: A, b: B) -> (r: Num)
    ensures
        r.ok() ==> exists|j: int, k: int| #[trigger]
            always(a, j) && #[trigger] always(b, k) && k > 0 && j % k == 0 && always(r, j / k),
{
    proof {
        reveal(always::<usize>);
    }
    let (x, y) = (a.num(), b.num());
    if x.refused.is_some() {
        return x;
    }
    if y.refused.is_some() {
        return y;
    }
    match (x.constant(), y.constant()) {
        (Some(j), Some(k)) => {
            if j < 0 || k <= 0 {
                return refused("a size of the contract is divided by 0, or is below 0");
            }
            let (n, by) = (j as u64, k as u64);
            if n % by != 0 {
                return refused("a division in a size of the contract leaves a rest");
            }
            let q = n / by;
            proof {
                lemma_div_nonincreasing(n as int, by as int);
            }
            let r = made(q as i64, Vec::new(), Vec::new());
            proof {
                let (a_, b_) = (j as int, k as int);
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    a.val(m, args, pt) == Some(a_) by {
                    assert(x.says(m, args, pt) == Some(a_));
                }
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    b.val(m, args, pt) == Some(b_) by {
                    assert(y.says(m, args, pt) == Some(b_));
                }
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    r.val(m, args, pt) == Some(a_ / b_) by {
                    assert(r.says(m, args, pt) == Some(q as int));
                }
                assert(always(a, a_) && always(b, b_));
                assert(b_ > 0 && a_ % b_ == 0 && always(r, a_ / b_));
            }
            r
        },
        _ => refused("only constants are divided: a coordinate is split by name, `split(j, N)`"),
    }
}

/// The integer of kind `kind` at index `i` of the buffer `buffer`: the core's word there.
// verus-lint: allow(no-new-open-spec): the meaning of a word of a buffer, which a reader of a contract reads
// verus-lint: allow(closed-by-default-owed): one word of memory, read by the core's `word_value`: long by its fields alone, without a quantifier
pub open spec fn word_at(
    m: Mem,
    args: Args,
    buffer: BufferIx,
    kind: WordKindData,
    i: Option<int>,
) -> Option<int> {
    match i {
        Some(i) => word_value(
            m,
            args,
            Seq::empty(),
            Word {
                buffer: BufferId(buffer.0 as nat),
                index: Linear { constant: i, terms: Seq::empty(), stride_terms: Seq::empty() },
                kind: kind.den(),
            },
        ),
        None => None,
    }
}

/// `j / k`, one more for a rest.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn rounded(j: int, k: int) -> int {
    if j % k == 0 {
        j / k
    } else {
        j / k + 1
    }
}

/// What `a / b` of two constants leaves.
pub fn rem<A: IntoNum, B: IntoNum>(a: A, b: B) -> (r: Num)
    ensures
        r.ok() ==> exists|j: int, k: int| #[trigger]
            always(a, j) && #[trigger] always(b, k) && 0 <= j && 0 < k && always(r, j % k),
{
    let (x, y) = (a.num(), b.num());
    let r = rested(x, y, true);
    proof {
        if r.ok() {
            always_moved(a, b, x, y);
        }
    }
    r
}

/// `a / b` of two constants, rounded up.
pub fn div_ceil<A: IntoNum, B: IntoNum>(a: A, b: B) -> (r: Num)
    ensures
        r.ok() ==> exists|j: int, k: int| #[trigger]
            always(a, j) && #[trigger] always(b, k) && 0 <= j && 0 < k && always(r, rounded(j, k)),
{
    let (x, y) = (a.num(), b.num());
    let r = rested(x, y, false);
    proof {
        if r.ok() {
            always_moved(a, b, x, y);
        }
    }
    r
}

/// The numbers that [`round_up`] makes on its way.
ghost struct RoundedUp {
    y: Num,
    under: Num,
    up: Num,
    one: Num,
    by: Num,
    r: Num,
}

/// `r` is `up * by`, where `up` is `a / b` rounded up: the least multiple of `b` that is no less
/// than `a`.
proof fn lemma_rounded_up<A: IntoNum, B: IntoNum>(a: A, b: B, n: RoundedUp)
    requires
        a.fine() && b.fine() && n.up.ok() && n.r.ok(),
        forall|m: Mem, args: Args, pt: Point| #[trigger]
            n.y.says(m, args, pt) == b.val(m, args, pt),
        n.under.sum() == n.y.sum() && n.under.ok() == n.y.ok() && n.by.sum() == n.y.sum()
            && n.by.ok() == n.y.ok(),
        n.one.sum() == n.up.sum() && n.one.ok() == n.up.ok(),
        exists|j: int, k: int| #[trigger]
            always(a, j) && #[trigger] always(n.under, k) && 0 <= j && 0 < k && always(
                n.up,
                rounded(j, k),
            ),
        forall|m: Mem, args: Args, pt: Point| #[trigger]
            n.r.says(m, args, pt) == product(n.one.val(m, args, pt), n.by.val(m, args, pt)),
    ensures
        exists|j: int, k: int| #[trigger]
            always(a, j) && #[trigger] always(b, k) && 0 <= j && 0 < k && always(
                n.r,
                rounded(j, k) * k,
            ),
{
    reveal(always::<usize>);
    let RoundedUp { y, under, up, one: g, by: h, r } = n;
    let (j, k) = choose|j: int, k: int| #[trigger]
        always(a, j) && #[trigger] always(under, k) && 0 <= j && 0 < k && always(up, rounded(j, k));
    assert forall|m: Mem, args: Args, pt: Point| #[trigger] b.val(m, args, pt) == Some(k) by {
        assert(y.says(m, args, pt) == b.val(m, args, pt));
        assert(under.val(m, args, pt) == Some(k));
    }
    assert(always(b, k));
    assert forall|m: Mem, args: Args, pt: Point| #[trigger]
        r.says(m, args, pt) == Some(rounded(j, k) * k) by {
        assert(up.val(m, args, pt) == Some(rounded(j, k)));
        assert(g.val(m, args, pt) == up.val(m, args, pt));
        assert(under.val(m, args, pt) == Some(k));
        assert(h.val(m, args, pt) == under.val(m, args, pt));
    }
    is_always(r, rounded(j, k) * k);
}

/// The least multiple of `b` that is no less than `a`, two constants.
pub fn round_up<A: IntoNum, B: IntoNum>(a: A, b: B) -> (r: Num)
    ensures
        r.ok() ==> exists|j: int, k: int| #[trigger]
            always(a, j) && #[trigger] always(b, k) && 0 <= j && 0 < k && always(
                r,
                rounded(j, k) * k,
            ),
{
    proof {
        reveal(always::<usize>);
    }
    let y = b.num();
    let by = y.again();
    let ghost under = by;
    let up = div_ceil(a, by);
    let (one, two) = (up.again(), y.again());
    let ghost (g, h) = (one, two);
    let r = mul(one, two);
    proof {
        if r.ok() {
            lemma_rounded_up(a, b, RoundedUp { y, under, up, one: g, by: h, r });
        }
    }
    r
}

/// A number that says `n` at every point is the constant `n`.
proof fn is_always(x: Num, n: int)
    requires
        x.ok(),
        forall|m: Mem, args: Args, pt: Point| #[trigger] x.says(m, args, pt) == Some(n),
    ensures
        always(x, n),
{
    reveal(always::<usize>);
    assert forall|m: Mem, args: Args, pt: Point| #[trigger] x.val(m, args, pt) == Some(n) by {
        assert(x.says(m, args, pt) == Some(n));
    }
}

/// What `x` and `y` are always, `a` and `b` are.
proof fn always_moved<A: IntoNum, B: IntoNum>(a: A, b: B, x: Num, y: Num)
    requires
        a.fine() && b.fine(),
        forall|m: Mem, args: Args, pt: Point| #[trigger] x.says(m, args, pt) == a.val(m, args, pt),
        forall|m: Mem, args: Args, pt: Point| #[trigger] y.says(m, args, pt) == b.val(m, args, pt),
    ensures
        forall|j: int| #[trigger] always(x, j) ==> always(a, j),
        forall|k: int| #[trigger] always(y, k) ==> always(b, k),
{
    reveal(always::<usize>);
    assert forall|j: int| #[trigger] always(x, j) implies always(a, j) by {
        assert forall|m: Mem, args: Args, pt: Point| #[trigger] a.val(m, args, pt) == Some(j) by {
            assert(x.val(m, args, pt) == Some(j));
            assert(x.says(m, args, pt) == a.val(m, args, pt));
        }
    }
    assert forall|k: int| #[trigger] always(y, k) implies always(b, k) by {
        assert forall|m: Mem, args: Args, pt: Point| #[trigger] b.val(m, args, pt) == Some(k) by {
            assert(y.val(m, args, pt) == Some(k));
            assert(y.says(m, args, pt) == b.val(m, args, pt));
        }
    }
}

/// Of `x / y` the rest, or the quotient with one more for a rest.
fn rested(x: Num, y: Num, rest: bool) -> (r: Num)
    ensures
        r.ok() ==> x.ok() && y.ok() && exists|j: int, k: int| #[trigger]
            always(x, j) && #[trigger] always(y, k) && 0 <= j && 0 < k && always(
                r,
                if rest {
                    j % k
                } else {
                    rounded(j, k)
                },
            ),
{
    if x.refused.is_some() {
        return x;
    }
    if y.refused.is_some() {
        return y;
    }
    match (x.constant(), y.constant()) {
        (Some(j), Some(k)) => {
            if j < 0 || k <= 0 {
                return refused("a size of the contract is divided by 0, or is below 0");
            }
            let (up, by) = (j as u64, k as u64);
            let (whole, left) = (up / by, up % by);
            proof {
                lemma_div_is_ordered_by_denominator(up as int, 1, by as int);
            }
            let r: i64 = if rest {
                left as i64
            } else if left == 0 {
                whole as i64
            } else {
                match (whole as i64).checked_add(1) {
                    Some(n) => n,
                    None => return refused(TOO_LARGE),
                }
            };
            let n = made(r, Vec::new(), Vec::new());
            proof {
                let (a, b) = (j as int, k as int);
                is_always(x, a);
                is_always(y, b);
                is_always(n, r as int);
                assert(rest ==> r as int == a % b);
                assert(!rest ==> r as int == rounded(a, b));
            }
            n
        },
        _ => refused("only constants are divided: a coordinate is split by name, `split(j, N)`"),
    }
}

/// A sum of one word, read at the place that `at` says, says the word there.
proof fn one_word_says(
    m: Mem,
    args: Args,
    pt: Point,
    (buffer, kind): (BufferIx, WordKindData),
    at: Affine,
    s: Affine,
)
    requires
        at.words.len() == 0,
        s.linear.constant == 0 && s.linear.terms.len() == 0 && s.linear.stride_terms.len() == 0,
        s.words.len() == 1,
        s.words[0] == (
            1int,
            Word { buffer: BufferId(buffer.0 as nat), index: at.linear, kind: kind.den() },
        ),
    ensures
        eval_affine(m, args, pt, s) == word_at(m, args, buffer, kind, eval_affine(m, args, pt, at)),
{
    hide(var_val);
    reveal_with_fuel(sum_words, 2);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

/// The word of kind `kind` at index `i` of the buffer `buffer`.
pub fn word_of(buffer: BufferIx, kind: WordKindData, i: Num) -> (r: Num)
    ensures
        r.ok() ==> i.ok() && forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.says(m, args, pt) == word_at(m, args, buffer, kind, i.says(m, args, pt)),
{
    let ghost at = i.sum();
    match i.data() {
        Err(why) => refused(why),
        Ok(AffineData { linear, words }) => {
            if words.len() > 0 {
                return refused("a word that is read at a place which another word names");
            }
            let mut out: Vec<(i64, WordData)> = Vec::new();
            out.push((1, WordData { buffer, index: linear, kind }));
            let r = made(0, Vec::new(), out);
            proof {
                let s = r.sum();
                assert(at.words.len() == 0);
                assert(s.words[0].1.index == at.linear);
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    r.says(m, args, pt) == word_at(m, args, buffer, kind, i.says(m, args, pt)) by {
                    one_word_says(m, args, pt, (buffer, kind), at, s);
                }
            }
            r
        },
    }
}

} // verus!
