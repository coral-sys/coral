//! **The sizes of a box, step after step** ([`SizeExpr`]): fixed numbers and the launch's own
//! arguments, products, quotients rounded up and minima. [`sizes_of`] computes them at one launch.
//! `facts_of_steps` says before any launch what holds of each step at every size that a plan
//! admits: its lowest and highest number, and a number of at most 16 that divides it (`StepFact`).
//! All of it is in 64 bits, and a step that may pass them is refused.
#![allow(
    clippy::manual_is_multiple_of,
    reason = "Verus has no specification for the method"
)]
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the named lifetime on a const"
)]
#[cfg(verus_keep_ghost)]
use crate::argument_multiples::{always_multiple, divides_256};
use crate::argument_multiples::{check_divides_256, check_always_multiple};
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_mod_of_mod;
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// A size is carried by no argument of the launch, or by one that is no number of 4 or 8 bytes that
/// the plan says.
pub const CAUSE_NO_CARRIER: &'static str =
    "a size of a box is carried by no number among the launch's arguments";

/// The number that carries a size may be below 0 or have its highest bit set at some size of the
/// plan.
pub const CAUSE_CARRIER_RANGE: &'static str =
    "a number that carries a size of a box is not shown to be a size at every size of the plan";

/// A product may pass 64 bits, or a quotient is by 0.
pub const CAUSE_WRAPS: &'static str =
    "a size of a box has no 64-bit number at some size of the plan";

/// A step names one that is not before it.
pub const CAUSE_NO_STEP: &'static str = "a size of a box names a step that is not there";

/// **One step of the sizes of a kernel's boxes**, from the launch's arguments as the kernel's
/// manifest writes them. A step names an earlier one by its place in the list.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SizeExpr {
    /// A fixed number.
    Constant(u64),
    /// The number that the launch passes as this argument.
    Arg(u32),
    /// The product of two steps.
    Times(u32, u32),
    /// A step's quotient by a fixed number, rounded up.
    CeilDiv(u32, u64),
    /// The smaller of two steps.
    Least(u32, u32),
}

/// Entry `i` of `xs`, if it has one.
pub closed spec fn entry(xs: Seq<u64>, i: u32) -> Option<u64> {
    if i < xs.len() {
        Some(xs[i as int])
    } else {
        None
    }
}

/// What step `s` gives after steps that gave `got`, at a launch whose argument `i` is the number
/// `args[i]` (`None`: a pointer or a null). `None` when it names no number, divides by 0 or passes
/// 64 bits.
pub closed spec fn step_at(s: SizeExpr, got: Seq<u64>, args: Seq<Option<u64>>) -> Option<u64> {
    match s {
        SizeExpr::Constant(n) => Some(n),
        SizeExpr::Arg(i) => if i < args.len() {
            args[i as int]
        } else {
            None
        },
        SizeExpr::Times(a, b) => match (entry(got, a), entry(got, b)) {
            (Some(x), Some(y)) => if x as int * y as int <= u64::MAX {
                Some((x as int * y as int) as u64)
            } else {
                None
            },
            _ => None,
        },
        SizeExpr::CeilDiv(a, n) => match entry(got, a) {
            Some(x) => if n > 0 {
                Some(((x as int + n as int - 1) / n as int) as u64)
            } else {
                None
            },
            None => None,
        },
        SizeExpr::Least(a, b) => match (entry(got, a), entry(got, b)) {
            (Some(x), Some(y)) => Some(
                if x <= y {
                    x
                } else {
                    y
                },
            ),
            _ => None,
        },
    }
}

/// What step `s` adds to the numbers `got` of the steps before it; `None` when one of them, or `s`,
/// gives nothing.
pub closed spec fn with_step(got: Option<Seq<u64>>, s: SizeExpr, args: Seq<Option<u64>>) -> Option<
    Seq<u64>,
> {
    match got {
        Some(g) => match step_at(s, g, args) {
            Some(x) => Some(g.push(x)),
            None => None,
        },
        None => None,
    }
}

/// What the first `n` steps give; `None` when one of them gives nothing. It is open, so that a
/// proof of another crate may hide it.
// verus-lint: allow(no-new-open-spec): the recursion over the list alone; what a step adds is closed
pub open spec fn steps_at(steps: Seq<SizeExpr>, args: Seq<Option<u64>>, n: int) -> Option<Seq<u64>>
    decreases n,
{
    if n <= 0 {
        Some(Seq::empty())
    } else {
        with_step(steps_at(steps, args, n - 1), steps[n - 1], args)
    }
}

/// `entry`.
pub fn entry_of(xs: &[u64], i: u32) -> (r: Option<u64>)
    ensures
        r == entry(xs@, i),
{
    if (i as usize) < xs.len() {
        Some(xs[i as usize])
    } else {
        None
    }
}

/// The quotient of `x` by `n`, rounded up: the quotient, or one more when something is left.
fn div_ceil_u64(x: u64, n: u64) -> (r: u64)
    requires
        n > 0,
    ensures
        r as int == (x as int + n as int - 1) / n as int,
{
    proof {
        let (a, b, q, w) = (x as int, n as int, x as int / n as int, x as int % n as int);
        lemma_fundamental_div_mod(a, b);
        lemma_mod_bound(a, b);
        if w == 0 {
            lemma_fundamental_div_mod_converse(a + b - 1, b, q, b - 1);
        } else {
            lemma_mul_is_distributive_add(b, q, 1);
            lemma_fundamental_div_mod_converse(a + b - 1, b, q + 1, w - 1);
            assert(b > 1);
            lemma_div_decreases(a, b);
        }
    }
    if x % n == 0 {
        x / n
    } else {
        x / n + 1
    }
}

/// `step_at`.
fn step_of(s: &SizeExpr, got: &[u64], args: &[Option<u64>]) -> (r: Option<u64>)
    ensures
        r == step_at(*s, got@, args@),
{
    match *s {
        SizeExpr::Constant(n) => Some(n),
        SizeExpr::Arg(i) => if (i as usize) < args.len() {
            args[i as usize]
        } else {
            None
        },
        SizeExpr::Times(a, b) => match (entry_of(got, a), entry_of(got, b)) {
            (Some(x), Some(y)) => x.checked_mul(y),
            _ => None,
        },
        SizeExpr::CeilDiv(a, n) => match entry_of(got, a) {
            Some(x) => if n == 0 {
                None
            } else {
                Some(div_ceil_u64(x, n))
            },
            None => None,
        },
        SizeExpr::Least(a, b) => match (entry_of(got, a), entry_of(got, b)) {
            (Some(x), Some(y)) => Some(
                if x <= y {
                    x
                } else {
                    y
                },
            ),
            _ => None,
        },
    }
}

/// When the first `i` steps give nothing, more steps give nothing.
proof fn lemma_steps_stop(steps: Seq<SizeExpr>, args: Seq<Option<u64>>, i: int, n: int)
    requires
        i <= n,
        steps_at(steps, args, i) is None,
    ensures
        steps_at(steps, args, n) is None,
    decreases n - i,
{
    if i < n {
        lemma_steps_stop(steps, args, i, n - 1);
    }
}

/// **The sizes at one launch**, step after step.
pub fn sizes_of(steps: &[SizeExpr], args: &[Option<u64>]) -> (r: Option<Vec<u64>>)
    ensures
        r is Some <==> steps_at(steps@, args@, steps@.len() as int) is Some,
        r matches Some(x) ==> steps_at(steps@, args@, steps@.len() as int) == Some(x@),
{
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    assert(out@ =~= Seq::<u64>::empty());
    while i < steps.len()
        invariant
            i <= steps@.len(),
            steps_at(steps@, args@, i as int) == Some(out@),
        decreases steps@.len() - i,
    {
        match step_of(&steps[i], out.as_slice(), args) {
            Some(x) => out.push(x),
            None => {
                proof {
                    lemma_steps_stop(steps@, args@, i + 1, steps@.len() as int);
                }
                return None;
            },
        }
        i += 1;
    }
    Some(out)
}

/// A later step changes nothing of an earlier one.
pub(crate) proof fn lemma_entry(steps: Seq<SizeExpr>, args: Seq<Option<u64>>, n: int, p: int)
    requires
        0 <= p < n <= steps.len(),
        steps_at(steps, args, n) is Some,
    ensures
        steps_at(steps, args, n)->Some_0.len() == n,
        steps_at(steps, args, p) == Some(steps_at(steps, args, n)->Some_0.take(p)),
        step_at(steps[p], steps_at(steps, args, n)->Some_0.take(p), args) == Some(
            steps_at(steps, args, n)->Some_0[p],
        ),
    decreases n,
{
    let got = steps_at(steps, args, n)->Some_0;
    let before = steps_at(steps, args, n - 1)->Some_0;
    lemma_steps_len(steps, args, n - 1);
    assert(got == before.push(got.last()));
    if p < n - 1 {
        lemma_entry(steps, args, n - 1, p);
        assert(got.take(p) =~= before.take(p));
    } else {
        assert(got.take(p) =~= before);
    }
}

/// The first `n` steps give `n` numbers.
pub(crate) proof fn lemma_steps_len(steps: Seq<SizeExpr>, args: Seq<Option<u64>>, n: int)
    requires
        0 <= n <= steps.len(),
        steps_at(steps, args, n) is Some,
    ensures
        steps_at(steps, args, n)->Some_0.len() == n,
    decreases n,
{
    if n > 0 {
        lemma_steps_len(steps, args, n - 1);
    }
}

/// What the product of two steps is, by their places.
pub(crate) proof fn lemma_product(
    steps: Seq<SizeExpr>,
    args: Seq<Option<u64>>,
    p: int,
    a: u32,
    b: u32,
)
    requires
        0 <= p < steps.len(),
        steps_at(steps, args, steps.len() as int) is Some,
        steps[p] == SizeExpr::Times(a, b),
    ensures
        a < p && b < p,
        ({
            let got = steps_at(steps, args, steps.len() as int)->Some_0;
            got.len() == steps.len() && got[p] as int == got[a as int] as int * got[b as int] as int
        }),
{
    lemma_entry(steps, args, steps.len() as int, p);
}

/// What a step with a fixed number is.
pub(crate) proof fn lemma_fixed(steps: Seq<SizeExpr>, args: Seq<Option<u64>>, p: int, x: u64)
    requires
        0 <= p < steps.len(),
        steps_at(steps, args, steps.len() as int) is Some,
        steps[p] == SizeExpr::Constant(x),
    ensures
        steps_at(steps, args, steps.len() as int)->Some_0.len() == steps.len(),
        steps_at(steps, args, steps.len() as int)->Some_0[p] == x,
{
    lemma_entry(steps, args, steps.len() as int, p);
}

/// What a step that an argument carries is.
pub(crate) proof fn lemma_carried(steps: Seq<SizeExpr>, args: Seq<Option<u64>>, p: int, i: u32)
    requires
        0 <= p < steps.len(),
        steps_at(steps, args, steps.len() as int) is Some,
        steps[p] == SizeExpr::Arg(i),
    ensures
        i < args.len(),
        steps_at(steps, args, steps.len() as int)->Some_0.len() == steps.len(),
        args[i as int] == Some(steps_at(steps, args, steps.len() as int)->Some_0[p]),
{
    lemma_entry(steps, args, steps.len() as int, p);
}

// ---------------------------------------------------------------- The numbers of a launch
/// The least number of `width` bytes, 4 or 8, that is no size, since its highest bit is set. A plan
/// has no other widths.
// verus-lint: allow(no-new-open-spec): two powers of two
pub open spec fn size_end(width: u64) -> int {
    if width == 4 {
        0x8000_0000
    } else if width == 8 {
        0x8000_0000_0000_0000
    } else {
        0
    }
}

/// The number that `a` passes at `args`, where it is a size: a number that the plan itself says,
/// not below 0, its highest bit clear. The packing reads the sizes of a map by the same rule.
// verus-lint: allow(no-new-open-spec): one evaluated number between two bounds
pub open spec fn size_number(args: Args, a: ArgData) -> Option<u64> {
    let v = eval_linear(args, Seq::empty(), a->Scalar_value.linear.den());
    if a is Scalar && a->Scalar_value.words@.len() == 0 && v is Some && 0 <= v->Some_0 < size_end(
        a->Scalar_width,
    ) {
        Some(v->Some_0 as u64)
    } else {
        None
    }
}

/// [`size_number`] of each argument of a launch.
// verus-lint: allow(no-new-open-spec): one function of each entry of a list
pub open spec fn numbers_of(args: Args, all: Seq<ArgData>) -> Seq<Option<u64>> {
    all.map_values(|a: ArgData| size_number(args, a))
}

// ---------------------------------------------------------------- What holds of a step at every
// size
/// What is known of a number at every size of a plan.
#[derive(Clone, Copy)]
pub(crate) struct StepFact {
    /// It is not lower.
    pub lo: u64,
    /// It is not higher.
    pub hi: u64,
    /// It is a multiple of this, which is 1 to 16.
    pub divisor: u64,
}

impl StepFact {
    /// It holds of `x`.
    pub(crate) open spec fn says(self, x: int) -> bool {
        self.lo <= x <= self.hi && 0 < self.divisor <= 16 && x % (self.divisor as int) == 0
    }

    /// Its number is one from 1 to 16, whether or not a number has the fact.
    pub(crate) open spec fn formed(self) -> bool {
        self.lo <= self.hi && 0 < self.divisor <= 16
    }
}

/// Each fact holds of the number at its place.
#[verifier::opaque]
pub(crate) open spec fn all_say(facts: Seq<StepFact>, got: Seq<u64>) -> bool {
    &&& facts.len() == got.len()
    &&& forall|i: int| 0 <= i < facts.len() ==> (#[trigger] facts[i]).says(got[i] as int)
}

/// Each is formed.
#[verifier::opaque]
pub(crate) open spec fn all_formed(facts: Seq<StepFact>) -> bool {
    forall|i: int| 0 <= i < facts.len() ==> (#[trigger] facts[i]).formed()
}

/// **At every size of the plan the first `n` steps have numbers, and `facts` hold of them.**
#[verifier::opaque]
pub(crate) open spec fn facts_hold(
    f: FrameData,
    steps: Seq<SizeExpr>,
    all: Seq<ArgData>,
    n: int,
    facts: Seq<StepFact>,
) -> bool {
    forall|args: Args| #[trigger]
        params_in(args, f.params@) ==> (steps_at(steps, numbers_of(args, all), n) matches Some(got)
            && all_say(facts, got))
}

/// `x` holds of step `s` at every size of the plan, whatever numbers with `facts` the steps before
/// it have.
#[verifier::opaque]
spec fn next_holds(
    f: FrameData,
    s: SizeExpr,
    all: Seq<ArgData>,
    facts: Seq<StepFact>,
    x: StepFact,
) -> bool {
    &&& x.formed()
    &&& forall|args: Args, got: Seq<u64>| #[trigger]
        params_in(args, f.params@) && #[trigger] all_say(facts, got) ==> (step_at(
            s,
            got,
            numbers_of(args, all),
        ) matches Some(v) && x.says(v as int))
}

/// The largest of 16, 8, 4, 2 and 1 that divides `x`.
fn small_power_of_two_divisor(x: u64) -> (r: u64)
    ensures
        0 < r <= 16 && x as int % (r as int) == 0,
{
    if x % 16 == 0 {
        16
    } else if x % 8 == 0 {
        8
    } else if x % 4 == 0 {
        4
    } else if x % 2 == 0 {
        2
    } else {
        1
    }
}

/// The largest of 16, 8, 4, 2 and 1 that is shown to divide `l` at every size of the plan.
fn linear_small_divisor(f: &FrameData, l: &LinearData, steps: &mut u64) -> (r: u64)
    ensures
        0 < r <= 16 && always_multiple(*f, l.den(), r as int),
{
    let mut n: u64 = 16;
    while n > 1
        invariant
            0 < n <= 16,
        decreases n,
    {
        if check_divides_256(n) && check_always_multiple(f, l, n, steps).is_ok() {
            return n;
        }
        n /= 2;
    }
    proof {
        reveal(always_multiple);
    }
    1
}

/// What is known of the number that argument `i` carries.
fn fact_of_argument(f: &FrameData, all: &[ArgData], i: u32, steps: &mut u64) -> (r: Result<
    StepFact,
    &'static str,
>)
    ensures
        r matches Ok(x) ==> x.formed() && i < all@.len() && forall|args: Args| #[trigger]
            params_in(args, f.params@) ==> (numbers_of(args, all@)[i as int] matches Some(v)
                && x.says(v as int)),
{
    if i as usize >= all.len() {
        return Err(CAUSE_NO_CARRIER);
    }
    let ArgData::Scalar { value: v, width: w } = &all[i as usize] else {
        return Err(CAUSE_NO_CARRIER);
    };
    if !v.words.is_empty() || (*w != 4 && *w != 8) {
        return Err(CAUSE_NO_CARRIER);
    }
    let none: Vec<Ivl> = Vec::new();
    let Some(s) = linear_range(&v.linear, &f.params, &none) else {
        return Err(CAUSE_CARRIER_RANGE);
    };
    if s.0 < 0 || s.0 > s.1 || (*w == 4 && s.1 >= 0x8000_0000) {
        return Err(CAUSE_CARRIER_RANGE);
    }
    let of = linear_small_divisor(f, &v.linear, steps);
    let x = StepFact { lo: s.0 as u64, hi: s.1 as u64, divisor: of };
    assert forall|args: Args| #[trigger] params_in(args, f.params@) implies (numbers_of(
        args,
        all@,
    )[i as int] matches Some(y) && x.says(y as int)) by {
        assert(in_ranges(args, Seq::empty(), f.params@, none@)) by {
            reveal(in_ranges);
        }
        reveal(always_multiple);
    }
    Ok(x)
}

/// The fact at place `i`.
fn fact_at(facts: &[StepFact], i: u32) -> (r: Result<StepFact, &'static str>)
    requires
        all_formed(facts@),
    ensures
        r matches Ok(x) ==> x.formed() && i < facts@.len() && x == facts@[i as int],
{
    if i as usize >= facts.len() {
        return Err(CAUSE_NO_STEP);
    }
    proof {
        reveal(all_formed);
    }
    Ok(facts[i as usize])
}

/// A product lies between the products of the bounds, and the product of two divisors divides it.
proof fn lemma_times(a: StepFact, b: StepFact, x: int, y: int)
    requires
        a.says(x) && b.says(y),
    ensures
        a.lo * b.lo <= x * y <= a.hi * b.hi,
        (x * y) % (a.divisor * b.divisor) == 0,
        a.divisor * b.divisor > 0,
{
    let (g, h) = (a.divisor as int, b.divisor as int);
    lemma_mul_inequality(a.lo as int, x, b.lo as int);
    lemma_mul_inequality(b.lo as int, y, x);
    lemma_mul_is_commutative(x, b.lo as int);
    lemma_mul_is_commutative(x, y);
    lemma_mul_inequality(x, a.hi as int, y);
    lemma_mul_inequality(y, b.hi as int, a.hi as int);
    lemma_mul_is_commutative(a.hi as int, y);
    lemma_mul_is_commutative(a.hi as int, b.hi as int);
    lemma_fundamental_div_mod(x, g);
    lemma_fundamental_div_mod(y, h);
    let (p, q) = (x / g, y / h);
    lemma_mul_strictly_positive(g, h);
    assert(x * y == (p * q) * (g * h)) by {
        lemma_mul_is_associative(g * p, h, q);
        lemma_mul_is_associative(g, p, h);
        lemma_mul_is_commutative(p, h);
        lemma_mul_is_associative(g, h, p);
        lemma_mul_is_associative(g * h, p, q);
        lemma_mul_is_commutative(g * h, p * q);
    }
    lemma_mod_multiples_basic(p * q, g * h);
}

/// What is known of the product of two numbers.
fn fact_of_product(a: &StepFact, b: &StepFact) -> (r: Result<StepFact, &'static str>)
    requires
        a.formed() && b.formed(),
    ensures
        r matches Ok(z) ==> z.formed() && forall|x: int, y: int| #[trigger]
            a.says(x) && #[trigger] b.says(y) ==> z.says(x * y) && x * y <= u64::MAX,
{
    let Some(hi) = a.hi.checked_mul(b.hi) else {
        return Err(CAUSE_WRAPS);
    };
    proof {
        lemma_mul_inequality(a.lo as int, a.hi as int, b.lo as int);
        lemma_mul_inequality(b.lo as int, b.hi as int, a.hi as int);
        lemma_mul_is_commutative(a.hi as int, b.lo as int);
        lemma_mul_is_commutative(a.hi as int, b.hi as int);
        lemma_mul_upper_bound(a.divisor as int, 16, b.divisor as int, 16);
        lemma_mul_strictly_positive(a.divisor as int, b.divisor as int);
    }
    let lo = a.lo * b.lo;
    let p = a.divisor * b.divisor;
    let of = if lo == hi {
        small_power_of_two_divisor(lo)
    } else if p % 16 == 0 {
        16
    } else if p <= 16 {
        p
    } else {
        1
    };
    let z = StepFact { lo, hi, divisor: of };
    assert forall|x: int, y: int| #[trigger] a.says(x) && #[trigger] b.says(y) implies z.says(x * y)
        && x * y <= u64::MAX by {
        lemma_times(*a, *b, x, y);
        if lo != hi && p % 16 == 0 {
            lemma_mod_of_mod(x * y, p as int, 16);
        }
    }
    Ok(z)
}

/// What is known of the quotient of a number, rounded up.
fn fact_of_ceil_quotient(a: &StepFact, n: u64) -> (r: StepFact)
    requires
        a.formed() && n > 0,
    ensures
        r.formed() && forall|x: int| #[trigger]
            a.says(x) ==> r.says((x + n - 1) / n as int) && (x + n - 1) / n as int <= u64::MAX,
{
    let (lo, hi) = (div_ceil_u64(a.lo, n), div_ceil_u64(a.hi, n));
    let r = StepFact {
        lo,
        hi,
        divisor: if lo == hi {
            small_power_of_two_divisor(lo)
        } else {
            1
        },
    };
    proof {
        lemma_div_is_ordered(a.lo as int + n - 1, a.hi as int + n - 1, n as int);
    }
    assert forall|x: int| #[trigger] a.says(x) implies r.says((x + n - 1) / n as int) && (x + n - 1)
        / n as int <= u64::MAX by {
        lemma_div_is_ordered(a.lo as int + n - 1, x + n - 1, n as int);
        lemma_div_is_ordered(x + n - 1, a.hi as int + n - 1, n as int);
    }
    r
}

/// What is known of the smaller of two numbers.
fn fact_of_minimum(a: &StepFact, b: &StepFact) -> (r: StepFact)
    requires
        a.formed() && b.formed(),
    ensures
        r.formed() && forall|x: int, y: int| #[trigger]
            a.says(x) && #[trigger] b.says(y) ==> r.says(
                if x <= y {
                    x
                } else {
                    y
                },
            ),
{
    let lo = if a.lo <= b.lo {
        a.lo
    } else {
        b.lo
    };
    let hi = if a.hi <= b.hi {
        a.hi
    } else {
        b.hi
    };
    let of = if lo == hi {
        small_power_of_two_divisor(lo)
    } else if a.divisor % b.divisor == 0 {
        b.divisor
    } else if b.divisor % a.divisor == 0 {
        a.divisor
    } else {
        1
    };
    let r = StepFact { lo, hi, divisor: of };
    assert forall|x: int, y: int| #[trigger] a.says(x) && #[trigger] b.says(y) implies r.says(
        if x <= y {
            x
        } else {
            y
        },
    ) by {
        let z = if x <= y {
            x
        } else {
            y
        };
        assert(lo <= z <= hi);
        if lo == hi {
            assert(z == lo);
        } else if a.divisor % b.divisor == 0 {
            lemma_mod_of_mod(x, a.divisor as int, b.divisor as int);
            assert(x % (of as int) == 0 && y % (of as int) == 0);
        } else if b.divisor % a.divisor == 0 {
            lemma_mod_of_mod(y, b.divisor as int, a.divisor as int);
            assert(x % (of as int) == 0 && y % (of as int) == 0);
        } else {
            assert(of == 1);
        }
        assert(z % (of as int) == 0);
    }
    r
}

/// What is known of step `s`, from what is known of the steps before it.
fn fact_of_step(
    f: &FrameData,
    s: &SizeExpr,
    all: &[ArgData],
    facts: &[StepFact],
    steps: &mut u64,
) -> (r: Result<StepFact, &'static str>)
    requires
        all_formed(facts@),
    ensures
        r matches Ok(x) ==> next_holds(*f, *s, all@, facts@, x),
{
    let r = match *s {
        SizeExpr::Constant(n) => StepFact { lo: n, hi: n, divisor: small_power_of_two_divisor(n) },
        SizeExpr::Arg(i) => fact_of_argument(f, all, i, steps)?,
        SizeExpr::Times(a, b) => fact_of_product(&fact_at(facts, a)?, &fact_at(facts, b)?)?,
        SizeExpr::CeilDiv(a, n) => {
            let x = fact_at(facts, a)?;
            if n == 0 {
                return Err(CAUSE_WRAPS);
            }
            fact_of_ceil_quotient(&x, n)
        },
        SizeExpr::Least(a, b) => fact_of_minimum(&fact_at(facts, a)?, &fact_at(facts, b)?),
    };
    proof {
        reveal(next_holds);
        reveal(all_say);
        assert forall|args: Args, got: Seq<u64>| #[trigger]
            params_in(args, f.params@) && #[trigger] all_say(facts@, got) implies (step_at(
            *s,
            got,
            numbers_of(args, all@),
        ) matches Some(v) && r.says(v as int)) by {
            match *s {
                SizeExpr::Times(a, b) => {
                    assert(facts@[a as int].says(got[a as int] as int) && facts@[b as int].says(
                        got[b as int] as int,
                    ));
                },
                SizeExpr::CeilDiv(a, n) => {
                    assert(facts@[a as int].says(got[a as int] as int));
                },
                SizeExpr::Least(a, b) => {
                    assert(facts@[a as int].says(got[a as int] as int) && facts@[b as int].says(
                        got[b as int] as int,
                    ));
                },
                _ => {},
            }
        }
    }
    Ok(r)
}

/// One more step.
proof fn lemma_next(
    f: FrameData,
    list: Seq<SizeExpr>,
    all: Seq<ArgData>,
    i: int,
    facts: Seq<StepFact>,
    x: StepFact,
)
    requires
        0 <= i < list.len(),
        facts_hold(f, list, all, i, facts),
        all_formed(facts),
        next_holds(f, list[i], all, facts, x),
    ensures
        facts_hold(f, list, all, i + 1, facts.push(x)),
        all_formed(facts.push(x)),
{
    reveal(all_formed);
    reveal(next_holds);
    reveal(facts_hold);
    assert forall|args: Args| #[trigger] params_in(args, f.params@) implies (steps_at(
        list,
        numbers_of(args, all),
        i + 1,
    ) matches Some(got) && all_say(facts.push(x), got)) by {
        let got = steps_at(list, numbers_of(args, all), i)->Some_0;
        assert(all_say(facts, got));
        reveal(all_say);
    }
}

/// **What is known of every step at every size of the plan**, or why a step has no number at some
/// size. An unused step counts too, since a map whose steps do not all have numbers has none.
pub(crate) fn facts_of_steps(
    f: &FrameData,
    list: &[SizeExpr],
    all: &[ArgData],
    steps: &mut u64,
) -> (r: Result<Vec<StepFact>, &'static str>)
    ensures
        r matches Ok(x) ==> x@.len() == list@.len() && all_formed(x@) && facts_hold(
            *f,
            list@,
            all@,
            list@.len() as int,
            x@,
        ),
{
    let mut out: Vec<StepFact> = Vec::new();
    let mut i: usize = 0;
    proof {
        reveal(facts_hold);
        reveal(all_say);
        reveal(all_formed);
    }
    while i < list.len()
        invariant
            i <= list@.len() && out@.len() == i,
            all_formed(out@),
            facts_hold(*f, list@, all@, i as int, out@),
        decreases list@.len() - i,
    {
        coral_graph_ir::steps::count(steps, 1);
        let x = fact_of_step(f, &list[i], all, out.as_slice(), steps)?;
        proof {
            lemma_next(*f, list@, all@, i as int, out@, x);
        }
        out.push(x);
        i += 1;
    }
    Ok(out)
}

} // verus!
