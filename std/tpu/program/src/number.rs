//! **One element of an array, and what each operation on elements makes of it.**
//!
//! Everything here is written once for two readings (`Meaning::round`):
//! - **over exact numbers** a line that works out a float gives just the number that its operation
//!   says;
//! - **as a run does** it gives some number, any function of the line, the place and the numbers
//!   that enter (`RoundingFn`), and of nothing else: not of the chip, except where
//!   the model leaves the result open (`value::RunInputs::other`). So what is proved for every
//!   rounding is true of whatever the chips made of the floats, as long as each line has one value
//!   for all who read it, and two chips with the same operands the same one.
//!
//! **Exact in both**: moves, whole numbers, comparing floats, the larger of two, a choice between
//! two, a sort, a cast to a wider float. They go by the numbers that the operands have.
//!
//! An element of a whole-number type always is some whole number. One of which nothing is known is
//! one that the run names (`guess`), a function of the same things, and no proof learns which.
//! Nothing is known where the StableHLO specification leaves the answer open.
//!
//! Of a quotient by 0, a logarithm of what is not above 0 and a root below 0 nothing is known.
#[cfg(verus_keep_ghost)]
use crate::lines::{BinaryOp, Reduction, Number, Comparison, UnaryOp};
use coral_tpu_words::shapes::Element;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::width;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::pow2;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Types of elements
/// The type is a float type.
#[verifier::opaque]
pub open spec fn is_float(e: Element) -> bool {
    e is Bf16 || e is F16 || e is F32 || e is F8E4M3Fn
}

/// How many patterns of bits it has.
#[verifier::opaque]
pub open spec fn patterns(e: Element) -> int {
    if width(e) == 1 {
        0x100
    } else if width(e) == 2 {
        0x1_0000
    } else if width(e) == 4 {
        0x1_0000_0000
    } else {
        0x1_0000_0000_0000_0000
    }
}

/// The type has whole numbers below 0.
#[verifier::opaque]
pub open spec fn is_signed(e: Element) -> bool {
    e is I8 || e is I32 || e is I64
}

/// The least and the largest whole number of a whole-number type.
#[verifier::opaque]
pub open spec fn range(e: Element) -> (int, int) {
    if e is Bool {
        (0, 1)
    } else if is_signed(e) {
        (-(patterns(e) / 2), patterns(e) / 2 - 1)
    } else {
        (0, patterns(e) - 1)
    }
}

/// `n` is a whole number of the type.
#[verifier::opaque]
pub open spec fn in_range(e: Element, n: int) -> bool {
    range(e).0 <= n <= range(e).1
}

/// The bits of `n`, as a number from 0.
#[verifier::opaque]
pub open spec fn pattern(e: Element, n: int) -> int {
    n % patterns(e)
}

/// The whole number of type `e` that has these bits. Of a truth value the lowest bit alone counts.
#[verifier::opaque]
pub open spec fn of_pattern(e: Element, p: int) -> int {
    if e is Bool {
        p % 2
    } else if p <= range(e).1 {
        p
    } else {
        p - patterns(e)
    }
}

// ---------------------------------------------------------------- One element
/// A float that is no number.
pub ghost enum Lost {
    /// Minus infinity.
    Low,
    /// Plus infinity.
    High,
    /// Not a number.
    Nan,
}

/// Such a float as an element.
#[verifier::opaque]
pub open spec fn lost(w: Lost) -> ElementValue {
    match w {
        Lost::Low => ElementValue::Low,
        Lost::High => ElementValue::High,
        Lost::Nan => ElementValue::Nan,
    }
}

/// What is known of one element.
pub ghost enum ElementValue {
    /// A whole number, or 0 or 1 for a truth value.
    Int(int),
    /// The real number that a float stands for.
    Real(real),
    /// An element of a whole-number type whose bits, read as this float format, are this number.
    /// So a float can be moved through an array of whole numbers.
    Held(Element, real),
    /// The same of a float that is no number.
    HeldLost(Element, Lost),
    /// Minus infinity: the score of what a mask leaves out, and the largest of no numbers.
    Low,
    /// Plus infinity: the smallest of no numbers.
    High,
    /// A float that is no number. Which bits it has is not said.
    Nan,
    /// Nothing is known. No element of a value is this: what a line has in its place hangs on the
    /// run (`said`).
    Unknown,
}

/// What a run makes of an operation: by the value of the text, the place, the numbers that enter,
/// and the number that the operation says.
pub type RoundingFn = spec_fn(int, Seq<int>, Seq<ElementValue>, ElementValue) -> ElementValue;

/// **The functions on real numbers** that are more than sums, products and quotients.
pub ghost struct Functions {
    /// The number that bits are in a float format, if they are one. In this model a number too
    /// small for its format's full length may be read as 0.
    pub decode: spec_fn(Element, int) -> Option<real>,
    /// `e^x`.
    pub exp: spec_fn(real) -> real,
    /// The natural logarithm.
    pub ln: spec_fn(real) -> real,
    /// The square root.
    pub root: spec_fn(real) -> real,
    /// The cosine.
    pub cosine: spec_fn(real) -> real,
    /// The sine.
    pub sine: spec_fn(real) -> real,
    /// The number pi.
    pub pi: real,
}

/// **The meaning of the arithmetic**: the functions, and how a run rounds.
pub ghost struct Meaning {
    /// The functions on real numbers.
    pub of: Functions,
    /// What a run makes of each operation.
    pub round: RoundingFn,
}

/// **The laws that a proof may use of the functions**, each by its name. This crate
/// assumes none of them: a lemma that uses one requires it. Every other law follows from these
/// (`exp 0 = 1` from the first and the third), or is one of real sums and products. Cosine and sine
/// are names: nothing is asked of them.
pub ghost enum RealLaw {
    /// `exp x > 0`.
    ExpAbove0,
    /// The root of a number from 0 on is from 0 on, and its square is the number.
    Root,
    /// `exp(x + y) = exp x exp y`.
    ExpOfSum,
    /// `exp x > 1` for `x` above 0.
    ExpAbove1,
    /// A number above 0 is the exponential of its logarithm.
    LnBack,
    /// Pi is above 0.
    PiAbove0,
    /// The bits of an f32 from 0 on and below infinity are a number, and it is 0 just for those
    /// too small for the full length.
    ReadsF32,
}

/// The functions keep this law.
#[verifier::opaque]
pub open spec fn keeps_the_law(f: Functions, law: RealLaw) -> bool {
    match law {
        RealLaw::ExpAbove0 => forall|x: real| #[trigger] (f.exp)(x) > 0real,
        RealLaw::Root => forall|x: real|
            x >= 0real ==> #[trigger] (f.root)(x) >= 0real && (f.root)(x) * (f.root)(x) == x,
        RealLaw::ExpOfSum => forall|x: real, y: real| #[trigger]
            (f.exp)(x + y) == (f.exp)(x) * (f.exp)(y),
        RealLaw::ExpAbove1 => forall|x: real| x > 0real ==> #[trigger] (f.exp)(x) > 1real,
        RealLaw::LnBack => forall|x: real| x > 0real ==> (f.exp)(#[trigger] (f.ln)(x)) == x,
        RealLaw::PiAbove0 => f.pi > 0real,
        RealLaw::ReadsF32 => forall|b: int|
            0 <= b < 0x7F80_0000 ==> ((#[trigger] (f.decode)(Element::F32, b)) matches Some(r) && (r
                == 0real) == (b < 0x0080_0000)),
    }
}

/// The functions keep each law of the set.
#[verifier::opaque]
pub open spec fn keeps_the_laws(f: Functions, used: Set<RealLaw>) -> bool {
    forall|law: RealLaw| #[trigger] used.contains(law) ==> keeps_the_law(f, law)
}

/// **Nothing is rounded.**
#[verifier::opaque]
pub open spec fn is_exact(m: Meaning) -> bool {
    forall|v: int, i: Seq<int>, xs: Seq<ElementValue>, x: ElementValue| #[trigger]
        (m.round)(v, i, xs, x) == x
}

/// The whole number `n` as an element of type `e`. Of one that does not fit nothing is known: the
/// StableHLO specification lets a machine wrap it round or hold it at the end.
#[verifier::opaque]
pub open spec fn whole(e: Element, n: int) -> ElementValue {
    if in_range(e, n) {
        ElementValue::Int(n)
    } else {
        ElementValue::Unknown
    }
}

/// A truth value as an element: 1 or 0.
#[verifier::opaque]
pub open spec fn truth(b: bool) -> ElementValue {
    ElementValue::Int(
        if b {
            1
        } else {
            0
        },
    )
}

/// A float is a number, an infinity, or none.
#[verifier::opaque]
pub open spec fn as_float(n: ElementValue) -> ElementValue {
    match n {
        ElementValue::Real(_) | ElementValue::Low | ElementValue::High => n,
        _ => ElementValue::Nan,
    }
}

/// **What an element of type `e` is, where its operation says `n`.** `worked` is what the run made
/// of it: a float has this if the line works floats out, or if nothing is known of what it gives,
/// as with a NaN among its operands. `guess` is the whole number where nothing is known of one, and
/// where the operation says one that the type does not have: memory has the bytes of a number, and
/// 999 in a ui8 would leave those of 231. So every element is one of its type
/// (`value::lemma_of_its_type`).
#[verifier::opaque]
pub open spec fn said(
    e: Element,
    n: ElementValue,
    works: bool,
    worked: ElementValue,
    guess: int,
) -> ElementValue {
    if is_float(e) {
        if works || n is Unknown {
            as_float(worked)
        } else {
            as_float(n)
        }
    } else {
        if is_of_type(e, n) {
            n
        } else {
            ElementValue::Int(of_pattern(e, pattern(e, guess)))
        }
    }
}

/// **The number is one that an element of this type can have.** A float of f32 is `Real`, and never
/// the whole number that has its bits.
#[verifier::opaque]
pub open spec fn is_of_type(e: Element, n: ElementValue) -> bool {
    if is_float(e) {
        n is Real || n is Low || n is High || n is Nan
    } else {
        match n {
            ElementValue::Int(q) => in_range(e, q),
            ElementValue::Held(f, _) | ElementValue::HeldLost(f, _) => is_float(f) && width(f)
                == width(e),
            _ => false,
        }
    }
}

/// `2^k`, for `k` below 0 too.
#[verifier::opaque]
pub open spec fn two_to(k: int) -> real {
    if k >= 0 {
        pow2(k as nat) as real
    } else {
        1real / (pow2((-k) as nat) as real)
    }
}

/// What a float format holds without a rounding: the whole numbers up to the first of these, each
/// times a power of two between the other two. All of them are numbers of full length, and below
/// the format's largest.
#[verifier::opaque]
pub open spec fn reach(e: Element) -> (int, int, int) {
    match e {
        Element::F8E4M3Fn => (0x10, -6, 4),
        Element::Bf16 => (0x100, -126, 119),
        Element::F16 => (0x800, -14, 4),
        Element::F32 => (0x100_0000, -126, 103),
        _ => (0, 1, 0),
    }
}

/// `r` is `m 2^k`, and in reach.
#[verifier::opaque]
pub open spec fn is_short(e: Element, r: real, m: int, k: int) -> bool {
    &&& -reach(e).0 <= m <= reach(e).0 && reach(e).1 <= k <= reach(e).2
    &&& r == m as real * two_to(k)
}

/// There are such a whole number and such a power.
#[verifier::opaque]
pub open spec fn is_short_number(e: Element, r: real) -> bool {
    exists|m: int, k: int| #[trigger] is_short(e, r, m, k)
}

/// **The format holds the number just so**: a short whole number times a power of two, or an
/// infinity if it has one. 0 and minus 0 are one number here.
#[verifier::opaque]
pub open spec fn holds(e: Element, n: ElementValue) -> bool {
    match n {
        ElementValue::Real(r) => is_short_number(e, r),
        ElementValue::Low | ElementValue::High => !(e is F8E4M3Fn),
        _ => false,
    }
}

// ---------------------------------------------------------------- Constants
/// `10^n`.
#[verifier::opaque]
pub open spec fn ten_to(n: nat) -> real
    decreases n,
{
    if n == 0 {
        1real
    } else {
        10real * ten_to((n - 1) as nat)
    }
}

/// `x` behind a sign.
#[verifier::opaque]
pub open spec fn signed(minus: bool, x: real) -> real {
    if minus {
        -x
    } else {
        x
    }
}

/// A constant of type `e`: the number that its characters say. One with a name is none of its
/// characters (`constant_by`).
#[verifier::opaque]
pub open spec fn constant(n: Number, e: Element) -> ElementValue {
    match n {
        Number::Truth(b) => truth(b),
        Number::Whole { minus, size } => {
            let n = if minus {
                -(size as int)
            } else {
                size as int
            };
            if is_float(e) {
                ElementValue::Real(n as real)
            } else {
                whole(e, n)
            }
        },
        Number::Decimal { minus, whole, part, places, low, power } => {
            let x = whole as real + part as real / ten_to(places as nat);
            ElementValue::Real(
                signed(
                    minus,
                    if low {
                        x / ten_to(power as nat)
                    } else {
                        x * ten_to(power as nat)
                    },
                ),
            )
        },
        Number::Infinity { minus } => if minus {
            ElementValue::Low
        } else {
            ElementValue::High
        },
        Number::TwiceRootOfTwoOverPi => ElementValue::Unknown,
    }
}

/// **What a constant says in a run with these functions**: the number of its characters, or, if it
/// has a name, the number that it names, made of these functions. No format has it, so the run
/// rounds it.
#[verifier::opaque]
pub open spec fn constant_by(f: Functions, n: Number, e: Element) -> ElementValue {
    if n is TwiceRootOfTwoOverPi {
        if is_float(e) {
            ElementValue::Real(2real * (f.root)(2real / f.pi))
        } else {
            ElementValue::Unknown
        }
    } else {
        constant(n, e)
    }
}

// ---------------------------------------------------------------- From type to type
/// The same number in another type. **Between floats nothing changes**: rounding is never claimed.
/// A float goes to a whole number towards 0.
#[verifier::opaque]
pub open spec fn converted(x: ElementValue, to: Element) -> ElementValue {
    match x {
        ElementValue::Int(n) => if is_float(to) {
            ElementValue::Real(n as real)
        } else if to is Bool {
            truth(n != 0)
        } else {
            whole(to, n)
        },
        ElementValue::Real(r) => if is_float(to) {
            x
        } else if to is Bool {
            truth(r != 0real)
        } else if r >= 0real {
            whole(to, r.floor())
        } else {
            whole(to, -(-r).floor())
        },
        ElementValue::Low | ElementValue::High | ElementValue::Nan => if is_float(to) {
            x
        } else {
            ElementValue::Unknown
        },
        _ => ElementValue::Unknown,
    }
}

/// The bits of plus infinity in a float format that has one; minus infinity has the sign beside.
#[verifier::opaque]
pub open spec fn infinity_bits(e: Element) -> Option<int> {
    match e {
        Element::Bf16 => Some(0x7F80),
        Element::F16 => Some(0x7C00),
        Element::F32 => Some(0x7F80_0000),
        _ => None,
    }
}

/// **What bits are in a float format**: a number, an infinity, or not a number.
#[verifier::opaque]
pub open spec fn decoded(m: Meaning, e: Element, p: int) -> ElementValue {
    match (m.of.decode)(e, p) {
        Some(r) => ElementValue::Real(r),
        None => match infinity_bits(e) {
            Some(q) => if p == q {
                ElementValue::High
            } else if p == q + patterns(e) / 2 {
                ElementValue::Low
            } else {
                ElementValue::Nan
            },
            None => ElementValue::Nan,
        },
    }
}

/// The same bits in another type of the same size.
#[verifier::opaque]
pub open spec fn same_bits(
    m: Meaning,
    x: ElementValue,
    from: Element,
    to: Element,
) -> ElementValue {
    if from == to {
        x
    } else {
        match x {
            ElementValue::Int(n) => if is_float(to) {
                decoded(m, to, pattern(from, n))
            } else {
                ElementValue::Int(of_pattern(to, pattern(from, n)))
            },
            ElementValue::Real(r) => if is_float(to) {
                ElementValue::Unknown
            } else {
                ElementValue::Held(from, r)
            },
            ElementValue::Held(f, r) => if f == to {
                ElementValue::Real(r)
            } else if is_float(to) {
                ElementValue::Unknown
            } else {
                x
            },
            ElementValue::HeldLost(f, w) => if f == to {
                lost(w)
            } else if is_float(to) {
                ElementValue::Unknown
            } else {
                x
            },
            ElementValue::Low | ElementValue::High | ElementValue::Nan => if is_float(to) {
                ElementValue::Unknown
            } else {
                ElementValue::HeldLost(
                    from,
                    if x is Low {
                        Lost::Low
                    } else if x is High {
                        Lost::High
                    } else {
                        Lost::Nan
                    },
                )
            },
            _ => ElementValue::Unknown,
        }
    }
}

// ---------------------------------------------------------------- Operations
/// The natural logarithm of `x`, where it has one.
#[verifier::opaque]
pub open spec fn logarithm(m: Meaning, x: real) -> ElementValue {
    if x > 0real {
        ElementValue::Real((m.of.ln)(x))
    } else {
        ElementValue::Unknown
    }
}

/// What an operation makes of one element.
#[verifier::opaque]
pub open spec fn one(m: Meaning, op: UnaryOp, e: Element, x: ElementValue) -> ElementValue {
    match x {
        ElementValue::Int(n) => match op {
            UnaryOp::Negate => whole(e, -n),
            UnaryOp::Not => if e is Bool {
                ElementValue::Int(1 - n)
            } else {
                ElementValue::Int(of_pattern(e, patterns(e) - 1 - pattern(e, n)))
            },
            _ => ElementValue::Unknown,
        },
        ElementValue::Real(r) => match op {
            UnaryOp::Negate => ElementValue::Real(-r),
            UnaryOp::Exponential => ElementValue::Real((m.of.exp)(r)),
            UnaryOp::Log => logarithm(m, r),
            UnaryOp::LogPlusOne => logarithm(m, 1real + r),
            UnaryOp::Sqrt => if r >= 0real {
                ElementValue::Real((m.of.root)(r))
            } else {
                ElementValue::Unknown
            },
            UnaryOp::Rsqrt => if r > 0real {
                ElementValue::Real(1real / (m.of.root)(r))
            } else {
                ElementValue::Unknown
            },
            UnaryOp::Cosine => ElementValue::Real((m.of.cosine)(r)),
            UnaryOp::Sine => ElementValue::Real((m.of.sine)(r)),
            UnaryOp::Not => ElementValue::Unknown,
        },
        ElementValue::Low => match op {
            UnaryOp::Exponential => ElementValue::Real(0real),
            UnaryOp::Negate => ElementValue::High,
            _ => ElementValue::Unknown,
        },
        ElementValue::High => match op {
            UnaryOp::Negate => ElementValue::Low,
            _ => ElementValue::Unknown,
        },
        _ => ElementValue::Unknown,
    }
}

/// What an operation makes of two real numbers.
#[verifier::opaque]
pub open spec fn two_reals(op: BinaryOp, a: real, b: real) -> ElementValue {
    match op {
        BinaryOp::Add => ElementValue::Real(a + b),
        BinaryOp::Subtract => ElementValue::Real(a - b),
        BinaryOp::Multiply => ElementValue::Real(a * b),
        BinaryOp::Divide => if b != 0real {
            ElementValue::Real(a / b)
        } else {
            ElementValue::Unknown
        },
        BinaryOp::Maximum => ElementValue::Real(
            if a >= b {
                a
            } else {
                b
            },
        ),
        BinaryOp::Minimum => ElementValue::Real(
            if a <= b {
                a
            } else {
                b
            },
        ),
        _ => ElementValue::Unknown,
    }
}

/// `a / b`, towards 0.
#[verifier::opaque]
pub open spec fn towards_zero(a: int, b: int) -> int {
    let q = vstd::math::abs(a) as int / vstd::math::abs(b) as int;
    if (a >= 0) == (b > 0) {
        q
    } else {
        -q
    }
}

/// What an operation makes of two whole numbers of type `e`.
#[verifier::opaque]
pub open spec fn two_wholes(op: BinaryOp, e: Element, a: int, b: int) -> ElementValue {
    let (p, q) = (pattern(e, a), pattern(e, b));
    match op {
        BinaryOp::Add => whole(e, a + b),
        BinaryOp::Subtract => whole(e, a - b),
        BinaryOp::Multiply => whole(e, a * b),
        BinaryOp::Divide => if b != 0 {
            whole(e, towards_zero(a, b))
        } else {
            ElementValue::Unknown
        },
        BinaryOp::Maximum => ElementValue::Int(
            if a >= b {
                a
            } else {
                b
            },
        ),
        BinaryOp::Minimum => ElementValue::Int(
            if a <= b {
                a
            } else {
                b
            },
        ),
        BinaryOp::And => ElementValue::Int(of_pattern(e, (p as u64 & q as u64) as int)),
        BinaryOp::Or => ElementValue::Int(of_pattern(e, (p as u64 | q as u64) as int)),
        BinaryOp::Xor => ElementValue::Int(of_pattern(e, (p as u64 ^ q as u64) as int)),
        BinaryOp::ShiftRightLogical => if 0 <= b < 8 * width(e) {
            ElementValue::Int(of_pattern(e, p / (pow2(b as nat) as int)))
        } else {
            ElementValue::Unknown
        },
    }
}

/// **The bits of a float and a whole number.** The bits themselves are not known. One thing alone
/// is said: 0 added to them is they, so one chip gives its bits to all.
#[verifier::opaque]
pub open spec fn bits_and_whole(op: BinaryOp, bits: ElementValue, b: int) -> ElementValue {
    if op is Add && b == 0 {
        bits
    } else {
        ElementValue::Unknown
    }
}

/// An operation on two elements of type `e`.
#[verifier::opaque]
pub open spec fn two(op: BinaryOp, e: Element, x: ElementValue, y: ElementValue) -> ElementValue {
    match (x, y) {
        (ElementValue::Int(a), ElementValue::Int(b)) => two_wholes(op, e, a, b),
        (ElementValue::Real(a), ElementValue::Real(b)) => two_reals(op, a, b),
        (
            ElementValue::Held(..)
            | ElementValue::HeldLost(..),
            ElementValue::Int(b),
        ) => bits_and_whole(op, x, b),
        (
            ElementValue::Int(a),
            ElementValue::Held(..)
            | ElementValue::HeldLost(..),
        ) => bits_and_whole(op, y, a),
        (ElementValue::Low, ElementValue::Real(_))
        | (ElementValue::Low, ElementValue::Low) => match op {
            BinaryOp::Maximum => y,
            BinaryOp::Minimum | BinaryOp::Add => ElementValue::Low,
            BinaryOp::Subtract => if y is Real {
                ElementValue::Low
            } else {
                ElementValue::Unknown
            },
            _ => ElementValue::Unknown,
        },
        (ElementValue::Real(_), ElementValue::Low) => match op {
            BinaryOp::Maximum => x,
            BinaryOp::Minimum | BinaryOp::Add => ElementValue::Low,
            BinaryOp::Subtract => ElementValue::High,
            _ => ElementValue::Unknown,
        },
        // Of the two infinities one is the larger, in a format that has both. Their sum is no
        // number.
        (ElementValue::Low, ElementValue::High)
        | (ElementValue::High, ElementValue::Low) => match op {
            BinaryOp::Maximum if infinity_bits(e) is Some => ElementValue::High,
            BinaryOp::Minimum if infinity_bits(e) is Some => ElementValue::Low,
            _ => ElementValue::Unknown,
        },
        (ElementValue::High, ElementValue::Real(_))
        | (ElementValue::High, ElementValue::High) => match op {
            BinaryOp::Minimum => y,
            BinaryOp::Maximum | BinaryOp::Add => ElementValue::High,
            _ => ElementValue::Unknown,
        },
        (ElementValue::Real(_), ElementValue::High) => match op {
            BinaryOp::Minimum => x,
            BinaryOp::Maximum | BinaryOp::Add => ElementValue::High,
            _ => ElementValue::Unknown,
        },
        _ => ElementValue::Unknown,
    }
}

// ---------------------------------------------------------------- Comparing
/// The comparison holds of two numbers that are less, equal, or neither.
#[verifier::opaque]
pub open spec fn stands(order: Comparison, less: bool, equal: bool) -> bool {
    match order {
        Comparison::Eq => equal,
        Comparison::Ne => !equal,
        Comparison::Lt => less && !equal,
        Comparison::Le => less || equal,
        Comparison::Gt => !less && !equal,
        Comparison::Ge => !less || equal,
    }
}

/// Whether the comparison holds, as an element.
#[verifier::opaque]
pub open spec fn compared(order: Comparison, x: ElementValue, y: ElementValue) -> ElementValue {
    match (x, y) {
        (ElementValue::Int(a), ElementValue::Int(b)) => truth(stands(order, a < b, a == b)),
        (ElementValue::Real(a), ElementValue::Real(b)) => truth(stands(order, a < b, a == b)),
        (ElementValue::Low, ElementValue::Low) | (ElementValue::High, ElementValue::High) => truth(
            stands(order, false, true),
        ),
        (ElementValue::Low, ElementValue::Real(_))
        | (ElementValue::Low, ElementValue::High)
        | (ElementValue::Real(_), ElementValue::High) => truth(stands(order, true, false)),
        (ElementValue::Real(_), ElementValue::Low)
        | (ElementValue::High, ElementValue::Low)
        | (ElementValue::High, ElementValue::Real(_)) => truth(stands(order, false, false)),
        _ => ElementValue::Unknown,
    }
}

// ---------------------------------------------------------------- Sums
/// The operation that a fold repeats.
#[verifier::opaque]
pub open spec fn repeated(by: Reduction) -> BinaryOp {
    match by {
        Reduction::Add => BinaryOp::Add,
        Reduction::Maximum => BinaryOp::Maximum,
        Reduction::Minimum => BinaryOp::Minimum,
    }
}

/// What a fold begins with.
#[verifier::opaque]
pub open spec fn neutral(by: Reduction, e: Element) -> ElementValue {
    match by {
        Reduction::Add => if is_float(e) {
            ElementValue::Real(0real)
        } else {
            ElementValue::Int(0)
        },
        Reduction::Maximum => if is_float(e) {
            ElementValue::Low
        } else {
            ElementValue::Int(range(e).0)
        },
        Reduction::Minimum => if is_float(e) {
            ElementValue::High
        } else {
            ElementValue::Int(range(e).1)
        },
    }
}

/// **The one sum of all**: `f(0), .., f(n - 1)` folded in this order, from the neutral number on.
/// On real numbers the order is all one; in which order a chip goes is not said.
#[verifier::opaque]
pub open spec fn gathered(
    by: Reduction,
    e: Element,
    n: nat,
    f: spec_fn(int) -> ElementValue,
) -> ElementValue
    decreases n,
{
    if n == 0 {
        neutral(by, e)
    } else {
        two(repeated(by), e, gathered(by, e, (n - 1) as nat, f), f(n - 1))
    }
}

/// Over several dimensions: one sum inside the other, the first of `sizes` outermost.
#[verifier::opaque]
pub open spec fn gathered_over(
    by: Reduction,
    e: Element,
    sizes: Seq<u64>,
    f: spec_fn(Seq<int>) -> ElementValue,
) -> ElementValue
    decreases sizes.len(),
{
    if sizes.len() == 0 {
        f(Seq::empty())
    } else {
        gathered(
            by,
            e,
            sizes[0] as nat,
            |k: int| gathered_over(by, e, sizes.drop_first(), |rest: Seq<int>| f(seq![k] + rest)),
        )
    }
}

} // verus!
