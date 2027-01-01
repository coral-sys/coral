//! **What is known of one element of a value**, and what each operation on single elements makes of
//! it.
//!
//! An element of an integer type has its bits. An element of a float type has the real number that
//! its bits decode to, and nothing is said of the bits: a chip may change them where nobody wrote.
//! A kept array of floats is an array of integers to a program, so an integer element can also be
//! the bits, whichever they are, that some float format decodes to a real number (`HloNum::Held`).
//!
//! **An integer that comes from a float** (a sampled token, the choice of experts) is not known
//! either in the reading that says nothing of floats. What a program then does with it has to be
//! right for every value that it could have: an entry taken at such an index is not known, and
//! entries put at one leave the whole array not known (`ops::put_rows`; the case is
//! `proofs::cases::an_index_from_a_float`).
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Fold, Number, Order, UnaryOperation};
#[cfg(verus_keep_ghost)]
use coral_math::real::root;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{exp, pi};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::pow2;
use vstd::prelude::*;

verus! {

/// What is known of one element.
pub ghost enum HloNum {
    /// The integer, or for a truth value 0 or 1. Its bits follow from it and the element type.
    Int(int),
    /// An integer element whose bits, read in this float format, are this real number.
    Held(Element, real),
    /// The real number that a float element stands for.
    Real(real),
    /// An integer element that stands in the order of this real number among those that were made
    /// of numbers of the same format. **A comparison
    /// of keys reads it, and nothing else** (`compared_keys`): what is handed on is as it was, and
    /// what is made of it is not known.
    Ranked(Element, real),
    /// Minus infinity, of a float type: a masked score, the largest of no numbers.
    Low,
    /// Nothing. A NaN, a plus infinity, an integer that ran over the range of its type, what comes
    /// of one of these; and in the reading that says nothing of numbers every float.
    Unknown,
}

/// The bytes of one element.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn width(e: Element) -> nat {
    match e {
        Element::Bool | Element::I8 | Element::U8 | Element::F8E4M3Fn => 1,
        Element::U16 | Element::Bf16 | Element::F16 => 2,
        Element::I32 | Element::U32 | Element::F32 => 4,
        Element::I64 => 8,
    }
}

/// How many bit patterns an element has.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn patterns(e: Element) -> int {
    match e {
        Element::Bool | Element::I8 | Element::U8 | Element::F8E4M3Fn => 0x100,
        Element::U16 | Element::Bf16 | Element::F16 => 0x1_0000,
        Element::I32 | Element::U32 | Element::F32 => 0x1_0000_0000,
        Element::I64 => 0x1_0000_0000_0000_0000,
    }
}

/// The least and the greatest integer of an integer type.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn range(e: Element) -> (int, int) {
    match e {
        Element::Bool => (0, 1),
        Element::I8 | Element::I32 | Element::I64 => (-(patterns(e) / 2), patterns(e) / 2 - 1),
        _ => (0, patterns(e) - 1),
    }
}

/// The integer `n` as an element of type `e`. **One that ran over the type's range is not known**:
/// whether a chip wraps or saturates it no program here may rest on, so each has to show that its
/// integers fit.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn whole(e: Element, n: int) -> HloNum {
    if range(e).0 <= n <= range(e).1 {
        HloNum::Int(n)
    } else {
        HloNum::Unknown
    }
}

/// The bits of the integer `n` of type `e`, as a number from 0.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn pattern(e: Element, n: int) -> int {
    n % patterns(e)
}

/// The integer of type `e` that has the bits `p`.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn of_pattern(e: Element, p: int) -> HloNum {
    if p <= range(e).1 {
        HloNum::Int(p)
    } else {
        whole(e, p - patterns(e))
    }
}

/// `a / b`, rounded towards 0.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn towards_zero(a: int, b: int) -> int {
    let q = vstd::math::abs(a) as int / vstd::math::abs(b) as int;
    if (a >= 0) == (b > 0) {
        q
    } else {
        -q
    }
}

/// The number whose exponential is `x`, where there is one.
#[verifier::opaque]
pub open spec fn ln(x: real) -> HloNum {
    if exists|r: real| #[trigger] exp(r) == x {
        HloNum::Real(choose|r: real| #[trigger] exp(r) == x)
    } else {
        HloNum::Unknown
    }
}

/// A constant.
#[verifier::opaque]
pub open spec fn number(n: Number, e: Element) -> HloNum {
    match n {
        Number::Int(n) => if float_format(e) {
            HloNum::Real(n as real)
        } else {
            whole(e, n as int)
        },
        Number::Ratio(over, under) => if float_format(e) && under != 0 {
            HloNum::Real(over as real / under as real)
        } else {
            HloNum::Unknown
        },
        Number::TwiceRootOfTwoOverPi => if float_format(e) {
            HloNum::Real(2real * root(2, 2real / pi())->Some_0)
        } else {
            HloNum::Unknown
        },
        Number::MinusInfinity => if float_format(e) {
            HloNum::Low
        } else {
            HloNum::Unknown
        },
    }
}

/// The same number in another type. **Between floats it is the identity**: how a number is rounded
/// is never claimed. A float goes to an integer towards 0.
#[verifier::opaque]
pub open spec fn converted(x: HloNum, to: Element) -> HloNum {
    match x {
        HloNum::Int(n) => if float_format(to) {
            HloNum::Real(n as real)
        } else if to is Bool {
            HloNum::Int(
                if n == 0 {
                    0
                } else {
                    1
                },
            )
        } else {
            whole(to, n)
        },
        HloNum::Real(r) => if float_format(to) {
            x
        } else if to is Bool {
            truth(r != 0real)
        } else if r >= 0real {
            whole(to, r.floor())
        } else {
            whole(to, -(-r).floor())
        },
        HloNum::Low => if float_format(to) {
            x
        } else {
            HloNum::Unknown
        },
        HloNum::Held(..) | HloNum::Ranked(..) | HloNum::Unknown => HloNum::Unknown,
    }
}

/// The same bits in another type of the same size. `decode` says what number the bits of an integer
/// are in a float format.
#[verifier::opaque]
pub open spec fn rebitten(
    decode: spec_fn(Element, int) -> HloNum,
    x: HloNum,
    from: Element,
    to: Element,
) -> HloNum {
    if from == to {
        x
    } else {
        match x {
            HloNum::Int(n) => if float_format(to) {
                decode(to, pattern(from, n))
            } else {
                of_pattern(to, pattern(from, n))
            },
            HloNum::Held(f, r) => if f == to {
                HloNum::Real(r)
            } else if float_format(to) {
                HloNum::Unknown
            } else {
                x
            },
            HloNum::Real(r) => if float_format(to) {
                HloNum::Unknown
            } else {
                HloNum::Held(from, r)
            },
            HloNum::Low | HloNum::Ranked(..) | HloNum::Unknown => HloNum::Unknown,
        }
    }
}

/// An operation on one element of type `e`.
#[verifier::opaque]
pub open spec fn one(op: UnaryOperation, e: Element, x: HloNum) -> HloNum {
    match x {
        HloNum::Int(n) => match op {
            UnaryOperation::Negate => whole(e, -n),
            UnaryOperation::Not => if e is Bool {
                HloNum::Int(1 - n)
            } else {
                of_pattern(e, patterns(e) - 1 - pattern(e, n))
            },
            _ => HloNum::Unknown,
        },
        HloNum::Real(r) => match op {
            UnaryOperation::Negate => HloNum::Real(-r),
            UnaryOperation::Exponential => HloNum::Real(exp(r)),
            UnaryOperation::Log => ln(r),
            UnaryOperation::LogPlusOne => ln(1real + r),
            UnaryOperation::Sqrt => match root(2, r) {
                Some(s) => HloNum::Real(s),
                None => HloNum::Unknown,
            },
            UnaryOperation::Rsqrt => match root(2, r) {
                Some(s) => if s > 0real {
                    HloNum::Real(1real / s)
                } else {
                    HloNum::Unknown
                },
                None => HloNum::Unknown,
            },
            UnaryOperation::Not => HloNum::Unknown,
        },
        HloNum::Low => match op {
            UnaryOperation::Exponential => HloNum::Real(0real),
            _ => HloNum::Unknown,
        },
        HloNum::Held(..) | HloNum::Ranked(..) | HloNum::Unknown => HloNum::Unknown,
    }
}

/// An operation on two real numbers.
#[verifier::opaque]
pub open spec fn two_reals(op: BinaryOperation, a: real, b: real) -> HloNum {
    match op {
        BinaryOperation::Add => HloNum::Real(a + b),
        BinaryOperation::Subtract => HloNum::Real(a - b),
        BinaryOperation::Multiply => HloNum::Real(a * b),
        BinaryOperation::Divide => if b != 0real {
            HloNum::Real(a / b)
        } else {
            HloNum::Unknown
        },
        BinaryOperation::Maximum => HloNum::Real(
            if a >= b {
                a
            } else {
                b
            },
        ),
        BinaryOperation::Minimum => HloNum::Real(
            if a <= b {
                a
            } else {
                b
            },
        ),
        _ => HloNum::Unknown,
    }
}

/// An operation on two integers of type `e`. One that divides by 0, or shifts by no number of
/// places that the type has, is not known.
#[verifier::opaque]
pub open spec fn two_integers(op: BinaryOperation, e: Element, a: int, b: int) -> HloNum {
    let (p, q) = (pattern(e, a), pattern(e, b));
    match op {
        BinaryOperation::Add => whole(e, a + b),
        BinaryOperation::Subtract => whole(e, a - b),
        BinaryOperation::Multiply => whole(e, a * b),
        BinaryOperation::Divide => if b != 0 {
            whole(e, towards_zero(a, b))
        } else {
            HloNum::Unknown
        },
        BinaryOperation::Maximum => HloNum::Int(
            if a >= b {
                a
            } else {
                b
            },
        ),
        BinaryOperation::Minimum => HloNum::Int(
            if a <= b {
                a
            } else {
                b
            },
        ),
        BinaryOperation::And => of_pattern(e, (p as u64 & q as u64) as int),
        BinaryOperation::Or => of_pattern(e, (p as u64 | q as u64) as int),
        BinaryOperation::Xor => of_pattern(e, (p as u64 ^ q as u64) as int),
        BinaryOperation::ShiftRightLogical => if 0 <= b < 8 * width(e) {
            of_pattern(e, p / (pow2(b as nat) as int))
        } else {
            HloNum::Unknown
        },
    }
}

/// An operation on two elements of type `e`.
///
/// **The bits of a number and the integer 0 added are those bits.** That is how the first chip
/// gives a number to all: it adds its bits, the others 0. Of 0 alone, for the bits themselves are
/// not known: with any other integer added they may run over, or be another number's. And in an
/// integer type alone: 0 added to a float is an operation on its number, which `Held` is not.
#[verifier::opaque]
pub open spec fn two(op: BinaryOperation, e: Element, x: HloNum, y: HloNum) -> HloNum {
    match (x, y) {
        (HloNum::Int(a), HloNum::Int(b)) => two_integers(op, e, a, b),
        (HloNum::Real(a), HloNum::Real(b)) => two_reals(op, a, b),
        (HloNum::Low, HloNum::Real(_)) => match op {
            BinaryOperation::Maximum => y,
            BinaryOperation::Minimum
            | BinaryOperation::Add
            | BinaryOperation::Subtract => HloNum::Low,
            _ => HloNum::Unknown,
        },
        (HloNum::Real(_), HloNum::Low) => match op {
            BinaryOperation::Maximum => x,
            BinaryOperation::Minimum | BinaryOperation::Add => HloNum::Low,
            _ => HloNum::Unknown,
        },
        (HloNum::Low, HloNum::Low) => match op {
            BinaryOperation::Maximum
            | BinaryOperation::Minimum
            | BinaryOperation::Add => HloNum::Low,
            _ => HloNum::Unknown,
        },
        (HloNum::Held(..), HloNum::Int(b)) => if op is Add && b == 0 && !float_format(e) {
            x
        } else {
            HloNum::Unknown
        },
        (HloNum::Int(a), HloNum::Held(..)) => if op is Add && a == 0 && !float_format(e) {
            y
        } else {
            HloNum::Unknown
        },
        _ => HloNum::Unknown,
    }
}

/// A truth value as an element.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn truth(b: bool) -> HloNum {
    HloNum::Int(
        if b {
            1
        } else {
            0
        },
    )
}

/// Whether `x` is known to stand so to `y`.
#[verifier::opaque]
pub open spec fn compared(order: Order, x: HloNum, y: HloNum) -> HloNum {
    match (x, y) {
        (HloNum::Int(a), HloNum::Int(b)) => truth(
            match order {
                Order::Eq => a == b,
                Order::Ne => a != b,
                Order::Lt => a < b,
                Order::Le => a <= b,
                Order::Gt => a > b,
                Order::Ge => a >= b,
            },
        ),
        (HloNum::Real(a), HloNum::Real(b)) => truth(
            match order {
                Order::Eq => a == b,
                Order::Ne => a != b,
                Order::Lt => a < b,
                Order::Le => a <= b,
                Order::Gt => a > b,
                Order::Ge => a >= b,
            },
        ),
        (HloNum::Low, HloNum::Real(_)) => truth(order is Ne || order is Lt || order is Le),
        (HloNum::Real(_), HloNum::Low) => truth(order is Ne || order is Gt || order is Ge),
        (HloNum::Low, HloNum::Low) => truth(order is Eq || order is Le || order is Ge),
        _ => HloNum::Unknown,
    }
}

/// **Whether the bits `x`, in integers of type `e`, are of no number**: of the bits of a real
/// number they are not. Of anything else nothing is said, of minus infinity's neither.
#[verifier::opaque]
pub open spec fn none_in(x: HloNum, e: Element) -> HloNum {
    match x {
        HloNum::Held(f, _) => if (f is F32 && e is U32) || (f is Bf16 && e is U16) {
            HloNum::Int(0)
        } else {
            HloNum::Unknown
        },
        _ => HloNum::Unknown,
    }
}

/// The bounds of a clamp of integers of type `e`: in order, and both numbers of the type.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn are_bounds(e: Element, bounds: (int, int)) -> bool {
    !float_format(e) && !(e is Bool) && range(e).0 <= bounds.0 <= bounds.1 <= range(e).1
}

/// The nearest integer to `n` from `bounds.0` to `bounds.1`.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn between(n: int, bounds: (int, int)) -> int {
    if n < bounds.0 {
        bounds.0
    } else if n > bounds.1 {
        bounds.1
    } else {
        n
    }
}

/// **An integer moved between two bounds.** One that is not known is some integer all the same, for
/// an element of an integer type always has bits: it is `own`, the run's. So the result is known to
/// lie between the bounds, and which one it is no proof learns.
#[verifier::opaque]
pub open spec fn pressed(x: HloNum, own: int, e: Element, bounds: (int, int)) -> HloNum {
    if are_bounds(e, bounds) {
        match x {
            HloNum::Int(n) => HloNum::Int(between(n, bounds)),
            _ => HloNum::Int(between(own, bounds)),
        }
    } else {
        HloNum::Unknown
    }
}

/// How two keys of a sort compare: as elements do, and two that stand in the order of numbers of
/// one format as those numbers.
#[verifier::opaque]
pub open spec fn compared_keys(order: Order, x: HloNum, y: HloNum) -> HloNum {
    match (x, y) {
        (HloNum::Ranked(f, a), HloNum::Ranked(g, b)) => if f == g {
            compared(order, HloNum::Real(a), HloNum::Real(b))
        } else {
            HloNum::Unknown
        },
        _ => compared(order, x, y),
    }
}

/// The operation that a fold repeats.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn repeated(f: Fold) -> BinaryOperation {
    match f {
        Fold::Add => BinaryOperation::Add,
        Fold::Maximum => BinaryOperation::Maximum,
        Fold::Minimum => BinaryOperation::Minimum,
    }
}

/// What a fold over no elements of type `e` gives.
#[verifier::opaque]
pub open spec fn neutral(f: Fold, e: Element) -> HloNum {
    match f {
        Fold::Add => if float_format(e) {
            HloNum::Real(0real)
        } else {
            HloNum::Int(0)
        },
        Fold::Maximum => if float_format(e) {
            HloNum::Low
        } else {
            HloNum::Int(range(e).0)
        },
        Fold::Minimum => if float_format(e) {
            HloNum::Unknown
        } else {
            HloNum::Int(range(e).1)
        },
    }
}

/// The first `n` of the elements `g`, folded in their order. In what order a chip folds floats is
/// not said; over the real numbers it is all one.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn folded(f: Fold, e: Element, g: spec_fn(int) -> HloNum, n: int) -> HloNum
    decreases n,
{
    if n <= 0 {
        neutral(f, e)
    } else if n == 1 {
        g(0)
    } else {
        two(repeated(f), e, folded(f, e, g, n - 1), g(n - 1))
    }
}

} // verus!
