//! **What each operation gives for each kind of operand**: lemmas that open the definitions of
//! `number`, so that a proof about one element need not open them itself.
//!
//! Where a definition leaves the result open, as for an operation with a NaN, there is a lemma that
//! says so (`lemma_lost_two`, `lemma_lost_one`, `lemma_compare_lost`).
//!
//! | For | Lemmas |
//! | --- | --- |
//! | types | `lemma_types`, `lemma_ranges`, `lemma_whole`, `lemma_of_type` |
//! | what a run makes of it | `lemma_said_float`, `lemma_said_whole`, `lemma_exact_round` |
//! | floats | `lemma_reals`, `lemma_lows`, `lemma_lost_two`, `lemma_one_real`, `lemma_one_low`, `lemma_lost_one` |
//! | whole numbers | `lemma_wholes_two`, `lemma_truths`, `lemma_one_whole` |
//! | comparing | `lemma_compare_reals`, `lemma_compare_wholes`, `lemma_compare_lows`, `lemma_compare_lost` |
//! | from type to type | `lemma_widen`, `lemma_whole_to_float`, `lemma_whole_to_whole`, `lemma_carriers`, `lemma_bits_out`, `lemma_bits_in`, `lemma_bits_back` |
//! | constants | `lemma_constant_whole`, `lemma_constant_decimal`, `lemma_constant_low` |
//! | reductions | `lemma_fold_none`, `lemma_fold_more`, `lemma_same_fold`, `lemma_sum_real`, `lemma_over_none`, `lemma_over_more` |
#[cfg(verus_keep_ghost)]
use crate::lines::{BinaryOp, Reduction, Number, Comparison, UnaryOp};
#[cfg(verus_keep_ghost)]
use crate::number::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{Element, width, inside};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Types
/// Which types are floats, and how many bytes each has.
pub proof fn lemma_types()
    ensures
        is_float(Element::Bf16) && width(Element::Bf16) == 2,
        is_float(Element::F16) && width(Element::F16) == 2,
        is_float(Element::F32) && width(Element::F32) == 4,
        is_float(Element::F8E4M3Fn) && width(Element::F8E4M3Fn) == 1,
        !is_float(Element::Bool) && width(Element::Bool) == 1,
        !is_float(Element::I8) && width(Element::I8) == 1,
        !is_float(Element::U8) && width(Element::U8) == 1,
        !is_float(Element::U16) && width(Element::U16) == 2,
        !is_float(Element::I32) && width(Element::I32) == 4,
        !is_float(Element::U32) && width(Element::U32) == 4,
        !is_float(Element::I64) && width(Element::I64) == 8,
{
    reveal(is_float);
    reveal(width);
}

/// U16 has the width of BF16 and is no float, so it can hold its bits.
pub proof fn lemma_formats()
    ensures
        width(Element::U16) == width(Element::Bf16) && !is_float(Element::U16),
{
    lemma_types();
}

/// A number's bits in its own type are the number.
pub proof fn lemma_same_format(m: Meaning, x: ElementValue, e: Element)
    ensures
        same_bits(m, x, e, e) == x,
{
    reveal(same_bits);
}

/// What bits are as a number depends on the functions of a run alone.
pub proof fn lemma_bits_by_functions(
    m: Meaning,
    n: Meaning,
    x: ElementValue,
    e: Element,
    f: Element,
)
    requires
        m.of == n.of,
    ensures
        same_bits(m, x, e, f) == same_bits(n, x, e, f),
{
    reveal(same_bits);
    reveal(decoded);
}

/// The whole numbers that a type has.
pub proof fn lemma_ranges(n: int)
    ensures
        in_range(Element::Bool, n) == (0 <= n <= 1),
        in_range(Element::U8, n) == (0 <= n <= 0xFF),
        in_range(Element::U16, n) == (0 <= n <= 0xFFFF),
        in_range(Element::U32, n) == (0 <= n <= 0xFFFF_FFFF),
        in_range(Element::I32, n) == (-0x8000_0000 <= n <= 0x7FFF_FFFF),
        in_range(Element::I64, n) == (-0x8000_0000_0000_0000 <= n <= 0x7FFF_FFFF_FFFF_FFFF),
{
    reveal(in_range);
    reveal(range);
    reveal(is_signed);
    reveal(patterns);
    reveal(width);
}

/// A whole number that fits is itself; of another nothing is known.
pub proof fn lemma_whole(e: Element, n: int)
    ensures
        in_range(e, n) ==> whole(e, n) == ElementValue::Int(n),
        !in_range(e, n) ==> whole(e, n) == ElementValue::Unknown,
{
    reveal(whole);
}

/// What an element of a type can be.
pub proof fn lemma_of_type(e: Element, n: ElementValue)
    ensures
        is_float(e) ==> is_of_type(e, n) == (n is Real || n is Low || n is High || n is Nan),
        !is_float(e) && n is Int ==> is_of_type(e, n) == in_range(e, n->Int_0),
{
    reveal(is_of_type);
}

// ---------------------------------------------------------------- What a run makes of it
/// A float that a line computes is what the run made of it. One that the line only moves or
/// compares is what its operation gives, if that is known.
pub proof fn lemma_said_float(
    e: Element,
    n: ElementValue,
    works: bool,
    worked: ElementValue,
    guess: int,
)
    requires
        is_float(e),
    ensures
        works ==> said(e, n, works, worked, guess) == as_float(worked),
        n is Unknown ==> said(e, n, works, worked, guess) == as_float(worked),
        !works && (n is Real || n is Low || n is High || n is Nan) ==> said(
            e,
            n,
            works,
            worked,
            guess,
        ) == n,
        said(e, n, works, worked, guess) is Real || said(e, n, works, worked, guess) is Low || said(
            e,
            n,
            works,
            worked,
            guess,
        ) is High || said(e, n, works, worked, guess) is Nan,
        worked is Real || worked is Low || worked is High || worked is Nan ==> as_float(worked)
            == worked,
{
    reveal(said);
    reveal(as_float);
}

/// A whole number of the type is itself, in every run. In any other case the run names some number
/// of the type.
pub proof fn lemma_said_whole(
    e: Element,
    n: ElementValue,
    works: bool,
    worked: ElementValue,
    guess: int,
)
    requires
        !is_float(e),
    ensures
        is_of_type(e, n) ==> said(e, n, works, worked, guess) == n,
        !is_of_type(e, n) ==> ({
            let x = said(e, n, works, worked, guess);
            x is Int && in_range(e, x->Int_0)
        }),
{
    reveal(said);
    reveal(is_of_type);
    reveal(of_pattern);
    reveal(pattern);
    reveal(in_range);
    reveal(range);
    reveal(patterns);
    reveal(is_signed);
    reveal(width);
    reveal(is_float);
}

/// A run that rounds nothing gives the number itself.
pub proof fn lemma_exact_round(
    m: Meaning,
    v: int,
    i: Seq<int>,
    xs: Seq<ElementValue>,
    x: ElementValue,
)
    requires
        is_exact(m),
    ensures
        (m.round)(v, i, xs, x) == x,
{
    reveal(is_exact);
}

// ---------------------------------------------------------------- Two floats
/// Two numbers of a float type.
pub proof fn lemma_reals(op: BinaryOp, e: Element, a: real, b: real)
    ensures
        two(BinaryOp::Add, e, ElementValue::Real(a), ElementValue::Real(b)) == ElementValue::Real(
            a + b,
        ),
        two(BinaryOp::Subtract, e, ElementValue::Real(a), ElementValue::Real(b))
            == ElementValue::Real(a - b),
        two(BinaryOp::Multiply, e, ElementValue::Real(a), ElementValue::Real(b))
            == ElementValue::Real(a * b),
        b != 0real ==> two(BinaryOp::Divide, e, ElementValue::Real(a), ElementValue::Real(b))
            == ElementValue::Real(a / b),
        b == 0real ==> two(BinaryOp::Divide, e, ElementValue::Real(a), ElementValue::Real(b))
            == ElementValue::Unknown,
        two(BinaryOp::Maximum, e, ElementValue::Real(a), ElementValue::Real(b))
            == ElementValue::Real(
            if a >= b {
                a
            } else {
                b
            },
        ),
        two(BinaryOp::Minimum, e, ElementValue::Real(a), ElementValue::Real(b))
            == ElementValue::Real(
            if a <= b {
                a
            } else {
                b
            },
        ),
{
    reveal(two);
    reveal(two_reals);
}

/// Minus infinity with a number, and with itself.
pub proof fn lemma_lows(e: Element, x: ElementValue)
    requires
        x is Real || x is Low,
    ensures
        two(BinaryOp::Maximum, e, ElementValue::Low, x) == x,
        two(BinaryOp::Maximum, e, x, ElementValue::Low) == x,
        two(BinaryOp::Add, e, ElementValue::Low, x) == ElementValue::Low,
        two(BinaryOp::Add, e, x, ElementValue::Low) == ElementValue::Low,
{
    reveal(two);
}

/// With a NaN the result is open: each run may have another number there.
pub proof fn lemma_lost_two(op: BinaryOp, e: Element, x: ElementValue, y: ElementValue)
    requires
        x is Nan || y is Nan || x is Unknown || y is Unknown,
    ensures
        two(op, e, x, y) == ElementValue::Unknown,
{
    reveal(two);
}

// ---------------------------------------------------------------- One float
/// An operation on one number. The result is open for the root of a number below 0, and for the
/// logarithm and one over the root of a number that is not above 0.
pub proof fn lemma_one_real(m: Meaning, e: Element, r: real)
    ensures
        one(m, UnaryOp::Negate, e, ElementValue::Real(r)) == ElementValue::Real(-r),
        one(m, UnaryOp::Exponential, e, ElementValue::Real(r)) == ElementValue::Real((m.of.exp)(r)),
        r >= 0real ==> one(m, UnaryOp::Sqrt, e, ElementValue::Real(r)) == ElementValue::Real(
            (m.of.root)(r),
        ),
        r > 0real ==> one(m, UnaryOp::Rsqrt, e, ElementValue::Real(r)) == ElementValue::Real(
            1real / (m.of.root)(r),
        ),
        r > 0real ==> one(m, UnaryOp::Log, e, ElementValue::Real(r)) == ElementValue::Real(
            (m.of.ln)(r),
        ),
        1real + r > 0real ==> one(m, UnaryOp::LogPlusOne, e, ElementValue::Real(r))
            == ElementValue::Real((m.of.ln)(1real + r)),
        one(m, UnaryOp::Cosine, e, ElementValue::Real(r)) == ElementValue::Real((m.of.cosine)(r)),
        one(m, UnaryOp::Sine, e, ElementValue::Real(r)) == ElementValue::Real((m.of.sine)(r)),
{
    reveal(one);
    reveal(logarithm);
}

/// The exponential of minus infinity is 0.
pub proof fn lemma_one_low(m: Meaning, e: Element)
    ensures
        one(m, UnaryOp::Exponential, e, ElementValue::Low) == ElementValue::Real(0real),
        one(m, UnaryOp::Negate, e, ElementValue::Low) == ElementValue::High,
        one(m, UnaryOp::Negate, e, ElementValue::High) == ElementValue::Low,
{
    reveal(one);
}

/// With a NaN the result is open.
pub proof fn lemma_lost_one(m: Meaning, op: UnaryOp, e: Element, x: ElementValue)
    requires
        x is Nan || x is Unknown,
    ensures
        one(m, op, e, x) == ElementValue::Unknown,
{
    reveal(one);
}

// ---------------------------------------------------------------- Whole numbers
/// Two whole numbers: the exact result where it fits the type. A division by 0 is open.
pub proof fn lemma_wholes_two(e: Element, a: int, b: int)
    ensures
        two(BinaryOp::Add, e, ElementValue::Int(a), ElementValue::Int(b)) == whole(e, a + b),
        two(BinaryOp::Subtract, e, ElementValue::Int(a), ElementValue::Int(b)) == whole(e, a - b),
        two(BinaryOp::Multiply, e, ElementValue::Int(a), ElementValue::Int(b)) == whole(e, a * b),
        a >= 0 && b > 0 ==> two(BinaryOp::Divide, e, ElementValue::Int(a), ElementValue::Int(b))
            == whole(e, a / b),
        b == 0 ==> two(BinaryOp::Divide, e, ElementValue::Int(a), ElementValue::Int(b))
            == ElementValue::Unknown,
        two(BinaryOp::Maximum, e, ElementValue::Int(a), ElementValue::Int(b)) == ElementValue::Int(
            if a >= b {
                a
            } else {
                b
            },
        ),
        two(BinaryOp::Minimum, e, ElementValue::Int(a), ElementValue::Int(b)) == ElementValue::Int(
            if a <= b {
                a
            } else {
                b
            },
        ),
{
    reveal(two);
    reveal(two_wholes);
    reveal(towards_zero);
}

/// Of truth values: and, or, not.
pub proof fn lemma_truths(a: bool, b: bool, m: Meaning)
    ensures
        two(BinaryOp::And, Element::Bool, truth(a), truth(b)) == truth(a && b),
        two(BinaryOp::Or, Element::Bool, truth(a), truth(b)) == truth(a || b),
        one(m, UnaryOp::Not, Element::Bool, truth(a)) == truth(!a),
{
    reveal(truth);
    reveal(two);
    reveal(two_wholes);
    reveal(one);
    reveal(pattern);
    reveal(of_pattern);
    reveal(patterns);
    reveal(width);
    assert(0u64 & 0u64 == 0u64 && 0u64 & 1u64 == 0u64 && 1u64 & 0u64 == 0u64 && 1u64 & 1u64 == 1u64)
        by (bit_vector);
    assert(0u64 | 0u64 == 0u64 && 0u64 | 1u64 == 1u64 && 1u64 | 0u64 == 1u64 && 1u64 | 1u64 == 1u64)
        by (bit_vector);
}

/// A whole number with its sign turned.
pub proof fn lemma_one_whole(m: Meaning, e: Element, n: int)
    ensures
        one(m, UnaryOp::Negate, e, ElementValue::Int(n)) == whole(e, -n),
{
    reveal(one);
}

// ---------------------------------------------------------------- Comparing
/// Two numbers compare as they are.
pub proof fn lemma_compare_reals(a: real, b: real)
    ensures
        compared(Comparison::Eq, ElementValue::Real(a), ElementValue::Real(b)) == truth(a == b),
        compared(Comparison::Ne, ElementValue::Real(a), ElementValue::Real(b)) == truth(a != b),
        compared(Comparison::Lt, ElementValue::Real(a), ElementValue::Real(b)) == truth(a < b),
        compared(Comparison::Le, ElementValue::Real(a), ElementValue::Real(b)) == truth(a <= b),
        compared(Comparison::Gt, ElementValue::Real(a), ElementValue::Real(b)) == truth(a > b),
        compared(Comparison::Ge, ElementValue::Real(a), ElementValue::Real(b)) == truth(a >= b),
{
    reveal(compared);
    reveal(stands);
}

/// Two whole numbers compare as they are.
pub proof fn lemma_compare_wholes(a: int, b: int)
    ensures
        compared(Comparison::Eq, ElementValue::Int(a), ElementValue::Int(b)) == truth(a == b),
        compared(Comparison::Ne, ElementValue::Int(a), ElementValue::Int(b)) == truth(a != b),
        compared(Comparison::Lt, ElementValue::Int(a), ElementValue::Int(b)) == truth(a < b),
        compared(Comparison::Le, ElementValue::Int(a), ElementValue::Int(b)) == truth(a <= b),
        compared(Comparison::Gt, ElementValue::Int(a), ElementValue::Int(b)) == truth(a > b),
        compared(Comparison::Ge, ElementValue::Int(a), ElementValue::Int(b)) == truth(a >= b),
{
    reveal(compared);
    reveal(stands);
}

/// Minus infinity is below every number and equal to itself.
pub proof fn lemma_compare_lows(a: real)
    ensures
        compared(Comparison::Lt, ElementValue::Low, ElementValue::Real(a)) == truth(true),
        compared(Comparison::Gt, ElementValue::Real(a), ElementValue::Low) == truth(true),
        compared(Comparison::Ge, ElementValue::Low, ElementValue::Real(a)) == truth(false),
        compared(Comparison::Eq, ElementValue::Low, ElementValue::Real(a)) == truth(false),
        compared(Comparison::Eq, ElementValue::Real(a), ElementValue::Low) == truth(false),
        compared(Comparison::Eq, ElementValue::Low, ElementValue::Low) == truth(true),
{
    reveal(compared);
    reveal(stands);
}

/// **How a NaN compares is open**: each run may answer in its own way.
pub proof fn lemma_compare_lost(order: Comparison, x: ElementValue, y: ElementValue)
    requires
        x is Nan || y is Nan || x is Unknown || y is Unknown,
    ensures
        compared(order, x, y) == ElementValue::Unknown,
{
    reveal(compared);
}

// ---------------------------------------------------------------- From type to type
/// A cast between floats keeps the number. How it is rounded is for the run to say.
pub proof fn lemma_widen(x: ElementValue, to: Element)
    requires
        is_float(to),
        x is Real || x is Low || x is High || x is Nan,
    ensures
        converted(x, to) == x,
{
    reveal(converted);
}

/// A cast from a whole number to a float keeps the number.
pub proof fn lemma_whole_to_float(n: int, to: Element)
    requires
        is_float(to),
    ensures
        converted(ElementValue::Int(n), to) == ElementValue::Real(n as real),
{
    reveal(converted);
}

/// A cast between whole-number types keeps the number where it fits; to a truth value it asks
/// whether the number is not 0.
pub proof fn lemma_whole_to_whole(n: int, to: Element)
    requires
        !is_float(to),
    ensures
        to is Bool ==> converted(ElementValue::Int(n), to) == truth(n != 0),
        !(to is Bool) ==> converted(ElementValue::Int(n), to) == whole(to, n),
{
    reveal(converted);
}

/// A whole-number type that can hold the bits of the float type.
#[verifier::opaque]
pub open spec fn is_carrier(c: Element, f: Element) -> bool {
    is_float(f) && !is_float(c) && !(c is Bool) && width(c) == width(f)
}

/// The types that do.
pub proof fn lemma_carriers()
    ensures
        is_carrier(Element::U16, Element::Bf16),
        is_carrier(Element::U16, Element::F16),
        is_carrier(Element::U32, Element::F32),
        is_carrier(Element::U8, Element::F8E4M3Fn),
{
    reveal(is_carrier);
    lemma_types();
}

/// **A float turned into bits** is the same number, marked with its format.
pub proof fn lemma_bits_out(m: Meaning, x: ElementValue, f: Element, c: Element)
    requires
        is_carrier(c, f),
        is_of_type(f, x),
    ensures
        x matches ElementValue::Real(r) ==> same_bits(m, x, f, c) == ElementValue::Held(f, r),
        x is Low ==> same_bits(m, x, f, c) == ElementValue::HeldLost(f, Lost::Low),
        x is High ==> same_bits(m, x, f, c) == ElementValue::HeldLost(f, Lost::High),
        x is Nan ==> same_bits(m, x, f, c) == ElementValue::HeldLost(f, Lost::Nan),
        is_of_type(c, same_bits(m, x, f, c)),
{
    reveal(is_carrier);
    reveal(same_bits);
    reveal(is_of_type);
}

/// **Bits turned into a float** are the number that the run's functions decode from them.
pub proof fn lemma_bits_in(m: Meaning, n: int, c: Element, f: Element)
    requires
        is_carrier(c, f),
    ensures
        same_bits(m, ElementValue::Int(n), c, f) == decoded(m, f, pattern(c, n)),
        ({
            let x = decoded(m, f, pattern(c, n));
            x is Real || x is Low || x is High || x is Nan
        }),
{
    reveal(is_carrier);
    reveal(same_bits);
    reveal(decoded);
}

/// **A float turned into bits and back is itself**, infinities and NaN too.
pub proof fn lemma_bits_back(m: Meaning, x: ElementValue, f: Element, c: Element)
    requires
        is_carrier(c, f),
        is_of_type(f, x),
    ensures
        same_bits(m, same_bits(m, x, f, c), c, f) == x,
{
    reveal(lost);
    reveal(is_carrier);
    reveal(same_bits);
    reveal(is_of_type);
}

// ---------------------------------------------------------------- Constants
/// A whole constant.
pub proof fn lemma_constant_whole(minus: bool, size: u64, e: Element)
    ensures
        ({
            let n = if minus {
                -(size as int)
            } else {
                size as int
            };
            &&& is_float(e) ==> constant(Number::Whole { minus, size }, e) == ElementValue::Real(
                n as real,
            )
            &&& !is_float(e) ==> constant(Number::Whole { minus, size }, e) == whole(e, n)
        }),
{
    reveal(constant);
}

/// A decimal constant is the number that its digits say.
pub proof fn lemma_constant_decimal(
    minus: bool,
    whole: u64,
    part: u64,
    places: u32,
    low: bool,
    power: u64,
    e: Element,
)
    ensures
        ({
            let x = whole as real + part as real / ten_to(places as nat);
            let y = if low {
                x / ten_to(power as nat)
            } else {
                x * ten_to(power as nat)
            };
            constant(Number::Decimal { minus, whole, part, places, low, power }, e)
                == ElementValue::Real(
                if minus {
                    -y
                } else {
                    y
                },
            )
        }),
{
    reveal(constant);
    reveal(signed);
}

/// The infinities.
pub proof fn lemma_constant_low(e: Element)
    ensures
        constant(Number::Infinity { minus: true }, e) == ElementValue::Low,
        constant(Number::Infinity { minus: false }, e) == ElementValue::High,
{
    reveal(constant);
}

/// On whole numbers and on a float's bits, every operation but the sum gives a whole number or is
/// open.
pub proof fn lemma_two_keeps_whole(op: BinaryOp, e: Element, x: ElementValue, y: ElementValue)
    requires
        !(op is Add),
        x is Int || x is Held || x is HeldLost,
        y is Int || y is Held || y is HeldLost,
    ensures
        two(op, e, x, y) is Int || two(op, e, x, y) is Unknown,
{
    reveal(two);
    reveal(two_wholes);
    reveal(bits_and_whole);
    reveal(whole);
}

/// Bits that the functions decode to a number are that number.
pub proof fn lemma_decoded(m: Meaning, e: Element, p: int)
    ensures
        (m.of.decode)(e, p) matches Some(r) ==> decoded(m, e, p) == ElementValue::Real(r),
{
    reveal(decoded);
}

/// A whole number that both types have is the same in both.
pub proof fn lemma_bits_of_whole(m: Meaning, n: int, c: Element, f: Element)
    requires
        !is_float(c) && !is_float(f) && !(c is Bool) && !(f is Bool) && width(c) == width(f),
        in_range(c, n) && in_range(f, n),
    ensures
        same_bits(m, ElementValue::Int(n), c, f) == ElementValue::Int(n),
{
    reveal(same_bits);
    reveal(in_range);
    reveal(range);
    reveal(is_signed);
    reveal(patterns);
    reveal(pattern);
    reveal(of_pattern);
    reveal(width);
    reveal(is_float);
    let p = patterns(c);
    if n >= 0 {
        lemma_fundamental_div_mod_converse(n, p, 0, n);
    } else {
        lemma_fundamental_div_mod_converse(n, p, -1, n + p);
    }
}

/// A truth value as a constant.
pub proof fn lemma_constant_truth(b: bool, e: Element)
    ensures
        constant(Number::Truth(b), e) == truth(b),
{
    reveal(constant);
}

// ---------------------------------------------------------------- Reductions
/// A reduction of no terms is the number that it starts from.
pub proof fn lemma_fold_none(e: Element, f: spec_fn(int) -> ElementValue)
    ensures
        is_float(e) ==> gathered(Reduction::Add, e, 0, f) == ElementValue::Real(0real),
        is_float(e) ==> gathered(Reduction::Maximum, e, 0, f) == ElementValue::Low,
        is_float(e) ==> gathered(Reduction::Minimum, e, 0, f) == ElementValue::High,
        !is_float(e) ==> gathered(Reduction::Add, e, 0, f) == ElementValue::Int(0),
        !is_float(e) ==> gathered(Reduction::Maximum, e, 0, f) == ElementValue::Int(range(e).0),
        !is_float(e) ==> gathered(Reduction::Minimum, e, 0, f) == ElementValue::Int(range(e).1),
{
    reveal(neutral);
    reveal_with_fuel(gathered, 1);
}

/// One more term, at the end.
pub proof fn lemma_fold_more(by: Reduction, e: Element, n: nat, f: spec_fn(int) -> ElementValue)
    ensures
        gathered(by, e, n + 1, f) == two(
            match by {
                Reduction::Add => BinaryOp::Add,
                Reduction::Maximum => BinaryOp::Maximum,
                Reduction::Minimum => BinaryOp::Minimum,
            },
            e,
            gathered(by, e, n, f),
            f(n as int),
        ),
{
    reveal(repeated);
    reveal_with_fuel(gathered, 2);
}

/// A reduction depends on its terms alone.
pub proof fn lemma_same_fold(
    by: Reduction,
    e: Element,
    n: nat,
    f: spec_fn(int) -> ElementValue,
    g: spec_fn(int) -> ElementValue,
)
    requires
        forall|k: int| 0 <= k < n ==> #[trigger] f(k) == g(k),
    ensures
        gathered(by, e, n, f) == gathered(by, e, n, g),
    decreases n,
{
    reveal_with_fuel(gathered, 2);
    if n > 0 {
        lemma_same_fold(by, e, (n - 1) as nat, f, g);
        assert(f(n - 1) == g(n - 1));
    }
}

/// The sum of the first `n` numbers, over the reals.
#[verifier::opaque]
pub open spec fn real_sum(n: nat, f: spec_fn(int) -> real) -> real
    decreases n,
{
    if n == 0 {
        0real
    } else {
        real_sum((n - 1) as nat, f) + f(n - 1)
    }
}

/// **The smallest of whole numbers**, truth values too: none of them is below it, and it is one of
/// them or the largest number of the type.
pub proof fn lemma_least_whole(
    e: Element,
    n: nat,
    f: spec_fn(int) -> ElementValue,
    z: spec_fn(int) -> int,
)
    requires
        !is_float(e),
        forall|k: int|
            0 <= k < n ==> #[trigger] f(k) == ElementValue::Int(z(k)) && z(k) <= range(e).1,
    ensures
        ({
            let m = gathered(Reduction::Minimum, e, n, f);
            &&& m is Int && m->Int_0 <= range(e).1
            &&& forall|k: int| 0 <= k < n ==> m->Int_0 <= #[trigger] z(k)
            &&& m->Int_0 == range(e).1 || exists|k: int| 0 <= k < n && m->Int_0 == #[trigger] z(k)
        }),
    decreases n,
{
    if n == 0 {
        lemma_fold_none(e, f);
    } else {
        let l = (n - 1) as nat;
        lemma_least_whole(e, l, f, z);
        lemma_fold_more(Reduction::Minimum, e, l, f);
        let m = gathered(Reduction::Minimum, e, l, f)->Int_0;
        assert(f(l as int) == ElementValue::Int(z(l as int)));
        lemma_wholes_two(e, m, z(l as int));
        if m <= z(l as int) && m != range(e).1 {
            let k = choose|k: int| 0 <= k < l && m == #[trigger] z(k);
            assert(0 <= k < n && m == z(k));
        }
    }
}

/// **The largest of numbers**: none of them is above it, and it is one of them.
pub proof fn lemma_largest_real(
    e: Element,
    n: nat,
    f: spec_fn(int) -> ElementValue,
    g: spec_fn(int) -> real,
)
    requires
        is_float(e) && n >= 1,
        forall|k: int| 0 <= k < n ==> #[trigger] f(k) == ElementValue::Real(g(k)),
    ensures
        ({
            let m = gathered(Reduction::Maximum, e, n, f);
            &&& m is Real
            &&& forall|k: int| 0 <= k < n ==> #[trigger] g(k) <= m->Real_0
            &&& exists|k: int| 0 <= k < n && m->Real_0 == #[trigger] g(k)
        }),
    decreases n,
{
    let l = (n - 1) as nat;
    lemma_fold_more(Reduction::Maximum, e, l, f);
    assert(f(l as int) == ElementValue::Real(g(l as int)));
    if l == 0 {
        lemma_fold_none(e, f);
        lemma_lows(e, ElementValue::Real(g(0)));
        assert(gathered(Reduction::Maximum, e, n, f)->Real_0 == g(0));
    } else {
        lemma_largest_real(e, l, f, g);
        let m = gathered(Reduction::Maximum, e, l, f)->Real_0;
        lemma_reals(BinaryOp::Maximum, e, m, g(l as int));
        let k = choose|k: int| 0 <= k < l && m == #[trigger] g(k);
        assert(gathered(Reduction::Maximum, e, n, f)->Real_0 == g(
            if m >= g(l as int) {
                k
            } else {
                l as int
            },
        ));
    }
}

/// **A sum of numbers, before it is rounded, is their sum over the reals.**
pub proof fn lemma_sum_real(
    e: Element,
    n: nat,
    f: spec_fn(int) -> ElementValue,
    g: spec_fn(int) -> real,
)
    requires
        is_float(e),
        forall|k: int| 0 <= k < n ==> #[trigger] f(k) == ElementValue::Real(g(k)),
    ensures
        gathered(Reduction::Add, e, n, f) == ElementValue::Real(real_sum(n, g)),
    decreases n,
{
    reveal_with_fuel(real_sum, 2);
    if n == 0 {
        lemma_fold_none(e, f);
    } else {
        let m = (n - 1) as nat;
        lemma_sum_real(e, m, f, g);
        lemma_fold_more(Reduction::Add, e, m, f);
        assert(f(n - 1) == ElementValue::Real(g(n - 1)));
        lemma_reals(BinaryOp::Add, e, real_sum(m, g), g(n - 1));
    }
}

/// A reduction over no dimension is its one term.
pub proof fn lemma_over_none(by: Reduction, e: Element, f: spec_fn(Seq<int>) -> ElementValue)
    ensures
        gathered_over(by, e, Seq::<u64>::empty(), f) == f(Seq::empty()),
{
    reveal_with_fuel(gathered_over, 1);
}

/// **A reduction over several dimensions, by its first one.** `row(k)` is the reduction over the
/// others.
pub proof fn lemma_over_more(
    by: Reduction,
    e: Element,
    sizes: Seq<u64>,
    f: spec_fn(Seq<int>) -> ElementValue,
    row: spec_fn(int) -> ElementValue,
)
    requires
        sizes.len() > 0,
        forall|k: int|
            0 <= k < sizes[0] ==> #[trigger] row(k) == gathered_over(
                by,
                e,
                sizes.drop_first(),
                |rest: Seq<int>| f(seq![k] + rest),
            ),
    ensures
        gathered_over(by, e, sizes, f) == gathered(by, e, sizes[0] as nat, row),
{
    let n = sizes[0] as nat;
    // The reduction inside has no name here, so this is said of every function.
    assert forall|g: spec_fn(int) -> ElementValue|
        (forall|k: int| 0 <= k < n ==> g(k) == #[trigger] row(k)) implies #[trigger] gathered(
        by,
        e,
        n,
        g,
    ) == gathered(by, e, n, row) by {
        assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == row(k) by {
            assert(row(k) == row(k));
        }
        lemma_same_fold(by, e, n, g, row);
    }
    reveal_with_fuel(gathered_over, 2);
}

// ---------------------------------------------------------------- Cases
/// **999 is never an element of ui8**, even if an external kernel or a run's open result says so.
/// Its byte would be that of 231.
pub proof fn case_past_its_type(works: bool, worked: ElementValue, guess: int)
    ensures
        pattern(Element::U8, 999) == 231 && pattern(Element::U8, 231) == 231,
        said(Element::U8, ElementValue::Int(999), works, worked, guess) != ElementValue::Int(999),
        is_of_type(Element::U8, said(Element::U8, ElementValue::Int(999), works, worked, guess)),
        said(Element::U8, ElementValue::Int(231), works, worked, guess) == ElementValue::Int(231),
{
    reveal(is_float);
    lemma_said_whole(Element::U8, ElementValue::Int(999), works, worked, guess);
    lemma_said_whole(Element::U8, ElementValue::Int(231), works, worked, guess);
    reveal(is_of_type);
    reveal(in_range);
    reveal(range);
    reveal(patterns);
    reveal(pattern);
    reveal(is_signed);
    reveal(width);
}

/// Bits of a wider float are not an element of the type either.
pub proof fn case_bits_of_another_width(works: bool, worked: ElementValue, guess: int)
    ensures
        said(Element::U16, ElementValue::Held(Element::F32, 1real), works, worked, guess) is Int,
        said(Element::U16, ElementValue::Held(Element::Bf16, 1real), works, worked, guess)
            == ElementValue::Held(Element::Bf16, 1real),
{
    reveal(is_float);
    lemma_said_whole(Element::U16, ElementValue::Held(Element::F32, 1real), works, worked, guess);
    lemma_said_whole(Element::U16, ElementValue::Held(Element::Bf16, 1real), works, worked, guess);
    reveal(is_of_type);
    reveal(width);
}

/// **The named constant `2 sqrt(2 / pi)`** is that of the run's own root and pi. A whole-number
/// type has no such constant.
pub proof fn case_a_named_number(f: Functions)
    ensures
        constant_by(f, Number::TwiceRootOfTwoOverPi, Element::F32) == ElementValue::Real(
            2real * (f.root)(2real / f.pi),
        ),
        constant_by(f, Number::TwiceRootOfTwoOverPi, Element::I32) is Unknown,
        constant_by(f, Number::Whole { minus: false, size: 2 }, Element::I32) == constant(
            Number::Whole { minus: false, size: 2 },
            Element::I32,
        ),
{
    reveal(constant_by);
    reveal(is_float);
}

/// **Its digits are another constant**: with a root of `2 / pi` that is 1, the named constant is 2
/// and the digits 1.5 stay 1.5.
pub proof fn case_its_digits_are_another(f: Functions)
    requires
        (f.root)(2real / f.pi) == 1real,
    ensures
        constant_by(f, Number::TwiceRootOfTwoOverPi, Element::F32) != constant_by(
            f,
            Number::Decimal { minus: false, whole: 1, part: 5, places: 1, low: false, power: 0 },
            Element::F32,
        ),
{
    reveal(constant_by);
    reveal(constant);
    reveal(is_float);
    reveal(signed);
    reveal_with_fuel(ten_to, 2);
    let digits = Number::Decimal {
        minus: false,
        whole: 1,
        part: 5,
        places: 1,
        low: false,
        power: 0,
    };
    assert(ten_to(1) == 10real && ten_to(0) == 1real);
    let x = 1real + 5real / ten_to(1);
    assert(x == 1.5real);
    assert(x * ten_to(0) == 1.5real);
    assert(constant_by(f, digits, Element::F32) == ElementValue::Real(x * ten_to(0)));
    assert(constant_by(f, Number::TwiceRootOfTwoOverPi, Element::F32) == ElementValue::Real(
        2real * (f.root)(2real / f.pi),
    ));
}

} // verus!
