//! **What the text makes of a kept row's bytes** (`emit/blocks/codes.rs`): in the bytes of a place
//! stand its codes and then a power of two for each group of them, and its turned numbers are the
//! bits of 16-bit floats in an array of their own. Number `e` of the place is the code's number
//! times `2^(power byte - 127)`, and behind the codes the turned number.
//!
//! Everything is said of one run, chip and place by itself: a place that nobody reads may have any
//! bytes, and spoils no other place. A byte that is not known gives nothing, so no launch is asked
//! for anything here.
#[cfg(verus_keep_ghost)]
use crate::builder::{lengths_left, sliced_from, ModuleBuilder};
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    experts::gate::lemma_down,
    fronts::sums::deep,
    indices::{lemma_along, lemma_folded_sum, lemma_length_of_line, lemma_two},
    norm::lemma_one_line_left,
    rows::{cell, typed_as},
};
#[cfg(verus_keep_ghost)]
use coral_math::{
    field::pow2_real,
    field_order::lemma_shifted,
    index::{lemma_real_mul_assoc, lemma_real_mul_comm, lemma_split_digits},
    sum::{lemma_sum_range_first, lemma_sum_range_split, lemma_sum_range_zero, sum_range},
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_multiples_vanish, lemma_div_nonincreasing, lemma_fundamental_div_mod,
        lemma_multiply_divide_lt,
    },
    power2::{lemma2_to64, lemma_pow2_adds, lemma_pow2_pos, lemma_pow2_strictly_increases, pow2},
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The words
/// The element is a byte, as a whole number.
pub(crate) open spec fn is_byte(n: HloNum) -> bool {
    n is Int && 0 <= n->Int_0 <= 255
}

/// The element is a byte that stands for a power of two: any but 255.
pub(crate) open spec fn is_power(n: HloNum) -> bool {
    n is Int && 0 <= n->Int_0 < 255
}

/// The number of the code byte `x` whose group has the power byte `s`: the code, read as the chip's
/// own 8-bit float, times `2^(s - 127)`. **Byte 255 is no power of two**, as the contract's format
/// of the scales has it.
pub(crate) open spec fn coded_number(w: RunStart, x: HloNum, s: HloNum) -> HloNum {
    match (rebitten(w.decode, x, Element::U8, Element::F8E4M3Fn), s) {
        (HloNum::Real(r), HloNum::Int(n)) => if 0 <= n < 255 {
            HloNum::Real(r * pow2_real(n - 127))
        } else {
            HloNum::Unknown
        },
        _ => HloNum::Unknown,
    }
}

/// How the kept rows lie: `many` lists of `places` rows, `wide` bytes a row, of which the first
/// `codes` are codes, `group` of them to a power of two.
pub ghost struct KeptSizes {
    /// The lists.
    pub many: u64,
    /// The rows of each.
    pub places: u64,
    /// The bytes of a row, and its numbers.
    pub wide: u64,
    /// The codes, the first of both.
    pub codes: u64,
    /// The codes of a group.
    pub group: u64,
}

impl KeptSizes {
    /// The groups, and their powers of two behind the codes.
    pub(crate) open spec fn groups(self) -> int {
        self.codes as int / self.group as int
    }

    /// The sizes that the text asks for.
    pub(crate) open spec fn right(self) -> bool {
        &&& 0 < self.group <= 0x7fff_ffff && self.codes <= self.wide <= 0x7fff_ffff
        &&& self.codes as int % self.group as int == 0
        &&& self.codes + self.groups() <= self.wide
        &&& self.many * self.places <= u64::MAX
    }
}

/// Number `e` of a place with these `bytes` and these bits of `turned` numbers.
pub(crate) open spec fn kept_number(
    w: RunStart,
    (bytes, turned): (spec_fn(int) -> HloNum, spec_fn(int) -> HloNum),
    z: KeptSizes,
    e: int,
) -> HloNum {
    if e < z.codes {
        coded_number(w, bytes(e), bytes(z.codes + e / z.group as int))
    } else {
        rebitten(w.decode, turned(e - z.codes), Element::U16, Element::Bf16)
    }
}

/// What an array of three dimensions has at place `k` of list `g`.
pub(crate) open spec fn at_place(m: HloMeaning, w: RunStart, c: int, g: int, k: int) -> spec_fn(
    int,
) -> HloNum {
    |x: int| deep(m(w), c, g, k, x)
}

// ---------------------------------------------------------------- Powers of two
/// `2^(a + b)` is `2^a` times `2^b`.
pub(crate) proof fn lemma_powers_multiply(a: int, b: int)
    ensures
        pow2_real(a) * pow2_real(b) == pow2_real(a + b),
{
    let (x, y, z) = (pow2_real(a), pow2_real(b), pow2_real(a + b));
    if b >= 0 {
        lemma_shifted(a, b as nat);
        lemma_real_mul_comm(x, y);
    } else {
        // Both sides 2^-b times.
        let up = pow2((-b) as nat) as real;
        lemma_shifted(a + b, (-b) as nat);
        lemma_shifted(b, (-b) as nat);
        lemma2_to64();
        assert(a + b + (-b) == a && b + (-b) == 0);
        assert(x == up * z && up * y == 1real);
        lemma_real_mul_comm(up, z);
        lemma_real_mul_assoc(z, up, y);
        assert(x * y == (z * up) * y);
        assert(z * (up * y) == z * 1real) by {
            assert(up * y == 1real);
        }
        assert(z * 1real == z);
    }
}

/// A power of two shifted down.
proof fn lemma_halved(a: nat, l: nat)
    requires
        l <= a,
    ensures
        pow2(a) as int / pow2((a - l) as nat) as int == pow2(l),
        pow2(l) <= pow2(a),
{
    lemma_pow2_adds((a - l) as nat, l);
    lemma_pow2_pos((a - l) as nat);
    lemma_div_multiples_vanish(pow2(l) as int, pow2((a - l) as nat) as int);
    if l < a {
        lemma_pow2_strictly_increases(l, a);
    }
}

/// A whole number shifted down.
proof fn lemma_shifted_down(a: int, b: int, q: int)
    requires
        0 <= a < 0x1_0000_0000 && 0 <= b < 32,
        a / (pow2(b as nat) as int) == q,
    ensures
        two(BinaryOperation::ShiftRightLogical, Element::U32, HloNum::Int(a), HloNum::Int(b))
            == HloNum::Int(q),
{
    reveal(two);
    reveal(two_integers);
    lemma_pow2_pos(b as nat);
    lemma_div_nonincreasing(a, pow2(b as nat) as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(a, pow2(b as nat) as int);
    assert(pattern(Element::U32, a) == a && pattern(Element::U32, b) == b);
}

/// The lowest five bits of a byte.
proof fn lemma_lowest_bits(n: int)
    requires
        0 <= n <= 255,
    ensures
        two(BinaryOperation::And, Element::U32, HloNum::Int(n), HloNum::Int(31)) == HloNum::Int(
            n % 32,
        ),
{
    reveal(two);
    reveal(two_integers);
    let m = n as u64;
    assert(m & 31u64 == m % 32u64) by (bit_vector);
    assert(pattern(Element::U32, n) == n && pattern(Element::U32, 31) == 31);
    assert((m % 32u64) as int == n % 32);
}

/// The differences and the product on the way.
proof fn lemma_small_steps(l: int, h: int)
    requires
        0 <= l < 32 && 0 <= h < 8,
    ensures
        ({
            let u = Element::U32;
            &&& two(BinaryOperation::Subtract, u, HloNum::Int(31), HloNum::Int(l)) == HloNum::Int(
                31 - l,
            )
            &&& two(BinaryOperation::Multiply, u, HloNum::Int(h), HloNum::Int(4)) == HloNum::Int(
                4 * h,
            )
            &&& two(BinaryOperation::Subtract, u, HloNum::Int(28), HloNum::Int(4 * h))
                == HloNum::Int(28 - 4 * h)
        }),
{
    reveal(two);
    reveal(two_integers);
}

/// The whole numbers on the way to a power of two, of the byte `n`.
proof fn lemma_power_numbers(n: int)
    requires
        0 <= n <= 255,
    ensures
        ({
            let (u, l, h) = (Element::U32, n % 32, n / 32);
            &&& two(BinaryOperation::And, u, HloNum::Int(n), HloNum::Int(31)) == HloNum::Int(l)
            &&& two(BinaryOperation::Subtract, u, HloNum::Int(31), HloNum::Int(l)) == HloNum::Int(
                31 - l,
            )
            &&& two(
                BinaryOperation::ShiftRightLogical,
                u,
                HloNum::Int(0x8000_0000),
                HloNum::Int(31 - l),
            ) == HloNum::Int(pow2(l as nat) as int)
            &&& two(BinaryOperation::ShiftRightLogical, u, HloNum::Int(n), HloNum::Int(5))
                == HloNum::Int(h)
            &&& two(BinaryOperation::Multiply, u, HloNum::Int(h), HloNum::Int(4)) == HloNum::Int(
                4 * h,
            )
            &&& two(BinaryOperation::Subtract, u, HloNum::Int(28), HloNum::Int(4 * h))
                == HloNum::Int(28 - 4 * h)
            &&& two(
                BinaryOperation::ShiftRightLogical,
                u,
                HloNum::Int(0x1000_0000),
                HloNum::Int(28 - 4 * h),
            ) == HloNum::Int(pow2((4 * h) as nat) as int)
        }),
{
    let (l, h) = (n % 32, n / 32);
    lemma2_to64();
    lemma_lowest_bits(n);
    lemma_halved(31, l as nat);
    lemma_halved(28, (4 * h) as nat);
    assert((31 - l) as nat == (31 - l as nat) as nat);
    assert((28 - 4 * h) as nat == (28 - (4 * h) as nat) as nat);
    lemma_shifted_down(0x8000_0000, 31 - l, pow2(l as nat) as int);
    lemma_shifted_down(0x1000_0000, 28 - 4 * h, pow2((4 * h) as nat) as int);
    assert(pow2(5) == 32);
    lemma_shifted_down(n, 5, h);
    lemma_small_steps(l, h);
}

/// And the real ones: `2^(l + 1)` times the eighth power of `2^(4 h - 16)`, in two halves.
proof fn lemma_power_reals(n: int)
    requires
        0 <= n <= 255,
    ensures
        ({
            let (l, h) = (n % 32, n / 32);
            let low = (pow2(l as nat) as int) as real * 2real;
            let high = (pow2((4 * h) as nat) as int) as real * (1real / 65536real);
            let half = (high * high) * (high * high);
            (low * half) * half == pow2_real(n - 127)
        }),
{
    let (l, h) = (n % 32, n / 32);
    lemma2_to64();
    lemma_powers_multiply(l, 1);
    lemma_powers_multiply(4 * h, -16);
    lemma_powers_multiply(4 * h - 16, 4 * h - 16);
    lemma_powers_multiply(8 * h - 32, 8 * h - 32);
    lemma_powers_multiply(l + 1, 16 * h - 64);
    lemma_powers_multiply(l + 1 + 16 * h - 64, 16 * h - 64);
    assert(pow2_real(1) == 2real);
    assert(pow2_real(-16) == 1real / 65536real);
    assert(l + 1 + 16 * h - 64 + 16 * h - 64 == n - 127);
}

/// The calls of `whole_powers` for `2^l`, where `n` is `32 h + l`.
pub(crate) open spec fn low_by(n: HloMeaning, shape: Seq<u64>) -> HloMeaning {
    let u = Ty { element: Element::U32, shape };
    means::binary(
        BinaryOperation::ShiftRightLogical,
        means::constant(Number::Int(0x8000_0000), u),
        means::binary(
            BinaryOperation::Subtract,
            means::constant(Number::Int(31), u),
            means::binary(BinaryOperation::And, n, means::constant(Number::Int(31), u), u),
            u,
        ),
        u,
    )
}

/// And those for `2^(4 h)`.
pub(crate) open spec fn high_by(n: HloMeaning, shape: Seq<u64>) -> HloMeaning {
    let u = Ty { element: Element::U32, shape };
    let fours = means::binary(
        BinaryOperation::Multiply,
        means::binary(BinaryOperation::ShiftRightLogical, n, means::constant(Number::Int(5), u), u),
        means::constant(Number::Int(4), u),
        u,
    );
    means::binary(
        BinaryOperation::ShiftRightLogical,
        means::constant(Number::Int(0x1000_0000), u),
        means::binary(BinaryOperation::Subtract, means::constant(Number::Int(28), u), fours, u),
        u,
    )
}

/// **The calls of `powers_of`**, of the bytes `x`.
pub(crate) open spec fn powers_by(x: HloMeaning, shape: Seq<u64>) -> HloMeaning {
    let (u, f) = (Ty { element: Element::U32, shape }, Ty { element: Element::Bf16, shape });
    let n = means::convert(x, u);
    let (low, high) = (low_by(n, shape), high_by(n, shape));
    let low = means::binary(
        BinaryOperation::Multiply,
        means::convert(low, f),
        means::constant(Number::Int(2), f),
        f,
    );
    let high = means::binary(
        BinaryOperation::Multiply,
        means::convert(high, f),
        means::constant(Number::Ratio(1, 0x1_0000), f),
        f,
    );
    let twice = means::binary(BinaryOperation::Multiply, high, high, f);
    let half = means::binary(BinaryOperation::Multiply, twice, twice, f);
    means::binary(
        BinaryOperation::Multiply,
        means::binary(BinaryOperation::Multiply, low, half, f),
        half,
        f,
    )
}

/// `out` is `2^(n - 127)` wherever `x` is a byte `n` below 255. **Of 255 nothing is said**: over
/// exact numbers 0 times `2^128` is 0, on a chip it is none, for no format here has `2^128`. So the
/// byte has to be taken out before the powers are multiplied; behind the product it is too late.
#[verifier::opaque]
pub(crate) open spec fn are_powers(out: HloMeaning, x: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact && is_power((x(w).at)(c, i)) ==> #[trigger] (out(w).at)(c, i) == HloNum::Real(
            pow2_real((x(w).at)(c, i)->Int_0 - 127),
        )
}

/// An operation at one place.
proof fn lemma_binary_at(
    op: BinaryOperation,
    (x, y): (HloMeaning, HloMeaning),
    to: Ty,
    w: RunStart,
    (c, i): (int, HloIndex),
)
    requires
        w.exact,
    ensures
        (means::binary(op, x, y, to)(w).at)(c, i) == two(
            op,
            to.element,
            (x(w).at)(c, i),
            (y(w).at)(c, i),
        ),
{
}

/// A whole number that a constant is, at one place.
proof fn lemma_constant_at(k: i64, to: Ty, w: RunStart, (c, i): (int, HloIndex))
    requires
        w.exact,
    ensures
        to.element is U32 && 0 <= k <= 0xffff_ffff ==> (means::constant(Number::Int(k), to)(w).at)(
            c,
            i,
        ) == HloNum::Int(k as int),
        to.element is Bf16 ==> (means::constant(Number::Int(k), to)(w).at)(c, i) == HloNum::Real(
            k as real,
        ),
{
    reveal(number);
}

/// **The calls of `powers_of` give the powers.**
pub(crate) proof fn lemma_powers(x: HloMeaning, shape: Seq<u64>)
    ensures
        are_powers(powers_by(x, shape), x),
{
    let (u, f) = (Ty { element: Element::U32, shape }, Ty { element: Element::Bf16, shape });
    reveal(are_powers);
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.exact && is_power((x(w).at)(c, i)) implies #[trigger] (powers_by(x, shape)(w).at)(c, i)
        == HloNum::Real(pow2_real((x(w).at)(c, i)->Int_0 - 127)) by {
        let n = (x(w).at)(c, i)->Int_0;
        lemma_powers_at(x, shape, w, (c, i), n);
    }
}

/// [`lemma_powers`] at one place.
proof fn lemma_powers_at(
    x: HloMeaning,
    shape: Seq<u64>,
    w: RunStart,
    (c, i): (int, HloIndex),
    n: int,
)
    requires
        w.exact && (x(w).at)(c, i) == HloNum::Int(n) && 0 <= n <= 255,
    ensures
        (powers_by(x, shape)(w).at)(c, i) == HloNum::Real(pow2_real(n - 127)),
{
    use BinaryOperation::*;

    let (u, f) = (Ty { element: Element::U32, shape }, Ty { element: Element::Bf16, shape });
    let (l, h, at) = (n % 32, n / 32, (c, i));
    lemma_power_numbers(n);
    lemma_power_reals(n);
    let whole = |k: i64| means::constant(Number::Int(k), u);
    let nn = means::convert(x, u);
    assert((nn(w).at)(c, i) == HloNum::Int(n)) by {
        reveal(converted);
    }
    lemma_constant_at(31, u, w, at);
    lemma_constant_at(0x8000_0000, u, w, at);
    lemma_constant_at(5, u, w, at);
    lemma_constant_at(4, u, w, at);
    lemma_constant_at(28, u, w, at);
    lemma_constant_at(0x1000_0000, u, w, at);
    lemma_constant_at(2, f, w, at);
    let low = means::binary(And, nn, means::constant(Number::Int(31), u), u);
    lemma_binary_at(And, (nn, means::constant(Number::Int(31), u)), u, w, at);
    let down = means::binary(Subtract, means::constant(Number::Int(31), u), low, u);
    lemma_binary_at(Subtract, (means::constant(Number::Int(31), u), low), u, w, at);
    let ones = means::constant(Number::Int(0x8000_0000), u);
    let low = means::binary(ShiftRightLogical, ones, down, u);
    lemma_binary_at(ShiftRightLogical, (ones, down), u, w, at);
    assert((low(w).at)(c, i) == HloNum::Int(pow2(l as nat) as int));
    let high = means::binary(ShiftRightLogical, nn, means::constant(Number::Int(5), u), u);
    lemma_binary_at(ShiftRightLogical, (nn, means::constant(Number::Int(5), u)), u, w, at);
    let fours = means::binary(Multiply, high, means::constant(Number::Int(4), u), u);
    lemma_binary_at(Multiply, (high, means::constant(Number::Int(4), u)), u, w, at);
    let down = means::binary(Subtract, means::constant(Number::Int(28), u), fours, u);
    lemma_binary_at(Subtract, (means::constant(Number::Int(28), u), fours), u, w, at);
    let ones = means::constant(Number::Int(0x1000_0000), u);
    let high = means::binary(ShiftRightLogical, ones, down, u);
    lemma_binary_at(ShiftRightLogical, (ones, down), u, w, at);
    assert((high(w).at)(c, i) == HloNum::Int(pow2((4 * h) as nat) as int));

    let (a, b) = ((pow2(l as nat) as int) as real, (pow2((4 * h) as nat) as int) as real);
    let (fl, fh) = (means::convert(low, f), means::convert(high, f));
    assert((fl(w).at)(c, i) == HloNum::Real(a) && (fh(w).at)(c, i) == HloNum::Real(b)) by {
        reveal(converted);
    }
    let under = means::constant(Number::Ratio(1, 0x1_0000), f);
    assert((under(w).at)(c, i) == HloNum::Real(1real / 65536real)) by {
        reveal(number);
    }
    reveal(two);
    reveal(two_reals);
    let low = means::binary(Multiply, fl, means::constant(Number::Int(2), f), f);
    lemma_binary_at(Multiply, (fl, means::constant(Number::Int(2), f)), f, w, at);
    let high = means::binary(Multiply, fh, under, f);
    lemma_binary_at(Multiply, (fh, under), f, w, at);
    let t = b * (1real / 65536real);
    assert((low(w).at)(c, i) == HloNum::Real(a * 2real));
    assert((high(w).at)(c, i) == HloNum::Real(t));
    let twice = means::binary(Multiply, high, high, f);
    lemma_binary_at(Multiply, (high, high), f, w, at);
    let half = means::binary(Multiply, twice, twice, f);
    lemma_binary_at(Multiply, (twice, twice), f, w, at);
    let made = means::binary(Multiply, low, half, f);
    lemma_binary_at(Multiply, (low, half), f, w, at);
    lemma_binary_at(Multiply, (made, half), f, w, at);
    assert(powers_by(x, shape) == means::binary(Multiply, made, half, f));
}

// ---------------------------------------------------------------- The codes
/// `out` is the number that each byte of `x` is as the chip's own 8-bit float.
#[verifier::opaque]
pub(crate) open spec fn are_codes(out: HloMeaning, x: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact && rebitten(w.decode, (x(w).at)(c, i), Element::U8, Element::F8E4M3Fn) is Real
            ==> #[trigger] (out(w).at)(c, i) == rebitten(
            w.decode,
            (x(w).at)(c, i),
            Element::U8,
            Element::F8E4M3Fn,
        )
}

/// The cast, and then another format.
pub(crate) proof fn lemma_codes(x: HloMeaning, shape: Seq<u64>)
    requires
        typed_as(x, Ty { element: Element::U8, shape }),
    ensures
        are_codes(
            means::convert(
                means::bits_as(x, Ty { element: Element::F8E4M3Fn, shape }),
                Ty { element: Element::Bf16, shape },
            ),
            x,
        ),
{
    reveal(are_codes);
    reveal(typed_as);
    reveal(converted);
    let code = means::bits_as(x, Ty { element: Element::F8E4M3Fn, shape });
    let out = means::convert(code, Ty { element: Element::Bf16, shape });
    assert forall|w: RunStart, c: int, i: HloIndex|
        w.exact && rebitten(
            w.decode,
            (x(w).at)(c, i),
            Element::U8,
            Element::F8E4M3Fn,
        ) is Real implies #[trigger] (out(w).at)(c, i) == rebitten(
        w.decode,
        (x(w).at)(c, i),
        Element::U8,
        Element::F8E4M3Fn,
    ) by {
        assert(x(w).ty.element is U8);
        assert((code(w).at)(c, i) == rebitten(
            w.decode,
            (x(w).at)(c, i),
            Element::U8,
            Element::F8E4M3Fn,
        ));
    }
}

// ---------------------------------------------------------------- A power for each number
/// The ones and zeros that spread the powers: 1 where number `e` is of group `j`.
pub(crate) open spec fn whose_by((groups, wide): (u64, u64), group: u64) -> HloMeaning {
    let to = Ty { element: Element::I32, shape: seq![groups, wide] };
    let its = means::binary(
        BinaryOperation::Divide,
        means::iota(1, to),
        means::constant(Number::Int(group as i64), to),
        to,
    );
    means::convert(
        means::compare(
            Order::Eq,
            its,
            means::iota(0, to),
            Ty { element: Element::Bool, shape: seq![groups, wide] },
        ),
        Ty { element: Element::Bf16, shape: seq![groups, wide] },
    )
}

/// One of the ones and zeros.
proof fn lemma_whose(
    (groups, wide): (u64, u64),
    group: u64,
    w: RunStart,
    (c, j, e): (int, int, int),
)
    requires
        w.exact && 0 < group <= 0x7fff_ffff && groups <= 0x7fff_ffff && wide <= 0x7fff_ffff,
        0 <= j < groups && 0 <= e < wide,
    ensures
        cell(whose_by((groups, wide), group)(w), c, j, e) == HloNum::Real(
            if e / group as int == j {
                1real
            } else {
                0real
            },
        ),
{
    let to = Ty { element: Element::I32, shape: seq![groups, wide] };
    let i = seq![j, e];
    reveal(converted);
    reveal(number);
    reveal(two);
    reveal(two_integers);
    reveal(compared);
    lemma_div_nonincreasing(e, group as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(e, group as int);
    assert(i[0] == j && i[1] == e);
    assert((means::iota(1, to)(w).at)(c, i) == HloNum::Int(e));
    assert((means::iota(0, to)(w).at)(c, i) == HloNum::Int(j));
    let by = means::constant(Number::Int(group as i64), to);
    assert((by(w).at)(c, i) == HloNum::Int(group as int));
    assert(towards_zero(e, group as int) == e / group as int);
    let its = means::binary(BinaryOperation::Divide, means::iota(1, to), by, to);
    assert((its(w).at)(c, i) == HloNum::Int(e / group as int));
}

/// The products that spread the powers.
pub(crate) open spec fn spread_by(
    power: HloMeaning,
    whose: HloMeaning,
    shape: Seq<u64>,
) -> HloMeaning {
    means::convert(
        means::dot(
            (Seq::empty(), Seq::empty()),
            (seq![1usize], seq![0usize]),
            power,
            whose,
            Ty { element: Element::F32, shape },
        ),
        Ty { element: Element::Bf16, shape },
    )
}

/// The shape of those products.
pub(crate) proof fn lemma_dot_shape(rows: u64, groups: u64, wide: u64)
    ensures
        ({
            let (none, one, other) = (Seq::<usize>::empty(), seq![1usize], seq![0usize]);
            let (x, y) = (seq![rows, groups], seq![groups, wide]);
            lengths(x, none) + lengths_left(x, none + one) + lengths_left(y, none + other) == seq![
                rows,
                wide,
            ]
        }),
{
    let (none, one, other) = (Seq::<usize>::empty(), seq![1usize], seq![0usize]);
    let (x, y) = (seq![rows, groups], seq![groups, wide]);
    lemma_one_line_left(rows, groups);
    assert(none + one =~= one && none + other =~= other);
    reveal_with_fuel(left_of, 3);
    assert(other[0] == 0usize);
    assert(other.contains(0usize) && !other.contains(1usize));
    assert(left_of(1, other) =~= Seq::<int>::empty());
    assert(left_of(2, other) =~= seq![1int]);
    assert(lengths_left(y, other) =~= seq![wide]);
    assert(lengths(x, none) =~= Seq::<u64>::empty());
    assert(lengths(x, none) + seq![rows] + seq![wide] =~= seq![rows, wide]);
}

/// The one term of a sum that is not zero is the sum.
proof fn lemma_one_term(f: spec_fn(int) -> real, q: int, n: int)
    requires
        0 <= q < n,
        forall|j: int| 0 <= j < n && j != q ==> #[trigger] f(j) == 0real,
    ensures
        sum_range(f, 0, n) == f(q),
{
    lemma_sum_range_split(f, 0, q, n);
    lemma_sum_range_first(f, q, n);
    lemma_sum_range_zero(f, 0, q);
    lemma_sum_range_zero(f, q + 1, n);
}

/// **A row's powers spread over its numbers**: number `e` of row `a` gets the power of its group,
/// if each power of the row is known.
proof fn lemma_spread(
    (power, whose): (HloMeaning, HloMeaning),
    (rows, groups, wide): (u64, u64, u64),
    group: u64,
    w: RunStart,
    (c, a, e): (int, int, int),
    p: spec_fn(int) -> real,
)
    requires
        w.exact && whose == whose_by((groups, wide), group),
        0 < group <= 0x7fff_ffff && groups <= 0x7fff_ffff && wide <= 0x7fff_ffff,
        power(w).ty.shape == seq![rows, groups],
        0 <= e < wide && (e / group as int) < groups,
        forall|j: int| 0 <= j < groups ==> #[trigger] cell(power(w), c, a, j) == HloNum::Real(p(j)),
    ensures
        cell(spread_by(power, whose, seq![rows, wide])(w), c, a, e) == HloNum::Real(
            p(e / group as int),
        ),
{
    let q = e / group as int;
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(e, group as int);
    let (vx, vy) = (power(w), whose(w));
    let ix = seq![a, e];
    let none = Seq::<usize>::empty();
    let (dx, dy) = (none + seq![1usize], none + seq![0usize]);
    let sizes = lengths(vx.ty.shape, seq![1usize]);
    let (rx, ry) = (vx.ty.shape.len(), vy.ty.shape.len());
    let n = none.len() as int;
    let left = n + left_of(rx, dx).len();
    let g = |k: int|
        two(
            BinaryOperation::Multiply,
            Element::F32,
            (vx.at)(c, woven(rx, dx, ix.take(n) + unflat(sizes, k), ix.subrange(n, left))),
            (vy.at)(c, woven(ry, dy, ix.take(n) + unflat(sizes, k), ix.skip(left))),
        );
    let f = |k: int|
        if k == q {
            p(k)
        } else {
            0real
        };
    assert(vy.ty.shape == seq![groups, wide]);
    assert(dx =~= seq![1usize] && dy =~= seq![0usize]);
    lemma_length_of_line(rows, groups);
    assert(sizes == seq![groups]);
    assert(left == 1) by {
        lemma_one_line_left(rows, groups);
        assert(lengths_left(vx.ty.shape, dx).len() == 1);
    }
    assert(ix.subrange(n, left) =~= seq![a] && ix.skip(left) =~= seq![e]);
    assert forall|k: int| 0 <= k < groups implies #[trigger] g(k) == HloNum::Real(f(k)) by {
        assert(ix.take(n) + unflat(sizes, k) =~= unflat(seq![groups], k));
        lemma_along(groups, k, a);
        lemma_down(groups, k, e);
        lemma_whose((groups, wide), group, w, (c, k, e));
        assert(cell(vx, c, a, k) == HloNum::Real(p(k)));
        assert(p(k) * 1real == p(k) && p(k) * 0real == 0real);
        reveal(two);
        reveal(two_reals);
    }
    lemma_folded_sum(Element::F32, g, f, groups as int);
    lemma_one_term(f, q, groups as int);
    reveal(dot);
    reveal(converted);
}

/// The power bytes of row `a` are whole numbers, each of a byte.
pub(crate) open spec fn powers_known(v: HloValue, c: int, a: int, z: KeptSizes) -> bool {
    forall|x: int| z.codes <= x < z.codes + z.groups() ==> is_byte(#[trigger] cell(v, c, a, x))
}

/// The bytes that stand for powers of two in the rows.
pub(crate) open spec fn power_bytes(
    row: HloMeaning,
    (rows, codes, groups): (u64, u64, u64),
) -> HloMeaning {
    means::slice(
        sliced_from(2, 1, codes),
        row,
        Ty { element: Element::U8, shape: seq![rows, groups] },
    )
}

/// The byte `n`, or the one of 1 where it is of no power.
pub(crate) open spec fn there(n: int) -> int {
    if n == 255 {
        127
    } else {
        n
    }
}

/// The calls of `powers_there`.
pub(crate) open spec fn there_by(x: HloMeaning, shape: Seq<u64>) -> HloMeaning {
    let to = Ty { element: Element::U8, shape };
    means::select(
        means::compare(
            Order::Eq,
            x,
            means::constant(Number::Int(255), to),
            Ty { element: Element::Bool, shape },
        ),
        means::constant(Number::Int(127), to),
        x,
        to,
    )
}

/// `out` is the bytes `x`, with the one of 1 for that of no power.
#[verifier::opaque]
pub(crate) open spec fn are_there(out: HloMeaning, x: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        is_byte((x(w).at)(c, i)) ==> #[trigger] (out(w).at)(c, i) == HloNum::Int(
            there((x(w).at)(c, i)->Int_0),
        )
}

/// **The calls of `powers_there` put that byte.**
pub(crate) proof fn lemma_there(x: HloMeaning, shape: Seq<u64>)
    ensures
        are_there(there_by(x, shape), x),
{
    let to = Ty { element: Element::U8, shape };
    let out = there_by(x, shape);
    reveal(are_there);
    assert forall|w: RunStart, c: int, i: HloIndex| is_byte((x(w).at)(c, i)) implies #[trigger] (
    out(w).at)(c, i) == HloNum::Int(there((x(w).at)(c, i)->Int_0)) by {
        reveal(number);
        reveal(compared);
        reveal(select);
        assert((means::constant(Number::Int(255), to)(w).at)(c, i) == HloNum::Int(255));
        assert((means::constant(Number::Int(127), to)(w).at)(c, i) == HloNum::Int(127));
    }
}

/// One of the `groups` power bytes of row `a` is 255.
pub(crate) open spec fn row_has_none(
    v: HloValue,
    c: int,
    a: int,
    (codes, groups): (int, int),
) -> bool {
    exists|x: int| codes <= x < codes + groups && #[trigger] cell(v, c, a, x) == HloNum::Int(255)
}

/// The calls of `is_sick`.
pub(crate) open spec fn none_by(
    row: HloMeaning,
    (rows, codes, groups): (u64, u64, u64),
) -> HloMeaning {
    means::reduce(
        Fold::Maximum,
        seq![1usize],
        means::compare(
            Order::Eq,
            power_bytes(row, (rows, codes, groups)),
            means::constant(
                Number::Int(255),
                Ty { element: Element::U8, shape: seq![rows, groups] },
            ),
            Ty { element: Element::Bool, shape: seq![rows, groups] },
        ),
        Ty { element: Element::Bool, shape: seq![rows] },
    )
}

/// `out` says of each row whether one of its power bytes is 255, where they are known.
#[verifier::opaque]
pub(crate) open spec fn tells_none(
    out: HloMeaning,
    row: HloMeaning,
    (rows, codes, groups): (u64, u64, u64),
) -> bool {
    forall|w: RunStart, c: int, a: int|
        0 <= a < rows && (forall|x: int|
            codes <= x < codes + groups ==> is_byte(#[trigger] cell(row(w), c, a, x)))
            ==> #[trigger] (out(w).at)(c, seq![a]) == truth(
            row_has_none(row(w), c, a, (codes as int, groups as int)),
        )
}

/// The largest of truths is whether there is one.
proof fn lemma_any(g: spec_fn(int) -> HloNum, p: spec_fn(int) -> bool, n: int)
    requires
        0 <= n,
        forall|k: int| 0 <= k < n ==> #[trigger] g(k) == truth(p(k)),
    ensures
        folded(Fold::Maximum, Element::Bool, g, n) == truth(
            exists|k: int| 0 <= k < n && #[trigger] p(k),
        ),
    decreases n,
{
    reveal(neutral);
    if n > 0 {
        assert(g(n - 1) == truth(p(n - 1)));
        if n > 1 {
            lemma_any(g, p, n - 1);
            reveal(two);
            reveal(two_integers);
            if exists|k: int| 0 <= k < n - 1 && #[trigger] p(k) {
                let k = choose|k: int| 0 <= k < n - 1 && #[trigger] p(k);
                assert(0 <= k < n && p(k));
            }
        }
        if p(n - 1) {
            assert(0 <= n - 1 < n && p(n - 1));
        }
    }
}

/// The dimension of the rows is left.
pub(crate) proof fn lemma_row_left(rows: u64, groups: u64)
    ensures
        lengths_left(seq![rows, groups], seq![1usize]) == seq![rows],
{
    lemma_one_line_left(rows, groups);
}

/// **The calls of `is_sick` say it.**
pub(crate) proof fn lemma_tells_none(row: HloMeaning, (rows, codes, groups): (u64, u64, u64))
    requires
        codes + groups <= u64::MAX,
    ensures
        tells_none(none_by(row, (rows, codes, groups)), row, (rows, codes, groups)),
{
    let of = (rows, codes, groups);
    let out = none_by(row, of);
    let ty = Ty { element: Element::U8, shape: seq![rows, groups] };
    let each = means::compare(
        Order::Eq,
        power_bytes(row, of),
        means::constant(Number::Int(255), ty),
        Ty { element: Element::Bool, shape: seq![rows, groups] },
    );
    reveal(tells_none);
    assert forall|w: RunStart, c: int, a: int|
        0 <= a < rows && (forall|x: int|
            codes <= x < codes + groups ==> is_byte(
                #[trigger] cell(row(w), c, a, x),
            )) implies #[trigger] (out(w).at)(c, seq![a]) == truth(
        row_has_none(row(w), c, a, (codes as int, groups as int)),
    ) by {
        let v = each(w);
        let dims = seq![1usize];
        let sizes = lengths(v.ty.shape, dims);
        let g = |k: int| (v.at)(c, woven(v.ty.shape.len(), dims, unflat(sizes, k), seq![a]));
        let p = |k: int| cell(row(w), c, a, codes + k) == HloNum::Int(255);
        lemma_length_of_line(rows, groups);
        assert forall|k: int| 0 <= k < groups implies #[trigger] g(k) == truth(p(k)) by {
            lemma_along(groups, k, a);
            lemma_cut_row(row, (codes, Element::U8), seq![rows, groups], w, (c, a, k));
            assert(is_byte(cell(row(w), c, a, codes + k)));
            reveal(number);
            reveal(compared);
            assert((means::constant(Number::Int(255), ty)(w).at)(c, seq![a, k]) == HloNum::Int(
                255,
            ));
        }
        lemma_any(g, p, groups as int);
        reveal(reduce);
        assert((out(w).at)(c, seq![a]) == folded(Fold::Maximum, Element::Bool, g, groups as int));
        if row_has_none(row(w), c, a, (codes as int, groups as int)) {
            let x = choose|x: int|
                codes <= x < codes + groups && #[trigger] cell(row(w), c, a, x) == HloNum::Int(255);
            assert(p(x - codes));
        }
        if exists|k: int| 0 <= k < groups && #[trigger] p(k) {
            let k = choose|k: int| 0 <= k < groups && #[trigger] p(k);
            assert(cell(row(w), c, a, codes + k) == HloNum::Int(255));
        }
    }
}

/// `out` has for each number of a row the power of its group, where the row's power bytes are
/// known. Where its own byte is of no power nothing is said.
#[verifier::opaque]
pub(crate) open spec fn are_scales(out: HloMeaning, row: HloMeaning, z: KeptSizes) -> bool {
    forall|w: RunStart, c: int, a: int, e: int|
        w.exact && 0 <= a < z.many * z.places && 0 <= e < z.codes && powers_known(row(w), c, a, z)
            && cell(row(w), c, a, z.codes + e / z.group as int) != HloNum::Int(255)
            ==> #[trigger] cell(out(w), c, a, e) == HloNum::Real(
            pow2_real(cell(row(w), c, a, z.codes + e / z.group as int)->Int_0 - 127),
        )
}

/// A number's group is one of the row's.
pub(crate) proof fn lemma_its_group(z: KeptSizes, e: int)
    requires
        z.right() && 0 <= e < z.codes,
    ensures
        0 <= (e / z.group as int) < z.groups(),
{
    lemma_fundamental_div_mod(z.codes as int, z.group as int);
    lemma_multiply_divide_lt(e, z.group as int, z.groups());
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(e, z.group as int);
}

/// The element of a slice of a row's numbers.
pub(crate) proof fn lemma_cut_row(
    x: HloMeaning,
    (from, element): (u64, Element),
    shape: Seq<u64>,
    w: RunStart,
    (c, a, e): (int, int, int),
)
    requires
        w.exact || !crate::ir::float_format(element),
    ensures
        cell(means::slice(sliced_from(2, 1, from), x, Ty { element, shape })(w), c, a, e) == cell(
            x(w),
            c,
            a,
            from + e,
        ),
{
    let i = seq![a, e];
    let first = sliced_from(2, 1, from);
    assert(Seq::new(i.len(), |d: int| i[d] + first[d]) =~= seq![a, from + e]);
}

/// **The calls of `scales_of`**, where the powers were made of the bytes `there`, and these of the
/// row's power bytes.
pub(crate) proof fn lemma_scales(
    (row, there_bytes, power): (HloMeaning, HloMeaning, HloMeaning),
    z: KeptSizes,
    rows: u64,
)
    requires
        z.right() && rows == z.many * z.places,
        typed_as(power, Ty { element: Element::Bf16, shape: seq![rows, z.groups() as u64] }),
        are_powers(power, there_bytes),
        are_there(there_bytes, power_bytes(row, (rows, z.codes, z.groups() as u64))),
    ensures
        are_scales(
            spread_by(power, whose_by((z.groups() as u64, z.wide), z.group), seq![rows, z.wide]),
            row,
            z,
        ),
{
    let groups = z.groups() as u64;
    let whose = whose_by((groups, z.wide), z.group);
    let out = spread_by(power, whose, seq![rows, z.wide]);
    let bytes = power_bytes(row, (rows, z.codes, groups));
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(z.codes as int, z.group as int);
    reveal(are_scales);
    assert forall|w: RunStart, c: int, a: int, e: int|
        w.exact && 0 <= a < z.many * z.places && 0 <= e < z.codes && powers_known(row(w), c, a, z)
            && cell(row(w), c, a, z.codes + e / z.group as int) != HloNum::Int(
            255,
        ) implies #[trigger] cell(out(w), c, a, e) == HloNum::Real(
        pow2_real(cell(row(w), c, a, z.codes + e / z.group as int)->Int_0 - 127),
    ) by {
        lemma_its_group(z, e);
        let p = |j: int| pow2_real(there(cell(row(w), c, a, z.codes + j)->Int_0) - 127);
        assert forall|j: int| 0 <= j < groups implies #[trigger] cell(power(w), c, a, j)
            == HloNum::Real(p(j)) by {
            let i = seq![a, j];
            lemma_cut_row(row, (z.codes, Element::U8), seq![rows, groups], w, (c, a, j));
            assert(is_byte(cell(row(w), c, a, z.codes + j)));
            assert((bytes(w).at)(c, i) == cell(row(w), c, a, z.codes + j));
            reveal(are_there);
            assert((there_bytes(w).at)(c, i) == HloNum::Int(
                there(cell(row(w), c, a, z.codes + j)->Int_0),
            ));
            assert(is_power((there_bytes(w).at)(c, i)));
            reveal(are_powers);
            assert((power(w).at)(c, i) == HloNum::Real(p(j)));
        }
        reveal(typed_as);
        lemma_spread((power, whose), (rows, groups, z.wide), z.group, w, (c, a, e), p);
        assert(is_byte(cell(row(w), c, a, z.codes + e / z.group as int)));
    }
}

// ---------------------------------------------------------------- Rows of all lists
/// Place `k` of list `g` is row `g * places + k` of one list, and back.
pub(crate) proof fn lemma_one_list(
    (many, places, wide): (u64, u64, u64),
    rows: u64,
    (g, k, x): (int, int, int),
)
    requires
        rows == many * places,
        0 <= g < many && 0 <= k < places && 0 <= x < wide,
    ensures
        0 <= g * places + k < rows,
        unflat(seq![many, places, wide], flat(seq![rows, wide], seq![g * places + k, x])) == seq![
            g,
            k,
            x,
        ],
        unflat(seq![rows, wide], flat(seq![many, places, wide], seq![g, k, x])) == seq![
            g * places + k,
            x,
        ],
{
    let a = g * places + k;
    lemma_two(many, places, g, k);
    lemma_two(rows, wide, a, x);
    lemma_split_digits(a as nat, x as nat, wide as nat);
    let s = seq![many, places, wide];
    reveal_with_fuel(unflat, 2);
    reveal_with_fuel(flat, 2);
    assert(s.drop_last() =~= seq![many, places]);
    assert(seq![g, k, x].drop_last() =~= seq![g, k]);
    assert(seq![g, k].push(x) =~= seq![g, k, x]);
}

// ---------------------------------------------------------------- The rows together
/// A power byte of the place is 255: what was kept there was no number.
pub(crate) open spec fn has_none(bytes: spec_fn(int) -> HloNum, z: KeptSizes) -> bool {
    exists|x: int| z.codes <= x < z.codes + z.groups() && #[trigger] bytes(x) == HloNum::Int(255)
}

/// Each power byte of the place is known, as a whole number of a byte.
pub(crate) open spec fn place_known(bytes: spec_fn(int) -> HloNum, z: KeptSizes) -> bool {
    forall|x: int| z.codes <= x < z.codes + z.groups() ==> is_byte(#[trigger] bytes(x))
}

/// What is said of place `k` of list `g`, where its power bytes are known: its mark is known, and
/// says whether one of them is 255; and each of its numbers that is one is the kept one. So the
/// mark of a place whose numbers are all numbers is 0.
pub(crate) open spec fn place_right(
    (keys, marked): (HloMeaning, HloMeaning),
    (coded, turned): (HloMeaning, HloMeaning),
    z: KeptSizes,
    w: RunStart,
    (c, g, k): (int, int, int),
) -> bool {
    let of = (at_place(coded, w, c, g, k), at_place(turned, w, c, g, k));
    place_known(of.0, z) ==> {
        &&& cell(marked(w), c, g, k) == truth(has_none(of.0, z))
        &&& w.exact ==> forall|e: int|
            0 <= e < z.wide && kept_number(w, of, z, e) is Real ==> #[trigger] deep(
                keys(w),
                c,
                g,
                k,
                e,
            ) == kept_number(w, of, z, e)
    }
}

/// **What `window_rows` owes**: every place of every list, on every chip and in every run.
#[verifier::opaque]
pub(crate) open spec fn makes_kept_rows(
    out: (HloMeaning, HloMeaning),
    of: (HloMeaning, HloMeaning),
    z: KeptSizes,
) -> bool {
    forall|w: RunStart, c: int, g: int, k: int|
        0 <= g < z.many && 0 <= k < z.places ==> #[trigger] place_right(out, of, z, w, (c, g, k))
}

/// The values behind the powers, in their order.
pub ghost struct KeptValues {
    /// The bytes, as they are given.
    pub coded: HloMeaning,
    /// The bits of the turned numbers, as they are given.
    pub turned: HloMeaning,
    /// The bytes as one list of rows.
    pub row: HloMeaning,
    /// The codes' numbers.
    pub numbers: HloMeaning,
    /// The power of each number.
    pub scales: HloMeaning,
    /// The turned numbers as one list of rows.
    pub lines: HloMeaning,
    /// The numbers, as one list of rows.
    pub all: HloMeaning,
    /// The numbers, as they are given on.
    pub keys: HloMeaning,
}

/// The calls of `joined_of`: the numbers `first` of the codes, and behind them the turned ones.
pub(crate) open spec fn joined_lines(
    (first, lines): (HloMeaning, HloMeaning),
    (rows, codes, wide): (u64, u64, u64),
) -> HloMeaning {
    let to = Ty { element: Element::Bf16, shape: seq![rows, wide] };
    let places = Ty { element: Element::I32, shape: seq![rows, wide] };
    let nothing = means::constant(
        Number::Int(0),
        Ty { element: Element::Bf16, shape: seq![rows, codes] },
    );
    means::select(
        means::compare(
            Order::Lt,
            means::iota(1, places),
            means::constant(Number::Int(codes as i64), places),
            Ty { element: Element::Bool, shape: seq![rows, wide] },
        ),
        first,
        means::concatenate(1, seq![nothing, lines], to),
        to,
    )
}

/// The numbers of the codes and of the turned ones behind them, as one list of rows.
pub(crate) open spec fn joined_by(
    (numbers, scales, lines): (HloMeaning, HloMeaning, HloMeaning),
    (rows, codes, wide): (u64, u64, u64),
) -> HloMeaning {
    let to = Ty { element: Element::Bf16, shape: seq![rows, wide] };
    joined_lines(
        (means::binary(BinaryOperation::Multiply, numbers, scales, to), lines),
        (rows, codes, wide),
    )
}

/// A row's number: of a code the product, of a turned number that number.
proof fn lemma_joined_at(
    of: (HloMeaning, HloMeaning, HloMeaning),
    (rows, codes, wide): (u64, u64, u64),
    w: RunStart,
    (c, a, e): (int, int, int),
)
    requires
        w.exact && codes <= wide <= 0x7fff_ffff && 0 <= e < wide,
        typed_as(of.2, Ty { element: Element::Bf16, shape: seq![rows, (wide - codes) as u64] }),
    ensures
        cell(joined_by(of, (rows, codes, wide))(w), c, a, e) == if e < codes {
            two(
                BinaryOperation::Multiply,
                Element::Bf16,
                cell((of.0)(w), c, a, e),
                cell((of.1)(w), c, a, e),
            )
        } else {
            cell((of.2)(w), c, a, e - codes)
        },
{
    let i = seq![a, e];
    let places = Ty { element: Element::I32, shape: seq![rows, wide] };
    let to = Ty { element: Element::Bf16, shape: seq![rows, wide] };
    let nothing = means::constant(
        Number::Int(0),
        Ty { element: Element::Bf16, shape: seq![rows, codes] },
    );
    reveal(number);
    reveal(converted);
    reveal(compared);
    assert(i[1] == e);
    assert((means::iota(1, places)(w).at)(c, i) == HloNum::Int(e));
    assert((means::constant(Number::Int(codes as i64), places)(w).at)(c, i) == HloNum::Int(
        codes as int,
    ));
    if e >= codes {
        reveal(typed_as);
        let parts = means::all_in(seq![nothing, of.2], w);
        reveal_with_fuel(behind, 3);
        assert(parts.len() == 2 && parts[0] == nothing(w) && parts[1] == (of.2)(w));
        assert(parts[0].ty.shape[1] == codes);
        assert(parts.drop_first()[0] == (of.2)(w));
        assert(i.update(1, e - codes) =~= seq![a, e - codes]);
        assert(behind(parts, 1, c, i) == cell((of.2)(w), c, a, e - codes));
    }
    reveal(select);
}

impl KeptValues {
    /// How each value comes from those before it.
    pub(crate) open spec fn come_so(self, z: KeptSizes, rows: u64) -> bool {
        let behind = (z.wide - z.codes) as u64;
        let whole = seq![z.many, z.places, z.wide];
        let bits = Ty { element: Element::Bf16, shape: seq![z.many, z.places, behind] };
        &&& z.right() && rows == z.many * z.places
        &&& typed_as(self.coded, Ty { element: Element::U8, shape: whole })
        &&& typed_as(
            self.turned,
            Ty { element: Element::U16, shape: seq![z.many, z.places, behind] },
        )
        &&& self.row == means::reshape(
            self.coded,
            Ty { element: Element::U8, shape: seq![rows, z.wide] },
        )
        &&& are_codes(self.numbers, self.row)
        &&& are_scales(self.scales, self.row, z)
        &&& self.lines == means::reshape(
            means::bits_as(self.turned, bits),
            Ty { element: Element::Bf16, shape: seq![rows, behind] },
        )
        &&& self.all == joined_by((self.numbers, self.scales, self.lines), (rows, z.codes, z.wide))
        &&& self.keys == means::reshape(self.all, Ty { element: Element::Bf16, shape: whole })
    }

    /// The bytes of a place stand in its row of the one list.
    pub(crate) proof fn lemma_row(
        self,
        z: KeptSizes,
        rows: u64,
        w: RunStart,
        at: (int, int, int),
        x: int,
    )
        requires
            self.come_so(z, rows),
            0 <= at.1 < z.many && 0 <= at.2 < z.places && 0 <= x < z.wide,
        ensures
            cell((self.row)(w), at.0, at.1 * z.places + at.2, x) == at_place(
                self.coded,
                w,
                at.0,
                at.1,
                at.2,
            )(x),
    {
        reveal(typed_as);
        lemma_one_list((z.many, z.places, z.wide), rows, (at.1, at.2, x));
    }

    /// **The numbers of a place.**
    pub(crate) proof fn lemma_numbers(
        self,
        z: KeptSizes,
        rows: u64,
        w: RunStart,
        (c, g, k): (int, int, int),
        e: int,
    )
        requires
            self.come_so(z, rows),
            w.exact && 0 <= g < z.many && 0 <= k < z.places && 0 <= e < z.wide,
            place_known(at_place(self.coded, w, c, g, k), z),
            kept_number(
                w,
                (at_place(self.coded, w, c, g, k), at_place(self.turned, w, c, g, k)),
                z,
                e,
            ) is Real,
        ensures
            deep((self.keys)(w), c, g, k, e) == kept_number(
                w,
                (at_place(self.coded, w, c, g, k), at_place(self.turned, w, c, g, k)),
                z,
                e,
            ),
    {
        let bytes = at_place(self.coded, w, c, g, k);
        let (a, behind) = (g * z.places + k, (z.wide - z.codes) as u64);
        reveal(typed_as);
        lemma_one_list((z.many, z.places, z.wide), rows, (g, k, e));
        assert((self.all)(w).ty.shape == seq![rows, z.wide]) by {
            reveal(select);
        }
        assert(deep((self.keys)(w), c, g, k, e) == cell((self.all)(w), c, a, e));
        assert((self.lines)(w).ty == (Ty { element: Element::Bf16, shape: seq![rows, behind] }));
        lemma_joined_at(
            (self.numbers, self.scales, self.lines),
            (rows, z.codes, z.wide),
            w,
            (c, a, e),
        );
        if e < z.codes {
            let x = z.codes + e / z.group as int;
            lemma_its_group(z, e);
            self.lemma_row(z, rows, w, (c, g, k), e);
            self.lemma_row(z, rows, w, (c, g, k), x);
            assert(powers_known((self.row)(w), c, a, z)) by {
                assert forall|y: int| z.codes <= y < z.codes + z.groups() implies is_byte(
                    #[trigger] cell((self.row)(w), c, a, y),
                ) by {
                    self.lemma_row(z, rows, w, (c, g, k), y);
                    assert(is_byte(bytes(y)));
                }
            }
            reveal(are_scales);
            reveal(are_codes);
            reveal(two);
            reveal(two_reals);
            assert(cell((self.scales)(w), c, a, e) == HloNum::Real(
                pow2_real(bytes(x)->Int_0 - 127),
            ));
            assert(((self.row)(w).at)(c, seq![a, e]) == bytes(e));
            assert(cell((self.numbers)(w), c, a, e) == rebitten(
                w.decode,
                bytes(e),
                Element::U8,
                Element::F8E4M3Fn,
            ));
        } else {
            lemma_one_list((z.many, z.places, behind), rows, (g, k, e - z.codes));
        }
    }

    /// **Every place of every list is right.**
    pub(crate) proof fn lemma_kept(
        self,
        z: KeptSizes,
        rows: u64,
        (by_row, marked): (HloMeaning, HloMeaning),
    )
        requires
            self.come_so(z, rows),
            typed_as(by_row, Ty { element: Element::Bool, shape: seq![rows] }),
            tells_none(by_row, self.row, (rows, z.codes, z.groups() as u64)),
            marked == means::reshape(
                by_row,
                Ty { element: Element::Bool, shape: seq![z.many, z.places] },
            ),
        ensures
            makes_kept_rows((self.keys, marked), (self.coded, self.turned), z),
    {
        let (out, of) = ((self.keys, marked), (self.coded, self.turned));
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(z.codes as int, z.group as int);
        reveal(makes_kept_rows);
        assert forall|w: RunStart, c: int, g: int, k: int|
            0 <= g < z.many && 0 <= k < z.places implies #[trigger] place_right(
            out,
            of,
            z,
            w,
            (c, g, k),
        ) by {
            let (bytes, bits) = (at_place(of.0, w, c, g, k), at_place(of.1, w, c, g, k));
            if place_known(bytes, z) {
                self.lemma_mark(z, rows, (by_row, marked), w, (c, g, k));
                assert forall|e: int|
                    w.exact && 0 <= e < z.wide && kept_number(
                        w,
                        (bytes, bits),
                        z,
                        e,
                    ) is Real implies #[trigger] deep((self.keys)(w), c, g, k, e) == kept_number(
                    w,
                    (bytes, bits),
                    z,
                    e,
                ) by {
                    self.lemma_numbers(z, rows, w, (c, g, k), e);
                }
            }
        }
    }

    /// The mark of a place.
    proof fn lemma_mark(
        self,
        z: KeptSizes,
        rows: u64,
        (by_row, marked): (HloMeaning, HloMeaning),
        w: RunStart,
        (c, g, k): (int, int, int),
    )
        requires
            self.come_so(z, rows) && 0 <= g < z.many && 0 <= k < z.places,
            typed_as(by_row, Ty { element: Element::Bool, shape: seq![rows] }),
            tells_none(by_row, self.row, (rows, z.codes, z.groups() as u64)),
            marked == means::reshape(
                by_row,
                Ty { element: Element::Bool, shape: seq![z.many, z.places] },
            ),
            place_known(at_place(self.coded, w, c, g, k), z),
        ensures
            cell(marked(w), c, g, k) == truth(has_none(at_place(self.coded, w, c, g, k), z)),
    {
        let bytes = at_place(self.coded, w, c, g, k);
        let (a, groups) = (g * z.places + k, z.groups());
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(z.codes as int, z.group as int);
        lemma_two(z.many, z.places, g, k);
        assert(unflat(seq![rows], a) == seq![a]) by {
            reveal_with_fuel(unflat, 2);
            assert(seq![rows].drop_last() =~= Seq::<u64>::empty());
            vstd::arithmetic::div_mod::lemma_small_mod(a as nat, rows as nat);
            assert(unflat(seq![rows], a) =~= seq![a]);
        }
        assert forall|x: int| z.codes <= x < z.codes + groups implies #[trigger] cell(
            (self.row)(w),
            c,
            a,
            x,
        ) == bytes(x) && is_byte(bytes(x)) by {
            self.lemma_row(z, rows, w, (c, g, k), x);
        }
        reveal(tells_none);
        reveal(typed_as);
        assert(cell(marked(w), c, g, k) == (by_row(w).at)(c, seq![a]));
        let of = (z.codes as int, groups);
        if has_none(bytes, z) {
            let x = choose|x: int|
                z.codes <= x < z.codes + groups && #[trigger] bytes(x) == HloNum::Int(255);
            assert(cell((self.row)(w), c, a, x) == HloNum::Int(255));
        }
        if row_has_none((self.row)(w), c, a, of) {
            let x = choose|x: int|
                z.codes <= x < z.codes + groups && #[trigger] cell((self.row)(w), c, a, x)
                    == HloNum::Int(255);
            assert(bytes(x) == HloNum::Int(255));
        }
    }
}

/// **What `window_rows` gives back**: the numbers of every place and its mark, of the arrays that
/// it was given, with the types that they have.
pub(crate) open spec fn rows_made(
    (was, b): (ModuleBuilder, ModuleBuilder),
    (coded, turned): (Val, Val),
    (codes, group): (u64, u64),
    (keys, marked): (Val, Val),
) -> bool {
    let shape = was.type_of(coded).shape;
    let z = KeptSizes { many: shape[0], places: shape[1], wide: shape[2], codes, group };
    &&& was.has(coded) && was.has(turned) && z.right()
    &&& was.type_of(coded) == (Ty { element: Element::U8, shape: seq![z.many, z.places, z.wide] })
    &&& was.type_of(turned) == (Ty {
        element: Element::U16,
        shape: seq![z.many, z.places, (z.wide - codes) as u64],
    })
    &&& b.has(keys) && b.type_of(keys) == (Ty { element: Element::Bf16, shape })
    &&& b.has(marked) && b.type_of(marked) == (Ty {
        element: Element::Bool,
        shape: seq![z.many, z.places],
    })
    &&& makes_kept_rows((b.m(keys), b.m(marked)), (was.m(coded), was.m(turned)), z)
}

/// **The byte 255 is no number**, whatever the code is.
proof fn lemma_no_number_of_255(w: RunStart, x: HloNum)
    ensures
        !(coded_number(w, x, HloNum::Int(255)) is Real),
{
}

} // verus!
