//! The rounding to an 8-bit float with one power of two for each group of numbers, and
//! its two parts: the numbers of the format, and the powers of two. `coral/quant-mx`,
//! `coral/mx-codes` and `coral/mx-scales` are one function here, [`rounded`].
//!
//! **No conversion between floats rounds here.** The meaning of a program says nothing of how such
//! a conversion rounds, and it knows no number that the bits of a float make. So the text compares
//! with powers of two, multiplies by powers of two, takes the whole part as an integer, and looks
//! at what is left: the nearest number of the format, and of two equally near ones the even one.
//! The reference of V4's step rounds by the same form.
//!
//! **Each product here is exact**, in bf16 as in f32, since one factor is a power of two and the
//! other has no more digits than the input. The ends of the formats:
//! - Below the least normal number, `2^-126`, a chip has 0. Only `r`, a size over the group's
//!   scale, can come there. Such a number is far below half of the format's least one, and its code
//!   is 0 either way.
//! - Two can pass the largest number. One is a bound for the first doublings of a large least
//!   scale: that no finite number passes such a bound is then right. The other is the result
//!   itself: a number within half a step of `2^128` rounds up to `2^128`. **So does the exact
//!   rule**, whose numbers have no end; but neither bf16 nor f32 has that number, and the text
//!   gives an infinity. The two are one for every number of size below `2^127 * (2 - 2^-4)` in 8
//!   bits, and `2^127 * (2 - 2^-2)` in 4.
//!
//! **What is no number** stays one: a NaN gives a NaN, and so does an infinity. The other numbers
//! of its row mean nothing then.
use super::dense::row_value;
use super::OperatorInput;
#[cfg(verus_keep_ghost)]
use super::meanings;
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    means,
    ops::{left_of, lengths},
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    rounding::{groups::*, parts::*, quarters::*, row::*, scales::*, text::*},
    rows::*,
};
use crate::meaning::HloMeaning;
use crate::proofs::rounding::row::RoundingValues;
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_math::{
    field::pow2_real,
    index::{lemma_real_distrib, lemma_real_mul_assoc, lemma_real_mul_comm},
    vector::{lemma_quotient_multiple, lemma_quotient_times},
};
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    mx::QuantMx,
    mx_parts::{MxCodes, MxScales, PartOp},
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way,
};
use vstd::prelude::*;
use BinaryOperation::{Add, Maximum, Multiply, Subtract};

#[cfg(test)]
mod tests;

verus! {

/// What of a rounded row is asked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RoundedPart {
    /// The rounded numbers.
    Numbers,
    /// For each number the one of the format that stands for it: the rounded number over its
    /// group's scale.
    Codes,
    /// Each group's scale.
    Scales,
}

// ---------------------------------------------------------------- Powers of two
/// `2^k`.
fn two_to(k: i64) -> (r: i64)
    requires
        0 <= k <= 48,
    ensures
        r == vstd::arithmetic::power2::pow2(k as nat),
        0 < r <= 0x1_0000_0000_0000,
        k <= 40 ==> r <= 0x100_0000_0000,
        k <= 45 ==> r <= 0x2000_0000_0000,
{
    let mut r: i64 = 1;
    let mut i: i64 = 0;
    proof {
        vstd::arithmetic::power2::lemma2_to64();
        vstd::arithmetic::power2::lemma2_to64_rest();
    }
    while i < k
        invariant
            0 <= i <= k <= 48,
            r == vstd::arithmetic::power2::pow2(i as nat),
            0 < r <= vstd::arithmetic::power2::pow2(k as nat) <= 0x1_0000_0000_0000,
        decreases k - i,
    {
        proof {
            vstd::arithmetic::power2::lemma_pow2_unfold((i + 1) as nat);
            if i + 1 < k {
                vstd::arithmetic::power2::lemma_pow2_strictly_increases((i + 1) as nat, k as nat);
            }
        }
        r *= 2;
        i += 1;
    }
    proof {
        if k < 40 {
            vstd::arithmetic::power2::lemma_pow2_strictly_increases(k as nat, 40);
        }
        if k < 45 {
            vstd::arithmetic::power2::lemma_pow2_strictly_increases(k as nat, 45);
        }
    }
    r
}

/// Up to which power of two a constant may have `n` before it: the text writes a constant as a
/// decimal of up to 15 digits and 18 places. All of 49 bits have one, and so has `2^-18`; what is
/// over that is another factor.
const fn room_over(n: i64) -> (r: i64)
    requires
        n == 1 || n == -1 || n == 8 || n == 448,
    ensures
        r == if n == 448 {
            40int
        } else if n == 8 {
            45int
        } else {
            48int
        },
{
    if n == 448 {
        40
    } else if n == 8 {
        45
    } else {
        48
    }
}

/// A product of two whole numbers is the product of the two as reals.
proof fn lemma_product_of_wholes(a: int, b: int)
    ensures
        (a * b) as real == a as real * b as real,
    decreases
            if a < 0 {
                -a
            } else {
                a
            },
{
    let (x, y) = (a as real, b as real);
    lemma_mul_basics(b);
    lemma_real_mul_comm(x, y);
    if a > 0 {
        let less = (a - 1) as real;
        lemma_product_of_wholes(a - 1, b);
        lemma_mul_is_distributive_add_other_way(b, a - 1, 1);
        lemma_real_distrib(y, less, 1real);
        lemma_real_mul_comm(less, y);
        assert(less + 1real == x);
        assert((a - 1 + 1) * b == a * b);
        assert(y * 1real == y);
    } else if a < 0 {
        let more = (a + 1) as real;
        lemma_product_of_wholes(a + 1, b);
        lemma_mul_is_distributive_add_other_way(b, a, 1);
        lemma_real_distrib(y, x, 1real);
        lemma_real_mul_comm(more, y);
        assert(more == x + 1real);
        assert(y * 1real == y);
    } else {
        lemma_real_mul_comm(0real, y);
        assert(x == 0real);
        assert(y * 0real == 0real);
    }
}

/// A number over `p` is the number times 1 over `p`.
proof fn lemma_over(n: real, p: real)
    requires
        p > 0real,
    ensures
        n / p == n * (1real / p),
{
    let one = 1real / p;
    lemma_quotient_times(1real, p);
    lemma_real_mul_assoc(n, one, p);
    assert(n * (one * p) == n * 1real);
    assert(n * 1real == n);
    lemma_quotient_multiple(n * one, p);
}

/// `n * 2^e` as one constant, for an `e` that it has room for.
fn one_factor(n: i64, e: i64) -> (r: Number)
    requires
        n == 1 || n == -1 || n == 8 || n == 448,
        -18 <= e <= 48,
        n == 448 ==> e <= 40,
        n == 8 ==> e <= 45,
    ensures
        told(r) == Some(n as real * pow2_real(e as int)),
{
    if e < 0 {
        let under = two_to(-e) as u64;
        proof {
            lemma_over(n as real, under as real);
        }
        Number::Ratio(n, under)
    } else {
        let over = two_to(e);
        proof {
            let p = over as int;
            lemma_mul_basics(p);
            lemma_mul_inequality(-1, n as int, p);
            assert(-1 * p == -p);
            if n == 448 {
                lemma_mul_inequality(n as int, 448, p);
            } else if n == 8 {
                lemma_mul_inequality(n as int, 8, p);
            } else {
                lemma_mul_inequality(n as int, 1, p);
            }
            assert(-0x2_0000_0000_0000 <= n * over <= 0x2_0000_0000_0000);
            lemma_product_of_wholes(n as int, p);
        }
        Number::Int(n * over)
    }
}

/// `e`, or the nearest end.
const fn within(e: i64, from: i64, to: i64) -> (r: i64)
    requires
        from <= to,
    ensures
        r == if e < from {
            from
        } else if e > to {
            to
        } else {
            e
        },
{
    if e < from {
        from
    } else if e > to {
        to
    } else {
        e
    }
}

/// `n * 2^e` at every place of `shape`, which the element type has.
pub(super) fn power(
    b: &mut ModuleBuilder,
    (n, e): (i64, i64),
    element: Element,
    shape: &[u64],
) -> (r: Result<Val, EmitError>)
    requires
        n == 1 || n == -1 || n == 8 || n == 448,
        -300 <= e <= 300,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == (Ty { element, shape: shape@ })
            &&& float_format(element) ==> is_all(final(b).m(v), n as real * pow2_real(e as int))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost to = Ty { element, shape: shape@ };
    let first = within(e, -18, room_over(n));
    let one = one_factor(n, first);
    let mut made = b.constant(one, element, shape)?;
    let mut left = e - first;
    proof {
        if float_format(element) {
            lemma_told(one, to, n as real * pow2_real(first as int));
        }
    }
    while left != 0
        invariant
            was == *old(b),
            to == (Ty { element, shape: shape@ }),
            -300 <= e <= 300 && -318 <= left <= 318,
            n == 1 || n == -1 || n == 8 || n == 448,
            was.wf() ==> b.grows(was) && b.has(made) && b.type_of(made) == to,
            was.wf() && float_format(element) ==> is_all(
                b.m(made),
                n as real * pow2_real(e - left),
            ),
        decreases
                if left < 0 {
                    -left
                } else {
                    left as int
                },
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let by = within(left, -18, 48);
        let one = one_factor(1, by);
        let ghost before = b.m(made);
        let factor = b.constant(one, element, shape)?;
        let ghost m_factor = b.m(factor);
        made = b.binary(Multiply, made, factor)?;
        proof {
            if was.wf() && float_format(element) {
                let (x, y, z) = (
                    pow2_real(e - left),
                    pow2_real(by as int),
                    pow2_real(e - left + by),
                );
                lemma_told(one, to, 1real * y);
                lemma_all_times(before, m_factor, to, n as real * x, 1real * y);
                lemma_twos(e - left, by as int);
                lemma_real_mul_assoc(n as real, x, y);
                assert(1real * y == y);
                assert((n as real * x) * (1real * y) == n as real * z);
                assert(e - left + by == e - (left - by));
            }
        }
        left -= by;
    }
    Ok(made)
}

/// `x` times `2^e` where `on`, else `x`.
pub(super) fn moved(
    b: &mut ModuleBuilder,
    x: Val,
    on: Val,
    e: i64,
    element: Element,
    shape: &[u64],
) -> (r: Result<Val, EmitError>)
    requires
        -60 <= e <= 60,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && old(b).has(on) && old(b).type_of(x) == (Ty {
            element,
            shape: shape@,
        }) ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == old(b).type_of(x)
            &&& float_format(element) ==> is_moved(
                final(b).m(v),
                old(b).m(x),
                old(b).m(on),
                e as int,
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost right = was.wf() && was.has(x) && was.has(on) && was.type_of(x) == (Ty {
        element,
        shape: shape@,
    });
    let there = power(b, (1, e), element, shape)?;
    let ghost m_there = b.m(there);
    let one = power(b, (1, 0), element, shape)?;
    let ghost m_one = b.m(one);
    let by = b.select(on, there, one)?;
    let made = b.binary(Multiply, x, by);
    proof {
        if right && float_format(element) {
            let to = Ty { element, shape: shape@ };
            lemma_moved(was.m(x), was.m(on), (m_there, m_one), to, e as int);
        }
    }
    made
}

/// Power `k` of the eight by which a scale may lie over the least one, in doublings: 183 together.
/// From `2^-57` on that is up to `2^126`, and 448 times that is past every finite number. From the
/// fifth on they are the 15 powers of two that a number may have over the format's first unit.
/// Each is at most one more than the sum of those behind it.
pub(super) fn doubling(k: usize) -> (r: i64)
    requires
        k < 8,
    ensures
        r == doubled_by(k as int),
        0 < r <= 60,
        behind(k as int) == behind(k + 1) + r,
        r <= behind(k + 1) + 1,
{
    match k {
        0 | 1 => 60,
        2 => 32,
        3 => 16,
        4 => 8,
        5 => 4,
        6 => 2,
        _ => 1,
    }
}

/// The scales of groups whose largest sizes are `most`, each with 1 over it: the least power of two
/// from `2^-least` on by which `most` is at most 448.
fn scales(b: &mut ModuleBuilder, least: i64, most: Val, element: Element, shape: &[u64]) -> (r:
    Result<(Val, Val, Ghost<HloMeaning>), EmitError>)
    requires
        0 <= least <= 57,
        float_format(element),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(most) && old(b).type_of(most) == (Ty { element, shape: shape@ })
            ==> (r matches Ok(made) ==> {
            let to = Ty { element, shape: shape@ };
            let (scale, under) = (made.0, made.1);
            &&& final(b).has(scale) && final(b).type_of(scale) == to
            &&& final(b).has(under) && final(b).type_of(under) == to
            &&& are_scaled(
                old(b).m(most),
                (made.2@, final(b).m(scale), final(b).m(under)),
                least as nat,
                0,
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost right = was.wf() && was.has(most) && was.type_of(most) == (Ty {
        element,
        shape: shape@,
    });
    let ghost to = Ty { element, shape: shape@ };
    let mut size = most;
    let mut scale = power(b, (1, -least), element, shape)?;
    let mut under = power(b, (1, least), element, shape)?;
    let mut rest: i64 = 183;
    let mut k: usize = 0;
    proof {
        if right {
            lemma_scales_begin(was.m(most), (b.m(scale), b.m(under)), least as nat);
        }
    }
    while k < 8
        invariant
            k <= 8 && rest == behind(k as int) && 0 <= least <= 57,
            was == *old(b) && to == (Ty { element, shape: shape@ }) && float_format(element),
            was.wf() ==> b.grows(was),
            right == (was.wf() && was.has(most) && was.type_of(most) == (Ty {
                element,
                shape: shape@,
            })),
            right ==> {
                &&& was.has(most)
                &&& b.has(size) && b.has(scale) && b.has(under)
                &&& b.type_of(size) == to && b.type_of(scale) == to && b.type_of(under) == to
                &&& are_scaled(
                    was.m(most),
                    (b.m(size), b.m(scale), b.m(under)),
                    least as nat,
                    behind(k as int),
                )
            },
        decreases 8 - k,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let by = doubling(k);
        rest -= by;
        let ghost now = (b.m(size), b.m(scale), b.m(under));
        // The scale is more than `rest` doublings away.
        let bound = power(b, (448, rest - least), element, shape)?;
        let ghost m_bound = b.m(bound);
        let far = b.compare(Order::Gt, size, bound)?;
        size = moved(b, size, far, -by, element, shape)?;
        scale = moved(b, scale, far, by, element, shape)?;
        under = moved(b, under, far, -by, element, shape)?;
        proof {
            if right {
                lemma_scales_step(
                    was.m(most),
                    now,
                    (b.m(size), b.m(scale), b.m(under)),
                    (m_bound, Ty { element: Element::Bool, shape: shape@ }),
                    least as nat,
                    (by as nat, rest as nat),
                );
            }
        }
        k += 1;
    }
    Ok((scale, under, Ghost(b.m(size))))
}

/// The nearest whole number of halves to `r`, from 0 on; of two equally near ones the one that is
/// whole, which is the even number of the format. It is no number where `r` is none.
fn nearest(b: &mut ModuleBuilder, r: Val, element: Element, shape: &[u64]) -> (made: Result<
    Val,
    EmitError,
>)
    requires
        float_format(element),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(r) && old(b).type_of(r) == (Ty { element, shape: shape@ }) ==> (
        made matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == old(b).type_of(r)
            &&& is_nearest_to(final(b).m(v), old(b).m(r))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost right = was.wf() && was.has(r) && was.type_of(r) == (Ty { element, shape: shape@ });
    let whole = b.convert(r, Element::I32)?;
    let whole = b.convert(whole, element)?;
    let over = b.binary(Subtract, r, whole)?;
    let none = b.constant(Number::Ratio(0, 4), element, shape)?;
    let ghost m_none = b.m(none);
    let one = b.constant(Number::Ratio(1, 4), element, shape)?;
    let ghost m_one = b.m(one);
    let two = b.constant(Number::Ratio(2, 4), element, shape)?;
    let ghost m_two = b.m(two);
    let three = b.constant(Number::Ratio(3, 4), element, shape)?;
    let ghost m_three = b.m(three);
    let four = b.constant(Number::Ratio(4, 4), element, shape)?;
    let ghost m_four = b.m(four);
    let odd = b.compare(Order::Gt, over, one)?;
    let next = b.compare(Order::Ge, over, three)?;
    let up = b.select(odd, two, none)?;
    let up = b.select(next, four, up)?;
    // Not `whole` and `up`: of what is no number an integer is some number.
    let by = b.binary(Subtract, up, over)?;
    let made = b.binary(Add, r, by);
    proof {
        if right {
            let to = Ty { element, shape: shape@ };
            lemma_quarters_told(0, to);
            lemma_quarters_told(1, to);
            lemma_quarters_told(2, to);
            lemma_quarters_told(3, to);
            lemma_quarters_told(4, to);
            lemma_nearest(was.m(r), (m_none, m_one, m_two, m_three, m_four), to);
        }
    }
    made
}

/// **The size in units, and the unit with the number's sign**, from the sizes `first` in the
/// format's first unit on and from whether each number is `below` 0.
fn counted(
    b: &mut ModuleBuilder,
    (first, below): (Val, Val),
    element: Element,
    shape: &[u64],
) -> (r: Result<(Val, Val), EmitError>)
    requires
        float_format(element),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(first) && old(b).type_of(first) == (Ty { element, shape: shape@ })
            && old(b).has(below) ==> (r matches Ok(made) ==> {
            let to = Ty { element, shape: shape@ };
            &&& final(b).has(made.0) && final(b).type_of(made.0) == to
            &&& final(b).has(made.1) && final(b).type_of(made.1) == to
            &&& are_counted(
                (old(b).m(first), old(b).m(below)),
                (final(b).m(made.0), final(b).m(made.1)),
                0,
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost right = was.wf() && was.has(first) && was.type_of(first) == (Ty {
        element,
        shape: shape@,
    }) && was.has(below);
    let ghost to = Ty { element, shape: shape@ };
    let plus = power(b, (1, -8), element, shape)?;
    let ghost m_plus = b.m(plus);
    let minus = power(b, (-1, -8), element, shape)?;
    let ghost m_minus = b.m(minus);
    let ghost m_below = was.m(below);
    let mut r = first;
    let mut unit = b.select(below, minus, plus)?;
    let mut rest: i64 = 15;
    let mut k: usize = 4;
    proof {
        if right {
            lemma_counts_begin((was.m(first), m_below), (m_minus, m_plus), to);
        }
    }
    while k < 8
        invariant
            4 <= k <= 8 && rest == behind(k as int),
            was == *old(b) && to == (Ty { element, shape: shape@ }) && float_format(element),
            was.wf() ==> b.grows(was),
            right == (was.wf() && was.has(first) && was.type_of(first) == (Ty {
                element,
                shape: shape@,
            }) && was.has(below)),
            right ==> {
                &&& was.has(first)
                &&& b.has(r) && b.has(unit) && b.type_of(r) == to && b.type_of(unit) == to
                &&& are_counted((was.m(first), m_below), (b.m(r), b.m(unit)), behind(k as int))
            },
        decreases 8 - k,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let by = doubling(k);
        rest -= by;
        let ghost now = (b.m(r), b.m(unit));
        let bound = power(b, (8, rest), element, shape)?;
        let ghost m_bound = b.m(bound);
        let far = b.compare(Order::Ge, r, bound)?;
        r = moved(b, r, far, -by, element, shape)?;
        unit = moved(b, unit, far, by, element, shape)?;
        proof {
            if right {
                lemma_counts_step(
                    (was.m(first), m_below),
                    now,
                    (b.m(r), b.m(unit)),
                    (m_bound, Ty { element: Element::Bool, shape: shape@ }),
                    (by as nat, rest as nat),
                );
            }
        }
        k += 1;
    }
    Ok((r, unit))
}

// ---------------------------------------------------------------- The row
/// `why` nothing is written.
fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: "quant-mx", why })
}

/// The dimensions that are left of lines, and of a product with [`whose_group`].
proof fn lemma_dimensions(lines: u64, group: u64, rows: u64, groups: u64, length: u64)
    ensures
        crate::builder::lengths_left(seq![lines, group], seq![1usize]) == seq![lines],
        crate::builder::lengths_left(seq![rows, groups], Seq::<usize>::empty() + seq![1usize])
            == seq![rows],
        crate::builder::lengths_left(seq![groups, length], Seq::<usize>::empty() + seq![0usize])
            == seq![length],
{
    reveal_with_fuel(left_of, 3);
    let (first, second) = (seq![0usize], seq![1usize]);
    assert(Seq::<usize>::empty() + first =~= first && Seq::<usize>::empty() + second =~= second);
    assert(first[0] == 0usize && second[0] == 1usize);
    assert(first.contains(0usize) && !first.contains(1usize));
    assert(second.contains(1usize) && !second.contains(0usize));
    assert(left_of(2, second) =~= seq![0int]);
    assert(left_of(2, first) =~= seq![1int]);
    assert(crate::builder::lengths_left(seq![lines, group], second) =~= seq![lines]);
    assert(crate::builder::lengths_left(seq![rows, groups], second) =~= seq![rows]);
    assert(crate::builder::lengths_left(seq![groups, length], first) =~= seq![length]);
}

/// 1 where a number of the row is of the group, else 0: `[groups, groups * group]`.
fn whose_group(b: &mut ModuleBuilder, element: Element, (groups, group): (u64, u64)) -> (r: Result<
    Val,
    EmitError,
>)
    requires
        0 < group && groups * group <= i32::MAX,
        group <= i32::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && float_format(element) ==> (r matches Ok(v) ==> {
            &&& final(b).has(v)
            &&& final(b).type_of(v) == (Ty {
                element,
                shape: seq![groups, (groups * group) as u64],
            })
            &&& final(b).m(v) == whose_by(element, groups, group)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let laid = [groups, groups * group];
    assert(laid@ =~= seq![groups, (groups * group) as u64]);
    let number = b.iota(Element::I32, &laid, 1)?;
    let many = b.constant(Number::Int(group as i64), Element::I32, &laid)?;
    let its = b.binary(BinaryOperation::Divide, number, many)?;
    let own = b.iota(Element::I32, &laid, 0)?;
    let is_its = b.compare(Order::Eq, its, own)?;
    b.convert(is_its, element)
}

/// What each group has, `[rows * groups]`, at each of its numbers, `[rows, length]`: a product with
/// [`whose_group`], in which one term of each sum is not 0. By the compiler's estimate a chip
/// writes it much sooner than the same value broadcast along an array's last dimension. One group
/// that is no number makes its whole row none, and changes no other row.
///
/// **No term is lost as too small.** A chip has 0 for what lies below `2^-126`, and each term is a
/// power of two times 1 or 0. The scales are at least `2^-57` ([`rounded`] refuses a least one
/// below it; V4's are `2^-22`, `2^-33` and `2^-42`). 1 over a scale in units is at least
/// `2^-120 * 2^8`, for the largest number that the formats have. The sum adds zeros to it.
fn to_each_number(
    b: &mut ModuleBuilder,
    x: Val,
    whose: Val,
    element: Element,
    (rows, groups, group): (u64, u64, u64),
) -> (r: Result<Val, EmitError>)
    requires
        sizes_fit(rows, groups, group) && groups * group <= i32::MAX && float_format(element),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && old(b).type_of(x) == (Ty {
            element,
            shape: seq![(rows * groups) as u64],
        }) && old(b).has(whose) && old(b).type_of(whose) == (Ty {
            element,
            shape: seq![groups, (groups * group) as u64],
        }) && old(b).m(whose) == whose_by(element, groups, group) ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element,
                shape: seq![rows, (groups * group) as u64],
            })
            &&& gives_each(final(b).m(v), old(b).m(x), (rows, groups, group))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost right = was.wf() && was.has(x) && was.type_of(x) == (Ty {
        element,
        shape: seq![(rows * groups) as u64],
    }) && was.has(whose) && was.type_of(whose) == (Ty {
        element,
        shape: seq![groups, (groups * group) as u64],
    }) && was.m(whose) == whose_by(element, groups, group);
    let ghost n = (rows, groups, group);
    let own = [rows, groups];
    assert(own@ =~= seq![rows, groups]);
    let by_row = b.reshape(x, &own)?;
    let ghost m_by_row = b.m(by_row);
    let none: [usize; 0] = [];
    assert(none@ =~= Seq::<usize>::empty());
    assert([1usize]@ =~= seq![1usize] && [0usize]@ =~= seq![0usize]);
    let made = b.dot(by_row, whose, (&none, &none), (&[1usize], &[0usize]), Element::F32)?;
    let ghost m_made = b.m(made);
    proof {
        lemma_dimensions(rows, group, rows, groups, (groups * group) as u64);
        assert(lengths(seq![rows, groups], Seq::<usize>::empty()) =~= Seq::<u64>::empty());
        assert(Seq::<u64>::empty() + seq![rows] + seq![(groups * group) as u64] =~= seq![
            rows,
            (groups * group) as u64,
        ]);
    }
    let each = b.convert(made, element)?;
    proof {
        if right {
            was.lemma_typed_as(x);
            lemma_gives_each(was.m(x), (m_by_row, m_made, b.m(each)), element, n);
        }
    }
    Ok(each)
}

/// What the values are that `rounded` returns.
// verus-lint: allow(no-new-open-spec): the statement of a lowering, which a reader has to see
pub open spec fn is_part(
    part: RoundedPart,
    words: Seq<nat>,
    rows: int,
    xs: Seq<OperandMeaning>,
    out: HloMeaning,
) -> bool {
    match part {
        RoundedPart::Numbers => lowers_within::<QuantMx>(words, rows, xs, out),
        RoundedPart::Codes => lowers_within::<PartOp<MxCodes>>(words, rows, xs, out),
        RoundedPart::Scales => lowers_within::<PartOp<MxScales>>(words, rows, xs, out),
    }
}

/// The sizes that the words name, `rows`, groups and numbers a group, and the least scale.
///
/// # Errors
/// Words or inputs that [`rounded`] refuses.
fn sizes_asked(words: &[u64], rows: u64, inputs: usize) -> (r: Result<
    ((u64, u64, u64), u64),
    EmitError,
>)
    ensures
        r matches Ok(s) ==> {
            let n = s.0;
            &&& inputs == 1 && words@.len() == 4 && words@[1] > 0 && s.1 <= 57
            &&& n.0 == rows && n.1 == words@[0] / words@[1] && n.2 == words@[1]
            &&& n.1 * n.2 == words@[0] && words@[0] <= i32::MAX && n.2 <= i32::MAX
            &&& sizes_fit(n.0, n.1, n.2)
            &&& words_are(attr_words(words@), n, s.1 as nat)
        },
{
    if words.len() != 4 || inputs != 1 {
        return refuse("not four words and one input");
    }
    let (length, group, bits, least) = (words[0], words[1], words[2], words[3]);
    if bits != 8 {
        return refuse("no format of so many bits");
    }
    if length == 0 || group == 0 || length % group != 0 {
        return refuse("the length is no whole number of groups");
    }
    if least > 57 {
        return refuse("no least scale from 2^-57 on");
    }
    if length > i32::MAX as u64 {
        return refuse("a row of more numbers than an i32 counts");
    }
    if rows.checked_mul(length).is_none() {
        return refuse("more numbers than a 64-bit number counts");
    }
    let groups = length / group;
    proof {
        let (all, one, many) = (length as int, group as int, groups as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(all, one);
        lemma_mul_is_commutative(one, many);
        lemma_mul_basics(one);
        assert(many * one == all);
        assert(many > 0);
        lemma_mul_inequality(1, many, one);
        assert(rows * (groups * group) == rows * length);
        assert(attr_words(words@) =~= seq![
            (groups * group) as nat,
            group as nat,
            8nat,
            least as nat,
        ]);
    }
    Ok(((rows, groups, group), least))
}

/// Each group's scale and 1 over it, for the rows `given`, and what the text has up to there.
fn group_scales(
    b: &mut ModuleBuilder,
    given: Val,
    element: Element,
    (rows, groups, group): (u64, u64, u64),
    least: u64,
) -> (r: Result<(Val, Val, Ghost<RoundingValues>), EmitError>)
    requires
        sizes_fit(rows, groups, group) && float_format(element) && least <= 57,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(given) && old(b).type_of(given) == of_rows(
            element,
            (rows, groups, group),
        ) ==> (r matches Ok(made) ==> {
            let (v, to) = (made.2@, of_groups(element, (rows, groups, group)));
            &&& final(b).has(made.0) && final(b).type_of(made.0) == to
            &&& final(b).has(made.1) && final(b).type_of(made.1) == to
            &&& v.x == old(b).m(given) && v.scale == final(b).m(made.0) && v.under == final(b).m(
                made.1,
            )
            &&& scales_are(v, element, (rows, groups, group), least as nat)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    proof {
        lemma_lines_fit(rows, groups, group);
        lemma_dimensions((rows * groups) as u64, group, rows, groups, (groups * group) as u64);
    }
    let all = rows * groups;
    let (line, own): ([u64; 2], [u64; 1]) = ([all, group], [all]);
    assert(line@ =~= seq![all, group] && own@ =~= seq![all]);
    assert([1usize]@ =~= seq![1usize]);
    let lines = b.reshape(given, &line)?;
    let ghost m_lines = b.m(lines);
    let minus = b.unary(UnaryOperation::Negate, lines)?;
    let ghost m_minus = b.m(minus);
    let sizes = b.binary(Maximum, lines, minus)?;
    let ghost m_sizes = b.m(sizes);
    let most = b.reduce(Fold::Maximum, sizes, &[1usize])?;
    let ghost m_most = b.m(most);
    let made = scales(b, least as i64, most, element, &own)?;
    let (scale, under) = (made.0, made.1);
    let ghost v = RoundingValues {
        x: was.m(given),
        lines: m_lines,
        minus: m_minus,
        sizes: m_sizes,
        most: m_most,
        left: made.2@,
        scale: b.m(scale),
        under: b.m(under),
        finest: m_most,
        under_all: m_most,
        spread: m_most,
        none: m_most,
        below: m_most,
        other: m_most,
        size: m_most,
        first: m_most,
        r: m_most,
        unit: m_most,
        count: m_most,
        codes: m_most,
    };
    Ok((scale, under, Ghost(v)))
}

/// What two values mean that the text has on its way to another.
type TwoOnTheWay = (HloMeaning, HloMeaning);

/// What three do.
type ThreeOnTheWay = (HloMeaning, HloMeaning, HloMeaning);

/// Whose number is whose, 1 over each group's scale in the format's units at each number of it, and
/// two values on the way: `2^8`, and the same a group.
fn units_each(
    b: &mut ModuleBuilder,
    under: Val,
    element: Element,
    (rows, groups, group): (u64, u64, u64),
) -> (r: Result<(Val, Val, Ghost<TwoOnTheWay>), EmitError>)
    requires
        sizes_fit(rows, groups, group) && groups * group <= i32::MAX && float_format(element),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(under) && old(b).type_of(under) == of_groups(
            element,
            (rows, groups, group),
        ) ==> (r matches Ok(made) ==> {
            let n = (rows, groups, group);
            let (finest, under_all) = made.2@;
            &&& final(b).has(made.0) && final(b).type_of(made.0) == (Ty {
                element,
                shape: seq![groups, (groups * group) as u64],
            }) && final(b).m(made.0) == whose_by(element, groups, group)
            &&& final(b).has(made.1) && final(b).type_of(made.1) == of_rows(element, n)
            &&& is_all(finest, 1real * pow2_real(8))
            &&& under_all == means::binary(Multiply, old(b).m(under), finest, of_groups(element, n))
            &&& gives_each(final(b).m(made.1), under_all, n)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    proof {
        lemma_lines_fit(rows, groups, group);
        lemma_mul_basics(group as int);
        lemma_mul_inequality(1, groups as int, group as int);
    }
    let own = [rows * groups];
    assert(own@ =~= seq![(rows * groups) as u64]);
    let whose = whose_group(b, element, (groups, group))?;
    let finest = power(b, (1, 8), element, &own)?;
    let ghost m_finest = b.m(finest);
    let under_all = b.binary(Multiply, under, finest)?;
    let ghost m_under_all = b.m(under_all);
    let spread = to_each_number(b, under_all, whose, element, (rows, groups, group))?;
    Ok((whose, spread, Ghost((m_finest, m_under_all))))
}

/// The size of each number in units, `each` being how many units 1 is, and whether the number is
/// below 0. With it three values on the way: 0, the numbers negated, and their sizes.
fn sizes_in_units(
    b: &mut ModuleBuilder,
    given: Val,
    each: Val,
    element: Element,
    (rows, length): (u64, u64),
) -> (r: Result<(Val, Val, Ghost<ThreeOnTheWay>), EmitError>)
    requires
        float_format(element),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(given) && old(b).has(each) && old(b).type_of(given) == (Ty {
            element,
            shape: seq![rows, length],
        }) && old(b).type_of(each) == old(b).type_of(given) ==> (r matches Ok(made) ==> {
            let all = old(b).type_of(given);
            let (none, other, size) = made.2@;
            &&& final(b).has(made.0) && final(b).type_of(made.0) == all && final(b).has(made.1)
            &&& is_all(none, 0real)
            &&& final(b).m(made.1) == means::compare(
                Order::Lt,
                old(b).m(given),
                none,
                Ty { element: Element::Bool, shape: all.shape },
            )
            &&& other == means::unary(UnaryOperation::Negate, old(b).m(given), all)
            &&& size == means::select(final(b).m(made.1), other, old(b).m(given), all)
            &&& final(b).m(made.0) == means::binary(Multiply, size, old(b).m(each), all)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let whole = [rows, length];
    assert(whole@ =~= seq![rows, length]);
    let none = b.constant(Number::Int(0), element, &whole)?;
    let ghost m_none = b.m(none);
    let below = b.compare(Order::Lt, given, none)?;
    // Not the sizes of the groups: of one value for both the compiler makes an array of its own,
    // and reduces that apart.
    let other = b.unary(UnaryOperation::Negate, given)?;
    let ghost m_other = b.m(other);
    let size = b.select(below, other, given)?;
    let ghost m_size = b.m(size);
    let first = b.binary(Multiply, size, each)?;
    proof {
        lemma_told(Number::Int(0), Ty { element, shape: whole@ }, 0real);
    }
    Ok((first, below, Ghost((m_none, m_other, m_size))))
}

/// `u` has the groups' scales that `v` has, and all that leads to them.
spec fn same_scales(u: RoundingValues, v: RoundingValues) -> bool {
    &&& u.x == v.x && u.lines == v.lines && u.minus == v.minus && u.sizes == v.sizes
    &&& u.most == v.most && u.left == v.left && u.scale == v.scale && u.under == v.under
}

/// The format's number for each number of `given`, whose groups have 1 over their scale in
/// `under`, and whose number is whose. `v` is what the text has up to there.
fn codes_of(
    b: &mut ModuleBuilder,
    (given, under): (Val, Val),
    element: Element,
    (rows, groups, group): (u64, u64, u64),
    Ghost(v): Ghost<RoundingValues>,
) -> (r: Result<(Val, Val, Ghost<RoundingValues>), EmitError>)
    requires
        sizes_fit(rows, groups, group) && groups * group <= i32::MAX && float_format(element),
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let n = (rows, groups, group);
            &&& old(b).wf() && old(b).has(given) && old(b).type_of(given) == of_rows(element, n)
            &&& old(b).has(under) && old(b).type_of(under) == of_groups(element, n)
            &&& v.x == old(b).m(given) && v.under == old(b).m(under)
        }) ==> (r matches Ok(made) ==> {
            let (u, n) = (made.2@, (rows, groups, group));
            &&& final(b).has(made.0) && final(b).type_of(made.0) == of_rows(element, n)
            &&& final(b).has(made.1) && final(b).type_of(made.1) == (Ty {
                element,
                shape: seq![groups, (groups * group) as u64],
            }) && final(b).m(made.1) == whose_by(element, groups, group)
            &&& u.codes == final(b).m(made.0) && same_scales(u, v) && codes_are(u, element, n)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let length = groups * group;
    let whole = [rows, length];
    assert(whole@ =~= seq![rows, length]);
    let made = units_each(b, under, element, (rows, groups, group))?;
    let (whose, spread) = (made.0, made.1);
    let ghost (m_finest, m_under_all) = made.2@;
    let ghost m_spread = b.m(spread);
    let made = sizes_in_units(b, given, spread, element, (rows, length))?;
    let (first, below) = (made.0, made.1);
    let ghost (m_none, m_other, m_size) = made.2@;
    let ghost (m_first, m_below) = (b.m(first), b.m(below));
    let made = counted(b, (first, below), element, &whole)?;
    let (left, unit) = (made.0, made.1);
    let ghost (m_r, m_unit) = (b.m(left), b.m(unit));
    let count = nearest(b, left, element, &whole)?;
    let ghost m_count = b.m(count);
    let codes = b.binary(Multiply, count, unit)?;
    let ghost u = RoundingValues {
        finest: m_finest,
        under_all: m_under_all,
        spread: m_spread,
        none: m_none,
        below: m_below,
        other: m_other,
        size: m_size,
        first: m_first,
        r: m_r,
        unit: m_unit,
        count: m_count,
        codes: b.m(codes),
        ..v
    };
    Ok((codes, whose, Ghost(u)))
}

/// `coral/quant-mx`, `coral/mx-codes` or `coral/mx-scales`, words length, group, bits, least, for
/// `rows` items. The result has the input's type, which has each of its numbers.
///
/// # Errors
/// Inputs that do not fit the words, another format than the 8-bit one, and a least scale under
/// `2^-57`.
pub fn rounded(
    b: &mut ModuleBuilder,
    part: RoundedPart,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && words@.len() == 4 && words@[1] > 0
            &&& final(b).type_of(v).shape == seq![
                rows,
                if part is Scales {
                    words@[0] / words@[1]
                } else {
                    words@[0]
                },
            ]
            &&& is_part(
                part,
                attr_words(words@),
                rows as int,
                meanings(*old(b), inputs@),
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (n, least) = sizes_asked(words, rows, inputs.len())?;
    let (_, groups, group) = n;
    let length = groups * group;
    let given = row_value(b, "quant-mx", inputs[0], rows, length)?;
    let element = b.element(given);
    if !matches!(element, Element::Bf16 | Element::F32) {
        return refuse("a row of neither bf16 nor f32");
    }
    let ghost was = *b;
    let ghost says = (attr_words(words@), least as nat);
    let made = group_scales(b, given, element, n, least)?;
    let (scale, under) = (made.0, made.1);
    let ghost v = made.2@;
    proof {
        if was.wf() {
            was.lemma_typed_as(given);
            b.lemma_typed_as(scale);
            assert(was.type_of(given) == of_rows(element, n));
            assert(meanings(was, inputs@) =~= seq![OperandMeaning::Rows(v.x)]);
        }
    }
    if matches!(part, RoundedPart::Scales) {
        let by_row = [rows, groups];
        assert(by_row@ =~= seq![rows, groups]);
        let made = b.reshape(scale, &by_row)?;
        proof {
            if was.wf() {
                lemma_scales(v, b.m(made), element, n, says);
            }
        }
        return Ok(made);
    }
    let made = codes_of(b, (given, under), element, n, Ghost(v))?;
    let (codes, whose) = (made.0, made.1);
    let ghost u = made.2@;
    if matches!(part, RoundedPart::Codes) {
        proof {
            if was.wf() {
                lemma_codes(u, element, n, says);
            }
        }
        return Ok(codes);
    }
    let each = to_each_number(b, scale, whose, element, n)?;
    let ghost m_each = b.m(each);
    let numbers = b.binary(Multiply, codes, each)?;
    proof {
        if was.wf() {
            lemma_numbers(u, (m_each, b.m(numbers)), element, n, says);
        }
    }
    Ok(numbers)
}

} // verus!
