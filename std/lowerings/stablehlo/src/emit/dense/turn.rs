//! Cosine and sine of a position times a frequency, written out: no function of the chips is asked.
//!
//! The angle is large: position 163,839 and frequency 1 make 26,075 turns. Their product in f32
//! would be off by up to 2^-7, and what the chips' own cosine gives there nobody says. So the whole
//! turns are taken away in whole numbers, and only what is left of one becomes a float.
//!
//! 1. The part of a turn that one position makes, `f / (2 pi)`, in units of 2^-64: two words of 32
//!    bits, off by less than 3 units.
//! 2. That times the position, of which the 32 bits below the point are kept: whole turns run over
//!    the word and are gone. Off by less than 3 units of 2^-32 turns for every position that an i32
//!    has.
//! 3. The nearest quarter turn is taken away, which says which function is wanted and its sign, and
//!    leaves an angle of at most `pi / 4`.
//! 4. The series of the sine or the cosine there.
//!
//! How far it is off, in steps of 2^-24 (one operation in f32): the angle, at most 0.79, has three
//! roundings and is off by 2.4, of which at most 1.7 are left in the cosine, 0.3 come of the
//! square, 0.7 of the series and 1 of the last sum. **At most 4 steps** at every angle; the sine
//! has 3. What the series leave out is under a hundredth of a step.
use super::super::OperatorInput;
use crate::builder::numbers::{is, with};
use super::{flat_value, format, refuse, row_value, times};
use crate::builder::ModuleBuilder;
use crate::ir::{BinaryOperation, Element, Number, Order, UnaryOperation, Val};
use crate::why::EmitError;

/// A quarter of a turn, in the units of [`parts_of_a_turn`]: a sine that is this far ahead is the
/// cosine.
const QUARTER: i64 = 1 << 30;

/// `1 / pi` in units of 2^-64: the high and the low word.
const ONE_OVER_PI: [i64; 2] = [0x517C_C1B7, 0x2722_0A95];

/// `coral/turn-cos`, words places, half, format: for each place the cosine of its position times
/// each of the `half` frequencies.
pub fn turn_cos(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> Result<Val, EmitError> {
    turn(b, words, rows, inputs, QUARTER)
}

/// `coral/turn-sin`: the sines, with the words and inputs of [`turn_cos`].
pub fn turn_sin(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> Result<Val, EmitError> {
    turn(b, words, rows, inputs, 0)
}

/// The sines of the angles, each `ahead` further. Positions are integers from 0 to 2^31 - 1 and
/// frequencies are from 0 to below 2; another frequency gives a NaN, and never a wrong number.
fn turn(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
    ahead: i64,
) -> Result<Val, EmitError> {
    const AT: &str = "turn";
    let (&[places, half, stored], &[positions, frequencies]) = (words, inputs) else {
        return refuse(AT, "not three words and two inputs");
    };
    let format = format(AT, stored)?;
    let positions = row_value(b, AT, positions, rows, places)?;
    if !matches!(b.element(positions), Element::I32 | Element::I64) {
        return refuse(AT, "positions that are no signed integers");
    }
    let frequencies = flat_value(b, AT, frequencies, &[half])?;
    if b.element(frequencies) != Element::F32 {
        return refuse(AT, "frequencies that are no f32");
    }
    let all = times(AT, &[rows, places])?;
    let shape = [all, half];
    let position = b.reshape(positions, &[all])?;
    let position = b.convert(position, Element::U32)?;
    let position = b.broadcast(position, &shape, &[0])?;
    let [high, low] = turns_a_position(b, frequencies)?;
    let high = b.broadcast(high, &shape, &[1])?;
    let low = b.broadcast(low, &shape, &[1])?;
    let parts = parts_of_a_turn(b, position, high, low)?;
    let parts = with(b, BinaryOperation::Add, parts, ahead)?;
    let sines = sine(b, parts)?;
    // Bits as a number, a frequency from 0 to below 2 is below the bits of 2, and every other
    // float, a negative one or a NaN too, is above.
    let bits = b.bits_as(frequencies, Element::U32)?;
    let known = is(b, bits, Order::Lt, 0x4000_0000)?;
    let known = b.broadcast(known, &shape, &[1])?;
    let none = b.constant(Number::Int(0x7FC0_0000), Element::U32, &shape)?;
    let none = b.bits_as(none, Element::F32)?;
    let result = b.select(known, sines, none)?;
    let result = b.convert(result, format)?;
    b.reshape(result, &[rows, times(AT, &[places, half])?])
}

/// `f / (2 pi)` for each frequency `f` below 2, in units of 2^-64: the high and the low word.
fn turns_a_position(b: &mut ModuleBuilder, f: Val) -> Result<[Val; 2], EmitError> {
    // Half of `f` in the same units. Each step is exact in f32: a power of two, the whole part of a
    // number, and what is left of it.
    let upper = with(b, BinaryOperation::Multiply, f, 1 << 31)?;
    let high = b.convert(upper, Element::U32)?;
    let whole = b.convert(high, Element::F32)?;
    let rest = b.binary(BinaryOperation::Subtract, upper, whole)?;
    let rest = with(b, BinaryOperation::Multiply, rest, 1 << 32)?;
    let low = b.convert(rest, Element::U32)?;
    // Times 1 / pi: four products of words, of which the lowest is less than a unit.
    let shape = b.shape(f).to_vec();
    let [over, under] = ONE_OVER_PI;
    let over = b.constant(Number::Int(over), Element::U32, &shape)?;
    let under = b.constant(Number::Int(under), Element::U32, &shape)?;
    let mut top = high_word(b, high, over)?;
    let mut bottom = b.binary(BinaryOperation::Multiply, high, over)?;
    for (x, y) in [(high, under), (low, over)] {
        let more = high_word(b, x, y)?;
        bottom = b.binary(BinaryOperation::Add, bottom, more)?;
        // A sum that ran over its word is less than what was added.
        let carried = b.compare(Order::Lt, bottom, more)?;
        let carried = b.convert(carried, Element::U32)?;
        top = b.binary(BinaryOperation::Add, top, carried)?;
    }
    Ok([top, bottom])
}

/// The part of a turn behind the whole ones, in units of 2^-32, for a position and the two words of
/// [`turns_a_position`].
fn parts_of_a_turn(
    b: &mut ModuleBuilder,
    position: Val,
    high: Val,
    low: Val,
) -> Result<Val, EmitError> {
    let upper = b.binary(BinaryOperation::Multiply, position, high)?;
    let lower = high_word(b, position, low)?;
    b.binary(BinaryOperation::Add, upper, lower)
}

/// The high 32 bits of `x * y`, by halves of 16 bits: no sum on the way is over 32 bits.
fn high_word(b: &mut ModuleBuilder, x: Val, y: Val) -> Result<Val, EmitError> {
    let halves = |b: &mut ModuleBuilder, v| -> Result<[Val; 2], EmitError> {
        Ok([
            with(b, BinaryOperation::ShiftRightLogical, v, 16)?,
            with(b, BinaryOperation::And, v, 0xFFFF)?,
        ])
    };
    let ([x_high, x_low], [y_high, y_low]) = (halves(b, x)?, halves(b, y)?);
    let ends = b.binary(BinaryOperation::Multiply, x_low, y_low)?;
    let carry = with(b, BinaryOperation::ShiftRightLogical, ends, 16)?;
    let middle = b.binary(BinaryOperation::Multiply, x_high, y_low)?;
    let middle = b.binary(BinaryOperation::Add, middle, carry)?;
    let [middle_high, middle_low] = halves(b, middle)?;
    let other = b.binary(BinaryOperation::Multiply, x_low, y_high)?;
    let other = b.binary(BinaryOperation::Add, other, middle_low)?;
    let other_high = with(b, BinaryOperation::ShiftRightLogical, other, 16)?;
    let high = b.binary(BinaryOperation::Multiply, x_high, y_high)?;
    let high = b.binary(BinaryOperation::Add, high, middle_high)?;
    b.binary(BinaryOperation::Add, high, other_high)
}

/// The sine of `parts` of 2^-32 turns, in f32.
fn sine(b: &mut ModuleBuilder, parts: Val) -> Result<Val, EmitError> {
    // Quarter `q` reaches from an eighth before `q` quarters to an eighth behind.
    let moved = with(b, BinaryOperation::Add, parts, QUARTER / 2)?;
    let quarter = with(b, BinaryOperation::ShiftRightLogical, moved, 30)?;
    let inside = with(b, BinaryOperation::And, moved, QUARTER - 1)?;
    let inside = b.convert(inside, Element::I32)?;
    let inside = with(b, BinaryOperation::Subtract, inside, QUARTER / 2)?;
    let inside = b.convert(inside, Element::F32)?;
    // `2 pi / 2^32`, as `pi / 4` over 2^29.
    let shape = b.shape(inside).to_vec();
    let unit = Number::Ratio(7_853_981_634, 10_000_000_000 << 29);
    let unit = b.constant(unit, Element::F32, &shape)?;
    let x = b.binary(BinaryOperation::Multiply, inside, unit)?;
    let square = b.binary(BinaryOperation::Multiply, x, x)?;
    let sine = series(b, square, &[362_880, -5_040, 120, -6])?;
    let sine = b.binary(BinaryOperation::Multiply, sine, x)?;
    let sine = b.binary(BinaryOperation::Add, x, sine)?;
    let cosine = series(b, square, &[-3_628_800, 40_320, -720, 24, -2])?;
    let cosine = with(b, BinaryOperation::Add, cosine, 1)?;
    let odd = with(b, BinaryOperation::And, quarter, 1)?;
    let odd = is(b, odd, Order::Eq, 1)?;
    let value = b.select(odd, cosine, sine)?;
    let minus = b.unary(UnaryOperation::Negate, value)?;
    let behind = is(b, quarter, Order::Ge, 2)?;
    b.select(behind, minus, value)
}

/// `x / n + x^2 / m + ..` for the numbers `[.., m, n]`, from the highest power down.
fn series(b: &mut ModuleBuilder, x: Val, over: &[i64]) -> Result<Val, EmitError> {
    let shape = b.shape(x).to_vec();
    let mut sum = None;
    for n in over {
        let one = Number::Ratio(n.signum(), n.unsigned_abs());
        let one = b.constant(one, Element::F32, &shape)?;
        let all = match sum {
            None => one,
            Some(sum) => b.binary(BinaryOperation::Add, sum, one)?,
        };
        sum = Some(b.binary(BinaryOperation::Multiply, all, x)?);
    }
    sum.map_or_else(|| refuse("turn", "a series of nothing"), Ok)
}
