//! What the encoder of a picture has beside a text's operators: bytes made numbers, two axes
//! exchanged, the norm by mean and variance, the GELU without a gate and the mean of a group's
//! rows. An item is one picture, whose patches are rows one behind the other.
use super::super::OperatorInput;
use super::gelu::gated_gelu_tanh;
use super::{exact_enough, flat_value, format, refuse, row_value, times};
use crate::builder::ModuleBuilder;
use crate::ir::{BinaryOperation, Element, Fold, Number, UnaryOperation, Val};
use crate::why::EmitError;

#[cfg(test)]
mod tests;

/// [`super::operator`] for the operators of this file.
///
/// # Errors
/// Inputs that do not fit the words.
pub fn operator(
    b: &mut ModuleBuilder,
    id: &str,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> Result<Option<Val>, EmitError> {
    let made = match id {
        "coral/affine" => affine(b, words, rows, inputs),
        "coral/swap-axes" => swap_axes(b, words, rows, inputs),
        "coral/layer-norm" => layer_norm(b, words, rows, inputs),
        "coral/gelu-tanh" => gelu_tanh(b, words, rows, inputs),
        "coral/mean-rows" => mean_rows(b, words, rows, inputs),
        _ => return Ok(None),
    };
    made.map(Some)
}

/// A whole number of the words that an f32 has as it is.
fn whole(at: &'static str, n: u64) -> Result<Number, EmitError> {
    match i64::try_from(n) {
        Ok(n) if (1..=1 << 24).contains(&n) => Ok(Number::Int(n)),
        _ => refuse(at, "0, or a number that an f32 has not as it is"),
    }
}

/// `coral/affine`, words length, factor, less, over, format: `(factor x - less) / over`. For a byte
/// and small words the product and the difference are exact, and the quotient is rounded once.
fn affine(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> Result<Val, EmitError> {
    const AT: &str = "affine";
    let (&[length, factor, less, over, stored], &[x]) = (words, inputs) else {
        return refuse(AT, "not five words and one input");
    };
    let x = row_value(b, AT, x, rows, length)?;
    let x = b.convert(x, Element::F32)?;
    let mut number = |n| b.constant(whole(AT, n)?, Element::F32, &[rows, length]);
    let (factor, less, over) = (number(factor)?, number(less)?, number(over)?);
    let product = b.binary(BinaryOperation::Multiply, x, factor)?;
    let moved = b.binary(BinaryOperation::Subtract, product, less)?;
    let result = b.binary(BinaryOperation::Divide, moved, over)?;
    b.convert(result, format(AT, stored)?)
}

/// `coral/swap-axes`, words a, b, c, d: `a` x `b` x `c` runs of `d` elements in the order `a` x `c`
/// x `b`.
fn swap_axes(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> Result<Val, EmitError> {
    const AT: &str = "swap-axes";
    let (&[outer, second, third, run], &[x]) = (words, inputs) else {
        return refuse(AT, "not four words and one input");
    };
    let length = times(AT, &[outer, second, third, run])?;
    let x = row_value(b, AT, x, rows, length)?;
    let apart = b.reshape(x, &[rows, outer, second, third, run])?;
    let turned = b.transpose(apart, &[0, 1, 3, 2, 4])?;
    b.reshape(turned, &[rows, length])
}

/// The mean along the last dimension of `x`, `[lines, width]`, at each place of its line.
fn mean_of_lines(b: &mut ModuleBuilder, x: Val, lines: u64, width: u64) -> Result<Val, EmitError> {
    let sum = b.reduce(Fold::Add, x, &[1])?;
    let count = b.constant(whole("layer-norm", width)?, Element::F32, &[lines])?;
    b.binary(BinaryOperation::Divide, sum, count)
}

/// `coral/layer-norm`, words places, width, epsilon as numerator and denominator, format:
/// `(x - m) / sqrt(v + epsilon) * weight + bias`, with `m` a line's mean and `v` the mean of the
/// squared distances from it.
fn layer_norm(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> Result<Val, EmitError> {
    const AT: &str = "layer-norm";
    let (&[places, width, over, under, stored], &[x, weight, bias]) = (words, inputs) else {
        return refuse(AT, "not five words and three inputs");
    };
    let Some(over) = i64::try_from(over).ok().filter(|n| *n > 0 && under > 0) else {
        return refuse(AT, "no positive epsilon of whole numbers that are kept");
    };
    let length = times(AT, &[places, width])?;
    let lines = times(AT, &[rows, places])?;
    let x = row_value(b, AT, x, rows, length)?;
    let weight = flat_value(b, AT, weight, &[width])?;
    let bias = flat_value(b, AT, bias, &[width])?;
    let (x, weight, bias) = (
        exact_enough(b, x)?,
        exact_enough(b, weight)?,
        exact_enough(b, bias)?,
    );
    let all = [lines, width];
    let x = b.reshape(x, &all)?;
    let mean = mean_of_lines(b, x, lines, width)?;
    let mean = b.broadcast(mean, &all, &[0])?;
    let centred = b.binary(BinaryOperation::Subtract, x, mean)?;
    let squares = b.binary(BinaryOperation::Multiply, centred, centred)?;
    let variance = mean_of_lines(b, squares, lines, width)?;
    let epsilon = b.constant(Number::Ratio(over, under), Element::F32, &[lines])?;
    let under_root = b.binary(BinaryOperation::Add, variance, epsilon)?;
    let factor = b.unary(UnaryOperation::Rsqrt, under_root)?;
    let factor = b.broadcast(factor, &all, &[0])?;
    let normed = b.binary(BinaryOperation::Multiply, centred, factor)?;
    let weight = b.broadcast(weight, &all, &[1])?;
    let weighed = b.binary(BinaryOperation::Multiply, normed, weight)?;
    let bias = b.broadcast(bias, &all, &[1])?;
    let result = b.binary(BinaryOperation::Add, weighed, bias)?;
    let result = b.convert(result, format(AT, stored)?)?;
    b.reshape(result, &[rows, length])
}

/// `coral/gelu-tanh`, words length, format: the gate of [`gated_gelu_tanh`] with 1 behind it, so
/// both have one formula.
fn gelu_tanh(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> Result<Val, EmitError> {
    const AT: &str = "gelu-tanh";
    let (&[length, _], &[x]) = (words, inputs) else {
        return refuse(AT, "not two words and one input");
    };
    row_value(b, AT, x, rows, length)?;
    let one = b.constant(Number::Int(1), Element::F32, &[rows, length])?;
    gated_gelu_tanh(b, words, rows, &[x, OperatorInput::Rows(one)])
}

/// `coral/mean-rows`, words groups, count, width, format: the mean of each group's `count` rows.
fn mean_rows(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> Result<Val, EmitError> {
    const AT: &str = "mean-rows";
    let (&[groups, count, width, stored], &[x]) = (words, inputs) else {
        return refuse(AT, "not four words and one input");
    };
    let x = row_value(b, AT, x, rows, times(AT, &[groups, count, width])?)?;
    let x = exact_enough(b, x)?;
    let all = times(AT, &[rows, groups])?;
    let apart = b.reshape(x, &[all, count, width])?;
    let sum = b.reduce(Fold::Add, apart, &[1])?;
    let of = b.constant(whole(AT, count)?, Element::F32, &[all, width])?;
    let mean = b.binary(BinaryOperation::Divide, sum, of)?;
    let mean = b.convert(mean, format(AT, stored)?)?;
    b.reshape(mean, &[rows, times(AT, &[groups, width])?])
}
