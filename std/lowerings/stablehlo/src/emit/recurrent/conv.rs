//! `coral/conv-step` and `coral/conv-shift`: a short convolution over the last inputs of each
//! channel, and the inputs that the next step needs.
use super::{format, number, owners, refuse, requests, started, where_or_zero, StateTables};
use crate::builder::{count, ModuleBuilder};
use crate::emit::dense::sigmoid;
use crate::ir::{BinaryOperation, Element, Fold, Order, Val};
use crate::why::EmitError;

/// The sizes that the words give, where the operands have them.
pub(super) struct Sizes {
    pub channels: u64,
    pub taps: u64,
    /// The kept inputs are numbers of this type.
    kept: Element,
    result: Element,
}

pub(super) fn sizes(
    b: &ModuleBuilder,
    words: &[u64],
    rows: Val,
    weight: Val,
    kept: Val,
) -> Result<Sizes, EmitError> {
    let at = "coral/conv-step";
    let [channels, taps, word] = *words else {
        return refuse(at, "another number of words");
    };
    let number = number_of(b.element(kept))?;
    let fits = channels >= 1
        && taps >= 1
        && matches!(b.shape(rows), [_, w] if *w == channels)
        && matches!(b.shape(kept), [_, t, w] if *t == taps && *w == channels)
        && count(b.shape(weight)) == channels.checked_mul(taps + 1);
    if !fits {
        return refuse(at, "the operands are not of the words' sizes");
    }
    let result = format(at, word)?;
    Ok(Sizes {
        channels,
        taps,
        kept: number,
        result,
    })
}

/// What kept inputs with these bits are.
fn number_of(bits: Element) -> Result<Element, EmitError> {
    match bits {
        Element::U16 => Ok(Element::Bf16),
        Element::U32 => Ok(Element::F32),
        _ => refuse("coral/conv-shift", "the kept inputs are not bits"),
    }
}

/// The rows as `bits`, the type of the kept inputs; themselves if they are that. A kept input is a
/// copy of the row: a wider type has the same number, a narrower one may not.
fn as_kept(b: &mut ModuleBuilder, rows: Val, bits: Element) -> Result<Val, EmitError> {
    if b.element(rows) == bits {
        return Ok(rows);
    }
    let number = number_of(bits)?;
    if b.element(rows) != Element::Bf16 && b.element(rows) != number {
        return refuse(
            "coral/conv-shift",
            "the kept inputs have fewer digits than the rows",
        );
    }
    let rows = b.convert(rows, number)?;
    b.bits_as(rows, bits)
}

/// `coral/conv-shift`: the inputs that each request keeps now, `[Q, T, W]`, from its rows of
/// `rows`, `[rows, W]`, and those that it kept before, `[Q, T, W]`. Nothing is
/// computed with, only copied, as bits. A request with fewer than `T` rows keeps the last of its
/// old ones, one without a state begins with zeros, and one past the live ones has zeros here.
///
/// # Errors
/// Shapes that do not fit.
pub fn shifted(
    b: &mut ModuleBuilder,
    rows: Val,
    kept: Val,
    runs: StateTables,
) -> Result<Val, EmitError> {
    let requests = requests(b, runs)?;
    let fits = matches!((b.shape(rows), b.shape(kept)), ([_, w], [q, _, own]) if w == own && *q == requests);
    if !fits {
        return refuse("coral/conv-shift", "not the kept inputs of each request");
    }
    let taps = b.shape(kept)[1];
    let own = as_kept(b, rows, b.element(kept))?;
    let old = started(b, kept, runs)?;
    let request = b.iota(Element::I32, &[requests], 0)?;
    let first = b.slice(runs.starts, 0, 0, requests)?;
    let end = b.slice(runs.starts, 0, 1, requests + 1)?;
    let len = b.binary(BinaryOperation::Subtract, end, first)?;
    let left = inputs(b, [old, own], [request, first, len], taps)?;
    let nobody = number(b, 0, Element::I32, &[requests])?;
    let live = b.compare(Order::Ne, runs.to, nobody)?;
    where_or_zero(b, live, left, &[0])
}

/// `coral/conv-step` and `coral/conv-shift` with the former's words: the rows `[rows, W]` behind
/// the inputs that each request kept, `[Q, T, W]`. Gives each row's result and the inputs that each
/// request keeps now, zeros for one past the live ones.
///
/// # Errors
/// Shapes or words that do not fit.
pub fn conv(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: Val,
    weight: Val,
    kept: Val,
    runs: StateTables,
) -> Result<(Val, Val), EmitError> {
    let z = sizes(b, words, rows, weight, kept)?;
    let left = shifted(b, rows, kept, runs)?;
    let n = b.shape(rows)[0];
    let own = as_kept(b, rows, b.element(kept))?;
    let old = started(b, kept, runs)?;
    let row = b.iota(Element::I32, &[n], 0)?;
    let owner = owners(b, runs.starts, n)?;
    let first = b.take_rows(runs.starts, owner)?;
    let place = b.binary(BinaryOperation::Subtract, row, first)?;
    let read = inputs(b, [old, own], [owner, first, place], z.taps + 1)?;

    let read = b.bits_as(read, z.kept)?;
    let read = b.convert(read, Element::F32)?;
    let weight = b.reshape(weight, &[z.channels, z.taps + 1])?;
    let weight = b.convert(weight, Element::F32)?;
    let weight = b.transpose(weight, &[1, 0])?;
    let weight = b.broadcast(weight, &[n, z.taps + 1, z.channels], &[1, 2])?;
    let sum = b.binary(BinaryOperation::Multiply, read, weight)?;
    let sum = b.reduce(Fold::Add, sum, &[1])?;
    let gate = sigmoid(b, sum)?;
    let result = b.binary(BinaryOperation::Multiply, sum, gate)?;
    Ok((b.convert(result, z.result)?, left))
}

/// `count` inputs one behind the other, `[N, count, W]`, from number `at[n]` of request
/// `request[n]`, whose first row is `first[n]`. A request's inputs are the `T` of its old state,
/// then its rows.
fn inputs(
    b: &mut ModuleBuilder,
    [old, own]: [Val; 2],
    [request, first, at]: [Val; 3],
    count: u64,
) -> Result<Val, EmitError> {
    let [requests, taps, channels] = *b.shape(old) else {
        return refuse("coral/conv-shift", "the old states are not kept inputs");
    };
    let n = b.shape(at)[0];
    let all = [n, count];
    let t = number(b, taps as i64, Element::I32, &all)?;
    let at = b.broadcast(at, &all, &[0])?;
    let step = b.iota(Element::I32, &all, 1)?;
    let at = b.binary(BinaryOperation::Add, at, step)?;

    let request = b.broadcast(request, &all, &[0])?;
    let kept_at = b.binary(BinaryOperation::Multiply, request, t)?;
    let kept_at = b.binary(BinaryOperation::Add, kept_at, at)?;
    let kept = b.reshape(old, &[requests * taps, channels])?;
    let kept = b.take_rows(kept, kept_at)?;

    let first = b.broadcast(first, &all, &[0])?;
    let row = b.binary(BinaryOperation::Subtract, at, t)?;
    let row = b.binary(BinaryOperation::Add, first, row)?;
    let own = b.take_rows(own, row)?;

    let is_old = b.compare(Order::Lt, at, t)?;
    let is_old = b.broadcast(is_old, &[n, count, channels], &[0, 1])?;
    b.select(is_old, kept, own)
}
