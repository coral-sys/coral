//! `coral/attention` in which every place of an item sees every place of it: a picture's patches.
//! The keys and the values are of this very step, so no pool and no table takes part. And
//! `coral/attention-rows`, the same for some of the places: what one chip computes where a plan
//! cuts a picture by its patches.
//!
//! **Memory.** The scores of `H` heads over `P` places are `H * P * P` numbers in f32: 1 GiB for
//! the 16 heads and 4,096 patches of Gemma 3's encoder. So the queries go in runs of as many places
//! as have 64 MiB of scores, 256 there. That is about speed: a v6e chip has 128 MiB of fast memory,
//! and the scores of a run have to stand in it beside what the softmax makes of them. With runs of
//! 512 they went through the main memory, and an attention took 2.3 times as many cycles by the
//! compiler's own estimate.
use super::OperatorInput;
use crate::builder::{count, ModuleBuilder};
use crate::ir::{BinaryOperation, Element, Fold, Number, UnaryOperation, Val};
use crate::why::EmitError;

#[cfg(test)]
pub(crate) mod tests;

/// The bytes of scores that stand in memory at once, at the most, if more than one place's do:
/// 64 MiB.
const AT_ONCE: u64 = 1 << 26;

fn refuse<T>(why: &'static str) -> Result<T, EmitError> {
    let at = "attend together";
    Err(EmitError::Shape { at, why })
}

/// `coral/attention` with the mask word 0 for `rows` items: `inputs` are the queries, the keys and
/// the values, each `[rows, places * heads * dim]`, the queries only one of `parts` equal runs of
/// the places. The result is of the places of the queries.
///
/// # Errors
/// Any other mask, a window, marks, fewer key heads than query heads, or shapes that do not fit.
pub fn attend(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    parts: u64,
    inputs: &[OperatorInput],
) -> Result<Val, EmitError> {
    in_runs(b, words, [rows, parts], inputs, AT_ONCE)
}

/// `coral/attention-rows`, words rows, places, heads, key heads, numbers a head, format, for
/// `items` items: the queries `[items, rows * heads * dim]` over the keys and the values of all
/// places, `[items, places * heads * dim]`.
///
/// # Errors
/// Fewer key heads than query heads, or shapes that do not fit.
pub fn attend_rows(
    b: &mut ModuleBuilder,
    words: &[u64],
    items: u64,
    inputs: &[OperatorInput],
) -> Result<Val, EmitError> {
    rows_in_runs(b, words, items, inputs, AT_ONCE)
}

/// [`attend_rows`], as many queries at a time as have `at_once` bytes of scores.
fn rows_in_runs(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
    at_once: u64,
) -> Result<Val, EmitError> {
    let &[asked, places, heads, kv_heads, dim, stored] = words else {
        return refuse("not six words");
    };
    if kv_heads != heads {
        return refuse("fewer key heads than query heads");
    }
    let sizes = Sizes {
        rows,
        asked,
        places,
        heads,
        dim,
    };
    sizes.over_all(b, stored, inputs, at_once)
}

/// [`attend`], as many places at a time as have `at_once` bytes of scores.
fn in_runs(
    b: &mut ModuleBuilder,
    words: &[u64],
    [rows, parts]: [u64; 2],
    inputs: &[OperatorInput],
    at_once: u64,
) -> Result<Val, EmitError> {
    let &[places, heads, kv_heads, dim, mask, window, skip, stored] = words else {
        return refuse("not eight words");
    };
    if (mask, window, skip) != (0, 0, 0) {
        return refuse("a mask, a window or marks: here every place sees every place");
    }
    if kv_heads != heads {
        return refuse("fewer key heads than query heads");
    }
    if parts == 0 || !places.is_multiple_of(parts) {
        return refuse("queries of no equal parts of the places");
    }
    let sizes = Sizes {
        rows,
        asked: places / parts,
        places,
        heads,
        dim,
    };
    sizes.over_all(b, stored, inputs, at_once)
}

/// The sizes of an attention over all places.
struct Sizes {
    /// The items.
    rows: u64,
    /// The places that ask.
    asked: u64,
    /// The places that all of them see.
    places: u64,
    heads: u64,
    /// The numbers of a head.
    dim: u64,
}

impl Sizes {
    /// The attention of the queries over all keys and values, in runs of as many queries as have
    /// `at_once` bytes of scores.
    fn over_all(
        &self,
        b: &mut ModuleBuilder,
        stored: u64,
        inputs: &[OperatorInput],
        at_once: u64,
    ) -> Result<Val, EmitError> {
        let &Sizes {
            rows,
            asked,
            places,
            heads,
            dim,
        } = self;
        let &[q, k, v] = inputs else {
            return refuse("not three inputs");
        };
        let of = |places: u64| count(&[places, heads, dim]);
        let (Some(own), Some(all), Ok(root_of)) = (of(asked), of(places), i64::try_from(dim))
        else {
            return refuse("more elements than are counted");
        };
        if own == 0 || all == 0 || rows == 0 {
            return refuse("no places, no heads or no numbers");
        }
        let number = super::dense::format("attend together", stored)?;
        let mut by_head = |x: OperatorInput, places: u64, length: u64| match x {
            OperatorInput::Rows(x) if b.shape(x) == [rows, length] && b.element(x) == number => {
                b.reshape(x, &[rows, places, heads, dim])
            }
            _ => refuse("an input is no row of the words' length and format for each item"),
        };
        let q = by_head(q, asked, own)?;
        let (k, v) = (by_head(k, places, all)?, by_head(v, places, all)?);

        let a_place = count(&[rows, heads, places, Element::F32.bytes()]).unwrap_or(u64::MAX);
        let step = (at_once / a_place).clamp(1, asked);
        let mut runs = vec![];
        let mut from = 0;
        while from < asked {
            let to = asked.min(from + step);
            let q = b.slice(q, 1, from, to)?;
            let out = some_places(b, [q, k, v], root_of)?;
            runs.push(b.reshape(out, &[rows, to - from, heads * dim])?);
            from = to;
        }
        let all = b.concatenate(&runs, 1)?;
        b.reshape(all, &[rows, own])
    }
}

/// The attention of the queries `[rows, n, heads, dim]` over all keys and values,
/// `[rows, places, heads, dim]`, in the order of the queries.
fn some_places(b: &mut ModuleBuilder, [q, k, v]: [Val; 3], root_of: i64) -> Result<Val, EmitError> {
    let number = b.element(q);
    // `[rows, heads, n, places]`.
    let scores = b.dot(q, k, (&[0, 2], &[0, 2]), (&[3], &[3]), Element::F32)?;
    let every = b.shape(scores).to_vec();
    let root = b.constant(Number::Int(root_of), Element::F32, &every)?;
    let root = b.unary(UnaryOperation::Sqrt, root)?;
    let scores = b.binary(BinaryOperation::Divide, scores, root)?;

    let most = b.reduce(Fold::Maximum, scores, &[3])?;
    let most = b.broadcast(most, &every, &[0, 1, 2])?;
    let scores = b.binary(BinaryOperation::Subtract, scores, most)?;
    let weights = b.unary(UnaryOperation::Exponential, scores)?;
    let total = b.reduce(Fold::Add, weights, &[3])?;
    let total = b.broadcast(total, &every, &[0, 1, 2])?;
    let weights = b.binary(BinaryOperation::Divide, weights, total)?;

    let weights = b.convert(weights, number)?;
    let out = b.dot(weights, v, (&[0, 1], &[0, 2]), (&[3], &[1]), Element::F32)?;
    let out = b.convert(out, number)?;
    b.transpose(out, &[0, 2, 1, 3])
}
