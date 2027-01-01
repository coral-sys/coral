//! **Latent attention over a pool whose pages are dealt to the chips.** Chip `k` of `n` has the
//! pages from `k P / n` on, `P / n` of them. A request's pages may lie anywhere, all on one chip or
//! spread over all.
//!
//! A softmax over all positions is one over the chips' own, put together: for a head and a row let
//! chip `k` have the scores `s_j` for the positions that it has and that the row sees. It gives
//!
//! 1. `m_k`, the largest of them, or the least finite f32 where it has none; minus infinity from a
//!    kernel does as well, since only its difference from a larger number is used;
//! 2. `t_k`, the sum of `exp(s_j - m_k)`, and
//! 3. `v_k`, the sum of `exp(s_j - m_k)` times the value at `j`; both 0 where it has none.
//!
//! With `m` the largest `m_k` and `f_k = exp(m_k - m)` the attention is the sum of `f_k v_k` over
//! the sum of `f_k t_k`. So a maximum and a sum cross the chips, `value + 1` numbers a head and
//! row, and every chip has the whole result, the same.
//!
//! **No infinity is made here, and nothing is divided by nothing.** The least f32 is
//! `-(2^128 - 2^104)`: for every `m` up to 2^102 in size, more than any score of finite 16-bit
//! numbers that a model has, `m_k - m` is rounded to that same number, or lies above it, and its
//! exponential is 0. A row that some chip sees has a sum of the weights of at least 1, since the
//! largest score of all has the weight 1. A row that none sees is none of the step's: its sum is
//! exactly 0, it is divided by 1 in place of that, and hands on zeros.
use super::super::pages::{places_of_rows, KeyValuePages, AT_ONCE};
use super::{
    by_head, fits, keep, meets_of, pool_of, refuse, rows_at_once, scored, up_to, values_of,
    LatentAsks, LatentPool, Words, AT,
};
use crate::builder::ModuleBuilder;
use crate::calls::{CallRole, PinnedCalls};
use crate::emit::dense::{from_the_part, within};
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Type, UnaryOperation, Val};
use crate::layout::Cut;
use crate::why::EmitError;

#[cfg(test)]
mod tests;

/// What a chip gives of each row's attention, all in f32.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ChipsPart {
    /// `[rows, H]`: the largest score of the chip's positions; the least finite f32 where it has
    /// none.
    pub most: Val,
    /// `[rows, H]`: the sum of the weights, each `exp(score - most)`.
    pub total: Val,
    /// `[rows, H, V]`: the sum of the values, weighed so.
    pub values: Val,
}

/// The chip's part of the pool with row `t`'s latent and key at row `slots[t]` of the whole pool,
/// if the chip has it: the seven others write nothing. A negative slot stores nothing on any.
///
/// # Errors
/// As [`keep`], and more than 2^30 positions in all.
pub fn keep_own(
    b: &mut ModuleBuilder,
    pool: Val,
    slots: Val,
    latents: Val,
    keys: Val,
    once: bool,
) -> Result<Val, EmitError> {
    let z = pool_of(b, pool, "keep-latent")?;
    let chips = b.chips();
    let slots = from_the_part(b, slots, z.pages * z.page, chips)?;
    let here = within(b, slots, z.pages * z.page)?;
    let Type { element, shape } = b.ty(slots).clone();
    let nowhere = b.constant(Number::Int(-1), element, &shape)?;
    let slots = b.select(here, slots, nowhere)?;
    keep(b, pool, slots, latents, keys, once)
}

/// `coral/mla-attend-latent` with these words, all heads of it, for each row: over the positions of
/// its request up to its own, of which `over.pool` is the chip's own part. The tables name pages of
/// the whole pool. Every chip gets the whole result.
///
/// # Errors
/// Shapes or words that do not fit.
pub fn attend(
    b: &mut ModuleBuilder,
    words: &[u64],
    asks: LatentAsks,
    over: KeyValuePages,
    calls: &PinnedCalls,
) -> Result<Val, EmitError> {
    let (z, w, rows) = fits(b, words, asks, over)?;
    let share = match pinned_share(b, z, w, asks, over, calls)? {
        Some(share) => share,
        None => own_share(b, z, w, asks, over, AT_ONCE)?,
    };
    let out = together(b, share)?;
    let out = b.convert(out, z.number)?;
    b.reshape(out, &[rows, w.heads * w.value])
}

/// The chip's share by a pinned kernel, if `calls` has one for these sizes. It takes the tables as
/// they are, with the pages' numbers in the whole pool, and the number of the chip.
fn pinned_share(
    b: &mut ModuleBuilder,
    z: LatentPool,
    w: Words,
    asks: LatentAsks,
    over: KeyValuePages,
    calls: &PinnedCalls,
) -> Result<Option<ChipsPart>, EmitError> {
    let rows = b.shape(asks.stays)[0];
    let of = |element, shape: &[u64]| Type {
        element,
        shape: shape.to_vec(),
    };
    let pairs = [z.pages, z.page / 2, 2, z.wide];
    let mut inputs = vec![
        of(z.number, &[rows, w.heads, w.nope + w.rope]),
        b.ty(asks.weight).clone(),
        of(b.element(over.pool), &pairs),
    ];
    inputs.extend([over.pages, over.lens, over.starts].map(|v| b.ty(v).clone()));
    inputs.push(of(Element::I32, &[]));
    let a_head = of(Element::F32, &[rows, w.heads]);
    let values = of(Element::F32, &[rows, w.heads, w.value]);
    let outputs = [a_head.clone(), a_head, values];
    let gain = [("gain", w.gain.0 as u64, w.gain.1)];
    let call = calls.fitting(CallRole::AttendLatentPart, &gain, &inputs, &outputs)?;
    let (true, Some(call)) = (z.page.is_multiple_of(2), call) else {
        return Ok(None);
    };
    let query = by_head(b, w, asks)?;
    let pool = b.reshape(over.pool, &pairs)?;
    let chip = b.part_index(b.chips())?;
    let (weight, pages) = (asks.weight, over.pages);
    let given = [query, weight, pool, pages, over.lens, over.starts, chip];
    let made = b.pinned_call(call, &given)?;
    let [most, total, values] = made[..] else {
        return refuse(AT, "a kernel that gives other than the three parts");
    };
    Ok(Some(ChipsPart {
        most,
        total,
        values,
    }))
}

/// The chip's share by plain operations, as many rows at a time as have `at_once` bytes of latents.
fn own_share(
    b: &mut ModuleBuilder,
    z: LatentPool,
    w: Words,
    asks: LatentAsks,
    over: KeyValuePages,
    at_once: u64,
) -> Result<ChipsPart, EmitError> {
    let (rows, chips) = (b.shape(asks.stays)[0], b.chips());
    let listed = b.shape(over.pages)[1];
    let (own, _, pages) = places_of_rows(b, over, rows)?;
    let pages = from_the_part(b, pages, z.pages, chips)?;
    let here = within(b, pages, z.pages)?;
    let meets = meets_of(b, w, asks)?;
    let step = rows_at_once(z, listed, rows, at_once);
    let mut parts = [vec![], vec![], vec![]];
    let mut from = 0;
    while from < rows {
        let to = rows.min(from + step);
        let places = [to - from, listed, z.page];
        let of = [
            b.slice(meets.latents, 1, from, to)?,
            b.slice(meets.keys, 0, from, to)?,
        ];
        // A row sees a position up to its own whose page the chip has.
        let own = b.slice(own, 0, from, to)?;
        let before = up_to(b, own, listed * z.page)?;
        let here = b.slice(here, 0, from, to)?;
        let here = b.broadcast(here, &places, &[0, 1])?;
        let here = b.reshape(here, &[to - from, listed * z.page])?;
        let seen = b.binary(BinaryOperation::And, before, here)?;
        let pages = b.slice(pages, 0, from, to)?;
        let (scores, latents) = scored(b, z, w, of, pages, seen, over.pool)?;
        for (all, own) in parts.iter_mut().zip(weighed(b, scores, seen, latents)?) {
            all.push(own);
        }
        from = to;
    }
    let [most, total, mixed] = parts.each_ref().map(|all| b.concatenate(all, 0));
    let values = values_of(b, meets, mixed?)?;
    Ok(ChipsPart {
        most: most?,
        total: total?,
        values,
    })
}

/// The least finite f32, everywhere. No quotient of two 64-bit integers is so large, so it is made
/// of its bits.
fn least(b: &mut ModuleBuilder, shape: &[u64]) -> Result<Val, EmitError> {
    let bits = b.constant(Number::Int(0xFF7F_FFFF), Element::U32, shape)?;
    b.bits_as(bits, Element::F32)
}

/// For `n` rows and each head the largest score of what is `seen`, the sum of the weights and the
/// sum of the latents weighed by them: `[n, H]`, `[n, H]` and `[n, H, L]`.
fn weighed(
    b: &mut ModuleBuilder,
    scores: Val,
    seen: Val,
    latents: Val,
) -> Result<[Val; 3], EmitError> {
    let every = b.shape(scores).to_vec();
    let seen = b.broadcast(seen, &every, &[0, 2])?;
    let never = least(b, &every)?;
    let scores = b.select(seen, scores, never)?;
    let most = b.reduce(Fold::Maximum, scores, &[2])?;
    let highest = b.broadcast(most, &every, &[0, 1])?;
    let below = b.binary(BinaryOperation::Subtract, scores, highest)?;
    let weights = b.unary(UnaryOperation::Exponential, below)?;
    let zero = b.constant(Number::Int(0), Element::F32, &every)?;
    let weights = b.select(seen, weights, zero)?;
    let total = b.reduce(Fold::Add, weights, &[2])?;
    let mixed = b.dot(weights, latents, (&[0], &[0]), (&[2], &[1]), Element::F32)?;
    Ok([most, total, mixed])
}

/// The attention of the whole out of what each chip has of it, `[rows, H, V]` in f32, on every
/// chip.
fn together(b: &mut ModuleBuilder, share: ChipsPart) -> Result<Val, EmitError> {
    let ChipsPart {
        most,
        total,
        values,
    } = share;
    let chips = b.chips();
    let [rows, heads, value] = b.shape(values)[..] else {
        return refuse(AT, "a chip's values are not [rows, heads, value]");
    };
    // The largest score of all chips.
    let each = b.reshape(most, &[rows, heads, 1])?;
    let all = b.all_gather(
        each,
        Cut {
            axis: 2,
            parts: chips,
        },
    )?;
    let highest = b.reduce(Fold::Maximum, all, &[2])?;
    let below = b.binary(BinaryOperation::Subtract, most, highest)?;
    let factor = b.unary(UnaryOperation::Exponential, below)?;
    // One sum has the weights behind the values.
    let total = b.reshape(total, &[rows, heads, 1])?;
    let both = b.concatenate(&[values, total], 2)?;
    let factor = b.broadcast(factor, &[rows, heads, value + 1], &[0, 1])?;
    let both = b.binary(BinaryOperation::Multiply, both, factor)?;
    let both = b.all_reduce(both, chips)?;
    let both = b.barrier(both)?;
    let values = b.slice(both, 2, 0, value)?;
    let total = b.slice(both, 2, value, value + 1)?;
    let total = b.reshape(total, &[rows, heads])?;
    let zero = b.constant(Number::Int(0), Element::F32, &[rows, heads])?;
    let one = b.constant(Number::Int(1), Element::F32, &[rows, heads])?;
    let nobodys = b.compare(Order::Eq, total, zero)?;
    let total = b.select(nobodys, one, total)?;
    let total = b.broadcast(total, &[rows, heads, value], &[0, 1])?;
    b.binary(BinaryOperation::Divide, values, total)
}
