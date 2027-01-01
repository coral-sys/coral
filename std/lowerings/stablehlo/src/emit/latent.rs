//! Latent attention: a position of a pool is one row of numbers, the latent, then the part of the
//! key that is turned by the position, then padding that nobody writes or reads. One weight makes
//! every head's key and value of a latent, so all heads read the same pool.
//!
//! The pool is `[P, C, N]`: page, position in the page, numbers of a position. The pinned kernels
//! take it as `[P, C / 2, 2, N]`, the same bytes with the positions in pairs, and so it may lie at
//! a program's border. For DeepSeek-V2-Lite `N` is 640: 512 of the latent, 64 of the key and 64 of
//! padding, which make a position whole tiles of a chip's memory.
use super::pages::{each_its_own, places_of_rows, tables_fit, weights, KeyValuePages, AT_ONCE};
use crate::builder::{count, ModuleBuilder};
use crate::calls::{CallRole, PinnedCalls};
use crate::ir::{is_float, BinaryOperation, Element, Fold, Number, Order, Type, UnaryOperation, Val};
use crate::why::EmitError;

pub mod dealt;
#[cfg(test)]
pub(crate) mod tests;

fn refuse<T>(at: &'static str, why: &'static str) -> Result<T, EmitError> {
    Err(EmitError::Shape { at, why })
}

/// The sizes of a pool of latents.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct LatentPool {
    /// What its integers are the bits of.
    number: Element,
    /// Pages.
    pages: u64,
    /// Positions a page.
    page: u64,
    /// Numbers a position.
    wide: u64,
}

/// Pages, positions a page and numbers a position of a pool of latents of this shape, `[P, C, N]`
/// or `[P, C / 2, 2, N]`.
pub(crate) fn positions_of(shape: &[u64]) -> Option<[u64; 3]> {
    match *shape {
        [pages, page, wide] => Some([pages, page, wide]),
        [pages, pairs, 2, wide] => Some([pages, pairs.checked_mul(2)?, wide]),
        _ => None,
    }
}

/// The sizes of `pool`, whose positions an i32 can number.
fn pool_of(b: &ModuleBuilder, pool: Val, at: &'static str) -> Result<LatentPool, EmitError> {
    let number = match b.element(pool) {
        Element::U16 => Element::Bf16,
        Element::U32 => Element::F32,
        _ => return refuse(at, "the pool is no ui16 or ui32"),
    };
    let Some([pages, page, wide]) = positions_of(b.shape(pool)) else {
        return refuse(at, "the pool is not [pages, positions, numbers]");
    };
    match pages.checked_mul(page) {
        Some(n) if 0 < n && n <= i32::MAX as u64 => {}
        _ => return refuse(at, "the pool has no positions, or more than an i32 numbers"),
    }
    Ok(LatentPool {
        number,
        pages,
        page,
        wide,
    })
}

/// The pool with row `t`'s latent and key, `[rows, L]` and `[rows, K]`, at pool row `slots[t]`,
/// which is `C *` its page `+` its place there. A negative one stores nothing. No two rows have the
/// same one. They are integers as the pool is, the bits of their numbers, and what is found around
/// them, their position's padding first of all, is put back as it was: so every bit that is not
/// stored stays.
///
/// `once`: the program promises the compiler that no place is written twice, which is quicker on a
/// chip. Whoever says so has it from the launch, that no two live rows have one slot.
///
/// # Errors
/// Shapes that do not fit, or a latent or key that is a float.
pub fn keep(
    b: &mut ModuleBuilder,
    pool: Val,
    slots: Val,
    latents: Val,
    keys: Val,
    once: bool,
) -> Result<Val, EmitError> {
    const AT: &str = "keep-latent";
    let z = pool_of(b, pool, AT)?;
    let whole = b.shape(pool).to_vec();
    let [rows] = b.shape(slots)[..] else {
        return refuse(AT, "the slots are no list");
    };
    let mut stored = 0_u64;
    for part in [latents, keys] {
        if is_float(b.element(part)) {
            return refuse(
                AT,
                "a latent or key that is a float, whose bits the chips may change",
            );
        }
        match b.shape(part)[..] {
            [n, wide] if n == rows && b.element(part) == b.element(pool) => {
                stored = stored.saturating_add(wide);
            }
            _ => return refuse(AT, "the latents and keys are not the pool's"),
        }
    }
    if stored > z.wide {
        return refuse(AT, "a latent and a key that a position has no room for");
    }
    // Every negative number becomes -1 before a slot of 64 bits is cut to 32.
    let none = b.constant(Number::Int(-1), b.element(slots), &[rows])?;
    let slot = b.binary(BinaryOperation::Maximum, slots, none)?;
    let slot = b.convert(slot, Element::I32)?;
    let new = Row {
        latents,
        keys,
        stored,
        wide: z.wide,
    };
    let kept = if whole.len() == 4 {
        in_pairs(b, pool, slot, new, once)?
    } else {
        // Such a row finds the pool's first padding and puts it nowhere.
        let flat = b.reshape(pool, &[z.pages * z.page, z.wide])?;
        let found = b.take_rows(flat, slot)?;
        let line = new.over(b, found)?;
        if once {
            let slot = each_its_own(b, slot, rows)?;
            b.put_rows_all_differ(flat, slot, line)?
        } else {
            b.put_rows(flat, slot, line)?
        }
    };
    b.reshape(kept, &whole)
}

/// What each row stores at the front of a position of `wide` numbers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Row {
    latents: Val,
    keys: Val,
    /// How many numbers the two have.
    stored: u64,
    wide: u64,
}

impl Row {
    /// The positions `found`, `[rows, wide]`, with these numbers in front of their padding.
    fn over(self, b: &mut ModuleBuilder, found: Val) -> Result<Val, EmitError> {
        let mut line = vec![self.latents, self.keys];
        if self.stored < self.wide {
            line.push(b.slice(found, 1, self.stored, self.wide)?);
        }
        b.concatenate(&line, 1)
    }
}

/// `pool`, `[P, C / 2, 2, N]`, as `[P * C / 2, 2, N]` with `new` at the positions `slot`, -1 for a
/// row that stores nothing.
///
/// **Whole pairs are put back, and no position by itself**: for that the pool would have to lie as
/// a list of positions, and on a chip, whose memory has the last two dimensions in tiles, that is
/// another array and a second pool. Two rows of a step may be the two positions of one pair. Each
/// of them brings the other's numbers along, so both put the same there, and it does not matter
/// whose stays. **With `once` no place may come twice**: of two such rows the one with the pair's
/// first position puts it back for both, and the other stores nothing. Each row that stores nothing
/// has a place of its own outside the pool.
fn in_pairs(
    b: &mut ModuleBuilder,
    pool: Val,
    slot: Val,
    new: Row,
    once: bool,
) -> Result<Val, EmitError> {
    let [pages, pairs, _, wide] = b.shape(pool)[..] else {
        return refuse("keep-latent", "the positions of the pool are not in pairs");
    };
    let rows = b.shape(slot)[0];
    let flat = b.reshape(pool, &[pages * pairs, 2, wide])?;
    // -1 becomes a pair far behind the last one.
    let one = b.constant(Number::Int(1), Element::I32, &[rows])?;
    let both_at = b.binary(BinaryOperation::ShiftRightLogical, slot, one)?;
    let found = b.take_rows(flat, both_at)?;
    let half = |b: &mut ModuleBuilder, k: u64| {
        let x = b.slice(found, 1, k, k + 1)?;
        b.reshape(x, &[rows, wide])
    };
    let (first, second) = (half(b, 0)?, half(b, 1)?);
    let halves = halves_of(b, slot)?;
    let is_second = b.broadcast(halves.is_second, &[rows, wide], &[0])?;
    let own = b.select(is_second, second, first)?;
    let line = new.over(b, own)?;

    let is_new = b.broadcast(halves.has_other, &[rows, wide], &[0])?;
    let brought = b.take_rows(line, halves.other)?;
    let stands = b.select(is_second, first, second)?;
    let beside = b.select(is_new, brought, stands)?;

    let mut both = vec![];
    for (when_second, when_first) in [(beside, line), (line, beside)] {
        let x = b.select(is_second, when_second, when_first)?;
        both.push(b.reshape(x, &[rows, 1, wide])?);
    }
    let both = b.concatenate(&both, 1)?;
    if !once {
        return b.put_rows(flat, both_at, both);
    }
    let at = places_once(b, slot, both_at, halves)?;
    b.put_rows_all_differ(flat, at, both)
}

/// Where a row stands in its pair of positions, and the row of the step that has the other one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Halves {
    /// `[rows]`: its position is the pair's second.
    is_second: Val,
    /// `[rows]`: the row of the step that stores the other position; -1 where none does.
    other: Val,
    /// `[rows]`: whether one does.
    has_other: Val,
}

/// [`Halves`] of the positions `slot`, -1 for a row that stores nothing.
fn halves_of(b: &mut ModuleBuilder, slot: Val) -> Result<Halves, EmitError> {
    let rows = b.shape(slot)[0];
    let one = b.constant(Number::Int(1), Element::I32, &[rows])?;
    let is_second = b.binary(BinaryOperation::And, slot, one)?;
    let is_second = b.compare(Order::Eq, is_second, one)?;
    let other = b.binary(BinaryOperation::Xor, slot, one)?;
    let table = [rows, rows];
    let other = b.broadcast(other, &table, &[0])?;
    let all = b.broadcast(slot, &table, &[1])?;
    let is_other = b.compare(Order::Eq, all, other)?;
    let row = b.iota(Element::I32, &table, 1)?;
    let nobody = b.constant(Number::Int(-1), Element::I32, &table)?;
    let whose = b.select(is_other, row, nobody)?;
    let other = b.reduce(Fold::Maximum, whose, &[1])?;
    let zero = b.constant(Number::Int(0), Element::I32, &[rows])?;
    let has_other = b.compare(Order::Ge, other, zero)?;
    Ok(Halves {
        is_second,
        other,
        has_other,
    })
}

/// The pairs `both_at` that the rows put back, no two the same: a row whose pair another one puts
/// back, and one that stores nothing, has a negative number of its own.
fn places_once(
    b: &mut ModuleBuilder,
    slot: Val,
    both_at: Val,
    halves: Halves,
) -> Result<Val, EmitError> {
    let rows = b.shape(slot)[0];
    let zero = b.constant(Number::Int(0), Element::I32, &[rows])?;
    let none = b.constant(Number::Int(-1), Element::I32, &[rows])?;
    let stores = b.compare(Order::Ge, slot, zero)?;
    let at = b.select(stores, both_at, none)?;
    let yields = b.binary(BinaryOperation::And, halves.is_second, halves.has_other)?;
    let at = b.select(yields, none, at)?;
    each_its_own(b, at, rows)
}

/// The words of `coral/mla-attend-latent`, one place a row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Words {
    heads: u64,
    /// Numbers of a head's query and key that do not turn.
    nope: u64,
    /// Those that do, after them.
    rope: u64,
    latent: u64,
    /// Numbers of a head's value.
    value: u64,
    /// The scores are multiplied by the square of this quotient.
    gain: (i64, u64),
}

const AT: &str = "attend-latent";

fn words_of(words: &[u64], pool: LatentPool) -> Result<Words, EmitError> {
    let [1, heads, nope, rope, latent, value, over, under, format] = *words else {
        return refuse(AT, "the words are not those of one place a row");
    };
    let sizes = [heads, nope, rope, latent, value, over, under];
    let (Ok(over), true) = (i64::try_from(over), sizes.iter().all(|n| *n > 0)) else {
        return refuse(
            AT,
            "a size of nothing, or a gain of more digits than are kept",
        );
    };
    if format != u64::from(pool.number == Element::F32) {
        return refuse(AT, "the pool has another number format");
    }
    if latent.checked_add(rope).is_none_or(|n| n > pool.wide) {
        return refuse(
            AT,
            "a position of the pool has no room for a latent and a key",
        );
    }
    Ok(Words {
        heads,
        nope,
        rope,
        latent,
        value,
        gain: (over, under),
    })
}

/// What an attention over latents reads beside its pool.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LatentAsks {
    /// `[rows, H * nope]`: the part of each head's query that does not turn.
    pub stays: Val,
    /// `[rows, H * rope]`: the part that is turned already.
    pub turned: Val,
    /// `[H * (nope + value), L]`: of each head the rows that make its key, then those that make its
    /// value.
    pub weight: Val,
}

/// `coral/mla-attend-latent` with these words for each row: over the positions of its request up to
/// its own. The pool is only read.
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
    let of = |element, shape: &[u64]| Type {
        element,
        shape: shape.to_vec(),
    };
    let query = of(z.number, &[rows, w.heads, w.nope + w.rope]);
    let result = of(z.number, &[rows, w.heads, w.value]);
    let weight = b.ty(asks.weight).clone();
    let pairs = of(b.element(over.pool), &[z.pages, z.page / 2, 2, z.wide]);
    let mut inputs = vec![query, weight, pairs];
    inputs.extend([over.pages, over.lens, over.starts].map(|v| b.ty(v).clone()));
    // A score is multiplied by the square of the gain, which no type says. The root by which it is
    // divided is that of a query's length.
    let gain = [("gain", w.gain.0 as u64, w.gain.1)];
    let role = CallRole::AttendLatentRead;
    let call = calls.fitting(role, &gain, &inputs, &[result])?;
    if let (true, Some(call)) = (z.page.is_multiple_of(2), call) {
        let query = by_head(b, w, asks)?;
        let pool = b.reshape(over.pool, &[z.pages, z.page / 2, 2, z.wide])?;
        let (
            weight,
            KeyValuePages {
                pages,
                lens,
                starts,
                ..
            },
        ) = (asks.weight, over);
        let out = b.pinned_call(call, &[query, weight, pool, pages, lens, starts])?;
        return b.reshape(out[0], &[rows, w.heads * w.value]);
    }
    plain(b, z, w, asks, over, AT_ONCE)
}

/// Both parts of each head's query one behind the other, `[rows, H, nope + rope]`, as the pinned
/// kernels take them.
fn by_head(b: &mut ModuleBuilder, w: Words, asks: LatentAsks) -> Result<Val, EmitError> {
    let rows = b.shape(asks.stays)[0];
    let stays = b.reshape(asks.stays, &[rows, w.heads, w.nope])?;
    let turned = b.reshape(asks.turned, &[rows, w.heads, w.rope])?;
    b.concatenate(&[stays, turned], 2)
}

/// The sizes of the pool, the words and the number of rows, once all shapes fit.
fn fits(
    b: &ModuleBuilder,
    words: &[u64],
    asks: LatentAsks,
    over: KeyValuePages,
) -> Result<(LatentPool, Words, u64), EmitError> {
    let z = pool_of(b, over.pool, AT)?;
    let w = words_of(words, z)?;
    tables_fit(b, over, z.page)?;
    let Some(&rows) = b.shape(asks.stays).first().filter(|n| **n > 0) else {
        return refuse(AT, "no rows");
    };
    let made = w.nope.checked_add(w.value);
    let sizes = [
        Some(rows),
        w.heads.checked_mul(w.nope),
        w.heads.checked_mul(w.rope),
        made.and_then(|n| w.heads.checked_mul(n)),
        w.heads.checked_mul(w.value),
    ];
    let [Some(rows), Some(stays), Some(turned), Some(made), Some(_)] = sizes else {
        return refuse(AT, "more numbers than 64 bits count");
    };
    for (x, shape) in [
        (asks.stays, [rows, stays]),
        (asks.turned, [rows, turned]),
        (asks.weight, [made, w.latent]),
    ] {
        if b.shape(x) != shape || b.element(x) != z.number {
            return refuse(
                AT,
                "a query or the weight is not the words' or not the pool's",
            );
        }
    }
    Ok((z, w, rows))
}

/// The query of each row and head as it meets a position, in f32, and the rows of the weight that
/// make each head's value: the weight is applied to the query and to the weighed latents, which is
/// the same over the reals as to make every head's keys and values.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Meets {
    /// `[H, rows, L]`: what meets a latent.
    latents: Val,
    /// `[rows, H, K]`: what meets a turned key.
    keys: Val,
    /// `[H, V, L]`.
    for_values: Val,
}

fn meets_of(b: &mut ModuleBuilder, w: Words, asks: LatentAsks) -> Result<Meets, EmitError> {
    let rows = b.shape(asks.stays)[0];
    let weight = b.convert(asks.weight, Element::F32)?;
    let weight = b.reshape(weight, &[w.heads, w.nope + w.value, w.latent])?;
    let for_keys = b.slice(weight, 1, 0, w.nope)?;
    let for_values = b.slice(weight, 1, w.nope, w.nope + w.value)?;
    let stays = b.convert(asks.stays, Element::F32)?;
    let stays = b.reshape(stays, &[rows, w.heads, w.nope])?;
    let latents = b.dot(stays, for_keys, (&[1], &[0]), (&[2], &[1]), Element::F32)?;
    let turned = b.convert(asks.turned, Element::F32)?;
    let keys = b.reshape(turned, &[rows, w.heads, w.rope])?;
    Ok(Meets {
        latents,
        keys,
        for_values,
    })
}

/// Each head's values out of the weighed latents `mixed`, `[rows, H, L]`: `[rows, H, V]` in f32.
fn values_of(b: &mut ModuleBuilder, meets: Meets, mixed: Val) -> Result<Val, EmitError> {
    let (batch, inner) = ((&[1][..], &[0][..]), (&[2][..], &[2][..]));
    let out = b.dot(mixed, meets.for_values, batch, inner, Element::F32)?;
    b.transpose(out, &[1, 0, 2])
}

/// How many rows go at a time, that have `at_once` bytes of latents, `listed` pages each.
fn rows_at_once(z: LatentPool, listed: u64, rows: u64, at_once: u64) -> u64 {
    let a_row = count(&[listed, z.page, z.wide, 4]);
    (at_once / a_row.unwrap_or(u64::MAX).max(1)).clamp(1, rows)
}

/// [`attend`] by plain operations, as many rows at a time as have `at_once` bytes of latents, all
/// in f32 but the last rounding.
fn plain(
    b: &mut ModuleBuilder,
    z: LatentPool,
    w: Words,
    asks: LatentAsks,
    over: KeyValuePages,
    at_once: u64,
) -> Result<Val, EmitError> {
    let rows = b.shape(asks.stays)[0];
    let listed = b.shape(over.pages)[1];
    let (own, _, pages) = places_of_rows(b, over, rows)?;
    let meets = meets_of(b, w, asks)?;
    let step = rows_at_once(z, listed, rows, at_once);
    let mut parts = vec![];
    let mut from = 0;
    while from < rows {
        let to = rows.min(from + step);
        let of = [
            b.slice(meets.latents, 1, from, to)?,
            b.slice(meets.keys, 0, from, to)?,
        ];
        let own = b.slice(own, 0, from, to)?;
        let pages = b.slice(pages, 0, from, to)?;
        parts.push(some_rows(b, z, w, of, [own, pages], over.pool)?);
        from = to;
    }
    let mixed = b.concatenate(&parts, 0)?;
    let out = values_of(b, meets, mixed)?;
    let out = b.convert(out, z.number)?;
    b.reshape(out, &[rows, w.heads * w.value])
}

/// Which of the `places` positions of its request each of `n` rows sees, `[n, places]`: those up to
/// its own.
fn up_to(b: &mut ModuleBuilder, own: Val, places: u64) -> Result<Val, EmitError> {
    let n = b.shape(own)[0];
    let at = b.iota(Element::I32, &[n, places], 1)?;
    let last = b.broadcast(own, &[n, places], &[0])?;
    b.compare(Order::Le, at, last)
}

/// For `n` rows, row `i` at position `own[i]` of the request with the pages `pages[i]`, and each
/// head the sum of the latents weighed by the softmax of its scores: `[n, H, L]`.
fn some_rows(
    b: &mut ModuleBuilder,
    z: LatentPool,
    w: Words,
    meets: [Val; 2],
    [own, pages]: [Val; 2],
    pool: Val,
) -> Result<Val, EmitError> {
    let places = b.shape(pages)[1] * z.page;
    let seen = up_to(b, own, places)?;
    let (scores, latents) = scored(b, z, w, meets, pages, seen, pool)?;
    let every = b.shape(scores).to_vec();
    let scores = b.reshape(scores, &[every[0], every[1], 1, places])?;
    let shares = weights(b, scores, seen)?;
    let shares = b.reshape(shares, &every)?;
    b.dot(shares, latents, (&[0], &[0]), (&[2], &[1]), Element::F32)
}

/// The scores of each of `n` rows and head against each position of the pages `pages[i]`,
/// `[n, H, places]`, and the latents there, `[n, places, L]`, both in f32. Positions that are not
/// `seen` have zeros in place of what stands there.
fn scored(
    b: &mut ModuleBuilder,
    z: LatentPool,
    w: Words,
    [meets, turned]: [Val; 2],
    pages: Val,
    seen: Val,
    pool: Val,
) -> Result<(Val, Val), EmitError> {
    let (n, places) = (b.shape(seen)[0], b.shape(seen)[1]);
    // What is not seen is 0 from here on: nobody may have written it, and 0 times a NaN is a NaN.
    let kept = b.take_rows(pool, pages)?;
    let kept = b.reshape(kept, &[n, places, z.wide])?;
    let kept = b.slice(kept, 2, 0, w.latent + w.rope)?;
    let shape = b.shape(kept).to_vec();
    let there = b.broadcast(seen, &shape, &[0, 1])?;
    let zero = b.constant(Number::Int(0), b.element(kept), &shape)?;
    let kept = b.select(there, kept, zero)?;
    let kept = b.bits_as(kept, z.number)?;
    let kept = b.convert(kept, Element::F32)?;
    let latents = b.slice(kept, 2, 0, w.latent)?;
    let keys = b.slice(kept, 2, w.latent, w.latent + w.rope)?;

    let by_latent = b.dot(meets, latents, (&[1], &[0]), (&[2], &[2]), Element::F32)?;
    let by_key = b.dot(turned, keys, (&[0], &[0]), (&[2], &[2]), Element::F32)?;
    let every = [n, w.heads, places];
    let mut scores = b.binary(BinaryOperation::Add, by_latent, by_key)?;
    let gain = b.constant(Number::Ratio(w.gain.0, w.gain.1), Element::F32, &every)?;
    for _ in 0..2 {
        scores = b.binary(BinaryOperation::Multiply, scores, gain)?;
    }
    let length = Number::Int((w.nope + w.rope) as i64);
    let root = b.constant(length, Element::F32, &every)?;
    let root = b.unary(UnaryOperation::Sqrt, root)?;
    let scores = b.binary(BinaryOperation::Divide, scores, root)?;
    Ok((scores, latents))
}
