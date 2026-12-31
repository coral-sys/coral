//! **How an H100 adds products of FP8 numbers** (`wgmma` over e4m3), and what a result may be for
//! it.
//!
//! A product whose row and weight are codes, with one scale for each 128 numbers, is a sum over
//! blocks of 128 terms. The unit adds a block from 0 in groups of 32. It cuts each product of the
//! group and the running sum, toward 0, 13 bits below the largest exponent among them; a product's
//! exponent is that of its two codes added, where a code below the smallest normal number, `2^-6`,
//! counts as that one, and a product with a 0 does not count. Of the new sum it keeps 14 digits,
//! cut toward 0 too: that shows at a block's end alone, since the next group cuts the running sum
//! as far or further. The kernel multiplies the block's sum by its two scales and adds the blocks
//! in 32 bits. NVIDIA promises none of this: it was measured (`h100-fp8-sums` of the trust list).
//!
//! So a right kernel stores this sum rounded, not the exact one. Mostly the two lie closer than the
//! last rounding. Where large terms cancel they do not: there the cuts are of the size of the
//! terms, and the operator's allowance is of that of the result. **A result is right within its
//! operator's allowance of the exact sum or of this one** ([`RefusedNumber::by_unit`]). The
//! allowance stays the exact result's, so no number may lie further off than any other operator's,
//! only from one of two known numbers.
//!
//! The judge has a code times its scale as one number, exact in `f64`. The codes come back from a
//! block's numbers up to a power of two, which moves neither the order of the exponents nor the
//! cut, but for the codes below `2^-6`: which ones those are is then open too. Where the block
//! leaves more than one reading, and they do not all give one sum, there is no second sum, and the
//! exact one alone counts: that takes a block with few codes, or one alone, or a group in which
//! small codes have the largest product.
use super::{int_at, par_map, quant, worked_out, Members, Op, OpArg, OpNode, Value};
use crate::judge::relation::{allowance, row_scales, is_claimed, Relation};
use crate::judge::stored::Elem;
use crate::policy::FP8_SUMS_ON;
use std::collections::BTreeMap;

/// The products that the unit adds at once.
const GROUP: usize = 32;
/// The terms of one sum of the unit: those that one scale of the row and one of the weight are for.
const BLOCK: usize = 128;
/// How far below the largest exponent of a group the unit cuts, and below its own exponent the new
/// sum.
const BITS: i32 = 13;
/// The exponents of the largest code, 448, of the smallest normal one and of the smallest of all: a
/// code is a whole number of those.
const LARGEST: i32 = 8;
const NORMAL: i32 = -6;
const LEAST: i32 = -9;

/// The exponent of `x`: that of the power of two at or below its size; the least of all for 0.
fn exponent(x: f64) -> i32 {
    if x == 0.0 {
        i32::MIN / 4
    } else {
        ((x.abs().to_bits() >> 52) as i32) - 1023
    }
}

/// `x` as an odd whole number and the power of two that it is multiplied by; `None` for 0, a number
/// below the normal ones and one that is none.
fn odd(x: f64) -> Option<(u64, i32)> {
    if !x.is_normal() {
        return None;
    }
    let whole = x.to_bits() & ((1 << 52) - 1) | 1 << 52;
    let twos = whole.trailing_zeros();
    Some((whole >> twos, exponent(x) - 52 + twos as i32))
}

fn common(mut a: u64, mut b: u64) -> u64 {
    while b > 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The codes of a block, up to a power of two that all of them share.
#[derive(Clone, Debug, PartialEq)]
struct Codes {
    x: Vec<f64>,
    /// Their scale.
    by: f64,
    /// The exponent that the smallest normal code has among `x`: the least that it can be and the
    /// most. They are one where the numbers say the power of two.
    small: [i32; 2],
}

/// **The codes of a block, and its scale**, from its numbers alone: each code has an odd part of at
/// most 15, since e4m3 has four digits. The scale is known up to a power of two, which goes into
/// the codes; the largest and the smallest code bound it.
///
/// `None` where the numbers are no codes with one scale, and where they leave a second reading: an
/// odd factor that all codes have may be the scale's as well. A block of zeros has the scale 1.
fn codes(x: &[f64]) -> Option<Codes> {
    let parts: Vec<Option<(u64, i32)>> = x.iter().map(|x| odd(*x)).collect();
    if parts.iter().zip(x).any(|(p, x)| p.is_none() && *x != 0.0) {
        return None;
    }
    let all = || parts.iter().flatten().map(|(whole, _)| *whole);
    let scale = all().fold(0, common);
    if scale == 0 {
        return Some(Codes {
            x: x.to_vec(),
            by: 1.0,
            small: [NORMAL; 2],
        });
    }
    let largest = all().max()? / scale;
    let another = (3..=15)
        .step_by(2)
        .any(|d| scale % d == 0 && largest * d <= 15);
    if largest > 15 || another || scale >= 1 << 24 {
        return None;
    }
    // Exact: the code has four digits.
    let code = |(x, part): (&f64, &Option<(u64, i32)>)| {
        part.map_or(0.0, |(whole, twos)| {
            ((whole / scale) as f64 * 2f64.powi(twos)).copysign(*x)
        })
    };
    let codes: Vec<f64> = x.iter().zip(&parts).map(code).collect();
    let most = codes.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
    // By how many powers of two the codes can be off: up until the largest one is 448 (the code
    // above it is no number), down until the last digit of one is the smallest code.
    let up = LARGEST - exponent(most) - i32::from(most > 1.75 * 2f64.powi(exponent(most)));
    let down = LEAST - parts.iter().flatten().map(|(_, twos)| *twos).min()?;
    (down <= up).then(|| Codes {
        x: codes,
        by: scale as f64,
        small: [NORMAL - up, NORMAL - down],
    })
}

/// `x` rounded to the 24 digits of an `f32`, whatever its size: the codes here are off by a power
/// of two.
fn short(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let unit = 2f64.powi(exponent(x) - 23);
    (x / unit).round_ties_even() * unit
}

/// `x` cut toward 0, `bits` below the exponent `of`.
fn cut(x: f64, of: i32, bits: i32) -> f64 {
    let unit = 2f64.powi(of - bits);
    (x / unit).trunc() * unit
}

/// What the unit makes of a block's products, `bits` below the largest exponent. `None` where that
/// is another one by each reading of the small codes.
fn block(x: &Codes, w: &Codes, bits: i32) -> Option<f64> {
    let (small_x, small_w) = (x.small, w.small);
    x.x.chunks(GROUP)
        .zip(w.x.chunks(GROUP))
        .try_fold(0.0, |sum, (x, w)| {
            // The largest one grows with either side's smallest normal code, so the least and the
            // most of them say it for all between.
            let [largest, most] = [0, 1].map(|s| {
                let counts = x.iter().zip(w).filter(|(x, w)| **x != 0.0 && **w != 0.0);
                counts
                    .map(|(x, w)| exponent(*x).max(small_x[s]) + exponent(*w).max(small_w[s]))
                    .fold(exponent(sum), i32::max)
            });
            if largest != most {
                return None;
            }
            if largest < -900 {
                return Some(0.0);
            }
            let all = cut(sum, largest, bits)
                + x.iter()
                    .zip(w)
                    .map(|(x, w)| cut(x * w, largest, bits))
                    .sum::<f64>();
            Some(if all == 0.0 {
                0.0
            } else {
                cut(all, exponent(all), bits)
            })
        })
}

/// The codes of each block of `x`; `None` where a block says none.
fn blocks(x: &[f64]) -> Option<Vec<Codes>> {
    x.chunks(BLOCK).map(codes).collect()
}

/// [`by_unit`] of a unit that cuts `bits` below the largest exponent, over the codes of both sides.
/// The row's scale comes first and the weight's goes into the sum with one rounding, as in the
/// kernel's 64-row tile; the 16-row tile takes them the other way round, which moves a last digit
/// of 32 bits.
fn summed(x: &[Codes], w: &[Codes], bits: i32) -> Option<f64> {
    x.iter().zip(w).try_fold(0.0, |sum, (x, w)| {
        Some(short(sum + short(block(x, w, bits)? * x.by) * w.by))
    })
}

/// **The sum of `x` times `w`, term by term, as an H100's kernels make it of FP8 numbers**, before
/// its last rounding. `None` where the numbers do not say it.
#[must_use]
pub fn by_unit(x: &[f64], w: &[f64]) -> Option<f64> {
    by_codes((x, &blocks(x)?), (w, &blocks(w)?)).map(|(sum, _)| sum)
}

/// [`by_unit`] where the codes of both sides are known, and the exact sum beside it.
fn by_codes(
    (x, x_codes): (&[f64], &[Codes]),
    (w, w_codes): (&[f64], &[Codes]),
) -> Option<(f64, f64)> {
    if x.len() != w.len() {
        return None;
    }
    let sum = summed(x_codes, w_codes, BITS)?;
    // The judge's own check of it: no further from the exact sum than such cuts can lead
    // ([`lost`]), and the 32-bit sums behind them.
    let exact: f64 = x.iter().zip(w).map(|(x, w)| x * w).sum();
    ((sum - exact).abs() <= lost(x_codes, w_codes) * (1.0 + 1.0 / 64.0)).then_some((sum, exact))
}

/// The most that the unit's sum of `x` times `w` may be off: in each group its products and the
/// running sum, each by less than `2^-13` of the largest of them, and the new sum by less than
/// `2^-13` of itself. A code below the smallest normal one counts as large as that one. The running
/// sum is the unit's own, which may be larger than the exact one by what was cut before.
fn lost(x: &[Codes], w: &[Codes]) -> f64 {
    let one = 2f64.powi(-BITS);
    let rate = (GROUP + 1) as f64 * one;
    let of = |(x, w): (&Codes, &Codes)| {
        let counts = |x: f64, of: &Codes| {
            if x == 0.0 {
                0.0
            } else {
                x.abs().max(2f64.powi(of.small[0]))
            }
        };
        let (mut sum, mut all) = (0.0f64, 0.0f64);
        for (a, b) in x.x.chunks(GROUP).zip(w.x.chunks(GROUP)) {
            let mut largest = sum.abs() + all;
            for (a, b) in a.iter().zip(b) {
                largest = largest.max(counts(*a, x) * counts(*b, w));
                sum += a * b;
            }
            all += rate * largest;
            all += one * (sum.abs() + all);
        }
        all * x.by * w.by
    };
    x.iter().zip(w).map(of).sum()
}

/// The numbers of an operator's operand by its place; `None` where it has none, or where they are
/// not exact: a cut jumps, so an operand that is known within a bound has no second sum.
pub type ReadOperand<'a, 'f> = &'f dyn Fn(usize) -> Option<&'a [f64]>;

/// The terms of element `i` of a product's result: its row and its row of the weight. `None` for an
/// operator that is no product, and for an expert whose matrix is not among the operands.
fn terms<'a>(op: &Op, of: ReadOperand<'a, '_>, i: usize) -> Option<(&'a [f64], &'a [f64])> {
    let row = of(0)?;
    match op {
        Op::Matmul { inner, out, .. } if *inner > 0 && *out > 0 => {
            let w = of(1).filter(|w| w.len() == inner * out)?;
            Some((
                row.chunks_exact(*inner).nth(i / out)?,
                w.chunks_exact(*inner).nth(i % out)?,
            ))
        }
        Op::ExpertProduct {
            words: p,
            chosen,
            parts,
            ..
        } if p.inner > 0 && p.out > 0 && *chosen > 0 => {
            // The operands may be those of several items, one behind the other.
            let (pick, o) = (i / p.out, i % p.out);
            let expert = usize::try_from(int_at(*of(1)?.get(pick)?).ok()?)
                .ok()
                .filter(|e| *e < p.experts)?;
            let mut blocks = (2..2 + parts)
                .filter_map(of)
                .flat_map(|part| part.chunks_exact(p.inner * p.out));
            let matrix = blocks.nth(expert.checked_sub(p.from)?)?;
            let row = row
                .chunks_exact(p.inner)
                .nth(if p.own { pick } else { pick / chosen })?;
            Some((row, matrix.chunks_exact(p.inner).nth(o)?))
        }
        _ => None,
    }
}

/// **A number that an operator's exact result refuses**, stored or of an inner step that no output
/// shows, and what is allowed there.
#[derive(Clone, Copy, Debug)]
pub struct RefusedNumber {
    /// Its place in the operator's result.
    pub element: usize,
    /// The number.
    pub got: f64,
    /// The exact result.
    pub exact: f64,
    /// How far from it a right one may lie.
    pub allowed: f64,
}

impl RefusedNumber {
    /// **The unit's sum, where the number lies within what is allowed of it**, for a product of FP8
    /// numbers: `None` where it lies further, where the operands say no such sum, and where their
    /// exact sum is not the result that the judge has: then these are not the element's own terms.
    #[must_use]
    pub fn by_unit(&self, op: &Op, operand: ReadOperand<'_, '_>) -> Option<f64> {
        if !(self.got.is_finite() && self.allowed.is_finite() && self.allowed > 0.0) {
            return None;
        }
        let (x, w) = terms(op, operand, self.element)?;
        let (exact, sizes) = x
            .iter()
            .zip(w)
            .map(|(x, w)| x * w)
            .fold((0.0, 0.0), |(s, z), t| (s + t, z + t.abs()));
        let own = (exact - self.exact).abs() <= sizes * 2f64.powi(-40);
        by_unit(x, w).filter(|sum| own && (self.got - sum).abs() <= self.allowed)
    }

    /// What a log says of a number that is right by the unit's `sum`.
    #[must_use]
    pub fn said(&self, op: &Op, sum: f64) -> String {
        let [far, share] = [self.exact, sum].map(|right| (self.got - right).abs() / self.allowed);
        format!(
            "right by an H100's own sum of FP8 numbers: {} element {}: {} beside the exact {}: {far:.4} of its allowance from that, {share:.4} from the unit's sum",
            op.id(),
            self.element,
            self.got,
            self.exact
        )
    }
}

/// **The units' sums of a product's refused numbers** ([`find_unit_sums`]).
#[derive(Clone, Debug, PartialEq)]
pub struct UnitSums {
    /// By element the unit's sum, where the exact one refuses the number and this one takes it:
    /// [`Value::other`].
    pub other: Vec<Option<f64>>,
    /// For each of them what a log says ([`RefusedNumber::said`]).
    pub said: Vec<String>,
}

/// **What the unit's own sums say of a product's numbers that its exact result refuses**: `got` is
/// stored as `elem` and judged by `rel`, and `value` is the exact result over the operands. Each
/// number that lies too far from its exact sum is asked by the unit's, with the allowance that it
/// had there. Both testers ask here, for a product whose row is FP8 numbers on such a card and for
/// nothing else; who asks says that it is one ([`CodedRows`]).
///
/// `None` where one number is right by neither sum: then the first verdict stands.
#[must_use]
pub fn find_unit_sums(
    op: &Op,
    rel: Relation,
    (elem, got): (Elem, &[u8]),
    value: &Value,
    operand: ReadOperand<'_, '_>,
    claimed: Option<&[bool]>,
) -> Option<UnitSums> {
    let Relation::Within { class, .. } = rel else {
        return None;
    };
    let width = usize::try_from(op.row_len()).ok()?.max(1);
    let scales = row_scales(&value.values, width, claimed);
    let mut sums = UnitSums {
        other: vec![None; value.values.len()],
        said: Vec::new(),
    };
    for (i, exact) in value
        .values
        .iter()
        .copied()
        .enumerate()
        .filter(|(i, _)| is_claimed(claimed, *i))
    {
        let got = elem.get(got, i)?;
        let allowed = allowance(class, elem, exact, scales[i / width])
            + value.also.get(i).copied().unwrap_or(0.0);
        if (got - exact).abs() <= allowed {
            continue;
        }
        let asked = RefusedNumber {
            element: i,
            got,
            exact,
            allowed,
        };
        let sum = asked.by_unit(op, operand)?;
        sums.said.push(asked.said(op, sum));
        sums.other[i] = Some(sum);
    }
    Some(sums)
}

/// **Where a unit's rows are FP8 numbers on a card that adds them in its own way.** Without one,
/// the default, every product is held to its exact sum alone.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CodedRows {
    /// Whether the card is one ([`FP8_SUMS_ON`]).
    on: bool,
    /// The input ports that hold codes with scales there.
    ports: Vec<usize>,
}

impl CodedRows {
    /// For a unit on the card `target`, such as `cuda:sm_90`, whose input ports `ports` hold codes
    /// with scales. Of any other card nothing is known, and the exact sum alone counts there.
    #[must_use]
    pub fn on(target: &str, ports: impl IntoIterator<Item = usize>) -> CodedRows {
        let on = target == FP8_SUMS_ON;
        CodedRows {
            on,
            ports: ports.into_iter().filter(|_| on).collect(),
        }
    }

    /// Whether the card is one.
    #[must_use]
    pub fn is_fp8_sums_card(&self) -> bool {
        self.on
    }

    /// Whether node `j` of `nodes` is a product whose row is such numbers: a port of codes, or what
    /// an FP8 quantizer gives that an output holds, by `held`. The codes of a quantizer that no
    /// output holds are not seen, and a cut jumps with them.
    ///
    /// The weight's own format is not asked here: where its numbers are no codes with one scale a
    /// block there is no such sum ([`by_unit`]), and the exact one alone counts. A weight of 16
    /// bits whose blocks happen to be such codes would get one; no product of the library has an
    /// FP8 row and such a weight.
    #[must_use]
    pub fn has(&self, nodes: &[OpNode], j: usize, held: impl Fn(usize) -> bool) -> bool {
        let product = matches!(nodes[j].op, Op::Matmul { .. } | Op::ExpertProduct { .. });
        let coded = match nodes[j].args.first() {
            Some(OpArg::Input(p)) => self.ports.contains(p),
            Some(OpArg::Body(b)) => matches!(nodes[*b].op, Op::QuantFp8(_)) && held(*b),
            None => false,
        };
        self.on && product && coded
    }
}

/// **By how much the card's own sums differ from the exact ones, at one item of a unit whose FP8
/// products no output shows** ([`shifts`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct CardShifts {
    /// By node, for the products of FP8 rows alone: for each number the card's sum less the exact
    /// one, 0 where the numbers do not say it.
    pub by: BTreeMap<usize, Vec<f64>>,
    /// How many of those numbers do not say it, so that the exact sum alone counts there.
    pub without: usize,
}

/// **The unit once more as the card makes it**: every product that `asks`, one of FP8 rows, has the
/// card's own sum, and what follows is worked out from that. Only the steps before such a product
/// are worked out. A step that an output holds has the numbers of `held`; an empty list is no
/// kernel's, and then nothing here hangs on one. `input` gives a port's members and `exact` a
/// node's exact value.
///
/// # Errors
/// An operator that refuses such an operand.
pub(crate) fn shifts<'a>(
    nodes: &[OpNode],
    asks: &dyn Fn(usize) -> bool,
    input: &dyn Fn(usize) -> Members<'a>,
    exact: &dyn Fn(usize) -> Option<&'a Value>,
    held: &[Option<Vec<f64>>],
) -> Result<CardShifts, String> {
    let mut before: Vec<bool> = (0..nodes.len()).map(asks).collect();
    for j in (0..nodes.len()).rev() {
        if before[j] {
            nodes[j].args.iter().for_each(|a| {
                if let OpArg::Body(b) = *a {
                    before[b] = true
                }
            });
        }
    }
    let mut of = CardShifts::default();
    // What the card has otherwise than the exact value.
    let mut has: Vec<Option<Value>> = Vec::with_capacity(nodes.len());
    for (j, n) in nodes.iter().enumerate() {
        if !before[j] {
            has.push(None);
            continue;
        }
        let own = held
            .get(j)
            .and_then(Option::as_ref)
            .filter(|held| held.iter().all(|x| x.is_finite()));
        // What is stored is asked number by number, but for a product whose codes nobody sees.
        if let Some(own) = own.filter(|_| !asks(j)) {
            has.push(Some(Value::exact(own.clone())));
            continue;
        }
        let at = |why: String| format!("node {j} ({}): {why}", n.op.id());
        let operand = |a: &OpArg| match *a {
            OpArg::Input(p) => Ok(input(p)),
            OpArg::Body(b) => {
                let value = has[b]
                    .as_ref()
                    .or_else(|| exact(b))
                    .ok_or_else(|| at("an operand without a value".into()))?;
                Ok(Members(vec![value.operand()]))
            }
        };
        let args = n
            .args
            .iter()
            .map(operand)
            .collect::<Result<Vec<Members<'_>>, String>>()?;
        let value = if let Op::QuantFp8(q) = &n.op {
            // A kernel stores its scale in 32 bits.
            Some(Value::exact(
                quant::as_stored(*q, args[0].0[0].values).map_err(at)?,
            ))
        } else if asks(j) {
            let (value, shift, without) =
                as_the_card(n, &args).ok_or_else(|| at("a product without terms".into()))?;
            of.by.insert(j, shift);
            of.without += without;
            Some(own.map_or(value, |own| Value::exact(own.clone())))
        } else if n
            .args
            .iter()
            .any(|a| matches!(*a, OpArg::Body(b) if has[b].is_some()))
        {
            Some(worked_out(nodes, j, &args).map_err(at)?)
        } else {
            None
        };
        has.push(value);
    }
    Ok(of)
}

/// The product `n` over codes as the card makes it: its numbers, how far each lies from the exact
/// one, and how many are the exact one because the codes do not say the card's.
fn as_the_card(n: &OpNode, args: &[Members<'_>]) -> Option<(Value, Vec<f64>, usize)> {
    let of = |p: usize| args.get(p)?.0.first().map(|t| t.values);
    let count = match n.op {
        Op::Matmul { places, out, .. } => places * out,
        Op::ExpertProduct { chosen, words, .. } => chosen * words.out,
        _ => return None,
    };
    // Several results have one row, whose codes are worked out once.
    let row_at = |i: usize| terms(&n.op, &of, i).map(|(x, _)| x);
    let mut rows: Vec<(usize, Option<Vec<Codes>>)> = Vec::new();
    let place = |x: &[f64]| x.as_ptr() as usize;
    for i in 0..count {
        if let Some(x) = row_at(i).filter(|x| rows.iter().all(|r| r.0 != place(x))) {
            rows.push((place(x), blocks(x)));
        }
    }
    let long = of(0)?.len();
    let one = |i: usize| -> (f64, Option<f64>) {
        // An expert whose matrix is not here gives 0, on the card too.
        let Some((x, w)) = terms(&n.op, &of, i) else {
            return (0.0, Some(0.0));
        };
        let codes = rows
            .iter()
            .find(|r| r.0 == place(x))
            .and_then(|r| r.1.as_ref());
        let by = codes
            .zip(blocks(w))
            .and_then(|(codes, w_codes)| by_codes((x, codes), (w, &w_codes)));
        match by {
            Some((sum, exact)) => (sum, Some(sum - exact)),
            None => (x.iter().zip(w).map(|(x, w)| x * w).sum(), None),
        }
    };
    let all = par_map(count, 8 * long, &one);
    let without = all.iter().filter(|(_, shift)| shift.is_none()).count();
    let shift = all.iter().map(|(_, shift)| shift.unwrap_or(0.0)).collect();
    Some((
        Value::exact(all.into_iter().map(|(x, _)| x).collect()),
        shift,
        without,
    ))
}

#[cfg(test)]
#[path = "cuts_tests.rs"]
mod tests;
