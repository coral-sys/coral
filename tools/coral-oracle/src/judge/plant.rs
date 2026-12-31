//! **The planted wrong value of a control**, computed from the relation, never searched against the
//! judge: one plant at [`PLANT_FACTOR`] times the allowance the contract's relation states, so a
//! caught control also bounds how loose the judge can be (a judge looser than twice the stated
//! allowance lets the plant through).
//!
//! - [`plant_value`]: a numeric output (`Within`, `Exact`). The exact value moved toward zero by
//!   twice its allowance, then to the next value of the stored format further from the exact value.
//!   Toward zero, so a value near the format's largest cannot overflow to infinity (a catch for the
//!   wrong reason); in the stored format's values (a `bf16_in_f32` plant stays a bf16 value), so
//!   the judge refuses it for its distance only. An exact or integer output (allowance 0) gets the
//!   next different value.
//! - [`plant_element`]: which element of an output carries the plant: the first claimed one whose
//!   reference stores finite, at the scale the relation judges it by (its row's largest claimed
//!   `|exact|`).
//! - [`plant_choice`]: the sampler's pick (`Choice`): the first token past the cuts, refused at
//!   [`CHOICE_PLANT_FACTOR`] times the band.
//! - [`plant_latent`]: a pick read through a latent row (`Latent`): a token that the witness
//!   favouring it most, at twice the allowances, still does not give.
//!
//! Twice is enough for every numeric relation here: an element passes iff
//! `|got - exact| <= allowance`, the allowance taken at the exact values' row scale (a plant cannot
//! widen its own), and the oracle's error bound is checked to be under 2^-16 of the allowance, not
//! added. So the summed share of a matmul or an attention row (its `2^-row_bits` row term) is a
//! per-element allowance like any other, and anything past one allowance must be refused.

use super::relation::{allowance, row_scales, Relation};
use super::stored::Elem;
use crate::oracle::sample::{first_max, kept, rank_order, SampleSettings};

/// The plant's distance from the exact value, in allowances.
pub const PLANT_FACTOR: f64 = 2.0;

/// The band a planted pick is refused at, in bands: just past one, so that a judge whose band is a
/// little too wide lets it through where the row has a token near its cut. The judge's own rounding
/// is about `2^-20` of the band.
pub const CHOICE_PLANT_FACTOR: f64 = 33.0 / 32.0;

/// **The next value of format `elem` after the stored value `v`**, upward when `up` (else
/// downward); `None` past the format's finite range (or the integer type's).
pub fn step(elem: Elem, v: f64, up: bool) -> Option<f64> {
    if elem.is_integer() {
        let n = if up { v + 1.0 } else { v - 1.0 };
        return (elem.get(&elem.encode(n), 0) == Some(n)).then_some(n);
    }
    // The float formats as (bits, sign bit); bf16_in_f32 steps through bf16's values.
    let (fmt, sign) = match elem {
        Elem::Bf16 | Elem::Bf16InF32 => (Elem::Bf16, 1u64 << 15),
        Elem::F16 => (Elem::F16, 1 << 15),
        Elem::F32 => (Elem::F32, 1 << 31),
        Elem::E4m3 => (Elem::E4m3, 1 << 7),
        _ => return None,
    };
    let bytes = fmt.encode(v);
    let bits = bytes.iter().rev().fold(0u64, |a, &b| a << 8 | u64::from(b));
    let (neg, mag) = (bits & sign != 0, bits & (sign - 1));
    // Upward a negative value shrinks in magnitude (from -0 to the smallest positive) and a
    // positive one grows; downward the other way round.
    let (neg, mag) = match (up == neg, mag) {
        (true, 0) => (!neg, 1),
        (true, m) => (neg, m - 1),
        (false, m) => (neg, m + 1),
    };
    let bits = if neg { mag | sign } else { mag };
    let out: Vec<u8> = (0..bytes.len()).map(|i| (bits >> (8 * i)) as u8).collect();
    fmt.get(&out, 0).filter(|x| x.is_finite())
}

/// **The planted value for one element** with exact value `exact`, stored as `elem`, under relation
/// `rel` at scale `scale` (the largest claimed `|exact|` of the row the relation judges the element
/// in), where the op also allows an error of `also` (0: none): see the module doc.
///
/// # Errors
/// A discrete relation (use [`plant_choice`] or [`plant_latent`]), a `Within` relation of another
/// stored type, a reference that is not finite or stores as infinity, or a plant past the format's
/// range.
pub fn plant_value(
    rel: Relation,
    elem: Elem,
    exact: f64,
    scale: f64,
    also: f64,
) -> Result<f64, String> {
    let allowed = match rel {
        Relation::Exact => also,
        Relation::Within { class, elem: e, .. } if e == elem => {
            allowance(class, elem, exact, scale) + also
        }
        Relation::Within { elem: e, .. } => {
            return Err(format!(
                "a relation on {} for an output stored as {}",
                e.name(),
                elem.name()
            ))
        }
        Relation::Latent { .. } | Relation::Choice => {
            return Err(
                "a discrete relation: its plant is a token (plant_choice, plant_latent)".into(),
            )
        }
    };
    if !exact.is_finite() || !elem.round(exact).is_finite() {
        return Err(format!(
            "the reference {exact} does not store finite as {}: choose another element",
            elem.name()
        ));
    }
    // Toward zero (downward from 0 itself), at least twice the allowance away, then to the next
    // format value beyond; the other way only when the format has no such value toward zero (an
    // unsigned 0).
    let dist = PLANT_FACTOR * allowed;
    let stored = elem.round(exact);
    let toward = |up: bool| -> Option<f64> {
        let mut v = elem.round(if up { exact + dist } else { exact - dist });
        if !v.is_finite() {
            return None;
        }
        while (v - exact).abs() < dist || v == stored {
            v = step(elem, v, up)?;
        }
        Some(v)
    };
    let up = exact < 0.0;
    toward(up)
        .or_else(|| toward(!up))
        .ok_or_else(|| format!("no {} value {dist} from {exact}", elem.name()))
}

/// **Which element of an output carries the plant, and its value**: the first claimed element whose
/// reference stores finite, planted at its row's scale (`row` elements a row, `0`: one row; the
/// scale is the row's largest claimed `|exact|`, the one the judge takes). `also` is what the op's
/// own relation allows each element (empty: nothing beside its class).
///
/// # Errors
/// No claimed element with a finite stored reference, or [`plant_value`]'s refusal.
pub fn plant_element(
    rel: Relation,
    elem: Elem,
    exact: &[f64],
    row: u64,
    claimed: Option<&[bool]>,
    also: &[f64],
) -> Result<(usize, f64), String> {
    let w = if row == 0 {
        exact.len().max(1)
    } else {
        usize::try_from(row).map_err(|_| format!("row width {row}"))?
    };
    let scales = row_scales(exact, w, claimed);
    let claimed_at = |i: usize| claimed.is_none_or(|c| c.get(i).copied().unwrap_or(false));
    let i = (0..exact.len())
        .find(|&i| claimed_at(i) && exact[i].is_finite() && elem.round(exact[i]).is_finite())
        .ok_or("no claimed element whose reference stores finite: nothing to plant in")?;
    Ok((
        i,
        plant_value(
            rel,
            elem,
            exact[i],
            scales[i / w],
            also.get(i).copied().unwrap_or(0.0),
        )?,
    ))
}

/// **The sampler's planted pick** for logits `row` under settings `s` (the `Choice` relation, band
/// `b`). Greedy: the last-ranked token (or "no pick" for a one-token row); no candidate: token 0;
/// else the first token in rank order that the relation refuses at [`CHOICE_PLANT_FACTOR`] times
/// the band: the one nearest the cut, so in a row with a token just past its cut the plant is that
/// token.
///
/// # Errors
/// Every token is admissible at that band (the cuts keep the whole row): no plant can bound the
/// band, and the error says so.
pub fn plant_choice(s: SampleSettings, row: &[f64], b: f64) -> Result<i64, String> {
    let top = first_max(row).ok_or("an empty logits row")?;
    let order = rank_order(row);
    if s.greedy() {
        let last = *order.last().ok_or("an empty logits row")?;
        return Ok(if last == top { -1 } else { last as i64 });
    }
    if s.no_candidate() {
        return Ok(0);
    }
    let kept = kept(s, row, CHOICE_PLANT_FACTOR * b);
    order.into_iter().find(|&t| !kept[t]).map(|t| t as i64).ok_or_else(|| {
        format!(
            "no token is refused past the band: the cuts keep all {} tokens (top-p, top-k and min-p cut nothing)",
            row.len()
        )
    })
}

/// **The planted pick of a latent row** (`Latent`): the first of the `tries` lowest entries `t`
/// (lowest latent first, the higher index among ties) that the exact meaning of the witness
/// favouring `t` with twice the allowances `allow` does not give.
///
/// # Errors
/// No such entry among the tries (every low entry within twice its allowance of being picked).
pub fn plant_latent(
    latent: &[f64],
    allow: &[f64],
    meaning: &dyn Fn(&[f64]) -> i64,
    tries: usize,
) -> Result<i64, String> {
    let twice: Vec<f64> = allow.iter().map(|a| PLANT_FACTOR * a).collect();
    let mut order: Vec<usize> = (0..latent.len()).collect();
    order.sort_by(|&a, &c| {
        latent[a]
            .partial_cmp(&latent[c])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(c.cmp(&a))
    });
    for &t in order.iter().take(tries) {
        let w = super::latent::favouring_witness(latent, t as i64, &twice);
        if meaning(&w) != t as i64 {
            return Ok(t as i64);
        }
    }
    Err(format!(
        "none of the {tries} lowest entries is refused at twice the allowance"
    ))
}

#[cfg(test)]
#[path = "plant_tests.rs"]
mod tests;
