//! **The relation an output is judged by**: exact (every byte the oracle's), within an admissible
//! allowance of the oracle's f64 reference, or through one latent witness ([`super::latent`]). The
//! allowance is one formula: a format term in ulps of the stored type at `|ref|` plus a row term, a
//! fraction of the row's largest finite `|ref|`, both fixed by the output's tolerance class
//! ([`ToleranceClass`]). A NaN reference fails (nothing can be judged); an infinite one passes only
//! on the same infinity. The planted wrong value and the flipped bit are what every judge here must
//! refuse.

use super::stored::{within, Elem};
use crate::policy::{self, Margins, PolicyRule, Size};

/// **The rule an output is judged by**: a row of the one table ([`crate::policy::RULES`]), so the
/// judge keeps no second copy of any number. Its units and its row's share are worked out here
/// ([`ToleranceClass::tolerance`]); what its other sizes add stands beside each element
/// ([`Extras::also`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToleranceClass(pub PolicyRule);

/// **An admissible relation's tolerance**: the format term in ulps and the row term as a fraction
/// of the row's largest `|ref|`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    /// The format term, in ulps of the stored format at `|ref|`.
    pub ulps: f64,
    /// The row term, a fraction of the row's largest `|ref|`.
    pub rel_row: f64,
    /// The ulps that both together never pass, if the rule says so.
    pub most: Option<f64>,
}

impl ToleranceClass {
    /// No sum of many terms ([`policy::ELEMENTWISE`]).
    pub const ELEMENTWISE: ToleranceClass = ToleranceClass(policy::ELEMENTWISE);
    /// A long sum held in 32 bits or more ([`policy::SUMMED`]).
    pub const SUMMED: ToleranceClass = ToleranceClass(policy::SUMMED);
    /// The named classes, in order.
    pub const ALL: [ToleranceClass; 2] = [ToleranceClass::ELEMENTWISE, ToleranceClass::SUMMED];

    /// The class's name (`bound` for an op's own bound that is neither named one).
    pub fn name(self) -> &'static str {
        if self == ToleranceClass::ELEMENTWISE {
            "elementwise"
        } else if self == ToleranceClass::SUMMED {
            "summed"
        } else {
            "bound"
        }
    }

    /// The named class `name` ([`ToleranceClass::name`]); a typo names no class, never a fallback.
    pub fn from_name(name: &str) -> Option<ToleranceClass> {
        ToleranceClass::ALL.into_iter().find(|c| c.name() == name)
    }

    /// The class's tolerance, read from its rule: its units, and its rate of the row's largest
    /// `|ref|`.
    pub fn tolerance(self) -> Tolerance {
        Tolerance {
            ulps: f64::from(self.0.units),
            rel_row: self.0.rate_of(Size::Row),
            most: self.0.most.map(f64::from),
        }
    }
}

/// **How a numeric output's rows are matched**, on an admissible output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutMatch {
    /// Within the allowance at the scale of the relation's row (`row` elements; `0`: the whole
    /// output is one row).
    Approximate,
    /// The LM head's logits, whose rows the pick reads one at a time: within the allowance at the
    /// whole output's scale and also row by row, each row at its own largest `|ref|`
    /// ([`judge_rows`]). A relation with no row width is refused.
    ApproxRows,
}

/// **An output's relation**: what the judge checks it by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relation {
    /// Every byte the oracle's: copies, gathers, ids, cache writes, flags. Where numbers are copied
    /// any NaN is right for a NaN.
    Exact,
    /// Within the allowance of `class` against the f64 reference: `elem` the stored type,
    /// `matching` how rows are matched. The row width is the observed output's (a deployment's
    /// hidden width, not the op's).
    Within {
        /// The tolerance class.
        class: ToleranceClass,
        /// The stored type.
        elem: Elem,
        /// How rows are matched.
        matching: OutMatch,
    },
    /// A discrete output judged through one latent witness of its real row ([`super::latent`]):
    /// `class` and `elem` the latent's tolerance class and working format.
    Latent {
        /// The latent's tolerance class.
        class: ToleranceClass,
        /// The latent's working format.
        elem: Elem,
    },
    /// A discrete output judged by the op's own relation over its decoded inputs, with no allowance
    /// (the relation states its own tolerance, as the sampler's band): the oracle's op-specific
    /// check decides ([`crate::oracle::judge_node_by`]).
    Choice,
}

/// **The admissible allowance**, the one formula: the class's ulps of `elem` at `|reference|` plus
/// its row term times the row's largest finite `|reference|` (`s_row`), and never more than the
/// class's most ulps where it has them; 0 for an integer `elem` (an id one off is a wrong id).
pub fn allowance(class: ToleranceClass, elem: Elem, reference: f64, s_row: f64) -> f64 {
    if elem.is_integer() {
        return 0.0;
    }
    let t = class.tolerance();
    let unit = elem.ulp(reference.abs());
    let whole = t.ulps * unit + t.rel_row * s_row;
    match t.most {
        Some(most) if whole > most * unit => most * unit,
        _ => whole,
    }
}

/// `|err| / allowed` as a share: infinite for a NaN error or any error at a zero allowance.
pub fn share(err: f64, allowed: f64) -> f64 {
    if err.is_nan() {
        f64::INFINITY
    } else if allowed > 0.0 {
        err / allowed
    } else if err > 0.0 {
        f64::INFINITY
    } else {
        0.0
    }
}

/// **Why element `i` fails on its reference alone**: a NaN reference, or an infinite one the
/// kernel's `got` does not equal.
fn nonfinite_reference(i: usize, x: f64, got: f64) -> Option<String> {
    if x.is_nan() {
        Some(format!("element {i}: the reference is NaN (the case is undefined there; nothing can be judged)"))
    } else if x.is_infinite() && got != x {
        Some(format!(
            "element {i}: the reference is {x}, the kernel gave {got}"
        ))
    } else {
        None
    }
}

/// Rows of `w` elements over `n` (`row` 0: one row), or why `n` is not a whole number of them.
fn row_width(n: usize, row: u64) -> Result<usize, String> {
    let w = if row == 0 {
        n.max(1)
    } else {
        usize::try_from(row).map_err(|_| format!("row width {row}"))?
    };
    if n.is_multiple_of(w) {
        Ok(w)
    } else {
        Err(format!(
            "{n} elements is not a whole number of {w}-element rows"
        ))
    }
}

/// **Each row's scale**: the largest finite `|exact|` of each `w`-element row, over the claimed
/// elements only (`claimed` one flag per element; `None`: every element is claimed). An unclaimed
/// element's reference widens no allowance.
pub fn row_scales(exact: &[f64], w: usize, claimed: Option<&[bool]>) -> Vec<f64> {
    let w = w.max(1);
    exact
        .chunks(w)
        .enumerate()
        .map(|(r, ex)| {
            ex.iter()
                .enumerate()
                .filter(|&(j, x)| x.is_finite() && is_claimed(claimed, r * w + j))
                .fold(0.0f64, |m, (_, x)| m.max(x.abs()))
        })
        .collect()
}

/// Whether element `i` is claimed (`None`: every element is).
pub fn is_claimed(claimed: Option<&[bool]>, i: usize) -> bool {
    claimed.is_none_or(|c| c.get(i).copied().unwrap_or(false))
}

/// The claim mask's length against `n` elements, or why it does not cover them one flag each.
fn mask_fits(claimed: Option<&[bool]>, n: usize) -> Result<(), String> {
    match claimed {
        Some(c) if c.len() != n => Err(format!(
            "a claim mask of {} flags over {n} elements",
            c.len()
        )),
        _ => Ok(()),
    }
}

/// **The admissible verdict on one output** of class `class`: `raw`, `exact.len()` elements of
/// `elem` in rows of `row` (`0`: one row). Returns the worst share (a pass is at most 1), or the
/// first refusal.
///
/// # Errors
/// A length mismatch, a NaN reference, an infinite reference not met, or an element outside its
/// allowance.
pub fn judge(
    class: ToleranceClass,
    elem: Elem,
    row: u64,
    raw: &[u8],
    exact: &[f64],
) -> Result<f64, String> {
    judge_with(class, elem, row, raw, exact, &Extras::default())
}

/// The largest share of an element's allowance the oracle's own `f64` error bound may take
/// ([`Extras::bounds`]): the reference must be exact to 2^-16 of what the kernel is allowed, or the
/// case is refused, not judged.
pub const ORACLE_SHARE: f64 = 1.0 / 65536.0;

/// **What the oracle states per element beside its reference**: its error bound and whether it is
/// claimed. Neither widens an allowance: that is the class's formula ([`allowance`]) and what its
/// rule adds for other sizes, [`Extras::also`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Extras<'a> {
    /// Each element's error bound: how far the oracle's `f64` value may be from the real value. An
    /// element whose bound is above [`ORACLE_SHARE`] of its allowance is refused (empty: every
    /// reference is exact).
    pub bounds: &'a [f64],
    /// Which elements are claimed, row-major in the oracle's order (`None`: every element). An
    /// unclaimed element (an item with a decoded input that is not finite) gets no value check of
    /// any kind, and its reference widens no row's allowance.
    pub claimed: Option<&'a [bool]>,
    /// What the rule's other sizes add for each element to its class's allowance: the rates of its
    /// terms, of the element beside it and of its moved inputs (`oracle::Value::also`; empty:
    /// none).
    pub also: &'a [f64],
    /// Another right value of an element, where it has one (`oracle::Value::other`; empty: none
    /// has). A number that lies too far from the reference may lie as near to this one: only the
    /// distance has two centres. The reference sets the allowance, and all else is asked of the
    /// number as it is without it.
    pub other: &'a [Option<f64>],
}

/// **[`judge`] with the oracle's [`Extras`]**: each claimed element within its allowance, its
/// reference checked against its error bound; unclaimed elements skipped. Returns the worst share.
///
/// # Errors
/// As [`judge`], a claim mask that is not one flag per element, or a reference whose bound is too
/// wide to judge by.
pub fn judge_with(
    class: ToleranceClass,
    elem: Elem,
    row: u64,
    raw: &[u8],
    exact: &[f64],
    extras: &Extras<'_>,
) -> Result<f64, String> {
    judged(class, elem, row, raw, exact, extras).map(|(share, _)| share)
}

/// **[`judge_with`] with how near its worst results came**, each kind by itself ([`Margins`]).
///
/// # Errors
/// As [`judge_with`].
pub fn judged(
    class: ToleranceClass,
    elem: Elem,
    row: u64,
    raw: &[u8],
    exact: &[f64],
    extras: &Extras<'_>,
) -> Result<(f64, Margins), String> {
    let n = raw.len() / elem.bytes();
    if !raw.len().is_multiple_of(elem.bytes()) || n != exact.len() {
        return Err(format!("{n} elements, the oracle gives {}", exact.len()));
    }
    let Extras {
        bounds,
        claimed,
        also,
        other,
    } = *extras;
    mask_fits(claimed, n)?;
    if !bounds.is_empty() && bounds.len() != n {
        return Err(format!("{} error bounds over {n} elements", bounds.len()));
    }
    if !also.is_empty() && also.len() != n {
        return Err(format!(
            "{} allowed errors of the op over {n} elements",
            also.len()
        ));
    }
    if !other.is_empty() && other.len() != n {
        return Err(format!(
            "{} other right values over {n} elements",
            other.len()
        ));
    }
    let w = row_width(n, row)?;
    let scales = row_scales(exact, w, claimed);
    let part = |at: std::ops::Range<usize>| -> Result<(f64, Margins), String> {
        let (mut worst, mut margins) = (0.0f64, Margins::default());
        for i in at.filter(|&i| is_claimed(claimed, i)) {
            let (r, x) = (i / w, exact[i]);
            let got = elem
                .get(raw, i)
                .ok_or_else(|| format!("element {i}: past the bytes"))?;
            if elem == Elem::Bf16InF32 && (got as f32).to_bits() & 0xffff != 0 {
                return Err(format!(
                    "element {i}: {got} is not a bf16 value (low 16 bits of the f32 set)"
                ));
            }
            if let Some(why) = nonfinite_reference(i, x, got) {
                return Err(why);
            }
            if x.is_infinite() {
                continue;
            }
            // An exact answer beyond the stored type's finite range stores as that infinity: a
            // finite output there is wrong however close it is (the allowance near the type's
            // largest value would otherwise admit it).
            let stored = elem.round(x);
            if stored.is_infinite() {
                if got != stored {
                    return Err(format!(
                        "element {i}: the reference {x} is beyond {}'s finite range (stores as {stored}), the kernel \
                         gave {got}",
                        elem.name()
                    ));
                }
                continue;
            }
            let added = also.get(i).copied().unwrap_or(0.0);
            let allowed = allowance(class, elem, x, scales[r]) + added;
            let bound = bounds.get(i).copied().unwrap_or(0.0);
            if !within(bound, ORACLE_SHARE * allowed) {
                return Err(format!(
                    "element {i} (row {r}): the oracle's error bound {bound} is above 2^-16 of the allowance {allowed} \
                     (the reference is not exact enough to judge by)"
                ));
            }
            let off = |right: &f64| (got - right).abs();
            let near = |right: &&f64| within(off(right), allowed);
            let Some(err) = [Some(&x), other.get(i).and_then(Option::as_ref)]
                .into_iter()
                .flatten()
                .find(near)
                .map(off)
            else {
                return Err(format!(
                    "element {i} (row {r}): {got} vs reference {x}, allowed {allowed}"
                ));
            };
            if allowed > 0.0 {
                worst = worst.max(err / allowed);
            }
            margins = margins.worse(Margins::of(err, elem.ulp(x.abs()), scales[r], added));
        }
        Ok((worst, margins))
    };
    let (mut worst, mut margins) = (0.0f64, Margins::default());
    for p in in_parts(n, &part) {
        let (share, near) = p?;
        (worst, margins) = (worst.max(share), margins.worse(near));
    }
    Ok((worst, margins))
}

/// **The row-wise verdict** ([`OutMatch::ApproxRows`]): admissible at the whole output's scale and
/// row by row, each row of `row` elements at its own largest finite `|exact|`. Returns the larger
/// worst share.
///
/// # Errors
/// No row width (`row` 0), or either judge's refusal, named. `extras` as [`judge_with`]'s.
pub fn judge_rows(
    class: ToleranceClass,
    elem: Elem,
    row: u64,
    raw: &[u8],
    exact: &[f64],
    extras: &Extras<'_>,
) -> Result<f64, String> {
    if row == 0 {
        return Err("a row-wise output (the LM head's logits) states no row width".into());
    }
    let whole =
        judge_with(class, elem, 0, raw, exact, extras).map_err(|e| format!("whole output: {e}"))?;
    let rows =
        judge_with(class, elem, row, raw, exact, extras).map_err(|e| format!("row by row: {e}"))?;
    Ok(rows.max(whole))
}

/// **The bitwise verdict**: `raw` admissible exactly when it is `want` byte for byte.
///
/// # Errors
/// The first differing byte, or a length mismatch.
pub fn judge_exact(raw: &[u8], want: &[u8]) -> Result<f64, String> {
    judge_exact_claimed(raw, want, None)
}

/// **[`judge_exact`] over the claimed elements only**: `claimed` one flag per element, each element
/// `raw.len() / claimed.len()` bytes (`None`: every byte is judged).
///
/// # Errors
/// As [`judge_exact`], or a mask that does not split the bytes into equal elements.
pub fn judge_exact_claimed(
    raw: &[u8],
    want: &[u8],
    claimed: Option<&[bool]>,
) -> Result<f64, String> {
    if raw.len() != want.len() {
        return Err(format!(
            "{} bytes, the oracle gives {}",
            raw.len(),
            want.len()
        ));
    }
    let unit = match claimed {
        None => 1,
        Some(c) if !c.is_empty() && raw.len().is_multiple_of(c.len()) => raw.len() / c.len(),
        Some(c) if c.is_empty() && raw.is_empty() => 1,
        Some(c) => {
            return Err(format!(
                "a claim mask of {} flags over {} bytes",
                c.len(),
                raw.len()
            ))
        }
    };
    match raw
        .iter()
        .zip(want)
        .enumerate()
        .position(|(i, (a, b))| a != b && is_claimed(claimed, i / unit))
    {
        None => Ok(0.0),
        Some(i) => Err(format!(
            "byte {i}: {:#04x}, the oracle's {:#04x}",
            raw[i], want[i]
        )),
    }
}

/// **The worst share** over one output's finite references (rows as [`judge`]'s), never stopping at
/// the first element out of bounds: infinite for a non-finite element against a finite reference.
///
/// # Errors
/// A length mismatch or a row width that does not divide the output.
pub fn worst_share(
    class: ToleranceClass,
    elem: Elem,
    row: u64,
    raw: &[u8],
    exact: &[f64],
) -> Result<f64, String> {
    let n = raw.len() / elem.bytes();
    if !raw.len().is_multiple_of(elem.bytes()) || n != exact.len() {
        return Err(format!("{n} elements, the oracle gives {}", exact.len()));
    }
    let w = row_width(n, row)?;
    let mut worst: f64 = 0.0;
    for (r, ex) in exact.chunks(w).enumerate() {
        let s = ex
            .iter()
            .filter(|x| x.is_finite())
            .fold(0.0f64, |m, x| m.max(x.abs()));
        for (j, &x) in ex.iter().enumerate().filter(|(_, x)| x.is_finite()) {
            let got = elem.get(raw, r * w + j).unwrap_or(f64::NAN);
            worst = worst.max(share((got - x).abs(), allowance(class, elem, x, s)));
        }
    }
    Ok(worst)
}

/// The size of the planted wrong value, as a fraction of the largest reference.
const PLANT_FRACTION: f64 = 1.0 / 16.0;
/// The planted wrong value is at least this many allowances from its reference.
const PLANT_ALLOWANCES: f64 = 3.0;

/// **The planted wrong value**: `raw` with its largest-`|reference|` element moved away from the
/// reference by the larger of 1/16 of that magnitude and three allowances of its class (to the
/// reference's other side when the move leaves the format). An integer output whose largest
/// reference is 0 (a sticky flag) gets a change of one. The judge must refuse it.
///
/// # Errors
/// No finite reference, a zero largest reference on a floating output, or no representable moved
/// value.
pub fn planted_wrong_value(
    class: ToleranceClass,
    elem: Elem,
    row: u64,
    raw: &[u8],
    exact: &[f64],
) -> Result<Vec<u8>, String> {
    let n = raw.len() / elem.bytes();
    if n != exact.len() {
        return Err(format!("{n} elements, the oracle gives {}", exact.len()));
    }
    let w = row_width(n, row)?;
    let (k, r) = exact
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .ok_or("no finite reference to plant against")?;
    let c = elem
        .get(raw, k)
        .ok_or("the planted element is past the bytes")?;
    let mut out = raw.to_vec();
    if r == 0.0 && elem.is_integer() {
        elem.store(&mut out, k, if c == 0.0 { 1.0 } else { 0.0 });
        return Ok(out);
    }
    if r == 0.0 {
        return Err("the largest reference is 0: nothing sets the move's size".into());
    }
    let a = allowance(class, elem, r, row_scales(exact, w, None)[k / w]);
    let mut size = (PLANT_FRACTION * r.abs()).max(PLANT_ALLOWANCES * a);
    if elem.is_integer() {
        size = size.max(1.0);
    }
    // Away from the reference, or, past the format's range, to its other side; a plant counts only
    // outside the allowance (what the judge must refuse).
    let outside = |v: f64| v.is_finite() && (v - r).abs() > a && v != r;
    let dir = if c >= r { 1.0 } else { -1.0 };
    let mut v = elem.round(c + dir * size);
    if !outside(v) {
        v = elem.round(r - dir * size);
    }
    if !outside(v) {
        return Err(format!(
            "element {k}: no value {size:e} from its reference is representable"
        ));
    }
    elem.store(&mut out, k, v);
    Ok(out)
}

/// **The flipped bit**: `raw` with the lowest bit of byte `byte` flipped (`None` past the bytes).
/// The exact judge must refuse it; an admissible judge must refuse it when the bit is a high bit of
/// an element's value.
pub fn flipped_bit(raw: &[u8], byte: usize, bit: u8) -> Option<Vec<u8>> {
    let mut b = raw.to_vec();
    *b.get_mut(byte)? ^= 1u8 << (bit % 8);
    Some(b)
}

/// **The sign-flip plant**: `raw` with the element of largest `|exact|` negated (`None` when every
/// exact value is zero or the element cannot be stored). The judge must refuse it.
pub fn sign_flip(elem: Elem, raw: &[u8], exact: &[f64]) -> Option<Vec<u8>> {
    let (i, _) = exact
        .iter()
        .enumerate()
        .filter(|(_, x)| **x != 0.0)
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))?;
    let mut b = raw.to_vec();
    let v = elem.get(raw, i)?;
    elem.store(&mut b, i, -v).then_some(b)
}

/// Elements per part of a large judge ([`in_parts`]).
const JUDGE_PART: usize = 1 << 20;

/// **`f` over `0..n` in consecutive parts, in order**: one part below `JUDGE_PART` elements, else
/// parts of about that size run in parallel. Folding the results in order gives what one pass over
/// `0..n` gives.
pub fn in_parts<T: Send>(n: usize, f: &(dyn Fn(std::ops::Range<usize>) -> T + Sync)) -> Vec<T> {
    if n <= JUDGE_PART {
        return vec![f(0..n)];
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let per = n.div_ceil(threads).max(JUDGE_PART);
    std::thread::scope(|sc| {
        let parts: Vec<_> = (0..n)
            .step_by(per)
            .map(|a| sc.spawn(move || f(a..(a + per).min(n))))
            .collect();
        parts
            .into_iter()
            .map(|p| p.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    })
}

#[cfg(test)]
#[path = "relation_tests.rs"]
mod tests;
