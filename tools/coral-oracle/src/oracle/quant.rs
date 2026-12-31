//! **FP8's activation quantizer** (`coral/quant-fp8-e4m3`, `coral_op_quant::fp8`): its exact
//! result, and the judge of a kernel's.
//!
//! For a group `x`: `a = max(10^-10, largest |x_i|)`, in form 2 `max(1/512, largest |x_i|)`; the
//! scale is `a / 448` (forms 0 and 2) or the least power of two that is at least
//! `max(10^-10, a / 448)` (form 1); an element's code is that of the E4M3 number nearest to
//! `x_i / scale`, ties to the even code.
//!
//! **`coral/quant-mx` with 8 bits is form 1 with another least scale**, which its last word names
//! (`coral_op_quant::mx`): so the same judge asks it.
//!
//! Everything is compared in integers, so no comparison is rounded: an input is `m 2^e`, a scale is
//! a fraction times a power of two ([`GroupScale`]), and the E4M3 numbers are integers over 1,024
//! (`units`). It shares no code with a CPU kernel or with [`crate::judge::stored`], which reads and
//! writes stored E4M3 bytes.
//!
//! **The judge** ([`judge`]) takes the two things a kernel stores, a code an element and a scale a
//! group. The rule takes what the exact quantizer gives for inputs within `1 / QUANT_SLACK` of the
//! true ones ([`crate::policy`], the one place the number stands). So the scale must be that of
//! some magnitude that near, and each code that of some input that near. A scale off by a power of
//! two is refused even where the products agree.
//!
//! **Inside a unit** the products are one value of its body, over a value that may have a bound.
//! [`accepted`] takes them apart again, exactly, and asks the same judge, whatever number within
//! the bound the input is.
use super::{Term, Value};
use crate::judge::Verdict;
use crate::policy::{QUANT_ROUNDINGS, QUANT_SLACK};
use crate::unit::NOT_ASKED;
use std::cmp::Ordering;

/// The largest code of a number: 448.
const TOP_CODE: u8 = 126;
/// The sign bit of a stored byte.
const SIGN: u8 = 0x80;
/// The rounding inside DeepSeek-V4's experts ([`super::rounded_experts`]): as form 0, with the
/// least scale `10^-30`. No words of the quantizer's own say it.
pub(crate) const INSIDE_AN_EXPERT: u64 = 3;
/// `coral/quant-mx`: a power of two, no less than the one that a word names. No words of
/// `coral/quant-fp8-e4m3` say it.
const LEAST_BY_A_WORD: u64 = 4;

/// How a group's scale is made: the form, and the least one where it is a power of two, `2^-least`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Form {
    form: u64,
    least: i32,
}

/// The least magnitude of a group: `10^-10`, in form 2 `1/512`, inside an expert the number of 64
/// bits at `448 * 10^-30`, and where a word names the least scale that scale: every group up to 448
/// times as large has it.
fn floor(form: Form) -> GroupScale {
    let over = |den| GroupScale {
        num: 1,
        exp: 0,
        den,
    };
    match form.form {
        2 => over(512),
        LEAST_BY_A_WORD => GroupScale {
            num: 1,
            exp: -form.least,
            den: 1,
        },
        INSIDE_AN_EXPERT => GroupScale::of(448e-30).unwrap_or(over(1)),
        _ => over(10_000_000_000),
    }
}

/// Whether a group's scale is its magnitude over 448, and not a power of two.
fn as_computed(form: Form) -> bool {
    !matches!(form.form, 1 | LEAST_BY_A_WORD)
}

/// `2^-33` is the least power of two that is at least `10^-10`: the least scale of form 1.
pub(crate) const LEAST_POWER: i32 = 33;
/// The largest E4M3 number.
const TOP: u128 = 448;

/// **The op's words**, read by the op's own check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quant {
    /// Rows.
    pub places: usize,
    /// Elements a row.
    pub width: usize,
    /// Elements a scale.
    pub group: usize,
    /// 0: the scale as computed. 1: a power of two. 2: as computed, with a least magnitude of
    /// `1/512`.
    pub scale_form: u64,
    /// Where the scale is a power of two, no less than `2^-least`.
    pub least: i32,
}

impl Quant {
    /// The words `places, width, group, scale_form`.
    ///
    /// # Errors
    /// The op's own refusal, by name, or a size this host cannot count.
    pub fn from_attributes(w: &[u64]) -> Result<Quant, String> {
        coral_op_quant::fp8::read_words(w)
            .map_err(|why| format!("words {w:?} are refused: {why:?}"))?;
        let n = |i: usize| usize::try_from(w[i]).map_err(|_| format!("word {i} is {}", w[i]));
        let q = Quant {
            places: n(0)?,
            width: n(1)?,
            group: n(2)?,
            scale_form: w[3],
            least: LEAST_POWER,
        };
        q.places
            .checked_mul(q.width)
            .ok_or_else(|| format!("{} rows of {}", q.places, q.width))?;
        Ok(q)
    }

    /// The words `length, group, bits, least` of `coral/quant-mx`: one row.
    ///
    /// # Errors
    /// Words that the op does not take, and 4 bits: no judge of those numbers is here.
    pub fn of_mx(w: &[u64]) -> Result<Quant, String> {
        let [width, group, bits, least] = w else {
            return Err(format!("{} words, not 4", w.len()));
        };
        if *width == 0 || *group == 0 || !width.is_multiple_of(*group) {
            return Err(format!("{width} numbers have no whole groups of {group}"));
        }
        match bits {
            8 => {}
            4 => return Err(format!("{NOT_ASKED}: numbers of 4 bits are not judged yet")),
            _ => return Err(format!("no format of {bits} bits")),
        }
        let size = |n: &u64| usize::try_from(*n).map_err(|e| e.to_string());
        Ok(Quant {
            places: 1,
            width: size(width)?,
            group: size(group)?,
            scale_form: LEAST_BY_A_WORD,
            // A scale is a number of 32 bits.
            least: i32::try_from(*least)
                .ok()
                .filter(|n| *n <= 126)
                .ok_or_else(|| format!("a least scale of 2^-{least}"))?,
        })
    }

    /// The form whose scale is made alike: 1 for each power of two.
    pub(crate) fn scale_kind(&self) -> u64 {
        if self.scale_form == LEAST_BY_A_WORD {
            1
        } else {
            self.scale_form
        }
    }

    /// The operator whose words these are.
    pub(crate) fn id(&self) -> &'static str {
        if self.scale_form == LEAST_BY_A_WORD {
            "coral/quant-mx"
        } else {
            "coral/quant-fp8-e4m3"
        }
    }

    fn form(&self) -> Form {
        Form {
            form: self.scale_form,
            least: self.least,
        }
    }
}

/// **A positive number**: `num 2^exp / den`.
#[derive(Clone, Copy, Debug)]
pub struct GroupScale {
    num: u128,
    exp: i32,
    den: u128,
}

impl GroupScale {
    /// The stored scale `s`; `None` when it is not finite and positive.
    fn of(s: f64) -> Option<GroupScale> {
        let (num, exp) = parts(s)?;
        (s > 0.0).then_some(GroupScale { num, exp, den: 1 })
    }

    /// Its value, rounded a few times.
    fn value(self) -> f64 {
        self.num as f64 / self.den as f64 * 2f64.powi(self.exp)
    }

    /// The exponent `n` when the number is `2^n`.
    fn power_of_two(self) -> Option<i32> {
        (self.den == 1 && self.num.is_power_of_two())
            .then(|| self.exp + self.num.trailing_zeros() as i32)
    }
}

/// `|x| = m 2^e` with `m` odd or 0; `None` for infinity and NaN.
fn parts(x: f64) -> Option<(u128, i32)> {
    if !x.is_finite() {
        return None;
    }
    let bits = x.to_bits();
    let (field, low) = ((bits >> 52) & 0x7ff, u128::from(bits & ((1 << 52) - 1)));
    let (m, e) = if field == 0 {
        (low, -1074)
    } else {
        (low | (1 << 52), field as i32 - 1075)
    };
    if m == 0 {
        return Some((0, 0));
    }
    let z = m.trailing_zeros();
    Some((m >> z, e + z as i32))
}

/// How `p 2^e` compares with `r`.
fn compare(p: u128, e: i32, r: u128) -> Ordering {
    if p == 0 || r == 0 {
        return p.cmp(&r);
    }
    let k = e.unsigned_abs();
    if e >= 0 {
        if k < p.leading_zeros() {
            (p << k).cmp(&r)
        } else {
            Ordering::Greater
        }
    } else if k < r.leading_zeros() {
        p.cmp(&(r << k))
    } else {
        Ordering::Less
    }
}

/// The number of code `c`, times 1,024: `2 c` below 8, else `(8 + c % 8) 2^(c / 8)`.
fn units(c: u8) -> u128 {
    if c < 8 {
        2 * u128::from(c)
    } else {
        u128::from(8 + c % 8) << (c / 8)
    }
}

/// The code of the E4M3 number nearest to `|x| part / QUANT_SLACK` over `s`, ties to the even code.
fn nearest(x: (u128, i32), part: u128, s: GroupScale) -> u8 {
    // Is it below the middle of codes c and c + 1, or on it with c even?
    let stays = |c: u8| {
        let middle = units(c) + units(c + 1);
        let (left, right) = (
            x.0 * part * 2048 * s.den,
            middle * u128::from(QUANT_SLACK) * s.num,
        );
        match compare(left, x.1 - s.exp, right) {
            Ordering::Less => true,
            Ordering::Equal => c.is_multiple_of(2),
            Ordering::Greater => false,
        }
    };
    let (mut lo, mut hi) = (0, TOP_CODE);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if stays(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// A group's magnitude `m 2^e / d`: the largest of `x`, at least the form's least one.
fn magnitude(form: Form, x: &[f64]) -> Option<GroupScale> {
    let mut top: f64 = 0.0;
    for v in x {
        if !v.is_finite() {
            return None;
        }
        top = top.max(v.abs());
    }
    let ((num, exp), least) = (parts(top)?, floor(form));
    Some(
        if compare(num * least.den, exp - least.exp, least.num) == Ordering::Less {
            least
        } else {
            GroupScale { num, exp, den: 1 }
        },
    )
}

/// **The scale of a group of magnitude `a`**.
fn scale(form: Form, a: GroupScale) -> GroupScale {
    let exact = GroupScale {
        den: a.den * TOP,
        ..a
    };
    if as_computed(form) {
        return exact;
    }
    let mut n = -form.least;
    while compare(exact.num, exact.exp - n, exact.den) == Ordering::Greater {
        n += 1;
    }
    GroupScale {
        num: 1,
        exp: n,
        den: 1,
    }
}

/// **The exact result**: a byte an element (the code, and the sign bit of a negative input) and a
/// scale a group.
#[derive(Clone, Debug)]
pub struct Quantized {
    /// The bytes.
    pub codes: Vec<u8>,
    /// The scales.
    pub scales: Vec<GroupScale>,
}

/// The exact result for `x`.
///
/// # Errors
/// Another number of inputs than the words fix, or one that is not a number: the op says nothing of
/// it.
pub fn quantize(q: Quant, x: &[f64]) -> Result<Quantized, String> {
    if x.len() != q.places * q.width {
        return Err(format!(
            "{} inputs, the words fix {} rows of {}",
            x.len(),
            q.places,
            q.width
        ));
    }
    let mut out = Quantized {
        codes: Vec::with_capacity(x.len()),
        scales: Vec::with_capacity(x.len() / q.group),
    };
    for (g, part) in x.chunks_exact(q.group).enumerate() {
        let a = magnitude(q.form(), part)
            .ok_or_else(|| format!("group {g} has an input that is not a number"))?;
        let s = scale(q.form(), a);
        for &v in part {
            let code = nearest(parts(v).unwrap_or((0, 0)), u128::from(QUANT_SLACK), s);
            out.codes.push(if v < 0.0 { code | SIGN } else { code });
        }
        out.scales.push(s);
    }
    Ok(out)
}

/// The op's value, `code * scale`, for the table of ops. Bound: the scale's quotient and its power,
/// and the product, one rounding each. Of an `x` with a bound it is the value for the numbers as
/// they stand, which has to be a right one for every other number within the bound too: a number
/// beside the middle of two codes is not rounded to both.
///
/// # Errors
/// [`quantize`]'s, and an `x` whose bound is more than the op's slack.
pub fn quantized(q: Quant, x: Term<'_>) -> Result<Value, String> {
    let r = quantize(q, x.values)?;
    if !x.is_exact() {
        let scales: Vec<f64> = r.scales.iter().map(|s| s.value()).collect();
        if let Some((_, why)) = refusal(q, x, &r.codes, &scales, u128::from(QUANT_SLACK)) {
            return Err(format!("the input's bound is too wide: {why}"));
        }
    }
    let value = |(i, &c): (usize, &u8)| {
        let v = units(c & !SIGN) as f64 / 1024.0 * r.scales[i / q.group].value();
        if c & SIGN == 0 {
            v
        } else {
            -v
        }
    };
    let values: Vec<f64> = r.codes.iter().enumerate().map(value).collect();
    let bounds = values
        .iter()
        .map(|v| 4.0 * super::sum::U * v.abs())
        .collect();
    Ok(Value::of(values, bounds))
}

/// **The numbers that a kernel would store for `x`**: the exact codes times the exact scales, each
/// rounded once to f32. Each is one number, without a bound.
///
/// # Errors
/// [`quantize`]'s.
pub fn as_stored(q: Quant, x: &[f64]) -> Result<Vec<f64>, String> {
    let r = quantize(q, x)?;
    let scales: Vec<f64> = r
        .scales
        .iter()
        .map(|s| f64::from(s.value() as f32))
        .collect();
    let value = |(i, &c): (usize, &u8)| {
        let size = units(c & !SIGN) as f64 / 1024.0 * scales[i / q.group];
        if c & SIGN == 0 {
            size
        } else {
            -size
        }
    };
    Ok(r.codes.iter().enumerate().map(value).collect())
}

/// **How far each input of a quantizer that no output holds may be off**: by `before`, what a
/// hidden step before it may be off by (`None`: none), and by the quantizer's own roundings
/// ([`QUANT_ROUNDINGS`]) of the number as it may be. At the exact middle of two codes a kernel that
/// divides in 32 bits takes either.
#[must_use]
pub fn moves(x: &[f64], before: Option<&[f64]>) -> Vec<f64> {
    let one = |(i, x): (usize, &f64)| {
        let before = before.map_or(0.0, |of| of[i]);
        before + (x.abs() + before) / f64::from(1u32 << QUANT_ROUNDINGS)
    };
    x.iter().enumerate().map(one).collect()
}

/// **What the results of moved inputs may be**, a number an input: [`CodeReach::middle`], and no
/// farther from it than [`CodeReach::within`].
#[derive(Clone, Debug, PartialEq)]
pub struct CodeReach {
    /// The middle of the numbers that it may be.
    pub middle: Vec<f64>,
    /// How far from there.
    pub within: Vec<f64>,
}

/// **The scales that a group may get**, whose largest number lies between two sizes.
struct Scales {
    form: Form,
    least: GroupScale,
    most: GroupScale,
}

impl Scales {
    /// **The least and the largest number that a size from `low` to `high` may get**, each code by
    /// the scales that give it to such a size.
    fn numbers(&self, low: f64, high: f64) -> (f64, f64) {
        let code =
            |x: f64, s: GroupScale| nearest(parts(x).unwrap_or((0, 0)), u128::from(QUANT_SLACK), s);
        if !as_computed(self.form) {
            // Every power of two from the least to the largest one.
            let of = |s: GroupScale| s.num.trailing_zeros() as i32 + s.exp;
            let all = (of(self.least)..=of(self.most)).map(|exp| GroupScale {
                num: 1,
                exp,
                den: 1,
            });
            let ends =
                all.map(|s| [low, high].map(|x| units(code(x, s)) as f64 / 1024.0 * s.value()));
            return ends.fold((f64::INFINITY, 0.0), |(least, most), [a, b]| {
                (least.min(a), most.max(b))
            });
        }
        let (least, most) = (self.least.value(), self.most.value());
        let one = |c: u8| {
            // The scales at which such a size lies between the two middles around code c.
            let own = units(c);
            let below = (units(c.saturating_sub(1)) + own) as f64 / 2048.0;
            let above = (units((c + 1).min(TOP_CODE)) + own) as f64 / 2048.0;
            let from = if c == TOP_CODE {
                least
            } else {
                (low / above).clamp(least, most)
            };
            let to = if c == 0 {
                most
            } else {
                (high / below).clamp(least, most)
            };
            (own as f64 / 1024.0 * from, own as f64 / 1024.0 * to)
        };
        let all = (code(low, self.most)..=code(high, self.least)).map(one);
        all.fold((f64::INFINITY, 0.0), |(least, most), (a, b)| {
            (least.min(a), most.max(b))
        })
    }
}

/// **The numbers that the result for `x` may be where each input may be off by `moved`**: for each
/// the middle of what it may be, and how far it may lie from there. An input that no middle of two
/// codes is near keeps its code, and then only its group's scale moves it, by as much as the
/// group's largest number may be off; one beside a middle may get the next code on that side, and
/// none on the other. The group's largest number, where it is told which one that is, has the code
/// of 448 by any scale as computed, so it is itself.
///
/// What lies between two codes is within the middle and how far, though no kernel gives it.
///
/// # Errors
/// [`quantize`]'s, another number of moves than of inputs, and a move that is no number, infinite
/// or below 0.
pub fn reach(q: Quant, x: &[f64], moved: &[f64]) -> Result<CodeReach, String> {
    if moved.len() != x.len() {
        return Err(format!("{} moves of {} inputs", moved.len(), x.len()));
    }
    if let Some(i) = moved.iter().position(|m| !m.is_finite() || *m < 0.0) {
        return Err(format!("the move of input {i} is {}", moved[i]));
    }
    quantize(q, x)?;
    let floor = floor(q.form()).value();
    let mut out = CodeReach {
        middle: Vec::with_capacity(x.len()),
        within: Vec::with_capacity(x.len()),
    };
    for (g, (part, moved)) in x
        .chunks_exact(q.group)
        .zip(moved.chunks_exact(q.group))
        .enumerate()
    {
        let sizes: Vec<(f64, f64)> = part
            .iter()
            .zip(moved)
            .map(|(x, m)| ((x.abs() - m).max(0.0), x.abs() + m))
            .collect();
        let of = |top: f64| {
            let a = magnitude(q.form(), &[top])
                .ok_or_else(|| format!("group {g} has a move that is not a number"))?;
            Ok::<_, String>(scale(q.form(), a))
        };
        let (least, most) = sizes.iter().fold((0.0f64, 0.0f64), |(a, b), (low, high)| {
            (a.max(*low), b.max(*high))
        });
        let scales = Scales {
            form: q.form(),
            least: of(least)?,
            most: of(most)?,
        };
        // The one number that is the largest wherever each of them is.
        let first = sizes.iter().position(|(low, _)| *low == least).unwrap_or(0);
        let alone = sizes
            .iter()
            .enumerate()
            .all(|(i, (_, high))| i == first || *high <= least);
        let told = as_computed(q.form()) && alone && least >= floor;
        for (i, ((x, m), (low, high))) in part.iter().zip(moved).zip(&sizes).enumerate() {
            let (low, high) = if told && i == first {
                (*low, *high)
            } else {
                scales.numbers(*low, *high)
            };
            // A number that may pass 0 gets one of the other sign.
            let low = if *m > x.abs() {
                -scales.numbers(0.0, m - x.abs()).1
            } else {
                low
            };
            let middle = (low + high) / 2.0;
            out.middle.push(if *x < 0.0 { -middle } else { middle });
            out.within.push((high - low) / 2.0);
        }
    }
    Ok(out)
}

/// **The numbers that a kernel would store where the op's value is `values`** ([`quantized`]'s):
/// the same codes, and each group's scale rounded once to f32. The scale is told by the value
/// alone: as computed the largest has the code of 448, but in a group below the least magnitude,
/// whose scale is that magnitude's. A power of two is an f32 as it is.
pub fn stored(q: Quant, values: &[f64]) -> Vec<f64> {
    if !as_computed(q.form()) {
        return values.to_vec();
    }
    let least = scale(q.form(), floor(q.form())).value();
    let mut out = Vec::with_capacity(values.len());
    for part in values.chunks(q.group) {
        let s = part.iter().fold(0.0f64, |m, v| m.max(v.abs())) / TOP as f64;
        let s = s.max(least);
        let by = f64::from(s as f32);
        out.extend(part.iter().map(|v| {
            match (parts(*v), GroupScale::of(s)) {
                (Some(size), Some(of)) => {
                    (units(nearest(size, u128::from(QUANT_SLACK), of)) as f64 / 1024.0 * by)
                        .copysign(*v)
                }
                _ => *v,
            }
        }));
    }
    out
}

/// **A wrong number for the judge to refuse**: an element of one row and the number of its code
/// moved by two, times its group's scale. The inputs `x` within the slack of one number have two
/// codes at most, so none has this one. The codes and the scale are those that the products `of`
/// were made with, in the first group that the judge accepts; where it accepts none, the output is
/// wrong already, and they are the exact ones of `x`. A code is taken that is far from 0 and from
/// the largest, and moved up, so that neither its step nor its group's scale is another one. A
/// group with none, as where every number is as large as the largest or 0, gives its largest code
/// moved down.
pub fn two_codes_off(q: Quant, x: &[f64], of: &[f64]) -> Option<(usize, f64)> {
    let off = |g: usize, codes: &[u8], s: f64| {
        let first =
            |of: std::ops::RangeInclusive<u8>| codes.iter().position(|c| of.contains(&(c & !SIGN)));
        let (j, code) = match first(16..=TOP_CODE - 3) {
            Some(j) => (j, (codes[j] & !SIGN) + 2),
            None => (first(TOP_CODE..=TOP_CODE)?, TOP_CODE - 2),
        };
        let size = units(code) as f64 / 1024.0 * s;
        Some((
            g * q.group + j,
            if codes[j] & SIGN == 0 { size } else { -size },
        ))
    };
    let slack = u128::from(QUANT_SLACK);
    let accepted = of.chunks_exact(q.group).enumerate().find_map(|(g, part)| {
        let group = Group::at(
            Term {
                values: x,
                bounds: &[],
            },
            g,
            q.group,
        );
        group
            .scales(q.form(), part)
            .ok()?
            .into_iter()
            .find_map(|s| {
                let codes = part
                    .iter()
                    .map(|v| code_of(*v, s))
                    .collect::<Option<Vec<u8>>>()?;
                group
                    .refusal(q.form(), &codes, s, slack)
                    .is_none()
                    .then(|| off(g, &codes, s))
                    .flatten()
            })
    });
    accepted.or_else(|| {
        let exact = quantize(q, x).ok()?;
        let mut groups = exact
            .codes
            .chunks_exact(q.group)
            .zip(&exact.scales)
            .enumerate();
        groups.find_map(|(g, (codes, s))| off(g, codes, f64::from(s.value() as f32)))
    })
}

/// Whether `s` is the scale of some magnitude from `low` to `high`, one part in `slack` below the
/// one and above the other. With `low` over `high` it has to be so for each magnitude between the
/// two.
fn scale_accepted(
    form: Form,
    (low, high): (GroupScale, GroupScale),
    s: GroupScale,
    slack: u128,
) -> bool {
    // `s times` against `a part / slack`, with s = 448 times as many units as its magnitude where
    // it is as computed.
    let against = |a: GroupScale, times: u128, part: u128| {
        compare(
            s.num * times * slack * a.den,
            s.exp - a.exp,
            a.num * part * s.den,
        )
    };
    let (least, most) = (slack - 1, slack + 1);
    if as_computed(form) {
        return against(low, TOP, least) != Ordering::Less
            && against(high, TOP, most) != Ordering::Greater;
    }
    // 2^n is the scale of the magnitudes above 224 * 2^n and up to 448 * 2^n; the first power, of
    // all up to that.
    let first = -form.least;
    s.power_of_two().is_some_and(|n| {
        n >= first
            && against(low, TOP, least) != Ordering::Less
            && (n == first || against(high, TOP / 2, most) == Ordering::Less)
    })
}

/// **The two parts of the exact result by themselves**: the number of each code, with its sign, and
/// the scale of each group. Multiplied they are [`quantized`]'s.
///
/// # Errors
/// [`quantize`]'s.
pub(crate) fn two_parts(q: Quant, x: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
    let r = quantize(q, x)?;
    let of_code = |c: &u8| {
        let size = units(c & !SIGN) as f64 / 1024.0;
        if c & SIGN == 0 {
            size
        } else {
            -size
        }
    };
    Ok((
        r.codes.iter().map(of_code).collect(),
        r.scales.iter().map(|s| s.value()).collect(),
    ))
}

/// The least and the largest size that a kernel may take number `i` of `x` for: by its bound, and
/// by the one slack.
fn sizes_near(x: Term<'_>, i: usize) -> [f64; 2] {
    let (near, size, off) = (1.0 / QUANT_SLACK as f64, x.values[i].abs(), x.bound(i));
    [
        (size - off).max(0.0) * (1.0 - near),
        (size + off) * (1.0 + near),
    ]
}

/// The scales, by group, that a kernel may give for `x`, as exponents of two: from that of the
/// least sizes that its numbers may have to that of the largest. They are the same but beside a
/// power of two times 448.
///
/// # Errors
/// [`quantize`]'s, and a scale that is no power of two.
fn scales_near(q: Quant, x: Term<'_>) -> Result<Vec<[i32; 2]>, String> {
    let of = |end: usize| -> Result<Vec<i32>, String> {
        let x: Vec<f64> = (0..x.values.len()).map(|i| sizes_near(x, i)[end]).collect();
        let two = |s: &GroupScale| s.power_of_two().ok_or("a scale that is no power of two");
        let of = quantize(q, &x)?.scales;
        Ok(of.iter().map(two).collect::<Result<_, _>>()?)
    };
    Ok(of(0)?
        .into_iter()
        .zip(of(1)?)
        .map(|(a, b)| [a, b])
        .collect())
}

/// **Whether a kernel may give `codes`, the numbers of a row's codes, where the scales are stored
/// elsewhere**: each group has to be right by one scale that it may have, each number by its bound
/// and the slack that [`judge`] gives. That the scale stored beside them is that very one is not
/// asked here: beside a power of two times 448 there are two, and a kernel that stores one and uses
/// the other is not seen.
///
/// # Errors
/// The first group that is no such row, and why.
pub(crate) fn accepts_codes(q: Quant, x: Term<'_>, codes: &[f64]) -> Result<(), String> {
    if (x.values.len(), codes.len()) != (q.width, q.width) {
        return Err(format!(
            "{} codes of {} numbers",
            codes.len(),
            x.values.len()
        ));
    }
    let number = |x: f64, s: GroupScale| {
        let c = nearest(parts(x).unwrap_or((0, 0)), u128::from(QUANT_SLACK), s);
        units(c) as f64 / 1024.0
    };
    for (g, [least, most]) in scales_near(q, x)?.into_iter().enumerate() {
        let wrong = |n: i32| {
            let s = GroupScale {
                num: 1,
                exp: n,
                den: 1,
            };
            (g * q.group..(g + 1) * q.group).find(|&i| {
                let ([low, high], of) = (sizes_near(x, i), codes[i].abs());
                // A number that may lie on the other side of 0 may have a code there, as large as
                // it may go.
                let past = (x.bound(i) - x.values[i].abs()) * (1.0 + 1.0 / QUANT_SLACK as f64);
                let own_side = codes[i] == 0.0 || (codes[i] < 0.0) == (x.values[i] < 0.0);
                let right = if own_side {
                    number(low, s) <= of && of <= number(high, s)
                } else {
                    past > 0.0 && of <= number(past, s)
                };
                // Not a number is in no range.
                !right
            })
        };
        // The first number that is wrong by each scale: told is the one that is so by the last.
        if let Some((n, i)) = (least..=most)
            .map(|n| wrong(n).map(|i| (n, i)))
            .collect::<Option<Vec<_>>>()
            .and_then(|all| all.last().copied())
        {
            return Err(format!(
                "group {g}, number {}: the input is {}, the scale 2^{n}, the code's number {}",
                i - g * q.group,
                x.values[i],
                codes[i]
            ));
        }
    }
    Ok(())
}

/// **Whether a kernel may give `scales`**, one a group.
///
/// # Errors
/// The first group that may not have its scale, and the one that it may.
pub(crate) fn accepts_scales(q: Quant, x: Term<'_>, scales: &[f64]) -> Result<(), String> {
    if (x.values.len(), scales.len()) != (q.width, q.width / q.group) {
        return Err(format!(
            "{} scales of {} numbers",
            scales.len(),
            x.values.len()
        ));
    }
    for (g, (got, [least, most])) in scales.iter().zip(scales_near(q, x)?).enumerate() {
        if (least..=most).all(|n| 2f64.powi(n) != *got) {
            return Err(format!(
                "group {g}: the scale is {got}, a right one 2^{least} to 2^{most}"
            ));
        }
    }
    Ok(())
}

/// **Judge a kernel's result**: `codes` a byte an element, `scales` one a group, in the order of
/// the inputs `x`.
pub fn judge(q: Quant, x: &[f64], codes: &[u8], scales: &[f64]) -> Verdict {
    match refusal(
        q,
        Term {
            values: x,
            bounds: &[],
        },
        codes,
        scales,
        u128::from(QUANT_SLACK),
    ) {
        None => Verdict::passed("quantized", 0.0, None),
        Some((i, why)) => Verdict::refused("quantized", i, why),
    }
}

/// **Whether the products `values` are a result of the op for `x`**, whatever numbers within its
/// bound the inputs are. Each group is taken apart into a scale and a code an element, whose
/// products they have to be exactly, and those are asked as [`judge`] asks them.
///
/// # Errors
/// The first group that is no such result, and why.
pub fn accepted(q: Quant, x: Term<'_>, values: &[f64]) -> Result<(), String> {
    accepted_for(q, (x, Holds::ForEach), values)
}

/// [`accepted`] for a number that no output holds: `values` have to be a result for some numbers
/// within the bounds, since the kernel had one of them and nobody knows which. A group's scale and
/// each of its codes are asked by themselves, so a scale from one end beside a code from the other
/// passes.
///
/// # Errors
/// The first group that is no such result, and why.
pub fn accepted_for_some(q: Quant, x: Term<'_>, values: &[f64]) -> Result<(), String> {
    accepted_for(q, (x, Holds::ForSome), values)
}

fn accepted_for(q: Quant, (x, holds): (Term<'_>, Holds), values: &[f64]) -> Result<(), String> {
    let n = q.places * q.width;
    if (x.values.len(), values.len()) != (n, n) {
        return Err(format!(
            "{} inputs and {} products, the words fix {n}",
            x.values.len(),
            values.len()
        ));
    }
    for (g, part) in values.chunks_exact(q.group).enumerate() {
        let of = Group {
            holds,
            ..Group::at(x, g, q.group)
        };
        let mut why = "no products of a scale".to_string();
        let right = of.scales(q.form(), part)?.into_iter().any(|s| {
            let Some(codes) = part
                .iter()
                .map(|v| code_of(*v, s))
                .collect::<Option<Vec<u8>>>()
            else {
                return false;
            };
            match of.refusal(q.form(), &codes, s, u128::from(QUANT_SLACK)) {
                None => true,
                Some((_, refused)) => {
                    why = refused;
                    false
                }
            }
        });
        if !right {
            return Err(format!("group {g}: {why}"));
        }
    }
    Ok(())
}

/// **Judge an output of the op that is read as one number an element**, code times scale: `got`
/// holds each as an f64, which has room for them all, for the rows of the one operand in `inputs`.
/// A row of which nothing is claimed may hold anything; one of which a part is claimed is refused,
/// since a scale is of a whole group.
pub fn judge_products(
    q: Quant,
    inputs: &[&[&[f64]]],
    got: &[u8],
    claimed: Option<&[bool]>,
) -> Verdict {
    let values = inputs
        .first()
        .and_then(|m| m.first().copied())
        .unwrap_or(&[]);
    let x = Term {
        values,
        bounds: &[],
    };
    judge_products_of(q, x, got, claimed)
}

/// [`judge_products`] for the numbers `of`: with bounds they are numbers that no output holds, and
/// the codes have to be right for some numbers within them ([`accepted_for_some`]).
pub fn judge_products_of(q: Quant, of: Term<'_>, got: &[u8], claimed: Option<&[bool]>) -> Verdict {
    let x = of.values;
    let (n, bytes) = (q.places * q.width, size_of::<f64>());
    if !x.len().is_multiple_of(n) || got.len() != x.len() * bytes {
        let why = format!(
            "{} bytes for {} inputs in rows of {n}: a code times its scale is an f64 here",
            got.len(),
            x.len()
        );
        return Verdict::refused("quantized", None, why);
    }
    for (r, (x, got)) in x
        .chunks_exact(n)
        .zip(got.chunks_exact(n * bytes))
        .enumerate()
    {
        let asked = claimed.map_or(n, |c| c.iter().skip(r * n).take(n).filter(|c| **c).count());
        if asked == 0 {
            continue;
        }
        let products: Vec<f64> = got
            .chunks_exact(bytes)
            .filter_map(|b| Some(f64::from_le_bytes(b.try_into().ok()?)))
            .collect();
        let row = Term {
            values: x,
            bounds: of.bounds.get(r * n..(r + 1) * n).unwrap_or(&[]),
        };
        let right = accepted_for_some(q, row, &products);
        if let Err(why) = right.and_then(|()| {
            (asked == n)
                .then_some(())
                .ok_or("a part of it is claimed".to_string())
        }) {
            return Verdict::refused("quantized", Some(r * n), format!("row {r}: {why}"));
        }
    }
    Verdict::passed("quantized", 0.0, None)
}

/// The byte whose number times `scale` is `v`, exactly.
fn code_of(v: f64, scale: f64) -> Option<u8> {
    let (size, s) = (parts(v)?, GroupScale::of(scale)?);
    let code = nearest(size, u128::from(QUANT_SLACK), s);
    let same = compare(size.0 * 1024, size.1 - s.exp, units(code) * s.num) == Ordering::Equal;
    same.then_some(if v < 0.0 { code | SIGN } else { code })
}

/// **The inputs that share a scale**, each a number and what it may be off by.
struct Group<'a> {
    x: Term<'a>,
    first: usize,
    len: usize,
    holds: Holds,
}

/// **For which numbers within its inputs' bounds a result has to be right**.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Holds {
    /// For each of them: the bound is of our own arithmetic.
    ForEach,
    /// For some: the bound is of what the kernel had, and that is one number.
    ForSome,
}

impl<'a> Group<'a> {
    fn at(x: Term<'a>, g: usize, len: usize) -> Group<'a> {
        Group {
            x,
            first: g * len,
            len,
            holds: Holds::ForEach,
        }
    }

    fn values(&self) -> &'a [f64] {
        &self.x.values[self.first..][..self.len]
    }

    /// The least and the largest size of input `j`.
    fn sizes(&self, j: usize) -> [f64; 2] {
        let (size, off) = (self.values()[j].abs(), self.x.bound(self.first + j));
        if off == 0.0 {
            [size, size]
        } else {
            [(size - off).next_down().max(0.0), (size + off).next_up()]
        }
    }

    /// The scales that the products `of` may have been made with. The largest has the code of 448
    /// by a scale as computed, and one from 224 to 448 in form 1, or a smaller one with the least
    /// scale; a group of zeros tells no scale, and has the exact one.
    fn scales(&self, form: Form, of: &[f64]) -> Result<Vec<f64>, String> {
        let top = of.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if top == 0.0 {
            let a = magnitude(form, self.values()).ok_or("an input that is not a number")?;
            return Ok(vec![scale(form, a).value()]);
        }
        if as_computed(form) {
            let least = scale(form, floor(form)).value();
            // In a group below the least magnitude the largest may have any code, and the scale is
            // that magnitude's, rounded.
            let below = (1..TOP_CODE)
                .map(|c| top * 1024.0 / units(c) as f64)
                .filter(|s| (s / least - 1.0).abs() < 1.0 / 128.0);
            return Ok(std::iter::once(top / TOP as f64).chain(below).collect());
        }
        let (m, e) = parts(top).ok_or("a product that is not a number")?;
        let two = m.ilog2() as i32 + e;
        let first = -form.least;
        Ok([two - 7, two - 8, first]
            .into_iter()
            .filter(|n| *n >= first)
            .map(|n| 2f64.powi(n))
            .collect())
    }

    /// Why `codes` and `s` are refused with a slack of one part in `slack`, and the element of the
    /// group: they have to be right for each number that an input may be, or for some of them
    /// ([`Holds`]). What is asked of a scale and of a code grows with the input, so its two ends
    /// say it: a result is right for each number between them where it is not too small for the
    /// largest nor too large for the least, and for some where it is not too small for the least
    /// nor too large for the largest.
    fn refusal(&self, form: Form, codes: &[u8], s: f64, slack: u128) -> Option<(usize, String)> {
        let ends = |end: usize| {
            magnitude(
                form,
                &(0..self.len)
                    .map(|j| self.sizes(j)[end])
                    .collect::<Vec<f64>>(),
            )
        };
        let (Some(least), Some(most)) = (ends(0), ends(1)) else {
            return Some((
                0,
                "an input that is not a number: the op says nothing of it".to_string(),
            ));
        };
        let Some(by) = GroupScale::of(s) else {
            return Some((0, format!("the scale {s} is not finite and positive")));
        };
        let ends = match self.holds {
            Holds::ForEach => (most, least),
            Holds::ForSome => (least, most),
        };
        if !scale_accepted(form, ends, by, slack) {
            return Some((
                0,
                format!(
                    "the scale is {s}, the exact one {}",
                    scale(form, most).value()
                ),
            ));
        }
        // `nearest` counts in parts of QUANT_SLACK; both ends are put over `slack` through the
        // scale's denominator.
        let over = GroupScale {
            num: by.num * slack,
            den: by.den * u128::from(QUANT_SLACK),
            ..by
        };
        for (j, (&byte, &v)) in codes.iter().zip(self.values()).enumerate() {
            let [near, far] = self.sizes(j).map(|size| parts(size).unwrap_or((0, 0)));
            let code = byte & !SIGN;
            // An input that may be 0 or of either sign has the code of 0 alone, for its least size
            // is 0.
            let (small, large) = match self.holds {
                Holds::ForEach => (far, near),
                Holds::ForSome => (near, far),
            };
            let (lo, hi) = (
                nearest(small, slack - 1, over),
                nearest(large, slack + 1, over),
            );
            // Of the other sign it is no larger than what the bound has beyond 0.
            let beyond = self.x.bound(self.first + j) - v.abs();
            let other_sign = (byte & SIGN != 0) != (v < 0.0);
            let hi = if self.holds == Holds::ForSome && other_sign && beyond >= 0.0 {
                nearest(parts(beyond.next_up()).unwrap_or((0, 0)), slack + 1, over)
            } else {
                hi
            };
            let sign_ok = code == 0 || !other_sign || self.holds == Holds::ForSome && beyond > 0.0;
            if !(lo..=hi).contains(&code) || !sign_ok {
                let why =
                    format!("the input is {v}, the scale {s}: the byte is {byte:#04x}, the code must be {lo} to {hi}");
                return Some((j, why));
            }
        }
        None
    }
}

/// Why the result is refused with a slack of one part in `slack`, and the element.
fn refusal(
    q: Quant,
    x: Term<'_>,
    codes: &[u8],
    scales: &[f64],
    slack: u128,
) -> Option<(Option<usize>, String)> {
    let n = q.places * q.width;
    if x.values.len() != n || codes.len() != n || scales.len() != n / q.group {
        let got = (x.values.len(), codes.len(), scales.len());
        return Some((
            None,
            format!(
                "inputs, codes and scales are {got:?}, the words fix {n}, {n} and {}",
                n / q.group
            ),
        ));
    }
    codes
        .chunks_exact(q.group)
        .zip(scales)
        .enumerate()
        .find_map(|(g, (codes, s))| {
            let (j, why) = Group::at(x, g, q.group).refusal(q.form(), codes, *s, slack)?;
            Some((Some(g * q.group + j), format!("group {g}: {why}")))
        })
}

#[cfg(test)]
#[path = "quant_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "reach_tests.rs"]
mod reach_tests;
