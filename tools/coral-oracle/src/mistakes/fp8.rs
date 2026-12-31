//! **The plain mistakes around FP8 numbers**: a code of 8 bits times a scale that a block of
//! numbers shares. Those of the rounding (`coral/quant-fp8-e4m3`, `coral/quant-mx`), and those of a
//! product whose row and weight are such numbers (`coral/matmul`, `coral/expert-product`), where a
//! kernel reads two tables of scales beside the codes.
//!
//! A mistake sees numbers, not codes. So a block's scale is worked out from its numbers
//! ([`scale_of`]): the largest number has the largest code by which all of them are codes. Where a
//! file has another scale for the same numbers, the wrong scale here is another wrong one than a
//! kernel's, and still wrong.
use super::{tensor, Items, Mistake};
use crate::judge::stored::{e4m3_val, Elem};
use crate::oracle::experts::PickProduct;
use crate::oracle::quant::Quant;
use crate::oracle::Op;
use crate::policy::mistakes::{Required, When, ALWAYS};

/// How many numbers share a scale: of a row, of a weight's inputs, and of a weight's outputs. Every
/// served FP8 product has this block.
pub const GROUP: usize = 128;
/// The largest number of a code, and the code.
const TOP: f64 = 448.0;
const TOP_CODE: u8 = 126;
/// The least that a group's largest number counts as, in form 2 and in the two others.
fn least(form: u64) -> f64 {
    if form == 2 {
        1.0 / 512.0
    } else {
        1e-10
    }
}

/// The rounding's list.
pub const ROUNDING: &[Mistake] = &[
    Mistake {
        name: "rounded-toward-zero",
        wrong: |w, i| rounded(Quant::from_attributes(w)?, i, &own, Codes::TowardZero),
    },
    Mistake {
        name: "other-form-of-the-scale",
        wrong: |w, i| rounded(Quant::from_attributes(w)?, i, &other_form, Codes::Nearest),
    },
    Mistake {
        name: "scale-of-the-next-group",
        wrong: |w, i| rounded(Quant::from_attributes(w)?, i, &next, Codes::OfTheOwnScale),
    },
    Mistake {
        name: "scale-of-the-whole-row",
        wrong: |w, i| rounded(Quant::from_attributes(w)?, i, &of_row, Codes::Nearest),
    },
];

/// More of the rounding's.
pub const ROUNDING_MORE: &[Mistake] = &[
    Mistake {
        name: "largest-as-nans-code",
        wrong: |w, i| rounded(Quant::from_attributes(w)?, i, &own, Codes::NanForTheLargest),
    },
    Mistake {
        name: "sign-left-out",
        wrong: |w, i| rounded(Quant::from_attributes(w)?, i, &own, Codes::WithoutSign),
    },
    Mistake {
        name: "no-least-scale",
        wrong: |w, i| rounded(Quant::from_attributes(w)?, i, &no_least, Codes::Nearest),
    },
    // Form 0 for form 2, and form 2 for the others.
    Mistake {
        name: "another-least-magnitude",
        wrong: |w, i| {
            let other = |g: &GroupNumbers, by: ScaleRule| {
                let form = if by.form == 2 { 0 } else { 2 };
                scale(g.largest, ScaleRule { form, ..by })
            };
            rounded(Quant::from_attributes(w)?, i, &other, Codes::Nearest)
        },
    },
    Mistake {
        name: "last-group-left-out",
        wrong: |w, i| without_last_group(Quant::from_attributes(w)?, i),
    },
];

/// The list of `coral/quant-mx`, whose scale is a power of two that no word but the least one says
/// more of.
pub const MX: &[Mistake] = &[
    Mistake {
        name: "rounded-toward-zero",
        wrong: |w, i| rounded(Quant::of_mx(w)?, i, &own, Codes::TowardZero),
    },
    Mistake {
        name: "other-form-of-the-scale",
        wrong: |w, i| rounded(Quant::of_mx(w)?, i, &other_form, Codes::Nearest),
    },
    Mistake {
        name: "scale-of-the-next-group",
        wrong: |w, i| rounded(Quant::of_mx(w)?, i, &next, Codes::OfTheOwnScale),
    },
    Mistake {
        name: "scale-of-the-whole-row",
        wrong: |w, i| rounded(Quant::of_mx(w)?, i, &of_row, Codes::Nearest),
    },
    // As a kernel that stops at the least scale of the kept rows, `2^-22`, where the word says
    // `2^-33`.
    Mistake {
        name: "least-scale-2048-times-larger",
        wrong: |w, i| rounded(Quant::of_mx(w)?, i, &larger_least, Codes::Nearest),
    },
    Mistake {
        name: "largest-as-nans-code",
        wrong: |w, i| rounded(Quant::of_mx(w)?, i, &own, Codes::NanForTheLargest),
    },
    Mistake {
        name: "sign-left-out",
        wrong: |w, i| rounded(Quant::of_mx(w)?, i, &own, Codes::WithoutSign),
    },
    Mistake {
        name: "last-group-left-out",
        wrong: |w, i| without_last_group(Quant::of_mx(w)?, i),
    },
];

/// The list of `coral/mx-codes`, by the numbers of the codes alone. The scale of the next group is
/// the one that they are made with.
pub const MX_CODES: &[Mistake] = &[
    Mistake {
        name: "rounded-toward-zero",
        wrong: |w, i| parts(Quant::of_mx(w)?, i, &own, Codes::TowardZero).map(|p| p.0),
    },
    Mistake {
        name: "other-form-of-the-scale",
        wrong: |w, i| parts(Quant::of_mx(w)?, i, &other_form, Codes::Nearest).map(|p| p.0),
    },
    Mistake {
        name: "scale-of-the-next-group",
        wrong: |w, i| parts(Quant::of_mx(w)?, i, &next, Codes::Nearest).map(|p| p.0),
    },
    Mistake {
        name: "scale-of-the-whole-row",
        wrong: |w, i| parts(Quant::of_mx(w)?, i, &of_row, Codes::Nearest).map(|p| p.0),
    },
    Mistake {
        name: "least-scale-2048-times-larger",
        wrong: |w, i| parts(Quant::of_mx(w)?, i, &larger_least, Codes::Nearest).map(|p| p.0),
    },
    Mistake {
        name: "largest-as-nans-code",
        wrong: |w, i| parts(Quant::of_mx(w)?, i, &own, Codes::NanForTheLargest).map(|p| p.0),
    },
    Mistake {
        name: "sign-left-out",
        wrong: |w, i| parts(Quant::of_mx(w)?, i, &own, Codes::WithoutSign).map(|p| p.0),
    },
    Mistake {
        name: "last-group-left-out",
        wrong: |w, i| {
            let q = Quant::of_mx(w)?;
            let mut codes = parts(q, i, &own, Codes::Nearest)?.0;
            let from = codes.len() - q.group;
            codes[from..].fill(0.0);
            Ok(codes)
        },
    },
];

/// The list of `coral/mx-scales`.
pub const MX_SCALES: &[Mistake] = &[
    Mistake {
        name: "other-form-of-the-scale",
        wrong: |w, i| parts(Quant::of_mx(w)?, i, &other_form, Codes::Nearest).map(|p| p.1),
    },
    Mistake {
        name: "scale-of-the-next-group",
        wrong: |w, i| parts(Quant::of_mx(w)?, i, &next, Codes::Nearest).map(|p| p.1),
    },
    Mistake {
        name: "scale-of-the-whole-row",
        wrong: |w, i| parts(Quant::of_mx(w)?, i, &of_row, Codes::Nearest).map(|p| p.1),
    },
    Mistake {
        name: "least-scale-2048-times-larger",
        wrong: |w, i| parts(Quant::of_mx(w)?, i, &larger_least, Codes::Nearest).map(|p| p.1),
    },
];

/// By name what a contract with `coral/mx-scales` is asked for.
pub const MX_SCALES_REQUIRED: &[Required] = &[
    ("other-form-of-the-scale", ALWAYS),
    ("scale-of-the-next-group", &[When::Over(0, 1)]),
    ("scale-of-the-whole-row", &[When::Over(0, 1)]),
    ("least-scale-2048-times-larger", ALWAYS),
];

/// By name what a contract with `coral/quant-mx` is asked for.
pub const MX_REQUIRED: &[Required] = &[
    ("rounded-toward-zero", ALWAYS),
    ("other-form-of-the-scale", ALWAYS),
    ("scale-of-the-next-group", &[When::Over(0, 1)]),
    ("scale-of-the-whole-row", &[When::Over(0, 1)]),
    ("least-scale-2048-times-larger", ALWAYS),
    ("largest-as-nans-code", ALWAYS),
    ("sign-left-out", ALWAYS),
    ("last-group-left-out", &[When::Over(0, 1)]),
];

/// The list of a rounding that another step of the unit reads, beside the one of every rounding. A
/// number at the middle of two codes may be anything between them
/// ([`crate::oracle::quant::reach`]), and a kernel that rounds to no code at all gives such
/// numbers, so every unit is asked for it. A rounding whose codes are stored cannot make this
/// mistake: what it stores are codes.
pub const HIDDEN: &[Mistake] = &[Mistake {
    name: "not-rounded-at-all",
    wrong: |_, i| tensor(i.own(), 0).map(<[f64]>::to_vec),
}];

/// The list of a product over codes, beside the one of every product.
pub const PRODUCT: &[Mistake] = &[
    Mistake {
        name: "rows-codes-read-as-signed",
        wrong: |w, i| product(w, i, Wrong::SignedRow),
    },
    Mistake {
        name: "weights-codes-read-as-signed",
        wrong: |w, i| product(w, i, Wrong::SignedWeight),
    },
    Mistake {
        name: "rows-scale-of-the-next-group",
        wrong: |w, i| product(w, i, Wrong::RowScale),
    },
    Mistake {
        name: "weights-scale-of-the-next-block",
        wrong: |w, i| product(w, i, Wrong::ScaleBeside),
    },
    Mistake {
        name: "weights-scale-of-the-block-below",
        wrong: |w, i| product(w, i, Wrong::ScaleBelow),
    },
    Mistake {
        name: "last-group-left-out",
        wrong: |w, i| product(w, i, Wrong::LastGroup),
    },
];

/// More of a product with one weight for all rows. Where a step has as many rows as the weight has
/// outputs, both operands are codes of one size, and nothing but the numbers says which is which.
pub const DENSE: &[Mistake] = &[Mistake {
    name: "operands-exchanged",
    wrong: exchanged,
}];

/// The product with the row and the weight in each other's place: number `n` of row `t` is row `n`
/// times row `t` of the weight. A row that is not judged counts as one that is, since nothing here
/// says what it holds.
fn exchanged(_: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    let (x, w) = (tensor(items.own(), 0)?, tensor(items.own(), 1)?);
    if x.is_empty() || w.len() < x.len() {
        return Err("no weight for the row".into());
    }
    let out = w.len() / x.len();
    let of_weight = &w[items.number() % out * x.len()..][..x.len()];
    let row = |n: usize| {
        tensor(&items.all[n % items.all.len()].0, 0).map(|x| super::product::dot(x, of_weight))
    };
    (0..out).map(row).collect()
}

/// What a rounding knows of a group.
struct GroupNumbers {
    largest: f64,
    own: f64,
    next: f64,
    of_row: f64,
}

/// How a rounding makes a scale: its form 0, 1 or 2, and the least one of form 1, `2^-least`.
#[derive(Clone, Copy)]
struct ScaleRule {
    form: u64,
    least: i32,
}

fn own(g: &GroupNumbers, _: ScaleRule) -> f64 {
    g.own
}

fn next(g: &GroupNumbers, _: ScaleRule) -> f64 {
    g.next
}

fn of_row(g: &GroupNumbers, _: ScaleRule) -> f64 {
    g.of_row
}

fn no_least(g: &GroupNumbers, _: ScaleRule) -> f64 {
    g.largest / TOP
}

/// A power of two where the rounding has none, and none where it has one.
fn other_form(g: &GroupNumbers, by: ScaleRule) -> f64 {
    let form = u64::from(by.form != 1);
    scale(g.largest, ScaleRule { form, ..by })
}

/// A least scale 2,048 times larger.
fn larger_least(g: &GroupNumbers, by: ScaleRule) -> f64 {
    let least = by.least - 11;
    scale(g.largest, ScaleRule { least, ..by })
}

/// The rounding with nothing in its last group.
fn without_last_group(q: Quant, items: &Items<'_>) -> Result<Vec<f64>, String> {
    let mut y = rounded(q, items, &own, Codes::Nearest)?;
    let from = y.len() - q.group;
    y[from..].fill(0.0);
    Ok(y)
}

/// How a number becomes a code.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Codes {
    Nearest,
    TowardZero,
    /// The codes are those of the group's own scale, and another one is stored beside them.
    OfTheOwnScale,
    NanForTheLargest,
    WithoutSign,
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// The scale of a group whose largest number is `largest`.
fn scale(largest: f64, by: ScaleRule) -> f64 {
    if by.form != 1 {
        return largest.max(least(by.form)) / TOP;
    }
    let mut two = 2f64.powi(-by.least);
    while two < largest / TOP {
        two *= 2.0;
    }
    two
}

/// The code nearest to `x`, by its number.
fn nearest(x: f64) -> f64 {
    Elem::E4m3.round(x)
}

/// The codes' numbers of the item's rows, with the scale that `by` takes and codes by `how`, and
/// the scale of each group.
fn parts(
    q: Quant,
    items: &Items<'_>,
    by: &dyn Fn(&GroupNumbers, ScaleRule) -> f64,
    how: Codes,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let x = tensor(items.own(), 0)?;
    if x.len() != q.places * q.width {
        return Err(format!("{} numbers for {q:?}", x.len()));
    }
    let rule = ScaleRule {
        form: q.scale_kind(),
        least: q.least,
    };
    let groups: Vec<&[f64]> = x.chunks_exact(q.group).collect();
    let (mut y, mut scales) = (
        Vec::with_capacity(x.len()),
        Vec::with_capacity(groups.len()),
    );
    for (g, group) in groups.iter().enumerate() {
        let row = &x[g * q.group / q.width * q.width..][..q.width];
        let of = GroupNumbers {
            largest: largest(group),
            own: scale(largest(group), rule),
            next: scale(largest(groups[(g + 1) % groups.len()]), rule),
            of_row: scale(largest(row), rule),
        };
        // A scale is stored in 32 bits, and a code times it is one number of an f64.
        let s = f64::from(by(&of, rule) as f32);
        let one = |x: &f64| {
            let of_code = nearest(
                x / if how == Codes::OfTheOwnScale {
                    of.own
                } else {
                    s
                },
            );
            match how {
                Codes::TowardZero if of_code.abs() > (x / s).abs() => below(of_code),
                Codes::NanForTheLargest if of_code.abs() == TOP => f64::NAN,
                Codes::WithoutSign => of_code.abs(),
                _ => of_code,
            }
        };
        y.extend(group.iter().map(one));
        scales.push(s);
    }
    Ok((y, scales))
}

/// The same as products, each code's number times its group's scale.
fn rounded(
    q: Quant,
    items: &Items<'_>,
    by: &dyn Fn(&GroupNumbers, ScaleRule) -> f64,
    how: Codes,
) -> Result<Vec<f64>, String> {
    let (codes, scales) = parts(q, items, by, how)?;
    Ok(codes
        .iter()
        .enumerate()
        .map(|(i, code)| code * scales[i / q.group])
        .collect())
}

/// The number of the code before that of `x`, toward zero.
fn below(x: f64) -> f64 {
    let code = code_of(x.abs()).unwrap_or(0).saturating_sub(1);
    f64::from(e4m3_val(code)).copysign(x)
}

/// The code whose number is `x`, not negative; `None` where no code has it.
fn code_of(x: f64) -> Option<u8> {
    // Every number of a code is a multiple of 2^-9 with at most four digits.
    let n = x * 512.0;
    if !(0.0..=TOP * 512.0).contains(&n) || n.fract() != 0.0 {
        return None;
    }
    let n = n as u32;
    if n < 8 {
        return u8::try_from(n).ok();
    }
    let up = n.ilog2() - 3;
    if n >> up << up != n {
        return None;
    }
    u8::try_from(8 * up + (n >> up)).ok()
}

/// **The scale of the block `x`**: `None` for zeros, and for numbers that are no codes times one
/// scale.
#[must_use]
pub fn scale_of<'x>(x: impl Iterator<Item = &'x f64> + Clone) -> Option<f64> {
    let top = x.clone().fold(0.0f64, |m, x| m.max(x.abs()));
    if top == 0.0 {
        return None;
    }
    let fits = |s: &f64| x.clone().all(|x| code_of((x / s).abs()).is_some());
    (1..=TOP_CODE)
        .rev()
        .map(|c| top / f64::from(e4m3_val(c)))
        .find(fits)
}

/// What a kernel of a product over codes does wrong.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Wrong {
    /// The bytes of the row are taken for whole numbers with a sign.
    SignedRow,
    SignedWeight,
    /// A group of the row gets the scale of the one behind it.
    RowScale,
    /// A block of the weight gets the scale of the one for the next inputs, or for the next
    /// outputs.
    ScaleBeside,
    ScaleBelow,
    LastGroup,
}

/// The byte of `x`, a code's number, as a whole number with a sign.
fn signed(x: f64) -> f64 {
    let code = f64::from(code_of(x.abs()).unwrap_or(0));
    if x.is_sign_negative() {
        code - 128.0
    } else {
        code
    }
}

/// How much too large a block is with the scale `other` for its own; a block of zeros has the least
/// one.
fn ratio(own: Option<f64>, other: Option<f64>) -> f64 {
    own.map_or(1.0, |own| other.unwrap_or(least(0) / TOP) / own)
}

/// `w * x` with one mistake, `w` in rows of `x`.
fn times(x: &[f64], w: &[f64], wrong: Wrong) -> Result<Vec<f64>, String> {
    let (inner, out) = (x.len(), w.len() / x.len().max(1));
    if inner < 2 * GROUP || inner % GROUP != 0 || out == 0 || out % GROUP != 0 {
        return Err(format!(
            "{out} by {inner} numbers are not several blocks of {GROUP}"
        ));
    }
    let across = inner / GROUP;
    let rows: Vec<Option<f64>> = x.chunks_exact(GROUP).map(|g| scale_of(g.iter())).collect();
    let mut of_row = x.to_vec();
    if wrong == Wrong::SignedRow {
        for (g, s) in of_row.chunks_exact_mut(GROUP).zip(&rows) {
            let s = s.unwrap_or(least(0) / TOP);
            g.iter_mut().for_each(|x| *x = signed(*x / s) * s);
        }
    }
    let blocks: Vec<&[f64]> = w.chunks_exact(GROUP * inner).collect();
    let scales = |b: usize| -> Vec<Option<f64>> {
        let block = blocks[b % blocks.len()];
        let one = |g: usize| {
            scale_of(
                block
                    .chunks_exact(inner)
                    .flat_map(move |r| &r[g * GROUP..][..GROUP]),
            )
        };
        (0..across).map(one).collect()
    };
    let mut y = Vec::with_capacity(out);
    for (b, block) in blocks.iter().enumerate() {
        let own = if matches!(
            wrong,
            Wrong::SignedWeight | Wrong::ScaleBeside | Wrong::ScaleBelow
        ) {
            scales(b)
        } else {
            vec![]
        };
        let factor: Vec<f64> = match wrong {
            Wrong::SignedRow | Wrong::SignedWeight => vec![1.0; across],
            Wrong::LastGroup => (0..across)
                .map(|g| f64::from(u8::from(g + 1 < across)))
                .collect(),
            Wrong::RowScale => (0..across)
                .map(|g| ratio(rows[g], rows[(g + 1) % across]))
                .collect(),
            Wrong::ScaleBeside => (0..across)
                .map(|g| ratio(own[g], own[(g + 1) % across]))
                .collect(),
            Wrong::ScaleBelow => {
                if blocks.len() < 2 {
                    return Err("the weight has one block of outputs".into());
                }
                own.iter()
                    .zip(scales(b + 1))
                    .map(|(own, below)| ratio(*own, below))
                    .collect()
            }
        };
        for r in block.chunks_exact(inner) {
            let part = |g: usize| {
                let (x, w) = (&of_row[g * GROUP..][..GROUP], &r[g * GROUP..][..GROUP]);
                match own.get(g).filter(|_| wrong == Wrong::SignedWeight) {
                    Some(s) => {
                        let s = s.unwrap_or(least(0) / TOP);
                        x.iter()
                            .zip(w)
                            .map(|(x, w)| x * signed(w / s) * s)
                            .sum::<f64>()
                    }
                    None => super::product::dot(x, w),
                }
            };
            y.push((0..across).map(|g| factor[g] * part(g)).sum());
        }
    }
    Ok(y)
}

/// The item's product with one mistake: of its row with a weight, or with the matrix of each expert
/// that it takes.
fn product(words: &[u64], items: &Items<'_>, wrong: Wrong) -> Result<Vec<f64>, String> {
    let own = items.own();
    if own.len() == 2 {
        return times(tensor(own, 0)?, tensor(own, 1)?, wrong);
    }
    let (
        Op::ExpertProduct {
            words:
                PickProduct {
                    inner,
                    out,
                    own: each,
                    from,
                    ..
                },
            ..
        },
        _,
    ) = Op::from_attributes("coral/expert-product", words)?
    else {
        return Err("not a product of experts".into());
    };
    let (x, ids) = (tensor(own, 0)?, tensor(own, 1)?);
    let parts = (2..own.len())
        .map(|p| tensor(own, p))
        .collect::<Result<Vec<_>, _>>()?;
    let matrices: Vec<&[f64]> = parts
        .iter()
        .flat_map(|p| p.chunks_exact(inner * out))
        .collect();
    let mut y = Vec::with_capacity(ids.len() * out);
    for (j, id) in ids.iter().enumerate() {
        let x = x
            .get(if each { j * inner } else { 0 }..)
            .and_then(|x| x.get(..inner))
            .ok_or("a row of another width")?;
        match (*id as usize)
            .checked_sub(from)
            .and_then(|at| matrices.get(at))
        {
            Some(w) => y.extend(times(x, w, wrong)?),
            // Another device has it, and the operator gives zeros.
            None => y.extend(std::iter::repeat_n(0.0, out)),
        }
    }
    Ok(y)
}

#[cfg(test)]
#[path = "fp8_tests.rs"]
mod tests;
