//! **The part of a fact's box in which a changed word can be read.** A fact over a table of a
//! server has a point for each word of it, tens of millions where every request slot has a row as
//! long as the longest text. One changed word is read at a few of them, and only there can it break
//! the fact ([`super::words_on`], and [`super::unit::Unit::facts_hold`]).
use coral_plan_analysis::args::{linear_at, DeviceAddr, RealArgs};
use coral_plan_ir::data::{kind_width, AffineData, LinearData, WordData};

/// A part of a box: of each coordinate the first value and the one behind the last.
pub type Part = Vec<(i64, i64)>;

/// The points of the box `0 <= x[d] < sizes[d]` at which `at_0`, and `by[d]` more for each step of
/// coordinate `d`, may lie in `first..=last`: a part that has all of them, and more where several
/// coordinates make one number. `None` where there is none.
#[must_use]
pub fn part_with(
    sizes: &[i64],
    at_0: i64,
    by: &[i64],
    (first, last): (i128, i128),
) -> Option<Part> {
    let mut part: Vec<(i128, i128)> = sizes.iter().map(|n| (0, i128::from(*n) - 1)).collect();
    if part.iter().any(|(from, to)| from > to) {
        return None;
    }
    let by: Vec<i128> = by.iter().map(|x| i128::from(*x)).collect();
    // What the other coordinates leave to one of them says more once they are narrower.
    for _ in 0..=sizes.len() {
        let ends: Vec<(i128, i128)> = part
            .iter()
            .zip(&by)
            .map(|((from, to), by)| ((from * by).min(to * by), (from * by).max(to * by)))
            .collect();
        let all =
            |of: fn(&(i128, i128)) -> i128| i128::from(at_0) + ends.iter().map(of).sum::<i128>();
        let (least, most) = (all(|x| x.0), all(|x| x.1));
        if most < first || last < least {
            return None;
        }
        for (d, step) in by.iter().enumerate().filter(|x| *x.1 != 0) {
            // By how much this coordinate may move the number, with the others anywhere in their
            // parts.
            let (low, high) = (first - (most - ends[d].1), last - (least - ends[d].0));
            let up = |n: i128, by: i128| -((-n).div_euclid(by));
            let (from, to) = if *step > 0 {
                (up(low, *step), high.div_euclid(*step))
            } else {
                (up(-high, -step), (-low).div_euclid(-step))
            };
            part[d] = (part[d].0.max(from), part[d].1.min(to));
            if part[d].0 > part[d].1 {
                return None;
            }
        }
    }
    let ends =
        |(from, to): (i128, i128)| Some((i64::try_from(from).ok()?, i64::try_from(to + 1).ok()?));
    // They lie in the box, whose lengths are such numbers.
    part.into_iter().map(ends).collect()
}

/// The part of the box in which `w` reads one of the `bytes` bytes at `at`; an inner `None` where
/// it reads none of them. `None` where `w` has no place.
#[must_use]
pub fn part_reading(
    args: &RealArgs,
    sizes: &[i64],
    w: &WordData,
    (at, bytes): (DeviceAddr, u64),
) -> Option<Option<Part>> {
    let base = args.base.get(usize::try_from(w.buffer.0).ok()?)?;
    if base.device != at.device || bytes == 0 {
        return Some(None);
    }
    let mut x = vec![0; sizes.len()];
    let at_0 = linear_at(args, &x, &w.index)?;
    let mut by = vec![];
    for d in 0..sizes.len() {
        x[d] = 1;
        by.push(linear_at(args, &x, &w.index)?.checked_sub(at_0)?);
        x[d] = 0;
    }
    let width = i128::from(kind_width(&w.kind));
    let from = i128::from(at.offset) - i128::from(base.offset);
    let read = [from, from + i128::from(bytes) - 1].map(|b| b.div_euclid(width));
    Some(part_with(sizes, at_0, &by, (read[0], read[1])))
}

/// How many points `part` has.
#[must_use]
pub fn points_of(part: &[(i64, i64)]) -> i128 {
    part.iter()
        .map(|(from, to)| i128::from(to - from))
        .product()
}

/// `a` with the first point of `part` as its point 0: what it is at `x` there is what `a` is at `x`
/// and that point together.
#[must_use]
pub fn from_part(args: &RealArgs, a: &AffineData, part: &[(i64, i64)]) -> Option<AffineData> {
    let first: Vec<i64> = part.iter().map(|x| x.0).collect();
    let none = vec![0; part.len()];
    let moved = |l: &LinearData| {
        let by = linear_at(args, &first, l)?.checked_sub(linear_at(args, &none, l)?)?;
        Some(LinearData {
            constant: l.constant.checked_add(by)?,
            ..l.clone()
        })
    };
    let word = |(by, w): &(i64, WordData)| {
        Some((
            *by,
            WordData {
                index: moved(&w.index)?,
                ..w.clone()
            },
        ))
    };
    Some(AffineData {
        linear: moved(&a.linear)?,
        words: a.words.iter().map(word).collect::<Option<_>>()?,
    })
}
