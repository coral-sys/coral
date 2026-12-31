//! **Codes of 8 bits with scales, as the values' check reads and writes them** ([`Elem::Scaled`]):
//! a number is a code times the scale that its block shares.
//!
//! The place of such numbers is a list of spans: the runs of codes that have one scale each, and
//! after all of them the scale of each run, in the same order. Runs may share a scale, as the rows
//! of a weight's block do. So whatever copies, compares or puts back the bytes of a place knows
//! nothing of codes.
use super::ranges::Span;
use coral_oracle::judge::stored::Elem;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

/// The largest number of a code, and the least that a block's largest number counts as.
const TOP: f64 = 448.0;
const LEAST: f64 = 1e-10;

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

/// The runs of codes at `of`, and the scale of each.
fn parts(of: &[Span]) -> (&[Span], &[Span]) {
    of.split_at(of.len() / 2)
}

/// `codes` and the `scales` of its runs as one place.
///
/// # Errors
/// Not one scale a run, a scale that is no f32, or runs of more than one length.
pub fn place(codes: Vec<Span>, scales: Vec<Span>) -> Result<Vec<Span>, String> {
    if codes.len() != scales.len() || scales.iter().any(|s| s.bytes != 4) {
        return Err(format!(
            "{} runs of codes with {} scales",
            codes.len(),
            scales.len()
        ));
    }
    // A number finds its run by the length of one.
    if codes.iter().any(|run| run.bytes != codes[0].bytes) {
        return Err("runs of codes of more than one length".into());
    }
    Ok([codes, scales].concat())
}

/// How many numbers stand at `of`.
pub fn count(of: &[Span]) -> usize {
    to_usize(parts(of).0.iter().map(|s| s.bytes).sum())
}

/// How many numbers of a row share a scale: the runs from the first one on, as long as the scale
/// stays. A weight's block has the same scale again in its other rows, and those are not counted.
pub fn group(of: &[Span]) -> Option<usize> {
    let (runs, scales) = parts(of);
    let first = scales.first()?;
    Some(to_usize(
        runs.iter()
            .zip(scales)
            .take_while(|(_, s)| *s == first)
            .map(|(r, _)| r.bytes)
            .sum(),
    ))
}

/// The numbers that `bytes` hold, which lie at `of`.
pub fn read(of: &[Span], bytes: &[u8]) -> Vec<f64> {
    let (mut codes, scales) = bytes.split_at(count(of));
    let mut out = Vec::with_capacity(codes.len());
    for (run, scale) in parts(of).0.iter().zip(Elem::F32.values(scales)) {
        let (now, rest) = codes.split_at(to_usize(run.bytes));
        out.extend(Elem::E4m3.values(now).into_iter().map(|c| c * scale));
        codes = rest;
    }
    out
}

/// The numbers `part` of those that `bytes` hold, which lie at `of`: a weight of all experts has
/// 130 million, and few are asked.
///
/// # Errors
/// Numbers that are not there, or runs of more than one length.
pub fn part(of: &[Span], bytes: &[u8], part: &Range<usize>) -> Result<Vec<f64>, String> {
    let (runs, n) = (parts(of).0, count(of));
    let long = runs.first().map_or(1, |r| to_usize(r.bytes));
    let some = runs
        .get(part.start / long..part.end.div_ceil(long))
        .filter(|_| part.end <= n && part.start <= part.end);
    let some = some.ok_or_else(|| format!("numbers {part:?} are not all there"))?;
    if long * runs.len() != n || some.iter().any(|r| to_usize(r.bytes) != long) {
        return Err("runs of codes of more than one length".into());
    }
    let scale = |i: usize| {
        Elem::F32
            .get(&bytes[n + 4 * i..n + 4 * i + 4], 0)
            .unwrap_or(f64::NAN)
    };
    let mut out = Vec::with_capacity(part.len());
    for i in part.start / long..part.end.div_ceil(long) {
        let (from, to) = (part.start.max(i * long), part.end.min((i + 1) * long));
        let by = scale(i);
        out.extend(
            Elem::E4m3
                .values(&bytes[from..to])
                .into_iter()
                .map(|c| c * by),
        );
    }
    Ok(out)
}

/// The runs of `of` that hold the `count` numbers from number `from` on, and nothing else.
fn runs_of(of: &[Span], from: usize, count_of: usize) -> Result<Range<usize>, String> {
    let (runs, n) = (parts(of).0, count(of));
    let long = runs.first().map_or(1, |r| to_usize(r.bytes));
    let whole =
        from.is_multiple_of(long) && count_of.is_multiple_of(long) && long * runs.len() == n;
    let some = from / long..from.saturating_add(count_of) / long;
    let there = runs
        .get(some.clone())
        .is_some_and(|r| r.iter().all(|r| to_usize(r.bytes) == long));
    if whole && there {
        Ok(some)
    } else {
        Err(format!(
            "{count_of} numbers from number {from} on are no whole runs of {long} codes"
        ))
    }
}

/// The runs of `of` that hold these numbers, as [`runs_of`], where none of them shares its scale
/// with a run outside.
fn whole_blocks(of: &[Span], from: usize, count_of: usize) -> Result<Range<usize>, String> {
    let (asked, scales) = (runs_of(of, from, count_of)?, parts(of).1);
    let own: BTreeSet<(usize, u64)> = scales[asked.clone()]
        .iter()
        .map(|s| (s.gpu, s.at))
        .collect();
    let shared = |(i, s): (usize, &Span)| !asked.contains(&i) && own.contains(&(s.gpu, s.at));
    match scales.iter().enumerate().position(shared) {
        Some(i) => Err(format!(
            "numbers {from} and on share a scale with those of run {i}, which are not written"
        )),
        None => Ok(asked),
    }
}

/// **The place of the `count_of` numbers from number `from` on**: their runs of codes and the
/// scales of these.
///
/// # Errors
/// Numbers that are no whole runs, and a block of which only a part is asked: its scale is the
/// others' too.
pub fn some(of: &[Span], from: usize, count_of: usize) -> Result<Vec<Span>, String> {
    let asked = whole_blocks(of, from, count_of)?;
    let (runs, scales) = parts(of);
    place(runs[asked.clone()].to_vec(), scales[asked].to_vec())
}

/// Puts `new`, the bytes of the numbers from number `from` on, into `all`, those of the whole place
/// `of`.
///
/// # Errors
/// As [`some`], and bytes of another count.
pub fn lay(all: &mut [u8], of: &[Span], from: usize, new: &[u8]) -> Result<(), String> {
    let (n, long) = (
        count(of),
        parts(of).0.first().map_or(1, |r| to_usize(r.bytes)),
    );
    let asked = whole_blocks(of, from, new.len() / (long + 4) * long)?;
    let (codes, scales) = new.split_at(asked.len() * long);
    if scales.len() != 4 * asked.len() || all.len() != n + 4 * parts(of).0.len() {
        return Err(format!(
            "{} bytes for {} runs of codes with scales",
            new.len(),
            asked.len()
        ));
    }
    all[from..from + codes.len()].copy_from_slice(codes);
    all[n + 4 * asked.start..][..scales.len()].copy_from_slice(scales);
    Ok(())
}

/// The least power of two by which `top` is no more than [`TOP`].
fn power_for(top: f64) -> f64 {
    let mut two = (top / TOP).log2().ceil().exp2();
    while two / 2.0 * TOP >= top {
        two /= 2.0;
    }
    while two * TOP < top {
        two *= 2.0;
    }
    two
}

/// `x` as bytes at `of`: each block gets the scale that its largest number asks for, and each
/// number the nearest code. **Where every number of a block is a code times one power of two, that
/// is its scale**: so what an operator rounded with such a scale stands there as it is, and what
/// one rounded with the largest number over 448 does too.
///
/// # Errors
/// Another count of numbers than the place has.
pub fn written(of: &[Span], x: &[f64]) -> Result<Vec<u8>, String> {
    if x.len() != count(of) {
        return Err(format!(
            "{} numbers for {} places of codes",
            x.len(),
            count(of)
        ));
    }
    let (runs, scales) = parts(of);
    let mut left = x;
    let mut each = vec![];
    for run in runs {
        let (now, rest) = left.split_at(to_usize(run.bytes));
        each.push(now);
        left = rest;
    }
    let mut tops: BTreeMap<(usize, u64), f64> = BTreeMap::new();
    for (part, scale) in each.iter().zip(scales) {
        let top = tops.entry((scale.gpu, scale.at)).or_insert(LEAST);
        *top = part.iter().fold(*top, |m, x| m.max(x.abs()));
    }
    // By scale the power of two that holds the block, and whether each number is a code times it.
    let mut twos: BTreeMap<(usize, u64), (f64, bool)> = tops
        .iter()
        .map(|(at, top)| (*at, (power_for(*top), true)))
        .collect();
    for (part, scale) in each.iter().zip(scales) {
        if let Some((two, holds)) = twos.get_mut(&(scale.gpu, scale.at)) {
            *holds = *holds && part.iter().all(|x| Elem::E4m3.round(x / *two) == x / *two);
        }
    }
    let by: Vec<f64> = scales
        .iter()
        .map(|s| {
            let at = (s.gpu, s.at);
            match twos[&at] {
                (two, true) => two,
                _ => Elem::F32.round(tops[&at] / TOP),
            }
        })
        .collect();
    let codes: Vec<f64> = each
        .iter()
        .zip(&by)
        .flat_map(|(part, by)| part.iter().map(move |x| x / by))
        .collect();
    let mut out = Elem::E4m3.stored(&codes);
    out.extend(Elem::F32.stored(&by));
    Ok(out)
}
