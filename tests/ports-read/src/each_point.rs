//! **Every byte of a view, point by point**: what the arithmetic of [`crate::reckon`] is held
//! against. It goes by what a view says and by nothing else: it shares no code with that arithmetic
//! and knows none of its sums. It is exact for the numbers and the memory that it is given.
use coral_plan_ir::data::{AffineData, LinearData, VarData, ViewData};

/// What memory holds: the number at an index of a buffer, read as words of a kind. The kind is a
/// number of the caller's, by [`kind_number`].
pub type Memory<'a> = &'a dyn Fn(u64, u8, i64) -> i64;

/// A number for each kind of word.
pub fn kind_number(k: &coral_spec::model::value::WordKindData) -> u8 {
    use coral_spec::model::value::WordKindData::{I32, I64, U32, U64, U8};
    match k {
        U8 => 10,
        U32 => 11,
        I32 => 12,
        U64 => 13,
        I64 => 14,
    }
}

/// `l` at the point `d` and the parameters `p`. `None`: it has a stride, or names what is not
/// there.
fn number(l: &LinearData, d: &[i64], p: &[i64]) -> Option<i64> {
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut all = l.constant;
    for (n, v) in &l.terms {
        let x = match v {
            VarData::Dim(i) => *d.get(usize::try_from(*i).ok()?)?,
            VarData::Param(i) => *p.get(usize::try_from(i.0).ok()?)?,
            // Coordinate 0 is the item.
            VarData::ItemDiv(m) => d.first()?.checked_div(i64::try_from(*m).ok()?)?,
            VarData::ItemMod(m) => d.first()?.checked_rem(i64::try_from(*m).ok()?)?,
        };
        all += n * x;
    }
    Some(all)
}

/// The same with its words of memory.
fn with_words(a: &AffineData, d: &[i64], p: &[i64], m: Memory<'_>) -> Option<i64> {
    let mut all = number(&a.linear, d, p)?;
    for (n, w) in &a.words {
        all += n * m(w.buffer.0, kind_number(&w.kind), number(&w.index, d, p)?);
    }
    Some(all)
}

/// Bytes of a buffer from the first number on and below the second.
pub type Bytes = (u64, i64, i64);

/// The same bytes, each once, in order, and none of two ranges that touch.
fn joined(mut all: Vec<Bytes>) -> Vec<Bytes> {
    all.sort_unstable();
    let mut out: Vec<Bytes> = vec![];
    for (b, from, to) in all {
        match out.last_mut() {
            Some((c, _, end)) if *c == b && from <= *end => *end = to.max(*end),
            _ => out.push((b, from, to)),
        }
    }
    out
}

/// Every byte that `v` names in the buffers of its cells, at the parameters `p` and the memory `m`.
/// `None`: it has more than `most` points, or a form that is not read here.
pub fn bytes(v: &ViewData, p: &[i64], m: Memory<'_>, most: usize) -> Option<Vec<Bytes>> {
    let bounds: Option<Vec<i64>> = v.bounds.iter().map(|b| number(b, &[], p)).collect();
    let bounds = bounds?;
    let points = bounds
        .iter()
        .try_fold(1_i64, |n, b| n.checked_mul((*b).max(0)))?;
    if points > i64::try_from(most).ok()? {
        return None;
    }
    let mut all = vec![];
    let mut point = vec![0_i64; bounds.len()];
    'points: for _ in 0..points {
        let mut there = true;
        for g in &v.guards {
            there &= with_words(g, &point, p, m)? >= 0;
        }
        if there {
            for c in &v.cells {
                let from = with_words(&c.offset, &point, p, m)?;
                all.push((c.buffer.0, from, from + i64::try_from(c.width).ok()?));
            }
        }
        // The next point: the last coordinate moves first.
        for d in (0..point.len()).rev() {
            point[d] += 1;
            if point[d] < bounds[d] {
                continue 'points;
            }
            point[d] = 0;
        }
    }
    Some(joined(all))
}

/// The first byte of `shown`, as [`bytes`] gives it, that is in none of `read`, in any order.
pub fn first_outside(shown: &[Bytes], read: &[Bytes]) -> Option<(u64, i64)> {
    let all = joined(read.to_vec());
    let mut own = all.iter().peekable();
    for (b, from, to) in shown {
        while own
            .next_if(|(c, _, end)| (*c, *end) <= (*b, *from))
            .is_some()
        {}
        match own.peek() {
            Some((c, start, end)) if c == b && start <= from && to <= end => {}
            Some((c, start, end)) if c == b && start <= from => return Some((*b, *end)),
            _ => return Some((*b, *from)),
        }
    }
    None
}
