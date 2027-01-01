//! The operations that move elements and compute nothing.
use coral_backend_compiled_driver::arrays::ArrayType;

use crate::numbers::ChipNumbers;
use crate::value::ChipValue;

/// How far apart neighbours along each dimension lie.
fn strides(dims: &[u64]) -> Vec<usize> {
    let mut out = vec![1; dims.len()];
    for d in (1..dims.len()).rev() {
        out[d - 1] = out[d] * dims[d] as usize;
    }
    out
}

/// For every index of `dims`, the last running fastest, the sum of its parts times `steps`.
pub fn offsets(dims: &[u64], steps: &[usize]) -> Vec<usize> {
    let mut out = vec![0];
    for (n, step) in dims.iter().zip(steps) {
        let each = |o: usize| (0..*n as usize).map(move |i| o + i * step);
        out = out.into_iter().flat_map(each).collect();
    }
    out
}

/// The elements of `x` for every index of `dims`, the last running fastest: the one at `first` and
/// the sum of the index's parts times `steps` ([`offsets`]), with no list of the places.
fn along<T: Copy>(x: &[T], first: usize, dims: &[u64], steps: &[usize], out: &mut Vec<T>) {
    let ([n, inner @ ..], [step, more @ ..]) = (dims, steps) else {
        out.push(x[first]);
        return;
    };
    let n = *n as usize;
    if !inner.is_empty() {
        (0..n).for_each(|i| along(x, first + i * step, inner, more, out));
    } else if n > 0 {
        match step {
            0 => out.resize(out.len() + n, x[first]),
            1 => out.extend_from_slice(&x[first..first + n]),
            _ => out.extend(x[first..].iter().step_by(*step).take(n)),
        }
    }
}

/// `x` with its numbers and marks taken so, as a value of type `to`.
fn moved(x: &ChipValue, to: &ArrayType, first: usize, dims: &[u64], steps: &[usize]) -> ChipValue {
    fn all<T: Copy>(x: &[T], first: usize, dims: &[u64], steps: &[usize]) -> Vec<T> {
        let mut out = Vec::with_capacity(dims.iter().product::<u64>() as usize);
        along(x, first, dims, steps, &mut out);
        out
    }
    let numbers = match &x.numbers {
        ChipNumbers::Real(n) => ChipNumbers::Real(all(n, first, dims, steps)),
        ChipNumbers::Whole(n) => ChipNumbers::Whole(all(n, first, dims, steps)),
    };
    let marks = x.marks.as_ref().map(|m| all(m, first, dims, steps));
    ChipValue::new(to.clone(), numbers).marked(marks)
}

fn take<T: Copy>(x: &[T], at: &[usize]) -> Vec<T> {
    at.iter().map(|i| x[*i]).collect()
}

/// The elements `at` of `x`, as a value of type `to`.
fn pick(x: &ChipValue, to: &ArrayType, at: &[usize]) -> ChipValue {
    let numbers = match &x.numbers {
        ChipNumbers::Real(n) => ChipNumbers::Real(take(n, at)),
        ChipNumbers::Whole(n) => ChipNumbers::Whole(take(n, at)),
    };
    ChipValue::new(to.clone(), numbers).marked(x.marks.as_ref().map(|m| take(m, at)))
}

/// The places of `x`'s elements in the order that these dimensions, one group behind the other,
/// give them.
pub fn reordered(dims: &[u64], groups: [&[usize]; 3]) -> Vec<usize> {
    let s = strides(dims);
    let order = groups.concat();
    let of: Vec<u64> = order.iter().map(|d| dims[*d]).collect();
    offsets(&of, &order.iter().map(|d| s[*d]).collect::<Vec<_>>())
}

/// Dimension `i` of the result is dimension `perm[i]` of `x`.
pub fn transpose(x: &ChipValue, to: &ArrayType, perm: &[usize]) -> ChipValue {
    let s = strides(&x.of.dims);
    let steps: Vec<usize> = perm.iter().map(|d| s[*d]).collect();
    moved(x, to, 0, &to.dims, &steps)
}

/// Dimension `i` of `x` is dimension `at[i]` of the result.
pub fn broadcast(x: &ChipValue, to: &ArrayType, at: &[usize]) -> ChipValue {
    let s = strides(&x.of.dims);
    let mut steps = vec![0; to.dims.len()];
    for (i, d) in at.iter().enumerate() {
        if x.of.dims[i] != 1 {
            steps[*d] = s[i];
        }
    }
    moved(x, to, 0, &to.dims, &steps)
}

/// The part of `x` that begins at `from`.
pub fn slice(x: &ChipValue, to: &ArrayType, from: &[u64]) -> ChipValue {
    let s = strides(&x.of.dims);
    let first: usize = from.iter().zip(&s).map(|(i, s)| *i as usize * s).sum();
    moved(x, to, first, &to.dims, &s)
}

/// `parts` one behind the other along `dim`.
pub fn concatenate(parts: &[&ChipValue], to: &ArrayType, dim: usize) -> ChipValue {
    let outer: usize = to.dims[..dim].iter().product::<u64>() as usize;
    let each: Vec<usize> = parts
        .iter()
        .map(|p| p.of.dims[dim..].iter().product::<u64>() as usize)
        .collect();
    let pieces = || {
        (0..outer).flat_map(|o| {
            parts
                .iter()
                .zip(&each)
                .map(move |(p, n)| (*p, o * n..(o + 1) * n))
        })
    };
    let numbers = if parts
        .iter()
        .any(|p| matches!(p.numbers, ChipNumbers::Real(_)))
    {
        let mut all = vec![];
        for (p, at) in pieces() {
            if let ChipNumbers::Real(x) = &p.numbers {
                all.extend_from_slice(&x[at]);
            }
        }
        ChipNumbers::Real(all)
    } else {
        let mut all = vec![];
        for (p, at) in pieces() {
            if let ChipNumbers::Whole(x) = &p.numbers {
                all.extend_from_slice(&x[at]);
            }
        }
        ChipNumbers::Whole(all)
    };
    let marks = parts.iter().any(|p| p.marks.is_some()).then(|| {
        pieces()
            .flat_map(|(p, at)| at.map(|i| p.is_marked(i)))
            .collect()
    });
    ChipValue::new(to.clone(), numbers).marked(marks)
}

/// The elements of `x` in the order that these dimensions, one group behind the other, give them.
pub fn in_order<T: Copy>(x: &[T], dims: &[u64], groups: [&[usize]; 3]) -> Vec<T> {
    let (s, order) = (strides(dims), groups.concat());
    let of: Vec<u64> = order.iter().map(|d| dims[*d]).collect();
    let steps: Vec<usize> = order.iter().map(|d| s[*d]).collect();
    let mut out = Vec::with_capacity(x.len());
    along(x, 0, &of, &steps, &mut out);
    out
}

/// Marks the elements that a marked index chose.
fn chosen_by(mut out: ChipValue, at: &ChipValue, width: usize) -> ChipValue {
    if at.marks.is_some() {
        let marks = (0..out.numbers.len())
            .map(|i| out.is_marked(i) || at.is_marked(i / width))
            .collect();
        out = out.marked(Some(marks));
    }
    out
}

/// The entries `at` of the first dimension of `x`.
pub fn take_rows(x: &ChipValue, at: &ChipValue, to: &ArrayType) -> ChipValue {
    let rows = x.of.dims[0] as usize;
    let width = x.numbers.len() / rows;
    let places: Vec<usize> = (0..at.numbers.len())
        .flat_map(|i| {
            let row = at.whole(i).clamp(0, rows as i64 - 1) as usize;
            row * width..(row + 1) * width
        })
        .collect();
    chosen_by(pick(x, to, &places), at, width.max(1))
}

/// The elements `at` of each row of `x`, along the last dimension.
pub fn take_along(x: &ChipValue, at: &ChipValue, to: &ArrayType) -> ChipValue {
    let last = to.dims.len() - 1;
    let (n, k) = (x.of.dims[last] as usize, to.dims[last] as usize);
    let places: Vec<usize> = (0..at.numbers.len())
        .map(|i| i / k * n + at.whole(i).clamp(0, n as i64 - 1) as usize)
        .collect();
    chosen_by(pick(x, to, &places), at, 1)
}

/// Two places of `at` whose numbers are equal, the first such pair by its second place.
pub fn equal_pair(at: &ChipValue) -> Option<[usize; 2]> {
    let mut seen = std::collections::BTreeMap::new();
    (0..at.numbers.len()).find_map(|i| seen.insert(at.whole(i), i).map(|first| [first, i]))
}

/// `x` with the entries `at` of its first dimension replaced by `rows`. An index outside writes
/// nothing. Where two different rows go to one entry, either may stand there: the last does, and
/// its elements that differ are marked. Where `all_differ` is promised and two indices are equal,
/// inside or outside, the whole result is marked.
pub fn put_rows(mut x: ChipValue, at: &ChipValue, rows: &ChipValue, all_differ: bool) -> ChipValue {
    let entries = x.of.dims[0] as usize;
    let width = x.numbers.len().checked_div(entries).unwrap_or(0);
    let len = x.numbers.len();
    let mut marks = x.marks.take().unwrap_or_else(|| vec![false; len]);
    let mut written = vec![false; entries];
    let mut seen = std::collections::BTreeSet::new();
    // Where a marked index writes, or whether it does, nobody knows.
    let unknown = (0..at.numbers.len()).any(|i| at.is_marked(i))
        || all_differ && !(0..at.numbers.len()).all(|i| seen.insert(at.whole(i)));
    for i in 0..at.numbers.len() {
        let Some(row) = usize::try_from(at.whole(i)).ok().filter(|r| *r < entries) else {
            continue;
        };
        for e in 0..width {
            let (to, from) = (row * width + e, i * width + e);
            let differs = match (&mut x.numbers, &rows.numbers) {
                (ChipNumbers::Real(x), ChipNumbers::Real(new)) => {
                    let old = std::mem::replace(&mut x[to], new[from]);
                    old.to_bits() != new[from].to_bits()
                }
                (ChipNumbers::Whole(x), ChipNumbers::Whole(new)) => {
                    std::mem::replace(&mut x[to], new[from]) != new[from]
                }
                _ => false,
            };
            let open = written[row] && (differs || marks[to]);
            marks[to] = open || rows.is_marked(from);
        }
        written[row] = true;
    }
    if unknown {
        marks.fill(true);
    }
    let nobodys = x.nobodys;
    x.marked(Some(marks)).nobodys(nobodys)
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_backend_compiled_driver::arrays::Element;

    /// **What is moved run by run is what the list of places says**: transposed, broadcast over new
    /// dimensions and over one of length 1, and cut out, with its marks.
    #[test]
    fn a_moved_array_is_that_of_its_places() {
        let of = |dims: &[u64]| ArrayType {
            element: Element::F32,
            dims: dims.to_vec(),
        };
        let some = |dims: &[u64]| {
            let n = dims.iter().product::<u64>() as usize;
            let numbers = ChipNumbers::Real((0..n).map(|i| i as f32).collect());
            let marks = (0..n).map(|i| i % 3 == 1).collect();
            ChipValue::new(of(dims), numbers).marked(Some(marks))
        };
        let x = some(&[2, 3, 1, 4]);
        for perm in [[0, 1, 2, 3], [3, 0, 2, 1], [1, 3, 0, 2], [2, 3, 1, 0]] {
            let to = of(&perm.map(|d: usize| x.of.dims[d]));
            let at = reordered(&x.of.dims, [&perm, &[], &[]]);
            assert_eq!(transpose(&x, &to, &perm), pick(&x, &to, &at), "{perm:?}");
        }
        let to = of(&[5, 2, 3, 6, 4]);
        let at = offsets(&to.dims, &[0, 12, 4, 0, 1]);
        assert_eq!(broadcast(&x, &to, &[1, 2, 3, 4]), pick(&x, &to, &at));
        let to = of(&[1, 2, 1, 3]);
        let at: Vec<usize> = offsets(&to.dims, &[12, 4, 4, 1])
            .iter()
            .map(|o| 12 + 4 + 1 + o)
            .collect();
        assert_eq!(slice(&x, &to, &[1, 1, 0, 1]), pick(&x, &to, &at));
        let one = some(&[1]);
        assert_eq!(broadcast(&one, &of(&[7]), &[0]).numbers.len(), 7);
    }
}
