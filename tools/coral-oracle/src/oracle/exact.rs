//! **Correctly rounded sums without the exact partials**: the same bits as
//! [`fsum`](super::sum::fsum), much faster, where a cheap test proves them. The correctly rounded
//! value of a sum is one value, so any method that proves its rounding gives `fsum`'s bits; where a
//! test here does not hold, the answer is `None` and the caller takes `fsum`.
//!
//! - A dot product by its **grid** ([`BitGrid`], [`dot`]): when every product is a multiple of
//!   `2^e` and the sum of their magnitudes is below `2^(e + 53)`, every partial sum in any order is
//!   a multiple of `2^e` that fits 53 bits, so plain `f64` additions make no rounding error and the
//!   result is the exact sum.
//! - One whose products lie further apart as two numbers ([`dot_in_two`]), exact while nothing is
//!   lost past the second.
//! - Any other sum by a **checked rounding** ([`Columns`], [`sum`], [`dot_rounded`]): the running
//!   sum and the sum of its additions' errors (each error exact, Knuth's two-sum), with a bound on
//!   what the second sum lost. The result is given only when every real value within that bound
//!   rounds to it.
use super::sum::U;

/// Sums of terms past this magnitude are left to `fsum` (its partials may overflow where a running
/// sum does not).
const LARGE: f64 = f64::from_bits((1023 + 1000) << 52);

/// **The grid of a slice of values**: each is a multiple of `2^low` and below `2^high` in
/// magnitude. All zeros: both 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitGrid {
    low: i32,
    high: i32,
}

impl BitGrid {
    /// The grid of `xs`; `None` when a value is not finite.
    pub fn of(xs: &[f64]) -> Option<BitGrid> {
        let mut g: Option<BitGrid> = None;
        for &x in xs {
            if !x.is_finite() {
                return None;
            }
            if x == 0.0 {
                continue;
            }
            let bits = x.to_bits();
            let (exp, frac) = ((bits >> 52 & 0x7ff) as i32, bits & ((1 << 52) - 1));
            // x = mant * 2^at, a subnormal without the leading bit.
            let (mant, at) = if exp == 0 {
                (frac, -1074)
            } else {
                (frac | 1 << 52, exp - 1075)
            };
            let (low, high) = (
                at + mant.trailing_zeros() as i32,
                at + 64 - mant.leading_zeros() as i32,
            );
            g = Some(g.map_or(BitGrid { low, high }, |g| BitGrid {
                low: g.low.min(low),
                high: g.high.max(high),
            }));
        }
        Some(g.unwrap_or(BitGrid { low: 0, high: 0 }))
    }

    /// Whether plain `f64` additions of `n` products, one factor of each on this grid and one on
    /// `other`, are exact in any order: every product is a multiple of `2^low`, all their
    /// magnitudes together below `2^high`, `high - low` at most 53, and no exponent leaves the
    /// normal range.
    pub fn plain_dot_is_exact(self, other: BitGrid, n: usize) -> bool {
        let (low, high) = (self.low + other.low, self.high + other.high);
        // n <= 2^count.
        let count = n.max(1).next_power_of_two().trailing_zeros() as i32;
        low >= -1022 && high + count <= 1000 && high + count - low <= 53
    }
}

/// The dot product of `a` and `b` in plain `f64`, eight running sums and then their sum: exact when
/// [`BitGrid::plain_dot_is_exact`] holds of the two.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0f64; 8];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let rest: f64 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    for (x, y) in ca.iter().zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    acc.iter().sum::<f64>() + rest
}

/// The rounded sum of `a` and `b` and its exact error (Knuth's two-sum, exact unless it overflows).
#[inline(always)]
pub(super) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let t = s - a;
    (s, (a - (s - t)) + (b - t))
}

/// **The dot product of `a` and `b` as two numbers whose sum it is exactly**, for products the
/// grids put too far apart for plain additions (a corner's large value beside ones); `None` when
/// two numbers do not hold it here. Every product must be exact, and `on` the two grids. The
/// running sums' errors are exact, and so is their own sum while adding them rounds nothing.
pub fn dot_in_two(a: &[f64], b: &[f64], on: (BitGrid, BitGrid)) -> Option<(f64, f64)> {
    if on.0.high + on.1.high + 64 > 1000 {
        return None;
    }
    let (mut s, mut e, mut lost) = ([0.0f64; LANES], [0.0f64; LANES], [0.0f64; LANES]);
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    for (x, y) in ca.iter().zip(cb) {
        for l in 0..LANES {
            let (next, err) = two_sum(s[l], x[l] * y[l]);
            let (errs, past) = two_sum(e[l], err);
            (s[l], e[l]) = (next, errs);
            lost[l] += past.abs();
        }
    }
    let (mut hi, mut lo, mut past) = (0.0, 0.0, lost.iter().sum::<f64>());
    let mut low = |x: f64| {
        let (next, err) = two_sum(lo, x);
        lo = next;
        past += err.abs();
    };
    e.into_iter().for_each(&mut low);
    for x in s.into_iter().chain(ra.iter().zip(rb).map(|(x, y)| x * y)) {
        let (next, err) = two_sum(hi, x);
        hi = next;
        low(err);
    }
    (past == 0.0).then_some((hi, lo))
}

/// The columns one step adds together, held in registers.
const LANES: usize = 4;

/// The rows added to one step's columns before the next columns'. They are copied side by side
/// first: the rows of one head lie a whole position apart, 4 KiB for the served widths, where they
/// push each other out of the cache.
const ROWS: usize = 16;

/// [`LANES`] sums, each the running sum `s`, the sum `e` of its additions' errors and the sum `m`
/// of its terms' magnitudes.
#[derive(Clone, Copy, Default)]
struct Lanes {
    s: [f64; LANES],
    e: [f64; LANES],
    m: [f64; LANES],
}

impl Lanes {
    /// Adds one term to each sum.
    #[inline(always)]
    fn add(&mut self, terms: [f64; LANES]) {
        for (l, t) in terms.into_iter().enumerate() {
            let (next, err) = two_sum(self.s[l], t);
            self.s[l] = next;
            self.e[l] += err;
            self.m[l] += t.abs();
        }
    }
}

/// **The sums of a table's columns**, each over the terms its elements give.
pub struct Columns {
    lanes: Vec<Lanes>,
    /// The terms of each sum.
    n: usize,
}

impl Columns {
    /// For each column `c` below `columns` the sum over `rows` of `term(row[c], w)`, `w` the row's
    /// own of `of`.
    pub fn sums(
        columns: usize,
        rows: &[&[f64]],
        of: &[f64],
        term: impl Fn(f64, f64) -> f64,
    ) -> Columns {
        let mut lanes = vec![Lanes::default(); columns.div_ceil(LANES)];
        // The next rows' values, one step's columns after the other's.
        let mut near = vec![[[0.0; LANES]; ROWS]; lanes.len()];
        for (rows, of) in rows.chunks(ROWS).zip(of.chunks(ROWS)) {
            for (r, row) in rows.iter().enumerate() {
                let (full, rest) = row[..columns].as_chunks::<LANES>();
                near.iter_mut().zip(full).for_each(|(to, xs)| to[r] = *xs);
                if let (false, Some(last)) = (rest.is_empty(), near.last_mut()) {
                    last[r][..rest.len()].copy_from_slice(rest);
                }
            }
            for (held, near) in lanes.iter_mut().zip(&near) {
                let mut now = *held;
                for (xs, w) in near.iter().zip(of) {
                    now.add(xs.map(|x| term(x, *w)));
                }
                *held = now;
            }
        }
        Columns {
            lanes,
            n: rows.len(),
        }
    }

    /// Column `c`'s sum rounded once to nearest, `None` when that is not proved here.
    pub fn rounded(&self, c: usize) -> Option<f64> {
        let (at, l) = (&self.lanes[c / LANES], c % LANES);
        rounded(at.s[l], at.e[l], at.m[l], self.n)
    }
}

/// `s + e` and what `e` lost, rounded once to nearest, or `None`.
///
/// `s` is a running sum of at most `n` additions over terms of magnitudes summing to about `m`, and
/// `e` the plain sum of those additions' exact errors. Each error is at most `U` of its partial
/// sum, so together they are at most `n U m`, and adding them in plain `f64` loses at most `n U` of
/// that: `(n U)^2 m`, taken four times for the roundings of `m` and of this product.
/// `s + e = r + d` exactly, so the real sum is `r + y` with `y` within `lost` of `d`; rounding is
/// monotone, so when both ends of that interval (widened by the rounding of the ends) round `r + y`
/// to `r`, `r` is the answer. A zero is left to `fsum`, whose zero has a sign.
fn rounded(s: f64, e: f64, m: f64, n: usize) -> Option<f64> {
    let nu = n as f64 * U;
    if !(m <= LARGE && n < 1 << 40) {
        return None;
    }
    let lost = 4.0 * nu * nu * m + f64::from_bits(1);
    let (r, d) = two_sum(s, e);
    let room = lost + 4.0 * U * (d.abs() + lost);
    (r != 0.0 && r.is_finite() && r + (d - room) == r && r + (d + room) == r).then_some(r)
}

/// **The sum of `xs`, rounded once to nearest**, or `None` when that is not proved here.
pub fn sum(xs: &[f64]) -> Option<f64> {
    let (chunks, rest) = xs.as_chunks::<LANES>();
    sum_of(chunks.iter().copied(), rest.iter().copied(), xs.len())
}

/// **The dot product of `a` and `b`, two lists of one length, rounded once to nearest**, or `None`
/// when that is not proved here. Every product must be exact.
pub fn dot_rounded(a: &[f64], b: &[f64]) -> Option<f64> {
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let products = |(x, y): (&[f64; LANES], &[f64; LANES])| std::array::from_fn(|l| x[l] * y[l]);
    let rest = ra.iter().zip(rb).map(|(x, y)| x * y);
    sum_of(ca.iter().zip(cb).map(products), rest, a.len())
}

/// The sum of `n` terms, those of `chunks` and of `rest`, as [`sum`] gives it.
#[inline(always)]
fn sum_of(
    chunks: impl Iterator<Item = [f64; LANES]>,
    rest: impl Iterator<Item = f64>,
    n: usize,
) -> Option<f64> {
    // A few sums side by side, then those and the terms left over as one more.
    let mut acc = Lanes::default();
    chunks.for_each(|c| acc.add(c));
    let (mut s, mut e, mut m) = (0.0, 0.0, 0.0);
    let held = (0..LANES).map(|l| (acc.s[l], acc.e[l], acc.m[l]));
    for (x, lost, mag) in held.chain(rest.map(|x| (x, 0.0, x.abs()))) {
        let (next, err) = two_sum(s, x);
        s = next;
        e += err + lost;
        m += mag;
    }
    // One addition a term and a few to join the sums; an error passes through at most two more for
    // each of those.
    rounded(s, e, m, 2 * n + 32)
}

#[cfg(test)]
#[path = "exact_tests.rs"]
mod tests;
