//! **Correctly rounded sums** (Shewchuk's exact partials, as Python's `math.fsum`): the sum of
//! `f64` terms is held exactly as non-overlapping partials, then rounded once to nearest. The
//! oracle's long sums (a GEMM's dot product, a norm's sum of squares, an attention row's scores and
//! weighted values) go through [`fsum`], so their only error is that one rounding, at most
//! `U * |sum|` ([`U`]), whatever the length or the cancellation.

/// The unit roundoff of `f64`, `2^-53`: a correctly rounded result is within `U` of the real value,
/// relatively.
pub const U: f64 = 1.0 / 9_007_199_254_740_992.0;

/// The smallest positive `f64` (a subnormal), the absolute error a rounding below the normal range
/// may add.
pub const TINY: f64 = f64::from_bits(1);

/// **The exact sum of `terms`, rounded once to nearest** (ties to even), and whether it is exact
/// (the rounding changed nothing). A non-finite term or a sum past `f64`'s range gives a non-finite
/// value and `false`.
pub fn fsum(terms: impl IntoIterator<Item = f64>) -> (f64, bool) {
    let mut partials: Vec<f64> = Vec::new();
    let mut special = 0.0f64;
    for mut x in terms {
        if !x.is_finite() {
            special += x;
            continue;
        }
        let mut i = 0;
        for j in 0..partials.len() {
            let mut y = partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[i] = lo;
                i += 1;
            }
            x = hi;
        }
        partials.truncate(i);
        partials.push(x);
        if !x.is_finite() {
            return (x, false);
        }
    }
    if special != 0.0 || special.is_nan() {
        return (special, false);
    }
    round_partials(&partials)
}

/// The partials' sum rounded once to nearest (Python's `math_fsum` ending): add from the largest
/// down until the first inexact step, then correct a half-way case by the sign of what is left.
fn round_partials(p: &[f64]) -> (f64, bool) {
    let Some((&top, rest)) = p.split_last() else {
        return (0.0, true);
    };
    let (mut hi, mut lo, mut n) = (top, 0.0f64, rest.len());
    while n > 0 {
        let x = hi;
        let y = p[n - 1];
        n -= 1;
        hi = x + y;
        let yr = hi - x;
        lo = y - yr;
        if lo != 0.0 {
            break;
        }
    }
    if n > 0 && ((lo < 0.0 && p[n - 1] < 0.0) || (lo > 0.0 && p[n - 1] > 0.0)) {
        let y = lo * 2.0;
        let x = hi + y;
        if y == x - hi {
            hi = x;
        }
    }
    (hi, lo == 0.0 && n == 0)
}

/// **The dot product of `a` and `b`, correctly rounded**, and its error bound `U * |dot|` (0 when
/// exact). Each product is exact in `f64` when both factors have at most 26 significant bits (every
/// bf16, f16 and e4m3 value; an f32 pair has 48 bits, also exact): [`exact_products`] says whether
/// that holds. A product that is not exact is summed with its rounding error, which is an `f64`
/// itself unless it lies below the normal range: so products that cancel give the difference that
/// they have, and 0 only where it is 0.
pub fn dot(a: &[f64], b: &[f64]) -> (f64, f64) {
    let pairs = || a.iter().zip(b);
    let ((s, exact), lost) = if exact_products(a, b) {
        (fsum(pairs().map(|(x, y)| x * y)), 0)
    } else {
        let whole = |(x, y): (&f64, &f64)| [x * y, x.mul_add(*y, -(x * y))];
        // Below this a product's rounding error may be under the smallest number.
        let small =
            |(x, y): &(&f64, &f64)| **x != 0.0 && **y != 0.0 && (*x * *y).abs() < 2f64.powi(-960);
        (fsum(pairs().flat_map(whole)), pairs().filter(small).count())
    };
    (
        s,
        if exact { 0.0 } else { U * s.abs() } + lost as f64 * TINY,
    )
}

/// `gamma_n = n U / (1 - n U)`: a sum of `n` terms in any order, each term passing through at most
/// `n` roundings, is within `gamma_n` times the sum of the terms' magnitudes (Higham, Accuracy and
/// Stability, 4.2).
pub fn gamma(n: usize) -> f64 {
    let nu = n as f64 * U;
    nu / (1.0 - nu)
}

/// **The dot product of `a` and `b` in plain `f64`** (eight running sums, then their sum), and its
/// error bound `gamma_(n+3) sum |a_i b_i|`, taken with room for the rounding of that magnitude sum.
/// The products must be exact (the caller checks the operands once: [`exact_operands`]); the bound
/// holds for any order of the additions.
pub fn dot_fast(a: &[f64], b: &[f64]) -> (f64, f64) {
    let mut acc = [0.0f64; 8];
    let mut mag = [0.0f64; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            let p = x[l] * y[l];
            acc[l] += p;
            mag[l] += p.abs();
        }
    }
    for (l, (x, y)) in ra.iter().zip(rb).enumerate() {
        acc[l] += x * y;
        mag[l] += (x * y).abs();
    }
    let s: f64 = acc.iter().sum();
    let m: f64 = mag.iter().sum();
    let g = gamma(a.len() + 3);
    (s, g * m * (1.0 + 2.0 * g))
}

/// `sum_i a_i |b_i|` in plain `f64`, in eight running sums: within [`dot_fast`]'s share of itself
/// for an `a` without a sign.
pub fn dot_with_sizes(a: &[f64], b: &[f64]) -> f64 {
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut acc = [0.0f64; 8];
    for (x, y) in ca.iter().zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l].abs();
        }
    }
    acc.iter().sum::<f64>() + ra.iter().zip(rb).map(|(x, y)| x * y.abs()).sum::<f64>()
}

/// Whether every product of a value of `a` and a value of `b` is exact and normal in `f64`: each
/// value is zero or has at most 26 significant bits and a magnitude within `[2^-500, 2^500]` (every
/// decoded bf16, f16, e4m3 and f32 does). A large `a` is read by all threads: a weight has up to
/// 525 million values, and each row of a step asks again.
pub fn exact_operands(a: &[f64]) -> bool {
    let part = |p: usize| few_bits(&a[p * PART..a.len().min((p + 1) * PART)]);
    super::par_map(a.len().div_ceil(PART), PART, &part)
        .into_iter()
        .all(|exact| exact)
}

/// How many values one thread reads at a time ([`exact_operands`]).
const PART: usize = 1 << 16;

/// [`exact_operands`] on one thread, without a branch a value.
fn few_bits(a: &[f64]) -> bool {
    // As bits a larger magnitude is a larger whole number, all below 2^63: so a difference has its
    // top bit where it would be below 0.
    let (least, most) = (2f64.powi(-500).to_bits(), 2f64.powi(500).to_bits());
    let (mut all, mut out) = (0u64, 0u64);
    for x in a {
        let size = x.to_bits() & (u64::MAX >> 1);
        all |= size;
        let (faint, zero) = (size.wrapping_sub(least), size.wrapping_sub(1));
        out |= (faint & !zero) | most.wrapping_sub(size);
    }
    // 26 significant bits leave the last 27 of the fraction 0.
    all & ((1 << 27) - 1) == 0 && out >> 63 == 0
}

/// Whether every product `a_i * b_i` is exact in `f64`: the two factors' significands together fit
/// in 53 bits and the product is a normal number (or zero).
pub fn exact_products(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b).all(|(&x, &y)| {
        let p = x * y;
        p == 0.0 && (x == 0.0 || y == 0.0)
            || (p.is_normal() && significant_bits(x) + significant_bits(y) <= 53)
    })
}

/// The significant bits of a finite `x`: its significand's width with trailing zeros dropped (0 for
/// zero).
pub fn significant_bits(x: f64) -> u32 {
    if x == 0.0 || !x.is_finite() {
        return 0;
    }
    let bits = x.to_bits() & ((1u64 << 52) - 1);
    let mant = if x.is_normal() {
        bits | (1u64 << 52)
    } else {
        bits
    };
    64 - mant.leading_zeros() - mant.trailing_zeros()
}

#[cfg(test)]
#[path = "sum_tests.rs"]
mod tests;
