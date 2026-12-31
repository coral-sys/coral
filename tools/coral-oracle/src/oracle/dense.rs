//! **The dense ops' exact values** (`coral-op-dense`): lookup, matmul, RMS norm, add, gated SiLU
//! and GELU, the rotary angles, rotate, slice and concat, each over decoded operands, row-major.
//! What each op is follows its meaning; how a kernel schedules it is never modelled.
//!
//! Each returns a [`Value`]: the `f64` value per element and its error bound (how far that value
//! may be from the real one). Products of two decoded operands are exact in `f64` (bf16, f16 and
//! e4m3 have at most 11 significant bits, f32 24); every long sum is correctly rounded ([`fsum`]);
//! the host's `exp` is taken within 1 ulp (glibc's is). The bounds below follow from those three
//! facts; each function states its own.
use super::exact::dot_rounded;
use super::sum::{dot, dot_fast, exact_operands, fsum, gamma, TINY, U};
use super::{int_at, Term, Value};

/// **The entrywise add** of `count` tensors (`coral/add`; the residual add and a split's combine).
/// Bound: the operands' own bounds, plus `U |sum|` when the one correctly rounded sum is inexact.
///
/// # Errors
/// No operand, or operands of different lengths.
pub fn add(terms: &[Term<'_>]) -> Result<Value, String> {
    let n = terms
        .first()
        .map(|t| t.values.len())
        .ok_or("an add of no tensors")?;
    if let Some(t) = terms.iter().find(|t| t.values.len() != n) {
        return Err(format!("add of {n} and {} elements", t.values.len()));
    }
    let (values, bounds) = (0..n)
        .map(|i| {
            let (v, exact) = fsum(terms.iter().map(|t| t.values[i]));
            let carried: f64 = terms.iter().map(|t| t.bound(i)).sum();
            (
                v,
                carried * (1.0 + 4.0 * U) + if exact { 0.0 } else { U * v.abs() },
            )
        })
        .unzip();
    Ok(Value::of(values, bounds))
}

/// **RMS norm** of each `width`-element row of `x` by weight `w` (`coral/rms-norm`):
/// `y_i = x_i (offset + w_i) / sqrt(mean(x^2) + eps)`, `eps = eps_num / eps_den` exactly. The
/// offset is 0, or 1 for a model that stores each scale's distance from 1 (Gemma). `x` may carry an
/// error bound (the add+norm reads the add's exact sum, kept unrounded).
///
/// Bound, with `e` the length of the row's errors over the root of `sum(x^2) + width eps` (0 for a
/// decoded input): what stands under the root is within `2e + 2U` relatively, so the root within
/// `e`, also of a row of zeros; the mean, the `+ eps`, the square root, `eps`'s own quotient, the
/// weight's sum, the product and the quotient add `U` each: `|y_i| (2e + 16U)`, with room. To that
/// comes the element's own error, scaled as the element is: a sum that nearly cancels is a small
/// number with an ordinary error. An element or a weight of 0 without an error gives 0 exactly.
///
/// # Errors
/// A width that does not divide `x`, a weight that is not one row, an epsilon word of 0 or past
/// 2^53, or `e` above 2^-30.
pub fn rms_norm(
    x: &Term<'_>,
    w: &[f64],
    width: usize,
    eps_num: u64,
    eps_den: u64,
    offset: u64,
) -> Result<Value, String> {
    if width == 0 || !x.values.len().is_multiple_of(width) || w.len() != width {
        return Err(format!(
            "RMS norm of {} elements by a {}-element weight, rows of {width}",
            x.values.len(),
            w.len()
        ));
    }
    const EXACT_INT: u64 = 1 << 53;
    if eps_num == 0 || eps_den == 0 || eps_num > EXACT_INT || eps_den > EXACT_INT {
        return Err(format!("RMS norm epsilon {eps_num} / {eps_den}"));
    }
    // Both words are exact in f64; their quotient is one rounding (U, inside the 16 U below).
    let eps = eps_num as f64 / eps_den as f64;
    let mut values = Vec::with_capacity(x.values.len());
    let mut bounds = Vec::with_capacity(x.values.len());
    for (r, row) in x.values.chunks(width).enumerate() {
        let (ss, _) = fsum(row.iter().map(|v| v * v));
        let errors: Vec<f64> = (0..width).map(|j| x.bound(r * width + j)).collect();
        let e = errors.iter().map(|b| b * b).sum::<f64>().sqrt() / (ss + width as f64 * eps).sqrt();
        if e > 2f64.powi(-30) {
            return Err(format!(
                "RMS norm row {r}: an operand relative error {e} above 2^-30"
            ));
        }
        let r_inv = 1.0 / (ss / width as f64 + eps).sqrt();
        let rel = 2.0 * e + 16.0 * U;
        for ((&v, &g), &b) in row.iter().zip(w).zip(&errors) {
            let g = offset as f64 + g;
            let y = v * g * r_inv;
            values.push(y);
            let own = b * g.abs() * r_inv;
            bounds.push(if y == 0.0 && own == 0.0 {
                0.0
            } else {
                y.abs() * rel + 1.01 * own + 4.0 * TINY
            });
        }
    }
    Ok(Value::of(values, bounds))
}

/// **The rotation** (`coral/rotate`; served by the vendored Inductor rotation of Llama's q and k,
/// `k_e15bcaed` and its 2-GPU twin `k_e0025047`): each `head_dim`-wide head of row `r` of `x` gives
/// `out[d] = x[d] cos[d] + rot(x)[d] sin[d]`, `rot(x)[d] = -x[d + h]` for `d < h = head_dim / 2`
/// and `x[d - h]` after, with `cos` and `sin` row `r`'s `head_dim` values (the served rows hold all
/// `head_dim`, each half written by the row gather, and the kernel reads `cos[r][d]` for every
/// `d`), shared by the row's heads. `x` may be an earlier node's value (a norm's). Bound: one
/// correctly rounded two-term sum of products, and each term's own error times its cosine or sine.
///
/// # Errors
/// An odd or zero head width, `cos` and `sin` of different lengths or not whole rows, or an `x`
/// that is not whole heads over their rows.
pub fn rotate(term: &Term<'_>, cos: &[f64], sin: &[f64], head_dim: usize) -> Result<Value, String> {
    let (x, half) = (term.values, head_dim / 2);
    if head_dim == 0
        || !head_dim.is_multiple_of(2)
        || cos.len() != sin.len()
        || !cos.len().is_multiple_of(head_dim)
    {
        return Err(format!(
            "RoPE of head width {head_dim} over {} cos and {} sin entries",
            cos.len(),
            sin.len()
        ));
    }
    let rows = cos.len() / head_dim;
    if rows == 0 || !x.len().is_multiple_of(rows * head_dim) {
        return Err(format!(
            "RoPE of {} elements over {rows} rows of {head_dim}-wide heads",
            x.len()
        ));
    }
    let heads = x.len() / (rows * head_dim);
    let mut values = vec![0.0; x.len()];
    let mut bounds = vec![0.0; x.len()];
    for r in 0..rows {
        let (c, s) = (
            &cos[r * head_dim..(r + 1) * head_dim],
            &sin[r * head_dim..(r + 1) * head_dim],
        );
        for h in 0..heads {
            let base = (r * heads + h) * head_dim;
            for d in 0..head_dim {
                let other = if d < half {
                    base + d + half
                } else {
                    base + d - half
                };
                let rotated = if d < half { -x[other] } else { x[other] };
                let (v, b) = dot(&[x[base + d], rotated], &[c[d], s[d]]);
                let carried = term.bound(base + d) * c[d].abs() + term.bound(other) * s[d].abs();
                (values[base + d], bounds[base + d]) = (v, b + carried * (1.0 + 4.0 * U));
            }
        }
    }
    Ok(Value::of(values, bounds))
}

/// **Gated SiLU** (`coral/gated-silu`) `silu(g) u = g u / (1 + e^-g)`, computed as `g / (1 + e^-g)`
/// for `g >= 0` and `g e^g / (1 + e^g)` below (so `e^-g` never overflows). Bound: `exp` within 1
/// ulp and four roundings, `12 U |out|`, plus `2 |g u|` smallest subnormals where `e^g` underflows
/// and 4 for a subnormal result.
///
/// # Errors
/// Operands of different lengths.
pub fn silu_mul(gate: &[f64], up: &[f64]) -> Result<Value, String> {
    if gate.len() != up.len() {
        return Err(format!(
            "SiLU-gated multiply of {} gates and {} ups",
            gate.len(),
            up.len()
        ));
    }
    let (values, bounds) = gate
        .iter()
        .zip(up)
        .map(|(&g, &u)| {
            let silu = if g >= 0.0 {
                g / (1.0 + (-g).exp())
            } else {
                let e = g.exp();
                g * e / (1.0 + e)
            };
            let v = silu * u;
            (
                v,
                12.0 * U * v.abs() + 2.0 * TINY * (g * u).abs() + 4.0 * TINY,
            )
        })
        .unzip();
    Ok(Value::of(values, bounds))
}

/// **Gated GELU**, the tanh form (`gelu_pytorch_tanh`): `u g (1 + tanh z) / 2` with
/// `z = sqrt(2 / pi) (g + 0.044715 g^3)`. Below 0 half of `1 + tanh z` is taken as
/// `e^2z / (1 + e^2z)`, where the sum would lose its digits. Bound: `z` is within `8 U |z|`, which
/// `e^2z` turns into `16 U |z|` relatively, plus `16 U` for the rest and [`silu_mul`]'s subnormal
/// terms.
///
/// # Errors
/// Operands of different lengths.
pub fn gelu_mul(gate: &[f64], up: &[f64]) -> Result<Value, String> {
    if gate.len() != up.len() {
        return Err(format!(
            "GELU-gated multiply of {} gates and {} ups",
            gate.len(),
            up.len()
        ));
    }
    let (values, bounds) = gate
        .iter()
        .zip(up)
        .map(|(&g, &u)| {
            let z = std::f64::consts::FRAC_2_PI.sqrt() * (g + 0.044_715 * g * g * g);
            let (half, moved) = if z >= 0.0 {
                (0.5 * (1.0 + z.tanh()), 0.0)
            } else {
                let e = (2.0 * z).exp();
                (
                    e / (1.0 + e),
                    if e == 0.0 { 0.0 } else { 16.0 * U * z.abs() },
                )
            };
            let v = g * half * u;
            (
                v,
                (16.0 * U + moved) * v.abs() + 2.0 * TINY * (g * u).abs() + 4.0 * TINY,
            )
        })
        .unzip();
    Ok(Value::of(values, bounds))
}

/// **The matrix product** (`coral/matmul`) `y[r][n] = sum_k x[r][k] w[n][k]` for `x` of rows of `k`
/// and `w` of rows of `k` (one weight part: the QKV and gate|up products are one node per part),
/// every output cell.
///
/// Each cell is first a plain `f64` dot product with its bound `gamma_(k+3) sum |x w|`
/// ([`dot_fast`]), over blocks of weight rows on every core. A cell whose bound is above half the
/// judge's share of its allowance (the op table's class at the row's smallest possible scale) is
/// recomputed correctly rounded ([`dot`], bound `U |y|`); at `k = 14336` that is only a cell under
/// heavy cancellation. The judge checks every bound again, so the threshold only decides speed,
/// never a verdict. Operands past 26 significant bits take the correctly rounded path for every
/// cell.
///
/// **`read_on`: a later step of the unit reads the product.** That step may round once, and its
/// allowance is then far below the product's: of a sum of 4,096 terms the plain bound is as much as
/// half the judge's share of it. So here every cell is rounded once ([`dot_rounded`], bound
/// `U |y|`), whatever its own allowance.
///
/// # Errors
/// A `k` that does not divide both operands.
pub fn gemm(x: &[f64], w: &[f64], k: usize, read_on: bool) -> Result<Value, String> {
    if k == 0 || !x.len().is_multiple_of(k) || !w.len().is_multiple_of(k) {
        return Err(format!(
            "GEMM of {} by {} elements over k = {k}",
            x.len(),
            w.len()
        ));
    }
    let (rows, n) = (x.len() / k, w.len() / k);
    let xr = |r: usize| &x[r * k..(r + 1) * k];
    let wr = |j: usize| &w[j * k..(j + 1) * k];
    let fast = exact_operands(x) && exact_operands(w);
    let once =
        |x: &[f64], w: &[f64]| dot_rounded(x, w).map_or_else(|| dot(x, w), |y| (y, U * y.abs()));
    let sum = |x: &[f64], w: &[f64]| if read_on { once(x, w) } else { dot_fast(x, w) };
    let mut values = vec![0.0; rows * n];
    let mut bounds = vec![0.0; rows * n];
    if fast {
        // Blocks of weight rows (each block stays in cache while every x row passes over it).
        const BLOCK: usize = 16;
        let blocks = n.div_ceil(BLOCK);
        let block = |bi: usize| -> Vec<(f64, f64)> {
            let cols = bi * BLOCK..((bi + 1) * BLOCK).min(n);
            (0..rows)
                .flat_map(|r| cols.clone().map(move |j| sum(xr(r), wr(j))))
                .collect()
        };
        for (bi, cells) in super::par_map(blocks, rows * BLOCK * k, &block)
            .into_iter()
            .enumerate()
        {
            let width = ((bi + 1) * BLOCK).min(n) - bi * BLOCK;
            for (c, (v, b)) in cells.into_iter().enumerate() {
                let i = (c / width) * n + bi * BLOCK + c % width;
                (values[i], bounds[i]) = (v, b);
            }
        }
    }
    let loose = loose_cells(&values, &bounds, n, fast);
    let exact = super::par_map(loose.len(), k, &|c: usize| {
        dot(xr(loose[c] / n), wr(loose[c] % n))
    });
    for (&i, (v, b)) in loose.iter().zip(exact) {
        (values[i], bounds[i]) = (v, b);
    }
    Ok(Value::of(values, bounds))
}

/// **The product `y` of `x` and `w`, `x` known within its bounds**: each cell may be off by
/// `sum_k bound(x[k]) |w[k]|` more. Of an exact `x` it is `y`.
pub fn carried(mut y: Value, x: Term<'_>, w: &[f64], k: usize) -> Value {
    if x.is_exact() {
        return y;
    }
    let n = w.len() / k;
    for (i, bound) in y.bounds.iter_mut().enumerate() {
        let (from, w) = (i / n * k, &w[i % n * k..][..k]);
        let more: f64 = w
            .iter()
            .enumerate()
            .map(|(k, w)| x.bound(from + k) * w.abs())
            .sum();
        *bound += more * (1.0 + 4.0 * gamma(k + 3)) + k as f64 * TINY;
    }
    y
}

/// The cells of a GEMM output (rows of `n`) whose fast bound is above half the judge's share of the
/// smallest allowance they could have (the op table's `coral/matmul` class and type at the row's
/// smallest possible scale and the cell's smallest possible magnitude); every cell when the fast
/// path did not run.
fn loose_cells(values: &[f64], bounds: &[f64], n: usize, fast: bool) -> Vec<usize> {
    use crate::judge::relation::{allowance, Relation, ORACLE_SHARE};
    use crate::judge::stored::{within, Elem};
    // The smallest allowance the output could have: the op's class at f32, the narrowest-step float
    // a plan stores.
    let rel = crate::judge::ops::entry("coral/matmul").and_then(|e| e.rule.at(Elem::F32).ok());
    let (Some(Relation::Within { class, elem, .. }), true) = (rel, fast) else {
        return (0..values.len()).collect();
    };
    let lo = |i: usize| (values[i].abs() - bounds[i]).max(0.0);
    let mut out = Vec::new();
    for r in 0..values.len() / n.max(1) {
        let s_lo = (r * n..(r + 1) * n).map(lo).fold(0.0f64, f64::max);
        out.extend((r * n..(r + 1) * n).filter(|&i| {
            !within(
                bounds[i],
                0.5 * ORACLE_SHARE * allowance(class, elem, lo(i), s_lo),
            )
        }));
    }
    out
}

/// **A lookup** (`coral/lookup`): row `idx[r]` of `table` (rows of `width`), or a zero row for an
/// index outside the table, as the op defines it. Exact.
///
/// # Errors
/// A width that does not divide the table, or an index that is not an integer.
pub fn lookup(table: &[f64], idx: &[f64], width: usize) -> Result<Value, String> {
    if width == 0 || !table.len().is_multiple_of(width) {
        return Err(format!(
            "lookup in {} elements by rows of {width}",
            table.len()
        ));
    }
    let t = table.len() / width;
    let mut values = Vec::with_capacity(idx.len() * width);
    for (r, &x) in idx.iter().enumerate() {
        let i = int_at(x).map_err(|e| format!("lookup row {r}: {e}"))?;
        match usize::try_from(i).ok().filter(|&i| i < t) {
            Some(i) => values.extend_from_slice(&table[i * width..(i + 1) * width]),
            None => values.extend(std::iter::repeat_n(0.0, width)),
        }
    }
    Ok(Value::exact(values))
}

/// **A scale** (`coral/scale`): every element times `num / den`, as a model scales its embedding.
/// Bound: 0 for a denominator that is a power of two and a numerator within 2^24, where the product
/// of a decoded number is exact; else two roundings.
///
/// # Errors
/// A word of 0 or past 2^53.
pub fn scale(x: &[f64], num: u64, den: u64) -> Result<Value, String> {
    if [num, den].iter().any(|&w| w == 0 || w > 1 << 53) {
        return Err(format!("a scale of {num} / {den}"));
    }
    let rounds = if den.is_power_of_two() && num <= 1 << 24 {
        0.0
    } else {
        2.0 * U
    };
    let values: Vec<f64> = x.iter().map(|v| v * num as f64 / den as f64).collect();
    let bounds = values.iter().map(|v| rounds * v.abs()).collect();
    Ok(Value::of(values, bounds))
}

/// **A lookup in the table or in an auxiliary input of the request** (`coral/lookup-or-auxiliary`):
/// word `n` below the rows of `table` is its row, scaled by `num / den` as [`scale`] has it; the
/// words behind them are the rows of `auxiliary`, unchanged.
///
/// # Errors
/// A word that names no row, one of an auxiliary row where the step has none, and what [`scale`]
/// refuses.
pub fn lookup_or_auxiliary(
    word: f64,
    table: &[f64],
    auxiliary: Option<&[f64]>,
    width: usize,
    (num, den): (u64, u64),
) -> Result<Value, String> {
    if width == 0 || !table.len().is_multiple_of(width) {
        return Err(format!(
            "lookup in {} elements by rows of {width}",
            table.len()
        ));
    }
    let n = usize::try_from(int_at(word)?).map_err(|_| format!("word {word} names no row"))?;
    let row = |of: &[f64], n: usize| of.chunks(width).nth(n).map(<[f64]>::to_vec);
    match (row(table, n), auxiliary) {
        (Some(own), _) => scale(&own, num, den),
        (None, Some(rows)) => {
            let own = row(rows, n - table.len() / width)
                .ok_or_else(|| format!("word {word} names no row"))?;
            Ok(Value::exact(own))
        }
        (None, None) => Err(format!(
            "word {word} stands for an auxiliary row, and the step has none"
        )),
    }
}

/// **How a model's rotary frequencies are stretched for a long context** (`coral/rope-cos` words
/// `factor`, `low`, `high`, `original` with `scaled` 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeStretch {
    /// Slow frequencies are divided by this.
    pub factor: u64,
    /// Fewer turns than this over the original context: slow.
    pub low: u64,
    /// More turns than this over the original context: left alone.
    pub high: u64,
    /// The original context, in positions.
    pub original: u64,
}

/// Which function of the angle a rotary angles op writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trig {
    /// `coral/rope-cos`.
    Cos,
    /// `coral/rope-sin`.
    Sin,
}

/// **The rotary angles' cosines or sines** (`coral/rope-cos`, `coral/rope-sin`): row `p` holds
/// `f(x_p freq(i mod half))` for `i < dim`, `half = dim / 2`, `x_p` position `p`,
/// `freq(i) = theta^(-i / half)`, stretched when `stretch` is given: with
/// `turns = original freq / (2 pi)`, divided by `factor` below `low` turns, unchanged above `high`,
/// and blended linearly between (`coral_math::vector::stretched`).
///
/// Bound per element: `theta^(-i/half)` through `exp` and `ln` (each within 1 ulp) is within
/// `(4 ln(theta) i / half + 4) U` relatively; the stretch, continuous at both of its edges, at most
/// triples that and adds `12 U`; the angle `x freq` adds `2 U`; `cos` and `sin` (within 1 ulp, any
/// argument) add `2.2 U` of the value. So `|x freq| rel + 2.2 U |value|`, plus 4 smallest
/// subnormals.
///
/// # Errors
/// An odd or zero `dim`, a zero `theta`, or a stretch whose words are not `factor >= 1`,
/// `low < high`, `original >= 1`.
pub fn rope_angles(
    pos: &[f64],
    dim: usize,
    theta: u64,
    stretch: Option<RopeStretch>,
    f: Trig,
) -> Result<Value, String> {
    let half = dim / 2;
    if dim < 2 || !dim.is_multiple_of(2) || theta == 0 {
        return Err(format!("rotary angles of width {dim}, theta {theta}"));
    }
    if let Some(s) = stretch.filter(|s| s.factor == 0 || s.low >= s.high || s.original == 0) {
        return Err(format!("a stretch of {s:?}"));
    }
    let ln_theta = (theta as f64).ln();
    // Each frequency and its relative error.
    let freqs: Vec<(f64, f64)> = (0..half)
        .map(|i| {
            let q = i as f64 / half as f64;
            let base = (-q * ln_theta).exp();
            let rel = (4.0 * ln_theta.abs() * q + 4.0) * U;
            match stretch {
                None => (base, rel),
                Some(s) => {
                    let turns = s.original as f64 * base / (2.0 * std::f64::consts::PI);
                    let slow = base / s.factor as f64;
                    let v = if turns < s.low as f64 {
                        slow
                    } else if turns > s.high as f64 {
                        base
                    } else {
                        let blend = (turns - s.low as f64) / (s.high - s.low) as f64;
                        (1.0 - blend) * slow + blend * base
                    };
                    (v, 3.0 * rel + 12.0 * U)
                }
            }
        })
        .collect();
    let mut values = Vec::with_capacity(pos.len() * dim);
    let mut bounds = Vec::with_capacity(pos.len() * dim);
    for &x in pos {
        for i in 0..dim {
            let (fr, rel) = freqs[i % half];
            let a = x * fr;
            let v = match f {
                Trig::Cos => a.cos(),
                Trig::Sin => a.sin(),
            };
            values.push(v);
            bounds.push(a.abs() * (rel + 2.0 * U) + 2.2 * U * v.abs() + 4.0 * TINY);
        }
    }
    Ok(Value::of(values, bounds))
}

/// **The slice** (`coral/slice`): columns `first .. first + count` of each `columns`-wide row of
/// `x`. Exact.
///
/// # Errors
/// Columns that do not divide `x`, or a range past the row.
pub fn slice(x: &[f64], columns: usize, first: usize, count: usize) -> Result<Value, String> {
    if columns == 0 || !x.len().is_multiple_of(columns) || first + count > columns {
        return Err(format!(
            "slice of columns {first}..{} of rows of {columns}",
            first + count
        ));
    }
    // Its whole size first: a vector that doubles as it grows would hold half as much again for a
    // moment.
    let mut values = Vec::with_capacity(x.len() / columns * count);
    x.chunks(columns)
        .for_each(|r| values.extend_from_slice(&r[first..first + count]));
    Ok(Value::exact(values))
}

/// **The repeat-slice** (`coral/repeat-slice`): the run of `length` elements of `x` from `start`,
/// `times` times over (rope rows: a table row's half, twice). Exact.
///
/// # Errors
/// A run past `x`.
pub fn repeat_slice(x: &[f64], start: usize, length: usize, times: usize) -> Result<Value, String> {
    let run = x
        .get(start..start + length)
        .ok_or_else(|| format!("a run of {length} from {start} past {} elements", x.len()))?;
    Ok(Value::exact(
        std::iter::repeat_n(run, times).flatten().copied().collect(),
    ))
}

/// **The concat** (`coral/concat`): row `p` of the result is row `p` of each input in turn, each
/// input `places` rows of its own width. Exact.
pub fn concat(inputs: &[&[f64]], places: usize) -> Value {
    let widths: Vec<usize> = inputs.iter().map(|x| x.len() / places.max(1)).collect();
    Value::exact(
        (0..places)
            .flat_map(|p| {
                inputs
                    .iter()
                    .zip(&widths)
                    .flat_map(move |(x, &w)| x[p * w..(p + 1) * w].iter().copied())
            })
            .collect(),
    )
}

#[cfg(test)]
#[path = "dense_tests.rs"]
mod tests;
