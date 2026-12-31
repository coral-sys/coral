//! **The turn of neighbouring pairs** (`coral/turn-cos`, `coral/turn-sin`, `coral/rotate-pairs`):
//! the angles come from a position and a frequency that is an input, and pair `i` of a head is its
//! values `2 i` and `2 i + 1`.
use super::dense::Trig;
use super::sum::{TINY, U};
use super::{Term, Value};

/// `f(position p x frequency i)`, a row of `freqs` for each position. A position below 2^29 times
/// an f32 has no rounding in f64, so the bound is that of the function: within one unit,
/// `2.2 U |value|` and 4 smallest subnormals.
///
/// # Errors
/// A position or a frequency with more bits: the angles would round.
pub fn angles(positions: &[f64], freqs: &[f64], f: Trig) -> Result<Value, String> {
    if let Some(p) = positions
        .iter()
        .find(|p| p.fract() != 0.0 || p.abs() >= f64::from(1 << 29))
    {
        return Err(format!("a turn at position {p}"));
    }
    if let Some(w) = freqs.iter().find(|w| f64::from(**w as f32) != **w) {
        return Err(format!("a turn by the frequency {w}, which is no f32"));
    }
    let of = |a: f64| match f {
        Trig::Cos => a.cos(),
        Trig::Sin => a.sin(),
    };
    let values: Vec<f64> = positions
        .iter()
        .flat_map(|p| freqs.iter().map(move |w| of(p * w)))
        .collect();
    let bounds = values
        .iter()
        .map(|v| 2.2 * U * v.abs() + 4.0 * TINY)
        .collect();
    Ok(Value::of(values, bounds))
}

/// `y[2 i] = x[2 i] c[i] - x[2 i + 1] s[i]` and `y[2 i + 1] = x[2 i + 1] c[i] + x[2 i] s[i]` in
/// every head of `dim` values, the heads of a place by its own `dim / 2` angles. The bound is what
/// the numbers' own bounds and the angles' make of the two products, and three roundings.
///
/// # Errors
/// A width that has no pairs, or operands that are not whole places of it.
pub fn pairs(
    term: &Term<'_>,
    cos: &Term<'_>,
    sin: &Term<'_>,
    places: usize,
    dim: usize,
) -> Result<Value, String> {
    let (x, half) = (term.values, dim / 2);
    let fits =
        dim >= 2 && dim.is_multiple_of(2) && places > 0 && x.len().is_multiple_of(places * dim);
    if !fits || cos.values.len() != places * half || sin.values.len() != places * half {
        return Err(format!(
            "{} values, {} cosines and {} sines",
            x.len(),
            cos.values.len(),
            sin.values.len()
        ));
    }
    let heads = x.len() / (places * dim);
    let of = |e: usize| {
        let (head, d) = (e / dim, e % dim);
        let a = head / heads * half + d / 2;
        let beside = if d % 2 == 0 { e + 1 } else { e - 1 };
        let other = if d % 2 == 0 { -x[beside] } else { x[beside] };
        let (turned, crossed) = (x[e] * cos.values[a], other * sin.values[a]);
        let (own, across) = (term.bound(e), term.bound(beside));
        let given = x[e].abs() * cos.bound(a) + other.abs() * sin.bound(a);
        let carried = own * (cos.values[a].abs() + cos.bound(a))
            + across * (sin.values[a].abs() + sin.bound(a));
        (
            turned + crossed,
            given
                + carried * (1.0 + 8.0 * U)
                + 3.0 * U * (turned.abs() + crossed.abs())
                + 4.0 * TINY,
        )
    };
    let (values, bounds) = (0..x.len()).map(of).unzip();
    Ok(Value::of(values, bounds))
}

/// **How far each number of [`pairs`] moves where the numbers, the cosines and the sines, `of`,
/// move by `moved`**, none for one that is seen.
pub(crate) fn pairs_moved(
    of: [&[f64]; 3],
    moved: &[Option<&[f64]>],
    places: usize,
    dim: usize,
) -> Vec<f64> {
    let [x, cos, sin] = of;
    let by = |i: usize, at: usize| moved.get(i).copied().flatten().map_or(0.0, |m| m[at]);
    let (heads, half) = (x.len() / (places * dim), dim / 2);
    let one = |e: usize| {
        let a = e / dim / heads * half + e % dim / 2;
        let other = if (e % dim).is_multiple_of(2) {
            e + 1
        } else {
            e - 1
        };
        x[e].abs() * by(1, a)
            + x[other].abs() * by(2, a)
            + by(0, e) * cos[a].abs()
            + by(0, other) * sin[a].abs()
    };
    (0..x.len()).map(one).collect()
}

#[cfg(test)]
#[path = "turn_tests.rs"]
mod tests;
