//! The plain mistakes of `coral/add`. In an add and norm the norm reads the sum, so the first one
//! is also the norm of one addend.

use super::{tensor, Mistake};

/// **The list** of mistakes that a test of a kernel must refuse.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "last-addend-left-out",
        wrong: |w, i| {
            sum(
                w,
                |k, x| if k + 1 == w[1] as usize { 0.0 } else { x },
                i.own(),
            )
        },
    },
    Mistake {
        name: "last-addend-subtracted",
        wrong: |w, i| {
            sum(
                w,
                |k, x| if k + 1 == w[1] as usize { -x } else { x },
                i.own(),
            )
        },
    },
    Mistake {
        name: "last-addend-of-the-next-row",
        wrong: |w, i| {
            let last = w[1] as usize - 1;
            let (own, next) = (
                sum(w, |k, x| if k == last { 0.0 } else { x }, i.own())?,
                tensor(i.next()?, last)?,
            );
            Ok(own.iter().zip(next).map(|(a, b)| a + b).collect())
        },
    },
];

/// The sum of the addends of `of`, element `x` of addend `k` taken as `f(k, x)`.
fn sum(
    w: &[u64],
    f: impl Fn(usize, f64) -> f64,
    of: &[crate::oracle::Members<'_>],
) -> Result<Vec<f64>, String> {
    let all = (0..w[1] as usize)
        .map(|k| tensor(of, k))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((0..w[0] as usize)
        .map(|i| all.iter().enumerate().map(|(k, x)| f(k, x[i])).sum())
        .collect())
}
