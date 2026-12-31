//! **The gated delta rule over a run, in twice the digits of an `f64`**: what the reference of a
//! run, which goes from row to row in `f64`, is off by. A sum of error bounds says nothing there:
//! it grows with every row, while the errors themselves fade with the state. So the error is
//! measured, on the heads that a judge names.
//!
//! A number is the sum of two `f64`, the second under half a unit of the first. Addition, product,
//! quotient and root are the known ones of that form (Dekker; Hida, Li and Bailey); `exp` is a
//! Taylor sum over a reduced argument.
use super::exact::two_sum;
use super::recurrent::{DeltaItem, StepSizes};
use std::ops::{Add, Div, Mul, Neg, Sub};

/// **A number of about 106 bits.**
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wide {
    hi: f64,
    lo: f64,
}

const LN_2: Wide = Wide {
    hi: std::f64::consts::LN_2,
    lo: 2.319_046_813_846_299_6e-17,
};
const ZERO: Wide = Wide { hi: 0.0, lo: 0.0 };
const ONE: Wide = Wide { hi: 1.0, lo: 0.0 };

impl From<f64> for Wide {
    fn from(x: f64) -> Wide {
        Wide { hi: x, lo: 0.0 }
    }
}

impl Add for Wide {
    type Output = Wide;

    fn add(self, y: Wide) -> Wide {
        let (s, e) = two_sum(self.hi, y.hi);
        let (t, f) = two_sum(self.lo, y.lo);
        let (s, e) = short_sum(s, e + t);
        Wide::of(s, e + f)
    }
}

impl Neg for Wide {
    type Output = Wide;

    fn neg(self) -> Wide {
        Wide {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Sub for Wide {
    type Output = Wide;

    fn sub(self, y: Wide) -> Wide {
        self + -y
    }
}

impl Mul for Wide {
    type Output = Wide;

    fn mul(self, y: Wide) -> Wide {
        let p = self.hi * y.hi;
        Wide::of(
            p,
            self.hi.mul_add(y.hi, -p) + (self.hi * y.lo + self.lo * y.hi),
        )
    }
}

impl Div for Wide {
    type Output = Wide;

    fn div(self, y: Wide) -> Wide {
        let first = self.hi / y.hi;
        let rest = self - y * first.into();
        let second = rest.hi / y.hi;
        let third = (rest - y * second.into()).hi / y.hi;
        Wide::of(first, second) + third.into()
    }
}

/// The sum of `a` and `b` and its error, where `a` is the larger one.
fn short_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

impl Wide {
    fn of(a: f64, b: f64) -> Wide {
        let (hi, lo) = short_sum(a, b);
        Wide { hi, lo }
    }

    /// The nearest `f64`.
    pub fn near(self) -> f64 {
        self.hi
    }

    /// The root of a positive number.
    fn root(self) -> Wide {
        let one_over = 1.0 / self.hi.sqrt();
        let near = Wide::from(self.hi * one_over);
        near + ((self - near * near).hi * one_over * 0.5).into()
    }

    /// `e` to the power of this. 0 under every `f64`, as `f64::exp` has it.
    fn exp(self) -> Wide {
        if self.hi < -745.0 {
            return ZERO;
        }
        let twos = (self.hi / LN_2.hi).round();
        let part = 1.0 / 512.0;
        let r = self - LN_2 * twos.into();
        let r = Wide {
            hi: r.hi * part,
            lo: r.lo * part,
        };
        // `e^r - 1` for `|r| < 0.0007`: the tenth term is under 2^-106 of the first.
        let mut term = r;
        let mut less_one = r;
        for n in 2..=10 {
            term = term * r / f64::from(n).into();
            less_one = less_one + term;
        }
        // `e^(2 r) - 1 = 2 (e^r - 1) + (e^r - 1)^2`, nine times.
        for _ in 0..9 {
            less_one = less_one + less_one + less_one * less_one;
        }
        let all = less_one + ONE;
        // In two steps, so that neither factor leaves the range.
        let half = (twos / 2.0).trunc();
        let by = |x: Wide, n: f64| Wide {
            hi: x.hi * n.exp2(),
            lo: x.lo * n.exp2(),
        };
        by(by(all, half), twos - half)
    }

    /// `ln(1 + e^x)`: one step of Newton's from the `f64` value, at the side of 0 where `e^x` is at
    /// most 1.
    fn softplus(self) -> Wide {
        if self.hi > 0.0 {
            return self + (-self).softplus();
        }
        let near = Wide::from(self.hi.exp().ln_1p());
        near + (ONE + self.exp()) * (-near).exp() - ONE
    }

    /// `1 / (1 + e^-x)`.
    fn sigmoid(self) -> Wide {
        if self.hi < 0.0 {
            let e = self.exp();
            return e / (ONE + e);
        }
        ONE / (ONE + (-self).exp())
    }
}

/// `x` over the root of its squares and epsilon.
fn unit(x: &[f64], (num, den): (u64, u64)) -> Vec<Wide> {
    let squares = x.iter().fold(ZERO, |s, x| s + Wide::from(*x) * (*x).into());
    let root = (squares + Wide::from(num as f64) / (den as f64).into()).root();
    x.iter().map(|x| Wide::from(*x) / root).collect()
}

/// **What one value head does over a run.**
pub struct HeadRun {
    /// Its row of every output, one after the other.
    pub out: Vec<Wide>,
    /// For each row of the run, what the allowance of its outputs is a share of: the largest number
    /// of the matrix after it, times the sum of the query's absolute values. The outputs may be far
    /// smaller, where the matrix cancels in them.
    pub reach: Vec<f64>,
    /// Its matrix after the last row.
    pub state: Vec<Wide>,
}

/// **One value head of the gated delta rule over a run.** The
/// step is the one of [`super::recurrent::gated_delta`] and [`super::recurrent::gated_delta_read`].
/// `old` is the head's matrix before the run, `v` rows of `k`; `gates` are the head's `a_log` and
/// `dt_bias`.
///
/// # Errors
/// Operands that do not fit `h`.
pub fn head_after<'r>(
    old: &[f64],
    rows: impl Iterator<Item = DeltaItem<'r>>,
    (a_log, dt_bias): (f64, f64),
    (h, hv): (StepSizes, usize),
    eps: (u64, u64),
) -> Result<HeadRun, String> {
    let StepSizes {
        heads,
        v_heads,
        k,
        v,
    } = h;
    if [heads, v_heads, k, v].contains(&0)
        || !v_heads.is_multiple_of(heads)
        || hv >= v_heads
        || old.len() != h.matrix()
    {
        return Err(format!(
            "value head {hv} of {h:?} with a matrix of {} numbers",
            old.len()
        ));
    }
    let head = hv / (v_heads / heads);
    let mut state: Vec<Wide> = old.iter().map(|x| (*x).into()).collect();
    let (mut out, mut reach) = (Vec::new(), Vec::new());
    for row in rows {
        if row.qkv.len() != h.row_len() || row.beta.len() != v_heads || row.alpha.len() != v_heads {
            return Err(format!(
                "a row of {} numbers and {} gates for {h:?}",
                row.qkv.len(),
                row.beta.len()
            ));
        }
        let query = unit(&row.qkv[head * k..][..k], eps);
        let key = unit(&row.qkv[(heads + head) * k..][..k], eps);
        let forget =
            Wide::from(a_log).exp() * (Wide::from(row.alpha[hv]) + dt_bias.into()).softplus();
        let (keep, take) = ((-forget).exp(), Wide::from(row.beta[hv]).sigmoid());
        let width = Wide::from(k as f64).root();
        for (matrix_row, given) in state
            .chunks_mut(k)
            .zip(&row.qkv[2 * heads * k + hv * v..][..v])
        {
            matrix_row.iter_mut().for_each(|s| *s = *s * keep);
            let held = matrix_row
                .iter()
                .zip(&key)
                .fold(ZERO, |sum, (s, key)| sum + *s * *key);
            let by = take * (Wide::from(*given) - held);
            matrix_row
                .iter_mut()
                .zip(&key)
                .for_each(|(s, key)| *s = *s + by * *key);
            out.push(
                matrix_row
                    .iter()
                    .zip(&query)
                    .fold(ZERO, |sum, (s, q)| sum + *s * *q)
                    / width,
            );
        }
        let largest = state.iter().fold(0f64, |m, s| m.max(s.near().abs()));
        reach.push(largest * query.iter().map(|q| q.near().abs()).sum::<f64>() / width.near());
    }
    Ok(HeadRun { out, reach, state })
}

#[cfg(test)]
#[path = "wide_tests.rs"]
mod tests;
