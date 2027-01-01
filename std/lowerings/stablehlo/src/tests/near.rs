//! The limits of an operator's cases: a number with how far a program's may be from it, one term
//! for each rounding that the program makes. So a limit is worked out from the operations and the
//! numbers of its case, before any run.
//!
//! A rounding moves a number by at most its unit times the number: [`BF16`] or [`F32_`]. The
//! program's sums are in f32, and in a sum of `n` products no term is rounded more than `n` times,
//! in whatever order they are added. An exponential of the compiler's library is taken as right
//! to [`FUNCTION`]: that is an assumption about the library, not a rule of the format.
//!
//! The cases run on a CPU, so the library is the CPU's. A green case says nothing of a TPU's
//! functions: the exponential of a v5e is off by up to 109 x 2^-24 of its value.

/// Half of the distance from 1 to the next bf16 number, which has 7 bits behind the point: `2^-8`.
pub const BF16: f64 = 1.0 / 256.0;
/// The same for f32 and its 23 bits: `2^-24`.
pub const F32_: f64 = 1.0 / 16_777_216.0;
/// How far a function of the CPU's library may be off, as a part of its value: four steps of f32. A
/// TPU's are coarser, and what they give is checked on the chips.
pub const FUNCTION: f64 = 8.0 * F32_;

/// A number, and how far the program's may be from it.
#[derive(Clone, Copy, Debug)]
pub struct NearNumber {
    /// The number by the operator's meaning.
    pub v: f64,
    /// The program's is in `v - off ..= v + off`.
    pub off: f64,
}

/// Numbers that the program has as they are.
pub fn exact(v: &[f64]) -> Vec<NearNumber> {
    v.iter().map(|v| NearNumber { v: *v, off: 0.0 }).collect()
}

impl NearNumber {
    /// The largest size that the program's number may have.
    pub fn most(self) -> f64 {
        self.v.abs() + self.off
    }

    /// Rounded by a part `unit` of itself, or made by an operation that is right to this.
    pub fn rounded(self, unit: f64) -> NearNumber {
        let off = self.off + self.most() * unit;
        NearNumber { off, ..self }
    }

    /// The exact product with a number that is off by itself.
    pub fn times(self, by: NearNumber) -> NearNumber {
        let v = self.v * by.v;
        let off = self.most() * by.most() - v.abs();
        NearNumber { v, off }
    }

    /// `1 / (1 + exp(-g))`: a `g` that is off by `e` changes it by at most the factor `exp(e)`.
    /// Then the exponential, which is less than all of what the 1 is divided by, the sum and the
    /// quotient.
    pub fn logistic(self) -> NearNumber {
        let v = 1.0 / (1.0 + (-self.v).exp());
        let off = v * self.off.exp_m1();
        NearNumber { v, off }
            .rounded(FUNCTION)
            .rounded(F32_)
            .rounded(F32_)
    }
}

/// The sum of `terms`, each of which goes through at most so many roundings of these units on the
/// way: `(how many, unit)`.
pub fn sum(terms: &[NearNumber], roundings: &[(usize, f64)]) -> NearNumber {
    let of = |f: fn(&NearNumber) -> f64| terms.iter().map(f).sum::<f64>();
    let logs = roundings.iter().map(|(n, unit)| *n as f64 * unit.ln_1p());
    let grown = logs.sum::<f64>().exp_m1();
    NearNumber {
        v: of(|t| t.v),
        off: of(|t| t.off) + of(|t| t.most()) * grown,
    }
}

/// The matrix `w` of rows as long as `x` times `x`, summed in f32.
pub fn times(w: &[NearNumber], x: &[NearNumber]) -> Vec<NearNumber> {
    let row = |r: &[NearNumber]| {
        let terms: Vec<NearNumber> = r.iter().zip(x).map(|(a, b)| a.times(*b)).collect();
        sum(&terms, &[(terms.len(), F32_)])
    };
    w.chunks(x.len()).map(row).collect()
}

/// The numbers alone.
pub fn numbers_of(x: &[NearNumber]) -> Vec<f64> {
    x.iter().map(|n| n.v).collect()
}

/// The limit of a case: how far a result may be, as a part of the larger of 1 and its size, which
/// is how a case is compared.
pub fn limit(wanted: &[NearNumber]) -> f64 {
    let part = |n: &NearNumber| n.off / n.v.abs().max(1.0);
    wanted.iter().map(part).fold(0.0, f64::max)
}

/// A planted fault, worked out like what is wanted, has to be far outside the case's limit: ten
/// times at the least.
pub fn is_seen(name: &str, wanted: &[NearNumber], faulty: &[NearNumber]) {
    let off = |(a, b): (&NearNumber, &NearNumber)| (a.v - b.v).abs() / a.v.abs().max(1.0);
    let most = wanted.iter().zip(faulty).map(off).fold(0.0, f64::max);
    let limit = limit(wanted);
    assert!(
        most > 10.0 * limit,
        "{name}: a fault of {most} at a limit of {limit}"
    );
}
