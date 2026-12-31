//! **The weights by which DeepSeek-V4 mixes the copies of its hidden row** (`coral/hyper-weights`,
//! `coral/hyper-last`): every token makes its own from its copies. The copies are projected on a
//! few rows of a weight and divided by the root of their mean square; a sigmoid makes a weight a
//! copy of it, and a softmax with rounds of balancing the matrix that mixes the old copies.
//!
//! **What a right kernel may give.** vLLM projects with a card's matrix instructions, which round
//! each number of the weight to 11 significant bits, half of a tie to the even one, and at other
//! sizes with the weight as it is. Both are right, and nothing is guessed: the weight is known, so
//! the result is worked out by both, and each number may go as far as the two lie apart
//! ([`Value::also`]). The rest is arithmetic of 32 bits.
use super::exact::dot_rounded;
use super::family::{rounded, tensor_of, FamilyOp, FamilyOperator, Words};
use super::recurrent::sigmoid;
use super::sum::{dot, dot_with_sizes, TINY, U};
use super::{Members, Term, Value};
use crate::inputs::mixing as inputs;
use crate::judge::ops::rate;
use crate::judge::stored::Elem;
use crate::mistakes::mixing as mistakes;
use crate::policy::{share, PolicyRule, Size};

/// **A weight that a token makes**: 32 units of 32 bits, and what `2^-16` of the sizes of its
/// projection's terms moves it. The sigmoid takes five roundings; a softmax and 20 rounds of
/// balancing some 160 one after another, of which each round takes most of the error of those
/// before back, as the matrix goes to the balanced one. The projection adds up to 256 partial sums
/// of 32 bits one behind another.
const OF_A_TOKEN: PolicyRule = PolicyRule {
    units: 32,
    shares: &[share(Size::Terms, 16)],
    most: None,
};
/// What the line does not say in numbers.
const BESIDE: &str = " (the projection's; as far as they move the result), and what the result moves by where each number of the projection's weight is rounded to 11 significant bits";

/// The operators of this family.
pub const OPERATORS: &[FamilyOperator] = &[
    FamilyOperator {
        entry: rounded(
            "coral/hyper-last",
            OF_A_TOKEN,
            [
                0x20, 0x75, 0x3e, 0xa6, 0xb9, 0xa7, 0x7d, 0x7b, 0xdd, 0x86, 0x49, 0x0d, 0xcf, 0xac,
                0x3a, 0x1b, 0x5d, 0x0a, 0x2d, 0xe0, 0x0e, 0xd1, 0x3f, 0xb4, 0xd8, 0xe0, 0x05, 0x3b,
                0x80, 0xf5, 0x6b, 0x4f,
            ],
        ),
        ty: "HyperLast",
        beside: BESIDE,
        required: mistakes::LAST_REQUIRED,
        mistakes: mistakes::LAST,
        more: &[],
        words: &[4, 8, 1, 1_000_000, 1, 1_000_000, 1],
        inputs: inputs::last,
        formula: None,
    },
    FamilyOperator {
        entry: rounded(
            "coral/hyper-weights",
            OF_A_TOKEN,
            [
                0x4d, 0x5f, 0xbf, 0x1f, 0x11, 0x52, 0x26, 0x6b, 0x60, 0x45, 0x96, 0xc6, 0x84, 0x86,
                0xec, 0xac, 0x52, 0x2f, 0x82, 0x21, 0x88, 0x58, 0x4b, 0xaa, 0x32, 0x1f, 0x3e, 0x9a,
                0x2f, 0xbb, 0x72, 0x64,
            ],
        ),
        ty: "HyperWeights",
        beside: BESIDE,
        required: mistakes::WEIGHTS_REQUIRED,
        mistakes: mistakes::WEIGHTS,
        more: &[],
        words: &[4, 8, 20, 1, 1_000_000, 1, 1_000_000, 1],
        inputs: inputs::weights,
        formula: None,
    },
];

/// **An operator of this family with its words**: which of the two it is says `rounds`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixingOp {
    /// Copies of the hidden row.
    pub copies: usize,
    /// Numbers of a copy.
    pub width: usize,
    /// How often the matrix is balanced; `None` for the weights behind the last layer, which have
    /// no matrix.
    pub rounds: Option<usize>,
    /// What is added to the mean square.
    pub eps: f64,
    /// What is added to a weight and to a sum of the matrix.
    pub mix_eps: f64,
}

/// The operands of one item.
pub(crate) struct Parts<'a> {
    /// The copies, one behind another.
    pub x: Term<'a>,
    /// The rows that they are projected on.
    pub f: &'a [f64],
    /// Their scales.
    pub scale: &'a [f64],
    /// Their offsets.
    pub base: &'a [f64],
}

/// The numbers before the sigmoid or the softmax, by row of the projection.
struct Levels {
    /// Each one.
    z: Vec<f64>,
    /// How far each may be off here.
    bounds: Vec<f64>,
    /// The sizes of its terms: of the projection's, scaled as it is, and of its offset.
    sizes: Vec<f64>,
}

/// `x` with 11 significant bits, to the nearest and half of a tie to the even one: as a card's
/// matrix instructions read a number of 32 bits.
fn of_11_bits(x: f64) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    // The exponent of a number of 64 bits, none of which is below the normal ones where it was one
    // of 32.
    let exponent = ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let unit = 2f64.powi(exponent - 10);
    (x / unit).round_ties_even() * unit
}

/// The sum of the products of `a` and `b`, rounded once. A product whose digits do not fit, of a
/// copy that an earlier step made, may be rounded ahead of it.
fn summed(a: &[f64], b: &[f64]) -> f64 {
    dot_rounded(a, b).unwrap_or_else(|| dot(a, b).0)
}

/// `a`, `k` by `k`, each number over the sum of its column and `eps`; or of its row.
pub(crate) fn divided(a: &mut [f64], k: usize, eps: f64, by_columns: bool) {
    for line in 0..k {
        let at = |i: usize| {
            if by_columns {
                i * k + line
            } else {
                line * k + i
            }
        };
        let sum = (0..k).map(|i| a[at(i)]).sum::<f64>() + eps;
        (0..k).for_each(|i| a[at(i)] /= sum);
    }
}

impl MixingOp {
    /// Rows of the projection, and numbers of the result.
    pub(crate) fn rows(&self) -> usize {
        match self.rounds {
            Some(_) => (2 + self.copies) * self.copies,
            None => self.copies,
        }
    }

    pub(crate) fn parts<'a>(&self, args: &[Members<'a>]) -> Result<Parts<'a>, String> {
        let all = self.copies * self.width;
        let one = |i: usize, len: usize| tensor_of(args, i, len).map(|t| t.values);
        Ok(Parts {
            x: tensor_of(args, 0, all)?,
            f: one(1, self.rows() * all)?,
            scale: one(2, if self.rounds.is_some() { 3 } else { 1 })?,
            base: one(3, self.rows())?,
        })
    }

    /// The scale of row `i` of the projection.
    pub(crate) fn scale_of(&self, i: usize) -> usize {
        if self.rounds.is_some() {
            (i / self.copies).min(2)
        } else {
            0
        }
    }

    /// The root of the copies' mean square and the epsilon.
    pub(crate) fn root(&self, x: &[f64]) -> f64 {
        (summed(x, x) / x.len() as f64 + self.eps).sqrt()
    }

    fn levels(&self, of: &Parts<'_>, f: &[f64]) -> Levels {
        let (x, n) = (of.x.values, of.x.values.len());
        let root = self.root(x);
        let own: Vec<f64> = x.iter().map(|x| x.abs()).collect();
        let off: Vec<f64> = (0..n).map(|i| of.x.bound(i)).collect();
        // The root is off by the share that the copies are, as a length.
        let share = off.iter().map(|b| b * b).sum::<f64>().sqrt() / (root * (n as f64).sqrt());
        let mut out = Levels {
            z: vec![],
            bounds: vec![],
            sizes: vec![],
        };
        for (i, row) in f.chunks_exact(n).enumerate() {
            let by = of.scale[self.scale_of(i)] / root;
            let (level, terms) = (summed(row, x) * by, dot_with_sizes(&own, row) * by.abs());
            let size = terms + of.base[i].abs();
            out.z.push(level + of.base[i]);
            // The products and their sum are off by a unit of the sizes each, what they are
            // multiplied by by five of the result, and that product and the offset's sum by one:
            // not by one for each of the terms, 16,384 of them for V4, for the norm of what the
            // copies are mixed into with these weights takes no such number.
            out.bounds.push(
                dot_with_sizes(&off, row) * by.abs() * (1.0 + 2.0 * share)
                    + 2.0 * share * level.abs()
                    + 16.0 * U * size
                    + TINY,
            );
            out.sizes.push(size);
        }
        out
    }

    /// The result by the numbers `z`.
    pub(crate) fn of_levels(&self, z: &[f64]) -> Vec<f64> {
        let k = self.copies;
        let within = z[..k].iter().map(|z| sigmoid(*z) + self.mix_eps);
        let Some(rounds) = self.rounds else {
            return within.collect();
        };
        let out = z[k..2 * k].iter().map(|z| 2.0 * sigmoid(*z));
        within
            .chain(out)
            .chain(self.matrix(&z[2 * k..], rounds))
            .collect()
    }

    /// The matrix by its numbers `z`, divided by its columns and then balanced, `rounds` times in
    /// all.
    pub(crate) fn matrix(&self, z: &[f64], rounds: usize) -> Vec<f64> {
        let k = self.copies;
        let mut a = Vec::with_capacity(k * k);
        for row in z.chunks_exact(k) {
            let most = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let shares: Vec<f64> = row.iter().map(|z| (z - most).exp()).collect();
            let sum: f64 = shares.iter().sum();
            a.extend(shares.iter().map(|x| x / sum + self.mix_eps));
        }
        divided(&mut a, k, self.mix_eps, true);
        for _ in 1..rounds {
            divided(&mut a, k, self.mix_eps, false);
            divided(&mut a, k, self.mix_eps, true);
        }
        a
    }

    /// **How far each number of the result moves where the numbers `z` do by up to `by`**: for each
    /// of these what it does at its two ends, added up. A weight a copy follows its own alone, and
    /// the matrix all of its numbers.
    fn moved(&self, z: &[f64], by: &[f64]) -> Vec<f64> {
        let right = self.of_levels(z);
        let mut out = vec![0.0; right.len()];
        for i in (0..z.len()).filter(|i| by[*i] > 0.0) {
            let at = |to: f64| {
                let mut z = z.to_vec();
                z[i] = to;
                self.of_levels(&z)
            };
            let (down, up) = (at(z[i] - by[i]), at(z[i] + by[i]));
            for (e, far) in out.iter_mut().enumerate() {
                *far += (down[e] - right[e]).abs().max((up[e] - right[e]).abs());
            }
        }
        out
    }
}

fn read(id: &str, w: &[u64]) -> Result<(MixingOp, Option<Elem>), String> {
    // The one with a matrix has the word for its rounds in the third place.
    let (count, rounds) = if id == "coral/hyper-weights" {
        (8, true)
    } else {
        (7, false)
    };
    let words = Words::of(w, count, count - 1)?;
    let rest = &w[2 + usize::from(rounds)..];
    if rest[..4].iter().any(|word| *word > 1 << 53) {
        return Err(format!("the epsilons of {w:?}"));
    }
    let op = MixingOp {
        copies: words.size(0)?,
        width: words.size(1)?,
        rounds: rounds.then(|| words.size(2)).transpose()?,
        eps: rest[0] as f64 / rest[1] as f64,
        mix_eps: rest[2] as f64 / rest[3] as f64,
    };
    let numbers = op
        .copies
        .checked_add(2)
        .and_then(|n| n.checked_mul(op.copies))
        .and_then(|n| n.checked_mul(op.copies))
        .and_then(|n| n.checked_mul(op.width));
    numbers.ok_or_else(|| format!("{op:?} is too large to count"))?;
    Ok((op, words.format(count - 1)?))
}

impl FamilyOp for MixingOp {
    fn of_words(id: &str, w: &[u64]) -> Option<Result<(MixingOp, Option<Elem>), String>> {
        OPERATORS
            .iter()
            .any(|row| row.entry.id == id)
            .then(|| read(id, w))
    }

    fn id(&self) -> &'static str {
        if self.rounds.is_some() {
            "coral/hyper-weights"
        } else {
            "coral/hyper-last"
        }
    }

    fn row_len(&self) -> usize {
        self.rows()
    }

    fn arity(&self) -> usize {
        4
    }

    fn takes_a_bound(&self, i: usize) -> bool {
        i == 0
    }

    fn value(&self, args: &[Members<'_>]) -> Result<Value, String> {
        let of = self.parts(args)?;
        let levels = self.levels(&of, of.f);
        let values = self.of_levels(&levels.z);
        let rounded: Vec<f64> = of.f.iter().map(|f| of_11_bits(*f)).collect();
        let rounded = self.of_levels(&self.levels(&of, &rounded).z);
        let by = rate(self.id(), Size::Terms);
        let terms: Vec<f64> = levels.sizes.iter().map(|size| by * size).collect();
        let also = self
            .moved(&levels.z, &terms)
            .iter()
            .zip(rounded.iter().zip(&values))
            .map(|(moved, (a, b))| moved + (a - b).abs())
            .collect();
        // The rounds are `f64` of their own: a few roundings each, and the errors of the ones
        // before do not grow.
        let own = 16.0 * (self.rounds.unwrap_or(1) + 1) as f64 * self.copies as f64 * U;
        let bounds = self
            .moved(&levels.z, &levels.bounds)
            .iter()
            .zip(&values)
            .map(|(moved, x)| 2.0 * moved + own * x.abs())
            .collect();
        Ok(Value {
            also,
            ..Value::of(values, bounds)
        })
    }

    fn carried(
        &self,
        args: &[Members<'_>],
        value: &Value,
        moved: &[Option<&[f64]>],
    ) -> Result<Vec<f64>, String> {
        if let Some(i) = moved.iter().skip(1).position(Option::is_some) {
            return Err(format!(
                "operand {} is a hidden step, and there is no word for how the result moves with it",
                i + 1
            ));
        }
        let Some(off) = moved.first().copied().flatten() else {
            return Ok(vec![0.0; value.values.len()]);
        };
        // The copies moved so far, as numbers that are known within as much.
        let of = self.parts(args)?;
        let levels = self.levels(
            &Parts {
                x: Term {
                    values: of.x.values,
                    bounds: off,
                },
                ..of
            },
            of.f,
        );
        Ok(self.moved(&levels.z, &levels.bounds))
    }
}

#[cfg(test)]
#[path = "mixing_tests.rs"]
mod tests;
