//! The plain mistakes of `coral/rms-norm`: `x_i w_i / sqrt(mean(x^2) + eps)` over a row `x` with
//! weight `w`, and over each row of an item that has several, as the heads of a recurrent layer.

use super::{tensor, Items, Mistake};
use crate::oracle::sum::fsum;
use crate::policy::mistakes::{Required, When, ALWAYS, ITEMS};
use std::borrow::Cow;

/// **The list** of mistakes that a test of a kernel must refuse.
pub const MISTAKES: &[Mistake] = &[
    Mistake {
        name: "no-epsilon",
        wrong: |w, i| normed(w, i, |r| r.mean()),
    },
    Mistake {
        name: "sum-for-mean",
        wrong: |w, i| normed(w, i, |r| r.squares + r.eps),
    },
    Mistake {
        name: "mean-subtracted",
        wrong: centred,
    },
    Mistake {
        name: "weight-left-out",
        wrong: |w, i| scaled(w, i, tensor(i.own(), 0)?, |_| 1.0),
    },
    Mistake {
        name: "next-rows-mean",
        wrong: |w, i| scaled(w, i, tensor(i.next()?, 0)?, |w| w),
    },
];

/// What the table of mistakes asks beside the list.
pub const MORE: &[Mistake] = &[
    // Asked of any other epsilon than the one it puts in.
    Mistake {
        name: "epsilon-of-1e-6",
        wrong: |w, i| normed(w, i, |r| r.mean() + 1e-6),
    },
    Mistake {
        name: "epsilon-outside-the-root",
        wrong: |w, i| normed(w, i, |r| (r.mean().sqrt() + r.eps).powi(2)),
    },
    Mistake {
        name: "root-left-out",
        wrong: |w, i| normed(w, i, |r| (r.mean() + r.eps).powi(2)),
    },
    // Eight values are what one lane of the served build sums.
    Mistake {
        name: "last-eight-left-out-of-the-mean",
        wrong: |w, i| {
            normed(w, i, |r| {
                squares(&r.row[..r.row.len() - 8]) / r.width + r.eps
            })
        },
    },
    Mistake {
        name: "one-added-to-the-weight",
        wrong: |w, i| scaled(w, i, tensor(i.own(), 0)?, |w| 1.0 + w),
    },
];

/// The list of `coral/rms-scale`, the norm without a weight.
pub const SCALE: &[Mistake] = &[MISTAKES[0], MISTAKES[1], MISTAKES[2], MISTAKES[4]];

/// More of it, which its rows show and no contract is asked for.
pub const SCALE_MORE: &[Mistake] = &[MORE[1], MORE[2], MORE[3]];

/// By name what a contract with it is asked for.
pub const SCALE_REQUIRED: &[Required] = &[
    ("no-epsilon", ALWAYS),
    ("sum-for-mean", &[When::Above(1, 1)]),
    ("mean-subtracted", &[When::Above(1, 1)]),
    ("next-rows-mean", ITEMS),
];

/// A row with the sum of its squares.
struct Row<'a> {
    row: &'a [f64],
    squares: f64,
    width: f64,
    eps: f64,
}

impl Row<'_> {
    fn mean(&self) -> f64 {
        self.squares / self.width
    }
}

/// The correctly rounded sum of the squares.
fn squares(x: &[f64]) -> f64 {
    fsum(x.iter().map(|v| v * v)).0
}

fn row_of<'a>(w: &[u64], row: &'a [f64]) -> Row<'a> {
    Row {
        row,
        squares: squares(row),
        width: w[1] as f64,
        eps: w[2] as f64 / w[3] as f64,
    }
}

/// The weight of the item's rows: ones, where the operator has none (`coral/rms-scale`).
fn weight_of<'a>(w: &[u64], items: &Items<'a>) -> Result<Cow<'a, [f64]>, String> {
    if items.own().len() > 1 {
        tensor(items.own(), 1).map(Cow::Borrowed)
    } else {
        Ok(Cow::Owned(vec![1.0; w[1] as usize]))
    }
}

/// The rows of an item's `x` by the operator's words.
fn rows<'a>(w: &[u64], x: &'a [f64]) -> std::slice::Chunks<'a, f64> {
    x.chunks((w[1] as usize).max(1))
}

/// The asked item with `under` in the place of what is under the root of each row.
fn normed(w: &[u64], items: &Items<'_>, under: fn(&Row<'_>) -> f64) -> Result<Vec<f64>, String> {
    let (x, weight) = (tensor(items.own(), 0)?, weight_of(w, items)?);
    let one = |x: &[f64]| {
        let root = under(&row_of(w, x)).sqrt();
        x.iter()
            .zip(&weight[..])
            .map(|(x, g)| x * g / root)
            .collect::<Vec<f64>>()
    };
    Ok(rows(w, x).flat_map(one).collect())
}

/// The asked item with the scale of the rows `of`, each for the row at its place, and the weight as
/// `f` takes it.
fn scaled(w: &[u64], items: &Items<'_>, of: &[f64], f: fn(f64) -> f64) -> Result<Vec<f64>, String> {
    let (x, weight) = (tensor(items.own(), 0)?, weight_of(w, items)?);
    let one = |(x, of): (&[f64], &[f64])| {
        let r = row_of(w, of);
        let root = (r.mean() + r.eps).sqrt();
        x.iter()
            .zip(&weight[..])
            .map(|(x, g)| x * f(*g) / root)
            .collect::<Vec<f64>>()
    };
    Ok(rows(w, x).zip(rows(w, of)).flat_map(one).collect())
}

/// The layer norm: each row less its mean, by the root of its variance.
fn centred(w: &[u64], items: &Items<'_>) -> Result<Vec<f64>, String> {
    let (x, weight) = (tensor(items.own(), 0)?, weight_of(w, items)?);
    let one = |x: &[f64]| {
        let mean = fsum(x.iter().copied()).0 / w[1] as f64;
        let less: Vec<f64> = x.iter().map(|x| x - mean).collect();
        let r = row_of(w, &less);
        let root = (r.mean() + r.eps).sqrt();
        less.iter()
            .zip(&weight[..])
            .map(|(x, g)| x * g / root)
            .collect::<Vec<f64>>()
    };
    Ok(rows(w, x).flat_map(one).collect())
}
