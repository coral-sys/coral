//! **The plain mistakes of what a picture's encoder has besides**: the pixels' scale, two axes
//! exchanged, the layer norm, the GELU without a gate, the mean of rows.
use super::gated_gelu::gelu_erf;
use super::{tensor, Items, Mistake};
use crate::oracle::sum::fsum;

/// `coral/affine`'s list.
pub const AFFINE: &[Mistake] = &[
    Mistake {
        name: "nothing-taken-off",
        wrong: |w, i| each(i, |x| w[1] as f64 * x / w[3] as f64),
    },
    Mistake {
        name: "not-multiplied",
        wrong: |w, i| each(i, |x| (x - w[2] as f64) / w[3] as f64),
    },
];

/// `coral/gelu-tanh`'s list.
pub const GELU: &[Mistake] = &[
    Mistake {
        name: "erf-form",
        wrong: |_, i| each(i, gelu_erf),
    },
    Mistake {
        name: "silu",
        wrong: |_, i| {
            each(i, |x| {
                if x < -700.0 {
                    0.0
                } else {
                    x / (1.0 + (-x).exp())
                }
            })
        },
    },
    Mistake {
        name: "relu",
        wrong: |_, i| each(i, |x| x.max(0.0)),
    },
    Mistake {
        name: "not-activated",
        wrong: |_, i| each(i, |x| x),
    },
];

/// `coral/swap-axes`'s list.
pub const SWAP_AXES: &[Mistake] = &[
    Mistake {
        name: "not-exchanged",
        wrong: |_, i| each(i, |x| x),
    },
    Mistake {
        name: "next-run-read",
        wrong: |w, i| {
            let mut right = i.right().to_vec();
            let run = (w[3] as usize).min(right.len());
            right.rotate_left(run);
            Ok(right)
        },
    },
];

/// `coral/mean-rows`'s list.
pub const MEAN_ROWS: &[Mistake] = &[
    Mistake {
        name: "last-row-left-out",
        wrong: |w, i| means(w, i, w[1] - 1, w[1], |g, r| (g, r)),
    },
    Mistake {
        name: "sum-for-mean",
        wrong: |w, i| means(w, i, w[1], 1, |g, r| (g, r)),
    },
    // As where two axes of the squares are taken for each other.
    Mistake {
        name: "every-other-row-of-two-groups",
        wrong: |w, i| means(w, i, w[1], w[1], |g, r| (g + r % 2, r)),
    },
];

/// `coral/layer-norm`'s list.
pub const LAYER_NORM: &[Mistake] = &[
    Mistake {
        name: "bias-left-out",
        wrong: |w, i| normed(w, i, |n| LayerNormForm { bias: 0.0, ..n }),
    },
    Mistake {
        name: "no-epsilon",
        wrong: |w, i| normed(w, i, |n| LayerNormForm { eps: 0.0, ..n }),
    },
    Mistake {
        name: "weight-left-out",
        wrong: |w, i| normed(w, i, |n| LayerNormForm { weigh: false, ..n }),
    },
    Mistake {
        name: "mean-left-in",
        wrong: |w, i| normed(w, i, |n| LayerNormForm { centre: false, ..n }),
    },
    Mistake {
        name: "sum-for-mean",
        wrong: |w, i| normed(w, i, |n| LayerNormForm { over: 1.0, ..n }),
    },
    Mistake {
        name: "next-rows-scale",
        wrong: |w, i| normed(w, i, |n| LayerNormForm { late: 1, ..n }),
    },
];

/// `f` of each number of the one operand.
fn each(items: &Items<'_>, f: impl Fn(f64) -> f64) -> Result<Vec<f64>, String> {
    Ok(tensor(items.own(), 0)?.iter().map(|x| f(*x)).collect())
}

/// The sums of the first `rows` rows of each group over `by`, row `r` of group `g` read where `at`
/// says, past the last group the first.
fn means(
    w: &[u64],
    items: &Items<'_>,
    rows: u64,
    by: u64,
    at: fn(usize, usize) -> (usize, usize),
) -> Result<Vec<f64>, String> {
    let (x, groups, count, width) = (
        tensor(items.own(), 0)?,
        w[0] as usize,
        w[1] as usize,
        w[2] as usize,
    );
    let one = |cell: usize| {
        let of = (0..rows as usize).map(|r| {
            let (group, row) = at(cell / width, r);
            x[(group % groups * count + row) * width + cell % width]
        });
        fsum(of).0 / by as f64
    };
    Ok((0..groups * width).map(one).collect())
}

/// How a layer norm is made; what a mistake changes of it.
#[derive(Clone, Copy)]
struct LayerNormForm {
    /// What is added to the variance.
    eps: f64,
    /// What the squares' sum is divided by.
    over: f64,
    /// How often the bias is added.
    bias: f64,
    /// Whether the weight is taken.
    weigh: bool,
    /// Whether the mean is taken off.
    centre: bool,
    /// How many rows further on the scale is taken from.
    late: usize,
}

fn normed(
    w: &[u64],
    items: &Items<'_>,
    change: fn(LayerNormForm) -> LayerNormForm,
) -> Result<Vec<f64>, String> {
    let (x, weight, bias) = (
        tensor(items.own(), 0)?,
        tensor(items.own(), 1)?,
        tensor(items.own(), 2)?,
    );
    let width = w[1] as usize;
    let right = LayerNormForm {
        eps: w[2] as f64 / w[3] as f64,
        over: w[1] as f64,
        bias: 1.0,
        weigh: true,
        centre: true,
        late: 0,
    };
    let how = change(right);
    let rows: Vec<Vec<f64>> = x
        .chunks(width)
        .map(|row| {
            let mean = if how.centre {
                fsum(row.iter().copied()).0 / width as f64
            } else {
                0.0
            };
            row.iter().map(|x| x - mean).collect()
        })
        .collect();
    let scale =
        |row: &Vec<f64>| 1.0 / (fsum(row.iter().map(|x| x * x)).0 / how.over + how.eps).sqrt();
    let of = |r: usize| {
        let by = scale(&rows[(r + how.late) % rows.len()]);
        let one = move |(i, x): (usize, &f64)| {
            x * by * if how.weigh { weight[i] } else { 1.0 } + how.bias * bias[i]
        };
        rows[r].iter().enumerate().map(one).collect::<Vec<f64>>()
    };
    Ok((0..rows.len()).flat_map(of).collect())
}
