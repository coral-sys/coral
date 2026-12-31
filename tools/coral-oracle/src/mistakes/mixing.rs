//! **The mistakes of the weights by which the copies of the hidden row are mixed**: another
//! projection, another function of its numbers, and a matrix that is balanced otherwise.
use super::{Items, Mistake};
use crate::oracle::exact::dot;
use crate::oracle::family::FamilyOp;
use crate::oracle::mixing::{MixingOp, Parts};
use crate::policy::mistakes::{Required, When, ALWAYS, ITEMS};

/// More copies than one.
const COPIES: &[When] = &[When::Above(0, 1)];

/// What a kernel that makes the weights of a layer's half has to refuse.
pub const WEIGHTS_REQUIRED: &[Required] = &[
    ("mean-square-left-out", ALWAYS),
    ("offsets-left-out", ALWAYS),
    ("one-scale-for-all", ALWAYS),
    ("factor-two-left-out", ALWAYS),
    ("last-copy-left-out", COPIES),
    ("matrix-turned", COPIES),
    ("balanced-once", &[When::Above(0, 1), When::Above(2, 1)]),
    ("next-rows-copies", ITEMS),
];

/// The wrong function of each.
pub const WEIGHTS: &[Mistake] = &[
    ROOT,
    OFFSETS,
    Mistake {
        name: "one-scale-for-all",
        wrong: |w, i| {
            made(w, i, |of| Wrong {
                scale: |_, _| 0,
                ..of
            })
        },
    },
    Mistake {
        name: "factor-two-left-out",
        wrong: |w, i| {
            let k = op(w, i)?.0.copies;
            let half = |(at, x): (usize, &f64)| {
                if (k..2 * k).contains(&at) {
                    x / 2.0
                } else {
                    *x
                }
            };
            Ok(i.right().iter().enumerate().map(half).collect())
        },
    },
    LAST_COPY,
    // The rows of the matrix for its columns.
    Mistake {
        name: "matrix-turned",
        wrong: |w, i| {
            let k = op(w, i)?.0.copies;
            let (rest, a) = i.right().split_at(2 * k);
            let turned = (0..k * k).map(|at| a[at % k * k + at / k]);
            Ok(rest.iter().copied().chain(turned).collect())
        },
    },
    Mistake {
        name: "balanced-once",
        wrong: |w, i| {
            made(w, i, |of| Wrong {
                rounds: Some(1),
                ..of
            })
        },
    },
    NEXT_ROW,
];

/// What a kernel that makes the weights behind the last layer has to refuse.
pub const LAST_REQUIRED: &[Required] = &[
    ("mean-square-left-out", ALWAYS),
    ("offsets-left-out", ALWAYS),
    ("last-copy-left-out", COPIES),
    ("next-rows-copies", ITEMS),
];

/// The wrong function of each.
pub const LAST: &[Mistake] = &[ROOT, OFFSETS, LAST_COPY, NEXT_ROW];

const ROOT: Mistake = Mistake {
    name: "mean-square-left-out",
    wrong: |w, i| {
        made(w, i, |of| Wrong {
            root: |_, _| 1.0,
            ..of
        })
    },
};
const OFFSETS: Mistake = Mistake {
    name: "offsets-left-out",
    wrong: |w, i| made(w, i, |of| Wrong { offset: 0.0, ..of }),
};
const LAST_COPY: Mistake = Mistake {
    name: "last-copy-left-out",
    wrong: |w, i| {
        made(w, i, |of| Wrong {
            takes: of.takes - 1,
            ..of
        })
    },
};
const NEXT_ROW: Mistake = Mistake {
    name: "next-rows-copies",
    wrong: |w, i| {
        let (op, _) = op(w, i)?;
        Ok(Wrong::right(&op).of(&op, &op.parts(i.next()?)?))
    },
};

/// **The weights as a wrong kernel makes them.**
struct Wrong {
    /// The root of the copies' mean square.
    root: fn(&MixingOp, &[f64]) -> f64,
    /// Which scale row `i` of the projection has.
    scale: fn(&MixingOp, usize) -> usize,
    /// How many times the offsets are added.
    offset: f64,
    /// Of how many copies the projection is.
    takes: usize,
    /// How often the matrix is balanced.
    rounds: Option<usize>,
}

impl Wrong {
    /// No mistake yet.
    fn right(op: &MixingOp) -> Wrong {
        Wrong {
            root: MixingOp::root,
            scale: MixingOp::scale_of,
            offset: 1.0,
            takes: op.copies,
            rounds: op.rounds,
        }
    }

    fn of(&self, op: &MixingOp, parts: &Parts<'_>) -> Vec<f64> {
        let (x, taken) = (parts.x.values, self.takes * op.width);
        let root = (self.root)(op, x);
        let level = |(i, row): (usize, &[f64])| {
            dot(&row[..taken], &x[..taken]) / root * parts.scale[(self.scale)(op, i)]
                + self.offset * parts.base[i]
        };
        let z: Vec<f64> = parts
            .f
            .chunks_exact(x.len())
            .enumerate()
            .map(level)
            .collect();
        MixingOp {
            rounds: self.rounds,
            ..*op
        }
        .of_levels(&z)
    }
}

/// The operator with its words, and the asked item's operands.
fn op<'a>(w: &[u64], i: &Items<'a>) -> Result<(MixingOp, Parts<'a>), String> {
    let ids = ["coral/hyper-last", "coral/hyper-weights"];
    let (op, _) =
        MixingOp::of_words(ids[usize::from(w.len() == 8)], w).ok_or("no such operator")??;
    let parts = op.parts(i.own())?;
    Ok((op, parts))
}

/// The asked item's weights with one mistake.
fn made(w: &[u64], i: &Items<'_>, wrong: impl Fn(Wrong) -> Wrong) -> Result<Vec<f64>, String> {
    let (op, parts) = op(w, i)?;
    Ok(wrong(Wrong::right(&op)).of(&op, &parts))
}
