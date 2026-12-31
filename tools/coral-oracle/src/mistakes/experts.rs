//! **The plain mistakes of the experts' operators**: which experts a row takes
//! (`coral/expert-choice`), their weights (`coral/expert-weights`), a row times the matrix of each
//! (`coral/expert-product`), and each result times its weight, added (`coral/expert-sum`).
use super::product::dot;
use super::{tensor, Items, Mistake};
use crate::oracle::experts::{self, PickProduct};
use crate::oracle::{Members, Op};

/// The choice's list.
pub const CHOICE: &[Mistake] = &[
    Mistake {
        name: "one-rank-late",
        wrong: |w, i| ranked(w, i.own(), |n, k| (0..k).map(|j| (j + 1) % n).collect()),
    },
    Mistake {
        name: "least-likely-first",
        wrong: |w, i| ranked(w, i.own(), |n, k| (0..k).map(|j| n - 1 - j).collect()),
    },
    Mistake {
        name: "next-rows-scores",
        wrong: |w, i| ranked(w, i.next()?, |_, k| (0..k).collect()),
    },
];

/// The weights' list.
pub const WEIGHTS: &[Mistake] = &[
    Mistake {
        name: "logits-for-the-shares",
        wrong: |_, i| {
            let (logits, ids) = (tensor(i.own(), 0)?, tensor(i.own(), 1)?);
            let of = |id: &f64| {
                logits
                    .get(*id as usize)
                    .copied()
                    .ok_or_else(|| format!("{id} is no expert"))
            };
            ids.iter().map(of).collect()
        },
    },
    Mistake {
        name: "next-experts-weight",
        wrong: |w, i| {
            let mut all = weights(w, i, w[3] == 1, (w[4], w[5]))?;
            all.rotate_left(1);
            Ok(all)
        },
    },
    Mistake {
        name: "not-normalized",
        wrong: |w, i| weights(w, i, false, (w[4], w[5])),
    },
    Mistake {
        name: "factor-left-out",
        wrong: |w, i| weights(w, i, w[3] == 1, (1, 1)),
    },
];

/// The experts of `row` at the ranks that `ranks` says for the number of experts and of those a row
/// takes; the best has rank 0.
fn ranked(
    words: &[u64],
    row: &[Members<'_>],
    ranks: fn(usize, usize) -> Vec<usize>,
) -> Result<Vec<f64>, String> {
    let logits = tensor(row, 0)?;
    let order = experts::best(logits, logits.len())?.values;
    let taken = usize::try_from(words[1])
        .ok()
        .filter(|k| *k <= order.len())
        .ok_or("more experts than there are")?;
    Ok(ranks(order.len(), taken)
        .into_iter()
        .map(|r| order[r])
        .collect())
}

/// The weights of the item's own experts, normalized or not, times `factor`.
fn weights(
    words: &[u64],
    items: &Items<'_>,
    normalized: bool,
    factor: (u64, u64),
) -> Result<Vec<f64>, String> {
    if words.len() != 7 {
        return Err("not the words of the experts' weights".into());
    }
    Ok(experts::weights(
        tensor(items.own(), 0)?,
        tensor(items.own(), 1)?,
        normalized,
        factor,
    )?
    .values)
}

/// The product's list.
pub const PRODUCT: &[Mistake] = &[
    Mistake {
        name: "next-experts-matrix",
        wrong: |w, i| product(w, i.own(), i.own(), Wrong::Matrix),
    },
    Mistake {
        name: "last-term-left-out",
        wrong: |w, i| product(w, i.own(), i.own(), Wrong::Term),
    },
    Mistake {
        name: "next-rows-input",
        wrong: |w, i| product(w, i.next()?, i.own(), Wrong::Nothing),
    },
];

/// The sum's list.
pub const SUM: &[Mistake] = &[
    Mistake {
        name: "weights-left-out",
        wrong: |_, i| sum(i, |_, _| 1.0, 0),
    },
    Mistake {
        name: "last-expert-left-out",
        wrong: |_, i| sum(i, |w, j| w[j], 1),
    },
    Mistake {
        name: "next-experts-weight",
        wrong: |_, i| sum(i, |w, j| w[(j + 1) % w.len()], 0),
    },
];

/// What a wrong product does beside reading another row.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Wrong {
    Nothing,
    /// The matrix of the expert after the one that the row takes, after the last of them the first.
    Matrix,
    /// The last inner element is not added.
    Term,
}

/// The product of `row`'s first operand with the matrices of the experts that `own` takes, with
/// `wrong`. An expert whose matrix is not among the operands gives zeros, as the operator says.
fn product(
    words: &[u64],
    row: &[Members<'_>],
    own: &[Members<'_>],
    wrong: Wrong,
) -> Result<Vec<f64>, String> {
    let (
        Op::ExpertProduct {
            words:
                PickProduct {
                    experts: _,
                    inner,
                    out,
                    own: each,
                    from,
                },
            ..
        },
        _,
    ) = Op::from_attributes("coral/expert-product", words)?
    else {
        return Err("not a product of experts".into());
    };
    let (x, ids) = (tensor(row, 0)?, tensor(own, 1)?);
    let parts = (2..own.len())
        .map(|p| tensor(own, p))
        .collect::<Result<Vec<_>, _>>()?;
    let one = inner * out;
    let matrices: Vec<&[f64]> = parts.iter().flat_map(|p| p.chunks_exact(one)).collect();
    if x.len() != inner * if each { ids.len() } else { 1 } || matrices.is_empty() {
        return Err(format!(
            "{} elements and {} matrices for words {words:?}",
            x.len(),
            matrices.len()
        ));
    }
    let mut y = Vec::with_capacity(ids.len() * out);
    for (j, id) in ids.iter().enumerate() {
        let x = &x[if each { j * inner } else { 0 }..][..inner];
        let of = (*id as usize)
            .checked_sub(from)
            .filter(|at| *at < matrices.len());
        let Some(at) = of else {
            y.extend(std::iter::repeat_n(0.0, out));
            continue;
        };
        let matrix = matrices[if wrong == Wrong::Matrix {
            (at + 1) % matrices.len()
        } else {
            at
        }];
        let terms = if wrong == Wrong::Term {
            inner - 1
        } else {
            inner
        };
        y.extend(
            matrix
                .chunks_exact(inner)
                .map(|w| dot(&x[..terms], &w[..terms])),
        );
    }
    Ok(y)
}

/// The results of the row's experts but the last `less`, each times what `weight` says of the
/// weights and its place, added.
fn sum(
    items: &Items<'_>,
    weight: fn(&[f64], usize) -> f64,
    less: usize,
) -> Result<Vec<f64>, String> {
    let (weights, results) = (tensor(items.own(), 0)?, tensor(items.own(), 1)?);
    if weights.is_empty() || !results.len().is_multiple_of(weights.len()) {
        return Err(format!(
            "{} results for {} weights",
            results.len(),
            weights.len()
        ));
    }
    let mut y = vec![0.0; results.len() / weights.len()];
    let width = y.len().max(1);
    for (j, row) in results
        .chunks_exact(width)
        .enumerate()
        .take(weights.len() - less)
    {
        let w = weight(weights, j);
        y.iter_mut().zip(row).for_each(|(y, x)| *y += w * x);
    }
    Ok(y)
}

#[cfg(test)]
#[path = "experts_tests.rs"]
mod tests;
