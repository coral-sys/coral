//! **The mistakes of DeepSeek-V4's router and its cut gate**: another ranking or another rank, a
//! weight by another function of the logit, and a gate that is cut otherwise.
use super::{tensor, Items, Mistake};
use crate::oracle::experts::ranked;
use crate::oracle::routed::{cut, ranking, taken};
use crate::oracle::{dense, Members};
use crate::policy::mistakes::{Required, When, ALWAYS, ITEMS};
use coral_operator_values::math::root_softplus;

/// What a kernel that chooses has to refuse.
pub const CHOICE_REQUIRED: &[Required] = &[
    ("bias-left-out", ALWAYS),
    // Of all experts there is no other choice.
    ("one-rank-late", &[When::Over(0, 1)]),
    ("least-likely-first", &[When::Over(0, 1)]),
    ("next-rows-scores", &[When::Over(0, 1), When::Items]),
];

/// The wrong function of each.
pub const CHOICE: &[Mistake] = &[
    Mistake {
        name: "bias-left-out",
        wrong: |w, i| {
            let (_, chosen) = sizes(w);
            Ok(ranked(&root_softplus(tensor(i.own(), 0)?), chosen)?.values)
        },
    },
    Mistake {
        name: "one-rank-late",
        wrong: |w, i| ranks(w, i.own(), |all, k| all[1..=k].to_vec()),
    },
    Mistake {
        name: "least-likely-first",
        wrong: |w, i| {
            ranks(w, i.own(), |all, k| {
                let mut last = all[all.len() - k..].to_vec();
                last.reverse();
                last
            })
        },
    },
    Mistake {
        name: "next-rows-scores",
        wrong: |w, i| ranks(w, i.next()?, |all, k| all[..k].to_vec()),
    },
];

/// What a kernel that weighs has to refuse.
pub const WEIGHTS_REQUIRED: &[Required] = &[
    ("softplus-without-its-root", ALWAYS),
    ("softmax-for-the-scores", ALWAYS),
    ("next-experts-weight", &[When::Above(1, 1)]),
    ("sum-of-all-experts", &[When::Over(0, 1)]),
    ("factor-left-out", &[When::Differ(2, 3)]),
    ("next-rows-logits", ITEMS),
];

/// The wrong function of each.
pub const WEIGHTS: &[Mistake] = &[
    Mistake {
        name: "softplus-without-its-root",
        wrong: |w, i| weighed(w, i.own(), |s| s * s),
    },
    Mistake {
        name: "softmax-for-the-scores",
        // `exp(x)` is `exp(s^2) - 1` of the score `s`.
        wrong: |w, i| {
            let (experts, chosen) = sizes(w);
            let largest = taken(i.own(), experts, chosen)?
                .into_iter()
                .fold(0.0f64, f64::max)
                .powi(2);
            let own = taken(i.own(), experts, chosen)?;
            let shares: Vec<f64> = own
                .iter()
                .map(|s| (s * s - largest).exp() - (-largest).exp())
                .collect();
            Ok(over_their_sum(w, &shares))
        },
    },
    Mistake {
        name: "next-experts-weight",
        wrong: |w, i| {
            let mut all = weighed(w, i.own(), |s| s)?;
            all.rotate_left(1);
            Ok(all)
        },
    },
    Mistake {
        name: "sum-of-all-experts",
        wrong: |w, i| {
            let (experts, chosen) = sizes(w);
            let sum: f64 = root_softplus(tensor(i.own(), 0)?).iter().sum();
            let own = taken(i.own(), experts, chosen)?;
            Ok(own.iter().map(|s| factor(w) * s / sum).collect())
        },
    },
    Mistake {
        name: "factor-left-out",
        wrong: |w, i| {
            Ok(weighed(w, i.own(), |s| s)?
                .iter()
                .map(|x| x / factor(w))
                .collect())
        },
    },
    Mistake {
        name: "next-rows-logits",
        wrong: |w, i| weighed(w, &[i.next()?[0].clone(), i.own()[1].clone()], |s| s),
    },
];

/// What the cut gate's kernel has to refuse.
pub const CUT_REQUIRED: &[Required] = &[
    ("gate-and-value-exchanged", ALWAYS),
    ("gate-not-cut", ALWAYS),
    ("value-not-cut", ALWAYS),
    ("value-cut-above-alone", ALWAYS),
    ("gate-cut-below-too", ALWAYS),
    ("relu", ALWAYS),
    ("next-rows-gate", ITEMS),
];

/// The wrong function of each.
pub const CUT: &[Mistake] = &[
    Mistake {
        name: "gate-and-value-exchanged",
        wrong: |w, i| gated(w, i, |x, u, l| cut(u, x, l)),
    },
    Mistake {
        name: "gate-not-cut",
        wrong: |w, i| gated(w, i, |x, u, l| (x.to_vec(), cut(x, u, l).1)),
    },
    Mistake {
        name: "value-not-cut",
        wrong: |w, i| gated(w, i, |x, u, l| (cut(x, u, l).0, u.to_vec())),
    },
    Mistake {
        name: "value-cut-above-alone",
        wrong: |w, i| gated(w, i, |x, u, l| (cut(x, u, l).0, cut(u, x, l).0)),
    },
    Mistake {
        name: "gate-cut-below-too",
        wrong: |w, i| gated(w, i, |x, u, l| (cut(u, x, l).1, cut(x, u, l).1)),
    },
    Mistake {
        name: "relu",
        wrong: |w, i| {
            let (gate, up) = cut(tensor(i.own(), 0)?, tensor(i.own(), 1)?, limit(w));
            Ok(gate.iter().zip(up).map(|(g, u)| g.max(0.0) * u).collect())
        },
    },
    Mistake {
        name: "next-rows-gate",
        wrong: |w, i| {
            let (gate, up) = cut(tensor(i.next()?, 0)?, tensor(i.own(), 1)?, limit(w));
            Ok(dense::silu_mul(&gate, &up)?.values)
        },
    },
];

/// The experts in all and those taken.
fn sizes(w: &[u64]) -> (usize, usize) {
    (w[0] as usize, w[1] as usize)
}

/// The weights' factor.
fn factor(w: &[u64]) -> f64 {
    w[2] as f64 / w[3] as f64
}

/// Where gate and value are cut.
fn limit(w: &[u64]) -> f64 {
    w[1] as f64 / w[2] as f64
}

/// The experts of `row` that `of` takes from all by rank, for so many to take.
fn ranks(
    w: &[u64],
    row: &[Members<'_>],
    of: fn(&[f64], usize) -> Vec<f64>,
) -> Result<Vec<f64>, String> {
    let (experts, chosen) = sizes(w);
    if chosen == experts {
        return Err("every expert is taken".into());
    }
    Ok(of(
        &ranked(&ranking(row, experts)?, experts)?.values,
        chosen,
    ))
}

/// `shares` over their sum, times the factor.
fn over_their_sum(w: &[u64], shares: &[f64]) -> Vec<f64> {
    let sum: f64 = shares.iter().sum();
    shares.iter().map(|s| factor(w) * s / sum).collect()
}

/// The weights of `row` from `of` each score.
fn weighed(w: &[u64], row: &[Members<'_>], of: fn(f64) -> f64) -> Result<Vec<f64>, String> {
    let (experts, chosen) = sizes(w);
    let shares: Vec<f64> = taken(row, experts, chosen)?.into_iter().map(of).collect();
    Ok(over_their_sum(w, &shares))
}

/// Gate and value as a kernel cuts them, from both and the limit.
type Cut = fn(&[f64], &[f64], f64) -> (Vec<f64>, Vec<f64>);

/// Gate and value as `of` makes them from the row's own and the limit, gated.
fn gated(w: &[u64], i: &Items<'_>, of: Cut) -> Result<Vec<f64>, String> {
    let (gate, up) = of(tensor(i.own(), 0)?, tensor(i.own(), 1)?, limit(w));
    Ok(dense::silu_mul(&gate, &up)?.values)
}
