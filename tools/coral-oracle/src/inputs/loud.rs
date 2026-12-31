//! **Rows in which few experts have all of the weight**, beside the loads of [`super::packed`],
//! whose rows have so many alike that one wrong expert may pass: over FP8's codes a whole wrong one
//! of eight does in every second row, and one of two in none.
//!
//! - **each**, in a step of any size: a row for every [`WEIGHED`] experts of the unit, so that a
//!   kernel which is wrong for a certain expert number shows, whichever number it is;
//! - **crowd-loud** and **spread-loud**: those two loads once for each [`WEIGHED`] places of a row,
//!   with the experts there weighed. So every pair of a judged row is weighed once;
//! - **ladder-loud**: the numbers of pairs of `ladder`, laid otherwise. An expert that has one pair
//!   more than a power of two is weighed in all of its rows: its last block has one row, whatever a
//!   block's size is, and nobody knows which. The others are weighed in the places that are left,
//!   and some of them get none: a larger last block shows in `ladder`, by one row of two;
//! - **ladder-end**: the same pairs. The last rows of the step have every expert, so they have a
//!   pair of each last block, whatever its size, if the kernel keeps the rows' order. These alone
//!   are judged, once for each [`WEIGHED`] places.
//!
//! In a row the others have the weight 0, and a kernel could leave such pairs out and pack other
//! blocks. The loads of [`super::packed`] ask how it packs, and the rows here that are not judged
//! have all alike too.
use super::{counts, numbered, Load, Rows, MANY};

/// How many experts of a row are weighed.
const WEIGHED: usize = 2;
/// The fewest rows of a block. A larger one has a power of two of them, or its last block is no
/// fuller by that.
const LEAST: usize = 16;

/// Whether an expert with `n` pairs has one in its last block, for blocks of any power of two from
/// [`LEAST`] on that is less than `n`.
fn one_over(n: usize) -> bool {
    n > LEAST && (n - 1).is_power_of_two()
}

/// The weights of a row whose places `weighs` tells have all of the weight, each as much.
fn weights(chosen: usize, weighs: impl Fn(usize) -> bool) -> Vec<f64> {
    let n = (0..chosen).filter(|j| weighs(*j)).count().max(1);
    (0..chosen)
        .map(|j| if weighs(j) { 1.0 / n as f64 } else { 0.0 })
        .collect()
}

/// **A step's pairs, laid so that its last rows have every expert**: for each row its `chosen`
/// experts, by their places in `counts`, one row behind the other, and how many rows are the last
/// ones. No row has an expert twice, and those of [`one_over`] are laid first, so that a row has at
/// most two of them.
fn laid(counts: &[usize], items: usize, chosen: usize) -> (Vec<usize>, usize) {
    let mut order: Vec<usize> = (0..counts.len()).collect();
    order.sort_by_key(|k| (!one_over(counts[*k]), counts[*k]));
    // So many last rows that each expert has a pair there, and that the rows before them hold what
    // is left of the largest.
    let least = |last: usize| {
        counts
            .iter()
            .map(move |n| n.saturating_sub(items - last).max(1))
    };
    let last = (1..=items)
        .find(|last| least(*last).sum::<usize>() <= last * chosen)
        .unwrap_or(items);
    let mut there: Vec<usize> = least(last).collect();
    let mut free = last * chosen - there.iter().sum::<usize>();
    let mut large = order.clone();
    large.sort_by_key(|k| std::cmp::Reverse(counts[*k]));
    while free > 0 {
        for k in &large {
            if free > 0 && there[*k] < last.min(counts[*k]) {
                there[*k] += 1;
                free -= 1;
            }
        }
    }
    // An expert's pairs lie in rows one behind the other, and the next one's go on there.
    let mut of = vec![0; items * chosen];
    let mut lay = |from: usize, rows: usize, pairs: &dyn Fn(usize) -> usize| {
        let all = order
            .iter()
            .flat_map(|k| std::iter::repeat_n(*k, pairs(*k)));
        all.enumerate()
            .for_each(|(p, k)| of[(from + p % rows) * chosen + p / rows] = k);
    };
    if last < items {
        lay(0, items - last, &|k| counts[k] - there[k]);
    }
    lay(items - last, last, &|k| there[k]);
    (of, last)
}

/// **Which pairs of `of` are weighed**, [`WEIGHED`] in a row: all of the experts of [`one_over`],
/// and of the others each a free one in turn while it has any, here and there among its own, until
/// every row has so many.
fn weighed(of: &[usize], counts: &[usize], chosen: usize) -> Vec<bool> {
    let (mut out, mut left) = (vec![false; of.len()], vec![WEIGHED; of.len() / chosen]);
    let mut others = vec![vec![]; counts.len()];
    for (p, k) in of.iter().enumerate() {
        if one_over(counts[*k]) && left[p / chosen] > 0 {
            (out[p], left[p / chosen]) = (true, left[p / chosen] - 1);
        } else {
            others[*k].push(p);
        }
    }
    let mut order: Vec<usize> = (0..counts.len()).collect();
    order.sort_by_key(|k| counts[*k]);
    let mut round = 0;
    while left.iter().any(|n| *n > 0) {
        for k in &order {
            others[*k].retain(|p| !out[*p] && left[p / chosen] > 0);
            let n = others[*k].len();
            if n > 0 {
                let p = others[*k][(round * n * 5 / 8 + n / 2) % n];
                (out[p], left[p / chosen]) = (true, left[p / chosen] - 1);
            }
        }
        round += 1;
    }
    out
}

/// The loads for a step of `items` items; `packed` are those of [`super::packed`].
///
/// # Errors
/// A row that no number of 16 bits holds.
pub(super) fn loads(rows: &Rows, packed: &[Load], items: usize) -> Result<Vec<Load>, String> {
    let (experts, chosen) = (rows.s.experts, rows.s.chosen);
    let n = WEIGHED.min(chosen);
    let open = rows.open(n)?;
    let each = |t: usize| {
        let ids = (0..chosen).map(|j| (n * t + j) % experts).collect();
        rows.row(("each", t), ids, weights(chosen, |j| j < n), open)
    };
    let mut all = vec![Load {
        rows: (0..experts.div_ceil(n))
            .map(each)
            .collect::<Result<_, _>>()?,
        beside: vec![],
    }];
    if packed.is_empty() || chosen <= WEIGHED {
        return Ok(all);
    }
    let turns = || {
        (0..chosen)
            .step_by(WEIGHED)
            .map(|from| move |j: usize| (from..from + WEIGHED).contains(&j))
    };
    for (name, load) in ["crowd-loud", "spread-loud"].into_iter().zip(packed) {
        for turn in turns() {
            let row = |(t, r): (usize, &super::RoutedCase)| {
                rows.row((name, t), r.ids.clone(), weights(chosen, turn), open)
            };
            let rows = load
                .rows
                .iter()
                .enumerate()
                .map(row)
                .collect::<Result<_, _>>()?;
            all.push(Load {
                rows,
                beside: load.beside.clone(),
            });
        }
    }
    if items < MANY {
        return Ok(all);
    }
    let counts = counts(rows.s, items);
    let (of, last) = laid(&counts, items, chosen);
    let loud = weighed(&of, &counts, chosen);
    let ids = |t: usize| {
        let own: Vec<usize> = of[t * chosen..][..chosen]
            .iter()
            .map(|k| numbered(*k, counts.len(), experts))
            .collect();
        rows.turned(&own, t)
    };
    let row = |t: usize| {
        let weighs = |j: usize| loud[t * chosen + (j + t) % chosen];
        rows.row(("ladder-loud", t), ids(t), weights(chosen, weighs), open)
    };
    all.push(Load {
        rows: (0..items).map(row).collect::<Result<_, _>>()?,
        beside: vec![],
    });
    let alike = rows.open(chosen)?;
    let before = |t: usize| rows.row(("ladder-end", t), ids(t), rows.alike(), alike);
    let beside = (0..items - last)
        .map(before)
        .collect::<Result<Vec<_>, _>>()?;
    for turn in turns() {
        let row = |t: usize| rows.row(("ladder-end", t), ids(t), weights(chosen, turn), open);
        let rows = (items - last..items).map(row).collect::<Result<_, _>>()?;
        all.push(Load {
            rows,
            beside: beside.clone(),
        });
    }
    Ok(all)
}

#[cfg(test)]
#[path = "loud_tests.rs"]
mod tests;
