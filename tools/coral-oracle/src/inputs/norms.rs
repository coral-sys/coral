//! **Inputs of a norm of a row** by the root of its mean square and an epsilon, times a weight
//! (`coral/rms-norm`, `coral/rms-norm-plus-one`).
//!
//! At the size of ordinary numbers a lost epsilon moves nothing that a format of 16 bits holds, so
//! one row is as small as the epsilon's root. A row whose mean is 0 hides a mean that was taken
//! off. And eight numbers, which one lane of a kernel sums, are half a percent of a wide row's sum,
//! as much as the limit: so the last rows have a few large numbers each, and between them one in
//! every run of eight.
//!
//! In all these the weight is the checkpoint's own. The operator takes a larger one, up to a limit
//! that it states, so a second set has a weight of that size: a kernel that keeps a product with it
//! in fewer bits than it has overflows there.
use super::{plain, size, PortNumbers, InputCase, Set, Unit, LARGE};
use coral_op_dense::norm::RMS_NORM_WEIGHT;
use coral_op_dense::norm_plus_one::RMS_NORM_PLUS_ONE_WEIGHT;
use coral_graph_ir::plugin::op::PortBound;

/// The numbers that one lane of a kernel sums.
const LANE: usize = 8;

/// The large numbers of a row. Without one of them a row of 8 is 6 % larger; the limit is about 1
/// %.
///
/// Not over all weights is that enough: where one weight is a thousand times the others, as in the
/// norm behind attention in Gemma 3's layers 1, 3, 4 and 5, its number alone sets the row's limit,
/// and a large number at a place with a small weight shows nothing. Over layer 5's weights a kernel
/// may leave out any of 96 of the 672 runs of eight unseen. A run of the checks asks a contract at
/// the first place that has it, in layer 0, where each of them shows.
const HEAVY: usize = 8;

/// The rows of a norm (`coral/rms-norm`).
///
/// # Errors
/// Words that are not a norm's.
pub fn norm(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    Ok(vec![
        own_weight(words)?,
        largest_weight(words, RMS_NORM_WEIGHT)?,
    ])
}

/// The rows of a norm whose weight is one more than what stands there (`coral/rms-norm-plus-one`).
///
/// # Errors
/// Words that are not a norm's.
pub fn plus_one(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    Ok(vec![
        own_weight(words)?,
        largest_weight(words, RMS_NORM_PLUS_ONE_WEIGHT)?,
    ])
}

/// The rows of a norm without a weight (`coral/rms-scale`): those of the norm, by its one operand.
///
/// # Errors
/// Words that are not a norm's.
pub fn scale(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let mut set = own_weight(words)?;
    set.cases
        .iter_mut()
        .flat_map(|case| &mut case.items)
        .for_each(|ports| ports.truncate(1));
    Ok(vec![set])
}

/// **The set with the largest weight that the operator takes**, by the limit that it states:
/// numbers of either sign from that size down to half of it, one beside the other. Its rows are
/// ordinary numbers and the largest ones: before the root divides, a number and its weight come to
/// 2^61, far inside 32 bits. One number in 128, the first among them, is 8, several times the row's
/// root, and it stands where the weight is the largest: beside a weight of 2^15 no ordinary number
/// leaves 16 bits, since none is twice the root.
fn largest_weight(words: &[u64], limit: PortBound) -> Result<Set, String> {
    let PortBound::AtMost { exp, .. } = limit else {
        return Err("the operator states no limit of its weight".into());
    };
    let (rows, width) = (size(words, 0)?, size(words, 1)?);
    let one = |i: usize| {
        2f64.powi(exp as i32)
            * (1.0 - (i % 64) as f64 / 128.0)
            * if i % 3 == 1 { -1.0 } else { 1.0 }
    };
    let case = |at: usize, name: &str, by: f64| {
        let high = |i: usize, x: f64| {
            if (i % width).is_multiple_of(128) {
                8f64.copysign(x)
            } else {
                x
            }
        };
        let x = plain(at, 0, rows * width)
            .into_iter()
            .enumerate()
            .map(|(i, x)| high(i, x) * by)
            .collect();
        InputCase::one(name, &[], vec![PortNumbers::Of(x), PortNumbers::Held])
    };
    let cases = vec![
        case(0, "the-largest-weight", 1.0),
        case(5, "large-by-the-largest-weight", LARGE),
    ];
    Ok(Set {
        put: vec![(1, PortNumbers::Of((0..width).map(one).collect()))],
        ..Set::of(cases)
    })
}

/// The set over the weight that stands there.
///
/// # Errors
/// Words that are not a norm's.
pub(super) fn own_weight(words: &[u64]) -> Result<Set, String> {
    let (rows, width) = (size(words, 0)?, size(words, 1)?);
    let (&[_, _, num, den, ..], 1..) = (words, width) else {
        return Err(format!("not a norm's words: {words:?}"));
    };
    // A power of two keeps each number as it is.
    let small = 2f64.powf((num as f64 / den as f64).sqrt().log2().round());
    let case = |at: usize, name: String, shows, f: &dyn Fn(usize, f64) -> f64| {
        let x = plain(at, 0, rows * width)
            .into_iter()
            .enumerate()
            .map(|(i, x)| f(i % width, x))
            .collect();
        InputCase::one(name, shows, vec![PortNumbers::Of(x), PortNumbers::Held])
    };
    let ordinary = &[
        "sum-for-mean",
        "weight-left-out",
        "weight-without-one",
        "one-added-to-the-weight",
        "root-left-out",
    ];
    let of_epsilon = &[
        "no-epsilon",
        "epsilon-of-1e-6",
        "epsilon-of-1e-5",
        "epsilon-outside-the-root",
        "next-rows-mean",
    ];
    let mut all = vec![
        case(0, "plain".into(), ordinary, &|_, x| x),
        case(1, "as-small-as-the-epsilon".into(), of_epsilon, &|_, x| {
            x * small
        }),
        case(
            2,
            "all-above-zero".into(),
            &["mean-subtracted", "next-rows-mean"],
            &|_, x| x.abs(),
        ),
        case(3, "zeros".into(), &["no-epsilon"], &|_, _| 0.0),
        case(5, "large".into(), &["next-rows-mean"], &|_, x| x * LARGE),
        // The smallest is the least normal number of 16 bits, and each square is 0 in 32.
        case(
            4,
            "squares-below-every-number".into(),
            &["no-epsilon"],
            &|_, x| x * 2f64.powi(-119),
        ),
    ];
    let lanes = width.div_ceil(LANE);
    let turns = lanes.div_ceil(HEAVY);
    for turn in 0..turns {
        // The large one stands at another place in each run of eight, moved on after 32 runs, so
        // that a thread that takes every 128th number holds one. The last run may be shorter.
        let large = |i: usize, x: f64| {
            let lane = i / LANE;
            let place = (lane + lane / 32) % LANE.min(width - lane * LANE);
            if lane % turns == turn && i % LANE == place {
                // As large as each other, and of another size than the next row's.
                1.5 * 2f64.powi(turn as i32 % 4) * if x < 0.0 { -1.0 } else { 1.0 }
            } else {
                x / 64.0
            }
        };
        let last = (lanes - 1) % turns == turn;
        let shows: &[&str] = if last {
            &["last-eight-left-out-of-the-mean", "next-rows-mean"]
        } else {
            &["next-rows-mean"]
        };
        all.push(case(
            6 + turn,
            format!("a-large-number-in-some-runs-of-eight-{turn}"),
            shows,
            &large,
        ));
    }
    Ok(Set::of(all))
}

#[cfg(test)]
#[path = "norms_tests.rs"]
mod tests;
