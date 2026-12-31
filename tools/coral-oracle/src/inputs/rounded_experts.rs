//! **Rows for DeepSeek-V4's experts** (`coral/rounded-experts` and the one with a product beside
//! it). The matrices stay the checkpoint's: a row sets its own numbers, its choice, its shares and
//! the row beside.
//!
//! What a right kernel may be off by grows with what an expert gives, so in most rows one part
//! speaks alone:
//! - `every-choice`: gates of the size of a real row's, all choices with different shares;
//! - `loud`: gates far past the limit on both sides, where the cuts count;
//! - `first-choice-alone`, `last-choice-alone`: one share is 1 and the others 0;
//! - `absent-choice-alone`: the share of an expert whose matrices another GPU has, so that this one
//!   adds nothing;
//! - `faint`: a row so small that a larger least scale, of the first rounding or of the second,
//!   leaves it a digit or none;
//! - `shut`: one expert whose gates all lie where `silu` leaves a hundred-thousandth, below the
//!   limit's other side;
//! - `first-number-alone`, `last-number-alone`: one number of the row and zeros: among all 4,096 a
//!   lost one is nothing beside what a right kernel may be off by;
//! - `first-inner-alone`, `last-inner-alone`: the same of the numbers inside an expert: one gate is
//!   open and all others are shut;
//! - `beside-alone`: the product beside the experts, with no share for any of them. In the rows
//!   before, its row is zeros;
//! - `whole`: everything.
use super::experts::solved;
use super::{fp8, plain, InputCase, PortNumbers, Ports, Set, Unit};
use crate::oracle::rounded_experts::{of_words, ExpertsOp};

/// The sizes of the gates, as the root of their mean square: as a served row has them, and past the
/// limit.
const GATES: f64 = 1.5;
const LOUD: f64 = 16.0;
/// The gates of a shut expert.
const SHUT: f64 = -14.0;
/// The one open gate beside shut ones.
const OPEN: f64 = 6.0;
/// The largest number of the faint row. Over `2^-33` it is 8, and over `2^-22` two steps of the
/// format; what it gives inside an expert is far below `10^-10`.
const FAINT: f64 = 1.0 / (1u64 << 30) as f64;
/// The rows of a matrix that its size is taken from.
const LOOKED_AT: usize = 64;

fn root_of_mean(x: &[f64]) -> f64 {
    (x.iter().map(|x| x * x).sum::<f64>() / x.len() as f64).sqrt()
}

/// The choice of row `row`: experts that are here, all different, and where there are too few of
/// those the others.
fn chosen(op: &ExpertsOp, row: usize) -> Vec<usize> {
    let here = (0..op.count).map(|j| op.from + (row * op.chosen + j) % op.count);
    here.chain(absent(op)).take(op.chosen).collect()
}

/// The experts whose matrices are not here.
fn absent(op: &ExpertsOp) -> impl Iterator<Item = usize> + '_ {
    (0..op.experts).filter(|e| !(op.from..op.from + op.count).contains(e))
}

/// **The rows for the words `words`.**
///
/// # Errors
/// Words that are not the operator's, and matrices that are written anew in each step.
pub fn rows(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    let op = of_words(words)?;
    let [bytes, scales] = op.own_gates();
    let read = |port, count| {
        unit.weight(port, 0, count)
            .ok_or_else(|| format!("port {port} is no weight"))
    };
    let gates = op.gates(&read(3, bytes)?, &read(4, scales)?)?;
    let some: Vec<f64> = gates
        .chunks_exact(op.width)
        .step_by(op.inner.div_ceil(LOOKED_AT))
        .flatten()
        .copied()
        .collect();
    let size = root_of_mean(&some) * (op.width as f64).sqrt();
    if size == 0.0 {
        return Err("the first expert here has gates of zeros".into());
    }
    // A row whose gates are about `of` large.
    let sized = |row: usize, of: f64| -> Vec<f64> {
        let x = plain(row, 0, op.width);
        let by = of / (size * root_of_mean(&x));
        x.iter().map(|x| x * by).collect()
    };
    let all = (op.chosen * (op.chosen + 1) / 2) as f64;
    let shares: Vec<f64> = (0..op.chosen).map(|j| (j + 1) as f64 / all).collect();
    let alone = |at: usize| -> Vec<f64> {
        (0..op.chosen)
            .map(|j| if j == at { 1.0 } else { 0.0 })
            .collect()
    };
    let ports = |x: Vec<f64>, ids: Vec<usize>, shares: Vec<f64>, beside: Option<usize>| -> Ports {
        let ids = ids.into_iter().map(|e| e as f64).collect();
        let mut ports = vec![
            PortNumbers::Of(x),
            PortNumbers::Of(ids),
            PortNumbers::Of(shares),
        ];
        ports.extend(vec![PortNumbers::Held; 4]);
        if let Some(n) = op.shared {
            let row = beside.map_or(vec![0.0; n], |row| fp8::codes(row, n, op.group, 1.0 / 64.0));
            ports.extend([PortNumbers::Of(row), PortNumbers::Held]);
        }
        ports
    };
    let last = op.chosen - 1;
    let mut cases = vec![
        InputCase::one(
            "every-choice",
            &[
                "gate-and-up-exchanged",
                "next-experts-matrix",
                "next-rows-input",
                "share-of-the-next-choice",
                "weights-scale-of-the-next-block",
            ],
            ports(sized(0, GATES), chosen(&op, 0), shares.clone(), None),
        ),
        InputCase::one(
            "loud",
            &["gate-not-cut", "up-not-cut"],
            ports(sized(1, LOUD), chosen(&op, 1), shares.clone(), None),
        ),
        InputCase::one(
            "first-choice-alone",
            &["share-of-the-next-choice"],
            ports(sized(2, GATES), chosen(&op, 2), alone(0), None),
        ),
        // With one choice there is no other share, and the row before is this one.
        InputCase::one(
            "last-choice-alone",
            &["last-choice-left-out"],
            ports(sized(3, GATES), chosen(&op, 0), alone(last), None),
        ),
    ];
    if let Some(away) = absent(&op).last() {
        let mut ids = chosen(&op, 0);
        ids.retain(|e| *e != away);
        ids.insert(0, away);
        ids.truncate(op.chosen);
        cases.push(InputCase::one(
            "absent-choice-alone",
            &["absent-expert-counts-as-the-first"],
            ports(sized(4, GATES), ids, alone(0), None),
        ));
    }
    let faint = plain(5, 0, op.width).iter().map(|x| x * FAINT).collect();
    cases.push(InputCase::one(
        "faint",
        &[
            "least-scale-of-the-kept-rows",
            "inner-least-scale-of-the-input",
        ],
        ports(faint, chosen(&op, 0), shares.clone(), None),
    ));
    for (name, shows, at) in [
        (
            "first-number-alone",
            &["first-number-left-out"] as &'static [&'static str],
            0,
        ),
        ("last-number-alone", &["last-number-left-out"], op.width - 1),
    ] {
        // As large as makes ordinary gates of it alone.
        let mut x = vec![0.0; op.width];
        x[at] = GATES / root_of_mean(&some);
        cases.push(InputCase::one(
            name,
            shows,
            ports(x, chosen(&op, 0), alone(0), None),
        ));
    }
    for (name, shows, at) in [
        (
            "first-inner-alone",
            &["first-inner-number-left-out"] as &'static [&'static str],
            0,
        ),
        (
            "last-inner-alone",
            &["last-inner-number-left-out"],
            op.inner - 1,
        ),
    ] {
        let mut want = vec![SHUT; op.inner];
        want[at] = OPEN;
        cases.push(InputCase::one(
            name,
            shows,
            ports(solved(&gates, &want), chosen(&op, 0), alone(0), None),
        ));
    }
    let shut = solved(&gates, &vec![SHUT; op.inner]);
    cases.push(InputCase::one(
        "shut",
        &["gate-cut-below-too"],
        ports(shut, chosen(&op, 0), alone(0), None),
    ));
    if op.shared.is_some() {
        cases.push(InputCase::one(
            "beside-alone",
            &["product-beside-left-out"],
            ports(
                sized(6, GATES),
                chosen(&op, 0),
                vec![0.0; op.chosen],
                Some(0),
            ),
        ));
    }
    cases.push(InputCase::one(
        "whole",
        &[],
        ports(sized(7, GATES), chosen(&op, 3), shares, Some(1)),
    ));
    Ok(vec![Set::of(cases)])
}

#[cfg(test)]
#[path = "rounded_experts_tests.rs"]
mod tests;
