//! **Rows for an entry of a block of tokens** (`coral/block-entry`) **and for its two lookups.** An
//! entry follows its operator's meaning, never a kernel: how many steps it has is the item's own,
//! so there are rows for the longest one and for the shortest.
use super::windows::number;
use super::{size, InputCase, PortNumbers, Set, Unit, LARGE};
use crate::oracle::entries::EntryBlocks;

/// The made numbers of this file.
const SEED: u64 = 61;
/// How far the gate of the one step that a number looks at lies above the others: these have a
/// thousandth of the weight together, in a block of 128.
const ABOVE: f64 = 12.0;
/// The most places of a block that are asked one by one.
const PLACES: usize = 256;

/// What the rows of gates near each other show, with a block before and without.
const NEAR: [&[&str]; 2] = [
    &[
        "gates-left-out",
        "weights-of-the-first-number",
        "weights-not-divided",
        "next-rows-values",
    ],
    &[
        "gates-left-out",
        "weights-of-the-first-number",
        "weights-not-divided",
        "halves-exchanged",
        "block-before-left-out",
        "next-rows-values",
    ],
];
/// What those show in which each number looks at one step alone.
const LOOKED_AT: [&[&str]; 2] = [
    &[
        "gates-left-out",
        "weights-of-the-first-number",
        "first-step-left-out",
        "last-step-left-out",
        "next-rows-values",
    ],
    &[
        "gates-left-out",
        "weights-of-the-first-number",
        "first-step-left-out",
        "last-step-left-out",
        "halves-exchanged",
        "next-rows-values",
    ],
];

/// **The rows of an entry**, for the item with the most steps and for the one with the fewest. In
/// the first all steps have a part, by gates near each other. In the second each number has nearly
/// all its weight on one step, another one from number to number, so each step that is read shows,
/// in each block of a kept row by its own numbers. In the third the gates lie as far apart as the
/// rule counts with. The last has the largest numbers.
///
/// # Errors
/// Words that are not the operator's, and an entry whose steps no item has.
pub fn block_mean(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    let of = EntryBlocks {
        block: size(words, 0)?,
        before: size(words, 1)?,
        width: size(words, 2)?,
    };
    let counts = || {
        (0..unit.items())
            .map(|item| unit.members(0, item).min(of.window()))
            .filter(|n| *n > 0)
    };
    let (Some(most), Some(least)) = (counts().max(), counts().min()) else {
        return Err("no item has a step to make an entry of".into());
    };
    let mut cases = rows(&of, most);
    if least < most {
        cases.extend(rows(&of, least));
    }
    Ok(vec![Set::of(cases)])
}

/// The rows for an item of `n` steps.
fn rows(of: &EntryBlocks, n: usize) -> Vec<InputCase> {
    let first = of.window() - n;
    let made = |one: &dyn Fn(usize, usize) -> f64| {
        PortNumbers::Of(
            (0..n * of.row())
                .map(|i| one(i / of.row(), i % of.row()))
                .collect(),
        )
    };
    let any = |what: u64, m: usize, c: usize| number(&[SEED, what, n as u64, m as u64, c as u64]);
    let value = |what: u64, m: usize, c: usize| {
        let x = any(what, m, c);
        x.signum() * (0.5 + x.abs())
    };
    // The step that number `c` of a kept row looks at: in the block that the step does not stand in
    // another one.
    let looks = |m: usize, c: usize| {
        let own = (first + m) / of.block == c / of.width;
        (c % of.width + usize::from(!own)) % n == m
    };
    let case = |name: &str, shows: [&'static [&'static str]; 2], values, gates| {
        InputCase::one(
            format!("{name}-of-{n}-steps"),
            shows[of.before.min(1)],
            vec![values, gates],
        )
    };
    vec![
        case(
            "near-gates",
            NEAR,
            made(&|m, c| value(1, m, c)),
            made(&|m, c| 1.5 * any(2, m, c)),
        ),
        case(
            "one-step-a-number",
            LOOKED_AT,
            made(&|m, c| value(3, m, c)),
            made(&|m, c| if looks(m, c) { ABOVE } else { any(4, m, c) }),
        ),
        case(
            "far-gates",
            [&[], &[]],
            made(&|m, c| value(5, m, c)),
            made(&|m, c| 32.0 * any(6, m, c)),
        ),
        case(
            "large",
            NEAR,
            made(&|m, c| LARGE * value(7, m, c)),
            made(&|m, c| 100.0 + 1.5 * any(8, m, c)),
        ),
    ]
}

/// The rows of a lookup by the position's place in its block: each place, of a block further on
/// each time, as far as the unit's positions go. Of a block of more than 256 places these are the
/// first and the last ones.
///
/// # Errors
/// Words that are not the operator's.
pub fn in_block(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    let block = size(words, 0)?;
    let blocks = unit
        .largest(0)
        .map_or(usize::MAX, |most| {
            usize::try_from(most).unwrap_or(usize::MAX)
        })
        .saturating_add(1)
        / block;
    let places =
        (0..block).filter(|at| block <= PLACES || *at < PLACES / 2 || block - at <= PLACES / 2);
    let row = |at: usize| {
        // The first block shows what a kernel does that leaves the place as it is.
        let further = if blocks < 2 {
            0
        } else {
            1 + at % (blocks - 1).min(1000)
        };
        let shows: &[&str] = match (further, block) {
            (_, 1) => &["next-items-row"],
            (0, _) => &["next-place", "next-items-row"],
            _ if at + 1 == block => &["next-place", "next-items-row"],
            _ => &[
                "next-place",
                "place-not-counted-in-its-block",
                "next-items-row",
            ],
        };
        position(format!("place-{at}"), shows, further * block + at)
    };
    let mut cases: Vec<InputCase> = places.map(row).collect();
    if let Some(first) = cases.first_mut().filter(|_| block > 1) {
        first.shows = &[
            "next-place",
            "place-counted-from-the-blocks-end",
            "next-items-row",
        ];
    }
    Ok(vec![Set::of(cases)])
}

/// The rows of a lookup so many places back: the position whose row is the first of the table, the
/// last one that the unit has or the table, and two between. Each is the last one of a block of as
/// many places as the lookup goes back, and one.
///
/// # Errors
/// Words that are not the operator's, and a unit without a position that reads a row by the
/// operator's words alone.
pub fn back(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    let (rows, back) = (size(words, 0)?, size(words, 2)?);
    let end = rows - 1 + back;
    let most = unit.largest(0).map_or(end, |most| {
        usize::try_from(most).unwrap_or(usize::MAX).min(end)
    });
    let block = back + 1;
    // The last position of the block `k`.
    let last = |k: usize| k * block + back;
    let blocks = (most + 1) / block;
    if blocks == 0 {
        return Err(format!(
            "no position up to {most} has a row {back} places before it"
        ));
    }
    let shows: &[&str] = if back > 0 {
        &["next-table-row", "positions-own-row", "next-items-row"]
    } else {
        &["next-table-row", "next-items-row"]
    };
    let mut at: Vec<usize> = [0, blocks - 1, blocks / 2, 1000]
        .into_iter()
        .filter(|k| *k < blocks)
        .map(last)
        .collect();
    let mut seen = std::collections::BTreeSet::new();
    at.retain(|p| seen.insert(*p));
    let cases = at
        .into_iter()
        .map(|p| position(format!("position-{p}"), shows, p));
    Ok(vec![Set::of(cases.collect())])
}

/// A row that names a position alone.
fn position(name: String, shows: &'static [&'static str], at: usize) -> InputCase {
    InputCase::one(
        name,
        shows,
        vec![PortNumbers::Of(vec![at as f64]), PortNumbers::Held],
    )
}

#[cfg(test)]
#[path = "entries_tests.rs"]
mod tests;
