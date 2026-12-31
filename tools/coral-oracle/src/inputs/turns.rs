//! **Inputs of a turn by the row's position**: the cosines and sines of a position times each
//! frequency (`coral/turn-cos`, `coral/turn-sin`), and the turn of a head's numbers by them, two
//! neighbours a pair (`coral/rotate-pairs`, and back `coral/unrotate-pairs`) or a number and the
//! one half a head on (`coral/rotate`).
//!
//! At position 0 nothing turns, and a position below 65,536 says nothing of a kernel that keeps 16
//! bits of it. So the rows stand at 1, near the end of what the facts allow, and just past 16 bits
//! where they allow that.
use super::{large, plain, size, PortNumbers, InputCase, Set, Unit};
use crate::oracle::dense::Trig;

/// The first position past 16 bits, and some more: a kernel that drops the bits above turns by
/// 4,464.
const PAST_16_BITS: u64 = 70_000;

/// The base of the frequencies of the turns whose cosines and sines a row sets. Any will do: the
/// operator takes the cosines and sines as they are.
const BASE: f64 = 10_000.0;

/// The rows of the cosines or sines.
fn angles(
    words: &[u64],
    unit: &dyn Unit,
    shows: &'static [&'static str],
) -> Result<Vec<Set>, String> {
    let places = size(words, 0)?;
    let last = unit
        .largest(0)
        .ok_or("the plan's facts give no largest position")?;
    let first_of_last = last.saturating_sub(places as u64 - 1);
    let case = |name, shows, first: u64| {
        let of = (first..first + places as u64).map(|p| p as f64).collect();
        InputCase::one(name, shows, vec![PortNumbers::Of(of), PortNumbers::Held])
    };
    let mut cases = vec![
        case("first-position", &["next-position"], 0),
        case("second-position", shows, 1),
    ];
    if PAST_16_BITS < first_of_last {
        cases.push(case("past-16-bits", shows, PAST_16_BITS));
    }
    cases.push(case("last-position", shows, first_of_last));
    Ok(vec![Set::of(cases)])
}

/// The rows of the cosines.
///
/// # Errors
/// Words that are not the operator's, or facts without a largest position.
pub fn cosines(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    angles(
        words,
        unit,
        &[
            "sine-for-cosine",
            "next-position",
            "frequency-of-the-next-pair",
        ],
    )
}

/// The rows of the sines.
///
/// # Errors
/// Words that are not the operator's, or facts without a largest position.
pub fn sines(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    angles(
        words,
        unit,
        &[
            "cosine-for-sine",
            "next-position",
            "frequency-of-the-next-pair",
        ],
    )
}

/// The cosines or sines of `half` angles at a position.
fn turned(position: usize, half: usize, f: Trig) -> Vec<f64> {
    let of = |i: usize| position as f64 * BASE.powf(-(i as f64) / half as f64);
    let f = match f {
        Trig::Cos => f64::cos,
        Trig::Sin => f64::sin,
    };
    (0..half).map(|i| f(of(i))).collect()
}

/// The rows of a turn whose cosines and sines are `times` runs of half a head; `second` is what the
/// second row shows.
fn turn(
    words: &[u64],
    times: usize,
    shows: &'static [&'static str],
    second: &'static [&'static str],
) -> Result<Vec<Set>, String> {
    let (places, heads, dim) = (size(words, 0)?, size(words, 1)?, size(words, 2)?);
    let case = |at: usize, name, shows, position: usize| {
        let of = |f: Trig| {
            PortNumbers::Of(
                (0..places)
                    .flat_map(|p| turned(position + p, dim / 2, f).repeat(times))
                    .collect(),
            )
        };
        let x = plain(at, 0, places * heads * dim);
        InputCase::one(
            name,
            shows,
            vec![
                if at == 3 {
                    large(x)
                } else {
                    PortNumbers::Of(x)
                },
                of(Trig::Cos),
                of(Trig::Sin),
            ],
        )
    };
    let cases = vec![
        case(0, "second-position", shows, 1),
        case(1, "a-far-position", second, 7_919),
        case(2, "a-middle-position", shows, 100),
        case(3, "large", shows, 5),
    ];
    Ok(vec![Set::of(cases)])
}

/// The rows of a turn of neighbours.
///
/// # Errors
/// Words that are not the operator's.
pub fn pairs(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let shows = &[
        "not-turned",
        "turned-the-other-way",
        "cosine-and-sine-exchanged",
        "halves-paired",
        "next-rows-angles",
    ];
    turn(words, 1, shows, shows)
}

/// The rows of a turn of neighbours taken back.
///
/// # Errors
/// Words that are not the operator's.
pub fn back(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    pairs(&[&[1], words].concat(), unit)
}

/// The rows of a turn of a head's halves.
///
/// # Errors
/// Words that are not the operator's.
pub fn halves(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let shows = &[
        "not-turned",
        "turned-the-other-way",
        "cosine-and-sine-exchanged",
        "neighbours-paired",
        "next-rows-angles",
        "sine-term-left-out",
        "second-half-subtracts",
    ];
    // A kernel's block may hold two rows and read the first one's angles for both.
    turn(
        words,
        2,
        shows,
        &["next-rows-angles", "angles-of-the-pairs-first-row"],
    )
}

#[cfg(test)]
#[path = "turns_tests.rs"]
mod tests;
