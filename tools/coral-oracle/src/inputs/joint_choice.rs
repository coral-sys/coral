//! **Rows for a choice out of what several parts found** (`coral/choice-of-parts`): entries dealt
//! to the parts in turn, with scores of their own, with few scores for many entries, and with
//! places at which no entry stands.
use super::windows::number;
use super::{InputCase, PortNumbers, Set, Unit};
use crate::oracle::joint_choice::read;

/// The made numbers of this file.
const SEED: u64 = 71;

/// Numbers that name no entry, which no part tells: halves, and one that no `i32` holds. A kernel
/// has to tell each by its whole part, and the large one as the largest `i32`.
fn numbers_of_no_entry(parts: usize, chosen: usize) -> InputCase {
    let part = |p: usize| {
        let ids = (0..chosen).map(move |c| {
            if c == 1 {
                3e9
            } else {
                (c * parts + p) as f64 + 0.5
            }
        });
        let scores = (0..chosen).map(move |c| number(&[SEED, 3, p as u64, c as u64]));
        PortNumbers::Of(ids.chain(scores).collect())
    };
    InputCase::one("numbers-of-no-entry", &[], (0..parts).map(part).collect())
}

/// The rows.
///
/// # Errors
/// Words that are not the operator's.
pub fn rows(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let of = read(words)?;
    // Part `p` has `there(p)` entries, the first of its places, each with the score of its place.
    let case =
        |name: &str, shows, there: &dyn Fn(usize) -> usize, score: &dyn Fn(usize, usize) -> f64| {
            let part = |p: usize| {
                let n = there(p);
                let ids = (0..of.chosen).map(|c| {
                    if c < n {
                        (c * of.parts + p) as f64
                    } else {
                        -1.0
                    }
                });
                let scores = (0..of.chosen).map(|c| if c < n { score(p, c) } else { 0.0 });
                PortNumbers::Of(ids.chain(scores).collect())
            };
            InputCase::one(name, shows, (0..of.parts).map(part).collect())
        };
    let own = |row: u64| move |p: usize, c: usize| number(&[SEED, row, p as u64, c as u64]);
    let all = |_: usize| of.chosen;
    let most: &[&str] = &[
        "one-too-few-chosen",
        "scores-left-out",
        "last-part-left-out",
        "in-the-order-of-the-scores",
        "next-rows-parts",
    ];
    Ok(vec![Set::of(vec![
        case("each-its-own-score", most, &all, &own(0)),
        case("each-its-own-score-again", most, &all, &own(1)),
        // Three scores for all entries, so the last one taken has others beside it that score as
        // much.
        case(
            "equal-scores",
            &["higher-place-of-equal-scores"],
            &all,
            &|p, c| ((p + c) % 3) as f64 - 1.0,
        ),
        // Every score lies below the 0 that stands beside no entry.
        case(
            "places-without-an-entry",
            &["a-place-without-an-entry-taken"],
            &|p| of.chosen / (p + 2),
            &|p, c| own(2)(p, c) - 2.0,
        ),
        case("no-entry", &[], &|_| 0, &|_, _| 0.0),
        numbers_of_no_entry(of.parts, of.chosen),
    ])])
}
