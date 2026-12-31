//! **Inputs of the operators that only move elements** (`coral/lookup`,
//! `coral/lookup-or-auxiliary`, which scales a row of its table, `coral/concat`, `coral/slice`,
//! `coral/repeat-slice`, `coral/swap-axes`).
//!
//! What moves can be any bit pattern, and a kernel that moves it as a number may change one: a
//! number below the smallest normal one becomes 0, one that is no number gets other bits. So where
//! a row may set what is moved, the rows have all 65,536 patterns of 16 bits between them. A port
//! of 32 bits holds the same patterns twice, one in each half.
use crate::judge::stored::bf16_val;
use super::{plain, size, PortNumbers, InputCase, Set, Unit};

/// Why a slice of a weight has no row of its own: how the line of such a step ends.
pub const OF_A_WEIGHT: &str =
    "a slice of a weight: every step takes the same, and no row can set it";

/// The patterns of 16 bits.
const CODES: usize = 1 << 16;

/// `n` patterns that go on from each other, from `first` on. The high half has the same one, for an
/// element of 32 bits.
fn codes(first: usize, n: usize) -> Vec<u32> {
    (first..first + n)
        .map(|i| (i % CODES) as u32 * 0x1_0001)
        .collect()
}

/// How often `n` elements have to be taken for all patterns, at least `least` times.
fn times(n: usize, least: usize) -> usize {
    CODES.div_ceil(n.max(1)).max(least)
}

/// The rows of a lookup. The table's first row, its last one, and where it is longer than 65,536
/// rows one past them. A table that is no weight, such as the hidden rows of which some emit, holds
/// every pattern, a part of them in each set.
///
/// # Errors
/// Words that are not a lookup's.
pub fn lookup(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    let (places, rows, width) = (size(words, 0)?, size(words, 1)?, size(words, 2)?);
    let last = unit
        .largest(0)
        .map_or(rows - 1, |largest| (rows - 1).min(largest as usize));
    let case = |name, first: usize| {
        let of = (0..places)
            .map(|p| ((first + p) % (last + 1)) as f64)
            .collect();
        let shows: &[&str] = &[
            "next-table-row",
            "next-items-row",
            "scaled-by-the-root-of-the-width",
        ];
        InputCase::one(name, shows, vec![PortNumbers::Of(of), PortNumbers::Held])
    };
    if unit.weight(1, 0, 1).is_some() {
        let mut all = vec![case("last-row", last), case("first-row", 0)];
        if last > CODES {
            all.push(case("past-16-bits", CODES + 4_321 % (last - CODES)));
        }
        return Ok(vec![Set::of(all)]);
    }
    // Every row of the table once, the last one first, so that no pick is in its own row's place.
    let each = |set: usize| {
        let picks = (0..=last)
            .step_by(places)
            .map(|from| case("each-row-of-the-table", last - from));
        Set {
            put: vec![(
                1,
                PortNumbers::Bits(codes(set * rows * width, rows * width)),
            )],
            cases: picks.collect(),
            ..Set::default()
        }
    };
    Ok((0..times((last + 1) * width, 1)).map(each).collect())
}

/// The rows of a lookup in a run of a table's rows: those of [`lookup`], each as the larger table
/// numbers it, and one whose number names no row of the run, where the numbers can: before the run,
/// or else behind it.
///
/// # Errors
/// Words that are not such a lookup's.
pub fn lookup_rows(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    let (places, rows, width) = (size(words, 0)?, size(words, 1)?, size(words, 2)?);
    let from = words
        .get(3)
        .and_then(|w| usize::try_from(*w).ok())
        .ok_or("no first row")?;
    let largest = unit
        .largest(0)
        .map_or(from + rows - 1, |largest| largest as usize);
    let last = (rows - 1).min(
        largest
            .checked_sub(from)
            .ok_or("no number names a row of the run")?,
    );
    let put = |name, shows: &'static [&'static str], of: Vec<f64>| {
        InputCase::one(name, shows, vec![PortNumbers::Of(of), PortNumbers::Held])
    };
    let case = |name, first: usize| {
        let of = (0..places)
            .map(|p| (from + (first + p) % (last + 1)) as f64)
            .collect();
        // The run at the table's beginning moves no number.
        let shows: &[&str] = &["next-table-row", "next-items-row", "number-not-moved"];
        put(name, if from == 0 { &shows[..2] } else { shows }, of)
    };
    let before = from.checked_sub(1).map(|most| (0, most));
    let outside = before.or((largest >= from + rows).then(|| (from + rows, largest)));
    let another = outside.map(|(first, most)| {
        let of = (0..places)
            .map(|p| (first + p % (most - first + 1)) as f64)
            .collect();
        put("row-of-another-card", &["another-cards-row-kept"], of)
    });
    if unit.weight(1, 0, 1).is_some() {
        let mut all = vec![case("last-row", last), case("first-row", 0)];
        if last > CODES {
            all.push(case("past-16-bits", CODES + 4_321 % (last - CODES)));
        }
        all.extend(another);
        return Ok(vec![Set::of(all)]);
    }
    let each = |set: usize| {
        let picks = (0..=last)
            .step_by(places)
            .map(|at| case("each-row-of-the-table", last - at));
        Set {
            put: vec![(
                1,
                PortNumbers::Bits(codes(set * rows * width, rows * width)),
            )],
            cases: picks.chain(another.clone()).collect(),
            ..Set::default()
        }
    };
    Ok((0..times((last + 1) * width, 1)).map(each).collect())
}

/// The rows of a lookup in the table or in an auxiliary input of the request: the first row and the
/// last of each, and one between. Each row that reads an auxiliary one has rows of its own there,
/// so that the next item's are others. Behind these come rows of the auxiliary input that hold all
/// patterns of 16 bits between them, as numbers of bf16, since a word's row is one: those of a
/// signalling NaN, 126 of them, are stored as the quiet one's. Where no request ever brings such
/// rows, by the contract itself, there are those of the table alone.
///
/// # Errors
/// Words that are not such a lookup's.
pub fn lookup_or_auxiliary(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    let (rows, width, auxiliary) = (size(words, 0)?, size(words, 1)?, size(words, 4)?);
    const PLACE: &[&str] = &[
        "next-items-auxiliary-rows",
        "auxiliary-row-from-the-table",
        "auxiliary-row-beside-it",
    ];
    // Behind the last of them comes an item without such rows.
    const LAST: &[&str] = &["auxiliary-row-from-the-table", "auxiliary-row-beside-it"];
    let places = [
        ("first-auxiliary-row", 0, PLACE),
        ("an-auxiliary-row", auxiliary / 2, PLACE),
        ("last-auxiliary-row", auxiliary - 1, LAST),
    ];
    let mut all = vec![];
    let there = !unit.absent(2);
    for (at, (name, place, shows)) in places.into_iter().enumerate().filter(|_| there) {
        let own = PortNumbers::Of(plain(at, 2, auxiliary * width));
        let ports = vec![
            PortNumbers::Of(vec![(rows + place) as f64]),
            PortNumbers::Held,
            own,
        ];
        all.push(InputCase::one(name, shows, ports));
    }
    for turn in 0..if there { times(width, 1) } else { 0 } {
        // Another place from row to row, whose own patterns go on from where the row before ended.
        let place = auxiliary - 1 - turn % auxiliary;
        let of = codes((CODES + turn - place) * width, auxiliary * width);
        let own = PortNumbers::Of(
            of.into_iter()
                .map(|code| f64::from(bf16_val(code as u16)))
                .collect(),
        );
        let ports = vec![
            PortNumbers::Of(vec![(rows + place) as f64]),
            PortNumbers::Held,
            own,
        ];
        // The first of them has the smallest numbers.
        const SHOWS: &[&str] = &[
            "auxiliary-row-beside-it",
            "auxiliary-row-one-bit-off",
            "auxiliary-small-numbers-to-zero",
        ];
        let (name, shows) = if turn == 0 {
            ("smallest-patterns", SHOWS)
        } else {
            ("every-pattern", &SHOWS[..2])
        };
        all.push(InputCase::one(name, shows, ports));
    }
    for (name, word) in [
        ("last-word", rows - 1),
        ("a-word", rows / 2),
        ("first-word", 0),
    ] {
        let ports = vec![
            PortNumbers::Of(vec![word as f64]),
            PortNumbers::Held,
            PortNumbers::Nothing,
        ];
        all.push(InputCase::one(
            name,
            &["next-table-row", "scale-left-out", "scale-twice"],
            ports,
        ));
    }
    Ok(vec![Set::of(all)])
}

/// The rows of a concat, which takes each port whole.
///
/// # Errors
/// Words that are not a concat's.
pub fn concat(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let places = size(words, 0)?;
    let widths = (1..words.len())
        .map(|at| size(words, at))
        .collect::<Result<Vec<_>, _>>()?;
    let least = widths.iter().min().ok_or("a concat of nothing")?;
    let case = |at: usize| {
        // Each port starts elsewhere, so that no two hold the same.
        let first = |p: usize, width: usize| at * places * width + p * (CODES / 2 + 1);
        let port = |(p, width): (usize, &usize)| {
            PortNumbers::Bits(codes(first(p, *width), places * width))
        };
        InputCase::one(
            "every-pattern",
            &["parts-exchanged"],
            widths.iter().enumerate().map(port).collect(),
        )
    };
    Ok(vec![Set::of(
        (0..times(places * least, 2)).map(case).collect(),
    )])
}

/// The rows of a slice: the columns that it takes have all patterns between them.
///
/// # Errors
/// Words that are not a slice's.
pub fn slice(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    let (rows, columns, count) = (size(words, 0)?, size(words, 1)?, size(words, 3)?);
    if unit.weight(0, 0, 1).is_some() {
        return Err(OF_A_WEIGHT.into());
    }
    let case = |at: usize| {
        // Each row of the operand goes on where the columns taken of the one before ended.
        let of = (0..rows)
            .flat_map(|r| codes((at * rows + r) * count, columns))
            .collect();
        InputCase::one(
            "every-pattern",
            &["one-column-off", "next-items-row"],
            vec![PortNumbers::Bits(of)],
        )
    };
    Ok(vec![Set::of(
        (0..times(rows * count, 2)).map(case).collect(),
    )])
}

/// The rows of a unit without an operator, whose outputs are its inputs in another place, as the
/// write of the keys and values into the cache: `widths` are the elements of an item at each port.
/// For ports that the plan asks no fact of: the experts' numbers have [`super::routes::copied`].
#[must_use]
pub fn moved(widths: &[usize]) -> Vec<Set> {
    let least = widths.iter().min().copied().unwrap_or(0);
    let port = |at: usize, p: usize, width: usize| {
        PortNumbers::Bits(codes(at * width + p * (CODES / 2 + 1), width))
    };
    let case = |at| {
        InputCase::one(
            "every-pattern",
            &[],
            widths
                .iter()
                .enumerate()
                .map(|(p, w)| port(at, p, *w))
                .collect(),
        )
    };
    vec![Set::of((0..times(least, 2)).map(case).collect())]
}

/// The rows of a run that is taken several times.
///
/// # Errors
/// Words that are not the operator's.
pub fn repeat_slice(words: &[u64], _: &dyn Unit) -> Result<Vec<Set>, String> {
    let (width, length) = (size(words, 0)?, size(words, 2)?);
    let case = |at: usize| {
        InputCase::one(
            "every-pattern",
            &["run-beside-it-read", "one-element-late"],
            vec![PortNumbers::Bits(codes(at * length, width))],
        )
    };
    Ok(vec![Set::of((0..times(length, 2)).map(case).collect())])
}

/// The rows of two axes exchanged.
///
/// # Errors
/// Words that are not the operator's, and a weight.
pub fn swap_axes(words: &[u64], unit: &dyn Unit) -> Result<Vec<Set>, String> {
    let n = (0..4)
        .map(|at| size(words, at))
        .product::<Result<usize, _>>()?;
    if unit.weight(0, 0, 1).is_some() {
        return Err(
            "two axes of a weight: every step takes the same, and no row can set it".into(),
        );
    }
    let case = |at: usize| {
        let of = PortNumbers::Bits(codes(at * n, n));
        InputCase::one(
            "every-pattern",
            &["not-exchanged", "next-run-read"],
            vec![of],
        )
    };
    Ok(vec![Set::of((0..times(n, 2)).map(case).collect())])
}

#[cfg(test)]
#[path = "copies_tests.rs"]
mod tests;
