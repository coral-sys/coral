//! The parts' lists on numbers: what `coral/block-scores` says of a part, and what
//! `coral/choice-by-scores` takes of all of them, worked out here by a plain sort.
use super::{choice_by_scores, entries_of_part};
use crate::cases::{builder, finish, given, shown, write_case, OnChips};
use crate::ir::Element::{Bf16, Bool, F32, I32};
use crate::ir::{Module, Val};
use crate::why::EmitError;

const PARTS: usize = 8;
const RUN: usize = 32;
const PLACES: usize = 96;
const TAKEN: usize = 100;

/// How many of the first `n` entries of a text belong to part `part`.
fn entries_of(part: usize, n: usize) -> usize {
    (0..n).filter(|e| e / RUN % PARTS == part).count()
}

/// The entry at place `j` of part `part`.
fn entry_at(part: usize, j: usize) -> usize {
    (j / RUN * PARTS + part) * RUN + j % RUN
}

/// Each row's score of entry `e`: some of either sign, many alike, one that is no number.
fn score(row: usize, e: usize) -> f64 {
    match row {
        1 => [0.0, -0.0, -2.5][e % 3],
        2 | 14 => -7.0,
        5 if e == 700 => f64::NAN,
        _ => ((e * 7919 + row * 104_729) % 4001) as f64 / 8.0 - 250.0,
    }
}

/// How many entries each row's text has: all, none, fewer than are taken, a part with none. Each of
/// the eight chips has two rows, and no chip another one's two.
const CLOSED: [usize; 16] = [
    768, 763, 728, 90, 0, 768, 33, 600, 101, 100, 99, 257, 512, 1, 768, 640,
];

/// Each part's list as the operator says it; `behind` stands where there are no more entries.
fn lists(behind: f64) -> OnChips {
    let row = |part: usize, r: usize| -> Vec<f64> {
        let there = entries_of(part, CLOSED[r]);
        let one = |j| match j < there {
            true => score(r, entry_at(part, j)),
            false => behind,
        };
        (0..PLACES).map(one).chain([there as f64]).collect()
    };
    let part = |p| (0..CLOSED.len()).flat_map(|r| row(p, r)).collect();
    (0..PARTS).map(part).collect()
}

/// Which entries each row takes, 32 in a word: the best, of equal ones the lower part's and in a
/// part the lower place's.
fn taken() -> Vec<f64> {
    let row = |r: usize| {
        let mut all: Vec<(usize, usize)> = (0..PARTS)
            .flat_map(|p| (0..entries_of(p, CLOSED[r])).map(move |j| (p, j)))
            .collect();
        let of = |(p, j): &(usize, usize)| match score(r, entry_at(*p, *j)) {
            x if x.is_nan() => f64::MAX,
            x => x + 0.0,
        };
        all.sort_by(|a, b| of(b).partial_cmp(&of(a)).expect("numbers").then(a.cmp(b)));
        let mut words = vec![0.0; PARTS * PLACES / RUN];
        for (p, j) in all.iter().take(TAKEN) {
            let e = entry_at(*p, *j);
            words[e / RUN] += 2f64.powi((e % RUN) as i32);
        }
        words
    };
    (0..CLOSED.len()).flat_map(row).collect()
}

/// The choice with these words of a list of `shape`.
fn choice(words: &[u64], shape: &[u64]) -> Result<Module, EmitError> {
    let mut b = builder(PARTS as u64, &[given(F32, shape, vec![])]);
    let made = choice_by_scores(&mut b, words, shape[0], Val(0))?;
    Ok(finish(b, vec![made]))
}

const WORDS: [u64; 4] = [PARTS as u64, TAKEN as u64, RUN as u64, PLACES as u64];
const SHAPE: [u64; 2] = [CLOSED.len() as u64, PLACES as u64 + 1];

/// The best of all parts, the same on all chips; and what stands behind a part's last entry is
/// taken by nobody, whatever it is.
#[test]
fn the_choice_goes_by_the_lists_alone() {
    let module = choice(&WORDS, &SHAPE).expect("fits");
    let wanted = vec![taken(); PARTS];
    for (name, behind) in [("nothing", 0.0), ("more", 9000.0), ("no-number", f64::NAN)] {
        let lists = lists(behind);
        write_case(
            &format!("lists-chosen-{name}-behind"),
            &module,
            &[lists],
            std::slice::from_ref(&wanted),
            0.0,
        );
    }
    let text = shown(&module);
    for (word, many) in [
        ("all_to_all", 1),
        ("all_gather", 1),
        ("all_reduce", 0),
        ("sort", 0),
    ] {
        let word = format!("\"stablehlo.{word}\"");
        assert_eq!(text.matches(&word).count(), many, "{word}");
    }
}

/// More places in all than the cut counts, one part alone, and rows that the chips do not divide.
#[test]
fn a_choice_over_too_much_is_refused_by_name() {
    let of = |parts: u64, places: u64, rows: u64| {
        let mut b = builder(parts, &[given(F32, &[rows, places + 1], vec![])]);
        let made = choice_by_scores(&mut b, &[parts, 100, 32, places], rows, Val(0));
        made.err().map(|no| format!("{no:?}"))
    };
    assert_eq!(of(8, 1 << 17, 8), None);
    for (parts, places, rows, why) in [
        (8, (1 << 17) + 32, 8, "one part alone"),
        (1, 96, 8, "one part alone"),
        (8, 96, 12, "do not divide"),
    ] {
        let no = of(parts, places, rows).expect("refused");
        assert!(no.contains(why), "{no}");
    }
}

/// A part's list is its scores and the number of its entries behind them.
#[test]
fn a_parts_list_says_how_many_it_has() {
    let grid = [SHAPE[0], PLACES as u64];
    let mut b = builder(
        PARTS as u64,
        &[given(F32, &grid, []), given(Bool, &grid, [])],
    );
    let many = entries_of_part(&mut b, Val(1)).expect("a count");
    let list = b.concatenate(&[Val(0), many], 1).expect("a list");
    let module = finish(b, vec![list]);
    let lists = lists(0.0);
    let without = |f: &dyn Fn(usize, f64, f64) -> f64| -> OnChips {
        let part = |l: &Vec<f64>| {
            let row = |r: &[f64]| {
                let one = |(j, x): (usize, &f64)| f(j, *x, r[PLACES]);
                r[..PLACES].iter().enumerate().map(one).collect::<Vec<_>>()
            };
            l.chunks(PLACES + 1).flat_map(row).collect()
        };
        lists.iter().map(part).collect()
    };
    let score = without(&|_, x, _| x);
    let seen = without(&|j, _, there| f64::from(u8::from((j as f64) < there)));
    write_case("lists-of-a-part", &module, &[score, seen], &[lists], 0.0);
}

#[test]
fn what_does_not_fit_is_refused() {
    let with = |at: usize, word: u64| {
        let mut words = WORDS;
        words[at] = word;
        choice(&words, &SHAPE).is_err()
    };
    assert!(with(0, 4), "parts that are not the chips");
    assert!(with(1, 0), "nothing to take");
    assert!(with(2, 16), "runs of another length");
    assert!(with(3, 64), "another list's places");
    assert!(choice(&WORDS[..3], &SHAPE).is_err(), "a word less");
    assert!(choice(&WORDS, &[16, 96]).is_err(), "no number at the end");
    let mut b = builder(8, &[given(Bf16, &SHAPE, []), given(I32, &SHAPE, [])]);
    for list in [Val(0), Val(1), Val(9)] {
        assert!(choice_by_scores(&mut b, &WORDS, SHAPE[0], list).is_err());
    }
}
