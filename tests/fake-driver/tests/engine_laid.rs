//! **Schedules laid by hand** (tests/graph_order/engine/laid.rs): how far each word of a table may
//! go by the entry facts, and what is laid.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/engine/laid.rs"]
mod laid;
#[path = "graph_order/engine/ranges.rs"]
#[allow(dead_code, reason = "tested in engine_ranges.rs")]
mod ranges;

use coral_oracle::questions::LAID_WAYS;
use laid::{ends, fixed_alike, layings, words, Table, Way, WAYS};
use ranges::Span;

fn at(at: u64, n: u64) -> Span {
    Span {
        gpu: 0,
        at,
        bytes: 4 * n,
    }
}

/// **The ends of each word are found from where it stands**, and the number after each was asked
/// and refused: 33 parts where a request has at most 32.
#[test]
fn the_ends_of_what_a_fact_allows_are_found() {
    for (least, most) in [(1, 32), (1, 2), (1, 8), (0, 0), (-3, 5), (7, 1_000_003)] {
        let now = [least, i32::midpoint(least, most), most];
        let mut asked = vec![];
        let found = ends(at(64, 3), &now, &mut |words| {
            asked.push(words.to_vec());
            Ok(words.iter().all(|n| (least..=most).contains(n)))
        });
        let found = found.expect("ends");
        assert_eq!(
            (found.least.clone(), found.most.clone()),
            (vec![least; 3], vec![most; 3])
        );
        assert_eq!(
            (found.is_free(), found.is_unbounded()),
            (least < most, false)
        );
        for i in 0..3 {
            assert!(
                [least - 1, most + 1]
                    .iter()
                    .all(|n| asked.iter().any(|w| w[i] == *n)),
                "word {i} of {least} to {most}"
            );
        }
        assert!(asked.len() < 200, "{} questions", asked.len());
    }
    // Without a bound above, the largest number comes back, and nobody lays it.
    assert!(ends(at(64, 1), &[4], &mut |w| Ok(w[0] >= 1))
        .expect("ends")
        .is_unbounded());
    ends(at(64, 1), &[4], &mut |_| Ok(false)).expect_err("the step's own schedule breaks a fact");
    let why = ends(at(64, 1), &[4], &mut |w| {
        if w == [4] {
            Ok(true)
        } else {
            Err("the GPU".into())
        }
    });
    assert_eq!(why, Err("the GPU".into()));
}

/// **A bound of each request's own is no reason to skip a table**: with one number throughout the
/// first request's 8 parts would break the second's most, and the table would never be laid.
#[test]
fn words_with_bounds_of_their_own_are_laid() {
    let most = [8, 2, 32, 5];
    let found = ends(at(64, 4), &[8, 1, 7, 5], &mut |w| {
        // The last is tied to its place, as the number of a request's rows.
        Ok(w[..3]
            .iter()
            .zip(&most)
            .all(|(n, most)| (1..=*most).contains(n))
            && w[3] == 5)
    });
    let found = found.expect("ends");
    assert_eq!(
        (found.least.clone(), found.most.clone()),
        (vec![1, 1, 1, 5], most.to_vec())
    );
    assert_eq!(
        words(std::slice::from_ref(&found), Way::Second),
        [(at(64, 4), vec![2, 2, 2, 5])]
    );
    assert_eq!(words(&[found], Way::Turns), [(at(64, 4), vec![1, 2, 1, 5])]);
}

/// Every word of a table is laid, and by turns two tables that lie at different ends stand beside
/// one another.
#[test]
fn each_word_of_a_table_is_laid() {
    let table = |at, n: usize, least, most| Table {
        at,
        now: vec![least; n],
        least: vec![least; n],
        most: vec![most; n],
    };
    let (parts, near) = (table(at(64, 4), 4, 1, 32), table(at(128, 3), 3, 1, 2));
    let laid = |way| words(&[parts.clone(), near.clone()], way);
    assert_eq!(
        laid(Way::Least),
        [(parts.at, vec![1; 4]), (near.at, vec![1; 3])]
    );
    assert_eq!(
        laid(Way::Second),
        [(parts.at, vec![2; 4]), (near.at, vec![2; 3])]
    );
    assert_eq!(
        laid(Way::Most),
        [(parts.at, vec![32; 4]), (near.at, vec![2; 3])]
    );
    assert_eq!(
        laid(Way::Turns),
        [(parts.at, vec![1, 32, 1, 32]), (near.at, vec![2, 1, 2])]
    );
    // The program that makes the lines looks for them by these names.
    assert_eq!(WAYS.map(|w| format!("{w:?}")), LAID_WAYS);
}

/// A table of `n` free words, each from `least` to `most`.
fn free(at_: u64, n: usize, least: i32, most: i32) -> Table {
    Table {
        at: at(at_, n as u64),
        now: vec![least; n],
        least: vec![least; n],
        most: vec![most; n],
    }
}

/// **A split attention, cut and joined**: row `r` cuts its keys into as many parts as its word
/// says, and the join adds up as many as the word of row `of(r)` says. Right where these are one
/// number.
fn joins(parts: &[i32], of: &dyn Fn(usize) -> usize) -> bool {
    (0..parts.len()).all(|r| of(r) >= parts.len() || parts[r] == parts[of(r)])
}

/// **A join that goes by another row's number of parts is told by Each, whichever row it is**, and
/// by none of the four ways where it is the one two on.
#[test]
fn a_join_by_another_rows_parts_is_told_by_each() {
    for rows in 2..=32 {
        let tables = [free(64, rows, 1, 32)];
        assert_eq!(layings(&tables), Some(1), "{rows} rows have a number each");
        let parts = |way| words(&tables, way).remove(0).1;
        assert!(
            parts(Way::Each(0)).iter().all(|n| (1..=32).contains(n)),
            "{rows} rows, by the facts"
        );
        assert!(joins(&parts(Way::Each(0)), &|r| r), "its own number");
        for on in 1..rows {
            assert!(
                !joins(&parts(Way::Each(0)), &|r| r + on),
                "{rows} rows, the one {on} on"
            );
        }
        if rows > 2 {
            assert!(
                WAYS.iter().all(|way| joins(&parts(*way), &|r| r + 2)),
                "{rows} rows: no other way tells it"
            );
        }
    }
}

/// **Where a word has fewer numbers than there are rows, every two rows differ in one of a few
/// layings**, each word by itself: 2 numbers for up to 32 rows beside 32 numbers of parts. Of a
/// word that a fact fixes nobody asks another number, and what would take too many layings is
/// refused.
#[test]
fn few_numbers_take_a_few_layings() {
    for (rows, numbers, want) in [
        (2, 2, 1),
        (3, 2, 2),
        (4, 2, 2),
        (8, 2, 3),
        (24, 2, 5),
        (32, 2, 5),
        (32, 8, 2),
        (9, 3, 2),
    ] {
        let tables = [free(64, rows, 1, 32), free(512, rows, 1, numbers)];
        assert_eq!(
            layings(&tables),
            Some(want),
            "{rows} rows, {numbers} numbers"
        );
        let laid: Vec<_> = (0..want)
            .map(|digit| words(&tables, Way::Each(digit)))
            .collect();
        for (t, most) in [(0, 32), (1, numbers)] {
            assert!(
                laid.iter()
                    .all(|x| x[t].1.iter().all(|n| (1..=most).contains(n))),
                "by the facts"
            );
            for a in 0..rows {
                assert!(
                    (0..a).all(|b| laid.iter().any(|x| x[t].1[a] != x[t].1[b])),
                    "{rows} rows, table {t}, row {a}"
                );
            }
        }
    }
    assert_eq!(
        layings(&[free(64, 33, 1, 2)]),
        None,
        "33 rows and 2 numbers"
    );
    assert_eq!(
        layings(&[free(64, 33, 1, 32)]),
        Some(2),
        "a row more than numbers of parts"
    );
    // The second word is fixed, and stays what it is.
    let tied = Table {
        at: at(64, 3),
        now: vec![1, 7, 1],
        least: vec![1, 7, 1],
        most: vec![2, 7, 2],
    };
    assert_eq!(layings(std::slice::from_ref(&tied)), Some(2));
    assert!((0..2).all(|digit| words(std::slice::from_ref(&tied), Way::Each(digit))[0].1[1] == 7));
}

/// **A free word is held against the fixed ones too**, and words that the facts fix alike are
/// counted, not closed: a short request in one part beside long ones, the lengths of requests with
/// a row each, and one word of a whole step.
#[test]
fn a_free_word_differs_from_a_fixed_one_and_fixed_ones_alike_are_told() {
    let table = |least: &[i32], most: &[i32]| Table {
        at: at(64, least.len() as u64),
        now: least.to_vec(),
        least: least.to_vec(),
        most: most.to_vec(),
    };
    for (least, most, want) in [
        (&[1, 1][..], &[32, 1][..], 0),
        (&[1, 1, 1], &[32, 1, 32], 0),
        (&[1, 1, 2], &[32, 32, 2], 0),
        (&[1, 1, 1], &[32, 1, 1], 2),
        (&[2, 1], &[3, 2], 0),
    ] {
        let of = [table(least, most)];
        let n = layings(&of).expect("some layings");
        let ways: Vec<_> = WAYS
            .into_iter()
            .chain((0..n).map(Way::Each))
            .map(|w| words(&of, w).remove(0).1)
            .collect();
        for i in (0..least.len()).filter(|i| least[*i] < most[*i]) {
            assert!(
                (0..least.len()).all(|j| i == j || ways.iter().any(|x| x[i] != x[j])),
                "{least:?} to {most:?}, {i}"
            );
        }
        assert_eq!(fixed_alike(&of, n), want, "{least:?} to {most:?}");
    }
    // Tables that the facts fix whole need no laying.
    assert_eq!(layings(&[]), Some(0));
    for (fixed, want) in [
        (&[16, 16][..], 2),
        (&[16, 32], 0),
        (&[0], 0),
        (&[1, 1, 1, 0], 3),
    ] {
        assert_eq!(fixed_alike(&[table(fixed, fixed)], 0), want, "{fixed:?}");
    }
}
