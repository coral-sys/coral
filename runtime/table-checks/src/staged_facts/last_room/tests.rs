//! Compares the walk that skips values with a walk of every point, on small facts with every kind
//! of guard.
use crate::staged_facts::eval::{evaluate_affine, evaluate_guards};
use crate::staged_facts::{fact_holds, FactCause, FactScratch, FactBox, StagedTable};
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::ids::BufferIx;
use coral_spec::model::value::WordKindData::I32;

/// `constant + sum(c * dim(d)) + sum(c * word(at + sum(..)))`.
type Term<'a> = (i64, &'a [(i64, u64)], &'a [(i64, i64, &'a [(i64, u64)])]);

fn linear(constant: i64, dims: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant,
        terms: dims.iter().map(|&(c, d)| (c, VarData::Dim(d))).collect(),
        stride_terms: vec![],
    }
}

fn affine(&(constant, dims, words): &Term<'_>) -> AffineData {
    let word = |&(c, at, dims): &(i64, i64, &[(i64, u64)])| {
        (
            c,
            WordData {
                buffer: BufferIx(1),
                index: linear(at, dims),
                kind: I32,
            },
        )
    };
    AffineData {
        linear: linear(constant, dims),
        words: words.iter().map(word).collect(),
    }
}

/// The answer of a plain walk over every point of the box in turn.
fn every_point(
    bounds: &[i64],
    guards: &[AffineData],
    term: &AffineData,
    table: &[StagedTable<'_>],
) -> Result<(), FactCause> {
    let all: i64 = bounds.iter().product();
    for i in 0..all {
        let (mut pt, mut rest) = (vec![0; bounds.len()], i);
        for k in (0..bounds.len()).rev() {
            (pt[k], rest) = (rest % bounds[k], rest / bounds[k]);
        }
        if evaluate_guards(guards, &[], &pt, table)? && evaluate_affine(term, &[], &pt, table)? < 0
        {
            return Err(FactCause::False);
        }
    }
    Ok(())
}

/// Guards of a fact over `r` (coordinate 0) and `b` (coordinate 1), by what they say. The words are
/// 0, 2, 2, 5, 7, followed by 3, 1, 0, 1, 2, 0, 9.
const GUARDS: [(&str, Term<'_>); 11] = [
    (
        "from the run's first place on",
        (0, &[(1, 1)], &[(-1, 0, &[(1, 0)])]),
    ),
    (
        "before the next run's",
        (-1, &[(-1, 1)], &[(1, 1, &[(1, 0)])]),
    ),
    ("only where the run is 2 or more", (-2, &[(1, 0)], &[])),
    ("nowhere", (-1, &[], &[])),
    ("everywhere", (0, &[], &[])),
    ("by the word at the place", (-1, &[], &[(1, 5, &[(1, 1)])])),
    ("every second place counts double", (-3, &[(2, 1)], &[])),
    (
        "the place in two terms",
        (-4, &[(1, 1), (1, 0), (1, 1)], &[]),
    ),
    (
        "the place taken away again",
        (-1, &[(1, 1), (-1, 1), (1, 0)], &[]),
    ),
    ("behind the last place", (-100, &[(1, 1)], &[])),
    (
        "by a word that is not staged for the last place",
        (0, &[], &[(1, 6, &[(1, 1)])]),
    ),
];

#[test]
fn what_is_left_out_changes_no_answer() {
    let words: [i32; 12] = [0, 2, 2, 5, 7, 3, 1, 0, 1, 2, 0, 9];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let table = [StagedTable {
        buffer: BufferIx(1),
        offset: 0,
        bytes: &bytes,
    }];
    let terms: [Term<'_>; 4] = [
        (0, &[(1, 0)], &[]),
        (3, &[(-1, 1)], &[]),
        (0, &[], &[(1, 5, &[(1, 1)]), (-1, 0, &[(1, 0)])]),
        (-1, &[], &[]),
    ];
    let (mut held, mut refused) = (0, 0);
    for (x, one) in &GUARDS {
        for (y, two) in &GUARDS {
            for (t, term) in terms.iter().enumerate() {
                let (guards, conclusion) = (vec![affine(one), affine(two)], affine(term));
                let want = every_point(&[4, 7], &guards, &conclusion, &table);
                let bounds = vec![linear(4, &[]), linear(7, &[])];
                let fact = AssertData::AllHold {
                    rank: 2,
                    bounds,
                    guards,
                    conclusion,
                };
                let got = fact_holds(&fact, &[], &table, &mut FactScratch::new());
                assert_eq!(got, want, "`{x}` and `{y}`, term {t}");
                *if got.is_ok() { &mut held } else { &mut refused } += 1;
            }
        }
    }
    assert!(
        held > 100 && refused > 50,
        "{held} hold, {refused} are refused"
    );
}

/// In a list of blocks only each run's own places are walked.
#[test]
fn the_room_is_the_runs_own_places() {
    let words: [i32; 5] = [0, 2, 2, 5, 7];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let tables = [StagedTable {
        buffer: BufferIx(1),
        offset: 0,
        bytes: &bytes,
    }];
    let (bounds, guards) = (
        [linear(4, &[]), linear(9, &[])],
        [affine(&GUARDS[0].1), affine(&GUARDS[1].1)],
    );
    let term = affine(&(0, &[], &[]));
    let range = FactBox {
        bounds: &bounds,
        guards: &guards,
        term: &term,
        params: &[],
        tables: &tables,
    };
    let room: Vec<_> = (0..4).map(|run| range.room(&mut vec![run], 9)).collect();
    assert_eq!(room, [(0, 2), (2, 2), (2, 5), (5, 7)]);
    let by_place = [affine(&GUARDS[5].1)];
    let whole = FactBox {
        guards: &by_place,
        ..range
    };
    assert_eq!(
        whole.room(&mut vec![1], 9),
        (0, 9),
        "a word that reads the place gives no room"
    );
    assert_eq!(whole.room(&mut vec![1], 0), (0, 0));
}

/// **A guard that reads the place by a table leaves the others their room**, if the table has a
/// word for each place. A place without a word has to be asked, and is refused there.
#[test]
fn a_word_at_the_place_leaves_the_others_their_room() {
    let words: [i32; 14] = [0, 2, 2, 5, 7, 3, 1, 0, 1, 2, 0, 9, 4, 4];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let rooms = |many: usize| -> Vec<_> {
        let tables = [StagedTable {
            buffer: BufferIx(1),
            offset: 0,
            bytes: &bytes[..4 * many],
        }];
        let range = FactBox {
            bounds: &[linear(4, &[]), linear(9, &[])],
            guards: &[
                affine(&GUARDS[5].1),
                affine(&GUARDS[0].1),
                affine(&GUARDS[1].1),
            ],
            term: &affine(&(0, &[], &[])),
            params: &[],
            tables: &tables,
        };
        (0..4).map(|run| range.room(&mut vec![run], 9)).collect()
    };
    assert_eq!(rooms(14), [(0, 2), (2, 2), (2, 5), (5, 7)]);
    assert_eq!(rooms(13), [(0, 9); 4], "the last place has no word");
}
