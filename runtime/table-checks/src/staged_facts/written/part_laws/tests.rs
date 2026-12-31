//! A GPU's part of a fact that a law gives is given too, and no fact that asks more or of other
//! rows is.
use super::super::super::record_check::InboxPart;
use super::super::count_laws::CountLaw;
use super::super::laws::{IndexSum, IndexedLaw, IndexedWordSum, WordPlace};
use super::*;
use coral_plan_ir::data::{AffineData, LinearData, VarData, WordData};
use coral_plan_ir::ids::BufferIx;
use coral_spec::model::value::WordKindData::I32;

/// The part of the block that the upload copies, and where its bytes are afterwards.
const PART: usize = 4096;
const DEV: BufferIx = BufferIx(1);
/// The record's rows are parameter 0, and those of GPU `q` of four, each with 128 at the most,
/// parameter 4 + `q`.
const ROWS: u64 = 0;
const THIRD: u64 = 6;
/// The table's first word in the part.
const TABLE: i64 = 64;
/// The most that a row's word is.
const MOST: i64 = 9;

fn upload() -> BlockUpload {
    BlockUpload {
        unit: 0,
        contract: 0,
        part: InboxPart {
            buffer: BufferIx(9),
            start: PART,
            end: PART + 8192,
        },
        slot: BufferIx(2),
        dev: DEV,
        from: vec![],
        like: None,
    }
}

/// `most` less the word at row `t` + `first`, for each row `t` that parameter `p` counts, is not
/// below 0.
fn at_most(p: u64, first: i64, most: i64) -> AssertData {
    let linear = |constant, terms| LinearData {
        constant,
        terms,
        stride_terms: vec![],
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![linear(0, vec![(1, VarData::Param(ParamIx(p)))])],
        guards: vec![],
        conclusion: AffineData {
            linear: linear(most, vec![]),
            words: vec![(
                -1,
                WordData {
                    buffer: DEV,
                    index: linear(TABLE + first, vec![(1, VarData::Dim(0))]),
                    kind: I32,
                },
            )],
        },
    }
}

/// The one law of the table, and the counts of the four GPUs.
fn laws() -> Laws {
    let row = |c, d, by| IndexSum { c, d, by };
    let counts = (0..4)
        .map(|q| CountLaw {
            tokens_param: ROWS,
            count_param: 4 + q,
            from: 128 * q as i64,
            each: 128,
        })
        .collect();
    Laws {
        lines: vec![IndexedLaw {
            count: row(0, 0, Some((1, ROWS))),
            line: IndexedWordSum {
                sum: row(MOST, 0, None),
                words: vec![(
                    -1,
                    WordPlace {
                        from: PART + 4 * TABLE as usize,
                        kind: I32,
                        room: 512,
                        at: row(0, 1, None),
                    },
                )],
            },
        }],
        onces: vec![],
        guarded: vec![],
        aparts: vec![],
        pairs: vec![],
        counts,
    }
}

/// The same of the `n` rows from row `first` on, whatever any GPU counts.
fn at_most_of(n: i64, first: i64, most: i64) -> AssertData {
    let AssertData::AllHold {
        rank,
        guards,
        conclusion,
        ..
    } = at_most(ROWS, first, most)
    else {
        unreachable!("`at_most` makes an `AllHold`")
    };
    AssertData::AllHold {
        rank,
        bounds: vec![LinearData {
            constant: n,
            terms: vec![],
            stride_terms: vec![],
        }],
        guards,
        conclusion,
    }
}

/// `laws` with the one law for all 512 rows that the table has room for.
fn laws_of_the_table() -> Laws {
    let mut l = laws();
    l.lines[0].count = IndexSum {
        c: 512,
        d: 0,
        by: None,
    };
    l
}

#[test]
fn a_gpus_part_of_a_law_is_given() {
    let (u, l) = (upload(), laws());
    assert!(is_covered(&at_most(ROWS, 0, MOST), &u, &l), "all rows");
    for q in 0..4 {
        let part = at_most(4 + q, 128 * q as i64, MOST);
        assert!(!is_covered(&part, &u, &l), "GPU {q}: no law of its own");
        assert!(is_part_covered(&part, &u, &l), "GPU {q}");
    }
}

#[test]
fn a_fixed_number_of_rows_from_a_gpus_first_one_is_given() {
    let (u, l) = (upload(), laws_of_the_table());
    for q in 1..4 {
        let part = at_most_of(128, 128 * q, MOST);
        assert!(!is_covered(&part, &u, &l), "GPU {q}: no law of its own");
        assert!(is_part_covered(&part, &u, &l), "GPU {q}");
    }
    let refused = [
        ("a row behind the table", at_most_of(129, 384, MOST)),
        ("no GPU's first row", at_most_of(512, 100, MOST)),
        ("a smaller word", at_most_of(128, 384, MOST - 1)),
    ];
    for (why, a) in &refused {
        assert!(!is_part_covered(a, &u, &l), "{why}");
    }
    let part = at_most_of(128, 384, MOST);
    assert!(
        !is_part_covered(&part, &u, &laws()),
        "a law of the record's rows alone"
    );
}

#[test]
fn a_fact_that_is_no_part_is_not_given() {
    let (u, l) = (upload(), laws());
    let refused = [
        ("the rows from another one on", at_most(THIRD, 257, MOST)),
        ("the neighbour's rows", at_most(THIRD, 384, MOST)),
        ("a smaller word", at_most(THIRD, 256, MOST - 1)),
        ("all rows, named as a GPU's", at_most(ROWS, 256, MOST)),
    ];
    for (why, a) in &refused {
        assert!(!is_part_covered(a, &u, &l), "{why}");
    }
    let part = at_most(THIRD, 256, MOST);
    let none = Laws {
        counts: vec![],
        ..laws()
    };
    assert!(
        !is_part_covered(&part, &u, &none),
        "no GPU counts these rows"
    );
    let lawless = Laws {
        lines: vec![],
        ..laws()
    };
    assert!(
        !is_part_covered(&part, &u, &lawless),
        "no law gives the whole"
    );
}
