//! The facts of a row table and a page table: true ones pass, and each way to break one is refused
//! by name.
use coral_plan_ir::data::{AffineData, AssertData, FamilyData, LinearData, VarData, WordData};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use vstd::prelude::Ghost;

use super::{
    facts_decided, facts_hold, FactCause, FactFault, FactScratch, StagedTable, Upload, VALUE_CAP,
};
use coral_plan_ir::data::kind_width;

/// An upload of `tables`, where the facts `before` held before it.
fn upload<'a>(
    params: &'a [i64],
    tables: &'a [StagedTable<'a>],
    before: &'a [AssertData],
) -> Upload<'a> {
    Upload {
        params,
        tables,
        before,
        needs_proof: &[],
        start: Ghost::assume_new(),
        end: Ghost::assume_new(),
        args: Ghost::assume_new(),
    }
}

const SLOT: BufferIx = BufferIx(3);
const STARTS_AT: u64 = 64;

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: Vec::new(),
    }
}

/// The word of the table at byte `at` for row `d0 + shift`.
fn word(at: u64, shift: i64, kind: WordKindData) -> WordData {
    WordData {
        buffer: SLOT,
        index: linear(
            at as i64 / kind_width(&kind) as i64 + shift,
            vec![(1, VarData::Dim(0))],
        ),
        kind,
    }
}

fn live() -> Vec<LinearData> {
    vec![linear(0, vec![(1, VarData::Param(ParamIx(0)))])]
}

fn page() -> WordData {
    word(0, 0, WordKindData::I64)
}

/// For every live row with a page: the page is below parameter 1, and no two such pages are equal.
/// For every live row: the starts do not fall.
fn facts() -> Vec<AssertData> {
    let has_page = || {
        vec![AffineData {
            linear: linear(0, vec![]),
            words: vec![(1, page())],
        }]
    };
    vec![
        AssertData::AllHold {
            rank: 1,
            bounds: live(),
            guards: has_page(),
            conclusion: AffineData {
                linear: linear(-1, vec![(1, VarData::Param(ParamIx(1)))]),
                words: vec![(-1, page())],
            },
        },
        AssertData::Distinct {
            rank: 1,
            bounds: live(),
            guards: has_page(),
            value: AffineData {
                linear: linear(0, vec![]),
                words: vec![(1, page())],
            },
        },
        AssertData::AllHold {
            rank: 1,
            bounds: live(),
            guards: vec![],
            conclusion: AffineData {
                linear: linear(0, vec![]),
                words: vec![
                    (1, word(STARTS_AT, 1, WordKindData::I32)),
                    (-1, word(STARTS_AT, 0, WordKindData::I32)),
                ],
            },
        },
    ]
}

fn check(
    facts: &[AssertData],
    params: &[i64],
    pages: &[i64],
    starts: &[i32],
    scratch: &mut FactScratch,
) -> Result<(), FactFault> {
    let pages: Vec<u8> = pages.iter().flat_map(|p| p.to_le_bytes()).collect();
    let starts: Vec<u8> = starts.iter().flat_map(|s| s.to_le_bytes()).collect();
    let tables = [
        StagedTable {
            buffer: SLOT,
            offset: 0,
            bytes: &pages,
        },
        StagedTable {
            buffer: SLOT,
            offset: STARTS_AT,
            bytes: &starts,
        },
    ];
    facts_hold(facts, &upload(params, &tables, &[]), scratch)
}

fn fault(fact: usize, point: &[i64], cause: FactCause) -> Result<(), FactFault> {
    Err(FactFault {
        fact,
        point: point.to_vec(),
        cause,
    })
}

#[test]
fn true_facts_pass_and_scratch_is_reused() {
    let mut s = FactScratch::new();
    for _ in 0..3 {
        assert_eq!(
            check(
                &facts(),
                &[4, 10],
                &[7, -1, 9, -1],
                &[0, 2, 2, 5, 9],
                &mut s
            ),
            Ok(())
        );
    }
    assert_eq!(
        check(&facts(), &[0, 0], &[], &[], &mut s),
        Ok(()),
        "no live row, no word read"
    );
}

#[test]
fn a_false_fact_is_refused_at_its_row() {
    let mut s = FactScratch::new();
    assert_eq!(
        check(&facts(), &[3, 10], &[7, 10, 9], &[0, 1, 2, 3], &mut s),
        fault(0, &[1], FactCause::False)
    );
    assert_eq!(
        check(&facts(), &[3, 10], &[7, 8, 9], &[0, 5, 4, 6], &mut s),
        fault(2, &[1], FactCause::False)
    );
}

#[test]
fn a_repeated_page_is_refused_and_leaves_no_mark() {
    let mut s = FactScratch::new();
    assert_eq!(
        check(&facts(), &[3, 10], &[7, 9, 7], &[0, 1, 2, 3], &mut s),
        fault(1, &[2], FactCause::Repeated)
    );
    assert_eq!(
        check(&facts(), &[3, 10], &[7, 9, 8], &[0, 1, 2, 3], &mut s),
        Ok(())
    );
}

#[test]
fn a_word_that_is_not_staged_is_refused() {
    let mut s = FactScratch::new();
    assert_eq!(
        check(&facts(), &[4, 10], &[7, 8, 9], &[0, 1, 2, 3, 4], &mut s),
        fault(0, &[3], FactCause::NotProved)
    );
    assert_eq!(
        check(&facts(), &[3, 10], &[7, 8, 9], &[0, 1, 2], &mut s),
        fault(2, &[2], FactCause::NotProved)
    );
    assert_eq!(
        check(&facts(), &[1], &[7], &[0, 1], &mut s),
        fault(0, &[0], FactCause::NoValue),
        "no parameter 1"
    );
}

#[test]
fn a_sum_past_64_bits_is_refused() {
    let fact = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: linear(1, vec![(1, VarData::Param(ParamIx(0)))]),
            words: vec![],
        },
    };
    let mut s = FactScratch::new();
    assert_eq!(
        check(&[fact], &[i64::MAX], &[], &[], &mut s),
        fault(0, &[], FactCause::NoValue)
    );
}

#[test]
fn a_page_past_the_cap_is_refused() {
    let mut s = FactScratch::new();
    let r = check(&facts(), &[1, i64::MAX], &[VALUE_CAP], &[0, 1], &mut s);
    assert_eq!(r, fault(1, &[0], FactCause::Value));
}

/// Words of every kind decode as the core reads them: the fact `word - parameter 0 = 0`, both ways.
#[test]
fn words_of_every_kind_decode() {
    let bytes = [0xfeu8, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
    let kinds = [
        (WordKindData::U8, Some(0xfe)),
        (WordKindData::U32, Some(0xffff_fffe)),
        (WordKindData::I32, Some(-2)),
        (WordKindData::I64, Some(-2)),
        (WordKindData::U64, None),
    ];
    for (kind, want) in kinds {
        let w = || WordData {
            buffer: SLOT,
            index: linear(0, vec![]),
            kind,
        };
        let side = |c: i64| AssertData::AllHold {
            rank: 0,
            bounds: vec![],
            guards: vec![],
            conclusion: AffineData {
                linear: linear(0, vec![(-c, VarData::Param(ParamIx(0)))]),
                words: vec![(c, w())],
            },
        };
        let tables = [StagedTable {
            buffer: SLOT,
            offset: 0,
            bytes: &bytes,
        }];
        let mut s = FactScratch::new();
        let r = facts_hold(
            &[side(1), side(-1)],
            &upload(&[want.unwrap_or(0)], &tables, &[]),
            &mut s,
        );
        assert_eq!(r.is_ok(), want.is_some());
    }
}

/// Measures the cost of a step's check: 3 facts over 32, 128 and 512 rows. Run with `--release
/// --ignored --nocapture`.
#[test]
#[ignore = "a measurement, not a check"]
fn cost_of_a_step() {
    for requests in [32i64, 128, 512] {
        let pages: Vec<u8> = (0..requests)
            .flat_map(|p| (p * 97 % 8192).to_le_bytes())
            .collect();
        let starts: Vec<u8> = (0..=requests as i32)
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let facts = {
            let mut f = facts();
            if let AssertData::AllHold { conclusion, .. } = &mut f[2] {
                for (_, w) in &mut conclusion.words {
                    w.buffer = BufferIx(4);
                }
            }
            f
        };
        let tables = [
            StagedTable {
                buffer: SLOT,
                offset: 0,
                bytes: &pages,
            },
            StagedTable {
                buffer: BufferIx(4),
                offset: STARTS_AT,
                bytes: &starts,
            },
        ];
        let mut s = FactScratch::new();
        let params = [requests, 8192];
        let n = 2000;
        assert_eq!(
            facts_hold(&facts, &upload(&params, &tables, &[]), &mut s),
            Ok(())
        );
        let start = std::time::Instant::now();
        for _ in 0..n {
            let r = facts_hold(&facts, &upload(&params, &tables, &[]), &mut s);
            assert_eq!(std::hint::black_box(r), Ok(()));
        }
        println!(
            "{requests} rows: {:.2} us",
            start.elapsed().as_secs_f64() * 1e6 / n as f64
        );
    }
}

const ENTRIES: i64 = 8192;

/// The block table's two facts over `reqs` requests: every entry is the number of one of `pages`
/// pages.
fn table_facts(reqs: i64) -> Vec<AssertData> {
    let entry = || WordData {
        buffer: SLOT,
        index: linear(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    };
    let fact = |constant: i64, terms: Vec<(i64, VarData)>, c: i64| AssertData::AllHold {
        rank: 1,
        bounds: vec![linear(ENTRIES * reqs, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: linear(constant, terms),
            words: vec![(c, entry())],
        },
    };
    vec![
        fact(0, vec![], 1),
        fact(-1, vec![(1, VarData::Param(ParamIx(0)))], -1),
    ]
}

/// Checks an update that stages `words` from entry `at` on, over a table whose facts held before.
fn update(
    words: &[i32],
    at: u64,
    before: &[AssertData],
    s: &mut FactScratch,
) -> Result<(), FactFault> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let tables = [StagedTable {
        buffer: SLOT,
        offset: 4 * at,
        bytes: &bytes,
    }];
    facts_hold(&table_facts(32), &upload(&[100], &tables, before), s)
}

#[test]
fn an_update_is_checked_on_its_words_alone() {
    let (mut s, before) = (FactScratch::new(), table_facts(32));
    assert_eq!(update(&[99, 0, 7], 8192, &before, &mut s), Ok(()));
    assert_eq!(
        update(&[99, -1], 8192, &before, &mut s),
        fault(0, &[8193], FactCause::False)
    );
    assert_eq!(
        update(&[99, 100], 8192, &before, &mut s),
        fault(1, &[8193], FactCause::False)
    );
}

#[test]
fn a_table_whose_facts_did_not_hold_before_is_evaluated_whole() {
    let mut s = FactScratch::new();
    assert_eq!(
        update(&[99, 0, 7], 8192, &[], &mut s),
        fault(0, &[0], FactCause::NotProved)
    );
    assert_eq!(
        update(&[99, 0, 7], 0, &table_facts(31), &mut s),
        fault(0, &[3], FactCause::NotProved),
        "another box"
    );
}

#[test]
fn part_of_a_word_or_another_buffer_is_refused() {
    let (mut s, before, bytes) = (FactScratch::new(), table_facts(32), [0u8; 8]);
    for (buffer, offset, len, cause) in [
        (SLOT, 2, 8, FactCause::NoValue),
        (SLOT, 0, 6, FactCause::NoValue),
        (BufferIx(4), 0, 8, FactCause::NotProved),
    ] {
        let tables = [StagedTable {
            buffer,
            offset,
            bytes: &bytes[..len],
        }];
        let r = facts_hold(&before, &upload(&[100], &tables, &before), &mut s);
        assert_eq!(r, fault(0, &[], cause));
    }
}

/// Measures the check of the block table at 32 requests (262,144 entries): the whole table, and an
/// update of 64 entries.
#[test]
#[ignore = "a measurement, not a check"]
fn cost_of_the_block_table() {
    let (mut s, facts) = (FactScratch::new(), table_facts(32));
    let bytes = vec![0u8; 4 * 32 * ENTRIES as usize];
    let whole = [StagedTable {
        buffer: SLOT,
        offset: 0,
        bytes: &bytes,
    }];
    let part = [StagedTable {
        buffer: SLOT,
        offset: 4096,
        bytes: &bytes[..256],
    }];
    for (name, tables, before, n) in [
        ("whole", &whole, &[][..], 20),
        ("update of 64", &part, &facts[..], 20000),
    ] {
        let start = std::time::Instant::now();
        for _ in 0..n {
            let r = facts_hold(&facts, &upload(&[100], tables, before), &mut s);
            assert_eq!(std::hint::black_box(r), Ok(()));
        }
        println!(
            "{name} rows: {:.2} us",
            start.elapsed().as_secs_f64() * 1e6 / n as f64
        );
    }
}

/// Sorts the facts without looking at memory: the staged words decide some, some carry over from
/// the unit's start, and some are left to a proof. Returns the last two lists.
fn decided(
    facts: &[AssertData],
    before: &[AssertData],
    params: &[i64],
    tables: &[StagedTable],
) -> Result<(Vec<usize>, Vec<usize>), FactFault> {
    facts_decided(facts, before, params, tables, &mut FactScratch::new())
        .map(|d| (d.carried, d.needs_proof))
}

#[test]
fn the_block_step_sorts_facts_by_what_the_staged_words_say() {
    let bytes: Vec<u8> = [99i32, 0, 7].iter().flat_map(|w| w.to_le_bytes()).collect();
    let update = [StagedTable {
        buffer: SLOT,
        offset: 4 * 8192,
        bytes: &bytes,
    }];
    // An update over a table whose facts held at the unit's start: both are carried.
    assert_eq!(
        decided(&table_facts(32), &table_facts(32), &[100], &update),
        Ok((vec![0, 1], vec![]))
    );
    // Without the facts at the start, these facts read words that the upload does not stage, so
    // they are left to a proof.
    assert_eq!(
        decided(&table_facts(32), &[], &[100], &update),
        Ok((vec![], vec![0, 1]))
    );
    // The whole table is staged: the staged words decide both facts, so they are in neither list.
    let whole = vec![0u8; 4 * ENTRIES as usize];
    let all = [StagedTable {
        buffer: SLOT,
        offset: 0,
        bytes: &whole,
    }];
    assert_eq!(
        decided(&table_facts(1), &[], &[100], &all),
        Ok((vec![], vec![]))
    );
    // An `Apart` fact of two families of one coordinate is evaluated. One with a family of more
    // coordinates, like a cache write's, is left to a proof.
    assert_eq!(
        decided(&[apart(0, 1)], &[], &[1], &[]),
        Ok((vec![], vec![]))
    );
    assert_eq!(
        decided(&[apart_of_pages()], &[], &[1], &[]),
        Ok((vec![], vec![0]))
    );
}

#[test]
fn a_carried_fact_that_a_staged_word_breaks_is_refused_in_the_block_step() {
    let bytes: Vec<u8> = [99i32, 100].iter().flat_map(|w| w.to_le_bytes()).collect();
    let update = [StagedTable {
        buffer: SLOT,
        offset: 4 * 8192,
        bytes: &bytes,
    }];
    assert_eq!(
        decided(&table_facts(32), &table_facts(32), &[100], &update),
        fault(1, &[8193], FactCause::False).map(|_| (vec![], vec![]))
    );
}

/// An `Apart` fact over the live rows, with these constant values on its two sides.
fn apart(left: i64, right: i64) -> AssertData {
    let family = |c| coral_plan_ir::data::FamilyData {
        rank: 1,
        bounds: live(),
        guards: vec![],
        value: AffineData {
            linear: linear(c, vec![]),
            words: vec![],
        },
    };
    AssertData::Apart {
        left: family(left),
        right: family(right),
    }
}

/// The same with a second coordinate in its second family, as a cache write's fact has one for its
/// pages. The engine does not evaluate it.
fn apart_of_pages() -> AssertData {
    let mut fact = apart(0, 1);
    if let AssertData::Apart { right, .. } = &mut fact {
        right.rank = 2;
        right.bounds.extend(live());
    }
    fact
}

/// An `Apart` fact that the engine does not evaluate passes at a listed position and is refused by
/// name at any other.
#[test]
fn an_apart_fact_of_pages_passes_only_where_it_is_listed_as_proved() {
    let mut s = FactScratch::new();
    let facts = [apart_of_pages(), apart_of_pages()];
    let mut run = |proved: &[usize]| {
        facts_hold(
            &facts,
            &Upload {
                needs_proof: proved,
                ..upload(&[1], &[], &[])
            },
            &mut s,
        )
    };
    assert_eq!(run(&[]), fault(0, &[], FactCause::NotProved));
    assert_eq!(run(&[0]), fault(1, &[], FactCause::NotProved));
    assert_eq!(run(&[1, 7]), fault(0, &[], FactCause::NotProved));
    assert_eq!(run(&[1, 0]), Ok(()));
}

/// An `Apart` fact of two families of one coordinate is evaluated: a value that both have refuses
/// it, listed or not.
#[test]
fn an_apart_fact_of_rows_is_evaluated_and_no_list_switches_it_off() {
    let mut s = FactScratch::new();
    let mut run = |fact, proved: &[usize]| {
        facts_hold(
            &[fact],
            &Upload {
                needs_proof: proved,
                ..upload(&[2], &[], &[])
            },
            &mut s,
        )
    };
    assert_eq!(run(apart(0, 1), &[]), Ok(()));
    assert_eq!(run(apart(1, 1), &[]), fault(0, &[0], FactCause::Repeated));
    assert_eq!(run(apart(1, 1), &[0]), fault(0, &[0], FactCause::Repeated));
    assert_eq!(
        run(apart(0, 1), &[]),
        Ok(()),
        "no mark of the fact before is left"
    );
}

/// Listing any other fact does not switch off its check.
#[test]
fn a_listed_fact_that_is_not_apart_is_still_evaluated() {
    let mut s = FactScratch::new();
    let pages: Vec<u8> = [7i64, 10, 9].iter().flat_map(|p| p.to_le_bytes()).collect();
    let tables = [StagedTable {
        buffer: SLOT,
        offset: 0,
        bytes: &pages,
    }];
    let r = facts_hold(
        &facts(),
        &Upload {
            needs_proof: &[0, 1, 2],
            ..upload(&[3, 10], &tables, &[])
        },
        &mut s,
    );
    assert_eq!(r, fault(0, &[1], FactCause::False));
}

/// A plan's condition on its own parameters, here START <= END, needs no word: it is checked on the
/// integers alone.
#[test]
fn a_condition_on_the_parameters_alone_is_checked() {
    let mut s = FactScratch::new();
    let ordered = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: linear(
                0,
                vec![
                    (1, VarData::Param(ParamIx(1))),
                    (-1, VarData::Param(ParamIx(0))),
                ],
            ),
            words: vec![],
        },
    };
    let facts = [ordered];
    let mut run = |params: &[i64]| facts_hold(&facts, &upload(params, &[], &[]), &mut s);
    assert_eq!(run(&[3, 7]), Ok(()));
    assert_eq!(run(&[7, 7]), Ok(()));
    assert_eq!(run(&[8, 7]), fault(0, &[], FactCause::False));
    assert_eq!(run(&[8]), fault(0, &[], FactCause::NoValue));
    assert_eq!(
        run(&[i64::MIN, i64::MAX]),
        fault(0, &[], FactCause::NoValue)
    );
}

/// A fact about the block table, which stays on the device, and a staged length: `table[0] <=
/// length[0]`, for one live row.
fn over_a_kept_table() -> AssertData {
    let kept = WordData {
        buffer: BufferIx(9),
        index: linear(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    };
    AssertData::AllHold {
        rank: 1,
        bounds: live(),
        guards: vec![],
        conclusion: AffineData {
            linear: linear(0, vec![]),
            words: vec![(1, word(STARTS_AT, 0, WordKindData::I32)), (-1, kept)],
        },
    }
}

/// A fact that reads a word that this upload does not stage passes only if the engine has proved
/// it, and is refused at that word otherwise. If the word is staged, the fact is evaluated again.
#[test]
fn a_fact_over_a_table_that_is_not_staged_passes_only_as_proved() {
    let mut s = FactScratch::new();
    let (facts, five, six) = (
        [over_a_kept_table()],
        5i32.to_le_bytes(),
        6i32.to_le_bytes(),
    );
    let mut run = |proved: &[usize], kept: &[&[u8]]| {
        let mut tables = vec![StagedTable {
            buffer: SLOT,
            offset: STARTS_AT,
            bytes: &five,
        }];
        tables.extend(kept.iter().map(|bytes| StagedTable {
            buffer: BufferIx(9),
            offset: 0,
            bytes,
        }));
        facts_hold(
            &facts,
            &Upload {
                needs_proof: proved,
                ..upload(&[1], &tables, &[])
            },
            &mut s,
        )
    };
    assert_eq!(run(&[], &[]), fault(0, &[0], FactCause::NotProved));
    assert_eq!(run(&[0], &[]), Ok(()));
    assert_eq!(run(&[], &[&five]), Ok(()));
    assert_eq!(
        run(&[0], &[&six]),
        fault(0, &[0], FactCause::False),
        "staged and false: the list does not help"
    );
}

/// The facts of a step that keeps a state after each batch token, over 8 requests of 1 to 4 batch
/// tokens. A request has at most 4. Word `4 r + j` is at least 1 if request `r` has a batch token
/// `j`. The words that are at least 1 differ from each other, and each of them belongs to a batch
/// token that is there. The requests' starts come after the 32 words.
fn places() -> Vec<AssertData> {
    let start = |more| word(128, more, WordKindData::I32);
    let place = |constant| {
        let index = linear(0, vec![(4, VarData::Dim(0)), (1, VarData::Dim(1))]);
        AffineData {
            linear: linear(constant, vec![]),
            words: vec![(
                1,
                WordData {
                    buffer: SLOT,
                    index,
                    kind: WordKindData::I32,
                },
            )],
        }
    };
    let limits = || [live(), vec![linear(4, vec![])]].concat();
    let there = || AffineData {
        linear: linear(-1, vec![(-1, VarData::Dim(1))]),
        words: vec![(1, start(1)), (-1, start(0))],
    };
    let most = AffineData {
        linear: linear(4, vec![]),
        words: vec![(-1, start(1)), (1, start(0))],
    };
    vec![
        AssertData::AllHold {
            rank: 1,
            bounds: live(),
            guards: vec![],
            conclusion: most,
        },
        AssertData::AllHold {
            rank: 2,
            bounds: limits(),
            guards: vec![there()],
            conclusion: place(-1),
        },
        AssertData::Distinct {
            rank: 2,
            bounds: limits(),
            guards: vec![place(-1)],
            value: place(0),
        },
        AssertData::AllHold {
            rank: 2,
            bounds: limits(),
            guards: vec![place(-1)],
            conclusion: there(),
        },
    ]
}

/// What the check says of the words after `edit`. Request `r` has `runs[r]` batch tokens, and each
/// of them has a place of its own.
fn placed(runs: [i32; 8], edit: impl FnOnce(&mut Vec<i32>)) -> Result<(), FactFault> {
    let mut starts = vec![0];
    runs.iter()
        .for_each(|n| starts.push(starts[starts.len() - 1] + n));
    let mut to: Vec<i32> = (0..32)
        .map(|x| {
            if x % 4 < runs[x as usize / 4] {
                x + 1
            } else {
                0
            }
        })
        .collect();
    edit(&mut to);
    let bytes: Vec<u8> = to
        .iter()
        .chain(&starts)
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let tables = [StagedTable {
        buffer: SLOT,
        offset: 0,
        bytes: &bytes,
    }];
    facts_hold(
        &places(),
        &upload(&[8], &tables, &[]),
        &mut FactScratch::new(),
    )
}

/// Every record's words are judged like this before they are sent (`check_uploads` decides a fact
/// by the same steps), so no kernel runs with a wrong place.
#[test]
fn a_wrong_place_for_a_state_after_a_row_is_refused() {
    let runs = [1, 4, 2, 3, 1, 4, 2, 1];
    assert_eq!(placed(runs, |_| {}), Ok(()));
    assert_eq!(
        placed([4; 8], |_| {}),
        Ok(()),
        "every request has four rows"
    );
    // Request 0 has one batch token, and its second word names the place of request 1's first.
    assert_eq!(
        placed(runs, |to| to[1] = to[4]),
        fault(2, &[1, 0], FactCause::Repeated),
        "a missing row's word"
    );
    assert_eq!(
        placed(runs, |to| to[5] = to[4]),
        fault(2, &[1, 1], FactCause::Repeated),
        "two rows of one request"
    );
    assert_eq!(
        placed(runs, |to| to[1] = 40),
        fault(3, &[0, 1], FactCause::False),
        "a missing row with a free place"
    );
    assert_eq!(
        placed(runs, |to| to[9] = 0),
        fault(1, &[2, 1], FactCause::False),
        "a row without a place"
    );
    assert_eq!(
        placed([1, 5, 1, 3, 1, 4, 2, 1], |_| {}),
        fault(0, &[1], FactCause::False),
        "a fifth row"
    );
}

/// No state may go to a place that a request starts from, `from[r]`, whose words come after the
/// starts. There is one fact for each of a request's four words, with one coordinate on each side.
/// The same fact over all words at once is not evaluated, so a record with a right table would be
/// refused.
#[test]
fn a_state_at_a_place_that_a_request_starts_from_is_refused() {
    let value = |constant, index| AffineData {
        linear: linear(constant, vec![]),
        words: vec![(
            1,
            WordData {
                buffer: SLOT,
                index,
                kind: WordKindData::I32,
            },
        )],
    };
    let side =
        |bounds: Vec<LinearData>, index: &dyn Fn() -> LinearData, guarded: bool| FamilyData {
            rank: bounds.len() as u64,
            bounds,
            guards: if guarded {
                vec![value(-1, index())]
            } else {
                vec![]
            },
            value: value(0, index()),
        };
    let from = || {
        side(
            live(),
            &|| linear(32 + 9, vec![(1, VarData::Dim(0))]),
            false,
        )
    };
    let of_word = |j| AssertData::Apart {
        left: side(live(), &|| linear(j, vec![(4, VarData::Dim(0))]), true),
        right: from(),
    };
    let four: Vec<AssertData> = (0..4).map(of_word).collect();
    let limits = [live(), vec![linear(4, vec![])]].concat();
    let folded = AssertData::Apart {
        left: side(
            limits,
            &|| linear(0, vec![(4, VarData::Dim(0)), (1, VarData::Dim(1))]),
            true,
        ),
        right: from(),
    };
    // Each request has four batch tokens, with places 1 to 32 in all, and starts from one of the
    // places 33 to 40.
    let judged = |facts: &[AssertData], from: [i32; 8]| {
        let bytes: Vec<u8> = (1..=32)
            .chain([0; 9])
            .chain(from)
            .flat_map(|w: i32| w.to_le_bytes())
            .collect();
        let tables = [StagedTable {
            buffer: SLOT,
            offset: 0,
            bytes: &bytes,
        }];
        facts_hold(facts, &upload(&[8], &tables, &[]), &mut FactScratch::new())
    };
    let right = [33, 34, 35, 36, 37, 38, 39, 40];
    assert_eq!(judged(&four, right), Ok(()));
    // Request 7 starts from the place where request 1 leaves the state after its third batch token.
    let taken = judged(&four, [33, 34, 35, 36, 37, 38, 39, 7]).map_err(|e| (e.fact, e.cause));
    assert_eq!(taken, Err((2, FactCause::Repeated)));
    assert_eq!(
        judged(&[folded], right).map_err(|e| e.cause),
        Err(FactCause::NotProved)
    );
}
