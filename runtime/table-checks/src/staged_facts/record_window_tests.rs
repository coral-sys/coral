//! The two words of a store that is read a window back are found by the plan's facts.
use super::record_window::{find_window, FactPlaces, BlockSpan, WindowWritePlan};
use super::record_writer::CellsWritePlan;
use coral_plan_dataflow::block_table::Column;
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::model::value::WordKindData::I32;

/// The one block, all of 32-bit words: each table's first word.
const BLOCK: BufferIx = BufferIx(1);
const STARTS: i64 = 0;
const LENS: i64 = 10;
const FIRST: i64 = 20;
const LISTED: i64 = 30;
const LOW: i64 = 40;
const SLOTS: i64 = 50;
const WORDS: usize = 70;
/// The positions of a page, and the positions that a batch token reads.
const CELLS: i64 = 4;
const BACK: i64 = 5;
/// The class: batched requests and batch tokens. The record counts its own in parameters 0 and 1.
const REQUESTS: u32 = 4;
const TOKENS: u32 = 8;

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

/// Word `at` plus coordinate `d`.
fn word(at: i64, d: u64) -> WordData {
    WordData {
        buffer: BLOCK,
        index: linear(at, vec![(1, VarData::Dim(d))]),
        kind: I32,
    }
}

fn affine(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

/// Over the live requests, coordinate 0.
fn of_requests(conclusion: AffineData) -> AssertData {
    let bounds = vec![linear(0, vec![(1, VarData::Param(ParamIx(0)))])];
    AssertData::AllHold {
        rank: 1,
        bounds,
        guards: vec![],
        conclusion,
    }
}

/// Over a live batch token, coordinate 0, and its request, coordinate 1, where `more` holds.
fn over_tokens(more: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    let live = |p| linear(0, vec![(1, VarData::Param(ParamIx(p)))]);
    let mut guards = vec![
        affine(
            linear(0, vec![(1, VarData::Dim(0))]),
            vec![(-1, word(STARTS, 1))],
        ),
        affine(
            linear(-1, vec![(-1, VarData::Dim(0))]),
            vec![(1, word(STARTS + 1, 1))],
        ),
    ];
    guards.extend(more);
    AssertData::AllHold {
        rank: 2,
        bounds: vec![live(1), live(0)],
        guards,
        conclusion,
    }
}

/// What the contracts of an attention say of a store whose first pages, `listed` and `low` lie at
/// words `first`, `listed` and `low`. The listed length is the length less the pages that left the
/// window. A batch token reads none of those pages and at most the window, and it reads the whole
/// window unless it reads from position 0 on.
fn facts(first: i64, listed: i64, low: i64) -> Vec<AssertData> {
    let none = || linear(0, vec![]);
    let by_request = |sign: i64, constant| linear(constant, vec![(sign, VarData::Dim(0))]);
    let tie = |s: i64| {
        affine(
            none(),
            vec![
                (s, word(listed, 0)),
                (-s, word(LENS, 0)),
                (s * CELLS, word(first, 0)),
            ],
        )
    };
    let kept = |s: i64, l| {
        affine(
            l,
            vec![
                (s, word(LENS, 1)),
                (-s, word(STARTS + 1, 1)),
                (-s, word(low, 0)),
            ],
        )
    };
    vec![
        of_requests(affine(none(), vec![(1, word(first, 0))])),
        of_requests(tie(-1)),
        of_requests(tie(1)),
        over_tokens(
            vec![],
            affine(none(), vec![(1, word(low, 0)), (-CELLS, word(first, 1))]),
        ),
        over_tokens(
            vec![affine(linear(-1, vec![]), vec![(1, word(low, 0))])],
            kept(1, by_request(1, 1 - BACK)),
        ),
        over_tokens(vec![], kept(-1, by_request(-1, BACK - 1))),
    ]
}

/// The writer of the store's cells whose first pages start at word `first`.
fn cells(first: Option<i64>) -> CellsWritePlan {
    let at = |word: i64| 4 * word as usize;
    CellsWritePlan {
        starts_at: at(STARTS),
        lens_at: at(LENS),
        slots_at: at(SLOTS),
        kind: I32,
        slot_kind: I32,
        requests: REQUESTS,
        tokens: TOKENS,
        cells: CELLS as u32,
        first_at: first.map(at),
    }
}

/// The facts name the block's copy on the GPU, which has all its bytes. The other buffer has other
/// bytes.
fn places(start: usize) -> [BlockSpan; 2] {
    let len = 4 * WORDS;
    [
        BlockSpan {
            buffer: BufferIx(9),
            start: 0,
            end: start,
        },
        BlockSpan {
            buffer: BLOCK,
            start,
            end: start + len,
        },
    ]
}

/// `find_window`, where no plugin has a table.
fn window_in(
    facts: &[AssertData],
    spans: &[BlockSpan],
    store: usize,
    w: &CellsWritePlan,
) -> Option<WindowWritePlan> {
    let plugin = &[];
    find_window(facts, FactPlaces { spans, plugin }, store, w)
}

/// The first words of `listed` and `low`, and the window, that `facts` name for the store with the
/// cells `w`.
fn found(facts: &[AssertData], w: &CellsWritePlan) -> Option<(i64, i64, u32)> {
    let x = window_in(facts, &places(0), 3, w)?;
    assert!(matches!((x.store, x.listed.1, x.low.1), (3, I32, I32)));
    Some((x.listed.0 as i64 / 4, x.low.0 as i64 / 4, x.back))
}

#[test]
fn the_words_are_found_by_what_the_facts_say() {
    let here = Some((LISTED, LOW, BACK as u32));
    let mut all = facts(FIRST, LISTED, LOW);
    assert_eq!(found(&all, &cells(Some(FIRST))), here);
    // The order of the facts, and of the words in each, does not matter.
    all.reverse();
    for a in &mut all {
        if let AssertData::AllHold { conclusion, .. } = a {
            conclusion.words.reverse();
        }
    }
    assert_eq!(found(&all, &cells(Some(FIRST))), here);
}

/// Two stores share the starts and the lengths. Each has its own first pages, and these tell its
/// own two words.
#[test]
fn two_stores_have_their_own_words() {
    let mut all = facts(FIRST + 5, LISTED + 5, LOW + 20);
    all.extend(facts(FIRST, LISTED, LOW));
    assert_eq!(
        found(&all, &cells(Some(FIRST))),
        Some((LISTED, LOW, BACK as u32))
    );
    assert_eq!(
        found(&all, &cells(Some(FIRST + 5))),
        Some((LISTED + 5, LOW + 20, BACK as u32))
    );
}

/// The block of a plan with two parts: the store's tables lie after the other part's bytes, and so
/// do its two words.
#[test]
fn the_words_lie_where_the_part_lies() {
    let all = facts(FIRST, LISTED, LOW);
    let w = cells(Some(FIRST));
    let second_table = CellsWritePlan {
        starts_at: 64 + w.starts_at,
        lens_at: 64 + w.lens_at,
        slots_at: 64 + w.slots_at,
        first_at: w.first_at.map(|x| 64 + x),
        ..w
    };
    let x = window_in(&all, &places(64), 0, &second_table).unwrap();
    assert_eq!(
        (x.listed.0, x.low.0),
        (64 + 4 * LISTED as usize, 64 + 4 * LOW as usize)
    );
    assert!(
        window_in(&all, &places(64), 0, &w).is_none(),
        "tables of another place"
    );
    // A block that ends inside `low`, and one whose copy is not listed.
    let [other, mut short] = places(64);
    short.end = 64 + 4 * (LOW as usize + TOKENS as usize) - 1;
    assert!(window_in(&all, &[other, short], 0, &second_table).is_none());
    assert!(window_in(&all, &[other], 0, &second_table).is_none());
}

#[test]
fn words_that_no_fact_names_are_not_found() {
    let all = || facts(FIRST, LISTED, LOW);
    assert_eq!(
        found(&all(), &cells(None)),
        None,
        "a store that lists all its pages"
    );
    assert_eq!(
        found(&all(), &cells(Some(FIRST + 1))),
        None,
        "the first pages of nobody"
    );
    assert_eq!(
        found(
            &all(),
            &CellsWritePlan {
                cells: 8,
                ..cells(Some(FIRST))
            }
        ),
        None,
        "pages of another size"
    );
    for needed in [2, 3, 5] {
        let mut some = all();
        some.remove(needed);
        assert_eq!(
            found(&some, &cells(Some(FIRST))),
            None,
            "without fact {needed}"
        );
    }
}

/// **A plugin's word with the facts of one of the two is not taken for it**, and the facts of the
/// engine's own, behind the plugin's, still name them.
#[test]
fn a_plugins_words_are_its_own() {
    let column = |at: i64, n| Column {
        at: 4 * at as usize,
        step: 4,
        n,
        kind: I32,
    };
    let w = cells(Some(FIRST));
    let (first, second) = (
        facts(FIRST, LISTED, LOW),
        facts(FIRST, LISTED + 5, LOW + 20),
    );
    let both = [first, second].concat();
    let found = |plugin: &[Column]| {
        let spans = &places(0);
        let x = find_window(&both, FactPlaces { spans, plugin }, 0, &w)?;
        Some((x.listed.0 as i64 / 4, x.low.0 as i64 / 4))
    };
    assert_eq!(found(&[]), Some((LISTED, LOW)));
    let (listed, low) = (column(LISTED, 4), column(LOW, 8));
    assert_eq!(found(&[listed]), Some((LISTED + 5, LOW)));
    assert_eq!(found(&[low]), Some((LISTED, LOW + 20)));
    assert_eq!(found(&[listed, low]), Some((LISTED + 5, LOW + 20)));
    assert_eq!(found(&[listed, column(LISTED + 5, 4)]), None);
}
