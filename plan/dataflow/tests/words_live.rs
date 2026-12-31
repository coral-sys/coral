//! The slice's guard words have values where the carried facts hold
//! (`words_live::check_guards_live`), on a served plan's shapes, scaled down (as in
//! `words_reindex.rs` of coral-plan-verifier): the attention read's guard reads `len[s]`, which the
//! upload unit's `AllHold` fact covers for `s < 4`. Each refusal changes one thing in the honest
//! data.
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::words_live::*;

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

use VarData::Dim as D;
use coral_spec::model::value::WordKindData;

#[allow(non_snake_case)]
fn P(p: u64) -> VarData {
    VarData::Param(ParamIx(p))
}

const TABLE: u64 = 0;
const POOL: u64 = 1;

/// Parameter 0 is the request count S (1 to 4). The table and the pool are two allocations.
fn frame() -> FrameData {
    FrameData {
        params: vec![(1, 4)],
        allocs: vec![
            AllocData {
                device: 0,
                tiles: vec![lin(4096, vec![])],
            },
            AllocData {
                device: 0,
                tiles: vec![lin(65536, vec![])],
            },
        ],
        buffers: vec![
            BufferData {
                alloc: 0,
                first: 0,
                count: 1,
            },
            BufferData {
                alloc: 1,
                first: 0,
                count: 1,
            },
        ],
    }
}

fn word(buf: u64, index: LinearData, kind: WordKindData) -> WordData {
    WordData {
        buffer: BufferIx(buf),
        index,
        kind,
    }
}

/// The attention read: `(t, s, p, e)` over `[2, S, 4, 8]`, rows where `p < len[s]` (no cell words
/// needed here).
fn slice_view() -> ViewData {
    ViewData {
        rank: 4,
        bounds: vec![
            lin(2, vec![]),
            lin(0, vec![(1, P(0))]),
            lin(4, vec![]),
            lin(8, vec![]),
        ],
        guards: vec![AffineData {
            linear: lin(-1, vec![(-1, D(2))]),
            words: vec![(1, word(TABLE, lin(0, vec![(1, D(1))]), WordKindData::U32))],
        }],
        cells: vec![],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// The upload unit's fact: `len[s] >= 0` for `s < 4` (no guards; the conclusion reads the word).
fn len_fact(n: i64, buf: u64) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(n, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, word(buf, lin(0, vec![(1, D(0))]), WordKindData::U32))],
        },
    }
}

/// The fact's coordinate is the slice's `s` (D1). Goal 1 (`4 - 1 - s >= 0`) is the slice's box fact
/// 3 (`S - 1 - s`) plus parameter fact 9 (`4 - S`), numbered for the slice without guards (box
/// facts 0 to 7, then parameter 0's two).
fn live_entry() -> FactInstanceData {
    FactInstanceData {
        fact: 0,
        map: ReindexData {
            sig: vec![lin(0, vec![(1, D(1))])],
            hints: vec![
                MultipliersData {
                    pairs: vec![(1, 2)],
                },
                MultipliersData {
                    pairs: vec![(1, 3), (1, 9)],
                },
            ],
        },
    }
}

#[test]
fn guard_words_are_live_from_the_upload_fact() {
    let va = slice_view();
    assert!(check_guards_live(
        &va,
        &vec![len_fact(4, TABLE)],
        &vec![live_entry()],
        &frame()
    ));
}

#[test]
fn fact_over_fewer_requests_than_the_slice_is_refused() {
    let va = slice_view();
    assert!(!check_guards_live(
        &va,
        &vec![len_fact(2, TABLE)],
        &vec![live_entry()],
        &frame()
    ));
}

#[test]
fn fact_on_another_buffer_is_refused() {
    let va = slice_view();
    assert!(!check_guards_live(
        &va,
        &vec![len_fact(4, POOL)],
        &vec![live_entry()],
        &frame()
    ));
}

#[test]
fn guard_word_with_no_fact_is_refused() {
    let va = slice_view();
    assert!(!check_guards_live(
        &va,
        &vec![len_fact(4, TABLE)],
        &vec![],
        &frame()
    ));
}
