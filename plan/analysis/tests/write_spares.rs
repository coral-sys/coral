//! What an event may write between the place where a fact was made and the place where it is read
//! (`write_spares`, `read_places`). The frame: one allocation of two tiles of 64 bytes, buffer
//! `BOTH` over both and `BEHIND` over the second alone, so byte 64 of the one is byte 0 of the
//! other; and two buffers of allocations of their own, `TABLE` and `AWAY`.
use coral_plan_analysis::overlap::refs_of;
use coral_plan_analysis::read_places::{reads_of_fact, reads_of_value};
use coral_plan_analysis::shared_answers::SharedAnswers;
use coral_plan_analysis::write_spares::check_event_spares_places;
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::Ghost;

const BOTH: u64 = 0;
const BEHIND: u64 = 1;
const TABLE: u64 = 2;
const AWAY: u64 = 3;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn aff(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

fn frame() -> FrameData {
    let alloc = |tiles: Vec<i64>| AllocData {
        tiles: tiles.into_iter().map(|n| lin(n, vec![])).collect(),
        device: 0,
    };
    let buffer = |alloc, first, count| BufferData {
        alloc,
        first,
        count,
    };
    FrameData {
        params: vec![],
        allocs: vec![alloc(vec![64, 64]), alloc(vec![64]), alloc(vec![64])],
        buffers: vec![
            buffer(0, 0, 2),
            buffer(0, 1, 1),
            buffer(1, 0, 1),
            buffer(2, 0, 1),
        ],
    }
}

/// Entry `at + p` of the table, `p` the point.
fn entry(at: i64) -> WordData {
    WordData {
        buffer: BufferIx(TABLE),
        index: lin(at, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    }
}

/// `n` cells of four bytes from byte `at` of buffer `b` on.
fn view(b: u64, at: i64, n: i64) -> ViewData {
    let cells = vec![CellData {
        buffer: BufferIx(b),
        offset: aff(lin(at, vec![(4, VarData::Dim(0))]), vec![]),
        width: 4,
    }];
    ViewData {
        rank: 1,
        bounds: vec![lin(n, vec![])],
        guards: vec![],
        cells: cells.clone(),
        write_units: cells,
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn stores(w: ViewData, int_pre: Vec<AssertData>) -> EventData {
    EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes: vec![w],
        int_pre,
        int_post: vec![],
    }
}

fn name(index: AffineData) -> TargetData {
    let zero = || aff(lin(0, vec![]), vec![]);
    TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: zero(),
        index,
        element: zero(),
        pin: None,
    }
}

fn value_spared(e: &EventData, v: &ViewData, t: &TargetData) -> bool {
    let places = reads_of_value(Ghost::assume_new(), v, t, Ghost::assume_new(), true);
    check_event_spares_places(
        &frame(),
        e,
        false,
        &refs_of(&e.int_pre),
        &places,
        &SharedAnswers::new(),
        &mut 0,
    )
}

fn fact_spared(e: &EventData, x: &AssertData) -> bool {
    let places = reads_of_fact(Ghost::assume_new(), x, true);
    check_event_spares_places(
        &frame(),
        e,
        false,
        &refs_of(&e.int_pre),
        &places,
        &SharedAnswers::new(),
        &mut 0,
    )
}

/// Two buffers over one tile are told apart by their bytes, counted from one start, whichever of
/// them is written.
#[test]
fn two_buffers_of_one_allocation_are_compared_from_one_start() {
    let plain = name(aff(lin(0, vec![]), vec![]));
    for (at, spared) in [(64 + 16, true), (64 + 12, false), (64, false), (0, true)] {
        let (far, near) = (view(BOTH, at, 4), view(BEHIND, 0, 4));
        assert_eq!(
            value_spared(&stores(far.clone(), vec![]), &near, &plain),
            spared,
            "byte {at} written"
        );
        assert_eq!(
            value_spared(&stores(near, vec![]), &far, &plain),
            spared,
            "byte {at} read"
        );
    }
}

/// A guard is read at every point of the box, so also where it does not hold: entries 0..4 of the
/// table.
#[test]
fn a_write_into_the_words_of_a_guard_is_refused() {
    let mut v = view(AWAY, 0, 4);
    v.guards = vec![aff(lin(0, vec![]), vec![(1, entry(0))])];
    let plain = name(aff(lin(0, vec![]), vec![]));
    assert!(!value_spared(
        &stores(view(TABLE, 12, 1), vec![]),
        &v,
        &plain
    ));
    assert!(value_spared(
        &stores(view(TABLE, 16, 1), vec![]),
        &v,
        &plain
    ));
}

/// The value's name is entry 4 + p: words lie at four times their number.
#[test]
fn a_write_into_the_words_of_a_name_is_refused() {
    let (v, t) = (
        view(AWAY, 0, 4),
        name(aff(lin(0, vec![]), vec![(1, entry(4))])),
    );
    assert!(!value_spared(&stores(view(TABLE, 16, 1), vec![]), &v, &t));
    assert!(!value_spared(&stores(view(TABLE, 28, 1), vec![]), &v, &t));
    assert!(value_spared(&stores(view(TABLE, 32, 1), vec![]), &v, &t));
    assert!(value_spared(&stores(view(TABLE, 12, 1), vec![]), &v, &t));
}

/// Each kind of integer fact, its guard over entries 0..4 and its value over 4..8; of an `Apart`
/// fact both families are read.
#[test]
fn a_write_into_the_words_of_a_fact_is_refused() {
    let family = |guard: i64, value: i64| FamilyData {
        rank: 1,
        bounds: vec![lin(4, vec![])],
        guards: vec![aff(lin(0, vec![]), vec![(1, entry(guard))])],
        value: aff(lin(0, vec![]), vec![(1, entry(value))]),
    };
    let FamilyData {
        rank,
        bounds,
        guards,
        value,
    } = family(0, 4);
    let facts = [
        AssertData::AllHold {
            rank,
            bounds: bounds.clone(),
            guards: guards.clone(),
            conclusion: value.clone(),
        },
        AssertData::Distinct {
            rank,
            bounds,
            guards,
            value,
        },
        AssertData::Apart {
            left: family(0, 0),
            right: family(4, 4),
        },
    ];
    for x in &facts {
        for at in [0, 12, 16, 28] {
            assert!(
                !fact_spared(&stores(view(TABLE, at, 1), vec![]), x),
                "byte {at}"
            );
        }
        assert!(fact_spared(&stores(view(TABLE, 32, 8), vec![]), x));
        assert!(fact_spared(&stores(view(AWAY, 0, 16), vec![]), x));
    }
}

/// A write at the place that a word names: on other tiles it passes once the event's own facts keep
/// it in its buffer, and not by a fact that only the reader has.
#[test]
fn a_write_that_nothing_keeps_in_its_buffer_is_refused() {
    let mut w = view(AWAY, 0, 1);
    w.write_units[0].offset = aff(lin(0, vec![]), vec![(4, entry(0))]);
    w.cells = vec![];
    let bound = |most: i64| {
        [(0, 1), (most, -1)].map(|(k, c)| AssertData::AllHold {
            rank: 1,
            bounds: vec![lin(1, vec![])],
            guards: vec![],
            conclusion: aff(lin(k, vec![]), vec![(c, entry(0))]),
        })
    };
    let (v, t) = (view(BOTH, 0, 4), name(aff(lin(0, vec![]), vec![])));
    let places = reads_of_value(Ghost::assume_new(), &v, &t, Ghost::assume_new(), true);
    let ask = |own: Vec<AssertData>, readers: Vec<AssertData>| {
        let e = stores(w.clone(), own);
        let mut pre = refs_of(&e.int_pre);
        pre.extend(&readers);
        check_event_spares_places(
            &frame(),
            &e,
            false,
            &pre,
            &places,
            &SharedAnswers::new(),
            &mut 0,
        )
    };
    assert!(ask(bound(15).to_vec(), vec![]));
    assert!(
        !ask(bound(16).to_vec(), vec![]),
        "entry 16 ends behind the buffer"
    );
    assert!(!ask(vec![], vec![]));
    assert!(!ask(vec![], bound(15).to_vec()), "the reader's fact alone");
}
