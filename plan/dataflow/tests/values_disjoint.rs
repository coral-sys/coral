//! One event against a read that loads a page word (`values_given::check_event_spares_given`) or
//! none (`values_disjoint::check_event_misses`): a unit that writes another buffer passes; one that
//! writes the read's pool, the table its page word comes from, or the table its name's word comes
//! from, is refused. A unit that stores where a word says, as a kernel writes a request's state,
//! passes by its own start fact alone.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::inside::check_view_fits_given_facts;
use coral_plan_analysis::read_places::reads_of_value;
use coral_plan_analysis::shared_answers::SharedAnswers;
use coral_plan_dataflow::values_disjoint::{check_event_misses, name_fits_x};
use coral_plan_dataflow::values_given::{check_event_spares_given, CarriedFactsData, ReadGiven};
use coral_spec::model::value::WordKindData;
use vstd::prelude::Ghost;

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn aff(c: i64) -> AffineData {
    AffineData {
        linear: lin(c, vec![]),
        words: vec![],
    }
}

const POOL: u64 = 0;
const TABLE: u64 = 1;
const OTHER: u64 = 2;
const ELSEWHERE: u64 = 3;
const NAMES: u64 = 4;

/// Allocation 0 has three 64-byte tiles: the pool, its page table, and another buffer; allocation 1
/// has two more, the second the table the name's word comes from.
fn frame() -> FrameData {
    FrameData {
        params: vec![],
        allocs: vec![
            AllocData {
                device: 0,
                tiles: vec![lin(64, vec![]), lin(64, vec![]), lin(64, vec![])],
            },
            AllocData {
                device: 0,
                tiles: vec![lin(64, vec![]), lin(64, vec![])],
            },
        ],
        buffers: vec![
            BufferData {
                alloc: 0,
                first: 0,
                count: 1,
            },
            BufferData {
                alloc: 0,
                first: 1,
                count: 1,
            },
            BufferData {
                alloc: 0,
                first: 2,
                count: 1,
            },
            BufferData {
                alloc: 1,
                first: 0,
                count: 1,
            },
            BufferData {
                alloc: 1,
                first: 1,
                count: 1,
            },
        ],
    }
}

/// Sixteen four-byte cells of buffer `b`, written.
fn write_view(b: u64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: AffineData {
            linear: lin(0, vec![(4, VarData::Dim(0))]),
            words: vec![],
        },
        width: 4,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(16, vec![])],
        guards: vec![],
        cells: vec![],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// The read: one cell of the pool at a page the table's word names.
fn paged_read() -> ViewData {
    let cell = CellData {
        buffer: BufferIx(POOL),
        offset: AffineData {
            linear: lin(0, vec![(4, VarData::Dim(0))]),
            words: vec![(
                16,
                WordData {
                    buffer: BufferIx(TABLE),
                    index: lin(0, vec![]),
                    kind: WordKindData::U32,
                },
            )],
        },
        width: 4,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(4, vec![])],
        guards: vec![],
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn target() -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: aff(0),
        index: AffineData {
            linear: lin(0, vec![]),
            words: vec![(
                1,
                WordData {
                    buffer: BufferIx(NAMES),
                    index: lin(0, vec![]),
                    kind: WordKindData::U32,
                },
            )],
        },
        element: aff(0),
        pin: None,
    }
}

/// The carried fact that bounds the page word: table entry 0 is at most 3, so the read's cell (at
/// most byte `4 * 3 + 16 * 3 + 4 = 64`) stays inside the pool's 64-byte tile.
fn pre() -> Vec<AssertData> {
    let entry = WordData {
        buffer: BufferIx(TABLE),
        index: lin(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::U32,
    };
    vec![AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(1, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(3, vec![]),
            words: vec![(-1, entry)],
        },
    }]
}

fn writes(b: u64) -> EventData {
    EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes: vec![write_view(b)],
        int_pre: vec![],
        int_post: vec![],
    }
}

/// Whether event `e` of unit `u` leaves the read `rd` alone, by its own facts and those of `facts`
/// whose source ran before `u`.
fn spares(
    frame: &FrameData,
    e: &EventData,
    rd: (&ViewData, &TargetData),
    (facts, live_from): (&Vec<AssertData>, &Vec<i64>),
    u: usize,
) -> bool {
    let places = reads_of_value(Ghost::assume_new(), rd.0, rd.1, Ghost::assume_new(), false);
    let carried = CarriedFactsData { facts, live_from };
    let given = ReadGiven {
        places: &places,
        facts: &carried,
        answers: &SharedAnswers::new(),
        sources: Ghost::assume_new(),
    };
    check_event_spares_given(frame, e, false, &given, u, &mut 0)
}

/// An entry fact is live from the start.
fn by_entry(e: &EventData, facts: &Vec<AssertData>) -> bool {
    spares(
        &frame(),
        e,
        (&paged_read(), &target()),
        (facts, &vec![-1; facts.len()]),
        1,
    )
}

fn disjoint(b: u64) -> bool {
    by_entry(&writes(b), &pre())
}

/// The calls below meet what the check asks of its caller: the read fits by the fact, and the
/// name's word fits.
#[test]
fn the_read_fits_by_the_carried_fact() {
    let mut steps = 0u64;
    assert!(check_view_fits_given_facts(
        &frame(),
        &paged_read(),
        &pre(),
        &mut steps
    ));
    assert!(!check_view_fits_given_facts(
        &frame(),
        &paged_read(),
        &vec![],
        &mut steps
    ));
    assert!(name_fits_x(&frame(), &paged_read(), &target(), &mut steps));
}

#[test]
fn a_unit_writing_other_buffers_passes() {
    assert!(disjoint(OTHER));
    assert!(disjoint(ELSEWHERE));
}

#[test]
fn a_unit_writing_the_pool_is_refused() {
    assert!(!disjoint(POOL));
}

#[test]
fn a_unit_writing_the_page_table_is_refused() {
    assert!(!disjoint(TABLE));
}

#[test]
fn a_unit_writing_the_names_table_is_refused() {
    assert!(!disjoint(NAMES));
}

/// Row 0 of a table of i32 words in buffer `ROWS`, whose value is a place of 16 bytes.
fn row_word(index: LinearData) -> WordData {
    WordData {
        buffer: BufferIx(ROWS),
        index,
        kind: WordKindData::I32,
    }
}

const ROWS: u64 = OTHER;

/// Four four-byte cells of buffer `b`, written at the place that the word names.
fn placed_write(b: u64) -> ViewData {
    let mut v = write_view(b);
    v.bounds = vec![lin(4, vec![])];
    v.write_units[0].offset.words = vec![(16, row_word(lin(0, vec![])))];
    v
}

/// `0 <= word <= last`.
fn places(last: i64) -> Vec<AssertData> {
    let each = |c: i64, k: i64| AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(1, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(c, vec![]),
            words: vec![(k, row_word(lin(0, vec![(1, VarData::Dim(0))])))],
        },
    };
    vec![each(0, 1), each(last, -1)]
}

/// The event that writes there and starts where `own` holds.
fn placed(b: u64, own: Vec<AssertData>) -> EventData {
    EventData {
        writes: vec![placed_write(b)],
        int_pre: own,
        ..writes(b)
    }
}

fn quiet_placed(b: u64, own: Vec<AssertData>, read: Vec<AssertData>) -> bool {
    by_entry(&placed(b, own), &read)
}

/// Place 3 ends at byte 64, the end of the buffer.
#[test]
fn a_unit_that_stores_where_a_word_says_passes_by_its_own_fact() {
    assert!(quiet_placed(ELSEWHERE, places(3), pre()));
}

#[test]
fn a_place_that_the_writers_facts_do_not_bound_is_refused() {
    assert!(!quiet_placed(ELSEWHERE, vec![], pre()));
    assert!(
        !quiet_placed(ELSEWHERE, places(4), pre()),
        "place 4 is past the end"
    );
    assert!(
        !quiet_placed(ELSEWHERE, places(3).split_off(1), pre()),
        "nothing bounds it from below"
    );
    // The same facts, known to the read and not to the writer.
    assert!(!quiet_placed(
        ELSEWHERE,
        vec![],
        [pre(), places(3)].concat()
    ));
}

#[test]
fn a_bounded_place_in_a_buffer_that_the_read_uses_is_refused() {
    for b in [POOL, TABLE, NAMES] {
        assert!(!quiet_placed(b, places(3), pre()), "buffer {b}");
    }
}

/// A read that loads no word through its cells is left alone too, and needs no fact of its own.
#[test]
fn a_plain_read_survives_a_write_at_a_words_place() {
    let read = |b| {
        let v = write_view(b);
        ViewData {
            cells: v.write_units.clone(),
            write_units: vec![],
            ..v
        }
    };
    let misses = |e: EventData, b| check_event_misses(&frame(), &e, &read(b), &target(), &mut 0);
    assert!(misses(placed(ELSEWHERE, places(3)), POOL));
    assert!(
        !misses(placed(ELSEWHERE, vec![]), POOL),
        "the place has no bound"
    );
    assert!(
        !misses(placed(POOL, places(3)), POOL),
        "the read's own buffer"
    );
    assert!(
        !misses(placed(NAMES, places(3)), POOL),
        "the table that the read's name loads"
    );
}
