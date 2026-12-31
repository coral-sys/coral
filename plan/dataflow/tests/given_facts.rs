//! Which facts a read is given (`given_facts`): a fact becomes a guard at the coordinates where the
//! piece reads it, and only one that holds at every point of the read.
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::given_facts::*;
use coral_plan_dataflow::values_word_coord::LiftAsk;
use coral_spec::model::value::WordKindData;
use vstd::prelude::Ghost;
use VarData::Dim as D;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

/// `constant + kept[D(d)]`.
fn word_of(constant: i64, d: u64) -> AffineData {
    AffineData {
        linear: lin(constant, vec![]),
        words: vec![(
            1,
            WordData {
                buffer: BufferIx(0),
                index: lin(0, vec![(1, D(d))]),
                kind: WordKindData::I32,
            },
        )],
    }
}

/// Up to 8 requests, parameter 0.
fn frame() -> FrameData {
    FrameData {
        params: vec![(1, 8)],
        allocs: vec![AllocData {
            device: 0,
            tiles: vec![lin(64, vec![])],
        }],
        buffers: vec![BufferData {
            alloc: 0,
            first: 0,
            count: 1,
        }],
    }
}

/// The read: a position below 5, and a request.
fn read() -> ViewData {
    ViewData {
        rank: 2,
        bounds: vec![lin(5, vec![]), requests(0)],
        guards: vec![],
        cells: vec![],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// `requests + c`.
fn requests(c: i64) -> LinearData {
    lin(c, vec![(1, VarData::Param(ParamIx(0)))])
}

/// `kept[r] >= 0` for the requests below `bound`.
fn fact(bound: LinearData, guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards,
        conclusion,
    }
}

fn kept() -> AssertData {
    fact(requests(0), vec![], word_of(0, 0))
}

/// Fact 0 at coordinate `D(d) + c`; its box follows from fact `h` of the read's box.
fn at(d: u64, c: i64) -> FactInstanceData {
    let by = |f| MultipliersData {
        pairs: vec![(1, f)],
    };
    FactInstanceData {
        fact: 0,
        map: ReindexData {
            sig: vec![lin(c, vec![(1, D(d))])],
            hints: vec![by(2 * d.min(1)), by(2 * d.min(1) + 1)],
        },
    }
}

/// What `word_of(constant, d)` says: its constant and its coordinate. `None`: it is another term.
fn says(a: &AffineData) -> Option<(i64, u64)> {
    match (&a.words[..], &a.linear) {
        ([(1, w)], l) => match w.index.terms[..] {
            [(1, D(d))] => Some((l.constant, d)),
            _ => None,
        },
        _ => None,
    }
}

/// What the guards that the read is given say, or a refusal.
fn given(a: AssertData, e: FactInstanceData, first: Option<u64>) -> Option<Vec<(i64, u64)>> {
    let x = collect_facts(&read(), &vec![e], &vec![a], &frame(), first)?;
    let said: Vec<_> = x.gs.iter().map(says).collect();
    assert!(said.iter().all(Option::is_some), "a guard is no word");
    said.into_iter().collect()
}

#[test]
fn a_fact_becomes_a_guard_at_the_coordinate_where_it_is_read() {
    assert_eq!(given(kept(), at(1, 0), None), Some(vec![(0, 1)]));
}

#[test]
fn a_fact_whose_box_is_one_short_is_refused() {
    let short = fact(requests(-1), vec![], word_of(0, 0));
    assert_eq!(given(short, at(1, 0), None), None);
}

#[test]
fn a_fact_at_a_coordinate_that_the_read_does_not_have_is_refused() {
    assert_eq!(given(kept(), at(2, 0), None), None);
}

#[test]
fn a_fact_that_reads_more_than_its_own_coordinates_is_refused() {
    let beyond = fact(requests(0), vec![], word_of(0, 1));
    assert_eq!(given(beyond, at(1, 0), None), None);
}

#[test]
fn a_fact_with_a_guard_of_its_own_is_not_given() {
    let guarded = fact(requests(0), vec![word_of(-1, 0)], word_of(0, 0));
    assert_eq!(given(guarded, at(1, 0), None), Some(vec![]));
}

#[test]
fn a_fact_at_the_next_request_is_not_given() {
    assert_eq!(given(kept(), at(1, 1), None), Some(vec![]));
}

#[test]
fn a_lifted_read_is_given_only_facts_at_its_first_coordinates() {
    assert_eq!(given(kept(), at(1, 0), Some(2)), Some(vec![]));
    let five = fact(lin(5, vec![]), vec![], word_of(0, 0));
    assert_eq!(given(five.clone(), at(0, 0), Some(2)), Some(vec![(0, 0)]));
    assert_eq!(given(five, at(0, 0), Some(0)), None);
}

// ---------------------------------------------------------------- The whole check
/// The tables, and the rows that both count.
const KEPT: u64 = 0;
const LENS: u64 = 1;
const ROWS: u64 = 2;

fn table(buf: u64, d: u64) -> WordData {
    WordData {
        buffer: BufferIx(buf),
        index: lin(0, vec![(1, D(d))]),
        kind: WordKindData::I32,
    }
}

/// Three buffers, each with its own allocation.
fn tables() -> FrameData {
    let at = |alloc| BufferData {
        alloc,
        first: 0,
        count: 1,
    };
    FrameData {
        params: vec![(1, 8)],
        allocs: [64, 64, 256]
            .map(|bytes| AllocData {
                device: 0,
                tiles: vec![lin(bytes, vec![])],
            })
            .into(),
        buffers: [0, 1, 2].map(at).into(),
    }
}

/// The rows of each request below its number in table `buf`: `buf[r] - 1 - position >= 0`.
fn rows_below(buf: u64) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(ROWS),
        offset: AffineData {
            linear: lin(0, vec![(4, D(0)), (32, D(1))]),
            words: vec![],
        },
        width: 4,
    };
    ViewData {
        guards: vec![AffineData {
            linear: lin(-1, vec![(-1, D(0))]),
            words: vec![(1, table(buf, 1))],
        }],
        cells: vec![cell],
        ..read()
    }
}

/// The name of a row: its request and its position.
fn name() -> TargetData {
    let of = |terms| AffineData {
        linear: lin(0, terms),
        words: vec![],
    };
    TargetData {
        node: NodeIdData {
            base: NodeIx(5),
            sub: 0,
        },
        group: of(vec![(1, D(1))]),
        index: of(vec![(1, D(0))]),
        element: of(vec![]),
        pin: None,
    }
}

/// `more + a[r] - b[r] >= 0`.
fn at_least(a: u64, b: u64, more: i64) -> AffineData {
    AffineData {
        linear: lin(more, vec![]),
        words: vec![(1, table(a, 0)), (-1, table(b, 0))],
    }
}

/// Whether the rows below `kept` are given by those below `lens`, with `fact` at the coordinate
/// `d`. Facts 0 to 3 are the read's box, 4 its guard and 5 what the fact says.
fn taken(fact: AssertData, d: u64) -> bool {
    let hints = [&[0][..], &[1], &[2], &[3], &[4, 5]];
    let piece = PieceData {
        src: ValSrcData::Entry(0),
        reindex: ReindexData {
            sig: vec![lin(0, vec![(1, D(0))]), lin(0, vec![(1, D(1))])],
            hints: hints
                .iter()
                .map(|h| MultipliersData {
                    pairs: h.iter().map(|f| (1, *f)).collect(),
                })
                .collect(),
        },
        facts: vec![],
        live: vec![at(d, 0)],
        alias: vec![],
    };
    let ask = LiftAsk {
        read: (&rows_below(KEPT), &name()),
        source: (&rows_below(LENS), &name()),
        piece: &piece,
        frame: &tables(),
        facts: &vec![fact],
    };
    check_given_facts(&ask, Ghost::assume_new(), Ghost::assume_new())
}

#[test]
fn rows_counted_by_a_table_that_is_no_more_are_given() {
    assert!(taken(fact(requests(0), vec![], at_least(LENS, KEPT, 0)), 1));
}

#[test]
fn a_fact_that_does_not_say_so_gives_no_row() {
    let every = requests(0);
    // One row too many may be counted; the tables stand the other way round.
    for says in [at_least(LENS, KEPT, 1), at_least(KEPT, LENS, 0)] {
        assert!(!taken(fact(every.clone(), vec![], says), 1));
    }
    // It speaks of all requests but the last, or only under a guard, or of another coordinate.
    let says = || at_least(LENS, KEPT, 0);
    assert!(!taken(fact(requests(-1), vec![], says()), 1));
    assert!(!taken(
        fact(every.clone(), vec![at_least(LENS, KEPT, 0)], says()),
        1
    ));
    assert!(!taken(fact(lin(5, vec![]), vec![], says()), 0));
}
