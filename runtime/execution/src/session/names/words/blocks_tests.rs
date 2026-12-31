//! Tests of how verified startup recognizes a read of closed blocks (`blocks_are_read`). It accepts
//! only a read whose facts count by the session's own lengths and starts. A plan may upload a
//! second table of lengths that leaves out a request's last position. By that table the three facts
//! hold with one block too few, and no other check would notice.
use super::*;
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::data::{AssertData, CellData, EventData, PortData, TargetData, ViewData};
use coral_graph_ir::ids::NodeIx;
use coral_spec::model::value::WordKindData::I32;

/// The parameters that count the batch tokens and the batched requests.
const ROWS: ParamIx = ParamIx(0);
const REQUESTS: ParamIx = ParamIx(1);
/// The buffers: the block with its tables, the page table, the page pool, and the count of closed
/// blocks.
const BLOCK: BufferIx = BufferIx(0);
const PAGES: BufferIx = BufferIx(1);
const POOL: BufferIx = BufferIx(2);
const CLOSED: BufferIx = BufferIx(3);
/// Where the starts, the lengths and a second table of lengths begin in the block.
const STARTS: i64 = 0;
const LENGTHS: i64 = 5;
const SHORTER: i64 = 9;
/// The number of requests, pages per request, rows per page, and positions per row.
const MOST: i64 = 4;
const WIDTH: i64 = 8;
const PER_PAGE: i64 = 2;
const EACH: i64 = 4;

fn linear(constant: i64, terms: &[(i64, u64)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.iter().map(|t| (t.0, VarData::Dim(t.1))).collect(),
        stride_terms: vec![],
    }
}

fn live(p: ParamIx) -> LinearData {
    LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(p))],
        stride_terms: vec![],
    }
}

fn term(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

/// The entry of the table at `at` of `buffer` that coordinate `d` selects.
fn entry(buffer: BufferIx, at: i64, d: u64) -> WordData {
    WordData {
        buffer,
        index: linear(at, &[(1, d)]),
        kind: I32,
    }
}

/// The two guards which say that the batch token at coordinate 0 belongs to the request at
/// coordinate `d`.
fn own_row(d: u64) -> Vec<AffineData> {
    vec![
        term(linear(0, &[(1, 0)]), vec![(-1, entry(BLOCK, STARTS, d))]),
        term(
            linear(-1, &[(-1, 0)]),
            vec![(1, entry(BLOCK, STARTS + 1, d))],
        ),
    ]
}

fn pin() -> PinData {
    PinData {
        guards: own_row(3),
        count: live(REQUESTS),
    }
}

fn closed(k: i64) -> (i64, WordData) {
    (k, entry(CLOSED, 0, 0))
}

fn port() -> PortData {
    let mut guards = own_row(3);
    guards.push(term(linear(-1, &[(-1, 1)]), vec![closed(1)]));
    guards.push(term(linear(0, &[(1, 1), (-PER_PAGE, 4), (-1, 5)]), vec![]));
    guards.push(term(linear(0, &[(-1, 1), (PER_PAGE, 4), (1, 5)]), vec![]));
    let page = WordData {
        buffer: PAGES,
        index: linear(0, &[(WIDTH, 3), (1, 4)]),
        kind: I32,
    };
    let bounds = vec![
        live(ROWS),
        linear(WIDTH * PER_PAGE, &[]),
        linear(8, &[]),
        live(REQUESTS),
        linear(WIDTH, &[]),
        linear(PER_PAGE, &[]),
    ];
    let view = ViewData {
        rank: 6,
        bounds,
        guards,
        cells: vec![CellData {
            buffer: POOL,
            offset: term(linear(0, &[(8, 5), (1, 2)]), vec![(64, page)]),
            width: 1,
        }],
        write_units: vec![],
        codec: 0,
        lane: linear(0, &[]),
    };
    PortData {
        view,
        members: term(linear(0, &[]), vec![closed(1)]),
        zero: vec![],
        mirror: None,
        pin: Some(pin()),
    }
}

/// The facts of the read, by the lengths that begin at `lens`.
fn facts(lens: i64) -> Vec<AssertData> {
    let all = |bound, conclusion| AssertData::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards: vec![],
        conclusion,
    };
    let once = |conclusion| AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    };
    let word = |index| WordData {
        buffer: BLOCK,
        index,
        kind: I32,
    };
    let rows = |conclusion| AssertData::AllHold {
        rank: 2,
        bounds: vec![live(ROWS), live(REQUESTS)],
        guards: own_row(1),
        conclusion,
    };
    let own = |sign: i64| {
        vec![
            (sign, entry(BLOCK, lens, 1)),
            (-sign, entry(BLOCK, STARTS + 1, 1)),
            closed(-sign * EACH),
        ]
    };
    let (first, last) = (
        word(linear(STARTS, &[])),
        word(LinearData {
            constant: STARTS,
            ..live(REQUESTS)
        }),
    );
    vec![
        all(
            linear(MOST, &[]),
            term(
                linear(0, &[]),
                vec![
                    (1, entry(BLOCK, STARTS + 1, 0)),
                    (-1, entry(BLOCK, STARTS, 0)),
                ],
            ),
        ),
        once(term(linear(0, &[]), vec![(-1, first)])),
        once(term(
            LinearData {
                constant: 0,
                terms: vec![(-1, VarData::Param(ROWS))],
                stride_terms: vec![],
            },
            vec![(1, last)],
        )),
        all(
            linear(MOST, &[]),
            term(
                linear(EACH * WIDTH * PER_PAGE, &[]),
                vec![(-1, entry(BLOCK, lens, 0))],
            ),
        ),
        all(
            live(REQUESTS),
            term(
                linear(0, &[]),
                vec![
                    (1, entry(BLOCK, lens, 0)),
                    (-1, entry(BLOCK, STARTS + 1, 0)),
                    (1, entry(BLOCK, STARTS, 0)),
                ],
            ),
        ),
        all(live(ROWS), term(linear(0, &[]), vec![closed(1)])),
        rows(term(linear(1, &[(1, 0)]), own(1))),
        rows(term(linear(EACH - 2, &[(-1, 0)]), own(-1))),
    ]
}

/// Whether a read with facts by the lengths at `lens` is accepted as a read by the tables whose
/// starts and lengths begin at `there`.
fn taken(lens: i64, there: (i64, i64)) -> bool {
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: facts(lens),
        int_post: vec![],
    };
    let k = ContractData {
        events: vec![event],
        items: term(live(ROWS), vec![]),
        inputs: vec![port()],
        body: vec![],
        outputs: vec![],
    };
    let none = || term(linear(0, &[]), vec![]);
    let node = NodeIdData {
        base: NodeIx(0),
        sub: 0,
    };
    let index = term(linear(EACH - 1, &[(EACH, 1)]), vec![]);
    let read = TargetData {
        node,
        group: term(linear(0, &[(1, 3)]), vec![]),
        index,
        element: term(linear(0, &[(1, 2)]), vec![]),
        pin: Some(pin()),
    };
    let b = BindingData {
        body_nodes: vec![],
        item_group: none(),
        item_index: none(),
        inputs: vec![read],
        outputs: vec![],
    };
    let f = FrameData {
        params: vec![(1, 12), (1, MOST)],
        allocs: vec![],
        buffers: vec![],
    };
    let at = |at| TableAt { buf: BLOCK.0, at };
    let t = CellTables {
        starts: at(there.0),
        lens: at(there.1),
        slots: at(40),
        kind: I32,
        slot_kind: I32,
        requests: MOST as u32,
        tokens: 12,
        cells: (EACH * PER_PAGE) as u32,
        window: None,
    };
    blocks_are_read(&f, &k, &b, 0, &t, EACH as u64).is_some()
}

#[test]
fn a_read_counts_by_the_sessions_own_lengths_and_starts() {
    assert!(taken(LENGTHS, (STARTS, LENGTHS)), "the session's lengths");
    assert!(
        !taken(SHORTER, (STARTS, LENGTHS)),
        "a second table of lengths, uploaded as well"
    );
    assert!(
        taken(SHORTER, (STARTS, SHORTER)),
        "the second table is refused for nothing else"
    );
    assert!(!taken(LENGTHS, (STARTS + 1, LENGTHS)), "other starts");
}
