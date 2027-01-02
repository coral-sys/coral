//! What a declared kernel says of its own buffers' lengths (`declared::keeps_lengths`): each launch
//! reads and writes, by its views, nothing past them. For each way to go past one a kernel that is
//! refused, and beside it the same with a length that is just enough.
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::plugin::kernels::{DeclaredKernel, RoleData};
use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_plan_devices::declared::check_lengths_kept;
use coral_spec::model::value::WordKindData;

/// `constant` and `by` for each of 1 to 8 rows, parameter 0.
fn line(constant: i64, by: i64) -> LinearData {
    let terms = if by == 0 {
        vec![]
    } else {
        vec![(by, VarData::Param(ParamIx(0)))]
    };
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

/// 16 numbers of 4 bytes in each row, 256 bytes from row to row, in buffer `b`: the last of 8 rows
/// ends at byte 1,856.
fn rows_of(b: u64) -> ViewData {
    let terms = vec![(256, VarData::Dim(0)), (4, VarData::Dim(1))];
    let offset = AffineData {
        linear: LinearData {
            constant: 0,
            terms,
            stride_terms: vec![],
        },
        words: vec![],
    };
    let cell = CellData {
        buffer: BufferIx(b),
        offset,
        width: 4,
    };
    let (cells, write_units) = (vec![cell.clone()], vec![cell]);
    let bounds = vec![line(0, 1), line(16, 0)];
    ViewData {
        rank: 2,
        bounds,
        guards: vec![],
        cells,
        write_units,
        codec: 0,
        lane: line(0, 0),
    }
}

fn event(reads: Vec<ViewData>, writes: Vec<ViewData>) -> EventData {
    EventData {
        launches: vec![],
        preds: vec![],
        reads,
        writes,
        int_pre: vec![],
        int_post: vec![],
    }
}

/// Whether a kernel with buffers of `bytes` keeps to them in `events`, where the plan serves 1 to 8
/// rows.
fn keeps(bytes: &[Option<u64>], events: Vec<EventData>) -> bool {
    keeps_at((1, 8), bytes, events)
}

/// The same where the plan serves the rows `served`, of the 0 to 64 that are legal. The plan counts
/// them in its second parameter.
fn keeps_at(served: (i64, i64), bytes: &[Option<u64>], events: Vec<EventData>) -> bool {
    keeps_marked(served, bytes, events, vec![])
}

/// The same of a kernel that asks the facts `for_value` for the value alone.
fn keeps_marked(
    served: (i64, i64),
    bytes: &[Option<u64>],
    events: Vec<EventData>,
    for_value: Vec<AssertData>,
) -> bool {
    let sum = AffineData {
        linear: line(1, 0),
        words: vec![],
    };
    let contract = ContractData {
        events,
        items: sum,
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    let role = |b: &Option<u64>| RoleData {
        bytes: *b,
        align: 4,
        scratch: false,
        rank: 0,
    };
    let roles = bytes.iter().map(role).collect();
    let x = DeclaredKernel {
        contract,
        ops: vec![],
        codecs: vec![],
        params: vec![(0, 64)],
        roles,
        places: vec![],
        masked: vec![],
        own_reads: vec![],
        for_value,
    };
    let plan = FrameData {
        params: vec![(0, 9_999), served],
        allocs: vec![],
        buffers: vec![],
    };
    let of = OriginData {
        name: "k".into(),
        variant: 0,
        args: vec![],
        places: vec![],
        params: vec![ParamIx(1)],
        ops: vec![],
        codecs: vec![],
        cards: vec![],
        values: true,
    };
    check_lengths_kept(&x, &plan, &of)
}

/// How a kernel comes to a buffer, and launches of it that do.
type Way = (&'static str, fn() -> Vec<EventData>);

/// A read, a write, and either in a later launch: the last byte of the last row counts, at the most
/// rows that are legal.
#[test]
fn a_view_that_ends_past_the_stated_length_is_refused() {
    let ways: [Way; 3] = [
        ("read", || vec![event(vec![rows_of(1)], vec![rows_of(0)])]),
        ("written", || {
            vec![event(vec![rows_of(0)], vec![rows_of(1)])]
        }),
        ("written by a later launch", || {
            vec![
                event(vec![rows_of(0)], vec![]),
                event(vec![], vec![rows_of(1)]),
            ]
        }),
    ];
    for (how, events) in ways {
        assert!(keeps(&[Some(1_856), Some(1_856)], events()), "{how}");
        assert!(
            !keeps(&[Some(1_856), Some(1_855)], events()),
            "{how}, a byte short"
        );
        assert!(
            !keeps(&[Some(1_856), Some(1_600)], events()),
            "{how}, a row short: right at seven rows"
        );
        assert!(
            keeps(&[Some(1_856), None], events()),
            "{how}, of no told length"
        );
        assert!(
            !keeps(&[Some(1_856)], events()),
            "{how}, a buffer that the declaration does not have"
        );
    }
}

/// A kernel that works in place has one buffer for what it reads and what it writes: nothing is
/// asked of it but that buffer's length.
#[test]
fn a_kernel_that_works_in_place_is_taken() {
    let sum = || vec![event(vec![rows_of(0)], vec![rows_of(0)])];
    assert!(keeps(&[Some(1_856)], sum()));
    assert!(!keeps(&[Some(1_855)], sum()));
}

#[test]
fn a_view_before_the_first_byte_is_refused() {
    let mut early = rows_of(0);
    early.cells[0].offset.linear.constant = -4;
    assert!(!keeps(&[Some(1_856)], vec![event(vec![early], vec![])]));
    let mut early = rows_of(0);
    early.write_units[0].offset.linear.constant = -4;
    assert!(
        !keeps(&[Some(1_856)], vec![event(vec![], vec![early])]),
        "what is stored, beside a cell that lies inside"
    );
}

/// The place of a row that a word tells: the table's own length counts, and the row by the fact
/// that the launch asks for.
#[test]
fn a_row_that_a_word_tells_is_held_by_its_fact() {
    let word = || WordData {
        buffer: BufferIx(1),
        index: LinearData {
            constant: 0,
            terms: vec![(1, VarData::Dim(0))],
            stride_terms: vec![],
        },
        kind: WordKindData::I32,
    };
    let fact = |constant: i64, by: i64| AssertData::AllHold {
        rank: 1,
        bounds: vec![line(0, 1)],
        guards: vec![],
        conclusion: AffineData {
            linear: line(constant, 0),
            words: vec![(by, word())],
        },
    };
    // Row `word` of 32 rows of 256 bytes, the last of which ends at byte 8,192.
    let one = |facts: Vec<AssertData>| {
        let cell = CellData {
            buffer: BufferIx(0),
            offset: AffineData {
                linear: line(0, 0),
                words: vec![(256, word())],
            },
            width: 256,
        };
        let (cells, write_units) = (vec![cell.clone()], vec![cell]);
        let to = ViewData {
            rank: 1,
            bounds: vec![line(0, 1)],
            guards: vec![],
            cells,
            write_units,
            codec: 0,
            lane: line(0, 0),
        };
        vec![EventData {
            int_pre: facts,
            ..event(vec![], vec![to])
        }]
    };
    let held = || vec![fact(0, 1), fact(31, -1)];
    assert!(keeps(&[Some(8_192), Some(32)], one(held())));
    assert!(
        !keeps(&[Some(8_191), Some(32)], one(held())),
        "the last row that the fact allows"
    );
    assert!(
        !keeps(&[Some(8_192), Some(31)], one(held())),
        "the last word of the table"
    );
    assert!(
        !keeps(&[Some(8_192), Some(32)], one(vec![fact(0, 1)])),
        "no fact bounds the row"
    );
    // What is asked for the value alone counts for no length: a plan without values does not ask
    // it.
    let marked = |facts| keeps_marked((1, 8), &[Some(8_192), Some(32)], one(held()), facts);
    assert!(
        !marked(vec![fact(31, -1)]),
        "the fact that bounds the row is asked for the value alone"
    );
    assert!(!marked(held()), "both facts are");
    assert!(marked(vec![fact(30, -1)]), "another fact is");
    // Of a pool nothing is asked but the table that says where in it the launch goes.
    assert!(keeps(&[None, Some(32)], one(vec![])) && keeps(&[None, None], one(vec![])));
    assert!(
        !keeps(&[None, Some(31)], one(held())),
        "the last word of a pool's table"
    );
}

/// Row `t` of the kernel is the row of the record that a table names, one below the record's count:
/// at every count that a plan serves it lies inside. A record of no rows is legal too, and none is
/// read there, but the bounds check asks the row before the first: so only what is served is asked,
/// from 1 row on. One row more than the buffer has is refused.
#[test]
fn a_count_that_is_legal_and_not_served_is_not_asked() {
    let word = || WordData {
        buffer: BufferIx(1),
        index: LinearData {
            constant: 0,
            terms: vec![(1, VarData::Dim(0))],
            stride_terms: vec![],
        },
        kind: WordKindData::I32,
    };
    let guard = |linear, by| AffineData {
        linear,
        words: vec![(by, word())],
    };
    let read = || {
        let offset = AffineData {
            linear: line(0, 0),
            words: vec![(256, word())],
        };
        let cells = vec![CellData {
            buffer: BufferIx(0),
            offset,
            width: 256,
        }];
        // The entry is 0 or more, and below the count.
        let guards = vec![guard(line(0, 0), 1), guard(line(-1, 1), -1)];
        let bounds = vec![line(0, 1)];
        vec![event(
            vec![ViewData {
                rank: 1,
                bounds,
                guards,
                cells,
                write_units: vec![],
                codec: 0,
                lane: line(0, 0),
            }],
            vec![],
        )]
    };
    let own = [Some(8 * 256), Some(8 * 4)];
    assert!(keeps_at((1, 8), &own, read()) && keeps_at((8, 8), &own, read()));
    assert!(!keeps_at((1, 9), &own, read()), "a ninth row");
    assert!(
        !keeps_at((0, 8), &own, read()),
        "sound and not exact: a plan that serves no rows too"
    );
}
