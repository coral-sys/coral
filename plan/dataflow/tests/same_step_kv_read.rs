//! Rule::ReachingDefs, a read of rows written in the same step (`values_pieces::check_named_piece`
//! through `same_step_kv_read_check`): a paged read of the rows a step wrote, read from the KV
//! write's output through the record's name link. The served forms are written out below at small
//! numbers; the honest plan gets as far as the names rule's link check (here with no graph nodes,
//! so the link is not shown and the piece is refused by that name), and each changed form is
//! refused as not the served one. Most tests run at two page geometries, Llama's (16 rows a page,
//! 8,192 pages a request) and the tiny plan's (4 rows, 16 pages): the check reads them off the
//! plan.
#![allow(
    clippy::result_large_err,
    reason = "the tests compare whole refusals, as the checks return them"
)]
#![allow(
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_ir::each_part::Sequential;
use std::sync::Arc;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::NodesData;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_ir::terms::{affine_eq, affines_eq, linear_eq};
use coral_plan_dataflow::values_facts::CAUSE_FACT_OUTSIDE;
use coral_plan_dataflow::values_of_group::CAUSE_GROUP_READ_FORM;
use coral_plan_dataflow::values_pieces::*;
use coral_plan_dataflow::values_in_window::CAUSE_WINDOW_READ_FORM;
use coral_plan_dataflow::values_src::*;

use VarData::Dim as D;
use coral_spec::model::value::WordKindData;

#[path = "same_step_kv_read/cards.rs"]
mod cards;
#[path = "same_step_kv_read/old_rows.rs"]
mod old_rows;
#[path = "same_step_kv_read/other_tables.rs"]
mod other_tables;

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn aff(l: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear: l, words }
}

#[allow(non_snake_case)]
fn P(p: u64) -> VarData {
    VarData::Param(ParamIx(p))
}

/// Parameters: live rows N (0, from 1 to 8), live requests S (1, from 1 to 2), pages (2, from 1 to
/// 4).
const N: u64 = 0;
const S: u64 = 1;
const PAGES: u64 = 2;
/// Buffers: the pool, the slots (i64), the block table, the lengths, the starts (i32).
const POOL: u64 = 0;
const SLOTS: u64 = 1;
const TABLE: u64 = 2;
const LENS: u64 = 3;
const STARTS: u64 = 4;
/// Elements a row, bytes a row of a page, bytes a page.
const NE: i64 = 2;
const RB: i64 = 4;
const PB: i64 = 128;
/// Captured requests.
const RN: i64 = 2;

/// A page geometry: rows a page, pages a request, places a request.
#[derive(Clone, Copy)]
struct Geo {
    rp: i64,
    pp: i64,
    pl: i64,
}

const LLAMA: Geo = Geo {
    rp: 16,
    pp: 8192,
    pl: 131072,
};
const TINY: Geo = Geo {
    rp: 4,
    pp: 16,
    pl: 64,
};
const BOTH: [Geo; 2] = [LLAMA, TINY];

/// Table entries: two requests of `pp` pages.
fn tn(g: Geo) -> i64 {
    RN * g.pp
}

fn frame(g: Geo) -> FrameData {
    let one = |bytes: i64| AllocData {
        device: 0,
        tiles: vec![lin(bytes, vec![])],
    };
    FrameData {
        params: vec![(1, 8), (1, 2), (1, 4)],
        allocs: vec![one(4096), one(64), one(4 * tn(g)), one(64), one(64)],
        buffers: (0..5)
            .map(|b| BufferData {
                alloc: b,
                first: 0,
                count: 1,
            })
            .collect(),
    }
}

fn word(b: u64, k: i64, d: u64, kind: WordKindData) -> WordData {
    WordData {
        buffer: BufferIx(b),
        index: lin(k, vec![(1, D(d))]),
        kind,
    }
}

fn t_at(k: i64, d: u64) -> WordData {
    word(STARTS, k, d, WordKindData::I32)
}

fn len_at(d: u64) -> WordData {
    word(LENS, 0, d, WordKindData::I32)
}

fn slot() -> WordData {
    word(SLOTS, 0, 0, WordKindData::I64)
}

fn bt2(g: Geo, i: u64, j: u64) -> WordData {
    WordData {
        buffer: BufferIx(TABLE),
        index: lin(0, vec![(g.pp, D(i)), (1, D(j))]),
        kind: WordKindData::I32,
    }
}

fn node() -> NodeIdData {
    NodeIdData {
        base: NodeIx(5),
        sub: 0,
    }
}

/// Attention's port: rank 6 `(t, j, e, s, p, r)`, the served guards and cell.
fn read_view(g: Geo) -> ViewData {
    ViewData {
        rank: 6,
        bounds: vec![
            lin(0, vec![(1, P(N))]),
            lin(g.pl, vec![]),
            lin(NE, vec![]),
            lin(0, vec![(1, P(S))]),
            lin(g.pp, vec![]),
            lin(g.rp, vec![]),
        ],
        guards: vec![
            aff(lin(0, vec![(1, D(0))]), vec![(-1, t_at(0, 3))]),
            aff(lin(-1, vec![(-1, D(0))]), vec![(1, t_at(1, 3))]),
            aff(
                lin(0, vec![(1, D(0)), (-1, D(1))]),
                vec![(1, len_at(3)), (-1, t_at(1, 3))],
            ),
            aff(lin(0, vec![(1, D(1)), (-g.rp, D(4)), (-1, D(5))]), vec![]),
            aff(lin(0, vec![(-1, D(1)), (g.rp, D(4)), (1, D(5))]), vec![]),
        ],
        cells: vec![CellData {
            buffer: BufferIx(POOL),
            offset: aff(
                lin(0, vec![(RB, D(5)), (2, D(2))]),
                vec![(PB, bt2(g, 3, 4))],
            ),
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn read_target() -> TargetData {
    TargetData {
        node: node(),
        group: aff(lin(0, vec![(1, D(3))]), vec![]),
        index: aff(lin(0, vec![(1, D(1))]), vec![]),
        element: aff(lin(0, vec![(1, D(2))]), vec![]),
        pin: None,
    }
}

/// The KV write's output: rank 5 `(t, member, e, q, r)`.
fn write_view(g: Geo) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(POOL),
        offset: aff(lin(0, vec![(PB, D(3)), (RB, D(4)), (2, D(2))]), vec![]),
        width: 2,
    };
    ViewData {
        rank: 5,
        bounds: vec![
            lin(0, vec![(1, P(N))]),
            lin(1, vec![]),
            lin(NE, vec![]),
            lin(0, vec![(1, P(PAGES))]),
            lin(g.rp, vec![]),
        ],
        guards: vec![
            aff(lin(0, vec![]), vec![(1, slot())]),
            aff(lin(0, vec![(g.rp, D(3)), (1, D(4))]), vec![(-1, slot())]),
            aff(lin(0, vec![(-g.rp, D(3)), (-1, D(4))]), vec![(1, slot())]),
        ],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn write_target() -> TargetData {
    TargetData {
        node: node(),
        group: aff(lin(-2, vec![]), vec![]),
        index: aff(lin(0, vec![(1, D(0))]), vec![]),
        element: aff(lin(0, vec![(1, D(2))]), vec![]),
        pin: None,
    }
}

/// The slot fact, half `h`.
fn v1(g: Geo, h: u64) -> AssertData {
    let conclusion = if h == 0 {
        aff(
            lin(0, vec![(-1, D(3))]),
            vec![(1, slot()), (-g.rp, bt2(g, 1, 2))],
        )
    } else {
        aff(
            lin(0, vec![(1, D(3))]),
            vec![(g.rp, bt2(g, 1, 2)), (-1, slot())],
        )
    };
    AssertData::AllHold {
        rank: 4,
        bounds: vec![
            lin(0, vec![(1, P(N))]),
            lin(0, vec![(1, P(S))]),
            lin(g.pp, vec![]),
            lin(g.rp, vec![]),
        ],
        guards: vec![
            aff(lin(0, vec![(1, D(0))]), vec![(-1, t_at(0, 1))]),
            aff(lin(-1, vec![(-1, D(0))]), vec![(1, t_at(1, 1))]),
            aff(
                lin(0, vec![(g.rp, D(2)), (1, D(3)), (-1, D(0))]),
                vec![(-1, len_at(1)), (1, t_at(1, 1))],
            ),
            aff(
                lin(0, vec![(1, D(0)), (-g.rp, D(2)), (-1, D(3))]),
                vec![(1, len_at(1)), (-1, t_at(1, 1))],
            ),
        ],
        conclusion,
    }
}

/// The table facts, half `h`.
fn r1(g: Geo, h: u64) -> AssertData {
    let b = word(TABLE, 0, 0, WordKindData::I32);
    let conclusion = if h == 0 {
        aff(lin(0, vec![]), vec![(1, b)])
    } else {
        aff(lin(-1, vec![(1, P(PAGES))]), vec![(-1, b)])
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(tn(g), vec![])],
        guards: vec![],
        conclusion,
    }
}

fn r3() -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(RN, vec![])],
        guards: vec![],
        conclusion: aff(lin(0, vec![]), vec![(1, t_at(0, 0))]),
    }
}

/// The split: `oldlen(s) - 1 - j >= 0`.
fn split() -> AffineData {
    aff(
        lin(-1, vec![(-1, D(1))]),
        vec![(1, len_at(3)), (-1, t_at(1, 3)), (1, t_at(0, 3))],
    )
}

fn contract(inputs: Vec<ViewData>, writes: Vec<ViewData>, outputs: Vec<ViewData>) -> ContractData {
    ContractData {
        events: vec![EventData {
            launches: vec![],
            preds: vec![],
            reads: vec![],
            writes,
            int_pre: vec![],
            int_post: vec![],
        }],
        items: aff(lin(1, vec![]), vec![]),
        inputs: inputs
            .into_iter()
            .map(|v| PortData {
                view: v,
                members: aff(lin(1, vec![]), vec![]),
                zero: vec![],
                mirror: None,
                pin: None,
            })
            .collect(),
        body: vec![],
        outputs: outputs
            .into_iter()
            .map(|v| OutputData {
                view: v,
                source: OperandData::Input(0),
                live: vec![],
                pin: None,
            })
            .collect(),
    }
}

fn unit(contract: u64, inputs: Vec<TargetData>, outputs: Vec<TargetData>) -> UnitData {
    UnitData {
        contract: ContractIx(contract),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(lin(0, vec![]), vec![]),
            item_index: aff(lin(0, vec![]), vec![]),
            inputs,
            outputs,
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// The plan: unit 0 the KV write, unit 1 the attention; entry facts 0 to 4 the slot, table and
/// start facts. `facts` are the new-row piece's carried facts; the old-row piece is a placeholder
/// (the new-row piece is checked first).
fn plan_with(g: Geo, read: ViewData, write: ViewData, facts: Vec<SrcData>) -> DeploymentData {
    let pieces = vec![
        PieceData {
            src: ValSrcData::Entry(0),
            reindex: ReindexData {
                sig: vec![lin(0, vec![])],
                hints: vec![],
            },
            facts: vec![],
            live: vec![],
            alias: vec![],
        },
        PieceData {
            src: ValSrcData::Out {
                unit: UnitIx(0),
                output: 0,
            },
            reindex: ReindexData {
                sig: vec![],
                hints: vec![],
            },
            facts,
            live: vec![],
            alias: vec![],
        },
    ];
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![
            contract(vec![], vec![write.clone()], vec![write]),
            contract(vec![read], vec![], vec![]),
        ],
        plans: vec![PlanData {
            units: vec![
                unit(0, vec![], vec![write_target()]),
                unit(1, vec![read_target()], vec![]),
            ],
            streams: 1,
            entry: vec![v1(g, 0), v1(g, 1), r1(g, 0), r1(g, 1), r3()],
            exit: vec![],
            exit_srcs: vec![],
            frame: frame(g),
            captured: None,
            hints: vec![ProofHint::Pieces {
                unit: Some(UnitIx(1)),
                port: 0,
                guards: vec![split()],
                pieces,
            }],
        }],
    }
}

fn served_facts() -> Vec<SrcData> {
    (0..5).map(SrcData::Entry).collect()
}

fn check(d: &DeploymentData) -> Result<(), Refusal> {
    let mut steps = 0;
    check_value_sources(
        d,
        &Arc::new(NodesData { expansions: vec![] }),
        &Sequential,
        &mut steps,
    )
}

fn failed(cause: &'static str) -> Result<(), Refusal> {
    refused(cause, vec![1])
}

fn refused(cause: &'static str, values: Vec<i64>) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(1)),
        contract: None,
        buffer: None,
        port: Some(0),
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values,
    })
}

#[test]
fn the_served_new_rows_reach_the_link_check() {
    // Every form is the served one; with no graph nodes the names rule shows no link, so the piece
    // stops there by name.
    for g in BOTH {
        assert_eq!(
            check(&plan_with(g, read_view(g), write_view(g), served_facts())),
            failed(CAUSE_LINK_UNSHOWN)
        );
    }
}

#[test]
fn a_read_of_another_page_is_not_the_served_form() {
    for g in BOTH {
        let mut read = read_view(g);
        read.cells[0].offset.words[0].1 = bt2(g, 3, 5);
        assert_eq!(
            check(&plan_with(g, read, write_view(g), served_facts())),
            failed(CAUSE_NEW_ROWS_FORM)
        );
    }
}

#[test]
fn a_write_whose_row_is_off_by_one_is_not_the_served_form() {
    for g in BOTH {
        let mut write = write_view(g);
        write.guards[1].linear.constant = 1;
        assert_eq!(
            check(&plan_with(g, read_view(g), write, served_facts())),
            failed(CAUSE_NEW_ROWS_FORM)
        );
    }
}

#[test]
fn new_rows_without_the_slot_fact_are_not_the_served_form() {
    // The table facts twice where the slot fact belongs.
    let facts = || {
        vec![
            SrcData::Entry(2),
            SrcData::Entry(3),
            SrcData::Entry(2),
            SrcData::Entry(3),
            SrcData::Entry(4),
        ]
    };
    for g in BOTH {
        assert_eq!(
            check(&plan_with(g, read_view(g), write_view(g), facts())),
            failed(CAUSE_NEW_ROWS_FORM)
        );
    }
}

#[test]
fn new_rows_with_four_facts_are_not_the_served_form() {
    let facts = || {
        vec![
            SrcData::Entry(0),
            SrcData::Entry(1),
            SrcData::Entry(2),
            SrcData::Entry(3),
        ]
    };
    for g in BOTH {
        assert_eq!(
            check(&plan_with(g, read_view(g), write_view(g), facts())),
            failed(CAUSE_NEW_ROWS_FORM)
        );
    }
}

// The page geometry comes from the read's bounds; every other form must say the same numbers.
#[test]
fn a_read_whose_page_guard_says_16_rows_on_a_4_row_view_is_refused() {
    let mut read = read_view(TINY);
    read.guards[3] = read_view(LLAMA).guards[3].clone();
    assert_eq!(
        check(&plan_with(TINY, read, write_view(TINY), served_facts())),
        failed(CAUSE_NEW_ROWS_FORM)
    );
}

#[test]
fn a_write_of_16_rows_a_page_against_a_4_row_read_is_refused() {
    assert_eq!(
        check(&plan_with(
            TINY,
            read_view(TINY),
            write_view(LLAMA),
            served_facts()
        )),
        failed(CAUSE_NEW_ROWS_FORM)
    );
}

#[test]
fn a_slot_fact_of_16_rows_a_page_against_a_4_row_read_is_refused() {
    // 16 rows a page, the tiny table's pages: the fact's words stay inside their buffers, so only
    // its form is wrong.
    let rows16 = Geo {
        rp: LLAMA.rp,
        ..TINY
    };
    let mut d = plan_with(TINY, read_view(TINY), write_view(TINY), served_facts());
    d.plans[0].entry[0] = v1(rows16, 0);
    d.plans[0].entry[1] = v1(rows16, 1);
    assert_eq!(check(&d), failed(CAUSE_NEW_ROWS_FORM));
}

#[test]
fn a_table_of_8192_pages_a_request_against_a_16_page_read_is_refused() {
    let mut read = read_view(TINY);
    read.cells[0].offset.words[0].1 = bt2(LLAMA, 3, 4);
    assert_eq!(
        check(&plan_with(TINY, read, write_view(TINY), served_facts())),
        failed(CAUSE_NEW_ROWS_FORM)
    );
}

#[test]
fn a_table_too_short_for_its_requests_is_refused() {
    // Table facts over `pp` entries: room for one request of pages, but the frame admits two.
    let mut d = plan_with(TINY, read_view(TINY), write_view(TINY), served_facts());
    for h in 0..2 {
        if let AssertData::AllHold { bounds, .. } = &mut d.plans[0].entry[2 + h] {
            bounds[0] = lin(TINY.pp, vec![]);
        }
    }
    assert_eq!(check(&d), failed(CAUSE_NEW_ROWS_FORM));
}

/// The table's bound as a launch parameter: `pp * slots` entries, `slots` the frame parameter 3 in
/// this range, over a table buffer of `rows` rows.
fn over_slots(g: Geo, slots: (i64, i64), rows: i64) -> DeploymentData {
    let mut d = plan_with(g, read_view(g), write_view(g), served_facts());
    d.plans[0].frame.params.push(slots);
    d.plans[0].frame.allocs[TABLE as usize].tiles[0] = lin(4 * g.pp * rows, vec![]);
    for h in 0..2 {
        if let AssertData::AllHold { bounds, .. } = &mut d.plans[0].entry[2 + h] {
            bounds[0] = lin(0, vec![(g.pp, P(3))]);
        }
    }
    d
}

#[test]
fn a_table_bounded_by_a_parameter_is_read_at_its_smallest() {
    for g in BOTH {
        // Two requests at most: a row for each at every slot count reaches the link check, as a
        // constant bound does.
        for slots in [(2, 2), (2, 256)] {
            assert_eq!(
                check(&over_slots(g, slots, slots.1)),
                failed(CAUSE_LINK_UNSHOWN),
                "{slots:?}"
            );
        }
        // A slot count the frame admits is a row short of the requests.
        for slots in [(1, 1), (1, 256)] {
            assert_eq!(
                check(&over_slots(g, slots, 256)),
                failed(CAUSE_NEW_ROWS_FORM),
                "{slots:?}"
            );
        }
    }
}

/// The table's buffer has an entry for every one the facts speak of, at the largest slot count the
/// frame admits: one row short of it, or room for the smallest count only, is refused.
#[test]
fn a_table_buffer_short_of_the_largest_slot_count_is_refused() {
    for g in BOTH {
        for (slots, rows) in [((2, 3), 2), ((2, 256), 255), ((2, 256), 2)] {
            // Piece 1, its fact 2: the first of the two table facts.
            assert_eq!(
                check(&over_slots(g, slots, rows)),
                refused(CAUSE_FACT_OUTSIDE, vec![1, 2]),
                "{slots:?} over {rows} rows"
            );
        }
    }
}

/// A pool exit fact: rank 5 `(j, e, s, p, r)`, guards `len[s] - 1 - j` and the page halves, the
/// port's cell.
fn exit_view(g: Geo) -> ViewData {
    ViewData {
        rank: 5,
        bounds: vec![
            lin(g.pl, vec![]),
            lin(NE, vec![]),
            lin(0, vec![(1, P(S))]),
            lin(g.pp, vec![]),
            lin(g.rp, vec![]),
        ],
        guards: vec![
            aff(lin(-1, vec![(-1, D(0))]), vec![(1, len_at(2))]),
            aff(lin(0, vec![(1, D(0)), (-g.rp, D(3)), (-1, D(4))]), vec![]),
            aff(lin(0, vec![(-1, D(0)), (g.rp, D(3)), (1, D(4))]), vec![]),
        ],
        cells: vec![CellData {
            buffer: BufferIx(POOL),
            offset: aff(
                lin(0, vec![(RB, D(4)), (2, D(1))]),
                vec![(PB, bt2(g, 2, 3))],
            ),
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn exit_target() -> TargetData {
    TargetData {
        node: node(),
        group: aff(lin(0, vec![(1, D(2))]), vec![]),
        index: aff(lin(0, vec![(1, D(0))]), vec![]),
        element: aff(lin(0, vec![(1, D(1))]), vec![]),
        pin: None,
    }
}

/// The bound on the starts (`query_end_fact`): `N - T[s+1] >= 0` for `s < S`.
fn r5() -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(0, vec![(1, P(S))])],
        guards: vec![],
        conclusion: aff(lin(0, vec![(1, P(N))]), vec![(-1, t_at(1, 0))]),
    }
}

/// The exit's split: `oldlen(s) - 1 - j >= 0`, the request at coordinate 2.
fn exit_split() -> AffineData {
    aff(
        lin(-1, vec![(-1, D(0))]),
        vec![(1, len_at(2)), (-1, t_at(1, 2)), (1, t_at(0, 2))],
    )
}

/// The plan of `plan_with`, with the exit fact `exit` (exit 0) read in two pieces at the plan's end
/// and `r5` as entry 5.
fn exit_plan(g: Geo, exit: ViewData, facts: Vec<SrcData>) -> DeploymentData {
    let mut d = plan_with(g, read_view(g), write_view(g), served_facts());
    let pieces = vec![
        PieceData {
            src: ValSrcData::Entry(0),
            reindex: ReindexData {
                sig: vec![lin(0, vec![])],
                hints: vec![],
            },
            facts: vec![],
            live: vec![],
            alias: vec![],
        },
        PieceData {
            src: ValSrcData::Out {
                unit: UnitIx(0),
                output: 0,
            },
            reindex: ReindexData {
                sig: vec![],
                hints: vec![],
            },
            facts,
            live: vec![],
            alias: vec![],
        },
    ];
    let p = &mut d.plans[0];
    p.entry.push(r5());
    p.exit = vec![AssertData::Stores {
        view: exit,
        target: exit_target(),
    }];
    p.units[1].binding.inputs = vec![];
    d.contracts[1].inputs = vec![];
    p.hints = vec![ProofHint::Pieces {
        unit: None,
        port: 0,
        guards: vec![exit_split()],
        pieces,
    }];
    d
}

fn exit_facts() -> Vec<SrcData> {
    (0..6).map(SrcData::Entry).collect()
}

fn exit_failed(cause: &'static str) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: None,
        contract: None,
        buffer: None,
        port: Some(0),
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values: vec![1],
    })
}

#[test]
fn the_served_exit_rows_reach_the_link_check() {
    for g in BOTH {
        assert_eq!(
            check(&exit_plan(g, exit_view(g), exit_facts())),
            exit_failed(CAUSE_LINK_UNSHOWN)
        );
    }
}

#[test]
fn exit_rows_without_r5_are_not_the_served_form() {
    // The start fact where `r5` belongs.
    let mut facts = exit_facts();
    facts[5] = SrcData::Entry(4);
    for g in BOTH {
        assert_eq!(
            check(&exit_plan(g, exit_view(g), facts.clone())),
            exit_failed(CAUSE_NEW_ROWS_FORM)
        );
    }
}

#[test]
fn an_exit_read_on_another_length_is_not_the_served_form() {
    for g in BOTH {
        let mut exit = exit_view(g);
        exit.guards[0].words[0].1 = len_at(3);
        assert_eq!(
            check(&exit_plan(g, exit, exit_facts())),
            exit_failed(CAUSE_NEW_ROWS_FORM)
        );
    }
}

#[test]
fn an_exit_whose_page_guard_says_16_rows_on_a_4_row_view_is_refused() {
    let mut exit = exit_view(TINY);
    exit.guards[1] = exit_view(LLAMA).guards[1].clone();
    assert_eq!(
        check(&exit_plan(TINY, exit, exit_facts())),
        exit_failed(CAUSE_NEW_ROWS_FORM)
    );
}

// ---------------------------------------------------------------- A store whose old pages leave
/// How many pages of each request have left (i32).
const FIRST: u64 = 5;

/// `first[pt[d] + k]`.
fn first_at(k: i64, d: u64) -> WordData {
    word(FIRST, k, d, WordKindData::I32)
}

/// The guards of a view or a fact, to be changed.
fn guards_of(a: &mut AssertData) -> &mut Vec<AffineData> {
    let (AssertData::AllHold { guards, .. }
    | AssertData::Stores {
        view: ViewData { guards, .. },
        ..
    }) = a
    else {
        unreachable!("a fact with guards")
    };
    guards
}

/// `d` with a table of first pages: entry `p` of request `s` is its page `p + first[s]` in the
/// read, in both halves of the slot fact and in the exit fact, if there is one. The words stand
/// where the contracts put them: after the others, but in front in the fact's third guard.
fn pages_left(g: Geo, mut d: DeploymentData) -> DeploymentData {
    let f = &mut d.plans[0].frame;
    f.allocs.push(AllocData {
        device: 0,
        tiles: vec![lin(64, vec![])],
    });
    f.buffers.push(BufferData {
        alloc: FIRST,
        first: 0,
        count: 1,
    });
    for port in &mut d.contracts[1].inputs {
        port.view.guards[3].words.push((-g.rp, first_at(0, 3)));
        port.view.guards[4].words.push((g.rp, first_at(0, 3)));
    }
    for entry in &mut d.plans[0].entry[..2] {
        let fact = guards_of(entry);
        fact[2].words.insert(0, (g.rp, first_at(0, 1)));
        fact[3].words.push((-g.rp, first_at(0, 1)));
    }
    for exit in &mut d.plans[0].exit {
        let page = guards_of(exit);
        page[1].words.push((-g.rp, first_at(0, 2)));
        page[2].words.push((g.rp, first_at(0, 2)));
    }
    d
}

fn shifted(g: Geo) -> DeploymentData {
    pages_left(g, plan_with(g, read_view(g), write_view(g), served_facts()))
}

#[test]
fn new_rows_behind_pages_that_left_reach_the_link_check() {
    for g in BOTH {
        assert_eq!(check(&shifted(g)), failed(CAUSE_LINK_UNSHOWN));
    }
}

/// The write's fact, printed from the MI210's `kv_write_slid`, by the words of its third and fourth
/// guard: the coefficient over the rows of a page, the buffer, and the constant of the index.
#[test]
fn the_slot_fact_has_the_words_that_the_contracts_write() {
    for g in BOTH {
        let mut d = shifted(g);
        let fact = guards_of(&mut d.plans[0].entry[0]);
        let words = |a: &AffineData| {
            a.words
                .iter()
                .map(|(k, w)| (*k, w.buffer.0, w.index.constant))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            words(&fact[2]),
            [(g.rp, FIRST, 0), (-1, LENS, 0), (1, STARTS, 1)]
        );
        assert_eq!(
            words(&fact[3]),
            [(1, LENS, 0), (-1, STARTS, 1), (-g.rp, FIRST, 0)]
        );
    }
}

/// Planted: the read and the write disagree on how many pages have left. Each is refused as not the
/// served form.
#[test]
fn a_read_and_a_write_that_count_other_pages_as_left_are_refused() {
    type Edit = fn(Geo, &mut DeploymentData);
    fn fact(d: &mut DeploymentData, h: usize, guard: usize) -> &mut Vec<(i64, WordData)> {
        &mut guards_of(&mut d.plans[0].entry[h])[guard].words
    }
    fn read(d: &mut DeploymentData, guard: usize) -> &mut Vec<(i64, WordData)> {
        &mut d.contracts[1].inputs[0].view.guards[guard].words
    }
    let edits: [(&str, Edit); 9] = [
        ("the write names every page as listed", |_, d| {
            for h in 0..2 {
                fact(d, h, 2).remove(0);
                fact(d, h, 3).pop();
            }
        }),
        ("the read names every page as listed", |_, d| {
            read(d, 3).clear();
            read(d, 4).clear();
        }),
        ("the write's word is the next request's", |_, d| {
            fact(d, 0, 2)[0].1 = first_at(1, 1)
        }),
        ("the write's word is the token row's", |_, d| {
            fact(d, 1, 3)[2].1 = first_at(0, 0)
        }),
        ("the write's word is another table's", |_, d| {
            fact(d, 0, 3)[2].1 = len_at(1)
        }),
        ("the read's word is the next request's", |_, d| {
            read(d, 4)[0].1 = first_at(1, 3)
        }),
        ("the read's halves count from two tables", |_, d| {
            read(d, 4)[0].1 = len_at(3)
        }),
        ("one page too many", |g, d| {
            guards_of(&mut d.plans[0].entry[0])[2].linear.constant = g.rp
        }),
        ("a page counts as one row", |_, d| read(d, 3)[0].0 = -1),
    ];
    for g in BOTH {
        for (what, edit) in edits {
            let mut d = shifted(g);
            edit(g, &mut d);
            assert_eq!(check(&d), failed(CAUSE_NEW_ROWS_FORM), "{what}");
        }
    }
}

/// The exit fact with pages gone, and planted: one of its page guards still names every page as
/// listed, or counts from the next request's word.
#[test]
fn exit_rows_behind_pages_that_left_reach_the_link_check() {
    for g in BOTH {
        let shifted = || pages_left(g, exit_plan(g, exit_view(g), exit_facts()));
        assert_eq!(check(&shifted()), exit_failed(CAUSE_LINK_UNSHOWN));
        for guard in [1, 2] {
            let mut listed = shifted();
            guards_of(&mut listed.plans[0].exit[0])[guard].words.clear();
            assert_eq!(
                check(&listed),
                exit_failed(CAUSE_NEW_ROWS_FORM),
                "guard {guard}"
            );
            let mut next = shifted();
            guards_of(&mut next.plans[0].exit[0])[guard].words[0].1 = first_at(1, 2);
            assert_eq!(
                check(&next),
                exit_failed(CAUSE_NEW_ROWS_FORM),
                "guard {guard}"
            );
        }
    }
}

// ---------------------------------------------------------------- A read through a window
/// The first position that each token row reads (i32).
const LOW: u64 = 6;
/// How many positions the kernel counts on each request's listed pages (i32).
const LISTED: u64 = 7;
/// The most members a row has.
const WINDOW: i64 = 5;

/// `low[t]`, at the row's coordinate.
fn low_at() -> WordData {
    word(LOW, 0, 0, WordKindData::I32)
}

/// `listed[pt[d]]`.
fn listed_at(d: u64) -> WordData {
    word(LISTED, 0, d, WordKindData::I32)
}

/// A fact over one coordinate below `bound`.
fn each(bound: LinearData, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards: vec![],
        conclusion,
    }
}

/// The plan of `shifted`, whose attention names member `j` of row `t` as position `low[t] + j`. The
/// unit states, from entry facts 5 to 7, that no first position is below 0, no request longer than
/// `pl`, and that a request lists every position from its first page on.
fn windowed(g: Geo) -> DeploymentData {
    let mut d = shifted(g);
    let port = &mut d.contracts[1].inputs[0].view;
    port.bounds[1] = lin(WINDOW, vec![]);
    port.guards[2].words.push((-1, low_at()));
    port.guards[3].words.insert(0, (1, low_at()));
    port.guards[4].words.insert(0, (-1, low_at()));
    port.guards.push(aff(
        lin(-1, vec![(-g.rp, D(4)), (-1, D(5))]),
        vec![(1, listed_at(3))],
    ));
    let lists = vec![(1, listed_at(0)), (-1, len_at(0)), (g.rp, first_at(0, 0))];
    let facts = [
        each(
            lin(0, vec![(1, P(N))]),
            aff(lin(0, vec![]), vec![(1, low_at())]),
        ),
        each(
            lin(RN, vec![]),
            aff(lin(g.pl, vec![]), vec![(-1, len_at(0))]),
        ),
        each(lin(0, vec![(1, P(S))]), aff(lin(0, vec![]), lists)),
    ];
    d.contracts[1].events[0].int_pre = facts.to_vec();
    let p = &mut d.plans[0];
    for alloc in [LOW, LISTED] {
        p.frame.allocs.push(AllocData {
            device: 0,
            tiles: vec![lin(64, vec![])],
        });
        p.frame.buffers.push(BufferData {
            alloc,
            first: 0,
            count: 1,
        });
    }
    p.entry.extend(facts);
    p.units[1].binding.inputs[0].index.words = vec![(1, low_at())];
    p.units[1].int_srcs = vec![EventFactSourcesData {
        srcs: vec![SrcData::Entry(5), SrcData::Entry(6), SrcData::Entry(7)],
    }];
    d
}

#[test]
fn a_read_behind_a_window_reaches_the_link_check() {
    for g in BOTH {
        assert_eq!(check(&windowed(g)), failed(CAUSE_LINK_UNSHOWN));
    }
}

/// Planted: a read that is not the one by position under another name, or a unit without one of the
/// three facts, is refused by name.
#[test]
fn another_read_counted_from_a_word_is_refused() {
    type Edit = fn(&mut DeploymentData);
    fn port(d: &mut DeploymentData) -> &mut ViewData {
        &mut d.contracts[1].inputs[0].view
    }
    fn fact(d: &mut DeploymentData, i: usize) -> &mut AssertData {
        &mut d.contracts[1].events[0].int_pre[i]
    }
    fn conclusion(a: &mut AssertData) -> &mut AffineData {
        let AssertData::AllHold { conclusion, .. } = a else {
            unreachable!("a plain fact")
        };
        conclusion
    }
    let edits: [(&str, Edit); 20] = [
        ("the name leaves the last place out", |d| {
            d.plans[0].units[1].binding.inputs[0].index.linear.constant = 1;
        }),
        ("the name counts from the length", |d| {
            d.plans[0].units[1].binding.inputs[0].index.words[0].1 = len_at(0);
        }),
        ("one place past the row's own", |d| {
            port(d).guards[2].linear.constant = 1
        }),
        ("a page guard without the first position", |d| {
            drop(port(d).guards[3].words.remove(0))
        }),
        ("the next row's first position", |d| {
            port(d).guards[4].words[0].1 = word(LOW, 1, 0, WordKindData::I32)
        }),
        ("a cell that depends on the member", |d| {
            port(d).cells[0].offset.linear.terms[1].1 = D(1)
        }),
        ("no fact on the first positions", |d| {
            conclusion(fact(d, 0)).linear.constant = 1
        }),
        ("a fact on every other row's first position", |d| {
            conclusion(fact(d, 0)).words[0].1.index.terms[0].0 = 2;
        }),
        ("no fact on the lengths", |d| {
            conclusion(fact(d, 1)).words[0].1 = t_at(0, 0)
        }),
        ("a fact on one request's length", |d| {
            let AssertData::AllHold { bounds, .. } = fact(d, 1) else {
                unreachable!("a plain fact")
            };
            bounds[0].constant = 1;
        }),
        ("no guard on the listed places", |d| {
            drop(port(d).guards.pop())
        }),
        ("one place more than the request lists", |d| {
            port(d).guards[5].linear.constant = 0
        }),
        ("the next request's listed places", |d| {
            port(d).guards[5].words[0].1.index.constant = 1
        }),
        ("the listed places of the row's number", |d| {
            port(d).guards[5].words[0].1 = listed_at(0)
        }),
        ("no fact on the listed places", |d| {
            conclusion(fact(d, 2)).linear.constant = 1
        }),
        ("a fact on the next request's listed places", |d| {
            conclusion(fact(d, 2)).words[0].1.index.constant = 1
        }),
        (
            "the entry says less of the listed places than the reading unit",
            |d| {
                conclusion(&mut d.plans[0].entry[7]).linear.constant = 1;
            },
        ),
        ("the sources of the facts for each other", |d| {
            d.plans[0].units[1].int_srcs[0].srcs.reverse();
        }),
        ("no source at all", |d| d.plans[0].units[1].int_srcs.clear()),
        ("the cut one row later", |d| {
            let ProofHint::Pieces { guards, .. } = &mut d.plans[0].hints[0];
            guards[0].linear.constant = 0;
        }),
    ];
    for g in BOTH {
        for (what, edit) in edits {
            let mut d = windowed(g);
            edit(&mut d);
            assert_eq!(check(&d), refused(CAUSE_WINDOW_READ_FORM, vec![]), "{what}");
        }
    }
}

// ---------------------------------------------------------------- A read of a whole group
/// The position after the last one of each token row's group (i32).
const HIGH: u64 = 8;

/// `high[t + k]`, at the row's coordinate.
fn high_at(k: i64) -> WordData {
    word(HIGH, k, 0, WordKindData::I32)
}

/// A fact over the live rows and their requests.
fn of_rows(conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 2,
        bounds: vec![lin(0, vec![(1, P(N))]), lin(0, vec![(1, P(S))])],
        guards: vec![
            aff(lin(0, vec![(1, D(0))]), vec![(-1, t_at(0, 1))]),
            aff(lin(-1, vec![(-1, D(0))]), vec![(1, t_at(1, 1))]),
        ],
        conclusion,
    }
}

/// The plan of `windowed`, whose rows read up to the end of their group, not to their own position.
/// Entry facts 8 to 11 say more: that the end is after the row's own position, that it is within
/// the request's length, that each row reads a position, and that a request's rows are among the
/// rows.
fn grouped(g: Geo) -> DeploymentData {
    let mut d = windowed(g);
    let port = &mut d.contracts[1].inputs[0].view;
    port.guards[2] = aff(
        lin(-1, vec![(-1, D(1))]),
        vec![(1, high_at(0)), (-1, low_at())],
    );
    let facts = [
        of_rows(aff(
            lin(-1, vec![(-1, D(0))]),
            vec![(1, high_at(0)), (-1, len_at(1)), (1, t_at(1, 1))],
        )),
        of_rows(aff(lin(0, vec![]), vec![(1, len_at(1)), (-1, high_at(0))])),
        each(
            lin(0, vec![(1, P(N))]),
            aff(lin(-1, vec![]), vec![(1, high_at(0)), (-1, low_at())]),
        ),
        each(
            lin(0, vec![(1, P(S))]),
            aff(lin(0, vec![(1, P(N))]), vec![(-1, t_at(1, 0))]),
        ),
    ];
    d.contracts[1].events[0].int_pre.extend(facts.clone());
    let p = &mut d.plans[0];
    p.frame.allocs.push(AllocData {
        device: 0,
        tiles: vec![lin(64, vec![])],
    });
    p.frame.buffers.push(BufferData {
        alloc: HIGH,
        first: 0,
        count: 1,
    });
    p.entry.extend(facts);
    p.units[1].int_srcs[0].srcs = (5..12).map(SrcData::Entry).collect();
    d
}

#[test]
fn a_read_of_a_group_reaches_the_link_check() {
    for g in BOTH {
        assert_eq!(check(&grouped(g)), failed(CAUSE_LINK_UNSHOWN));
    }
}

/// The served contracts also say how many positions a row reads at most, before they say that its
/// group ends within the length: two words, the end and the first position. The table of first
/// positions is not that of the lengths.
#[test]
fn the_most_members_of_a_group_do_not_pass_for_its_length() {
    for g in BOTH {
        let mut d = grouped(g);
        let most = each(
            lin(0, vec![(1, P(N))]),
            aff(lin(WINDOW, vec![]), vec![(-1, high_at(0)), (1, low_at())]),
        );
        d.contracts[1].events[0].int_pre.insert(3, most.clone());
        let p = &mut d.plans[0];
        p.units[1].int_srcs[0].srcs.insert(3, SrcData::Entry(12));
        p.entry.push(most);
        assert_eq!(check(&d), failed(CAUSE_LINK_UNSHOWN));
    }
}

/// The contracts of a step with pictures also say that a row which sees past itself has the end of
/// the next one. One half of that has the form in which the lengths are said, by the end of another
/// row in their place, and may stand in front of all others.
#[test]
fn the_end_of_the_next_row_does_not_pass_for_a_length() {
    for g in BOTH {
        let mut d = grouped(g);
        let next = of_rows(aff(lin(0, vec![]), vec![(1, high_at(1)), (-1, high_at(0))]));
        d.contracts[1].events[0].int_pre.insert(0, next.clone());
        let p = &mut d.plans[0];
        p.units[1].int_srcs[0].srcs.insert(0, SrcData::Entry(12));
        p.entry.push(next);
        assert_eq!(check(&d), failed(CAUSE_LINK_UNSHOWN));
    }
}

/// A unit that reads two stores by groups says of each that a group ends within the request's
/// length, with one table of the groups' ends for both. The other store's fact is as right as the
/// port's own, and may stand in front of it.
#[test]
fn the_lengths_of_another_store_do_not_pass_for_the_ports_own() {
    for g in BOTH {
        let mut d = grouped(g);
        let mut other = of_rows(aff(lin(0, vec![]), vec![(1, len_at(1)), (-1, high_at(0))]));
        let AssertData::AllHold {
            guards, conclusion, ..
        } = &mut other
        else {
            unreachable!("a plain fact")
        };
        let tables = guards.iter_mut().chain([conclusion]);
        for (_, w) in tables.flat_map(|a| &mut a.words) {
            if w.buffer != BufferIx(HIGH) {
                w.index.constant += 4;
            }
        }
        d.contracts[1].events[0].int_pre.insert(0, other.clone());
        let p = &mut d.plans[0];
        p.units[1].int_srcs[0].srcs.insert(0, SrcData::Entry(12));
        p.entry.push(other);
        assert_eq!(check(&d), failed(CAUSE_LINK_UNSHOWN));
    }
}

/// Planted: each of the seven facts gone or about something else, and a read that ends elsewhere.
/// The number is the fact's; none stands where the read's form is not found without it.
#[test]
fn a_read_of_a_group_without_one_of_its_facts_is_refused() {
    type Edit = fn(&mut DeploymentData);
    fn upto(d: &mut DeploymentData) -> &mut AffineData {
        &mut d.contracts[1].inputs[0].view.guards[2]
    }
    fn said(d: &mut DeploymentData, i: usize) -> &mut AffineData {
        let AssertData::AllHold { conclusion, .. } = &mut d.contracts[1].events[0].int_pre[i]
        else {
            unreachable!("a plain fact")
        };
        conclusion
    }
    let edits: [(&str, Edit, Vec<i64>); 14] = [
        (
            "no fact on the first positions",
            |d| said(d, 0).linear.constant = 1,
            vec![0],
        ),
        (
            "no fact on the lengths",
            |d| said(d, 1).words[0].1 = t_at(0, 0),
            vec![],
        ),
        (
            "no fact on the listed places",
            |d| said(d, 2).linear.constant = 1,
            vec![2],
        ),
        (
            "the group may end at the row's own position",
            |d| said(d, 3).linear.constant = 0,
            vec![3],
        ),
        (
            "the group may end behind the length",
            |d| said(d, 4).linear.constant = 1,
            vec![4],
        ),
        (
            "the group ends within the next request's length",
            |d| said(d, 4).words[0].1.index.constant = 1,
            vec![],
        ),
        (
            "a row may read nothing",
            |d| said(d, 5).linear.constant = 0,
            vec![5],
        ),
        (
            "a request's rows may go past the rows",
            |d| said(d, 6).linear.constant = 1,
            vec![6],
        ),
        (
            "only a request's first row is among the rows",
            |d| said(d, 6).words[0].1 = t_at(0, 0),
            vec![6],
        ),
        (
            "the entry says less of the rows than the reading unit",
            |d| {
                let AssertData::AllHold { conclusion, .. } = &mut d.plans[0].entry[11] else {
                    unreachable!("a plain fact")
                };
                conclusion.linear.constant = 1;
            },
            vec![],
        ),
        (
            "one position past the group",
            |d| upto(d).linear.constant = 0,
            vec![],
        ),
        (
            "the next row's end",
            |d| upto(d).words[0].1 = high_at(1),
            vec![],
        ),
        (
            "the end and the first position for each other",
            |d| upto(d).words.reverse(),
            vec![],
        ),
        (
            "no source at all",
            |d| d.plans[0].units[1].int_srcs.clear(),
            vec![],
        ),
    ];
    for g in BOTH {
        for (what, edit, at) in &edits {
            let mut d = grouped(g);
            edit(&mut d);
            assert_eq!(
                check(&d),
                refused(CAUSE_GROUP_READ_FORM, at.clone()),
                "{what}"
            );
        }
    }
}

// ---------------------------------------------------------------- A value kept once in `k` places
/// How many cached positions each token row reads (i32): the one more table of a packed plan.
const CLOSED: u64 = 5;
/// Numbers of places a row, and pages of 4 or 16 such rows.
const PACKED: [i64; 3] = [2, 4, 128];

/// `closed[pt[0] + k]`.
fn closed_at(k: i64) -> WordData {
    word(CLOSED, k, 0, WordKindData::I32)
}

/// `a` with places for rows: row `i = pt[row]` becomes its place `k i + k-1`.
fn in_places(a: &mut AffineData, k: i64, row: u64) {
    for (c, v) in &mut a.linear.terms {
        if matches!(v, D(d) if *d == row) {
            a.linear.constant += *c * (k - 1);
            *c *= k;
        }
    }
}

/// The write of rows of `k` places: rank 6 `(t, member, e, z, q, r)`, where `z` is the slot's
/// quotient by `k`, plus one.
fn packed_view(g: Geo, k: i64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(POOL),
        offset: aff(lin(0, vec![(PB, D(4)), (RB, D(5)), (2, D(2))]), vec![]),
        width: 2,
    };
    let mut v = write_view(g);
    v.rank = 6;
    v.bounds.insert(3, lin(1, vec![(g.rp, P(PAGES))]));
    v.guards = vec![
        aff(lin(0, vec![]), vec![(1, slot())]),
        aff(lin(1, vec![(-k, D(3))]), vec![(1, slot())]),
        aff(lin(k, vec![(-k, D(3))]), vec![(1, slot())]),
        aff(lin(-1, vec![(k, D(3))]), vec![(-1, slot())]),
        aff(lin(1, vec![(g.rp, D(4)), (1, D(5)), (-1, D(3))]), vec![]),
        aff(lin(-1, vec![(1, D(3)), (-g.rp, D(4)), (-1, D(5))]), vec![]),
    ];
    (v.cells, v.write_units) = (vec![cell()], vec![cell()]);
    v
}

/// The plan's write view.
fn set_write(d: &mut DeploymentData, v: ViewData) {
    d.contracts[0].events[0].writes[0] = v.clone();
    d.contracts[0].outputs[0].view = v;
}

/// The write of `d` for rows of `k` places, with the name's pin; and the slot facts, which count in
/// places: `k` times as many a page as it has rows.
fn pack_write(d: &mut DeploymentData, g: Geo, k: i64) {
    let v = if k == 1 {
        write_view(g)
    } else {
        packed_view(g, k)
    };
    if k > 1 {
        let pin = PinData {
            guards: v.guards[2..4].to_vec(),
            count: v.bounds[3].clone(),
        };
        d.plans[0].units[0].binding.outputs[0].pin = Some(pin);
    }
    set_write(d, v);
    slots_of(d, g, k * g.rp);
}

/// The slot facts for `places` places a page.
fn slots_of(d: &mut DeploymentData, g: Geo, places: i64) {
    for h in 0..2 {
        d.plans[0].entry[h as usize] = v1(Geo { rp: places, ..g }, h);
    }
}

fn cut_of(d: &mut DeploymentData) -> &mut AffineData {
    let ProofHint::Pieces { guards, .. } = &mut d.plans[0].hints[0];
    &mut guards[0]
}

/// The new-row piece's carried facts.
fn carried(d: &mut DeploymentData) -> &mut Vec<SrcData> {
    let ProofHint::Pieces { pieces, .. } = &mut d.plans[0].hints[0];
    &mut pieces[1].facts
}

/// `1 + t + len[s] - T[s+1] - k closed[t] >= 0` for each token row `t` of a live request `s`.
fn closed_fact(k: i64) -> AssertData {
    AssertData::AllHold {
        rank: 2,
        bounds: vec![lin(0, vec![(1, P(N))]), lin(0, vec![(1, P(S))])],
        guards: vec![
            aff(lin(0, vec![(1, D(0))]), vec![(-1, t_at(0, 1))]),
            aff(lin(-1, vec![(-1, D(0))]), vec![(1, t_at(1, 1))]),
        ],
        conclusion: aff(
            lin(1, vec![(1, D(0))]),
            vec![(1, len_at(1)), (-1, t_at(1, 1)), (-k, closed_at(0))],
        ),
    }
}

/// The plan of `plan_with` whose value is kept once in `k` places: member `i` of row `t` is place
/// `k i + k-1`, `closed[t]` counts the members, and entry facts 5 and 6 say that the count is 0 or
/// more and that its places are up to the row's own.
fn packed(g: Geo, k: i64) -> DeploymentData {
    let mut d = plan_with(
        g,
        read_view(g),
        write_view(g),
        (0..7).map(SrcData::Entry).collect(),
    );
    pack_write(&mut d, g, k);
    in_places(cut_of(&mut d), k, 1);
    d.contracts[1].inputs[0].view.guards[2] =
        aff(lin(-1, vec![(-1, D(1))]), vec![(1, closed_at(0))]);
    let p = &mut d.plans[0];
    p.frame.allocs.push(AllocData {
        device: 0,
        tiles: vec![lin(64, vec![])],
    });
    p.frame.buffers.push(BufferData {
        alloc: CLOSED,
        first: 0,
        count: 1,
    });
    p.entry.push(each(
        lin(0, vec![(1, P(N))]),
        aff(lin(0, vec![]), vec![(1, closed_at(0))]),
    ));
    p.entry.push(closed_fact(k));
    in_places(&mut p.units[1].binding.inputs[0].index, k, 1);
    d
}

/// The plan of `exit_plan` with rows of `k` places.
fn packed_exit(g: Geo, k: i64) -> DeploymentData {
    let mut d = exit_plan(g, exit_view(g), exit_facts());
    pack_write(&mut d, g, k);
    in_places(cut_of(&mut d), k, 0);
    let AssertData::Stores { view, target } = &mut d.plans[0].exit[0] else {
        unreachable!("a stored exit")
    };
    in_places(&mut view.guards[0], k, 0);
    in_places(&mut target.index, k, 0);
    d
}

#[test]
fn packed_rows_reach_the_link_check() {
    for g in BOTH {
        for k in PACKED {
            assert_eq!(check(&packed(g, k)), failed(CAUSE_LINK_UNSHOWN), "k = {k}");
            assert_eq!(
                check(&packed_exit(g, k)),
                exit_failed(CAUSE_LINK_UNSHOWN),
                "k = {k}"
            );
        }
        // One place a row, with and without a word that counts: the same forms as a plan that keeps
        // every position.
        assert_eq!(check(&packed(g, 1)), failed(CAUSE_LINK_UNSHOWN));
        assert_eq!(check(&packed_exit(g, 1)), exit_failed(CAUSE_LINK_UNSHOWN));
        let (mut one, mut today) = (packed_exit(g, 1), exit_plan(g, exit_view(g), exit_facts()));
        assert!(affine_eq(cut_of(&mut one), cut_of(&mut today)));
        for (a, b) in one.plans[0].exit.iter_mut().zip(&mut today.plans[0].exit) {
            assert!(affines_eq(guards_of(a), guards_of(b)));
        }
    }
}

/// The texts at `k = 4` with 4 rows a page, written out once.
#[test]
fn packed_rows_have_these_texts() {
    let mut d = packed(TINY, 4);
    assert!(linear_eq(
        &cut_of(&mut d).linear,
        &lin(-4, vec![(-4, D(1))])
    ));
    assert!(linear_eq(
        &d.plans[0].units[1].binding.inputs[0].index.linear,
        &lin(3, vec![(4, D(1))])
    ));
    let fact = guards_of(&mut d.plans[0].entry[0]);
    assert!(linear_eq(
        &fact[2].linear,
        &lin(0, vec![(16, D(2)), (1, D(3)), (-1, D(0))])
    ));
    assert!(linear_eq(
        &fact[3].linear,
        &lin(0, vec![(1, D(0)), (-16, D(2)), (-1, D(3))])
    ));
    let write = &d.contracts[0].outputs[0].view;
    assert!(linear_eq(&write.bounds[3], &lin(1, vec![(4, P(PAGES))])));
    assert!(linear_eq(
        &write.guards[1].linear,
        &lin(1, vec![(-4, D(3))])
    ));
    assert!(linear_eq(
        &write.guards[5].linear,
        &lin(-1, vec![(1, D(3)), (-4, D(4)), (-1, D(5))])
    ));
    let mut d = packed_exit(TINY, 4);
    assert!(linear_eq(
        &cut_of(&mut d).linear,
        &lin(-4, vec![(-4, D(0))])
    ));
    assert!(linear_eq(
        &guards_of(&mut d.plans[0].exit[0])[0].linear,
        &lin(-4, vec![(-4, D(0))])
    ));
}

/// Planted in a packed read: another place, one row more than closed, or another layer's number,
/// each in one text. All refused as not the served form.
#[test]
fn a_packed_read_with_another_place_count_or_number_is_refused() {
    type Edit = fn(&mut DeploymentData);
    fn name(d: &mut DeploymentData) -> &mut LinearData {
        &mut d.plans[0].units[1].binding.inputs[0].index.linear
    }
    fn count(d: &mut DeploymentData) -> &mut AffineData {
        &mut d.contracts[1].inputs[0].view.guards[2]
    }
    fn conclusion(d: &mut DeploymentData, i: usize) -> &mut AffineData {
        let AssertData::AllHold { conclusion, .. } = &mut d.plans[0].entry[i] else {
            unreachable!("a plain fact")
        };
        conclusion
    }
    fn write(d: &mut DeploymentData, change: impl Fn(&mut ViewData)) {
        let mut v = packed_view(TINY, 4);
        change(&mut v);
        set_write(d, v);
    }
    let edits: [(&str, Edit); 28] = [
        ("a row named by the place before its last", |d| {
            name(d).constant -= 1
        }),
        ("a row named by its number", |d| {
            *name(d) = lin(0, vec![(1, D(1))])
        }),
        ("a row named by its first place", |d| name(d).constant = 0),
        ("a row named by no place", |d| *name(d) = lin(3, vec![])),
        ("a row named by one place for all", |d| {
            *name(d) = lin(3, vec![(0, D(1))])
        }),
        ("the name of a layer of 2", |d| {
            *name(d) = lin(1, vec![(2, D(1))])
        }),
        ("one row more than closed", |d| count(d).linear.constant = 0),
        ("the next token row's count", |d| {
            count(d).words[0].1 = closed_at(1)
        }),
        ("another table's count", |d| {
            count(d).words[0].1 = word(SLOTS, 0, 0, WordKindData::I32)
        }),
        ("the count in places", |d| {
            *count(d) = aff(
                lin(0, vec![(1, D(0)), (-1, D(1))]),
                vec![(1, len_at(3)), (-1, t_at(1, 3))],
            );
        }),
        ("a count of open rows too", |d| {
            conclusion(d, 6).linear.constant = 4
        }),
        ("the count fact of a layer of 2", |d| {
            conclusion(d, 6).words[2].0 = -2
        }),
        ("the count fact on the next token row", |d| {
            conclusion(d, 6).words[2].1 = closed_at(1)
        }),
        ("a count that may be negative", |d| {
            conclusion(d, 5).linear.constant = 1
        }),
        ("no facts on the count", |d| carried(d).truncate(5)),
        ("one fact on the count", |d| carried(d).truncate(6)),
        ("the two facts on the count for each other", |d| {
            carried(d).swap(5, 6)
        }),
        ("slots that count the rows of a page", |d| {
            slots_of(d, TINY, 4)
        }),
        ("slots of a page of half the places", |d| {
            slots_of(d, TINY, 8)
        }),
        ("a write at each slot", |d| set_write(d, write_view(TINY))),
        ("the quotient by 2", |d| {
            write(d, |v| v.guards[3].linear.terms[0].0 = 2)
        }),
        ("a row that ends no block stores too", |d| {
            write(d, |v| v.guards[1] = v.guards[0].clone())
        }),
        ("a padded row stores too", |d| {
            write(d, |v| v.guards[0].linear.constant = 1)
        }),
        ("the row behind", |d| {
            write(d, |v| v.guards[5].linear.constant = 0)
        }),
        ("the next token's slot", |d| {
            // The table has room for it, so that no earlier check refuses it.
            d.plans[0].frame.allocs[SLOTS as usize].tiles[0].constant = 128;
            write(d, |v| v.guards[2].words[0].1.index.constant = 1);
        }),
        ("a name without the pin", |d| {
            d.plans[0].units[0].binding.outputs[0].pin = None
        }),
        ("a slot from the place before the last", |d| {
            for entry in &mut d.plans[0].entry[..2] {
                let fact = guards_of(entry);
                fact[2].linear.constant -= 1;
                fact[3].linear.constant += 1;
            }
        }),
        ("a cut in rows", |d| *cut_of(d) = split()),
    ];
    for (what, edit) in edits {
        let mut d = packed(TINY, 4);
        edit(&mut d);
        assert_eq!(check(&d), failed(CAUSE_NEW_ROWS_FORM), "{what}");
    }
}

/// Planted in a packed exit fact, likewise.
#[test]
fn a_packed_exit_with_another_place_or_number_is_refused() {
    type Edit = fn(&mut DeploymentData);
    fn stored(d: &mut DeploymentData) -> (&mut ViewData, &mut LinearData) {
        let AssertData::Stores { view, target } = &mut d.plans[0].exit[0] else {
            unreachable!("a stored exit")
        };
        (view, &mut target.index.linear)
    }
    let edits: [(&str, Edit); 7] = [
        ("a row named by the place before its last", |d| {
            stored(d).1.constant -= 1
        }),
        ("the name of a layer of 2", |d| {
            *stored(d).1 = lin(1, vec![(2, D(0))])
        }),
        ("an open row too", |d| {
            stored(d).0.guards[0].linear.constant += 1
        }),
        ("rows counted as places", |d| {
            stored(d).0.guards[0].linear = lin(-1, vec![(-1, D(0))])
        }),
        ("slots that count the rows of a page", |d| {
            slots_of(d, TINY, 4)
        }),
        ("a cut in rows", |d| *cut_of(d) = exit_split()),
        ("no bound on the starts", |d| {
            carried(d)[5] = SrcData::Entry(4)
        }),
    ];
    for (what, edit) in edits {
        let mut d = packed_exit(TINY, 4);
        edit(&mut d);
        assert_eq!(check(&d), exit_failed(CAUSE_NEW_ROWS_FORM), "{what}");
    }
}

/// A page of more places than the check's numbers reach is refused, and none of its sums overflows.
#[test]
fn a_page_of_too_many_places_is_refused() {
    let k = 1 << 38;
    assert_eq!(check(&packed(LLAMA, k)), failed(CAUSE_NEW_ROWS_FORM));
    assert_eq!(
        check(&packed_exit(LLAMA, k)),
        exit_failed(CAUSE_NEW_ROWS_FORM)
    );
}

/// The plan of `packed` with one more unit between the write and the read, which writes `buffer`
/// with the write's own view.
fn with_a_unit_between(g: Geo, k: i64, buffer: u64) -> DeploymentData {
    let mut d = packed(g, k);
    let mut v = d.contracts[0].outputs[0].view.clone();
    for c in v.cells.iter_mut().chain(&mut v.write_units) {
        c.buffer = BufferIx(buffer);
    }
    d.contracts.push(contract(vec![], vec![v], vec![]));
    let p = &mut d.plans[0];
    p.units.insert(1, unit(2, vec![], vec![]));
    let ProofHint::Pieces { unit: reader, .. } = &mut p.hints[0];
    *reader = Some(UnitIx(2));
    // A pool of its own for the writes that lie apart.
    let pool = p.frame.allocs[POOL as usize].clone();
    p.frame.allocs.push(pool);
    p.frame.buffers.push(BufferData {
        alloc: OTHER_POOL,
        first: 0,
        count: 1,
    });
    d
}

/// The buffer after the tables of a packed plan.
const OTHER_POOL: u64 = CLOSED + 1;

/// **A third unit that writes the same row between the write and the read of it**:
/// `names::step_write` says by place which unit wrote a block that closes in the record, and leaves
/// it to this rule that nothing writes there afterwards. The plan is refused by the rule's own
/// name. The same unit over a pool of its own stops where the honest plan of this file does.
#[test]
fn a_writer_between_a_packed_write_and_its_read_is_refused() {
    let cause = |d: &DeploymentData| match check(d) {
        Err(Refusal::Failed {
            rule, cause, site, ..
        }) => (rule, cause, site.unit),
        other => panic!("refused, not {other:?}"),
    };
    for g in BOTH {
        for k in PACKED {
            let reader = Some(UnitIx(2));
            assert_eq!(
                cause(&with_a_unit_between(g, k, POOL)),
                (Rule::ReachingDefs, CAUSE_WRITER_BETWEEN, reader),
                "k = {k}"
            );
            assert_eq!(
                cause(&with_a_unit_between(g, k, OTHER_POOL)),
                (Rule::ReachingDefs, CAUSE_LINK_UNSHOWN, reader),
                "k = {k}"
            );
        }
    }
}
