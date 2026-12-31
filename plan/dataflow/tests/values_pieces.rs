//! Rule::ReachingDefs, reads in pieces (`check_value_sources` through `values_pieces`): the tiny
//! plan's KV window, read in two pieces (this step's row from the write, the earlier rows from the
//! entry fact) passes; each refusal has a plan that it refuses, asserted whole, next to the honest
//! plan.
#![allow(
    clippy::result_large_err,
    reason = "the tests compare whole refusals, as the checks return them"
)]
use coral_plan_ir::each_part::Sequential;
use std::sync::Arc;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::NodesData;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::nodes_order::{check_nodes_ordered, CAUSE_NODE_LATER};
use coral_plan_dataflow::reach_reindex::*;
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::values_facts::*;
use coral_plan_dataflow::values_pieces::*;
use coral_plan_dataflow::values_src::*;

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn aff(c: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: lin(c, terms),
        words: vec![],
    }
}

use VarData::Dim as D;
use coral_spec::model::value::WordKindData;

#[allow(non_snake_case)]
fn P(p: u64) -> VarData {
    VarData::Param(ParamIx(p))
}

const ALL: u64 = 0;
const OLD: u64 = 1;
const NEW: u64 = 2;

/// One allocation of three tiles (32 START, 32 N, the rest of 64 rows); buffers 'all' (tiles 0..2),
/// 'old' (tile 0), 'new' (tile 1). START is parameter 0 (0 to 56), N parameter 1 (1 to 8). A fourth
/// buffer is in a second allocation.
fn frame() -> FrameData {
    FrameData {
        params: vec![(0, 56), (1, 8)],
        allocs: vec![
            AllocData {
                device: 0,
                tiles: vec![
                    lin(0, vec![(32, P(0))]),
                    lin(0, vec![(32, P(1))]),
                    lin(2048, vec![(-32, P(0)), (-32, P(1))]),
                ],
            },
            AllocData {
                device: 0,
                tiles: vec![lin(2048, vec![])],
            },
        ],
        buffers: vec![
            BufferData {
                alloc: 0,
                first: 0,
                count: 3,
            },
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
                alloc: 1,
                first: 0,
                count: 1,
            },
        ],
    }
}

fn cell(buf: u64, terms: Vec<(i64, VarData)>) -> CellData {
    CellData {
        buffer: BufferIx(buf),
        offset: aff(0, terms),
        width: 4,
    }
}

fn view(bounds: Vec<LinearData>, buf: u64, terms: Vec<(i64, VarData)>) -> ViewData {
    ViewData {
        rank: bounds.len() as u64,
        bounds,
        guards: vec![],
        cells: vec![cell(buf, terms.iter().map(|t| (t.0, copy(&t.1))).collect())],
        write_units: vec![cell(buf, terms)],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn copy(v: &VarData) -> VarData {
    match v {
        VarData::Dim(x) => VarData::Dim(*x),
        VarData::Param(x) => VarData::Param(*x),
        VarData::ItemDiv(x) => VarData::ItemDiv(*x),
        VarData::ItemMod(x) => VarData::ItemMod(*x),
    }
}

/// The attention port: `[N, START + t + 1, E]` on 'all', cell `32 j + 4 e`, member `(0, j)`.
fn port_view() -> ViewData {
    view(
        vec![
            lin(0, vec![(1, P(1))]),
            lin(1, vec![(1, P(0)), (1, D(0))]),
            lin(8, vec![]),
        ],
        ALL,
        vec![(32, D(1)), (4, D(2))],
    )
}

fn member(index: AffineData) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(5),
            sub: 0,
        },
        group: aff(0, vec![]),
        index,
        element: aff(0, vec![(1, D(2))]),
        pin: None,
    }
}

fn port_target() -> TargetData {
    member(aff(0, vec![(1, D(1))]))
}

/// The row write: `[N, 1, E]` on `buf`, cell `32 t + 4 e`, member `(0, START + t)`.
fn write_view(buf: u64) -> ViewData {
    view(
        vec![lin(0, vec![(1, P(1))]), lin(1, vec![]), lin(8, vec![])],
        buf,
        vec![(32, D(0)), (4, D(2))],
    )
}

fn write_target() -> TargetData {
    member(aff(0, vec![(1, P(0)), (1, D(0))]))
}

/// The earlier rows: `[N, START, E]` on 'old', cell `32 j + 4 e`, member `(0, j)`.
fn entry_view() -> ViewData {
    view(
        vec![
            lin(0, vec![(1, P(1))]),
            lin(0, vec![(1, P(0))]),
            lin(8, vec![]),
        ],
        OLD,
        vec![(32, D(1)), (4, D(2))],
    )
}

/// The cut: `j - START >= 0` is this step's row.
fn g_new() -> AffineData {
    aff(0, vec![(-1, P(0)), (1, D(1))])
}

fn hints(hs: Vec<Vec<(i64, u64)>>) -> Vec<MultipliersData> {
    hs.into_iter()
        .map(|pairs| MultipliersData { pairs })
        .collect()
}

/// This step's row from the write: `t = j - START`.
fn new_rows(sig0: LinearData) -> ReindexData {
    ReindexData {
        sig: vec![sig0, lin(0, vec![]), lin(0, vec![(1, D(2))])],
        hints: hints(vec![
            vec![(1, 6)],
            vec![(1, 3), (1, 1)],
            vec![],
            vec![],
            vec![(1, 4)],
            vec![(1, 5)],
        ]),
    }
}

/// The earlier rows from the entry fact, point for point.
fn old_rows() -> ReindexData {
    ReindexData {
        sig: vec![
            lin(0, vec![(1, D(0))]),
            lin(0, vec![(1, D(1))]),
            lin(0, vec![(1, D(2))]),
        ],
        hints: hints(vec![
            vec![(1, 0)],
            vec![(1, 1)],
            vec![(1, 2)],
            vec![(1, 6)],
            vec![(1, 4)],
            vec![(1, 5)],
        ]),
    }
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
        items: aff(1, vec![]),
        inputs: inputs
            .into_iter()
            .map(|v| PortData {
                view: v,
                members: aff(1, vec![]),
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

/// Contract 0 writes this step's row on 'new'; contract 1 reads the window; contract 2 writes a row
/// on 'old'; contract 3 writes the earlier rows on 'old'; contract 4 reads the weight on every row.
fn contracts() -> Vec<ContractData> {
    vec![
        contract(vec![], vec![write_view(NEW)], vec![write_view(NEW)]),
        contract(vec![port_view()], vec![], vec![]),
        contract(vec![], vec![write_view(OLD)], vec![]),
        contract(vec![], vec![entry_view()], vec![entry_view()]),
        contract(vec![weight_read_view()], vec![], vec![]),
        fill(),
    ]
}

/// Contract 5, a copy inside the second allocation (a host block): it writes words 0 to 7 of buffer
/// 3 from words 8 to 15 and posts the pair `words_equal` gives, "word x equals word 8 + x" for x
/// below 8, as the two `AllHold` facts of its last event.
fn fill() -> ContractData {
    let mut k = contract(vec![], vec![weight_fact_view(8)], vec![]);
    let w = |c: i64| WordData {
        buffer: BufferIx(3),
        index: lin(c, vec![(1, D(0))]),
        kind: WordKindData::I32,
    };
    let diff = |a: i64, b: i64| AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(8, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, w(a)), (-1, w(b))],
        },
    };
    k.events[0].int_post = vec![diff(0, 8), diff(8, 0)];
    k
}

/// The weight on buffer 3: `[1, 1, len]`, cell `4 e`.
fn weight_fact_view(len: i64) -> ViewData {
    view(
        vec![lin(1, vec![]), lin(1, vec![]), lin(len, vec![])],
        3,
        vec![(4, D(2))],
    )
}

/// The weight read on every row: `[N, 1, 8]`, cell `4 e`.
fn weight_read_view() -> ViewData {
    view(
        vec![lin(0, vec![(1, P(1))]), lin(1, vec![]), lin(8, vec![])],
        3,
        vec![(4, D(2))],
    )
}

/// The weight's value at the load key `(-1, 0)`, element `e`.
fn weight_target() -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(7),
            sub: 0,
        },
        group: aff(-1, vec![]),
        index: aff(0, vec![]),
        element: aff(0, vec![(1, D(2))]),
        pin: None,
    }
}

/// Every row reads the one weight: `(t, j, e) -> (0, 0, e)`.
fn weight_rx() -> ReindexData {
    ReindexData {
        sig: vec![lin(0, vec![]), lin(0, vec![]), lin(0, vec![(1, D(2))])],
        hints: hints(vec![
            vec![],
            vec![],
            vec![],
            vec![],
            vec![(1, 4)],
            vec![(1, 5)],
        ]),
    }
}

/// The weight read at `unit` (or an exit fact when `None`), port 0, in one piece from entry fact
/// `x`.
fn weight_hint(unit: Option<u64>, x: u64) -> ProofHint {
    ProofHint::Pieces {
        unit: unit.map(UnitIx),
        port: 0,
        guards: vec![],
        pieces: vec![piece(ValSrcData::Entry(x), weight_rx())],
    }
}

fn unit(contract: u64, inputs: Vec<TargetData>, outputs: Vec<TargetData>) -> UnitData {
    UnitData {
        contract: ContractIx(contract),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(0, vec![]),
            item_index: aff(0, vec![]),
            inputs,
            outputs,
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

fn piece(src: ValSrcData, reindex: ReindexData) -> PieceData {
    PieceData {
        src,
        reindex,
        facts: vec![],
        live: vec![],
        alias: vec![],
    }
}

/// The window's two pieces, read by unit `reader`: this step's row from unit `writer`'s output, the
/// earlier rows from entry fact 0.
fn window_row(reader: u64, writer: u64, sig0: LinearData) -> ProofHint {
    ProofHint::Pieces {
        unit: Some(UnitIx(reader)),
        port: 0,
        guards: vec![g_new()],
        pieces: vec![
            piece(
                ValSrcData::Out {
                    unit: UnitIx(writer),
                    output: 0,
                },
                new_rows(sig0),
            ),
            piece(ValSrcData::Entry(0), old_rows()),
        ],
    }
}

fn sig0() -> LinearData {
    lin(0, vec![(1, D(1)), (-1, P(0))])
}

/// Entry facts: 0 the earlier rows; 1 the weight, one row of 8 on buffer 3; 2 a weight fact past
/// its buffer; 3 a weight fact read through an index word.
fn entries() -> Vec<AssertData> {
    let mut word = weight_fact_view(8);
    word.cells[0].offset.words = vec![(
        1,
        WordData {
            buffer: BufferIx(1),
            index: lin(0, vec![]),
            kind: WordKindData::U32,
        },
    )];
    vec![
        AssertData::Stores {
            view: entry_view(),
            target: port_target(),
        },
        AssertData::Stores {
            view: weight_fact_view(8),
            target: weight_target(),
        },
        AssertData::Stores {
            view: weight_fact_view(600),
            target: weight_target(),
        },
        AssertData::Stores {
            view: word,
            target: weight_target(),
        },
        int_fact(3, 0),
        AssertData::Distinct {
            rank: 1,
            bounds: vec![lin(1, vec![])],
            guards: vec![],
            value: word_aff(3, 0),
        },
        int_fact(3, 1000),
        int_fact(NEW, 0),
    ]
}

/// The u32 word at index `i` of buffer `b`, as a term.
fn word_aff(b: u64, i: i64) -> AffineData {
    AffineData {
        linear: lin(0, vec![]),
        words: vec![(
            1,
            WordData {
                buffer: BufferIx(b),
                index: lin(i, vec![]),
                kind: WordKindData::U32,
            },
        )],
    }
}

/// An integer fact (entries 4, 6, 7): the u32 word at index `i` of buffer `b` is not negative.
fn int_fact(b: u64, i: i64) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(1, vec![])],
        guards: vec![],
        conclusion: word_aff(b, i),
    }
}

/// The window row whose old-rows piece carries `facts`.
fn window_with(facts: Vec<SrcData>) -> DeploymentData {
    let mut row = window_row(1, 0, sig0());
    let ProofHint::Pieces { pieces, .. } = &mut row;
    pieces[1].facts = facts;
    window(vec![row])
}

fn deployment(units: Vec<UnitData>, hints: Vec<ProofHint>) -> DeploymentData {
    deployment_x(units, vec![], hints)
}

fn deployment_x(
    units: Vec<UnitData>,
    exit: Vec<AssertData>,
    hints: Vec<ProofHint>,
) -> DeploymentData {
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
        contracts: contracts(),
        plans: vec![PlanData {
            units,
            streams: 1,
            entry: entries(),
            exit,
            exit_srcs: vec![],
            frame: frame(),
            captured: None,
            hints,
        }],
    }
}

/// The write (unit 0) then the attention (unit 1).
fn window(hints: Vec<ProofHint>) -> DeploymentData {
    deployment(
        vec![
            unit(0, vec![], vec![write_target()]),
            unit(1, vec![port_target()], vec![]),
        ],
        hints,
    )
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

fn steps_of(d: &DeploymentData) -> u64 {
    let mut steps = 0;
    assert_eq!(
        check_value_sources(
            d,
            &Arc::new(NodesData { expansions: vec![] }),
            &Sequential,
            &mut steps
        ),
        Ok(())
    );
    steps
}

fn failed(u: u64, cause: &'static str, values: Vec<i64>) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(u)),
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
fn the_window_in_two_pieces_passes() {
    assert_eq!(check(&window(vec![window_row(1, 0, sig0())])), Ok(()));
}

#[test]
fn the_window_without_its_row_has_no_source() {
    assert_eq!(check(&window(vec![])), failed(1, CAUSE_NO_SOURCE, vec![]));
}

#[test]
fn a_piece_naming_no_source_is_refused() {
    let mut row = window_row(1, 0, sig0());
    let ProofHint::Pieces { pieces, .. } = &mut row;
    pieces[1].src = ValSrcData::Entry(9);
    assert_eq!(
        check(&window(vec![row])),
        failed(1, CAUSE_PIECE_NO_SOURCE, vec![1])
    );
}

#[test]
fn a_piece_from_the_reader_itself_is_no_source() {
    // The write is unit 0; a piece naming unit 1's output (the reader) names no earlier output.
    let row = window_row(1, 1, sig0());
    assert_eq!(
        check(&window(vec![row])),
        failed(1, CAUSE_PIECE_NO_SOURCE, vec![0])
    );
}

#[test]
fn two_pieces_without_a_guard_are_refused() {
    let mut row = window_row(1, 0, sig0());
    let ProofHint::Pieces { guards, .. } = &mut row;
    guards.clear();
    assert_eq!(
        check(&window(vec![row])),
        failed(1, CAUSE_PIECE_SHAPE, vec![2])
    );
}

#[test]
fn a_wrong_substitution_is_refused_with_the_reindex_cause() {
    // The substitution forgets `- START`, so the write's address is 32 START further on.
    let row = window_row(1, 0, lin(0, vec![(1, D(1))]));
    assert_eq!(
        check(&window(vec![row])),
        failed(1, CAUSE_REINDEX_CELLS, vec![0])
    );
}

#[test]
fn a_writer_between_the_entry_and_the_reader_on_the_old_rows_is_refused() {
    // Unit 1 writes a row on 'old' before the attention (unit 2): the earlier-rows piece has a
    // writer between.
    let units = vec![
        unit(0, vec![], vec![write_target()]),
        unit(2, vec![], vec![]),
        unit(1, vec![port_target()], vec![]),
    ];
    let d = deployment(units, vec![window_row(2, 0, sig0())]);
    assert_eq!(check(&d), failed(2, CAUSE_WRITER_BETWEEN, vec![1, 0]));
}

/// What the order check says of a record in which the units `before`, then the reader of node 7,
/// then a unit that computes node 7 anew run: the reader takes the value that stood there at the
/// record's start.
fn order(before: Vec<u64>, hints: Vec<ProofHint>) -> Result<(), Refusal> {
    let mut units: Vec<UnitData> = before
        .into_iter()
        .map(|k| unit(k, vec![], vec![]))
        .collect();
    units.push(unit(4, vec![weight_target()], vec![]));
    let mut last = unit(6, vec![], vec![]);
    last.binding.body_nodes = vec![NodeIdData {
        base: NodeIx(7),
        sub: 0,
    }];
    units.push(last);
    let mut d = deployment(units, hints);
    let mut makes = contract(vec![], vec![], vec![]);
    makes.body = vec![BodyNodeData {
        op: 0,
        args: vec![],
        len: aff(1, vec![]),
    }];
    d.contracts.push(makes);
    check_nodes_ordered(
        &d,
        &Arc::new(NodesData { expansions: vec![] }),
        &Sequential,
        &mut 0,
    )
}

fn later(reader: u64) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(reader)),
        contract: Some(ContractIx(4)),
        buffer: None,
        port: Some(0),
        node: None,
    };
    let values = vec![reader as i64 + 1, 0];
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause: CAUSE_NODE_LATER,
        site,
        values,
    })
}

/// A read that is no entry fact word for word, but one piece of one: no later unit makes the value
/// it takes.
#[test]
fn a_read_derived_from_an_entry_fact_comes_before_a_later_unit_of_its_node() {
    assert_eq!(order(vec![], vec![weight_hint(Some(0), 1)]), Ok(()));
    // Without its row nothing says where it is from.
    assert_eq!(order(vec![], vec![]), later(0));
    // A unit before the reader writes what the entry fact reads.
    assert_eq!(
        order(vec![5], vec![weight_hint(Some(1), 1)]),
        failed(1, CAUSE_WRITER_BETWEEN, vec![0, 0])
    );
    // The certificate is another fact's.
    assert_eq!(
        order(vec![], vec![weight_hint(Some(0), 0)]),
        failed(0, CAUSE_REINDEX_CELLS, vec![0])
    );
}

/// A piece of an earlier unit's output is this record's own value, and two pieces are no one
/// fact's.
#[test]
fn a_read_derived_from_an_output_or_from_two_pieces_is_not_from_the_entry() {
    let from = |src: ValSrcData| ProofHint::Pieces {
        unit: Some(UnitIx(1)),
        port: 0,
        guards: vec![],
        pieces: vec![piece(src, weight_rx())],
    };
    assert_eq!(
        order(
            vec![3],
            vec![from(ValSrcData::Out {
                unit: UnitIx(0),
                output: 0
            })]
        ),
        later(1)
    );
    let mut two = weight_hint(Some(0), 1);
    let ProofHint::Pieces { pieces, .. } = &mut two;
    pieces.push(piece(ValSrcData::Entry(1), weight_rx()));
    assert_eq!(order(vec![], vec![two]), later(0));
}

#[test]
fn a_weight_read_on_every_row_in_one_piece_passes() {
    let d = deployment(
        vec![unit(4, vec![weight_target()], vec![])],
        vec![weight_hint(Some(0), 1)],
    );
    assert_eq!(check(&d), Ok(()));
}

#[test]
fn an_exit_fact_read_in_one_piece_passes() {
    let exit = vec![AssertData::Stores {
        view: weight_read_view(),
        target: weight_target(),
    }];
    let d = deployment_x(
        vec![unit(0, vec![], vec![write_target()])],
        exit,
        vec![weight_hint(None, 1)],
    );
    assert_eq!(check(&d), Ok(()));
}

#[test]
fn a_guard_that_loads_a_word_goes_through_the_word_reindex() {
    // The split reads a word: the slices read it too, so check_words_reindex takes them, and the
    // word changes the guard's value, so the hints no longer show the source's bounds (piece 0).
    let mut row = window_row(1, 0, sig0());
    let ProofHint::Pieces { guards, .. } = &mut row;
    let mut g = g_new();
    g.words = vec![(
        1,
        WordData {
            buffer: BufferIx(1),
            index: lin(0, vec![]),
            kind: WordKindData::U32,
        },
    )];
    *guards = vec![g];
    assert_eq!(
        check(&window(vec![row])),
        failed(1, CAUSE_REINDEX_NEEDS, vec![0])
    );
}

#[test]
fn a_slice_that_reads_words_needs_its_guard_words_held_by_a_carried_fact() {
    // The same split with the word at coefficient 0: the certificate holds over the word atoms, but
    // no carried fact is shown to define the guard's word over the slice's box (piece 0).
    let mut row = window_row(1, 0, sig0());
    let ProofHint::Pieces { guards, .. } = &mut row;
    let mut g = g_new();
    g.words = vec![(
        0,
        WordData {
            buffer: BufferIx(1),
            index: lin(0, vec![]),
            kind: WordKindData::U32,
        },
    )];
    *guards = vec![g];
    assert_eq!(
        check(&window(vec![row])),
        failed(1, CAUSE_GUARDS_NOT_LIVE, vec![0])
    );
}

#[test]
fn a_guard_with_a_stride_term_is_refused() {
    let mut row = window_row(1, 0, sig0());
    let ProofHint::Pieces { guards, .. } = &mut row;
    let mut g = g_new();
    g.linear.stride_terms = vec![(0, 0)];
    *guards = vec![g];
    assert_eq!(
        check(&window(vec![row])),
        failed(1, CAUSE_PIECE_SHAPE, vec![2])
    );
}

#[test]
fn a_piece_source_past_its_buffer_is_refused() {
    let d = deployment(
        vec![unit(4, vec![weight_target()], vec![])],
        vec![weight_hint(Some(0), 2)],
    );
    assert_eq!(check(&d), failed(0, CAUSE_READ_OUTSIDE, vec![0]));
}

#[test]
fn a_piece_source_read_through_an_index_word_with_no_fact_bounding_it_is_refused() {
    // The source's cell loads a word and no carried fact bounds it, so `check_units_disjoint_given`
    // cannot fit the source.
    let d = deployment(
        vec![unit(4, vec![weight_target()], vec![])],
        vec![weight_hint(Some(0), 3)],
    );
    assert_eq!(check(&d), failed(0, CAUSE_READ_OUTSIDE, vec![]));
}

#[test]
fn rows_out_of_order_are_refused() {
    let units = vec![
        unit(4, vec![weight_target()], vec![]),
        unit(4, vec![weight_target()], vec![]),
    ];
    let d = deployment(
        units,
        vec![weight_hint(Some(1), 1), weight_hint(Some(0), 1)],
    );
    let site = Site {
        plan: Some(0),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    assert_eq!(
        check(&d),
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause: CAUSE_PIECE_ORDER,
            site,
            values: vec![1]
        })
    );
}

/// `n` windows, each read from the two units just before it: the earlier rows (contract 3), this
/// step's row (contract 0), then the reader (contract 1), with one pieces row per reader.
fn windows(n: u64) -> DeploymentData {
    let mut units = Vec::new();
    let mut rows = Vec::new();
    for i in 0..n {
        units.push(unit(3, vec![], vec![port_target()]));
        units.push(unit(0, vec![], vec![write_target()]));
        units.push(unit(1, vec![port_target()], vec![]));
        rows.push(ProofHint::Pieces {
            unit: Some(UnitIx(3 * i + 2)),
            port: 0,
            guards: vec![g_new()],
            pieces: vec![
                piece(
                    ValSrcData::Out {
                        unit: UnitIx(3 * i + 1),
                        output: 0,
                    },
                    new_rows(sig0()),
                ),
                piece(
                    ValSrcData::Out {
                        unit: UnitIx(3 * i),
                        output: 0,
                    },
                    old_rows(),
                ),
            ],
        });
    }
    deployment(units, rows)
}

/// The work grows with the reads, not with reads times rows: twice the windows take at most 2.2
/// times the steps.
#[test]
fn the_pieces_check_is_linear_in_the_reads() {
    let (s1, s2) = (steps_of(&windows(64)), steps_of(&windows(128)));
    assert!(
        s2 * 10 <= s1 * 22,
        "{s1} steps for 64 windows, {s2} for 128"
    );
}

#[test]
fn a_piece_carrying_a_fact_no_unit_between_writes_passes() {
    // Entry 4 reads a word of the second allocation; unit 0 writes 'new' only.
    assert_eq!(check(&window_with(vec![SrcData::Entry(4)])), Ok(()));
}

#[test]
fn a_carried_fact_with_no_source_is_refused() {
    // Past the entries, a Stores entry, and a unit at the reader: values (piece, fact).
    assert_eq!(
        check(&window_with(vec![SrcData::Entry(99)])),
        failed(1, CAUSE_FACT_NO_SOURCE, vec![1, 0])
    );
    assert_eq!(
        check(&window_with(vec![SrcData::Entry(0)])),
        failed(1, CAUSE_FACT_NO_SOURCE, vec![1, 0])
    );
    let post = SrcData::Post {
        unit: 1,
        event: 0,
        index: 0,
    };
    assert_eq!(
        check(&window_with(vec![SrcData::Entry(4), post])),
        failed(1, CAUSE_FACT_NO_SOURCE, vec![1, 1])
    );
}

#[test]
fn a_facts_source_unit_is_the_one_before_it_is_live_and_a_far_one_is_refused() {
    let from = |lo| source_before((0, (Some(1), 0)), (1, 2), lo);
    assert_eq!(from(0), Ok(-1));
    assert_eq!(from(1 << 30), Ok((1 << 30) - 1));
    assert_eq!(
        from((1 << 30) + 1).map(|_| ()),
        failed(1, CAUSE_FACT_FAR_SOURCE, vec![1, 2])
    );
}

#[test]
fn a_carried_fact_other_than_all_hold_is_refused_by_name() {
    assert_eq!(
        check(&window_with(vec![SrcData::Entry(5)])),
        Err(Refusal::Unsupported(UNSUPPORTED_FACT_KIND))
    );
}

#[test]
fn a_carried_fact_past_its_buffer_is_refused() {
    assert_eq!(
        check(&window_with(vec![SrcData::Entry(6)])),
        failed(1, CAUSE_FACT_OUTSIDE, vec![1, 0])
    );
}

#[test]
fn a_carried_fact_a_unit_between_writes_is_refused() {
    // Entry 7 reads word 0 of 'new', which unit 0 writes before the reader: values (piece, fact,
    // unit, event).
    assert_eq!(
        check(&window_with(vec![SrcData::Entry(7)])),
        failed(1, CAUSE_FACT_WRITER, vec![1, 0, 0, 0])
    );
}

/// `fills` copies (contract 5), then the write and the attention, whose old-rows piece carries the
/// first copy's pair.
fn after_fills(fills: u64) -> DeploymentData {
    let mut units: Vec<UnitData> = (0..fills).map(|_| unit(5, vec![], vec![])).collect();
    units.push(unit(0, vec![], vec![write_target()]));
    units.push(unit(1, vec![port_target()], vec![]));
    let mut row = window_row(fills + 1, fills, sig0());
    let ProofHint::Pieces { pieces, .. } = &mut row;
    pieces[1].facts = vec![
        SrcData::Post {
            unit: 0,
            event: 0,
            index: 0,
        },
        SrcData::Post {
            unit: 0,
            event: 0,
            index: 1,
        },
    ];
    deployment(units, vec![row])
}

#[test]
fn a_copy_pair_posted_by_an_earlier_unit_is_carried() {
    // The pair reads two words of the host block; the units after the copy write 'new' only.
    assert_eq!(check(&after_fills(1)), Ok(()));
    // A second copy between rewrites the words: values (piece, fact, unit, event).
    let units = after_fills(2);
    assert_eq!(
        check(&units),
        failed(3, CAUSE_FACT_WRITER, vec![1, 0, 1, 0])
    );
}

/// Contract 6: a row of 32 bytes of buffer `buf`, written where word 16 of buffer 3 says, by an
/// event that starts where that word is a row up to `last`; without `last` it promises nothing. A
/// kernel writes a request's state in this way.
fn placed_write(buf: u64, last: Option<i64>) -> ContractData {
    let mut v = view(
        vec![lin(1, vec![]), lin(1, vec![]), lin(8, vec![])],
        buf,
        vec![(4, D(2))],
    );
    let row = |index| WordData {
        buffer: BufferIx(3),
        index,
        kind: WordKindData::I32,
    };
    for c in v.cells.iter_mut().chain(&mut v.write_units) {
        c.offset.words = vec![(32, row(lin(16, vec![])))];
    }
    let mut k = contract(vec![], vec![v], vec![]);
    let each = |c: i64, sign: i64| AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(17, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(c, vec![]),
            words: vec![(sign, row(lin(0, vec![(1, D(0))])))],
        },
    };
    k.events[0].int_pre = last.map_or(vec![], |last| vec![each(0, 1), each(last, -1)]);
    k
}

/// Whether the fact `x` outlives a unit that runs `k`: else the unit and the event that may write a
/// word it reads.
fn outlives(k: ContractData, x: &AssertData) -> Result<(), (usize, usize)> {
    let mut d = deployment(vec![unit(6, vec![], vec![])], vec![]);
    d.contracts.push(k);
    assert!(fact_fits_x(&d.plans[0].frame, x, &mut 0));
    check_fact_between(&d, 0, (0, 1), x, &mut 0)
}

/// Buffer 'all' has 64 rows. The fact reads word 0 of buffer 3, in another allocation.
#[test]
fn a_fact_outlives_a_write_whose_place_a_word_names() {
    let x = int_fact(3, 0);
    assert_eq!(outlives(placed_write(ALL, Some(63)), &x), Ok(()));
    assert_eq!(
        outlives(placed_write(ALL, None), &x),
        Err((0, 0)),
        "nothing keeps the write in its buffer"
    );
    assert_eq!(
        outlives(placed_write(ALL, Some(64)), &x),
        Err((0, 0)),
        "the last row is past the end"
    );
    assert_eq!(
        outlives(placed_write(3, Some(63)), &x),
        Err((0, 0)),
        "it writes the buffer that the fact reads"
    );
}

/// A guard's word counts as the conclusion's does.
#[test]
fn a_facts_guard_is_read_too() {
    let under = |b: u64| match int_fact(3, 0) {
        AssertData::AllHold {
            rank,
            bounds,
            conclusion,
            ..
        } => AssertData::AllHold {
            rank,
            bounds,
            guards: vec![word_aff(b, 1)],
            conclusion,
        },
        x => x,
    };
    assert_eq!(outlives(placed_write(ALL, Some(63)), &under(3)), Ok(()));
    assert_eq!(
        outlives(placed_write(ALL, Some(63)), &under(ALL)),
        Err((0, 0))
    );
}

/// The pair that unit 0, a copy, leaves behind.
fn copied_pair() -> Vec<SrcData> {
    vec![
        SrcData::Post {
            unit: 0,
            event: 0,
            index: 0,
        },
        SrcData::Post {
            unit: 0,
            event: 0,
            index: 1,
        },
    ]
}

/// A copy, a write and its reader, `between`, then a write and its reader: both readers' old rows
/// carry the copy's pair.
fn two_readers_of_one_pair(between: u64) -> DeploymentData {
    let mut units = vec![unit(5, vec![], vec![])];
    let mut rows = vec![];
    for contract in [None, Some(between)] {
        units.extend(contract.map(|k| unit(k, vec![], vec![])));
        units.push(unit(0, vec![], vec![write_target()]));
        units.push(unit(1, vec![port_target()], vec![]));
        let reader = units.len() as u64 - 1;
        let mut row = window_row(reader, reader - 1, sig0());
        let ProofHint::Pieces { pieces, .. } = &mut row;
        pieces[1].facts = copied_pair();
        rows.push(row);
    }
    deployment(units, rows)
}

/// A fact is walked once for all its readers, up to the unit that writes it: the reader before that
/// unit passes and the reader after it is refused, at that unit and event (values: piece, fact,
/// unit, event).
#[test]
fn a_fact_written_between_two_readers_is_refused_for_the_second_only() {
    assert_eq!(
        check(&two_readers_of_one_pair(5)),
        failed(5, CAUSE_FACT_WRITER, vec![1, 0, 3, 0])
    );
}

/// The work grows with the reads, not with reads times units, when every read carries the same
/// facts.
#[test]
fn the_check_of_a_fact_that_every_read_carries_is_linear() {
    let carried = |n: u64| {
        let mut d = windows(n);
        // The copy comes first, so every unit number of the hints is one more.
        d.plans[0].units.insert(0, unit(5, vec![], vec![]));
        for ProofHint::Pieces { unit, pieces, .. } in &mut d.plans[0].hints {
            *unit = unit.map(|u| UnitIx(u.0 + 1));
            for p in pieces.iter_mut() {
                if let ValSrcData::Out { unit, .. } = &mut p.src {
                    unit.0 += 1;
                }
            }
            pieces[1].facts = copied_pair();
        }
        steps_of(&d)
    };
    let (s1, s2) = (carried(64), carried(128));
    assert!(
        s2 * 10 <= s1 * 22,
        "{s1} steps for 64 windows, {s2} for 128"
    );
}

/// The work grows with the reads when every write leaves a fact of its own that only the next unit
/// reads: a fact is walked to its last reader, not to the plan's end.
#[test]
fn the_check_of_a_fact_that_one_read_carries_is_linear() {
    let carried = |n: u64| {
        let mut d = windows(n);
        // Each write (contract 0) also leaves a copy's pair, whose words no unit here writes.
        d.contracts[0].events[0].int_post = fill().events[0].int_post.clone();
        for ProofHint::Pieces { unit, pieces, .. } in &mut d.plans[0].hints {
            // The write is the unit before its reader.
            pieces[1].facts = unit
                .iter()
                .map(|reader| SrcData::Post {
                    unit: reader.0 - 1,
                    event: 0,
                    index: 0,
                })
                .collect();
        }
        steps_of(&d)
    };
    let (s1, s2) = (carried(64), carried(128));
    assert!(
        s2 * 10 <= s1 * 22,
        "{s1} steps for 64 windows, {s2} for 128"
    );
}
