//! `values_index::check_units_disjoint_given` by the index of writers: a read under its carried
//! facts checks only the writers of its tiles and the units no tile judges. The fixtures are
//! `values_linear.rs`'s.
#![allow(
    clippy::result_large_err,
    reason = "the tests compare whole refusals, as the checks return them"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_analysis::shared_answers::SharedAnswers;
use coral_plan_dataflow::values_index::*;
use coral_plan_dataflow::values_given::CarriedFactsData;
use coral_plan_dataflow::values_src::*;
use vstd::prelude::Ghost;
use std::sync::Arc;
use coral_spec::model::value::WordKindData;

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

/// Allocation 0 has two 64-byte tiles (buffers 0 and 1); allocation 1 has one (buffer 2); buffer 3
/// is buffer 0's tile under another id, buffer 4 buffer 2's.
fn frame() -> FrameData {
    FrameData {
        params: vec![],
        allocs: vec![
            AllocData {
                device: 0,
                tiles: vec![lin(64, vec![]), lin(64, vec![])],
            },
            AllocData {
                device: 0,
                tiles: vec![lin(64, vec![])],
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
                alloc: 1,
                first: 0,
                count: 1,
            },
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

/// `cols` floats of buffer `b`, from byte 0.
fn view(b: u64, cols: i64) -> ViewData {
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
        bounds: vec![lin(cols, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn target(node: u64) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(node),
            sub: 0,
        },
        group: aff(0),
        index: aff(0),
        element: aff(0),
        pin: None,
    }
}

fn event(writes: Vec<ViewData>) -> EventData {
    EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes,
        int_pre: vec![],
        int_post: vec![],
    }
}

fn port(v: ViewData) -> PortData {
    PortData {
        view: v,
        members: aff(1),
        zero: vec![],
        mirror: None,
        pin: None,
    }
}

fn contract(inputs: Vec<PortData>, events: Vec<EventData>, outputs: Vec<ViewData>) -> ContractData {
    ContractData {
        events,
        items: aff(1),
        inputs,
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

/// `view(b, cols)` without its write units, as an input port names it.
fn read_view(b: u64, cols: i64) -> ViewData {
    ViewData {
        write_units: vec![],
        ..view(b, cols)
    }
}

/// Contract 0 writes and outputs 16 floats of buffer 0; contract 1 reads them; contracts 2, 3, 4
/// write 16 floats of buffers 0, 1, 2; contract 5 reads the 16 floats without the write units;
/// contract 6 reads 8 of them that way; contract 7 writes buffer 3 (buffer 0's tile); contract 8
/// writes buffer 1 through a paged view; contract 9 writes buffer 4 (buffer 2's tile).
fn contracts() -> Vec<ContractData> {
    vec![
        contract(vec![], vec![event(vec![view(0, 16)])], vec![view(0, 16)]),
        contract(vec![port(view(0, 16))], vec![], vec![]),
        contract(vec![], vec![event(vec![view(0, 16)])], vec![]),
        contract(vec![], vec![event(vec![view(1, 16)])], vec![]),
        contract(vec![], vec![event(vec![view(2, 16)])], vec![]),
        contract(vec![port(read_view(0, 16))], vec![], vec![]),
        contract(vec![port(read_view(0, 8))], vec![], vec![]),
        contract(vec![], vec![event(vec![view(3, 16)])], vec![]),
        contract(vec![], vec![event(vec![paged_view(1)])], vec![]),
        contract(vec![], vec![event(vec![view(4, 16)])], vec![]),
    ]
}

/// A write view of buffer `b` whose cell offset loads a word of buffer 2 that nothing bounds and
/// that may be negative: it reaches buffer 0 too.
fn paged_view(b: u64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: AffineData {
            linear: lin(0, vec![(4, VarData::Dim(0))]),
            words: vec![(
                1,
                WordData {
                    buffer: BufferIx(2),
                    index: lin(0, vec![]),
                    kind: WordKindData::I32,
                },
            )],
        },
        width: 4,
    };
    ViewData {
        cells: vec![cell()],
        write_units: vec![cell()],
        ..view(b, 16)
    }
}

fn unit(contract: u64, inputs: Vec<TargetData>, outputs: Vec<TargetData>) -> UnitData {
    UnitData {
        contract: ContractIx(contract),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(0),
            item_index: aff(0),
            inputs,
            outputs,
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// The producer of node 7 (contract 0).
fn producer() -> UnitData {
    unit(0, vec![], vec![target(7)])
}

/// A reader of node `n` (contract 1).
fn reader(n: u64) -> UnitData {
    unit(1, vec![target(n)], vec![])
}

fn deployment(
    contracts: Vec<ContractData>,
    units: Vec<UnitData>,
    entry: Vec<AssertData>,
    exit: Vec<AssertData>,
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
        contracts,
        plans: vec![PlanData {
            units,
            streams: 1,
            entry,
            exit,
            exit_srcs: vec![],
            frame: frame(),
            captured: None,
            hints: Vec::new(),
        }],
    }
}

fn plan(units: Vec<UnitData>) -> DeploymentData {
    deployment(contracts(), units, vec![], vec![])
}

/// The span check of the read of node 7's 16 floats (contract 5's port) between unit 1 and the last
/// unit, with no carried facts. `Ok(())` when every unit between is disjoint from the read.
fn span_given(units: Vec<UnitData>) -> Result<(), Refusal> {
    span_given_of(units, read_view(0, 16))
}

/// The same with the read view `v`.
fn span_given_of(units: Vec<UnitData>, v: ViewData) -> Result<(), Refusal> {
    let d = plan(units);
    let n = d.plans[0].units.len();
    let ix = build_index(&d, 0, &Arc::new(SharedAnswers::new()), &mut 0);
    assert!(ix.is_some(), "the frame's tiles can be numbered");
    let (facts, live_from) = (vec![], vec![]);
    let cf = CarriedFactsData {
        facts: &facts,
        live_from: &live_from,
    };
    let t = target(7);
    check_units_disjoint_given(
        &d,
        0,
        &ix,
        (1, n - 1),
        (&v, &t),
        (&cf, Ghost::assume_new()),
        ((Some(n - 1), 0), &mut 0),
    )
}

/// Refused at the reader `u`, port 0, for the unit and event in `values`.
fn failed(u: u64, values: Vec<i64>) -> Result<(), Refusal> {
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
        cause: CAUSE_WRITER_BETWEEN,
        site,
        values,
    })
}

#[test]
fn a_writer_on_an_apart_tile_is_skipped() {
    assert_eq!(
        span_given(vec![
            producer(),
            unit(3, vec![], vec![]),
            unit(4, vec![], vec![]),
            reader(7)
        ]),
        Ok(())
    );
}

#[test]
fn a_writer_on_another_id_of_the_reads_tile_is_refused() {
    assert_eq!(
        span_given(vec![
            producer(),
            unit(3, vec![], vec![]),
            unit(7, vec![], vec![]),
            reader(7)
        ]),
        failed(3, vec![2, 0])
    );
}

#[test]
fn a_writer_whose_view_does_not_fit_is_refused() {
    assert_eq!(
        span_given(vec![producer(), unit(8, vec![], vec![]), reader(7)]),
        failed(2, vec![1, 0])
    );
}

/// The read's guard loads a word of buffer 2 (`T[0] >= 0`): a writer of buffer 4, buffer 2's tile
/// under another id, is a writer of one of the read's tiles, so it is checked and refused, not
/// skipped.
#[test]
fn a_writer_on_the_tile_of_a_guard_word_is_refused() {
    let word = WordData {
        buffer: BufferIx(2),
        index: lin(0, vec![]),
        kind: WordKindData::U32,
    };
    let guarded = ViewData {
        guards: vec![AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, word)],
        }],
        ..read_view(0, 16)
    };
    assert_eq!(
        span_given_of(
            vec![producer(), unit(9, vec![], vec![]), reader(7)],
            guarded.clone()
        ),
        failed(2, vec![1, 0])
    );
    assert_eq!(
        span_given_of(
            vec![producer(), unit(3, vec![], vec![]), reader(7)],
            guarded
        ),
        Ok(())
    );
}
