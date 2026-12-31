//! Rule::ReachingDefs, value sources, in linear time (`values_index`): the per-tile writer index
//! still finds a writer on a buffer of another id that shares the read's tile, and a writer whose
//! view does not fit (a paged write with no fact on its page), both refused; a write whose own fact
//! bounds its place is judged by its tile; and the steps grow in proportion to the plan.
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
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::values_src::*;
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
/// is buffer 0's tile under another id.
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
/// writes buffer 1 through a paged view; contracts 9 and 10 write a part of buffers 1 and 3 that a
/// word names, which a fact of theirs bounds.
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
        contract(vec![], vec![placed(1)], vec![]),
        contract(vec![], vec![placed(3)], vec![]),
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

/// A write of 4 floats of buffer `b`, in the one of its four parts that word 0 of buffer 2 names: a
/// start fact keeps the word at 3 at the most.
fn placed(b: u64) -> EventData {
    let mut v = paged_view(b);
    v.bounds = vec![lin(4, vec![])];
    for c in [&mut v.cells[0], &mut v.write_units[0]] {
        let (step, word) = &mut c.offset.words[0];
        (*step, word.kind) = (16, WordKindData::U32);
    }
    let named = WordData {
        buffer: BufferIx(2),
        index: lin(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::U32,
    };
    let bounded = AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(1, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(3, vec![]),
            words: vec![(-1, named)],
        },
    };
    EventData {
        int_pre: vec![bounded],
        ..event(vec![v])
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

fn check(d: &DeploymentData) -> Result<(), Refusal> {
    let mut steps = 0;
    check_value_sources(
        d,
        &Arc::new(NodesData { expansions: vec![] }),
        &Sequential,
        &mut steps,
    )
}

/// Refused by rule ReachingDefs at the reader (unit `u`, or an exit fact when `None`) and port.
fn failed(u: Option<u64>, port: u64, cause: &'static str, values: Vec<i64>) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: u.map(UnitIx),
        contract: None,
        buffer: None,
        port: Some(port),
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
fn a_writer_on_another_id_of_the_reads_tile_is_refused() {
    // Unit 1 writes buffer 3, which shares buffer 0's tile: the index lists it under that tile.
    let units = vec![producer(), unit(7, vec![], vec![]), reader(7)];
    assert_eq!(
        check(&plan(units)),
        failed(Some(2), 0, CAUSE_WRITER_BETWEEN, vec![1, 0])
    );
}

#[test]
fn a_writer_whose_view_does_not_fit_is_refused() {
    // Unit 1 writes buffer 1 through a paged view: no tile judges it, so every read between checks
    // it.
    let units = vec![producer(), unit(8, vec![], vec![]), reader(7)];
    assert_eq!(
        check(&plan(units)),
        failed(Some(2), 0, CAUSE_WRITER_BETWEEN, vec![1, 0])
    );
}

#[test]
fn a_writer_on_an_apart_tile_is_skipped() {
    // Buffer 1 is another tile of the same allocation: the honest twin of the refusals above.
    let units = vec![producer(), unit(3, vec![], vec![]), reader(7)];
    assert_eq!(check(&plan(units)), Ok(()));
}

#[test]
fn a_write_at_a_place_that_a_word_names_is_judged_by_its_tile() {
    // Its own fact keeps it in buffer 1, on another tile than the read's; in buffer 3 it is on the
    // read's own tile.
    let among = |c| vec![producer(), unit(c, vec![], vec![]), reader(7)];
    assert_eq!(check(&plan(among(9))), Ok(()));
    assert_eq!(
        check(&plan(among(10))),
        failed(Some(2), 0, CAUSE_WRITER_BETWEEN, vec![1, 0])
    );
}

/// The steps of the value check on `units`, and its verdict.
fn steps_of(units: Vec<UnitData>) -> (u64, Result<(), Refusal>) {
    let mut steps = 0u64;
    let r = check_value_sources(
        &plan(units),
        &Arc::new(NodesData { expansions: vec![] }),
        &Sequential,
        &mut steps,
    );
    (steps, r)
}

#[test]
fn steps_grow_in_proportion_to_the_plan() {
    // Many readers of one early output: each read finds its source and checks its span without
    // walking back.
    let far = |n: usize| {
        let mut us = vec![producer()];
        us.extend((0..n).map(|_| reader(7)));
        us
    };
    // A long run of writers on an apart tile between a source and its reader.
    let gap = |n: usize| {
        let mut us = vec![producer()];
        us.extend((0..n).map(|_| unit(3, vec![], vec![])));
        us.push(reader(7));
        us
    };
    // Many writers at places that words name, and many readers behind them: no read asks a writer
    // of another tile for its facts.
    let named = |n: usize| {
        let mut us = vec![producer()];
        us.extend((0..n / 2).map(|_| unit(9, vec![], vec![])));
        us.extend((0..n / 2).map(|_| reader(7)));
        us
    };
    for shape in [&far as &dyn Fn(usize) -> Vec<UnitData>, &gap, &named] {
        let (small, r1) = steps_of(shape(100));
        let (large, r2) = steps_of(shape(1000));
        assert_eq!((r1, r2), (Ok(()), Ok(())));
        // Ten times the units costs at most twelve times the steps (a walk back per read would cost
        // a hundred).
        assert!(
            large <= 12 * small,
            "steps {small} at 100 units, {large} at 1000"
        );
    }
}
