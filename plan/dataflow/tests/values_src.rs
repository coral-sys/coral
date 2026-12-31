//! Rule::ReachingDefs, value sources (`check_value_sources`): a plan whose every read has a
//! verbatim source with no writer between passes; each refusal has a plan that it refuses, asserted
//! whole (rule, cause, site, values), and an honest twin that passes. A port whose view has no
//! point at any argument in the ranges needs no source.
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

/// Allocation 0 has two 64-byte tiles (buffers 0 and 1); allocation 1 has one (buffer 2).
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
/// contract 6 reads 8 of them that way.
fn contracts() -> Vec<ContractData> {
    vec![
        contract(vec![], vec![event(vec![view(0, 16)])], vec![view(0, 16)]),
        contract(vec![port(view(0, 16))], vec![], vec![]),
        contract(vec![], vec![event(vec![view(0, 16)])], vec![]),
        contract(vec![], vec![event(vec![view(1, 16)])], vec![]),
        contract(vec![], vec![event(vec![view(2, 16)])], vec![]),
        contract(vec![port(read_view(0, 16))], vec![], vec![]),
        contract(vec![port(read_view(0, 8))], vec![], vec![]),
    ]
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
fn a_read_of_an_earlier_output_passes() {
    assert_eq!(check(&plan(vec![producer(), reader(7)])), Ok(()));
}

#[test]
fn a_unit_past_the_contracts_is_refused() {
    let mut units = vec![producer(), reader(7)];
    units[1].contract = ContractIx(9);
    assert_eq!(
        check(&plan(units)),
        failed(Some(1), 0, CAUSE_VALUE_NO_CONTRACT, vec![9])
    );
}

#[test]
fn a_binding_with_fewer_inputs_than_its_contract_is_refused() {
    let units = vec![producer(), unit(1, vec![], vec![])];
    assert_eq!(
        check(&plan(units)),
        failed(Some(1), 0, CAUSE_VALUE_SHORT_INPUTS, vec![])
    );
}

#[test]
fn a_port_with_zero_points_is_refused_by_name() {
    let mut ks = contracts();
    ks[1].inputs[0].zero = vec![aff(0)];
    let d = deployment(ks, vec![producer(), reader(7)], vec![], vec![]);
    assert_eq!(
        check(&d),
        Err(Refusal::Unsupported(UNSUPPORTED_ZERO_POINTS))
    );
}

/// Node 7 named through word `at` of the table in buffer 1: `(0, W[at])`, as a picked row is.
fn picked(at: i64) -> TargetData {
    let word = WordData {
        buffer: BufferIx(1),
        index: lin(at, vec![]),
        kind: WordKindData::I32,
    };
    TargetData {
        index: AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, word)],
        },
        ..target(7)
    }
}

/// Node 7 stored and read under `name`, with `between` in the middle.
fn named(name: impl Fn() -> TargetData, between: Vec<UnitData>) -> DeploymentData {
    let mut units = vec![unit(0, vec![], vec![name()])];
    units.extend(between);
    units.push(unit(1, vec![name()], vec![]));
    plan(units)
}

#[test]
fn a_name_that_loads_a_word_passes_while_no_unit_writes_its_table() {
    assert_eq!(check(&named(|| picked(3), vec![])), Ok(()));
    // Contract 4 writes buffer 2 only.
    assert_eq!(
        check(&named(|| picked(3), vec![unit(4, vec![], vec![])])),
        Ok(())
    );
    // Contract 3 writes the table: the name may mean another row after it.
    let wrote = named(|| picked(3), vec![unit(3, vec![], vec![])]);
    assert_eq!(
        check(&wrote),
        failed(Some(2), 0, CAUSE_WRITER_BETWEEN, vec![1, 0])
    );
    // The same two units pass when the name loads no word.
    assert_eq!(
        check(&named(|| target(7), vec![unit(3, vec![], vec![])])),
        Ok(())
    );
}

#[test]
fn a_name_is_compared_with_its_word() {
    let units = vec![
        unit(0, vec![], vec![picked(3)]),
        unit(1, vec![picked(4)], vec![]),
    ];
    assert_eq!(
        check(&plan(units)),
        failed(Some(1), 0, CAUSE_NO_SOURCE, vec![])
    );
}

#[test]
fn a_name_that_loads_a_word_past_its_table_is_refused() {
    // Word 15 is the table's last (64 bytes).
    assert_eq!(check(&named(|| picked(15), vec![])), Ok(()));
    assert_eq!(
        check(&named(|| picked(16), vec![])),
        failed(Some(1), 0, CAUSE_NAME_OUTSIDE, vec![])
    );
}

/// Also in the group and in the element: each of a name's three terms is checked.
#[test]
fn a_write_to_the_table_is_refused_whichever_term_loads_it() {
    let term = |k: usize| {
        let mut t = picked(3);
        let word = std::mem::take(&mut t.index.words);
        [&mut t.group, &mut t.index, &mut t.element][k].words = word;
        t
    };
    for k in 0..3 {
        assert_eq!(check(&named(|| term(k), vec![])), Ok(()));
        let wrote = named(|| term(k), vec![unit(3, vec![], vec![])]);
        assert_eq!(
            check(&wrote),
            failed(Some(2), 0, CAUSE_WRITER_BETWEEN, vec![1, 0])
        );
    }
}

#[test]
fn a_read_through_an_index_word_is_refused_by_name() {
    let mut ks = contracts();
    let word = WordData {
        buffer: BufferIx(1),
        index: lin(0, vec![]),
        kind: WordKindData::U32,
    };
    ks[1].inputs[0].view.cells[0].offset.words = vec![(1, word)];
    let d = deployment(ks, vec![producer(), reader(7)], vec![], vec![]);
    assert_eq!(check(&d), failed(Some(1), 0, CAUSE_WORD_READ, vec![]));
}

#[test]
fn a_read_past_its_buffer_is_refused() {
    // 17 floats are 68 bytes of a 64-byte buffer; the twin (16 floats) is the passing plan above.
    let mut ks = contracts();
    ks[1].inputs[0].view = view(0, 17);
    let d = deployment(ks, vec![producer(), reader(7)], vec![], vec![]);
    assert_eq!(check(&d), failed(Some(1), 0, CAUSE_READ_OUTSIDE, vec![]));
}

#[test]
fn a_read_with_no_source_is_refused_and_an_entry_fact_is_a_source() {
    // Node 8 is stored by no output and no entry fact.
    assert_eq!(
        check(&plan(vec![producer(), reader(8)])),
        failed(Some(1), 0, CAUSE_NO_SOURCE, vec![])
    );
    // Twin: the step's entry stores it verbatim.
    let entry = vec![AssertData::Stores {
        view: view(0, 16),
        target: target(8),
    }];
    let d = deployment(contracts(), vec![reader(8)], entry, vec![]);
    assert_eq!(check(&d), Ok(()));
}

#[test]
fn an_output_with_another_view_is_no_source() {
    // The producer stores node 7 in buffer 1, the reader reads it from buffer 0: no verbatim
    // source.
    let mut ks = contracts();
    ks[0].outputs[0].view = view(1, 16);
    let d = deployment(ks, vec![producer(), reader(7)], vec![], vec![]);
    assert_eq!(check(&d), failed(Some(1), 0, CAUSE_NO_SOURCE, vec![]));
}

#[test]
fn an_exit_fact_with_no_source_is_refused_at_its_index() {
    let exit = vec![
        AssertData::Stores {
            view: view(0, 16),
            target: target(7),
        },
        AssertData::Stores {
            view: view(0, 16),
            target: target(8),
        },
    ];
    let d = deployment(contracts(), vec![producer()], vec![], exit);
    assert_eq!(check(&d), failed(None, 1, CAUSE_NO_SOURCE, vec![]));
}

#[test]
fn a_writer_between_on_the_read_buffer_is_refused() {
    // Unit 1 writes buffer 0 between the producer (unit 0) and the reader (unit 2): values (unit,
    // event).
    let units = vec![producer(), unit(2, vec![], vec![]), reader(7)];
    assert_eq!(
        check(&plan(units)),
        failed(Some(2), 0, CAUSE_WRITER_BETWEEN, vec![1, 0])
    );
}

#[test]
fn a_writer_on_apart_tiles_or_another_allocation_is_not_between() {
    // Buffer 1: another tile of the same allocation. Buffer 2: another allocation.
    assert_eq!(
        check(&plan(vec![producer(), unit(3, vec![], vec![]), reader(7)])),
        Ok(())
    );
    assert_eq!(
        check(&plan(vec![producer(), unit(4, vec![], vec![]), reader(7)])),
        Ok(())
    );
}

#[test]
fn the_latest_output_is_the_source_so_an_earlier_writer_is_not_between() {
    // Units 0 and 1 both output node 7 into buffer 0; unit 1 is the source, and unit 0 comes before
    // it.
    assert_eq!(
        check(&plan(vec![producer(), producer(), reader(7)])),
        Ok(())
    );
    // Control: a writer after the latest output is between.
    let units = vec![producer(), producer(), unit(2, vec![], vec![]), reader(7)];
    assert_eq!(
        check(&plan(units)),
        failed(Some(3), 0, CAUSE_WRITER_BETWEEN, vec![2, 0])
    );
}

#[test]
fn a_read_of_an_output_without_its_write_units_passes() {
    // The port names the producer's view minus its write units: the same read, taken as one piece.
    assert_eq!(
        check(&plan(vec![producer(), unit(5, vec![target(7)], vec![])])),
        Ok(())
    );
}

#[test]
fn a_read_without_write_units_still_needs_no_writer_between() {
    let units = vec![
        producer(),
        unit(2, vec![], vec![]),
        unit(5, vec![target(7)], vec![]),
    ];
    assert_eq!(
        check(&plan(units)),
        failed(Some(2), 0, CAUSE_WRITER_BETWEEN, vec![1, 0])
    );
}

#[test]
fn a_read_of_other_cells_without_write_units_is_no_source() {
    // 8 floats are not the producer's 16: no verbatim source, no same read, no pieces row.
    assert_eq!(
        check(&plan(vec![producer(), unit(6, vec![target(7)], vec![])])),
        failed(Some(1), 0, CAUSE_NO_SOURCE, vec![])
    );
}

#[test]
fn a_read_of_an_output_whose_write_units_leave_the_buffer_is_refused_at_the_reader() {
    // The producer's cells fit, but its write units run past buffer 0: the source does not fit
    // (values: unit, output).
    let mut out = view(0, 16);
    out.write_units[0].offset.linear.constant = 64;
    let ks = vec![
        contract(vec![], vec![event(vec![view(0, 16)])], vec![out]),
        contract(vec![port(read_view(0, 16))], vec![], vec![]),
    ];
    let d = deployment(
        ks,
        vec![producer(), unit(1, vec![target(7)], vec![])],
        vec![],
        vec![],
    );
    assert_eq!(
        check(&d),
        failed(Some(1), 0, CAUSE_READ_OUTSIDE, vec![0, 0])
    );
}

#[test]
fn an_exit_fact_read_without_write_units_passes() {
    // The plan's end promises the producer's 16 floats, named without write units.
    let exit = vec![AssertData::Stores {
        view: read_view(0, 16),
        target: target(7),
    }];
    assert_eq!(
        check(&deployment(contracts(), vec![producer()], vec![], exit)),
        Ok(())
    );
}

// ---------------------------------------------------------------- One buffer, other bytes
/// `cols` floats of buffer `b`, from byte `at`, moved by `n` bytes for each of parameter 0.
fn view_at(b: u64, at: i64, n: i64, cols: i64) -> ViewData {
    let mut v = view(b, cols);
    for c in v.cells.iter_mut().chain(&mut v.write_units) {
        c.offset.linear.constant = at;
        c.offset.linear.terms.push((n, VarData::Param(ParamIx(0))));
    }
    v
}

/// The producer writes `read`, another unit writes `write`, then the reader reads `read`. Parameter
/// 0 is 1 to 8.
fn between(read: impl Fn() -> ViewData, write: ViewData) -> Result<(), Refusal> {
    let ks = vec![
        contract(vec![], vec![event(vec![read()])], vec![read()]),
        contract(vec![port(read())], vec![], vec![]),
        contract(vec![], vec![event(vec![write])], vec![]),
    ];
    let mut d = deployment(
        ks,
        vec![producer(), unit(2, vec![], vec![]), reader(7)],
        vec![],
        vec![],
    );
    d.plans[0].frame.params = vec![(1, 8)];
    check(&d)
}

fn refused() -> Result<(), Refusal> {
    failed(Some(2), 0, CAUSE_WRITER_BETWEEN, vec![1, 0])
}

#[test]
fn a_writer_of_other_bytes_of_the_buffer_is_not_between() {
    let floats = |at| view_at(0, at, 0, 8);
    // Side by side, the writer after the read and before it; then the writer one byte nearer.
    assert_eq!(between(|| floats(0), floats(32)), Ok(()));
    assert_eq!(between(|| floats(0), floats(31)), refused());
    assert_eq!(between(|| floats(32), floats(0)), Ok(()));
    assert_eq!(between(|| floats(32), floats(1)), refused());
    // The writer around the read, and inside it.
    assert_eq!(between(|| view_at(0, 16, 0, 4), view(0, 16)), refused());
    assert_eq!(between(|| view(0, 16), view_at(0, 16, 0, 4)), refused());
}

#[test]
fn a_writer_beside_the_read_at_every_parameter_is_not_between() {
    // The first `n` floats, and four more after them, for the parameter `n`.
    let first = || {
        let mut v = view(0, 0);
        v.bounds[0] = lin(0, vec![(1, VarData::Param(ParamIx(0)))]);
        v
    };
    assert_eq!(between(first, view_at(0, 0, 4, 4)), Ok(()));
    assert_eq!(between(|| view_at(0, 0, 4, 4), first()), Ok(()));
    // One byte nearer at every `n`; then right at `n = 1` and too near at the others.
    assert_eq!(between(first, view_at(0, -1, 4, 4)), refused());
    assert_eq!(between(first, view_at(0, 4, 0, 4)), refused());
}

#[test]
fn a_writer_beside_the_reads_index_word_is_not_between() {
    // The read's guard loads word 2 of buffer 1: bytes 8 to 12.
    let read = || {
        let mut v = view(0, 16);
        let word = WordData {
            buffer: BufferIx(1),
            index: lin(2, vec![]),
            kind: WordKindData::U32,
        };
        v.guards = vec![AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, word)],
        }];
        v
    };
    assert_eq!(between(read, view_at(1, 12, 0, 4)), Ok(()));
    assert_eq!(between(read, view_at(1, 0, 0, 2)), Ok(()));
    assert_eq!(between(read, view_at(1, 11, 0, 4)), refused());
    assert_eq!(between(read, view_at(1, 1, 0, 2)), refused());
}

/// A read of node 8, which nothing stores, through a port whose view is `p0` floats long, `p0` in
/// `range`.
fn sized_by(range: (i64, i64)) -> Result<(), Refusal> {
    let mut cs = contracts();
    cs[1].inputs[0].view.bounds = vec![lin(0, vec![(1, VarData::Param(ParamIx(0)))])];
    let mut d = deployment(cs, vec![producer(), reader(8)], vec![], vec![]);
    d.plans[0].frame.params = vec![range];
    check(&d)
}

#[test]
fn a_port_with_no_point_needs_no_source() {
    // The view's length is 0 at every argument (the block of the round before, in a request's first
    // round): it reads nothing, so it needs no source.
    assert_eq!(sized_by((0, 0)), Ok(()));
    // Its twin: the length can be 1, and node 8 has no source.
    assert_eq!(
        sized_by((0, 1)),
        failed(Some(1), 0, CAUSE_NO_SOURCE, vec![])
    );
}
