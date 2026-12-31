//! `output_fact` on a plan of a kernel, its readback and the host's read: the fact it finds, and
//! each reason it finds none.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_verifier::output_fact::*;

/// The device rows of the GPU and of the reading host thread, and the buffer the token is copied
/// into.
const GPU: u64 = 1;
const READER: u64 = 2;
const OUTBOX: u64 = 1;
/// The emitted node.
const NODE: u64 = 7;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn aff(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: lin(constant, terms),
        words: vec![],
    }
}

use VarData::Dim as D;

/// `N` rows of `n` elements of 4 bytes, the offset `at` and `terms`, in `buffer`.
fn view(buffer: u64, n: i64, at: i64, terms: Vec<(i64, VarData)>) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(buffer),
        offset: aff(at, terms),
        width: 4,
    };
    let bounds = vec![
        lin(0, vec![(1, VarData::Param(ParamIx(0)))]),
        lin(1, vec![]),
        lin(n, vec![]),
    ];
    ViewData {
        rank: 3,
        bounds,
        guards: vec![],
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// Two elements a row, packed, from byte 8.
fn packed(buffer: u64) -> ViewData {
    view(buffer, 2, 8, vec![(8, D(0)), (4, D(2))])
}

/// The whole of `buffer`, 4096 bytes, word by word, stored there when `written`.
fn block(buffer: u64, written: bool) -> ViewData {
    let cells = view(buffer, 1, 0, vec![(4, D(0))]).cells;
    ViewData {
        rank: 1,
        bounds: vec![lin(1024, vec![])],
        guards: vec![],
        write_units: if written { cells.clone() } else { vec![] },
        cells,
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn contract(device: u64, peer: Option<u64>, reads: Vec<ViewData>, writes: &[u64]) -> ContractData {
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer,
        args: vec![],
        comm: None,
    };
    // A copy's output is the packed rows of what it writes; a kernel's is of no interest here.
    let copied = |b: &u64| OutputData {
        view: packed(*b),
        source: OperandData::Input(0),
        live: vec![],
        pin: None,
    };
    let outputs = if peer.is_some() {
        writes.iter().map(copied).collect()
    } else {
        vec![]
    };
    ContractData {
        events: vec![EventData {
            launches: vec![launch],
            preds: vec![],
            reads,
            writes: writes.iter().map(|b| block(*b, true)).collect(),
            int_pre: vec![],
            int_post: vec![],
        }],
        items: aff(1, vec![]),
        inputs: vec![],
        body: vec![],
        outputs,
    }
}

fn target(node: u64) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(node),
            sub: 0,
        },
        group: aff(-2, vec![]),
        index: aff(0, vec![(1, D(0))]),
        element: aff(0, vec![(1, D(2))]),
        pin: None,
    }
}

fn unit(contract: u64, waits: Vec<UnitIx>) -> UnitData {
    let zero = || aff(0, vec![]);
    let binding = BindingData {
        body_nodes: vec![],
        item_group: zero(),
        item_index: zero(),
        inputs: vec![],
        outputs: vec![],
    };
    UnitData {
        contract: ContractIx(contract),
        binding,
        stream: StreamIx(contract),
        waits,
        int_srcs: vec![],
    }
}

/// The exit states the token on the GPU, then in the outbox.
fn deployment() -> DeploymentData {
    let device = |kind, ordinal| DeviceData {
        node: 0,
        kind,
        ordinal,
    };
    let alloc = |device| AllocData {
        device,
        tiles: vec![lin(4096, vec![])],
    };
    let stores = |b| AssertData::Stores {
        view: packed(b),
        target: target(NODE),
    };
    let plan = PlanData {
        units: vec![
            unit(0, vec![]),
            unit(1, vec![UnitIx(0)]),
            unit(2, vec![UnitIx(1)]),
        ],
        streams: 3,
        entry: vec![],
        exit: vec![stores(0), stores(OUTBOX)],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![(1, 8)],
            allocs: vec![alloc(GPU), alloc(READER)],
            buffers: vec![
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
        },
        captured: None,
        hints: vec![],
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            device(DeviceKindData::Host, 0),
            device(
                DeviceKindData::Device {
                    backend: "hip:gfx90a".into(),
                },
                0,
            ),
            device(DeviceKindData::Host, 1),
        ],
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
            contract(GPU, None, vec![], &[0]),
            contract(GPU, Some(READER), vec![block(0, false)], &[OUTBOX]),
            contract(READER, None, vec![block(OUTBOX, false)], &[]),
        ],
        plans: vec![plan],
    }
}

/// What `output_fact` finds after `edit` of the outbox fact's view and target; the read-back's
/// output is the edited view.
fn found(edit: impl FnOnce(&mut ViewData, &mut TargetData)) -> Option<OutputFact> {
    let mut d = deployment();
    let (mut v, mut t) = (packed(OUTBOX), target(NODE));
    edit(&mut v, &mut t);
    d.contracts[1].outputs[0].view = v.clone();
    d.plans[0].exit[1] = AssertData::Stores { view: v, target: t };
    output_fact(&d, 0, NODE, &mut 0)
}

fn fact(at: u64, n: u64) -> Option<OutputFact> {
    Some(OutputFact {
        exit: 1,
        unit: 2,
        writer: 1,
        host: READER,
        buffer: OUTBOX,
        at,
        n,
        width: 4,
    })
}

#[test]
fn the_outbox_fact_is_found_past_the_one_on_the_gpu() {
    assert_eq!(found(|_, _| {}), fact(8, 2));
    // One element a row needs no element term, and a term on the one member changes nothing.
    assert_eq!(
        found(|v, _| *v = view(OUTBOX, 1, 0, vec![(4, D(0))])),
        fact(0, 1)
    );
    assert_eq!(
        found(|v, _| *v = view(OUTBOX, 1, 0, vec![(4, D(0)), (64, D(1))])),
        fact(0, 1)
    );
    // The row's bytes in two terms.
    assert_eq!(
        found(|v, _| *v = view(OUTBOX, 2, 0, vec![(6, D(0)), (4, D(2)), (2, D(0))])),
        fact(0, 2)
    );
}

/// A copy from a place that a parameter moves, to a fixed one, leaves the parameter's terms in the
/// offset, which add up to nothing.
#[test]
fn a_parameter_may_stand_in_the_offset_when_its_terms_cancel() {
    let with = |a: i64, b: i64, p: u64| {
        let term = |c| (c, VarData::Param(ParamIx(p)));
        found(|v, _| v.cells[0].offset.linear.terms.extend([term(a), term(b)]))
    };
    assert_eq!(with(256, -256, 0), fact(8, 2));
    // They move the rows, or the frame has no such parameter.
    assert_eq!(with(256, -248, 0), None);
    assert_eq!(with(i64::MIN, i64::MIN, 0), None);
    assert_eq!(with(256, -256, 1), None);
}

#[test]
fn a_fact_of_another_node_or_name_is_not_it() {
    assert_eq!(found(|_, t| t.node.base = NodeIx(3)), None);
    assert_eq!(found(|_, t| t.node.sub = 1), None);
    // Keyed by a request, by a group that varies, by another element.
    assert_eq!(found(|_, t| t.group = aff(0, vec![])), None);
    assert_eq!(found(|_, t| t.group = aff(-2, vec![(1, D(0))])), None);
    assert_eq!(found(|_, t| t.element = aff(1, vec![(1, D(2))])), None);
    assert_eq!(
        found(|_, t| t.pin = Some(PinData {
            guards: vec![],
            count: lin(1, vec![])
        })),
        None
    );
}

#[test]
fn rows_that_are_not_packed_are_not_it() {
    // A gap between rows, elements out of order, an unknown element step, two members, no element.
    assert_eq!(
        found(|v, _| *v = view(OUTBOX, 2, 0, vec![(16, D(0)), (4, D(2))])),
        None
    );
    assert_eq!(
        found(|v, _| *v = view(OUTBOX, 2, 0, vec![(8, D(0)), (-4, D(2))])),
        None
    );
    assert_eq!(found(|v, _| *v = view(OUTBOX, 2, 0, vec![(8, D(0))])), None);
    assert_eq!(found(|v, _| v.bounds[1].constant = 2), None);
    assert_eq!(found(|v, _| *v = view(OUTBOX, 0, 0, vec![(8, D(0))])), None);
}

#[test]
fn the_last_unit_that_writes_the_rows_is_named() {
    // Unit 1 copies the rows and unit 2 copies them again; the read, now unit 3, waits for both.
    let mut d = deployment();
    d.plans[0].units = vec![
        unit(0, vec![]),
        unit(1, vec![UnitIx(0)]),
        unit(1, vec![UnitIx(1)]),
        unit(2, vec![UnitIx(1), UnitIx(2)]),
    ];
    let want = |unit, writer| fact(8, 2).map(|f| OutputFact { unit, writer, ..f });
    assert_eq!(output_fact(&d, 0, NODE, &mut 0), want(3, 2));
    // A unit between them that writes other bytes is not it.
    d.plans[0].units[2] = unit(0, vec![UnitIx(1)]);
    assert_eq!(output_fact(&d, 0, NODE, &mut 0), want(3, 1));
    // The writer has two events: what its one read-back left is not its exit.
    let again = deployment().contracts[1].events.remove(0);
    d.contracts[1].events.push(again);
    assert_eq!(output_fact(&d, 0, NODE, &mut 0), None);
    d.contracts[1].events.truncate(1);
    // Rows no unit writes were not made in this step.
    d.plans[0].units[1] = unit(0, vec![]);
    assert_eq!(output_fact(&d, 0, NODE, &mut 0), None);
}

#[test]
fn a_read_back_of_other_rows_is_not_it() {
    // The copy brings back the first half of the rows that the exit fact states: its slot does not
    // hold what the host reads.
    let mut d = deployment();
    d.contracts[1].outputs[0].view.bounds[0] = lin(4, vec![]);
    assert_eq!(output_fact(&d, 0, NODE, &mut 0), None);
    // It says nothing of what it brings back.
    let mut d = deployment();
    d.contracts[1].outputs.clear();
    assert_eq!(output_fact(&d, 0, NODE, &mut 0), None);
    // The last writer is no copy between devices.
    let mut d = deployment();
    d.contracts[1].events[0].launches[0].peer = None;
    assert_eq!(output_fact(&d, 0, NODE, &mut 0), None);
}

#[test]
fn a_plan_with_no_read_or_no_order_hands_nothing_over() {
    let mut d = deployment();
    d.contracts[2].events[0].reads = vec![block(0, false)];
    assert_eq!(output_fact(&d, 0, NODE, &mut 0), None);
    // It reads the live rows and not all that the copy wrote.
    let mut d = deployment();
    d.contracts[2].events[0].reads = vec![packed(OUTBOX)];
    assert_eq!(output_fact(&d, 0, NODE, &mut 0), None);
    let mut d = deployment();
    d.plans[0].units[2].waits.clear();
    assert_eq!(output_fact(&d, 0, NODE, &mut 0), None);
    let mut d = deployment();
    d.plans[0].exit.truncate(1);
    assert_eq!(output_fact(&d, 0, NODE, &mut 0), None);
}
