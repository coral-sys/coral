//! Tests with one plan that offloads a piece of a page from a GPU, and one that restores it: once
//! correct, and then with one thing wrong each time.
use super::check_blocks;
use coral_graph_ir::data::{GraphData, PaddingSpecData, NodeIdData};
use coral_plan_ir::data::{
    AffineData, AllocData, AssertData, BindingData, BufferData, CellData, ContractData,
    DeploymentData, DeviceData, DeviceKindData, EventData, FrameData, LinearData, PlanData,
    PolicyData, TargetData, UnitData, VarData, ViewData, WordData,
};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::{BufferIx, ContractIx, ParamIx, StreamIx};
use coral_spec::model::value::WordKindData;

/// The parameters for the batched request, for the page's first position, and for the page; and
/// another one.
const ROW: u64 = 0;
const FIRST: u64 = 1;
const NEAR: u64 = 2;
const OTHER: u64 = 3;
/// The length of a unit in bytes.
const UNIT: i64 = 4096;
/// The buffer on the GPU, and the one on the host.
const CARD: u64 = 0;
const FAR: u64 = 1;
/// The page table of the plans that serve.
const TABLE: u64 = 2;

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn term(terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: linear(0, terms),
        words: vec![],
    }
}

fn param(k: i64, p: u64) -> (i64, VarData) {
    (k, VarData::Param(ParamIx(p)))
}

fn view(len: i64, cells: Vec<CellData>, write_units: Vec<CellData>) -> ViewData {
    let bounds = vec![linear(len, vec![])];
    ViewData {
        rank: 1,
        bounds,
        guards: vec![],
        cells,
        write_units,
        codec: 0,
        lane: linear(0, vec![]),
    }
}

/// The bytes of buffer `b` one by one, from the start of the unit that parameter `near` names;
/// `None`: from the start of the buffer.
fn block(b: u64, near: Option<u64>) -> CellData {
    let mut terms = vec![(1, VarData::Dim(0))];
    terms.extend(near.map(|p| param(UNIT, p)));
    CellData {
        buffer: BufferIx(b),
        offset: term(terms),
        width: 1,
    }
}

/// A fact about the page on the GPU: a value in the unit that parameter `near` names, for units of
/// `unit` bytes.
fn fact(unit: i64, near: u64) -> AssertData {
    let mut v = view(64, vec![], vec![]);
    let place = term(vec![(64, VarData::Dim(0)), param(unit, near)]);
    v.cells = vec![CellData {
        buffer: BufferIx(CARD),
        offset: place,
        width: 4,
    }];
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: term(vec![param(1, ROW)]),
        index: term(vec![param(1, FIRST), (1, VarData::Dim(0))]),
        element: term(vec![]),
        pin: None,
    };
    AssertData::Stores { view: v, target }
}

/// The fact by which a plan that serves reads the page: a word of its table, which two coordinates
/// index, names the unit.
fn served() -> AssertData {
    let AssertData::Stores {
        view: mut v,
        target: mut t,
    } = fact(UNIT, NEAR)
    else {
        unreachable!()
    };
    let index = linear(0, vec![(8, VarData::Dim(1)), (1, VarData::Dim(0))]);
    let word = WordData {
        buffer: BufferIx(TABLE),
        index,
        kind: WordKindData::I32,
    };
    v.cells[0].offset = AffineData {
        linear: linear(0, vec![(64, VarData::Dim(0))]),
        words: vec![(UNIT, word)],
    };
    t.group = term(vec![(1, VarData::Dim(1))]);
    AssertData::Stores { view: v, target: t }
}

/// A plan of one copy, which reads one view and writes the other, with these entry and exit facts.
fn plan(
    read: ViewData,
    write: ViewData,
    entry: Vec<AssertData>,
    exit: Vec<AssertData>,
) -> DeploymentData {
    let alloc = |device| AllocData {
        device,
        tiles: vec![linear(1 << 20, vec![])],
    };
    let buffer = |alloc| BufferData {
        alloc,
        first: 0,
        count: 1,
    };
    let frame = FrameData {
        params: vec![(0, 0), (0, 4096), (0, 63), (0, 63)],
        allocs: vec![alloc(1), alloc(0)],
        buffers: vec![buffer(0), buffer(1)],
    };
    let binding = BindingData {
        body_nodes: vec![],
        item_group: term(vec![]),
        item_index: term(vec![]),
        inputs: vec![],
        outputs: vec![],
    };
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![read],
        writes: vec![write],
        int_pre: vec![],
        int_post: vec![],
    };
    let device = |kind| DeviceData {
        node: 0,
        kind,
        ordinal: 0,
    };
    let hist = PaddingSpecData {
        pad: None,
        padded: vec![],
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
            device(DeviceKindData::Host),
            device(DeviceKindData::Device {
                backend: String::from("cuda:sm_90"),
            }),
        ],
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: hist,
        },
        cert: vec![],
        contracts: vec![ContractData {
            events: vec![event],
            items: term(vec![]),
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        }],
        plans: vec![PlanData {
            units: vec![UnitData {
                contract: ContractIx(0),
                binding,
                stream: StreamIx(0),
                waits: vec![],
                int_srcs: vec![],
            }],
            streams: 1,
            entry,
            exit,
            exit_srcs: vec![],
            frame,
            captured: None,
            hints: vec![],
        }],
    }
}

fn far() -> CellData {
    block(FAR, None)
}

/// The check of an offload that reads `cell` over `len` bytes, with the entry fact `says`.
fn out(len: i64, cell: CellData, says: AssertData) -> Result<(), usize> {
    check_blocks(
        &plan(
            view(len, vec![cell], vec![]),
            view(len, vec![], vec![far()]),
            vec![says],
            vec![],
        ),
        0,
    )
}

#[test]
fn a_copy_of_one_unit_that_a_fact_says_is_taken_both_ways() {
    let near = || block(CARD, Some(NEAR));
    assert_eq!(out(UNIT, near(), fact(UNIT, NEAR)), Ok(()));
    // Beside the plan that restores the page there is one that serves, with the entry facts
    // `reads`.
    let back = |entry, exit, reads: Vec<AssertData>| {
        let mut d = plan(
            view(UNIT, vec![far()], vec![]),
            view(UNIT, vec![], vec![near()]),
            entry,
            exit,
        );
        let host = || view(UNIT, vec![], vec![far()]);
        d.plans.extend(plan(host(), host(), reads, vec![]).plans);
        check_blocks(&d, 0)
    };
    assert_eq!(back(vec![], vec![fact(UNIT, NEAR)], vec![served()]), Ok(()));
    // The fact is an entry fact and not an exit fact, so nothing states that the plan leaves the
    // unit.
    assert_eq!(back(vec![fact(UNIT, NEAR)], vec![], vec![served()]), Err(0));
    // No plan reads the value there by a word of its record.
    assert_eq!(back(vec![], vec![fact(UNIT, NEAR)], vec![]), Err(0));
    assert_eq!(
        back(vec![], vec![fact(UNIT, NEAR)], vec![fact(UNIT, NEAR)]),
        Err(0)
    );
}

#[test]
fn a_copy_that_names_more_than_its_facts_say_is_not() {
    let near = || block(CARD, Some(NEAR));
    // One byte into the next unit, and the whole of another unit.
    assert_eq!(out(UNIT + 1, near(), fact(UNIT, NEAR)), Err(0));
    assert_eq!(
        out(UNIT, block(CARD, Some(OTHER)), fact(UNIT, NEAR)),
        Err(0)
    );
    // The fact counts in units of another length.
    assert_eq!(out(UNIT, near(), fact(UNIT * 2, NEAR)), Err(0));
    // A place that depends on no parameter, and one that starts after the first byte of the unit.
    assert_eq!(out(UNIT, block(CARD, None), fact(UNIT, NEAR)), Err(0));
    let mut late = near();
    late.offset.linear.constant = 1;
    assert_eq!(out(UNIT, late, fact(UNIT, NEAR)), Err(0));
}

#[test]
fn a_piece_of_which_no_fact_speaks_is_not() {
    let read = view(UNIT, vec![block(CARD, Some(NEAR))], vec![]);
    assert_eq!(
        check_blocks(
            &plan(read, view(UNIT, vec![], vec![far()]), vec![], vec![]),
            0
        ),
        Err(0)
    );
}
