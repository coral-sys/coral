//! **What the start says of a program that does not fit its launch**, each fault by its own reason
//! beside the right one. The contract is a small one over two ranks: each makes its part of a
//! product on its own chip, the parts are put in a row, one input is copied, and one array comes
//! back in place.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_backend_compiled_fit::formats::check_formats;
use coral_backend_compiled_fit::plans::{check_moves, check_plans, is_cut_inside, ProgramMisfitAt};
use coral_backend_compiled_fit::ProgramMisfit;
use coral_graph_ir::data::{GraphData, PaddingSpecData, RegisteredSpec};
use coral_plan_ir::data::{
    AffineData, AllocData, ArgData, AssertData, BindingData, BodyNodeData, BufferData, CellData,
    ContractData, DeploymentData, DeviceData, DeviceKindData, EventData, FrameData, LaunchData,
    LinearData, OperandData, OutputData, OwnItemsData, PlanData, PolicyData, PortData, UnitData,
    VarData, ViewData, WordData,
};
use coral_plan_ir::ids::{BufferIx, ContractIx, StreamIx};
use coral_plan_schema::program::ElementWire::{Bf16, F8E4M3Fn, F16, F32, I32, U16, U32, U8};
use coral_plan_schema::program::ProgramPlaceWire::{Cut, OnChip, Whole};
use coral_plan_schema::program::ProgramResultWire::{Fresh, InPlace};
use coral_spec::model::value::WordKindData;
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramTakesWire,
    ProgramWire,
};

const TEXT: [u8; 32] = [7; 32];

fn number(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn plain(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

/// Elements of 2 bytes, side by side from the first byte of `buffer` on: so many.
fn row(buffer: u64, many: i64, stores: bool) -> ViewData {
    let offset = LinearData {
        terms: vec![(2, VarData::Dim(0))],
        ..number(0)
    };
    let cell = CellData {
        buffer: BufferIx(buffer),
        offset: plain(offset),
        width: 2,
    };
    ViewData {
        rank: 1,
        bounds: vec![number(many)],
        guards: vec![],
        write_units: if stores { vec![cell.clone()] } else { vec![] },
        cells: vec![cell],
        codec: 0,
        lane: number(0),
    }
}

/// The buffers, each an allocation of its own, and their elements.
const X0: u64 = 0;
const X1: u64 = 1;
const W0: u64 = 2;
const W1: u64 = 3;
const Y0: u64 = 4;
const Y1: u64 = 5;
const ROW: u64 = 6;
const COPY: u64 = 7;
const STORE: u64 = 8;
const ELEMENTS: [i64; 9] = [4, 4, 4, 4, 4, 4, 8, 4, 16];

fn port(buffer: u64, mirror: Option<u64>) -> PortData {
    PortData {
        view: row(buffer, 4, false),
        members: plain(number(1)),
        zero: vec![],
        mirror,
        pin: None,
    }
}

fn node(op: u64, args: Vec<OperandData>) -> BodyNodeData {
    BodyNodeData {
        op,
        args,
        len: plain(number(4)),
    }
}

fn output(buffer: u64, many: i64, source: OperandData) -> OutputData {
    OutputData {
        view: row(buffer, many, true),
        source,
        live: vec![],
        pin: None,
    }
}

fn contract(
    inputs: Vec<PortData>,
    body: Vec<BodyNodeData>,
    outputs: Vec<OutputData>,
) -> ContractData {
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device: 1,
        digest: TEXT.to_vec(),
        grid: vec![],
        block: vec![],
        peer: None,
        args: (0..ELEMENTS.len() as u64)
            .map(|b| ArgData::Ptr {
                buffer: BufferIx(b),
                offset: plain(number(0)),
            })
            .collect(),
        comm: None,
    };
    ContractData {
        events: vec![EventData {
            launches: vec![launch],
            preds: vec![],
            reads: inputs.iter().map(|p| p.view.clone()).collect(),
            writes: outputs.iter().map(|o| o.view.clone()).collect(),
            int_pre: vec![],
            int_post: vec![],
        }],
        items: plain(number(1)),
        inputs,
        body,
        outputs,
    }
}

fn deployment(contract: ContractData) -> DeploymentData {
    let named = |id: &str| RegisteredSpec {
        id: id.to_owned(),
        attributes: vec![],
    };
    let device = |kind| DeviceData {
        node: 0,
        kind,
        ordinal: 0,
    };
    let own = |(at, many): (usize, &i64)| {
        (
            AllocData {
                device: 1,
                tiles: vec![number(2 * many)],
            },
            BufferData {
                alloc: at as u64,
                first: 0,
                count: 1,
            },
        )
    };
    let (allocs, buffers) = ELEMENTS.iter().enumerate().map(own).unzip();
    DeploymentData {
        policy: PolicyData {
            ops: vec![named("coral/matmul"), named("coral/concat")],
            codecs: vec![named("coral/bf16")],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            device(DeviceKindData::Host),
            device(DeviceKindData::Device {
                backend: "chips".to_owned(),
            }),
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
        contracts: vec![contract],
        plans: vec![PlanData {
            units: vec![UnitData {
                contract: ContractIx(0),
                binding: BindingData {
                    body_nodes: vec![],
                    item_group: plain(number(0)),
                    item_index: plain(number(0)),
                    inputs: vec![],
                    outputs: vec![],
                },
                stream: StreamIx(0),
                waits: vec![],
                int_srcs: vec![],
            }],
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![],
                allocs,
                buffers,
            },
            captured: None,
            hints: vec![],
        }],
    }
}

/// The plan over two ranks. The second array of x is another copy of the first.
fn over_ranks() -> DeploymentData {
    use OperandData::{Body, Input};
    deployment(contract(
        vec![
            port(X0, None),
            port(X1, Some(0)),
            port(W0, None),
            port(W1, None),
        ],
        vec![
            node(0, vec![Input(0), Input(2)]),
            node(0, vec![Input(0), Input(3)]),
            node(1, vec![Body(0), Body(1)]),
        ],
        vec![
            output(Y0, 4, Body(0)),
            output(Y1, 4, Body(1)),
            output(ROW, 8, Body(2)),
            output(COPY, 4, Input(0)),
            output(STORE, 2, Body(0)),
        ],
    ))
}

fn array(element: ElementWire, many: u64, place: ProgramPlaceWire) -> ProgramArrayWire {
    ProgramArrayWire {
        element,
        shape: vec![many],
        place,
    }
}

fn takes(slot: u64, array: ProgramArrayWire) -> ProgramTakesWire {
    ProgramTakesWire {
        slot: slot as u32,
        array,
        donated: slot == STORE,
    }
}

fn gives(slot: u64, array: ProgramArrayWire) -> ProgramGivesWire {
    ProgramGivesWire {
        into: Fresh(slot as u32),
        array,
    }
}

/// The program of [`over_ranks`].
fn of_ranks() -> ProgramWire {
    ProgramWire {
        text_sha256: TEXT,
        mesh: 2,
        takes: vec![
            takes(X0, array(U16, 4, OnChip(0))),
            takes(X1, array(U16, 4, OnChip(1))),
            takes(W0, array(Bf16, 4, OnChip(0))),
            takes(W1, array(Bf16, 4, OnChip(1))),
            takes(STORE, array(U16, 16, OnChip(0))),
        ],
        gives: vec![
            gives(Y0, array(U16, 4, OnChip(0))),
            gives(Y1, array(U16, 4, OnChip(1))),
            gives(ROW, array(U16, 8, OnChip(0))),
            gives(COPY, array(U16, 4, OnChip(0))),
            ProgramGivesWire {
                into: InPlace(4),
                array: array(U16, 16, OnChip(0)),
            },
        ],
    }
}

fn said(d: &DeploymentData, p: &ProgramWire) -> Result<usize, ProgramMisfit> {
    let said = check_plans(d, &[p]);
    said.map_err(|ProgramMisfitAt { plan, unit, why }| {
        assert_eq!((plan, unit), (0, 0));
        why
    })
}

/// The right plan with one change of the program is refused for this reason.
fn refused(change: impl FnOnce(&mut ProgramWire), why: ProgramMisfit) {
    let mut p = of_ranks();
    change(&mut p);
    assert_eq!(said(&over_ranks(), &p), Err(why));
}

/// The right program with one change of the contract is refused for this reason.
fn refused_plan(change: impl FnOnce(&mut ContractData), why: ProgramMisfit) {
    let mut d = over_ranks();
    change(&mut d.contracts[0]);
    assert_eq!(said(&d, &of_ranks()), Err(why));
}

fn place_of(p: &mut ProgramWire, at: usize) -> &mut ProgramPlaceWire {
    &mut p.takes[at].array.place
}

#[test]
fn the_right_program_fits() {
    let (d, p) = (over_ranks(), of_ranks());
    assert_eq!(said(&d, &p), Ok(1));
    assert_eq!(check_moves(&d, &[&p]), Ok(()));
    assert!(!is_cut_inside(&[&p]));
}

/// Every array by itself looks right, and chip 1 would multiply by part 0.
#[test]
fn two_ranks_weights_on_each_others_chips_are_refused() {
    refused(
        |p| {
            *place_of(p, 2) = OnChip(1);
            *place_of(p, 3) = OnChip(0);
        },
        ProgramMisfit::SeveralChips,
    );
    // The products go along to the other chips, and now the row has its parts in another order.
    refused(
        |p| {
            for at in [2, 3] {
                *place_of(p, at) = OnChip(3 - at as u32);
                p.gives[at - 2].array.place = OnChip(3 - at as u32);
            }
        },
        ProgramMisfit::SeveralChips,
    );
}

#[test]
fn a_result_on_a_chip_that_does_not_make_it_is_refused() {
    refused(
        |p| p.gives[1].array.place = OnChip(0),
        ProgramMisfit::OtherChip,
    );
    refused(|p| p.gives[1].array.place = Whole, ProgramMisfit::OtherChip);
    refused(
        |p| p.gives[2].array.place = OnChip(2),
        ProgramMisfit::NoSuchChip,
    );
    refused(|p| *place_of(p, 0) = OnChip(9), ProgramMisfit::NoSuchChip);
}

/// A row that several chips make has a part of each chip, in the chips' order.
#[test]
fn a_row_of_parts_in_another_order_is_refused() {
    refused_plan(|c| c.body[2].args.swap(0, 1), ProgramMisfit::SeveralChips);
    // A product that takes parts from two chips is no row.
    refused_plan(|c| c.body[2].op = 0, ProgramMisfit::SeveralChips);
}

/// The members of port `init` and, after them, values of node `body`.
fn extended(init: u64, body: u64) -> OperandData {
    OperandData::Extended {
        init,
        body,
        count: plain(number(2)),
        own: OwnItemsData::up_to_reader(),
    }
}

/// A product over [`extended`] on chip 0 needs the port and the node, both on that chip.
#[test]
fn a_value_after_a_ports_members_is_on_the_readers_chip() {
    let with = |init, body| {
        let mut d = over_ranks();
        let args = vec![extended(init, body), OperandData::Input(2)];
        d.contracts[0].body.push(node(0, args));
        said(&d, &of_ranks())
    };
    assert_eq!(with(0, 0), Ok(1));
    // The row of the parts is on every chip.
    assert_eq!(with(0, 2), Ok(1));
    // Node 1 is made on chip 1, port 3 lies there; node 3 is the reader, and there is no node 9.
    for (init, body) in [(0, 1), (3, 0), (9, 0), (0, 3), (0, 9)] {
        let why = Err(ProgramMisfit::SeveralChips);
        assert_eq!(with(init, body), why, "port {init}, node {body}");
    }
}

/// A row over [`extended`] makes no numbers, so the port's and the node's have to be whole ones.
#[test]
fn floats_handed_on_from_an_extended_operand_are_named() {
    let with = |change: fn(&mut ContractData), init, body| {
        let mut d = over_ranks();
        let c = &mut d.contracts[0];
        c.body.push(node(1, vec![extended(init, body)]));
        c.outputs[0].source = OperandData::Body(3);
        change(c);
        check_moves(&d, &[&of_ranks()]).map_err(|at| at.why)
    };
    let why = Err(ProgramMisfit::FloatsMoved);
    assert_eq!(with(|_| (), 0, 0), Ok(()));
    assert_eq!(with(|_| (), 0, 2), Ok(()));
    // Port 2 is an array of floats.
    assert_eq!(with(|_| (), 2, 0), why);
    // Node 2 hands them on.
    let row = |c: &mut ContractData| c.body[2].args = vec![OperandData::Input(2)];
    assert_eq!(with(row, 0, 2), why);
    // An output never stores such an operand.
    assert_eq!(with(|c| c.outputs[0].source = extended(0, 0), 0, 0), why);
}

/// **An operator that nobody knows by name counts as one that hands on**, and so does one that
/// gives a row of a table: an array of floats goes to neither.
#[test]
fn floats_go_to_no_operator_that_is_not_on_the_list() {
    let named = |id: &str| {
        let mut d = over_ranks();
        let c = &mut d.contracts[0];
        c.body.push(node(1, vec![extended(2, 0)]));
        c.outputs[0].source = OperandData::Body(3);
        d.policy.ops[1].id = id.to_owned();
        check_moves(&d, &[&of_ranks()]).map_err(|at| at.why)
    };
    for id in ["coral/hyper-in", "coral/quant-mx", "coral/choice-by-scores"] {
        assert_eq!(named(id), Ok(()), "{id}");
    }
    for id in [
        "coral/lookup-back",
        "coral/lookup-in-block",
        "coral/hyper-inn",
        "coral/anything",
    ] {
        assert_eq!(named(id), Err(ProgramMisfit::FloatsMoved), "{id}");
    }
}

/// **A copy of 16-bit floats**: what goes in, what comes out, and the other copy of what goes in.
#[test]
fn a_copy_of_floats_is_refused() {
    for element in [Bf16, F16] {
        for at in [0, 1] {
            refused(
                |p| p.takes[at].array.element = element,
                ProgramMisfit::FloatsCopied,
            );
        }
        refused(
            |p| p.gives[3].array.element = element,
            ProgramMisfit::FloatsCopied,
        );
    }
}

/// **The check of formats asked by itself** says by name that a contract is not one launch, or that
/// there is no such plan: nobody has to know that before it asks.
#[test]
fn a_program_that_is_launched_twice_has_no_format() {
    let (d, p) = (over_ranks(), of_ranks());
    let asked = |q: usize, c: &ContractData| check_formats(&d, q, c, &p);
    let one = &d.contracts[0];
    assert_eq!(asked(0, one), Ok(()));
    let mut twice = one.clone();
    let again = twice.events[0].launches[0].clone();
    twice.events[0].launches.push(again);
    assert_eq!(asked(0, &twice), Err(ProgramMisfit::NotOneLaunch));
    let mut events = one.clone();
    events.events.push(one.events[0].clone());
    assert_eq!(asked(0, &events), Err(ProgramMisfit::NotOneLaunch));
    assert_eq!(asked(1, one), Err(ProgramMisfit::NotOneLaunch));
}

/// **Another number format of the same width.** Every byte is the right one, and the words would
/// come out wrong.
#[test]
fn an_array_of_another_format_is_refused() {
    refused(
        |p| p.takes[2].array.element = F16,
        ProgramMisfit::OtherFormat,
    );
    refused(
        |p| p.gives[0].array.element = F16,
        ProgramMisfit::OtherFormat,
    );
    refused(|p| p.takes[2].array.element = I32, ProgramMisfit::NoPlace);
    // A format that the plan names and nobody knows allows no array.
    let mut d = over_ranks();
    d.policy.codecs[0].id = "coral/bf17".to_owned();
    assert_eq!(said(&d, &of_ranks()), Err(ProgramMisfit::OtherFormat));
    d.policy.codecs.clear();
    assert_eq!(said(&d, &of_ranks()), Err(ProgramMisfit::OtherFormat));
}

/// The plan of [`over_ranks`] and its program, where a number of the first weight is a code of one
/// byte times an f32 scale in a buffer of its own, `SCALES`.
fn by_blocks() -> (DeploymentData, ProgramWire) {
    const SCALES: u64 = ELEMENTS.len() as u64;
    let mut d = over_ranks();
    let codec = d.policy.codecs.len() as u64;
    d.policy.codecs.push(RegisteredSpec {
        id: "coral/fp8-e4m3-blk".to_owned(),
        attributes: vec![0],
    });
    let frame = &mut d.plans[0].frame;
    frame.allocs.push(AllocData {
        device: 1,
        tiles: vec![number(16)],
    });
    frame.buffers.push(BufferData {
        alloc: SCALES,
        first: 0,
        count: 1,
    });
    let cell = |buffer, width: u64| CellData {
        buffer: BufferIx(buffer),
        offset: plain(LinearData {
            terms: vec![(width as i64, VarData::Dim(0))],
            ..number(0)
        }),
        width,
    };
    let c = &mut d.contracts[0];
    let weight = &mut c.inputs[W0 as usize].view;
    (weight.cells, weight.codec) = (vec![cell(W0, 1), cell(SCALES, 4)], codec);
    let event = &mut c.events[0];
    event.reads[W0 as usize] = weight.clone();
    event.launches[0].args.push(ArgData::Ptr {
        buffer: BufferIx(SCALES),
        offset: plain(number(0)),
    });
    let mut p = of_ranks();
    p.takes[W0 as usize].array = array(F8E4M3Fn, 8, OnChip(0));
    p.takes.push(takes(SCALES, array(F32, 4, OnChip(0))));
    (d, p)
}

/// **A number of a code and a scale has each in an array of its own type.** A code told as bytes or
/// as f32, a scale told as codes four times as many or as whole numbers, and the two cells
/// exchanged are refused by name.
#[test]
fn a_code_and_a_scale_are_told_apart() {
    let (d, p) = by_blocks();
    assert_eq!(said(&d, &p), Ok(1));
    let scales = p.takes.len() - 1;
    for (at, element, many) in [
        (W0 as usize, U8, 8),
        (W0 as usize, F32, 2),
        (scales, F8E4M3Fn, 16),
        (scales, U8, 16),
        (scales, U32, 4),
    ] {
        let mut p = p.clone();
        p.takes[at].array = array(element, many, OnChip(0));
        let other = Err(ProgramMisfit::OtherFormat);
        assert_eq!(said(&d, &p), other, "argument {at} as {element:?}");
    }
    let mut d = d;
    let c = &mut d.contracts[0];
    c.inputs[W0 as usize].view.cells.reverse();
    c.events[0].reads[W0 as usize].cells.reverse();
    assert_eq!(said(&d, &p), Err(ProgramMisfit::OtherFormat));
}

/// The slots of the two arrays of scales in [`in_one_buffer`], of chip 0 and of chip 1.
const SCALES: [usize; 2] = [ELEMENTS.len(), ELEMENTS.len() + 1];
/// The first byte of the scales in a weight's buffer, behind 8 codes.
const BEHIND: i64 = 8;

/// The plan of [`over_ranks`] and its program, where each chip's weight is one buffer of the plan
/// with codes and, behind them, scales, as DeepSeek-V4's are. The program takes two arrays of it.
fn in_one_buffer() -> (DeploymentData, ProgramWire) {
    let mut d = over_ranks();
    let codec = d.policy.codecs.len() as u64;
    d.policy.codecs.push(RegisteredSpec {
        id: "coral/fp8-e4m3-blk".to_owned(),
        attributes: vec![0],
    });
    let mut p = of_ranks();
    for (chip, w) in [W0, W1].into_iter().enumerate() {
        d.plans[0].frame.allocs[w as usize].tiles = vec![number(BEHIND + 16)];
        let cell = |first: i64, width: u64| CellData {
            buffer: BufferIx(w),
            offset: plain(LinearData {
                terms: vec![(width as i64, VarData::Dim(0))],
                ..number(first)
            }),
            width,
        };
        let c = &mut d.contracts[0];
        let weight = &mut c.inputs[w as usize].view;
        (weight.cells, weight.codec) = (vec![cell(0, 1), cell(BEHIND, 4)], codec);
        c.events[0].reads[w as usize] = weight.clone();
        c.events[0].launches[0].args.push(ArgData::Ptr {
            buffer: BufferIx(w),
            offset: plain(number(BEHIND)),
        });
        let own = OnChip(chip as u32);
        p.takes[w as usize].array = array(F8E4M3Fn, 8, own);
        p.takes.push(takes(SCALES[chip] as u64, array(F32, 4, own)));
    }
    (d, p)
}

/// **Each array lies at its own place of the weight's buffer, on the chip that reads it.** All
/// types are right in what is changed here, and each is refused by name.
#[test]
fn a_chips_scales_behind_another_chips_codes_are_refused() {
    let (d, p) = in_one_buffer();
    assert_eq!(said(&d, &p), Ok(1));
    let with = |change: &dyn Fn(&mut Vec<ArgData>)| {
        let mut d = d.clone();
        change(&mut d.contracts[0].events[0].launches[0].args);
        said(&d, &p)
    };
    let at = |buffer: u64, first: i64| ArgData::Ptr {
        buffer: BufferIx(buffer),
        offset: plain(number(first)),
    };
    let [first, second] = SCALES;
    // Chip 0 is given the scales of chip 1, and nobody those of chip 0.
    let others = with(&|args| args[first] = at(W1, BEHIND));
    assert_eq!(others, Err(ProgramMisfit::ReadNotTaken));
    // The two chips have each other's.
    let exchanged = with(&|args| args.swap(first, second));
    assert_eq!(exchanged, Err(ProgramMisfit::SeveralChips));
    // They begin one scale too early, or too late.
    let early = with(&|args| args[first] = at(W0, BEHIND - 4));
    assert_eq!(early, Err(ProgramMisfit::ReadNotTaken));
    let late = with(&|args| args[first] = at(W0, BEHIND + 4));
    assert_eq!(late, Err(ProgramMisfit::NoPlace));
    // The program has chip 0's scales on chip 1.
    let mut other = p.clone();
    other.takes.iter_mut().for_each(|t| {
        if t.slot as usize == first {
            t.array.place = OnChip(1);
        }
    });
    assert_eq!(said(&d, &other), Err(ProgramMisfit::SeveralChips));
}

/// **In which order a program takes its arrays is not the start's question**: with two of them in
/// each other's place it says yes. Which array a parameter of the text is on each chip, and that it
/// is the one that the contract's port reads there, is asked by the check of the text
/// (`checked/ports` of the lowering).
#[test]
fn the_order_of_the_arguments_is_left_to_the_check_of_the_text() {
    let (d, mut p) = in_one_buffer();
    let last = p.takes.len() - 1;
    p.takes.swap(last, last - 1);
    assert_eq!(said(&d, &p), Ok(1));
}

/// **An array under another buffer that shares the bytes does not stand for the one that is read**:
/// the scales of chip 0 are given to chip 1, under a buffer of the plan that is these bytes alone
/// and that the contract reads for chip 1. By its bytes and its type nothing would be missing.
#[test]
fn an_array_under_another_buffer_of_the_same_bytes_is_refused() {
    let (mut d, mut p) = in_one_buffer();
    let frame = &mut d.plans[0].frame;
    frame.allocs[W0 as usize].tiles = vec![number(BEHIND), number(16)];
    frame.buffers[W0 as usize].count = 2;
    let alone = frame.buffers.len() as u64;
    frame.buffers.push(BufferData {
        alloc: W0,
        first: 1,
        count: 1,
    });
    let c = &mut d.contracts[0];
    // Chip 1's weight takes its scales from there.
    let weight = &mut c.inputs[W1 as usize].view;
    weight.cells[1].buffer = BufferIx(alone);
    weight.cells[1].offset.linear.constant = 0;
    c.events[0].reads[W1 as usize] = weight.clone();
    let args = &mut c.events[0].launches[0].args;
    args[SCALES[1]] = ArgData::Ptr {
        buffer: BufferIx(alone),
        offset: plain(number(0)),
    };
    // Both chips have their arrays: chip 1's is one more copy of these bytes.
    assert_eq!(said(&d, &p), Ok(1));
    // Without chip 0's, chip 1's has every byte that chip 0's weight reads.
    let args = &mut d.contracts[0].events[0].launches[0].args;
    args.remove(SCALES[0]);
    p.takes.retain(|t| t.slot as usize != SCALES[0]);
    p.takes.last_mut().expect("chip 1's scales").slot = SCALES[0] as u32;
    assert_eq!(said(&d, &p), Err(ProgramMisfit::ReadNotTaken));
}

/// The plan of [`over_ranks`], where a table of whole numbers says which elements of the first
/// weight are read.
fn with_a_table() -> (DeploymentData, ProgramWire) {
    let mut d = over_ranks();
    let table = ELEMENTS.len() as u64;
    let word = WordData {
        buffer: BufferIx(table),
        index: LinearData {
            terms: vec![(1, VarData::Dim(0))],
            ..number(0)
        },
        kind: WordKindData::I32,
    };
    let guard = AffineData {
        linear: number(0),
        words: vec![(1, word)],
    };
    let c = &mut d.contracts[0];
    c.inputs[2].view.guards.push(guard.clone());
    c.events[0].reads[2].guards.push(guard);
    c.events[0].launches[0].args.push(ArgData::Ptr {
        buffer: BufferIx(table),
        offset: plain(number(0)),
    });
    let frame = &mut d.plans[0].frame;
    frame.allocs.push(AllocData {
        device: 1,
        tiles: vec![number(16)],
    });
    frame.buffers.push(BufferData {
        alloc: table,
        first: 0,
        count: 1,
    });
    let mut p = of_ranks();
    p.takes.push(takes(table, array(I32, 4, OnChip(0))));
    (d, p)
}

#[test]
fn a_table_of_another_kind_of_words_is_refused() {
    let (d, mut p) = with_a_table();
    assert_eq!(said(&d, &p), Ok(1));
    for element in [F32, U32] {
        p.takes[5].array.element = element;
        assert_eq!(said(&d, &p), Err(ProgramMisfit::OtherWords));
    }
}

/// The plan of [`with_a_table`], whose second node is a row's token: the first weight has the
/// picks of the step before, on chip 0, the table says which of them a row takes, and both chips
/// get the token. The second weight is chip 0's here.
fn with_a_token() -> (DeploymentData, ProgramWire) {
    use OperandData::{Body, Input};
    let (mut d, mut p) = with_a_table();
    d.policy.ops.push(RegisteredSpec {
        id: "coral/feed-word".to_owned(),
        attributes: vec![],
    });
    let c = &mut d.contracts[0];
    c.body[0].args = vec![Input(0), Input(3)];
    c.body[1] = node(2, vec![Input(0), Input(2)]);
    c.outputs[0].source = Body(1);
    p.takes[2].array.element = U16;
    *place_of(&mut p, 3) = OnChip(0);
    *place_of(&mut p, 5) = Whole;
    (d, p)
}

/// **One operator alone may give what chip 0 has to all chips, and only out of chip 0's picks**, by
/// words and a host's token that every chip has.
#[test]
fn a_token_for_all_chips_is_chip_0s_pick() {
    use OperandData::Input;
    use ProgramMisfit::{OtherChip, SeveralChips};
    type Change = fn(&mut ContractData, &mut ProgramWire);
    let (d, p) = with_a_token();
    assert_eq!(said(&d, &p), Ok(1));
    // Else one chip alone has the token, or none has all that it is made of.
    let wrong: [(&str, ProgramMisfit, Change); 7] = [
        ("the picks are chip 1's", OtherChip, |_, p| {
            *place_of(p, 2) = OnChip(1);
        }),
        (
            "the words that say which are chip 0's alone",
            OtherChip,
            |_, p| {
                *place_of(p, 5) = OnChip(0);
            },
        ),
        ("the host's token is chip 0's alone", OtherChip, |c, _| {
            c.inputs[1].mirror = None;
        }),
        (
            "a pick may be the array beside, on chip 1",
            SeveralChips,
            |c, _| {
                let mut beside = c.inputs[2].view.cells[0].clone();
                beside.buffer = BufferIx(X1);
                c.inputs[2].view.cells.push(beside.clone());
                c.events[0].reads[2].cells.push(beside);
            },
        ),
        (
            "another operator takes chip 0's array for all",
            OtherChip,
            |c, _| {
                c.body[1].op = 0;
            },
        ),
        (
            "the picks stand where the host's token does",
            OtherChip,
            |c, _| {
                c.body[1].args.swap(0, 1);
            },
        ),
        ("a third operand", OtherChip, |c, _| {
            c.body[1].args.push(Input(3));
        }),
    ];
    let mut others = vec![];
    for (what, why, change) in wrong {
        let (mut d, mut p) = with_a_token();
        change(&mut d.contracts[0], &mut p);
        let said = said(&d, &p);
        if said != Err(why) {
            others.push((what, said));
        }
    }
    assert!(others.is_empty(), "{others:?}");
}

/// The plan of [`with_a_table`] with a second table in the allocation of the first, from tile
/// `first` on: words without a sign.
fn with_two_tables(first: u64) -> (DeploymentData, ProgramWire) {
    let (mut d, mut p) = with_a_table();
    let table = ELEMENTS.len() as u64;
    let frame = &mut d.plans[0].frame;
    frame.allocs[table as usize].tiles.push(number(16));
    frame.buffers.push(BufferData {
        alloc: table,
        first,
        count: 1,
    });
    let c = &mut d.contracts[0];
    c.events[0].launches[0].args.push(ArgData::Ptr {
        buffer: BufferIx(table + 1),
        offset: plain(number(0)),
    });
    let mut guard = c.inputs[2].view.guards[0].clone();
    guard.words[0].1.buffer = BufferIx(table + 1);
    guard.words[0].1.kind = WordKindData::U32;
    c.inputs[2].view.guards.push(guard.clone());
    c.events[0].reads[2].guards.push(guard);
    p.takes.push(takes(table + 1, array(U32, 4, OnChip(0))));
    (d, p)
}

/// **A step's tables lie side by side in one allocation, each with a format of its own.** The
/// second one laid over the first is refused.
#[test]
fn two_tables_in_one_allocation_have_a_format_each() {
    let with = |first| {
        let (d, p) = with_two_tables(first);
        said(&d, &p)
    };
    assert_eq!(with(1), Ok(1));
    assert_eq!(with(0), Err(ProgramMisfit::OtherWords));
}

/// **A new result over an argument**: the program would give away what it still reads.
#[test]
fn a_new_result_in_the_memory_of_an_argument_is_refused() {
    let mut d = over_ranks();
    let buffers = &mut d.plans[0].frame.buffers;
    buffers[Y0 as usize].alloc = buffers[X0 as usize].alloc;
    assert_eq!(said(&d, &of_ranks()), Err(ProgramMisfit::OverArgument));
}

/// Two results in one piece of memory, and an array that is taken for good and lent to the same
/// launch again.
#[test]
fn a_result_in_the_memory_of_another_array_is_refused() {
    let with = |a: u64, b: u64| {
        let mut d = over_ranks();
        let buffers = &mut d.plans[0].frame.buffers;
        buffers[a as usize].alloc = buffers[b as usize].alloc;
        said(&d, &of_ranks())
    };
    assert_eq!(with(COPY, Y0), Err(ProgramMisfit::OverResult));
    assert_eq!(with(X0, STORE), Err(ProgramMisfit::OverArgument));
}

/// An operator that puts parts in a row makes no numbers. That is a word of its own: such a program
/// starts where any is taken.
#[test]
fn an_operator_that_hands_on_floats_is_named_apart() {
    let (d, mut p) = (over_ranks(), of_ranks());
    p.gives[2].array.element = Bf16;
    assert_eq!(said(&d, &p), Ok(1));
    let at = check_moves(&d, &[&p]).expect_err("floats in a row");
    assert_eq!(
        (at.plan, at.unit, at.why),
        (0, 0, ProgramMisfit::FloatsMoved)
    );
    // What a product gives may be floats: it makes them.
    let mut p = of_ranks();
    p.gives[1].array.element = Bf16;
    assert_eq!(check_moves(&d, &[&p]), Ok(()));
}

#[test]
fn arrays_of_other_bytes_are_refused() {
    refused(
        |p| p.takes[2].array.shape = vec![3],
        ProgramMisfit::ReadNotTaken,
    );
    refused(
        |p| p.gives[0].array.shape = vec![3],
        ProgramMisfit::WriteNotGiven,
    );
    refused(|p| p.gives[0].array.shape = vec![5], ProgramMisfit::NoPlace);
    refused_plan(
        |c| c.events[0].writes[0].bounds[0].constant = 3,
        ProgramMisfit::NewNotWritten,
    );
    // As many elements as before, with a hole after the first.
    refused_plan(
        |c| c.events[0].writes[0].write_units[0].offset.linear.terms[0].0 = 1,
        ProgramMisfit::NewNotWritten,
    );
    refused_plan(
        |c| {
            let ArgData::Ptr { offset, .. } = &mut c.events[0].launches[0].args[0] else {
                unreachable!("a pointer")
            };
            offset.linear.constant = 2;
        },
        ProgramMisfit::NoPlace,
    );
}

/// **Weights of another float in every place.** The contract has them as `coral/bf16`, and the
/// program's data says `F16`: as many bytes, and other numbers. No two arrays disagree, so the
/// format alone tells.
#[test]
fn weights_of_another_float_are_refused() {
    refused(
        |p| {
            for at in [W0, W1] {
                p.takes[at as usize].array.element = F16;
            }
        },
        ProgramMisfit::OtherFormat,
    );
}

#[test]
fn a_slot_is_one_thing_to_the_program() {
    refused(|p| p.takes[1].slot = 0, ProgramMisfit::Slots);
    refused(|p| drop(p.gives.remove(0)), ProgramMisfit::Slots);
    refused(|p| drop(p.gives.remove(3)), ProgramMisfit::Slots);
    refused(|p| p.gives[3].into = Fresh(40), ProgramMisfit::Slots);
    refused_plan(
        |c| {
            c.events[0].launches[0].args[0] = ArgData::Scalar {
                value: plain(number(1)),
                width: 4,
            };
        },
        ProgramMisfit::Slots,
    );
}

#[test]
fn a_result_in_place_is_the_array_that_was_given_for_good() {
    refused(|p| p.takes[4].donated = false, ProgramMisfit::InPlace);
    refused(
        |p| p.gives[4].array.shape = vec![8, 2],
        ProgramMisfit::InPlace,
    );
    refused(|p| p.gives[4].array.element = Bf16, ProgramMisfit::InPlace);
    // The same array on both sides, of floats: the right program has it as U16.
    refused(
        |p| {
            p.takes[4].array.element = Bf16;
            p.gives[4].array.element = Bf16;
        },
        ProgramMisfit::InPlace,
    );
    refused(
        |p| p.gives[4].array.place = OnChip(1),
        ProgramMisfit::InPlace,
    );
    refused(
        |p| {
            let again = p.gives[4].clone();
            p.gives.push(again);
        },
        ProgramMisfit::InPlace,
    );
}

/// The plan of [`over_ranks`] with a second unit, which reads the row that the first one made and
/// the first weight again. It runs a program of its own.
fn with_a_reader(change: impl FnOnce(&mut ProgramWire)) -> Result<usize, (usize, ProgramMisfit)> {
    use OperandData::{Body, Input};
    const TEXT_OF_READER: [u8; 32] = [9; 32];
    let mut d = over_ranks();
    let (sum, weight) = (ELEMENTS.len() as u64, 1);
    let mut second = contract(
        vec![
            PortData {
                view: row(ROW, 8, false),
                ..port(ROW, None)
            },
            port(W0, None),
        ],
        vec![node(0, vec![Input(0), Input(weight)])],
        vec![output(sum, 4, Body(0))],
    );
    let launch = &mut second.events[0].launches[0];
    launch.digest = TEXT_OF_READER.to_vec();
    launch.args = [ROW, W0, sum]
        .map(|b| ArgData::Ptr {
            buffer: BufferIx(b),
            offset: plain(number(0)),
        })
        .to_vec();
    d.contracts.push(second);
    let plan = &mut d.plans[0];
    let mut unit = plan.units[0].clone();
    unit.contract = ContractIx(1);
    plan.units.push(unit);
    plan.frame.allocs.push(AllocData {
        device: 1,
        tiles: vec![number(8)],
    });
    plan.frame.buffers.push(BufferData {
        alloc: sum,
        first: 0,
        count: 1,
    });
    let mut reader = ProgramWire {
        text_sha256: TEXT_OF_READER,
        mesh: 2,
        takes: vec![
            takes(0, array(U16, 8, OnChip(0))),
            takes(1, array(Bf16, 4, OnChip(0))),
        ],
        gives: vec![gives(2, array(U16, 4, OnChip(0)))],
    };
    change(&mut reader);
    check_plans(&d, &[&of_ranks(), &reader]).map_err(|at| (at.unit, at.why))
}

/// **What one program gives and another takes is one array for both.** The first program is right
/// by itself, and so is the second.
#[test]
fn two_programs_that_mean_an_array_otherwise_are_refused() {
    let other = Err((1, ProgramMisfit::OtherArray));
    assert_eq!(with_a_reader(|_| {}), Ok(2));
    // The same bytes with other lengths.
    assert_eq!(
        with_a_reader(|p| p.takes[0].array.shape = vec![2, 4]),
        other
    );
    // On another chip than the one that has it.
    let there = |p: &mut ProgramWire| {
        for t in &mut p.takes {
            t.array.place = OnChip(1);
        }
        p.gives[0].array.place = OnChip(1);
    };
    assert_eq!(with_a_reader(there), other);
    // Another format of the same numbers: each is allowed for itself.
    assert_eq!(with_a_reader(|p| p.takes[0].array.element = Bf16), other);
    // The host alone writes the weight: it may lie anew on another chip, and may not have another
    // format.
    assert_eq!(
        with_a_reader(|p| p.takes[1].array.shape = vec![2, 2]),
        Ok(2)
    );
    assert_eq!(with_a_reader(|p| p.takes[1].array.element = U16), other);
}

/// **An array that the contract does not speak of.** It has a pointer of its own in the launch, and
/// nothing in the contract reads or writes there.
#[test]
fn an_array_that_the_contract_does_not_name_is_refused() {
    let (mut d, p) = with_a_table();
    let c = &mut d.contracts[0];
    c.inputs[2].view.guards.clear();
    c.events[0].reads[2].guards.clear();
    assert_eq!(said(&d, &p), Err(ProgramMisfit::TakenUnread));
}

/// **An array taken for good that the contract only reads.** The program gives it back, the same
/// array and of whole numbers, and could have changed it.
#[test]
fn an_array_that_is_only_read_is_not_taken_for_good() {
    refused(
        |p| {
            p.takes[0].donated = true;
            p.gives.push(ProgramGivesWire {
                into: InPlace(0),
                array: array(U16, 4, OnChip(0)),
            });
        },
        ProgramMisfit::TakenUnwritten,
    );
}

/// The text of the program that the second plan runs.
const TEXT_OF_SECOND: [u8; 32] = [10; 32];

/// A fact that reads the first word of `buffer`, so a record leaves it for the next one.
fn speaks_of(buffer: u64) -> AssertData {
    let word = WordData {
        buffer: BufferIx(buffer),
        index: number(0),
        kind: WordKindData::I32,
    };
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: number(0),
            words: vec![(1, word)],
        },
    }
}

/// Two plans of the program of [`over_ranks`], the second with a program of another text. A fact of
/// the second plan speaks of `kept`.
fn two_plans(kept: Option<u64>) -> DeploymentData {
    let mut d = over_ranks();
    let mut second = d.contracts[0].clone();
    second.events[0].launches[0].digest = TEXT_OF_SECOND.to_vec();
    d.contracts.push(second);
    let mut plan = d.plans[0].clone();
    plan.units[0].contract = ContractIx(1);
    plan.entry.extend(kept.map(speaks_of));
    d.plans.push(plan);
    d
}

/// What the start says of them, with one change of the second plan's program.
fn said_of_two(
    d: &DeploymentData,
    change: impl FnOnce(&mut ProgramWire),
) -> Result<usize, (usize, ProgramMisfit)> {
    let first = of_ranks();
    let mut other = of_ranks();
    other.text_sha256 = TEXT_OF_SECOND;
    change(&mut other);
    check_plans(d, &[&first, &other]).map_err(|at| (at.plan, at.why))
}

/// The row of the second program is floats. It is right by itself: the contract gives it numbers in
/// `coral/bf16`.
fn row_of_floats(p: &mut ProgramWire) {
    p.gives[2].array.element = Bf16;
}

/// **What a record leaves for the next one is one array to the programs of both plans.** Each plan
/// is right by itself.
#[test]
fn two_plans_that_mean_a_kept_array_otherwise_are_refused() {
    let d = two_plans(Some(ROW));
    let other = Err((1, ProgramMisfit::OtherPlan));
    assert_eq!(said_of_two(&d, |_| {}), Ok(2));
    assert_eq!(said_of_two(&d, row_of_floats), other);
    assert_eq!(
        said_of_two(&d, |p| p.gives[2].array.shape = vec![2, 4]),
        other
    );
    // All chips make the row together, so it may come out on the second one as well.
    let there = |p: &mut ProgramWire| p.gives[2].array.place = OnChip(1);
    let mut alone = d.clone();
    alone.plans.remove(0);
    let mut turned = of_ranks();
    turned.text_sha256 = TEXT_OF_SECOND;
    there(&mut turned);
    assert_eq!(check_plans(&alone, &[&turned]), Ok(1));
    assert_eq!(said_of_two(&d, there), other);
    // A plan in between that runs no program hides nothing.
    let mut three = d.clone();
    let mut idle = three.plans[0].clone();
    idle.units.clear();
    three.plans.insert(1, idle);
    assert_eq!(
        said_of_two(&three, row_of_floats),
        Err((2, ProgramMisfit::OtherPlan))
    );
}

/// **What is dead between two records may be two arrays**: nobody reads there what the other plan
/// left. So may a buffer that has the same number in both plans and is another one.
#[test]
fn two_plans_may_have_one_dead_place_as_two_arrays() {
    assert_eq!(said_of_two(&two_plans(None), row_of_floats), Ok(2));
    assert_eq!(said_of_two(&two_plans(Some(X0)), row_of_floats), Ok(2));
    let mut other = two_plans(Some(ROW));
    other.plans[1].frame.allocs[ROW as usize]
        .tiles
        .push(number(16));
    assert_eq!(said_of_two(&other, row_of_floats), Ok(2));
    // The one fact stands in a third plan. If that has another buffer under the number, it says
    // nothing of the two.
    let mut three = two_plans(None);
    let mut idle = three.plans[0].clone();
    idle.units.clear();
    idle.entry.push(speaks_of(ROW));
    three.plans.push(idle);
    assert_eq!(
        said_of_two(&three, row_of_floats),
        Err((1, ProgramMisfit::OtherPlan))
    );
    three.plans[2].frame.allocs[ROW as usize]
        .tiles
        .push(number(16));
    assert_eq!(said_of_two(&three, row_of_floats), Ok(2));
}

/// **A dead table behind a kept one in the same allocation may be another table in the next plan.**
/// The tables of a step lie in one block, and each plan has its own behind those that are kept.
#[test]
fn a_dead_table_beside_a_kept_one_may_be_two_arrays() {
    let table = ELEMENTS.len() as u64;
    let with = |kept| {
        let (mut d, first) = with_two_tables(1);
        // In the second plan the second table has a sign.
        let mut c = d.contracts[0].clone();
        c.events[0].launches[0].digest = TEXT_OF_SECOND.to_vec();
        c.inputs[2].view.guards[1].words[0].1.kind = WordKindData::I32;
        c.events[0].reads[2].guards[1].words[0].1.kind = WordKindData::I32;
        d.contracts.push(c);
        let mut plan = d.plans[0].clone();
        plan.units[0].contract = ContractIx(1);
        plan.entry.push(speaks_of(kept));
        d.plans.push(plan);
        let mut second = first.clone();
        second.text_sha256 = TEXT_OF_SECOND;
        second.takes[6].array.element = I32;
        check_plans(&d, &[&first, &second]).map_err(|at| (at.plan, at.why))
    };
    assert_eq!(with(table), Ok(2));
    assert_eq!(with(table + 1), Err((1, ProgramMisfit::OtherPlan)));
}

#[test]
fn two_programs_of_one_text_are_refused() {
    let (d, p) = (over_ranks(), of_ranks());
    let at = check_plans(&d, &[&p, &p]).expect_err("one text twice");
    assert_eq!(at.why, ProgramMisfit::TextTwice);
}

#[test]
fn a_launch_without_its_program_is_refused() {
    refused(|p| p.text_sha256 = [8; 32], ProgramMisfit::NoProgram);
    refused_plan(
        |c| {
            let more = c.events[0].clone();
            c.events.push(more);
        },
        ProgramMisfit::NotOneLaunch,
    );
    // A copy between the host and the device names no program.
    let mut d = over_ranks();
    d.contracts[0].events[0].launches[0].peer = Some(0);
    assert_eq!(check_plans(&d, &[]), Ok(0));
}

/// **A plan whose program cuts a value inside itself fits, and has its own word.** The plan knows
/// one array of each value.
#[test]
fn a_cut_inside_a_program_is_named_and_the_rest_holds() {
    use OperandData::{Body, Input};
    let mut c = contract(
        vec![port(X0, None), port(W0, None)],
        vec![node(0, vec![Input(0), Input(1)])],
        vec![output(Y0, 4, Body(0))],
    );
    let args = &mut c.events[0].launches[0].args;
    *args = [X0, W0, Y0].map(|b| args[b as usize].clone()).to_vec();
    let d = deployment(c);
    let cut = Cut { axis: 0, parts: 2 };
    let mut p = ProgramWire {
        text_sha256: TEXT,
        mesh: 2,
        takes: vec![
            takes(0, array(U16, 4, Whole)),
            takes(1, array(Bf16, 4, cut)),
        ],
        gives: vec![gives(2, array(U16, 4, Whole))],
    };
    assert_eq!(said(&d, &p), Ok(1));
    assert!(is_cut_inside(&[&p]));
    // One result that lies on several chips is no array of the plan's either.
    p.takes[1].array.place = Whole;
    assert!(is_cut_inside(&[&p]));
    p.gives[0].array.place = OnChip(0);
    assert!(!is_cut_inside(&[&p]));
    // The rest is asked all the same.
    p.takes[1].array.shape = vec![2];
    assert_eq!(said(&d, &p), Err(ProgramMisfit::ReadNotTaken));
}

/// The slot behind the others, of [`in_two_arrays`].
const SECOND: u64 = ELEMENTS.len() as u64;

/// **[`over_ranks`] with the kept buffer as two arrays end to end**, half of it on each chip: the
/// launch names it by two pointers, the program takes both for good, and the event reads and writes
/// all of it, which neither array has alone. `from` and `many`: where the second array begins, in
/// bytes, and its elements.
fn in_two_arrays(from: i64, many: u64) -> (DeploymentData, ProgramWire) {
    let mut d = over_ranks();
    let c = &mut d.contracts[0];
    c.outputs[4] = output(STORE, ELEMENTS[STORE as usize], OperandData::Body(2));
    c.events[0].writes[4] = c.outputs[4].view.clone();
    c.events[0]
        .reads
        .push(row(STORE, ELEMENTS[STORE as usize], false));
    c.events[0].launches[0].args.push(ArgData::Ptr {
        buffer: BufferIx(STORE),
        offset: plain(number(from)),
    });
    let mut p = of_ranks();
    p.takes[4].array.shape = vec![8];
    p.gives[4].array.shape = vec![8];
    let second = array(U16, many, OnChip(1));
    p.takes.push(ProgramTakesWire {
        donated: true,
        ..takes(SECOND, second.clone())
    });
    p.gives.push(ProgramGivesWire {
        into: InPlace(5),
        array: second,
    });
    (d, p)
}

/// **Several arrays that cover a buffer end to end have it whole**, to read and to write, and their
/// results lie side by side in one allocation.
#[test]
fn a_buffer_in_two_arrays_end_to_end_fits() {
    let (d, p) = in_two_arrays(16, 8);
    assert_eq!(said(&d, &p), Ok(1));
    assert_eq!(check_moves(&d, &[&p]), Ok(()));
    // The order of the arguments says nothing.
    let (mut d, p) = in_two_arrays(0, 8);
    let args = &mut d.contracts[0].events[0].launches[0].args;
    let ArgData::Ptr { offset, .. } = &mut args[STORE as usize] else {
        panic!("a pointer")
    };
    offset.linear.constant = 16;
    assert_eq!(said(&d, &p), Ok(1));
}

/// **A run of arrays with a gap, or without one of them, does not have the buffer.**
#[test]
fn a_buffer_that_its_arrays_do_not_cover_is_refused() {
    // Two bytes between them, and two at the end.
    for (from, many) in [(18, 7), (16, 7)] {
        let (d, p) = in_two_arrays(from, many);
        assert_eq!(said(&d, &p), Err(ProgramMisfit::ReadNotTaken));
    }
    // The first one twice.
    let (d, p) = in_two_arrays(0, 8);
    assert_eq!(said(&d, &p), Err(ProgramMisfit::ReadNotTaken));
    // The second one lies in another buffer, as a part of another layer's pool would.
    let (mut d, mut p) = in_two_arrays(0, 4);
    d.contracts[0].events[0].launches[0].args[SECOND as usize] = ArgData::Ptr {
        buffer: BufferIx(X0),
        offset: plain(number(0)),
    };
    p.takes[5].donated = false;
    p.gives.pop();
    assert_eq!(said(&d, &p), Err(ProgramMisfit::ReadNotTaken));
    // The second one is missing: only the first half is taken and given.
    let (mut d, mut p) = in_two_arrays(16, 8);
    d.contracts[0].events[0].launches[0].args.pop();
    p.takes.pop();
    p.gives.pop();
    assert_eq!(said(&d, &p), Err(ProgramMisfit::ReadNotTaken));
}

/// **Two results of one buffer whose ranges meet are refused**: both would write there. Each comes
/// back in its own argument, so the first thing that it lies over is the other one's.
#[test]
fn two_results_whose_ranges_meet_are_refused() {
    let (d, p) = in_two_arrays(14, 9);
    assert_eq!(said(&d, &p), Err(ProgramMisfit::OverArgument));
}

/// [`in_two_arrays`] with a second unit behind the first: the same contract under a text of its
/// own, whose program has the kept buffer cut at byte `at`.
fn cut_again_at(at: i64) -> Result<usize, (usize, ProgramMisfit)> {
    const AGAIN: [u8; 32] = [9; 32];
    let (mut d, first) = in_two_arrays(16, 8);
    let (other, mut second) = in_two_arrays(at, 16 - at as u64 / 2);
    let mut contract = other.contracts[0].clone();
    contract.events[0].launches[0].digest = AGAIN.to_vec();
    d.contracts.push(contract);
    let mut unit = d.plans[0].units[0].clone();
    unit.contract = ContractIx(1);
    d.plans[0].units.push(unit);
    second.text_sha256 = AGAIN;
    second.takes[4].array.shape = vec![at as u64 / 2];
    second.gives[4].array.shape = vec![at as u64 / 2];
    check_plans(&d, &[&first, &second]).map_err(|at| (at.unit, at.why))
}

/// **Every program cuts a kept buffer at the same places.** Each of the two covers it, and one of
/// them would take for its first chip what the other left on the second.
#[test]
fn a_buffer_that_two_programs_cut_otherwise_is_refused() {
    assert_eq!(cut_again_at(16), Ok(2));
    for at in [12, 20] {
        assert_eq!(cut_again_at(at), Err((1, ProgramMisfit::OtherArray)));
    }
}

/// The plan of [`in_two_arrays`], whose kept buffer is a pool of pages, half of them on each chip.
/// Its last node is the attention over them: three operands that both chips have, what the pages
/// keep, and the same with this step's row behind it. A table that both chips have says which
/// page, of eight bytes. Both chips get the value.
fn with_dealt_pages(from: i64, first: u64, second: u64) -> (DeploymentData, ProgramWire) {
    pages_of(8, from, first, second)
}

/// The same with pages of `page` bytes.
fn pages_of(page: i64, from: i64, first: u64, second: u64) -> (DeploymentData, ProgramWire) {
    use OperandData::{Body, Input};
    let (mut d, mut p) = in_two_arrays(from, second);
    let table = ELEMENTS.len() as u64;
    let word = WordData {
        buffer: BufferIx(table),
        index: number(0),
        kind: WordKindData::I32,
    };
    // Each entry of the table names a page of the pool: `0 <= table[x]` and `table[x] <= last`.
    let last = 2 * ELEMENTS[STORE as usize] / page - 1;
    let entry = WordData {
        index: LinearData {
            terms: vec![(1, VarData::Dim(0))],
            ..number(0)
        },
        ..word.clone()
    };
    let fact = |least, sign| AssertData::AllHold {
        rank: 1,
        bounds: vec![number(1)],
        guards: vec![],
        conclusion: AffineData {
            linear: number(least),
            words: vec![(sign, entry.clone())],
        },
    };
    d.policy.ops.push(RegisteredSpec {
        id: "coral/mla-attend-latent".to_owned(),
        attributes: vec![],
    });
    let c = &mut d.contracts[0];
    let mut pages = port(STORE, None);
    pages.view = row(STORE, page / 2, false);
    pages.view.cells[0].offset.words.push((page, word));
    c.events[0].reads.push(pages.view.clone());
    c.events[0].int_pre.extend([fact(0, 1), fact(last, -1)]);
    c.inputs.push(pages);
    let kept = vec![Input(0), Input(0), Input(0), Input(4), extended(4, 2)];
    c.body.push(node(2, kept));
    c.outputs[0].source = Body(3);
    c.outputs[1].source = Body(3);
    c.events[0].launches[0].args.push(ArgData::Ptr {
        buffer: BufferIx(table),
        offset: plain(number(0)),
    });
    let frame = &mut d.plans[0].frame;
    frame.allocs.push(AllocData {
        device: 1,
        tiles: vec![number(16)],
    });
    frame.buffers.push(BufferData {
        alloc: table,
        first: 0,
        count: 1,
    });
    p.takes[4].array.shape = vec![first];
    p.gives[4].array.shape = vec![first];
    p.takes.push(takes(SECOND + 1, array(I32, 4, Whole)));
    (d, p)
}

/// **What an attention over latents reads of its pages, its last two operands, may lie dealt to the
/// chips**, where each chip has a run of one length, in the chips' order, and every chip has all
/// the rest.
#[test]
fn an_attention_over_dealt_pages_is_made_on_every_chip() {
    use OperandData::Input;
    type Change = fn(&mut ContractData, &mut ProgramWire);
    let (d, p) = with_dealt_pages(16, 8, 8);
    assert_eq!(said(&d, &p), Ok(1));
    assert_eq!(check_moves(&d, &[&p]), Ok(()));
    let wrong: [(&str, Change); 7] = [
        ("the two runs on each other's chips", |_, p| {
            for at in [4, 5] {
                *place_of(p, at) = OnChip(5 - at as u32);
                p.gives[at].array.place = OnChip(5 - at as u32);
            }
        }),
        ("the table on one chip alone", |_, p| {
            *place_of(p, 6) = OnChip(0);
        }),
        ("another operator takes a dealt buffer", |c, _| {
            c.body[3].op = 0;
        }),
        (
            "another operand of this one is dealt the same way",
            |c, _| {
                c.body[3].args[2] = Input(4);
            },
        ),
        ("a query that one chip alone has", |c, _| {
            c.body[3].args[0] = Input(2);
        }),
        ("a row behind the pages that one chip alone has", |c, _| {
            c.body[3].args[4] = extended(4, 0);
        }),
        ("a fourth operand before the pages", |c, _| {
            c.body[3].args.insert(0, Input(0));
        }),
    ];
    let mut others = vec![];
    for (what, change) in wrong {
        let (mut d, mut p) = with_dealt_pages(16, 8, 8);
        change(&mut d.contracts[0], &mut p);
        let said = said(&d, &p);
        if said != Err(ProgramMisfit::SeveralChips) {
            others.push((what, said));
        }
    }
    // Both runs on chip 0, which so has the value alone, and it comes out on chip 1 too.
    let (d, mut p) = with_dealt_pages(16, 8, 8);
    *place_of(&mut p, 5) = OnChip(0);
    p.gives[5].array.place = OnChip(0);
    assert_eq!(said(&d, &p), Err(ProgramMisfit::OtherChip));
    // The runs cover the pool, but one chip has more of it.
    let (d, p) = with_dealt_pages(8, 4, 12);
    let said = said(&d, &p);
    if said != Err(ProgramMisfit::SeveralChips) {
        others.push(("runs of two lengths", said));
    }
    assert!(others.is_empty(), "{others:?}");
}

/// **Each chip has whole pages.** The pool is cut in the same two halves each time. With one page
/// in it each chip has half of that page.
#[test]
fn a_page_on_two_chips_is_refused_by_its_own_name() {
    for page in [2, 4, 8, 16] {
        let (d, p) = pages_of(page, 16, 8, 8);
        assert_eq!(said(&d, &p), Ok(1), "pages of {page} bytes");
    }
    let (d, p) = pages_of(32, 16, 8, 8);
    assert_eq!(said(&d, &p), Err(ProgramMisfit::PageCut));
    // A buffer that no word cuts into pages is no pool: the table only says whether it is read.
    let (mut d, p) = with_dealt_pages(16, 8, 8);
    let c = &mut d.contracts[0];
    let reads = c.events[0].reads.last_mut().expect("the pages");
    for view in [&mut c.inputs[4].view, reads] {
        let mut word = view.cells[0].offset.words.pop().expect("the page");
        word.0 = 1;
        view.guards.push(AffineData {
            linear: number(0),
            words: vec![word],
        });
    }
    assert_eq!(said(&d, &p), Err(ProgramMisfit::SeveralChips));
}

/// The plan of [`with_dealt_pages`], pages of 8 bytes, of which the table names the first three.
/// The numbers read are `many` of two bytes each, from byte `from` of their page on.
fn read_in_a_page(from: i64, many: i64) -> Result<usize, ProgramMisfit> {
    let (mut d, p) = with_dealt_pages(16, 8, 8);
    let c = &mut d.contracts[0];
    let event = &mut c.events[0];
    let reads = event.reads.last_mut().expect("the pages");
    for view in [&mut c.inputs[4].view, reads] {
        view.cells[0].offset.linear.constant = from;
        view.bounds = vec![number(many)];
    }
    let Some(AssertData::AllHold { conclusion, .. }) = event.int_pre.last_mut() else {
        unreachable!("the fact on the last page")
    };
    conclusion.linear.constant = 2;
    said(&d, &p)
}

/// **What is read lies in the page that the word names.** Each part has two pages in all of these;
/// where a row begins inside its page and ends behind it, one of them lies on both chips.
#[test]
fn a_row_that_runs_out_of_its_page_is_refused() {
    for (from, many) in [(0, 4), (2, 3), (6, 1), (0, 1)] {
        assert_eq!(read_in_a_page(from, many), Ok(1), "{many} from {from}");
    }
    for (from, many) in [(4, 4), (0, 6), (6, 2), (8, 1)] {
        let cut = Err(ProgramMisfit::PageCut);
        assert_eq!(read_in_a_page(from, many), cut, "{many} from {from}");
    }
}

/// The plan of [`with_dealt_pages`] whose attention is the operator `id` over `args`.
fn attending(id: &str, args: Vec<OperandData>) -> Result<usize, ProgramMisfit> {
    let (mut d, p) = with_dealt_pages(16, 8, 8);
    d.policy.ops[2].id = id.to_owned();
    d.contracts[0].body[3].args = args;
    said(&d, &p)
}

/// **An operator has its own dealt operands, and no other.** Port 4 is the pool, port 0 lies on
/// both chips. An attention over entries has no line of its own, and so no dealt operand; nor has a
/// choice, whether chip 0 makes it for all or the chips' lists are joined.
#[test]
fn an_attention_has_its_own_dealt_operands() {
    let operands = |of: &[usize]| of.iter().map(|p| OperandData::Input(*p as _)).collect();
    let asked = |id: &str, of: &[usize]| attending(id, operands(of));
    let latent = "coral/mla-attend-latent";
    assert_eq!(asked(latent, &[0, 0, 0, 4, 4]), Ok(1));
    let wrong: [(&str, &str, &[usize]); 8] = [
        ("one of the two is not dealt", latent, &[0, 0, 0, 0, 4]),
        ("the weight is dealt", latent, &[0, 0, 4, 4, 4]),
        ("a query on one chip", latent, &[2, 0, 0, 4, 4]),
        ("one operand too many", latent, &[0, 0, 0, 4, 4, 0]),
        (
            "another attention",
            "coral/attend-blocks",
            &[0, 0, 0, 0, 0, 4, 4, 4],
        ),
        ("a search", "coral/block-choice-part", &[0, 0, 4, 4]),
        ("a choice by chip 0", "coral/routed-choice", &[0, 4]),
        ("a join of scores", "coral/choice-by-scores", &[4, 4]),
    ];
    for (what, id, of) in wrong {
        assert_eq!(asked(id, of), Err(ProgramMisfit::SeveralChips), "{what}");
    }
}

/// The plan of [`over_ranks`] with a choice over `args` by the operator `id` behind its nodes,
/// which is what both chips give as their first result.
fn both_give_a_choice(id: &str, args: Vec<OperandData>) -> Result<usize, ProgramMisfit> {
    let mut d = over_ranks();
    d.policy.ops.push(RegisteredSpec {
        id: id.to_owned(),
        attributes: vec![],
    });
    let c = &mut d.contracts[0];
    c.body.push(node(2, args));
    for o in [0, 1] {
        c.outputs[o].source = OperandData::Body(3);
    }
    said(&d, &of_ranks())
}

/// **Chip 0 may choose for all chips, by the operators that are named and by no other.** Node 0 is
/// made on chip 0 and node 1 on chip 1.
#[test]
fn a_choice_that_chip_0_makes_is_on_every_chip() {
    use OperandData::{Body, Input};
    let chooses = "coral/routed-choice";
    assert_eq!(both_give_a_choice(chooses, vec![Body(0)]), Ok(1));
    assert_eq!(both_give_a_choice(chooses, vec![Input(0), Body(0)]), Ok(1));
    let other = Err(ProgramMisfit::OtherChip);
    assert_eq!(
        both_give_a_choice(chooses, vec![Body(1)]),
        other,
        "chip 1's"
    );
    let both = vec![Body(0), Body(1)];
    let several = Err(ProgramMisfit::SeveralChips);
    assert_eq!(both_give_a_choice(chooses, both), several, "both chips'");
    for id in ["coral/block-choice", "coral/expert-choice", "coral/sample"] {
        assert_eq!(both_give_a_choice(id, vec![Body(0)]), other, "{id}");
    }
}

/// **A search is one choice over a list of scores from each chip: list `r` is made on chip `r`.**
#[test]
fn a_search_takes_a_list_of_scores_from_each_chip() {
    use OperandData::Body;
    let joins = "coral/choice-by-scores";
    assert_eq!(both_give_a_choice(joins, vec![Body(0), Body(1)]), Ok(1));
    let several = Err(ProgramMisfit::SeveralChips);
    let other = Err(ProgramMisfit::OtherChip);
    assert_eq!(
        both_give_a_choice(joins, vec![Body(1), Body(0)]),
        several,
        "exchanged"
    );
    assert_eq!(
        both_give_a_choice(joins, vec![Body(0)]),
        other,
        "one list of two"
    );
    assert_eq!(
        both_give_a_choice(joins, vec![Body(0), Body(0)]),
        other,
        "one list twice"
    );
    let list = "coral/block-scores";
    assert_eq!(
        both_give_a_choice(list, vec![Body(0), Body(1)]),
        several,
        "a list is no join"
    );
}

/// **A chip's list is made of its own copy of the index.** Chip 1's list here has chip 1's query
/// and the numbers that lie on chip 0, so no chip can make it, and no search is made of it.
#[test]
fn a_list_of_scores_over_another_chips_copy_is_refused() {
    use OperandData::{Body, Input};
    // Ports 2 and 3 are the arrays of chips 0 and 1; nodes 0 and 1 are made on them.
    let searched = |index: u64| {
        let mut d = over_ranks();
        for id in ["coral/block-scores", "coral/choice-by-scores"] {
            d.policy.ops.push(RegisteredSpec {
                id: id.to_owned(),
                attributes: vec![],
            });
        }
        let c = &mut d.contracts[0];
        c.body.push(node(2, vec![Body(0), Input(2)]));
        c.body.push(node(2, vec![Body(1), Input(index)]));
        c.body.push(node(3, vec![Body(3), Body(4)]));
        for o in [0, 1] {
            c.outputs[o].source = Body(5);
        }
        said(&d, &of_ranks())
    };
    assert_eq!(searched(3), Ok(1));
    assert_eq!(searched(2), Err(ProgramMisfit::SeveralChips));
}
