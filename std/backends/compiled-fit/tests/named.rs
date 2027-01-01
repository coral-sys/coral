//! **What the start says of a program whose unit copies more than its event names**, each fault by
//! its own reason beside the right one. The unit is a small sampling one: a table picks some of the
//! rows of an array, and the output is a copy of the picked rows.
use coral_backend_compiled_fit::named::check_copies_named;
use coral_backend_compiled_fit::ProgramMisfit;
use coral_graph_ir::data::{GraphData, PaddingSpecData};
use coral_plan_ir::data::{
    AffineData, AllocData, ArgData, BindingData, BufferData, CellData, ContractData,
    DeploymentData, DeviceData, DeviceKindData, EventData, FrameData, LaunchData, LinearData,
    OperandData, OutputData, PlanData, PolicyData, PortData, UnitData, VarData, ViewData, WordData,
};
use coral_plan_ir::ids::{BufferIx, ContractIx, ParamIx, StreamIx};
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire,
    ProgramTakesWire, ProgramWire,
};
use coral_spec::model::value::WordKindData;

const TEXT: [u8; 32] = [7; 32];

/// The buffers: the rows, the table that picks some, and where they go.
const FROM: u64 = 0;
const TABLE: u64 = 1;
const TO: u64 = 2;

/// The parameters: how many rows are live, and how many are picked.
const LIVE: usize = 0;
const PICKED: usize = 1;

/// The rows that the event reads and writes, and the numbers of 2 bytes in one.
const READ: i64 = 512;
const WRITTEN: i64 = 32;
const WIDE: i64 = 8;

fn sum(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn plain(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

fn param(constant: i64, p: usize) -> LinearData {
    sum(constant, vec![(1, VarData::Param(ParamIx(p as u64)))])
}

/// The row that the table picks for item 0, 1 and so on.
fn picked() -> WordData {
    WordData {
        buffer: BufferIx(TABLE),
        index: sum(16, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    }
}

/// So many rows of one member with [`WIDE`] numbers each, in `buffer`.
fn view(buffer: u64, rows: LinearData) -> ViewData {
    let offset = sum(0, vec![(2 * WIDE, VarData::Dim(0)), (2, VarData::Dim(2))]);
    let cell = CellData {
        buffer: BufferIx(buffer),
        offset: plain(offset),
        width: 2,
    };
    ViewData {
        rank: 3,
        bounds: vec![rows, sum(1, vec![]), sum(WIDE, vec![])],
        guards: vec![],
        cells: vec![cell.clone()],
        write_units: vec![cell],
        codec: 0,
        lane: sum(0, vec![]),
    }
}

/// The rows that the table picks: each is a word, and two guards hold it among the live ones.
fn port() -> ViewData {
    let word = |linear, k| AffineData {
        linear,
        words: vec![(k, picked())],
    };
    let mut v = view(FROM, param(0, PICKED));
    v.guards = vec![word(sum(0, vec![]), 1), word(param(-1, LIVE), -1)];
    v.cells[0].offset = word(sum(0, vec![(2, VarData::Dim(2))]), 2 * WIDE);
    v.write_units = vec![];
    v
}

/// The part of the table that picks: a word for each row that the output may have.
fn table() -> ViewData {
    let cell = CellData {
        buffer: BufferIx(TABLE),
        offset: plain(sum(4 * 16, vec![(4, VarData::Dim(0))])),
        width: 4,
    };
    ViewData {
        rank: 3,
        bounds: vec![sum(WRITTEN, vec![]), sum(1, vec![]), sum(1, vec![])],
        guards: vec![],
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: sum(0, vec![]),
    }
}

fn contract() -> ContractData {
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device: 1,
        digest: TEXT.to_vec(),
        grid: vec![],
        block: vec![],
        peer: None,
        args: [FROM, TABLE, TO]
            .map(|b| ArgData::Ptr {
                buffer: BufferIx(b),
                offset: plain(sum(0, vec![])),
            })
            .to_vec(),
        comm: None,
    };
    ContractData {
        events: vec![EventData {
            launches: vec![launch],
            preds: vec![],
            reads: vec![table(), view(FROM, sum(READ, vec![]))],
            writes: vec![view(TO, sum(WRITTEN, vec![]))],
            int_pre: vec![],
            int_post: vec![],
        }],
        items: plain(param(0, PICKED)),
        inputs: vec![PortData {
            view: port(),
            members: plain(sum(1, vec![])),
            zero: vec![],
            mirror: None,
            pin: None,
        }],
        body: vec![],
        outputs: vec![OutputData {
            view: view(TO, param(0, PICKED)),
            source: OperandData::Input(0),
            live: vec![],
            pin: None,
        }],
    }
}

/// The bytes of the three buffers.
const BYTES: [i64; 3] = [2 * WIDE * READ, 4 * ENTRIES, 2 * WIDE * WRITTEN];

/// The table's entries: some that nobody asks here, and one for each row that is written.
const ENTRIES: i64 = 16 + WRITTEN;

/// The program: it takes the rows and the table, and gives the rows that go out.
fn program() -> ProgramWire {
    let array = |element, shape: &[i64]| ProgramArrayWire {
        element,
        shape: shape.iter().map(|n| *n as u64).collect(),
        place: ProgramPlaceWire::OnChip(0),
    };
    let takes = |slot, array| ProgramTakesWire {
        slot,
        array,
        donated: false,
    };
    ProgramWire {
        text_sha256: TEXT,
        mesh: 2,
        takes: vec![
            takes(FROM as u32, array(ElementWire::U16, &[READ, WIDE])),
            takes(TABLE as u32, array(ElementWire::I32, &[ENTRIES])),
        ],
        gives: vec![ProgramGivesWire {
            into: ProgramResultWire::Fresh(TO as u32),
            array: array(ElementWire::U16, &[WRITTEN, WIDE]),
        }],
    }
}

fn deployment() -> DeploymentData {
    let own = |(at, bytes): (usize, i64)| {
        let alloc = AllocData {
            device: 1,
            tiles: vec![sum(bytes, vec![])],
        };
        let buffer = BufferData {
            alloc: at as u64,
            first: 0,
            count: 1,
        };
        (alloc, buffer)
    };
    let (allocs, buffers) = BYTES.into_iter().enumerate().map(own).unzip();
    let device = |kind| DeviceData {
        node: 0,
        kind,
        ordinal: 0,
    };
    let backend = "chips".to_owned();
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
            device(DeviceKindData::Device { backend }),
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
        contracts: vec![contract()],
        plans: vec![PlanData {
            units: vec![UnitData {
                contract: ContractIx(0),
                binding: BindingData {
                    body_nodes: vec![],
                    item_group: plain(sum(0, vec![])),
                    item_index: plain(sum(0, vec![])),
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
                params: vec![(1, READ), (0, WRITTEN)],
                allocs,
                buffers,
            },
            captured: None,
            hints: vec![],
        }],
    }
}

/// What the start says once the plan has this one change.
fn with(change: impl FnOnce(&mut DeploymentData)) -> Result<(), ProgramMisfit> {
    let mut d = deployment();
    change(&mut d);
    said(&d, &program())
}

fn said(d: &DeploymentData, program: &ProgramWire) -> Result<(), ProgramMisfit> {
    check_copies_named(d, &[program]).map_err(|at| {
        assert_eq!((at.plan, at.unit), (0, 0));
        at.why
    })
}

fn event(d: &mut DeploymentData) -> &mut EventData {
    &mut d.contracts[0].events[0]
}

fn from(d: &mut DeploymentData) -> &mut ViewData {
    &mut d.contracts[0].inputs[0].view
}

fn to(d: &mut DeploymentData) -> &mut ViewData {
    &mut d.contracts[0].outputs[0].view
}

#[test]
fn picked_rows_among_those_that_the_event_reads_are_right() {
    assert_eq!(with(|_| ()), Ok(()));
    // The plan may serve fewer rows than the program takes.
    assert_eq!(with(|d| d.plans[0].frame.params[LIVE].1 = 100), Ok(()));
}

/// **One row more than the event reads**: the first by the plan, the second by the event.
#[test]
fn a_row_past_the_read_is_refused() {
    let past = |limit, rows| {
        let limit = Some(limit);
        Err(ProgramMisfit::CopyPastRead { limit, rows })
    };
    let said = with(|d| d.plans[0].frame.params[LIVE].1 = READ + 1);
    assert_eq!(said, past(READ + 1, READ));
    let said = with(|d| event(d).reads[1].bounds[0].constant = READ - 1);
    assert_eq!(said, past(READ, READ - 1));
}

/// **Without a guard the table may pick any row**, above the live ones or below the first.
#[test]
fn a_picked_row_without_a_guard_is_refused() {
    for guard in [0, 1] {
        let said = with(|d| drop(from(d).guards.remove(guard)));
        assert_eq!(said, Err(ProgramMisfit::CopyRowUnguarded), "guard {guard}");
    }
    // Guards of another word say nothing of this one.
    let said = with(|d| from(d).guards[1].words[0].1.index.constant += 1);
    assert_eq!(said, Err(ProgramMisfit::CopyRowUnguarded));
}

/// **Another buffer of the same shape**, and the same buffer in other rows.
#[test]
fn a_read_of_other_bytes_is_refused() {
    let said = with(|d| event(d).reads[1].cells[0].buffer = BufferIx(TO));
    assert_eq!(said, Err(ProgramMisfit::CopyOtherBuffer));
    let other = Err(ProgramMisfit::CopyOtherCell);
    // The row's factor, on either side; where the rows begin; how wide a number is.
    let said = with(|d| event(d).reads[1].cells[0].offset.linear.terms[0].0 += 2);
    assert_eq!(said, other);
    let said = with(|d| from(d).cells[0].offset.words[0].0 += 2);
    assert_eq!(said, other);
    let said = with(|d| from(d).cells[0].offset.linear.constant = 2);
    assert_eq!(said, other);
    assert_eq!(with(|d| from(d).cells[0].width = 4), other);
    assert_eq!(with(|d| from(d).codec = 1), other);
    let said = with(|d| from(d).bounds[2].constant += 1);
    assert_eq!(said, Err(ProgramMisfit::CopyOtherLengths));
}

/// **An event that does not read the table that picks**, or not all of its entries: a program could
/// have copied other rows than those of its record.
#[test]
fn a_table_that_the_event_does_not_read_is_refused() {
    let unread = Err(ProgramMisfit::CopyWordUnread);
    assert_eq!(with(|d| drop(event(d).reads.remove(0))), unread);
    // Another table of the same form; entries that begin elsewhere; one entry too few; entries of
    // another width.
    let said = with(|d| event(d).reads[0].cells[0].buffer = BufferIx(TO));
    assert_eq!(said, unread);
    let said = with(|d| event(d).reads[0].cells[0].offset.linear.constant += 4);
    assert_eq!(said, unread);
    let said = with(|d| event(d).reads[0].bounds[0].constant -= 1);
    assert_eq!(said, unread);
    assert_eq!(with(|d| event(d).reads[0].cells[0].width = 8), unread);
    // A word that nobody reads and that says which rows the output has.
    let hidden = |d: &mut DeploymentData| {
        let mut word = picked();
        word.buffer = BufferIx(TO);
        let guard = AffineData {
            linear: sum(0, vec![]),
            words: vec![(1, word)],
        };
        // The event writes that view as it stands, so that the word alone is at fault.
        to(d).guards.push(guard.clone());
        let bounds = to(d).bounds.clone();
        let write = &mut event(d).writes[0];
        write.bounds = bounds;
        write.guards.push(guard);
    };
    assert_eq!(with(hidden), unread);
}

/// How much is copied is no matter of a word of memory.
#[test]
fn a_count_that_memory_says_is_refused() {
    let counted = Err(ProgramMisfit::CopyCountedByWord);
    let words = || vec![(1, picked())];
    let said = with(|d| d.contracts[0].inputs[0].members.words = words());
    assert_eq!(said, counted);
    assert_eq!(with(|d| d.contracts[0].items.words = words()), counted);
    let said = with(|d| {
        let zero = &mut d.contracts[0].inputs[0].zero;
        zero.push(plain(sum(0, vec![])));
    });
    assert_eq!(said, counted);
}

/// The other end: what the output has beside or past what the event writes.
#[test]
fn an_output_past_the_write_is_refused() {
    let (limit, rows) = (Some(WRITTEN + 1), WRITTEN);
    let said = with(|d| d.plans[0].frame.params[PICKED].1 = WRITTEN + 1);
    assert_eq!(said, Err(ProgramMisfit::CopyPastWrite { limit, rows }));
    let other = Err(ProgramMisfit::CopyOtherWrite);
    let said = with(|d| event(d).writes[0].write_units[0].buffer = BufferIx(FROM));
    assert_eq!(said, other);
    let said = with(|d| to(d).cells[0].offset.linear.terms[0].0 += 2);
    assert_eq!(said, other);
    assert_eq!(with(|d| to(d).bounds[2].constant += 1), other);
}

/// A launch with a program's text has to run it: a copy to the host with that text runs none.
#[test]
fn a_text_that_is_not_run_is_refused() {
    let said = with(|d| event(d).launches[0].peer = Some(0));
    assert_eq!(said, Err(ProgramMisfit::TextNotRun));
    // Another text is no program of the start's: nothing is asked of it here.
    let said = with(|d| {
        event(d).launches[0].digest = vec![8; 32];
        from(d).guards.clear();
    });
    assert_eq!(said, Ok(()));
}

/// Turns the unit into a store: its port is the first rows of what the event reads, and its output
/// a view with a guard on the table, which the event writes as it stands.
fn store(d: &mut DeploymentData) {
    let mut rows = view(FROM, param(0, PICKED));
    rows.write_units = vec![];
    *from(d) = rows;
    let mut out = view(TO, param(0, PICKED));
    out.guards = vec![AffineData {
        linear: sum(0, vec![]),
        words: vec![(1, picked())],
    }];
    event(d).writes = vec![out.clone()];
    *to(d) = out;
}

/// What the start says of a store with this one change.
fn stored(change: impl FnOnce(&mut DeploymentData)) -> Result<(), ProgramMisfit> {
    with(|d| {
        store(d);
        change(d);
    })
}

/// **A store of its own copies plain rows into a write with guards**, and is taken.
#[test]
fn a_store_that_is_a_program_of_its_own_is_right() {
    assert_eq!(stored(|_| ()), Ok(()));
}

/// **A plain port with other rows than the event reads.**
#[test]
fn a_plain_port_past_the_read_is_refused() {
    let (limit, rows) = (Some(WRITTEN), WRITTEN - 1);
    let said = stored(|d| event(d).reads[1].bounds[0].constant = WRITTEN - 1);
    assert_eq!(said, Err(ProgramMisfit::CopyPastRead { limit, rows }));
    let other = Err(ProgramMisfit::CopyOtherCell);
    let said = stored(|d| from(d).cells[0].offset.linear.constant = 2 * WIDE);
    assert_eq!(said, other, "it begins a row later");
    let said = stored(|d| from(d).cells[0].offset.linear.terms[0].0 *= 2);
    assert_eq!(said, other, "every other row");
    let said = stored(|d| event(d).reads[1].cells[0].buffer = BufferIx(TO));
    assert_eq!(said, Err(ProgramMisfit::CopyOtherBuffer));
}

/// **An output that is no write as it stands**: one guard less on either side, or another cell.
#[test]
fn a_guarded_output_that_is_no_write_is_refused() {
    let other = Err(ProgramMisfit::CopyOtherWrite);
    assert_eq!(stored(|d| event(d).writes[0].guards.clear()), other);
    assert_eq!(stored(|d| to(d).guards.clear()), other);
    let said = stored(|d| to(d).cells[0].offset.linear.constant = 2);
    assert_eq!(said, other);
    let said = stored(|d| drop(event(d).reads.remove(0)));
    assert_eq!(said, Err(ProgramMisfit::CopyWordUnread));
}

/// **An event that writes over the table of its own guard**: what it wrote by the old words need
/// not be what the output's view names by the new ones. Once the program gives the table back in
/// place, and once the table lies in the memory of the result.
#[test]
fn a_store_that_writes_over_its_table_is_refused() {
    let written = Err(ProgramMisfit::CopyWordWritten);
    let mut d = deployment();
    store(&mut d);
    let mut over = table();
    over.write_units = std::mem::take(&mut over.cells);
    event(&mut d).writes.push(over);
    let mut p = program();
    p.takes[1].donated = true;
    p.gives.push(ProgramGivesWire {
        into: ProgramResultWire::InPlace(1),
        array: p.takes[1].array.clone(),
    });
    assert_eq!(said(&d, &p), written);
    let beside = |d: &mut DeploymentData| {
        let buffers = &mut d.plans[0].frame.buffers;
        buffers[TABLE as usize].alloc = buffers[TO as usize].alloc;
    };
    assert_eq!(stored(beside), written);
}
