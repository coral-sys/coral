//! The host read on a small plan: a kernel writes tokens on the GPU, a readback copies the whole
//! buffer into one of the reading host thread, and a host unit reads it there. The plan has places
//! for four tokens of eight bytes, and a record has one to four live ones, which is what the plan's
//! exit states. Beside it a plan that only copies, whose blocks stay with the host unread. What
//! passes, each refusal with its cause, and the cost.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_devices::host_reads::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;

/// The device rows: the submitting host thread, the GPU, and the reading host thread.
const SUBMIT: u64 = 0;
const GPU: u64 = 1;
const READER: u64 = 2;
/// The buffers: the tokens on the GPU, their copy in the reader's memory, another buffer there, and
/// a staging slot.
const TOKEN: u64 = 0;
const OUTBOX: u64 = 1;
const OTHER: u64 = 2;
const STAGING: u64 = 3;
/// The units of the plan, in order.
const COPY: usize = 1;
const READ: usize = 2;
/// The bytes of a buffer: four tokens.
const BYTES: i64 = 32;

fn lin(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn aff(constant: i64) -> AffineData {
    AffineData {
        linear: lin(constant),
        words: vec![],
    }
}

/// `width` bytes at `width` times the first coordinate.
fn cell(buffer: u64, width: u64) -> CellData {
    let linear = LinearData {
        constant: 0,
        terms: vec![(width as i64, VarData::Dim(0))],
        stride_terms: vec![],
    };
    CellData {
        buffer: BufferIx(buffer),
        offset: AffineData {
            linear,
            words: vec![],
        },
        width,
    }
}

/// The live tokens of `buffer`: as many as parameter 0 says.
fn view(buffer: u64) -> ViewData {
    let live = LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(0)))],
        stride_terms: vec![],
    };
    ViewData {
        rank: 3,
        bounds: vec![live, lin(1), lin(1)],
        guards: vec![],
        cells: vec![cell(buffer, 8)],
        write_units: vec![],
        codec: 0,
        lane: lin(0),
    }
}

/// The first `bytes` bytes of `buffer`, word by word, stored there when `written`.
fn block(buffer: u64, bytes: i64, written: bool) -> ViewData {
    ViewData {
        rank: 1,
        bounds: vec![lin(bytes / 4)],
        guards: vec![],
        cells: vec![cell(buffer, 4)],
        write_units: if written {
            vec![cell(buffer, 4)]
        } else {
            vec![]
        },
        codec: 0,
        lane: lin(0),
    }
}

/// One launch on `device` that reads and writes the whole of the named buffers.
fn contract(device: u64, peer: Option<u64>, reads: &[u64], writes: &[u64]) -> ContractData {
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
    let event = EventData {
        launches: vec![launch],
        preds: vec![],
        reads: reads.iter().map(|b| block(*b, BYTES, false)).collect(),
        writes: writes.iter().map(|b| block(*b, BYTES, true)).collect(),
        int_pre: vec![],
        int_post: vec![],
    };
    ContractData {
        events: vec![event],
        items: aff(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn stores(buffer: u64) -> AssertData {
    let node = NodeIdData {
        base: NodeIx(0),
        sub: 0,
    };
    let target = TargetData {
        node,
        group: aff(0),
        index: aff(0),
        element: aff(0),
        pin: None,
    };
    AssertData::Stores {
        view: view(buffer),
        target,
    }
}

/// Unit `u`, which runs contract `u` on stream `stream` after the units `waits`.
fn unit(contract: u64, stream: u64, waits: Vec<u64>) -> UnitData {
    let binding = BindingData {
        body_nodes: vec![],
        item_group: aff(0),
        item_index: aff(0),
        inputs: vec![],
        outputs: vec![],
    };
    UnitData {
        contract: ContractIx(contract),
        binding,
        stream: StreamIx(stream),
        waits: waits.into_iter().map(UnitIx).collect(),
        int_srcs: vec![],
    }
}

fn plan() -> PlanData {
    let alloc = |device, tiles| AllocData {
        device,
        tiles: (0..tiles).map(|_| lin(BYTES)).collect(),
    };
    let buffer = |alloc, first| BufferData {
        alloc,
        first,
        count: 1,
    };
    PlanData {
        units: vec![unit(0, 0, vec![]), unit(1, 0, vec![]), unit(2, 1, vec![1])],
        streams: 2,
        entry: vec![],
        exit: vec![stores(TOKEN), stores(OUTBOX)],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![(1, 4)],
            allocs: vec![alloc(GPU, 1), alloc(READER, 2), alloc(SUBMIT, 1)],
            buffers: vec![buffer(0, 0), buffer(1, 0), buffer(1, 1), buffer(2, 0)],
        },
        captured: None,
        hints: vec![],
    }
}

/// `n` equal plans: a kernel, its readback and the host's read.
fn deployment(n: usize) -> DeploymentData {
    let device = |kind, ordinal| DeviceData {
        node: 0,
        kind,
        ordinal,
    };
    let graph = GraphData {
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
        reference_graph: graph,
        cert: vec![],
        contracts: vec![
            // The kernel makes the token: it computes a node.
            ContractData {
                body: vec![BodyNodeData {
                    op: 0,
                    args: vec![],
                    len: aff(1),
                }],
                ..contract(GPU, None, &[], &[TOKEN])
            },
            contract(GPU, Some(READER), &[TOKEN], &[OUTBOX]),
            contract(READER, None, &[OUTBOX], &[]),
        ],
        plans: (0..n).map(|_| plan()).collect(),
    }
}

fn with(edit: impl FnOnce(&mut DeploymentData)) -> Result<(), Refusal> {
    let mut d = deployment(2);
    edit(&mut d);
    check_host_reads(&d, &[false; 2], &mut 0)
}

/// The first plan states nothing, and is said to only propose if `mute`; the second hands its token
/// over, so the reader's row is a reading one.
fn no_fact(mute: bool, edit: impl FnOnce(&mut DeploymentData)) -> Result<(), Refusal> {
    let mut d = deployment(2);
    d.plans[0].exit.clear();
    edit(&mut d);
    check_host_reads(&d, &[mute, false], &mut 0)
}

/// A refusal at plan `plan`, at `unit` if it has one, for exit fact or unit `value`.
fn failed(cause: &'static str, plan: u64, unit: Option<u64>, value: i64) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(plan),
        unit: unit.map(UnitIx),
        ..Site::none()
    };
    Err(Refusal::Failed {
        rule: Rule::Devices,
        cause,
        site,
        values: vec![value],
    })
}

#[test]
fn a_plan_whose_token_is_read_back_passes() {
    assert_eq!(with(|_| {}), Ok(()));
    // The read on the readback's own stream, with no wait listed.
    let same_stream = |d: &mut DeploymentData| d.plans[0].units[READ] = unit(2, 0, vec![]);
    assert_eq!(with(same_stream), Ok(()));
    // Work on the submitting host thread is not the reader's: a host unit that fills a staging
    // slot.
    let fill = |d: &mut DeploymentData| {
        d.contracts.push(contract(SUBMIT, None, &[], &[STAGING]));
        d.plans[0].units.push(unit(3, 0, vec![]));
    };
    assert_eq!(with(fill), Ok(()));
    // A plan that states nothing on host memory has nothing to read (a prompt step that emits no
    // token).
    let quiet = |d: &mut DeploymentData| {
        for p in &mut d.plans {
            p.exit.truncate(1);
        }
        d.contracts.truncate(1);
        d.plans.iter_mut().for_each(|p| p.units.truncate(1));
    };
    assert_eq!(with(quiet), Ok(()));
}

#[test]
fn a_fact_that_no_read_holds_is_refused() {
    let no_read = || failed(NO_READ, 0, None, 1);
    assert_eq!(with(|d| d.plans[0].units.truncate(READ)), no_read());
    let read = |edit: fn(&mut ContractData)| with(|d| edit(&mut d.contracts[READ]));
    // It reads another buffer or two views; it reads no plain block of constant length: the live
    // tokens alone, a block with a guard, one that a parameter measures, one with gaps, one it also
    // stores.
    assert_eq!(
        read(|k| k.events[0].reads = vec![block(OTHER, BYTES, false)]),
        no_read()
    );
    assert_eq!(
        read(|k| k.events[0].reads.push(block(OTHER, BYTES, false))),
        no_read()
    );
    assert_eq!(read(|k| k.events[0].reads = vec![view(OUTBOX)]), no_read());
    assert_eq!(
        read(|k| k.events[0].reads[0].guards.push(aff(0))),
        no_read()
    );
    assert_eq!(
        read(|k| k.events[0].reads[0].bounds = vec![view(OUTBOX).bounds.remove(0)]),
        no_read()
    );
    assert_eq!(read(|k| k.events[0].reads[0].cells[0].width = 2), no_read());
    assert_eq!(
        read(|k| k.events[0].reads = vec![block(OUTBOX, BYTES, true)]),
        no_read()
    );
    // Its contract takes an input, computes a value or gives an output.
    let port = || PortData {
        view: view(OUTBOX),
        members: aff(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let output = || OutputData {
        view: view(OUTBOX),
        source: OperandData::Input(0),
        live: vec![],
        pin: None,
    };
    assert_eq!(with(|d| d.contracts[READ].inputs.push(port())), no_read());
    assert_eq!(
        read(|k| k.body.push(BodyNodeData {
            op: 0,
            args: vec![],
            len: aff(1)
        })),
        no_read()
    );
    assert_eq!(
        with(|d| d.contracts[READ].outputs.push(output())),
        no_read()
    );
    // It stores something; it is a copy; it runs on the submitting host.
    assert_eq!(
        read(|k| k.events[0].writes.push(block(OTHER, BYTES, true))),
        no_read()
    );
    assert_eq!(
        read(|k| k.events[0].launches[0].peer = Some(GPU)),
        no_read()
    );
    assert_eq!(read(|k| k.events[0].launches[0].device = SUBMIT), no_read());
    // Its event states a fact at its end; its call takes an argument, a grid, a block or a
    // communicator.
    assert_eq!(
        read(|k| k.events[0].int_post.push(stores(OUTBOX))),
        no_read()
    );
    assert_eq!(
        read(|k| k.events[0].launches[0].args.push(ArgData::Ptr {
            buffer: BufferIx(OUTBOX),
            offset: aff(0)
        })),
        no_read()
    );
    assert_eq!(
        read(|k| k.events[0].launches[0].grid.push(aff(1))),
        no_read()
    );
    assert_eq!(
        read(|k| k.events[0].launches[0].block.push(aff(1))),
        no_read()
    );
    assert_eq!(read(|k| k.events[0].launches[0].comm = Some(0)), no_read());
}

/// Two plans that only copy: from two places of the GPU's to two of the reading host's, and no host
/// unit. Each states what it left there.
fn left(edit: impl FnOnce(&mut DeploymentData)) -> Result<(), Refusal> {
    let mut d = deployment(2);
    d.contracts = vec![
        contract(GPU, Some(READER), &[TOKEN], &[OUTBOX]),
        contract(GPU, Some(READER), &[TOKEN], &[OTHER]),
    ];
    for p in &mut d.plans {
        p.units = vec![unit(0, 0, vec![]), unit(1, 0, vec![])];
        p.exit = vec![stores(TOKEN), stores(OUTBOX), stores(OTHER)];
    }
    edit(&mut d);
    check_host_reads(&d, &[false; 2], &mut 0)
}

/// **What one copy alone brought to the host needs no read**, and only that.
#[test]
fn a_block_that_one_copy_left_needs_no_read() {
    assert_eq!(left(|_| {}), Ok(()));
    let no_read = |x| failed(NO_READ, 0, None, x);
    let first = |edit: fn(&mut ContractData)| left(|d| edit(&mut d.contracts[0]));
    // The copy is not there; the copy of the second block brings the first one once more.
    assert_eq!(left(|d| drop(d.plans[0].units.remove(0))), no_read(1));
    assert_eq!(
        left(|d| d.contracts[1].events[0].writes = vec![block(OUTBOX, BYTES, true)]),
        no_read(1)
    );
    // Another unit reads the block: a copy back in the same plan, or a kernel.
    assert_eq!(
        left(|d| d.contracts[1].events[0].reads = vec![block(OUTBOX, BYTES, false)]),
        no_read(1)
    );
    // A kernel wrote it, the host's own code, or a copy between two devices.
    assert_eq!(first(|k| k.events[0].launches[0].peer = None), no_read(1));
    assert_eq!(
        first(|k| (k.events[0].launches[0].device, k.events[0].launches[0].peer) = (SUBMIT, None)),
        no_read(1)
    );
    assert_eq!(
        first(|k| k.events[0].launches[0].device = SUBMIT),
        no_read(1)
    );
    assert_eq!(
        first(|k| k.events[0].launches[0].peer = Some(GPU)),
        no_read(1)
    );
    // It brought less than the fact speaks of, or two blocks.
    assert_eq!(
        first(|k| k.events[0].writes = vec![block(OUTBOX, 24, true)]),
        no_read(1)
    );
    assert_eq!(
        first(|k| k.events[0].writes.push(block(STAGING, BYTES, true))),
        no_read(1)
    );
    // The plan computes something: what a step makes is read.
    assert_eq!(
        left(|d| d.contracts[1].body.push(BodyNodeData {
            op: 0,
            args: vec![],
            len: aff(1)
        })),
        no_read(1)
    );
}

/// **What a copy left on a row takes the row from nobody**: another host thread works there, as the
/// one that fills the steps' slots does. Where the host reads one such block the row is the
/// reader's, and that work is refused.
#[test]
fn work_beside_a_block_that_a_copy_left_is_taken() {
    let beside = |read: bool| {
        left(|d| {
            d.contracts.push(contract(READER, None, &[], &[STAGING]));
            d.contracts.push(contract(READER, None, &[OUTBOX], &[]));
            // The second plan works on the row; it keeps the first copy alone, and `read`s it.
            d.plans[1].units = vec![unit(0, 0, vec![]), unit(2, 1, vec![])];
            d.plans[1].exit.truncate(1);
            if read {
                d.plans[1].units =
                    vec![unit(0, 0, vec![]), unit(3, 1, vec![0]), unit(2, 1, vec![])];
                d.plans[1].exit = vec![stores(TOKEN), stores(OUTBOX)];
            }
        })
    };
    assert_eq!(beside(false), Ok(()));
    assert_eq!(beside(true), failed(OTHER_WORK, 1, Some(2), 2));
}

/// The live tokens stick out of the block that the host reads: at four of them, and past the plan's
/// places.
#[test]
fn a_fact_that_sticks_out_of_the_block_is_refused() {
    // The copy and the read agree on three places.
    let short = |d: &mut DeploymentData| {
        d.contracts[COPY].events[0].writes = vec![block(OUTBOX, 24, true)];
        d.contracts[READ].events[0].reads = vec![block(OUTBOX, 24, false)];
    };
    assert_eq!(with(short), failed(NO_READ, 0, None, 1));
    let three_live = |d: &mut DeploymentData| {
        short(d);
        d.plans
            .iter_mut()
            .for_each(|p| p.frame.params = vec![(1, 3)]);
    };
    assert_eq!(with(three_live), Ok(()));
    assert_eq!(
        with(|d| d.plans[0].frame.params = vec![(1, 5)]),
        failed(NO_READ, 0, None, 1)
    );
}

/// The host is given all that the copy wrote, so its read must be of exactly that, though the live
/// tokens lie in less.
#[test]
fn a_read_of_another_block_than_the_copy_wrote_is_refused() {
    let not_copied = || failed(NOT_COPIED, 0, Some(READ as u64), 1);
    // At most two live tokens, so that every block below holds them.
    let two_live = |edit: fn(&mut DeploymentData)| {
        with(|d| {
            d.plans
                .iter_mut()
                .for_each(|p| p.frame.params = vec![(1, 2)]);
            edit(d);
        })
    };
    assert_eq!(two_live(|_| {}), Ok(()));
    // The read is of less than the copy wrote, or of more; the copy writes less.
    assert_eq!(
        two_live(|d| d.contracts[READ].events[0].reads = vec![block(OUTBOX, 16, false)]),
        not_copied()
    );
    assert_eq!(
        two_live(|d| d.contracts[READ].events[0].reads = vec![block(OUTBOX, 40, false)]),
        not_copied()
    );
    assert_eq!(
        two_live(|d| d.contracts[COPY].events[0].writes = vec![block(OUTBOX, 24, true)]),
        not_copied()
    );
    // The unit that wrote the block last is no copy between devices, or nobody wrote it.
    assert_eq!(
        two_live(|d| d.contracts[COPY].events[0].launches[0].peer = None),
        not_copied()
    );
    assert_eq!(
        two_live(|d| d.contracts[COPY].events[0].writes = vec![block(OTHER, BYTES, true)]),
        not_copied()
    );
    // Two copies into the block before the read, each before it: the last one counts.
    let twice = |bytes: i64| {
        with(|d| {
            d.plans
                .iter_mut()
                .for_each(|p| p.frame.params = vec![(1, 2)]);
            let mut second = contract(GPU, Some(READER), &[TOKEN], &[]);
            second.events[0].writes = vec![block(OUTBOX, bytes, true)];
            d.contracts.push(second);
            d.plans[0].units.insert(READ, unit(3, 0, vec![]));
            d.plans[0].units[READ + 1].waits = vec![UnitIx(1), UnitIx(2)];
        })
    };
    assert_eq!(twice(BYTES), Ok(()));
    assert_eq!(twice(16), failed(NOT_COPIED, 0, Some(READ as u64 + 1), 1));
}

/// A unit that stores into the block, beside the live tokens, must come before the read too.
#[test]
fn a_write_beside_the_live_tokens_with_no_edge_is_refused() {
    let beside = |waits: Vec<UnitIx>| {
        with(|d| {
            d.plans
                .iter_mut()
                .for_each(|p| p.frame.params = vec![(1, 2)]);
            let mut k = contract(SUBMIT, None, &[], &[]);
            let mut last = block(OUTBOX, 8, true);
            last.cells[0].offset.linear.constant = 24;
            last.write_units[0].offset.linear.constant = 24;
            k.events[0].writes = vec![last];
            d.contracts.push(k);
            // On a stream of its own, before the copy.
            d.plans[0].units.insert(0, unit(3, 2, vec![]));
            d.plans[0].units[READ + 1].waits = waits;
        })
    };
    assert_eq!(beside(vec![UnitIx(2)]), failed(NOT_ORDERED, 0, Some(0), 1));
    assert_eq!(beside(vec![UnitIx(0), UnitIx(2)]), Ok(()));
}

#[test]
fn a_read_with_no_edge_from_a_writer_is_refused() {
    let unordered = |u: usize| failed(NOT_ORDERED, 0, Some(u as u64), 1);
    assert_eq!(
        with(|d| d.plans[0].units[READ].waits.clear()),
        unordered(COPY)
    );
    // It waits for the kernel and not for the copy.
    assert_eq!(
        with(|d| d.plans[0].units[READ].waits = vec![UnitIx(0)]),
        unordered(COPY)
    );
    // The next readback into the same buffer, in the same record, comes after the read.
    let again = |d: &mut DeploymentData| d.plans[0].units.push(unit(1, 0, vec![2]));
    assert_eq!(with(again), unordered(3));
}

#[test]
fn other_work_on_the_reading_thread_is_refused() {
    // In the first plan, and in the second, though that plan states nothing on host memory.
    let work = |q: usize| {
        with(|d| {
            d.contracts.push(contract(READER, None, &[], &[OTHER]));
            if q == 1 {
                d.plans[1].exit.truncate(1);
                d.plans[1].units.truncate(READ);
            }
            d.plans[q].units.push(unit(3, 1, vec![]));
        })
    };
    assert_eq!(work(0), failed(OTHER_WORK, 0, Some(3), 3));
    assert_eq!(work(1), failed(OTHER_WORK, 1, Some(2), 2));
    // A read of the reader's memory that is no exit fact.
    let stray = |d: &mut DeploymentData| {
        d.contracts.push(contract(READER, None, &[OTHER], &[]));
        d.plans[0].units.push(unit(3, 1, vec![]));
    };
    assert_eq!(with(stray), failed(OTHER_WORK, 0, Some(3), 3));
}

#[test]
fn a_fact_that_is_not_plain_on_one_host_row_is_refused() {
    let fact = |edit: fn(&mut ViewData)| {
        with(|d| {
            if let AssertData::Stores { view, .. } = &mut d.plans[1].exit[1] {
                edit(view);
            }
        })
    };
    assert_eq!(
        fact(|v| v.cells[0].buffer = BufferIx(9)),
        failed(UNKNOWN_BUFFER, 1, None, 1)
    );
    // Half on the reader's row and half on the GPU, in either order, or on two host threads.
    assert_eq!(
        fact(|v| v.cells.push(cell(TOKEN, 8))),
        failed(TWO_ROWS, 1, None, 1)
    );
    assert_eq!(
        fact(|v| v.cells.insert(0, cell(TOKEN, 8))),
        failed(TWO_ROWS, 1, None, 1)
    );
    assert_eq!(
        fact(|v| v.cells.push(cell(STAGING, 8))),
        failed(TWO_ROWS, 1, None, 1)
    );
    assert_eq!(
        fact(|v| v.guards.push(aff(0))),
        failed(NOT_PLAIN_FACT, 1, None, 1)
    );
    fn word() -> WordData {
        WordData {
            buffer: BufferIx(OTHER),
            index: lin(0),
            kind: WordKindData::U32,
        }
    }
    assert_eq!(
        fact(|v| v.cells[0].offset.words.push((1, word()))),
        failed(NOT_PLAIN_FACT, 1, None, 1)
    );
    // An index word of a write unit counts too: the core lists it among the bytes the view reads.
    let unit = |v: &mut ViewData| {
        v.write_units.push(cell(OUTBOX, 8));
        v.write_units[0].offset.words.push((1, word()));
    };
    assert_eq!(fact(unit), failed(NOT_PLAIN_FACT, 1, None, 1));
}

/// The host's read of a block that no fact names: taken in a plan that only proposes, and refused
/// in any other as other work on the reader's row (`OTHER_WORK`).
#[test]
fn a_read_that_no_fact_names_is_of_a_plan_that_only_proposes() {
    assert_eq!(no_fact(true, |_| ()), Ok(()));
    let other = |unit: u64| failed(OTHER_WORK, 0, Some(unit), unit as i64);
    let read = READ as u64;
    assert_eq!(no_fact(false, |_| ()), other(read));
    // By the rules of every read: it waits for the copy, reads what the copy wrote and no more, and
    // stores nothing.
    assert_eq!(
        no_fact(true, |d| d.plans[0].units[READ].waits.clear()),
        other(read)
    );
    let half = |d: &mut DeploymentData| {
        d.contracts.push(contract(READER, None, &[OUTBOX], &[]));
        d.contracts[3].events[0].reads = vec![block(OUTBOX, BYTES / 2, false)];
        d.plans[0].units[READ].contract = ContractIx(3);
    };
    assert_eq!(no_fact(true, half), other(read));
    let stores = |d: &mut DeploymentData| {
        d.contracts
            .push(contract(READER, None, &[OUTBOX], &[OTHER]));
        d.plans[0].units[READ].contract = ContractIx(3);
    };
    assert_eq!(no_fact(true, stores), other(read));
    // A second copy into the same outbox, which comes after the read, and one that covers a part of
    // it before the read.
    let late = |d: &mut DeploymentData| d.plans[0].units.push(unit(1, 0, vec![2]));
    assert_eq!(no_fact(true, late), other(read));
    let over = |d: &mut DeploymentData| {
        d.contracts
            .push(contract(GPU, Some(READER), &[TOKEN], &[OUTBOX]));
        d.contracts[3].events[0].writes = vec![block(OUTBOX, BYTES / 2, true)];
        d.plans[0].units.insert(READ, unit(3, 0, vec![]));
        d.plans[0].units[READ + 1].waits = vec![UnitIx(1), UnitIx(2)];
    };
    assert_eq!(no_fact(true, over), other(read + 1));
}

#[test]
fn the_cost_is_linear_in_the_plans_and_in_the_units() {
    let plans = |n: usize| {
        let mut steps = 0;
        assert_eq!(
            check_host_reads(&deployment(n), &vec![false; n], &mut steps),
            Ok(())
        );
        steps
    };
    assert_eq!(plans(200), 2 * plans(100));
    let units = |n: u64| {
        let mut d = deployment(1);
        d.plans[0].units.extend((0..n).map(|_| unit(0, 0, vec![])));
        let mut steps = 0;
        assert_eq!(check_host_reads(&d, &[false], &mut steps), Ok(()));
        steps
    };
    let (none, one, two) = (units(0), units(1000), units(2000));
    assert_eq!(two - one, one - none);
}
