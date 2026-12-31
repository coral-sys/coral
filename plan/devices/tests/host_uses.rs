//! One use a host buffer, on a small plan with one of each (a staging slot, an outbox and an
//! inbox): what passes, and each refusal with its cause.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_devices::host_static::uses::one_writer::*;
use coral_plan_devices::host_static::uses::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_spec::model::value::WordKindData;

/// The device rows: the host row that submits, the GPU, the host row that reads.
const HOST: u64 = 0;
const GPU: u64 = 1;
const READER: u64 = 2;
/// The buffers: one on the GPU, then one of each use of host memory.
const VALUE: u64 = 0;
const SLOT: u64 = 1;
const INBOX: u64 = 2;
const OUTBOX: u64 = 3;
/// The graph's weight.
const WEIGHT: u64 = 1;
/// The units, in order.
const FILL: usize = 0;
const UPLOAD: usize = 1;
const LOAD: usize = 2;
const READBACK: usize = 3;
const READ: usize = 4;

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

/// A term that is word 0 of `buffer`.
fn word(buffer: u64) -> AffineData {
    let w = WordData {
        buffer: BufferIx(buffer),
        index: lin(0),
        kind: WordKindData::U32,
    };
    AffineData {
        linear: lin(0),
        words: vec![(1, w)],
    }
}

/// Eight bytes at the start of `buffer`.
fn view(buffer: u64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(buffer),
        offset: aff(0),
        width: 8,
    };
    ViewData {
        rank: 3,
        bounds: vec![lin(1), lin(1), lin(1)],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0),
    }
}

fn event(device: u64, peer: Option<u64>, reads: &[u64], writes: &[u64]) -> EventData {
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer,
        args: reads
            .iter()
            .chain(writes)
            .map(|b| ArgData::Ptr {
                buffer: BufferIx(*b),
                offset: aff(0),
            })
            .collect(),
        comm: None,
    };
    EventData {
        launches: vec![launch],
        preds: vec![],
        reads: reads.iter().map(|b| view(*b)).collect(),
        writes: writes.iter().map(|b| view(*b)).collect(),
        int_pre: vec![],
        int_post: vec![],
    }
}

fn contract(e: EventData) -> ContractData {
    ContractData {
        events: vec![e],
        items: aff(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

fn unit(contract: u64) -> UnitData {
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
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// An entry fact that states `node` in `buffer`.
fn states(buffer: u64, node: u64) -> AssertData {
    let node = NodeIdData {
        base: NodeIx(node),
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

/// The host fills the slot from the inbox, where a weight's bytes stand; two uploads read the slot;
/// a readback fills the outbox and the reading host reads it.
fn deployment() -> DeploymentData {
    let device = |kind, ordinal| DeviceData {
        node: 0,
        kind,
        ordinal,
    };
    let alloc = |device| AllocData {
        device,
        tiles: vec![lin(64)],
    };
    let node = |op| NodeData { op, inputs: vec![] };
    let plan = PlanData {
        units: (0..5).map(unit).collect(),
        streams: 1,
        entry: vec![states(INBOX, WEIGHT)],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs: vec![alloc(GPU), alloc(HOST), alloc(HOST), alloc(READER)],
            buffers: (0..4)
                .map(|alloc| BufferData {
                    alloc,
                    first: 0,
                    count: 1,
                })
                .collect(),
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
            nodes: vec![node(0), node(1)],
            kinds: vec![OpKindData::ClientInput, OpKindData::Weight],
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
            contract(event(HOST, None, &[INBOX], &[SLOT])),
            contract(event(GPU, Some(HOST), &[SLOT], &[VALUE])),
            contract(event(GPU, Some(HOST), &[SLOT], &[VALUE])),
            contract(event(GPU, Some(READER), &[VALUE], &[OUTBOX])),
            contract(event(READER, None, &[OUTBOX], &[])),
        ],
        plans: vec![plan],
    }
}

/// The check after `edit`.
fn with(edit: impl FnOnce(&mut DeploymentData)) -> Result<(), Refusal> {
    let mut d = deployment();
    edit(&mut d);
    check_host_uses(&d, &mut 0)
}

/// The check with unit `u`'s event replaced.
fn unit_is(u: usize, e: EventData) -> Result<(), Refusal> {
    with(|d| d.contracts[u].events[0] = e)
}

/// A refusal of `cause` at unit `u`, event 0.
fn at_unit(cause: &'static str, u: usize) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(u as u64)),
        ..Site::none()
    };
    Err(Refusal::Failed {
        rule: Rule::Devices,
        cause,
        site,
        values: vec![0],
    })
}

/// A refusal of `cause` for buffer `b`.
fn at_buffer(cause: &'static str, b: u64) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        ..Site::none()
    };
    Err(Refusal::Failed {
        rule: Rule::Devices,
        cause,
        site,
        values: vec![b as i64],
    })
}

#[test]
fn one_of_each_use_passes() {
    assert_eq!(with(|_| {}), Ok(()));
    // A kernel names no host memory.
    assert_eq!(unit_is(LOAD, event(GPU, None, &[VALUE], &[VALUE])), Ok(()));
}

/// The mistake that would hand a driver an address of the engine's own making.
#[test]
fn a_driver_copy_from_an_inbox_is_refused_though_an_entry_fact_states_a_weight_there() {
    // Nobody but the copy reads it, then host code too.
    let direct = || event(GPU, Some(HOST), &[INBOX], &[VALUE]);
    let alone = with(|d| {
        d.contracts[FILL].events[0].reads.clear();
        d.contracts[LOAD].events[0] = direct();
    });
    assert_eq!(alone, at_buffer(NOT_FILLED, INBOX));
    assert_eq!(unit_is(LOAD, direct()), at_buffer(TWO_USES, INBOX));
}

#[test]
fn a_pointer_into_an_inbox_is_refused() {
    let to = |b| ArgData::Ptr {
        buffer: BufferIx(b),
        offset: aff(0),
    };
    assert_eq!(
        with(|d| d.contracts[LOAD].events[0].launches[0].args.push(to(INBOX))),
        at_unit(INBOX_POINTER, LOAD)
    );
    assert_eq!(
        with(|d| d.contracts[LOAD].events[0].launches[0].args.push(to(SLOT))),
        Ok(())
    );
    // Host code gets one; it is our own.
    assert_eq!(
        with(|d| d.contracts[READ].events[0].launches[0].args.push(to(INBOX))),
        Ok(())
    );
}

#[test]
fn a_buffer_with_two_uses_is_refused() {
    // The host reads back what it staged; a readback lands in a slot.
    assert_eq!(
        unit_is(READ, event(HOST, None, &[SLOT], &[])),
        at_buffer(TWO_USES, SLOT)
    );
    assert_eq!(
        unit_is(READBACK, event(GPU, Some(HOST), &[VALUE], &[SLOT])),
        at_buffer(TWO_USES, SLOT)
    );
    // An upload reads an outbox.
    assert_eq!(
        unit_is(UPLOAD, event(GPU, Some(READER), &[OUTBOX], &[VALUE])),
        at_buffer(TWO_USES, OUTBOX)
    );
    // The host copies within one buffer.
    assert_eq!(
        unit_is(FILL, event(HOST, None, &[SLOT], &[SLOT])),
        at_buffer(TWO_USES, SLOT)
    );
}

#[test]
fn host_code_on_two_rows_is_refused() {
    assert_eq!(
        unit_is(READ, event(READER, None, &[INBOX], &[])),
        at_unit(TWO_ROWS, READ)
    );
}

#[test]
fn an_event_that_is_no_copy_is_refused() {
    // A kernel, a host launch with a peer, two launches in one event.
    assert_eq!(
        unit_is(LOAD, event(GPU, None, &[SLOT], &[VALUE])),
        at_unit(NOT_A_COPY, LOAD)
    );
    assert_eq!(
        unit_is(READ, event(READER, Some(HOST), &[OUTBOX], &[])),
        at_unit(NOT_A_COPY, READ)
    );
    let mut two = event(READER, None, &[OUTBOX], &[]);
    two.launches
        .push(event(READER, None, &[], &[]).launches.remove(0));
    assert_eq!(unit_is(READ, two), at_unit(NOT_A_COPY, READ));
}

/// A copy may say that each word it moved is the word it read: the fill of the slot, the upload of
/// the device's block.
#[test]
fn a_fact_after_a_copy_is_about_the_copy() {
    let same = |a: u64, b: u64| AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(1)],
        guards: vec![word(a)],
        conclusion: word(b),
    };
    let after = |u: usize, a| with(|d| d.contracts[u].events[0].int_post.push(a));
    assert_eq!(after(FILL, same(INBOX, SLOT)), Ok(()));
    assert_eq!(after(UPLOAD, same(SLOT, VALUE)), Ok(()));
    // About another host buffer, in the conclusion and in a guard.
    assert_eq!(
        after(UPLOAD, same(SLOT, INBOX)),
        at_unit(FACT_ELSEWHERE, UPLOAD)
    );
    assert_eq!(
        after(UPLOAD, same(INBOX, SLOT)),
        at_unit(FACT_ELSEWHERE, UPLOAD)
    );
    assert_eq!(
        after(FILL, same(INBOX, OUTBOX)),
        at_unit(FACT_ELSEWHERE, FILL)
    );
    // A kernel says nothing of host memory.
    let mut kernel = event(GPU, None, &[VALUE], &[VALUE]);
    kernel.int_post.push(same(VALUE, SLOT));
    assert_eq!(unit_is(LOAD, kernel), at_unit(NOT_A_COPY, LOAD));
}

#[test]
fn a_host_word_is_refused() {
    let guarded = |mut e: EventData| {
        e.reads[0].guards.push(word(SLOT));
        e
    };
    assert_eq!(
        unit_is(READ, guarded(event(READER, None, &[OUTBOX], &[]))),
        at_unit(HOST_WORD, READ)
    );
}

#[test]
fn the_cost_is_linear_in_the_units() {
    let steps = |n: u64| {
        let mut d = deployment();
        d.plans[0].units = (0..n).map(|u| unit(u % 5)).collect();
        let mut steps = 0;
        assert_eq!(check_host_uses(&d, &mut steps), Ok(()));
        steps
    };
    // What does not depend on the units drops out of the differences.
    assert_eq!(steps(15000) - steps(10000), steps(10000) - steps(5000));
}

// ---------------------------------------------------------------- A slot that one plan fills and
// another sends
/// A second GPU, and the plans that copy a value out to host memory and back.
const GPU2: u64 = 3;
const OUT: usize = 1;
const BACK: usize = 2;
/// The slot, in both plans; and the contracts of the copy out and the copy back.
const HOST_CACHE_BUFFER: u64 = 1;
const GOES: usize = 5;
const COMES: usize = 6;

/// `deployment` with a plan that copies the value to a slot on the reading host's row and one that
/// copies such a slot to the card.
fn offload_and_restore() -> DeploymentData {
    let mut d = deployment();
    d.devices.push(DeviceData {
        node: 0,
        kind: DeviceKindData::Device {
            backend: "hip:gfx90a".into(),
        },
        ordinal: 1,
    });
    d.contracts.push(contract(event(
        GPU,
        Some(READER),
        &[VALUE],
        &[HOST_CACHE_BUFFER],
    )));
    d.contracts.push(contract(event(
        GPU,
        Some(READER),
        &[HOST_CACHE_BUFFER],
        &[VALUE],
    )));
    for copy in [GOES, COMES] {
        let mut plan = d.plans[0].clone();
        plan.units = vec![unit(copy as u64)];
        plan.entry.clear();
        plan.frame.allocs = [GPU, READER]
            .map(|device| AllocData {
                device,
                tiles: vec![lin(64)],
            })
            .to_vec();
        plan.frame.buffers = (0..2)
            .map(|alloc| BufferData {
                alloc,
                first: 0,
                count: 1,
            })
            .collect();
        d.plans.push(plan);
    }
    d
}

/// The check of the two plans after `edit`.
fn after_edit(edit: impl FnOnce(&mut DeploymentData)) -> Result<(), Refusal> {
    let mut d = offload_and_restore();
    edit(&mut d);
    check_host_uses(&d, &mut 0)
}

/// A refusal of `cause` for the slot of plan `q`.
fn at_host_cache_buffer(cause: &'static str, q: usize) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(q as u64),
        ..Site::none()
    };
    Err(Refusal::Failed {
        rule: Rule::Devices,
        cause,
        site,
        values: vec![HOST_CACHE_BUFFER as i64],
    })
}

/// One plan's readback fills the slot that another plan's uploads send, whichever plan comes first,
/// and twice if wanted.
#[test]
fn a_slot_that_another_plan_fills_is_sent_back() {
    assert_eq!(after_edit(|_| {}), Ok(()));
    assert_eq!(after_edit(|d| d.plans.swap(OUT, BACK)), Ok(()));
    assert_eq!(
        after_edit(|d| d.plans[BACK].units.push(unit(COMES as u64))),
        Ok(())
    );
}

#[test]
fn a_slot_that_no_plan_fills_is_refused() {
    assert_eq!(
        after_edit(|d| drop(d.plans.remove(OUT))),
        at_host_cache_buffer(NOT_FILLED, OUT)
    );
    // The plan out copies nothing.
    assert_eq!(
        after_edit(|d| d.plans[OUT].units.clear()),
        at_host_cache_buffer(NOT_FILLED, BACK)
    );
}

#[test]
fn a_slot_that_a_copy_of_another_card_fills_is_refused() {
    let on_gpu2 =
        |d: &mut DeploymentData, copy: usize| d.contracts[copy].events[0].launches[0].device = GPU2;
    assert_eq!(
        after_edit(|d| on_gpu2(d, GOES)),
        at_host_cache_buffer(NOT_FILLED, BACK)
    );
    // Both on the second card: one card again.
    let both = |d: &mut DeploymentData| [GOES, COMES].into_iter().for_each(|c| on_gpu2(d, c));
    assert_eq!(after_edit(both), Ok(()));
    // Copies of two cards in the plan out, then in the plan back.
    let beside = |copy: usize, plan: usize| {
        move |d: &mut DeploymentData| {
            let mut k = d.contracts[copy].clone();
            k.events[0].launches[0].device = GPU2;
            d.contracts.push(k);
            let last = d.contracts.len() as u64 - 1;
            d.plans[plan].units.push(unit(last));
        }
    };
    assert_eq!(
        after_edit(beside(GOES, OUT)),
        at_host_cache_buffer(NOT_FILLED, BACK)
    );
    assert_eq!(
        after_edit(beside(COMES, BACK)),
        at_host_cache_buffer(NOT_FILLED, BACK)
    );
}

#[test]
fn a_slot_filled_on_another_host_row_is_refused() {
    let on_host = |d: &mut DeploymentData| {
        d.contracts[GOES].events[0].launches[0].peer = Some(HOST);
        d.plans[OUT].frame.allocs[HOST_CACHE_BUFFER as usize].device = HOST;
    };
    assert_eq!(after_edit(on_host), at_host_cache_buffer(NOT_FILLED, BACK));
}

#[test]
fn a_slot_of_another_size_is_refused() {
    let tiles = |plan: usize, tiles: Vec<LinearData>, count: u64| {
        move |d: &mut DeploymentData| {
            d.plans[plan].frame.allocs[HOST_CACHE_BUFFER as usize].tiles = tiles;
            d.plans[plan].frame.buffers[HOST_CACHE_BUFFER as usize].count = count;
        }
    };
    assert_eq!(
        after_edit(tiles(OUT, vec![lin(32)], 1)),
        at_host_cache_buffer(NOT_FILLED, BACK)
    );
    assert_eq!(
        after_edit(tiles(BACK, vec![lin(63)], 1)),
        at_host_cache_buffer(NOT_FILLED, BACK)
    );
    // A size that a parameter gives, and one of two tiles: the check compares numbers of one tile
    // alone.
    let mut by_rows = lin(64);
    by_rows.terms.push((1, VarData::Param(ParamIx(0))));
    assert_eq!(
        after_edit(tiles(OUT, vec![by_rows.clone()], 1)),
        at_host_cache_buffer(NOT_FILLED, BACK)
    );
    assert_eq!(
        after_edit(tiles(BACK, vec![by_rows], 1)),
        at_host_cache_buffer(NOT_FILLED, BACK)
    );
    assert_eq!(
        after_edit(tiles(OUT, vec![lin(32), lin(32)], 2)),
        at_host_cache_buffer(NOT_FILLED, BACK)
    );
}

#[test]
fn a_slot_that_host_code_names_is_refused() {
    let host_too = |plan: usize, e: EventData| {
        move |d: &mut DeploymentData| {
            d.contracts.push(contract(e));
            let last = d.contracts.len() as u64 - 1;
            d.plans[plan].units.push(unit(last));
        }
    };
    // The filling plan's own host code reads what came: an outbox. The sending plan's reads its
    // source, then writes it.
    assert_eq!(
        after_edit(host_too(
            OUT,
            event(READER, None, &[HOST_CACHE_BUFFER], &[])
        )),
        at_host_cache_buffer(NOT_FILLED, BACK)
    );
    assert_eq!(
        after_edit(host_too(
            BACK,
            event(READER, None, &[HOST_CACHE_BUFFER], &[])
        )),
        at_host_cache_buffer(TWO_USES, BACK)
    );
    // A plan whose host code alone writes the buffer fills it for its own uploads, not for another
    // plan's.
    let by_host = |d: &mut DeploymentData| {
        d.contracts[GOES].events[0] = event(READER, None, &[], &[HOST_CACHE_BUFFER])
    };
    assert_eq!(after_edit(by_host), at_host_cache_buffer(NOT_FILLED, BACK));
}

/// The plan that fills the slot has no arguments that fit: a parameter without a value, a tile of
/// less than no bytes, a buffer outside its allocation. The same faults in the plan that sends it
/// back are other checks' to refuse.
#[test]
fn a_slot_that_only_a_plan_which_cannot_run_fills_is_refused() {
    assert_eq!(
        after_edit(|d| d.plans[OUT].frame.params.push((3, 2))),
        at_host_cache_buffer(NOT_FILLED, BACK)
    );
    assert_eq!(
        after_edit(|d| d.plans[OUT].frame.params.push((2, 3))),
        Ok(())
    );
    let more = |tile: LinearData| {
        move |d: &mut DeploymentData| d.plans[OUT].frame.allocs[0].tiles.push(tile)
    };
    assert_eq!(
        after_edit(more(lin(-1))),
        at_host_cache_buffer(NOT_FILLED, BACK)
    );
    assert_eq!(after_edit(more(lin(0))), Ok(()));
    let outside = |d: &mut DeploymentData| {
        d.plans[OUT].frame.buffers.push(BufferData {
            alloc: 0,
            first: 1,
            count: 1,
        })
    };
    assert_eq!(after_edit(outside), at_host_cache_buffer(NOT_FILLED, BACK));
}

/// A driver copy that reads the slot and writes no card: into another host buffer, or nowhere. No
/// rule about uploads speaks of it.
#[test]
fn a_slot_that_a_copy_reads_which_is_no_upload_is_refused() {
    let to_host = |d: &mut DeploymentData| {
        let f = &mut d.plans[BACK].frame;
        f.allocs.push(AllocData {
            device: READER,
            tiles: vec![lin(64)],
        });
        f.buffers.push(BufferData {
            alloc: 2,
            first: 0,
            count: 1,
        });
        d.contracts[COMES].events[0] = event(GPU, Some(READER), &[HOST_CACHE_BUFFER], &[2]);
    };
    assert_eq!(after_edit(to_host), at_host_cache_buffer(NOT_FILLED, BACK));
    assert_eq!(
        after_edit(|d| d.contracts[COMES].events[0].writes.clear()),
        at_host_cache_buffer(NOT_FILLED, BACK)
    );
    // Beside a real upload of the same slot too.
    let beside = |d: &mut DeploymentData| {
        d.contracts.push(contract(event(
            GPU,
            Some(READER),
            &[HOST_CACHE_BUFFER],
            &[],
        )));
        let last = d.contracts.len() as u64 - 1;
        d.plans[BACK].units.push(unit(last));
    };
    assert_eq!(after_edit(beside), at_host_cache_buffer(NOT_FILLED, BACK));
}

/// A kernel gets the address of a buffer that nobody writes: a plan that fills one of its size does
/// not make it a slot.
#[test]
fn a_pointer_into_a_buffer_that_no_copy_names_is_refused() {
    let kernel = |d: &mut DeploymentData| {
        let mut e = event(GPU, None, &[VALUE], &[VALUE]);
        e.launches[0].args.push(ArgData::Ptr {
            buffer: BufferIx(HOST_CACHE_BUFFER),
            offset: aff(0),
        });
        d.contracts[COMES].events[0] = e;
    };
    let site = Site {
        plan: Some(BACK as u64),
        unit: Some(UnitIx(0)),
        ..Site::none()
    };
    assert_eq!(
        after_edit(kernel),
        Err(Refusal::Failed {
            rule: Rule::Devices,
            cause: INBOX_POINTER,
            site,
            values: vec![0]
        })
    );
}

/// Only a buffer that lacks a filler costs a lookup.
#[test]
fn a_deployment_that_sends_no_slot_back_looks_up_nothing() {
    let steps = |edit: &dyn Fn(&mut DeploymentData)| {
        let mut d = offload_and_restore();
        edit(&mut d);
        let mut steps = 0;
        assert_eq!(check_host_uses(&d, &mut steps), Ok(()));
        steps
    };
    let first = steps(&|d| d.plans.truncate(1));
    let (out, back) = (steps(&|d| d.plans.truncate(2)) - first, steps(&|_| {}));
    // The two plans have one unit and one copy each, so the plan back costs what the plan out does,
    // and one lookup: one buffer that might fill the slot, and whether its plan can run (two
    // buffers, two tiles).
    assert_eq!(back, first + 2 * out + 1 + 4);
}

// ---------------------------------------------------------------- One writer a host byte
/// The one-writer check after `edit`.
fn writers(edit: impl FnOnce(&mut DeploymentData)) -> Result<(), Refusal> {
    let mut d = deployment();
    edit(&mut d);
    check_host_one_writer(&d, &mut 0)
}

/// Fill, upload, then fill of the same slot: each use is right (`check_host_uses` passes), and the
/// slot has two writers.
#[test]
fn a_slot_filled_twice_in_one_plan_is_refused() {
    let again = |d: &mut DeploymentData| {
        d.plans[0]
            .units
            .extend([unit(FILL as u64), unit(UPLOAD as u64)])
    };
    assert_eq!(writers(|_| {}), Ok(()));
    assert_eq!(with(again), Ok(()));
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(5)),
        ..Site::none()
    };
    let refusal = Refusal::Failed {
        rule: Rule::Devices,
        cause: TWO_WRITERS,
        site,
        values: vec![0, SLOT as i64],
    };
    assert_eq!(writers(again), Err(refusal));
    // An upload twice writes a buffer of the GPU twice, which this rule does not ask about.
    assert_eq!(
        writers(|d| d.plans[0].units.push(unit(UPLOAD as u64))),
        Ok(())
    );
}

/// Two host buffers on one tile are refused; on two tiles of one allocation they pass.
#[test]
fn two_host_buffers_on_one_tile_are_refused() {
    let place = |first: u64| {
        move |d: &mut DeploymentData| {
            let f = &mut d.plans[0].frame;
            f.allocs[1].tiles.push(lin(64));
            f.buffers[INBOX as usize] = BufferData {
                alloc: 1,
                first,
                count: 1,
            };
        }
    };
    assert_eq!(writers(place(1)), Ok(()));
    let site = Site {
        plan: Some(0),
        ..Site::none()
    };
    let values = vec![SLOT as i64, INBOX as i64];
    assert_eq!(
        writers(place(0)),
        Err(Refusal::Failed {
            rule: Rule::Devices,
            cause: SHARED_TILES,
            site,
            values
        })
    );
}
