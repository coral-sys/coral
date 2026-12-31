//! A small two-GPU plan and its run, written out in full: real bytes, real launch words, and every
//! fact about them that does not depend on the submission logs. It is the fixture of
//! `small_plan_outbox`'s control: run with no submission log, its two readbacks are unordered, so
//! `contracts_apart` is false.
//!
//! One plan of seven units, run as two records of 9 and 12 rows. Devices 0 and 3 are host threads,
//! 1 and 2 are GPUs. Unit 0 is host work that fills the staging slot; units 1 and 2 upload the slot
//! to GPU 1 and to GPU 2; unit 3 is a kernel on GPU 1 made of two launches; unit 4 is a collective
//! of both GPUs; unit 5 copies GPU 1's buffer back to the host, and unit 6 is the host's read of
//! it. The second record uses the same slot and the same readback buffer again. No call receives
//! the row count, so units 3 and 4 touch the same nine rows in both records. The row count only
//! bounds what their contracts allow.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Devices, buffers, arguments
/// Device 0 is the host thread that builds inputs and submits; GPUs 1 and 2 are devices 1 and 2;
/// device 3 is the host thread that reads results. The two host threads share the machine's memory.
pub(crate) open spec fn small_table() -> Seq<DeviceInfo> {
    seq![
        DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 0 },
        DeviceInfo { node: 0, kind: DeviceKind::Device { backend: seq!['g'] }, ordinal: 0 },
        DeviceInfo { node: 0, kind: DeviceKind::Device { backend: seq!['g'] }, ordinal: 1 },
        DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 1 },
    ]
}

/// The bytes of every buffer.
pub(crate) open spec fn small_buffer_bytes() -> int {
    16
}

/// Where buffer `b` starts in its device's memory. The four buffers have no address number in
/// common, since the host and the GPUs share one address space.
pub(crate) open spec fn small_buffer_base(b: nat) -> int {
    0x1000 * (b as int + 1)
}

/// The linear term with value `c`.
pub(crate) open spec fn small_linear(c: int) -> Linear {
    Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// The affine term with value `c`.
pub(crate) open spec fn small_const(c: int) -> Affine {
    Affine { linear: small_linear(c), words: Seq::empty() }
}

/// The record's row count: parameter 0.
pub(crate) open spec fn small_row_count() -> Linear {
    Linear { constant: 0, terms: seq![(1int, Var::Param(ParamId(0)))], stride_terms: Seq::empty() }
}

/// Buffer `b` is on device `b`, in its own allocation: 0 the staging slot, 1 and 2 the GPUs'
/// buffers, 3 the readback buffer.
pub(crate) open spec fn small_frame() -> ArgFrame {
    ArgFrame {
        params: IMap::new(
            |p: ParamId| p == ParamId(0),
            |p: ParamId| ParamRange { lo: 1, hi: small_buffer_bytes() },
        ),
        allocs: IMap::new(
            |a: AllocId| a.0 < 4,
            |a: AllocId|
                AllocFrame {
                    device: DeviceId(a.0),
                    tiles: seq![small_linear(small_buffer_bytes())],
                },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < 4,
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// Record 0 has 9 rows, record 1 has 12.
pub(crate) open spec fn small_rows(k: nat) -> int {
    if k == 0 {
        9
    } else {
        12
    }
}

/// The rows that the kernel and the collective touch: nine in either record, since their calls get
/// the same words. It is at most the record's row count, which bounds their contracts.
pub(crate) open spec fn small_touched() -> int {
    9
}

/// Record `k`'s arguments: its row count, and where each buffer starts.
pub(crate) open spec fn small_args(k: nat) -> Args {
    Args {
        ints: IMap::new(|p: ParamId| p == ParamId(0), |p: ParamId| small_rows(k)),
        base: IMap::new(
            |b: BufferId| b.0 < 4,
            |b: BufferId| Addr { device: DeviceId(b.0), offset: small_buffer_base(b.0) },
        ),
    }
}

// ---------------------------------------------------------------- Contracts
/// The whole buffer `b`, as one cell; written when `write`, else read.
pub(crate) open spec fn small_whole_view(b: nat, write: bool) -> View {
    let cells = seq![
        Cell {
            buffer: BufferId(b),
            offset: small_const(0),
            dtype: DType { width: small_buffer_bytes() as nat },
        },
    ];
    View {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        cells: if write {
            Seq::empty()
        } else {
            cells
        },
        write_units: if write {
            cells
        } else {
            Seq::empty()
        },
        codec: CodecId(0),
        lane: small_linear(0),
    }
}

/// One byte a row of buffer `b`; written when `write`, else read.
pub(crate) open spec fn small_each_row(b: nat, write: bool) -> View {
    let offset = Affine {
        linear: Linear {
            constant: 0,
            terms: seq![(1int, Var::Dim(DimId(0)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    };
    let cells = seq![Cell { buffer: BufferId(b), offset, dtype: DType { width: 1 } }];
    View {
        rank: 1,
        bounds: seq![small_row_count()],
        guards: Seq::empty(),
        cells: if write {
            Seq::empty()
        } else {
            cells
        },
        write_units: if write {
            cells
        } else {
            Seq::empty()
        },
        codec: CodecId(0),
        lane: small_linear(0),
    }
}

/// A pointer slot to the start of buffer `b`.
pub(crate) open spec fn small_ptr(b: nat) -> ArgSlot {
    ArgSlot::Ptr { buffer: BufferId(b), offset: small_const(0) }
}

/// A launch on device `dev` of the code `digest`.
pub(crate) open spec fn small_launch(
    dev: nat,
    digest: u8,
    slots: Seq<ArgSlot>,
    peer: Option<DeviceId>,
    comm: Option<CommId>,
) -> Launch {
    Launch {
        kernel: KernelId(digest as nat),
        rank: RankId(dev),
        device: DeviceId(dev),
        digest: seq![digest],
        grid: Seq::empty(),
        block: Seq::empty(),
        peer,
        slots,
        comm,
    }
}

/// The launches of unit `u`. No slot holds the row count, so what a call touches does not depend on
/// it (`small_touched`).
pub(crate) open spec fn small_launches(u: nat) -> Seq<Launch> {
    if u == 0 {
        seq![small_launch(0, 0, Seq::empty(), None, None)]
    } else if u < 3 {
        seq![
            small_launch(
                u,
                u as u8,
                seq![
                    small_ptr(0),
                    small_ptr(u),
                    ArgSlot::Scalar { value: small_const(small_buffer_bytes()), width: 8 },
                ],
                Some(DeviceId(0)),
                None,
            ),
        ]
    } else if u == 3 {
        let slots = seq![small_ptr(1), ArgSlot::Scalar { value: small_const(7), width: 4 }];
        seq![small_launch(1, 31, slots, None, None), small_launch(1, 32, slots, None, None)]
    } else if u == 5 {
        let slots = seq![
            small_ptr(1),
            small_ptr(3),
            ArgSlot::Scalar { value: small_const(small_buffer_bytes()), width: 8 },
        ];
        seq![small_launch(1, 5, slots, Some(DeviceId(3)), None)]
    } else if u == 6 {
        seq![small_launch(3, 6, Seq::empty(), None, None)]
    } else {
        seq![
            small_launch(1, 4, seq![small_ptr(1)], None, Some(CommId(0))),
            small_launch(2, 4, seq![small_ptr(2)], None, Some(CommId(0))),
        ]
    }
}

/// The views unit `u` reads.
pub(crate) open spec fn small_reads(u: nat) -> Seq<View> {
    if u == 0 {
        Seq::empty()
    } else if u < 3 {
        seq![small_whole_view(0, false)]
    } else if u == 3 {
        seq![small_each_row(1, false)]
    } else if u == 5 {
        seq![small_whole_view(1, false)]
    } else if u == 6 {
        seq![small_whole_view(3, false)]
    } else {
        seq![small_each_row(1, false), small_each_row(2, false)]
    }
}

/// The views unit `u` writes.
pub(crate) open spec fn small_writes(u: nat) -> Seq<View> {
    if u < 3 {
        seq![small_whole_view(u, true)]
    } else if u == 3 {
        seq![small_each_row(1, true)]
    } else if u == 5 {
        seq![small_whole_view(3, true)]
    } else if u == 6 {
        Seq::empty()
    } else {
        seq![small_each_row(1, true), small_each_row(2, true)]
    }
}

/// Unit `u`'s contract: one event. It claims bytes only, no values.
pub(crate) open spec fn small_contract(u: nat) -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: small_launches(u),
                preds: Seq::empty(),
                reads: small_reads(u),
                writes: small_writes(u),
                int_pre: Seq::empty(),
                int_post: Seq::empty(),
            },
        ],
        items: small_const(0),
        inputs: Seq::empty(),
        body: Seq::empty(),
        outputs: Seq::empty(),
    }
}

/// Unit `u` comes before unit `v`: always when `u < v`, except that the kernel does not wait for
/// GPU 2's upload.
pub(crate) open spec fn small_ordered_before(u: nat, v: nat) -> bool {
    u < v < 7 && !(u == 2 && v == 3)
}

/// The one plan.
pub(crate) open spec fn small_plan() -> ExecutionPlan {
    ExecutionPlan {
        units: Seq::new(
            7,
            |u: int| Unit { contract: ContractId(u as nat), binding: arbitrary(), stream: 0 },
        ),
        streams: 1,
        sync: ISet::new(|p: (nat, nat)| small_ordered_before(p.0, p.1)),
        entry: Seq::empty(),
        exit: Seq::empty(),
        frame: small_frame(),
    }
}

/// The device memory the run was given: one allocation for each GPU's buffer.
pub(crate) open spec fn small_given_memory() -> Seq<(DeviceId, int, nat)> {
    seq![
        (DeviceId(1), small_buffer_base(1), small_buffer_bytes() as nat),
        (DeviceId(2), small_buffer_base(2), small_buffer_bytes() as nat),
    ]
}

/// The deployment. Its graph plays no part: the contracts claim no values.
pub(crate) open spec fn small_deployment() -> Deployment {
    Deployment {
        reference_graph: arbitrary(),
        cert: arbitrary(),
        contracts: IMap::new(|c: ContractId| c.0 < 7, |c: ContractId| small_contract(c.0)),
        plans: seq![small_plan()],
        devices: small_table(),
    }
}

// ---------------------------------------------------------------- The run
/// The record of op `i`; the trace runs the units of record 0 and then those of record 1.
pub(crate) open spec fn small_record_of(i: nat) -> nat {
    i / 7
}

/// The unit of op `i`.
pub(crate) open spec fn small_unit_of(i: nat) -> nat {
    i % 7
}

/// The first `n` bytes of the buffer on device `dev`.
pub(crate) open spec fn small_bytes(dev: nat, n: int) -> ISet<Addr> {
    byte_range(Addr { device: DeviceId(dev), offset: small_buffer_base(dev) }, n as nat)
}

/// The bytes op `i` stores.
pub(crate) open spec fn small_stores(i: nat) -> ISet<Addr> {
    let (u, rows) = (small_unit_of(i), small_touched());
    if u < 3 {
        small_bytes(u, small_buffer_bytes())
    } else if u == 3 {
        small_bytes(1, rows)
    } else if u == 5 {
        small_bytes(3, small_buffer_bytes())
    } else if u == 6 {
        ISet::empty()
    } else {
        small_bytes(1, rows).union(small_bytes(2, rows))
    }
}

/// The bytes op `i` loads: for the kernel and the collective the rows that they store, GPU 1's
/// buffer for the readback, the readback buffer for the host's read. A staged upload loads none,
/// the host stages its bytes.
pub(crate) open spec fn small_loads(i: nat) -> ISet<Addr> {
    if small_unit_of(i) < 3 {
        ISet::empty()
    } else if small_unit_of(i) == 5 {
        small_bytes(1, small_buffer_bytes())
    } else if small_unit_of(i) == 6 {
        small_bytes(3, small_buffer_bytes())
    } else {
        small_stores(i)
    }
}

/// The byte op `i` stores: the record's input, 5 or 6, up to the uploads; then the kernel's and the
/// collective's results. (The readback copies: `small_byte`.)
pub(crate) open spec fn small_stored_byte(i: nat) -> u8 {
    let (u, k) = (small_unit_of(i), small_record_of(i));
    if u < 3 {
        (5 + k) as u8
    } else if u == 3 {
        (10 + k) as u8
    } else {
        (20 + k) as u8
    }
}

/// The byte of GPU 1's buffer that the readback copies to `x`.
pub(crate) open spec fn small_readback_source(x: Addr) -> Addr {
    Addr { device: DeviceId(1), offset: x.offset - small_buffer_base(3) + small_buffer_base(1) }
}

/// The byte at `x` before op `i`; every byte starts as 0.
pub(crate) open spec fn small_byte(i: nat, x: Addr) -> u8
    decreases i,
{
    if i == 0 {
        0
    } else if small_stores((i - 1) as nat).contains(x) {
        if small_unit_of((i - 1) as nat) == 5 {
            small_byte((i - 1) as nat, small_readback_source(x))
        } else {
            small_stored_byte((i - 1) as nat)
        }
    } else {
        small_byte((i - 1) as nat, x)
    }
}

/// Memory before op `i`: the 16 bytes of each buffer.
pub(crate) open spec fn small_mem(i: nat) -> Mem {
    Mem {
        bytes: IMap::new(
            |x: Addr|
                x.device.0 < 4 && small_buffer_base(x.device.0) <= x.offset < small_buffer_base(
                    x.device.0,
                ) + small_buffer_bytes(),
            |x: Addr| small_byte(i, x),
        ),
    }
}

/// What op `i` did to memory.
pub(crate) open spec fn small_event(i: nat) -> EventExecution {
    EventExecution {
        m0: small_mem(i),
        m1: small_mem(i + 1),
        loads: small_loads(i),
        stores: small_stores(i),
    }
}

/// What the call of launch `l` of unit `u` received, the same in both records.
pub(crate) open spec fn small_call(u: nat, l: nat) -> Sent {
    let launch = small_launches(u)[l as int];
    Sent {
        code: launch.digest,
        words: launch.slots.map_values(
            |s: ArgSlot|
                match s {
                    ArgSlot::Ptr { buffer, .. } => SlotWord::Ptr(
                        Some(
                            Addr {
                                device: DeviceId(buffer.0),
                                offset: small_buffer_base(buffer.0),
                            },
                        ),
                    ),
                    ArgSlot::Scalar { value, width } => SlotWord::Scalar(
                        Some(value.linear.constant),
                        width,
                    ),
                    ArgSlot::Null => SlotWord::Null,
                },
        ),
        grid: Seq::empty(),
        block: Seq::empty(),
        comm: comm_at(small_launches(u), l as int),
    }
}

/// The bytes the host staged for record `k`'s upload to GPU `g`: the record's input.
pub(crate) open spec fn small_staged(k: nat, g: nat) -> Mem {
    Mem {
        bytes: IMap::new(
            |x: Addr| small_bytes(g, small_buffer_bytes()).contains(x),
            |x: Addr| (5 + k) as u8,
        ),
    }
}

/// Op `i` of the trace.
pub(crate) open spec fn small_op(i: nat) -> DeviceOp {
    let (k, u) = (small_record_of(i), small_unit_of(i));
    DeviceOp {
        step: k,
        plan: 0,
        unit: u,
        local: 0,
        sent: IMap::new(|l: nat| l < small_launches(u).len(), |l: nat| small_call(u, l)),
        staged: if u == 1 || u == 2 {
            Some(small_staged(k, u))
        } else {
            None
        },
        event: small_event(i),
        unfinished: ISet::empty(),
    }
}

/// Record `k`: the seven units, in the order the trace ran them.
pub(crate) open spec fn small_invocation(k: nat) -> PlanInvocation {
    PlanInvocation {
        steps: Seq::empty(),
        plan: 0,
        args: small_args(k),
        names: IMap::empty(),
        units: Seq::new(
            7,
            |u: int|
                UnitEvent {
                    args: small_args(k),
                    events: seq![small_event((7 * k + u) as nat)],
                    body_values: IMap::empty(),
                },
        ),
    }
}

/// The fourteen ops.
pub(crate) open spec fn small_device_trace() -> DeviceTrace {
    DeviceTrace { mem0: small_mem(0), ops: Seq::new(14, |i: int| small_op(i as nat)) }
}

/// The run, with the submission logs and read-back graphs its user gives. It computes no values, so
/// its value graph has no steps.
pub(crate) open spec fn small_run(
    logs: IMap<DeviceId, SubmitLog>,
    captured: IMap<(DeviceId, nat), RecordedGraph>,
) -> Run {
    Run {
        invocations: seq![small_invocation(0), small_invocation(1)],
        trace: small_device_trace(),
        logs,
        sid: 7,
        captured,
        emitted: Seq::empty(),
        given: small_given_memory(),
        step_graph: StepGraph { steps: Seq::empty(), group: EdgeId(0) },
        ..arbitrary()
    }
}

} // verus!
