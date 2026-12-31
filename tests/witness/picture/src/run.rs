//! **The run**: three records, seven operations, one after another. Record 0 loads. Record 1 is
//! step 1, the picture's own: it computes the picture's two rows. Record 2 is the prompt, steps 2,
//! 3 and 4: the two places of the picture, computed together, and a word, which gives the token.
//!
//! | What | Numbers |
//! |---|---|
//! | the weights | 1, 2 |
//! | the picture | 5, 6 |
//! | its rows: the picture's number and the weight at the same place | 6, 8 |
//! | the prompt: words 2 and 3 stand for the picture's rows 0 and 1; word 1 is text | 2, 3, 1 |
//! | the hidden number: the picture's row, or the word's weight | 6, 8, 2 |
//! | the sum over what is computed together | 14, 14, 2 |
//! | the token: 1 if the sums of the prompt are 20 or more together, else 0 | 1 |
//!
//! Without the picture's rows the token would be 0. Every byte that an operation writes is 7
//! before, so a missing write shows. The weights as they came, the picture's numbers and the words
//! lie on the GPU from the start: nothing uploads them here.
use crate::{data::*, views::*};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::host::HostWorkEntry;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use coral_spec::execution::run::written::SubmittedInvocation;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the ops and the bytes mean
/// The sum of the first numbers of `s`.
pub open spec fn sum_firsts(s: Seq<Tensor>) -> real
    decreases s.len(),
{
    if s.len() == 0 {
        0real
    } else {
        sum_firsts(s.drop_last()) + s.last()[0]
    }
}

/// What op `op` gives on `ins`. Op 4 has the word, the picture's rows where there is a picture, and
/// the weights.
pub open spec fn result(op: nat, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if op == 3 {
        Some(Seq::new(2, |e: int| ins[0][0][e] + ins[1][0][e]))
    } else if op == 4 {
        let word = ins[0][0][0].floor();
        Some(
            seq![
                if ins[1].len() == 1 {
                    ins[1][0][word - 2]
                } else {
                    ins[2][0][word]
                },
            ],
        )
    } else if op == 5 {
        Some(seq![sum_firsts(ins[0])])
    } else if op == 6 {
        Some(
            seq![
                if sum_firsts(ins[0]) >= 20real {
                    1real
                } else {
                    0real
                },
            ],
        )
    } else {
        None
    }
}

/// The meaning of the ops, each exact, and of the one number format: a byte is the number that it
/// is.
pub open spec fn sem() -> Sem {
    Sem {
        policy: OperatorSemantics {
            rel: |op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor| result(op.0, ins) == Some(t),
            exact: |op: OpId, ins: Seq<Seq<Tensor>>| result(op.0, ins),
        },
        codecs: CodecEnv {
            decode: |c: CodecId, lane: int, cells: Seq<Seq<u8>>|
                Scalar::Finite(cells[0][0] as int as real),
            float: ISet::empty(),
        },
    }
}

// ---------------------------------------------------------------- Memory
/// The number that buffer `b` has at byte `o` once it is written.
pub open spec fn number(b: nat, o: int) -> u8 {
    let of = |x: u8, y: u8, z: u8|
        if o == 0 {
            x
        } else if o == 1 {
            y
        } else {
            z
        };
    if b < 2 {
        of(1, 2, 0)
    } else if b == 2 {
        of(5, 6, 0)
    } else if b == 3 {
        of(6, 8, 0)
    } else if b == 4 {
        of(2, 3, 1)
    } else if b == 5 {
        of(6, 8, 2)
    } else if b == 6 {
        of(14, 14, 2)
    } else {
        1
    }
}

/// The operation that writes buffer `b`. `None`: its bytes are there from the start.
pub open spec fn writer(b: nat) -> Option<nat> {
    if b == 1 {
        Some(0)
    } else if b == 3 {
        Some(1)
    } else if b >= 5 {
        Some((b - 3) as nat)
    } else {
        None
    }
}

/// Buffer `b` is written before operation `i`.
pub open spec fn there(b: nat, i: nat) -> bool {
    match writer(b) {
        Some(j) => j < i,
        None => true,
    }
}

/// Where buffer `b` starts: no two have an address number in common, since the host and the GPU
/// share one address space.
pub open spec fn start(b: nat) -> Addr {
    Addr { device: home(b), offset: 256 * (b as int + 1) }
}

/// Address `x` is a byte of buffer `b`.
pub open spec fn in_buffer(x: Addr, b: nat) -> bool {
    byte_range(start(b), size(b)).contains(x)
}

/// The byte at `x` before operation `i`.
pub open spec fn byte_before(i: nat, x: Addr) -> u8 {
    let b = (x.offset / 256 - 1) as nat;
    if 256 <= x.offset < 256 * 10 && in_buffer(x, b) && there(b, i) {
        number(b, x.offset - start(b).offset)
    } else {
        7
    }
}

/// Memory before operation `i`.
pub open spec fn mem(i: nat) -> Mem {
    Mem { bytes: IMap::new(|x: Addr| true, |x: Addr| byte_before(i, x)) }
}

/// The arguments, the same in every record: where the buffers are.
pub open spec fn args() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(|b: BufferId| b.0 < n_buffers(), |b: BufferId| start(b.0)),
    }
}

/// The byte of a buffer.
pub proof fn lemma_byte(i: nat, b: nat, o: int)
    requires
        b < n_buffers() && 0 <= o < size(b),
    ensures
        byte_at(args(), b, o) == (Addr { device: home(b), offset: 256 * (b as int + 1) + o }),
        mem(i).bytes.contains_key(byte_at(args(), b, o)),
        mem(i).bytes[byte_at(args(), b, o)] == if there(b, i) {
            number(b, o)
        } else {
            7u8
        },
{
    let x = byte_at(args(), b, o);
}

// ---------------------------------------------------------------- Operations
/// The record of operation `i`.
pub open spec fn record_of(i: nat) -> nat {
    if i < 2 {
        i
    } else {
        2
    }
}

/// Its unit.
pub open spec fn unit_of(i: nat) -> nat {
    if i < 2 {
        0
    } else {
        (i - 2) as nat
    }
}

/// Its name.
pub open spec fn ref_of(i: nat) -> EventRef {
    EventRef { step: record_of(i), unit: unit_of(i), local: 0 }
}

/// What operation `i` did to memory: it read what its contract names and wrote its whole output.
pub open spec fn event(i: nat) -> EventExecution {
    EventExecution {
        m0: mem(i),
        m1: mem(i + 1),
        loads: views_footprint(mem(i), args(), call(i).reads),
        stores: views_write_bytes(mem(i), args(), call(i).writes),
    }
}

/// What the call of operation `i` received.
pub open spec fn sent(i: nat) -> Sent {
    Sent {
        code: seq![i as u8],
        words: received(launch_of(i), args(), mem(i)),
        grid: Seq::empty(),
        block: Seq::empty(),
        comm: None,
    }
}

/// Operation `i`.
pub open spec fn op(i: nat) -> DeviceOp {
    DeviceOp {
        step: record_of(i),
        plan: record_of(i),
        unit: unit_of(i),
        local: 0,
        sent: IMap::new(|l: nat| l == 0, |l: nat| sent(i)),
        staged: None,
        event: event(i),
        unfinished: ISet::empty(),
    }
}

/// The trace.
pub open spec fn device_trace() -> DeviceTrace {
    DeviceTrace { mem0: mem(0), ops: Seq::new(n_calls(), |i: int| op(i as nat)) }
}

/// The log entry of operation `i`. The GPU's calls go on one stream and wait for nothing else; the
/// host reads once it has seen every call of the GPU end.
pub open spec fn entry_at_log(i: nat) -> Submission {
    Submission::Op {
        at: ref_of(i),
        num: i,
        stream: 0,
        sent: seq![sent(i)],
        staged: None,
        waits: if i == 6 {
            ISet::new(
                |w: Wait|
                    exists|j: nat| j < 6 && w == Wait::HostObserved(#[trigger] ref_of(j), gpu()),
            )
        } else {
            ISet::empty()
        },
        known: if i == 6 {
            ISet::new(
                |k: Know|
                    exists|j: nat| j < 6 && k == Know::Done(0, j, #[trigger] ref_of(j), gpu()),
            )
        } else {
            ISet::empty()
        },
    }
}

/// The logs of the two rows: the GPU's six calls, and the host's one.
pub open spec fn logs() -> IMap<DeviceId, SubmitLog> {
    IMap::new(
        |x: DeviceId| x.0 < 2,
        |x: DeviceId|
            if x == gpu() {
                Seq::new(6, |n: int| entry_at_log(n as nat))
            } else {
                seq![entry_at_log(6)]
            },
    )
}

/// The host's one piece of work: it read the token.
pub open spec fn read_token() -> HostWorkEntry {
    HostWorkEntry::Read { src: MemRange { device: host(), base: 2304, len: 1 }, bytes: seq![1u8] }
}

/// What the host's work was, by its log's entries.
pub open spec fn host_ran() -> IMap<(DeviceId, int), HostWorkEntry> {
    IMap::empty().insert((host(), 0int), read_token())
}

// ---------------------------------------------------------------- Steps
/// The edge between the rows of the prompt.
pub open spec fn next() -> EdgeId {
    EdgeId(0)
}

/// The edge to the load step.
pub open spec fn load() -> EdgeId {
    EdgeId(1)
}

/// The edge to the picture's step.
pub open spec fn to_picture() -> EdgeId {
    EdgeId(2)
}

/// The step whose picture the rows of the prompt read.
pub open spec fn picture_step() -> StepId {
    StepId(1)
}

/// Step `s`'s stage.
pub open spec fn stage_of(s: nat) -> StageId {
    if s == 0 {
        StageId(2)
    } else if s == 1 {
        StageId(3)
    } else if s < 4 {
        StageId(1)
    } else {
        StageId(0)
    }
}

/// Step `s`'s parent on edge `e`.
pub open spec fn parent_of(s: nat, e: EdgeId) -> Option<StepId> {
    if e == next() && 3 <= s < 5 {
        Some(StepId((s - 1) as nat))
    } else if e == load() && 1 <= s < 5 {
        Some(StepId(0))
    } else if e == to_picture() && 2 <= s < 4 {
        Some(picture_step())
    } else {
        None
    }
}

/// The last step that is computed together with step `s`.
pub open spec fn last_of(s: nat) -> StepId {
    if s == 2 {
        StepId(3)
    } else {
        StepId(s)
    }
}

/// Step `s`.
pub open spec fn step_at(s: nat) -> Step {
    Step {
        stage: stage_of(s),
        parents: IMap::new(|e: EdgeId| parent_of(s, e) is Some, |e: EdgeId| parent_of(s, e)->0),
        last: last_of(s),
    }
}

/// **The graph of steps**: 0 the load, 1 the picture, 2 and 3 its places in the prompt, 4 the word
/// behind them.
pub open spec fn step_graph() -> StepGraph {
    StepGraph { steps: Seq::new(5, |s: int| step_at(s as nat)), group: next() }
}

/// The steps of record `k`.
pub open spec fn steps_of(k: nat) -> Seq<StepId> {
    if k < 2 {
        seq![StepId(k)]
    } else {
        seq![StepId(2), StepId(3), StepId(4)]
    }
}

/// The step that key `x` names in record `k`: the load, the picture's, and row `x` of the prompt.
pub open spec fn name_of(k: nat, x: ItemKey) -> Option<StepId> {
    if x == (ItemKey { group: -1, index: 0 }) {
        Some(StepId(0))
    } else if k >= 1 && x == (ItemKey { group: -5, index: 0 }) {
        Some(picture_step())
    } else if k == 2 && x.group == -2 && 0 <= x.index < 3 {
        Some(StepId((2 + x.index) as nat))
    } else {
        None
    }
}

/// Record `k`'s names.
pub open spec fn names(k: nat) -> Names {
    IMap::new(|x: ItemKey| name_of(k, x) is Some, |x: ItemKey| name_of(k, x)->0)
}

/// Record `k` as it was submitted.
pub open spec fn submitted(k: nat) -> SubmittedInvocation {
    SubmittedInvocation { steps: steps_of(k), plan: k, args: args(), names: names(k) }
}

/// The records as they were submitted.
pub open spec fn submitted_all() -> Seq<SubmittedInvocation> {
    Seq::new(n_plans(), |k: int| submitted(k as nat))
}

/// The value that unit `c` computed for item `i`: the numbers that it left in its buffer.
pub open spec fn computed(c: nat, i: int) -> Tensor {
    let p = output_at(c);
    Seq::new(p.elems as nat, |e: int| number(p.buf, count_at(p.cell, i, 0, e)) as int as real)
}

/// What unit `u` of record `k` computed inside.
pub open spec fn body_of(k: nat, u: int) -> IMap<(int, int), Tensor> {
    let c = call_no(k, u as nat);
    IMap::new(
        |x: (int, int)| computes(c) && 0 <= x.0 < n_items(c) && x.1 == 0,
        |x: (int, int)| computed(c, x.0),
    )
}

/// Unit `u` of record `k`.
pub open spec fn unit_at(k: nat, u: int) -> UnitEvent {
    UnitEvent {
        args: args(),
        events: seq![event(call_no(k, u as nat))],
        body_values: body_of(k, u),
    }
}

/// Record `k`.
pub open spec fn invocation_at(k: nat) -> PlanInvocation {
    PlanInvocation {
        steps: steps_of(k),
        plan: k,
        args: args(),
        names: names(k),
        units: Seq::new(n_units(k), |u: int| unit_at(k, u)),
    }
}

/// The value from outside at `v`: the words of the prompt, and the picture at its own step.
pub open spec fn from_outside(v: ValueId) -> Option<Tensor> {
    if v.node == node(0) && v.step == StepId(2) {
        Some(seq![2real])
    } else if v.node == node(0) && v.step == StepId(3) {
        Some(seq![3real])
    } else if v.node == node(0) && v.step == StepId(4) {
        Some(seq![1real])
    } else if v.node == node(1) && v.step == picture_step() {
        Some(seq![5real, 6real])
    } else {
        None
    }
}

/// All of them.
pub open spec fn ingress() -> IMap<ValueId, Tensor> {
    IMap::new(|v: ValueId| from_outside(v) is Some, |v: ValueId| from_outside(v)->0)
}

/// The token that came back.
pub open spec fn emission() -> Emission {
    Emission {
        value: ValueId { step: StepId(4), node: node(6) },
        out: seq![1real],
        invocation: 2,
        via: 0,
        read: ref_of(6),
    }
}

/// **The run.**
pub open spec fn run() -> Run {
    Run {
        step_graph: step_graph(),
        invocations: Seq::new(n_plans(), |k: int| invocation_at(k as nat)),
        ingress: ingress(),
        weights: IMap::new(|n: GraphNodeId| n == node(2), |n: GraphNodeId| seq![1real, 2real]),
        engine_fed: ISet::empty(),
        emitted: seq![emission()],
        trace: device_trace(),
        logs: logs(),
        sid: 0,
        captured: IMap::empty(),
        given: seq![(gpu(), 256int, 2048nat)],
    }
}

// ---------------------------------------------------------------- Its parts
/// Operation `i` in the trace and in its record.
proof fn lemma_op_there(i: nat)
    requires
        i < n_calls(),
    ensures
        run().trace.ops.len() == n_calls() && run().trace.ops[i as int] == op(i) && op_ref(op(i))
            == ref_of(i) && finished(op(i)),
        record_of(i) < n_plans() && unit_of(i) < n_units(record_of(i)) && call_no(
            record_of(i),
            unit_of(i),
        ) == i,
        run().invocations.len() == n_plans() && run().invocations[record_of(i) as int]
            == invocation_at(record_of(i)),
        run().invocations[record_of(i) as int].units[unit_of(i) as int] == unit_at(
            record_of(i),
            unit_of(i) as int,
        ),
        run().invocations[record_of(i) as int].units[unit_of(i) as int].events[0] == event(i),
        contract_of(deployment(), record_of(i), unit_of(i) as int) == contract(i) && contract(
            i,
        ).events[0] == call(i),
{
    lemma_unit(record_of(i), unit_of(i) as int);
}

/// Operation `i` is in the trace, and is the one event of its unit.
pub proof fn lemma_op(i: nat)
    requires
        i < n_calls(),
    ensures
        run().trace.ops.len() == n_calls() && run().trace.ops[i as int] == op(i) && op_ref(op(i))
            == ref_of(i) && finished(op(i)),
        record_of(i) < n_plans() && unit_of(i) < n_units(record_of(i)) && call_no(
            record_of(i),
            unit_of(i),
        ) == i,
        run().invocations.len() == n_plans() && run().invocations[record_of(i) as int]
            == invocation_at(record_of(i)),
        run().invocations[record_of(i) as int].units[unit_of(i) as int] == unit_at(
            record_of(i),
            unit_of(i) as int,
        ),
        run().invocations[record_of(i) as int].units[unit_of(i) as int].events[0] == event(i),
        contract_of(deployment(), record_of(i), unit_of(i) as int) == contract(i) && contract(
            i,
        ).events[0] == call(i),
        is_event(deployment(), run(), ref_of(i)) && event_of(deployment(), run(), ref_of(i))
            == call(i),
        forall|x: DeviceId| #[trigger]
            parts(deployment(), run(), ref_of(i)).contains(x) <==> x == row_of(i),
{
    lemma_op_there(i);
    crate::events::lemma_launch(i);
}

/// The same of all operations at once.
pub proof fn lemma_ops()
    ensures
        run().trace.ops.len() == n_calls() && run().invocations.len() == n_plans(),
        forall|i: int|
            0 <= i < n_calls() ==> {
                let o = #[trigger] run().trace.ops[i];
                &&& o == op(i as nat) && op_ref(o) == ref_of(i as nat) && finished(o)
                    && o.unfinished == ISet::<DeviceId>::empty()
                &&& o.step < n_plans() && run().invocations[o.step as int] == invocation_at(o.step)
                    && o.unit < n_units(o.step) && o.local == 0 && o.plan == invocation_at(
                    o.step,
                ).plan
                &&& invocation_at(o.step).units.len() == n_units(o.step) && invocation_at(
                    o.step,
                ).units[o.unit as int].events.len() == 1
            },
        forall|i: int, x: DeviceId|
            0 <= i < n_calls() ==> (#[trigger] parts(
                deployment(),
                run(),
                op_ref(run().trace.ops[i]),
            ).contains(x) <==> x == row_of(i as nat)),
        forall|i: int, j: int|
            0 <= i < j < n_calls() ==> op_ref(#[trigger] run().trace.ops[i]) != op_ref(
                #[trigger] run().trace.ops[j],
            ),
{
    lemma_op(0);
    assert forall|i: int| 0 <= i < n_calls() implies #[trigger] run().trace.ops[i] == op(i as nat)
        && op_ref(op(i as nat)) == ref_of(i as nat) by {
        lemma_op(i as nat);
    }
    assert forall|i: int, x: DeviceId| 0 <= i < n_calls() implies (#[trigger] parts(
        deployment(),
        run(),
        op_ref(run().trace.ops[i]),
    ).contains(x) <==> x == row_of(i as nat)) by {
        lemma_op(i as nat);
    }
}

/// An event of the run is an operation's.
pub proof fn lemma_ref(e: EventRef) -> (i: nat)
    requires
        is_event(deployment(), run(), e),
    ensures
        i < n_calls() && e == ref_of(i),
{
    lemma_unit(e.step, e.unit as int);
    let i = call_no(e.step, e.unit);
    i
}

/// The order of the names is that of the operations.
pub proof fn lemma_ref_order(i: nat, j: nat)
    requires
        i < n_calls() && j < n_calls(),
    ensures
        ref_lt(ref_of(i), ref_of(j)) <==> i < j,
        ref_of(i) == ref_of(j) <==> i == j,
{
}

/// **An operation changes the buffer that it writes and nothing else**, and it is that buffer's
/// writer.
pub proof fn lemma_event(i: nat)
    requires
        i < n_calls(),
    ensures
        placed(args()),
        event(i).stores == if i < 6 {
            bytes_of(args(), output_at(i).buf)
        } else {
            ISet::<Addr>::empty()
        },
        same_outside(mem(i), mem(i + 1), event(i).stores),
        i < 6 ==> writer(output_at(i).buf) == Some(i),
        i == 6 ==> mem(7) == mem(6) && event(6).loads == byte_range(start(8), 1),
        apply(mem(i), event(i)) == mem(i + 1),
{
    assert(placed(args()));
    crate::events::lemma_event_bytes(i, mem(i), args());
    assert forall|x: Addr| !(#[trigger] event(i).stores.contains(x)) implies byte_before(i, x)
        == byte_before(i + 1, x) by {
        let b = (x.offset / 256 - 1) as nat;
        if 256 <= x.offset < 256 * 10 && in_buffer(x, b) && writer(b) == Some(i) {
            assert(i < 6 && b == output_at(i).buf);
            assert(args().base[BufferId(b)] == start(b));
            assert(event(i).stores.contains(x));
        }
    }
    if i == 6 {
        assert forall|x: Addr| byte_before(6, x) == #[trigger] byte_before(7, x) by {
            assert(!event(6).stores.contains(x));
        }
        assert(mem(7).bytes =~= mem(6).bytes);
        assert forall|x: Addr| #[trigger]
            event(6).loads.contains(x) <==> byte_range(start(8), 1).contains(x) by {
            assert(read_at(6, 0).buf == 8);
            assert(args().base[BufferId(8)] == start(8));
            assert(bytes_of(args(), read_at(6, 0).buf) == byte_range(start(8), 1));
        }
        assert(event(6).loads =~= byte_range(start(8), 1));
    }
    assert(apply(mem(i), event(i)).bytes =~= mem(i + 1).bytes);
}

} // verus!
