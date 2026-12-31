//! The run: three records, seven events, one after the other.
//!
//! | Event | Record, unit | What it does |
//! |---|---|---|
//! | 0, 1 | 0: units 0, 1 | the host copies the weight to its slot; the GPU copies the slot to W |
//! | 2, 3 | 1: units 0, 1 | the same with the prompt, to P |
//! | 4 | 2: unit 0 | the round |
//! | 5 | 2: unit 1 | the GPU copies B to the outbox |
//! | 6 | 2: unit 2 | the reading host reads the outbox |
//!
//! The weight is `[1, 0, 0, 0, 2, 0]` and the prompt `[1]`. The ids are `[1, 2, 2]`, the logits
//! `[2, 1, 1, 1, 3, 1]`, and the block after the round is `[2, 1]`: **place 1 is filled while place
//! 0 is still masked.** The round after it, which is not run, would fill place 0.
//!
//! **Memory.** At first the two sources hold what a client and the checkpoint gave, and every other
//! byte is 7. An event stores what its contract says and nothing else, so a store that is missing
//! leaves 7s, which are no id. The two sources are not memory made at open: each has a name, at an
//! address after all of that memory (from 9728 on). Rows 0 to 2 share one range of addresses. The
//! order is verified startup's: on the GPU what a request slot keeps, then the weight; on the host
//! the prompt's slot, the two outboxes, the weight's slot.
//!
//! **Logs.** One stream a row. A call holds the completions that the runner's call holds and no
//! ticket: an upload that of the fill before it, the round's two GPU calls that of the latest fill,
//! the host's read that of its copy. A note follows each upload, the copy to the host and the
//! host's read, once its end was seen; the row that fills has none, and the round is known to be
//! over by the copy after it.
use crate::model::*;
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::block::graph::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Values
/// The weight.
pub open spec fn weight_nums() -> Seq<nat> {
    seq![1, 0, 0, 0, 2, 0]
}

/// The prompt: one word.
pub open spec fn prompt_nums() -> Seq<nat> {
    seq![1]
}

/// The block that the round leaves: a mask, then token 1.
pub open spec fn block_nums() -> Seq<nat> {
    seq![2, 1]
}

/// Whole numbers as a value of the graph.
pub open spec fn tensor(ns: Seq<nat>) -> Tensor {
    ns.map_values(|n: nat| (n as int) as real)
}

/// The ids of the round.
pub open spec fn ids_nums() -> Seq<nat> {
    seq![1, 2, 2]
}

// The logits of the round.
pub open spec fn logit_nums() -> Seq<nat> {
    seq![2, 1, 1, 1, 3, 1]
}

// ---------------------------------------------------------------- Memory
/// A place that holds numbers from some event on.
pub ghost struct BlockPlace {
    /// Its row.
    pub row: nat,
    /// Its first byte.
    pub first: int,
    /// The numbers.
    pub nums: Seq<nat>,
    /// The number of events that have run when it holds them.
    pub since: nat,
}

/// The eight places: the weight's source, slot and W; the prompt's source, slot and P; B; the
/// outbox.
pub open spec fn place_at(i: nat) -> BlockPlace {
    if i == 0 {
        BlockPlace { row: 0, first: 9728, nums: weight_nums(), since: 0 }
    } else if i == 1 {
        BlockPlace { row: 0, first: 8960, nums: weight_nums(), since: 1 }
    } else if i == 2 {
        BlockPlace { row: 1, first: 4608, nums: weight_nums(), since: 2 }
    } else if i == 3 {
        BlockPlace { row: 0, first: 9984, nums: prompt_nums(), since: 0 }
    } else if i == 4 {
        BlockPlace { row: 0, first: 8192, nums: prompt_nums(), since: 3 }
    } else if i == 5 {
        BlockPlace { row: 1, first: 4096, nums: prompt_nums(), since: 4 }
    } else if i == 6 {
        BlockPlace { row: 1, first: 4352, nums: block_nums(), since: 5 }
    } else {
        BlockPlace { row: 2, first: 8448, nums: block_nums(), since: 6 }
    }
}

/// `x` is a byte of place `i`.
pub open spec fn in_place(x: Addr, i: nat) -> bool {
    let p = place_at(i);
    i < 8 && x.device == DeviceId(p.row) && p.first <= x.offset < p.first + 4 * p.nums.len()
}

/// The bytes of place `i`.
pub open spec fn place_bytes(i: nat) -> ISet<Addr> {
    ISet::new(|x: Addr| in_place(x, i))
}

/// Byte `o` of the numbers `ns`, four bytes each, the least first. Every number is below 256.
pub open spec fn byte_of(ns: Seq<nat>, o: int) -> u8 {
    if o % 4 == 0 {
        ns[o / 4] as u8
    } else {
        0u8
    }
}

/// Byte `b` of the number `v` in the weight's format. The weight has only 0, 1 and 2.
pub open spec fn real_byte(v: nat, b: int) -> u8 {
    if v == 1 && b == 2 {
        0x80u8
    } else if v == 1 && b == 3 {
        0x3Fu8
    } else if v == 2 && b == 3 {
        0x40u8
    } else {
        0u8
    }
}

/// Byte `o` of place `i`: the weight's three places are in its format, the others hold words.
pub open spec fn place_byte(i: nat, o: int) -> u8 {
    if i < 3 {
        real_byte(place_at(i).nums[o / 4], o % 4)
    } else {
        byte_of(place_at(i).nums, o)
    }
}

/// The place that byte `x` lies in, if any.
pub open spec fn place_of(x: Addr) -> Option<nat> {
    if in_place(x, 0) {
        Some(0)
    } else if in_place(x, 1) {
        Some(1)
    } else if in_place(x, 2) {
        Some(2)
    } else if in_place(x, 3) {
        Some(3)
    } else if in_place(x, 4) {
        Some(4)
    } else if in_place(x, 5) {
        Some(5)
    } else if in_place(x, 6) {
        Some(6)
    } else if in_place(x, 7) {
        Some(7)
    } else {
        None
    }
}

/// Byte `x` once `n` events have run.
pub open spec fn byte_at(n: nat, x: Addr) -> u8 {
    match place_of(x) {
        Some(i) => if place_at(i).since <= n {
            place_byte(i, x.offset - place_at(i).first)
        } else {
            7u8
        },
        None => 7u8,
    }
}

/// Memory once `n` events have run. Opaque: read through `lemma_run_mem`.
#[verifier::opaque]
pub open spec fn run_mem(n: nat) -> Mem {
    Mem { bytes: IMap::new(|x: Addr| true, |x: Addr| byte_at(n, x)) }
}

/// No byte is in two places.
pub proof fn lemma_places_apart(x: Addr, i: nat, j: nat)
    requires
        in_place(x, i) && in_place(x, j),
    ensures
        i == j,
{
}

/// `place_of` names the one place of a byte.
pub proof fn lemma_place_of(x: Addr)
    ensures
        forall|i: nat| #[trigger] in_place(x, i) <==> place_of(x) == Some(i),
{
    assert forall|i: nat| #[trigger] in_place(x, i) implies place_of(x) == Some(i) by {
        lemma_places_apart(x, place_of(x)->0, i);
    }
}

/// What memory holds at a byte: the number of its place once that is written, and 7 otherwise.
pub proof fn lemma_run_mem(n: nat, x: Addr)
    ensures
        run_mem(n).bytes.contains_key(x),
        forall|i: nat| #[trigger]
            in_place(x, i) && place_at(i).since <= n ==> run_mem(n).bytes[x] == place_byte(
                i,
                x.offset - place_at(i).first,
            ),
        (forall|i: nat| #[trigger] in_place(x, i) ==> n < place_at(i).since) ==> run_mem(n).bytes[x]
            == 7u8,
{
    reveal(run_mem);
    lemma_place_of(x);
    if let Some(i) = place_of(x) {
        assert(in_place(x, i));
    }
}

// ---------------------------------------------------------------- Events
/// The record, unit and row of event `j`.
pub open spec fn event_ref(j: nat) -> EventRef {
    if j < 2 {
        EventRef { step: 0, unit: j, local: 0 }
    } else if j < 4 {
        EventRef { step: 1, unit: (j - 2) as nat, local: 0 }
    } else {
        EventRef { step: 2, unit: (j - 4) as nat, local: 0 }
    }
}

// The device row that runs event `j`.
pub open spec fn event_row(j: nat) -> nat {
    if j == 0 || j == 2 {
        0
    } else if j == 6 {
        2
    } else {
        1
    }
}

/// The plan of record `k`: the load, a request's input, a round.
pub open spec fn plan_of(k: nat) -> nat {
    if k == 0 {
        2
    } else if k == 1 {
        0
    } else {
        1
    }
}

/// The event of unit `u` of record `k`.
pub open spec fn event_no(k: nat, u: nat) -> nat {
    2 * k + u
}

/// What event `j` loads, by place. An upload loads nothing: the host staged its bytes when it was
/// handed over.
pub open spec fn loads_place(j: nat, i: nat) -> bool {
    ||| j == 0 && i == 0
    ||| j == 2 && i == 3
    ||| j == 4 && (i == 2 || i == 5)
    ||| j == 5 && i == 6
    ||| j == 6 && i == 7
}

/// What event `j` did: it stored every byte of the places that hold their numbers from it on.
pub open spec fn run_event(j: nat) -> EventExecution {
    EventExecution {
        m0: run_mem(j),
        m1: run_mem(j + 1),
        loads: ISet::new(|x: Addr| exists|i: nat| loads_place(j, i) && #[trigger] in_place(x, i)),
        stores: ISet::new(
            |x: Addr| exists|i: nat| place_at(i).since == j + 1 && #[trigger] in_place(x, i),
        ),
    }
}

// ---------------------------------------------------------------- Records
/// The first byte of buffer `b` in record `k`.
pub open spec fn base_at(k: nat, b: nat) -> Addr {
    let i: nat = if b == 0 {
        2
    } else if b == 1 {
        5
    } else if b == 2 {
        6
    } else if k == 0 {
        (b - 3) as nat
    } else if k == 1 {
        b
    } else {
        7
    };
    Addr { device: DeviceId(place_at(i).row), offset: place_at(i).first }
}

/// The arguments of record `k`: one round, one prompt word, no round before, request slot 0.
pub open spec fn run_args(k: nat) -> Args {
    Args {
        ints: IMap::new(
            |p: ParamId| p.0 < params_of(plan_of(k)),
            |p: ParamId|
                if p.0 < 2 {
                    1int
                } else {
                    0int
                },
        ),
        base: IMap::new(|b: BufferId| b.0 < buffers_of(plan_of(k)), |b: BufferId| base_at(k, b.0)),
    }
}

/// A step's key.
pub open spec fn key(g: int, x: int) -> ItemKey {
    ItemKey { group: g, index: x }
}

/// The names of record `k`: the load step, then the request's one input step, then the record's
/// round. No key names a round before.
pub open spec fn run_names(k: nat) -> Names {
    let load = IMap::empty().insert(key(-1, 0), StepId(0));
    if k == 0 {
        load
    } else if k == 1 {
        load.insert(key(0, 0), StepId(1))
    } else {
        load.insert(key(0, 0), StepId(1)).insert(key(-2, 0), StepId(2))
    }
}

/// What the round's kernel computed: the ids, the logits, the block.
pub open spec fn body_at(b: int) -> Tensor {
    if b == 0 {
        tensor(ids_nums())
    } else if b == 1 {
        tensor(logit_nums())
    } else {
        tensor(block_nums())
    }
}

/// Unit `u` of record `k`.
pub open spec fn run_unit(k: nat, u: nat) -> UnitEvent {
    UnitEvent {
        args: run_args(k),
        events: seq![run_event(event_no(k, u))],
        body_values: IMap::new(
            |q: (int, int)| k == 2 && u == 0 && q.0 == 0 && 0 <= q.1 < 3,
            |q: (int, int)| body_at(q.1),
        ),
    }
}

/// How many units record `k` has.
pub open spec fn units_of(k: nat) -> nat {
    if k == 2 {
        3
    } else {
        2
    }
}

/// Record `k`, which runs step `k`.
pub open spec fn run_invocation(k: nat) -> PlanInvocation {
    PlanInvocation {
        steps: seq![StepId(k)],
        plan: plan_of(k),
        args: run_args(k),
        names: run_names(k),
        units: Seq::new(units_of(k), |u: int| run_unit(k, u as nat)),
    }
}

/// The steps: the load; the request's prompt token; its first round, which follows the token on the
/// prompt edge and no round.
pub open spec fn run_step_graph() -> StepGraph {
    let load = IMap::empty().insert(load_edge(), StepId(0));
    StepGraph {
        steps: seq![
            Step { stage: load_stage(), parents: IMap::empty(), last: StepId(0) },
            Step { stage: prompt_stage(), parents: load, last: StepId(1) },
            Step {
                stage: round_stage(),
                parents: load.insert(prompt_edge(), StepId(1)),
                last: StepId(2),
            },
        ],
        group: prompt_edge(),
    }
}

// ---------------------------------------------------------------- What the calls received
/// The launch of event `j`.
pub open spec fn launch_at(j: nat) -> Launch {
    contract_at(contract_no(j)).events[0].launches[0]
}

/// The contract of event `j`.
pub open spec fn contract_no(j: nat) -> nat {
    if j < 2 {
        5 + j
    } else {
        (j - 2) as nat
    }
}

/// Each dimension is one.
pub open spec fn ones(dims: Seq<Affine>) -> Seq<int> {
    Seq::new(dims.len(), |g: int| 1int)
}

/// What the call of event `j` received. Opaque: only the proof that a call is its launch opens it.
#[verifier::opaque]
pub open spec fn sent_at(j: nat) -> Sent {
    let l = launch_at(j);
    Sent {
        code: l.digest,
        words: received(l, run_args(event_ref(j).step), run_mem(j)),
        grid: ones(l.grid),
        block: ones(l.block),
        comm: None,
    }
}

/// The bytes that the host staged for event `j`: an upload's target as it leaves it. Opaque:
/// `lemma_staged_of`.
#[verifier::opaque]
pub open spec fn staged_of(j: nat) -> Option<Mem> {
    if j == 1 || j == 3 {
        Some(
            Mem {
                bytes: IMap::new(
                    |x: Addr| run_event(j).stores.contains(x),
                    |x: Addr| run_mem(j + 1).bytes[x],
                ),
            },
        )
    } else {
        None
    }
}

/// Event `j` as the device ran it.
pub open spec fn run_op(j: nat) -> DeviceOp {
    let e = event_ref(j);
    DeviceOp {
        step: e.step,
        plan: plan_of(e.step),
        unit: e.unit,
        local: 0,
        sent: IMap::empty().insert(0nat, sent_at(j)),
        staged: staged_of(j),
        event: run_event(j),
        unfinished: ISet::empty(),
    }
}

// ---------------------------------------------------------------- Logs
/// The number of event `j`'s entry: one more than the largest in its row's log and in the
/// completions that its call holds. So two rows may have one number.
pub open spec fn num_of(j: nat) -> nat {
    if j == 0 {
        1
    } else if j < 3 {
        2
    } else if j == 3 {
        4
    } else {
        (j + 2) as nat
    }
}

/// The completion of event `j`, as the token of the call that saw it.
pub open spec fn done_of(j: nat) -> Know {
    Know::Done(0, num_of(j), event_ref(j), DeviceId(event_row(j)))
}

/// The event whose completion the call of event `j` held, if any.
pub open spec fn held_by(j: nat) -> Option<nat> {
    if j == 0 || j == 2 {
        None
    } else if j == 1 {
        Some(0)
    } else if j < 6 {
        Some(2)
    } else {
        Some(5)
    }
}

/// The entry of event `j`.
pub open spec fn op_entry(j: nat) -> Submission {
    Submission::Op {
        at: event_ref(j),
        num: num_of(j),
        stream: 0,
        sent: seq![sent_at(j)],
        staged: staged_of(j),
        waits: match held_by(j) {
            Some(i) => ISet::empty().insert(
                Wait::HostObserved(event_ref(i), DeviceId(event_row(i))),
            ),
            None => ISet::empty(),
        },
        known: match held_by(j) {
            Some(i) => ISet::empty().insert(done_of(i)),
            None => ISet::empty(),
        },
    }
}

/// Note `num` that event `j`, its row's last so far, finished.
pub open spec fn saw_entry(num: nat, j: nat) -> Submission {
    Submission::Saw { refs: ISet::empty(), num, known: ISet::empty().insert(done_of(j)) }
}

/// How many entries row `x` has.
pub open spec fn row_len(x: nat) -> nat {
    if x == 1 {
        7
    } else {
        2
    }
}

/// The event that entry `n` of row `x` is of: its own, or the one that it notes.
pub open spec fn event_at(x: nat, n: nat) -> nat {
    if x == 0 {
        2 * n
    } else if x == 2 {
        6
    } else if n < 2 {
        1
    } else if n < 4 {
        3
    } else if n == 4 {
        4
    } else {
        5
    }
}

/// Entry `n` of row `x` is a note: the session writes one when it has seen the end of an upload, of
/// a copy to the host, and of a host read.
pub open spec fn is_note(x: nat, n: nat) -> bool {
    (x == 1 && (n == 1 || n == 3 || n == 6)) || (x == 2 && n == 1)
}

/// The number of the note after event `j`.
pub open spec fn note_num(j: nat) -> nat {
    num_of(j) + 1
}

/// Entry `n` of row `x`.
pub open spec fn entry_at(x: nat, n: nat) -> Submission {
    if is_note(x, n) {
        saw_entry(note_num(event_at(x, n)), event_at(x, n))
    } else {
        op_entry(event_at(x, n))
    }
}

/// The log of row `x`. Opaque: read through `lemma_row_at`.
#[verifier::opaque]
pub open spec fn row_log(x: nat) -> SubmitLog {
    Seq::new(row_len(x), |n: int| entry_at(x, n as nat))
}

pub proof fn lemma_row_at(x: nat)
    ensures
        row_log(x).len() == row_len(x),
        forall|n: int| 0 <= n < row_len(x) ==> #[trigger] row_log(x)[n] == entry_at(x, n as nat),
{
    reveal(row_log);
}

/// Only the two uploads are staged.
pub proof fn lemma_staged_of(j: nat)
    ensures
        staged_of(j) is Some <==> j == 1 || j == 3,
        staged_of(j) matches Some(b) ==> b.bytes == IMap::new(
            |x: Addr| run_event(j).stores.contains(x),
            |x: Addr| run_mem(j + 1).bytes[x],
        ),
{
    reveal(staged_of);
}

// ---------------------------------------------------------------- The run
/// The one output: the block of the round, read off the outbox.
pub open spec fn block_emission() -> Emission {
    Emission {
        value: ValueId { step: StepId(2), node: node(4) },
        out: tensor(block_nums()),
        invocation: 2,
        via: 3,
        read: event_ref(6),
    }
}

/// The run. Opaque: read through `lemma_block_run`.
#[verifier::opaque]
pub open spec fn block_run() -> Run {
    Run {
        step_graph: run_step_graph(),
        invocations: seq![run_invocation(0), run_invocation(1), run_invocation(2)],
        ingress: IMap::empty().insert(
            ValueId { step: StepId(1), node: node(0) },
            tensor(prompt_nums()),
        ),
        weights: IMap::empty().insert(node(2), tensor(weight_nums())),
        engine_fed: ISet::empty(),
        emitted: seq![block_emission()],
        trace: DeviceTrace { mem0: run_mem(0), ops: Seq::new(7, |j: int| run_op(j as nat)) },
        logs: IMap::new(|x: DeviceId| x.0 < 3, |x: DeviceId| row_log(x.0)),
        sid: 0,
        captured: IMap::empty(),
        given: seq![
            (DeviceId(1), 4096int, 256nat),
            (DeviceId(1), 4352int, 256nat),
            (DeviceId(1), 4608int, 24nat),
        ],
    }
}

pub proof fn lemma_block_run()
    ensures
        block_run().step_graph == run_step_graph(),
        block_run().invocations == seq![run_invocation(0), run_invocation(1), run_invocation(2)],
        block_run().emitted == seq![block_emission()],
        block_run().trace.mem0 == run_mem(0) && block_run().trace.ops.len() == 7,
        forall|j: int| 0 <= j < 7 ==> #[trigger] block_run().trace.ops[j] == run_op(j as nat),
        forall|x: DeviceId| #[trigger] block_run().logs.contains_key(x) <==> x.0 < 3,
        forall|x: DeviceId| x.0 < 3 ==> #[trigger] block_run().logs[x] == row_log(x.0),
        block_run().sid == 0 && block_run().engine_fed == ISet::<ValueId>::empty(),
{
    reveal(block_run);
}

} // verus!
