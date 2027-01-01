//! **The run as the core reads it**: the records with their arguments and names, the trace, and
//! what each vendor call received, over the events and the memory of `run`. What the calls received
//! is written out, and not read off the plans: that it is what the plans ask for is a lemma's to
//! say.
#[cfg(verus_keep_ghost)]
use {
    coral_decode_rules::block::graph::{
        load_edge, load_stage, prompt_edge, prompt_stage, round_edge, round_stage,
    },
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*,
    coral_spec::model::graph::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    super::deploy::{code, round_code},
    super::run::*,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The names of the graph
/// Node `n` of the reference graph, which no rewrite changed.
pub open spec fn node(n: nat) -> GraphNodeId {
    GraphNodeId { base: n, sub: 0 }
}

/// The value of node `n` at step `s`.
pub open spec fn value_at(s: nat, n: nat) -> ValueId {
    ValueId { step: StepId(s), node: node(n) }
}

// ---------------------------------------------------------------- Arguments and names
/// How many buffers record `k`'s plan has.
pub open spec fn n_buffers(k: nat) -> nat {
    if k < 2 {
        5
    } else {
        4
    }
}

/// The slot that record `k` puts buffer `b` at: W (0), P (1), B (2); then a round's outbox (3), or
/// the source (3) and the staging slot (4).
pub open spec fn slot_at(k: nat, b: nat) -> nat {
    if b == 0 {
        16
    } else if b == 1 {
        17
    } else if b == 2 {
        18
    } else if k >= 2 {
        outbox_of(k)
    } else if b == 3 {
        name_slot(k)
    } else if k == 0 {
        35
    } else {
        32
    }
}

/// The numbers of record `k`: one round or load (0), one prompt token (1), the rounds before it
/// that it reads (2), and the request slot (3). The load has the first alone.
pub open spec fn run_ints(k: nat) -> IMap<ParamId, int> {
    IMap::new(
        |p: ParamId| p.0 < 1 || k > 0 && p.0 < 4,
        |p: ParamId|
            if p.0 < 2 || p.0 == 2 && k == 3 {
                1int
            } else {
                0int
            },
    )
}

/// Record `k`'s arguments. Opaque: `lemma_run_args`.
#[verifier::opaque]
pub open spec fn run_args(k: nat) -> Args {
    Args {
        ints: run_ints(k),
        base: IMap::new(|b: BufferId| b.0 < n_buffers(k), |b: BufferId| slot_addr(slot_at(k, b.0))),
    }
}

/// Record `k`'s numbers, and where its buffers are.
pub proof fn lemma_run_args(k: nat)
    ensures
        run_args(k).ints == run_ints(k),
        forall|b: BufferId| #[trigger] run_args(k).base.contains_key(b) <==> b.0 < n_buffers(k),
        forall|b: BufferId|
            b.0 < n_buffers(k) ==> #[trigger] run_args(k).base[b] == slot_addr(slot_at(k, b.0)),
{
    reveal(run_args);
}

/// The key of the load step.
pub open spec fn load_key() -> ItemKey {
    ItemKey { group: -1, index: 0 }
}

/// The key of the request's prompt token.
pub open spec fn prompt_key() -> ItemKey {
    ItemKey { group: 0, index: 0 }
}

/// The key of the record's round.
pub open spec fn round_key() -> ItemKey {
    ItemKey { group: -2, index: 0 }
}

/// The key of the round before the record's round.
pub open spec fn before_key() -> ItemKey {
    ItemKey { group: -3, index: 0 }
}

/// Record `k`'s names: the load; the prompt's step; the round's own step; and the round before, of
/// the second round.
pub open spec fn run_names(k: nat) -> Names {
    let load = IMap::empty().insert(load_key(), StepId(0));
    let prompt = load.insert(prompt_key(), StepId(1));
    if k == 0 {
        load
    } else if k == 1 {
        prompt
    } else if k == 2 {
        prompt.insert(round_key(), StepId(2))
    } else {
        prompt.insert(round_key(), StepId(3)).insert(before_key(), StepId(2))
    }
}

// ---------------------------------------------------------------- What an event names
/// The host row that the call of event `j` copies from or to. `None`: it is no copy between a host
/// and the GPU.
pub open spec fn peer_of(j: nat) -> Option<DeviceId> {
    if is_upload_at(j) {
        Some(DeviceId(0))
    } else if j == 5 || j == 8 {
        Some(DeviceId(2))
    } else {
        None
    }
}

/// Event `j` names buffer `b` of its plan.
pub open spec fn names_buffer(j: nat, b: nat) -> bool {
    if is_fill_at(j) {
        b == 3 || b == 4
    } else if is_upload_at(j) {
        b == 4 || b == written_buffer(j)
    } else if unit_of(j) == 0 {
        b < 3
    } else if unit_of(j) == 1 {
        b == 2 || b == 3
    } else {
        b == 3
    }
}

/// The buffer that event `j` writes, if it writes one.
pub open spec fn written_buffer(j: nat) -> nat {
    if is_fill_at(j) {
        4
    } else if j == 1 {
        0
    } else if j == 3 {
        1
    } else if unit_of(j) == 0 {
        2
    } else {
        3
    }
}

/// The staging slot's buffer, which a fill writes and an upload reads.
pub open spec fn staging_buffer() -> nat {
    4
}

/// The buffer of the fill's source.
pub open spec fn source_buffer(k: nat) -> nat {
    3
}

// ---------------------------------------------------------------- What the calls received
/// A pointer to the start of slot `k`.
pub open spec fn at_slot(k: nat) -> SlotWord {
    SlotWord::Ptr(Some(slot_addr(k)))
}

/// The kernel's grid, and also its block: one thread in each of three dimensions.
pub open spec fn unit_shape() -> Seq<int> {
    seq![1int, 1int, 1int]
}

/// The slot that a copy, event `j`, reads: a fill its source, an upload its staging slot, the copy
/// to the host the block.
pub open spec fn copies_from(j: nat) -> nat {
    if is_fill_at(j) {
        name_slot(record_of(j))
    } else if is_upload_at(j) {
        slot_at(record_of(j), staging_buffer())
    } else {
        18
    }
}

/// **What the call of event `j` received**: a copy its two ends and the length; a round W, P, B,
/// the prompt's tokens and the rounds before it; the host's read nothing.
pub open spec fn sent_of(j: nat) -> Sent {
    let k = record_of(j);
    if k >= 2 && unit_of(j) == 0 {
        Sent {
            code: round_code(),
            words: seq![
                at_slot(16),
                at_slot(17),
                at_slot(18),
                SlotWord::Scalar(Some(1), 4),
                SlotWord::Scalar(Some(k - 2), 4),
            ],
            grid: unit_shape(),
            block: unit_shape(),
            comm: None,
        }
    } else if is_read_at(j) {
        Sent {
            code: code(0xc2),
            words: Seq::empty(),
            grid: Seq::empty(),
            block: Seq::empty(),
            comm: None,
        }
    } else {
        let to = writes_slot(j)->0;
        Sent {
            code: if is_fill_at(j) {
                code(0xc1)
            } else {
                code(0xc0)
            },
            words: seq![
                at_slot(copies_from(j)),
                at_slot(to),
                SlotWord::Scalar(Some(slot_size(to) as int), 8),
            ],
            grid: Seq::empty(),
            block: Seq::empty(),
            comm: None,
        }
    }
}

/// The calls of event `j`'s one part: one.
pub open spec fn part_sent(j: nat) -> Seq<Sent> {
    seq![sent_of(j)]
}

// ---------------------------------------------------------------- Units, records, trace
/// The ids that round `k` starts from: the prompt's token, then the block before it, or two masks.
pub open spec fn ids_of(k: nat) -> Tensor {
    if k == 2 {
        seq![1real, 2real, 2real]
    } else {
        seq![1real, 2real, 1real]
    }
}

/// Its logits: the weight plus the prompt's token. Both rounds have the same.
pub open spec fn logits_of(k: nat) -> Tensor {
    seq![2real, 1real, 1real, 1real, 3real, 1real]
}

/// The block that round `k` leaves: place 1 is filled first, place 0 by the next round.
pub open spec fn block_of(k: nat) -> Tensor {
    if k == 2 {
        seq![2real, 1real]
    } else {
        seq![0real, 1real]
    }
}

/// What unit `u` of record `k` computed: a round its ids, logits and block. No other unit computes.
pub open spec fn body_of(k: nat, u: nat) -> IMap<(int, int), Tensor> {
    IMap::new(
        |q: (int, int)| k >= 2 && u == 0 && q.0 == 0 && 0 <= q.1 < 3,
        |q: (int, int)|
            if q.1 == 0 {
                ids_of(k)
            } else if q.1 == 1 {
                logits_of(k)
            } else {
                block_of(k)
            },
    )
}

/// What a host row runs computes nothing.
pub proof fn lemma_host_computes_nothing(k: nat, u: nat)
    requires
        k < n_records() && u < n_units(k),
        row_of(event_at(k, u)) != DeviceId(1),
    ensures
        body_of(k, u) == IMap::<(int, int), Tensor>::empty(),
{
    lemma_unit_at(k, u);
    assert(body_of(k, u) =~= IMap::<(int, int), Tensor>::empty());
}

/// Unit `u` of record `k`. Opaque: `lemma_run_unit`.
#[verifier::opaque]
pub open spec fn run_unit(k: nat, u: nat) -> UnitEvent {
    UnitEvent {
        args: run_args(k),
        events: seq![step_event(event_at(k, u))],
        body_values: body_of(k, u),
    }
}

/// Unit `u` of record `k`, field by field.
pub proof fn lemma_run_unit(k: nat, u: nat)
    ensures
        run_unit(k, u).args == run_args(k),
        run_unit(k, u).events == seq![step_event(event_at(k, u))],
        run_unit(k, u).body_values == body_of(k, u),
{
    reveal(run_unit);
}

/// Record `k` runs step `k`.
pub open spec fn run_invocation(k: nat) -> PlanInvocation {
    PlanInvocation {
        steps: seq![StepId(k)],
        plan: plan_of(k),
        args: run_args(k),
        names: run_names(k),
        units: Seq::new(n_units(k), |u: int| run_unit(k, u as nat)),
    }
}

/// Event `j` as its row ran it, to the end.
pub open spec fn run_op(j: nat) -> DeviceOp {
    DeviceOp {
        step: record_of(j),
        plan: plan_of(record_of(j)),
        unit: unit_of(j),
        local: 0,
        sent: IMap::new(|l: nat| l < 1, |l: nat| sent_of(j)),
        staged: staged_of(j),
        unfinished: ISet::empty(),
        event: step_event(j),
    }
}

// ---------------------------------------------------------------- The values
/// The client's one value: the prompt's token, at step 1.
pub open spec fn run_ingress() -> IMap<ValueId, Tensor> {
    IMap::empty().insert(value_at(1, 0), seq![1real])
}

/// The weight.
pub open spec fn run_weights() -> IMap<GraphNodeId, Tensor> {
    IMap::empty().insert(node(2), seq![1real, 0real, 0real, 0real, 2real, 0real])
}

/// The output of round `k`: its block, which the host read from the outbox.
pub open spec fn run_emission(k: nat) -> Emission {
    Emission {
        value: value_at(k, 4),
        out: block_of(k),
        invocation: k,
        via: 3,
        read: EventRef { step: k, unit: 2, local: 0 },
    }
}

/// The steps: the load; the prompt's token; the first round, which follows the token on the prompt
/// edge; the second, which follows the first too.
pub open spec fn run_step_graph() -> StepGraph {
    let load = IMap::empty().insert(load_edge(), StepId(0));
    let prompt = load.insert(prompt_edge(), StepId(1));
    StepGraph {
        steps: seq![
            Step { stage: load_stage(), parents: IMap::empty(), last: StepId(0) },
            Step { stage: prompt_stage(), parents: load, last: StepId(1) },
            Step { stage: round_stage(), parents: prompt, last: StepId(2) },
            Step {
                stage: round_stage(),
                parents: prompt.insert(round_edge(), StepId(2)),
                last: StepId(3),
            },
        ],
        group: prompt_edge(),
    }
}

/// **The trace**: the events, one after another. Opaque: `lemma_op_event`.
#[verifier::opaque]
pub open spec fn run_device_trace() -> DeviceTrace {
    DeviceTrace { mem0: run_mem(0), ops: Seq::new(n_events(), |j: int| run_op(j as nat)) }
}

/// The plan invocations, in order.
pub open spec fn run_records() -> Seq<PlanInvocation> {
    Seq::new(n_records(), |k: int| run_invocation(k as nat))
}

// ---------------------------------------------------------------- The records replay the trace
/// Record `k`'s units, each of one event, and where it starts and ends.
pub proof fn lemma_run_record(k: nat)
    requires
        k < n_records(),
    ensures
        run_invocation(k).units.len() == n_units(k) && run_invocation(k).args == run_args(k)
            && run_invocation(k).plan == plan_of(k),
        forall|u: int|
            0 <= u < n_units(k) ==> {
                let x = #[trigger] run_invocation(k).units[u];
                &&& x == run_unit(k, u as nat) && x.args == run_args(k) && x.events.len() == 1
                    && x.events[0] == step_event(event_at(k, u as nat))
                &&& x.body_values == body_of(k, u as nat)
                &&& entry(x) == run_mem(event_at(k, u as nat)) && exit(x) == run_mem(
                    event_at(k, u as nat) + 1,
                )
            },
        invocation_entry(run_invocation(k)) == run_mem(first_event(k)),
        invocation_exit(run_invocation(k)) == run_mem(first_event(k) + n_units(k)),
{
    assert forall|u: int| 0 <= u < n_units(k) implies {
        let x = #[trigger] run_invocation(k).units[u];
        &&& x == run_unit(k, u as nat) && x.args == run_args(k) && x.events.len() == 1
            && x.events[0] == step_event(event_at(k, u as nat))
        &&& x.body_values == body_of(k, u as nat)
        &&& entry(x) == run_mem(event_at(k, u as nat)) && exit(x) == run_mem(
            event_at(k, u as nat) + 1,
        )
    } by {
        lemma_run_unit(k, u as nat);
    }
    assert(run_invocation(k).units[0] == run_unit(k, 0));
    assert(run_invocation(k).units[n_units(k) - 1] == run_unit(k, (n_units(k) - 1) as nat));
}

/// Op `j` of the trace is event `j`, of its record and with its record's plan.
pub proof fn lemma_op_event(j: nat)
    requires
        j < n_events(),
    ensures
        run_device_trace().ops.len() == n_events() && run_device_trace().ops[j as int] == run_op(j),
        op_ref(run_op(j)) == ref_of(j) && run_op(j).event == step_event(j) && run_op(j).unfinished
            == ISet::<DeviceId>::empty(),
        record_of(j) < n_records() && unit_of(j) < run_invocation(record_of(j)).units.len()
            && run_op(j).plan == run_invocation(record_of(j)).plan,
        run_invocation(record_of(j)).units[unit_of(j) as int].events.len() == 1,
        run_invocation(record_of(j)).units[unit_of(j) as int].events[0] == step_event(j),
{
    reveal(run_device_trace);
    lemma_event_at(j);
    lemma_run_record(record_of(j));
    assert(run_invocation(record_of(j)).units[unit_of(j) as int] == run_unit(
        record_of(j),
        unit_of(j),
    ));
}

/// **The trace runs back to back**, each op changing memory at its stores alone.
pub proof fn lemma_run_device_trace()
    ensures
        device_trace_wf(run_device_trace()) && run_device_trace().ops.len() == n_events(),
{
    let t = run_device_trace();
    reveal(run_device_trace);
    assert forall|i: int| 0 <= i < t.ops.len() implies same_outside(
        #[trigger] t.ops[i].event.m0,
        t.ops[i].event.m1,
        t.ops[i].event.stores,
    ) by {
        lemma_mem_step(i as nat);
    }
    assert forall|i: int| 0 <= i < t.ops.len() - 1 implies #[trigger] t.ops[i].event.m1 == t.ops[i
        + 1].event.m0 by {
        assert(t.ops[i] == run_op(i as nat) && t.ops[i + 1] == run_op((i + 1) as nat));
    }
    assert(t.ops[0] == run_op(0));
}

} // verus!
