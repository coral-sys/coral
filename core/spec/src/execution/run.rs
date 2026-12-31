//! What a run is, and what `theorem_serve` and `theorem_physical_safety` (coral-theorems) ask of
//! one: that its invocations replay the device trace, that facts pass from invocation to record,
//! and that calls which nothing orders share no byte that one of them writes.
//!
//! A run is a sequence of serialized plan invocations (each runs a contiguous range of steps), plus
//! the actual device trace they serialize. Every content change (upload, host write, allocation,
//! kernel) is a unit event of some step, so memory changes only through events. Facts cross steps
//! by `carried`: an exit assertion of step `j` reaches an entry assertion of step `k` when memory
//! agrees on its footprint in between (a read lease) and the names re-attach (`selects`, after
//! serialization, from observed device words such as a selection count).
use crate::execution::plan_verifier::*;
use crate::execution::kernel_contract::*;
use crate::model::eval::*;
use crate::model::graph::*;
use crate::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use vstd::prelude::*;

pub mod calls_ran;
pub mod device_assumptions;
pub mod staged_tables;
pub mod started;
pub mod unfinished_run;
pub mod written;
pub mod plan_edges;
pub mod host_static;
pub mod past_run;
pub mod emissions_explained;
pub mod submit;
pub mod physical_safety;

#[cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec and proof items, erased by plain cargo")
)]
pub use device_assumptions::*;
#[cfg(verus_keep_ghost)]
pub use started::{
    unordered_ops_apart_before, at_most_two_streams, may_use_copy_stream, started_by, two_streams,
};
#[cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec and proof items, erased by plain cargo")
)]
pub use submit::*;
#[cfg(verus_keep_ghost)]
pub use physical_safety::{
    entry_facts_at_exits, entry_params_fixed, in_exits, op_entry_facts_hold, param_fixed,
    physical_safety_holds, entry_facts_hold_below,
};
pub use variants::{Know, SlotWord, Submission, Wait};

verus! {

// ---------------------------------------------------------------- Device trace and serialization
/// One atomic event as the device ran it: event `local` of unit `unit` of plan `plan`, run by plan
/// invocation `step`.
pub struct DeviceOp {
    /// The plan invocation that ran it.
    pub step: nat,
    /// The plan of that invocation.
    pub plan: nat,
    /// The unit within the plan.
    pub unit: nat,
    /// The event within the unit's contract.
    pub local: nat,
    /// What each launch's vendor call received for this op, by the launch's index in its event
    /// (`device_ran_logged_calls` ties it to the log).
    pub sent: IMap<nat, Sent>,
    /// The bytes an upload stored when the host staged them (`Submission::Op.staged`), else `None`.
    pub staged: Option<Mem>,
    /// The memory it saw and left, and the bytes it loaded and stored.
    pub event: EventExecution,
    /// Ghost: the devices whose part of the op was still running when the run was observed (empty:
    /// it finished). An op is in the trace only once every part of it has been handed over and has
    /// started. Its `event` holds the stores made so far; for an op that has not finished the
    /// device assumptions promise only that they lie inside its contract's bytes
    /// (`event_partial_ok`), and a held `Done(e, x)` or an order out of part `(e, x)` says that `x`
    /// is not in the set.
    pub unfinished: ISet<DeviceId>,
}

/// Op `o` finished on every device it runs on.
pub open spec fn finished(o: DeviceOp) -> bool {
    o.unfinished == ISet::<DeviceId>::empty()
}

/// The actual device order (a linearization of atomic events; overlapped steps interleave).
pub struct DeviceTrace {
    /// Memory before the first op.
    pub mem0: Mem,
    /// The ops in the order the device ran them. An op enters the trace once every part of it has
    /// been handed over and has started (what a joint op's early parts did before its last part
    /// started is not in the trace yet).
    pub ops: Seq<DeviceOp>,
}

/// Memory after the trace's last op (its first memory when it has none).
pub open spec fn device_trace_final(t: DeviceTrace) -> Mem {
    if t.ops.len() == 0 {
        t.mem0
    } else {
        t.ops.last().event.m1
    }
}

/// Ops run back to back, each changing memory only at its stores.
pub open spec fn device_trace_wf(t: DeviceTrace) -> bool {
    &&& t.ops.len() > 0 ==> t.ops[0].event.m0 == t.mem0
    &&& forall|i: int|
        0 <= i < t.ops.len() - 1 ==> #[trigger] t.ops[i].event.m1 == t.ops[i + 1].event.m0
    &&& forall|i: int|
        0 <= i < t.ops.len() ==> same_outside(
            #[trigger] t.ops[i].event.m0,
            t.ops[i].event.m1,
            t.ops[i].event.stores,
        )
}

/// Two events conflict: one stores a byte the other loads or stores.
pub open spec fn conflict(a: EventExecution, b: EventExecution) -> bool {
    !a.stores.disjoint(b.loads.union(b.stores)) || !b.stores.disjoint(a.loads)
}

/// One event occurrence: event `local` of unit `unit` in plan invocation `step` (the plan is the
/// invocation's).
pub struct EventRef {
    /// The plan invocation.
    pub step: nat,
    /// The unit within the invocation's plan.
    pub unit: nat,
    /// The event within the unit's contract.
    pub local: nat,
}

/// The event occurrence an op runs.
pub open spec fn op_ref(o: DeviceOp) -> EventRef {
    EventRef { step: o.step, unit: o.unit, local: o.local }
}

/// A session's number. A proof can show neither that two sessions' numbers are equal nor that they
/// differ; no statement may assume either.
pub type SessionId = nat;

/// The part of an event occurrence that one device runs (an event with one launch has one part).
pub type Part = (EventRef, DeviceId);

/// A part, in one session.
pub type SessionPart = (SessionId, EventRef, DeviceId);

/// A captured graph as the backend recorded it: one node for each call it captured, and the edges
/// between calls (node indices). How far the calls were compared with the graph the vendor read
/// back is trust assumption `record-capture`. A node carries no event name.
pub struct RecordedGraph {
    /// The call each node makes.
    pub nodes: Seq<Sent>,
    /// The edges between nodes, by index.
    pub edges: ISet<(nat, nat)>,
    /// The nodes that call a vendor's library (a matrix product, a collective), which may keep a
    /// state of its own from one call to the next. No contract names that state: the backend knows
    /// which of its calls these are, and says so here.
    pub library: ISet<nat>,
}

/// One device's submissions, in order.
pub type SubmitLog = Seq<Submission>;

/// Why one part cannot start before another ends.
pub enum WaitKind {
    /// Two entries of one device's log on one stream.
    Stream,
    /// An edge of one replayed graph.
    Captured,
    /// A device wait.
    Device,
    /// A host observation (a `HostObserved` wait, or an earlier `Saw`).
    HostSeen,
}

/// A received word is defined and fits its slot: an address at a non-negative 64-bit offset, a
/// scalar of 4 or 8 bytes in range, or zero.
#[verifier::opaque]
pub open spec fn slot_word_valid(w: SlotWord) -> bool {
    match w {
        SlotWord::Ptr(a) => match a {
            Some(x) => 0 <= x.offset < 0x1_0000_0000_0000_0000,
            None => false,
        },
        SlotWord::Scalar(v, width) => match v {
            Some(x) => (width == 4 && -0x8000_0000 <= x < 0x1_0000_0000) || (width == 8
                && -0x8000_0000_0000_0000 <= x < 0x1_0000_0000_0000_0000),
            None => false,
        },
        SlotWord::Null => true,
    }
}

/// Every word a launch receives is defined and fits.
#[verifier::opaque]
pub open spec fn slot_words_valid(ws: Seq<SlotWord>) -> bool {
    forall|k: int| 0 <= k < ws.len() ==> slot_word_valid(#[trigger] ws[k])
}

/// What launch `l` receives, slot by slot, at arguments `args` and memory `m` (a scalar may read a
/// table word).
#[verifier::opaque]
pub open spec fn received(l: Launch, args: Args, m: Mem) -> Seq<SlotWord> {
    l.slots.map_values(
        |s: ArgSlot|
            match s {
                ArgSlot::Ptr { buffer, offset } => SlotWord::Ptr(
                    match eval_affine(m, args, Seq::empty(), offset) {
                        Some(o) => if args.base.contains_key(buffer) {
                            Some(
                                Addr {
                                    device: args.base[buffer].device,
                                    offset: args.base[buffer].offset + o,
                                },
                            )
                        } else {
                            None
                        },
                        None => None,
                    },
                ),
                ArgSlot::Scalar { value, width } => SlotWord::Scalar(
                    eval_affine(m, args, Seq::empty(), value),
                    width,
                ),
                ArgSlot::Null => SlotWord::Null,
            },
    )
}

/// What one vendor call received, for one launch. A copy of several ranges is one `Sent`: `words`
/// holds source, destination and length of each range in turn, and `grid` and `block` are empty. A
/// collective is one `Sent` with its buffers and counts in slot order.
pub struct Sent {
    /// The digest of the whole launch key (`Launch.digest`).
    pub code: Seq<u8>,
    /// The words of the argument slots, in slot order.
    pub words: Seq<SlotWord>,
    /// The grid.
    pub grid: Seq<int>,
    /// The block.
    pub block: Seq<int>,
    /// Where a collective ran: its communicator, and the rank and the group size its device joined
    /// it with; `None` for every other call.
    pub comm: Option<CommMembership>,
}

/// A device's place in a communicator, as it joined it: the communicator, its rank and the group's
/// size.
pub struct CommMembership {
    /// The communicator.
    pub comm: CommId,
    /// The device's rank.
    pub rank: RankId,
    /// How many ranks the group has.
    pub world: nat,
}

/// How many launches of the event `ls` run on communicator `c`: one a rank, in a collective step.
pub open spec fn launch_count_on(ls: Seq<Launch>, c: CommId) -> nat {
    ls.filter(|l: Launch| l.comm == Some(c)).len()
}

/// **Where launch `l` of the event `ls` is to run**: on the communicator it names, as the rank it
/// names, in a group of as many ranks as the event has launches on that communicator. `None` for a
/// launch that names none.
pub open spec fn comm_at(ls: Seq<Launch>, l: int) -> Option<CommMembership> {
    match ls[l].comm {
        None => None,
        Some(c) => Some(
            CommMembership { comm: c, rank: ls[l].rank, world: launch_count_on(ls, c) },
        ),
    }
}

/// Submission order on event occurrences (`op_submitted_before` on their refs).
pub open spec fn ref_lt(a: EventRef, b: EventRef) -> bool {
    ||| a.step < b.step
    ||| (a.step == b.step && a.unit < b.unit)
    ||| (a.step == b.step && a.unit == b.unit && a.local < b.local)
}

/// Waits between event occurrences: `(a, b)` means event occurrence `b` does not start until `a`
/// has completed. A later invocation may wait on one event of an earlier one, not on all that is
/// left of it.
pub type Fences = ISet<(EventRef, EventRef)>;

/// The events of two ops of one invocation meet (`events_meet`), in the frame of its plan.
// verus-lint: allow(no-new-open-spec): the one word of `hb_edge` that reads the plan's frame, unfolded where the edge is
pub open spec fn ops_meet(d: Deployment, a: DeviceOp, b: DeviceOp) -> bool {
    events_meet(
        d.plans[a.plan as int].frame,
        contract_of(d, a.plan, a.unit as int).events[a.local as int],
        contract_of(d, b.plan, b.unit as int).events[b.local as int],
    )
}

/// One direct happens-before edge between two trace ops: in one invocation, between two events that
/// meet (`ops_meet`), a declared predecessor in the same unit or a sync edge between the units; or
/// a wait between their event occurrences.
pub open spec fn hb_edge(d: Deployment, fences: Fences, a: DeviceOp, b: DeviceOp) -> bool {
    ||| (a.step == b.step && (a.unit == b.unit && contract_of(
        d,
        a.plan,
        a.unit as int,
    ).events[b.local as int].preds.contains(EventId(a.local))
        || d.plans[a.plan as int].sync.contains((a.unit, b.unit))) && ops_meet(d, a, b))
    ||| fences.contains((op_ref(a), op_ref(b)))
}

/// Happens-before: transitive reachability over direct edges between trace ops (a chain 0 -> 1 -> 2
/// orders a conflict between 0 and 2 with no redundant direct edge).
pub open spec fn hb(d: Deployment, fences: Fences, t: DeviceTrace, i: int, i2: int) -> bool {
    exists|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(d, fences, t.ops[path[k]], t.ops[path[k + 1]]))
}

/// No two conflicting ops are unordered by happens-before.
pub open spec fn race_free(d: Deployment, fences: Fences, t: DeviceTrace) -> bool {
    forall|i: int, i2: int|
        0 <= i < i2 < t.ops.len() && conflict(#[trigger] t.ops[i].event, #[trigger] t.ops[i2].event)
            ==> hb(d, fences, t, i, i2)
}

/// Event predecessors, sync edges and waits point forward (submission order is a topological order
/// of happens-before): the plans' static half (`plans_forward`, in the seal) and the run's waits.
pub open spec fn hb_forward(d: Deployment, fences: Fences) -> bool {
    &&& plans_forward(d)
    &&& forall|e: EventRef, e2: EventRef| #[trigger] fences.contains((e, e2)) ==> ref_lt(e, e2)
}

/// Op `a` comes before op `b` in submission order (step, then unit, then event).
pub open spec fn op_submitted_before(a: DeviceOp, b: DeviceOp) -> bool {
    ||| a.step < b.step
    ||| (a.step == b.step && a.unit < b.unit)
    ||| (a.step == b.step && a.unit == b.unit && a.local < b.local)
}

/// `perm` lists the trace's ops in submission order (step, unit, event).
pub open spec fn serial_perm(t: DeviceTrace, perm: Seq<nat>) -> bool {
    &&& perm.len() == t.ops.len()
    &&& perm.no_duplicates()
    &&& forall|j: int| 0 <= j < perm.len() ==> #[trigger] perm[j] < t.ops.len()
    &&& forall|j: int|
        0 <= j < perm.len() - 1 ==> op_submitted_before(
            t.ops[(#[trigger] perm[j]) as int],
            t.ops[perm[j + 1] as int],
        )
}

/// Apply one op's stores to `m`.
pub open spec fn apply(m: Mem, e: EventExecution) -> Mem {
    Mem {
        bytes: IMap::new(
            |x: Addr|
                if e.stores.contains(x) {
                    e.m1.bytes.contains_key(x)
                } else {
                    m.bytes.contains_key(x)
                },
            |x: Addr|
                if e.stores.contains(x) {
                    e.m1.bytes[x]
                } else {
                    m.bytes[x]
                },
        ),
    }
}

/// Memory after replaying the first `n` ops of `ops` (in that order) from `m`.
pub open spec fn replay(m: Mem, ops: Seq<DeviceOp>, n: nat) -> Mem
    decreases n,
{
    if n == 0 {
        m
    } else {
        apply(replay(m, ops, (n - 1) as nat), ops[n - 1].event)
    }
}

/// The ops in the order `perm` lists them.
pub open spec fn permute(ops: Seq<DeviceOp>, perm: Seq<nat>) -> Seq<DeviceOp> {
    perm.map_values(|i: nat| ops[i as int])
}

/// One op's plan, unit, contract and local event index are in range.
pub open spec fn op_in_plan(d: Deployment, o: DeviceOp) -> bool {
    &&& o.plan < d.plans.len()
    &&& o.unit < d.plans[o.plan as int].units.len()
    &&& d.contracts.contains_key(plan_unit(d, o.plan, o.unit as int).contract)
    &&& o.local < contract_of(d, o.plan, o.unit as int).events.len()
}

/// Every op is in range, and ops of one invocation share its plan (so `hb` never indexes out of
/// range).
pub open spec fn device_trace_ops_wf(d: Deployment, t: DeviceTrace) -> bool {
    &&& forall|i: int| 0 <= i < t.ops.len() ==> op_in_plan(d, #[trigger] t.ops[i])
    &&& forall|i: int, i2: int|
        0 <= i < t.ops.len() && 0 <= i2 < t.ops.len() && (#[trigger] t.ops[i]).step == (
        #[trigger] t.ops[i2]).step ==> t.ops[i].plan == t.ops[i2].plan
}

// ---------------------------------------------------------------- Selecting by a device word
// (carry)
/// Re-attaching names, at one memory `m`: the two views have the same codec and cell types, every
/// guard of the new view `v1` (under `args1`, `names1`) is defined over its box, and every point of
/// it whose guards hold reads exactly the cells and lane of some point of the old view `v0` (under
/// `args0`, `names0`) and names the same value and element.
pub open spec fn selects(
    m: Mem,
    args0: Args,
    names0: Names,
    v0: View,
    t0: TargetName,
    args1: Args,
    names1: Names,
    v1: View,
    t1: TargetName,
) -> bool {
    &&& v1.codec == v0.codec
    &&& v1.cells.len() == v0.cells.len()
    &&& forall|c: int| 0 <= c < v0.cells.len() ==> #[trigger] v1.cells[c].dtype == v0.cells[c].dtype
    &&& forall|pt1: Point| #[trigger]
        in_box(args1, pt1, v1.rank, v1.bounds) ==> guards_defined(m, args1, pt1, v1.guards) && (
        guards_hold(m, args1, pt1, v1.guards) ==> exists|pt0: Point| #[trigger]
            point_ok(m, args0, v0, pt0) && (forall|c: int|
                0 <= c < v0.cells.len() ==> #[trigger] cell_addr(m, args1, pt1, v1.cells[c])
                    == cell_addr(m, args0, pt0, v0.cells[c])) && eval_linear(args1, pt1, v1.lane)
                == eval_linear(args0, pt0, v0.lane) && target_id(m, args1, names1, t1, pt1)
                == target_id(m, args0, names0, t0, pt0) && target_id(
                m,
                args0,
                names0,
                t0,
                pt0,
            ) is Some)
}

// ---------------------------------------------------------------- Runs
/// One committed client observation: the value emitted, the tensor the client received, the
/// invocation it is read at, and the exit assertion of that invocation it was read through.
pub struct Emission {
    /// The value emitted.
    pub value: ValueId,
    /// The tensor the client received.
    pub out: Tensor,
    /// The plan invocation it is read at.
    pub invocation: nat,
    /// The index of the exit assertion of that invocation it was read through: a fact on the host
    /// buffer that the copy wrote.
    pub via: nat,
    /// The event of the same invocation in which the host read the emitted bytes, so the host's
    /// read is in `race_free`.
    pub read: EventRef,
}

/// One served run: the step graph, the serialized invocations, the leaf values, the emissions, the
/// device trace and what the engine submitted.
pub struct Run {
    /// The step graph the run instantiates.
    pub step_graph: StepGraph,
    /// The plan invocations, serialized, partitioning the step graph's steps in order.
    pub invocations: Seq<PlanInvocation>,
    /// The value of each client-input leaf: what a client sent, or what the engine fed back
    /// (`engine_fed`).
    pub ingress: IMap<ValueId, Tensor>,
    /// The pinned weight of each weight node.
    pub weights: IMap<GraphNodeId, Tensor>,
    /// The client-input leaf values the engine itself supplied (a value it fed back), not a client.
    /// Ghost, filled by the engine; nothing reads it at run time. It decides who proves a leaf's
    /// ingress, never whether it is proved (`lemma_ingress_parts`).
    pub engine_fed: ISet<ValueId>,
    /// The committed client observations, in order.
    pub emitted: Seq<Emission>,
    /// The actual device order.
    pub trace: DeviceTrace,
    /// What the host handed to each device, in order (the one submission invocation; `run_fences`
    /// reads its waits).
    pub logs: IMap<DeviceId, SubmitLog>,
    /// The session this run is.
    pub sid: SessionId,
    /// Each captured graph as the backend recorded it (`RecordedGraph`), by device and graph id.
    pub captured: IMap<(DeviceId, nat), RecordedGraph>,
    /// The device memory the backend gave the run: one entry per allocation,
    /// `(device, start, len)`, in the order given. Appended only by the backend's allocation call
    /// (each new range apart from every range given before on that device); nothing is given back
    /// during a run (as `addresses_apart` says). The running session proves that it is the list of
    /// its own device handles (`given_of`, `runtime/execution/src/session/producer.rs`).
    pub given: Seq<(DeviceId, int, nat)>,
}

/// The entry assertions of invocation `k`'s plan.
pub open spec fn entry_of(d: Deployment, r: Run, k: int) -> Seq<MemAssert> {
    d.plans[r.invocations[k].plan as int].entry
}

/// The exit assertions of invocation `k`'s plan.
pub open spec fn exit_of(d: Deployment, r: Run, k: int) -> Seq<MemAssert> {
    d.plans[r.invocations[k].plan as int].exit
}

/// The optimized-graph world of a run: the deployment's optimized graph, the run's step graph and
/// leaves, and the semantics.
pub open spec fn evaluation_context_of(sem: Sem, d: Deployment, r: Run) -> EvaluationContext {
    EvaluationContext {
        operator_graph: optimized_graph(d),
        step_graph: r.step_graph,
        policy: sem.policy,
        codecs: sem.codecs,
        ingress: r.ingress,
        weights: r.weights,
    }
}

/// The faults of the run: computed from observed memory, never chosen.
pub open spec fn run_faults(cx: CodecEnv, d: Deployment, r: Run) -> ISet<ValueId> {
    ISet::new(
        |id: ValueId|
            exists|k: int|
                0 <= k < r.invocations.len() && #[trigger] invocation_faults(
                    cx,
                    d,
                    r.invocations[k],
                ).contains(id),
    )
}

/// The values of every item of the run that missed (`item_missed`): what no host can see.
#[verifier::opaque]
pub open spec fn run_misses(sem: Sem, d: Deployment, r: Run) -> ISet<ValueId> {
    ISet::new(
        |id: ValueId|
            exists|k: int|
                0 <= k < r.invocations.len() && #[trigger] invocation_misses(
                    sem,
                    d,
                    r.invocations[k],
                ).contains(id),
    )
}

/// The values of every item of the run that faulted or missed.
#[verifier::opaque]
pub open spec fn run_taint(sem: Sem, d: Deployment, r: Run) -> ISet<ValueId> {
    ISet::new(
        |id: ValueId|
            exists|k: int|
                0 <= k < r.invocations.len() && #[trigger] invocation_taint(
                    sem,
                    d,
                    r.invocations[k],
                ).contains(id),
    )
}

/// Step `s` is run by invocation `k`.
pub open spec fn in_invocation(r: Run, k: int, s: StepId) -> bool {
    0 <= k < r.invocations.len() && r.invocations[k].steps.contains(s)
}

/// Every parent of step `s` (in invocation `k`) is run by invocation `k` or an earlier one.
pub open spec fn parents_not_later(r: Run, k: int, s: StepId) -> bool {
    forall|e: EdgeId|
        #![trigger parent(r.step_graph, s, e)]
        match parent(r.step_graph, s, e) {
            Some(p) => forall|k2: int| #[trigger] in_invocation(r, k2, p) ==> k2 <= k,
            None => true,
        }
}

/// Every step an invocation names, a padding step included, is numbered below every step a later
/// invocation runs: if an invocation names a padding step, that step was numbered before the next
/// invocation's steps. With the order of the invocations' own steps, a run cut after invocation k
/// renumbers nothing.
#[verifier::opaque]
pub open spec fn names_below_later(r: Run) -> bool {
    forall|k: int, k2: int, key: ItemKey, s2: StepId|
        0 <= k < k2 && #[trigger] r.invocations[k].names.contains_key(key)
            && #[trigger] in_invocation(r, k2, s2) ==> r.invocations[k].names[key].0 < s2.0
}

/// Invocation `k` runs the last step of the group of `s`.
#[verifier::opaque]
pub open spec fn runs_last_of_group(r: Run, k: int, s: StepId) -> bool {
    in_invocation(r, k, r.step_graph.steps[s.0 as int].last)
}

/// **One invocation computes all of a group**, and a padding step is alone. The graph of steps
/// cannot say it, since it has no invocations.
#[verifier::opaque]
pub open spec fn groups_in_one_invocation(g: OperatorGraph, r: Run) -> bool {
    &&& forall|k: int, s: StepId| #[trigger] in_invocation(r, k, s) ==> runs_last_of_group(r, k, s)
    &&& forall|s: StepId| #[trigger]
        is_pad(g, r.step_graph, s) ==> r.step_graph.steps[s.0 as int].last == s
}

/// The invocations partition the step graph's steps in topological order (each step in exactly one
/// invocation, parents in the same or an earlier invocation; a padding step is in none, since
/// nothing computes it); an invocation's steps are numbered below every step of a later invocation
/// (so the steps of invocations 0..k are a prefix of the step graph, and a run cut there renumbers
/// nothing); one invocation computes all of a group (`groups_in_one_invocation`); each runs its
/// plan's units back to back; memory changes only through unit events; an invocation's names point
/// only at steps of this invocation or an earlier one, or at padding steps; and the step graph pads
/// only where the optimized graph says (`step_graph_pads_ok`).
pub open spec fn invocations_ok(d: Deployment, r: Run) -> bool {
    &&& step_graph_wf(r.step_graph)
    &&& step_graph_pads_ok(optimized_graph(d), r.step_graph)
    &&& groups_in_one_invocation(optimized_graph(d), r)
    &&& forall|s: StepId|
        s.0 < r.step_graph.steps.len() && !is_pad(optimized_graph(d), r.step_graph, s)
            ==> #[trigger] step_has_invocation(r, s)
    &&& forall|k: int, s: StepId| #[trigger]
        in_invocation(r, k, s) ==> !is_pad(optimized_graph(d), r.step_graph, s)
    &&& forall|k: int, k2: int, s: StepId| #[trigger]
        in_invocation(r, k, s) && #[trigger] in_invocation(r, k2, s) ==> k == k2
    &&& forall|k: int, s: StepId| #[trigger]
        in_invocation(r, k, s) ==> s.0 < r.step_graph.steps.len() && parents_not_later(r, k, s)
    &&& forall|k: int, k2: int, s: StepId, s2: StepId| #[trigger]
        in_invocation(r, k, s) && #[trigger] in_invocation(r, k2, s2) && k < k2 ==> s.0 < s2.0
    &&& names_below_later(r)
    &&& forall|k: int|
        0 <= k < r.invocations.len() ==> invocation_shape_ok(d, #[trigger] r.invocations[k])
    &&& forall|k: int|
        0 <= k < r.invocations.len() - 1 ==> invocation_exit(#[trigger] r.invocations[k])
            == invocation_entry(r.invocations[k + 1])
    &&& forall|k: int, key: ItemKey|
        0 <= k < r.invocations.len() && #[trigger] r.invocations[k].names.contains_key(key)
            ==> is_pad(optimized_graph(d), r.step_graph, r.invocations[k].names[key]) || exists|
            k2: int,
        |
            k2 <= k && #[trigger] in_invocation(r, k2, r.invocations[k].names[key])
}

/// Some invocation runs step `s`.
pub open spec fn step_has_invocation(r: Run, s: StepId) -> bool {
    exists|k: int| #[trigger] in_invocation(r, k, s)
}

/// Every wait points strictly forward in submission order (no self or backward wait), so submission
/// order is a topological order of happens-before.
pub open spec fn fences_forward(r: Run) -> bool {
    forall|e: EventRef, e2: EventRef| #[trigger] run_fences(r).contains((e, e2)) ==> ref_lt(e, e2)
}

/// The run is well formed: its invocations are valid, its waits point forward, and the invocations
/// replay the trace.
pub open spec fn run_wf(d: Deployment, r: Run) -> bool {
    &&& invocations_ok(d, r)
    &&& fences_forward(r)
    &&& invocations_replay(d, r)
}

/// Op `i` stayed inside its contract event at its invocation's arguments: all of it (`event_ok`),
/// or, for an op that had not finished, the stores it made so far (`event_partial_ok`).
pub open spec fn op_event_ok(d: Deployment, r: Run, i: int) -> bool {
    let o = r.trace.ops[i];
    let ae = contract_of(d, o.plan, o.unit as int).events[o.local as int];
    let args = r.invocations[o.step as int].args;
    if finished(o) {
        event_ok(ae, args, o.event)
    } else {
        event_partial_ok(ae, args, o.event)
    }
}

/// Every op stayed inside its contract event, whoever built it: what the device assumption and the
/// engine's duty give once every entry fact of the run is shown (`lemma_ownership_live`). It says
/// nothing of an op whose entry facts are false (`event_ok`), so it does not state that they hold.
#[verifier::opaque]
pub open spec fn ops_in_events(d: Deployment, r: Run) -> bool {
    forall|i: int| 0 <= i < r.trace.ops.len() ==> #[trigger] op_event_ok(d, r, i)
}

/// Op `o`'s bytes are the engine's: a host-built op, or an upload whose bytes the host staged. Its
/// contract is the engine's to meet, never Trusted.
pub open spec fn op_engine_built(d: Deployment, o: DeviceOp) -> bool {
    unit_host_built(d, o.plan, o.unit as int) || o.staged is Some
}

/// Engine Obligation, physical half: every op whose bytes are the engine's (`op_engine_built`:
/// scheduler and startup tables the host code writes, and staged uploads) stays inside its contract
/// event, at its invocation's arguments.
pub open spec fn host_built_physical_ok(d: Deployment, r: Run) -> bool {
    forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && op_engine_built(d, r.trace.ops[i]) ==> op_event_ok(d, r, i)
}

/// Engine Obligation: host-built ops stay in their events, and every host-built or staged unit of
/// every invocation that has finished (`unit_finished`) meets its contract (per invocation unit, so
/// with `kernel_units_ok` it recombines into `invocation_framed`) and, if it computes, stores
/// numbers from numbers (`numbers_stay`). That it copies them exactly is in `meets`.
pub open spec fn host_built_ok(sem: Sem, d: Deployment, r: Run) -> bool {
    &&& host_built_physical_ok(d, r)
    &&& forall|k: int, u: int|
        #![trigger r.invocations[k].units[u]]
        {
            let c = contract_of(d, r.invocations[k].plan, u);
            let right = meets(c, sem, r.invocations[k].units[u]) && numbers_stay(
                sem,
                c,
                r.invocations[k].units[u],
            );
            0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
                && unit_engine_built(d, r, k, u) && unit_finished(r, k, u) ==> right
        }
}

/// Op `i` loaded, at its own start memory, the bytes its invocation event's start memory holds
/// there.
pub open spec fn op_loads_agree(r: Run, i: int) -> bool {
    agree_on(
        r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events[r.trace.ops[i].local as int].m0,
        r.trace.ops[i].event.m0,
        r.trace.ops[i].event.loads,
    )
}

/// Every event of unit `u` of invocation `k` ran to the end: each has a trace op that finished. (An
/// invocation still under way promises nothing about units that have not run.)
#[verifier::opaque]
pub open spec fn unit_finished(r: Run, k: int, u: int) -> bool {
    forall|j: int|
        0 <= j < r.invocations[k].units[u].events.len() ==> #[trigger] event_finished(r, k, u, j)
}

/// Event `j` of unit `u` of invocation `k` has a trace op that finished.
#[verifier::opaque]
pub open spec fn event_finished(r: Run, k: int, u: int, j: int) -> bool {
    exists|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k && r.trace.ops[i].unit
            == u && r.trace.ops[i].local == j && finished(r.trace.ops[i])
}

/// Unit `u` of invocation `k` has an op whose bytes the host staged.
#[verifier::opaque]
pub open spec fn unit_staged(r: Run, k: int, u: int) -> bool {
    exists|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k && r.trace.ops[i].unit
            == u && r.trace.ops[i].staged is Some
}

/// Whether unit `u` of invocation `k` met its contract is the engine's to prove, never Trusted: a
/// host-built unit, or a unit with a staged upload (its bytes are the engine's).
pub open spec fn unit_engine_built(d: Deployment, r: Run, k: int, u: int) -> bool {
    unit_host_built(d, r.invocations[k].plan, u) || unit_staged(r, k, u)
}

/// An entry assertion that stores a leaf (a client input or a weight).
pub open spec fn is_ingress_assert(d: Deployment, a: MemAssert) -> bool {
    match a {
        MemAssert::Stores { view, target } => optimized_graph(d).nodes.contains_key(target.node)
            && optimized_graph(d).kinds.contains_key(optimized_graph(d).nodes[target.node].op) && (
        optimized_graph(d).kinds[optimized_graph(d).nodes[target.node].op] is ClientInput
            || optimized_graph(d).kinds[optimized_graph(d).nodes[target.node].op] is Weight),
        _ => false,
    }
}

/// The leaf values of a run, as a valuation (instantiated leaves only), and the zeros of its
/// padding steps.
pub open spec fn leaf_env(d: Deployment, r: Run) -> Env {
    IMap::new(
        |id: ValueId|
            instantiated(optimized_graph(d), r.step_graph, id) && optimized_graph(
                d,
            ).kinds.contains_key(optimized_graph(d).nodes[id.node].op) && (is_pad(
                optimized_graph(d),
                r.step_graph,
                id.step,
            ) || (optimized_graph(d).kinds[optimized_graph(d).nodes[id.node].op] is ClientInput
                && r.ingress.contains_key(id)) || (optimized_graph(d).kinds[optimized_graph(
                d,
            ).nodes[id.node].op] is Weight && r.weights.contains_key(id.node))),
        |id: ValueId|
            if is_pad(optimized_graph(d), r.step_graph, id.step) {
                Outcome::Ok(zero_tensor((optimized_graph(d).lens)(id)))
            } else if optimized_graph(d).kinds[optimized_graph(
                d,
            ).nodes[id.node].op] is ClientInput {
                Outcome::Ok(r.ingress[id])
            } else {
                Outcome::Ok(r.weights[id.node])
            },
    )
}

/// A leaf entry assertion of invocation `k` arrives there: a client-input assertion names only
/// steps of invocation `k`; a weight assertion arrives at invocation 0. Later invocations must
/// carry it (`runtime_ok`).
pub open spec fn arrives(d: Deployment, r: Run, k: int, a: MemAssert) -> bool {
    match a {
        MemAssert::Stores { view, target } => if optimized_graph(d).kinds[optimized_graph(
            d,
        ).nodes[target.node].op] is ClientInput {
            forall|pt: Point| #[trigger]
                point_ok(invocation_entry(r.invocations[k]), r.invocations[k].args, view, pt)
                    ==> match target_id(
                    invocation_entry(r.invocations[k]),
                    r.invocations[k].args,
                    r.invocations[k].names,
                    target,
                    pt,
                ) {
                    Some((id, e)) => r.invocations[k].steps.contains(id.step),
                    None => false,
                }
        } else {
            k == 0
        },
        _ => false,
    }
}

/// Node `n` of the optimized graph is a client input. (Of a leaf node, the other case is a weight.)
pub open spec fn input_node(d: Deployment, n: GraphNodeId) -> bool {
    optimized_graph(d).kinds[optimized_graph(d).nodes[n].op] is ClientInput
}

/// Leaf value `id` is one a client sent. One input node may carry client values at some steps and
/// values the engine fed back at others, so this is a question about the value, not the node.
pub open spec fn client_value(d: Deployment, r: Run, id: ValueId) -> bool {
    input_node(d, id.node) && !r.engine_fed.contains(id)
}

/// The node a `Stores` assertion names.
pub open spec fn assert_node(a: MemAssert) -> GraphNodeId {
    match a {
        MemAssert::Stores { view, target } => target.node,
        _ => arbitrary(),
    }
}

/// `holds` of a `Stores` assertion at the values `of` picks: every point's guards are defined,
/// every point whose guards hold names a value, and the points that name a picked value hold its
/// element (one assertion may store a client's values in some items and the engine's in others).
pub open spec fn holds_for(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    a: MemAssert,
    env: Env,
    of: spec_fn(ValueId) -> bool,
) -> bool {
    match a {
        MemAssert::Stores { view, target } => forall|pt: Point| #[trigger]
            in_box(args, pt, view.rank, view.bounds) ==> guards_defined(m, args, pt, view.guards)
                && (guards_hold(m, args, pt, view.guards) ==> match target_id(
                m,
                args,
                names,
                target,
                pt,
            ) {
                Some((id, e)) => of(id) ==> stores_at(cx, m, args, names, view, target, env, pt),
                None => false,
            }),
        _ => false,
    }
}

/// Ingress of the leaf values `of` picks, at arrival only: each has its value length, and every
/// entry assertion on a node `on` picks holds of them at the invocation where it arrives.
/// Persistence after arrival is proved (`runtime_ok` carry), never assumed.
pub open spec fn leaf_ingress_ok(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    on: spec_fn(GraphNodeId) -> bool,
    of: spec_fn(ValueId) -> bool,
) -> bool {
    &&& forall|id: ValueId| #[trigger]
        leaf_env(d, r).contains_key(id) && of(id) ==> ok_value(leaf_env(d, r)[id]).len() == (
        optimized_graph(d).lens)(id)
    &&& forall|k: int, x: int|
        0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && is_ingress_assert(
            d,
            #[trigger] entry_of(d, r, k)[x],
        ) && on(assert_node(entry_of(d, r, k)[x])) && arrives(d, r, k, entry_of(d, r, k)[x])
            ==> holds_for(
            cx,
            invocation_entry(#[trigger] r.invocations[k]),
            r.invocations[k].args,
            r.invocations[k].names,
            entry_of(d, r, k)[x],
            leaf_env(d, r),
            of,
        )
}

/// Client landing: the values the frontend produced for a request are the ones in memory where they
/// arrive. An engine obligation; that they are what the client's bytes said is the frontend's
/// trusted assumption.
pub open spec fn client_ingress_ok(cx: CodecEnv, d: Deployment, r: Run) -> bool {
    leaf_ingress_ok(
        cx,
        d,
        r,
        |n: GraphNodeId| input_node(d, n),
        |id: ValueId| client_value(d, r, id),
    )
}

/// Engine landing: every other leaf value (the pinned weights and what the engine fed back). An
/// engine obligation, split among the plugins that stage them (`lemma_engine_ingress`).
pub open spec fn engine_ingress_ok(cx: CodecEnv, d: Deployment, r: Run) -> bool {
    leaf_ingress_ok(cx, d, r, |n: GraphNodeId| true, |id: ValueId| !client_value(d, r, id))
}

/// All ingress, by who answers for it. Every leaf value is in exactly one half.
pub open spec fn ingress_ok(cx: CodecEnv, d: Deployment, r: Run) -> bool {
    &&& client_ingress_ok(cx, d, r)
    &&& engine_ingress_ok(cx, d, r)
}

/// The footprint `fp` is protected from invocation `j`'s exit to record `k`'s entry: no event of
/// any invocation in between stores into it. So nothing used these bytes for something else and put
/// them back, and no generation number is needed.
pub open spec fn protected(r: Run, j: int, k: int, fp: ISet<Addr>) -> bool {
    forall|k2: int, u: int, e: int|
        #![trigger r.invocations[k2].units[u].events[e]]
        j < k2 < k && 0 <= u < r.invocations[k2].units.len() && 0 <= e
            < r.invocations[k2].units[u].events.len()
            ==> r.invocations[k2].units[u].events[e].stores.disjoint(fp)
}

/// Linear term `l` reads parameter `p`.
pub open spec fn linear_uses_param(l: Linear, p: ParamId) -> bool {
    ||| exists|t: int| 0 <= t < l.terms.len() && (#[trigger] l.terms[t]).1 == Var::Param(p)
    ||| exists|t: int| 0 <= t < l.stride_terms.len() && (#[trigger] l.stride_terms[t]).1 == p
}

/// Affine term `a` reads parameter `p`, directly or in a word's index.
pub open spec fn affine_uses_param(a: Affine, p: ParamId) -> bool {
    ||| linear_uses_param(a.linear, p)
    ||| exists|w: int|
        0 <= w < a.words.len() && linear_uses_param((#[trigger] a.words[w]).1.index, p)
}

/// Integer assertion `a` mentions parameter `p` in a bound, a guard or its value. (True of every
/// `Stores`.)
pub open spec fn assert_uses_param(a: MemAssert, p: ParamId) -> bool {
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => (exists|k: int|
            0 <= k < bounds.len() && linear_uses_param(#[trigger] bounds[k], p)) || (exists|k: int|
            0 <= k < guards.len() && affine_uses_param(#[trigger] guards[k], p))
            || affine_uses_param(conclusion, p),
        MemAssert::Distinct { rank, bounds, guards, value } => (exists|k: int|
            0 <= k < bounds.len() && linear_uses_param(#[trigger] bounds[k], p)) || (exists|k: int|
            0 <= k < guards.len() && affine_uses_param(#[trigger] guards[k], p))
            || affine_uses_param(value, p),
        MemAssert::Apart { left, right } => family_uses_param(left, p) || family_uses_param(
            right,
            p,
        ),
        MemAssert::Stores { .. } => true,
    }
}

/// A family of an `Apart` fact mentions parameter `p` in a bound, a guard or its value.
#[verifier::opaque]
pub open spec fn family_uses_param(f: Family, p: ParamId) -> bool {
    (exists|k: int| 0 <= k < f.bounds.len() && linear_uses_param(#[trigger] f.bounds[k], p)) || (
    exists|k: int| 0 <= k < f.guards.len() && affine_uses_param(#[trigger] f.guards[k], p))
        || affine_uses_param(f.value, p)
}

/// A family of an `Apart` fact reads a word of buffer `b` in a guard or its value.
#[verifier::opaque]
pub open spec fn family_uses_buffer(f: Family, b: BufferId) -> bool {
    (exists|k: int| 0 <= k < f.guards.len() && affine_uses_buffer(#[trigger] f.guards[k], b))
        || affine_uses_buffer(f.value, b)
}

/// Integer assertion `a` reads a word of buffer `b`. (True of every `Stores`.)
pub open spec fn assert_uses_buffer(a: MemAssert, b: BufferId) -> bool {
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => (exists|k: int|
            0 <= k < guards.len() && affine_uses_buffer(#[trigger] guards[k], b))
            || affine_uses_buffer(conclusion, b),
        MemAssert::Distinct { rank, bounds, guards, value } => (exists|k: int|
            0 <= k < guards.len() && affine_uses_buffer(#[trigger] guards[k], b))
            || affine_uses_buffer(value, b),
        MemAssert::Apart { left, right } => family_uses_buffer(left, b) || family_uses_buffer(
            right,
            b,
        ),
        MemAssert::Stores { .. } => true,
    }
}

/// Two argument invocations agree on everything assertion `a` mentions (not the whole invocation:
/// positions and selected slots change between steps).
pub open spec fn args_agree_for(a: MemAssert, args0: Args, args1: Args) -> bool {
    &&& forall|p: ParamId| #[trigger]
        assert_uses_param(a, p) ==> args0.ints.contains_key(p) == args1.ints.contains_key(p) && (
        args0.ints.contains_key(p) ==> args0.ints[p] == args1.ints[p])
    &&& forall|b: BufferId| #[trigger]
        assert_uses_buffer(a, b) ==> args0.base.contains_key(b) == args1.base.contains_key(b) && (
        args0.base.contains_key(b) ==> args0.base[b] == args1.base[b])
}

/// Exit assertion `y` of invocation `j` reaches entry assertion `x` of invocation `k`: its whole
/// footprint is protected in between (a read lease no store or reclamation breaks), and a `Stores`
/// re-attaches by `selects`; an integer fact carries verbatim when the arguments agree on what it
/// mentions.
pub open spec fn carried(d: Deployment, r: Run, j: int, y: int, k: int, x: int) -> bool {
    let a0 = exit_of(d, r, j)[y];
    let a1 = entry_of(d, r, k)[x];
    let mj = invocation_exit(r.invocations[j]);
    let mk = invocation_entry(r.invocations[k]);
    &&& protected(r, j, k, footprint(mj, r.invocations[j].args, a0))
    &&& match (a0, a1) {
        (
            MemAssert::Stores { view: v0, target: t0 },
            MemAssert::Stores { view: v1, target: t1 },
        ) => selects(
            mk,
            r.invocations[j].args,
            r.invocations[j].names,
            v0,
            t0,
            r.invocations[k].args,
            r.invocations[k].names,
            v1,
            t1,
        ),
        _ => a0 == a1 && args_agree_for(a0, r.invocations[j].args, r.invocations[k].args),
    }
}

/// A host unit read the emission's bytes: a finished trace op of the emission's own invocation,
/// with one launch, which runs on a host, and every byte the view reads lies on that host. `e.read`
/// names the op. Its loads hold every byte the view reads at invocation `e.record`'s exit, its
/// start memory holds exactly the invocation's exit bytes there (what the client got is what the
/// host read), and every op of that invocation storing into those bytes, the copy from the GPU
/// among them, happens before it. A host read that races a reuse of the host buffer then breaks the
/// byte agreement or `race_free`.
pub open spec fn emission_read(d: Deployment, r: Run, e: Emission, view: View) -> bool {
    let k = e.invocation as int;
    let bytes = view_footprint(invocation_exit(r.invocations[k]), r.invocations[k].args, view);
    let launches = event_of(d, r, e.read).launches;
    &&& e.read.step == e.invocation
    &&& launches.len() == 1 && is_host(d.devices, launches[0].device)
    &&& forall|x: Addr| #[trigger] bytes.contains(x) ==> x.device == launches[0].device
    &&& exists|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] op_ref(r.trace.ops[i]) == e.read && finished(
            r.trace.ops[i],
        ) && bytes.subset_of(r.trace.ops[i].event.loads) && agree_on(
            r.trace.ops[i].event.m0,
            invocation_exit(r.invocations[k]),
            bytes,
        ) && forall|i2: int|
            0 <= i2 < r.trace.ops.len() && (#[trigger] r.trace.ops[i2]).step == k
                && !r.trace.ops[i2].event.stores.disjoint(bytes) ==> hb(
                d,
                run_fences(r),
                r.trace,
                i2,
                i,
            )
}

/// The emission reads a `Stores` exit assertion of the invocation that runs the value's step,
/// naming the emitted value; the client received exactly the decoded elements, all of them (its
/// full length, nonzero, so an empty or truncated emission fails); the emitted node is a stage
/// output; and a host unit of the same invocation read those bytes, in host memory, after they were
/// stored (`emission_read`).
pub open spec fn emission_backed(cx: CodecEnv, d: Deployment, r: Run, e: Emission) -> bool {
    let k = e.invocation as int;
    let s = e.value.step.0 as int;
    &&& 0 <= k < r.invocations.len()
    &&& r.invocations[k].steps.contains(e.value.step) && s < r.step_graph.steps.len()
    &&& e.out.len() == (optimized_graph(d).lens)(e.value) && e.out.len() > 0
    &&& optimized_graph(d).outputs.contains_key(r.step_graph.steps[s].stage)
    &&& exists|i: int|
        0 <= i < optimized_graph(d).outputs[r.step_graph.steps[s].stage].len()
            && #[trigger] optimized_graph(d).outputs[r.step_graph.steps[s].stage][i] == e.value.node
    &&& e.via < exit_of(d, r, k).len()
    &&& match exit_of(d, r, k)[e.via as int] {
        MemAssert::Stores { view, target } => target.node == e.value.node && emission_read(
            d,
            r,
            e,
            view,
        ) && forall|el: int|
            0 <= el < e.out.len() ==> #[trigger] element_backed(
                cx,
                r.invocations[k],
                view,
                target,
                e,
                el,
            ),
        _ => false,
    }
}

/// Element `el` of emission `e` is backed at invocation `st`'s exit: some point of the view names
/// element `el` of the emitted value, and the view's scalar there decodes to exactly the element
/// the client received. (Named so that a proof of `emission_backed` for another run with the same
/// invocation can match it.)
#[verifier::opaque]
pub open spec fn element_backed(
    cx: CodecEnv,
    st: PlanInvocation,
    view: View,
    target: TargetName,
    e: Emission,
    el: int,
) -> bool {
    exists|pt: Point| #[trigger]
        point_ok(invocation_exit(st), st.args, view, pt) && target_id(
            invocation_exit(st),
            st.args,
            st.names,
            target,
            pt,
        ) == Some((e.value, el)) && view_scalar(cx, invocation_exit(st), st.args, view, pt) == Some(
            Scalar::Finite(e.out[el]),
        )
}

/// What trace op `i` changes: its stores (`same_outside` says nothing else changes). An index word
/// the op only reads to find its write address is not a write, so two unordered invocations may
/// scatter through one shared read-only table.
pub open spec fn op_writes(d: Deployment, r: Run, i: int) -> ISet<Addr> {
    r.trace.ops[i].event.stores
}

/// What trace op `i` consults: its loads and stores, the `int_pre` footprint at its entry memory,
/// the `int_post` footprint at its exit memory, every read view's whole footprint and every write
/// view's index words.
pub open spec fn op_consults(d: Deployment, r: Run, i: int) -> ISet<Addr> {
    let o = r.trace.ops[i];
    let ae = contract_of(d, o.plan, o.unit as int).events[o.local as int];
    let args = r.invocations[o.step as int].args;
    o.event.loads.union(o.event.stores).union(
        asserts_footprint(o.event.m0, args, ae.int_pre),
    ).union(asserts_footprint(o.event.m1, args, ae.int_post)).union(
        views_footprint(o.event.m0, args, ae.reads),
    ).union(views_index_words(args, ae.writes))
}

/// Two trace ops of different invocations that happens-before leaves unordered.
pub open spec fn unordered(d: Deployment, r: Run, i: int, i2: int) -> bool {
    &&& r.trace.ops[i].step != r.trace.ops[i2].step
    &&& !hb(d, run_fences(r), r.trace, i, i2)
    &&& !hb(d, run_fences(r), r.trace, i2, i)
}

/// Ownership: two trace ops of different invocations that happens-before leaves unordered touch
/// nothing the other may change: one's stores miss everything the other consults (`op_consults`:
/// loads, stores, the `int_pre` footprint at entry memory, the `int_post` footprint at exit memory,
/// every read view's whole footprint and every write view's index words). Per op pair, not per
/// invocation pair: an invocation may start while the end of an earlier one still runs.
/// Same-invocation pairs are `plan_accesses_safe`'s. It is no trusted assumption:
/// `lemma_ownership_live` (coral-theorems) proves it from the order of the calls and their
/// contracts.
pub open spec fn unordered_invocations_disjoint(d: Deployment, r: Run) -> bool {
    forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] unordered(
            d,
            r,
            i,
            i2,
        ) ==> op_writes(d, r, i).disjoint(op_consults(d, r, i2))
}

/// The bytes trace op `i`'s contract lets it store: its write views' bytes at its start memory and
/// its invocation's arguments (`event_ok` bounds the real stores by these, given the op's
/// `int_pre`).
pub open spec fn contract_writes(d: Deployment, r: Run, i: int) -> ISet<Addr> {
    let o = r.trace.ops[i];
    views_write_bytes(
        o.event.m0,
        r.invocations[o.step as int].args,
        contract_of(d, o.plan, o.unit as int).events[o.local as int].writes,
    )
}

/// The bytes trace op `i`'s contract consults: its read views' footprint and write views' bytes at
/// its start memory, its write views' index words, its `int_pre` footprint at its start memory and
/// its `int_post` footprint at its end memory, all at its invocation's arguments.
pub open spec fn contract_consults(d: Deployment, r: Run, i: int) -> ISet<Addr> {
    let o = r.trace.ops[i];
    let ae = contract_of(d, o.plan, o.unit as int).events[o.local as int];
    let args = r.invocations[o.step as int].args;
    views_footprint(o.event.m0, args, ae.reads).union(
        views_write_bytes(o.event.m0, args, ae.writes),
    ).union(views_index_words(args, ae.writes)).union(
        asserts_footprint(o.event.m0, args, ae.int_pre),
    ).union(asserts_footprint(o.event.m1, args, ae.int_post))
}

/// Two different trace ops that happens-before leaves unordered, of one invocation or of two.
/// Different, because nothing orders an op before itself and it consults what it writes: without
/// that word `contracts_apart` would be false of every run that writes, and the assumptions that
/// ask it would promise nothing.
pub open spec fn ops_unordered(d: Deployment, r: Run, i: int, i2: int) -> bool {
    let different = i != i2;
    &&& different
    &&& !hb(d, run_fences(r), r.trace, i, i2)
    &&& !hb(d, run_fences(r), r.trace, i2, i)
}

/// **No data race, at the contracts' level**: two trace ops that happens-before leaves unordered,
/// of one invocation or of two, have contracts that do not meet (one's write bytes miss everything
/// the other's contract consults): each contract's views and entry facts at the op's start memory,
/// its end facts at the op's end memory. It is not said at any memory: two paged writes may share a
/// page under some memory and not under the real one. It reads no real store or load.
/// Coral-theorems shows it op by op (`lemma_apart_next`): by the runner's order, and where a copy
/// runs concurrently with a step by the pages that the two name, once the step met its `int_pre`;
/// with every op's `int_pre`, `event_ok` turns it into `unordered_invocations_disjoint`.
///
/// A part of a collective whose call is not in the trace yet is not meant here: `early_parts_apart`
/// keeps an early part's writes off what the contracts of the trace ops of another invocation or
/// its own name, not its reads off their writes.
///
/// The assumptions that a race would make false ask it, up to the op that they speak of
/// (`unordered_ops_apart_before`): `device_safe`, `device_ok`, `device_trace_wf_ok`, the staged
/// half of `device_ran_logged_calls`, what host work did to memory (`host_memory_truthful`, which
/// gives `host_back_to_back`) and what a kept slot sent (`kept_slots_truthful`). It is proved from
/// other assumptions, about what ran, and what it takes from those must never ask it:
/// `device_trace_logged`, `device_respects_waits`, `completion_reports_truthful`, the launch half
/// of `device_ran_logged_calls`, and from `host_thread_logged` the order of host work and that each
/// host part is logged. Where a copy runs concurrently with a step it takes the step's own facts
/// too, from the assumptions that do ask it: read up to that step, as far as it is shown by then
/// (`unordered_ops_apart_before`).
///
/// A byte is told apart by its device and address, and a device is that of the buffer a call names.
/// A GPU address outside every buffer could be a byte of other memory under another name; only a
/// call with a false integer fact reaches one, which the limit of [`device_safe`] leaves out.
#[verifier::opaque]
pub open spec fn contracts_apart(d: Deployment, r: Run) -> bool {
    forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] ops_unordered(
            d,
            r,
            i,
            i2,
        ) ==> contract_writes(d, r, i).disjoint(contract_consults(d, r, i2))
}

/// Event `e` writes into buffer `b`: a cell of one of its write views lies in it.
#[verifier::opaque]
pub open spec fn event_writes_buffer(e: AtomicEvent, b: BufferId) -> bool {
    exists|k: int| 0 <= k < e.writes.len() && cells_in(#[trigger] e.writes[k].write_units, b)
}

/// Every non-`Stores` entry fact of a later step is carried from an earlier exit fact.
pub open spec fn int_carry_ok(d: Deployment, r: Run) -> bool {
    forall|k: int, x: int|
        0 < k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && !((#[trigger] entry_of(
            d,
            r,
            k,
        )[x]) is Stores) ==> exists|j: int, y: int|
            0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(d, r, j, y, k, x)
}

/// The runtime protocol the engine maintains: every entry fact has a source (`entry_sourced`), and
/// the integer facts at startup hold; every emission is backed; ownership holds; and every
/// invocation's arguments (`invocations_args_ok`) and names (`invocations_names_ok`) are valid.
pub open spec fn runtime_ok(cx: CodecEnv, d: Deployment, r: Run) -> bool {
    &&& forall|k: int, x: int|
        0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len()
            ==> #[trigger] entry_sourced(d, r, k, x)
    &&& startup_ints_ok(d, r)
    &&& forall|e: int|
        0 <= e < r.emitted.len() ==> emission_backed(cx, d, r, #[trigger] r.emitted[e])
    &&& unordered_invocations_disjoint(d, r)
    &&& invocations_args_ok(d, r)
    &&& invocations_names_ok(cx, d, r)
}

/// Entry fact `x` of invocation `k` has a source: it arrives there as ingress, or it is a startup
/// integer fact of invocation 0, or earlier invocations' exit facts carry it (`entry_carried`: an
/// integer fact whole, a stored fact point by point).
pub open spec fn entry_sourced(d: Deployment, r: Run, k: int, x: int) -> bool {
    ||| (is_ingress_assert(d, entry_of(d, r, k)[x]) && arrives(d, r, k, entry_of(d, r, k)[x]))
    ||| (k == 0 && !(entry_of(d, r, k)[x] is Stores))
    ||| emissions_explained::points::entry_carried(d, r, k, x)
}

/// Every invocation is dynamically valid, physical half, no byte has two names across the
/// invocations (`addresses_apart`), and every device buffer is 256-byte aligned inside one
/// allocation the backend gave the run (`buffers_aligned_in_allocations`).
pub open spec fn invocations_args_ok(d: Deployment, r: Run) -> bool {
    &&& forall|k: int|
        0 <= k < r.invocations.len() ==> invocation_args_ok(d, #[trigger] r.invocations[k])
    &&& addresses_apart(d, r)
    &&& buffers_aligned_in_allocations(d, r)
}

/// Bytes `[lo, hi)` of device `dev` lie inside ONE allocation the backend gave the run (two
/// allocations that happen to touch are no memory a kernel may cross).
#[verifier::opaque]
pub open spec fn in_one_allocation(r: Run, dev: DeviceId, lo: int, hi: int) -> bool {
    exists|g: int|
        0 <= g < r.given.len() && #[trigger] r.given[g].0 == dev && r.given[g].1 <= lo && hi
            <= r.given[g].1 + r.given[g].2
}

/// **Device buffers lie in memory the backend gave, 256-byte aligned**: for every invocation, every
/// buffer on a listed device that is not a host starts at a multiple of 256 (`bases_aligned`) and
/// its whole byte range lies inside one allocation the backend gave the run. Host buffers keep
/// their own rule (slots, images, inboxes).
#[verifier::opaque]
pub open spec fn buffers_aligned_in_allocations(d: Deployment, r: Run) -> bool {
    &&& forall|k: int|
        0 <= k < r.invocations.len() ==> bases_aligned(
            #[trigger] r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            d.devices,
        )
    &&& forall|k: int, b: BufferId|
        0 <= k < r.invocations.len() && #[trigger] is_placed_device_buffer(d, r, k, b) ==> {
            let f = d.plans[r.invocations[k].plan as int].frame;
            let args = r.invocations[k].args;
            let (a, e) = buffer_span(args, f, f.buffers[b])->Some_0;
            in_one_allocation(
                r,
                args.base[b].device,
                args.base[b].offset,
                args.base[b].offset + (e - a),
            )
        }
}

/// Buffer `b` of invocation `k` is a device buffer with a place: it is in the invocation's frame,
/// on an allocation of a device that is not a host, with a base and a span.
pub open spec fn is_placed_device_buffer(d: Deployment, r: Run, k: int, b: BufferId) -> bool {
    let f = d.plans[r.invocations[k].plan as int].frame;
    let args = r.invocations[k].args;
    &&& f.buffers.contains_key(b) && f.allocs.contains_key(f.buffers[b].alloc)
    &&& !is_host(d.devices, f.allocs[f.buffers[b].alloc].device)
    &&& args.base.contains_key(b) && buffer_span(args, f, f.buffers[b]) is Some
}

/// One byte, one name: over the arguments of all invocations, two buffers placed on different
/// devices of one node (one process, one address range) have no address number in common. Within a
/// node an address number names one real byte, whatever the device; two nodes share no memory.
/// Ours: the allocator gives each address range to one device and gives no memory back during a
/// run. (That the number is the address which the driver gave is trust assumption `record-grant`.)
/// Without it, two devices naming one real byte would hide a race from every rule that compares
/// addresses.
#[verifier::opaque]
pub open spec fn addresses_apart(d: Deployment, r: Run) -> bool {
    forall|k: int, k2: int, b: BufferId, b2: BufferId, x: Addr, y: Addr|
        0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len() && #[trigger] buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ).contains(x) && #[trigger] buffer_bytes(
            r.invocations[k2].args,
            d.plans[r.invocations[k2].plan as int].frame,
            b2,
        ).contains(y) && x.device != y.device && x.device.0 < d.devices.len() && y.device.0
            < d.devices.len() && d.devices[x.device.0 as int].node
            == d.devices[y.device.0 as int].node ==> x.offset != y.offset
}

/// Every invocation is dynamically valid, naming half (the policy does not matter to names; the
/// world uses the run's step graph and leaves).
pub open spec fn invocations_names_ok(cx: CodecEnv, d: Deployment, r: Run) -> bool {
    forall|k: int|
        0 <= k < r.invocations.len() ==> invocation_names_ok(
            EvaluationContext {
                operator_graph: optimized_graph(d),
                step_graph: r.step_graph,
                policy: arbitrary(),
                codecs: cx,
                ingress: r.ingress,
                weights: r.weights,
            },
            d,
            #[trigger] r.invocations[k],
        )
}

/// A reachable run of a deployment: all that `theorem_serve` asks of a run. Opaque: a proof that
/// needs a conjunct reveals it, so the callers of that theorem do not unfold every run premise.
#[verifier::opaque]
pub open spec fn reachable(sem: Sem, d: Deployment, r: Run) -> bool {
    &&& run_wf(d, r)
    &&& device_trace_ok(d, r)
    &&& kernel_units_ok(sem, d, r)
    &&& ops_in_events(d, r)
    &&& host_built_ok(sem, d, r)
    &&& ingress_ok(sem.codecs, d, r)
    &&& runtime_ok(sem.codecs, d, r)
}

// ---------------------------------------------------------------- Integer facts at startup
/// The first step's integer entry facts hold (index tables the host built and uploaded at startup).
pub open spec fn startup_ints_ok(d: Deployment, r: Run) -> bool {
    r.invocations.len() > 0 ==> forall|x: int|
        0 <= x < entry_of(d, r, 0).len() && !((#[trigger] entry_of(d, r, 0)[x]) is Stores)
            ==> holds(
            no_codecs(),
            invocation_entry(r.invocations[0]),
            r.invocations[0].args,
            IMap::empty(),
            entry_of(d, r, 0)[x],
            IMap::empty(),
        )
}

} // verus!
/// The enums whose variants carry data, apart so that the lint exception below covers only the
/// accessors Verus generates for them; plain cargo, which has no accessors, still denies a missing
/// variant or field doc.
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use crate::execution::run::*;
    #[cfg(verus_keep_ghost)]
    use vstd::prelude::*;

    verus! {

/// What an entry waits on before it may start. Both forms name the part they wait for, never a bare
/// occurrence.
pub enum Wait {
    /// A device wait on part `(e, dev)`.
    Device(EventRef, DeviceId),
    /// A completion of part `(e, dev)` the host observed before it submitted the entry.
    HostObserved(EventRef, DeviceId),
}

/// What the host handed to one device, in order: one op, or one replayed graph, or the note of what
/// the host had seen complete (`Saw`). `num` is a ghost number, larger than the previous entry's in
/// its log and than the number of every token in `known`, the tokens handed to that call (no global
/// counter).
pub enum Submission {
    /// This device's part of occurrence `at`, handed to `stream` after `waits`. A joint event
    /// appears once in each participant's log. `sent` is what the vendor calls received, one per
    /// launch of this device in contract order (an event may hold several launches on one device).
    /// `staged` is `Some(bytes)` for an upload whose bytes the host staged: the op stores exactly
    /// these bytes and loads none.
    Op {
        /// The occurrence.
        at: EventRef,
        /// The entry's ghost number.
        num: nat,
        /// The stream it was handed to.
        stream: nat,
        /// What each launch's vendor call received.
        sent: Seq<Sent>,
        /// The staged bytes of an upload.
        staged: Option<Mem>,
        /// What it waits on.
        waits: ISet<Wait>,
        /// The tokens handed to the call.
        known: ISet<Know>,
    },
    /// One run of captured graph `graph` on `stream`: this device's `launches`, each an occurrence
    /// and the launch's index in its event, in order; `node_of[j]` is the read-back node of
    /// `launches[j]`; `edges` order occurrences (inside the replay nothing else orders two of
    /// them); `waits` hold for every op of it.
    Replay {
        /// The launches, as (occurrence, launch index).
        launches: Seq<(EventRef, nat)>,
        /// The entry's ghost number.
        num: nat,
        /// The stream it was launched on.
        stream: nat,
        /// The captured graph's id.
        graph: nat,
        /// The read-back node of each launch.
        node_of: Seq<nat>,
        /// The order it claims between occurrences.
        edges: ISet<(EventRef, EventRef)>,
        /// What it waits on.
        waits: ISet<Wait>,
        /// The tokens handed to the call.
        known: ISet<Know>,
    },
    /// The host held the evidence in `known` before anything later in this log was submitted.
    Saw {
        /// The occurrences seen complete. The engine always leaves it empty (`saw_pushed`,
        /// `HostSide::saw`): what the host saw is in `known`. Read by `entry_saw`: a named
        /// occurrence orders every later entry of the log (`host_seen_wait`), and needs a `Done`
        /// for each of its parts (`waits_backed_by_tokens`) and an entry of some log
        /// (`logs_ordered`).
        refs: ISet<EventRef>,
        /// The entry's ghost number.
        num: nat,
        /// The tokens handed to the call.
        known: ISet<Know>,
    },
}

/// A token a submit call held, of one session, about part `(e, x)` submitted as the entry of `x`'s
/// log numbered `num`: a live ticket (`Submitted`, made only by that submit) or completion evidence
/// (`Done`, made only by a poll or wait that returned complete). An entry invocations only the
/// tokens handed to its call. A launch, a copy or a replay called without a ticket gives neither.
pub enum Know {
    /// A live ticket: (session, entry number, occurrence, device).
    Submitted(SessionId, nat, EventRef, DeviceId),
    /// Completion evidence: (session, entry number, occurrence, device).
    Done(SessionId, nat, EventRef, DeviceId),
}

/// One word a vendor call receives; `None` when the arguments do not define it.
pub enum SlotWord {
    /// An address.
    Ptr(Option<Addr>),
    /// A number and the bytes it is passed in.
    Scalar(Option<int>, nat),
    /// Zero.
    Null,
}

} // verus!
}
