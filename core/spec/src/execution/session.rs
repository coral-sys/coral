//! `release_claim` specifies token provenance and token emission for a `SessionTrace`,
//! independently of the engine, backend and plugins. `client_may_have_read` describes what a client
//! may read, and `ClientOutput` and `client_output_valid` tie the client's tokens to its request.
//! `ClaimRule` supplies the decode rule's graph placement, vocabulary and rules for dividing
//! outputs into client chunks and ending the request.
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::{
    is_host, buffer_bytes, contract_of, optimized_graph, plan_unit, invocation_exit,
};
use crate::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::{Launch, entry, item_step, views_footprint, views_write_bytes};
use crate::execution::kernel_contract::{CommId, ContractId};
use crate::model::eval::{Sem, Tensor};
use crate::model::graph::{GraphNodeId, StepGraph, ValueId};
#[cfg(verus_keep_ghost)]
use crate::model::graph::{StepId, step_graph_wf, is_pad, parent};
#[cfg(verus_keep_ghost)]
use crate::execution::communicators::member;
use crate::execution::communicators::CommPlace;
use crate::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use crate::execution::host::{host_memory_truthful, host_thread_logged, kept_slots_truthful, ptr_word};
use crate::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::{
    Addr, ItemKey, MemAssert, Point, View, byte_range, cell_addr, cell_bytes, eval_affine,
    guards_hold, in_box, view_footprint,
};
use crate::execution::memory::{Args, DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use crate::serving::request::Served;
use crate::serving::request::{Depth, ReqId, ReqInput, RequestMap};
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::cut;
#[cfg(verus_keep_ghost)]
use crate::execution::run::written::{BodyValues, plans_run, written};
use crate::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use crate::execution::run::{
    CommMembership, EventRef, Run, Sent, SlotWord, Submission, contracts_declared, device_ok,
    device_respects_waits, device_safe, event_of, exit_of, is_event, completion_reports_truthful,
    launches_on, logged, device_ran_logged_calls, peer_is_host, sent_matches,
    submissions_at_most_once, device_trace_logged, device_trace_wf_ok,
};
use crate::execution::run::{Emission, RecordedGraph, SessionId, SubmitLog};
use crate::model::value::TensorDataV;
use vstd::prelude::*;
use crate::serving::session::ClientOutput;

verus! {

// ---------------------------------------------------------------- What a server did
/// One decode rule, as mathematics: its place in the graph, its vocabulary, and the values it puts
/// into the leaves.
pub ghost struct ClaimRule {
    /// Where the decode rule stands in the graph.
    pub links: LinksV,
    /// The token IDs of the vocabulary.
    pub valid: ISet<TensorDataV>,
    /// The rule's value of a leaf that depends on its place alone.
    pub place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    /// The rule's value of a leaf that depends on the request: its settings and seed.
    pub request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
    /// The requests the rule serves.
    pub admits: spec_fn(ReqInput) -> bool,
    /// The seed that a request gives itself.
    pub seed: spec_fn(ReqInput) -> Option<u64>,
    /// How the rule cuts the outputs of a request's steps into its client's output, and when it
    /// calls the request done. The core asks beside it that the tokens of the client's output are
    /// the outputs' own, in order (`output_tokens_in_order`); how many, where to stop and when to
    /// say done is the rule's to say. **Of a rule from outside, this is its author's word.**
    pub cut: spec_fn(ReqInput, ClientOutput, Seq<TensorDataV>) -> bool,
}

/// What the pinned files say, as verified startup computed it once. **`release_claim` does not say
/// that it is what they say**: that the other fields are read from the files of `pins` is for who
/// hands out the claim to say, the server's gate. The claim alone is not the whole promise.
pub ghost struct PinnedStartup {
    /// The deployment.
    pub d: Deployment,
    /// What its operators and number formats mean.
    pub sem: Sem,
    /// The contracts, as each plan runs them, that the target's own declarations of its kernels
    /// give, the contracts of merged units, and the copies of the checked form. For a real server
    /// nobody chooses it: verified startup builds each declared contract itself and holds the whole
    /// of the plan's against it. That of a merged unit it computes from the declared contracts of
    /// its parts, and that the unit's one program does what they do one after the other, wired so,
    /// is the target's word too. Like every field here it is what the claim is said of, and not
    /// what it shows: with every pair in it the line `contracts_declared` would say nothing, and
    /// with none no kernel could run.
    pub declared: ISet<(nat, ContractId)>,
    /// By contract, as each plan runs it, the ports whose cells place other items: what the
    /// declaration of its kernel names, and none for most.
    pub placing: spec_fn((nat, ContractId)) -> ISet<int>,
    /// The checkpoint's value at each weight node.
    pub weights: IMap<GraphNodeId, Tensor>,
    /// The decode rules, by the number that a request names. A server with one rule has one entry,
    /// at that rule's number.
    pub rules: IMap<int, ClaimRule>,
    /// Which published files.
    pub pins: PinnedFiles,
}

/// The SHA-256 of each published file that a server was opened from.
pub ghost struct PinnedFiles {
    /// The checkpoint's files, in order.
    pub checkpoint: Seq<Seq<u8>>,
    /// The model, as its canonical bytes.
    pub model: Seq<u8>,
}

/// What the devices and the host were given, as the trusted records hold it.
pub ghost struct SubmissionRecords {
    /// The session.
    pub sid: SessionId,
    /// The submission log of each GPU and host.
    pub logs: IMap<DeviceId, SubmitLog>,
    /// Each captured graph.
    pub captured: IMap<(DeviceId, nat), RecordedGraph>,
    /// The device memory given, in order.
    pub given: Seq<(DeviceId, int, nat)>,
    /// What the host's work was, entry by entry.
    pub ran: IMap<(DeviceId, int), HostWorkEntry>,
    /// The device handles of the GPUs, by the device id that each stands for, in the openers'
    /// order.
    pub device_handles: Seq<u64>,
    /// Each GPU's places in the communicators that it joined.
    pub joins: Seq<IMap<CommId, CommPlace>>,
}

/// The values that a host unit computes inside, over the memory it starts from and its arguments.
pub type HostUnitValues = spec_fn(Mem, Args) -> IMap<(int, int), Tensor>;

/// **What a server did, as far as anyone outside it can check.** No engine, backend or plugin type
/// stands here.
pub ghost struct SessionTrace {
    /// What it was opened from.
    pub opened: PinnedStartup,
    /// What the devices and the host were given.
    pub world: SubmissionRecords,
    /// The invocations, in order.
    pub submitted_invocations: Seq<SubmittedInvocation>,
    /// What a host unit of a plan computes inside, which nobody observes: by plan and unit.
    pub inner: spec_fn(nat, int) -> Option<HostUnitValues>,
    /// The step graph.
    pub step_graph: StepGraph,
    /// The values of the leaves that came from outside.
    pub ingress: IMap<ValueId, Tensor>,
    /// Those that the engine itself put in.
    pub engine_fed: ISet<ValueId>,
    /// The values read back.
    pub emitted: Seq<Emission>,
    /// The request table.
    pub table: RequestMap,
    /// What each client asked.
    pub asked: Map<ReqId, ReqInput>,
    /// Of each request that was set aside, the later runs of its text, in order: the numbers that
    /// the server gave them. One for each time that it was set aside. It is what the server noted:
    /// the claim does not say that the run before had ended when a later one began, and needs it
    /// nowhere.
    pub again: Map<ReqId, Seq<ReqId>>,
    /// The output that the server noted for each client. That a client read these tokens and no
    /// others is the gate's to say too, not `release_claim`'s.
    pub client_outputs: IMap<ReqId, ClientOutput>,
    /// The last invocation whose results were read.
    pub upto: nat,
}

/// The inner values of the units that the host computes are the ones `inner` names; the world says
/// those of every other unit.
#[verifier::opaque]
pub open spec fn host_unit_values_match(
    inner: spec_fn(nat, int) -> Option<HostUnitValues>,
    r: Run,
) -> bool {
    forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() ==> (inner(
            r.invocations[k].plan,
            u,
        ) matches Some(f) ==> (#[trigger] r.invocations[k].units[u]).body_values == f(
            entry(r.invocations[k].units[u]),
            r.invocations[k].args,
        ))
}

/// The executions of run `r`, its plan invocations, are those of the invocations that the session's
/// trace `t` submitted, and what their units did is read off the run's own device trace.
#[verifier::opaque]
pub open spec fn executions_match_trace(t: SessionTrace, r: Run) -> bool {
    plans_run(t.opened.d, t.submitted_invocations) && exists|b: BodyValues|
        r.invocations == #[trigger] written(t.opened.d, t.submitted_invocations, r.trace, b)
}

/// **`w` is a run that `t` can be.** Every field that somebody inside the server could choose is
/// `t`'s: only `w.r.trace`, what the devices did, is any, and with it what the invocations' units
/// did.
#[verifier::opaque]
pub open spec fn run_of(t: SessionTrace, w: Served) -> bool {
    let r: Run = w.r;
    &&& w.d == t.opened.d && w.sem == t.opened.sem && w.m == t.table
    &&& r.sid == t.world.sid && r.logs == t.world.logs && r.captured == t.world.captured && r.given
        == t.world.given
    &&& r.weights == t.opened.weights
    &&& r.step_graph == t.step_graph && r.ingress == t.ingress && r.engine_fed == t.engine_fed
        && r.emitted == t.emitted
    &&& executions_match_trace(t, r) && host_unit_values_match(t.inner, r)
}

// ---------------------------------------------------------------- What is assumed
/// **What is assumed of how the devices and the host executed the run**: each conjunct has one
/// entry in the premise ledger, `core/spec/premises`. `device_ok`, about the kernels, is asked
/// apart (`kernel_assumption`). Every one holds only as far as our own duties do, and all of them
/// are asked only of a deployment whose units all run declared contracts (`contracts_declared`): a
/// kernel with another one may write anywhere, into the host's memory too. So of any other
/// deployment nothing at all is assumed here.
pub open spec fn execution_assumptions(t: SessionTrace, r: Run) -> bool {
    let d = t.opened.d;
    contracts_declared(d, t.opened.declared) ==> {
        &&& device_trace_wf_ok(d, r) && device_ran_logged_calls(d, r) && device_respects_waits(d, r)
            && completion_reports_truthful(d, r) && device_safe(d, r) && device_trace_logged(d, r)
        &&& host_thread_logged(d, r, t.world.ran) && host_memory_truthful(d, r, t.world.ran)
        &&& kept_slots_truthful(d, r, t.world.ran)
    }
}

/// **What is assumed of the kernels** (`device_ok`, one entry of the premise ledger), asked only
/// under the same condition and, like the others, only as far as our own duties hold: each finished
/// call kept to its contract's bytes, left its integer facts and copied exactly. That a computed
/// result is right is no part of it.
pub open spec fn kernel_assumption(t: SessionTrace, r: Run) -> bool {
    contracts_declared(t.opened.d, t.opened.declared) ==> device_ok(t.opened.sem, t.opened.d, r)
}

// ---------------------------------------------------------------- What was sent
/// Call `c` is launch `el.1` of occurrence `el.0` on `dev`, at that invocation's arguments. That
/// the contract of the occurrence is a declared one is said once, of every unit that has a launch
/// off the host (`contracts_declared`), so it holds of this one: `dev` is a GPU wherever the claim
/// says this of a call (`theorem_calls_declared`, coral-theorems).
pub open spec fn call_planned(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    c: Sent,
    el: (EventRef, int),
) -> bool {
    let (e, l) = el;
    let ls = event_of(d, r, e).launches;
    &&& is_event(d, r, e) && 0 <= l < ls.len() && ls[l].device == dev && c.code == ls[l].digest
        && sent_matches(d, r, e, l, c)
}

/// The calls of entry `s` of `dev`'s log are its launches, one to one.
#[verifier::opaque]
pub open spec fn entry_planned(d: Deployment, r: Run, dev: DeviceId, s: Submission) -> bool {
    match s {
        Submission::Op { at, sent, .. } => {
            let ix = launches_on(event_of(d, r, at).launches, dev);
            sent.len() == ix.len() && forall|t: int|
                0 <= t < sent.len() ==> call_planned(d, r, dev, #[trigger] sent[t], (at, ix[t]))
        },
        Submission::Replay { launches: at, graph, node_of, .. } => {
            let nodes = r.captured[(dev, graph)].nodes;
            &&& r.captured.contains_key((dev, graph)) && nodes.len() == at.len() && node_of.len()
                == at.len()
            &&& forall|j: int, j2: int|
                0 <= j < j2 < at.len() ==> #[trigger] at[j] != #[trigger] at[j2] && node_of[j]
                    != node_of[j2]
            &&& forall|j: int|
                0 <= j < at.len() ==> node_of[j] < nodes.len() && call_planned(
                    d,
                    r,
                    dev,
                    nodes[node_of[j] as int],
                    ((#[trigger] at[j]).0, at[j].1 as int),
                )
        },
        Submission::Saw { .. } => true,
    }
}

/// Call `c` moves `len` bytes from `from` to `to`, and those are what the plan's event reads and
/// writes at the invocation's arguments.
pub open spec fn copy_moves(
    d: Deployment,
    r: Run,
    e: EventRef,
    c: Sent,
    from: Addr,
    to: Addr,
    len: nat,
) -> bool {
    let st = r.invocations[e.step as int];
    let m = st.units[e.unit as int].events[e.local as int].m0;
    &&& c.words == seq![ptr_word(from), ptr_word(to), SlotWord::Scalar(Some(len as int), 8)]
    &&& views_footprint(m, st.args, event_of(d, r, e).reads) == byte_range(from, len)
    &&& views_write_bytes(m, st.args, event_of(d, r, e).writes) == byte_range(to, len)
}

/// Entry `n` of `dev`'s log holds the copy `e` alone, whose one launch is between `dev` and a host,
/// and moves what the plan says from and to where it says.
#[verifier::opaque]
pub open spec fn copy_alone(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef) -> bool {
    let (s, ls) = (r.logs[dev][n], event_of(d, r, e).launches);
    &&& ls.len() == 1 && peer_is_host(d, ls[0])
    &&& s is Op && s->Op_at == e && s->Op_sent.len() == 1
    &&& exists|from: Addr, to: Addr, len: nat| #[trigger]
        copy_moves(d, r, e, s->Op_sent[0], from, to, len)
    &&& forall|n2: int| #[trigger] logged(r.logs, dev, n2, e) ==> n2 == n
}

/// **Every call that a GPU was given is a launch of the plan, sent once; and every copy stands
/// alone.** It holds whatever the devices did. It is also what ties the invocations' plans and
/// arguments to the words that were really sent.
#[verifier::opaque]
pub open spec fn calls_ok(d: Deployment, r: Run) -> bool {
    &&& submissions_at_most_once(r)
    &&& forall|dev: DeviceId, n: int|
        !is_host(d.devices, dev) && r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len()
            ==> entry_planned(d, r, dev, #[trigger] r.logs[dev][n])
    &&& forall|dev: DeviceId, n: int, e: EventRef|
        !is_host(d.devices, dev) && #[trigger] logged(r.logs, dev, n, e) && copies(
            event_of(d, r, e).launches,
        ) ==> copy_alone(d, r, dev, n, e)
}

/// GPU `dev` joined communicator `at.comm`, as rank `at.rank` of a group of `at.world`: its handle
/// says so.
#[verifier::opaque]
pub open spec fn place_joined(w: SubmissionRecords, dev: DeviceId, at: CommMembership) -> bool {
    exists|i: int| #[trigger]
        member(w.joins, at.comm, i) && i < w.device_handles.len() && DeviceId(
            w.device_handles[i] as nat,
        ) == dev && w.joins[i][at.comm].rank == at.rank && w.joins[i][at.comm].world == at.world
}

/// Every call of entry `s` of `dev`'s log that names a communicator names one that `dev` joined, at
/// that rank and that size. The calls of a replay are read from the graph that was captured, each
/// node of it, and not from the plan.
#[verifier::opaque]
pub open spec fn entry_joined(w: SubmissionRecords, dev: DeviceId, s: Submission) -> bool {
    match s {
        Submission::Op { sent, .. } => forall|t: int|
            0 <= t < sent.len() ==> ((#[trigger] sent[t]).comm matches Some(at) ==> place_joined(
                w,
                dev,
                at,
            )),
        Submission::Replay { graph, .. } => {
            let nodes = w.captured[(dev, graph)].nodes;
            w.captured.contains_key((dev, graph)) && forall|j: int|
                0 <= j < nodes.len() ==> ((#[trigger] nodes[j]).comm matches Some(at)
                    ==> place_joined(w, dev, at))
        },
        Submission::Saw { .. } => true,
    }
}

/// **Every collective that a GPU was sent is on a communicator that this GPU joined**, at the rank
/// and the size that it joined it with. That the GPUs of that communicator are one whole group is
/// `handles_cover_collectives`'s to say. That the vendor's call ran on it is what the assumption
/// `record-grant` says.
#[verifier::opaque]
pub open spec fn calls_joined(d: Deployment, w: SubmissionRecords) -> bool {
    forall|dev: DeviceId, n: int|
        !is_host(d.devices, dev) && w.logs.contains_key(dev) && 0 <= n < w.logs[dev].len()
            ==> entry_joined(w, dev, #[trigger] w.logs[dev][n])
}

/// No device is named twice: each GPU has one handle at most.
#[verifier::opaque]
pub open spec fn device_handles_distinct(handles: Seq<u64>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < handles.len() ==> #[trigger] handles[i] != #[trigger] handles[j]
}

/// Some launch names a peer.
#[verifier::opaque]
pub open spec fn copies(ls: Seq<Launch>) -> bool {
    exists|l: int| 0 <= l < ls.len() && (#[trigger] ls[l]).peer is Some
}

// ---------------------------------------------------------------- What went out whole, and what
// came back
/// Entry `n` of `dev`'s log is launch `l` of occurrence `e`: by itself, or as one of a replayed
/// graph.
#[verifier::opaque]
pub open spec fn launch_sent(
    logs: IMap<DeviceId, SubmitLog>,
    dev: DeviceId,
    n: int,
    e: EventRef,
    l: int,
) -> bool {
    logs.contains_key(dev) && 0 <= n < logs[dev].len() && match logs[dev][n] {
        Submission::Op { at, .. } => at == e,
        Submission::Replay { launches: at, .. } => exists|j: int|
            0 <= j < at.len() && #[trigger] at[j] == (e, l as nat),
        Submission::Saw { .. } => false,
    }
}

/// **Each invocation up to the last one read was sent whole**: every launch of its plan on a GPU is
/// on that GPU's log. `calls_ok` says the other way round that each call on a log is a launch of an
/// invocation; with it, an entry of one event holds all its calls on that GPU. A host's own part is
/// not asked. Nor is an invocation after `upto`, which nobody read: it may be in flight, or have
/// failed half way. A log says what a GPU was given, not that the call succeeded.
#[verifier::opaque]
pub open spec fn invocations_sent(d: Deployment, r: Run, upto: nat) -> bool {
    forall|e: EventRef, l: int|
        #![trigger event_of(d, r, e).launches[l]]
        is_event(d, r, e) && e.step <= upto && 0 <= l < event_of(d, r, e).launches.len()
            && !is_host(d.devices, event_of(d, r, e).launches[l].device) ==> exists|n: int|
         #[trigger]
            launch_sent(r.logs, event_of(d, r, e).launches[l].device, n, e, l)
}

/// Entry `at.1` of host `at.0` is emission `e`'s read, of the bytes that `view` names: by the
/// invocation of what the host ran it returned a range that is not empty, that holds every byte of
/// the view, and that lies in a buffer of the view. So it is no read of another node's buffer.
/// Where a guard of the view does not hold in memory the view may name no byte: then the buffer
/// alone says it. Two nodes of one invocation may share a host buffer: then a read of it is one of
/// both.
///
/// It speaks of the node and not of the item: the read brings back the items of every request in
/// the invocation, and which one is `e`'s is not said here. And the range is the host's own memory:
/// that the host read its slot is said, not that the GPU's bytes were in it, nor that the read came
/// after the copy that brings them. That order is said under `execution_assumptions`.
#[verifier::opaque]
pub open spec fn emission_read_by_host(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    e: Emission,
    view: View,
    at: (DeviceId, int),
) -> bool {
    let st = r.invocations[e.invocation as int];
    &&& is_event(d, r, e.read) && e.read.step == e.invocation && is_host(d.devices, at.0) && logged(
        r.logs,
        at.0,
        at.1,
        e.read,
    )
    // An entry by itself: a replayed graph on a host's log would let one read stand for many
    // invocations.
    &&& r.logs[at.0][at.1] is Op
    &&& ran.contains_key(at) && (ran[at] matches HostWorkEntry::Read { src, .. } && src.len > 0
        && src.device == at.0 && view_footprint(invocation_exit(st), st.args, view).subset_of(
        src.addrs(),
    ) && exists|c: int|
        0 <= c < view.cells.len() && src.addrs().subset_of(
            buffer_bytes(st.args, d.plans[st.plan as int].frame, (#[trigger] view.cells[c]).buffer),
        ))
}

/// Emission `e` came back from its invocation: the invocation is one up to `upto` and lists the
/// value's step, its plan hands the value's node to the host at exit fact `e.via`, and a host read
/// those bytes.
#[verifier::opaque]
pub open spec fn emission_read_back(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    upto: nat,
    e: Emission,
) -> bool {
    &&& e.invocation < r.invocations.len() && e.invocation <= upto
        && r.invocations[e.invocation as int].steps.contains(e.value.step)
    &&& e.via < exit_of(d, r, e.invocation as int).len() && (exit_of(
        d,
        r,
        e.invocation as int,
    )[e.via as int] matches MemAssert::Stores { view, target } && target.node == e.value.node
        && exists|at: (DeviceId, int)| #[trigger] emission_read_by_host(d, r, ran, e, view, at))
}

/// **Each value that was written down came back through a host read of its own invocation.** It
/// says where a value came back, not that it is what the returned bytes hold, nor that a GPU
/// computed them: that is said under `execution_assumptions` and `device_ok` alone.
#[verifier::opaque]
pub open spec fn emissions_read_back(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    upto: nat,
) -> bool {
    forall|i: int|
        0 <= i < r.emitted.len() ==> emission_read_back(d, r, ran, upto, #[trigger] r.emitted[i])
}

/// Item `item` is one that emission `e`'s exit fact counts at the arguments of its invocation, and
/// it has a place: a point of that item where the fact's guards hold and every cell has an address
/// and a width. So its bytes are among those that `emission_read_by_host` has in the returned
/// range.
#[verifier::opaque]
pub open spec fn emitted_item_counted(d: Deployment, r: Run, e: Emission, item: int) -> bool {
    let k = e.invocation as int;
    exit_of(d, r, k)[e.via as int] matches MemAssert::Stores { view, .. } && exists|pt: Point|
     #[trigger]
        in_box(r.invocations[k].args, pt, view.rank, view.bounds) && pt.len() > 0 && pt[0] == item
            && view.cells.len() > 0 && guards_hold(
            invocation_exit(r.invocations[k]),
            r.invocations[k].args,
            pt,
            view.guards,
        ) && forall|c: int|
            0 <= c < view.cells.len() ==> view.cells[c].dtype.width > 0 && (#[trigger] cell_addr(
                invocation_exit(r.invocations[k]),
                r.invocations[k].args,
                pt,
                view.cells[c],
            )) is Some
}

/// The items that emissions `e` and `e2` of one invocation came from lie apart: two items of one
/// exit fact, or items of two exit facts, have no byte in common, at the exit of the invocation.
#[verifier::opaque]
pub open spec fn places_apart(d: Deployment, r: Run, e: Emission, e2: Emission) -> bool {
    let st = r.invocations[e.invocation as int];
    let v = exit_of(d, r, e.invocation as int)[e.via as int]->Stores_view;
    let v2 = exit_of(d, r, e.invocation as int)[e2.via as int]->Stores_view;
    forall|p: Point, q: Point, c: int, c2: int|
        #![trigger cell_bytes(invocation_exit(st), st.args, p, v.cells[c]), cell_bytes(invocation_exit(st), st.args, q, v2.cells[c2])]
        in_box(st.args, p, v.rank, v.bounds) && in_box(st.args, q, v2.rank, v2.bounds) && p.len()
            > 0 && q.len() > 0 && (p[0] != q[0] || e.via != e2.via) && 0 <= c < v.cells.len() && 0
            <= c2 < v2.cells.len() ==> cell_bytes(
            invocation_exit(st),
            st.args,
            p,
            v.cells[c],
        ).disjoint(cell_bytes(invocation_exit(st), st.args, q, v2.cells[c2]))
}

/// `item` gives each emission an item that its exit fact counts, and outputs of two steps that
/// leave an invocation by one exit are in two items of it. Whatever two items of the invocation
/// are, of one exit or of two, they lie apart (`places_apart`).
#[verifier::opaque]
pub open spec fn emission_items_apart(d: Deployment, r: Run, item: spec_fn(int) -> int) -> bool {
    &&& forall|i: int|
        0 <= i < r.emitted.len() ==> emitted_item_counted(d, r, #[trigger] r.emitted[i], item(i))
    &&& forall|i: int, j: int|
        0 <= i < r.emitted.len() && 0 <= j < r.emitted.len() && (#[trigger] r.emitted[i]).invocation
            == (#[trigger] r.emitted[j]).invocation ==> places_apart(
            d,
            r,
            r.emitted[i],
            r.emitted[j],
        )
    &&& forall|i: int, j: int|
        0 <= i < r.emitted.len() && 0 <= j < r.emitted.len() && (#[trigger] r.emitted[i]).invocation
            == (#[trigger] r.emitted[j]).invocation && r.emitted[i].via == r.emitted[j].via && item(
            i,
        ) == item(j) ==> r.emitted[i].value.step == r.emitted[j].value.step
}

/// **Each output has an item of its own in what its invocation's read brought back.** One choice of
/// items serves all outputs. So by one exit an invocation gives out no more steps than the exit
/// fact counts items at the invocation's arguments. Of steps: that two requests share no step is
/// `owned_once`'s to say, and that one step has one output `emitted_once`'s. `calls_ok` ties the
/// same arguments to the calls that the GPUs were given, and `emission_read_by_host` has every byte
/// of the fact in the range that came back. That item `i` is the item of that very step, and not of
/// its neighbour, is not said here: it rests on words of memory.
#[verifier::opaque]
pub open spec fn emissions_apart(d: Deployment, r: Run) -> bool {
    exists|item: spec_fn(int) -> int| #[trigger] emission_items_apart(d, r, item)
}

/// The three, of the invocations up to `upto`. `ran` is the trusted record of what the hosts ran.
pub open spec fn invocations_sent_and_emissions_read_back(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    upto: nat,
) -> bool {
    invocations_sent(d, r, upto) && emissions_read_back(d, r, ran, upto) && emissions_apart(d, r)
}

// ---------------------------------------------------------------- Whose each step is
/// The rule at `l` has output stages of its own: an input step before the last input token is at
/// neither.
pub open spec fn stages_apart(l: LinksV) -> bool {
    l.input_stage != l.first_stage && l.input_stage != l.stage
}

/// Step `s` gives an output of the rule at `l`: it is at one of its two output stages.
pub open spec fn at_output_stage(t: SessionTrace, l: LinksV, s: StepId) -> bool {
    t.step_graph.steps[s.0 as int].stage == l.first_stage || t.step_graph.steps[s.0 as int].stage
        == l.stage
}

/// **No request is missing from the table**: no rule's input stage is one of its own output stages,
/// and each step of the graph that gives an output is the own step of a table request that began no
/// later (`first_out`), and whose own rule has the step at an output stage. That each table request
/// is one that was asked is `table_asked`'s to say, of the whole table. It speaks of the graph that
/// the invocation shows. That every step which the server ran is in it is said nowhere.
#[verifier::opaque]
pub open spec fn outputs_owned(t: SessionTrace) -> bool {
    &&& forall|k: int| #[trigger]
        t.opened.rules.contains_key(k) ==> stages_apart(t.opened.rules[k].links)
    &&& forall|k: int, s: StepId|
        t.opened.rules.contains_key(k) && s.0 < t.step_graph.steps.len()
            && #[trigger] at_output_stage(t, t.opened.rules[k].links, s) ==> exists|q: ReqId|
         #[trigger]
            t.table.contains_key(q) && t.table[q].first_out <= s.0 && t.table[q].own.contains(s)
                && {
                let l = t.opened.rules[t.table[q].input.rule.0 as int].links;
                t.step_graph.steps[s.0 as int].stage == l.first_stage
                    || t.step_graph.steps[s.0 as int].stage == l.stage
            }
}

/// **Every step reads the weights that the load made, and the last invocation read is one of the
/// trace's**: step 0 of the graph is of each rule's load stage, and every later step is of another
/// stage and has step 0 as its parent on the load edge. Each parent, on any edge, comes before its
/// child (`step_graph_wf`), and steps that are computed together follow each other on each rule's
/// input edge. A step without step 0 as that parent would read no weights at all. Without `upto`
/// below the number of invocations, the run up to it (`read_run`) would be one of invocations that
/// nobody knows. Not said: that the load ended, or that a GPU holds what the files say.
#[verifier::opaque]
pub open spec fn steps_read_loaded_weights(t: SessionTrace) -> bool {
    &&& t.upto < t.submitted_invocations.len() && t.step_graph.steps.len() > 0 && step_graph_wf(
        t.step_graph,
    )
    &&& forall|k: int| #[trigger]
        t.opened.rules.contains_key(k) ==> {
            let l = t.opened.rules[k].links;
            &&& t.step_graph.steps[0].stage == l.load_stage && t.step_graph.group == l.input_edge
            &&& forall|s: StepId|
                0 < s.0 < t.step_graph.steps.len() ==> t.step_graph.steps[s.0 as int].stage
                    != l.load_stage && #[trigger] parent(t.step_graph, s, l.load_edge) == Some(
                    StepId(0),
                )
        }
}

/// **A step is one request's own**: no step is in the `own` of two requests of the table. So the
/// chains that two clients' tokens come from (`chain_ok`) share no step. A step that computed a
/// shared prefix is the own step of one request at most, and of the others it is on the input chain
/// alone. It adds something under the claim's conditions too: without it, two requests with the
/// same input and seed could share a step, and each would read what is its own.
#[verifier::opaque]
pub open spec fn owned_once(m: RequestMap) -> bool {
    forall|q1: ReqId, q2: ReqId, s: StepId|
        m.contains_key(q1) && m.contains_key(q2) && #[trigger] m[q1].own.contains(s)
            && #[trigger] m[q2].own.contains(s) ==> q1 == q2
}

/// **A value comes back at most once**: two entries for one step and node are one entry, so no two
/// tokens are emitted for one output. Then the token that a step was fed and the token that the
/// client got for the step before are one.
#[verifier::opaque]
pub open spec fn emitted_once(emitted: Seq<Emission>) -> bool {
    forall|i: int, j: int|
        0 <= i < emitted.len() && 0 <= j < emitted.len() && (#[trigger] emitted[i]).value == (
        #[trigger] emitted[j]).value ==> i == j
}

/// **The invocations and the graph of steps are of one run**: each step that an invocation lists or
/// names is in the graph, an invocation that lists a step lists the last one that is computed
/// together with it, an invocation lists each step of the graph but padding, and no step is listed
/// by two invocations. That an invocation lists every step it computes is `computed_items_listed`'s
/// to say. Not said: that it computes every step it lists, in which order the invocations take the
/// steps, and that an invocation names no later invocation's step.
#[verifier::opaque]
pub open spec fn steps_in_graph(t: SessionTrace) -> bool {
    &&& forall|k: int, s: StepId|
        0 <= k < t.submitted_invocations.len()
            && #[trigger] t.submitted_invocations[k].steps.contains(s) ==> s.0
            < t.step_graph.steps.len() && t.submitted_invocations[k].steps.contains(
            t.step_graph.steps[s.0 as int].last,
        )
    &&& forall|k: int, x: ItemKey|
        0 <= k < t.submitted_invocations.len()
            && #[trigger] t.submitted_invocations[k].names.contains_key(x)
            ==> t.submitted_invocations[k].names[x].0 < t.step_graph.steps.len()
    &&& forall|s: StepId|
        s.0 < t.step_graph.steps.len() && !#[trigger] is_pad(
            optimized_graph(t.opened.d),
            t.step_graph,
            s,
        ) ==> exists|k: int|
            0 <= k < t.submitted_invocations.len()
                && #[trigger] t.submitted_invocations[k].steps.contains(s)
    &&& forall|k: int, k2: int, s: StepId|
        0 <= k < t.submitted_invocations.len() && 0 <= k2 < t.submitted_invocations.len()
            && #[trigger] t.submitted_invocations[k].steps.contains(s)
            && #[trigger] t.submitted_invocations[k2].steps.contains(s) ==> k == k2
}

// ---------------------------------------------------------------- What a call computes
/// **A unit that computes has no item that its invocation does not list**, whatever the memory
/// holds (`m` is any). No invocation lists a step twice. And of each unit whose contract has a
/// body, `unit_items_listed`: the count of its items has a value, at least zero and at most as many
/// as the invocation lists steps; an item that has a name names a listed step; the items of a unit
/// whose keys read no word of memory are listed steps one behind the other, from the one that item
/// 0's key names on; and an item whose key is `x` is the `x`-th of them if there is one, and
/// nameless if there is none: so an item past the listed ones is no step, and its miss is on
/// nobody's account. `calls_ok` ties the calls to a GPU to these very arguments.
///
/// Not said: that a unit has every listed item, for it may begin behind the first, as one of
/// several GPUs with items of their own does, or end before the last; that a key which reads a word
/// of memory has a value and lies among the listed items, so a pick may name nothing; that a pick
/// reads the right word; anything of a unit without a body, such as a copy, or of a host's unit
/// beside its count and names; and that a listed step was computed. That its invocation's calls
/// were sent is `invocations_sent`'s to say, of the invocations that were read. That a listed step
/// is in the graph of steps, and in one invocation only, is `steps_in_graph`'s to say.
#[verifier::opaque]
pub open spec fn computed_items_listed(t: SessionTrace) -> bool {
    &&& forall|k: int|
        0 <= k < t.submitted_invocations.len() ==> (
        #[trigger] t.submitted_invocations[k]).steps.no_duplicates()
    &&& forall|k: int, u: int, m: Mem|
        0 <= k < t.submitted_invocations.len() && 0 <= u
            < t.opened.d.plans[t.submitted_invocations[k].plan as int].units.len() && contract_of(
            t.opened.d,
            t.submitted_invocations[k].plan,
            u,
        ).body.len() > 0 ==> #[trigger] unit_items_listed(
            t.opened.d,
            t.submitted_invocations[k],
            u,
            m,
        )
}

/// The items of unit `u` of invocation `r`, at memory `m`, are items that the invocation lists.
#[verifier::opaque]
pub open spec fn unit_items_listed(d: Deployment, r: SubmittedInvocation, u: int, m: Mem) -> bool {
    let b = plan_unit(d, r.plan, u).binding;
    eval_affine(m, r.args, Seq::empty(), contract_of(d, r.plan, u).items) matches Some(n) && {
        &&& 0 <= n <= r.steps.len()
        &&& forall|i: int|
            0 <= i < n ==> {
                &&& #[trigger] item_step(m, r.args, r.names, b, i) matches Some(s)
                    ==> r.steps.contains(s)
                &&& b.item_index.words.len() == 0 ==> (eval_affine(
                    m,
                    r.args,
                    seq![0int],
                    b.item_index,
                ) matches Some(x) && 0 <= x + i < r.steps.len() && item_step(
                    m,
                    r.args,
                    r.names,
                    b,
                    i,
                ) == Some(r.steps[x + i]))
                &&& eval_affine(m, r.args, seq![i], b.item_index) matches Some(x) ==> item_step(
                    m,
                    r.args,
                    r.names,
                    b,
                    i,
                ) == (if 0 <= x < r.steps.len() {
                    Some(r.steps[x])
                } else {
                    None
                })
            }
    }
}

} // verus!
