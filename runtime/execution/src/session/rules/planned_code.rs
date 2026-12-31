//! **Every call in a GPU's log is a launch of its plan, one to one, and every copy stands alone**:
//! `execution::session::calls_ok` for a session's run (`lemma_session_calls_ok`). This holds for
//! any number of GPUs, on any stream, for single launches and for replays.
//!
//! - The calls of an entry are its launches on that GPU, one to one. For a replay, the graph's
//!   nodes are the launches that the replay lists. Each call was sent under the launch digest that
//!   the plan names, with the words that the plan gives. No occurrence is in two entries of one
//!   log. Kernels, library products and collectives are all launches here. That a launch of the
//!   plan is an instance of the kernel's own declaration is a statement about the deployment, not
//!   about a log.
//!
//! - A launch with a peer is a copy between the GPU and a host: one entry with one call, whose
//!   three words are the source, the destination and the length that the plan gives. No other entry
//!   of that GPU's log holds it, and no replay does. No launch has a GPU as its peer.
//!
//! A log says what was sent, not what ran. That the vendor call was made with what the entry
//! records, that the code that ran is the code loaded under the digest, and that a copy entry of
//! one range is one vendor copy call are trusted assumptions. The logs of hosts are not covered.
//!
//! Two premises are not proved here: that the run is one of the session (`session_runs`, which
//! every lemma about a session's run requires), and that each log entry is what its plan says
//! (`submitted_launches_ok`, a clause of `record_physical_facts`).
//!
//! This file belongs to the submission rules, and uses no trusted statement about devices.
#[cfg(verus_keep_ghost)]
use crate::session::control::built::{built, to_host};
#[cfg(verus_keep_ghost)]
use crate::session::control::planned::{item_copies, lemma_planned_at, record_planned, works_planned};
#[cfg(verus_keep_ghost)]
use crate::session::producer::lemma_holds_run;
#[cfg(verus_keep_ghost)]
use crate::session::rules::first::at_most_once::lemma_session_at_most_once;
#[cfg(verus_keep_ghost)]
use crate::session::rules::replays_match::lemma_session_replays_match;
#[cfg(verus_keep_ghost)]
use crate::session::session_run::{lemma_session_runs, session_runs, SessionParts};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::graph::lemma_launches_on_all;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{lemma_logged_entry, lemma_logged_replay};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::lemma_listed_entries;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::replayed::{lemma_replay_lists, lemma_replay_lists_on};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    captures_of, entry_matches_event, lemma_device_owner, lemma_item_parts, log_of, occurrence,
    owner_id, owner_in, run_of_record, Doing, LogOwner,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::named::{lemma_copy_reads_named, lemma_copy_writes_named};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::plan::lemma_copy_planned;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::peer_writes::{lemma_peer_one_event, lemma_peer_one_launch};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{ContractData, DeploymentData};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    call_planned, calls_ok, copies, copy_alone, copy_moves, entry_planned,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{copy_sent, Backend, DevRange, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::ptr_word;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    args_ok, contract_of, is_host, plan_unit, Deployment, SemanticsEnv,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ContractId, Launch};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::copy_peers_host;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Entry `n` of the log of `dev` exists, and `dev` is not a host.
// verus-lint: allow(no-new-open-spec): which entries the claim's words on the calls speak of; the session's control names one
pub open spec fn gpu_entry(d: Deployment, r: Run, dev: DeviceId, n: int) -> bool {
    !is_host(d.devices, dev) && r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len()
}

/// The contract that occurrence `e` runs, as plan data.
spec fn contract_ran(dd: DeploymentData, r: Run, e: EventRef) -> ContractData {
    dd.contracts@[dd.plans@[r.invocations[e.step as int].plan as int].units@[e.unit as int].contract.0 as int]
}

// ---------------------------------------------------------------- A call is a launch
/// Call `t` of an `Op` is the launch at index `t` among the event's launches on the device, and
/// there are as many calls as such launches.
proof fn lemma_op_calls(d: Deployment, r: Run, dev: DeviceId, n: int)
    requires
        submitted_launches_ok(d, r),
        gpu_entry(d, r, dev, n),
        r.logs[dev][n] is Op,
    ensures
        ({
            let (e, sent) = (r.logs[dev][n]->Op_at, r.logs[dev][n]->Op_sent);
            let ix = launches_on(event_of(d, r, e).launches, dev);
            &&& sent.len() == ix.len()
            &&& forall|t: int|
                0 <= t < sent.len() ==> call_planned(d, r, dev, #[trigger] sent[t], (e, ix[t]))
        }),
{
    let s = r.logs[dev][n];
    let e = s->Op_at;
    assert(calls_match_launches(d, r, e, dev, s->Op_sent));
    lemma_launches_on_all(event_of(d, r, e).launches, dev);
    reveal(calls_match_launches);
    reveal(sent_matches);
}

/// Launch `j` of a replay's list is a launch of its event on this device, from
/// `submitted_launches_ok`. This is a lemma of its own because beside other facts the clause about
/// replays is expensive for the solver: each launch on the device names an index in the list, whose
/// launch names an index again.
proof fn lemma_replay_listed(d: Deployment, r: Run, dev: DeviceId, n: int, j: int)
    requires
        submitted_launches_ok(d, r),
        gpu_entry(d, r, dev, n),
        r.logs[dev][n] is Replay,
        0 <= j < r.logs[dev][n]->Replay_launches.len(),
    ensures
        ({
            let (e, l) = r.logs[dev][n]->Replay_launches[j];
            let ls = event_of(d, r, e).launches;
            &&& is_event(d, r, e) && d.contracts.contains_key(
                plan_unit(d, r.invocations[e.step as int].plan, e.unit as int).contract,
            )
            &&& l < ls.len() && ls[l as int].device == dev
        }),
{
}

/// A replay lists no launch twice.
proof fn lemma_replay_distinct(d: Deployment, r: Run, dev: DeviceId, n: int, j: int, j2: int)
    requires
        submitted_launches_ok(d, r),
        gpu_entry(d, r, dev, n),
        r.logs[dev][n] is Replay,
        0 <= j < j2 < r.logs[dev][n]->Replay_launches.len(),
    ensures
        r.logs[dev][n]->Replay_launches[j] != r.logs[dev][n]->Replay_launches[j2],
{
}

/// The occurrence of an `Op` has a launch on the log's GPU.
proof fn lemma_op_event(d: Deployment, r: Run, dev: DeviceId, n: int) -> (l: int)
    requires
        submitted_launches_ok(d, r),
        gpu_entry(d, r, dev, n),
        r.logs[dev][n] is Op,
    ensures
        ({
            let e = r.logs[dev][n]->Op_at;
            &&& is_event(d, r, e) && d.contracts.contains_key(
                plan_unit(d, r.invocations[e.step as int].plan, e.unit as int).contract,
            )
            &&& 0 <= l < event_of(d, r, e).launches.len() && event_of(d, r, e).launches[l].device
                == dev
        }),
{
    let e = r.logs[dev][n]->Op_at;
    assert(parts(d, r, e).contains(dev));
    choose|l: int|
        0 <= l < event_of(d, r, e).launches.len() && (#[trigger] event_of(
            d,
            r,
            e,
        ).launches[l]).device == dev
}

/// Every occurrence that an entry of a GPU's log names is an event of its plan, with a launch on
/// that GPU.
proof fn lemma_entry_event(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef) -> (l: int)
    requires
        submitted_launches_ok(d, r),
        gpu_entry(d, r, dev, n),
        entry_has(r.logs[dev][n], e),
    ensures
        is_event(d, r, e) && d.contracts.contains_key(
            plan_unit(d, r.invocations[e.step as int].plan, e.unit as int).contract,
        ),
        0 <= l < event_of(d, r, e).launches.len() && event_of(d, r, e).launches[l].device == dev,
{
    hide(submitted_launches_ok);
    let s = r.logs[dev][n];
    reveal(entry_has);
    if s is Op {
        lemma_op_event(d, r, dev, n)
    } else {
        let j = choose|j: int|
            0 <= j < s->Replay_launches.len() && (#[trigger] s->Replay_launches[j]).0 == e;
        lemma_replay_listed(d, r, dev, n, j);
        s->Replay_launches[j].1 as int
    }
}

/// **The nodes of a replayed graph are the launches that the entry lists, one to one**: each launch
/// has a node of its own, and there are as many nodes as launches.
proof fn lemma_replay_calls(d: Deployment, r: Run, dev: DeviceId, n: int)
    requires
        submitted_launches_ok(d, r),
        replays_match(d, r),
        gpu_entry(d, r, dev, n),
        r.logs[dev][n] is Replay,
    ensures
        ({
            let s = r.logs[dev][n];
            let (at, node_of, nodes) = (
                s->Replay_launches,
                s->Replay_node_of,
                r.captured[(dev, s->Replay_graph)].nodes,
            );
            &&& r.captured.contains_key((dev, s->Replay_graph)) && nodes.len() == at.len()
                && node_of.len() == at.len()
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
        }),
{
    hide(submitted_launches_ok);
    let s = r.logs[dev][n];
    let (at, node_of, nodes) = (
        s->Replay_launches,
        s->Replay_node_of,
        r.captured[(dev, s->Replay_graph)].nodes,
    );
    assert(replay_ok(d, r, dev, s)) by {
        reveal(replays_match);
    }
    reveal(replay_ok);
    assert forall|j: int, j2: int| 0 <= j < j2 < at.len() implies #[trigger] at[j]
        != #[trigger] at[j2] && node_of[j] != node_of[j2] by {
        lemma_replay_distinct(d, r, dev, n, j, j2);
    }
    assert forall|j: int| 0 <= j < at.len() implies node_of[j] < nodes.len() && call_planned(
        d,
        r,
        dev,
        nodes[node_of[j] as int],
        ((#[trigger] at[j]).0, at[j].1 as int),
    ) by {
        lemma_replay_listed(d, r, dev, n, j);
        reveal(sent_matches);
    }
}

/// A launch's peer, if it names one, is a host.
proof fn lemma_peer_host(d: Deployment, r: Run, e: EventRef, l: int)
    requires
        copy_peers_host(d),
        is_event(d, r, e),
        0 <= l < event_of(d, r, e).launches.len(),
        event_of(d, r, e).launches[l].peer is Some,
    ensures
        peer_is_host(d, event_of(d, r, e).launches[l]),
{
    reveal(copy_peers_host);
    let (p, u, j) = (r.invocations[e.step as int].plan as int, e.unit as int, e.local as int);
    assert(contract_of(d, p as nat, u).events[j].launches[l].peer is Some);
}

/// **An occurrence's event is the one in its plan's data**: the unit and the contract are listed,
/// and the event denotes that of the data, launch by launch.
proof fn lemma_event_data(dd: DeploymentData, r: Run, e: EventRef)
    requires
        is_event(dd.den(), r, e),
        dd.den().contracts.contains_key(
            plan_unit(dd.den(), r.invocations[e.step as int].plan, e.unit as int).contract,
        ),
    ensures
        ({
            let (p, k) = (r.invocations[e.step as int].plan as int, contract_ran(dd, r, e));
            &&& p < dd.plans@.len() && e.unit < dd.plans@[p].units@.len()
            &&& dd.plans@[p].units@[e.unit as int].contract.0 < dd.contracts@.len()
            &&& contract_of(dd.den(), p as nat, e.unit as int) == k.den()
            &&& e.local < k.events@.len() && event_of(dd.den(), r, e)
                == k.events@[e.local as int].den()
            &&& event_of(dd.den(), r, e).launches.len() == k.events@[e.local as int].launches@.len()
            &&& forall|l: int|
                0 <= l < k.events@[e.local as int].launches@.len() ==> #[trigger] event_of(
                    dd.den(),
                    r,
                    e,
                ).launches[l] == k.events@[e.local as int].launches@[l].den()
        }),
{
    let d = dd.den();
    let (p, u) = (r.invocations[e.step as int].plan as int, e.unit as int);
    assert(d.plans[p] == dd.plans@[p].den());
    lemma_plan_den(dd.plans@[p]);
    assert(d.plans[p].units[u] == dd.plans@[p].units@[u].den());
    assert(plan_unit(d, p as nat, u).contract == ContractId(
        dd.plans@[p].units@[u].contract.0 as nat,
    ));
    lemma_unit_contract(dd, p, u);
    let k = contract_ran(dd, r, e);
    lemma_contract_den(k);
    lemma_event_den(k.events@[e.local as int]);
}

/// **The calls of one entry are its launches, one to one** (`execution::session::entry_planned`).
proof fn lemma_entry_planned(d: Deployment, r: Run, dev: DeviceId, n: int)
    requires
        submitted_launches_ok(d, r),
        replays_match(d, r),
        gpu_entry(d, r, dev, n),
    ensures
        entry_planned(d, r, dev, r.logs[dev][n]),
{
    hide(submitted_launches_ok);
    let s = r.logs[dev][n];
    match s {
        Submission::Op { .. } => {
            lemma_op_calls(d, r, dev, n);
            reveal(entry_planned);
        },
        Submission::Replay { .. } => {
            lemma_replay_calls(d, r, dev, n);
            let (at, node_of, nodes) = (
                s->Replay_launches,
                s->Replay_node_of,
                r.captured[(dev, s->Replay_graph)].nodes,
            );
            // The bound for a proof that has only the node, not the launch.
            assert forall|j: int| 0 <= j < at.len() implies #[trigger] node_of[j] < nodes.len() by {
                assert(at[j] == at[j]);
            }
            reveal(entry_planned);
        },
        Submission::Saw { .. } => {
            reveal(entry_planned);
        },
    }
}

// ---------------------------------------------------------------- A copy stands alone
/// The contract of a copy has one event with one launch.
proof fn lemma_copy_single(dd: DeploymentData, r: Run, e: EventRef)
    requires
        copies_ok(dd),
        is_event(dd.den(), r, e),
        dd.den().contracts.contains_key(
            plan_unit(dd.den(), r.invocations[e.step as int].plan, e.unit as int).contract,
        ),
        copies(event_of(dd.den(), r, e).launches),
    ensures
        e.local == 0,
        event_of(dd.den(), r, e).launches.len() == 1,
        event_of(dd.den(), r, e).launches[0].peer is Some,
{
    let d = dd.den();
    reveal(copies);
    let l = choose|l: int|
        0 <= l < event_of(d, r, e).launches.len() && (#[trigger] event_of(
            d,
            r,
            e,
        ).launches[l]).peer is Some;
    lemma_event_data(dd, r, e);
    let k = contract_ran(dd, r, e);
    let c =
        dd.plans@[r.invocations[e.step as int].plan as int].units@[e.unit as int].contract.0 as int;
    assert(dd.contracts@[c] == k);
    lemma_launch_den(k.events@[e.local as int].launches@[l]);
    lemma_peer_one_event(dd, c, e.local as int, l);
    lemma_peer_one_launch(dd, c, e.local as int, l);
}

/// **A copy call of one pair names the bytes that the plan's event moves.**
proof fn lemma_copy_moves(
    dd: DeploymentData,
    r: Run,
    e: EventRef,
    code: Seq<u8>,
    from: DevRange,
    to: DevRange,
)
    requires
        copies_ok(dd) && input_bounds_ok(dd),
        is_event(dd.den(), r, e) && e.local == 0,
        dd.den().contracts.contains_key(
            plan_unit(dd.den(), r.invocations[e.step as int].plan, e.unit as int).contract,
        ),
        event_of(dd.den(), r, e).launches.len() == 1 && event_of(
            dd.den(),
            r,
            e,
        ).launches[0].peer is Some,
        args_ok(dd.den(), r.invocations[e.step as int].plan, r.invocations[e.step as int].args),
        sent_matches(dd.den(), r, e, 0, copy_sent(code, seq![(from, to)])),
    ensures
        copy_moves(
            dd.den(),
            r,
            e,
            copy_sent(code, seq![(from, to)]),
            from.addr(),
            to.addr(),
            from.len(),
        ),
{
    let d = dd.den();
    let st = r.invocations[e.step as int];
    let (p, u, m) = (st.plan as int, e.unit as int, st.units[e.unit as int].events[0].m0);
    let c = copy_sent(code, seq![(from, to)]);
    let n = from.len();
    assert(c.words =~= seq![
        ptr_word(from.addr()),
        ptr_word(to.addr()),
        SlotWord::Scalar(Some(n as int), 8),
    ]) by {
        reveal(copy_sent);
        let list = seq![(from, to)];
        assert(list.len() == 1 && list[0] == (from, to));
        assert(0int / 3 == 0 && 1int / 3 == 0 && 2int / 3 == 0);
    }
    assert(c.words == received(event_of(d, r, e).launches[0], st.args, m)) by {
        reveal(sent_matches);
    }
    lemma_event_data(dd, r, e);
    let k = lemma_copy_planned(dd, p, u, st.args, 0).0;
    assert(event_of(d, r, e) == k.den().events[0]);
    lemma_copy_reads_named(k, st.args, m, from.addr(), n as int);
    lemma_copy_writes_named(k, st.args, m, to.addr(), n as int);
}

/// The index of the device whose log is that of `dev`. A GPU's log is not that of a host.
proof fn lemma_gpu_row<B: Backend>(s: Sides<B>, d: Deployment, r: Run, dev: DeviceId) -> (x: usize)
    requires
        s.logs_are(r.logs),
        forall|j: int|
            0 <= j < s.hosts().len() ==> is_host(d.devices, (#[trigger] s.hosts()[j]).host()),
        r.logs.contains_key(dev),
        !is_host(d.devices, dev),
    ensures
        x < s.devices().len(),
        log_of(s, LogOwner::Device(x)) == r.logs[dev],
        owner_id(s, LogOwner::Device(x)) == dev,
        owner_in(s, LogOwner::Device(x)),
{
    reveal(Sides::logs_are);
    s.lemma_counts();
    let ds = s.devices();
    let x = choose|x: int| 0 <= x < ds.len() && #[trigger] ds[x].view().device == dev;
    lemma_device_owner(s, x as usize);
    x as usize
}

/// `e` is the occurrence of item `i` of record `q` of the session's list.
spec fn item_is<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    q: int,
    i: int,
    e: EventRef,
) -> bool {
    0 <= q < h.lists.0.len() && 0 <= i < h.lists.0[q].ws.len() && e == occurrence(
        h.lists.0[q].k,
        h.lists.0[q].ws[i],
    )
}

/// **An item that copies between a GPU and a host is one of the four kinds of copy**, never a
/// launch, since the list was made from the plan (`item_copies`).
proof fn lemma_copy_item<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    r: Run,
    q: int,
    i: int,
    e: EventRef,
    dev: DeviceId,
)
    requires
        session_runs(h, pe, h.opened.1.raw.den(), r),
        copy_peers_host(h.opened.1.raw.den()),
        item_is(h, r, q, i, e),
        is_event(h.opened.1.raw.den(), r, e),
        event_of(h.opened.1.raw.den(), r, e).launches.len() == 1,
        event_of(h.opened.1.raw.den(), r, e).launches[0].peer is Some,
        event_of(h.opened.1.raw.den(), r, e).launches[0].device == dev,
        !is_host(h.opened.1.raw.den().devices, dev),
    ensures
        h.lists.0[q].ws[i].work is Upload || h.lists.0[q].ws[i].work is RestoreCopy || to_host(
            h.lists.0[q].ws[i].work,
        ),
        args_ok(
            h.opened.1.raw.den(),
            r.invocations[e.step as int].plan,
            r.invocations[e.step as int].args,
        ),
{
    let d = h.opened.1.raw.den();
    let (l, o) = (h.lists, h.opened.0);
    lemma_session_runs(h, pe, d, r);
    lemma_planned_at(d, r, h.sides, h.host, o, l, q);
    let (k, ws) = (l.0[q].k, l.0[q].ws);
    lemma_item_parts(h.sides, k, ws[i]);
    assert(args_ok(d, r.invocations[q].plan, r.invocations[q].args)) by {
        reveal(built);
    }
    assert(item_copies(d, l.2[q].plan, ws[i])) by {
        reveal(works_planned);
        let p = (l.0, l.2);
        assert(record_planned(d, h.sides, h.host, o, p.0[q].k, p.1[q], p.0[q].ws));
        reveal(record_planned);
    }
    lemma_peer_host(d, r, e, 0);
    reveal(item_copies);
}

/// A replay lists no copy: each event that it lists belongs to a launch item of its record.
proof fn lemma_no_replayed_copy<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    r: Run,
    dev: DeviceId,
    n: int,
    e: EventRef,
)
    requires
        session_runs(h, pe, h.opened.1.raw.den(), r),
        copy_peers_host(h.opened.1.raw.den()),
        gpu_entry(h.opened.1.raw.den(), r, dev, n),
        entry_has(r.logs[dev][n], e),
        is_event(h.opened.1.raw.den(), r, e),
        event_of(h.opened.1.raw.den(), r, e).launches.len() == 1,
        event_of(h.opened.1.raw.den(), r, e).launches[0].peer is Some,
        event_of(h.opened.1.raw.den(), r, e).launches[0].device == dev,
    ensures
        !(r.logs[dev][n] is Replay),
{
    let d = h.opened.1.raw.den();
    let (s, l) = (r.logs[dev][n], h.lists);
    if s is Replay {
        lemma_session_runs(h, pe, d, r);
        lemma_holds_run(&h.sides, &h.steps, d, r);
        lemma_listed_entries(h.host, h.sides, l, d);
        let owner = LogOwner::Device(lemma_gpu_row(h.sides, d, r, dev));
        let (q, i) = lemma_logged_replay(h.host, h.sides, l.0, l.1, owner, n);
        let rec = (l.0[q].k, l.0[q].frame, l.0[q].ws);
        let (first, run) = lemma_replay_lists(
            rec,
            i,
            dev,
            s,
            captures_of(h.sides, owner),
            l.0[q].held,
        );
        assert(exists|j: int|
            0 <= j < s->Replay_launches.len() && (#[trigger] s->Replay_launches[j]).0 == e) by {
            reveal(entry_has);
        }
        let j = choose|j: int|
            0 <= j < s->Replay_launches.len() && (#[trigger] s->Replay_launches[j]).0 == e;
        let x = lemma_replay_lists_on(rec, first, run, dev, s, j);
        assert(0 <= x < rec.2.len() && rec.2[x].work is Launch) by {
            reveal(run_of_record);
            let y = x - first;
            assert(run[y].ix == run[y].ix);
            assert(first + y == x);
        }
        lemma_copy_item(h, pe, r, q, x, e, dev);
    }
}

/// **The entry of a copy has one call, with one pair of ranges** (`copy_sent`), since the item that
/// placed it is one of the four kinds of copy.
proof fn lemma_copy_entry<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    r: Run,
    dev: DeviceId,
    n: int,
    e: EventRef,
) -> (ft: (DevRange, DevRange))
    requires
        session_runs(h, pe, h.opened.1.raw.den(), r),
        copy_peers_host(h.opened.1.raw.den()),
        gpu_entry(h.opened.1.raw.den(), r, dev, n),
        r.logs[dev][n] is Op && r.logs[dev][n]->Op_at == e,
        is_event(h.opened.1.raw.den(), r, e),
        event_of(h.opened.1.raw.den(), r, e).launches.len() == 1,
        event_of(h.opened.1.raw.den(), r, e).launches[0].peer is Some,
        event_of(h.opened.1.raw.den(), r, e).launches[0].device == dev,
    ensures
        r.logs[dev][n]->Op_sent == seq![copy_sent(B::copy_code(), seq![(ft.0, ft.1)])],
        args_ok(
            h.opened.1.raw.den(),
            r.invocations[e.step as int].plan,
            r.invocations[e.step as int].args,
        ),
{
    let d = h.opened.1.raw.den();
    let (s, l) = (r.logs[dev][n], h.lists);
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    lemma_listed_entries(h.host, h.sides, l, d);
    let owner = LogOwner::Device(lemma_gpu_row(h.sides, d, r, dev));
    lemma_logged_entry(h.host, h.sides, l.0, l.1, owner, n);
    let recs = l.0;
    let (q, i) = choose|q: int, i: int|
        #![trigger recs[q].placed[i]]
        0 <= q < recs.len() && 0 <= i < recs[q].placed.len() && i < recs[q].held.len() && i
            < recs[q].ws.len() && recs[q].placed[i] == (owner, n as nat) && recs[q].ws[i].owner
            == owner && entry_matches_event(
            h.host,
            (recs[q].k, recs[q].frame, recs[q].ws),
            i,
            (h.sides.sid(), owner_id(h.sides, owner), h.sides.uses_copy_stream()),
            log_of(h.sides, owner)[n],
            recs[q].held[i],
            recs[q].left,
        );
    let w = recs[q].ws[i];
    assert(entry_has(s, occurrence(recs[q].k, w))) by {
        reveal(entry_matches_event);
    }
    assert(e == occurrence(recs[q].k, w)) by {
        reveal(entry_has);
    }
    lemma_copy_item(h, pe, r, q, i, e, dev);
    reveal(entry_matches_event);
    match w.work {
        Doing::Upload { dst, fill } => (recs[q].ws[fill as int].work->Host_dst, dst),
        Doing::Read { src, dst } | Doing::Keep { src, dst } | Doing::RestoreCopy { src, dst } => (
            src,
            dst,
        ),
        _ => arbitrary(),
    }
}

/// An event with one launch, on `dev`, has only that launch on `dev`.
proof fn lemma_only_launch(ls: Seq<Launch>, dev: DeviceId)
    requires
        ls.len() == 1 && ls[0].device == dev,
    ensures
        launches_on(ls, dev).len() == 1 && launches_on(ls, dev)[0] == 0,
{
    lemma_launches_on_all(ls, dev);
    let ix = launches_on(ls, dev);
    assert(ls[0].device == dev);
    assert(ix.contains(0));
    if ix.len() > 1 {
        assert(ix[0] < ix[1]);
    }
}

/// A logged copy is an event of the run, and its one launch is on the log's device.
proof fn lemma_copy_logged(dd: DeploymentData, r: Run, dev: DeviceId, n: int, e: EventRef)
    requires
        copies_ok(dd),
        submitted_launches_ok(dd.den(), r),
        gpu_entry(dd.den(), r, dev, n),
        logged(r.logs, dev, n, e),
        copies(event_of(dd.den(), r, e).launches),
    ensures
        entry_has(r.logs[dev][n], e) && is_event(dd.den(), r, e) && e.local == 0,
        dd.den().contracts.contains_key(
            plan_unit(dd.den(), r.invocations[e.step as int].plan, e.unit as int).contract,
        ),
        event_of(dd.den(), r, e).launches.len() == 1,
        event_of(dd.den(), r, e).launches[0].peer is Some,
        event_of(dd.den(), r, e).launches[0].device == dev,
{
    hide(submitted_launches_ok);
    assert(entry_has(r.logs[dev][n], e));
    let l = lemma_entry_event(dd.den(), r, dev, n, e);
    lemma_copy_single(dd, r, e);
}

/// **A copy in a GPU's log of the session stands alone**: it has one entry with one call, of the
/// plan's source, destination and length.
proof fn lemma_logged_copy_alone<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    r: Run,
    dev: DeviceId,
    n: int,
    e: EventRef,
)
    requires
        session_runs(h, pe, h.opened.1.raw.den(), r),
        copies_ok(h.opened.1.raw) && input_bounds_ok(h.opened.1.raw),
        copy_peers_host(h.opened.1.raw.den()),
        submitted_launches_ok(h.opened.1.raw.den(), r),
        submissions_at_most_once(r),
        gpu_entry(h.opened.1.raw.den(), r, dev, n) && logged(r.logs, dev, n, e),
        copies(event_of(h.opened.1.raw.den(), r, e).launches),
    ensures
        copy_alone(h.opened.1.raw.den(), r, dev, n, e),
{
    let dd = h.opened.1.raw;
    let (d, s) = (dd.den(), r.logs[dev][n]);
    lemma_copy_logged(dd, r, dev, n, e);
    lemma_no_replayed_copy(h, pe, r, dev, n, e);
    assert(s is Op && s->Op_at == e) by {
        reveal(entry_has);
    }
    let (from, to) = lemma_copy_entry(h, pe, r, dev, n, e);
    lemma_op_calls(d, r, dev, n);
    lemma_only_launch(event_of(d, r, e).launches, dev);
    lemma_peer_host(d, r, e, 0);
    assert(call_planned(
        d,
        r,
        dev,
        s->Op_sent[0],
        (e, launches_on(event_of(d, r, e).launches, dev)[0]),
    ));
    assert(s->Op_sent[0] == copy_sent(B::copy_code(), seq![(from, to)]));
    lemma_copy_moves(dd, r, e, B::copy_code(), from, to);
    assert(copy_moves(d, r, e, s->Op_sent[0], from.addr(), to.addr(), from.len()));
    assert forall|n2: int| #[trigger] logged(r.logs, dev, n2, e) implies n2 == n by {
        reveal(submissions_at_most_once);
    }
    reveal(copy_alone);
}

/// **`execution::session::calls_ok` for a session's run**: every call in a GPU's log is a launch of
/// its plan, one to one and sent once, and every copy stands alone.
pub proof fn lemma_session_calls_ok<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    r: Run,
)
    requires
        session_runs(h, pe, h.opened.1.raw.den(), r),
        // From the plan verifier: what a copy's contract may be, and that no copy joins two GPUs
        // (`host_facts`).
        copies_ok(h.opened.1.raw) && input_bounds_ok(h.opened.1.raw),
        copy_peers_host(h.opened.1.raw.den()),
        // Open: each log entry is what its plan says (`record_physical_facts`).
        submitted_launches_ok(h.opened.1.raw.den(), r),
    ensures
        calls_ok(h.opened.1.raw.den(), r),
{
    hide(submitted_launches_ok);
    let d = h.opened.1.raw.den();
    lemma_session_replays_match(h, pe, d, r);
    lemma_session_runs(h, pe, d, r);
    lemma_session_at_most_once(&h.sides, &h.steps, d, r);
    assert forall|dev: DeviceId, n: int|
        !is_host(d.devices, dev) && r.logs.contains_key(dev) && 0 <= n
            < r.logs[dev].len() implies entry_planned(d, r, dev, #[trigger] r.logs[dev][n]) by {
        lemma_entry_planned(d, r, dev, n);
    }
    assert forall|dev: DeviceId, n: int, e: EventRef|
        !is_host(d.devices, dev) && #[trigger] logged(r.logs, dev, n, e) && copies(
            event_of(d, r, e).launches,
        ) implies copy_alone(d, r, dev, n, e) by {
        lemma_logged_copy_alone(h, pe, r, dev, n, e);
    }
    reveal(calls_ok);
}

// ---------------------------------------------------------------- What the claim's words refuse
/// Control of `calls_ok`: a log with a call whose digest is not that of any launch of its event is
/// refused.
proof fn lemma_other_code_refused(d: Deployment, r: Run, dev: DeviceId, n: int, t: int)
    requires
        gpu_entry(d, r, dev, n),
        r.logs[dev][n] is Op && 0 <= t < r.logs[dev][n]->Op_sent.len(),
        ({
            let ls = event_of(d, r, r.logs[dev][n]->Op_at).launches;
            forall|l: int|
                0 <= l < ls.len() ==> (#[trigger] ls[l]).digest != r.logs[dev][n]->Op_sent[t].code
        }),
    ensures
        !calls_ok(d, r),
{
    reveal(calls_ok);
    reveal(entry_planned);
    let s = r.logs[dev][n];
    let e = s->Op_at;
    if calls_ok(d, r) {
        assert(call_planned(
            d,
            r,
            dev,
            s->Op_sent[t],
            (e, launches_on(event_of(d, r, e).launches, dev)[t]),
        ));
    }
}

/// Control of `calls_ok`: a graph that has one node more than the replay lists launches is refused,
/// whatever that node's call is.
proof fn lemma_extra_node_refused(d: Deployment, r: Run, dev: DeviceId, n: int)
    requires
        gpu_entry(d, r, dev, n),
        r.logs[dev][n] is Replay,
        r.captured[(dev, r.logs[dev][n]->Replay_graph)].nodes.len()
            == r.logs[dev][n]->Replay_launches.len() + 1,
    ensures
        !calls_ok(d, r),
{
    reveal(calls_ok);
    reveal(entry_planned);
}

/// Control of `calls_ok`: an `Op` that sent the one call of its event twice is refused.
proof fn lemma_doubled_call_refused(d: Deployment, r: Run, dev: DeviceId, n: int, c: Sent)
    requires
        gpu_entry(d, r, dev, n),
        r.logs[dev][n] is Op && r.logs[dev][n]->Op_sent == seq![c, c],
        event_of(d, r, r.logs[dev][n]->Op_at).launches.len() == 1,
        event_of(d, r, r.logs[dev][n]->Op_at).launches[0].device == dev,
    ensures
        !calls_ok(d, r),
{
    reveal(calls_ok);
    reveal(entry_planned);
    lemma_only_launch(event_of(d, r, r.logs[dev][n]->Op_at).launches, dev);
}

/// Control of `calls_ok`: a logged copy from one GPU to another is refused.
proof fn lemma_gpu_copy_refused(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    n: int,
    e: EventRef,
    to: DeviceId,
)
    requires
        gpu_entry(d, r, dev, n),
        logged(r.logs, dev, n, e),
        event_of(d, r, e).launches.len() == 1 && event_of(d, r, e).launches[0].peer == Some(to),
        !is_host(d.devices, to),
    ensures
        !calls_ok(d, r),
{
    reveal(calls_ok);
    reveal(copy_alone);
    reveal(copies);
    assert(event_of(d, r, e).launches[0].peer is Some);
}

/// Control of `calls_ok`: a copy of no bytes whose call has the plan's source and destination
/// swapped is refused, although it moves nothing.
proof fn lemma_empty_copy_exchanged_refused(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    n: int,
    from: Addr,
    to: Addr,
)
    requires
        gpu_entry(d, r, dev, n),
        r.logs[dev][n] is Op && r.logs[dev][n]->Op_sent.len() == 1,
        copies(event_of(d, r, r.logs[dev][n]->Op_at).launches),
        ({
            let e = r.logs[dev][n]->Op_at;
            let st = r.invocations[e.step as int];
            let none = SlotWord::Scalar(Some(0), 8);
            &&& from != to
            &&& received(
                event_of(d, r, e).launches[0],
                st.args,
                st.units[e.unit as int].events[e.local as int].m0,
            ) == seq![ptr_word(from), ptr_word(to), none]
            &&& r.logs[dev][n]->Op_sent[0].words == seq![ptr_word(to), ptr_word(from), none]
        }),
    ensures
        !calls_ok(d, r),
{
    reveal(calls_ok);
    reveal(entry_planned);
    reveal(copy_alone);
    reveal(entry_has);
    reveal(sent_matches);
    let s = r.logs[dev][n];
    let ls = event_of(d, r, s->Op_at).launches;
    assert(logged(r.logs, dev, n, s->Op_at));
    if calls_ok(d, r) {
        assert(entry_planned(d, r, dev, s) && copy_alone(d, r, dev, n, s->Op_at));
        let ix = launches_on(ls, dev);
        assert(ix.len() == 1 && call_planned(d, r, dev, s->Op_sent[0], (s->Op_at, ix[0])));
    }
    assert(seq![ptr_word(from), ptr_word(to), SlotWord::Scalar(Some(0), 8)][0]
        != s->Op_sent[0].words[0]);
}

/// Control of `calls_ok`: a copy that was sent as two entries is refused.
proof fn lemma_copy_twice_refused(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    n1: int,
    n2: int,
    e: EventRef,
)
    requires
        !is_host(d.devices, dev),
        n1 != n2,
        logged(r.logs, dev, n1, e) && logged(r.logs, dev, n2, e),
        copies(event_of(d, r, e).launches),
    ensures
        !calls_ok(d, r),
{
    reveal(calls_ok);
    reveal(copy_alone);
    assert(gpu_entry(d, r, dev, n1));
}

/// Control of `calls_ok`: a copy that was split into two calls of one entry is refused.
proof fn lemma_copy_cut_refused(d: Deployment, r: Run, dev: DeviceId, n: int)
    requires
        gpu_entry(d, r, dev, n),
        r.logs[dev][n] is Op && r.logs[dev][n]->Op_sent.len() == 2,
        copies(event_of(d, r, r.logs[dev][n]->Op_at).launches),
    ensures
        !calls_ok(d, r),
{
    reveal(calls_ok);
    reveal(copy_alone);
    reveal(entry_has);
    assert(logged(r.logs, dev, n, r.logs[dev][n]->Op_at));
}

/// Control of `calls_ok`: a replay that holds a copy is refused.
proof fn lemma_replayed_copy_refused(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef)
    requires
        gpu_entry(d, r, dev, n),
        r.logs[dev][n] is Replay && logged(r.logs, dev, n, e),
        copies(event_of(d, r, e).launches),
    ensures
        !calls_ok(d, r),
{
    reveal(calls_ok);
    reveal(copy_alone);
}

} // verus!
