//! **Every collective that a GPU was sent is on a communicator that this GPU joined**
//! (`calls_joined`), from two facts of the claim that name no common thing: each call is a launch
//! of the plan (`calls_ok`), and each launch of a collective has a handle that joined its
//! communicator (`handles_cover_collectives`). Then the wrong servers that the sentence refuses,
//! and one with no collective, which it takes.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use crate::execution::run::serialization::serial::lemma_onto;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{is_host, plans_have_contracts};
use coral_spec::execution::kernel_contract::{CommId, Launch};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::{
    handles_cover_collectives, is_launch_on, has_rank, member, one_a_rank, launch_has_joined_handle,
};
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    call_planned, calls_joined, calls_ok, entry_joined, entry_planned, place_joined,
    device_handles_distinct, run_of,
};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves};
use coral_spec::execution::session::{SessionTrace, SubmissionRecords};
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{comm_at, event_of, launch_count_on, launches_on, sent_matches};
use coral_spec::execution::run::{CommMembership, EventRef, Run, Sent, Submission};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::{lemma_int_range, lemma_map_size, set_int_range};

verus! {

// ---------------------------------------------------------------- One launch a rank: as many
// launches as ranks
/// The indices of the launches of `ls` on communicator `c`.
spec fn launch_indices_on_communicator(ls: Seq<Launch>, c: CommId) -> Set<int> {
    set_int_range(0, ls.len() as int).filter(|i: int| ls[i].comm == Some(c))
}

/// There are `launch_count_on` of them.
proof fn lemma_launch_indices_on_communicator(ls: Seq<Launch>, c: CommId)
    ensures
        launch_indices_on_communicator(ls, c).len() == launch_count_on(ls, c),
        forall|i: int| #[trigger]
            launch_indices_on_communicator(ls, c).contains(i) <==> is_launch_on(ls, c, i),
    decreases ls.len(),
{
    broadcast use vstd::set::group_set_lemmas;

    let on = |l: Launch| l.comm == Some(c);
    lemma_int_range(0, ls.len() as int);
    if ls.len() == 0 {
        assert(launch_indices_on_communicator(ls, c) =~= Set::<int>::empty());
        reveal(Seq::filter);
        assert(ls.filter(on).len() == 0);
    } else {
        let (p, l) = (ls.drop_last(), ls.last());
        let n = p.len() as int;
        lemma_launch_indices_on_communicator(p, c);
        lemma_int_range(0, n);
        assert(ls =~= p.push(l));
        p.lemma_filter_push(l, on);
        assert(!launch_indices_on_communicator(p, c).contains(n));
        if on(l) {
            assert(launch_indices_on_communicator(ls, c) =~= launch_indices_on_communicator(
                p,
                c,
            ).insert(n));
        } else {
            assert(launch_indices_on_communicator(ls, c) =~= launch_indices_on_communicator(p, c));
        }
    }
}

/// One launch a rank of a group of `world`: `world` launches.
proof fn lemma_halves_are_world(ls: Seq<Launch>, c: CommId, world: nat)
    requires
        one_a_rank(ls, c, world),
    ensures
        launch_count_on(ls, c) == world,
{
    broadcast use vstd::set::group_set_lemmas, vstd::set::Set::lemma_map_contains;

    reveal(one_a_rank);
    reveal(has_rank);
    let (x, y) = (launch_indices_on_communicator(ls, c), set_int_range(0, world as int));
    let rank = |i: int| ls[i].rank.0 as int;
    lemma_launch_indices_on_communicator(ls, c);
    lemma_int_range(0, world as int);
    assert(x.map(rank) =~= y) by {
        assert forall|r: int| #[trigger] y.contains(r) implies x.map(rank).contains(r) by {
            assert(has_rank(ls, c, r as nat));
            let i = choose|i: int| #[trigger] is_launch_on(ls, c, i) && ls[i].rank.0 == r as nat;
            assert(x.contains(i) && rank(i) == r);
        }
        assert forall|r: int| #[trigger] x.map(rank).contains(r) implies y.contains(r) by {
            let i = choose|i: int| x.contains(i) && r == rank(i);
            assert(is_launch_on(ls, c, i));
        }
    }
    assert(x.injective_on(rank)) by {
        assert forall|i: int, j: int|
            x.contains(i) && x.contains(j) && #[trigger] rank(i) == #[trigger] rank(j) implies i
            == j by {
            assert(is_launch_on(ls, c, i) && is_launch_on(ls, c, j));
        }
    }
    lemma_map_size(x, y, rank);
}

// ---------------------------------------------------------------- The calls
/// A call that is a launch of the plan names no communicator, or one that its GPU joined.
proof fn lemma_call_joined(
    d: Deployment,
    r: Run,
    w: SubmissionRecords,
    dev: DeviceId,
    c: Sent,
    el: (EventRef, int),
)
    requires
        call_planned(d, r, dev, c, el),
        plans_have_contracts(d),
        handles_cover_collectives(d, w.device_handles, w.joins),
        c.comm is Some,
    ensures
        place_joined(w, dev, c.comm->Some_0),
{
    let (e, l) = el;
    let unit = d.plans[r.invocations[e.step as int].plan as int].units[e.unit as int];
    let ls = event_of(d, r, e).launches;
    assert(d.contracts.contains_key(unit.contract));
    assert(c.comm == comm_at(ls, l)) by {
        reveal(sent_matches);
    }
    let x = c.comm->Some_0.comm;
    assert(launch_has_joined_handle(
        d.contracts[unit.contract].events[e.local as int].launches,
        l,
        w.device_handles,
        w.joins,
    )) by {
        reveal(handles_cover_collectives);
    }
    reveal(launch_has_joined_handle);
    let i = choose|i: int| #[trigger]
        member(w.joins, x, i) && i < w.device_handles.len() && DeviceId(w.device_handles[i] as nat)
            == ls[l].device && w.joins[i][x].rank == ls[l].rank && one_a_rank(
            ls,
            x,
            w.joins[i][x].world,
        );
    lemma_halves_are_world(ls, x, w.joins[i][x].world);
    reveal(place_joined);
}

/// The same of an entry. A replay's list has each node of its graph once (`node_of`), so every node
/// is a launch of the plan.
proof fn lemma_entry_joined(
    d: Deployment,
    r: Run,
    w: SubmissionRecords,
    dev: DeviceId,
    s: Submission,
)
    requires
        entry_planned(d, r, dev, s),
        plans_have_contracts(d),
        handles_cover_collectives(d, w.device_handles, w.joins),
        r.captured == w.captured,
    ensures
        entry_joined(w, dev, s),
{
    reveal(entry_planned);
    reveal(entry_joined);
    match s {
        Submission::Op { at, sent, .. } => {
            let ix = launches_on(event_of(d, r, at).launches, dev);
            assert forall|t: int|
                0 <= t < sent.len() && (#[trigger] sent[t]).comm is Some implies place_joined(
                w,
                dev,
                sent[t].comm->Some_0,
            ) by {
                lemma_call_joined(d, r, w, dev, sent[t], (at, ix[t]));
            }
        },
        Submission::Replay { launches: at, graph, node_of, .. } => {
            let nodes = w.captured[(dev, graph)].nodes;
            assert(node_of.no_duplicates()) by {
                assert forall|a: int, b: int|
                    0 <= a < node_of.len() && 0 <= b < node_of.len() && a != b implies node_of[a]
                    != node_of[b] by {
                    let (lo, hi) = if a < b {
                        (a, b)
                    } else {
                        (b, a)
                    };
                    assert(at[lo] != at[hi]);
                }
            }
            assert forall|k: int| 0 <= k < node_of.len() implies #[trigger] node_of[k]
                < nodes.len() by {
                assert(at[k] == at[k]);
            }
            lemma_onto(node_of, nodes.len());
            assert forall|j: int|
                0 <= j < nodes.len() && (#[trigger] nodes[j]).comm is Some implies place_joined(
                w,
                dev,
                nodes[j].comm->Some_0,
            ) by {
                assert(node_of.contains(j as nat));
                let k = choose|k: int| 0 <= k < node_of.len() && node_of[k] == j as nat;
                lemma_call_joined(
                    d,
                    r,
                    w,
                    dev,
                    nodes[node_of[k] as int],
                    ((#[trigger] at[k]).0, at[k].1 as int),
                );
            }
        },
        Submission::Saw { .. } => {},
    }
}

/// **The sentence**, of a trace that can be some run, from what the claim says of each run that it
/// can be.
pub(crate) proof fn lemma_calls_joined(t: SessionTrace)
    requires
        exists|w: Served| #[trigger] run_of(t, w),
        forall|w: Served| #[trigger] run_of(t, w) ==> run_serves(t, w),
        plans_have_contracts(t.opened.d),
        handles_cover_collectives(t.opened.d, t.world.device_handles, t.world.joins),
    ensures
        calls_joined(t.opened.d, t.world),
{
    let w = choose|w: Served| #[trigger] run_of(t, w);
    let (d, r) = (t.opened.d, w.r);
    assert(run_serves(t, w));
    assert(calls_ok(d, r)) by {
        reveal(run_serves);
    }
    assert(r.logs == t.world.logs && r.captured == t.world.captured) by {
        reveal(run_of);
    }
    assert forall|dev: DeviceId, n: int|
        !is_host(d.devices, dev) && t.world.logs.contains_key(dev) && 0 <= n
            < t.world.logs[dev].len() implies entry_joined(
        t.world,
        dev,
        #[trigger] t.world.logs[dev][n],
    ) by {
        assert(entry_planned(d, r, dev, r.logs[dev][n])) by {
            reveal(calls_ok);
        }
        lemma_entry_joined(d, r, t.world, dev, r.logs[dev][n]);
    }
    reveal(calls_joined);
}

// ---------------------------------------------------------------- What a reader has of it
/// GPU `dev` was sent call `c`: by itself in entry `n` of its log, or as a node of the graph that
/// this entry replays.
#[verifier::opaque]
pub open spec fn was_sent(t: SessionTrace, dev: DeviceId, n: int, c: Sent) -> bool {
    let w = t.world;
    &&& !is_host(t.opened.d.devices, dev) && w.logs.contains_key(dev) && 0 <= n < w.logs[dev].len()
    &&& match w.logs[dev][n] {
        Submission::Op { sent, .. } => sent.contains(c),
        Submission::Replay { graph, .. } => w.captured[(dev, graph)].nodes.contains(c),
        Submission::Saw { .. } => false,
    }
}

/// What the claim gives an outside reader: a collective that a GPU was sent has a handle of that
/// GPU, in that communicator, at that rank and size.
pub proof fn lemma_sent_joined(t: SessionTrace, dev: DeviceId, n: int, c: Sent) -> (i: int)
    requires
        release_claim(t),
        was_sent(t, dev, n, c) && c.comm is Some,
    ensures
        ({
            let (w, at) = (t.world, c.comm->Some_0);
            &&& 0 <= i < w.device_handles.len() && i < w.joins.len() && DeviceId(
                w.device_handles[i] as nat,
            ) == dev
            &&& w.joins[i].contains_key(at.comm) && w.joins[i][at.comm].rank == at.rank
                && w.joins[i][at.comm].world == at.world
            &&& forall|j: int|
                0 <= j < w.device_handles.len() && #[trigger] w.device_handles[j]
                    == w.device_handles[i] ==> j == i
        }),
{
    let (w, at) = (t.world, c.comm->Some_0);
    reveal(was_sent);
    reveal(release_claim);
    reveal(calls_joined);
    reveal(device_handles_distinct);
    assert(entry_joined(w, dev, w.logs[dev][n]));
    reveal(entry_joined);
    assert(place_joined(w, dev, at));
    reveal(place_joined);
    choose|i: int| #[trigger]
        member(w.joins, at.comm, i) && i < w.device_handles.len() && DeviceId(
            w.device_handles[i] as nat,
        ) == dev && w.joins[i][at.comm].rank == at.rank && w.joins[i][at.comm].world == at.world
}

// ---------------------------------------------------------------- Controls
/// Control: **a GPU was sent a collective on a communicator that it did not join**: nobody did, or
/// only others. The plan need not name the communicator, so it refuses a unit whose contract the
/// deployment does not have, and a captured graph with another node than the plan says.
proof fn control_not_joined(t: SessionTrace, dev: DeviceId, n: int, c: Sent)
    requires
        was_sent(t, dev, n, c) && c.comm is Some,
        forall|i: int|
            0 <= i < t.world.joins.len() && i < t.world.device_handles.len() && DeviceId(
                t.world.device_handles[i] as nat,
            ) == dev ==> !(#[trigger] t.world.joins[i]).contains_key(c.comm->Some_0.comm),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        let i = lemma_sent_joined(t, dev, n, c);
        assert(t.world.joins[i].contains_key(c.comm->Some_0.comm));
    }
}

/// Control: **it was sent one at another rank or in a group of another size** than it joined with.
proof fn control_other_place(t: SessionTrace, dev: DeviceId, n: int, c: Sent)
    requires
        was_sent(t, dev, n, c) && c.comm is Some,
        forall|i: int|
            0 <= i < t.world.joins.len() && i < t.world.device_handles.len() && DeviceId(
                t.world.device_handles[i] as nat,
            ) == dev && (#[trigger] t.world.joins[i]).contains_key(c.comm->Some_0.comm)
                ==> t.world.joins[i][c.comm->Some_0.comm].rank != c.comm->Some_0.rank
                || t.world.joins[i][c.comm->Some_0.comm].world != c.comm->Some_0.world,
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        let i = lemma_sent_joined(t, dev, n, c);
        assert(t.world.joins[i].contains_key(c.comm->Some_0.comm));
    }
}

/// Control: **one GPU is named twice**, so that one of its handles could answer for the other.
proof fn control_device_handle_twice(t: SessionTrace, i: int, j: int)
    requires
        0 <= i < j < t.world.device_handles.len() && t.world.device_handles[i]
            == t.world.device_handles[j],
    ensures
        !release_claim(t),
{
    reveal(release_claim);
    reveal(device_handles_distinct);
}

/// **Must hold**: no call names a communicator, and each replay has its graph. No GPU need have
/// joined.
proof fn lemma_no_collective_joined(d: Deployment, w: SubmissionRecords)
    requires
        forall|dev: DeviceId, n: int|
            w.logs.contains_key(dev) && 0 <= n < w.logs[dev].len()
                ==> match #[trigger] w.logs[dev][n] {
                Submission::Op { sent, .. } => forall|k: int|
                    0 <= k < sent.len() ==> (#[trigger] sent[k]).comm is None,
                Submission::Replay { graph, .. } => w.captured.contains_key((dev, graph)) && forall|
                    k: int,
                |
                    0 <= k < w.captured[(dev, graph)].nodes.len() ==> (#[trigger] w.captured[(
                        dev,
                        graph,
                    )].nodes[k]).comm is None,
                Submission::Saw { .. } => true,
            },
    ensures
        calls_joined(d, w),
{
    reveal(calls_joined);
    reveal(entry_joined);
}

} // verus!
