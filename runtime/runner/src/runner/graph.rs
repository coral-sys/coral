//! A run of launch events of one record on one device, captured as one graph and replayed as one
//! log entry.
//!
//! A run is a list of events (`RunEvent`). Each has at least one launch on the device, and says
//! which launches of its contract they are and the calls they were packed to. The graph's nodes are
//! those calls in order. Which event must come before which (`before`, pairs of the run's own event
//! numbers) is a path of the graph's edges (`graph_of_run`): a chain is one such graph, a graph
//! that forks and joins another. A record that replays it names its own occurrences `at`: the entry
//! lists each event's launches in order (`run_launches`), node `j` runs the `j`-th of them, and the
//! entry claims the same order of its own occurrences (`edges_at`). `lemma_replay_ok`: such an
//! entry equals its graph as captured, once the calls are the ones that the record's events expect
//! (the core's `replay_ok`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::Launch;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::device_order::{self, LaneCall};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::kept_order::{call_node, keeps_order, OpCalls};
use coral_spec::execution::run::Sent;
use vstd::prelude::*;

verus! {

/// One event of a run, on the run's device.
pub ghost struct RunEvent {
    /// Its launches on the device, by index in the event's contract (`launches_on`).
    pub ix: Seq<int>,
    /// The calls they were packed to, one each.
    pub calls: Seq<Sent>,
}

/// The calls of the first `n` events, in order.
pub closed spec fn run_calls(run: Seq<RunEvent>, n: int) -> Seq<Sent>
    decreases n,
{
    if n <= 0 || n > run.len() {
        Seq::empty()
    } else {
        run_calls(run, n - 1) + run[n - 1].calls
    }
}

/// The launches of the first `n` events, in order: event `q` is occurrence `at[q]`.
pub closed spec fn run_launches(at: Seq<EventRef>, run: Seq<RunEvent>, n: int) -> Seq<
    (EventRef, nat),
>
    decreases n,
{
    if n <= 0 || n > run.len() {
        Seq::empty()
    } else {
        run_launches(at, run, n - 1) + Seq::new(
            run[n - 1].ix.len(),
            |l: int| (at[n - 1], run[n - 1].ix[l] as nat),
        )
    }
}

/// Each of `n` events comes before the next one, by number.
pub closed spec fn each_before_next(n: nat) -> ISet<(int, int)> {
    ISet::new(|q: (int, int)| 0 <= q.0 && q.1 == q.0 + 1 && q.1 < n)
}

/// Pair `p` has the occurrences of the two events of pair `q` of `before`.
spec fn pair_at(
    at: Seq<EventRef>,
    before: ISet<(int, int)>,
    q: (int, int),
    p: (EventRef, EventRef),
) -> bool {
    before.contains(q) && 0 <= q.0 < at.len() && 0 <= q.1 < at.len() && p == (at[q.0], at[q.1])
}

/// The order `before` of a run's events, for a record's occurrences `at` of them.
pub closed spec fn edges_at(at: Seq<EventRef>, before: ISet<(int, int)>) -> ISet<
    (EventRef, EventRef),
> {
    ISet::new(|p: (EventRef, EventRef)| exists|q: (int, int)| #[trigger] pair_at(at, before, q, p))
}

/// `before` puts only earlier events of `n` before later ones.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier over the pairs; a proof reveals it
#[verifier::opaque]
pub open spec fn goes_forward(before: ISet<(int, int)>, n: nat) -> bool {
    forall|q: (int, int)| #[trigger] before.contains(q) ==> 0 <= q.0 < q.1 < n
}

/// The pairs that the order `l` of a capture's ops puts one before the other.
pub closed spec fn order_pairs(l: Seq<LaneCall>) -> ISet<(int, int)> {
    ISet::new(|q: (int, int)| device_order::before(l, q.0, q.1))
}

/// They are what the order says, and they go forward.
pub proof fn lemma_order_pairs(l: Seq<LaneCall>)
    ensures
        forall|a: int, b: int| #[trigger]
            order_pairs(l).contains((a, b)) <==> device_order::before(l, a, b),
        goes_forward(order_pairs(l), l.len()),
{
    reveal(goes_forward);
    assert forall|q: (int, int)| #[trigger] order_pairs(l).contains(q) implies 0 <= q.0 < q.1
        < l.len() by {
        device_order::lemma_before_later(l, q.0, q.1);
    }
}

/// Node `j` runs launch `j`.
pub closed spec fn run_nodes(n: nat) -> Seq<nat> {
    Seq::new(n, |j: int| j as nat)
}

/// The run's occurrences are in order.
#[verifier::opaque]
pub open spec fn run_ordered(at: Seq<EventRef>) -> bool {
    forall|q1: int, q2: int|
        0 <= q1 < q2 < at.len() ==> ref_lt(#[trigger] at[q1], #[trigger] at[q2])
}

/// Every event of the run has a launch on the device, one call for each.
#[verifier::opaque]
pub open spec fn run_shaped(run: Seq<RunEvent>) -> bool {
    &&& run.len() > 0
    &&& forall|q: int|
        0 <= q < run.len() ==> (#[trigger] run[q]).ix.len() > 0 && run[q].calls.len()
            == run[q].ix.len()
    &&& forall|q: int, l: int|
        0 <= q < run.len() && 0 <= l < run[q].ix.len() ==> 0 <= #[trigger] run[q].ix[l]
}

/// The node of call `l` of event `q`: the calls of the events before it come first.
pub closed spec fn event_node(run: Seq<RunEvent>, q: int, l: int) -> nat {
    (run_calls(run, q).len() + l) as nat
}

/// **Graph `c`, as the backend recorded it, is the run's.** Its nodes are the run's calls in order.
/// For each pair of `before`, by the events' numbers in the run, a path of its edges leads from
/// every call of the first event to every call of the second. A path also leads from each call of
/// an event to the event's next call. Nothing runs beside a collective
/// (`nothing_beside_a_collective`), and no call of a vendor's library beside another
/// (`library_calls_in_line`). The graph may hold more edges, and need not be a chain.
#[verifier::opaque]
pub open spec fn graph_of_run(
    c: RecordedGraph,
    run: Seq<RunEvent>,
    before: ISet<(int, int)>,
) -> bool {
    &&& c.nodes == run_calls(run, run.len() as int)
    &&& forall|a: nat, b: nat| #[trigger]
        c.edges.contains((a, b)) ==> a < c.nodes.len() && b < c.nodes.len()
    &&& forall|q: int, q2: int, l: int, l2: int|
        #![trigger event_node(run, q, l), event_node(run, q2, l2)]
        before.contains((q, q2)) && 0 <= q < run.len() && 0 <= q2 < run.len() && 0 <= l
            < run[q].calls.len() && 0 <= l2 < run[q2].calls.len() ==> node_before(
            c,
            event_node(run, q, l),
            event_node(run, q2, l2),
        )
    &&& forall|q: int, l: int|
        0 <= q < run.len() && 0 <= l && l + 1 < run[q].calls.len() ==> node_before(
            c,
            #[trigger] event_node(run, q, l),
            event_node(run, q, l + 1),
        )
    &&& nothing_beside_a_collective(c)
    &&& library_calls_in_line(c)
}

/// Where launch `j` of a run lies: event `q`, the `l`-th of its launches; its call is that event's
/// `l`-th.
proof fn lemma_run_pos(at: Seq<EventRef>, run: Seq<RunEvent>, n: int, j: int) -> (q: int)
    requires
        run_shaped(run),
        0 <= n <= run.len(),
        0 <= j < run_launches(at, run, n).len(),
    ensures
        0 <= q < n,
        run_launches(at, run, q).len() <= j < run_launches(at, run, q).len() + run[q].ix.len(),
        run_launches(at, run, n)[j] == (
            at[q],
            run[q].ix[j - run_launches(at, run, q).len()] as nat,
        ),
        run_calls(run, n)[j] == run[q].calls[j - run_launches(at, run, q).len()],
    decreases n,
{
    reveal(run_shaped);
    lemma_run_len(at, run, n - 1);
    assert(run[n - 1].ix.len() > 0);
    let s = run_launches(at, run, n - 1).len();
    if j < s {
        lemma_run_pos(at, run, n - 1, j)
    } else {
        n - 1
    }
}

/// A run has as many launches as calls.
proof fn lemma_run_len(at: Seq<EventRef>, run: Seq<RunEvent>, n: int)
    requires
        run_shaped(run),
        n <= run.len(),
    ensures
        run_launches(at, run, n).len() == run_calls(run, n).len(),
    decreases n,
{
    reveal(run_shaped);
    if n > 0 {
        lemma_run_len(at, run, n - 1);
        assert(run[n - 1].ix.len() == run[n - 1].calls.len());
    }
}

/// A later event's launches start later.
proof fn lemma_run_starts(at: Seq<EventRef>, run: Seq<RunEvent>, a: int, b: int)
    requires
        0 <= a <= b <= run.len(),
    ensures
        run_launches(at, run, a).len() <= run_launches(at, run, b).len(),
    decreases b - a,
{
    if a < b {
        lemma_run_starts(at, run, a, b - 1);
    }
}

/// Occurrences in order are distinct.
proof fn lemma_run_distinct(at: Seq<EventRef>, a: int, b: int)
    requires
        run_ordered(at),
        0 <= a < at.len() && 0 <= b < at.len(),
        at[a] == at[b],
    ensures
        a == b,
{
    reveal(run_ordered);
    if a < b {
        assert(ref_lt(at[a], at[b]));
    } else if b < a {
        assert(ref_lt(at[b], at[a]));
    }
}

/// A replay of the run holds exactly the run's occurrences.
pub proof fn lemma_run_holds(s: Submission, at: Seq<EventRef>, run: Seq<RunEvent>)
    requires
        run_shaped(run),
        at.len() == run.len(),
        s is Replay,
        s->Replay_launches == run_launches(at, run, at.len() as int),
    ensures
        s->Replay_launches.len() > 0,
        forall|e: EventRef| #[trigger]
            entry_has(s, e) <==> exists|q: int| 0 <= q < at.len() && #[trigger] at[q] == e,
{
    reveal(entry_has);
    reveal(run_shaped);
    let n = at.len() as int;
    let ls = run_launches(at, run, n);
    assert forall|e: EventRef| #[trigger] entry_has(s, e) implies exists|q: int|
        0 <= q < at.len() && #[trigger] at[q] == e by {
        let j = choose|j: int| 0 <= j < ls.len() && (#[trigger] ls[j]).0 == e;
        let q = lemma_run_pos(at, run, n, j);
        assert(at[q] == e);
    }
    assert forall|e: EventRef|
        (exists|q: int| 0 <= q < at.len() && #[trigger] at[q] == e) implies #[trigger] entry_has(
        s,
        e,
    ) by {
        let q = choose|q: int| 0 <= q < at.len() && #[trigger] at[q] == e;
        lemma_run_first(at, run, n, q);
        let j = run_launches(at, run, q).len() as int;
        assert(ls[j].0 == e);
    }
    assert(run[n - 1].ix.len() > 0);
}

/// Event `q`'s first launch is where its part of the run starts.
proof fn lemma_run_first(at: Seq<EventRef>, run: Seq<RunEvent>, n: int, q: int)
    requires
        0 <= q < n <= run.len(),
        run[q].ix.len() > 0,
    ensures
        run_launches(at, run, q).len() < run_launches(at, run, n).len(),
        run_launches(at, run, n)[run_launches(at, run, q).len() as int].0 == at[q],
    decreases n,
{
    if q < n - 1 {
        lemma_run_first(at, run, n - 1, q);
    }
}

/// The run's edges join two of its own occurrences, the earlier first.
pub proof fn lemma_run_edges(
    at: Seq<EventRef>,
    before: ISet<(int, int)>,
    a: EventRef,
    b: EventRef,
) -> (q: (int, int))
    requires
        run_ordered(at),
        goes_forward(before, at.len()),
        edges_at(at, before).contains((a, b)),
    ensures
        0 <= q.0 < q.1 < at.len() && at[q.0] == a && at[q.1] == b,
        ref_lt(a, b),
{
    let q = choose|q: (int, int)| #[trigger] pair_at(at, before, q, (a, b));
    reveal(run_ordered);
    reveal(goes_forward);
    assert(ref_lt(at[q.0], at[q.1]));
    q
}

/// Two occurrences whose events the order puts one before the other are joined by an edge.
pub proof fn lemma_run_edge(at: Seq<EventRef>, before: ISet<(int, int)>, a: int, b: int)
    requires
        0 <= a < at.len() && 0 <= b < at.len(),
        before.contains((a, b)),
    ensures
        edges_at(at, before).contains((at[a], at[b])),
{
    assert(pair_at(at, before, (a, b), (at[a], at[b])));
}

/// The backend's list of the first `q` ops' calls is the run's.
proof fn lemma_run_upto(run: Seq<RunEvent>, ops: OpCalls, q: int)
    requires
        0 <= q <= run.len() == ops.n,
        forall|i: int| 0 <= i < ops.n ==> #[trigger] ops.get(i) == run[i].calls,
    ensures
        run_calls(run, q) == ops.upto(q),
    decreases q,
{
    if q > 0 {
        lemma_run_upto(run, ops, q - 1);
        assert(ops.get(q - 1) == run[q - 1].calls);
    }
}

/// **A graph that keeps an order of the run's ops is a graph of the run**, with every pair of
/// `before` that this order has: what a backend promises of a capture.
pub proof fn lemma_kept_graph_of_run(
    c: RecordedGraph,
    run: Seq<RunEvent>,
    ops: OpCalls,
    l: Seq<LaneCall>,
    before: ISet<(int, int)>,
)
    requires
        ops.n == run.len() && forall|q: int|
            0 <= q < ops.n ==> #[trigger] ops.get(q) == run[q].calls,
        keeps_order(c, ops, l),
        forall|q: int, q2: int| #[trigger]
            before.contains((q, q2)) ==> device_order::before(l, q, q2),
        nothing_beside_a_collective(c) && library_calls_in_line(c),
    ensures
        graph_of_run(c, run, before),
{
    reveal(keeps_order);
    reveal(graph_of_run);
    lemma_run_upto(run, ops, run.len() as int);
    assert forall|q: int, l: int| 0 <= q < run.len() implies #[trigger] event_node(run, q, l)
        == call_node(ops, q, l) by {
        lemma_run_upto(run, ops, q);
    }
    assert forall|q: int, q2: int, l1: int, l2: int|
        #![trigger event_node(run, q, l1), event_node(run, q2, l2)]
        before.contains((q, q2)) && 0 <= q < run.len() && 0 <= q2 < run.len() && 0 <= l1
            < run[q].calls.len() && 0 <= l2 < run[q2].calls.len() implies node_before(
        c,
        event_node(run, q, l1),
        event_node(run, q2, l2),
    ) by {
        assert(ops.get(q) == run[q].calls && ops.get(q2) == run[q2].calls);
        assert(node_before(c, call_node(ops, q, l1), call_node(ops, q2, l2)));
    }
    assert forall|q: int, l1: int|
        0 <= q < run.len() && 0 <= l1 && l1 + 1 < run[q].calls.len() implies node_before(
        c,
        #[trigger] event_node(run, q, l1),
        event_node(run, q, l1 + 1),
    ) by {
        assert(ops.get(q) == run[q].calls);
        assert(node_before(c, call_node(ops, q, l1), call_node(ops, q, l1 + 1)));
    }
}

/// Event `q` of `n` comes before the next one.
pub proof fn lemma_next_in(n: nat, q: int)
    requires
        0 <= q && q + 1 < n,
    ensures
        each_before_next(n).contains((q, q + 1)),
{
}

/// In a run of four events with one call each, event `q`'s node is node `q`, of four.
pub proof fn lemma_one_call_nodes(run: Seq<RunEvent>)
    requires
        run.len() == 4,
        forall|q: int| 0 <= q < 4 ==> (#[trigger] run[q]).calls.len() == 1,
    ensures
        run_calls(run, 4).len() == 4,
        forall|q: int| 0 <= q < 4 ==> #[trigger] event_node(run, q, 0) == q,
{
    reveal_with_fuel(run_calls, 5);
    assert(run[0].calls.len() == 1 && run[1].calls.len() == 1 && run[2].calls.len() == 1
        && run[3].calls.len() == 1);
}

/// The node of launch `j` of the run's list: call `l` of event `q`, whatever the record's
/// occurrences.
proof fn lemma_run_node(at: Seq<EventRef>, run: Seq<RunEvent>, j: int) -> (r: (int, int))
    requires
        run_shaped(run),
        at.len() == run.len(),
        0 <= j < run_launches(at, run, at.len() as int).len(),
    ensures
        0 <= r.0 < run.len(),
        0 <= r.1 < run[r.0].calls.len(),
        run_launches(at, run, at.len() as int)[j].0 == at[r.0],
        event_node(run, r.0, r.1) == j,
{
    let q = lemma_run_pos(at, run, at.len() as int, j);
    lemma_run_len(at, run, q);
    reveal(run_shaped);
    assert(run[q].calls.len() == run[q].ix.len());
    (q, j - run_launches(at, run, q).len())
}

/// **The order that a run's graph keeps, in the terms of any record that replays it**: for each
/// pair of `before`, taken as the record's occurrences `at`, a path leads from every launch of the
/// first to every launch of the second.
pub proof fn lemma_graph_orders(
    c: RecordedGraph,
    run: Seq<RunEvent>,
    before: ISet<(int, int)>,
    at: Seq<EventRef>,
)
    requires
        run_shaped(run),
        run_ordered(at),
        at.len() == run.len(),
        graph_of_run(c, run, before),
    ensures
        ({
            let ls = run_launches(at, run, at.len() as int);
            &&& forall|j: int, j2: int|
                0 <= j < ls.len() && 0 <= j2 < ls.len() && #[trigger] edges_at(at, before).contains(
                    (ls[j].0, ls[j2].0),
                ) ==> node_before(c, j as nat, j2 as nat)
            &&& forall|j: int|
                0 <= j < ls.len() - 1 && (#[trigger] ls[j]).0 == ls[j + 1].0 ==> node_before(
                    c,
                    j as nat,
                    (j + 1) as nat,
                )
        }),
{
    let ls = run_launches(at, run, at.len() as int);
    assert forall|j: int, j2: int|
        0 <= j < ls.len() && 0 <= j2 < ls.len() && #[trigger] edges_at(at, before).contains(
            (ls[j].0, ls[j2].0),
        ) implies node_before(c, j as nat, j2 as nat) by {
        let q = choose|q: (int, int)| #[trigger] pair_at(at, before, q, (ls[j].0, ls[j2].0));
        let a = lemma_run_node(at, run, j);
        let b = lemma_run_node(at, run, j2);
        lemma_run_distinct(at, a.0, q.0);
        lemma_run_distinct(at, b.0, q.1);
        reveal(graph_of_run);
        assert(node_before(c, event_node(run, a.0, a.1), event_node(run, b.0, b.1)));
    }
    assert forall|j: int|
        0 <= j < ls.len() - 1 && (#[trigger] ls[j]).0 == ls[j + 1].0 implies node_before(
        c,
        j as nat,
        (j + 1) as nat,
    ) by {
        let a = lemma_run_node(at, run, j);
        let b = lemma_run_node(at, run, j + 1);
        lemma_run_distinct(at, a.0, b.0);
        reveal(graph_of_run);
        assert(b.1 == a.1 + 1);
        assert(node_before(c, event_node(run, a.0, a.1), event_node(run, a.0, a.1 + 1)));
    }
}

/// Every event's calls are what the record's occurrence of it expects on device `dev`, launch by
/// launch.
#[verifier::opaque]
pub open spec fn run_expected(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    at: Seq<EventRef>,
    run: Seq<RunEvent>,
) -> bool {
    forall|q: int|
        0 <= q < at.len() ==> run[q].ix == launches_on(
            event_of(d, r, #[trigger] at[q]).launches,
            dev,
        ) && calls_match_launches(d, r, at[q], dev, run[q].calls)
}

/// **A replay of a run equals its graph as captured**: its launches are the run's under the
/// record's occurrences, node `j` runs launch `j`, it claims the order `before` that the graph
/// keeps, and the calls captured are the ones its record expects.
pub proof fn lemma_replay_ok(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    s: Submission,
    at: Seq<EventRef>,
    run: Seq<RunEvent>,
    before: ISet<(int, int)>,
)
    requires
        run_shaped(run),
        run_ordered(at),
        at.len() == run.len(),
        s is Replay,
        s->Replay_launches == run_launches(at, run, at.len() as int),
        s->Replay_node_of == run_nodes(s->Replay_launches.len()),
        s->Replay_edges == edges_at(at, before),
        r.captured.contains_key((dev, s->Replay_graph)),
        graph_of_run(r.captured[(dev, s->Replay_graph)], run, before),
        run_expected(d, r, dev, at, run),
    ensures
        replay_ok(d, r, dev, s),
{
    let n = at.len() as int;
    let c = r.captured[(dev, s->Replay_graph)];
    let (ls, node_of, edges) = (s->Replay_launches, s->Replay_node_of, s->Replay_edges);
    lemma_run_len(at, run, n);
    assert(c.nodes == run_calls(run, n) && run.len() == n) by {
        reveal(graph_of_run);
        reveal(run_shaped);
    }
    assert forall|j: int| 0 <= j < ls.len() implies sent_matches(
        d,
        r,
        (#[trigger] ls[j]).0,
        ls[j].1 as int,
        c.nodes[node_of[j] as int],
    ) by {
        let q = lemma_run_pos(at, run, n, j);
        let l = j - run_launches(at, run, q).len();
        reveal(run_expected);
        reveal(run_shaped);
        reveal(calls_match_launches);
        assert(calls_match_launches(d, r, at[q], dev, run[q].calls));
        assert(0 <= run[q].ix[l]);
        assert(sent_matches(d, r, at[q], run[q].ix[l], run[q].calls[l]));
    }
    lemma_graph_orders(c, run, before, at);
    reveal(replay_ok);
    reveal(graph_of_run);
}

// ---------------------------------------------------------------- What a replay entry lists (the
// core's submitted_launches_ok)
/// The indices of the first `n` launches of `ls` on device `dev`: rising, each such a launch, and
/// all of them.
proof fn lemma_on_prefix(ls: Seq<Launch>, dev: DeviceId, n: nat)
    requires
        n <= ls.len(),
    ensures
        ({
            let ix = Seq::new(n, |i: int| i).filter(|i: int| ls[i].device == dev);
            &&& forall|t: int|
                0 <= t < ix.len() ==> 0 <= #[trigger] ix[t] < n && ls[ix[t]].device == dev
            &&& forall|t: int, u: int| 0 <= t < u < ix.len() ==> #[trigger] ix[t] < #[trigger] ix[u]
            &&& forall|l: int| 0 <= l < n && (#[trigger] ls[l]).device == dev ==> ix.contains(l)
        }),
    decreases n,
{
    reveal(Seq::filter);
    let all = Seq::new(n, |i: int| i);
    let on = |i: int| ls[i].device == dev;
    if n > 0 {
        let m = (n - 1) as nat;
        lemma_on_prefix(ls, dev, m);
        assert(all.drop_last() =~= Seq::new(m, |i: int| i));
        let sub = all.drop_last().filter(on);
        let ix = all.filter(on);
        assert(all.last() == m);
        assert forall|l: int| 0 <= l < n && (#[trigger] ls[l]).device == dev implies ix.contains(
            l,
        ) by {
            if l < m {
                let t = choose|t: int| 0 <= t < sub.len() && sub[t] == l;
                assert(ix[t] == l);
            } else {
                assert(ix[sub.len() as int] == l);
            }
        }
    }
}

/// `launches_on`: the launches of `ls` on `dev`, by index, rising and all of them.
pub proof fn lemma_launches_on_all(ls: Seq<Launch>, dev: DeviceId)
    ensures
        forall|t: int|
            0 <= t < launches_on(ls, dev).len() ==> 0 <= #[trigger] launches_on(ls, dev)[t]
                < ls.len() && ls[launches_on(ls, dev)[t]].device == dev,
        forall|t: int, u: int|
            0 <= t < u < launches_on(ls, dev).len() ==> #[trigger] launches_on(ls, dev)[t]
                < #[trigger] launches_on(ls, dev)[u],
        forall|l: int|
            0 <= l < ls.len() && (#[trigger] ls[l]).device == dev ==> launches_on(ls, dev).contains(
                l,
            ),
{
    lemma_on_prefix(ls, dev, ls.len());
}

/// Event `q`'s `l`-th launch is in the run's list.
proof fn lemma_run_lists(at: Seq<EventRef>, run: Seq<RunEvent>, n: int, q: int, l: int) -> (j: int)
    requires
        0 <= q < n <= run.len(),
        0 <= l < run[q].ix.len(),
    ensures
        0 <= j < run_launches(at, run, n).len(),
        run_launches(at, run, n)[j] == (at[q], run[q].ix[l] as nat),
    decreases n,
{
    if q < n - 1 {
        lemma_run_lists(at, run, n - 1, q, l)
    } else {
        run_launches(at, run, n - 1).len() + l
    }
}

/// Event `q` of the run has the launches `ls(q)`, and `run[q].ix` are those on `dev`.
#[verifier::opaque]
pub open spec fn run_launches_on(
    run: Seq<RunEvent>,
    dev: DeviceId,
    ls: spec_fn(int) -> Seq<Launch>,
) -> bool {
    forall|q: int| 0 <= q < run.len() ==> (#[trigger] run[q]).ix == launches_on(ls(q), dev)
}

/// Entry `j` of a run's list is a launch of its event on `dev`.
pub proof fn lemma_run_listed_on(
    at: Seq<EventRef>,
    run: Seq<RunEvent>,
    dev: DeviceId,
    ls: spec_fn(int) -> Seq<Launch>,
    j: int,
) -> (q: int)
    requires
        run_ordered(at),
        run_shaped(run),
        at.len() == run.len(),
        run_launches_on(run, dev, ls),
        0 <= j < run_launches(at, run, at.len() as int).len(),
    ensures
        0 <= q < at.len(),
        run_launches(at, run, at.len() as int)[j].0 == at[q],
        run_launches(at, run, at.len() as int)[j].1 < ls(q).len(),
        ls(q)[run_launches(at, run, at.len() as int)[j].1 as int].device == dev,
{
    let q = lemma_run_pos(at, run, at.len() as int, j);
    lemma_launches_on_all(ls(q), dev);
    assert(run[q].ix == launches_on(ls(q), dev)) by {
        reveal(run_launches_on);
    }
    let t = j - run_launches(at, run, q).len();
    assert(0 <= launches_on(ls(q), dev)[t] < ls(q).len());
    q
}

/// Every launch of an event of the run on `dev` is listed.
pub proof fn lemma_run_listed_all(
    at: Seq<EventRef>,
    run: Seq<RunEvent>,
    dev: DeviceId,
    ls: spec_fn(int) -> Seq<Launch>,
    q: int,
    x: int,
) -> (j: int)
    requires
        run_ordered(at),
        run_shaped(run),
        at.len() == run.len(),
        run_launches_on(run, dev, ls),
        0 <= q < at.len(),
        0 <= x < ls(q).len(),
        ls(q)[x].device == dev,
    ensures
        0 <= j < run_launches(at, run, at.len() as int).len(),
        run_launches(at, run, at.len() as int)[j] == (at[q], x as nat),
{
    lemma_launches_on_all(ls(q), dev);
    assert(run[q].ix == launches_on(ls(q), dev)) by {
        reveal(run_launches_on);
    }
    let t = choose|t: int| 0 <= t < run[q].ix.len() && run[q].ix[t] == x;
    lemma_run_lists(at, run, at.len() as int, q, t)
}

/// A run's list is in order: by occurrence, then by launch.
pub proof fn lemma_run_listed_order(
    at: Seq<EventRef>,
    run: Seq<RunEvent>,
    dev: DeviceId,
    ls: spec_fn(int) -> Seq<Launch>,
    j: int,
    j2: int,
)
    requires
        run_ordered(at),
        run_shaped(run),
        at.len() == run.len(),
        run_launches_on(run, dev, ls),
        0 <= j < j2 < run_launches(at, run, at.len() as int).len(),
    ensures
        ({
            let l = run_launches(at, run, at.len() as int);
            ref_lt(l[j].0, l[j2].0) || (l[j].0 == l[j2].0 && l[j].1 < l[j2].1)
        }),
{
    let n = at.len() as int;
    let q = lemma_run_pos(at, run, n, j);
    let q2 = lemma_run_pos(at, run, n, j2);
    if q2 < q {
        lemma_run_starts(at, run, q2 + 1, q);
    }
    if q == q2 {
        lemma_launches_on_all(ls(q), dev);
        assert(run[q].ix == launches_on(ls(q), dev)) by {
            reveal(run_launches_on);
        }
        let s = run_launches(at, run, q).len();
        let ix = launches_on(ls(q), dev);
        assert(0 <= ix[j - s] < ix[j2 - s]);
    } else {
        reveal(run_ordered);
        assert(ref_lt(at[q], at[q2]));
    }
}

} // verus!
