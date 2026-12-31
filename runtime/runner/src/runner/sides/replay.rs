//! Capture and replay on [`Sides`]: a run of launch events of one device becomes one graph
//! (`capture`), and a record whose addresses are those of the capture submits the run as one entry
//! (`replay`). The entry holds the record's own occurrences of the run's events, in order, so the
//! device's log stays in occurrence order.
use super::*;
use crate::runner::graph::RunEvent;
use coral_collections::ragged::RaggedRef;
use coral_runtime_plugin::device_order::LaneOrder;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{ops_packed, FaultKind};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_edges, entry_saw};
#[cfg(verus_keep_ghost)]
use crate::runner::held::{first_of, lemma_tokens_inv_more};
#[cfg(verus_keep_ghost)]
use crate::runner::graph::{
    edges_at, goes_forward, graph_of_run, lemma_kept_graph_of_run, lemma_order_pairs,
    lemma_run_edges, lemma_run_holds, order_pairs, run_launches, run_nodes, run_ordered,
    run_shaped,
};

verus! {

/// A captured run: the graph, and the events it holds.
pub struct RunGraph<B: Backend> {
    graph: B::Graph,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, read only by specifications"))]
    run: Ghost<Seq<RunEvent>>,
    /// Which of its events the graph keeps before which, by their numbers in the run.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, read only by specifications"))]
    before: Ghost<ISet<(int, int)>>,
}

impl<B: Backend> RunGraph<B> {
    /// The backend's graph.
    pub closed spec fn graph(&self) -> B::Graph {
        self.graph
    }

    /// The run's events: each one's launches on the device and their calls.
    pub closed spec fn run(&self) -> Seq<RunEvent> {
        self.run@
    }

    /// The order that the graph keeps: which of its events, by their numbers in the run, before
    /// which. Of two others it says nothing: they may run side by side.
    pub closed spec fn before(&self) -> ISet<(int, int)> {
        self.before@
    }

    /// The graph is one that handle `v` captured, and the capture's record of it is the run's calls
    /// with a path wherever `before` puts one event before another. Only the handle's identity and
    /// its captures matter, and captures are only ever added, so this stays true.
    pub closed spec fn of(&self, v: HandleView) -> bool {
        &&& B::graph_on(&self.graph) == (v.sid, v.device, v.number)
        &&& v.captured.contains_key(B::graph_id(&self.graph))
        &&& graph_of_run(v.captured[B::graph_id(&self.graph)], self.run@, self.before@)
        &&& goes_forward(self.before@, self.run@.len())
        &&& run_shaped(self.run@)
    }

    /// The backend's graph, to end it.
    pub fn into_graph(self) -> (r: B::Graph)
        ensures
            r == self.graph(),
    {
        self.graph
    }

    /// What `of` says of the graph's handle and of the read-back, for the proof that a replay
    /// equals its graph.
    pub proof fn lemma_of(&self, v: HandleView)
        requires
            self.of(v),
        ensures
            B::graph_on(&self.graph()) == (v.sid, v.device, v.number),
            v.captured.contains_key(B::graph_id(&self.graph())),
            graph_of_run(v.captured[B::graph_id(&self.graph())], self.run(), self.before()),
            goes_forward(self.before(), self.run().len()),
            run_shaped(self.run()),
    {
    }

    /// A handle that kept its identity and every capture still has the graph.
    pub proof fn lemma_kept(&self, v0: HandleView, v1: HandleView)
        requires
            self.of(v0),
            v1.sid == v0.sid && v1.device == v0.device && v1.number == v0.number,
            forall|id: nat| #[trigger]
                v0.captured.contains_key(id) ==> v1.captured.contains_key(id) && v1.captured[id]
                    == v0.captured[id],
        ensures
            self.of(v1),
    {
    }
}

/// Entry `s` is the replay of run `g` under occurrences `at`, on the steps' queue: the run's
/// launches in order, node by node, in the order that the graph keeps.
// verus-lint: allow(no-new-open-spec): opaque: the replay's ensures; the claim's proof reveals it to use lemma_replay_ok
#[verifier::opaque]
pub open spec fn replays_run<B: Backend>(s: Submission, g: RunGraph<B>, at: Seq<EventRef>) -> bool {
    &&& s is Replay && s->Replay_stream == STEPS
    &&& s->Replay_launches == run_launches(at, g.run(), at.len() as int)
    &&& s->Replay_node_of == run_nodes(s->Replay_launches.len())
    &&& s->Replay_edges == edges_at(at, g.before())
    &&& s->Replay_graph == B::graph_id(&g.graph())
}

/// A replay of a run is a well-formed entry: its edges join its own occurrences, the earlier first.
proof fn lemma_replay_wf<B: Backend>(s: Submission, g: RunGraph<B>, at: Seq<EventRef>)
    requires
        at.len() > 0 && at.len() == g.run().len(),
        run_ordered(at),
        run_shaped(g.run()),
        goes_forward(g.before(), g.run().len()),
        replays_run(s, g, at),
    ensures
        forall|e1: EventRef, e2: EventRef| #[trigger]
            entry_edges(s).contains((e1, e2)) ==> ref_lt(e1, e2) && entry_has(s, e1) && entry_has(
                s,
                e2,
            ),
{
    assert(entry_edges(s) == edges_at(at, g.before())) by {
        reveal(replays_run);
    }
    assert(forall|e: EventRef| #[trigger]
        entry_has(s, e) <==> exists|q: int| 0 <= q < at.len() && #[trigger] at[q] == e) by {
        reveal(replays_run);
        lemma_run_holds(s, at, g.run());
    }
    assert forall|e1: EventRef, e2: EventRef| #[trigger]
        entry_edges(s).contains((e1, e2)) implies ref_lt(e1, e2) && entry_has(s, e1) && entry_has(
        s,
        e2,
    ) by {
        let q = lemma_run_edges(at, g.before(), e1, e2);
        assert(at[q.0] == e1 && at[q.1] == e2);
    }
}

/// A run's first occurrence is its replay's first.
proof fn lemma_run_first_of<B: Backend>(s: Submission, g: RunGraph<B>, at: Seq<EventRef>)
    requires
        at.len() > 0 && at.len() == g.run().len(),
        run_ordered(at),
        run_shaped(g.run()),
        replays_run(s, g, at),
    ensures
        first_of(s, at[0]),
{
    reveal(replays_run);
    lemma_run_holds(s, at, g.run());
    reveal(first_of);
    assert forall|f: EventRef| #[trigger] entry_has(s, f) implies f == at[0] || ref_lt(
        at[0],
        f,
    ) by {
        let q = choose|q: int| 0 <= q < at.len() && #[trigger] at[q] == f;
        reveal(run_ordered);
    }
}

/// One more replay of a run after every entry keeps a log in order.
proof fn lemma_push_replay<B: Backend>(
    log: SubmitLog,
    gpu: bool,
    s: Submission,
    g: RunGraph<B>,
    at: Seq<EventRef>,
)
    requires
        ordered(log, gpu),
        at.len() > 0 && at.len() == g.run().len(),
        before_log(log, at[0]),
        run_ordered(at),
        run_shaped(g.run()),
        goes_forward(g.before(), g.run().len()),
        replays_run(s, g, at),
        s->Replay_stream == STEPS,
    ensures
        ordered(log.push(s), gpu),
{
    reveal(replays_run);
    lemma_run_holds(s, at, g.run());
    let l2 = log.push(s);
    assert(log_on_queues(l2, gpu)) by {
        reveal(ordered);
        reveal(log_on_queues);
        assert forall|n: int| 0 <= n < l2.len() implies on_queues(#[trigger] l2[n], gpu) by {
            if n < log.len() {
                assert(l2[n] == log[n]);
            }
        }
    }
    assert forall|n1: int, n2: int, o1: EventRef, o2: EventRef|
        #![trigger entry_has(l2[n1], o1), entry_has(l2[n2], o2)]
        0 <= n1 < n2 < l2.len() && entry_has(l2[n1], o1) && entry_has(l2[n2], o2) implies ref_lt(
        o1,
        o2,
    ) by {
        assert(l2[n1] == log[n1]);
        if n2 < log.len() {
            reveal(ordered);
            assert(l2[n2] == log[n2]);
        } else {
            assert(entry_before(log[n1], at[0]));
            let q = choose|q: int| 0 <= q < at.len() && #[trigger] at[q] == o2;
            reveal(run_ordered);
            if q > 0 {
                assert(ref_lt(at[0], at[q]));
            }
        }
    }
    assert forall|n1: int, n2: int, o1: EventRef, o2: EventRef|
        #![trigger entry_saw(l2[n1]).contains(o1), entry_has(l2[n2], o2)]
        0 <= n1 < n2 < l2.len() && entry_saw(l2[n1]).contains(o1) && entry_has(
            l2[n2],
            o2,
        ) implies ref_lt(o1, o2) by {
        assert(l2[n1] == log[n1]);
        if n2 < log.len() {
            reveal(ordered);
            assert(l2[n2] == log[n2]);
        } else {
            assert(entry_before(log[n1], at[0]));
            let q = choose|q: int| 0 <= q < at.len() && #[trigger] at[q] == o2;
            reveal(run_ordered);
            if q > 0 {
                assert(ref_lt(at[0], at[q]));
            }
        }
    }
    lemma_replay_wf(s, g, at);
    assert(entries_wf(l2)) by {
        reveal(ordered);
        reveal(entries_wf);
        assert forall|n: int, e1: EventRef, e2: EventRef|
            0 <= n < l2.len() && #[trigger] entry_edges(l2[n]).contains((e1, e2)) implies ref_lt(
            e1,
            e2,
        ) && entry_has(l2[n], e1) && entry_has(l2[n], e2) by {
            if n < log.len() {
                assert(l2[n] == log[n]);
            }
        }
    }
    reveal(ordered);
}

/// Entry `s` is the replay of `g` under `at` on stream `ctx.0` of session `ctx.1`, its waits and
/// tokens those of `held`.
spec fn replay_entry<B: Backend>(
    s: Submission,
    g: RunGraph<B>,
    at: Seq<EventRef>,
    ctx: (nat, SessionId),
    held: (Seq<ISet<Know>>, Seq<ISet<Know>>),
) -> bool {
    &&& replays_run(s, g, at)
    &&& s is Replay && s->Replay_stream == ctx.0
    &&& s->Replay_waits == waits_of(ctx.1, held.0, held.1)
    &&& s->Replay_known == known_of(held.0, held.1)
}

/// What the backend's `pushed` says of a replay: nothing changed, or the run log is one such entry
/// longer.
proof fn lemma_replay_pushed<B: Backend>(
    v: (HandleView, HandleView),
    entry: spec_fn(nat) -> Submission,
    asked: (bool, Result<Option<ISet<Know>>, FaultKind>),
    g: RunGraph<B>,
    at: Seq<EventRef>,
    ctx: (nat, SessionId),
    held: (Seq<ISet<Know>>, Seq<ISet<Know>>),
)
    requires
        pushed(v.0, v.1, entry, known_of(held.0, held.1), asked.0, asked.1),
        v.0.maybe_in_flight.len() == 0,
        forall|n: nat|
            replay_entry(#[trigger] entry(n), g, at, ctx, held) && entry_num(entry(n)) == n,
    ensures
        same(v.0, v.1),
        v.1.sid == v.0.sid && v.1.device == v.0.device,
        run_log(v.1) == run_log(v.0) || (run_log(v.1) == run_log(v.0).push(run_log(v.1).last())
            && replay_entry(run_log(v.1).last(), g, at, ctx, held) && num_after(
            run_log(v.0),
            known_of(held.0, held.1),
            entry_num(run_log(v.1).last()),
        )),
        v.1.usable ==> v.1.maybe_in_flight.len() == 0,
        asked.1 is Ok ==> v.1.usable && v.1.log == v.0.log.push(v.1.log.last())
            && v.1.maybe_in_flight == v.0.maybe_in_flight && replays_run(v.1.log.last(), g, at) && (
        asked.1->Ok_0 is Some <==> asked.0),
        asked.1 matches Ok(Some(ts)) ==> ts == entry_tokens(v.0.sid, v.0.device, v.1.log.last()),
        asked.1 is Err ==> v.1.log == v.0.log,
        asked.1 matches Err(k) && k is NotEnqueued ==> v.1.usable == v.0.usable && run_log(v.1)
            == run_log(v.0),
{
    reveal(pushed);
    reveal(kept);
    reveal(same_handle);
    let (v0, v1) = v;
    let res = asked.1;
    let k = known_of(held.0, held.1);
    assert(run_log(v0) =~= v0.log);
    if res is Ok {
        let n = choose|n: nat| #[trigger]
            num_after(v0.log, k, n) && v1.log == v0.log.push(entry(n));
        assert(v1.log.last() == entry(n));
        assert(run_log(v1) =~= v0.log.push(entry(n)));
        assert(run_log(v1).last() == entry(n));
    } else if res->Err_0 is NotEnqueued {
        assert(run_log(v1) =~= run_log(v0));
    } else {
        let n = choose|n: nat| #[trigger]
            num_after(v0.log, k, n) && v1.maybe_in_flight == seq![entry(n)];
        assert(run_log(v1) =~= v0.log.push(entry(n)));
        assert(run_log(v1).last() == entry(n));
    }
}

/// A replay whose first occurrence comes after device `d`'s log and after all it holds: what the
/// invariant asks of it.
proof fn lemma_replay_next<B: Backend>(
    s0: Sides<B>,
    d: int,
    s: Submission,
    g: RunGraph<B>,
    at: Seq<EventRef>,
    held: (Seq<ISet<Know>>, Seq<ISet<Know>>),
)
    requires
        s0.inv(),
        s0.next_on_device(d, at[0]),
        at.len() > 0 && at.len() == g.run().len(),
        run_ordered(at),
        run_shaped(g.run()),
        goes_forward(g.before(), g.run().len()),
        replay_entry(s, g, at, (STEPS as nat, s0.sid()), held),
        num_after(run_log(s0.devs@[d].view()), known_of(held.0, held.1), entry_num(s)),
        tokens_before_event(held.0, at[0]) && tokens_before_event(held.1, at[0]),
        known_named(s0.logs(), s0.sid(), known_of(held.0, held.1)),
        tickets_in(known_of(held.0, held.1), s0.dev_ids()),
    ensures
        ordered(run_log(s0.devs@[d].view()).push(s), s0.uses_copy_stream()),
        first_of(s, at[0]),
        appended_ok(s0.logs(), s0.sid(), s0.dev_ids(), run_log(s0.devs@[d].view()), s, at[0]),
{
    let l0 = run_log(s0.devs@[d].view());
    assert(s0.dev_ok(s0.devs@[d]));
    lemma_push_replay(l0, s0.uses_copy_stream(), s, g, at);
    lemma_run_first_of(s, g, at);
    lemma_appended_of(s0.logs(), s0.sid(), s0.dev_ids(), l0, s, at[0], held);
}

impl<B: Backend> Sides<B> {
    /// After a call on device `d` that changed only that handle, keeping its device and session and
    /// its run log in order and at most one replay longer, first occurrence `first`: the invariant
    /// holds.
    pub(super) proof fn lemma_device_swapped(&self, old_self: Self, d: int, first: EventRef)
        requires
            self.arena == old_self.arena,
            old_self.inv(),
            0 <= d < old_self.devs@.len(),
            self.hosts == old_self.hosts,
            self.devs@.len() == old_self.devs@.len(),
            forall|d2: int|
                0 <= d2 < self.devs@.len() && d2 != d ==> #[trigger] self.devs@[d2]
                    == old_self.devs@[d2],
            self.devs@[d].wf(),
            self.devs@[d].view().sid == old_self.devs@[d].view().sid && self.devs@[d].view().device
                == old_self.devs@[d].view().device,
            self.devs@[d].view().usable ==> self.devs@[d].view().maybe_in_flight.len() == 0,
            self.live ==> old_self.live && self.devs@[d].view().usable,
            ordered(run_log(self.devs@[d].view()), self.uses_copy_stream()),
            ({
                let (l0, l1) = (run_log(old_self.devs@[d].view()), run_log(self.devs@[d].view()));
                l1 == l0 || (l1 == l0.push(l1.last()) && l1.last() is Replay && first_of(
                    l1.last(),
                    first,
                ) && before_log(l0, first) && appended_ok(
                    old_self.logs(),
                    old_self.sid(),
                    old_self.dev_ids(),
                    l0,
                    l1.last(),
                    first,
                ))
            }),
        ensures
            self.inv(),
            self.sid() == old_self.sid(),
    {
        let l0 = run_log(old_self.devs@[d].view());
        let l1 = run_log(self.devs@[d].view());
        let id = old_self.devs@[d].view().device;
        assert(old_self.dev_ok(old_self.devs@[d]));
        self.lemma_logs_dev(old_self, d);
        reveal(Sides::logs_kept);
        if l1 != l0 {
            reveal(appended_ok);
            lemma_log_before(l0, first);
            lemma_tokens_inv_more(old_self.logs(), old_self.sid(), id, l1.last(), first);
            assert(old_self.dev_ids().contains(id)) by {
                reveal(Sides::dev_ids);
                assert(old_self.devices()[d].view().device == id);
            }
            lemma_tickets_kept_one_more(old_self.logs(), old_self.dev_ids(), id, l1.last());
            lemma_saw_refs_one_more(old_self.logs(), id, l1.last());
            lemma_saws_list_nothing_one_more(old_self.logs(), id, l1.last());
        } else {
            assert(self.logs() =~= old_self.logs());
        }
        if d != 0 {
            assert(self.devs@[0] == old_self.devs@[0]);
        }
        assert(self.sid() == old_self.sid());
        assert forall|d2: int| 0 <= d2 < self.devs@.len() implies self.dev_ok(
            #[trigger] self.devs@[d2],
        ) by {
            if d2 != d {
                assert(old_self.dev_ok(old_self.devs@[d2]));
            }
        }
        assert forall|d1: int, d2: int| 0 <= d1 < d2 < self.devs@.len() implies (
        #[trigger] self.devs@[d1]).view().device != (#[trigger] self.devs@[d2]).view().device by {
            assert(old_self.devs@[d1].view().device != old_self.devs@[d2].view().device);
        }
        assert forall|j: int, d2: int|
            0 <= j < self.hosts@.len() && 0 <= d2 < self.devs@.len() implies (
        #[trigger] self.hosts@[j]).host() != (#[trigger] self.devs@[d2]).view().device by {
            assert(old_self.hosts@[j].host() != old_self.devs@[d2].view().device);
        }
        self.lemma_registrations_kept(old_self);
    }

    /// Capture the packed launches `ops` of the run `run` on device `d`, one op an event, as one
    /// graph. `needs` tells the backend, for each op, the earlier ones that it must come behind.
    /// The answer has the order that the graph keeps; the backend promises nothing of `needs`, so
    /// the caller compares the two (`first_lost`). Nothing is submitted; every earlier capture
    /// stays.
    pub fn capture(
        &mut self,
        d: usize,
        ops: &[&B::Packed],
        needs: RaggedRef<'_, usize>,
        run: Ghost<Seq<RunEvent>>,
    ) -> (r: Result<(RunGraph<B>, LaneOrder), Fault>)
        requires
            old(self).inv(),
            d < old(self).devices().len(),
            old(self).live(),
            run_shaped(run@),
            run@.len() == ops@.len(),
            needs@.len() == ops@.len(),
            forall|q: int| 0 <= q < ops@.len() ==> (#[trigger] run@[q]).calls == B::packed(ops@[q]),
            forall|i: int|
                0 <= i < ops@.len() ==> #[trigger] B::packed_on(ops@[i]) == (
                    old(self).devices()[d as int].view().sid,
                    old(self).devices()[d as int].view().device,
                    old(self).devices()[d as int].view().number,
                ),
        ensures
            final(self).inv(),
            final(self).arena() == old(self).arena() && final(self).sid() == old(self).sid()
                && final(self).hosts() == old(self).hosts(),
            final(self).devices().len() == old(self).devices().len(),
            forall|d2: int|
                0 <= d2 < old(self).devices().len() && d2 != d
                    ==> #[trigger] final(self).devices()[d2] == old(self).devices()[d2],
            ({
                let (v0, v1) = (
                    old(self).devices()[d as int].view(),
                    final(self).devices()[d as int].view(),
                );
                &&& same_handle(
                    v0,
                    HandleView { captured: v0.captured, graph_comms: v0.graph_comms, ..v1 },
                )
                &&& run_log(v1) == run_log(v0)
                &&& forall|id: nat| #[trigger]
                    v0.captured.contains_key(id) ==> v1.captured.contains_key(id) && v1.captured[id]
                        == v0.captured[id]
                &&& final(self).live() == (r is Ok)
                &&& r matches Ok((g, o)) ==> g.of(v1) && g.run() == run@ && o.wf() && o.view().len()
                    == ops@.len() && g.before() == order_pairs(o.view())
                &&& r matches Ok((g, _)) ==> !v0.captured.contains_key(B::graph_id(&g.graph()))
                    && v1.graph_comms == v0.graph_comms.insert(
                    B::graph_id(&g.graph()),
                    v1.graph_comms[B::graph_id(&g.graph())],
                )
                &&& r matches Ok((g, _)) ==> v1.captured == v0.captured.insert(
                    B::graph_id(&g.graph()),
                    v1.captured[B::graph_id(&g.graph())],
                )
                &&& r is Err ==> v1.graph_comms == v0.graph_comms && v1.captured == v0.captured
            }),
    {
        hide(Sides::inv);
        let ghost old_self = *self;
        proof {
            old_self.lemma_inv_dev(d as int);
        }
        let mut dev = self.devs.remove(d);
        let r = dev.capture(ops, needs);
        self.devs.insert(d, dev);
        if r.is_err() {
            self.live = false;
        }
        proof {
            assert(self.devs@ =~= old_self.devs@.update(d as int, self.devs@[d as int]));
            self.lemma_device_swapped(old_self, d as int, arbitrary());
            reveal(same_handle);
            if r is Ok {
                let (id, order) = (B::graph_id(&r->Ok_0.0), r->Ok_0.1.view());
                let calls = ops_packed::<B>(ops@);
                assert forall|q: int| 0 <= q < calls.n implies #[trigger] calls.get(q)
                    == run@[q].calls by {}
                lemma_order_pairs(order);
                lemma_kept_graph_of_run(
                    self.devs@[d as int].view().captured[id],
                    run@,
                    calls,
                    order,
                    order_pairs(order),
                );
            }
        }
        match r {
            Ok((graph, order)) => {
                let before = Ghost(order_pairs(order.view()));
                Ok((RunGraph { graph, run, before }, order))
            },
            Err(f) => Err(f),
        }
    }

    /// Submit the run `g` on device `d` as one entry: event `q` of the run is occurrence `at[q]`.
    /// The first occurrence comes after the device's log and after everything `w` names. A ticket
    /// only when `record`. A refusal before anything was queued changes nothing; any other fault
    /// leaves the entry in flight.
    pub fn replay<'t>(
        &mut self,
        d: usize,
        at: Ghost<Seq<EventRef>>,
        g: &RunGraph<B>,
        record: bool,
        w: Waits<'t, B>,
    ) -> (r: Result<Option<B::Ticket>, Fault>)
        requires
            old(self).inv(),
            at@.len() > 0 && at@.len() == g.run().len(),
            run_ordered(at@),
            old(self).next_on_device(d as int, at@[0]),
            old(self).live(),
            g.of(old(self).devices()[d as int].view()),
            w.sid@ == old(self).sid() && waits_in(w.device@, w.host@, old(self).sid()),
            tokens_before_event(ticket_sets(w.device@), at@[0]) && tokens_before_event(
                done_sets(w.host@),
                at@[0],
            ),
            known_named(
                old(self).logs(),
                old(self).sid(),
                known_of(ticket_sets(w.device@), done_sets(w.host@)),
            ),
            tickets_in(known_of(ticket_sets(w.device@), done_sets(w.host@)), old(self).dev_ids()),
        ensures
            final(self).inv(),
            final(self).arena() == old(self).arena() && final(self).sid() == old(self).sid()
                && final(self).hosts() == old(self).hosts(),
            final(self).devices().len() == old(self).devices().len(),
            forall|d2: int|
                0 <= d2 < old(self).devices().len() && d2 != d
                    ==> #[trigger] final(self).devices()[d2] == old(self).devices()[d2],
            same(old(self).devices()[d as int].view(), final(self).devices()[d as int].view()),
            ({
                let (v0, v1) = (
                    old(self).devices()[d as int].view(),
                    final(self).devices()[d as int].view(),
                );
                &&& final(self).live() == (r is Ok)
                &&& r is Ok ==> v1.log == v0.log.push(v1.log.last()) && v1.maybe_in_flight
                    == v0.maybe_in_flight && replays_run(v1.log.last(), *g, at@)
                &&& r is Err ==> v1.log == v0.log
                &&& run_log(v1) == run_log(v0) || (run_log(v1) == run_log(v0).push(
                    run_log(v1).last(),
                ) && replays_run(run_log(v1).last(), *g, at@))
                &&& run_log(v1) != run_log(v0) ==> run_log(v1).last()->Replay_waits == waits_of(
                    old(self).sid(),
                    ticket_sets(w.device@),
                    done_sets(w.host@),
                ) && run_log(v1).last()->Replay_known == known_of(
                    ticket_sets(w.device@),
                    done_sets(w.host@),
                )
                &&& r matches Ok(t) ==> (t is Some <==> record)
                &&& r matches Ok(Some(t)) ==> tokens(&t) == entry_tokens(
                    old(self).sid(),
                    v0.device,
                    v1.log.last(),
                ) && B::ticket_on(&t) == (old(self).sid(), v0.device, v0.number)
                &&& r matches Err(f) ==> (f.kind is NotEnqueued ==> v1.usable && run_log(v1)
                    == run_log(v0))
            }),
    {
        hide(Sides::inv);
        let ghost old_self = *self;
        let ghost launches = run_launches(at@, g.run(), at@.len() as int);
        proof {
            old_self.lemma_inv_dev(d as int);
        }
        let mut dev = self.devs.remove(d);
        let edges: Ghost<ISet<(EventRef, EventRef)>> = Ghost(edges_at(at@, g.before()));
        let r = dev.replay(
            STEPS,
            &g.graph,
            Ghost((launches, run_nodes(launches.len()), edges@)),
            &w,
            record,
        );
        self.devs.insert(d, dev);
        if r.is_err() {
            self.live = false;
        }
        proof {
            assert(self.devs@ =~= old_self.devs@.update(d as int, self.devs@[d as int]));
            let held = (ticket_sets(w.device@), done_sets(w.host@));
            let entry = |n: nat|
                Submission::Replay {
                    launches,
                    num: n,
                    stream: STEPS as nat,
                    graph: B::graph_id(&g.graph),
                    node_of: run_nodes(launches.len()),
                    edges: edges@,
                    waits: waits_of(w.sid@, held.0, held.1),
                    known: known_of(held.0, held.1),
                };
            assert forall|n: nat|
                replay_entry(#[trigger] entry(n), *g, at@, (STEPS as nat, old_self.sid()), held)
                    && entry_num(entry(n)) == n by {
                reveal(replays_run);
            }
            lemma_replay_pushed(
                (old_self.devs@[d as int].view(), self.devs@[d as int].view()),
                entry,
                (record, ticket_result(r)),
                *g,
                at@,
                (STEPS as nat, old_self.sid()),
                held,
            );
            if run_log(self.devs@[d as int].view()) != run_log(old_self.devs@[d as int].view()) {
                lemma_replay_next(
                    old_self,
                    d as int,
                    run_log(self.devs@[d as int].view()).last(),
                    *g,
                    at@,
                    held,
                );
            }
            self.lemma_device_swapped(old_self, d as int, at@[0]);
        }
        r
    }
}

} // verus!
