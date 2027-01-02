//! The end of a session's captured graphs and communicators, after its drain (`Sides::drain`):
//! which graphs each handle still has, what the sides are once every graph is destroyed, and
//! [`teardown()`], the one way a session's devices end.
use super::replay::RunGraph;
use super::*;
use coral_collections::nested_lists::NestedLists;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::close;
use coral_runtime_plugin::plugin::backend::FaultAt;
use coral_runtime_plugin::plugin::close::{end_devices, Closed};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::joined::{handle_ids, AllAbortsBegun};
use coral_runtime_plugin::plugin::joined::SealedCommunicators;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::open::{token_right, tokens_right, SealedCommunicatorsView};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::CommId;

verus! {

/// `gs` are the live graphs of handle `v`, each once: each is the handle's, captured there and
/// live, no two are one graph, and every live graph is one of them. A capture's id is new among the
/// captures, so the list with the new graph is again one.
#[verifier::opaque]
pub open spec fn graphs_listed<B: Backend>(gs: Seq<RunGraph<B>>, v: HandleView) -> bool {
    &&& forall|i: int|
        0 <= i < gs.len() ==> B::graph_on(&(#[trigger] gs[i]).graph()) == (
            v.sid,
            v.device,
            v.number,
        ) && v.captured.contains_key(B::graph_id(&gs[i].graph())) && v.graph_comms.contains_key(
            B::graph_id(&gs[i].graph()),
        )
    &&& forall|i: int, j: int|
        0 <= i < j < gs.len() ==> B::graph_id(&(#[trigger] gs[i]).graph()) != B::graph_id(
            &(#[trigger] gs[j]).graph(),
        )
    &&& forall|id: nat| #[trigger]
        v.graph_comms.contains_key(id) ==> exists|i: int|
            0 <= i < gs.len() && B::graph_id(&(#[trigger] gs[i]).graph()) == id
}

/// List `d` of `gs` is the live graphs of handle `d`, for every handle.
#[verifier::opaque]
pub open spec fn graphs_owned<B: Backend>(gs: NestedLists<RunGraph<B>>, devs: Seq<B>) -> bool {
    &&& gs@.len() == devs.len()
    &&& forall|d: int| 0 <= d < devs.len() ==> graphs_listed(#[trigger] gs@[d], devs[d].view())
}

/// Nothing that was handed to a device still runs: what a drain that returned `Ok` gives.
#[verifier::opaque]
pub open spec fn at_rest<B: Backend>(devs: Seq<B>) -> bool {
    forall|d: int|
        0 <= d < devs.len() ==> (#[trigger] devs[d]).view().retired == devs[d].view().log.len()
            && devs[d].view().settled
}

/// No handle has a live graph.
#[verifier::opaque]
pub open spec fn no_graph<B: Backend>(devs: Seq<B>) -> bool {
    forall|d: int|
        0 <= d < devs.len() ==> (#[trigger] devs[d]).view().graph_comms == IMap::<
            nat,
            ISet<CommId>,
        >::empty()
}

/// Handle `v1` is `v0` with the live graphs `g`.
pub closed spec fn with_graphs(v0: HandleView, v1: HandleView, g: IMap<nat, ISet<CommId>>) -> bool {
    v1 == (HandleView { graph_comms: g, ..v0 })
}

/// The sides after the graphs ended: every handle as it was, with no live graph; all else as it
/// was.
#[verifier::opaque]
pub closed spec fn graphs_ended<B: Backend>(s0: Sides<B>, s1: Sides<B>) -> bool {
    &&& s1.inv() && s1.live() == s0.live()
    &&& s1.hosts() == s0.hosts() && s1.arena() == s0.arena() && s1.sid() == s0.sid()
    &&& s1.devices().len() == s0.devices().len()
    &&& forall|d: int|
        0 <= d < s0.devices().len() ==> with_graphs(
            s0.devices()[d].view(),
            (#[trigger] s1.devices()[d]).view(),
            IMap::empty(),
        )
}

/// A drain that ended leaves every device at rest, with its graphs and its token as they were.
pub proof fn lemma_drained_rests<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    gs: NestedLists<RunGraph<B>>,
    cs: SealedCommunicatorsView<B>,
)
    requires
        s1.devices().len() == s0.devices().len(),
        forall|d: int|
            0 <= d < s0.devices().len() ==> drain::drained(
                s0.devices()[d].view(),
                (#[trigger] s1.devices()[d]).view(),
            ),
        graphs_owned(gs, s0.devices()),
        tokens_right::<B>(cs, s0.devices()),
    ensures
        at_rest(s1.devices()),
        graphs_owned(gs, s1.devices()),
        tokens_right::<B>(cs, s1.devices()),
{
    reveal(at_rest);
    reveal(graphs_owned);
    reveal(graphs_listed);
    reveal(tokens_right);
    reveal(token_right);
    assert forall|d: int| 0 <= d < s1.devices().len() implies (#[trigger] s1.devices()[d]).view()
        == (HandleView {
        retired: s0.devices()[d].view().log.len(),
        settled: true,
        usable: s1.devices()[d].view().usable,
        ..s0.devices()[d].view()
    }) by {
        drain::lemma_drained(s0.devices()[d].view(), s1.devices()[d].view());
    }
}

/// Once the graphs are gone, the devices are still at rest, and the tokens are those of the
/// handles.
pub proof fn lemma_ended_rests<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    cs: SealedCommunicatorsView<B>,
)
    requires
        graphs_ended(s0, s1),
        at_rest(s0.devices()),
        tokens_right::<B>(cs, s0.devices()),
    ensures
        s1.inv(),
        at_rest(s1.devices()),
        no_graph(s1.devices()),
        tokens_right::<B>(cs, s1.devices()),
{
    reveal(graphs_ended);
    reveal(at_rest);
    reveal(no_graph);
    reveal(tokens_right);
    reveal(token_right);
}

/// Device `d` of a group at rest.
proof fn lemma_one_at_rest<B: Backend>(devs: Seq<B>, d: int)
    requires
        at_rest(devs),
        0 <= d < devs.len(),
    ensures
        devs[d].view().retired == devs[d].view().log.len() && devs[d].view().settled,
{
    reveal(at_rest);
}

/// A group whose handles changed in their live graphs only is at rest as before.
proof fn lemma_still_at_rest<B: Backend>(devs: Seq<B>, now: Seq<B>)
    requires
        at_rest(devs),
        now.len() == devs.len(),
        forall|i: int|
            0 <= i < devs.len() ==> #[trigger] now[i] == devs[i] || with_graphs(
                devs[i].view(),
                now[i].view(),
                IMap::empty(),
            ),
    ensures
        at_rest(now),
{
    reveal(at_rest);
    assert forall|i: int| 0 <= i < now.len() implies (#[trigger] now[i]).view().retired
        == now[i].view().log.len() && now[i].view().settled by {
        assert(devs[i].view().settled);
    }
}

/// There is one list of graphs for each handle, and list `d` is handle `d`'s list.
proof fn lemma_owner_listed<B: Backend>(gs: NestedLists<RunGraph<B>>, devs: Seq<B>, d: int)
    requires
        graphs_owned(gs, devs),
    ensures
        gs@.len() == devs.len(),
        0 <= d < devs.len() ==> graphs_listed(gs@[d], devs[d].view()),
{
    reveal(graphs_owned);
}

/// The last graph of a handle's list is the handle's.
proof fn lemma_last_is_the_handles<B: Backend>(gs: Seq<RunGraph<B>>, v: HandleView)
    requires
        graphs_listed(gs, v),
        gs.len() > 0,
    ensures
        B::graph_on(&gs.last().graph()) == (v.sid, v.device, v.number),
{
    reveal(graphs_listed);
    assert(gs.last() == gs[gs.len() - 1]);
}

/// The devices may end: what `end_devices` asks of each handle.
proof fn lemma_devices_may_end<B: Backend>(s: Sides<B>)
    requires
        s.inv(),
        at_rest(s.devices()),
        no_graph(s.devices()),
    ensures
        forall|d: int|
            0 <= d < s.devices().len() ==> (#[trigger] s.devices()[d]).wf() && close::may_end(
                s.devices()[d].view(),
            ),
{
    hide(Sides::inv);
    reveal(at_rest);
    reveal(no_graph);
    reveal(close::may_end);
    assert forall|d: int| 0 <= d < s.devices().len() implies (#[trigger] s.devices()[d]).wf()
        && close::may_end(s.devices()[d].view()) by {
        s.lemma_inv_dev(d);
        assert(s.devices()[d].view().graph_comms.dom() =~= ISet::empty());
    }
}

/// From the given sides, over the drain, to the end of the graphs: every handle is the one that was
/// given, at rest.
proof fn lemma_rests_since<B: Backend>(s0: Sides<B>, s1: Sides<B>, s2: Sides<B>)
    requires
        s1.devices().len() == s0.devices().len(),
        forall|d: int|
            0 <= d < s0.devices().len() ==> drain::drained(
                s0.devices()[d].view(),
                (#[trigger] s1.devices()[d]).view(),
            ),
        graphs_ended(s1, s2),
    ensures
        s2.devices().len() == s0.devices().len(),
        forall|d: int|
            0 <= d < s0.devices().len() ==> close::at_rest(
                s0.devices()[d].view(),
                (#[trigger] s2.devices()[d]).view(),
            ),
{
    reveal(graphs_ended);
    reveal(close::at_rest);
    assert forall|d: int| 0 <= d < s0.devices().len() implies close::at_rest(
        s0.devices()[d].view(),
        (#[trigger] s2.devices()[d]).view(),
    ) by {
        drain::lemma_drained(s0.devices()[d].view(), s1.devices()[d].view());
        assert(with_graphs(s1.devices()[d].view(), s2.devices()[d].view(), IMap::empty()));
    }
}

/// One graph destroyed: the list without it is the handle's live graphs.
proof fn lemma_one_less<B: Backend>(gs: Seq<RunGraph<B>>, v0: HandleView, v1: HandleView, id: nat)
    requires
        gs.len() > 0,
        graphs_listed(gs, v0),
        id == B::graph_id(&gs.last().graph()),
        with_graphs(v0, v1, v0.graph_comms.remove(id)),
    ensures
        graphs_listed(gs.drop_last(), v1),
{
    reveal(graphs_listed);
    assert forall|i: int| 0 <= i < gs.drop_last().len() implies v1.graph_comms.contains_key(
        B::graph_id(&(#[trigger] gs.drop_last()[i]).graph()),
    ) by {
        assert(gs.drop_last()[i] == gs[i] && B::graph_id(&gs[i].graph()) != B::graph_id(
            &gs[gs.len() - 1].graph(),
        ));
    }
    assert forall|x: nat| #[trigger] v1.graph_comms.contains_key(x) implies exists|i: int|
        0 <= i < gs.drop_last().len() && B::graph_id(&(#[trigger] gs.drop_last()[i]).graph())
            == x by {
        assert(v0.graph_comms.contains_key(x) && x != id);
        let i = choose|i: int| 0 <= i < gs.len() && B::graph_id(&(#[trigger] gs[i]).graph()) == x;
        assert(gs.drop_last()[i] == gs[i]);
    }
}

/// With no graph left on the list, none is live.
proof fn lemma_none_left<B: Backend>(v: HandleView)
    requires
        graphs_listed(Seq::<RunGraph<B>>::empty(), v),
    ensures
        v.graph_comms == IMap::<nat, ISet<CommId>>::empty(),
{
    reveal(graphs_listed);
    assert(v.graph_comms =~= IMap::<nat, ISet<CommId>>::empty());
}

/// What `Backend::destroy_graph` says on Ok, as one value.
proof fn lemma_destroyed(v0: HandleView, v1: HandleView, id: nat)
    requires
        same(v0, HandleView { graph_comms: v0.graph_comms, ..v1 }),
        v1.log == v0.log && v1.maybe_in_flight == v0.maybe_in_flight && v1.settled == v0.settled,
        v1.graph_comms == v0.graph_comms.remove(id) && v1.usable == v0.usable,
        v1.came == v0.came,
    ensures
        with_graphs(v0, v1, v0.graph_comms.remove(id)),
{
    reveal(same_handle);
}

impl<B: Backend> Sides<B> {
    /// All but device `d` and the live flag is as in `s0`.
    spec fn others_stand(&self, s0: Self, d: int) -> bool {
        &&& self.hosts == s0.hosts && self.arena == s0.arena
        &&& self.devs@.len() == s0.devs@.len()
        &&& forall|i: int|
            0 <= i < s0.devs@.len() && i != d ==> #[trigger] self.devs@[i] == s0.devs@[i]
    }

    /// Ends device `d`'s graphs, the last of the list first. An error gives every handle of the
    /// group up before the graphs still on the list are dropped.
    fn end_graphs_on(self, d: usize, gs: Vec<RunGraph<B>>) -> (r: Result<Self, FaultAt>)
        requires
            self.inv(),
            d < self.devices().len(),
            at_rest(self.devices()),
            graphs_listed(gs@, self.devices()[d as int].view()),
        ensures
            r matches Ok(s) ==> s.inv() && s.live() == self.live() && s.sid() == self.sid()
                && s.others_stand(self, d as int) && with_graphs(
                self.devices()[d as int].view(),
                s.devices()[d as int].view(),
                IMap::empty(),
            ),
    {
        hide(Sides::inv);
        let mut s = self;
        let mut gs = gs;
        proof {
            lemma_one_at_rest(self.devices(), d as int);
        }
        while !gs.is_empty()
            invariant
                s.inv(),
                s.live() == self.live() && s.sid() == self.sid(),
                s.others_stand(self, d as int),
                d < s.devs@.len(),
                self.devs@[d as int].view().retired == self.devs@[d as int].view().log.len()
                    && self.devs@[d as int].view().settled,
                graphs_listed(gs@, s.devs@[d as int].view()),
                with_graphs(
                    self.devs@[d as int].view(),
                    s.devs@[d as int].view(),
                    s.devs@[d as int].view().graph_comms,
                ),
            ensures
                gs@.len() == 0,
            decreases gs@.len(),
        {
            let ghost s0 = s;
            let ghost all = gs@;
            let Some(g) = gs.pop() else {
                return Ok(s);
            };
            let ghost id = B::graph_id(&g.graph());
            proof {
                s.lemma_inv_dev(d as int);
                assert(all.last() == g && all.drop_last() =~= gs@);
                lemma_last_is_the_handles(all, s.devs@[d as int].view());
            }
            let dev = &mut s.devs[d];
            let r = dev.destroy_graph(g.into_graph());
            if r.is_err() {
                s.live = false;
            }
            proof {
                assert(s.devs@ =~= s0.devs@.update(d as int, s.devs@[d as int]));
                reveal(same_handle);
                s.lemma_device_swapped(s0, d as int, arbitrary());
            }
            if let Err(f) = r {
                s.give_up();
                return Err(FaultAt { device: d, fault: f });
            }
            proof {
                lemma_destroyed(s0.devs@[d as int].view(), s.devs@[d as int].view(), id);
                lemma_one_less(all, s0.devs@[d as int].view(), s.devs@[d as int].view(), id);
            }
        }
        proof {
            assert(gs@ =~= Seq::<RunGraph<B>>::empty());
            lemma_none_left::<B>(s.devs@[d as int].view());
        }
        Ok(s)
    }

    /// **Ends every captured graph of every GPU**, after the drain and before any communicator. Any
    /// error gives up every handle of the group (`give_up`), also those whose graphs ended well,
    /// and no communicator ends. The graphs still on the list are then not destroyed: they are
    /// dropped after the handles were given up, and what the driver holds for them is leaked on
    /// purpose (`Backend::abandon`), since a call of the group may still use it.
    pub fn end_graphs(self, gs: NestedLists<RunGraph<B>>) -> (r: Result<Self, FaultAt>)
        requires
            self.inv(),
            at_rest(self.devices()),
            graphs_owned(gs, self.devices()),
        ensures
            r matches Ok(s) ==> graphs_ended(self, s),
    {
        hide(Sides::inv);
        let mut s = self;
        let mut gs = gs;
        let ghost owned = gs;
        let n = s.devs.len();
        proof {
            lemma_owner_listed(owned, self.devices(), 0);
        }
        while let Some(g) = gs.pop_list()
            invariant
                s.inv(),
                s.live() == self.live() && s.sid() == self.sid(),
                s.hosts == self.hosts && s.arena == self.arena,
                n == s.devs@.len() == self.devs@.len() == owned@.len(),
                gs@.len() <= n && gs@ == owned@.take(gs@.len() as int),
                at_rest(self.devices()) && graphs_owned(owned, self.devices()),
                forall|i: int| 0 <= i < gs@.len() ==> #[trigger] s.devs@[i] == self.devs@[i],
                forall|i: int|
                    gs@.len() <= i < n ==> with_graphs(
                        self.devs@[i].view(),
                        (#[trigger] s.devs@[i]).view(),
                        IMap::empty(),
                    ),
            ensures
                gs@.len() == 0,
            decreases gs@.len(),
        {
            let d = gs.lists();
            proof {
                assert(owned@.take(d as int + 1)[d as int] == owned@[d as int]);
                assert(gs@ =~= owned@.take(d as int));
                lemma_owner_listed(owned, self.devices(), d as int);
                lemma_still_at_rest(self.devices(), s.devices());
            }
            s = s.end_graphs_on(d, g)?;
        }
        proof {
            reveal(graphs_ended);
        }
        Ok(s)
    }
}

/// **The one teardown of a session's devices**, in one order, for a clean close, for a close after
/// a fault and for a startup that failed after the sides were made: it asks for `inv`, not for
/// `live`. Every abort begins, every handle is drained, every graph on every device ends, then
/// every communicator ([`end_devices`]). `Ok`: the devices of these sides ended, each at rest. The
/// first fault comes back once every handle was given up, and nothing that a call may still touch
/// is freed. The caller keeps the session's slots and tickets until this returns.
pub fn teardown<B: Backend>(
    sides: Sides<B>,
    graphs: NestedLists<RunGraph<B>>,
    comms: SealedCommunicators<B>,
) -> (r: Result<Closed, FaultAt>)
    requires
        sides.inv(),
        graphs_owned(graphs, sides.devices()),
        tokens_right::<B>(comms@, sides.devices()),
    ensures
        r matches Ok(c) ==> c.views().len() == sides.devices().len() && forall|d: int|
            0 <= d < sides.devices().len() ==> close::at_rest(
                sides.devices()[d].view(),
                #[trigger] c.views()[d],
            ),
{
    hide(Sides::inv);
    let ghost s0 = sides;
    let (sides, begun) = sides.drain()?;
    let ghost s1 = sides;
    proof {
        lemma_drained_rests(s0, s1, graphs, comms@);
    }
    let sides = sides.end_graphs(graphs)?;
    proof {
        lemma_ended_rests(s1, sides, comms@);
        lemma_devices_may_end(sides);
        lemma_rests_since(s0, s1, sides);
        lemma_same_ids(s0, s1, sides);
    }
    end_devices(sides.devs, comms, begun)
}

/// A drain and the end of the graphs leave each handle the one it was.
proof fn lemma_same_ids<B: Backend>(s0: Sides<B>, s1: Sides<B>, s2: Sides<B>)
    requires
        s1.devices().len() == s0.devices().len(),
        forall|d: int|
            0 <= d < s0.devices().len() ==> drain::drained(
                s0.devices()[d].view(),
                (#[trigger] s1.devices()[d]).view(),
            ),
        graphs_ended(s1, s2),
    ensures
        handle_ids(s2.devices()) == handle_ids(s0.devices()),
{
    reveal(graphs_ended);
    assert forall|d: int| 0 <= d < s0.devices().len() implies #[trigger] handle_ids(s2.devices())[d]
        == handle_ids(s0.devices())[d] by {
        drain::lemma_drained(s0.devices()[d].view(), s1.devices()[d].view());
        assert(with_graphs(s1.devices()[d].view(), s2.devices()[d].view(), IMap::empty()));
    }
    assert(handle_ids(s2.devices()) =~= handle_ids(s0.devices()));
}

/// The graphs may end once every device is at rest and the list has every live graph: what the
/// controls below lack.
proof fn lemma_graphs_may_end<B: Backend>(s: Sides<B>, gs: NestedLists<RunGraph<B>>)
    requires
        s.inv(),
        at_rest(s.devices()),
        graphs_owned(gs, s.devices()),
    ensures
        call_requires(Sides::<B>::end_graphs, (s, gs)),
{
}

/// The devices may end once every one is at rest and has no live graph.
proof fn lemma_sides_may_end<B: Backend>(
    s: Sides<B>,
    cs: SealedCommunicators<B>,
    begun: AllAbortsBegun<B>,
)
    requires
        s.inv(),
        at_rest(s.devices()),
        no_graph(s.devices()),
        tokens_right::<B>(cs@, s.devices()),
        begun.of() == handle_ids(s.devices()),
    ensures
        call_requires(end_devices::<B>, (s.devs, cs, begun)),
{
    hide(Sides::inv);
    lemma_devices_may_end(s);
}

} // verus!
