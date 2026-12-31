//! **The captured graphs stay right** when a list, a capture or a row changes.
use super::*;

verus! {

// ---------------------------------------------------------------- What a group keeps as the logs
// grow
/// `sides_match_deployment` holds as the logs grow: no call gives memory. That the homes are still
/// memory that the handles gave is a premise here, since `ranges_given_by_handles` is closed.
pub proof fn lemma_rows_kept<B: Backend>(
    d: Deployment,
    raw: DeploymentData,
    s: (Sides<B>, Sides<B>),
    comms: SealedCommunicatorsView<B>,
    side_indices: SideIndices,
    made: Seq<AllocationRange>,
)
    requires
        sides_match_deployment(d, raw, s.0, comms, side_indices, made),
        grew(s.0, s.1) && s.1.arena() == s.0.arena(),
        ranges_given_by_handles(raw, s.1.devices(), made),
    ensures
        sides_match_deployment(d, raw, s.1, comms, side_indices, made),
{
    let (s0, s1) = s;
    reveal(sides_match_deployment);
    lemma_grew_facts(s0, s1);
    lemma_runs_on_grew(s0, s1, d);
    lemma_open_grew(s0, s1);
    assert forall|j: int| 0 <= j < s1.hosts().len() implies is_host(
        d.devices,
        (#[trigger] s1.hosts()[j]).host(),
    ) by {
        assert(s1.hosts()[j].host() == s0.hosts()[j].host());
    }
    reveal(same_handle);
    assert(group_joined(d, s1.devices(), comms)) by {
        reveal(group_joined);
        reveal(tokens_right);
        reveal(token_right);
        assert(gpu_ids_of(s1.devices()) =~= gpu_ids_of(s0.devices()));
        assert(joins_of(s1.devices()) =~= joins_of(s0.devices()));
    }
    assert(side_indices::indices_right(side_indices, s1)) by {
        reveal(side_indices::indices_right);
        assert(side_indices::device_ids(s1) =~= side_indices::device_ids(s0));
        assert(side_indices::host_ids(s1) =~= side_indices::host_ids(s0));
    }
}

/// A slice that fits a record still fits it as the logs grow.
proof fn lemma_slice_kept<B: Backend>(
    s: (Sides<B>, Sides<B>),
    graphs: NestedLists<RunGraph<B>>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    a: RunAt,
)
    requires
        grew(s.0, s.1),
        slice_fits(s.0.devices(), graphs, rec, a),
    ensures
        slice_fits(s.1.devices(), graphs, rec, a),
{
    lemma_grew_facts(s.0, s.1);
    reveal(same_handle);
    reveal(slice_fits);
    let (v0, v1) = (s.0.devices()[a.dev as int].view(), s.1.devices()[a.dev as int].view());
    assert(same_handle(v0, v1));
    graphs@[a.dev as int][a.graph as int].lemma_kept(v0, v1);
}

/// **`graphs_right` holds as the logs grow**: every handle keeps its captures and its live graphs.
pub proof fn lemma_graphs_kept<B: Backend, K: HostKernel<B>>(
    raw: DeploymentData,
    s: (Sides<B>, Sides<B>),
    graphs: NestedLists<RunGraph<B>>,
    runs: Seq<PlanRuns>,
    opened: OpenedPlans<K::Unit>,
)
    requires
        graphs_right::<B, K>(raw, s.0.devices(), graphs, runs, opened),
        grew(s.0, s.1),
    ensures
        graphs_right::<B, K>(raw, s.1.devices(), graphs, runs, opened),
{
    let (d0, d1) = (s.0.devices(), s.1.devices());
    reveal(graphs_right);
    lemma_grew_facts(s.0, s.1);
    assert(graphs_owned(graphs, d1)) by {
        reveal(graphs_owned);
        reveal(graphs_listed);
        reveal(same_handle);
        assert forall|d: int| 0 <= d < d1.len() implies graphs_listed(
            #[trigger] graphs@[d],
            d1[d].view(),
        ) by {
            assert(same_handle(d0[d].view(), d1[d].view()));
        }
    }
    assert forall|q: int|
        0 <= q < runs.len() && (#[trigger] runs[q]).slices@.len() > 0 implies slices_launch(
        d1,
        runs[q].events.events@,
        runs[q].slices@,
    ) by {
        let x = runs[q];
        assert(slices_launch(d0, x.events.events@, x.slices@));
        reveal(slices_launch);
        reveal(same_handle);
        assert forall|n: int, i: int|
            0 <= n < x.slices@.len() && x.slices@[n].lo <= i < x.slices@[n].hi implies d1[(
        #[trigger] x.slices@[n]).dev as int].view().device == DeviceId(
            owner_device_id((#[trigger] x.events.events@[i]).owner) as nat,
        ) by {
            assert(same_handle(
                d0[x.slices@[n].dev as int].view(),
                d1[x.slices@[n].dev as int].view(),
            ));
        }
    }
    assert(captures_live(d1)) by {
        reveal(captures_live);
        reveal(same_handle);
        assert forall|d: int, id: nat|
            0 <= d < d1.len() && #[trigger] d1[d].view().captured.contains_key(
                id,
            ) implies d1[d].view().graph_comms.contains_key(id) by {
            assert(same_handle(d0[d].view(), d1[d].view()));
            assert(d0[d].view().captured.contains_key(id));
        }
    }
    assert forall|q: int| 0 <= q < runs.len() implies plan_replays(
        raw,
        q,
        d1,
        graphs,
        #[trigger] runs[q],
    ) by {
        let x = runs[q];
        assert(plan_replays(raw, q, d0, graphs, x));
        reveal(plan_replays);
        assert forall|rec: (nat, InvocationFrame, Seq<EventWork>)|
            x.slices@.len() > 0 && #[trigger] runs_grouped(raw, q, d1, x, rec) implies (x.loose
            || slices_cover(rec.2, x.slices@)) && forall|n: int|
            0 <= n < x.slices@.len() ==> slice_fits(d1, graphs, rec, #[trigger] x.slices@[n]) by {
            assert(runs_grouped(raw, q, d0, x, rec)) by {
                reveal(runs_grouped);
                reveal(item_of);
                reveal(same_handle);
                assert forall|i: int| 0 <= i < rec.2.len() implies item_of(
                    raw,
                    q,
                    d0,
                    x.events.events@[i],
                    #[trigger] rec.2[i],
                ) by {
                    assert(item_of(raw, q, d1, x.events.events@[i], rec.2[i]));
                    if let LogOwner::Device(d) = rec.2[i].owner {
                        assert(same_handle(d0[d as int].view(), d1[d as int].view()));
                    }
                }
            }
            assert forall|n: int| 0 <= n < x.slices@.len() implies slice_fits(
                d1,
                graphs,
                rec,
                #[trigger] x.slices@[n],
            ) by {
                lemma_slice_kept(s, graphs, rec, x.slices@[n]);
            }
        }
    }
}

/// While graphs are being captured, every captured graph stays live.
pub(in crate::session::path) proof fn lemma_captures_live<B: Backend>(d0: Seq<B>, d1: Seq<B>)
    requires
        captures_live(d0) && d1.len() == d0.len(),
        forall|d: int|
            #![trigger d0[d]]
            #![trigger d1[d]]
            0 <= d < d0.len() ==> only_captured(d0[d].view(), d1[d].view()),
    ensures
        captures_live(d1),
{
    reveal(captures_live);
    assert forall|d: int, id: nat|
        0 <= d < d1.len() && #[trigger] d1[d].view().captured.contains_key(
            id,
        ) implies d1[d].view().graph_comms.contains_key(id) by {
        assert(only_captured(d0[d].view(), d1[d].view()));
        reveal(only_captured);
        if d0[d].view().captured.contains_key(id) {
            assert(d0[d].view().graph_comms.contains_key(id));
        }
    }
}

/// **A GPU without a graph on the path's list captured none**, so nothing in its log is a replay.
pub(crate) proof fn lemma_none_captured<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    e: int,
)
    requires
        path_state(p, d),
        0 <= e < p.sides.devices().len() && p.graphs@[e].len() == 0,
    ensures
        p.sides.devices()[e].view().captured == IMap::<nat, RecordedGraph>::empty(),
{
    let (gs, v) = (p.graphs@[e], p.sides.devices()[e].view());
    reveal(path_state);
    reveal(graphs_right);
    reveal(captures_live);
    assert(graphs_listed(gs, v)) by {
        reveal(graphs_owned);
    }
    assert forall|id: nat| !v.captured.contains_key(id) by {
        reveal(graphs_listed);
        if v.captured.contains_key(id) {
            assert(v.graph_comms.contains_key(id));
        }
    }
    assert(v.captured =~= IMap::<nat, RecordedGraph>::empty());
}

} // verus!
