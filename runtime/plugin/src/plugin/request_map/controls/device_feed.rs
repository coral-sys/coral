//! Controls of a rule with a feed edge: a step that took its token in on the device stands in no
//! input chain, and its token is an own step's output at every stage.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::DeviceFeedLink;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{chain_of, feed_parent, takes_input_token};

verus! {

/// Links with the feed edge 8.
spec fn device_feed_links() -> LinksV {
    LinksV {
        feed: Some(
            DeviceFeedLink {
                edge: EdgeId(8),
                join: GraphNodeId { base: 2, sub: 0 },
                from: lk().output,
            },
        ),
        ..lk()
    }
}

/// Steps 0 and 1 hold `a` and `z` at the input node. Step 1's parent on the chain edge is step 0,
/// and its parent on the feed edge too when `device`.
spec fn fed_pair(r: Run, a: Tensor, z: Tensor, device: bool) -> bool {
    let chain = IMap::empty().insert(EdgeId(0), StepId(0));
    &&& r.step_graph.steps == lone(
        seq![
            first(),
            (
                StageId(0),
                if device {
                    chain.insert(EdgeId(8), StepId(0))
                } else {
                    chain
                },
            ),
        ],
    ).steps
    &&& r.ingress == IMap::empty().insert(at(0), a).insert(at(1), z)
}

/// The two steps.
spec fn pair() -> Seq<StepId> {
    seq![StepId(0), StepId(1)]
}

/// Refused: step 1 took step 0's output in on the device, although its leaf holds the second row.
proof fn control_device_token_on_the_chain(
    r: Run,
    cx: CodecEnv,
    rows: Seq<TensorDataV>,
    a: Tensor,
    z: Tensor,
)
    requires
        fed_pair(r, a, z, true),
        rows.len() == 2 && rows[0].meaning(cx) == Some(a) && rows[1].meaning(cx) == Some(z),
    ensures
        !took_input_tokens(r, device_feed_links(), cx, pair(), rows),
{
    reveal(took_input_tokens);
    assert(r.step_graph.steps[1].parents[EdgeId(8)] == StepId(0));
    assert(pair()[1] == StepId(1));
    assert(takes_input_token(r, device_feed_links(), pair()[1]));
    assert(feed_parent(r.step_graph, device_feed_links(), StepId(1)) == Some(StepId(0)));
}

/// Accepted: the same run without the parent on the feed edge, under the same links.
proof fn control_host_token_is_the_row(
    r: Run,
    cx: CodecEnv,
    rows: Seq<TensorDataV>,
    a: Tensor,
    z: Tensor,
)
    requires
        fed_pair(r, a, z, false),
        rows.len() == 2 && rows[0].meaning(cx) == Some(a) && rows[1].meaning(cx) == Some(z),
    ensures
        took_input_tokens(r, device_feed_links(), cx, pair(), rows),
{
    reveal(took_input_tokens);
    assert(pair()[0] == StepId(0) && pair()[1] == StepId(1));
    assert(takes_input_token(r, device_feed_links(), StepId(0)) && takes_input_token(
        r,
        device_feed_links(),
        StepId(1),
    ));
}

/// Refused: a request's prompt shares step `s`, which took its token in on the device. No such run
/// meets the map.
proof fn control_prompt_shares_a_device_fed_step(w: Served, q: ReqId, s: StepId, p: StepId)
    requires
        w.m.contains_key(q),
        chain_of(w.r, device_feed_links(), w.m[q]).contains(s),
        feed_parent(w.r.step_graph, device_feed_links(), s) == Some(p),
    ensures
        !request_map_ok(w, device_feed_links()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    reveal(took_input_tokens);
    let c = chain_of(w.r, device_feed_links(), w.m[q]);
    let i = choose|i: int| 0 <= i < c.len() && c[i] == s;
    if request_map_ok(w, device_feed_links()) {
        assert(request_ok(w, device_feed_links(), w.m[q]));
        assert(takes_input_token(w.r, device_feed_links(), c[i]));
    }
}

/// Refused: an own step reads, over the feed edge, the output of a step the request does not own.
/// The step is of the one stage that [`device_feed_links`] has for the first output step and for
/// the later ones.
proof fn control_device_token_of_a_foreign_step(w: Served, q: ReqId, s: StepId, p: StepId)
    requires
        w.m.contains_key(q),
        w.m[q].own.contains(s),
        feed_parent(w.r.step_graph, device_feed_links(), s) == Some(p),
        w.r.step_graph.steps[s.0 as int].stage == device_feed_links().first_stage,
        !w.m[q].own.contains(p),
        !is_pad(optimized_graph(w.d), w.r.step_graph, p),
    ensures
        !reads_own(w, device_feed_links(), w.m[q].own, s),
        !request_map_ok(w, device_feed_links()),
{
    reveal(request_map_ok);
    reveal(request_ok);
    if request_map_ok(w, device_feed_links()) {
        assert(request_ok(w, device_feed_links(), w.m[q]));
    }
}

/// Accepted: the same step reading an own step's output, at that stage.
proof fn control_device_token_of_an_own_step(w: Served, own: ISet<StepId>, s: StepId, p: StepId)
    requires
        feed_parent(w.r.step_graph, device_feed_links(), s) == Some(p),
        w.r.step_graph.steps[s.0 as int].stage == device_feed_links().first_stage,
        own.contains(p),
    ensures
        reads_own(w, device_feed_links(), own, s),
{
}

/// Accepted: the first own step after a shared prefix has the last shared step as its parent on
/// `across`. At a stage that takes in a row it reads no output over that edge, so `reads_own` asks
/// nothing of it there.
proof fn control_own_step_follows_a_shared_one(w: Served, own: ISet<StepId>, s: StepId, p: StepId)
    requires
        parent(w.r.step_graph, s, device_feed_links().across) == Some(p),
        feed_parent(w.r.step_graph, device_feed_links(), s) is None,
        w.r.step_graph.steps[s.0 as int].stage == device_feed_links().first_stage,
        !own.contains(p),
    ensures
        reads_own(w, device_feed_links(), own, s),
{
}

} // verus!
