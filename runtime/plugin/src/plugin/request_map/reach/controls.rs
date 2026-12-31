//! Controls of `request_dependencies_and_leaves_valid`: runs where a premise the claim names is
//! false and a request reads another request's value, each beside an accepted twin that differs
//! only in the mistake.
//!
//! - A shared step's by-request leaf (a sampling setting) read through a window on an earlier step:
//!   the links refuse the graph (`local_ok` holds for no set), and the value read is not one the
//!   request may read. Twin: the window reads the shared step's token instead.
//! - A shared step that took its token in on the device: the closure fails on it, and the request
//!   map refuses it.
//! - The fed token (`fed_from_emitted`), fed by the host: another request's output, the request's
//!   own output of a step that is not the one before, and a token nobody emitted are refused, the
//!   last also when the rule may feed on the device; the request's own output of the step before is
//!   accepted, delivered or not. Two outputs of one step with different tokens both pass as the
//!   token fed, so `emitted_once` is a fact of its own; such a run does not hold it.
//! - The same, fed on the device: a feed parent that is not the step before, one of another
//!   request, and a leaf without a value are refused; the request's own step before is accepted,
//!   whatever the leaf holds.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use super::super::super::step_rule::Deliveries;
use coral_spec::serving::request::{ReqId, ReqSpec, Served};
use coral_spec::serving::links::{DeviceFeedLink, LeafDependence, LinksV};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::joins_in_order;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{no_lookback_reads, closed_over_request_local, reads_parent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::emitted_once;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    ancestor, depth, input_ids, instantiated, is_pad, looks_back, parent, window_steps,
};
use coral_spec::model::graph::{
    DepWindow, EdgeId, GraphNodeId, Input, StageId, StepGraph, StepId, ValueId,
};
use coral_spec::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use super::super::controls::lone;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{chain_of, input_value, load_step, local_ok, q_value, reads};

verus! {

/// Node `b` (sub 0).
spec fn nd(b: nat) -> GraphNodeId {
    GraphNodeId { base: b, sub: 0 }
}

/// A token rule's links, all on stage 0 and input edge 0; node 0 takes the token, node 1 is the
/// output, node 2 a sampling setting (by request, local); edge 3 is kept.
spec fn lk() -> LinksV {
    LinksV {
        across: EdgeId(0),
        within: EdgeId(0),
        kept: seq![EdgeId(3)],
        input_edge: EdgeId(0),
        input_node: nd(0),
        input_first: true,
        input_stage: StageId(0),
        first_stage: StageId(0),
        stage: StageId(0),
        fed: true,
        feed: None,
        output: nd(1),
        leaves: seq![(nd(2), LeafDependence::ByRequestLocal)],
        load_edge: EdgeId(7),
        load_stage: StageId(9),
        aux_input_kinds: Seq::empty(),
    }
}

// ---------------------------------------------------------------- A setting read through a window
/// Step 0 is another request's step, shared as the prefix of request 0; step 1 is request 0's own
/// step, after step 0 on the input edge and on edge 3.
spec fn shared_step_graph() -> StepGraph {
    lone(
        seq![
            (StageId(0), IMap::empty()),
            (StageId(0), IMap::empty().insert(EdgeId(0), StepId(0)).insert(EdgeId(3), StepId(0))),
        ],
    )
}

/// Request 0: its chain is steps 0 and 1, and only step 1 is its own.
spec fn shared_req(q: ReqSpec) -> bool {
    q.base == 1 && q.first_out == 1 && q.own == ISet::new(|s: StepId| s == StepId(1))
}

/// The run: node 1 at step 1 reads node `src` one step back on edge 3; no padding.
spec fn shared_run(w: Served, src: GraphNodeId) -> bool {
    &&& w.r.step_graph == shared_step_graph()
    &&& optimized_graph(w.d).padding.pad is None
    &&& optimized_graph(w.d).nodes.contains_key(nd(1))
    &&& optimized_graph(w.d).nodes[nd(1)].inputs == seq![
        Input {
            source: src,
            window: DepWindow { edge: EdgeId(3), lo: 1, hi: Some(2nat), pick: Pick::Each },
        },
    ]
    &&& optimized_graph(w.d).stages.contains_key(StageId(0)) && optimized_graph(w.d).stages[StageId(
        0,
    )].contains(nd(1))
    &&& w.m.contains_key(ReqId(0)) && shared_req(w.m[ReqId(0)])
}

/// Node 1 at step 1 reads node `src` at step 0, and request 0's chain holds step 0.
proof fn lemma_shared_read(w: Served, src: GraphNodeId)
    requires
        shared_run(w, src),
    ensures
        instantiated(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: StepId(1), node: nd(1) },
        ),
        input_ids(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: StepId(1), node: nd(1) },
        ).len() == 1,
        input_ids(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: StepId(1), node: nd(1) },
        )[0].len() == 1,
        input_ids(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: StepId(1), node: nd(1) },
        )[0][0] == (ValueId { step: StepId(0), node: src }),
        chain_of(w.r, lk(), w.m[ReqId(0)]).contains(StepId(0)),
        !w.m[ReqId(0)].own.contains(StepId(0)),
        !is_pad(optimized_graph(w.d), w.r.step_graph, StepId(0)),
        !load_step(w, lk(), StepId(0)),
{
    let d = w.r.step_graph;
    let win = DepWindow { edge: EdgeId(3), lo: 1, hi: Some(2nat), pick: Pick::Each };
    assert(d.steps[1].parents.contains_key(EdgeId(3)) && d.steps[1].parents[EdgeId(3)] == StepId(
        0,
    ));
    assert(d.steps[1].parents.contains_key(EdgeId(0)) && d.steps[1].parents[EdgeId(0)] == StepId(
        0,
    ));
    assert(parent(d, StepId(1), EdgeId(3)) == Some(StepId(0)));
    assert(parent(d, StepId(0), EdgeId(3)) is None);
    reveal_with_fuel(depth, 3);
    assert(depth(d, StepId(1), EdgeId(3)) == 1);
    reveal_with_fuel(ancestor, 2);
    reveal(window_steps);
    assert(window_steps(d, StepId(1), win) =~= seq![StepId(0)]);
    lemma_chain_first(d, EdgeId(0), StepId(0));
    lemma_chain_step(d, EdgeId(0), StepId(1), StepId(0));
    let c = chain_of(w.r, lk(), w.m[ReqId(0)]);
    assert(c == seq![StepId(0)].push(StepId(1)));
    assert(c[0] == StepId(0));
}

/// **Refused**: request 0's own step reads, through a window on edge 3, the setting of the shared
/// step 0, another request's. The links refuse the graph: no set is `local_ok`. And for any set
/// holding the settings, that value is not one request 0 may read.
proof fn control_setting_through_window(w: Served)
    requires
        shared_run(w, nd(2)),
    ensures
        forall|t: ISet<GraphNodeId>| !#[trigger] local_ok(optimized_graph(w.d), lk(), t),
        forall|t: ISet<GraphNodeId>| #[trigger]
            closed_over_request_local(optimized_graph(w.d), lk(), t) ==> !q_value(
                w,
                lk(),
                t,
                w.m[ReqId(0)],
                input_ids(
                    optimized_graph(w.d),
                    w.r.step_graph,
                    ValueId { step: StepId(1), node: nd(1) },
                )[0][0],
            ),
{
    lemma_shared_read(w, nd(2));
    reveal(coral_spec::serving::aux_inputs::aux_input_step);
    let g = optimized_graph(w.d);
    assert forall|t: ISet<GraphNodeId>| #[trigger]
        closed_over_request_local(g, lk(), t) implies t.contains(nd(2)) by {
        reveal(closed_over_request_local);
        assert(lk().leaves[0].1 is ByRequestLocal);
    }
    assert forall|t: ISet<GraphNodeId>| !#[trigger] local_ok(g, lk(), t) by {
        if local_ok(g, lk(), t) {
            assert(t.contains(nd(2)));
            reveal(no_lookback_reads);
            assert(looks_back(g.nodes[nd(1)].inputs[0]));
            assert(!reads_parent(g.nodes[nd(1)].inputs[0], lk()));
        }
    }
}

/// **Accepted twin**: the window reads the shared step's token (node 0) instead, and nothing reads
/// the setting. The set holding only the setting is `local_ok`, and the value read is one request 0
/// may read.
proof fn accepted_token_through_window(w: Served)
    requires
        shared_run(w, nd(0)),
        forall|m: GraphNodeId, i: int|
            #![trigger optimized_graph(w.d).nodes[m].inputs[i]]
            optimized_graph(w.d).nodes.contains_key(m) && 0 <= i < optimized_graph(
                w.d,
            ).nodes[m].inputs.len() ==> optimized_graph(w.d).nodes[m].inputs[i].source != nd(2),
    ensures
        local_ok(optimized_graph(w.d), lk(), ISet::new(|n: GraphNodeId| n == nd(2))),
        q_value(
            w,
            lk(),
            ISet::new(|n: GraphNodeId| n == nd(2)),
            w.m[ReqId(0)],
            input_ids(
                optimized_graph(w.d),
                w.r.step_graph,
                ValueId { step: StepId(1), node: nd(1) },
            )[0][0],
        ),
{
    lemma_shared_read(w, nd(0));
    let g = optimized_graph(w.d);
    let t = ISet::new(|n: GraphNodeId| n == nd(2));
    reveal(closed_over_request_local);
    reveal(no_lookback_reads);
    assert forall|k: int|
        0 <= k < lk().leaves.len() && (
        #[trigger] lk().leaves[k]).1 is ByRequestLocal implies t.contains(lk().leaves[k].0) by {
        assert(k == 0);
    }
}

// ---------------------------------------------------------------- A shared step fed on the device
/// **Refused**: step `s` stands in request `qid`'s input chain and is not its own, and took its
/// token in on the device from step `p`. The closure of `request_dependencies_and_leaves_valid`
/// does not hold of such a run: the request may read the joined token at `s`; that value reads the
/// output of `p`, which holds no auxiliary input of the request; and that output, which another
/// request's settings reach, is none the request may read. The request map refuses the run, since a
/// step of an input chain has no parent on the feed edge.
proof fn control_shared_step_reads_a_foreign_output(
    w: Served,
    l: LinksV,
    t: ISet<GraphNodeId>,
    qid: ReqId,
    s: StepId,
    p: StepId,
)
    requires
        w.m.contains_key(qid),
        l.feed is Some && l.feed->0.from == l.output && joins_in_order(
            optimized_graph(w.d).nodes[l.feed->0.join].inputs,
            l,
        ),
        instantiated(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: s, node: l.feed->0.join },
        ),
        t.contains(l.output) && !t.contains(l.feed->0.join),
        chain_of(w.r, l, w.m[qid]).contains(s) && !w.m[qid].own.contains(s),
        feed_parent(w.r.step_graph, l, s) == Some(p),
        !w.m[qid].own.contains(p) && !is_pad(optimized_graph(w.d), w.r.step_graph, p) && !load_step(
            w,
            l,
            p,
        ) && !holds_aux_input(w, l, w.m[qid].input, p),
    ensures
        q_value(w, l, t, w.m[qid], ValueId { step: s, node: l.feed->0.join }),
        reads(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: s, node: l.feed->0.join },
            ValueId { step: p, node: l.output },
        ),
        !q_value(w, l, t, w.m[qid], ValueId { step: p, node: l.output }),
        !request_map_ok(w, l),
{
    let f = l.feed->0;
    let g = optimized_graph(w.d);
    let v = ValueId { step: s, node: f.join };
    let win = DepWindow { edge: f.edge, lo: 1, hi: Some(2nat), pick: Pick::Each };
    assert(g.nodes[f.join].inputs[1].window == win);
    reveal_with_fuel(ancestor, 3);
    reveal_with_fuel(depth, 2);
    reveal(window_steps);
    assert(window_steps(w.r.step_graph, s, win) =~= seq![p]);
    reveal(reads);
    let ids = input_ids(g, w.r.step_graph, v);
    assert(ids[1] =~= seq![ValueId { step: p, node: l.output }]);
    assert(ids[1][0] == ValueId { step: p, node: l.output });
    if request_map_ok(w, l) {
        lemma_chain_unfed(w, l, qid, s);
    }
}

// ---------------------------------------------------------------- The fed token
/// The links `lk`, or, when `dev`, the same with a feed edge (edge 5): the rule may then feed a
/// step on the device.
spec fn device_feed_links(dev: bool) -> LinksV {
    LinksV {
        feed: if dev {
            Some(DeviceFeedLink { edge: EdgeId(5), join: nd(3), from: nd(1) })
        } else {
            None
        },
        ..lk()
    }
}

/// Steps 0, 1, 2, each after the one before on the input edge; step 2 also after step `up` on the
/// feed edge, if any.
spec fn line_step_graph(up: Option<StepId>) -> StepGraph {
    let two = IMap::<EdgeId, StepId>::empty().insert(EdgeId(0), StepId(1));
    lone(
        seq![
            (StageId(0), IMap::empty()),
            (StageId(0), IMap::empty().insert(EdgeId(0), StepId(0))),
            (
                StageId(0),
                match up {
                    Some(p) => two.insert(EdgeId(5), p),
                    None => two,
                },
            ),
        ],
    )
}

/// The token at step 2's input leaf.
spec fn fed_token(w: Served) -> Tensor {
    w.r.ingress[input_value(lk(), StepId(2))]
}

/// Emission `i` of the run is step `s`'s output `x`.
spec fn put_out(w: Served, i: int, s: nat, x: Tensor) -> bool {
    w.r.emitted[i].value == (ValueId { step: StepId(s), node: nd(1) }) && w.r.emitted[i].out == x
}

/// The engine put a token into step 2's leaf. Steps 0 and 2 are request 0's own, step 1 is request
/// `r1`'s. The run emitted `a` at step 0, then `b` at step 1, and nothing else. No delivery is
/// named: what the clients got plays no part.
spec fn fed_run(w: Served, up: Option<StepId>, r1: ReqId, a: Tensor, b: Tensor) -> bool {
    &&& w.r.step_graph == line_step_graph(up)
    &&& w.r.ingress.contains_key(input_value(lk(), StepId(2))) && w.r.engine_fed.contains(
        input_value(lk(), StepId(2)),
    )
    &&& w.m.contains_key(ReqId(0)) && w.m.contains_key(r1)
    &&& w.m[ReqId(0)].own.contains(StepId(0)) && w.m[ReqId(0)].own.contains(StepId(2))
    &&& w.m[ReqId(0)].own.contains(StepId(1)) == (r1 == ReqId(0)) && w.m[r1].own.contains(StepId(1))
    &&& w.r.emitted.len() == 2 && put_out(w, 0, 0, a) && put_out(w, 1, 1, b)
}

/// Step 2's parents: step 1 on the input edge, and `up` on the feed edge when the rule has one.
proof fn lemma_line_parents(up: Option<StepId>, dev: bool)
    requires
        up matches Some(p) ==> p.0 < 2,
    ensures
        parent(line_step_graph(up), StepId(2), EdgeId(0)) == Some(StepId(1)),
        feed_parent(line_step_graph(up), device_feed_links(dev), StepId(2)) == if dev {
            up
        } else {
            None
        },
{
    let d = line_step_graph(up);
    assert(d.steps[2].parents.contains_key(EdgeId(0)) && d.steps[2].parents[EdgeId(0)] == StepId(
        1,
    ));
    if up is Some {
        assert(d.steps[2].parents.contains_key(EdgeId(5)) && d.steps[2].parents[EdgeId(5)]
            == up->0);
    } else {
        assert(!d.steps[2].parents.contains_key(EdgeId(5)));
    }
}

/// A step without a feed parent took request 0's token exactly when the step before is request 0's
/// and put out the token, whether or not the rule has a feed edge.
proof fn lemma_host_cases(w: Served, dev: bool, r1: ReqId, a: Tensor, b: Tensor)
    requires
        fed_run(w, None, r1, a, b),
    ensures
        fed_from_emitted(w, device_feed_links(dev), ReqId(0), StepId(2)) == (r1 == ReqId(0) && b
            == fed_token(w)),
{
    lemma_line_parents(None, dev);
    reveal(emitted_for);
    assert(put_out(w, 0, 0, a) && put_out(w, 1, 1, b));
    if r1 == ReqId(0) && b == fed_token(w) {
        assert(w.r.emitted[1].value == (ValueId {
            step: StepId(1),
            node: device_feed_links(dev).output,
        }));
        assert(emitted_for(w, device_feed_links(dev), ReqId(0), StepId(1), fed_token(w)));
    }
}

/// **Refused** (control 1): the token at step 2 is an output of another request, whose step 1 is.
proof fn control_fed_other_request(w: Served, dev: bool, a: Tensor)
    requires
        fed_run(w, None, ReqId(1), a, fed_token(w)),
    ensures
        !fed_from_emitted(w, device_feed_links(dev), ReqId(0), StepId(2)),
{
    lemma_host_cases(w, dev, ReqId(1), a, fed_token(w));
}

/// **Refused** (control 2): the token at step 2 is request 0's own output, but of step 0, not of
/// step 2's parent.
proof fn control_fed_earlier_step(w: Served, dev: bool, b: Tensor)
    requires
        fed_run(w, None, ReqId(0), fed_token(w), b),
        b != fed_token(w),
    ensures
        !fed_from_emitted(w, device_feed_links(dev), ReqId(0), StepId(2)),
{
    lemma_host_cases(w, dev, ReqId(0), fed_token(w), b);
}

/// Steps 1 and 2 are request 0's, and step 1's output came back twice, as the token at step 2 and
/// as another one.
spec fn twice_run(w: Served, b: Tensor) -> bool {
    &&& w.r.step_graph == line_step_graph(None)
    &&& w.r.ingress.contains_key(input_value(lk(), StepId(2))) && w.r.engine_fed.contains(
        input_value(lk(), StepId(2)),
    )
    &&& w.m.contains_key(ReqId(0)) && w.m[ReqId(0)].own.contains(StepId(1)) && w.m[ReqId(
        0,
    )].own.contains(StepId(2))
    &&& w.r.emitted.len() == 2 && put_out(w, 0, 1, fed_token(w)) && put_out(w, 1, 1, b)
    &&& b != fed_token(w)
}

/// **Refused** (control 3): step 1 put out two tokens, one fed and the other sent.
/// `fed_from_emitted` alone takes it, since the token fed was put out; `emitted_once` refuses the
/// run.
proof fn control_two_tokens_of_one_step(w: Served, b: Tensor)
    requires
        twice_run(w, b),
    ensures
        fed_from_emitted(w, lk(), ReqId(0), StepId(2)) && emitted_for(
            w,
            lk(),
            ReqId(0),
            StepId(1),
            b,
        ),
        !emitted_once(w.r.emitted),
{
    lemma_line_parents(None, false);
    reveal(emitted_for);
    reveal(emitted_once);
    assert(put_out(w, 0, 1, fed_token(w)) && put_out(w, 1, 1, b));
    assert(w.r.emitted[0].value == w.r.emitted[1].value);
    assert(emitted_for(w, lk(), ReqId(0), StepId(1), fed_token(w)));
}

/// **Refused** (control 4): the rule has a feed edge and step 2 has no parent on it, so the host
/// fed it; its token is none that anybody put out. That the rule may feed on the device saves no
/// wrong host token.
proof fn control_wrong_host_token(w: Served, a: Tensor, b: Tensor)
    requires
        fed_run(w, None, ReqId(0), a, b),
        a != fed_token(w) && b != fed_token(w),
    ensures
        !fed_from_emitted(w, device_feed_links(true), ReqId(0), StepId(2)),
{
    lemma_host_cases(w, true, ReqId(0), a, b);
}

/// **Accepted** (control 5): the token at step 2 is request 0's output of step 1, back from the
/// devices and not yet delivered: no entry of the history `h` committed step 1.
proof fn accepted_before_delivery<S>(w: Served, dev: bool, h: Deliveries<S>, a: Tensor)
    requires
        fed_run(w, None, ReqId(0), a, fed_token(w)),
        forall|e: int| 0 <= e < h.len() ==> !(#[trigger] h[e]).commit.steps.contains(StepId(1)),
    ensures
        fed_from_emitted(w, device_feed_links(dev), ReqId(0), StepId(2)),
{
    lemma_host_cases(w, dev, ReqId(0), a, fed_token(w));
}

/// A step with a feed parent took request 0's token exactly when that parent is the step before and
/// request 0's.
proof fn lemma_device_cases(w: Served, up: StepId, r1: ReqId, a: Tensor, b: Tensor)
    requires
        fed_run(w, Some(up), r1, a, b),
        up.0 < 2,
    ensures
        fed_from_emitted(w, device_feed_links(true), ReqId(0), StepId(2)) == (up == StepId(1) && r1
            == ReqId(0)),
{
    lemma_line_parents(Some(up), true);
}

/// **Refused**: step 2 took its token in on the device from step 0, request 0's own, and not from
/// the step before.
proof fn control_device_earlier_step(w: Served, a: Tensor, b: Tensor)
    requires
        fed_run(w, Some(StepId(0)), ReqId(0), a, b),
    ensures
        !fed_from_emitted(w, device_feed_links(true), ReqId(0), StepId(2)),
{
    lemma_device_cases(w, StepId(0), ReqId(0), a, b);
}

/// **Refused**: step 2 took its token in on the device from step 1, which is another request's.
proof fn control_device_other_request(w: Served, a: Tensor, b: Tensor)
    requires
        fed_run(w, Some(StepId(1)), ReqId(1), a, b),
    ensures
        !fed_from_emitted(w, device_feed_links(true), ReqId(0), StepId(2)),
{
    lemma_device_cases(w, StepId(1), ReqId(1), a, b);
}

/// **Accepted twin**: from step 1, request 0's own, whatever token the leaf holds.
proof fn accepted_device_step_before(w: Served, a: Tensor, b: Tensor)
    requires
        fed_run(w, Some(StepId(1)), ReqId(0), a, b),
    ensures
        fed_from_emitted(w, device_feed_links(true), ReqId(0), StepId(2)),
{
    lemma_device_cases(w, StepId(1), ReqId(0), a, b);
}

/// **Refused**: an own step off the chain has a feed parent and no value at its input leaf.
/// `fed_from_emitted` refuses such a step although it takes in no row, so the missing value is not
/// passed over.
proof fn control_missing_leaf(w: Served, l: LinksV, q: ReqId, s: StepId)
    requires
        w.m.contains_key(q) && w.m[q].own.contains(s) && !chain_of(w.r, l, w.m[q]).contains(s),
        feed_parent(w.r.step_graph, l, s) is Some,
        !w.r.ingress.contains_key(input_value(l, s)),
    ensures
        !fed_from_emitted(w, l, q, s),
{
}

} // verus!
