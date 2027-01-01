//! **The claim over the run as it is read: its clauses, and controls of them.** A step may take its
//! token on the GPU, over the feed edge. Once the host has read that token, the claim sees the run
//! without that edge and with the token in the step's leaf (`seen_run`). So the claim says apart,
//! of the run as it was, what went over the edge: a token of the step before it, of the same
//! request (`fed_by_own_steps`), and nothing else (`feed_edge_apart`,
//! `feed_edge_carries_token_alone`). No theorem reads the controls.
//!
//! Refused, each a server that lies:
//! - `control_neighbours_step`: a step is fed from another client's step whose token is by chance
//!   the same.
//! - `control_neighbours_step_as_parent`: the same, with that step written as the parent on the
//!   input edge.
//! - `control_neighbours_step_without_a_feed`: the same at a request whose rule has no feed edge.
//! - `control_two_steps_back`: a step is fed from an earlier step of its own request that is not
//!   the one before it.
//! - `control_hidden_step_before_the_prompt`: the feed edge is the input edge, and a step that
//!   nobody asked for stands before the prompt.
//! - `control_scores_over_the_feed_edge`: a node reads something else than the token over the
//!   feed edge.
//! - `control_two_places`: two rules that feed do it over two edges; and
//!   `control_two_places_in_one_answer`, by the sentence about one client alone.
//! - `control_page_of_another_token`: a client gets a page whose token is not the one that it
//!   sent.
//!
//! Taken, and refused by the claim over the run as it was:
//! - `control_honest_page_of_an_answer`: a page of an answer whose tokens the host has read.
//! - `control_later_run_feeds_itself`: a request that was set aside, whose later run takes a
//!   token that the client has from its own output on the GPU.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::{
    lemma_fed_word, lemma_read_is_out, lemma_seen_leaf, lemma_seen_parent, lemma_word_feed,
    lemma_word_out,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{one_feed};
#[cfg(verus_keep_ghost)]
use crate::serving::seen_rule::seen_of;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Emission;
use coral_spec::execution::run::Run;
use coral_spec::execution::session::{ClaimRule, PinnedStartup, SessionTrace};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    DepWindow, Input, StageId, Step, ancestor, depth, input_ids, instantiated, looks_back, parent,
    window_steps,
};
use coral_spec::model::graph::{EdgeId, GraphNodeId, OperatorGraph, StepGraph, StepId, ValueId};
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::DeviceFeedLink;
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    edge_chain, feed_parent, follows, input_value, keeps_parents, read_path, reads,
    takes_input_token, took_input_tokens,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqSpec;
use coral_spec::serving::request::{ReqId, Served};
use coral_spec::serving::seen::TokenSources;
use coral_spec::serving::session::ItemV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::all_runs::{all_answered_by_any, answered_by_any};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::{
    WordFeed, fed_by, feed_edge_apart, feed_edge_carries_token_alone, is_feed, read_of,
    reads_token_of, word_at, word_read,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    chain_ok, every_word, fed_by_own_step_before, feeds_rule, one_word_place, word_place, gave,
    goes_on, output_chain_valid_from, put_out_unread, token_came_from_host, tokens_from_own_steps,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What it says of a shared page
/// **A step that two clients share was computed on the token that the first one was given.**
/// `first`: the first client's request, the steps of its answer and their outputs. `second`: the
/// steps of the second one's prompt and their tokens. Step `at.1` of that answer stands at place
/// `at.0` of that prompt. In whatever run the claim is asked of, the second client's token there is
/// the first client's output before it.
pub proof fn theorem_shared_step_on_the_token_given(
    z: Served,
    l: LinksV,
    valid: ISet<TensorDataV>,
    first: (ReqId, Seq<StepId>, Seq<TensorDataV>),
    second: (Seq<StepId>, Seq<TensorDataV>),
    at: (int, int),
)
    requires
        chain_ok(z, l, valid, first.0, first.1, first.2) && l.fed,
        took_input_tokens(z.r, l, z.sem.codecs, second.0, second.1),
        0 < at.1 < first.1.len() && 0 <= at.0 < second.0.len() && second.0[at.0] == first.1[at.1],
    ensures
        second.1[at.0].meaning(z.sem.codecs) is Some,
        second.1[at.0].meaning(z.sem.codecs) == first.2[at.1 - 1].meaning(z.sem.codecs),
{
    reveal(chain_ok);
    reveal(took_input_tokens);
    assert(goes_on(z, l, first.1[at.1], first.1[at.1 - 1], first.2[at.1 - 1]));
    assert(takes_input_token(z.r, l, second.0[at.0]));
}

// ---------------------------------------------------------------- One step of the run as it is
// read
/// Where the rule at `l` takes a token.
spec fn place(w: Served, l: LinksV) -> TokenSources {
    word_at(w.d, l, every_word())
}

/// Step `s` took its token on the GPU from step `p`, and the host has read it, as output `k`: the
/// run as it is read has it in the step's leaf, and all other edges are as they were.
proof fn lemma_fed_and_read(w: Served, l: LinksV, s: StepId, p: StepId, k: int)
    requires
        l.feed is Some && feed_parent(w.r.step_graph, l, s) == Some(p),
        0 <= k < w.r.emitted.len() && w.r.emitted[k].value == (ValueId {
            step: p,
            node: l.feed->0.from,
        }),
        forall|j: int|
            0 <= j < w.r.emitted.len() && (#[trigger] w.r.emitted[j]).value == w.r.emitted[k].value
                ==> w.r.emitted[j].out == w.r.emitted[k].out,
    ensures
        feed_parent(seen_of(w, place(w, l)).r.step_graph, l, s) is None,
        w.r.ingress.contains_key(input_value(l, s)) ==> takes_input_token(
            seen_of(w, place(w, l)).r,
            l,
            s,
        ) && seen_of(w, place(w, l)).r.ingress[input_value(l, s)] == w.r.emitted[k].out,
        forall|e: EdgeId|
            e != l.feed->0.edge ==> #[trigger] parent(seen_of(w, place(w, l)).r.step_graph, s, e)
                == parent(w.r.step_graph, s, e),
{
    let (r, a, rd) = (w.r, place(w, l), w.r.emitted);
    let v = ValueId { step: p, node: l.feed->0.from };
    lemma_one_place(w, l);
    assert(fed_by(r.step_graph, a, s, 0) == Some(v));
    assert(read_of(rd, a, v, k));
    lemma_read_is_out(rd, a, v, k);
    assert(one_feed(r.step_graph, a)) by {
        reveal(one_feed);
    }
    lemma_fed_word(r, a, rd, s, 0);
    let j = lemma_word_out(rd, a, v);
    assert(rd[j].value == rd[k].value);
    lemma_seen_leaf(r, a, rd, input_value(l, s));
    lemma_seen_parent(r, a, rd, s, l.feed->0.edge);
    assert forall|e: EdgeId| e != l.feed->0.edge implies #[trigger] parent(
        seen_of(w, a).r.step_graph,
        s,
        e,
    ) == parent(r.step_graph, s, e) by {
        lemma_seen_parent(r, a, rd, s, e);
    }
}

/// The rule's one feed.
proof fn lemma_one_place(w: Served, l: LinksV)
    requires
        l.feed is Some,
    ensures
        place(w, l).feeds == seq![WordFeed { edge: l.feed->0.edge, output: l.feed->0.from }],
        place(w, l).leaf == l.input_node,
        forall|e: EdgeId| #[trigger] is_feed(place(w, l), e) <==> e == l.feed->0.edge,
{
    reveal(is_feed);
    let a = place(w, l);
    assert(a.feeds[0].edge == l.feed->0.edge);
}

/// A step that took no token on the GPU is as it was.
proof fn lemma_not_fed(w: Served, l: LinksV, s: StepId)
    requires
        l.feed is Some && feed_parent(w.r.step_graph, l, s) is None,
    ensures
        forall|e: EdgeId| #[trigger]
            parent(seen_of(w, place(w, l)).r.step_graph, s, e) == parent(w.r.step_graph, s, e),
        takes_input_token(seen_of(w, place(w, l)).r, l, s) == takes_input_token(w.r, l, s),
        takes_input_token(w.r, l, s) ==> seen_of(w, place(w, l)).r.ingress[input_value(l, s)]
            == w.r.ingress[input_value(l, s)],
{
    let (r, a, rd) = (w.r, place(w, l), w.r.emitted);
    lemma_one_place(w, l);
    if word_read(r, a, rd, s) is Some {
        let i = lemma_word_feed(r, a, rd, s);
        assert(i == 0 && fed_by(r.step_graph, a, s, 0) is Some);
    }
    lemma_seen_leaf(r, a, rd, input_value(l, s));
    assert forall|e: EdgeId| #[trigger]
        parent(seen_of(w, a).r.step_graph, s, e) == parent(r.step_graph, s, e) by {
        lemma_seen_parent(r, a, rd, s, e);
    }
}

// ---------------------------------------------------------------- A small server
/// The input leaf, the output, the node that joins the two, and the scores.
spec fn leaf() -> GraphNodeId {
    GraphNodeId { base: 1, sub: 0 }
}

spec fn output() -> GraphNodeId {
    GraphNodeId { base: 2, sub: 0 }
}

spec fn join() -> GraphNodeId {
    GraphNodeId { base: 3, sub: 0 }
}

spec fn scores() -> GraphNodeId {
    GraphNodeId { base: 4, sub: 0 }
}

/// The edge that steps follow one another on, the feed edge, and the load edge.
spec fn chain_edge() -> EdgeId {
    EdgeId(0)
}

spec fn feed_edge() -> EdgeId {
    EdgeId(8)
}

spec fn load_edge() -> EdgeId {
    EdgeId(9)
}

/// A rule whose steps follow one another on `e`, with a feed edge or without one.
spec fn links_on(e: EdgeId, feeds: bool) -> LinksV {
    LinksV {
        across: e,
        within: e,
        kept: Seq::empty(),
        input_edge: e,
        input_node: leaf(),
        input_first: true,
        input_stage: StageId(1),
        first_stage: StageId(1),
        stage: StageId(1),
        fed: true,
        feed: if feeds {
            Some(DeviceFeedLink { edge: feed_edge(), join: join(), from: output() })
        } else {
            None
        },
        output: output(),
        leaves: Seq::empty(),
        load_edge: load_edge(),
        load_stage: StageId(0),
        aux_input_kinds: Seq::empty(),
    }
}

/// The rule of the small server.
spec fn fed_rule() -> LinksV {
    links_on(chain_edge(), true)
}

/// Step `i`, with the parents `on` beside the load step.
spec fn step(i: nat, on: IMap<EdgeId, StepId>) -> Step {
    Step { stage: StageId(1), parents: on.insert(load_edge(), StepId(0)), last: StepId(i) }
}

/// The load step.
spec fn load() -> Step {
    Step { stage: StageId(0), parents: IMap::empty(), last: StepId(0) }
}

/// A step after step `p`, which the host feeds.
spec fn after(p: nat) -> IMap<EdgeId, StepId> {
    IMap::empty().insert(chain_edge(), StepId(p))
}

/// A step after step `p`, which the GPU feeds from step `f`.
spec fn after_fed(p: nat, f: nat) -> IMap<EdgeId, StepId> {
    after(p).insert(feed_edge(), StepId(f))
}

/// Output `k` of the run is token `x` of step `s`.
spec fn put_out(r: Run, k: int, s: nat, x: Tensor) -> bool {
    0 <= k < r.emitted.len() && r.emitted[k].value == (ValueId { step: StepId(s), node: output() })
        && r.emitted[k].out == x
}

/// The leaf of step `s` holds `x`.
spec fn in_leaf(r: Run, s: nat, x: Tensor) -> bool {
    let v = ValueId { step: StepId(s), node: leaf() };
    r.ingress.contains_key(v) && r.ingress[v] == x
}

/// The tokens of a text, what each means, and what a leaf holds that the GPU fed.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "proofs: plain cargo erases what reads it"))]
ghost struct Text {
    a: TensorDataV,
    b: TensorDataV,
    c: TensorDataV,
    x: Tensor,
    y: Tensor,
    z: Tensor,
    blank: Tensor,
}

spec fn text_means(cx: CodecEnv, t: Text) -> bool {
    t.a.meaning(cx) == Some(t.x) && t.b.meaning(cx) == Some(t.y) && t.c.meaning(cx) == Some(t.z)
}

/// The rules of the server: request 1 and request 2 name rule 0.
spec fn one_rule(rules: IMap<int, ClaimRule>, w: Served, l: LinksV) -> bool {
    &&& rules.contains_key(0) && rules[0].links == l
    &&& w.m.contains_key(ReqId(1)) && w.m[ReqId(1)].input.rule.0 == 0
}

/// Request `q` alone owns step `s`.
spec fn owned_by(w: Served, s: nat, q: u64) -> bool {
    w.m.contains_key(ReqId(q)) && forall|x: ReqId| #[trigger]
        w.m.contains_key(x) ==> (w.m[x].own.contains(StepId(s)) <==> x == ReqId(q))
}

/// The seen run has the steps and outputs of the run.
proof fn lemma_seen_same(w: Served, l: LinksV)
    ensures
        ({
            let z = seen_of(w, place(w, l));
            &&& z.d == w.d && z.sem == w.sem && z.m == w.m
            &&& z.r.emitted == w.r.emitted && z.r.engine_fed == w.r.engine_fed
            &&& z.r.step_graph.steps.len() == w.r.step_graph.steps.len()
            &&& z.r.step_graph.group == w.r.step_graph.group
            &&& forall|i: int|
                0 <= i < w.r.step_graph.steps.len() ==> (#[trigger] z.r.step_graph.steps[i]).stage
                    == w.r.step_graph.steps[i].stage
        }),
{
}

/// The chain on edge `e` of three steps that follow one another, and of two.
proof fn lemma_short_chain(d: StepGraph, e: EdgeId, c: Seq<StepId>)
    requires
        1 <= c.len() <= 3,
        parent(d, c[0], e) is None,
        forall|i: int| 0 < i < c.len() ==> parent(d, #[trigger] c[i], e) == Some(c[i - 1]),
    ensures
        edge_chain(d, e, c.last()) == c,
{
    reveal(edge_chain);
    reveal_with_fuel(ancestor, 4);
    reveal_with_fuel(depth, 4);
    let w = DepWindow { edge: e, lo: 0, hi: None, pick: Pick::Each };
    if c.len() > 1 {
        assert(parent(d, c[1], e) == Some(c[0]));
    }
    if c.len() > 2 {
        assert(parent(d, c[2], e) == Some(c[1]));
    }
    assert(depth(d, c.last(), e) == c.len() - 1);
    assert(window_steps(d, c.last(), w) =~= c);
}

/// What a node reads one step back over `e`: the parent there, if there is one.
proof fn lemma_one_step_back(d: StepGraph, s: StepId, e: EdgeId)
    ensures
        window_steps(d, s, DepWindow { edge: e, lo: 1, hi: Some(2), pick: Pick::Each })
            == match parent(d, s, e) {
            Some(p) => seq![p],
            None => Seq::empty(),
        },
{
    reveal_with_fuel(ancestor, 2);
    reveal_with_fuel(depth, 2);
    let w = DepWindow { edge: e, lo: 1, hi: Some(2), pick: Pick::Each };
    assert(window_steps(d, s, w) =~= match parent(d, s, e) {
        Some(p) => seq![p],
        None => Seq::empty(),
    });
}

// ---------------------------------------------------------------- Taken now, and refused before
/// Request 1 sent `a`: step 1 gave `b`, and step 2 took it on the GPU and gave `c`. Request 2 sent
/// `a b c`: it was given the page with steps 1 and 2, and its own step 3 took `c` from the host.
spec fn page_of_an_answer(w: Served, t: Text) -> bool {
    &&& w.r.step_graph.steps == seq![
        load(),
        step(1, IMap::empty()),
        step(2, after_fed(1, 1)),
        step(3, after(2)),
    ]
    &&& in_leaf(w.r, 1, t.x) && in_leaf(w.r, 2, t.blank) && in_leaf(w.r, 3, t.z)
    &&& w.r.engine_fed.contains(ValueId { step: StepId(2), node: leaf() })
    &&& w.r.emitted.len() == 2 && put_out(w.r, 0, 1, t.y) && put_out(w.r, 1, 2, t.z)
    &&& owned_by(w, 1, 1) && owned_by(w, 2, 1) && owned_by(w, 3, 2)
    &&& w.m[ReqId(1)].first_out == 1 && w.m[ReqId(2)].first_out == 3
}

/// **The honest server**: request 2's prompt stands on the page of request 1's answer. The run as
/// it was refuses it, for step 2 took its token on the GPU; the run as it is read takes it, and the
/// answer of request 1 stands as before.
proof fn control_honest_page_of_an_answer(
    w: Served,
    rules: IMap<int, ClaimRule>,
    valid: ISet<TensorDataV>,
    t: Text,
)
    requires
        page_of_an_answer(w, t) && text_means(w.sem.codecs, t) && one_rule(rules, w, fed_rule()),
        valid.contains(t.b) && valid.contains(t.c),
    ensures
        ({
            let (l, a, cx) = (fed_rule(), place(w, fed_rule()), w.sem.codecs);
            let (z, page) = (seen_of(w, a), seq![StepId(1), StepId(2), StepId(3)]);
            let prompt = seq![t.a, t.b, t.c];
            &&& edge_chain(w.r.step_graph, l.input_edge, StepId(3)) == page && edge_chain(
                z.r.step_graph,
                l.input_edge,
                StepId(3),
            ) == page
            &&& !took_input_tokens(w.r, l, cx, page, prompt)
            &&& took_input_tokens(z.r, l, cx, page, prompt)
            &&& tokens_from_own_steps(rules, w, a)
            &&& chain_ok(z, l, valid, ReqId(1), seq![StepId(1), StepId(2)], seq![t.b, t.c])
        }),
{
    let (l, a, cx) = (fed_rule(), place(w, fed_rule()), w.sem.codecs);
    let (z, page) = (seen_of(w, a), seq![StepId(1), StepId(2), StepId(3)]);
    let prompt = seq![t.a, t.b, t.c];
    lemma_one_place(w, l);
    lemma_seen_same(w, l);
    lemma_not_fed(w, l, StepId(1));
    lemma_fed_and_read(w, l, StepId(2), StepId(1), 0);
    lemma_not_fed(w, l, StepId(3));
    lemma_short_chain(w.r.step_graph, chain_edge(), page);
    lemma_short_chain(z.r.step_graph, chain_edge(), page);
    assert(took_input_tokens(z.r, l, cx, page, prompt)) by {
        reveal(took_input_tokens);
    }
    assert(!took_input_tokens(w.r, l, cx, page, prompt)) by {
        reveal(took_input_tokens);
        if took_input_tokens(w.r, l, cx, page, prompt) {
            assert(takes_input_token(w.r, l, page[1]));
            assert(feed_parent(w.r.step_graph, l, page[1]) == Some(StepId(1)));
        }
    }
    assert(tokens_from_own_steps(rules, w, a)) by {
        reveal(tokens_from_own_steps);
        reveal(fed_by_own_step_before);
        assert(w.m.contains_key(ReqId(1)));
        assert forall|s: StepId, i: int|
            0 <= i < a.feeds.len() && (#[trigger] fed_by(
                w.r.step_graph,
                a,
                s,
                i,
            )) is Some implies fed_by_own_step_before(
            rules,
            w,
            s,
            fed_by(w.r.step_graph, a, s, i)->0.step,
        ) by {
            assert(s == StepId(2));
        }
    }
    let (c, outs) = (seq![StepId(1), StepId(2)], seq![t.b, t.c]);
    lemma_gave(z, l, 0, 1, t.b, t.y);
    lemma_gave(z, l, 1, 2, t.c, t.z);
    assert(keeps_parents(z.r.step_graph, StepId(2), StepId(1), l.kept)) by {
        reveal(keeps_parents);
    }
    assert(goes_on(z, l, c[1], c[0], outs[0]));
    reveal(chain_ok);
}

/// Output `k` is what step `s` gave.
proof fn lemma_gave(w: Served, l: LinksV, k: int, s: nat, out: TensorDataV, x: Tensor)
    requires
        put_out(w.r, k, s, x) && out.meaning(w.sem.codecs) == Some(x) && l.output == output(),
    ensures
        gave(w, l, StepId(s), out),
{
    reveal(gave);
}

/// A request was set aside after output `b` and runs again as request 1: step 1 gave `b` once more,
/// and step 2 took that on the GPU and gave `c`.
spec fn later_run_fed_by_itself(w: Served, t: Text) -> bool {
    &&& w.r.step_graph.steps == seq![load(), step(1, IMap::empty()), step(2, after_fed(1, 1))]
    &&& in_leaf(w.r, 1, t.x) && in_leaf(w.r, 2, t.blank)
    &&& w.r.engine_fed.contains(ValueId { step: StepId(2), node: leaf() })
    &&& w.r.emitted.len() == 2 && put_out(w.r, 0, 1, t.y) && put_out(w.r, 1, 2, t.z)
    &&& owned_by(w, 1, 1) && owned_by(w, 2, 1) && w.m[ReqId(1)].first_out == 1
}

/// No node reads the output but over the feed edge, one step back.
spec fn output_read_by_feed_alone(g: OperatorGraph) -> bool {
    forall|n: GraphNodeId, j: int|
        #![trigger g.nodes[n].inputs[j]]
        g.nodes.contains_key(n) && 0 <= j < g.nodes[n].inputs.len() && g.nodes[n].inputs[j].source
            == output() ==> g.nodes[n].inputs[j].window == (DepWindow {
            edge: feed_edge(),
            lo: 1,
            hi: Some(2),
            pick: Pick::Each,
        })
}

/// **What the claim gave up for a later run.** A request that was set aside goes on from the token
/// `b` that its client has. The run as it was asked that the host feed that token; the run as it is
/// read takes also a step that had it from this run's own output, if the host read that output and
/// it is the same token.
proof fn control_later_run_feeds_itself(w: Served, valid: ISet<TensorDataV>, t: Text)
    requires
        later_run_fed_by_itself(w, t) && text_means(w.sem.codecs, t),
        valid.contains(t.b) && valid.contains(t.c),
        output_read_by_feed_alone(optimized_graph(w.d)),
    ensures
        ({
            let (l, z) = (fed_rule(), seen_of(w, place(w, fed_rule())));
            let (c, outs) = (seq![StepId(1), StepId(2)], seq![t.b, t.c]);
            &&& !output_chain_valid_from(w, l, valid, ReqId(1), c, outs, 1)
            &&& output_chain_valid_from(z, l, valid, ReqId(1), c, outs, 1)
        }),
{
    let (l, z, g) = (fed_rule(), seen_of(w, place(w, fed_rule())), optimized_graph(w.d));
    let (c, outs) = (seq![StepId(1), StepId(2)], seq![t.b, t.c]);
    lemma_seen_same(w, l);
    lemma_not_fed(w, l, StepId(1));
    lemma_fed_and_read(w, l, StepId(2), StepId(1), 0);
    lemma_gave(z, l, 1, 2, t.c, t.z);
    assert(keeps_parents(z.r.step_graph, StepId(2), StepId(1), l.kept)) by {
        reveal(keeps_parents);
    }
    assert(goes_on(z, l, c[1], c[0], outs[0]));
    assert(token_came_from_host(z, l, c[1]) && !token_came_from_host(w, l, c[1]));
    assert(put_out_unread(z, l, c, 1)) by {
        reveal(put_out_unread);
        assert forall|p: Seq<ValueId>, m: int, i: int, j: int|
            #![trigger read_path(optimized_graph(z.d), z.r.step_graph, p), p[m], c[i], c[j]]
            read_path(optimized_graph(z.d), z.r.step_graph, p) && 0 <= m < p.len() && 0 <= j < 1
                <= i < c.len() && p[0] == (ValueId { step: c[i], node: l.output }) implies p[m] != (
        ValueId { step: c[j], node: l.output }) by {
            if m > 0 && p[m].node == output() {
                reveal(read_path);
                assert(reads(g, z.r.step_graph, p[m - 1], p[m - 1 + 1]));
                lemma_output_not_read(z, p[m - 1], p[m]);
            }
        }
    }
    reveal(output_chain_valid_from);
}

/// Where no step has a parent on the feed edge, nothing reads an output.
proof fn lemma_output_not_read(z: Served, v: ValueId, u: ValueId)
    requires
        output_read_by_feed_alone(optimized_graph(z.d)),
        forall|s: StepId| #[trigger] parent(z.r.step_graph, s, feed_edge()) is None,
        reads(optimized_graph(z.d), z.r.step_graph, v, u),
    ensures
        u.node != output(),
{
    reveal(reads);
    let (g, d) = (optimized_graph(z.d), z.r.step_graph);
    let (i, j) = choose|i: int, j: int|
        0 <= i < input_ids(g, d, v).len() && 0 <= j < input_ids(g, d, v)[i].len()
            && #[trigger] input_ids(g, d, v)[i][j] == u;
    let inp = g.nodes[v.node].inputs[i];
    assert(u.node == inp.source);
    if u.node == output() {
        lemma_one_step_back(d, v.step, feed_edge());
        assert(parent(d, v.step, feed_edge()) is None);
    }
}

// ---------------------------------------------------------------- Refused: whose token it was
/// Request 2's step 1 gave token `b`, and so did request 1's step 2, the first of its answer.
/// Request 1's step 3 stands after step `p` and took its token on the GPU from step 1.
spec fn fed_by_the_neighbour(w: Served, t: Text, p: nat) -> bool {
    &&& w.r.step_graph.steps == seq![
        load(),
        step(1, IMap::empty()),
        step(2, IMap::empty()),
        step(3, after_fed(p, 1)),
    ]
    &&& in_leaf(w.r, 3, t.blank) && w.r.engine_fed.contains(
        ValueId { step: StepId(3), node: leaf() },
    )
    &&& w.r.emitted.len() == 3 && put_out(w.r, 0, 1, t.y) && put_out(w.r, 1, 2, t.y) && put_out(
        w.r,
        2,
        3,
        t.z,
    )
    &&& owned_by(w, 1, 2) && owned_by(w, 2, 1) && owned_by(w, 3, 1)
    &&& w.m[ReqId(1)].first_out == 2
}

/// The first correction as it was drafted: a step that took its token on the GPU took it from its
/// parent on the input edge. It names no owner, and speaks of one rule.
spec fn fed_by_the_input_parent(r: Run, l: LinksV) -> bool {
    forall|s: StepId|
        (#[trigger] feed_parent(r.step_graph, l, s)) is Some ==> parent(
            r.step_graph,
            s,
            l.input_edge,
        ) == feed_parent(r.step_graph, l, s)
}

/// No request owns step 1 and step 3, so nobody's step before fed step 3.
proof fn lemma_fed_by_nobodys(
    w: Served,
    rules: IMap<int, ClaimRule>,
    a: TokenSources,
    s: StepId,
    p: StepId,
)
    requires
        a.feeds.len() == 1 && a.feeds[0].edge == feed_edge(),
        parent(w.r.step_graph, s, feed_edge()) == Some(p),
        !fed_by_own_step_before(rules, w, s, p),
    ensures
        !tokens_from_own_steps(rules, w, a),
{
    reveal(tokens_from_own_steps);
    reveal(fed_by_own_step_before);
    assert(fed_by(w.r.step_graph, a, s, 0) is Some);
}

/// Refused: **request 1's step is fed from request 2's, whose token is by chance the same.** The
/// chain of the answer holds in the run as it is read, where the edge is gone and the leaf holds
/// the token. In the run as it was it does not. What refuses it now is that no request owns both
/// steps.
proof fn control_neighbours_step(
    w: Served,
    rules: IMap<int, ClaimRule>,
    valid: ISet<TensorDataV>,
    t: Text,
)
    requires
        fed_by_the_neighbour(w, t, 2) && text_means(w.sem.codecs, t),
        one_rule(rules, w, fed_rule()) && valid.contains(t.b) && valid.contains(t.c),
    ensures
        ({
            let (l, a) = (fed_rule(), place(w, fed_rule()));
            let (c, outs) = (seq![StepId(2), StepId(3)], seq![t.b, t.c]);
            &&& !chain_ok(w, l, valid, ReqId(1), c, outs)
            &&& chain_ok(seen_of(w, a), l, valid, ReqId(1), c, outs)
            &&& !tokens_from_own_steps(rules, w, a)
        }),
{
    reveal(fed_by_own_step_before);
    let (l, a) = (fed_rule(), place(w, fed_rule()));
    let (z, c, outs) = (seen_of(w, a), seq![StepId(2), StepId(3)], seq![t.b, t.c]);
    lemma_one_place(w, l);
    lemma_seen_same(w, l);
    lemma_not_fed(w, l, StepId(2));
    lemma_fed_and_read(w, l, StepId(3), StepId(1), 0);
    lemma_gave(z, l, 1, 2, t.b, t.y);
    lemma_gave(z, l, 2, 3, t.c, t.z);
    assert(keeps_parents(z.r.step_graph, StepId(3), StepId(2), l.kept)) by {
        reveal(keeps_parents);
    }
    assert(goes_on(z, l, c[1], c[0], outs[0]));
    assert(!goes_on(w, l, c[1], c[0], outs[0]));
    reveal(chain_ok);
    lemma_fed_by_nobodys(w, rules, a, StepId(3), StepId(1));
}

/// Refused: **the same, with request 2's step written as the parent on the input edge too.** The
/// first draft of the clause, which asked for that edge alone, takes it; and in the run as it is
/// read nothing names the step that fed.
proof fn control_neighbours_step_as_parent(w: Served, rules: IMap<int, ClaimRule>, t: Text)
    requires
        fed_by_the_neighbour(w, t, 1) && one_rule(rules, w, fed_rule()),
    ensures
        ({
            let (l, a) = (fed_rule(), place(w, fed_rule()));
            &&& fed_by_the_input_parent(w.r, l)
            &&& feed_parent(w.r.step_graph, l, StepId(3)) == Some(StepId(1)) && feed_parent(
                seen_of(w, a).r.step_graph,
                l,
                StepId(3),
            ) is None
            &&& !tokens_from_own_steps(rules, w, a)
        }),
{
    reveal(fed_by_own_step_before);
    let (l, a) = (fed_rule(), place(w, fed_rule()));
    lemma_one_place(w, l);
    lemma_fed_and_read(w, l, StepId(3), StepId(1), 0);
    lemma_fed_by_nobodys(w, rules, a, StepId(3), StepId(1));
}

/// Refused: **the same at a request whose rule has no feed edge**, beside a rule that has one. The
/// draft spoke of the steps by the request's own rule, which has no feed parent to ask about.
proof fn control_neighbours_step_without_a_feed(w: Served, rules: IMap<int, ClaimRule>, t: Text)
    requires
        fed_by_the_neighbour(w, t, 2) && one_rule(rules, w, links_on(chain_edge(), false)),
    ensures
        ({
            let a = place(w, fed_rule());
            &&& fed_by_the_input_parent(w.r, links_on(chain_edge(), false))
            &&& parent(w.r.step_graph, StepId(3), feed_edge()) == Some(StepId(1)) && parent(
                seen_of(w, a).r.step_graph,
                StepId(3),
                feed_edge(),
            ) is None
            &&& !tokens_from_own_steps(rules, w, a)
        }),
{
    reveal(fed_by_own_step_before);
    let (l, a) = (fed_rule(), place(w, fed_rule()));
    lemma_one_place(w, l);
    lemma_fed_and_read(w, l, StepId(3), StepId(1), 0);
    lemma_fed_by_nobodys(w, rules, a, StepId(3), StepId(1));
}

/// Request 1's own steps 1, 2 and 3 follow one another. Step 3 took its token from step 1, which
/// gave the same one as step 2.
spec fn fed_from_two_back(w: Served, t: Text) -> bool {
    &&& w.r.step_graph.steps == seq![
        load(),
        step(1, IMap::empty()),
        step(2, after(1)),
        step(3, after_fed(2, 1)),
    ]
    &&& in_leaf(w.r, 2, t.y) && in_leaf(w.r, 3, t.blank)
    &&& w.r.engine_fed.contains(ValueId { step: StepId(2), node: leaf() })
        && w.r.engine_fed.contains(ValueId { step: StepId(3), node: leaf() })
    &&& w.r.emitted.len() == 3 && put_out(w.r, 0, 1, t.y) && put_out(w.r, 1, 2, t.y) && put_out(
        w.r,
        2,
        3,
        t.z,
    )
    &&& owned_by(w, 1, 1) && owned_by(w, 2, 1) && owned_by(w, 3, 1)
    &&& w.m[ReqId(1)].first_out == 1
}

/// Refused: **a step is fed from two steps back in its own request.** The chain of the answer holds
/// in the run as it is read; one request owns both steps; but the step that fed is not the one
/// before.
proof fn control_two_steps_back(
    w: Served,
    rules: IMap<int, ClaimRule>,
    valid: ISet<TensorDataV>,
    t: Text,
)
    requires
        fed_from_two_back(w, t) && text_means(w.sem.codecs, t),
        one_rule(rules, w, fed_rule()) && valid.contains(t.b) && valid.contains(t.c),
    ensures
        ({
            let (l, a) = (fed_rule(), place(w, fed_rule()));
            let (c, outs) = (seq![StepId(1), StepId(2), StepId(3)], seq![t.b, t.b, t.c]);
            &&& !chain_ok(w, l, valid, ReqId(1), c, outs)
            &&& chain_ok(seen_of(w, a), l, valid, ReqId(1), c, outs)
            &&& !tokens_from_own_steps(rules, w, a)
        }),
{
    reveal(fed_by_own_step_before);
    let (l, a) = (fed_rule(), place(w, fed_rule()));
    let z = seen_of(w, a);
    let (c, outs) = (seq![StepId(1), StepId(2), StepId(3)], seq![t.b, t.b, t.c]);
    lemma_one_place(w, l);
    lemma_seen_same(w, l);
    lemma_not_fed(w, l, StepId(1));
    lemma_not_fed(w, l, StepId(2));
    lemma_fed_and_read(w, l, StepId(3), StepId(1), 0);
    lemma_gave(z, l, 0, 1, t.b, t.y);
    lemma_gave(z, l, 1, 2, t.b, t.y);
    lemma_gave(z, l, 2, 3, t.c, t.z);
    reveal(keeps_parents);
    assert(goes_on(z, l, c[1], c[0], outs[0]));
    assert(goes_on(z, l, c[2], c[1], outs[1]));
    assert(!goes_on(w, l, c[2], c[1], outs[1]));
    reveal(chain_ok);
    assert(!fed_by_own_step_before(rules, w, StepId(3), StepId(1))) by {
        assert(parent(w.r.step_graph, StepId(3), chain_edge()) == Some(StepId(2)));
        assert forall|q: ReqId| #[trigger]
            w.m.contains_key(q) && w.m[q].own.contains(StepId(3)) implies q == ReqId(1) by {}
    }
    lemma_fed_by_nobodys(w, rules, a, StepId(3), StepId(1));
}

// ---------------------------------------------------------------- Refused: what else went over the
// edge
/// A rule whose input edge is the feed edge. Client 1 sent `b`. The server computed step 1 of its
/// own on a token that nobody sent, and it gave `b`; step 2, the prompt's, took it on the GPU.
spec fn hidden_step(w: Served, t: Text) -> bool {
    &&& w.r.step_graph.steps == seq![
        load(),
        step(1, IMap::empty()),
        step(2, IMap::empty().insert(feed_edge(), StepId(1))),
    ]
    &&& in_leaf(w.r, 1, t.x) && in_leaf(w.r, 2, t.blank)
    &&& w.r.emitted.len() == 1 && put_out(w.r, 0, 1, t.y)
    &&& owned_by(w, 1, 1) && owned_by(w, 2, 1)
}

/// Refused: **a step that nobody asked for stands before the prompt**, and the prompt's step reads
/// it over the edge that also feeds. The run as it is read has no such edge, so the prompt looks
/// whole; and the step is the request's own, so the token came from its own step before. What
/// refuses it is that the feed edge is the rule's input edge.
proof fn control_hidden_step_before_the_prompt(w: Served, rules: IMap<int, ClaimRule>, t: Text)
    requires
        hidden_step(w, t) && text_means(w.sem.codecs, t),
        one_rule(rules, w, links_on(feed_edge(), true)),
    ensures
        ({
            let l = links_on(feed_edge(), true);
            let (a, cx, prompt) = (place(w, l), w.sem.codecs, seq![t.b]);
            let z = seen_of(w, a);
            let (was, now) = (
                edge_chain(w.r.step_graph, l.input_edge, StepId(2)),
                edge_chain(z.r.step_graph, l.input_edge, StepId(2)),
            );
            &&& was == seq![StepId(1), StepId(2)] && !took_input_tokens(w.r, l, cx, was, prompt)
            &&& now == seq![StepId(2)] && took_input_tokens(z.r, l, cx, now, prompt)
            &&& tokens_from_own_steps(rules, w, a)
            &&& !feed_edge_apart(l, a)
        }),
{
    let l = links_on(feed_edge(), true);
    let (a, cx, prompt) = (place(w, l), w.sem.codecs, seq![t.b]);
    let z = seen_of(w, a);
    lemma_one_place(w, l);
    lemma_seen_same(w, l);
    lemma_fed_and_read(w, l, StepId(2), StepId(1), 0);
    lemma_short_chain(w.r.step_graph, feed_edge(), seq![StepId(1), StepId(2)]);
    lemma_short_chain(z.r.step_graph, feed_edge(), seq![StepId(2)]);
    reveal(took_input_tokens);
    assert(tokens_from_own_steps(rules, w, a)) by {
        reveal(tokens_from_own_steps);
        reveal(fed_by_own_step_before);
        assert(w.m.contains_key(ReqId(1)));
        assert forall|s: StepId, i: int|
            0 <= i < a.feeds.len() && (#[trigger] fed_by(
                w.r.step_graph,
                a,
                s,
                i,
            )) is Some implies fed_by_own_step_before(
            rules,
            w,
            s,
            fed_by(w.r.step_graph, a, s, i)->0.step,
        ) by {
            assert(s == StepId(2));
        }
    }
    reveal(feed_edge_apart);
}

/// Refused: **node `n` reads the scores of the step before over the feed edge.** On the honest page
/// of request 1's answer the second request's prompt then stands on scores that may hang on the
/// first one's settings. The run as it was shows the read; the run as it is read does not. What
/// refuses it is that something else than the token goes over the edge.
proof fn control_scores_over_the_feed_edge(w: Served, t: Text, n: GraphNodeId)
    requires
        page_of_an_answer(w, t),
        optimized_graph(w.d).nodes.contains_key(n) && optimized_graph(w.d).nodes[n].inputs == seq![
            Input {
                source: scores(),
                window: DepWindow { edge: feed_edge(), lo: 1, hi: Some(2), pick: Pick::Each },
            },
        ],
        optimized_graph(w.d).stages.contains_key(StageId(1)) && optimized_graph(w.d).stages[StageId(
            1,
        )].contains(n),
    ensures
        ({
            let (g, a) = (optimized_graph(w.d), place(w, fed_rule()));
            let (v, u) = (
                ValueId { step: StepId(2), node: n },
                ValueId { step: StepId(1), node: scores() },
            );
            &&& reads(g, w.r.step_graph, v, u)
            &&& !reads(g, seen_of(w, a).r.step_graph, v, u)
            &&& !feed_edge_carries_token_alone(g, a)
        }),
{
    let (l, g, a) = (fed_rule(), optimized_graph(w.d), place(w, fed_rule()));
    let (v, u) = (
        ValueId { step: StepId(2), node: n },
        ValueId { step: StepId(1), node: scores() },
    );
    let (d, z) = (w.r.step_graph, seen_of(w, a).r.step_graph);
    lemma_one_place(w, l);
    lemma_fed_and_read(w, l, StepId(2), StepId(1), 0);
    lemma_one_step_back(d, StepId(2), feed_edge());
    lemma_one_step_back(z, StepId(2), feed_edge());
    reveal(reads);
    assert(instantiated(g, d, v));
    assert(input_ids(g, d, v)[0][0] == u);
    assert(input_ids(g, z, v)[0].len() == 0);
    assert(!feed_edge_carries_token_alone(g, a)) by {
        reveal(feed_edge_carries_token_alone);
        let inp = g.nodes[n].inputs[0];
        assert(looks_back(inp) && is_feed(a, inp.window.edge));
        assert forall|i: int| !#[trigger] reads_token_of(inp, a, i) by {}
    }
}

/// Refused: **two rules that feed take their tokens at two places**, here over two edges. The claim
/// reads the run at one place for all rules (`word_place`), so a server without one place has none
/// that it could be read at. What refuses it is `one_word_place`.
proof fn control_two_places(o: PinnedStartup, j: int, k: int)
    requires
        feeds_rule(o.rules, j) && feeds_rule(o.rules, k),
        o.rules[j].links.feed->0.edge != o.rules[k].links.feed->0.edge,
    ensures
        !one_word_place(o),
{
    reveal(one_word_place);
    if one_word_place(o) {
        assert(word_place(o).feeds[0].edge == o.rules[j].links.feed->0.edge);
        assert(word_place(o).feeds[0].edge == o.rules[k].links.feed->0.edge);
    }
}

/// The same, of the sentence about one client alone (`answered_by_any`, which
/// `RunningSession::answers_read` concludes with nothing of the claim beside it): it refuses that
/// server too, whatever the client read.
proof fn control_two_places_in_one_answer(
    t: SessionTrace,
    q: ReqId,
    items: Seq<ItemV>,
    j: int,
    k: int,
)
    requires
        feeds_rule(t.opened.rules, j) && feeds_rule(t.opened.rules, k),
        t.opened.rules[j].links.feed->0.edge != t.opened.rules[k].links.feed->0.edge,
    ensures
        !answered_by_any(t, q, items) && !all_answered_by_any(t),
{
    control_two_places(t.opened, j, k);
    reveal(answered_by_any);
    reveal(all_answered_by_any);
}

/// Refused by both texts: **a client is given a page whose token is not the one that it sent.** It
/// sent `a c c`, and step 2 of the page took `b`, which the host has read.
proof fn control_page_of_another_token(w: Served, t: Text)
    requires
        page_of_an_answer(w, t) && text_means(w.sem.codecs, t) && t.y != t.z,
    ensures
        ({
            let (l, cx) = (fed_rule(), w.sem.codecs);
            let page = seq![StepId(1), StepId(2), StepId(3)];
            let sent = seq![t.a, t.c, t.c];
            &&& !took_input_tokens(w.r, l, cx, page, sent)
            &&& !took_input_tokens(seen_of(w, place(w, l)).r, l, cx, page, sent)
        }),
{
    let (l, cx) = (fed_rule(), w.sem.codecs);
    let (z, page) = (seen_of(w, place(w, l)), seq![StepId(1), StepId(2), StepId(3)]);
    let sent = seq![t.a, t.c, t.c];
    lemma_fed_and_read(w, l, StepId(2), StepId(1), 0);
    reveal(took_input_tokens);
    if took_input_tokens(w.r, l, cx, page, sent) {
        assert(takes_input_token(w.r, l, page[1]));
    }
    if took_input_tokens(z.r, l, cx, page, sent) {
        assert(takes_input_token(z.r, l, page[1]));
        assert(sent[1].meaning(cx) == Some(z.r.ingress[input_value(l, page[1])]));
    }
}

// ---------------------------------------------------------------- These runs can be
/// A run of the small server: the steps `d`, what stood in the leaves, and the outputs, of steps
/// `out` in order. Request 1 owns what `own` says and request 2 the other steps.
spec fn run_with(
    d: Seq<Step>,
    leaves: IMap<ValueId, Tensor>,
    out: Seq<(nat, Tensor)>,
    own: ISet<StepId>,
    first: (nat, nat),
) -> Served {
    let w: Served = arbitrary();
    let q: ReqSpec = arbitrary();
    let e: Emission = arbitrary();
    let given = |i: int|
        Emission { value: ValueId { step: StepId(out[i].0), node: output() }, out: out[i].1, ..e };
    Served {
        r: Run {
            step_graph: StepGraph { steps: d, group: chain_edge() },
            ingress: leaves,
            engine_fed: ISet::full(),
            emitted: Seq::new(out.len(), given),
            ..w.r
        },
        m: Map::empty().insert(ReqId(1), ReqSpec { own, first_out: first.0, ..q }).insert(
            ReqId(2),
            ReqSpec { own: own.complement(), first_out: first.1, ..q },
        ),
        ..w
    }
}

/// The leaf of step `s`.
spec fn leaf_of(s: nat) -> ValueId {
    ValueId { step: StepId(s), node: leaf() }
}

/// **Each run that the controls speak of can be**: what they ask of its steps, leaves, outputs and
/// owners does not contradict itself, whatever the tokens are.
proof fn witness_runs_of_the_controls(t: Text)
    ensures
        exists|w: Served| page_of_an_answer(w, t),
        exists|w: Served| later_run_fed_by_itself(w, t),
        exists|w: Served| fed_by_the_neighbour(w, t, 2),
        exists|w: Served| fed_by_the_neighbour(w, t, 1),
        exists|w: Served| fed_from_two_back(w, t),
        exists|w: Served| hidden_step(w, t),
{
    let (one, two) = (StepId(1), StepId(2));
    let full = |x: Tensor, y: Tensor, z: Tensor|
        IMap::<ValueId, Tensor>::empty().insert(leaf_of(1), x).insert(leaf_of(2), y).insert(
            leaf_of(3),
            z,
        );
    let page = run_with(
        seq![load(), step(1, IMap::empty()), step(2, after_fed(1, 1)), step(3, after(2))],
        full(t.x, t.blank, t.z),
        seq![(1nat, t.y), (2nat, t.z)],
        ISet::empty().insert(one).insert(two),
        (1, 3),
    );
    assert(page_of_an_answer(page, t));
    let all = ISet::<StepId>::full();
    let later = run_with(
        seq![load(), step(1, IMap::empty()), step(2, after_fed(1, 1))],
        full(t.x, t.blank, t.z),
        seq![(1nat, t.y), (2nat, t.z)],
        all,
        (1, 3),
    );
    assert(later_run_fed_by_itself(later, t));
    let outs = seq![(1nat, t.y), (2nat, t.y), (3nat, t.z)];
    let not_one = ISet::empty().insert(one).complement();
    let near = |p: nat|
        run_with(
            seq![load(), step(1, IMap::empty()), step(2, IMap::empty()), step(3, after_fed(p, 1))],
            full(t.x, t.y, t.blank),
            outs,
            not_one,
            (2, 1),
        );
    assert(fed_by_the_neighbour(near(2), t, 2));
    assert(fed_by_the_neighbour(near(1), t, 1));
    let back = run_with(
        seq![load(), step(1, IMap::empty()), step(2, after(1)), step(3, after_fed(2, 1))],
        full(t.x, t.y, t.blank),
        outs,
        all,
        (1, 3),
    );
    assert(fed_from_two_back(back, t));
    let hidden = run_with(
        seq![load(), step(1, IMap::empty()), step(2, IMap::empty().insert(feed_edge(), one))],
        full(t.x, t.blank, t.z),
        seq![(1nat, t.y)],
        all,
        (1, 3),
    );
    assert(hidden_step(hidden, t));
}

} // verus!
