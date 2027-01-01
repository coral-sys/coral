//! **The token stream's delivery history**, for a rule that keeps any number of steps a record.
//! Each request has one chain. An entry commits the steps that the engine's gate let through
//! (`gated`: each step's output, and that of every candidate it descends from, must be a valid
//! token). They are steps `0 .. t` of one record, in a chain on the `within` edge, each after the
//! first fed the output of the step before it (if the graph takes the token in at the input leaf).
//! The entry's first step is the request's first output step, or it goes on (on the `across` edge)
//! from the last step that the request's previous entry committed. Each chunk is the token cut of
//! the entry's tokens. If an entry has no steps, the gate stopped it, and it sends nothing.
#[cfg(verus_keep_ghost)]
use crate::token::shared::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{device_feed_ok, keeps_values, lemma_fed_one_edge, links_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::{
    committed_fed_ok, fed_from_emitted, lemma_emitted_for, lemma_last_input_in_chain,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::kept::{
    committed_closed, goes_on_among, goes_on_kept, lemma_kept_by,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{
    holds_aux_input, lemma_start_value, request_map_ok, starts_placed,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_input_kinds_ok, aux_input_edge, value_edge_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::OutputLog;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{chain_of, feed_parent, follows, keeps_parents, ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    step_graph_wf, parent, EdgeId, OperatorGraph, StepGraph, StepId, ValueId,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{in_invocation, Run};
use vstd::prelude::*;

mod client;
#[cfg(verus_keep_ghost)]
pub use client::{lemma_stream_kept, lemma_stream_one_by_one, lemma_stream_output_ok, steps_alone};

verus! {

/// The last step that an entry committed.
pub closed spec fn last_step<S>(s: Delivered<S>) -> StepId {
    s.commit.steps.last()
}

/// The output of the last step that an entry committed.
pub closed spec fn last_out<S>(s: Delivered<S>) -> TensorDataV {
    s.commit.outs.last()
}

/// All of the request's steps in the record that an entry came from: its candidates, or its first
/// output step.
pub closed spec fn steps_of<S>(s: Delivered<S>) -> Seq<StepId> {
    match s.judged {
        Some(x) => x.c.steps,
        None => s.commit.steps,
    }
}

/// Entry `i0` is the last one of `h[i]`'s request before `i`.
pub closed spec fn just_before<S>(h: Deliveries<S>, i0: int, i: int) -> bool {
    &&& 0 <= i0 < i < h.len()
    &&& h[i0].req == h[i].req
    &&& forall|k: int| i0 < k < i ==> (#[trigger] h[k]).req != h[i].req
}

/// Step `s` is of the stage of the steps that go on from an output.
pub closed spec fn on_stage(w: Served, l: LinksV, s: StepId) -> bool {
    s.0 < w.r.step_graph.steps.len() && w.r.step_graph.steps[s.0 as int].stage == l.stage
}

/// Step `s` computed on the output `t` of step `p`: the engine put it into the leaf, or `s` read it
/// from `p` on the device. The engine puts a value into the leaf in both cases; in the second case
/// nothing computes on that value.
pub closed spec fn fed_with(w: Served, l: LinksV, s: StepId, p: StepId, t: TensorDataV) -> bool {
    let id = ValueId { step: s, node: l.input_node };
    &&& w.r.engine_fed.contains(id) && w.r.ingress.contains_key(id)
    &&& match feed_parent(w.r.step_graph, l, s) {
        None => t.meaning(w.sem.codecs) == Some(w.r.ingress[id]),
        Some(p2) => p2 == p,
    }
}

/// Entry `i` goes on from the last step that entry `i0` committed, and was fed that step's output
/// if the graph takes it in at a leaf.
pub closed spec fn goes_on<S>(l: LinksV, w: Served, h: Deliveries<S>, i0: int, i: int) -> bool {
    &&& h[i].goes_on_from(w.r.step_graph, last_step(h[i0]), l.across)
    &&& on_stage(w, l, h[i].commit.steps[0])
    &&& follows(w.r.step_graph, h[i].commit.steps[0], last_step(h[i0]), l.across) && keeps_parents(
        w.r.step_graph,
        h[i].commit.steps[0],
        last_step(h[i0]),
        l.kept,
    )
    &&& l.fed ==> fed_with(w, l, h[i].commit.steps[0], last_step(h[i0]), last_out(h[i0]))
}

/// Each step of an entry after its first follows the step before it, and was fed that step's output
/// if the graph takes it in at a leaf.
pub closed spec fn within_chain<S>(l: LinksV, w: Served, s: Delivered<S>) -> bool {
    forall|k: int|
        0 < k < s.commit.steps.len() ==> on_stage(w, l, #[trigger] s.commit.steps[k]) && follows(
            w.r.step_graph,
            s.commit.steps[k],
            s.commit.steps[k - 1],
            l.within,
        ) && keeps_parents(w.r.step_graph, s.commit.steps[k], s.commit.steps[k - 1], l.kept) && (
        l.fed ==> fed_with(w, l, s.commit.steps[k], s.commit.steps[k - 1], s.commit.outs[k - 1]))
}

/// The two step graphs have the same steps up to and including step `s`.
spec fn same_upto(d: StepGraph, d2: StepGraph, s: StepId) -> bool {
    s.0 < d.steps.len() && s.0 < d2.steps.len() && forall|t: int|
        0 <= t <= s.0 ==> #[trigger] d2.steps[t] == d.steps[t]
}

/// If a step keeps the parents of the step before it, it also does so in every graph with the same
/// steps up to it.
proof fn lemma_keeps_moves(
    d: StepGraph,
    d2: StepGraph,
    s: StepId,
    p: StepId,
    e: EdgeId,
    kept: Seq<EdgeId>,
)
    requires
        same_upto(d, d2, s) && follows(d, s, p, e) && keeps_parents(d, s, p, kept),
    ensures
        keeps_parents(d2, s, p, kept),
{
    reveal(keeps_parents);
    assert(d2.steps[s.0 as int] == d.steps[s.0 as int] && d2.steps[p.0 as int]
        == d.steps[p.0 as int]);
    assert forall|k: int| 0 <= k < kept.len() implies parent(d2, s, #[trigger] kept[k]) == parent(
        d2,
        p,
        kept[k],
    ) by {
        assert(parent(d, s, kept[k]) == parent(d, p, kept[k]));
    }
}

/// Entry `i` is a chain of its request's steps that ran and were emitted, with valid outputs. It
/// starts at the request's first output step or goes on from the request's previous entry, and the
/// request can go on only from its last step.
pub closed spec fn link_ok<S>(x: RuleShape, w: Served, h: Deliveries<S>, i: int) -> bool {
    let s = h[i];
    &&& s.commit.steps.len() == s.commit.outs.len()
    &&& forall|k: int|
        0 <= k < s.commit.outs.len() ==> x.valid.contains(#[trigger] s.commit.outs[k])
    &&& commit_ran(w.sem, w.r, x.links.output, s)
    &&& within_chain(x.links, w, s)
    &&& s.judged matches Some(y) ==> y.c.wf()
    &&& forall|j: int|
        0 <= j < steps_of(s).len() ==> in_invocation(
            w.r,
            s.record as int,
            #[trigger] steps_of(s)[j],
        )
    &&& forall|k: int|
        0 <= k < s.commit.steps.len() ==> steps_of(s).contains(#[trigger] s.commit.steps[k])
    &&& s.stopped() || (s.branches().len() == 1 && s.branches()[0] == (last_step(s), last_out(s)))
    &&& {
        ||| s.commit.steps[0] == StepId(w.m[s.req].first_out) && forall|k: int|
            0 <= k < i ==> (#[trigger] h[k]).req != s.req
        ||| exists|i0: int| #[trigger] just_before(h, i0, i) && goes_on(x.links, w, h, i0, i)
    }
}

/// What entry `i` sent is the token cut of its tokens, after the request's earlier entries.
pub closed spec fn cut_links<S>(w: Served, h: Deliveries<S>, i: int) -> bool {
    token_cut_ok(h[i].commit, w.m[h[i].req].input, delivered_steps(h.take(i), h[i].req), h[i].cut)
}

/// Entry `i` comes while its request has not ended. Either it links into the history and sent its
/// token cut, or the gate stopped it before its first step: then it sent nothing, and its cut does
/// not end the request.
pub closed spec fn entry_ok<S>(x: RuleShape, w: Served, h: Deliveries<S>, i: int) -> bool {
    &&& w.m.contains_key(h[i].req)
    &&& !ended(h.take(i), h[i].req)
    &&& if h[i].commit.steps.len() == 0 {
        h[i].stopped() && h[i].cut.chunk is None && !h[i].cut.ending.ends()
    } else {
        link_ok(x, w, h, i) && cut_links(w, h, i)
    }
}

/// **The token stream's history**: every entry satisfies `entry_ok`.
pub closed spec fn stream_ok<S>(x: RuleShape, w: Served, h: Deliveries<S>) -> bool {
    forall|i: int| 0 <= i < h.len() ==> #[trigger] entry_ok(x, w, h, i)
}

/// Step `s` has the same feed parent and the same stage in both runs, and what the engine put into
/// its input leaf in the first is there in the second, unchanged.
pub closed spec fn same_feed(l: LinksV, r: Run, r2: Run, s: StepId) -> bool {
    let id = ValueId { step: s, node: l.input_node };
    &&& feed_parent(r2.step_graph, l, s) == feed_parent(r.step_graph, l, s)
    &&& s.0 < r.step_graph.steps.len() ==> s.0 < r2.step_graph.steps.len()
        && r2.step_graph.steps[s.0 as int].stage == r.step_graph.steps[s.0 as int].stage
    &&& r.engine_fed.contains(id) && r.ingress.contains_key(id) ==> r2.engine_fed.contains(id)
        && r2.ingress.contains_key(id) && r2.ingress[id] == r.ingress[id]
}

/// Integer tensors with the same words mean the same thing.
pub proof fn lemma_same_words_meaning(a: TensorDataV, b: TensorDataV, cx: CodecEnv)
    requires
        same_words(a, b),
    ensures
        a.meaning(cx) == b.meaning(cx),
{
    assert(a.words().len() == a.count() && b.words().len() == b.count());
    assert(a.meaning(cx)->0 =~= b.meaning(cx)->0);
}

/// What entry `i` needs of the run also holds in `w2`, given that the steps in `steps_of` keep
/// their edges and inputs there and stay in their record.
proof fn lemma_link_kept<S>(x: RuleShape, w: Served, w2: Served, h: Deliveries<S>, i: int)
    requires
        0 <= i < h.len(),
        h[i].commit.steps.len() > 0,
        link_ok(x, w, h, i),
        w2.sem == w.sem,
        w2.m.contains_key(h[i].req) && same_request(w2.m[h[i].req], w.m[h[i].req]),
        commit_ran(w2.sem, w2.r, x.links.output, h[i]),
        forall|j: int|
            0 <= j < steps_of(h[i]).len() ==> in_invocation(
                w2.r,
                h[i].record as int,
                #[trigger] steps_of(h[i])[j],
            ),
        forall|s: StepId, p: StepId, e: EdgeId| #[trigger]
            follows(w.r.step_graph, s, p, e) && steps_of(h[i]).contains(s) ==> follows(
                w2.r.step_graph,
                s,
                p,
                e,
            ) && same_upto(w.r.step_graph, w2.r.step_graph, s) && same_feed(x.links, w.r, w2.r, s),
    ensures
        link_ok(x, w2, h, i),
{
    reveal(GhostCandidates::wf);
    reveal(Delivered::<_>::goes_on_from);
    let s = h[i];
    let l = x.links;
    assert forall|k: int| 0 < k < s.commit.steps.len() implies on_stage(w2, l, s.commit.steps[k])
        && follows(w2.r.step_graph, #[trigger] s.commit.steps[k], s.commit.steps[k - 1], l.within)
        && keeps_parents(w2.r.step_graph, s.commit.steps[k], s.commit.steps[k - 1], l.kept) && (
    l.fed ==> fed_with(w2, l, s.commit.steps[k], s.commit.steps[k - 1], s.commit.outs[k - 1])) by {
        assert(steps_of(s).contains(s.commit.steps[k]));
        assert(follows(w.r.step_graph, s.commit.steps[k], s.commit.steps[k - 1], l.within));
        lemma_keeps_moves(
            w.r.step_graph,
            w2.r.step_graph,
            s.commit.steps[k],
            s.commit.steps[k - 1],
            l.within,
            l.kept,
        );
    }
    if exists|i0: int| #[trigger] just_before(h, i0, i) && goes_on(l, w, h, i0, i) {
        let i0 = choose|i0: int| #[trigger] just_before(h, i0, i) && goes_on(l, w, h, i0, i);
        let p = last_step(h[i0]);
        let c = s.judged->0.c;
        let j = choose|j: int|
            0 <= j < c.len() && c.up[j] is None && follows(
                w.r.step_graph,
                #[trigger] c.steps[j],
                p,
                l.across,
            );
        assert(c.wf());
        assert(c.steps.len() == c.len());
        assert(steps_of(s) == c.steps);
        assert(steps_of(s)[j] == c.steps[j]);
        assert(steps_of(s).contains(c.steps[j]));
        assert(follows(w.r.step_graph, c.steps[j], p, l.across) && steps_of(h[i]).contains(
            c.steps[j],
        ));
        assert(follows(w2.r.step_graph, c.steps[j], p, l.across));
        assert(s.goes_on_from(w2.r.step_graph, p, l.across));
        assert(s.commit.steps[0] == s.commit.steps[0]);
        assert(steps_of(s).contains(s.commit.steps[0]));
        assert(follows(w.r.step_graph, s.commit.steps[0], p, l.across));
        lemma_keeps_moves(w.r.step_graph, w2.r.step_graph, s.commit.steps[0], p, l.across, l.kept);
        assert(goes_on(l, w2, h, i0, i));
    }
}

/// An entry stays valid when the run grows.
proof fn lemma_entry_extended<S>(x: RuleShape, w: Served, w2: Served, h: Deliveries<S>, i: int)
    requires
        0 <= i < h.len(),
        entry_ok(x, w, h, i),
        w2.sem == w.sem,
        run_extends(w.r, w2.r),
        w2.m.contains_key(h[i].req) && same_request(w2.m[h[i].req], w.m[h[i].req]),
    ensures
        entry_ok(x, w2, h, i),
{
    reveal(commit_ran::<()>);
    reveal(run_extends);
    reveal(records_extend);
    reveal(same_inputs);
    let s = h[i];
    if s.commit.steps.len() > 0 {
        assert forall|k: int|
            #![trigger s.commit.steps[k]]
            0 <= k < s.commit.steps.len() implies in_invocation(
            w2.r,
            s.record as int,
            s.commit.steps[k],
        ) && emitted_at(
            w2.sem,
            w2.r,
            s.record,
            s.commit.steps[k],
            x.links.output,
            s.commit.outs[k],
        ) by {
            assert(w2.r.invocations[s.record as int].steps
                == w.r.invocations[s.record as int].steps);
            lemma_emitted_extends(
                w.sem,
                w.r,
                w2.r,
                s.record,
                s.commit.steps[k],
                x.links.output,
                s.commit.outs[k],
            );
        }
        assert forall|j: int| 0 <= j < steps_of(s).len() implies in_invocation(
            w2.r,
            s.record as int,
            #[trigger] steps_of(s)[j],
        ) by {
            assert(w2.r.invocations[s.record as int].steps
                == w.r.invocations[s.record as int].steps);
        }
        assert forall|y: StepId, p: StepId, e: EdgeId| #[trigger]
            follows(w.r.step_graph, y, p, e) && steps_of(s).contains(y) implies follows(
            w2.r.step_graph,
            y,
            p,
            e,
        ) && same_upto(w.r.step_graph, w2.r.step_graph, y) && same_feed(x.links, w.r, w2.r, y) by {
            lemma_follows_extends(w.r.step_graph, w2.r.step_graph, y, p, e);
            assert(forall|t: int|
                0 <= t <= y.0 ==> #[trigger] w2.r.step_graph.steps[t] == w.r.step_graph.steps[t]);
            assert(w2.r.step_graph.steps[y.0 as int] == w.r.step_graph.steps[y.0 as int]);
        }
        lemma_link_kept(x, w, w2, h, i);
    }
}

/// An entry stays valid when the run is cut at record `f`, if every step that it committed is in
/// the cut run.
proof fn lemma_entry_settled<S>(
    x: RuleShape,
    w: Served,
    w2: Served,
    h: Deliveries<S>,
    i: int,
    f: nat,
)
    requires
        0 <= i < h.len(),
        entry_ok(x, w, h, i),
        w2.sem == w.sem,
        run_below(w.r, w2.r, f),
        forall|j: int|
            0 <= j < h[i].commit.steps.len() ==> (#[trigger] h[i].commit.steps[j]).0
                < w2.r.step_graph.steps.len(),
        w2.m.contains_key(h[i].req) && same_request(w2.m[h[i].req], w.m[h[i].req]),
    ensures
        entry_ok(x, w2, h, i),
{
    reveal(commit_ran::<()>);
    let s = h[i];
    if s.commit.steps.len() > 0 {
        assert(in_invocation(w.r, s.record as int, s.commit.steps[0]));
        assert(s.commit.steps[0].0 < w2.r.step_graph.steps.len());
        lemma_record_below(w.r, w2.r, f, s.record as int, s.commit.steps[0]);
    }
    reveal(run_below);
    reveal(same_inputs);
    if s.commit.steps.len() > 0 {
        assert forall|k: int|
            #![trigger s.commit.steps[k]]
            0 <= k < s.commit.steps.len() implies in_invocation(
            w2.r,
            s.record as int,
            s.commit.steps[k],
        ) && emitted_at(
            w2.sem,
            w2.r,
            s.record,
            s.commit.steps[k],
            x.links.output,
            s.commit.outs[k],
        ) by {
            assert(w2.r.invocations[s.record as int].steps
                == w.r.invocations[s.record as int].steps);
            lemma_emitted_below(
                w.sem,
                w.r,
                w2.r,
                f,
                s.record,
                ValueId { step: s.commit.steps[k], node: x.links.output },
                s.commit.outs[k],
            );
        }
        assert forall|j: int| 0 <= j < steps_of(s).len() implies in_invocation(
            w2.r,
            s.record as int,
            #[trigger] steps_of(s)[j],
        ) by {
            assert(in_invocation(w.r, s.record as int, steps_of(s)[j]));
            assert(w2.r.invocations[s.record as int].steps
                == w.r.invocations[s.record as int].steps);
        }
        assert forall|y: StepId, p: StepId, e: EdgeId| #[trigger]
            follows(w.r.step_graph, y, p, e) && steps_of(s).contains(y) implies follows(
            w2.r.step_graph,
            y,
            p,
            e,
        ) && same_upto(w.r.step_graph, w2.r.step_graph, y) && same_feed(x.links, w.r, w2.r, y) by {
            let j = choose|j: int| 0 <= j < steps_of(s).len() && steps_of(s)[j] == y;
            assert(in_invocation(w2.r, s.record as int, steps_of(s)[j]));
            lemma_follows_extends(w2.r.step_graph, w.r.step_graph, y, p, e);
            assert(forall|t: int|
                0 <= t <= y.0 ==> #[trigger] w2.r.step_graph.steps[t] == w.r.step_graph.steps[t]);
            assert(w2.r.step_graph.steps[y.0 as int] == w.r.step_graph.steps[y.0 as int]);
        }
        lemma_link_kept(x, w, w2, h, i);
    }
}

/// While a request has not ended, only its last entry can still be gone on from: if entry `i` has a
/// later one of the same request, some later entry already goes on from `i`'s last step.
proof fn lemma_open_branch_is_last<S>(x: RuleShape, w: Served, h: Deliveries<S>, i: int, i2: int)
    requires
        stream_ok(x, w, h),
        !ended(h, h[i].req),
        0 <= i < i2 < h.len(),
        h[i].req == h[i2].req,
    ensures
        exists|k: int|
            i < k < h.len() && (#[trigger] h[k]).req == h[i].req && h[k].goes_on_from(
                w.r.step_graph,
                last_step(h[i]),
                x.links.across,
            ),
    decreases i2 - i,
{
    reveal(ended::<()>);
    assert(entry_ok(x, w, h, i2));
    if h[i2].commit.steps.len() == 0 {
        assert(ended(h, h[i].req));
    }
    let i0 = choose|i0: int| #[trigger] just_before(h, i0, i2) && goes_on(x.links, w, h, i0, i2);
    assert(just_before(h, i0, i2) && goes_on(x.links, w, h, i0, i2));
    if i < i0 {
        lemma_open_branch_is_last(x, w, h, i, i0);
    } else {
        assert(i0 == i);
    }
}

/// Appending an entry leaves the earlier ones valid.
proof fn lemma_earlier_kept<S>(x: RuleShape, w: Served, h: Deliveries<S>, s: Delivered<S>, i: int)
    requires
        0 <= i < h.len(),
        entry_ok(x, w, h, i),
    ensures
        entry_ok(x, w, h.push(s), i),
{
    let h2 = h.push(s);
    assert(h2.take(i) =~= h.take(i));
    assert forall|k: int| 0 <= k <= i implies h2[k] == h[k] by {}
    if h[i].commit.steps.len() > 0 && exists|i0: int| #[trigger]
        just_before(h, i0, i) && goes_on(x.links, w, h, i0, i) {
        let i0 = choose|i0: int| #[trigger] just_before(h, i0, i) && goes_on(x.links, w, h, i0, i);
        assert(just_before(h2, i0, i) && goes_on(x.links, w, h2, i0, i));
    }
}

/// In a chain whose kept steps are `0 .. n`, a kept step after the first is live only if the one
/// before it is.
proof fn lemma_live_down(c: GhostCandidates, valid: ISet<TensorDataV>, n: int, k: int)
    requires
        c.wf(),
        0 < k < n <= c.len(),
        n <= u32::MAX + 1,
        forall|i: int| 0 < i < n ==> #[trigger] c.up[i] == Some((i - 1) as u32),
        live(c, valid, k),
    ensures
        live(c, valid, k - 1),
{
    assert(c.up[k] == Some((k - 1) as u32));
}

/// **The gate leaves a prefix**: of a chain `0 .. n` it leaves `0 .. t`.
pub proof fn lemma_gate_prefix(
    c: GhostCandidates,
    valid: ISet<TensorDataV>,
    kept: Seq<u32>,
    g: Seq<u32>,
)
    requires
        c.wf(),
        kept.len() <= c.len(),
        forall|i: int| 0 <= i < kept.len() ==> #[trigger] kept[i] == i,
        forall|i: int| 0 < i < kept.len() ==> #[trigger] c.up[i] == Some((i - 1) as u32),
        gated(c, valid, kept, g),
    ensures
        g.len() <= kept.len(),
        forall|i: int| 0 <= i < g.len() ==> #[trigger] g[i] == i,
        g.len() == kept.len() ==> g == kept,
{
    reveal(gated);
    reveal(GhostCandidates::wf);
    let n = kept.len() as int;
    if n > 0 {
        assert(kept[n - 1] == n - 1);
    }
    assert(n <= u32::MAX + 1);
    assert forall|y: u32| #[trigger] kept.contains(y) <==> y < n by {
        if y < n {
            assert(kept[y as int] == y);
        }
    }
    assert forall|y: u32| #[trigger] g.contains(y) && y > 0 implies g.contains((y - 1) as u32) by {
        assert(kept.contains(y) && live(c, valid, y as int));
        lemma_live_down(c, valid, n, y as int);
        assert(kept.contains((y - 1) as u32));
    }
    assert forall|i: int| 0 <= i < g.len() implies #[trigger] g[i] == i by {
        lemma_gate_index(g, i);
    }
    if g.len() > n {
        assert(g.contains(g[n]));
        assert(g[n] == n);
    }
    if g.len() == n {
        assert(g =~= kept);
    }
}

/// In an increasing sequence that has the predecessor of each of its elements but 0, element `i` is
/// `i`.
proof fn lemma_gate_index(g: Seq<u32>, i: int)
    requires
        0 <= i < g.len(),
        forall|a: int, b: int| 0 <= a < b < g.len() ==> #[trigger] g[a] < #[trigger] g[b],
        forall|y: u32| #[trigger] g.contains(y) && y > 0 ==> g.contains((y - 1) as u32),
    ensures
        g[i] == i,
    decreases i,
{
    if g[i] > 0 {
        assert(g.contains(g[i]));
        let y = (g[i] - 1) as u32;
        assert(g.contains(y));
        let j = choose|j: int| 0 <= j < g.len() && g[j] == y;
        if j > i {
            assert(g[i] < g[j]);
        }
        assert(j < i);
        lemma_gate_index(g, i - 1);
        if j < i - 1 {
            assert(g[j] < g[i - 1]);
        }
        assert(g[i - 1] < g[i]);
    } else if i > 0 {
        assert(g[i - 1] < g[i]);
    }
}

/// What a token rule's commit and feed rules give for an entry with candidates: the kept steps are
/// a chain `0 .. n` (`n >= 1`) with one branch at its end, each kept step after the first follows
/// the one before and was fed its output, and the first is fed the committed output if fed at all.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
pub open spec fn chain_commit(c: GhostCandidates, a: GhostAdvance) -> bool {
    &&& a.kept.len() >= 1
    &&& forall|i: int| 0 <= i < a.kept.len() ==> #[trigger] a.kept[i] == i
    &&& a.next.len() == 1
    &&& a.next[0].candidate == a.kept.len() - 1
    &&& forall|i: int|
        0 < i < a.kept.len() ==> #[trigger] c.up[i] == Some((i - 1) as u32) && (c.fed matches Some(
            f,
        ) && same_words(f[i], c.outs[i - 1]))
    &&& c.fed matches Some(f) ==> f.len() >= 1 && c.last.len() >= 1 && c.last[0] is Some
        && same_words(c.last[0]->0, f[0])
}

/// The first candidate of an entry goes on from the request's last entry, which can be gone on from
/// only at its last step.
proof fn lemma_first_goes_on<S>(x: RuleShape, w: Served, h: Deliveries<S>, s: Delivered<S>) -> (i0:
    int)
    requires
        stream_ok(x, w, h),
        delivered(x, w, h, s),
        s.judged matches Some(y) && y.advance.kept.len() > 0,
    ensures
        just_before(h.push(s), i0, h.len() as int),
        h[i0].commit.steps.len() > 0,
        s.goes_on_from(w.r.step_graph, last_step(h[i0]), x.links.across),
        follows(w.r.step_graph, s.judged->0.c.steps[0], last_step(h[i0]), x.links.across),
        keeps_parents(w.r.step_graph, s.judged->0.c.steps[0], last_step(h[i0]), x.links.kept),
        s.judged->0.c.last[0] == Some(last_out(h[i0])),
{
    reveal(delivered::<()>);
    reveal(GhostCandidates::wf);
    reveal(selection_ok);
    reveal(linked::<()>);
    reveal(linked_at::<()>);
    reveal(from_branch::<()>);
    reveal(ended::<()>);
    reveal(Delivered::<_>::goes_on_from);
    let c = s.judged->0.c;
    let advance = s.judged->0.advance;
    let l = x.links;
    let n = h.len() as int;
    assert(c.wf());
    assert(selection_ok(c, advance));
    assert(advance.kept[0] < c.len());
    assert(c.len() >= 1);
    assert(c.up[0] is None) by {
        if c.up[0] is Some {
            assert(c.up[0]->0 < 0);
        }
    }
    assert(linked_at(w.r.step_graph, l, h, c, 0));
    let i0 = choose|i0: int| from_branch(w.r.step_graph, l, h, c, 0, i0);
    assert(from_branch(w.r.step_graph, l, h, c, 0, i0));
    assert(c.req == s.req);
    assert(h[i0].req == s.req);
    assert(entry_ok(x, w, h, i0));
    if h[i0].commit.steps.len() == 0 {
        assert(h[i0].stopped());
        assert(ended(h, s.req));
    }
    if h[i0].stopped() {
        assert(ended(h, s.req));
    }
    assert(link_ok(x, w, h, i0));
    let b = choose|b: int|
        0 <= b < h[i0].branches().len() && follows(
            w.r.step_graph,
            c.steps[0],
            (#[trigger] h[i0].branches()[b]).0,
            l.across,
        ) && keeps_parents(w.r.step_graph, c.steps[0], h[i0].branches()[b].0, l.kept) && c.last[0]
            == Some(h[i0].branches()[b].1) && forall|i2: int|
            i0 < i2 < h.len() && (#[trigger] h[i2]).req == c.req ==> !h[i2].goes_on_from(
                w.r.step_graph,
                h[i0].branches()[b].0,
                l.across,
            );
    assert(b == 0);
    if exists|k: int| i0 < k < n && (#[trigger] h[k]).req == s.req {
        let k = choose|k: int| i0 < k < n && (#[trigger] h[k]).req == s.req;
        lemma_open_branch_is_last(x, w, h, i0, k);
    }
    let h2 = h.push(s);
    assert forall|k: int| i0 < k < n implies (#[trigger] h2[k]).req != h2[n].req by {
        assert(h2[k] == h[k]);
    }
    let j = 0int;
    assert(s.goes_on_from(w.r.step_graph, last_step(h[i0]), l.across));
    i0
}

/// An entry for a request's first output links into the history: its one step is the request's
/// first output step.
proof fn lemma_new_link_input<S>(x: RuleShape, w: Served, h: Deliveries<S>, s: Delivered<S>)
    requires
        delivered(x, w, h, s),
        s.judged is None,
    ensures
        link_ok(x, w, h.push(s), h.len() as int),
{
    reveal(commit_ran::<()>);
    reveal(delivered::<()>);
    let h2 = h.push(s);
    let n = h.len() as int;
    assert(h2[n] == s);
    assert(s.branches() =~= seq![(s.commit.steps[0], s.commit.outs[0])]);
    assert(steps_of(s) == s.commit.steps);
    assert forall|k: int| 0 <= k < s.commit.steps.len() implies steps_of(s).contains(
        #[trigger] s.commit.steps[k],
    ) by {}
    assert forall|j: int| 0 <= j < steps_of(s).len() implies in_invocation(
        w.r,
        s.record as int,
        #[trigger] steps_of(s)[j],
    ) by {}
    assert forall|k: int| 0 <= k < n implies (#[trigger] h2[k]).req != s.req by {
        assert(h2[k] == h[k]);
    }
}

/// In an entry with candidates, each step after the first follows the one before and was fed its
/// output.
proof fn lemma_new_within<S>(x: RuleShape, w: Served, h: Deliveries<S>, s: Delivered<S>)
    requires
        delivered(x, w, h, s),
        s.judged matches Some(y) && chain_commit(y.c, y.advance) && forall|k: int|
            0 <= k < y.through.len() ==> #[trigger] y.through[k] == k,
    ensures
        within_chain(x.links, w, s),
{
    reveal(chain_commit);
    reveal(delivered::<()>);
    reveal(GhostCandidates::wf);
    reveal(gated);
    reveal(linked::<()>);
    reveal(linked_at::<()>);
    reveal(fed_ok);
    let c = s.judged->0.c;
    let advance = s.judged->0.advance;
    let through = s.judged->0.through;
    let l = x.links;
    assert forall|k: int| 0 < k < s.commit.steps.len() implies on_stage(w, l, s.commit.steps[k])
        && follows(w.r.step_graph, #[trigger] s.commit.steps[k], s.commit.steps[k - 1], l.within)
        && keeps_parents(w.r.step_graph, s.commit.steps[k], s.commit.steps[k - 1], l.kept) && (l.fed
        ==> fed_with(w, l, s.commit.steps[k], s.commit.steps[k - 1], s.commit.outs[k - 1])) by {
        assert(s.commit.steps.len() == through.len());
        assert(through[k] == k && through[k - 1] == k - 1);
        assert(through.contains(through[k]));
        assert(advance.kept.contains(through[k]));
        let jj = choose|jj: int| 0 <= jj < advance.kept.len() && advance.kept[jj] == through[k];
        assert(advance.kept[jj] == jj);
        assert(advance.kept[k] == k);
        assert(c.up[k] == Some((k - 1) as u32));
        assert(linked_at(w.r.step_graph, l, h, c, k));
        assert(fed_at(w.sem, w.r, l, c, k));
        if l.fed {
            let f = c.fed->0;
            lemma_same_words_meaning(f[k], c.outs[k - 1], w.sem.codecs);
        }
    }
}

/// An entry with candidates links into the history if the gate let at least one step through.
proof fn lemma_new_link_candidates<S>(x: RuleShape, w: Served, h: Deliveries<S>, s: Delivered<S>)
    requires
        stream_ok(x, w, h),
        delivered(x, w, h, s),
        s.judged matches Some(y) && chain_commit(y.c, y.advance),
        s.commit.steps.len() > 0,
    ensures
        link_ok(x, w, h.push(s), h.len() as int),
{
    reveal(chain_commit);
    reveal(selection_ok);
    reveal(delivered::<()>);
    reveal(GhostCandidates::wf);
    reveal(fed_ok);
    let h2 = h.push(s);
    let n = h.len() as int;
    assert(h2[n] == s);
    let c = s.judged->0.c;
    let advance = s.judged->0.advance;
    let through = s.judged->0.through;
    let l = x.links;
    lemma_gate_prefix(c, x.valid, advance.kept, through);
    assert forall|k: int| 0 <= k < s.commit.steps.len() implies steps_of(s).contains(
        #[trigger] s.commit.steps[k],
    ) by {
        assert(steps_of(s)[k] == c.steps[k]);
    }
    lemma_new_within(x, w, h, s);
    if !s.stopped() {
        assert(through == advance.kept);
        assert(s.branches() =~= seq![(last_step(s), last_out(s))]);
    }
    let i0 = lemma_first_goes_on(x, w, h, s);
    assert(h2[i0] == h[i0]);
    assert(fed_at(w.sem, w.r, l, c, 0));
    if l.fed {
        lemma_same_words_meaning(c.last[0]->0, c.fed->0[0], w.sem.codecs);
    }
    assert(s.commit.steps[0] == c.steps[0]);
    assert(goes_on(l, w, h2, i0, n));
}

/// **Nothing comes after the end**: once an entry ended its request (its cut ended it, at a stop
/// token or the budget, or the gate stopped it), no later entry of the history is of that request.
/// So no client gets a token after a stop token.
pub proof fn lemma_nothing_after_end<S>(x: RuleShape, w: Served, h: Deliveries<S>, i1: int, i2: int)
    requires
        stream_ok(x, w, h),
        0 <= i1 < i2 < h.len(),
        h[i1].cut.ending.ends() || h[i1].stopped(),
    ensures
        h[i2].req != h[i1].req,
{
    reveal(ended::<()>);
    assert(entry_ok(x, w, h, i2));
    if h[i2].req == h[i1].req {
        assert(h.take(i2)[i1] == h[i1]);
    }
}

/// The entry that sent chunk `j` of the log: the first entry up to which the log has more than `j`
/// chunks.
pub closed spec fn source<S>(h: Deliveries<S>, j: int) -> int
    decreases h.len(),
{
    if h.len() == 0 || j < sent(h.drop_last()).len() {
        if h.len() == 0 {
            0
        } else {
            source(h.drop_last(), j)
        }
    } else {
        h.len() - 1
    }
}

/// Chunk `j1` of the log was sent by entry `source(h, j1)`, and a later chunk by a later entry.
proof fn lemma_source<S>(h: Deliveries<S>, j1: int, j2: int)
    requires
        0 <= j1 <= j2 < sent(h).len(),
    ensures
        0 <= source(h, j1) < h.len(),
        h[source(h, j1)].cut.chunk == Some(sent(h)[j1].1),
        h[source(h, j1)].req == sent(h)[j1].0,
        j1 < j2 ==> source(h, j1) < source(h, j2),
    decreases h.len(),
{
    let p = h.drop_last();
    lemma_sent_push(p, h.last());
    assert(h =~= p.push(h.last()));
    if j2 < sent(p).len() {
        lemma_source(p, j1, j2);
    } else if j1 < sent(p).len() {
        lemma_source(p, j1, j1);
    }
}

/// **Refused: a token after the stop token.** No history with the token stream's invariant sends a
/// log in which a request gets a chunk with one of its stop tokens and then another chunk.
pub proof fn lemma_refuses_chunk_after_stop<S>(
    x: RuleShape,
    w: Served,
    h: Deliveries<S>,
    j1: int,
    j2: int,
    k: int,
)
    requires
        stream_ok(x, w, h),
        0 <= j1 < j2 < sent(h).len(),
        sent(h)[j1].0 == sent(h)[j2].0,
        w.m.contains_key(sent(h)[j1].0),
        0 <= k < sent(h)[j1].1.data.words().len(),
        stops(w.m[sent(h)[j1].0].input).contains(sent(h)[j1].1.data.words()[k]),
    ensures
        false,
{
    lemma_source(h, j1, j2);
    lemma_source(h, j2, j2);
    let (i1, i2) = (source(h, j1), source(h, j2));
    assert(entry_ok(x, w, h, i1));
    assert(h[i1].commit.steps.len() > 0);
    lemma_stop_ends(
        h[i1].commit,
        w.m[h[i1].req].input,
        delivered_steps(h.take(i1), h[i1].req),
        h[i1].cut,
        k,
    );
    lemma_nothing_after_end(x, w, h, i1, i2);
}

/// How many tokens request `q` got in the log, over all its chunks.
pub closed spec fn tokens_sent(log: OutputLog, q: ReqId) -> nat
    decreases log.len(),
{
    if log.len() == 0 {
        0
    } else {
        tokens_sent(log.drop_last(), q) + if log.last().0 == q {
            log.last().1.data.words().len()
        } else {
            0
        }
    }
}

/// One more entry adds the number of its chunk's tokens, if it has a chunk, to its request's count.
proof fn lemma_tokens_push<S>(h: Deliveries<S>, s: Delivered<S>, q: ReqId)
    ensures
        tokens_sent(sent(h.push(s)), q) == tokens_sent(sent(h), q) + if s.req == q
            && s.cut.chunk is Some {
            s.cut.chunk->0.data.words().len()
        } else {
            0
        },
{
    lemma_sent_push(h, s);
    if s.cut.chunk is Some {
        assert(sent(h.push(s)).drop_last() =~= sent(h));
    } else {
        assert(sent(h.push(s)) =~= sent(h));
    }
}

/// Until request `q` ends, the log has as many tokens for it as outputs were delivered to it.
proof fn lemma_tokens_counted<S>(x: RuleShape, w: Served, h: Deliveries<S>, q: ReqId, k: int)
    requires
        stream_ok(x, w, h),
        0 <= k <= h.len(),
        !ended(h.take(k), q),
    ensures
        tokens_sent(sent(h.take(k)), q) == delivered_steps(h.take(k), q),
    decreases k,
{
    reveal(ended::<()>);
    reveal(delivered_steps::<()>);
    if k == 0 {
        assert(h.take(0) =~= Seq::<Delivered<S>>::empty());
    } else {
        let p = h.take(k - 1);
        let s = h[k - 1];
        assert(h.take(k) =~= p.push(s));
        assert(h.take(k).drop_last() =~= p);
        assert(!ended(p, q)) by {
            if ended(p, q) {
                let i = choose|i: int|
                    0 <= i < p.len() && (#[trigger] p[i]).req == q && (p[i].cut.ending.ends()
                        || p[i].stopped());
                assert(h.take(k)[i] == p[i]);
            }
        }
        lemma_tokens_counted(x, w, h, q, k - 1);
        lemma_tokens_push(p, s, q);
        if s.req == q {
            assert(h.take(k)[k - 1] == s);
            assert(!s.cut.ending.done() && !s.stopped());
            assert(entry_ok(x, w, h, k - 1));
            assert(s.commit.steps.len() > 0);
            assert(h.take(k - 1) == p);
            lemma_cut_open(s.commit, w.m[q].input, delivered_steps(p, q), s.cut);
        }
        assert(h.take(k).last() == s);
    }
}

/// **The empty history** has the token stream's invariant.
pub proof fn lemma_stream_init<S>(x: RuleShape, w: Served)
    ensures
        stream_ok(x, w, Seq::<Delivered<S>>::empty()),
{
}

/// **Appending an entry keeps the invariant**, if the entry satisfies the token rules' commit rule
/// and its cut is the token cut.
pub proof fn lemma_stream_append<S>(x: RuleShape, w: Served, h: Deliveries<S>, s: Delivered<S>)
    requires
        stream_ok(x, w, h),
        delivered(x, w, h, s),
        s.judged matches Some(y) ==> chain_commit(y.c, y.advance),
        s.commit.steps.len() > 0 ==> token_cut_ok(
            s.commit,
            w.m[s.req].input,
            delivered_steps(h, s.req),
            s.cut,
        ),
    ensures
        stream_ok(x, w, h.push(s)),
{
    reveal(entry_owned::<()>);
    reveal(delivered::<()>);
    reveal(gated);
    reveal(chain_commit);
    let h2 = h.push(s);
    let n = h.len() as int;
    assert(h2.take(n) =~= h);
    assert forall|i: int| 0 <= i < h2.len() implies #[trigger] entry_ok(x, w, h2, i) by {
        if i < n {
            lemma_earlier_kept(x, w, h, s, i);
        } else if s.commit.steps.len() == 0 {
            let y = s.judged->0;
            assert(y.advance.kept.len() >= 1);
            assert(y.through.len() == 0);
            assert(y.through != y.advance.kept);
        } else if s.judged is Some {
            lemma_new_link_candidates(x, w, h, s);
        } else {
            lemma_new_link_input(x, w, h, s);
        }
    }
}

/// Every entry is of a request in the request table.
pub proof fn lemma_stream_requests<S>(x: RuleShape, w: Served, h: Deliveries<S>, i: int)
    requires
        stream_ok(x, w, h),
        0 <= i < h.len(),
    ensures
        w.m.contains_key(h[i].req),
{
    assert(entry_ok(x, w, h, i));
}

/// **If each entry so far has at most one step, so does the history with one more entry** that has
/// at most one candidate.
pub proof fn lemma_alone_append<S>(x: RuleShape, w: Served, h: Deliveries<S>, s: Delivered<S>)
    requires
        steps_alone(h),
        delivered(x, w, h, s),
        s.judged matches Some(y) ==> y.c.len() == 1 && y.advance.kept.len() >= 1,
    ensures
        steps_alone(h.push(s)),
{
    reveal(steps_alone::<()>);
    reveal(delivered::<()>);
    reveal(selection_ok);
    reveal(gated);
    if let Some(y) = s.judged {
        let (kept, g) = (y.advance.kept, y.through);
        assert(kept[0] == 0);
        assert(kept.len() == 1) by {
            if kept.len() > 1 {
                assert(kept[0] < kept[1] && kept[1] < y.c.len());
            }
        }
        assert forall|i: int| 0 <= i < g.len() implies #[trigger] g[i] == 0 by {
            assert(g.contains(g[i]));
            assert(kept.contains(g[i]));
        }
        assert(g.len() <= 1) by {
            if g.len() > 1 {
                assert(g[0] < g[1]);
            }
        }
    }
    let h2 = h.push(s);
    assert forall|i: int| 0 <= i < h2.len() implies (#[trigger] h2[i]).commit.steps.len() <= 1 by {
        if i < h.len() {
            assert(h2[i] == h[i]);
        }
    }
}

/// **Extending the run keeps the invariant.**
pub proof fn lemma_stream_extend<S>(x: RuleShape, w: Served, w2: Served, h: Deliveries<S>)
    requires
        stream_ok(x, w, h),
        w2.sem == w.sem,
        run_extends(w.r, w2.r),
        requests_kept(w.m, w2.m),
    ensures
        stream_ok(x, w2, h),
{
    reveal(requests_kept);
    assert forall|i: int| 0 <= i < h.len() implies #[trigger] entry_ok(x, w2, h, i) by {
        assert(entry_ok(x, w, h, i));
        assert(w.m.contains_key(h[i].req));
        lemma_entry_extended(x, w, w2, h, i);
    }
}

/// **Cutting the run keeps the invariant**, if every step that an entry committed is in the cut
/// run.
pub proof fn lemma_stream_settled<S>(x: RuleShape, w: Served, w2: Served, h: Deliveries<S>, f: nat)
    requires
        stream_ok(x, w, h),
        w2.sem == w.sem,
        run_below(w.r, w2.r, f),
        requests_cut(w.m, w2.m),
        entries_in(h, w2.r.step_graph.steps.len(), w2.m),
    ensures
        stream_ok(x, w2, h),
{
    reveal(requests_cut);
    reveal(entries_in::<()>);
    assert forall|i: int| 0 <= i < h.len() implies #[trigger] entry_ok(x, w2, h, i) by {
        assert(entry_ok(x, w, h, i));
        assert(w2.m.contains_key(h[i].req));
        lemma_entry_settled(x, w, w2, h, i, f);
    }
}

/// No outputs were delivered to a request that has no entry.
proof fn lemma_none_delivered<S>(h: Deliveries<S>, q: ReqId)
    requires
        forall|i: int| 0 <= i < h.len() ==> (#[trigger] h[i]).req != q,
    ensures
        delivered_steps(h, q) == 0,
    decreases h.len(),
{
    reveal_with_fuel(delivered_steps, 2);
    if h.len() > 0 {
        assert(h.last() == h[h.len() - 1]);
        assert forall|i: int| 0 <= i < h.len() - 1 implies (#[trigger] h.drop_last()[i]).req
            != q by {
            assert(h.drop_last()[i] == h[i]);
        }
        lemma_none_delivered(h.drop_last(), q);
    }
}

/// A rule that keeps only the edges of its kinds of auxiliary input goes on over its input edge,
/// and that edge is not one of them.
proof fn lemma_input_edge_plain(g: OperatorGraph, l: LinksV)
    requires
        links_ok(g, l) && keeps_values(l),
    ensures
        l.across == l.within && l.input_edge == l.across && !l.kept.contains(l.across),
{
    lemma_fed_one_edge(g, l);
    reveal(links_ok);
    reveal(aux_input_kinds_ok);
    reveal(keeps_values);
    assert forall|e: EdgeId| #[trigger] l.kept.contains(e) implies e != l.input_edge && e
        != l.across by {
        let k = choose|k: int| 0 <= k < l.kept.len() && l.kept[k] == e;
        assert(aux_input_edge(l, l.kept[k]));
        let j = choose|j: int|
            0 <= j < l.aux_input_kinds.len() && (#[trigger] l.aux_input_kinds[j]).edge == e;
        assert(value_edge_ok(g, l, l.aux_input_kinds[j]));
    }
}

/// **On the edge of a kind of auxiliary input, a committed step has no parent, or one that holds an
/// auxiliary input of the request**. The first output step is the prompt's last row, for which the
/// request map says this, and each later step keeps the parent of the one before it.
proof fn lemma_kept_value_parent<S>(
    x: RuleShape,
    w: Served,
    h: Deliveries<S>,
    i: int,
    j: int,
    e: EdgeId,
)
    requires
        stream_ok(x, w, h),
        starts_placed(w, x.links) && x.links.input_first,
        0 <= i < h.len() && 0 <= j < h[i].commit.steps.len(),
        x.links.kept.contains(e) && aux_input_edge(x.links, e),
    ensures
        parent(w.r.step_graph, h[i].commit.steps[j], e) matches Some(p) ==> holds_aux_input(
            w,
            x.links,
            w.m[h[i].req].input,
            p,
        ),
    decreases i, j,
{
    let (l, s, q) = (x.links, h[i].commit.steps[j], h[i].req);
    assert(entry_ok(x, w, h, i));
    assert(h[i].commit.steps.len() > 0);
    assert(link_ok(x, w, h, i));
    let k = choose|k: int| 0 <= k < l.kept.len() && l.kept[k] == e;
    if j > 0 {
        lemma_kept_value_parent(x, w, h, i, j - 1, e);
        assert(within_chain(l, w, h[i]));
        assert(h[i].commit.steps[j] == s);
        reveal(keeps_parents);
        assert(parent(w.r.step_graph, s, l.kept[k]) == parent(
            w.r.step_graph,
            h[i].commit.steps[j - 1],
            l.kept[k],
        ));
    } else if s == StepId(w.m[q].first_out) {
        lemma_last_input_in_chain(w, l, q);
        lemma_start_value(w, l, q, s, e);
    } else {
        let i0 = choose|i0: int| #[trigger] just_before(h, i0, i) && goes_on(l, w, h, i0, i);
        assert(just_before(h, i0, i) && goes_on(l, w, h, i0, i));
        assert(entry_ok(x, w, h, i0));
        if h[i0].commit.steps.len() == 0 {
            reveal(ended::<()>);
            assert(h.take(i)[i0] == h[i0]);
            assert(ended(h.take(i), q));
        }
        lemma_kept_value_parent(x, w, h, i0, h[i0].commit.steps.len() - 1, e);
        reveal(keeps_parents);
        assert(parent(w.r.step_graph, s, l.kept[k]) == parent(
            w.r.step_graph,
            last_step(h[i0]),
            l.kept[k],
        ));
    }
}

/// Step `s`, which follows a step that entry `i0` committed, goes on from a kept step. If the rule
/// feeds tokens, `s` was fed a token of its own request.
proof fn lemma_follows_kept<S>(
    x: RuleShape,
    w: Served,
    h: Deliveries<S>,
    g: OperatorGraph,
    i0: int,
    k: int,
    s: StepId,
)
    requires
        0 <= i0 < h.len() && 0 <= k < h[i0].commit.steps.len(),
        h[i0].commit.steps.len() == h[i0].commit.outs.len(),
        commit_ran(w.sem, w.r, x.links.output, h[i0]),
        steps_owned(w.m, h) && w.m.contains_key(h[i0].req),
        links_ok(g, x.links) && keeps_values(x.links),
        forall|e: EdgeId| #[trigger]
            x.links.kept.contains(e) ==> aux_input_edge(x.links, e) && (parent(
                w.r.step_graph,
                s,
                e,
            ) matches Some(p) ==> holds_aux_input(w, x.links, w.m[h[i0].req].input, p)),
        on_stage(w, x.links, s),
        follows(w.r.step_graph, s, h[i0].commit.steps[k], x.links.input_edge),
        x.links.fed ==> fed_with(w, x.links, s, h[i0].commit.steps[k], h[i0].commit.outs[k]),
    ensures
        x.links.fed ==> fed_from_emitted(w, x.links, h[i0].req, s),
        goes_on_kept(w, x.links, h, h[i0].req, s),
{
    let (l, q, p) = (x.links, h[i0].req, h[i0].commit.steps[k]);
    lemma_kept_by(h, i0, k);
    lemma_input_edge_plain(g, l);
    assert(goes_on_kept(w, l, h, q, s)) by {
        reveal(goes_on_among);
        reveal(links_ok);
        reveal(device_feed_ok);
    }
    if l.fed {
        assert(w.m[q].own.contains(p)) by {
            reveal(steps_owned::<()>);
            reveal(entry_owned::<()>);
            assert(entry_owned(w.m, h[i0]));
        }
        assert(emitted_at(w.sem, w.r, h[i0].record, p, l.output, h[i0].commit.outs[k])) by {
            reveal(commit_ran::<()>);
        }
        lemma_emitted_for(w, l, q, p, h[i0].record, h[i0].commit.outs[k]);
    }
}

/// The first step of an entry that goes on from entry `i0` follows the last step that `i0`
/// committed, and was fed that step's output if the rule feeds tokens.
proof fn lemma_goes_on_from_last<S>(l: LinksV, w: Served, h: Deliveries<S>, i0: int, i: int)
    requires
        goes_on(l, w, h, i0, i),
    ensures
        on_stage(w, l, h[i].commit.steps[0]),
        follows(w.r.step_graph, h[i].commit.steps[0], last_step(h[i0]), l.across),
        l.fed ==> fed_with(w, l, h[i].commit.steps[0], last_step(h[i0]), last_out(h[i0])),
{
}

/// Each step of an entry after its first is of the stage of the steps that go on, follows the one
/// before it, and was fed that step's output if the rule feeds tokens.
proof fn lemma_within_fed<S>(l: LinksV, w: Served, s: Delivered<S>, k: int)
    requires
        within_chain(l, w, s) && 0 < k < s.commit.steps.len(),
    ensures
        on_stage(w, l, s.commit.steps[k]) && follows(
            w.r.step_graph,
            s.commit.steps[k],
            s.commit.steps[k - 1],
            l.within,
        ),
        l.fed ==> fed_with(w, l, s.commit.steps[k], s.commit.steps[k - 1], s.commit.outs[k - 1]),
{
}

/// **Each token that a committed step was fed is the output before it, of the same request**
/// (`committed_fed_ok`), **and each such step goes on from a step that was kept**
/// (`committed_closed`), for a rule that keeps any number of steps a record. The second also holds
/// for a rule that reads the output through a window: `links_ok` says that all of its steps go on
/// over one edge.
pub proof fn lemma_stream_fed<S>(x: RuleShape, w: Served, h: Deliveries<S>, g: OperatorGraph)
    requires
        stream_ok(x, w, h),
        links_ok(g, x.links) && keeps_values(x.links) && x.links.input_first,
        starts_placed(w, x.links),
        steps_owned(w.m, h),
    ensures
        x.links.fed ==> committed_fed_ok(w, x.links, h),
        committed_closed(w, x.links, h),
{
    let l = x.links;
    lemma_fed_one_edge(g, l);
    lemma_input_edge_plain(g, l);
    assert forall|i: int, j: int|
        #![trigger h[i].commit.steps[j]]
        0 <= i < h.len() && 0 <= j < h[i].commit.steps.len() implies {
        let (q, s) = (h[i].req, h[i].commit.steps[j]);
        chain_of(w.r, l, w.m[q]).contains(s) || (l.fed ==> fed_from_emitted(w, l, q, s))
            && goes_on_kept(w, l, h, q, s)
    } by {
        let (e, s) = (h[i], h[i].commit.steps[j]);
        assert(entry_ok(x, w, h, i));
        assert(link_ok(x, w, h, i));
        assert forall|e: EdgeId| #[trigger] l.kept.contains(e) implies aux_input_edge(l, e) && (
        parent(w.r.step_graph, s, e) matches Some(p) ==> holds_aux_input(
            w,
            l,
            w.m[h[i].req].input,
            p,
        )) by {
            let k = choose|k: int| 0 <= k < l.kept.len() && l.kept[k] == e;
            reveal(keeps_values);
            assert(aux_input_edge(l, l.kept[k]));
            lemma_kept_value_parent(x, w, h, i, j, e);
        }
        if j > 0 {
            assert(e.commit.steps[j] == s);
            lemma_within_fed(l, w, e, j);
            lemma_follows_kept(x, w, h, g, i, j - 1, s);
        } else if s == StepId(w.m[e.req].first_out) {
            lemma_last_input_in_chain(w, l, e.req);
        } else {
            let i0 = choose|i0: int| #[trigger] just_before(h, i0, i) && goes_on(l, w, h, i0, i);
            assert(just_before(h, i0, i) && goes_on(l, w, h, i0, i));
            assert(entry_ok(x, w, h, i0));
            if h[i0].commit.steps.len() == 0 {
                reveal(ended::<()>);
                assert(h.take(i)[i0] == h[i0]);
                assert(ended(h.take(i), e.req));
            }
            assert(link_ok(x, w, h, i0));
            lemma_goes_on_from_last(l, w, h, i0, i);
            lemma_follows_kept(x, w, h, g, i0, h[i0].commit.steps.len() - 1, s);
        }
    }
    reveal(committed_fed_ok);
    reveal(committed_closed);
}

/// No step is committed twice, neither in one entry nor in two.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
pub open spec fn steps_once<S>(h: Deliveries<S>) -> bool {
    forall|i: int, j: int, i2: int, j2: int|
        #![trigger h[i].commit.steps[j], h[i2].commit.steps[j2]]
        0 <= i < h.len() && 0 <= j < h[i].commit.steps.len() && 0 <= i2 < h.len() && 0 <= j2
            < h[i2].commit.steps.len() && h[i].commit.steps[j] == h[i2].commit.steps[j2] ==> i == i2
            && j == j2
}

/// Within an entry each step has a higher number than the one before it: steps are numbered in the
/// order in which they were made.
proof fn lemma_rises_within<S>(x: RuleShape, w: Served, h: Deliveries<S>, i: int, a: int, b: int)
    requires
        link_ok(x, w, h, i) && step_graph_wf(w.r.step_graph),
        0 <= a <= b < h[i].commit.steps.len(),
    ensures
        a < b ==> h[i].commit.steps[a].0 < h[i].commit.steps[b].0,
    decreases b - a,
{
    if a < b {
        lemma_rises_within(x, w, h, i, a, b - 1);
        let (s, p) = (h[i].commit.steps[b], h[i].commit.steps[b - 1]);
        assert(within_chain(x.links, w, h[i]));
        assert(on_stage(w, x.links, s) && follows(w.r.step_graph, s, p, x.links.within));
        // Every parent comes before its child (`step_graph_wf`).
        assert(parent(w.r.step_graph, s, x.links.within) == Some(p));
        assert(w.r.step_graph.steps[s.0 as int].parents.contains_key(x.links.within)
            && w.r.step_graph.steps[s.0 as int].parents[x.links.within] == p);
        assert(p.0 < s.0);
    }
}

/// The first step of an entry has a higher number than the last step of every earlier entry of its
/// request.
proof fn lemma_rises_between<S>(x: RuleShape, w: Served, h: Deliveries<S>, i: int, i2: int)
    requires
        stream_ok(x, w, h) && step_graph_wf(w.r.step_graph),
        0 <= i < i2 < h.len() && h[i].req == h[i2].req,
        h[i2].commit.steps.len() > 0,
    ensures
        h[i].commit.steps.len() > 0 && last_step(h[i]).0 < h[i2].commit.steps[0].0,
    decreases i2 - i,
{
    assert(entry_ok(x, w, h, i2) && link_ok(x, w, h, i2));
    let i0 = choose|i0: int| #[trigger] just_before(h, i0, i2) && goes_on(x.links, w, h, i0, i2);
    assert(just_before(h, i0, i2) && goes_on(x.links, w, h, i0, i2));
    assert(entry_ok(x, w, h, i0));
    if h[i0].commit.steps.len() == 0 {
        reveal(ended::<()>);
        assert(h.take(i2)[i0] == h[i0]);
        assert(ended(h.take(i2), h[i2].req));
    }
    assert(last_step(h[i0]).0 < h[i2].commit.steps[0].0);
    if i < i0 {
        lemma_rises_between(x, w, h, i, i0);
        lemma_rises_within(x, w, h, i0, 0, h[i0].commit.steps.len() - 1);
    }
}

/// **No step is kept twice** (`steps_once`), for a rule that keeps any number of steps a record: so
/// a client gets the token of a step once. This is proved of the token stream alone;
/// `StepRule::lemma_committed_fed` does not require it of every rule.
pub proof fn lemma_stream_once<S>(x: RuleShape, w: Served, h: Deliveries<S>)
    requires
        stream_ok(x, w, h) && step_graph_wf(w.r.step_graph),
        request_map_ok(w, x.links) && steps_owned(w.m, h),
    ensures
        steps_once(h),
{
    reveal(steps_once);
    assert forall|i: int, j: int, i2: int, j2: int|
        #![trigger h[i].commit.steps[j], h[i2].commit.steps[j2]]
        0 <= i < h.len() && 0 <= j < h[i].commit.steps.len() && 0 <= i2 < h.len() && 0 <= j2
            < h[i2].commit.steps.len() && h[i].commit.steps[j] == h[i2].commit.steps[j2] implies i
        == i2 && j == j2 by {
        assert(entry_ok(x, w, h, i) && entry_ok(x, w, h, i2));
        assert(h[i].req == h[i2].req) by {
            reveal(request_map_ok);
            reveal(steps_owned::<()>);
            reveal(entry_owned::<()>);
            assert(entry_owned(w.m, h[i]) && entry_owned(w.m, h[i2]));
            assert(w.m[h[i].req].own.contains(h[i].commit.steps[j]) && w.m[h[i2].req].own.contains(
                h[i2].commit.steps[j2],
            ));
        }
        if i < i2 {
            lemma_later_entry(x, w, h, i, j, i2, j2);
        } else if i2 < i {
            lemma_later_entry(x, w, h, i2, j2, i, j);
        } else if j < j2 {
            lemma_rises_within(x, w, h, i, j, j2);
        } else if j2 < j {
            lemma_rises_within(x, w, h, i, j2, j);
        }
    }
}

/// Each step of a later entry of a request has a higher number than each step of an earlier one.
proof fn lemma_later_entry<S>(
    x: RuleShape,
    w: Served,
    h: Deliveries<S>,
    i: int,
    j: int,
    i2: int,
    j2: int,
)
    requires
        stream_ok(x, w, h) && step_graph_wf(w.r.step_graph),
        0 <= i < i2 < h.len() && h[i].req == h[i2].req,
        0 <= j < h[i].commit.steps.len() && 0 <= j2 < h[i2].commit.steps.len(),
    ensures
        h[i].commit.steps[j].0 < h[i2].commit.steps[j2].0,
{
    // Only the names of these predicates are needed here. Unfolded, `link_ok`'s quantifiers over
    // all steps would be most of the proof's cost.
    hide(link_ok::<()>);
    hide(cut_links::<()>);
    hide(step_graph_wf);
    assert(entry_ok(x, w, h, i) && entry_ok(x, w, h, i2));
    assert(link_ok(x, w, h, i) && link_ok(x, w, h, i2));
    lemma_rises_between(x, w, h, i, i2);
    lemma_rises_within(x, w, h, i, j, h[i].commit.steps.len() - 1);
    lemma_rises_within(x, w, h, i2, 0, j2);
}

/// **A history of first outputs is valid**: one entry a request, each its request's first output
/// step, which ran and was emitted, with a valid output and its token cut. For a reader outside
/// this module that shows this of a concrete run.
pub proof fn lemma_first_outputs<S>(x: RuleShape, w: Served, h: Deliveries<S>)
    requires
        forall|i: int, j: int|
            0 <= i < j < h.len() ==> (#[trigger] h[i]).req != (#[trigger] h[j]).req,
        forall|i: int|
            #![trigger h[i]]
            0 <= i < h.len() ==> {
                &&& w.m.contains_key(h[i].req) && h[i].judged is None
                &&& h[i].commit.steps == seq![StepId(w.m[h[i].req].first_out)]
                &&& h[i].commit.outs.len() == 1 && x.valid.contains(h[i].commit.outs[0])
                &&& commit_ran(w.sem, w.r, x.links.output, h[i])
                &&& token_cut_ok(h[i].commit, w.m[h[i].req].input, 0, h[i].cut)
            },
    ensures
        stream_ok(x, w, h),
{
    reveal(ended::<()>);
    reveal(commit_ran::<()>);
    assert forall|i: int| 0 <= i < h.len() implies #[trigger] entry_ok(x, w, h, i) by {
        let s = h[i];
        assert forall|k: int| 0 <= k < i implies (#[trigger] h.take(i)[k]).req != s.req by {
            assert(h.take(i)[k] == h[k]);
        }
        lemma_none_delivered(h.take(i), s.req);
        assert(in_invocation(w.r, s.record as int, s.commit.steps[0]));
        assert(s.branches()[0] == (last_step(s), last_out(s)));
        assert(link_ok(x, w, h, i));
    }
}

} // verus!
