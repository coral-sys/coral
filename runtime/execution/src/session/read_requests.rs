//! **The requests of the run as the claim reads it** (`lemma_read_requests`): the request map and
//! the rule's leaves of the run up to the last collected record, in which each step that took its
//! token on the device holds the token that the host has read since (`seen_of`).
//!
//! The run as it was does not have them. A page of an answer in the prefix cache is made of steps
//! that took their token on the device, and a later request may go on from it: then its input chain
//! has steps with a feed edge, over which it would read another request's outputs. In the run as it
//! is read those steps stand there like ones that the host gave their tokens.
//!
//! The session knows a part of that run, by the tokens that it learned (`tokens_read::known_run`),
//! and the lineage says the map of that part (`Lineage::lemma_known_run`). A request goes on only
//! from steps whose token was learned, so its input is right there already. What else was read,
//! such as a pick that is no token, comes on top and leaves the map right
//! (`resumption::as_read::map::lemma_map_read`). Without a feed edge the run is read as it was.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::cut_requests::{lemma_cut_requests, lemma_leaves_cut};
#[cfg(verus_keep_ghost)]
use super::premises::{cut_served, rule_checked};
#[cfg(verus_keep_ghost)]
use super::steps_took::reqs_aux_inputs_keyed;
#[cfg(verus_keep_ghost)]
use super::tokens_read::{
    known_run, learned_was_read, lemma_known_parts, lemma_known_run, lemma_rest_read,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{device_feed_ok, links_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{leaves_ok, rule_place, rule_request, rule_requests_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::as_read::{feed_behind, map::lemma_map_read};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::lemma_map_upto;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    lemma_agrees_at, line, map_agrees, record_below,
    requests::{map::values_held, record_below::step_graph_upto},
    run_matches_log_inputs, same_below, schema_links, step_graph_links, Lineage, LineageLog,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{optimized_graph, SemanticsEnv};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{input_node, Emission, Run};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    group_whole, instantiated, is_pad, parent, step_graph_wf, EdgeId, GraphNodeId, StepGraph,
    StepId, ValueId,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{LeafDependence, LinksV};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    chain_of, feed_parent, input_value, leaf_value, requests_before_step, takes_input_token, Depth,
    ReqId, ReqInput, Served,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::{
    fed_by, feed_edge_apart, is_feed, step_seen, word_at, word_over, word_read, TokenSources,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::every_word;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::read_back::{
    lemma_seen_leaf, lemma_seen_rest, lemma_seen_unfed, lemma_word_feed,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{leaf_filled};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{lemma_cut_parts, lemma_invocations_floor};
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::seen_rule::{
    feed_alone_in, feeds_noted, lemma_input_chain_seen, lemma_leaf_value_seen, reads_so, seen_of,
    unfed_depths,
};
use vstd::prelude::*;

verus! {

/// Two runs with the same steps below `m` read the same words there.
proof fn lemma_words_below(r: Run, r2: Run, a: TokenSources, rd: Seq<Emission>, s: StepId, n: nat)
    requires
        s.0 < r.step_graph.steps.len() && s.0 < r2.step_graph.steps.len(),
        r.step_graph.steps[s.0 as int] == r2.step_graph.steps[s.0 as int],
        n <= a.feeds.len(),
    ensures
        word_over(r, a, rd, s, n) == word_over(r2, a, rd, s, n),
        n == a.feeds.len() ==> word_read(r, a, rd, s) == word_read(r2, a, rd, s),
    decreases n,
{
    reveal(word_read);
    if n > 0 {
        lemma_words_below(r, r2, a, rd, s, (n - 1) as nat);
        assert(fed_by(r.step_graph, a, s, n - 1) == fed_by(r2.step_graph, a, s, n - 1));
    }
}

/// **The cut of the known run is the known run of the cut**, for a cut that keeps every output: its
/// steps are the first ones, and at these it holds the same.
proof fn lemma_known_cut(s: Lineage, w: Served, c: Served, a: TokenSources, n: nat)
    requires
        c.r.step_graph == step_graph_upto(w.r.step_graph, n) && n <= w.r.step_graph.steps.len(),
        c.r.ingress == w.r.ingress && c.r.engine_fed == w.r.engine_fed && c.r.emitted
            == w.r.emitted,
    ensures
        ({
            let rd = w.r.emitted;
            let (y, z) = (known_run(s, c.r, a, rd), known_run(s, w.r, a, rd));
            y.step_graph == step_graph_upto(z.step_graph, n) && same_below(z, y, n)
        }),
{
    let rd = w.r.emitted;
    let (y, z) = (known_run(s, c.r, a, rd), known_run(s, w.r, a, rd));
    lemma_known_parts(s, w.r, a, rd);
    lemma_known_parts(s, c.r, a, rd);
    assert forall|x: StepId| x.0 < n implies #[trigger] word_read(c.r, a, rd, x) == word_read(
        w.r,
        a,
        rd,
        x,
    ) && c.r.step_graph.steps[x.0 as int] == w.r.step_graph.steps[x.0 as int] by {
        lemma_words_below(c.r, w.r, a, rd, x, a.feeds.len());
    }
    assert(y.step_graph.steps =~= z.step_graph.steps.take(n as int)) by {
        assert forall|i: int| 0 <= i < n implies #[trigger] y.step_graph.steps[i]
            == z.step_graph.steps[i] by {
            reveal(known_run);
            assert(word_read(c.r, a, rd, StepId(i as nat)) == word_read(
                w.r,
                a,
                rd,
                StepId(i as nat),
            ));
            assert(step_seen(c.r, a, rd, i) == step_seen(w.r, a, rd, i));
        }
    }
    assert(same_below(z, y, n)) by {
        reveal(same_below);
        assert forall|id: ValueId| id.step.0 < n implies {
            &&& #[trigger] y.ingress.contains_key(id) == z.ingress.contains_key(id) && (
            z.ingress.contains_key(id) ==> y.ingress[id] == z.ingress[id])
        } by {
            assert(word_read(c.r, a, rd, id.step) == word_read(w.r, a, rd, id.step));
        }
    }
}

/// **What is asked of the run as it was holds of the run as the session knows it** (`reads_so`,
/// `feed_behind`): it has fewer feed edges, and nothing else that they speak of is another.
proof fn lemma_known_reads(s: Lineage, c: Served, l: LinksV, a: TokenSources)
    requires
        reads_so(c, l, a) && feed_behind(c, l),
    ensures
        ({
            let y = Served { r: known_run(s, c.r, a, c.r.emitted), ..c };
            reads_so(y, l, a) && feed_behind(y, l)
        }),
{
    let (rd, y) = (c.r.emitted, Served { r: known_run(s, c.r, a, c.r.emitted), ..c });
    let (x, d) = (y.r.step_graph, c.r.step_graph);
    lemma_known_parts(s, c.r, a, rd);
    reveal(reads_so);
    assert(is_feed(a, l.feed->0.edge)) by {
        reveal(is_feed);
        assert(a.feeds[0].edge == l.feed->0.edge);
    }
    assert(step_graph_wf(x)) by {
        assert forall|i: int, e: EdgeId|
            0 <= i < x.steps.len() && #[trigger] x.steps[i].parents.contains_key(
                e,
            ) implies x.steps[i].parents[e].0 < i by {
            reveal(known_run);
            assert(x.steps[i] == step_seen(c.r, a, rd, i) || x.steps[i] == d.steps[i]);
            assert(d.steps[i].parents.contains_key(e) && x.steps[i].parents[e]
                == d.steps[i].parents[e]);
        }
        assert forall|t: StepId| t.0 < x.steps.len() implies #[trigger] group_whole(x, t) by {
            assert(group_whole(d, t));
            reveal(group_whole);
            let z = d.steps[t.0 as int].last;
            assert(x.steps[t.0 as int].last == z);
            assert forall|i: int| t.0 < i <= z.0 implies (#[trigger] x.steps[i]).last == z
                && parent(x, StepId(i as nat), x.group) == Some(StepId((i - 1) as nat)) by {
                assert(d.steps[i].last == z);
            }
            assert forall|u: StepId, e: EdgeId| t.0 <= u.0 <= z.0 && e != x.group implies ((
            #[trigger] parent(x, u, e)) matches Some(p) ==> x.steps[p.0 as int].last != z) by {
                if let Some(p) = parent(x, u, e) {
                    assert(parent(d, u, e) == Some(p));
                }
            }
        }
    }
    assert(feeds_noted(y, l)) by {
        assert(feeds_noted(c, l));
        reveal(feeds_noted);
        assert forall|t: StepId| #[trigger]
            feed_parent(x, l, t) is Some implies y.r.engine_fed.contains(
            ValueId { step: t, node: l.input_node },
        ) && y.r.ingress.contains_key(ValueId { step: t, node: l.input_node }) by {
            assert(parent(x, t, l.feed->0.edge) is Some);
            assert(feed_parent(d, l, t) is Some);
        }
    }
    assert(feed_behind(y, l)) by {
        reveal(feed_behind);
        assert(!is_feed(a, l.input_edge)) by {
            reveal(feed_alone_in);
            reveal(feed_edge_apart);
        }
        assert forall|t: StepId| #[trigger] feed_parent(x, l, t) is Some implies feed_parent(
            x,
            l,
            t,
        ) == parent(x, t, l.input_edge) by {
            assert(parent(x, t, l.feed->0.edge) is Some);
            assert(feed_parent(d, l, t) is Some);
            assert(parent(x, t, l.input_edge) == parent(d, t, l.input_edge));
        }
    }
}

/// **The rule's other leaves are right in the run as it is read**: each holds what it held, and the
/// rule's value for it does not hang on the feed edge.
proof fn lemma_leaves_read(
    c: Served,
    l: LinksV,
    a: TokenSources,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
)
    requires
        reads_so(c, l, a) && unfed_depths(a, place, request),
        leaves_ok(c, l, place, request),
    ensures
        leaves_ok(seen_of(c, a), l, place, request),
{
    let (y, g, rd) = (seen_of(c, a), optimized_graph(c.d), c.r.emitted);
    lemma_seen_rest(c.r, a, rd);
    reveal(leaves_ok);
    assert(a.leaf == l.input_node) by {
        reveal(reads_so);
    }
    assert forall|q: ReqId, s: StepId, n: GraphNodeId|
        #![trigger y.m[q].own.contains(s), instantiated(optimized_graph(y.d), y.r.step_graph, ValueId { step: s, node: n })]
        #![trigger chain_of(y.r, l, y.m[q]).contains(s), instantiated(optimized_graph(y.d), y.r.step_graph, ValueId { step: s, node: n })]
        y.m.contains_key(q) && (y.m[q].own.contains(s) || l.marks(n, LeafDependence::ByPlace)
            && chain_of(y.r, l, y.m[q]).contains(s)) && n != l.input_node && instantiated(
            optimized_graph(y.d),
            y.r.step_graph,
            ValueId { step: s, node: n },
        ) && input_node(y.d, n) implies {
        &&& l.marks(n, LeafDependence::ByPlace) || l.marks(n, LeafDependence::ByRequestLocal)
        &&& y.r.ingress.contains_key(ValueId { step: s, node: n })
        &&& leaf_value(y, l, place, request, y.m[q], s, n).meaning(y.sem.codecs) == Some(
            y.r.ingress[ValueId { step: s, node: n }],
        )
    } by {
        let id = ValueId { step: s, node: n };
        lemma_input_chain_seen(c, l, a, c.m[q]);
        lemma_leaf_value_seen(c, l, a, place, request, c.m[q], ValueId { step: s, node: n });
        lemma_seen_leaf(c.r, a, rd, id);
        assert(c.m[q] == y.m[q]);
        assert(instantiated(g, c.r.step_graph, id));
    }
}

/// The steps that hold a value of an auxiliary input hold it in the run as the session knows it.
proof fn lemma_values_known(s: Lineage, c: Served, l: LinksV, a: TokenSources, t: LineageLog)
    requires
        reads_so(c, l, a) && values_held(c, l, t),
    ensures
        values_held(Served { r: known_run(s, c.r, a, c.r.emitted), ..c }, l, t),
{
    let (y, g) = (Served { r: known_run(s, c.r, a, c.r.emitted), ..c }, optimized_graph(c.d));
    lemma_known_parts(s, c.r, a, c.r.emitted);
    reveal(reads_so);
    reveal(feed_alone_in);
    reveal(values_held);
    assert forall|x: StepId| #[trigger]
        is_pad(g, y.r.step_graph, x) == is_pad(g, c.r.step_graph, x) by {}
    assert forall|x: StepId| x.0 < t.steps.len() implies ((#[trigger] line(
        t.steps,
        x,
    )).value matches Some(v) ==> v.kind < l.aux_input_kinds.len() && v.data.shape
        == l.aux_input_kinds[v.kind as int].shape && ({
        let id = ValueId { step: x, node: l.aux_input_kinds[v.kind as int].leaf };
        y.r.ingress.contains_key(id) && v.data.meaning(y.sem.codecs) == Some(y.r.ingress[id])
            && !is_pad(g, y.r.step_graph, x)
    })) by {
        if let Some(v) = line(t.steps, x).value {
            let id = ValueId { step: x, node: l.aux_input_kinds[v.kind as int].leaf };
            assert(id.node != a.leaf);
            assert(y.r.ingress.contains_key(id) == c.r.ingress.contains_key(id));
        }
    }
}

/// Each step of the run that took its token on the device has a value at its input leaf, which the
/// engine put there: its line says so (`Lineage::lemma_filler_given`).
proof fn lemma_fed_filled(s: Lineage, w: Served, l: LinksV, a: TokenSources)
    requires
        s.inv() && schema_links(s.schema()) == step_graph_links(l),
        w.r.step_graph.steps.is_prefix_of(s.step_graph().steps),
        run_matches_log_inputs(
            w.r,
            l,
            w.sem.codecs,
            LineageLog {
                steps: s.requests().steps.take(w.r.step_graph.steps.len() as int),
                reqs: s.requests().reqs,
            },
        ),
        l.feed is Some && a.leaf == l.input_node && a.feeds.len() == 1 && a.feeds[0].edge
            == l.feed->0.edge,
    ensures
        leaf_filled(w.r, a),
{
    let (t, n) = (
        LineageLog {
            steps: s.requests().steps.take(w.r.step_graph.steps.len() as int),
            reqs: s.requests().reqs,
        },
        w.r.step_graph.steps.len(),
    );
    reveal(leaf_filled);
    s.lemma_lines();
    assert forall|x: StepId, i: int|
        0 <= i < a.feeds.len() && #[trigger] fed_by(
            w.r.step_graph,
            a,
            x,
            i,
        ) is Some implies w.r.ingress.contains_key(ValueId { step: x, node: a.leaf }) by {
        assert(x.0 < n && w.r.step_graph.steps[x.0 as int] == s.step_graph().steps.subrange(
            0,
            n as int,
        )[x.0 as int]);
        assert(feed_parent(s.step_graph(), l, x) is Some);
        s.lemma_filler_given(l, x);
        assert(line(t.steps, x) == line(s.requests().steps, x));
        lemma_agrees_at(w.r, l, w.sem.codecs, t, x);
        assert(takes_input_token(w.r, l, x));
    }
}

/// **The requests of the run as it is read are placed right** (`rule_requests_ok`), up to the last
/// collected record `k`: `a` is where the steps of the rule take a token on the device.
pub(super) proof fn lemma_read_requests<O: OpList, R: StepRule<O>>(
    s: Lineage,
    pe: SemanticsEnv,
    w: Served,
    rule: R,
    k: nat,
    a: TokenSources,
)
    requires
        s.inv(),
        schema_links(s.schema()) == step_graph_links(R::links(rule.words())),
        rule_checked::<O, R>(w.d, pe, rule),
        w.r.step_graph.steps.is_prefix_of(s.step_graph().steps) && w.r.step_graph.group == R::links(
            rule.words(),
        ).input_edge,
        run_matches_log_inputs(
            w.r,
            R::links(rule.words()),
            w.sem.codecs,
            LineageLog {
                steps: s.requests().steps.take(w.r.step_graph.steps.len() as int),
                reqs: s.requests().reqs,
            },
        ),
        map_agrees(
            w,
            R::links(rule.words()),
            LineageLog {
                steps: s.requests().steps.take(w.r.step_graph.steps.len() as int),
                reqs: s.requests().reqs,
            },
        ),
        leaves_ok(w, R::links(rule.words()), rule_place::<O, R>(rule), rule_request::<O, R>(rule)),
        forall|q: ReqId| #[trigger]
            w.m.contains_key(q) ==> s.requests().reqs[q].last is Some && (
            s.requests().reqs[q].last->0).0 < w.r.step_graph.steps.len(),
        s.no_group_crosses(cut_served(w, k).r.step_graph.steps.len()),
        values_held(
            w,
            R::links(rule.words()),
            record_below(s.requests(), w.r.step_graph.steps.len()),
        ) && reqs_aux_inputs_keyed(R::links(rule.words()), s.requests()),
        reads_tokens_so(s, w, R::links(rule.words()), k, a),
        R::links(rule.words()).feed is Some ==> unfed_depths(
            a,
            rule_place::<O, R>(rule),
            rule_request::<O, R>(rule),
        ),
    ensures
        rule_requests_ok(seen_of(cut_served(w, k), a), rule),
{
    let (l, cx) = (R::links(rule.words()), w.sem.codecs);
    let (place, request) = (rule_place::<O, R>(rule), rule_request::<O, R>(rule));
    let (c, n) = (cut_served(w, k), cut_served(w, k).r.step_graph.steps.len());
    lemma_cut_parts(w.r, k);
    lemma_invocations_floor(w.r, k + 1);
    lemma_map_upto(w.m, n);
    reveal(reads_tokens_so);
    assert(same_below(w.r, c.r, n)) by {
        reveal(same_below);
    }
    lemma_leaves_cut(w, c, l, place, request, n);
    if l.feed is None {
        lemma_seen_unfed(w.r, a, w.r.emitted);
        lemma_seen_unfed(c.r, a, c.r.emitted);
        assert forall|x: StepId|
            x.0 < w.r.step_graph.steps.len() implies !#[trigger] s.learned().contains(x) by {
            reveal(learned_was_read);
            if word_read(w.r, a, w.r.emitted, x) is Some {
                let _ = lemma_word_feed(w.r, a, w.r.emitted, x);
            }
        }
        s.lemma_nothing_learned(w.r, l, cx);
        s.lemma_values_below(w, c, l, n);
        lemma_cut_requests::<O, R>(&s, pe, w, w, c, rule, n);
    } else {
        let rd = w.r.emitted;
        let z = Served { r: known_run(s, w.r, a, rd), ..w };
        let y = Served { r: known_run(s, c.r, a, rd), ..c };
        assert(a == word_at(w.d, l, every_word())) by {
            reveal(reads_so);
        }
        // The part that the session knows, by the lineage.
        lemma_fed_filled(s, w, l, a);
        lemma_known_run(&s, w.r, w.d, l, cx);
        lemma_known_parts(s, w.r, a, rd);
        lemma_known_parts(s, c.r, a, rd);
        lemma_known_cut(s, w, c, a, n);
        s.lemma_values_below(w, c, l, n);
        lemma_values_known(s, c, l, a, record_below(s.known_requests(), n));
        lemma_cut_requests::<O, R>(&s, pe, w, z, y, rule, n);
        // And the rest of what was read.
        lemma_known_reads(s, c, l, a);
        assert(links_ok(optimized_graph(w.d), l)) by {
            reveal(rule_checked);
        }
        assert(l.input_first) by {
            reveal(links_ok);
            reveal(device_feed_ok);
        }
        lemma_map_read(y, l, a);
        lemma_rest_read(s, c.r, a, rd);
        assert(seen_of(y, a) == seen_of(c, a));
        lemma_leaves_read(c, l, a, place, request);
    }
    reveal(rule_requests_ok);
}

/// **What the run and the record have to say of the tokens taken on the device**: every output of
/// the run was read by record `k`, and whatever was learned was read (`learned_was_read`). Without
/// a feed edge the run takes none there. With one, the edge has no other use (`reads_so`), and a
/// step has over it the step before it (`feed_behind`).
#[verifier::opaque]
pub open spec fn reads_tokens_so(
    s: Lineage,
    w: Served,
    l: LinksV,
    k: nat,
    a: TokenSources,
) -> bool {
    &&& cut_served(w, k).r.emitted == w.r.emitted
    &&& learned_was_read(s, w.r, a, w.r.emitted, w.sem.codecs)
    &&& l.feed is None ==> a.feeds.len() == 0
    &&& l.feed is Some ==> {
        &&& reads_so(cut_served(w, k), l, a)
        &&& feed_behind(cut_served(w, k), l)
    }
}

} // verus!
