//! **What a session shows of the run as the claim reads it**
//! (`coral_spec::serving::session::seen_read`): from what it shows of the run as it was (`shown`),
//! by `coral_theorems::serving::seen_rule`. Of a rule without a feed edge the two are one run.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::released::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::derived_links::{links_at_bases};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{device_feed_ok, feeds, links_ok};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::word_join::{lemma_join_placed};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::{lemma_written_once, readouts_holds};
#[cfg(verus_keep_ghost)]
use super::super::clauses::learned_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{rows_right, steps_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{rule_place, rule_request};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seal::{rule_served};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{rule_checked, same_depths};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{optimized_graph};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{reachable};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::cut_emitted;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{emitted_once, run_of};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{step_graph_wf};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_input_kinds_ok, value_edge_ok, value_leaf_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{feed_parent, takes_input_token};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::{
    fed_by, from_feed, from_leaf, is_feed, join_right, takes_feed, word_at,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{every_word, feeds_rule, one_word_place, read_run, word_place};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::read_back::{lemma_word_feed};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{join_apart, leaf_filled, one_feed, reads_backed};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::promised::{sources_promised};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{sources_apart};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{lemma_invocations_floor};
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::seen_rule::{feed_alone_in, feeds_noted, reads_so, unfed_depths};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{feed_facts};
use coral_runtime_execution::session::control::policy::{PageReusePolicy};
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::{CheckpointFormat};
use coral_runtime_plugin::plugin::step_rule::{StepRule};
use coral_runtime_table_checks::session_library::{SessionLibrary};
use coral_spec::execution::plan_verifier::{Deployment};
use coral_spec::execution::run::{Emission, Run};
use coral_spec::execution::session::{PinnedFiles};
use coral_spec::model::eval::{Tensor};
use coral_spec::model::graph::{EdgeId, GraphNodeId, StepId, ValueId};
use coral_spec::serving::links::{LinksV};
use coral_spec::serving::request::{Depth, ReqInput, Served};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    line, links_of, record_below, run_matches_log_inputs, schema_links, step_graph_links,
    requests::lemma_agrees_at,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::seen_run;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::token_place_of;
#[cfg(verus_keep_ghost)]
use super::super::steps::lines::startup_facts;
#[cfg(verus_keep_ghost)]
use super::super::released::trace_from;
#[cfg(verus_keep_ghost)]
use super::super::proved::readouts_noted::lemma_links_are;
#[cfg(verus_keep_ghost)]
use super::shown::lemma_load_apart;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{looks_back, parent};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::reads_feed;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::{feed_edge_carries_token_alone, reads_token_of};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{feed_alone, word_node_ok};
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::{may_follow, output_stage};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::leaf_ground;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::{lemma_noted_request, table_right, table_whole};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::steps_follow;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::stages_apart;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::aux_input_edge;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{follows, requests_before_step};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    fed_by_own_step_before, fed_by_own_steps, table_asked, tokens_from_own_steps,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::emitted_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::tokens_read::learned_was_read;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::as_read::feed_behind;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_cut_parts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup::fed_token::fed_token_ok;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup_gives::sem_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OperatorGraph;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::ClaimRule;
use vstd::prelude::*;

verus! {

/// Where this server takes a word: at its one rule's feed edge, if it has one.
pub(super) proof fn lemma_place_here<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles)
    requires
        s.holds(),
        startup_facts(s, checkpoint_of(s)),
    ensures
        ({
            let (o, l) = (s.trace(pins).opened, s.links());
            &&& l.feed is Some ==> word_place(o) == word_at(o.d, l, every_word())
            &&& l.feed is None ==> word_place(o).feeds.len() == 0
            &&& one_word_place(o)
        }),
{
    let (o, l) = (s.trace(pins).opened, s.links());
    s.lemma_trace_from(pins);
    let n = choose|n: int| #[trigger] o.rules.contains_key(n);
    assert(o.rules.contains_key(n) && (forall|k: int| #[trigger] o.rules.contains_key(k) ==> k == n)
        && o.rules[n].links == l) by {
        reveal(trace_from);
        reveal(rule_served);
        let i = s.path.startup().spec_rule_index().0 as int;
        assert(o.rules.contains_key(i));
    }
    reveal(token_place_of);
    if l.feed is Some {
        assert(feeds_rule(o.rules, n));
    } else {
        assert(forall|k: int| !#[trigger] feeds_rule(o.rules, k));
    }
    assert(o.d == s.path.startup().served().d()) by {
        reveal(trace_from);
    }
    assert(links_ok(optimized_graph(o.d), l)) by {
        reveal(startup_facts);
        reveal(rule_checked);
    }
    let (g, a) = (optimized_graph(o.d), word_place(o));
    if l.feed is Some {
        lemma_feed_alone(o.d, l);
    }
    // The feed edge is none of the rule's other edges, and over it goes the token alone.

    assert(coral_spec::serving::seen::feed_edge_apart(l, a)) by {
        reveal(coral_spec::serving::seen::feed_edge_apart);
        reveal(feed_alone_in);
        reveal(is_feed);
    }
    assert(feed_edge_carries_token_alone(g, a)) by {
        reveal(feed_edge_carries_token_alone);
        reveal(is_feed);
        reveal(links_ok);
        reveal(device_feed_ok);
        reveal(word_node_ok);
        reveal(feed_alone);
        assert forall|n: GraphNodeId, j: int|
            #![trigger g.nodes[n].inputs[j]]
            g.nodes.contains_key(n) && 0 <= j < g.nodes[n].inputs.len() && looks_back(
                g.nodes[n].inputs[j],
            ) && is_feed(a, g.nodes[n].inputs[j].window.edge) implies exists|i: int| #[trigger]
            reads_token_of(g.nodes[n].inputs[j], a, i) by {
            assert(l.feed is Some && word_node_ok(g, l, n));
            assert(reads_feed(g.nodes[n].inputs[j], l));
            assert(reads_token_of(g.nodes[n].inputs[j], a, 0));
        }
    }
    reveal(one_word_place);
}

/// The feed edge has no other use, by the opening's check of the links.
proof fn lemma_feed_alone(d: Deployment, l: LinksV)
    requires
        links_ok(optimized_graph(d), l) && l.feed is Some,
    ensures
        feed_alone_in(l, word_at(d, l, every_word())),
{
    let a = word_at(d, l, every_word());
    reveal(links_ok);
    reveal(device_feed_ok);
    reveal(is_feed);
    reveal(aux_input_kinds_ok);
    assert forall|e: EdgeId| #[trigger] is_feed(a, e) implies e == l.feed->0.edge by {}
    assert forall|k: int| 0 <= k < l.aux_input_kinds.len() implies !is_feed(
        a,
        (#[trigger] l.aux_input_kinds[k]).edge,
    ) && l.aux_input_kinds[k].leaf != l.input_node by {
        assert(value_leaf_ok(optimized_graph(d), l, l.aux_input_kinds[k]) && value_edge_ok(
            optimized_graph(d),
            l,
            l.aux_input_kinds[k],
        ));
    }
    assert forall|k: int| 0 <= k < l.kept.len() implies !is_feed(a, #[trigger] l.kept[k]) by {
        assert(l.kept.contains(l.kept[k]));
    }
    reveal(coral_spec::serving::seen::feed_edge_apart);
    reveal(feed_alone_in);
}

/// **Each step that took its word on the GPU has a leaf that the host filled, and is noted as fed**
/// (`Lineage::lemma_filler`), and each output of the run was written down once.
proof fn lemma_feeds_noted_here<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds() && run_of(s.trace(pins), w),
    ensures
        feeds_noted(read_run(s.trace(pins), w), s.links()),
{
    let (t, l, st) = (s.trace(pins), s.links(), s.handle.steps());
    let (r, x) = (read_run(t, w).r, record_below(st.requests(), w.r.step_graph.steps.len()));
    lemma_projection(s, pins, w);
    lemma_links_are(s);
    assert(st.inv()) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
        s.handle.lemma_steps();
    }
    assert(s.run_holds(w));
    assert(w.r.step_graph.steps.is_prefix_of(st.step_graph().steps) && run_matches_log_inputs(
        w.r,
        l,
        w.sem.codecs,
        x,
    )) by {
        reveal(ExecutionState::run_holds);
        reveal(requests_right);
        reveal(steps_right);
        reveal(rows_right);
    }
    assert(schema_links(st.schema()) == step_graph_links(l)) by {
        reveal(links_of);
    }
    assert(r.step_graph.steps.len() <= w.r.step_graph.steps.len() && (forall|i: int|
        0 <= i < r.step_graph.steps.len() ==> #[trigger] r.step_graph.steps[i]
            == w.r.step_graph.steps[i]) && r.ingress == w.r.ingress && r.engine_fed
        == w.r.engine_fed && r.emitted == cut_emitted(w.r, t.upto)) by {
        lemma_invocations_floor(w.r, t.upto + 1);
        lemma_cut_parts(w.r, t.upto);
    }
    assert forall|y: StepId| #[trigger]
        feed_parent(r.step_graph, l, y) is Some implies r.engine_fed.contains(
        ValueId { step: y, node: l.input_node },
    ) && r.ingress.contains_key(ValueId { step: y, node: l.input_node }) by {
        assert(st.step_graph().steps[y.0 as int] == r.step_graph.steps[y.0 as int]);
        assert(feed_parent(st.step_graph(), l, y) is Some);
        st.lemma_filler_given(l, y);
        st.lemma_lines();
        assert(y.0 < w.r.step_graph.steps.len() <= st.requests().steps.len());
        assert(x.steps[y.0 as int] == st.requests().steps[y.0 as int]);
        lemma_agrees_at(w.r, l, w.sem.codecs, x, y);
        assert(takes_input_token(w.r, l, y));
    }
    assert(emitted_once(w.r.emitted)) by {
        assert(readouts_holds(s.reads)) by {
            reveal(ExecutionState::state_holds);
        }
        assert(w.r.emitted == s.reads.emitted()) by {
            reveal(ExecutionState::is_run);
        }
        lemma_written_once(s.reads);
        reveal(emitted_once);
    }
    assert forall|i: int, j: int|
        0 <= i < r.emitted.len() && 0 <= j < r.emitted.len() && (#[trigger] r.emitted[i]).value == (
        #[trigger] r.emitted[j]).value implies r.emitted[i].out == r.emitted[j].out by {
        lemma_cut_from(w.r, t.upto, i);
        lemma_cut_from(w.r, t.upto, j);
        let (a, b) = (
            choose|a: int|
                0 <= a < w.r.emitted.len() && #[trigger] w.r.emitted[a] == cut_emitted(
                    w.r,
                    t.upto,
                )[i],
            choose|b: int|
                0 <= b < w.r.emitted.len() && #[trigger] w.r.emitted[b] == cut_emitted(
                    w.r,
                    t.upto,
                )[j],
        );
        reveal(emitted_once);
        assert(a == b);
    }
    reveal(feeds_noted);
}

/// What `lemma_own_step` asks of the lineage, of the run and of its first steps, which are the
/// ones that the claim reads.
proof fn lemma_own_steps_ground<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds() && run_of(s.trace(pins), w),
        startup_facts(s, checkpoint_of(s)),
        table_asked(s.trace(pins), s.trace(pins).table),
        s.links().feed is Some,
    ensures
        ({
            let (t, l, st) = (s.trace(pins), s.links(), s.handle.steps());
            let (c, g) = (read_run(t, w), optimized_graph(t.opened.d));
            let n = c.r.step_graph.steps.len();
            &&& st.inv() && links_of(st.schema(), l) && schema_links(st.schema())
                == step_graph_links(l)
            &&& stages_apart(l) && l.load_stage != l.first_stage && l.load_stage != l.stage
            &&& links_ok(g, l) && !aux_input_edge(l, l.feed->0.edge) && l.feed->0.edge
                != l.load_edge
            &&& table_whole(w, l, st.requests()) && table_right(w, l, st.requests())
            &&& w.r.step_graph.steps.is_prefix_of(st.step_graph().steps)
            &&& n <= w.r.step_graph.steps.len() && c.m == requests_before_step(w.m, n)
            &&& forall|i: int|
                0 <= i < n ==> #[trigger] c.r.step_graph.steps[i] == w.r.step_graph.steps[i]
            &&& forall|q: ReqId| #[trigger]
                w.m.contains_key(q) ==> t.opened.rules[w.m[q].input.rule.0 as int].links == l
        }),
{
    let (t, l, st) = (s.trace(pins), s.links(), s.handle.steps());
    let c = read_run(t, w);
    lemma_projection(s, pins, w);
    lemma_links_are(s);
    s.lemma_trace_from(pins);
    assert(st.inv() && leaf_ground(s.path.startup().served().d(), l) && links_of(st.schema(), l))
        by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
        s.handle.lemma_steps();
    }
    lemma_load_apart(s.path.startup().served().d(), l);
    assert(stages_apart(l)) by {
        reveal(startup_facts);
    }
    assert(s.run_holds(w));
    assert(table_whole(w, l, st.requests()) && w.r.step_graph.steps.is_prefix_of(
        st.step_graph().steps,
    ) && table_right(w, l, st.requests())) by {
        reveal(ExecutionState::run_holds);
        reveal(requests_right);
        reveal(steps_right);
    }
    let n = c.r.step_graph.steps.len();
    assert(n <= w.r.step_graph.steps.len() && (forall|i: int|
        0 <= i < n ==> #[trigger] c.r.step_graph.steps[i] == w.r.step_graph.steps[i]) && c.m
        == requests_before_step(w.m, n)) by {
        lemma_invocations_floor(w.r, t.upto + 1);
        lemma_cut_parts(w.r, t.upto);
    }
    assert(schema_links(st.schema()) == step_graph_links(l)) by {
        reveal(links_of);
    }
    assert(links_ok(optimized_graph(t.opened.d), l) && t.opened.d == s.path.startup().served().d())
        by {
        reveal(startup_facts);
        reveal(rule_checked);
        reveal(trace_from);
    }
    assert(!aux_input_edge(l, l.feed->0.edge) && l.feed->0.edge != l.load_edge) by {
        let a = word_at(t.opened.d, l, every_word());
        lemma_feed_alone(t.opened.d, l);
        assert(is_feed(a, l.feed->0.edge)) by {
            reveal(is_feed);
            assert(a.feeds[0].edge == l.feed->0.edge);
        }
        reveal(feed_alone_in);
        reveal(coral_spec::serving::seen::feed_edge_apart);
    }
    // One rule, whose links every request of the table has.

    assert(forall|k: int| #[trigger]
        t.opened.rules.contains_key(k) ==> t.opened.rules[k].links == l) by {
        reveal(trace_from);
        lemma_rule_says::<L::Ops, R>(s.path.startup().step_rule());
    }
    assert forall|q: ReqId| #[trigger]
        w.m.contains_key(q) implies t.opened.rules[w.m[q].input.rule.0 as int].links == l by {
        assert(w.m == t.table) by {
            reveal(run_of);
        }
        reveal(table_asked);
    }
}

/// **A step takes its token on the device only from the step before it, of its own request**, by
/// what the lineage keeps of each such step (`Lineage::lemma_filler_given`). It is said of the run
/// as it was, and rests on nothing that is said of the run as it is read.
pub(super) proof fn lemma_own_steps_here<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds() && run_of(s.trace(pins), w),
        startup_facts(s, checkpoint_of(s)),
        table_asked(s.trace(pins), s.trace(pins).table),
    ensures
        fed_by_own_steps(s.trace(pins), w),
{
    let (t, l) = (s.trace(pins), s.links());
    let (c, a) = (read_run(t, w), word_place(t.opened));
    lemma_place_here(s, pins);
    if l.feed is Some {
        lemma_own_steps_ground(s, pins, w);
        assert forall|x: StepId, i: int|
            0 <= i < a.feeds.len() && (#[trigger] fed_by(
                c.r.step_graph,
                a,
                x,
                i,
            )) is Some implies fed_by_own_step_before(
            t.opened.rules,
            c,
            x,
            fed_by(c.r.step_graph, a, x, i)->0.step,
        ) by {
            let p = fed_by(c.r.step_graph, a, x, i)->0.step;
            assert(feed_parent(c.r.step_graph, l, x) == Some(p));
            lemma_own_step(
                s.handle.steps(),
                (w, c),
                l,
                optimized_graph(t.opened.d),
                t.opened.rules,
                (x, p),
            );
        }
    }
    reveal(tokens_from_own_steps);
}

/// The same of one step `x.0` that took its token on the device from step `x.1`, in the first steps
/// `c` of the run `w`: by the lineage and the request table alone.
proof fn lemma_own_step(
    st: Lineage,
    r: (Served, Served),
    l: LinksV,
    g: OperatorGraph,
    rules: IMap<int, ClaimRule>,
    x: (StepId, StepId),
)
    requires
        st.inv() && links_of(st.schema(), l) && schema_links(st.schema()) == step_graph_links(l),
        stages_apart(l) && l.load_stage != l.first_stage && l.load_stage != l.stage,
        links_ok(g, l) && l.feed is Some && !aux_input_edge(l, l.feed->0.edge) && l.feed->0.edge
            != l.load_edge,
        ({
            let (w, c) = r;
            let n = c.r.step_graph.steps.len();
            &&& table_whole(w, l, st.requests()) && table_right(w, l, st.requests())
            &&& w.r.step_graph.steps.is_prefix_of(st.step_graph().steps)
            &&& n <= w.r.step_graph.steps.len() && c.m == requests_before_step(w.m, n)
            &&& forall|i: int|
                0 <= i < n ==> #[trigger] c.r.step_graph.steps[i] == w.r.step_graph.steps[i]
            &&& forall|q: ReqId| #[trigger]
                w.m.contains_key(q) ==> rules[w.m[q].input.rule.0 as int].links == l
        }),
        feed_parent(r.1.r.step_graph, l, x.0) == Some(x.1),
    ensures
        fed_by_own_step_before(rules, r.1, x.0, x.1),
{
    let ((w, c), (x, p), n) = (r, x, r.1.r.step_graph.steps.len());
    assert(x.0 < n && w.r.step_graph.steps[x.0 as int] == st.step_graph().steps[x.0 as int]);
    assert(feed_parent(st.step_graph(), l, x) == Some(p));
    st.lemma_filler_given(l, x);
    // The step before gives an output, so the table has a request that owns it.
    st.lemma_steps_follow(l);
    assert(p.0 < x.0 && output_stage(l, st.step_graph().steps[p.0 as int].stage)) by {
        assert(parent(st.step_graph(), x, l.feed->0.edge) == Some(p));
        reveal(steps_follow);
        reveal(may_follow);
        st.lemma_step_graph_wf();
    }
    assert(w.r.step_graph.steps[p.0 as int] == st.step_graph().steps[p.0 as int]);
    // Both are own steps of the request that the lineage names, which is in the table: the first
    // output step comes before `x`.
    let q = line(st.requests().steps, x).req->0;
    if line(st.requests().steps, p).is_client() {
        st.lemma_client_output(l, p);
    }
    lemma_noted_request(st, w, l, x);
    lemma_noted_request(st, w, l, p);
    assert(l.input_first) by {
        reveal(links_ok);
        reveal(device_feed_ok);
    }
    assert(w.m[q].own.contains(x) && w.m[q].own.contains(p) && w.m[q].first_out < n);
    assert(c.m.contains_key(q) && c.m[q].own.contains(x) && c.m[q].own.contains(p));
    assert(l.across == l.input_edge) by {
        reveal(links_of);
    }
    assert(parent(c.r.step_graph, x, l.input_edge) == Some(p));
    assert(follows(c.r.step_graph, x, p, l.input_edge));
    reveal(fed_by_own_step_before);
}

/// Each output of the cut run is one of the run.
proof fn lemma_cut_from(r: Run, k: nat, i: int)
    requires
        0 <= i < cut_emitted(r, k).len(),
    ensures
        exists|a: int| 0 <= a < r.emitted.len() && #[trigger] r.emitted[a] == cut_emitted(r, k)[i],
{
    reveal(cut_emitted);
    let keep = |e: Emission| e.invocation <= k;
    let e = r.emitted.filter(keep)[i];
    assert(cut_emitted(r, k) == r.emitted.filter(keep));
    assert(r.emitted.filter(keep).contains(e));
    r.emitted.lemma_filter_contains_rev(keep, e);
    let a = choose|a: int| 0 <= a < r.emitted.len() && r.emitted[a] == e;
    assert(r.emitted[a] == cut_emitted(r, k)[i]);
}

/// What the lemmas of the run as it is read ask of this run.
pub(super) proof fn lemma_reads_here<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds() && run_of(s.trace(pins), w),
        startup_facts(s, checkpoint_of(s)),
        s.links().feed is Some,
        step_graph_wf(read_run(s.trace(pins), w).r.step_graph) && read_run(
            s.trace(pins),
            w,
        ).r.step_graph.group == s.links().input_edge,
    ensures
        reads_so(read_run(s.trace(pins), w), s.links(), word_place(s.trace(pins).opened)),
        unfed_depths(
            word_place(s.trace(pins).opened),
            rule_place::<L::Ops, R>(s.path.startup().step_rule()),
            rule_request::<L::Ops, R>(s.path.startup().step_rule()),
        ),
{
    let (t, l, x) = (s.trace(pins), s.links(), s.path.startup().step_rule());
    let (a, d) = (word_place(t.opened), t.opened.d);
    lemma_place_here(s, pins);
    s.lemma_trace_from(pins);
    assert(d == s.path.startup().served().d()) by {
        reveal(trace_from);
    }
    assert(w.d == d) by {
        reveal(run_of);
    }
    assert(links_ok(optimized_graph(d), l) && links_at_bases(l)) by {
        reveal(startup_facts);
        reveal(rule_checked);
    }
    lemma_join_placed(d, l, every_word());
    lemma_feed_alone(d, l);
    lemma_feeds_noted_here(s, pins, w);
    reveal(coral_spec::serving::seen::feed_edge_apart);
    reveal(feed_alone_in);
    assert(reads_so(read_run(t, w), l, a)) by {
        reveal(reads_so);
    }
    assert(unfed_depths(a, rule_place::<L::Ops, R>(x), rule_request::<L::Ops, R>(x))) by {
        reveal(unfed_depths);
        assert forall|p: Depth, y: Depth, n: GraphNodeId|
            (forall|e: EdgeId|
                !is_feed(a, e) ==> p(e) == #[trigger] y(e)) implies #[trigger] rule_place::<
            L::Ops,
            R,
        >(x)(p, n) == #[trigger] rule_place::<L::Ops, R>(x)(y, n) && forall|q: ReqInput, z: u64|
         #[trigger]
            rule_request::<L::Ops, R>(x)(q, z, p, n) == rule_request::<L::Ops, R>(x)(
                q,
                z,
                y,
                n,
            ) by {
            assert(same_depths(p, y, l)) by {
                assert(p(l.across) == y(l.across) && p(l.within) == y(l.within) && p(l.input_edge)
                    == y(l.input_edge));
                reveal(same_depths);
            }
            x.lemma_leaf_by_links(arbitrary(), 0, p, y, n);
            assert forall|q: ReqInput, z: u64| #[trigger]
                rule_request::<L::Ops, R>(x)(q, z, p, n) == rule_request::<L::Ops, R>(x)(
                    q,
                    z,
                    y,
                    n,
                ) by {
                x.lemma_leaf_by_links(q, z, p, y, n);
            }
        }
    }
}

/// Every output of a run that no later invocation gave stays in the cut.
proof fn lemma_all_kept(s: Seq<Emission>, k: nat)
    requires
        forall|i: int| 0 <= i < s.len() ==> (#[trigger] s[i]).invocation <= k,
    ensures
        s.filter(|e: Emission| e.invocation <= k) == s,
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        let x = s.drop_last();
        assert forall|i: int| 0 <= i < x.len() implies (#[trigger] x[i]).invocation <= k by {
            assert(x[i] == s[i]);
        }
        lemma_all_kept(x, k);
        assert(x.push(s.last()) =~= s);
    }
}

/// **What the session keeps of the tokens that its steps took on the device** (`reads_tokens_so`),
/// for the request map of the run as it is read: whatever it learned was read, no output came back
/// after the last collected record, and each such step has the step before it on the input edge.
pub(super) proof fn lemma_tokens_so_here<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds() && run_of(s.trace(pins), w),
        startup_facts(s, checkpoint_of(s)),
        s.trace(pins).upto == last_collected(s),
        s.links().feed is Some ==> reads_so(
            read_run(s.trace(pins), w),
            s.links(),
            word_place(s.trace(pins).opened),
        ),
    ensures
        reads_tokens_so(
            s.handle.steps(),
            w,
            s.links(),
            last_collected(s),
            word_place(s.trace(pins).opened),
        ),
{
    let (t, l, st, k) = (s.trace(pins), s.links(), s.handle.steps(), last_collected(s));
    let (c, a) = (read_run(t, w), word_place(t.opened));
    lemma_place_here(s, pins);
    lemma_projection(s, pins, w);
    lemma_links_are(s);
    assert(st.inv() && s.reads.collected() >= 1) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
        reveal(numbers_right);
        s.handle.lemma_steps();
    }
    assert(s.run_holds(w));
    assert(w.r.step_graph.steps.is_prefix_of(st.step_graph().steps)) by {
        reveal(ExecutionState::run_holds);
        reveal(requests_right);
        reveal(steps_right);
    }
    assert(c == cut_served(w, k));
    lemma_cut_parts(w.r, k);
    lemma_invocations_floor(w.r, k + 1);
    assert(c.r.emitted == w.r.emitted) by {
        assert(emitted_right(s.session(), w, s.reads.collected()) && w.r.emitted
            == s.session().emitted) by {
            reveal(ExecutionState::run_holds);
            reveal(ExecutionState::is_run);
        }
        assert forall|i: int| 0 <= i < w.r.emitted.len() implies (
        #[trigger] w.r.emitted[i]).invocation <= k by {
            reveal(emitted_right);
            assert(s.session().emitted[i].invocation < s.reads.collected());
        }
        lemma_all_kept(w.r.emitted, k);
        reveal(cut_emitted);
    }
    // The session keeps it (`learned_right`), at the links' own place of a token.
    assert(learned_was_read(st, w.r, a, w.r.emitted, w.sem.codecs)) by {
        let here = word_at(w.d, l, every_word());
        assert(learned_was_read(st, w.r, here, w.r.emitted, w.sem.codecs)) by {
            reveal(ExecutionState::run_holds);
            reveal(learned_right);
        }
        if l.feed is Some {
            assert(w.d == t.opened.d) by {
                reveal(run_of);
            }
        } else {
            reveal(learned_was_read);
            assert forall|x: StepId|
                x.0 < w.r.step_graph.steps.len() implies !#[trigger] st.learned().contains(x) by {
                if st.learned().contains(x) {
                    let _ = lemma_word_feed(w.r, here, w.r.emitted, x);
                }
            }
        }
    }
    if l.feed is Some {
        assert(schema_links(st.schema()) == step_graph_links(l)) by {
            reveal(ExecutionState::state_holds);
            reveal(engine_right);
        }
        assert(feed_behind(c, l)) by {
            reveal(feed_behind);
            assert forall|x: StepId| #[trigger]
                feed_parent(c.r.step_graph, l, x) is Some implies feed_parent(c.r.step_graph, l, x)
                == parent(c.r.step_graph, x, l.input_edge) by {
                assert(c.r.step_graph.steps[x.0 as int] == w.r.step_graph.steps[x.0 as int]);
                assert(w.r.step_graph.steps[x.0 as int] == st.step_graph().steps.subrange(
                    0,
                    w.r.step_graph.steps.len() as int,
                )[x.0 as int]);
                assert(feed_parent(st.step_graph(), l, x) is Some);
                st.lemma_filler_given(l, x);
            }
        }
    }
    reveal(reads_tokens_so);
}

/// **A join gives of a word from the feed what it gives of the same word from the leaf**: the
/// rule's law of the operator that joins them (`StepRule::lemma_join_either`).
pub(super) proof fn lemma_join_right_here<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles)
    requires
        s.holds(),
        startup_facts(s, checkpoint_of(s)),
    ensures
        join_right(
            s.trace(pins).opened.sem,
            s.trace(pins).opened.d,
            word_place(s.trace(pins).opened),
        ),
{
    let (o, l, rule, pe) = (
        s.trace(pins).opened,
        s.links(),
        s.path.startup().step_rule(),
        s.path.startup().served().pe(),
    );
    let (a, sem, d) = (word_place(o), o.sem, o.d);
    lemma_place_here(s, pins);
    if l.feed is Some {
        s.lemma_trace_from(pins);
        assert(d == s.path.startup().served().d() && sem.policy == pe.policy) by {
            reveal(trace_from);
            reveal(ExecutionState::state_holds);
        }
        assert(rule_checked::<L::Ops, R>(d, pe, rule) && links_ok(optimized_graph(d), l)) by {
            reveal(startup_facts);
            reveal(rule_checked);
        }
        assert forall|join: GraphNodeId, x: Tensor, i: int, y: Tensor, v: Tensor|
            a.joins.contains(join) && 0 <= i < a.feeds.len() && #[trigger] (sem.policy.rel)(
                optimized_graph(d).nodes[join].op,
                from_feed(a, x, i, y),
                v,
            ) implies (sem.policy.rel)(optimized_graph(d).nodes[join].op, from_leaf(a, y), v) by {
            assert(takes_feed(optimized_graph(d), l, join));
            assert(optimized_graph(d).nodes.contains_key(join) && feeds(
                optimized_graph(d).nodes[join].inputs,
                l,
            )) by {
                reveal(takes_feed);
                reveal(feeds);
            }
            assert(from_feed(a, x, i, y) =~= seq![seq![x], seq![y]]);
            assert(from_leaf(a, y) =~= seq![seq![y], Seq::<Tensor>::empty()]);
            rule.lemma_join_either(pe, d, join, x, y, v);
        }
    }
    reveal(join_right);
}

/// **What the serving claim over the run as it is read asks of this server.**
pub(super) proof fn lemma_feed_facts_here<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, pins: PinnedFiles, w: Served)
    requires
        s.holds() && run_of(s.trace(pins), w),
        startup_facts(s, checkpoint_of(s)),
        step_graph_wf(read_run(s.trace(pins), w).r.step_graph) && read_run(
            s.trace(pins),
            w,
        ).r.step_graph.group == s.links().input_edge,
        reachable(s.trace(pins).opened.sem, s.trace(pins).opened.d, read_run(s.trace(pins), w).r),
        emitted_once(s.trace(pins).emitted),
    ensures
        feed_facts(
            s.trace(pins).opened.sem,
            s.trace(pins).opened.d,
            read_run(s.trace(pins), w).r,
            word_place(s.trace(pins).opened),
        ),
{
    let (t, l) = (s.trace(pins), s.links());
    let (sem, d, r, a) = (t.opened.sem, t.opened.d, read_run(t, w).r, word_place(t.opened));
    lemma_place_here(s, pins);
    if l.feed is Some {
        lemma_reads_here(s, pins, w);
        lemma_join_right_here(s, pins);
        // The opening asked it of the plans (`check_fed_token`).
        assert(join_apart(d, a) && sources_promised(sem.codecs, d, a) && sources_apart(d, a)) by {
            let pe = s.path.startup().served().pe();
            s.lemma_trace_from(pins);
            assert(d == s.path.startup().served().d() && sem == sem_of(pe)) by {
                reveal(trace_from);
                reveal(ExecutionState::state_holds);
            }
            assert(fed_token_ok(pe.codecs, d, l)) by {
                reveal(startup_facts);
            }
            reveal(fed_token_ok);
        }
        reveal(reads_so);
        assert(w.d == d) by {
            reveal(run_of);
        }
        assert(one_feed(r.step_graph, a)) by {
            reveal(one_feed);
        }
        assert(leaf_filled(r, a)) by {
            reveal(leaf_filled);
            reveal(feeds_noted);
            assert forall|x: StepId, i: int|
                0 <= i < a.feeds.len() && #[trigger] fed_by(
                    r.step_graph,
                    a,
                    x,
                    i,
                ) is Some implies r.ingress.contains_key(ValueId { step: x, node: a.leaf }) by {
                assert(feed_parent(r.step_graph, l, x) is Some);
            }
        }
        assert(reads_backed(sem, d, r, r.emitted)) by {
            reveal(reads_backed);
            reveal(reachable);
            reveal(feeds_noted);
        }
    }
    reveal(feed_facts);
}

} // verus!
