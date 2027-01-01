//! **The steps before one output are one history** (`lemma_one_history`): the whole prompt in
//! order, then the answer's own steps, each on the one before it with the same prompt before it,
//! and each reads the weights of the one load step. It is read off the graph of steps: no
//! assumption about devices is asked.
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::input_token_look_back_confined;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::steps_read_loaded_weights;
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::{lemma_cut_parts, lemma_invocations_floor};
use coral_spec::model::explanation::OutputExplanation;
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{
    is_first_output_step, input_step, next_step, of_history, one_history,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{
    aux_input_kinds_apart, aux_input_kinds_ok, aux_inputs_fit, aux_input_step, together_end,
    uses_kind, reads_own_aux_inputs, aux_input_edge, value_stage_ok, step_holds_aux_input,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
use coral_spec::model::eval::Env;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    EdgeId, ancestor, step_graph_pads_ok, operator_graph_shape_ok, is_pad, parent, stage_looks_back,
};
use coral_spec::model::graph::{StepGraph, StepId};
use coral_spec::serving::links::LinksV;
use coral_spec::execution::session::{ClaimRule, SessionTrace};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    output_chain_reads_own_only, output_chain_valid_from, chain_ok, ends_with, goes_on,
    group_of_one, input_whole, one_word_place, read_run, rule_run, word_place,
};
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::{lemma_seen_parent, lemma_seen_rest};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::run_of;
use coral_spec::serving::request::{ReqId, ReqInput, ReqSpec, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::feed_edge_apart;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    chain_of, edge_chain, feed_parent, input_tokens, input_token_stage, input_token_step,
    served_step_context, took_input_tokens,
};
use coral_spec::model::value::TensorDataV;
use crate::serving::segments::RunChain;
use vstd::prelude::*;

verus! {

/// The explanation of output `i` of the steps `s` of request `q`, on the batch's own graph of
/// steps, with `env` for its values.
#[verifier::opaque]
pub open spec fn explanation_of(
    w: Served,
    l: LinksV,
    q: ReqSpec,
    s: Seq<StepId>,
    i: nat,
    env: Env,
) -> OutputExplanation {
    OutputExplanation {
        step_graph: w.r.step_graph,
        input: chain_of(w.r, l, q),
        steps: s.take(i as int + 1),
        load: StepId(0),
        ingress: w.r.ingress,
        env,
    }
}

/// `steps_read_loaded_weights` of one rule, of a graph of steps: step 0 is the load, no later one
/// is, and each later one reads the weights from it; and groups follow the rule's input edge.
#[verifier::opaque]
pub open spec fn loaded_from(d: StepGraph, l: LinksV) -> bool {
    &&& d.steps.len() > 0 && d.steps[0].stage == l.load_stage && d.group == l.input_edge
    &&& forall|s: StepId|
        0 < s.0 < d.steps.len() ==> d.steps[s.0 as int].stage != l.load_stage && #[trigger] parent(
            d,
            s,
            l.load_edge,
        ) == Some(StepId(0))
}

/// The graph of steps up to the last invocation that was read begins as the whole one does: so its
/// steps are loaded too, if it has one.
pub proof fn lemma_loaded_cut(t: SessionTrace, w: Served, k: int)
    requires
        steps_read_loaded_weights(t) && one_word_place(t.opened),
        run_of(t, w),
        t.opened.rules.contains_key(k),
        rule_run(t, w, k).r.step_graph.steps.len() > 0,
    ensures
        loaded_from(rule_run(t, w, k).r.step_graph, t.opened.rules[k].links),
{
    let (l, d, d0) = (t.opened.rules[k].links, rule_run(t, w, k).r.step_graph, t.step_graph);
    assert(w.r.step_graph == d0) by {
        reveal(run_of);
    }
    lemma_cut_parts(w.r, t.upto);
    lemma_invocations_floor(w.r, t.upto + 1);
    let (b, a) = (read_run(t, w).r, word_place(t.opened));
    lemma_seen_rest(b, a, b.emitted);
    assert(b.step_graph.steps.len() <= d0.steps.len() && forall|j: int|
        0 <= j < b.step_graph.steps.len() ==> #[trigger] b.step_graph.steps[j] == d0.steps[j]);
    reveal(steps_read_loaded_weights);
    reveal(one_word_place);
    assert(feed_edge_apart(l, a));
    reveal(feed_edge_apart);
    assert(d.group == d0.group) by {
        reveal(coral_spec::execution::run::unfinished_run::cut);
    }
    assert forall|s: StepId| 0 < s.0 < d.steps.len() implies d.steps[s.0 as int].stage
        != l.load_stage && #[trigger] parent(d, s, l.load_edge) == Some(StepId(0)) by {
        assert(b.step_graph.steps[s.0 as int] == d0.steps[s.0 as int]);
        assert(parent(d0, s, l.load_edge) == Some(StepId(0)));
        assert(d.steps[s.0 as int].stage == b.step_graph.steps[s.0 as int].stage);
        lemma_seen_parent(b, a, b.emitted, s, l.load_edge);
    }
    reveal(loaded_from);
}

/// A step that holds an auxiliary input of a request has the load behind it.
pub proof fn lemma_aux_input_loaded(w: Served, l: LinksV, q: ReqInput, e: StepId)
    requires
        aux_input_step(served_step_context(w), l, q, e),
        loaded_from(w.r.step_graph, l),
        aux_input_kinds_ok(optimized_graph(w.d), l),
    ensures
        parent(w.r.step_graph, e, l.load_edge) == Some(StepId(0)),
{
    let d = w.r.step_graph;
    reveal(aux_input_step);
    let (k, j) = choose|k: int, j: int|
        0 <= k < l.aux_input_kinds.len() && 0 < j < q.inputs.len() && (#[trigger] q.inputs[j]).name
            == (#[trigger] l.aux_input_kinds[k]).name && step_holds_aux_input(
            served_step_context(w),
            l,
            l.aux_input_kinds[k],
            e,
            q.inputs[j].data,
        );
    assert(e.0 < d.steps.len() && d.steps[e.0 as int].stage == l.aux_input_kinds[k].stage) by {
        reveal(step_holds_aux_input);
    }
    assert(l.aux_input_kinds[k].stage != l.load_stage) by {
        reveal(aux_input_kinds_ok);
        assert(value_stage_ok(optimized_graph(w.d), l, l.aux_input_kinds[k]));
    }
    reveal(loaded_from);
    assert(0 < e.0);
}

/// Each step of the prompt's chain is an `input_step`: it took in a token, and of the edges that
/// its stage looks back along it has a parent only on the input's, the load's, a padded one and
/// those of auxiliary inputs.
proof fn lemma_input_steps(w: Served, l: LinksV, q: ReqSpec, j: int)
    requires
        input_whole(w, l, q),
        operator_graph_shape_ok(optimized_graph(w.d)) && optimized_graph(w.d).padding.pad is None,
        input_token_look_back_confined(optimized_graph(w.d), l),
        0 <= j < chain_of(w.r, l, q).len(),
    ensures
        input_step(optimized_graph(w.d), l, w.r.step_graph, chain_of(w.r, l, q)[j]),
{
    let (g, d, c) = (optimized_graph(w.d), w.r.step_graph, chain_of(w.r, l, q));
    let s = c[j];
    reveal(input_whole);
    assert(input_token_step(w, l, c[j]));
    reveal(input_token_step);
    assert(feed_parent(d, l, s) is None) by {
        reveal(took_input_tokens);
        assert(coral_spec::serving::request::takes_input_token(w.r, l, c[j]));
    }
    let st = d.steps[s.0 as int].stage;
    assert forall|e: EdgeId| #[trigger]
        stage_looks_back(g, st, e) && e != l.input_edge && e != l.load_edge
            && !g.padding.padded.contains_key(e) && !aux_input_edge(l, e) implies parent(
        d,
        s,
        e,
    ) is None by {
        reveal(input_token_look_back_confined);
        assert(input_token_stage(l, st));
        assert(l.feed matches Some(f) && f.edge == e);
    }
    reveal(input_step);
}

/// A step that holds a value which a token reads has the load before it, as each step but the load
/// has.
proof fn lemma_value_loaded(w: Served, l: LinksV, q: ReqSpec, j: int, k: int)
    requires
        input_whole(w, l, q),
        loaded_from(w.r.step_graph, l),
        aux_input_kinds_ok(optimized_graph(w.d), l),
        0 <= j < chain_of(w.r, l, q).len() && 0 <= k < l.aux_input_kinds.len(),
    ensures
        parent(w.r.step_graph, chain_of(w.r, l, q)[j], l.aux_input_kinds[k].edge) matches Some(e)
            ==> parent(w.r.step_graph, e, l.load_edge) == Some(StepId(0)),
{
    let (d, b, s) = (w.r.step_graph, l.aux_input_kinds[k], chain_of(w.r, l, q)[j]);
    assert(reads_own_aux_inputs(served_step_context(w), l, q.input, s, j)) by {
        reveal(input_whole);
    }
    if let Some(e) = parent(d, s, b.edge) {
        reveal(reads_own_aux_inputs);
        assert(uses_kind(served_step_context(w), l, l.aux_input_kinds[k], q.input, s, j));
        assert(e.0 < d.steps.len() && d.steps[e.0 as int].stage == b.stage) by {
            reveal(step_holds_aux_input);
        }
        assert(b.stage != l.load_stage) by {
            reveal(aux_input_kinds_ok);
        }
        reveal(loaded_from);
        assert(0 < e.0);
    }
}

/// The first output step stands after the whole prompt.
proof fn lemma_first_step(w: Served, l: LinksV, q: ReqSpec)
    requires
        input_whole(w, l, q),
    ensures
        is_first_output_step(l, w.r.step_graph, chain_of(w.r, l, q), StepId(q.first_out)),
{
    reveal(input_whole);
    reveal(is_first_output_step);
    if !l.input_first {
        if let Some(p) = parent(w.r.step_graph, StepId(q.first_out), l.input_edge) {
            lemma_chain_ends(w.r.step_graph, l.input_edge, p);
        }
    }
}

/// The chain that ends at a step has that step last.
pub proof fn lemma_chain_ends(d: StepGraph, e: EdgeId, s: StepId)
    ensures
        edge_chain(d, e, s).len() > 0 && edge_chain(d, e, s).last() == s,
{
    reveal(edge_chain);
    assert(ancestor(d, s, e, 0) == Some(s));
}

/// A later output step goes on from the one before it, with the same prompt before it.
proof fn lemma_next_step(w: Served, l: LinksV, s: StepId, p: StepId, out: TensorDataV)
    requires
        goes_on(w, l, s, p, out),
        l.feed is Some ==> l.fed,
    ensures
        next_step(l, w.r.step_graph, s, p) && 0 < s.0 < w.r.step_graph.steps.len(),
{
    reveal(next_step);
}

/// **The steps are one history**, of output `i` of the run `run` of a text. `w` is the rule's run
/// (`rule_run`).
pub proof fn lemma_one_history(w: Served, rule: ClaimRule, run: RunChain, i: nat, env: Env)
    requires
        run.right(w, rule) && i < run.steps.len(),
        output_chain_reads_own_only(w, rule.links, run.q, run.steps),
        input_whole(w, rule.links, w.m[run.q]),
        loaded_from(w.r.step_graph, rule.links),
        // What verified startup says of the graph.
        operator_graph_shape_ok(optimized_graph(w.d)) && optimized_graph(w.d).padding.pad is None,
        input_token_look_back_confined(optimized_graph(w.d), rule.links) && aux_input_kinds_ok(
            optimized_graph(w.d),
            rule.links,
        ),
        rule.links.load_stage != rule.links.first_stage,
        rule.links.across == rule.links.within && (rule.links.input_edge == rule.links.across
            || rule.links.kept.contains(rule.links.input_edge)),
        rule.links.feed is Some ==> rule.links.fed,
    ensures
        one_history(
            optimized_graph(w.d),
            rule.links,
            w.m[run.q].input,
            i,
            explanation_of(w, rule.links, w.m[run.q], run.steps, i, env),
        ),
{
    reveal(explanation_of);
    let l = rule.links;
    let (g, d, c, x) = (
        optimized_graph(w.d),
        w.r.step_graph,
        chain_of(w.r, l, w.m[run.q]),
        explanation_of(w, l, w.m[run.q], run.steps, i, env),
    );
    assert(c.len() == input_tokens(w.m[run.q].input).len()) by {
        reveal(input_whole);
        reveal(took_input_tokens);
    }
    assert(aux_input_kinds_apart(l) && aux_inputs_fit(l, w.m[run.q].input)) by {
        reveal(input_whole);
    }
    assert(x.steps.len() == i + 1 && forall|j: int|
        0 <= j <= i ==> #[trigger] x.steps[j] == run.steps[j]);
    assert(run.steps[0] == StepId(w.m[run.q].first_out) && forall|j: int|
        0 < j < run.steps.len() ==> goes_on(
            w,
            l,
            #[trigger] run.steps[j],
            run.steps[j - 1],
            run.outs[j - 1],
        )) by {
        reveal(output_chain_valid_from);
        reveal(chain_ok);
    }
    assert forall|j: int| 0 <= j < c.len() implies input_step(g, l, d, #[trigger] x.input[j]) by {
        lemma_input_steps(w, l, w.m[run.q], j);
    }
    assert forall|j: int| 0 <= j < c.len() implies ends_with(
        d,
        #[trigger] x.input,
        j,
        together_end(l, w.m[run.q].input, j),
    ) by {
        reveal(input_whole);
        assert(reads_own_aux_inputs(served_step_context(w), l, w.m[run.q].input, c[j], j));
    }
    assert forall|j: int| 0 <= j <= i implies #[trigger] group_of_one(d, x.steps[j]) by {
        reveal(output_chain_reads_own_only);
        assert(group_of_one(d, run.steps[j]));
    }
    assert forall|j: int, k: int| 0 <= j < c.len() && 0 <= k < l.aux_input_kinds.len() implies (
    parent(d, #[trigger] x.input[j], (#[trigger] l.aux_input_kinds[k]).edge) matches Some(e)
        ==> parent(d, e, l.load_edge) == Some(x.load)) by {
        lemma_value_loaded(w, l, w.m[run.q], j, k);
    }
    lemma_first_step(w, l, w.m[run.q]);
    assert forall|j: int| 0 < j <= i implies next_step(
        l,
        d,
        #[trigger] x.steps[j],
        x.steps[j - 1],
    ) by {
        assert(x.steps[j] == run.steps[j] && x.steps[j - 1] == run.steps[j - 1]);
        lemma_next_step(w, l, run.steps[j], run.steps[j - 1], run.outs[j - 1]);
    }
    assert(d.steps.len() > 0 && d.steps[0].stage == l.load_stage && d.group == l.input_edge) by {
        reveal(loaded_from);
    }
    assert forall|u: StepId| #[trigger] of_history(x, u) implies !is_pad(g, d, u) && parent(
        d,
        u,
        l.load_edge,
    ) == Some(x.load) by {
        // Not the load step itself: that one is of the load's stage or, for a later output, follows
        // none.
        assert(0 < u.0 < d.steps.len()) by {
            if x.input.contains(u) {
                let j = choose|j: int| 0 <= j < x.input.len() && x.input[j] == u;
                reveal(input_whole);
                assert(input_token_step(w, l, c[j]));
                reveal(input_token_step);
            } else {
                let j = choose|j: int| 0 <= j < x.steps.len() && x.steps[j] == u;
                assert(u == run.steps[j]);
                if j == 0 {
                    reveal(input_whole);
                } else {
                    lemma_next_step(w, l, run.steps[j], run.steps[j - 1], run.outs[j - 1]);
                }
            }
        }
        reveal(loaded_from);
    }
    assert(step_graph_pads_ok(g, d));
    reveal(one_history);
}

} // verus!
