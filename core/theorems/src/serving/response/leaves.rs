//! **Every value from outside that an output was computed from is its own request's**
//! (`lemma_own_values`): the tokens of its prompt, the words of its own answer, and its own
//! settings, seed and places. Of a step that it shares with another request, only the values on a
//! path of reads from its own output are asked: what hangs on the other request's settings is on
//! none.
#[cfg(verus_keep_ghost)]
use super::cone::{cone, output_of};
#[cfg(verus_keep_ghost)]
use super::history::{explanation_of, lemma_chain_ends};
use coral_spec::model::explanation::SeededRequest;
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{from_outside, other_leaf, own_values, seen_in};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_input_leaf, reads_own_aux_inputs};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
use coral_spec::model::eval::Env;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{explains, node_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, instantiated, is_pad};
use coral_spec::model::graph::{StepId, ValueId};
use coral_spec::execution::session::ClaimRule;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{output_chain_valid_from, chain_ok, goes_on, input_whole};
use coral_spec::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    chain_of, edge_chain, feed_parent, input_tokens, input_value, leaf_case, local_ok, q_value,
    read_path, request_dependencies_and_leaves_valid, served_step_context, takes_input_token,
    took_input_tokens,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{leaf_env, evaluation_context_of};
use coral_spec::model::value::TensorDataV;
use crate::serving::segments::RunChain;
use vstd::prelude::*;

verus! {

/// Where the first output step takes in the last token, it is on the prompt's chain.
proof fn lemma_first_on_chain(w: Served, rule: ClaimRule, q: ReqId)
    requires
        rule.links.input_first,
    ensures
        chain_of(w.r, rule.links, w.m[q]).contains(StepId(w.m[q].first_out)),
{
    let (d, l, f) = (w.r.step_graph, rule.links, StepId(w.m[q].first_out));
    lemma_chain_ends(d, l.input_edge, f);
    let c = edge_chain(d, l.input_edge, f);
    assert(chain_of(w.r, l, w.m[q]) == c);
    assert(c[c.len() - 1] == f);
}

/// The step of a later output `j` took in output `j - 1` as the client got it, or reads it at the
/// step before; and the first output step took in nothing, unless it is of the prompt.
proof fn lemma_word_own(w: Served, rule: ClaimRule, run: RunChain, env: Env, j: int)
    requires
        run.right(w, rule),
        input_whole(w, rule.links, w.m[run.q]),
        explains(evaluation_context_of(w.sem, w.d, w.r), ISet::empty(), env),
        optimized_graph(w.d).padding.pad is None && from_outside(
            optimized_graph(w.d),
            rule.links.input_node,
        ),
        optimized_graph(w.d).stages[rule.links.stage].contains(rule.links.input_node)
            ==> rule.links.fed,
        0 <= j < run.steps.len() && env.contains_key(input_value(rule.links, run.steps[j])),
        !chain_of(w.r, rule.links, w.m[run.q]).contains(run.steps[j]),
    ensures
        j > 0 && (feed_parent(w.r.step_graph, rule.links, run.steps[j]) is Some || run.outs[j
            - 1].meaning(w.sem.codecs) == Some(w.r.ingress[input_value(rule.links, run.steps[j])])),
{
    let (l, id) = (rule.links, input_value(rule.links, run.steps[j]));
    assert(node_ok(evaluation_context_of(w.sem, w.d, w.r), ISet::empty(), env, id));
    assert(instantiated(optimized_graph(w.d), w.r.step_graph, id) && w.r.ingress.contains_key(id));
    reveal(output_chain_valid_from);
    reveal(chain_ok);
    if j == 0 {
        if l.input_first {
            lemma_first_on_chain(w, rule, run.q);
        } else {
            reveal(input_whole);
            assert(takes_input_token(w.r, l, run.steps[0]));
        }
        assert(false);
    }
    assert(goes_on(w, l, run.steps[j], run.steps[j - 1], run.outs[j - 1]));
    assert(l.fed);
}

/// A leaf beside the input that the output of the request's own step `s` was computed from has the
/// rule's value for this request at that place.
proof fn lemma_leaf_own(w: Served, rule: ClaimRule, q: ReqId, s: StepId, env: Env, v: ValueId)
    requires
        w.m.contains_key(q) && w.m[q].own.contains(s),
        request_dependencies_and_leaves_valid(w, rule.links, rule.place, rule.request),
        explains(evaluation_context_of(w.sem, w.d, w.r), ISet::empty(), env),
        optimized_graph(w.d).padding.pad is None,
        env.contains_key(v) && cone(
            optimized_graph(w.d),
            w.r.step_graph,
            output_of(rule.links, s),
        ).contains(v),
        v.node != rule.links.input_node && !aux_input_leaf(
            served_step_context(w),
            rule.links,
            w.m[q].input,
            v,
        ) && from_outside(optimized_graph(w.d), v.node),
    ensures
        other_leaf(
            optimized_graph(w.d),
            rule,
            SeededRequest { input: w.m[q].input, seed: w.m[q].resolved_seed },
            w.r.step_graph,
            v,
        ).meaning(w.sem.codecs) == Some(w.r.ingress[v]),
{
    let (g, d, l) = (optimized_graph(w.d), w.r.step_graph, rule.links);
    assert(node_ok(evaluation_context_of(w.sem, w.d, w.r), ISet::empty(), env, v));
    assert(instantiated(g, d, v) && leaf_env(w.d, w.r).contains_key(v));
    reveal(cone);
    let p = choose|p: Seq<ValueId>| #[trigger]
        read_path(g, d, p) && p[0] == output_of(l, s) && p.last() == v;
    let m = p.len() - 1;
    assert(p.len() >= 1) by {
        reveal(read_path);
    }
    reveal(request_dependencies_and_leaves_valid);
    let t = choose|t: ISet<GraphNodeId>| #[trigger]
        local_ok(g, l, t) && forall|qid: ReqId, p: Seq<ValueId>, m: int|
            #![trigger q_value(w, l, t, w.m[qid], p[m])]
            w.m.contains_key(qid) && read_path(g, d, p) && w.m[qid].own.contains(p[0].step) && 0
                <= m < p.len() ==> q_value(w, l, t, w.m[qid], p[m]) && (instantiated(g, d, p[m])
                && leaf_env(w.d, w.r).contains_key(p[m]) ==> leaf_case(
                w,
                l,
                rule.place,
                rule.request,
                w.m[qid],
                p[m],
            ));
    assert(q_value(w, l, t, w.m[q], p[m]));
    assert(leaf_case(w, l, rule.place, rule.request, w.m[q], v));
    reveal(leaf_case);
}

/// **Each value from outside that output `i` was computed from is this request's own.** `env` is
/// the valuation cut to that output (`lemma_cut_env`); `w` is the rule's run.
pub proof fn lemma_own_values(w: Served, rule: ClaimRule, run: RunChain, i: nat, env: Env)
    requires
        w.m.contains_key(run.q) && run.right(w, rule) && i < run.steps.len(),
        input_whole(w, rule.links, w.m[run.q]),
        request_dependencies_and_leaves_valid(w, rule.links, rule.place, rule.request),
        explains(evaluation_context_of(w.sem, w.d, w.r), ISet::empty(), env),
        forall|u: ValueId| #[trigger]
            env.contains_key(u) ==> cone(
                optimized_graph(w.d),
                w.r.step_graph,
                output_of(rule.links, run.steps[i as int]),
            ).contains(u),
        // What verified startup says of the graph.
        optimized_graph(w.d).padding.pad is None && from_outside(
            optimized_graph(w.d),
            rule.links.input_node,
        ),
        optimized_graph(w.d).stages[rule.links.stage].contains(rule.links.input_node)
            ==> rule.links.fed,
    ensures
        own_values(
            optimized_graph(w.d),
            w.sem.codecs,
            rule,
            SeededRequest { input: w.m[run.q].input, seed: w.m[run.q].resolved_seed },
            run.outs,
            explanation_of(w, rule.links, w.m[run.q], run.steps, i, env),
        ),
{
    reveal(explanation_of);
    let (g, cx, l) = (optimized_graph(w.d), w.sem.codecs, rule.links);
    let (x, a) = (
        explanation_of(w, l, w.m[run.q], run.steps, i, env),
        SeededRequest { input: w.m[run.q].input, seed: w.m[run.q].resolved_seed },
    );
    assert forall|j: int|
        0 <= j < x.input.len() && x.env.contains_key(
            input_value(l, #[trigger] x.input[j]),
        ) implies input_tokens(a.input)[j].meaning(cx) == Some(
        x.ingress[input_value(l, x.input[j])],
    ) by {
        reveal(input_whole);
        reveal(took_input_tokens);
        assert(takes_input_token(w.r, l, chain_of(w.r, l, w.m[run.q])[j]));
    }
    assert forall|j: int|
        0 <= j < x.steps.len() && x.env.contains_key(input_value(l, #[trigger] x.steps[j]))
            && !x.input.contains(x.steps[j]) implies j > 0 && (feed_parent(
        x.step_graph,
        l,
        x.steps[j],
    ) is Some || run.outs[j - 1].meaning(cx) == Some(x.ingress[input_value(l, x.steps[j])])) by {
        assert(x.steps[j] == run.steps[j]);
        lemma_word_own(w, rule, run, env, j);
    }
    assert(w.m[run.q].own.contains(run.steps[i as int])) by {
        reveal(output_chain_valid_from);
        reveal(chain_ok);
    }
    assert forall|v: ValueId| #[trigger]
        x.env.contains_key(v) && v.node != l.input_node && !aux_input_leaf(
            seen_in(g, cx, x),
            l,
            a.input,
            v,
        ) && from_outside(g, v.node) && !is_pad(g, x.step_graph, v.step) implies other_leaf(
        g,
        rule,
        a,
        x.step_graph,
        v,
    ).meaning(cx) == Some(x.ingress[v]) by {
        assert(seen_in(g, cx, x) == served_step_context(w));
        lemma_leaf_own(w, rule, run.q, run.steps[i as int], env, v);
    }
    assert forall|j: int| 0 <= j < x.input.len() implies reads_own_aux_inputs(
        seen_in(g, cx, x),
        l,
        a.input,
        #[trigger] x.input[j],
        j,
    ) by {
        reveal(input_whole);
        assert(reads_own_aux_inputs(
            served_step_context(w),
            l,
            a.input,
            chain_of(w.r, l, w.m[run.q])[j],
            j,
        ));
    }
    reveal(own_values);
}

} // verus!
