//! **What a client read is its answer** (`theorem_one_client`), from the release claim, its two
//! conditions and what verified startup says of the graph; for every decode rule at once.
#[cfg(verus_keep_ghost)]
use super::cone::{lemma_cut_env, lemma_valued, output_of, valued};
use super::cone::ValuedRun;
#[cfg(verus_keep_ghost)]
use super::history::{
    explanation_of, lemma_aux_input_loaded, lemma_loaded_cut, lemma_one_history, loaded_from,
};
#[cfg(verus_keep_ghost)]
use super::leaves::lemma_own_values;
#[cfg(verus_keep_ghost)]
use crate::serving::segments::{lemma_given_at, lemma_segment_at};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{
    all_clients_on, clean_outputs, client_on, giving_steps, graph_fits, one_client, reference_of,
    segment_of, steps_to, client_output_from_segments,
};
use coral_spec::model::explanation::{SharedValuation, OutputExplanation, SeededRequest};
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{
    answer_by, each_explained, each_explained_on, explained_on, explains_output, first_of,
    of_history, own_values, part_of, explanation_may_read, seen_in, was_answered,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_input_kinds_ok, aux_input_step};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::clean;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::{reference_names_full, rewrites_keep_reference};
use coral_spec::model::eval::Env;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, operator_graph_shape_ok, step_graph_wf};
use coral_spec::model::graph::{StepId, ValueId};
use coral_spec::serving::links::LinksV;
use coral_spec::execution::session::{ClaimRule, SessionTrace};
use coral_spec::serving::session::{ItemV, Segment};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    entry_asked, given_before, input_whole, inputs_whole, resumption_ids_unique_and_fresh,
    read_run, reads_own, rule_run, request_id_of_attempt, runs_after, segment_ok, segments_ok,
    table_asked, client_output_valid_in_trace, client_output_valid, client_may_have_read,
    output_tokens_in_order, one_word_place, seen_read, word_place,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::{feed_edge_apart, is_feed};
#[cfg(verus_keep_ghost)]
use crate::serving::seen_rule::lemma_seen_wf;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::lemma_seen_rest;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    kernel_assumption, run_of, steps_read_loaded_weights, execution_assumptions,
};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves};
use coral_spec::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    chain_of, request_dependencies_and_leaves_valid, served_step_context,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::cut;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{run_taint, evaluation_context_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::serve_holds::serve_holds;
use coral_spec::model::value::TensorDataV;
use crate::serving::segments::RunChain;
use vstd::prelude::*;

verus! {

/// **One clean output has its explanation**, a part of the run's valuation, over the steps of the
/// run of the text that gave it. `v` is the rule's run with it, `segs` and `y` the segments and the
/// outputs of the answer.
proof fn lemma_output_explained(
    t: SessionTrace,
    v: ValuedRun,
    rule: ClaimRule,
    q: ReqId,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
    i: nat,
) -> (e: OutputExplanation)
    requires
        v.w.d == t.opened.d && v.w.sem == t.opened.sem && v.w.r.weights == t.opened.weights,
        rewrites_keep_reference(v.w.sem.policy, v.w.d.reference_graph, v.w.d.cert)
            && reference_names_full(v.w.sem.policy, v.w.d.reference_graph, v.w.d.cert),
        graph_fits(v.w.d, rule.links),
        valued(v.w.sem, v.w.d, v.w.r, v.all),
        segments_ok(v.w, rule, q, runs_after(t, q), segs, y),
        forall|p: ReqId| #[trigger]
            v.w.m.contains_key(p) ==> input_whole(v.w, rule.links, v.w.m[p]),
        request_dependencies_and_leaves_valid(v.w, rule.links, rule.place, rule.request),
        loaded_from(v.w.r.step_graph, rule.links) && step_graph_wf(v.w.r.step_graph),
        i < y.len() && clean_outputs(v.w, rule.links, giving_steps(segs)).contains(i),
    ensures
        explains_output(
            reference_of(t.opened),
            rule,
            SeededRequest { input: v.w.m[q].input, seed: v.w.m[q].resolved_seed },
            y,
            i,
            e,
        ),
        part_of(
            e,
            SharedValuation { step_graph: v.w.r.step_graph, ingress: v.w.r.ingress, env: v.all },
        ),
        e.steps == steps_to(segs, i),
{
    let w = v.w;
    reveal(explanation_of);
    let l = rule.links;
    let k = lemma_segment_at(w, rule, q, runs_after(t, q), segs, y, i);
    reveal(segment_ok);
    // The run that gave it, its chain, and the outputs that this one reaches.
    let (p, s, from) = (
        request_id_of_attempt(q, runs_after(t, q), segs[k].run),
        segs[k].steps,
        given_before(segs, k),
    );
    let ys = y.take(s.len() as int);
    assert(w.m.contains_key(p));
    let ask = SeededRequest { input: w.m[p].input, seed: w.m[p].resolved_seed };
    assert(clean(
        evaluation_context_of(w.sem, w.d, w.r),
        run_taint(w.sem, w.d, w.r),
        output_of(l, s[i as int]),
    )) by {
        reveal(clean_outputs);
    }
    lemma_fits_shape(w.d, l);
    let run = RunChain { q: p, steps: s, outs: ys, from };
    let env = lemma_cut_env(v, rule, run, i);
    let e = explanation_of(w, l, w.m[p], s, i, env);
    lemma_one_history(w, rule, run, i, env);
    lemma_own_values(w, rule, run, i, env);
    assert(forall|j: int| 0 <= j <= i ==> #[trigger] e.steps[j] == s[j] && y[j] == ys[j]);
    assert(own_values(optimized_graph(w.d), w.sem.codecs, rule, ask, y, e)) by {
        reveal(own_values);
        assert forall|j: int| 0 < j < e.steps.len() implies y[j - 1] == #[trigger] ys[j - 1] by {}
    }
    assert forall|v: ValueId| #[trigger] env.contains_key(v) implies env[v] is Ok
        && explanation_may_read(optimized_graph(w.d), w.sem.codecs, l, ask.input, e, v) by {
        lemma_near_is_here(w, rule, p, s, i, env, v);
    }
    reveal(explains_output);
    reveal(part_of);
    e
}

/// A rewrite that verified startup admits keeps the graph's shape.
proof fn lemma_fits_shape(d: Deployment, l: LinksV)
    requires
        graph_fits(d, l),
    ensures
        operator_graph_shape_ok(optimized_graph(d)),
{
}

/// The graph of steps up to the last invocation that was read is well formed, as the whole one is:
/// that invocation cuts no group.
proof fn lemma_cut_wf(t: SessionTrace, w: Served, k: int)
    requires
        run_serves(t, w) && run_of(t, w),
        steps_read_loaded_weights(t) && one_word_place(t.opened) && t.opened.rules.contains_key(k),
    ensures
        step_graph_wf(rule_run(t, w, k).r.step_graph),
{
    reveal(run_serves);
    let (c, a) = (read_run(t, w), word_place(t.opened));
    assert(!is_feed(a, c.r.step_graph.group)) by {
        reveal(one_word_place);
        assert(feed_edge_apart(t.opened.rules[k].links, a));
        reveal(feed_edge_apart);
        reveal(steps_read_loaded_weights);
        reveal(run_of);
        reveal(cut);
    }
    lemma_seen_wf(c, a);
}

/// What is near an output is of its history.
proof fn lemma_near_is_here(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    s: Seq<StepId>,
    i: nat,
    env: Env,
    v: ValueId,
)
    requires
        i < s.len() && super::cone::near(w, rule.links, q, s, i, v),
        loaded_from(w.r.step_graph, rule.links) && aux_input_kinds_ok(
            optimized_graph(w.d),
            rule.links,
        ),
    ensures
        explanation_may_read(
            optimized_graph(w.d),
            w.sem.codecs,
            rule.links,
            w.m[q].input,
            explanation_of(w, rule.links, w.m[q], s, i, env),
            v,
        ),
{
    reveal(explanation_of);
    let e = explanation_of(w, rule.links, w.m[q], s, i, env);
    reveal(super::cone::near);
    if exists|j: int| 0 <= j <= i && j < s.len() && #[trigger] s[j] == v.step {
        let j = choose|j: int| 0 <= j <= i && j < s.len() && #[trigger] s[j] == v.step;
        assert(e.steps[j] == v.step);
        assert(of_history(e, v.step));
    } else if aux_input_step(served_step_context(w), rule.links, w.m[q].input, v.step) {
        lemma_aux_input_loaded(w, rule.links, w.m[q].input, v.step);
        assert(seen_in(optimized_graph(w.d), w.sem.codecs, e) == served_step_context(w));
    }
}

/// The run of rule `k` has the trace's deployment, meaning and weights.
proof fn lemma_run_opened(t: SessionTrace, w: Served, k: int)
    requires
        run_of(t, w),
    ensures
        ({
            let c = rule_run(t, w, k);
            c.d == t.opened.d && c.sem == t.opened.sem && c.r.weights == t.opened.weights && c.r
                == seen_read(t, w).r
        }),
{
    let r = read_run(t, w).r;
    lemma_seen_rest(r, word_place(t.opened), r.emitted);
    reveal(run_of);
    reveal(cut);
}

/// **What a client read is its answer.**
pub proof fn theorem_one_client(t: SessionTrace, w: Served, q: ReqId, items: Seq<ItemV>)
    requires
        release_claim(t) && run_of(t, w),
        forall|k: int| #[trigger]
            t.opened.rules.contains_key(k) ==> graph_fits(t.opened.d, t.opened.rules[k].links),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
        client_may_have_read(t, q, items),
    ensures
        one_client(t, w, q, items),
{
    let all = theorem_all_clients(t, w);
    reveal(all_clients_on);
    reveal(client_on);
    reveal(one_client);
}

/// **What all clients of a run read lies on one valuation of it.** Its choice is made once, before
/// any client is named.
pub proof fn theorem_all_clients(t: SessionTrace, w: Served) -> (env: Env)
    requires
        release_claim(t) && run_of(t, w),
        forall|k: int| #[trigger]
            t.opened.rules.contains_key(k) ==> graph_fits(t.opened.d, t.opened.rules[k].links),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
    ensures
        all_clients_on(t, w, env),
{
    let c = seen_read(t, w);
    assert(c.sem == t.opened.sem && c.d == t.opened.d) by {
        reveal(run_of);
    }
    assert(serve_holds(c.sem, c.d, c.r)) by {
        reveal(release_claim);
        reveal(run_serves);
    }
    let env = lemma_valued(c.sem, c.d, c.r);
    assert(coral_spec::model::eval::explains(
        evaluation_context_of(c.sem, c.d, c.r),
        coral_spec::execution::run::run_taint(c.sem, c.d, c.r),
        env,
    )) by {
        reveal(valued);
    }
    assert forall|q: ReqId, items: Seq<ItemV>| #[trigger]
        client_may_have_read(t, q, items) implies client_on(
        t,
        w,
        q,
        items,
        SharedValuation { step_graph: c.r.step_graph, ingress: c.r.ingress, env },
    ) by {
        lemma_client_on(t, w, env, q, items);
    }
    assert(one_word_place(t.opened)) by {
        reveal(release_claim);
    }
    reveal(all_clients_on);
    env
}

/// One client's words lie on the run's valuation `all`.
proof fn lemma_client_on(t: SessionTrace, w: Served, all: Env, q: ReqId, items: Seq<ItemV>)
    requires
        release_claim(t) && run_of(t, w),
        forall|k: int| #[trigger]
            t.opened.rules.contains_key(k) ==> graph_fits(t.opened.d, t.opened.rules[k].links),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
        valued(t.opened.sem, t.opened.d, seen_read(t, w).r, all),
        client_may_have_read(t, q, items),
    ensures
        client_on(
            t,
            w,
            q,
            items,
            SharedValuation {
                step_graph: seen_read(t, w).r.step_graph,
                ingress: seen_read(t, w).r.ingress,
                env: all,
            },
        ),
{
    let shared = SharedValuation {
        step_graph: seen_read(t, w).r.step_graph,
        ingress: seen_read(t, w).r.ingress,
        env: all,
    };
    assert(t.client_outputs.contains_key(q) && first_of(items, t.client_outputs[q])) by {
        reveal(client_may_have_read);
        reveal(first_of);
    }
    reveal(client_on);
    if was_answered(items) {
        let k = t.asked[q].rule.0 as int;
        let (rule, c, x) = (t.opened.rules[k], rule_run(t, w, k), t.client_outputs[q]);
        assert(x.chunks.len() > 0 || x.done) by {
            reveal(was_answered);
            reveal(first_of);
            let n = choose|n: int|
                0 <= n < items.len() && ((#[trigger] items[n]) is Chunk || items[n] == ItemV::End {
                    done: true,
                });
            assert(items[n] is Chunk || items[n] is End);
        }
        assert(run_serves(t, w)) by {
            reveal(release_claim);
        }
        assert(rewrites_keep_reference(
            t.opened.sem.policy,
            t.opened.d.reference_graph,
            t.opened.d.cert,
        ) && reference_names_full(t.opened.sem.policy, t.opened.d.reference_graph, t.opened.d.cert))
            by {
            reveal(release_claim);
        }
        assert(client_output_valid_in_trace(t, w, q) && table_asked(t, read_run(t, w).m)) by {
            reveal(run_serves);
        }
        assert(reads_own(t, w, k) && inputs_whole(t, w, k)) by {
            reveal(run_serves);
        }
        lemma_run_opened(t, w, k);
        assert(client_output_valid(c, rule, runs_after(t, q), q, x));
        reveal(client_output_valid);
        let again = runs_after(t, q);
        let (segs, y) = choose|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
            segments_ok(c, rule, q, again, segs, y) && output_tokens_in_order(x, y) && (rule.cut)(
                c.m[q].input,
                x,
                y,
            );
        assert(client_output_from_segments(c, rule, again, q, x, segs, y)) by {
            reveal(client_output_from_segments);
        }
        assert(c.m[q].input == t.asked[q] && (rule.admits)(t.asked[q]) && ((rule.seed)(
            t.asked[q],
        ) matches Some(z) ==> c.m[q].resolved_seed == z)) by {
            reveal(table_asked);
            reveal(entry_asked);
            assert(read_run(t, w).m.contains_key(q) && c.m[q] == read_run(t, w).m[q]);
            // The number of a client's request is no later run's.
            assert(resumption_ids_unique_and_fresh(t)) by {
                reveal(release_claim);
            }
            reveal(resumption_ids_unique_and_fresh);
        }
        assert forall|p: ReqId| #[trigger] c.m.contains_key(p) implies input_whole(
            c,
            rule.links,
            c.m[p],
        ) by {
            reveal(inputs_whole);
        }
        assert(c.r.step_graph.steps.len() > 0) by {
            assert(input_whole(c, rule.links, c.m[q]));
            reveal(input_whole);
        }
        assert(steps_read_loaded_weights(t) && one_word_place(t.opened)) by {
            reveal(release_claim);
        }
        lemma_loaded_cut(t, w, k);
        lemma_cut_wf(t, w, k);
        let clean = clean_outputs(c, rule.links, giving_steps(segs));
        let on = |i: nat| steps_to(segs, i);
        let ask = SeededRequest { input: t.asked[q], seed: c.m[q].resolved_seed };
        assert(each_explained_on(reference_of(t.opened), rule, ask, on, y, clean, shared)) by {
            reveal(each_explained_on);
            assert forall|i: nat| i < y.len() && #[trigger] clean.contains(i) implies exists|
                e: OutputExplanation,
            | #[trigger]
                explains_output(reference_of(t.opened), rule, ask, y, i, e) && part_of(e, shared)
                    && e.steps == on(i) by {
                let e = lemma_output_explained(t, ValuedRun { w: c, all }, rule, q, segs, y, i);
                assert(explains_output(reference_of(t.opened), rule, ask, y, i, e) && part_of(
                    e,
                    shared,
                ) && e.steps == on(i));
            }
        }
        assert(explained_on(reference_of(t.opened), rule, t.asked[q], on, y, clean, shared)) by {
            reveal(explained_on);
        }
        assert(each_explained(reference_of(t.opened), rule, ask, y, clean)) by {
            reveal(each_explained);
            reveal(each_explained_on);
        }
        assert(coral_spec::serving::aux_inputs::aux_inputs_fit(rule.links, t.asked[q])) by {
            assert(input_whole(c, rule.links, c.m[q]));
            reveal(input_whole);
        }
        assert(answer_by(reference_of(t.opened), rule, t.asked[q], items, y, clean)) by {
            reveal(answer_by);
            assert(forall|i: int| 0 <= i < y.len() ==> rule.valid.contains(#[trigger] y[i])) by {
                assert forall|i: int| 0 <= i < y.len() implies rule.valid.contains(
                    #[trigger] y[i],
                ) by {
                    let _p = lemma_given_at(c, rule, q, again, segs, y, i as nat);
                }
            }
        }
    }
}

} // verus!
