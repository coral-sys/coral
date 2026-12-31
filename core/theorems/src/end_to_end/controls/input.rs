//! Controls of `inputs_whole`: servers that answer from a part of a request's input, from other
//! words than the client sent, from zeros in their place, or that begin a reply in the middle of
//! another one.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{is_pad, parent};
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{input_whole, inputs_whole, rule_run};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::run_of;
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    chain_of, input_tokens, input_value, input_token_step, takes_input_token, took_input_tokens,
};
use coral_spec::serving::request::{ReqId, Served};
use vstd::prelude::*;

verus! {

/// Control: **a part of the prompt is left out**: request `q` of rule `k` has begun, told or not,
/// and its input chain has fewer steps than its input has tokens. With no step at all it is the
/// server that skips every prompt.
proof fn control_prompt_cut_short(t: SessionTrace, w: Served, k: int, q: ReqId)
    requires
        run_of(t, w) && t.opened.rules.contains_key(k) && rule_run(t, w, k).m.contains_key(q),
        ({
            let (c, l) = (rule_run(t, w, k), t.opened.rules[k].links);
            chain_of(c.r, l, c.m[q]).len() < input_tokens(c.m[q].input).len()
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claim_input(t, w, k, q);
        reveal(input_whole);
        reveal(took_input_tokens);
    }
}

/// Control: **another word stands in the prompt**: the `i`-th step of the chain took in a value
/// that token `i` of the client's input does not mean.
proof fn control_prompt_other_word(t: SessionTrace, w: Served, k: int, q: ReqId, i: int)
    requires
        run_of(t, w) && t.opened.rules.contains_key(k) && rule_run(t, w, k).m.contains_key(q),
        ({
            let (c, l) = (rule_run(t, w, k), t.opened.rules[k].links);
            let steps = chain_of(c.r, l, c.m[q]);
            0 <= i < steps.len() && input_tokens(c.m[q].input)[i].meaning(c.sem.codecs) != Some(
                c.r.ingress[input_value(l, steps[i])],
            )
        }),
    ensures
        !release_claim(t),
{
    let (c, l) = (rule_run(t, w, k), t.opened.rules[k].links);
    if release_claim(t) {
        lemma_claim_input(t, w, k, q);
        reveal(input_whole);
        reveal(took_input_tokens);
        assert(takes_input_token(c.r, l, chain_of(c.r, l, c.m[q])[i]));
    }
}

/// Control: **zeros stand in the place of a word of the prompt**: the `i`-th step of the chain is a
/// padding step, whose values are zeros, or one that does not compute at the rule's input node; and
/// its leaf is noted with the client's very word, so `took_input_tokens` takes the server
/// (`took_input_tokens` may hold here).
proof fn control_prompt_of_padding(t: SessionTrace, w: Served, k: int, q: ReqId, i: int)
    requires
        run_of(t, w) && t.opened.rules.contains_key(k) && rule_run(t, w, k).m.contains_key(q),
        ({
            let (c, l) = (rule_run(t, w, k), t.opened.rules[k].links);
            let steps = chain_of(c.r, l, c.m[q]);
            0 <= i < steps.len() && (is_pad(optimized_graph(c.d), c.r.step_graph, steps[i])
                || !input_token_step(c, l, steps[i]))
        }),
    ensures
        !release_claim(t),
{
    let (c, l) = (rule_run(t, w, k), t.opened.rules[k].links);
    if release_claim(t) {
        lemma_claim_input(t, w, k, q);
        reveal(input_whole);
        let s = chain_of(c.r, l, c.m[q])[i];
        assert(input_token_step(c, l, s) && !is_pad(optimized_graph(c.d), c.r.step_graph, s));
    }
}

/// Control: **a first output step that is none**: it is of another stage than the rule's first one,
/// or it goes on from step `p`, over either edge between output steps, though it does not take in
/// the last token itself: so the reply would begin in the middle of another one.
proof fn control_first_step_goes_on(t: SessionTrace, w: Served, k: int, q: ReqId, p: StepId)
    requires
        run_of(t, w) && t.opened.rules.contains_key(k) && rule_run(t, w, k).m.contains_key(q),
        ({
            let (c, l) = (rule_run(t, w, k), t.opened.rules[k].links);
            let f = StepId(c.m[q].first_out);
            f.0 < c.r.step_graph.steps.len() && {
                ||| c.r.step_graph.steps[f.0 as int].stage != l.first_stage
                ||| !l.input_first && (parent(c.r.step_graph, f, l.across) == Some(p) || parent(
                    c.r.step_graph,
                    f,
                    l.within,
                ) == Some(p))
            }
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claim_input(t, w, k, q);
        reveal(input_whole);
    }
}

/// What the claim says of request `q` of rule `k`, in any run `w` that the trace can be.
pub proof fn lemma_claim_input(t: SessionTrace, w: Served, k: int, q: ReqId)
    requires
        release_claim(t) && run_of(t, w) && t.opened.rules.contains_key(k) && rule_run(
            t,
            w,
            k,
        ).m.contains_key(q),
    ensures
        input_whole(rule_run(t, w, k), t.opened.rules[k].links, rule_run(t, w, k).m[q]),
{
    reveal(release_claim);
    assert(run_serves(t, w));
    reveal(run_serves);
    assert(inputs_whole(t, w, k));
    reveal(inputs_whole);
}

} // verus!
