//! The bridge from the request record to `request_map_ok` (coral-runtime-plugin's statement): the
//! request map is right when the record is (`requests_ok`), the run holds what the record says
//! (`run_matches_log_inputs`), the table names it (`map_agrees`), lineage keeps
//! `record_step_graph_ok` over the step graph, and the rule's links fit the deployment's graph
//! (`links_ok` on the optimized graph, a clause of `rule_checked`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
mod request_values;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{leaves_covered, links_ok, stages_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    chain_of, edge_chain, feed_parent, input_tokens, input_value, last_input, load_step,
    input_token_step, takes_input_token, took_input_tokens,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::is_pad;
#[cfg(verus_keep_ghost)]
use super::values::*;
#[cfg(verus_keep_ghost)]
use crate::lineage::keys::{input_tokens_computed_after, number_of, value_links, valued, token_id_in};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_inputs_fit, together_end, uses, aux_input_edge};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::ValueId;
use vstd::prelude::*;

mod groups;

verus! {

// ---------------------------------------------------------------- What the deployment adds
/// Lineage's [`step_graph_parents_in`] gives `parents_in` for the run that holds what the record
/// says, for any `inside` that contains the steps of lineage's own (`din`).
proof fn lemma_parents_in(
    w: Served,
    lk: LinksV,
    t: LineageLog,
    q: ReqInput,
    s: StepId,
    din: spec_fn(StepId) -> bool,
    inside: spec_fn(StepId) -> bool,
)
    requires
        step_graph_parents_in(w.r.step_graph, step_graph_links(lk), t, s, din),
        run_matches_log_inputs(w.r, lk, w.sem.codecs, t),
        forall|p: StepId| #[trigger] din(p) ==> inside(p),
        // What the step reads over the edge of a kind of value is an auxiliary input of the
        // request.
        forall|e: EdgeId, p: StepId| #[trigger]
            parent(w.r.step_graph, s, e) == Some(p) && #[trigger] holds_value_for_edge(
                step_graph_links(lk),
                t,
                e,
                p,
            ) ==> aux_input_edge(lk, e) && holds_aux_input(w, lk, q, p),
    ensures
        parents_in(w, lk, q, s, inside),
{
    reveal(run_matches_log_inputs);
    reveal(step_graph_parents_in);
    reveal(parents_in);
    assert forall|e: EdgeId| #[trigger] parent(w.r.step_graph, s, e) is Some implies ({
        let p = parent(w.r.step_graph, s, e)->0;
        inside(p) || is_pad(optimized_graph(w.d), w.r.step_graph, p) || e == lk.load_edge
            && load_step(w, lk, p) || aux_input_edge(lk, e) && holds_aux_input(w, lk, q, p)
    }) by {
        let p = parent(w.r.step_graph, s, e)->0;
        if !din(p) && !holds_value_for_edge(step_graph_links(lk), t, e, p) {
            lemma_agrees_at(w.r, lk, w.sem.codecs, t, p);
        }
    }
}

/// A chain step at a stage that takes in an input token has the input node in the deployment's
/// graph: `links_ok` on the optimized graph (a clause of `rule_checked`) puts the input node in
/// every such stage, and makes it a client leaf of the graph.
pub proof fn lemma_row_step(w: Served, lk: LinksV, s: StepId)
    requires
        links_ok(optimized_graph(w.d), lk),
        chain_stage_ok(w.r.step_graph, step_graph_links(lk), s),
    ensures
        input_token_step(w, lk, s),
{
    reveal(links_ok);
    reveal(stages_ok);
    reveal(leaves_covered);
    reveal(input_token_step);
}

/// What lineage keeps of request `q`, with what the run and the deployment add, gives
/// `parents_stay`, `reads_own`, and that each chain step takes in an input token.
proof fn lemma_lineage_facts(w: Served, lk: LinksV, t: LineageLog, q: ReqId)
    requires
        run_matches_log_inputs(w.r, lk, w.sem.codecs, t),
        record_step_graph_ok(w.r.step_graph, step_graph_links(lk), t),
        links_ok(optimized_graph(w.d), lk),
        t.reqs.contains_key(q),
        t.reqs[q].last is Some,
        reads_aux_inputs(w, lk, t, q),
    ensures
        ({
            let c = edge_chain(w.r.step_graph, lk.input_edge, t.reqs[q].last->0);
            let own = own_steps_of(t, w.r.step_graph, lk.input_edge, q, t.reqs[q].last->0);
            &&& parents_stay(w, lk, t.reqs[q].input, c, own)
            &&& forall|i: int| 0 <= i < c.len() ==> input_token_step(w, lk, #[trigger] c[i])
            &&& forall|s: StepId| #[trigger] own.contains(s) ==> reads_own(w, lk, own, s)
        }),
{
    reveal(run_matches_log_inputs);
    reveal(record_step_graph_ok);
    reveal(step_graph_req_ok);
    let last = t.reqs[q].last->0;
    let c = edge_chain(w.r.step_graph, lk.input_edge, last);
    let own = own_steps_of(t, w.r.step_graph, lk.input_edge, q, last);
    lemma_step_graph_links(lk);
    assert(step_graph_req_ok(w.r.step_graph, step_graph_links(lk), t, q, last));
    reveal(step_graph_parents_stay);
    reveal(parents_stay);
    reveal(reads_aux_inputs);
    assert forall|s: StepId| #[trigger] own.contains(s) implies parents_in(
        w,
        lk,
        t.reqs[q].input,
        s,
        |p: StepId| own.contains(p) || c.contains(p),
    ) by {
        lemma_parents_in(
            w,
            lk,
            t,
            t.reqs[q].input,
            s,
            |p: StepId| own.contains(p) || c.contains(p),
            |p: StepId| own.contains(p) || c.contains(p),
        );
    }
    assert forall|i: int| 0 <= i < c.len() implies parents_in(
        w,
        lk,
        t.reqs[q].input,
        #[trigger] c[i],
        |p: StepId| c.contains(p),
    ) by {
        lemma_parents_in(
            w,
            lk,
            t,
            t.reqs[q].input,
            c[i],
            |p: StepId| c.contains(p),
            |p: StepId| c.contains(p),
        );
    }
    assert forall|i: int| 0 <= i < c.len() implies input_token_step(w, lk, #[trigger] c[i]) by {
        lemma_row_step(w, lk, c[i]);
    }
    assert forall|s: StepId| #[trigger] own.contains(s) implies reads_own(w, lk, own, s) by {
        assert(step_graph_reads_own(w.r.step_graph, step_graph_links(lk), own, s));
    }
}

/// The facts of request `q`'s last input step that the table reads.
proof fn lemma_last(w: Served, lk: LinksV, t: LineageLog, q: ReqId)
    requires
        requests_ok(t, w.r.step_graph, lk.input_edge),
        run_matches_log_inputs(w.r, lk, w.sem.codecs, t),
        map_agrees(w, lk, t),
        w.m.contains_key(q),
    ensures
        ({
            let l = t.reqs[q].last->0;
            let c = edge_chain(w.r.step_graph, lk.input_edge, l);
            &&& l.0 < t.steps.len() && line(t.steps, l).client_of(q)
            &&& line(t.steps, l).took == Some(t.reqs[q].tokens)
            &&& held(t.steps, c, t.reqs[q].tokens)
            &&& last_input(w.r, lk, w.m[q]) == Some(l)
            &&& chain_of(w.r, lk, w.m[q]) == c
            &&& line_ok(t.steps, w.r.step_graph, lk.input_edge, l)
            &&& c.len() >= 1 && c.last() == l
            &&& forall|i: int, j: int|
                0 <= i < j < c.len() ==> (#[trigger] c[i]).0 < (#[trigger] c[j]).0
            &&& forall|i: int| 0 <= i < c.len() ==> (#[trigger] c[i]).0 < t.steps.len()
        }),
{
    reveal(run_matches_log_inputs);
    reveal(map_agrees);
    reveal(entry_agrees);
    reveal(requests_ok);
    assert(entry_agrees(w, lk, t, q, w.m[q]));
    let l = t.reqs[q].last->0;
    assert(req_ok(t, q));
    let f = StepId(w.m[q].first_out);
    assert(last_input(w.r, lk, w.m[q]) == Some(l));
    assert(line_ok(t.steps, w.r.step_graph, lk.input_edge, l));
    lemma_chain_rises(w.r.step_graph, lk.input_edge, l);
    let c = edge_chain(w.r.step_graph, lk.input_edge, l);
    assert forall|i: int| 0 <= i < c.len() implies (#[trigger] c[i]).0 < t.steps.len() by {
        if i < c.len() - 1 {
            assert(c[i].0 < c[c.len() - 1].0);
        }
    }
}

/// The own input steps of request `q` (`own_input`): its chain's steps from place `base` on are its
/// own, hold input tokens that the client sent, and are of the input stage except for the first
/// output step.
proof fn lemma_own_input(w: Served, lk: LinksV, t: LineageLog, q: ReqId)
    requires
        requests_ok(t, w.r.step_graph, lk.input_edge),
        run_matches_log_inputs(w.r, lk, w.sem.codecs, t),
        map_agrees(w, lk, t),
        record_step_graph_ok(w.r.step_graph, step_graph_links(lk), t),
        links_ok(optimized_graph(w.d), lk),
        w.m.contains_key(q),
    ensures
        own_input(w.r, lk, chain_of(w.r, lk, w.m[q]), w.m[q]),
{
    reveal(run_matches_log_inputs);
    reveal(map_agrees);
    reveal(entry_agrees);
    reveal(record_step_graph_ok);
    reveal(step_graph_req_ok);
    reveal(own_input);
    lemma_last(w, lk, t, q);
    assert(entry_agrees(w, lk, t, q, w.m[q]));
    let spec = w.m[q];
    let l = t.reqs[q].last->0;
    let c = edge_chain(w.r.step_graph, lk.input_edge, l);
    let b = line(t.steps, l).base;
    assert(step_graph_req_ok(w.r.step_graph, step_graph_links(lk), t, q, l));
    assert forall|i: int| 0 <= i < c.len() implies (#[trigger] spec.own.contains(c[i]) <==> i
        >= spec.base) by {
        if i >= spec.base {
            if i > spec.base {
                assert(c[spec.base as int].0 < c[i].0);
            }
            assert(line(t.steps, c[i]).client_of(q));
        } else {
            assert(c[i].0 < c[spec.base as int].0);
        }
    }
    assert forall|i: int| spec.base <= i < c.len() implies #[trigger] client_row(w.r, lk, c[i]) by {
        if i > spec.base {
            assert(c[spec.base as int].0 < c[i].0);
        }
        assert(line(t.steps, c[i]).client_of(q));
        lemma_agrees_at(w.r, lk, w.sem.codecs, t, c[i]);
    }
    assert forall|i: int|
        spec.base <= i < c.len() && c[i] != StepId(spec.first_out) implies w.r.step_graph.steps[(
    #[trigger] c[i]).0 as int].stage == lk.input_stage by {
        assert(spec.own.contains(c[i]));
    }
}

/// The chain of request `q` took in its input tokens, and none of them on the GPU.
proof fn lemma_chain_input_tokens(w: Served, lk: LinksV, t: LineageLog, q: ReqId)
    requires
        reqs_keyed(value_links(lk), t) && fed_plain(step_graph_links(lk), t),
        requests_ok(t, w.r.step_graph, lk.input_edge),
        run_matches_log_inputs(w.r, lk, w.sem.codecs, t),
        map_agrees(w, lk, t),
        record_step_graph_ok(w.r.step_graph, step_graph_links(lk), t),
        w.m.contains_key(q),
    ensures
        took_input_tokens(
            w.r,
            lk,
            w.sem.codecs,
            chain_of(w.r, lk, w.m[q]),
            input_tokens(w.m[q].input),
        ),
{
    lemma_last(w, lk, t, q);
    lemma_step_graph_links(lk);
    let l = t.reqs[q].last->0;
    let c = edge_chain(w.r.step_graph, lk.input_edge, l);
    let cx = w.sem.codecs;
    let (tokens, keys, vs) = (input_tokens(w.m[q].input), t.reqs[q].tokens, value_links(lk));
    let kept = tokens_of_keys(vs, keys);
    assert(t.reqs.contains_key(q) && t.reqs[q].last is Some && w.m[q].input == t.reqs[q].input) by {
        reveal(map_agrees);
        reveal(entry_agrees);
        assert(entry_agrees(w, lk, t, q, w.m[q]));
    }
    assert(input_tokens_mean_same(tokens, kept)) by {
        reveal(reqs_keyed);
    }
    assert(forall|i: int|
        0 <= i < c.len() ==> step_graph_feed_parent(
            w.r.step_graph,
            step_graph_links(lk),
            #[trigger] c[i],
        ) is None && line(t.steps, c[i]).took is Some) by {
        reveal(record_step_graph_ok);
        reveal(step_graph_req_ok);
        assert(step_graph_req_ok(w.r.step_graph, step_graph_links(lk), t, q, l));
    }
    // A step of the chain whose token the engine fed for another request holds a token of text, so
    // this request has a token of text there too.
    assert forall|i: int| 0 <= i < c.len() implies held_step_input(
        vs,
        #[trigger] line(t.steps, c[i]),
    ) == kept[i] by {
        let ln = line(t.steps, c[i]);
        assert(ln.token == Some(keys[i]));
        if ln.fed {
            assert(ln.took is Some);
            reveal(fed_plain);
            assert(!valued(vs, token_id_in(keys[i])));
        }
    }
    reveal(input_tokens_mean_same);
    reveal(took_input_tokens);
    assert forall|i: int| 0 <= i < c.len() implies #[trigger] takes_input_token(w.r, lk, c[i])
        && feed_parent(w.r.step_graph, lk, c[i]) is None && tokens[i].meaning(cx) == Some(
        w.r.ingress[input_value(lk, c[i])],
    ) by {
        lemma_agrees_at(w.r, lk, cx, t, c[i]);
        assert(line(t.steps, c[i]).token == Some(keys[i]) && held_step_input(
            vs,
            line(t.steps, c[i]),
        ) == kept[i]);
        assert(tokens[i].meaning(cx) == kept[i].meaning(cx));
        assert(step_graph_feed_parent(w.r.step_graph, step_graph_links(lk), c[i]) is None);
    }
}

// ---------------------------------------------------------------- The auxiliary inputs of a
// request
/// **The keys of a request's input tokens say what the claim's `uses` says**: input token `i` has
/// the number of a value of kind `k` if and only if the prompt has one there, and that number names
/// the bytes of that very value; after an input token, as many tokens are computed together with it
/// as the claim says; and the auxiliary inputs of the request fit its prompt. Admission shows it:
/// the ledger gives the numbers, and the tokens give the places.
#[verifier::opaque]
pub open spec fn aux_inputs_keyed(l: LinksV, rl: ReqLine) -> bool {
    let vs = value_links(l);
    &&& aux_inputs_fit(l, rl.input)
    &&& forall|i: int, k: int|
        0 <= i < rl.tokens.len() && 0 <= k < l.aux_input_kinds.len() ==> match #[trigger] uses(
            l.aux_input_kinds[k],
            rl.input,
            i,
        ) {
            None => number_of(vs, token_id_in(rl.tokens[i]), k) is None,
            Some(j) => 0 < j < rl.input.inputs.len() && rl.input.inputs[j as int].name
                == l.aux_input_kinds[k].name && (number_of(
                vs,
                token_id_in(rl.tokens[i]),
                k,
            ) matches Some(n) && rl.aux_inputs.contains_key((k as nat, n)) && rl.aux_inputs[(
                k as nat,
                n,
            )] == rl.input.inputs[j as int].data),
        }
    &&& forall|i: int|
        0 <= i < rl.tokens.len() ==> #[trigger] together_end(l, rl.input, i) == i
            + input_tokens_computed_after(vs, token_id_in(rl.tokens[i])) < rl.tokens.len()
}

/// The keys of every request of the table say what the claim says (`aux_inputs_keyed`).
#[verifier::opaque]
pub open spec fn table_keyed(w: Served, l: LinksV, t: LineageLog) -> bool {
    forall|q: ReqId| #[trigger] w.m.contains_key(q) ==> aux_inputs_keyed(l, t.reqs[q])
}

/// **The run holds, at the leaf of each step that computes a value, the bytes that its line says**,
/// and these have the dimensions of their kind. Such a step is not padding, nor, where there is a
/// kind of value, is a step that holds a client's input token. The runner's obligation, as
/// `run_matches_log_inputs` is for the input tokens.
#[verifier::opaque]
pub open spec fn values_held(w: Served, l: LinksV, t: LineageLog) -> bool {
    &&& forall|s: StepId|
        s.0 < t.steps.len() ==> ((#[trigger] line(t.steps, s)).value matches Some(v) ==> v.kind
            < l.aux_input_kinds.len() && v.data.shape == l.aux_input_kinds[v.kind as int].shape && (
        {
            let id = ValueId { step: s, node: l.aux_input_kinds[v.kind as int].leaf };
            w.r.ingress.contains_key(id) && v.data.meaning(w.sem.codecs) == Some(w.r.ingress[id])
                && !is_pad(optimized_graph(w.d), w.r.step_graph, s)
        }))
    &&& l.aux_input_kinds.len() > 0 ==> forall|s: StepId|
        s.0 < t.steps.len() && (#[trigger] line(t.steps, s)).token is Some && !line(t.steps, s).fed
            ==> !is_pad(optimized_graph(w.d), w.r.step_graph, s)
}

/// If a step of request `q`'s chain, or one of its own steps, follows a step that holds a value
/// over the edge of a kind of value, then that value is an auxiliary input of the request.
#[verifier::opaque]
spec fn reads_aux_inputs(w: Served, lk: LinksV, t: LineageLog, q: ReqId) -> bool {
    let c = edge_chain(w.r.step_graph, lk.input_edge, t.reqs[q].last->0);
    let own = own_steps_of(t, w.r.step_graph, lk.input_edge, q, t.reqs[q].last->0);
    forall|s: StepId, e: EdgeId, p: StepId|
        (own.contains(s) || c.contains(s)) && #[trigger] parent(w.r.step_graph, s, e) == Some(p)
            && #[trigger] holds_value_for_edge(step_graph_links(lk), t, e, p) ==> aux_input_edge(
            lk,
            e,
        ) && holds_aux_input(w, lk, t.reqs[q].input, p)
}

/// **The auxiliary inputs of request `q` stand where its prompt has them** (`values_ok`), and
/// `parents_stay` has what it needs of them, from what lineage keeps of the values
/// (`values_right`), the request's keys and the run.
proof fn lemma_request_values(w: Served, lk: LinksV, t: LineageLog, q: ReqId)
    requires
        requests_ok(t, w.r.step_graph, lk.input_edge),
        run_matches_log_inputs(w.r, lk, w.sem.codecs, t),
        map_agrees(w, lk, t),
        record_step_graph_ok(w.r.step_graph, step_graph_links(lk), t),
        values_right(w.r.step_graph, step_graph_links(lk), t),
        values_held(w, lk, t),
        table_keyed(w, lk, t),
        links_ok(optimized_graph(w.d), lk),
        w.m.contains_key(q),
    ensures
        values_ok(w, lk, chain_of(w.r, lk, w.m[q]), w.m[q]),
        reads_aux_inputs(w, lk, t, q),
{
    request_values::lemma_request_values_shown(w, lk, t, q);
}

/// Request `q` of the table meets [`request_ok`].
proof fn lemma_request_ok(w: Served, lk: LinksV, t: LineageLog, q: ReqId)
    requires
        requests_ok(t, w.r.step_graph, lk.input_edge),
        run_matches_log_inputs(w.r, lk, w.sem.codecs, t),
        map_agrees(w, lk, t),
        record_step_graph_ok(w.r.step_graph, step_graph_links(lk), t),
        links_ok(optimized_graph(w.d), lk),
        values_right(w.r.step_graph, step_graph_links(lk), t),
        values_held(w, lk, t),
        table_keyed(w, lk, t),
        w.m.contains_key(q),
    ensures
        request_ok(w, lk, w.m[q]),
{
    lemma_request_values(w, lk, t, q);
    assert(reqs_keyed(value_links(lk), t) && fed_plain(step_graph_links(lk), t)) by {
        reveal(values_right);
        lemma_step_graph_links(lk);
    }
    reveal(run_matches_log_inputs);
    reveal(map_agrees);
    reveal(entry_agrees);
    reveal(record_step_graph_ok);
    reveal(step_graph_req_ok);
    reveal(request_ok);
    lemma_last(w, lk, t, q);
    lemma_own_input(w, lk, t, q);
    assert(entry_agrees(w, lk, t, q, w.m[q]));
    let spec = w.m[q];
    let l = t.reqs[q].last->0;
    let c = edge_chain(w.r.step_graph, lk.input_edge, l);
    let cx = w.sem.codecs;
    let f = StepId(spec.first_out);
    assert(step_graph_req_ok(w.r.step_graph, step_graph_links(lk), t, q, l));
    lemma_lineage_facts(w, lk, t, q);
    if !lk.input_first {
        lemma_agrees_at(w.r, lk, cx, t, f);
    }
    lemma_chain_input_tokens(w, lk, t, q);
    if lk.input_first {
        assert(c[c.len() - 1] == f);
        if spec.base < c.len() - 1 {
            assert(c[spec.base as int].0 < c[c.len() - 1].0);
        }
    } else {
        assert(l.0 < f.0);
        if c.contains(f) {
            let i = choose|i: int| 0 <= i < c.len() && c[i] == f;
            if i < c.len() - 1 {
                assert(c[i].0 < c[c.len() - 1].0);
            }
        }
    }
    assert(spec.own.contains(f));
    assert forall|s: StepId| #[trigger] spec.own.contains(s) implies s.0
        < w.r.step_graph.steps.len() && w.r.step_graph.steps[s.0 as int].stage != lk.load_stage by {
        reveal(requests_ok);
    }
    assert forall|s: StepId| #[trigger] spec.own.contains(s) && !c.contains(s) implies !client_row(
        w.r,
        lk,
        s,
    ) by {
        lemma_agrees_at(w.r, lk, cx, t, s);
    }
}

/// **What is computed together stays on its request's input**: `groups_right`, by the chain.
proof fn lemma_groups_stay(w: Served, lk: LinksV, t: LineageLog)
    requires
        requests_ok(t, w.r.step_graph, lk.input_edge),
        run_matches_log_inputs(w.r, lk, w.sem.codecs, t),
        map_agrees(w, lk, t),
        record_step_graph_ok(w.r.step_graph, step_graph_links(lk), t),
        values_right(w.r.step_graph, step_graph_links(lk), t),
        values_held(w, lk, t),
        links_ok(optimized_graph(w.d), lk),
    ensures
        groups_stay(w, lk),
{
    groups::lemma_groups_kept(w, lk, t);
}

/// `values_loaded`: a step that holds a value reads the load step's weights.
proof fn lemma_values_loaded(w: Served, lk: LinksV, t: LineageLog)
    requires
        run_matches_log_inputs(w.r, lk, w.sem.codecs, t),
        record_step_graph_ok(w.r.step_graph, step_graph_links(lk), t),
        values_right(w.r.step_graph, step_graph_links(lk), t),
        links_ok(optimized_graph(w.d), lk),
    ensures
        values_loaded(w, lk),
{
    request_values::lemma_values_loaded_shown(w, lk, t);
}

/// **The request map is right** when the record is, the run holds what the record says, the table
/// names it, lineage keeps what [`record_step_graph_ok`] says, and the rule's links fit the
/// deployment's graph. The values have to be right too: in the record (`values_right`), in the run
/// (`values_held`) and in the table (`table_keyed`).
pub proof fn lemma_request_map(w: Served, lk: LinksV, t: LineageLog)
    requires
        requests_ok(t, w.r.step_graph, lk.input_edge),
        run_matches_log_inputs(w.r, lk, w.sem.codecs, t),
        map_agrees(w, lk, t),
        record_step_graph_ok(w.r.step_graph, step_graph_links(lk), t),
        links_ok(optimized_graph(w.d), lk),
        values_right(w.r.step_graph, step_graph_links(lk), t),
        values_held(w, lk, t),
        table_keyed(w, lk, t),
    ensures
        request_map_ok(w, lk),
{
    lemma_step_graph_links(lk);
    if lk.aux_input_kinds.len() == 0 {
        lemma_ok_len(t, w.r.step_graph, lk.input_edge);
        lemma_lone_values(w.r.step_graph, step_graph_links(lk), t);
        lemma_lone_stay(w, lk);
        lemma_no_kind_loaded(w, lk);
    } else {
        lemma_values_loaded(w, lk, t);
        lemma_groups_stay(w, lk, t);
    }
    reveal(run_matches_log_inputs);
    reveal(map_agrees);
    reveal(entry_agrees);
    reveal(record_step_graph_ok);
    reveal(request_map_ok);
    assert forall|q: ReqId| #[trigger] w.m.contains_key(q) implies request_ok(w, lk, w.m[q]) by {
        lemma_request_ok(w, lk, t, q);
    }
    assert forall|q1: ReqId, q2: ReqId, s: StepId|
        w.m.contains_key(q1) && w.m.contains_key(q2) && #[trigger] w.m[q1].own.contains(s)
            && #[trigger] w.m[q2].own.contains(s) implies q1 == q2 by {
        assert(entry_agrees(w, lk, t, q1, w.m[q1]));
        assert(entry_agrees(w, lk, t, q2, w.m[q2]));
    }
}

} // verus!
