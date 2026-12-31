//! **What is computed together stays on its request's input** (`groups_stay`). On a request's chain
//! the input tokens of one value stand directly after one another (`lemma_chain_run`), so the last
//! step of an input token's group is the chain's step at the last input token of its value.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::super::step_graph::lemma_chain_parent;
use super::*;
#[cfg(verus_keep_ghost)]
use crate::lineage::keys::starts_whole;
use crate::lineage::keys::next_key::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{group_end, group_whole};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::group_of_one;
use vstd::prelude::*;

verus! {

/// The steps of the chain that ends at `x` hold the tokens `tokens`, all known: what the record
/// says of a request's last input step.
// verus-lint: allow(no-new-open-spec): the premises of lemma_chain_run, together
pub(super) open spec fn chain_has(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    x: StepId,
    tokens: Seq<TensorDataV>,
) -> bool {
    let c = edge_chain(d, l.input_edge, x);
    &&& t.steps.len() == d.steps.len()
    &&& held(t.steps, c, tokens) && input_tokens_whole(l.values, tokens)
    &&& forall|i: int|
        0 <= i < c.len() ==> (#[trigger] c[i]).0 < d.steps.len() && line(t.steps, c[i]).took is Some
}

/// Input token `i` alone says how many steps are computed together after step `i` of a chain that
/// holds the tokens `tokens` (`chain_has`), whoever linked the step.
pub(super) proof fn lemma_chain_group_steps_after(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    x: StepId,
    tokens: Seq<TensorDataV>,
    i: int,
)
    requires
        values_right(d, l, t),
        chain_has(d, l, t, x, tokens),
        0 <= i < tokens.len(),
    ensures
        ({
            let ln = line(t.steps, edge_chain(d, l.input_edge, x)[i]);
            &&& ln.token == Some(tokens[i]) && group_steps_after(l.values, ln)
                == input_tokens_computed_after(l.values, token_id_in(tokens[i]))
            &&& !starts_whole(l.values, token_id_in(tokens[i])) ==> continues_input_value(
                l.values,
                ln,
            )
        }),
{
    let c = edge_chain(d, l.input_edge, x);
    let ln = line(t.steps, c[i]);
    assert(ln.token == Some(tokens[i]));
    if ln.fed {
        reveal(values_right);
        reveal(fed_plain);
        assert(!valued(l.values, token_id_in(tokens[i])));
        lemma_plain_alone(l.values, token_id_in(tokens[i]));
    }
}

/// **The input tokens of one value stand directly one after the other on a chain**: the step of
/// input token `i + m` comes `m` steps after that of input token `i`, for each `m` up to the number
/// of input tokens that are computed together after input token `i`.
pub(super) proof fn lemma_chain_run(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    x: StepId,
    tokens: Seq<TensorDataV>,
    i: int,
    m: nat,
)
    requires
        values_right(d, l, t),
        token_ranges_apart(l.values),
        chain_has(d, l, t, x, tokens),
        0 <= i < tokens.len(),
        m <= input_tokens_computed_after(l.values, token_id_in(tokens[i])),
    ensures
        i + m < tokens.len(),
        input_tokens_computed_after(l.values, token_id_in(tokens[i + m]))
            == input_tokens_computed_after(l.values, token_id_in(tokens[i])) - m,
        edge_chain(d, l.input_edge, x)[i + m] == StepId(edge_chain(d, l.input_edge, x)[i].0 + m),
    decreases m,
{
    let c = edge_chain(d, l.input_edge, x);
    if m > 0 {
        lemma_chain_run(d, l, t, x, tokens, i, (m - 1) as nat);
        let k = i + m - 1;
        reveal(input_tokens_whole);
        assert(input_tokens_computed_after(l.values, token_id_in(tokens[k])) > 0);
        assert(token_id_in(tokens[k + 1]) == token_id_in(tokens[k]) + 1);
        lemma_next_key(l.values, token_id_in(tokens[k]));
        lemma_chain_group_steps_after(d, l, t, x, tokens, k + 1);
        let s = c[k + 1];
        assert(follows_previous_step(d, l, s)) by {
            reveal(values_right);
            reveal(groups_right);
            assert(continues_input_value(l.values, line(t.steps, s)));
        }
        lemma_chain_parent(d, l.input_edge, x, k + 1, StepId((s.0 - 1) as nat));
    }
}

/// **The last step of the group of step `i` of a chain**: it stands as many places after step `i`
/// on the chain as input tokens are computed together after input token `i`.
pub(super) proof fn lemma_chain_last(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    x: StepId,
    tokens: Seq<TensorDataV>,
    i: int,
)
    requires
        values_right(d, l, t),
        token_ranges_apart(l.values),
        chain_has(d, l, t, x, tokens),
        0 <= i < tokens.len(),
    ensures
        ({
            let (c, b) = (
                edge_chain(d, l.input_edge, x),
                input_tokens_computed_after(l.values, token_id_in(tokens[i])),
            );
            i + b < tokens.len() && d.steps[c[i].0 as int].last == c[i + b as int]
        }),
{
    lemma_chain_group_steps_after(d, l, t, x, tokens, i);
    lemma_chain_run(
        d,
        l,
        t,
        x,
        tokens,
        i,
        input_tokens_computed_after(l.values, token_id_in(tokens[i])),
    );
    lemma_values_at(d, l, t, edge_chain(d, l.input_edge, x)[i]);
}

/// The kinds of a rule whose links fit the graph have no token in common.
pub(super) proof fn lemma_links_apart(w: Served, lk: LinksV)
    requires
        links_ok(optimized_graph(w.d), lk),
    ensures
        token_ranges_apart(value_links(lk)),
{
    reveal(links_ok);
    reveal(coral_spec::serving::aux_inputs::aux_input_kinds_ok);
    let vs = value_links(lk);
    assert forall|a: int, b: int| 0 <= a < b < vs.len() implies (#[trigger] vs[a]).first
        + vs[a].tokens <= (#[trigger] vs[b]).first || vs[b].first + vs[b].tokens <= vs[a].first by {
        assert(coral_spec::serving::aux_inputs::kinds_apart(
            lk.aux_input_kinds[a],
            lk.aux_input_kinds[b],
        ));
    }
}

/// The chain of request `q` of the table holds its input tokens.
pub(super) proof fn lemma_table_chain(w: Served, lk: LinksV, t: LineageLog, q: ReqId)
    requires
        requests_ok(t, w.r.step_graph, lk.input_edge),
        run_matches_log_inputs(w.r, lk, w.sem.codecs, t),
        map_agrees(w, lk, t),
        record_step_graph_ok(w.r.step_graph, step_graph_links(lk), t),
        values_right(w.r.step_graph, step_graph_links(lk), t),
        w.m.contains_key(q),
    ensures
        t.reqs.contains_key(q) && t.reqs[q].last is Some,
        chain_has(w.r.step_graph, step_graph_links(lk), t, t.reqs[q].last->0, t.reqs[q].tokens),
        chain_of(w.r, lk, w.m[q]) == edge_chain(w.r.step_graph, lk.input_edge, t.reqs[q].last->0),
{
    lemma_last(w, lk, t, q);
    lemma_step_graph_links(lk);
    assert(t.reqs.contains_key(q) && t.reqs[q].last is Some) by {
        reveal(map_agrees);
        reveal(entry_agrees);
        assert(entry_agrees(w, lk, t, q, w.m[q]));
    }
    lemma_ok_len(t, w.r.step_graph, lk.input_edge);
    let (c, x) = (edge_chain(w.r.step_graph, lk.input_edge, t.reqs[q].last->0), t.reqs[q].last->0);
    assert(input_tokens_whole(step_graph_links(lk).values, t.reqs[q].tokens)) by {
        reveal(values_right);
        reveal(reqs_keyed);
    }
    assert forall|i: int| 0 <= i < c.len() implies (#[trigger] c[i]).0 < w.r.step_graph.steps.len()
        && line(t.steps, c[i]).took is Some by {
        reveal(record_step_graph_ok);
        reveal(step_graph_req_ok);
        assert(step_graph_req_ok(w.r.step_graph, step_graph_links(lk), t, q, x));
    }
}

/// The group of the chain's step `i` ends on the chain.
proof fn lemma_end_on_chain(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    x: StepId,
    tokens: Seq<TensorDataV>,
    i: int,
)
    requires
        values_right(d, l, t) && token_ranges_apart(l.values) && chain_has(d, l, t, x, tokens),
        0 <= i < tokens.len(),
    ensures
        edge_chain(d, l.input_edge, x).contains(group_end(d, edge_chain(d, l.input_edge, x)[i])),
{
    let c = edge_chain(d, l.input_edge, x);
    lemma_chain_last(d, l, t, x, tokens, i);
    assert(c.contains(c[i]));
    assert(c.contains(c[i + input_tokens_computed_after(l.values, token_id_in(tokens[i])) as int]));
}

/// The last step of the chain is computed alone, and each other step of the chain has a lower
/// number than it.
proof fn lemma_end_alone(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    x: StepId,
    tokens: Seq<TensorDataV>,
    i: int,
)
    requires
        values_right(d, l, t) && token_ranges_apart(l.values) && chain_has(d, l, t, x, tokens),
        0 <= i < tokens.len(),
    ensures
        group_of_one(d, edge_chain(d, l.input_edge, x)[i]) || edge_chain(d, l.input_edge, x)[i].0
            < x.0,
{
    let c = edge_chain(d, l.input_edge, x);
    lemma_chain_rises(d, l.input_edge, x);
    if i < c.len() - 1 {
        assert(c[i].0 < c[c.len() - 1].0);
    } else {
        lemma_chain_last(d, l, t, x, tokens, i);
    }
}

/// What the table says of an own step of request `q`: it is on the chain or holds no client's input
/// token, and the first output step is not before the last input step.
proof fn lemma_own_step(w: Served, lk: LinksV, t: LineageLog, q: ReqId, s: StepId)
    requires
        map_agrees(w, lk, t) && w.m.contains_key(q),
    ensures
        (t.reqs[q].last->0).0 <= w.m[q].first_out,
        w.m[q].own.contains(s) ==> s.0 < t.steps.len() && (edge_chain(
            w.r.step_graph,
            lk.input_edge,
            t.reqs[q].last->0,
        ).contains(s) || line(t.steps, s).token is None || line(t.steps, s).fed),
{
    assert(entry_agrees(w, lk, t, q, w.m[q])) by {
        reveal(map_agrees);
    }
    reveal(entry_agrees);
}

/// The two clauses of `groups_stay` that speak of request `q`, for step `s`.
proof fn lemma_group_stays(w: Served, lk: LinksV, t: LineageLog, q: ReqId, s: StepId)
    requires
        requests_ok(t, w.r.step_graph, lk.input_edge),
        run_matches_log_inputs(w.r, lk, w.sem.codecs, t),
        map_agrees(w, lk, t),
        record_step_graph_ok(w.r.step_graph, step_graph_links(lk), t),
        values_right(w.r.step_graph, step_graph_links(lk), t),
        links_ok(optimized_graph(w.d), lk),
        w.m.contains_key(q),
    ensures
        chain_of(w.r, lk, w.m[q]).contains(s) ==> chain_of(w.r, lk, w.m[q]).contains(
            group_end(w.r.step_graph, s),
        ),
        w.m[q].own.contains(s) ==> group_of_one(w.r.step_graph, s) || chain_of(
            w.r,
            lk,
            w.m[q],
        ).contains(s) && s.0 < w.m[q].first_out,
{
    let d = w.r.step_graph;
    let l = step_graph_links(lk);
    let x = t.reqs[q].last->0;
    let tokens = t.reqs[q].tokens;
    let c = edge_chain(d, lk.input_edge, x);
    lemma_table_chain(w, lk, t, q);
    lemma_links_apart(w, lk);
    lemma_step_graph_links(lk);
    lemma_own_step(w, lk, t, q, s);
    if c.contains(s) {
        let i = choose|i: int| 0 <= i < c.len() && c[i] == s;
        lemma_end_on_chain(d, l, t, x, tokens, i);
        lemma_end_alone(d, l, t, x, tokens, i);
    } else if w.m[q].own.contains(s) {
        lemma_values_at(d, l, t, s);
    }
}

/// **What is computed together stays on its request's input**: `groups_right`, by the chain.
pub(super) proof fn lemma_groups_kept(w: Served, lk: LinksV, t: LineageLog)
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
    let (d, l) = (w.r.step_graph, step_graph_links(lk));
    lemma_ok_len(t, d, lk.input_edge);
    lemma_step_graph_links(lk);
    reveal(groups_stay);
    assert forall|q: ReqId, s: StepId| #[trigger]
        w.m.contains_key(q) && #[trigger] chain_of(w.r, lk, w.m[q]).contains(s) implies chain_of(
        w.r,
        lk,
        w.m[q],
    ).contains(group_end(d, s)) by {
        lemma_group_stays(w, lk, t, q, s);
    }
    assert forall|q: ReqId, s: StepId|
        w.m.contains_key(q) && #[trigger] w.m[q].own.contains(s) implies group_of_one(d, s)
        || chain_of(w.r, lk, w.m[q]).contains(s) && s.0 < w.m[q].first_out by {
        lemma_group_stays(w, lk, t, q, s);
    }
    assert forall|s: StepId| #[trigger] is_pad(optimized_graph(w.d), d, s) implies group_of_one(
        d,
        s,
    ) by {
        lemma_values_at(d, l, t, s);
        reveal(values_held);
        if lk.aux_input_kinds.len() == 0 {
            if let Some(x) = line(t.steps, s).token {
                crate::lineage::keys::lemma_no_kind(l.values, token_id_in(x));
            }
        }
    }
}

} // verus!
