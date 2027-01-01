//! **The request map stays right when more tokens count as read** (`lemma_map_read`). In the run as
//! it is read a step that took its token on the device has no feed edge and holds the token at its
//! input leaf. A request's input chain has no such step to begin with (`took_input_tokens`), and
//! every other clause of the map asks that a parent is of some set of steps, which fewer parents
//! meet as well.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::group_whole;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{reads_own_aux_inputs, together_end, uses, uses_kind};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{input_token_step, input_value, load_step, takes_input_token};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ends_with;
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::seen_rule::lemma_brought_seen;

verus! {

/// What the clauses of the map read of a step, in the run as it is read: its stage and its group
/// stay, whether it takes in a token and from whom stays, and it has the parents that it had, but
/// for a feed edge.
proof fn lemma_same_steps(w: Served, l: LinksV, t: TokenSources)
    requires
        reads_so(w, l, t),
    ensures
        ({
            let (y, d, d2) = (seen_of(w, t), w.r.step_graph, seen_of(w, t).r.step_graph);
            &&& y == (Served { r: y.r, ..w }) && d2.steps.len() == d.steps.len()
            &&& y.r.engine_fed == w.r.engine_fed
            &&& forall|i: int|
                0 <= i < d.steps.len() ==> (#[trigger] d2.steps[i]).stage == d.steps[i].stage
                    && d2.steps[i].last == d.steps[i].last
            &&& forall|s: StepId, e: EdgeId| #[trigger]
                parent(d2, s, e) is Some ==> parent(d2, s, e) == parent(d, s, e)
            &&& forall|s: StepId, e: EdgeId|
                e != l.feed->0.edge ==> #[trigger] parent(d2, s, e) == parent(d, s, e)
            &&& forall|s: StepId| #[trigger] group_end(d2, s) == group_end(d, s)
            &&& forall|s: StepId| #[trigger]
                takes_input_token(y.r, l, s) == takes_input_token(w.r, l, s)
        }),
{
    let (y, rd, d) = (seen_of(w, t), w.r.emitted, w.r.step_graph);
    lemma_fed_here(w, l, t);
    lemma_place(l, t);
    lemma_seen_rest(w.r, t, rd);
    let d2 = y.r.step_graph;
    assert forall|i: int| 0 <= i < d.steps.len() implies (#[trigger] d2.steps[i]).stage
        == d.steps[i].stage && d2.steps[i].last == d.steps[i].last by {
        assert(d2.steps[i] == step_seen(w.r, t, rd, i));
    }
    assert forall|s: StepId, e: EdgeId| #[trigger]
        parent(d2, s, e) == if is_feed(t, e) && word_read(w.r, t, rd, s) is Some {
            None
        } else {
            parent(d, s, e)
        } by {
        lemma_seen_parent(w.r, t, rd, s, e);
    }
    assert(step_graph_wf(d) && !is_feed(t, d.group)) by {
        reveal(reads_so);
    }
    lemma_seen_wf(w, t);
    assert forall|s: StepId| #[trigger] group_end(d2, s) == group_end(d, s) by {
        if s.0 < d.steps.len() {
            assert(group_whole(d, s) && group_whole(d2, s));
            assert(d2.steps[s.0 as int].last == d.steps[s.0 as int].last);
        }
    }
    assert forall|s: StepId| #[trigger]
        takes_input_token(y.r, l, s) == takes_input_token(w.r, l, s) by {
        lemma_seen_leaf(w.r, t, rd, input_value(l, s));
    }
}

/// The parents of step `s` stay in the set `inside` (`parents_in`).
proof fn lemma_parents_in_read(
    w: Served,
    l: LinksV,
    t: TokenSources,
    q: ReqInput,
    s: StepId,
    inside: spec_fn(StepId) -> bool,
)
    requires
        reads_so(w, l, t) && parents_in(w, l, q, s, inside),
    ensures
        parents_in(seen_of(w, t), l, q, s, inside),
{
    let y = seen_of(w, t);
    lemma_same_steps(w, l, t);
    lemma_brought_same(w, l, t, q);
    reveal(parents_in);
    assert forall|e: EdgeId| (#[trigger] parent(y.r.step_graph, s, e)) is Some implies ({
        let p = parent(y.r.step_graph, s, e)->0;
        inside(p) || is_pad(optimized_graph(y.d), y.r.step_graph, p) || e == l.load_edge
            && load_step(y, l, p) || aux_input_edge(l, e) && holds_aux_input(y, l, q, p)
    }) by {
        let p = parent(y.r.step_graph, s, e)->0;
        assert(parent(w.r.step_graph, s, e) == Some(p));
        assert(is_pad(optimized_graph(w.d), w.r.step_graph, p) ==> is_pad(
            optimized_graph(y.d),
            y.r.step_graph,
            p,
        ));
        assert(load_step(w, l, p) ==> load_step(y, l, p));
        assert(holds_aux_input(w, l, q, p) ==> holds_aux_input(y, l, q, p));
    }
}

/// A request's input chain took in the same tokens: none of its steps has a feed edge.
proof fn lemma_input_stays(w: Served, l: LinksV, t: TokenSources, c: Seq<StepId>, q: ReqInput)
    requires
        reads_so(w, l, t) && took_input_tokens(w.r, l, w.sem.codecs, c, input_tokens(q)),
    ensures
        took_input_tokens(seen_of(w, t).r, l, w.sem.codecs, c, input_tokens(q)),
{
    let (y, rd) = (seen_of(w, t), w.r.emitted);
    lemma_same_steps(w, l, t);
    lemma_fed_here(w, l, t);
    lemma_place(l, t);
    reveal(took_input_tokens);
    assert forall|i: int| 0 <= i < c.len() implies #[trigger] takes_input_token(y.r, l, c[i])
        && feed_parent(y.r.step_graph, l, c[i]) is None && input_tokens(q)[i].meaning(w.sem.codecs)
        == Some(y.r.ingress[input_value(l, c[i])]) by {
        assert(takes_input_token(w.r, l, c[i]) && feed_parent(w.r.step_graph, l, c[i]) is None);
        assert(parent(y.r.step_graph, c[i], l.feed->0.edge) is None);
        if word_read(w.r, t, rd, c[i]) is Some {
            let n = lemma_word_feed(w.r, t, rd, c[i]);
            assert(n == 0 && fed_by(w.r.step_graph, t, c[i], 0) is Some);
        }
        lemma_seen_leaf(w.r, t, rd, input_value(l, c[i]));
    }
}

/// The request's auxiliary inputs stand where the prompt has them.
proof fn lemma_values_stay(w: Served, l: LinksV, t: TokenSources, c: Seq<StepId>, q: ReqSpec)
    requires
        reads_so(w, l, t) && l.input_first && values_ok(w, l, c, q),
        forall|i: int| 0 <= i < c.len() ==> (#[trigger] c[i]).0 < w.r.step_graph.steps.len(),
    ensures
        values_ok(seen_of(w, t), l, c, q),
{
    let y = seen_of(w, t);
    lemma_same_steps(w, l, t);
    lemma_fed_here(w, l, t);
    lemma_place(l, t);
    reveal(values_ok);
    assert forall|i: int| 0 <= i < c.len() implies reads_own_aux_inputs(
        served_step_context(y),
        l,
        q.input,
        #[trigger] c[i],
        i,
    ) && ends_with(y.r.step_graph, c, i, together_end(l, q.input, i)) by {
        assert(reads_own_aux_inputs(served_step_context(w), l, q.input, c[i], i));
        assert(y.r.step_graph.steps[c[i].0 as int].last
            == w.r.step_graph.steps[c[i].0 as int].last);
        reveal(reads_own_aux_inputs);
        assert forall|k: int| 0 <= k < l.aux_input_kinds.len() implies uses_kind(
            served_step_context(y),
            l,
            #[trigger] l.aux_input_kinds[k],
            q.input,
            c[i],
            i,
        ) by {
            let b = l.aux_input_kinds[k];
            assert(uses_kind(served_step_context(w), l, b, q.input, c[i], i));
            assert(parent(y.r.step_graph, c[i], b.edge) == parent(w.r.step_graph, c[i], b.edge));
            if let Some(j) = uses(b, q.input, i) {
                let e = parent(w.r.step_graph, c[i], b.edge)->0;
                lemma_brought_seen(w, l, t, k, e, q.input.inputs[j as int].data);
            }
        }
    }
}

/// One request is placed right in the run as it is read.
proof fn lemma_request_read(w: Served, l: LinksV, t: TokenSources, q: ReqSpec)
    requires
        reads_so(w, l, t) && l.input_first && request_ok(w, l, q),
    ensures
        request_ok(seen_of(w, t), l, q),
{
    let y = seen_of(w, t);
    let c = chain_of(w.r, l, q);
    lemma_same_steps(w, l, t);
    lemma_fed_here(w, l, t);
    lemma_place(l, t);
    lemma_input_read(w, l, t, q);
    reveal(request_ok);
    let f = StepId(q.first_out);
    assert(parent(y.r.step_graph, f, l.input_edge) == parent(w.r.step_graph, f, l.input_edge));
    assert(last_input(y.r, l, q) == last_input(w.r, l, q));
    lemma_input_stays(w, l, t, c, q.input);
    assert forall|i: int| 0 <= i < c.len() implies input_token_step(y, l, #[trigger] c[i]) by {
        assert(input_token_step(w, l, c[i]));
        reveal(input_token_step);
    }
    assert(own_input(y.r, l, c, q)) by {
        assert(own_input(w.r, l, c, q));
        reveal(own_input);
        assert forall|i: int| q.base <= i < c.len() implies #[trigger] client_row(y.r, l, c[i]) by {
            assert(client_row(w.r, l, c[i]));
        }
        assert forall|i: int|
            q.base <= i < c.len() && c[i] != StepId(q.first_out) implies y.r.step_graph.steps[(
        #[trigger] c[i]).0 as int].stage == l.input_stage by {
            assert(input_token_step(w, l, c[i]));
            reveal(input_token_step);
        }
    }
    assert(parents_stay(y, l, q.input, c, q.own)) by {
        assert(parents_stay(w, l, q.input, c, q.own));
        reveal(parents_stay);
        let (a, b) = (|p: StepId| q.own.contains(p) || c.contains(p), |p: StepId| c.contains(p));
        assert forall|s: StepId| #[trigger] q.own.contains(s) implies parents_in(
            y,
            l,
            q.input,
            s,
            |p: StepId| q.own.contains(p) || c.contains(p),
        ) by {
            lemma_parents_in_read(w, l, t, q.input, s, a);
        }
        assert forall|i: int| 0 <= i < c.len() implies parents_in(
            y,
            l,
            q.input,
            #[trigger] c[i],
            |p: StepId| c.contains(p),
        ) by {
            lemma_parents_in_read(w, l, t, q.input, c[i], b);
        }
    }
    assert forall|i: int| 0 <= i < c.len() implies (#[trigger] c[i]).0
        < w.r.step_graph.steps.len() by {
        assert(input_token_step(w, l, c[i]));
        reveal(input_token_step);
    }
    lemma_values_stay(w, l, t, c, q);
    assert forall|s: StepId| #[trigger] q.own.contains(s) implies reads_own(y, l, q.own, s) by {
        assert(reads_own(w, l, q.own, s));
        let e = l.feed->0.edge;
        assert(feed_parent(y.r.step_graph, l, s) == parent(y.r.step_graph, s, e));
        assert(parent(y.r.step_graph, s, l.across) == parent(w.r.step_graph, s, l.across));
        assert(parent(y.r.step_graph, s, l.within) == parent(w.r.step_graph, s, l.within));
        assert(y.r.step_graph.steps[s.0 as int].stage == w.r.step_graph.steps[s.0 as int].stage);
    }
    assert forall|s: StepId| #[trigger] q.own.contains(s) && !c.contains(s) implies !client_row(
        y.r,
        l,
        s,
    ) by {
        assert(!client_row(w.r, l, s));
    }
}

/// **The request map of a run is that of the run as it is read**, whatever of the tokens taken on
/// the device counts as read in the run already.
pub proof fn lemma_map_read(w: Served, l: LinksV, t: TokenSources)
    requires
        reads_so(w, l, t) && feed_behind(w, l) && l.input_first,
        links_ok(optimized_graph(w.d), l),
        request_map_ok(w, l),
    ensures
        request_map_ok(seen_of(w, t), l),
{
    let y = seen_of(w, t);
    lemma_same_steps(w, l, t);
    lemma_fed_here(w, l, t);
    lemma_place(l, t);
    reveal(request_map_ok);
    assert forall|q: ReqId| #[trigger] y.m.contains_key(q) implies request_ok(y, l, y.m[q]) by {
        assert(w.m.contains_key(q) && request_ok(w, l, w.m[q]));
        lemma_request_read(w, l, t, w.m[q]);
    }
    assert(groups_stay(y, l)) by {
        assert(groups_stay(w, l));
        reveal(groups_stay);
        assert forall|q: ReqId, s: StepId| #[trigger]
            y.m.contains_key(q) && #[trigger] chain_of(y.r, l, y.m[q]).contains(s) implies chain_of(
            y.r,
            l,
            y.m[q],
        ).contains(group_end(y.r.step_graph, s)) by {
            lemma_input_read(w, l, t, w.m[q]);
            assert(w.m.contains_key(q) && chain_of(w.r, l, w.m[q]).contains(s));
        }
        assert forall|q: ReqId, s: StepId|
            y.m.contains_key(q) && #[trigger] y.m[q].own.contains(s) implies group_of_one(
            y.r.step_graph,
            s,
        ) || chain_of(y.r, l, y.m[q]).contains(s) && s.0 < y.m[q].first_out by {
            lemma_input_read(w, l, t, w.m[q]);
            assert(w.m.contains_key(q) && w.m[q].own.contains(s));
        }
        assert forall|s: StepId| #[trigger]
            is_pad(optimized_graph(y.d), y.r.step_graph, s) implies group_of_one(
            y.r.step_graph,
            s,
        ) by {
            assert(is_pad(optimized_graph(w.d), w.r.step_graph, s));
        }
    }
    assert(values_loaded(y, l)) by {
        assert(values_loaded(w, l));
        reveal(values_loaded);
        assert forall|q: ReqId, s: StepId| #[trigger]
            y.m.contains_key(q) && #[trigger] holds_aux_input(y, l, y.m[q].input, s) implies (
        parent(y.r.step_graph, s, l.load_edge) matches Some(p) ==> load_step(y, l, p)) by {
            lemma_brought_back(w, l, t, w.m[q].input, s);
            assert(w.m.contains_key(q) && holds_aux_input(w, l, w.m[q].input, s));
            assert(parent(y.r.step_graph, s, l.load_edge) == parent(
                w.r.step_graph,
                s,
                l.load_edge,
            ));
        }
    }
}

} // verus!
