//! **Which auxiliary inputs the input tokens of one request read, and which of them are computed
//! together** (`values_ok`, and what `parents_stay` takes of it). It follows from the request's
//! keys, which say it of the prompt, from what lineage keeps of each step (`values_right`), and
//! from what the run holds at the steps that hold values. Also `values_loaded`: such a step reads
//! the load step's weights.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::groups::*;
use super::*;
#[cfg(verus_keep_ghost)]
use crate::lineage::keys::text_key::lemma_text_key;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{
    aux_input_step, keeps_aux_inputs, uses_kind, reads_own_aux_inputs, step_holds_aux_input,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ends_with;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::served_step_context;

verus! {

/// What the lemmas below assume of request `q`: the record is right, the run and the table agree
/// with it, the values in all three are right, and `q` is in the table.
spec fn placed(w: Served, lk: LinksV, t: LineageLog, q: ReqId) -> bool {
    &&& requests_ok(t, w.r.step_graph, lk.input_edge) && run_matches_log_inputs(
        w.r,
        lk,
        w.sem.codecs,
        t,
    ) && map_agrees(w, lk, t)
    &&& record_step_graph_ok(w.r.step_graph, step_graph_links(lk), t) && values_right(
        w.r.step_graph,
        step_graph_links(lk),
        t,
    )
    &&& values_held(w, lk, t) && table_keyed(w, lk, t)
    &&& w.m.contains_key(q)
}

/// The input chain of request `q`, up to the last input step that the record has.
spec fn chain_in(w: Served, lk: LinksV, t: LineageLog, q: ReqId) -> Seq<StepId> {
    edge_chain(w.r.step_graph, lk.input_edge, t.reqs[q].last->0)
}

/// **The step at place `i` of the chain has input token `i`'s key**: as a client's input token, or,
/// where the engine fed it for another request, as a token of text, which has no number and stands
/// alone either way.
proof fn lemma_chain_input_token(w: Served, lk: LinksV, t: LineageLog, q: ReqId, i: int)
    requires
        placed(w, lk, t, q),
        0 <= i < chain_in(w, lk, t, q).len(),
    ensures
        ({
            let (vs, ln, keys) = (
                value_links(lk),
                line(t.steps, chain_in(w, lk, t, q)[i]),
                t.reqs[q].tokens,
            );
            &&& chain_in(w, lk, t, q).len() == keys.len() && chain_in(w, lk, t, q)[i].0
                < w.r.step_graph.steps.len()
            &&& forall|k: int|
                0 <= k < vs.len() ==> number_at(vs, ln, k) == #[trigger] number_of(
                    vs,
                    token_id_in(keys[i]),
                    k,
                )
            &&& group_steps_after(vs, ln) == input_tokens_computed_after(vs, token_id_in(keys[i]))
        }),
{
    let (d, l, vs, keys) = (
        w.r.step_graph,
        step_graph_links(lk),
        value_links(lk),
        t.reqs[q].tokens,
    );
    lemma_step_graph_links(lk);
    lemma_table_chain(w, lk, t, q);
    lemma_chain_group_steps_after(d, l, t, t.reqs[q].last->0, keys, i);
    let ln = line(t.steps, chain_in(w, lk, t, q)[i]);
    if ln.fed {
        assert(!valued(vs, token_id_in(keys[i]))) by {
            reveal(values_right);
            reveal(fed_plain);
        }
        lemma_text_key(vs, token_id_in(keys[i]));
    }
}

/// **A step that holds the number of a value of request `q` holds that very value**, by its bytes:
/// one number names the same bytes everywhere, and the run took in at the step's leaf what its line
/// says.
proof fn lemma_held_value(w: Served, lk: LinksV, t: LineageLog, q: ReqId, k: int, n: nat, e: StepId)
    requires
        placed(w, lk, t, q),
        0 <= k < lk.aux_input_kinds.len() && e.0 < w.r.step_graph.steps.len(),
        step_holds_value(t, e, k as nat, n),
        t.reqs.contains_key(q) && t.reqs[q].aux_inputs.contains_key((k as nat, n)),
    ensures
        step_holds_aux_input(
            served_step_context(w),
            lk,
            lk.aux_input_kinds[k],
            e,
            t.reqs[q].aux_inputs[(k as nat, n)],
        ),
{
    let (d, l, v) = (w.r.step_graph, step_graph_links(lk), line(t.steps, e).value->0);
    lemma_ok_len(t, d, lk.input_edge);
    lemma_step_graph_links(lk);
    lemma_values_at(d, l, t, e);
    assert(l.values[k] == value_links(lk)[k]);
    assert(v.data == t.reqs[q].aux_inputs[(k as nat, n)]) by {
        reveal(values_right);
        reveal(equal_numbers_equal_bytes);
        reveal(named_alike);
        assert(named_alike(t, (v.kind, v.number), v.data));
    }
    reveal(values_held);
    reveal(holds_alone);
    reveal(step_holds_aux_input);
}

/// The table's entry of `q` agrees with the record.
proof fn lemma_entry(w: Served, lk: LinksV, t: LineageLog, q: ReqId)
    requires
        placed(w, lk, t, q),
    ensures
        entry_agrees(w, lk, t, q, w.m[q]) && t.reqs.contains_key(q) && t.reqs[q].last is Some
            && w.m[q].input == t.reqs[q].input,
        first_out_ok(t, w.r.step_graph, lk, q, t.reqs[q].last->0, StepId(w.m[q].first_out)),
        aux_inputs_keyed(lk, t.reqs[q]),
{
    reveal(map_agrees);
    reveal(entry_agrees);
    reveal(table_keyed);
    assert(entry_agrees(w, lk, t, q, w.m[q]));
}

/// **Input token `i` reads its own value of kind `k`, and none where the prompt has none**; so the
/// step that it follows on that kind's edge holds an auxiliary input of the request.
proof fn lemma_row_reads(w: Served, lk: LinksV, t: LineageLog, q: ReqId, i: int, k: int)
    requires
        placed(w, lk, t, q),
        0 <= i < chain_in(w, lk, t, q).len(),
        0 <= k < lk.aux_input_kinds.len(),
    ensures
        uses_kind(
            served_step_context(w),
            lk,
            lk.aux_input_kinds[k],
            t.reqs[q].input,
            chain_in(w, lk, t, q)[i],
            i,
        ),
        parent(w.r.step_graph, chain_in(w, lk, t, q)[i], lk.aux_input_kinds[k].edge) matches Some(p)
            ==> holds_aux_input(w, lk, t.reqs[q].input, p),
{
    let (d, l, vs, rl, b) = (
        w.r.step_graph,
        step_graph_links(lk),
        value_links(lk),
        t.reqs[q],
        lk.aux_input_kinds[k],
    );
    let s = chain_in(w, lk, t, q)[i];
    lemma_entry(w, lk, t, q);
    lemma_chain_input_token(w, lk, t, q, i);
    lemma_ok_len(t, d, lk.input_edge);
    lemma_step_graph_links(lk);
    lemma_values_at(d, l, t, s);
    assert(reads_right(d, l, t, s, k));
    assert(vs[k].edge == b.edge);
    let nr = number_of(vs, token_id_in(rl.tokens[i]), k);
    assert(number_at(vs, line(t.steps, s), k) == nr);
    reveal(aux_inputs_keyed);
    match uses(b, rl.input, i) {
        None => {
            assert(nr is None);
        },
        Some(j) => {
            let n = nr->0;
            let e = parent(d, s, b.edge)->0;
            lemma_held_value(w, lk, t, q, k, n, e);
            assert(holds_aux_input(w, lk, rl.input, e)) by {
                reveal(aux_input_step);
                assert(rl.input.inputs[j as int].name == lk.aux_input_kinds[k].name);
            }
        },
    }
}

/// **A step without a client's input token has no value on any kind's edge.**
proof fn lemma_no_row_reads_none(w: Served, lk: LinksV, t: LineageLog, s: StepId, k: int)
    requires
        values_right(w.r.step_graph, step_graph_links(lk), t) && t.steps.len()
            == w.r.step_graph.steps.len(),
        s.0 < t.steps.len() && (line(t.steps, s).token is None || line(t.steps, s).fed),
        0 <= k < lk.aux_input_kinds.len(),
    ensures
        parent(w.r.step_graph, s, lk.aux_input_kinds[k].edge) is None,
{
    let l = step_graph_links(lk);
    lemma_step_graph_links(lk);
    lemma_values_at(w.r.step_graph, l, t, s);
    assert(reads_right(w.r.step_graph, l, t, s, k));
    assert(l.values[k].edge == lk.aux_input_kinds[k].edge);
}

/// **The first output step after the input reads what the last input token reads: no value of any
/// kind.** The last input token is a token of text.
proof fn lemma_first_keeps(w: Served, lk: LinksV, t: LineageLog, q: ReqId)
    requires
        placed(w, lk, t, q),
        !lk.input_first,
    ensures
        keeps_aux_inputs(
            lk,
            w.r.step_graph,
            StepId(w.m[q].first_out),
            chain_in(w, lk, t, q).last(),
        ),
{
    let (d, l, vs, keys, c) = (
        w.r.step_graph,
        step_graph_links(lk),
        value_links(lk),
        t.reqs[q].tokens,
        chain_in(w, lk, t, q),
    );
    let (z, f) = (c.len() - 1, StepId(w.m[q].first_out));
    lemma_entry(w, lk, t, q);
    lemma_last(w, lk, t, q);
    lemma_chain_input_token(w, lk, t, q, z);
    lemma_ok_len(t, d, lk.input_edge);
    lemma_step_graph_links(lk);
    lemma_values_at(d, l, t, c[z]);
    assert(!valued(vs, token_id_in(keys[z]))) by {
        reveal(values_right);
        reveal(reqs_keyed);
        reveal(input_tokens_whole);
        assert(input_tokens_keyed(vs, t.reqs[q].input, keys, t.reqs[q].aux_inputs));
    }
    lemma_text_key(vs, token_id_in(keys[z]));
    reveal(keeps_aux_inputs);
    assert forall|k: int| 0 <= k < lk.aux_input_kinds.len() implies parent(
        d,
        f,
        (#[trigger] lk.aux_input_kinds[k]).edge,
    ) == parent(d, c.last(), lk.aux_input_kinds[k].edge) by {
        lemma_no_row_reads_none(w, lk, t, f, k);
        assert(reads_right(d, l, t, c[z], k));
        assert(number_of(vs, token_id_in(keys[z]), k) is None);
        assert(l.values[k].edge == lk.aux_input_kinds[k].edge);
    }
}

/// **What a step of the request has on the edge of a kind of value holds an auxiliary input of the
/// request**: a step of its chain has it by its key, and any other step of it has none there.
proof fn lemma_reads_aux_inputs(w: Served, lk: LinksV, t: LineageLog, q: ReqId)
    requires
        placed(w, lk, t, q),
    ensures
        reads_aux_inputs(w, lk, t, q),
{
    let (d, l, c) = (w.r.step_graph, step_graph_links(lk), chain_in(w, lk, t, q));
    lemma_ok_len(t, d, lk.input_edge);
    lemma_step_graph_links(lk);
    let own = own_steps_of(t, d, lk.input_edge, q, t.reqs[q].last->0);
    reveal(reads_aux_inputs);
    assert forall|s: StepId, e: EdgeId, p: StepId|
        (own.contains(s) || c.contains(s)) && #[trigger] parent(d, s, e) == Some(p)
            && #[trigger] holds_value_for_edge(l, t, e, p) implies aux_input_edge(lk, e)
        && holds_aux_input(w, lk, t.reqs[q].input, p) by {
        let k = line(t.steps, p).value->0.kind as int;
        assert(l.values[k].edge == lk.aux_input_kinds[k].edge && lk.aux_input_kinds[k].edge == e);
        if c.contains(s) {
            let i = choose|i: int| 0 <= i < c.len() && c[i] == s;
            lemma_row_reads(w, lk, t, q, i, k);
        } else {
            lemma_no_row_reads_none(w, lk, t, s, k);
        }
    }
}

/// `values_ok` from its parts, for the chain `c`.
proof fn lemma_values_ok(w: Served, lk: LinksV, c: Seq<StepId>, p: ReqSpec)
    requires
        aux_inputs_fit(lk, p.input),
        forall|i: int|
            0 <= i < c.len() ==> reads_own_aux_inputs(
                served_step_context(w),
                lk,
                p.input,
                #[trigger] c[i],
                i,
            ),
        forall|i: int|
            0 <= i < c.len() ==> ends_with(
                w.r.step_graph,
                c,
                i,
                #[trigger] together_end(lk, p.input, i),
            ),
        !lk.input_first ==> keeps_aux_inputs(lk, w.r.step_graph, StepId(p.first_out), c.last()),
    ensures
        values_ok(w, lk, c, p),
{
    reveal(values_ok);
}

/// **`values_ok` of request `q`, and what `parents_stay` takes of it**
/// (`map::lemma_request_values`).
pub(super) proof fn lemma_request_values_shown(w: Served, lk: LinksV, t: LineageLog, q: ReqId)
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
    assert(placed(w, lk, t, q));
    let c = chain_in(w, lk, t, q);
    let (d, rl) = (w.r.step_graph, t.reqs[q]);
    let x = rl.last->0;
    lemma_entry(w, lk, t, q);
    lemma_last(w, lk, t, q);
    lemma_step_graph_links(lk);
    lemma_reads_aux_inputs(w, lk, t, q);
    lemma_table_chain(w, lk, t, q);
    lemma_links_apart(w, lk);
    assert(aux_inputs_fit(lk, rl.input)) by {
        reveal(aux_inputs_keyed);
    }
    assert forall|i: int| 0 <= i < c.len() implies reads_own_aux_inputs(
        served_step_context(w),
        lk,
        rl.input,
        #[trigger] c[i],
        i,
    ) by {
        reveal(reads_own_aux_inputs);
        assert forall|k: int| 0 <= k < lk.aux_input_kinds.len() implies uses_kind(
            served_step_context(w),
            lk,
            #[trigger] lk.aux_input_kinds[k],
            rl.input,
            c[i],
            i,
        ) by {
            lemma_row_reads(w, lk, t, q, i, k);
        }
    }
    assert forall|i: int| 0 <= i < c.len() implies ends_with(
        d,
        c,
        i,
        #[trigger] together_end(lk, rl.input, i),
    ) by {
        lemma_chain_input_token(w, lk, t, q, i);
        lemma_chain_last(d, step_graph_links(lk), t, x, rl.tokens, i);
        reveal(aux_inputs_keyed);
        assert(together_end(lk, rl.input, i) == i + input_tokens_computed_after(
            value_links(lk),
            token_id_in(rl.tokens[i]),
        ));
    }
    if !lk.input_first {
        lemma_first_keeps(w, lk, t, q);
    }
    assert(chain_of(w.r, lk, w.m[q]) == c);
    lemma_values_ok(w, lk, c, w.m[q]);
}

/// **A step that holds a value reads the load step's weights** (`map::lemma_values_loaded`). It is
/// found by its stage, which no other step has.
pub(super) proof fn lemma_values_loaded_shown(w: Served, lk: LinksV, t: LineageLog)
    requires
        run_matches_log_inputs(w.r, lk, w.sem.codecs, t),
        values_right(w.r.step_graph, step_graph_links(lk), t),
    ensures
        values_loaded(w, lk),
{
    let (d, l) = (w.r.step_graph, step_graph_links(lk));
    lemma_step_graph_links(lk);
    reveal(values_loaded);
    assert forall|q: ReqId, s: StepId| #[trigger]
        w.m.contains_key(q) && #[trigger] holds_aux_input(w, lk, w.m[q].input, s) implies (parent(
        d,
        s,
        lk.load_edge,
    ) matches Some(p) ==> load_step(w, lk, p)) by {
        reveal(aux_input_step);
        reveal(step_holds_aux_input);
        let input = w.m[q].input;
        let (k, j) = choose|k: int, j: int|
            0 <= k < lk.aux_input_kinds.len() && 0 < j < input.inputs.len() && (
            #[trigger] input.inputs[j]).name == (#[trigger] lk.aux_input_kinds[k]).name
                && step_holds_aux_input(
                served_step_context(w),
                lk,
                lk.aux_input_kinds[k],
                s,
                input.inputs[j].data,
            );
        assert(d.steps[s.0 as int].stage == l.values[k].stage);
        reveal(values_right);
        reveal(values_linked);
        assert(line(t.steps, s).value is Some);
        assert(holds_alone(d, l, t, s, line(t.steps, s).value->0));
        reveal(holds_alone);
        if let Some(p) = parent(d, s, lk.load_edge) {
            assert(is_load_step_in_log(d, l, t, p));
            lemma_agrees_at(w.r, lk, w.sem.codecs, t, p);
        }
    }
}

} // verus!
