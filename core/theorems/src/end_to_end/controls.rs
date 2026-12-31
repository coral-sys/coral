//! Controls of `client_output_valid` for a rule that computes on proposed tokens. The run has one
//! rejected step: it was fed a proposed token, and the step before it put out another token. No
//! such step stands on a chain (`lemma_rejected_step_off_chain`). So the claim fails for a server
//! that emitted a token computed from it, by either way there is: the token's step went on from the
//! rejected one, or it read what the rejected one left in a cell. They speak of a request that was
//! not set aside; a later run of one is fed the tokens that the client has, which `segments.rs` has
//! the controls of. And of any rule: a client that was given the right tokens in another order
//! (`control_tokens_swapped`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_input_kinds_ok, aux_input_step, step_holds_aux_input};
#[cfg(verus_keep_ghost)]
use crate::serving::segments::lemma_client_output_chain;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
use coral_spec::model::graph::{StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{instantiated, is_pad};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    output_chain_reads_own_only, chain_ok, comes_before, gave, goes_on, client_output_valid,
    output_has_token, output_tokens_in_order, tokens_placed,
};
use coral_spec::execution::session::ClaimRule;
use coral_spec::serving::session::ClientOutput;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{chain_of, feed_parent, follows, read_path, served_step_context};
use coral_spec::serving::request::{ReqId, Served};
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

mod came;
mod decision;
mod decision_exception;
mod goes_on;
mod aux_input;
mod input;
mod load;
mod once;
mod ran;
mod item;
mod step;

verus! {

/// Three steps of a request: `s` put out a token, `bad` was fed another one in its place, as a
/// rejected proposed token is, and `next` is the one that a token of the client comes from.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "proofs: plain cargo erases what reads it"))]
ghost struct MismatchedProposedToken {
    s: StepId,
    bad: StepId,
    next: StepId,
}

/// Step `bad` of request `q` was fed a proposed token that does not match: it goes on from `s`
/// alone, and no output that `s` gave is the token in its leaf.
spec fn fed_mismatched_proposed_token(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    s: StepId,
    bad: StepId,
) -> bool {
    let l = rule.links;
    &&& l.fed && feed_parent(w.r.step_graph, l, bad) is None && bad != StepId(w.m[q].first_out)
    &&& forall|p: StepId| #[trigger]
        follows(w.r.step_graph, bad, p, l.across) || follows(w.r.step_graph, bad, p, l.within) ==> p
            == s
    &&& forall|out: TensorDataV| #[trigger]
        gave(w, l, s, out) ==> TensorDataV::meaning(out, w.sem.codecs) != Some(
            w.r.ingress[ValueId { step: bad, node: l.input_node }],
        )
}

/// The first token of the first chunk that was emitted to the client of `q` is of an output that
/// step `s` alone gave.
spec fn first_word_from_step_alone(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    x: ClientOutput,
    s: StepId,
) -> bool {
    &&& output_has_token(x, (0int, 0int))
    &&& forall|t: StepId, out: TensorDataV| #[trigger]
        gave(w, rule.links, t, out) && w.m[q].own.contains(t) && TensorDataV::words(out).contains(
            TensorDataV::words(x.chunks[0].data)[0],
        ) ==> t == s
}

/// It goes on from no output that was given: what `goes_on` asks of the token in its leaf is false.
proof fn lemma_mismatched_proposed_token_follows_no_output(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    t: MismatchedProposedToken,
    p: StepId,
    out: TensorDataV,
)
    requires
        fed_mismatched_proposed_token(w, rule, q, t.s, t.bad),
        gave(w, rule.links, p, out),
    ensures
        !goes_on(w, rule.links, t.bad, p, out),
{
    if goes_on(w, rule.links, t.bad, p, out) {
        assert(p == t.s);
        assert(gave(w, rule.links, t.s, out));
    }
}

/// So a step that was fed a token which does not match stands on no chain.
proof fn lemma_rejected_step_off_chain(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    t: MismatchedProposedToken,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
)
    requires
        fed_mismatched_proposed_token(w, rule, q, t.s, t.bad),
        chain_ok(w, rule.links, rule.valid, q, c, outs),
    ensures
        !c.contains(t.bad),
{
    if c.contains(t.bad) {
        let i = choose|i: int| 0 <= i < c.len() && c[i] == t.bad;
        assert(i > 0 && goes_on(w, rule.links, c[i], c[i - 1], outs[i - 1]) && gave(
            w,
            rule.links,
            c[i - 1],
            outs[i - 1],
        )) by {
            reveal(chain_ok);
        }
        lemma_mismatched_proposed_token_follows_no_output(w, rule, q, t, c[i - 1], outs[i - 1]);
    }
}

/// The step that an emitted token comes from stands on the chain.
proof fn lemma_first_word_on_chain(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    x: ClientOutput,
    s: StepId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
)
    requires
        first_word_from_step_alone(w, rule, q, x, s),
        chain_ok(w, rule.links, rule.valid, q, c, outs) && output_tokens_in_order(x, outs),
    ensures
        c.contains(s),
{
    reveal(chain_ok);
    reveal(output_tokens_in_order);
    reveal(tokens_placed);
    let from = choose|from: spec_fn((int, int)) -> (int, int)| #[trigger]
        tokens_placed(x, outs, from);
    let at = from((0int, 0int));
    assert(output_has_token(x, (0int, 0int)));
    assert(TensorDataV::words(outs[at.0])[at.1] == TensorDataV::words(x.chunks[0].data)[0]);
    assert(w.m[q].own.contains(c[at.0]));
    assert(gave(w, rule.links, c[at.0], outs[at.0]));
}

/// Control: **a client was given two tokens in another order than the chain's**, in one chunk or in
/// two: `b` is given after `a`, and the outputs, of one token each, have them the other way round.
/// Each token is one of the outputs' and none comes twice; the order alone is wrong.
proof fn control_tokens_swapped(
    x: ClientOutput,
    outs: Seq<TensorDataV>,
    a: (int, int),
    b: (int, int),
)
    requires
        output_has_token(x, a) && output_has_token(x, b) && comes_before(a, b) && outs.len() == 2,
        TensorDataV::words(outs[0]) == seq![TensorDataV::words(x.chunks[b.0].data)[b.1]],
        TensorDataV::words(outs[1]) == seq![TensorDataV::words(x.chunks[a.0].data)[a.1]],
        TensorDataV::words(x.chunks[a.0].data)[a.1] != TensorDataV::words(x.chunks[b.0].data)[b.1],
    ensures
        !output_tokens_in_order(x, outs),
{
    if output_tokens_in_order(x, outs) {
        reveal(output_tokens_in_order);
        reveal(tokens_placed);
        let from = choose|from: spec_fn((int, int)) -> (int, int)| #[trigger]
            tokens_placed(x, outs, from);
        assert(from(a) == (1int, 0int) && from(b) == (0int, 0int));
        assert(!comes_before(from(a), from(b)));
    }
}

/// Control: **a token of the client was computed from a rejected proposed token**: its step
/// `t.next` goes on from the rejected step `t.bad`.
proof fn control_output_from_rejected_proposed_token(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    x: ClientOutput,
    t: MismatchedProposedToken,
)
    requires
        fed_mismatched_proposed_token(w, rule, q, t.s, t.bad),
        t.next != StepId(w.m[q].first_out),
        forall|b: StepId| #[trigger]
            follows(w.r.step_graph, t.next, b, rule.links.across) || follows(
                w.r.step_graph,
                t.next,
                b,
                rule.links.within,
            ) ==> b == t.bad,
        first_word_from_step_alone(w, rule, q, x, t.next),
    ensures
        !client_output_valid(w, rule, Seq::empty(), q, x),
{
    if client_output_valid(w, rule, Seq::empty(), q, x) {
        let (c, outs) = lemma_client_output_chain(w, rule, q, x);
        lemma_first_word_on_chain(w, rule, q, x, t.next, c, outs);
        lemma_rejected_step_off_chain(w, rule, q, t, c, outs);
        reveal(chain_ok);
        let i = choose|i: int| 0 <= i < c.len() && c[i] == t.next;
        assert(i > 0);
        assert(c[i - 1] == t.bad);
    }
}

/// Control: **a kept step read a cell that a rejected step wrote**: a path of reads leads from the
/// emitted token's step `t.next` to a value of `t.bad`. Every step of the chain was fed the right
/// token, and each value is the request's own: `output_chain_reads_own_only` is the one sentence
/// that fails.
proof fn control_reads_a_rejected_cell(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    x: ClientOutput,
    t: MismatchedProposedToken,
    p: Seq<ValueId>,
    m: int,
)
    requires
        fed_mismatched_proposed_token(w, rule, q, t.s, t.bad),
        first_word_from_step_alone(w, rule, q, x, t.next),
        read_path(optimized_graph(w.d), w.r.step_graph, p) && 0 <= m < p.len() && p[0].step
            == t.next && p[m].step == t.bad,
        !chain_of(w.r, rule.links, w.m[q]).contains(t.bad) && !is_pad(
            optimized_graph(w.d),
            w.r.step_graph,
            t.bad,
        ),
        instantiated(optimized_graph(w.d), w.r.step_graph, p[m])
            && w.r.step_graph.steps[t.bad.0 as int].stage == rule.links.stage,
        // What verified startup says of the graph: a step that holds a value is of no stage that
        // gives an output.
        aux_input_kinds_ok(optimized_graph(w.d), rule.links),
    ensures
        !client_output_valid(w, rule, Seq::empty(), q, x),
{
    if client_output_valid(w, rule, Seq::empty(), q, x) {
        let (c, outs) = lemma_client_output_chain(w, rule, q, x);
        lemma_first_word_on_chain(w, rule, q, x, t.next, c, outs);
        lemma_rejected_step_off_chain(w, rule, q, t, c, outs);
        reveal(output_chain_reads_own_only);
        assert(c.contains(p[0].step));
        assert(!aux_input_step(served_step_context(w), rule.links, w.m[q].input, t.bad)) by {
            reveal(aux_input_step);
            reveal(step_holds_aux_input);
            reveal(aux_input_kinds_ok);
        }
        assert(c.contains(p[m].step));
    }
}

/// The same of a rule with no kind of value, as every model of tokens alone has: nothing is asked
/// of the graph.
proof fn control_reads_a_rejected_cell_of_tokens(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    x: ClientOutput,
    t: MismatchedProposedToken,
    p: Seq<ValueId>,
    m: int,
)
    requires
        rule.links.aux_input_kinds.len() == 0,
        fed_mismatched_proposed_token(w, rule, q, t.s, t.bad),
        first_word_from_step_alone(w, rule, q, x, t.next),
        read_path(optimized_graph(w.d), w.r.step_graph, p) && 0 <= m < p.len() && p[0].step
            == t.next && p[m].step == t.bad,
        !chain_of(w.r, rule.links, w.m[q]).contains(t.bad) && !is_pad(
            optimized_graph(w.d),
            w.r.step_graph,
            t.bad,
        ),
        instantiated(optimized_graph(w.d), w.r.step_graph, p[m])
            && w.r.step_graph.steps[t.bad.0 as int].stage == rule.links.stage,
    ensures
        !client_output_valid(w, rule, Seq::empty(), q, x),
{
    if client_output_valid(w, rule, Seq::empty(), q, x) {
        let (c, outs) = lemma_client_output_chain(w, rule, q, x);
        lemma_first_word_on_chain(w, rule, q, x, t.next, c, outs);
        lemma_rejected_step_off_chain(w, rule, q, t, c, outs);
        reveal(output_chain_reads_own_only);
        reveal(aux_input_step);
        assert(c.contains(p[0].step));
        assert(c.contains(p[m].step));
    }
}

} // verus!
