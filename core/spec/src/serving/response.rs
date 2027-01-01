//! **What a client of a server has of its answer** (`one_client`): that the tokens it got are the
//! outputs of one chain of its own steps, or of one for each run of its text if it was set aside,
//! and that each of these outputs which is clean in the server's run is explained by the graph that
//! the server runs, a rewrite of the reference model, on this request alone; in exact arithmetic
//! the two graphs have the same values (`crate::model::explanation`). `theorem_one_client`
//! (coral-theorems, `serving::response::join`) proves it from the release claim, its two conditions
//! and what verified startup found of the graph (`graph_fits`), for every decode rule at once.
//!
//! What takes an output out of `clean` is a fault, or a declared kernel's miss (`calls_ran`), of a
//! step that the output was computed from.
//!
//! It is said of a client that was answered (`was_answered`): one that got tokens, or the note that
//! its answer is finished. Of any other it says only that what it read is the first part of its
//! output (`first_of`). The tokens are tokens of the outputs, in order and each at most once
//! (`output_tokens_in_order`); that none is left out is for the rule's cut to say.
#[cfg(verus_keep_ghost)]
use crate::model::explanation::{
    SharedValuation, Reference, answer_by, explained_on, first_of, from_outside, was_answered,
};
#[cfg(verus_keep_ghost)]
use crate::serving::aux_inputs::aux_input_kinds_ok;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::{Deployment, optimized_graph};
#[cfg(verus_keep_ghost)]
use crate::model::eval::{Env, clean, explains};
#[cfg(verus_keep_ghost)]
use crate::optimization::preservation::admissible_data;
#[cfg(verus_keep_ghost)]
use crate::optimization::rewrite::{Rewrite, rewrite_of};
#[cfg(verus_keep_ghost)]
use crate::model::graph::{StepId, ValueId};
#[cfg(verus_keep_ghost)]
use crate::serving::links::{
    LinksV, leaf_read_with_output, output_computed, input_token_look_back_confined,
};
#[cfg(verus_keep_ghost)]
use crate::execution::session::{ClaimRule, PinnedStartup, SessionTrace};
#[cfg(verus_keep_ghost)]
use crate::serving::session::{
    ItemV, Segment, ClientOutput, one_word_place, rule_run, runs_after, seen_read, segments_ok,
    client_may_have_read, output_tokens_in_order,
};
#[cfg(verus_keep_ghost)]
use crate::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use crate::execution::run::{run_taint, evaluation_context_of};
#[cfg(verus_keep_ghost)]
use crate::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// What verified startup found of the graph and the rule. Whoever opens a server shows it from
/// `verified` and `rule_checked`.
pub open spec fn graph_fits(d: Deployment, l: LinksV) -> bool {
    let g = optimized_graph(d);
    &&& admissible_data(d.reference_graph, d.cert) && d.reference_graph.padding.pad is None
        && output_computed(g, l) && rewrite_of(d.cert, l.output) is Identity
        && input_token_look_back_confined(g, l)
    &&& (g.stages[l.stage].contains(l.input_node) ==> l.fed) && (l.feed is Some ==> l.fed)
        && leaf_read_with_output(g, l)
    &&& l.load_stage != l.first_stage && from_outside(g, l.input_node) && l.across == l.within && (
    l.input_edge == l.across || l.kept.contains(l.input_edge)) && aux_input_kinds_ok(g, l)
}

/// The reference that a server was opened for, with the rewrite that its plan was checked with.
/// What that rewrite leaves alone a reader can see, so a rule reads the answer in its own words:
/// for a block model the prompt, the node that joins it with the block before, and the output.
pub open spec fn reference_of(o: PinnedStartup) -> Reference {
    Reference { graph: o.d.reference_graph, weights: o.weights, sem: o.sem, cert: o.d.cert }
}

/// The output `x` of client `q`, whose later runs are `again`, is made of the outputs `y` of its
/// segments `segs`: what `client_output_valid` says of some `segs` and `y`.
#[verifier::opaque]
pub open spec fn client_output_from_segments(
    w: Served,
    rule: ClaimRule,
    again: Seq<ReqId>,
    q: ReqId,
    x: ClientOutput,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
) -> bool {
    &&& w.m.contains_key(q) && segments_ok(w, rule, q, again, segs, y)
    &&& output_tokens_in_order(x, y) && (rule.cut)(w.m[q].input, x, y)
}

/// The segment that gave output `i`: the first that reaches so far.
pub open spec fn segment_of(segs: Seq<Segment>, i: nat) -> int
    decreases segs.len(),
{
    if segs.len() >= 2 && i < segs[segs.len() - 2].steps.len() {
        segment_of(segs.drop_last(), i)
    } else {
        segs.len() - 1
    }
}

/// The steps that output `i` stands on: those of its segment up to it. In a request that was never
/// set aside, the first `i + 1` of one chain.
pub open spec fn steps_to(segs: Seq<Segment>, i: nat) -> Seq<StepId> {
    segs[segment_of(segs, i)].steps.take(i as int + 1)
}

/// The step that gave each output.
pub open spec fn giving_steps(segs: Seq<Segment>) -> Seq<StepId> {
    Seq::new(segs.last().steps.len(), |i: int| segs[segment_of(segs, i as nat)].steps[i])
}

/// **The outputs of steps `s` that are clean in this run**: no value that one was computed from, by
/// the run's graph of steps, is of an item that faulted or missed (`run_taint`). A neighbour in the
/// batch is nothing that it was computed from; a step of a shared prefix is.
///
/// The way back ends at what came in from outside. An earlier output that the host hands in again
/// is such an input, at the next step and in a later run of the text after the request was set
/// aside. So a wrong one does not by itself make a later output unclean; a value of the KV cache
/// that the later one reads does, if it is tainted. An output that the next step takes in on the
/// device (`feed_parent`) is counted as computed from in the run as it was. In the run as it is
/// read (`rule_run`), of which the claim asks this, it is such an input too, once the host has read
/// it. Whose a miss is, this does not say: `calls_ran` does.
#[verifier::opaque]
pub open spec fn clean_outputs(w: Served, l: LinksV, s: Seq<StepId>) -> ISet<nat> {
    ISet::new(
        |i: nat|
            i < s.len() && clean(
                evaluation_context_of(w.sem, w.d, w.r),
                run_taint(w.sem, w.d, w.r),
                ValueId { step: s[i as int], node: l.output },
            ),
    )
}

/// **No value that an output of `y` was computed from, in run `w`, is of an item that faulted or
/// missed.** An item faulted if an input of it was missing or not finite, or a result that it
/// stored is not finite (`item_faulted`). It missed if it did not fault, its copies of one input
/// agree, and it is still wrong (`item_missed`).
///
/// `y` are all outputs of the answer, also those that the client is not shown, and `segs` the
/// segments that gave them. **It does not say that a number is right**: nothing is excused where
/// copies of one input disagree, so that they agree is for the proof to show. Nor does it say that
/// a tainted output is wrong: only that nothing is said of it. The other outputs of the response
/// keep what is said of them (`one_client`). A unit that computes nothing marks no value: a number
/// that is not finite and that a copy carries counts at the first item that reads it. And the
/// invocations up to the last one that was read count, and no later one. No code of the server asks
/// it, for no host can see a miss.
#[verifier::opaque]
pub open spec fn outputs_untainted(
    w: Served,
    l: LinksV,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
) -> bool {
    forall|i: nat| i < y.len() ==> #[trigger] clean_outputs(w, l, giving_steps(segs)).contains(i)
}

/// What the client of `q`, who read `items`, has. **It is said output by output**: each output that
/// is clean, of faults and of misses, is explained by the graph that the server runs, a rewrite of
/// the reference model, on this request alone; in exact arithmetic the two graphs have the same
/// values. So it is also where another output of the same response is tainted. Of a tainted one
/// nothing is said.
///
/// Its first clause says that all rules that take a token on the device take it at one place
/// (`one_word_place`). The clauses after it read the run at that place (`rule_run`), so this
/// sentence stands by itself.
#[verifier::opaque]
pub open spec fn one_client(t: SessionTrace, w: Served, q: ReqId, items: Seq<ItemV>) -> bool {
    let k = t.asked[q].rule.0 as int;
    let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
    &&& one_word_place(t.opened)
    &&& first_of(items, t.client_outputs[q])
    &&& was_answered(items) ==> exists|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
        client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], segs, y)
            && answer_by(
            reference_of(t.opened),
            rule,
            t.asked[q],
            items,
            y,
            clean_outputs(c, rule.links, giving_steps(segs)),
        )
}

/// What the client of `q`, who read `items`, has on the valuation `all`: `one_client`, with
/// explanations that are parts of it.
#[verifier::opaque]
pub open spec fn client_on(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    items: Seq<ItemV>,
    all: SharedValuation,
) -> bool {
    let k = t.asked[q].rule.0 as int;
    let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
    &&& first_of(items, t.client_outputs[q])
    &&& was_answered(items) ==> exists|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
        client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], segs, y)
            && answer_by(
            reference_of(t.opened),
            rule,
            t.asked[q],
            items,
            y,
            clean_outputs(c, rule.links, giving_steps(segs)),
        ) && explained_on(
            reference_of(t.opened),
            rule,
            t.asked[q],
            |i: nat| steps_to(segs, i),
            y,
            clean_outputs(c, rule.links, giving_steps(segs)),
            all,
        )
}

/// **All clients of a run have one valuation in common.** `env` has one number for each value of
/// the served graph that any clean output was computed from, an acceptable result of its operator
/// on the numbers before it, and what any client read of such outputs, on any rule, lies on it. So
/// two clients whose clean tokens were computed from one item, of a cached page or of one batch,
/// have one number for it (`control_one_value_two_clients`, coral-theorems). It does not say that
/// this number is the one that a GPU stored, except for the outputs that came back. The run is read
/// at the one place where its steps take a token on the device, which the first clause says there
/// is.
#[verifier::opaque]
pub open spec fn all_clients_on(t: SessionTrace, w: Served, env: Env) -> bool {
    let c = seen_read(t, w);
    &&& one_word_place(t.opened)
    &&& explains(evaluation_context_of(c.sem, c.d, c.r), run_taint(c.sem, c.d, c.r), env)
    &&& forall|q: ReqId, items: Seq<ItemV>| #[trigger]
        client_may_have_read(t, q, items) ==> client_on(
            t,
            w,
            q,
            items,
            SharedValuation { step_graph: c.r.step_graph, ingress: c.r.ingress, env },
        )
}

} // verus!
