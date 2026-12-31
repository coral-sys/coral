//! Controls of `outputs_untainted` and `answer_untainted`, and that the claim is made output by
//! output: what each has to refuse, and that it is neither empty nor more than it says. A theorem
//! whose condition asks less still verifies, and so does one whose condition nobody can meet. So
//! each line here has a planted fault.
#[cfg(verus_keep_ghost)]
use super::untainted::{output_value, theorem_response_untainted_witness_allowed};
#[cfg(verus_keep_ghost)]
use crate::serving::response_semantics::{events_of, lemma_events, response_of};
#[cfg(verus_keep_ghost)]
use crate::execution::run::run_miss::lemma_clean_taint;
use coral_spec::model::explanation::{OutputExplanation, Reference};
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{
    SeededRequest, answer_by, each_explained, explains_output, first_of, was_answered,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{ancestor_closed, clean, node_ok};
use coral_spec::model::eval::{Env, EvaluationContext};
use coral_spec::model::graph::ValueId;
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{
    clean_outputs, client_output_from_segments, giving_steps, graph_fits, outputs_untainted,
    reference_of, one_client,
};
use coral_spec::execution::session::{ClaimRule, SessionTrace};
use coral_spec::serving::session::{ClientOutput, ItemV, Segment};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{client_may_have_read, rule_run, runs_after, segments_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{execution_assumptions, kernel_assumption, run_of};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
use coral_spec::serving::request::{ChunkV, ReqId, ReqInput, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{run_faults, run_misses, run_taint, evaluation_context_of};
use coral_spec::serving::response_semantics::AnswerRead;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response_semantics::answered;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::by_model::answer_untainted;
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is refused
/// Control: **one output that the client is not shown is not clean.** Whichever it is, the last, an
/// earlier one or a round of a block model, the outputs are not untainted.
proof fn control_hidden_output_tainted(
    w: Served,
    l: LinksV,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
    i: nat,
)
    requires
        i < y.len() && !clean_outputs(w, l, giving_steps(segs)).contains(i),
    ensures
        !outputs_untainted(w, l, segs, y),
{
    reveal(outputs_untainted);
}

/// Control: **an output was computed from an item that missed**: it did not fault, its copies
/// agree, and it is still wrong. A condition that asked for faults alone would take it, and an
/// answer that rests on a wrong number would be called untainted.
proof fn control_missed_output(
    w: Served,
    l: LinksV,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
    i: nat,
)
    requires
        i < y.len() && !clean(
            evaluation_context_of(w.sem, w.d, w.r),
            run_misses(w.sem, w.d, w.r),
            output_value(l, segs, i),
        ),
    ensures
        !outputs_untainted(w, l, segs, y),
{
    reveal(outputs_untainted);
    reveal(clean_outputs);
    lemma_clean_taint(w.sem, w.d, w.r);
    if outputs_untainted(w, l, segs, y) {
        assert(clean_outputs(w, l, giving_steps(segs)).contains(i));
        assert(clean(
            evaluation_context_of(w.sem, w.d, w.r),
            run_taint(w.sem, w.d, w.r),
            output_value(l, segs, i),
        ));
    }
}

/// Control: **an output was computed from an item that faulted**: something was missing or not
/// finite.
proof fn control_faulted_output(
    w: Served,
    l: LinksV,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
    i: nat,
)
    requires
        i < y.len() && !clean(
            evaluation_context_of(w.sem, w.d, w.r),
            run_faults(w.sem.codecs, w.d, w.r),
            output_value(l, segs, i),
        ),
    ensures
        !outputs_untainted(w, l, segs, y),
{
    reveal(outputs_untainted);
    reveal(clean_outputs);
    lemma_clean_taint(w.sem, w.d, w.r);
    if outputs_untainted(w, l, segs, y) {
        assert(clean_outputs(w, l, giving_steps(segs)).contains(i));
        assert(clean(
            evaluation_context_of(w.sem, w.d, w.r),
            run_taint(w.sem, w.d, w.r),
            output_value(l, segs, i),
        ));
    }
}

/// Control: **the client's output can be put together in a second way, and that one has a tainted
/// output.** One good way is not enough for `answer_untainted`: the theorem does not say which way
/// it explains.
proof fn control_other_way_tainted(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    a: AnswerRead<ReqInput, ChunkV>,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
)
    requires
        answered(a.events),
        ({
            let k = t.asked[q].rule.0 as int;
            let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
            client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], segs, y)
                && !outputs_untainted(c, rule.links, segs, y)
        }),
    ensures
        !answer_untainted(t, w, q, a),
{
    if answer_untainted(t, w, q, a) {
        reveal(answer_untainted);
        let k = t.asked[q].rule.0 as int;
        let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
        let items = choose|items: Seq<ItemV>| #[trigger]
            events_of(items) == a.events && client_may_have_read(t, q, items) && (was_answered(
                items,
            ) ==> forall|s: Seq<Segment>, z: Seq<TensorDataV>| #[trigger]
                client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], s, z)
                    ==> outputs_untainted(c, rule.links, s, z));
        lemma_events(items, t.client_outputs[q], response_of(t.client_outputs[q]));
        assert(was_answered(items));
    }
}

// ---------------------------------------------------------------- Output by output
/// Output `i` of `y` has an explanation by the graph that the server runs, a rewrite of the
/// reference `m`, on the request alone, with the client's own seed if it gave one.
spec fn output_explained(
    m: Reference,
    rule: ClaimRule,
    request: ReqInput,
    y: Seq<TensorDataV>,
    i: nat,
) -> bool {
    exists|seed: u64, x: OutputExplanation| #[trigger]
        explains_output(m, rule, SeededRequest { input: request, seed }, y, i, x) && ((rule.seed)(
            request,
        ) matches Some(s) ==> seed == s)
}

/// Control: **a mixed response.** Output `bad` was computed from an item that faulted or missed,
/// and output `good` was not. The response as a whole is tainted, so nothing is said of it as a
/// whole; and output `good` keeps its explanation all the same. A server that takes one bad output
/// for an excuse of all others is refused.
proof fn control_mixed_response(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    items: Seq<ItemV>,
    good: nat,
    bad: nat,
)
    requires
        one_client(t, w, q, items) && was_answered(items),
        ({
            let k = t.asked[q].rule.0 as int;
            let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
            forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
                client_output_from_segments(
                    c,
                    rule,
                    runs_after(t, q),
                    q,
                    t.client_outputs[q],
                    segs,
                    y,
                ) ==> {
                    let clean = clean_outputs(c, rule.links, giving_steps(segs));
                    good < y.len() && bad < y.len() && clean.contains(good) && !clean.contains(bad)
                }
        }),
    ensures
        ({
            let k = t.asked[q].rule.0 as int;
            let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
            exists|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
                client_output_from_segments(
                    c,
                    rule,
                    runs_after(t, q),
                    q,
                    t.client_outputs[q],
                    segs,
                    y,
                ) && !outputs_untainted(c, rule.links, segs, y) && output_explained(
                    reference_of(t.opened),
                    rule,
                    t.asked[q],
                    y,
                    good,
                )
        }),
{
    reveal(one_client);
    let k = t.asked[q].rule.0 as int;
    let (rule, c, m) = (t.opened.rules[k], rule_run(t, w, k), reference_of(t.opened));
    let (segs, y) = choose|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
        client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], segs, y)
            && answer_by(
            m,
            rule,
            t.asked[q],
            items,
            y,
            clean_outputs(c, rule.links, giving_steps(segs)),
        );
    assert(client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], segs, y));
    control_hidden_output_tainted(c, rule.links, segs, y, bad);
    let clean = clean_outputs(c, rule.links, giving_steps(segs));
    reveal(answer_by);
    let seed = choose|seed: u64| #[trigger]
        each_explained(m, rule, SeededRequest { input: t.asked[q], seed }, y, clean) && ((
        rule.seed)(t.asked[q]) matches Some(s) ==> seed == s);
    reveal(each_explained);
    if exists|x: OutputExplanation| #[trigger]
        explains_output(m, rule, SeededRequest { input: t.asked[q], seed }, y, good, x) {
        let x = choose|x: OutputExplanation| #[trigger]
            explains_output(m, rule, SeededRequest { input: t.asked[q], seed }, y, good, x);
        assert(output_explained(m, rule, t.asked[q], y, good));
    }
}

// ---------------------------------------------------------------- What is taken
/// **A run without a fault and without a miss has no tainted output**, in any way to put an output
/// together. So the condition can be met.
proof fn lemma_no_taint_untainted(
    w: Served,
    rule: ClaimRule,
    again: Seq<ReqId>,
    q: ReqId,
    x: ClientOutput,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
)
    requires
        run_taint(w.sem, w.d, w.r) == ISet::<ValueId>::empty(),
        client_output_from_segments(w, rule, again, q, x, segs, y),
    ensures
        outputs_untainted(w, rule.links, segs, y),
{
    let l = rule.links;
    assert(giving_steps(segs).len() == y.len()) by {
        reveal(client_output_from_segments);
        reveal(segments_ok);
    }
    reveal(outputs_untainted);
    reveal(clean_outputs);
    assert forall|i: nat| i < y.len() implies #[trigger] clean_outputs(
        w,
        l,
        giving_steps(segs),
    ).contains(i) by {
        let (world, v, every) = (
            evaluation_context_of(w.sem, w.d, w.r),
            output_value(l, segs, i),
            ISet::<ValueId>::full(),
        );
        assert(every.contains(v) && ancestor_closed(world, every));
        assert(clean(world, run_taint(w.sem, w.d, w.r), v));
    }
}

/// **A tainted value may still be right**: a value that is valid with nothing excused stays valid
/// whatever set of values is called tainted. So taint takes a claim away and asserts no error.
proof fn lemma_right_value_stays_valid(
    w: EvaluationContext,
    tainted: ISet<ValueId>,
    env: Env,
    id: ValueId,
)
    requires
        node_ok(w, ISet::empty(), env, id),
    ensures
        node_ok(w, tainted, env, id),
{
}

/// **Fewer clean outputs, fewer claims, and never another one**: what is explained for some outputs
/// is explained for each part of them.
proof fn lemma_fewer_clean_fewer_claims(
    m: Reference,
    rule: ClaimRule,
    request: ReqInput,
    items: Seq<ItemV>,
    y: Seq<TensorDataV>,
    more: ISet<nat>,
    fewer: ISet<nat>,
)
    requires
        answer_by(m, rule, request, items, y, more) && fewer.subset_of(more),
    ensures
        answer_by(m, rule, request, items, y, fewer),
{
    reveal(answer_by);
    let seed = choose|seed: u64| #[trigger]
        each_explained(m, rule, SeededRequest { input: request, seed }, y, more) && ((rule.seed)(
            request,
        ) matches Some(s) ==> seed == s);
    assert(each_explained(m, rule, SeededRequest { input: request, seed }, y, fewer)) by {
        reveal(each_explained);
    }
}

/// **What the client has with no word about taint**: what it read is the first part of its output,
/// and if it was told anything there is a way to put that output together in which each clean
/// output is explained. The theorem may not put either behind the condition that nothing is
/// tainted.
proof fn lemma_held_whatever_is_tainted(t: SessionTrace, w: Served, q: ReqId, items: Seq<ItemV>)
    requires
        release_claim(t) && run_of(t, w),
        forall|k: int| #[trigger]
            t.opened.rules.contains_key(k) ==> graph_fits(t.opened.d, t.opened.rules[k].links),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
        client_may_have_read(t, q, items),
    ensures
        ({
            let k = t.asked[q].rule.0 as int;
            let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
            &&& first_of(items, t.client_outputs[q])
            &&& was_answered(items) ==> exists|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
                client_output_from_segments(
                    c,
                    rule,
                    runs_after(t, q),
                    q,
                    t.client_outputs[q],
                    segs,
                    y,
                ) && answer_by(
                    reference_of(t.opened),
                    rule,
                    t.asked[q],
                    items,
                    y,
                    clean_outputs(c, rule.links, giving_steps(segs)),
                )
        }),
{
    theorem_response_untainted_witness_allowed(t, w, q, items);
}

} // verus!
