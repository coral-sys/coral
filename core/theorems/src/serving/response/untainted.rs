//! **An answer none of whose outputs is tainted is allowed**, and what "untainted" says
//! (`outputs_untainted`): no value that an output, shown or hidden, was computed from is of an item
//! that faulted or missed.
//!
//! `theorem_response_untainted_witness_allowed` has two parts, and they say different things.
//! - **What the server has shown** (from the release claim and its conditions): what the client
//!   read is the first part of its output, and if it was answered there is one way to put that
//!   output together (`segs`, `y`) in which each untainted output is explained, one by one: a
//!   tainted output takes nothing from the others (`control_mixed_response`). No output has to be
//!   untainted for this.
//! - **What that is worth where every output is untainted**: such a way, explained so, is an answer
//!   that the serving specification allows. This part rests on none of the theorem's conditions, on
//!   the definitions alone. It speaks only of ways that `answer_by` has explained, and not of every
//!   way to put the output together. The stronger condition, that all of them are untainted, is
//!   `answer_untainted`, and what it gives is `lemma_untainted_answer_allowed`
//!   (`serving::by_model`).
//!
//! `lemma_untainted_iff_fault_free_and_miss_free` has the two halves of the condition. A fault
//! shows in what a kernel read and stored: something was missing or not finite. A miss does not:
//! the item is finite, its copies agree, and it is still wrong.
//!
//! "ExplanationCase" is: by the graph that the server runs, a rewrite of the reference model, on
//! this request alone; in exact arithmetic the two graphs have the same values.
//!
//! Beside them: a client that was not answered, and the same for a session by every measure that
//! fits (`answered_by_any`).
#[cfg(verus_keep_ghost)]
use super::join::theorem_one_client;
#[cfg(verus_keep_ghost)]
use crate::execution::right_contracts::theorem_right_contracts;
#[cfg(verus_keep_ghost)]
use crate::serving::response_semantics::{
    coral_semantics, events_of, lemma_allowed_by_iff, lemma_answer_by_all_indices, lemma_answer_iff,
};
#[cfg(verus_keep_ghost)]
use crate::execution::run::run_miss::lemma_clean_taint;
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{Reference, answer_by, answer_explained, first_of, was_answered};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{Accepts, fits, judged_by};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::all_runs::{is_answer_so_far, answered_by_any};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::ContractId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::clean;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::ValueId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{
    clean_outputs, client_output_from_segments, giving_steps, graph_fits, one_client,
    outputs_untainted, reference_of,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    ClaimRule, SessionTrace, execution_assumptions, kernel_assumption, run_of,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    ClientOutput, ItemV, Segment, client_may_have_read, read_run, rule_run, runs_after, seen_read,
    word_place,
};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use crate::serving::seen_rule::lemma_seen_misses;
#[cfg(verus_keep_ghost)]
use crate::execution::run::run_miss::lemma_run_taint_split;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, ReqInput, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::device_assumptions::contract_right;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{run_faults, run_misses, run_taint, evaluation_context_of};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response_semantics::{allowed_by, answer_allowed};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the condition says
/// **`outputs_untainted` says that each output is clean** (`clean_outputs`), both ways, for every
/// run and every way to put an output together.
pub proof fn lemma_untainted_is_each_output_clean(
    w: Served,
    l: LinksV,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
)
    ensures
        outputs_untainted(w, l, segs, y) <==> (forall|i: nat|
            i < y.len() ==> #[trigger] clean_outputs(w, l, giving_steps(segs)).contains(i)),
{
    reveal(outputs_untainted);
}

/// The value that output `i` is: the output node at the step that gave it.
// verus-lint: allow(no-new-open-spec-theorems): one value, which the halves and their controls read open
pub open spec fn output_value(l: LinksV, segs: Seq<Segment>, i: nat) -> ValueId {
    ValueId { step: giving_steps(segs)[i as int], node: l.output }
}

/// The half of `outputs_untainted` about faults: no value that an output of `y` was computed from
/// is of an item that faulted (`item_faulted`, `run_faults`). One of an item that missed may be
/// among them.
#[verifier::opaque]
pub open spec fn outputs_fault_free(
    w: Served,
    l: LinksV,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
) -> bool {
    forall|i: nat|
        i < y.len() ==> i < giving_steps(segs).len() && clean(
            evaluation_context_of(w.sem, w.d, w.r),
            run_faults(w.sem.codecs, w.d, w.r),
            #[trigger] output_value(l, segs, i),
        )
}

/// The half about misses: no value that an output of `y` was computed from is of an item that
/// missed: finite, its copies agree, and still wrong (`item_missed`, `run_misses`). One of an item
/// that faulted may be among them, whether or not that item kept to its contract. That a kernel
/// kept to its bytes is assumed (`meets_frame`), and no part of this.
#[verifier::opaque]
pub open spec fn outputs_kernel_contract_miss_free(
    w: Served,
    l: LinksV,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
) -> bool {
    forall|i: nat|
        i < y.len() ==> i < giving_steps(segs).len() && clean(
            evaluation_context_of(w.sem, w.d, w.r),
            run_misses(w.sem, w.d, w.r),
            #[trigger] output_value(l, segs, i),
        )
}

/// **Untainted is free of faults and free of misses**, both ways. It asks nothing of the lengths:
/// each of the three says itself that an output has a step that gave it.
pub proof fn lemma_untainted_iff_fault_free_and_miss_free(
    w: Served,
    l: LinksV,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
)
    ensures
        outputs_untainted(w, l, segs, y) <==> outputs_fault_free(w, l, segs, y)
            && outputs_kernel_contract_miss_free(w, l, segs, y),
{
    reveal(outputs_untainted);
    reveal(outputs_fault_free);
    reveal(outputs_kernel_contract_miss_free);
    reveal(clean_outputs);
    let (world, s) = (evaluation_context_of(w.sem, w.d, w.r), giving_steps(segs));
    let (all, faults, misses) = (
        run_taint(w.sem, w.d, w.r),
        run_faults(w.sem.codecs, w.d, w.r),
        run_misses(w.sem, w.d, w.r),
    );
    lemma_clean_taint(w.sem, w.d, w.r);
    assert forall|i: nat| i < y.len() implies (#[trigger] clean_outputs(w, l, s).contains(i) <==> i
        < s.len() && clean(world, faults, output_value(l, segs, i)) && clean(
        world,
        misses,
        output_value(l, segs, i),
    )) by {
        let v = output_value(l, segs, i);
        assert(clean(world, all, v) <==> clean(world, faults, v) && clean(world, misses, v));
    }
    if outputs_untainted(w, l, segs, y) {
        // The lengths apart: a half says `i < s.len()` beside the term that finds the facts below,
        // so its refutation could name an output without that term.
        assert(y.len() <= s.len()) by {
            if y.len() > 0 {
                assert(clean_outputs(w, l, s).contains((y.len() - 1) as nat));
            }
        }
        assert forall|i: nat| i < y.len() implies clean(
            world,
            faults,
            #[trigger] output_value(l, segs, i),
        ) && clean(world, misses, output_value(l, segs, i)) by {
            assert(clean_outputs(w, l, s).contains(i));
        }
        assert(outputs_fault_free(w, l, segs, y));
        assert(outputs_kernel_contract_miss_free(w, l, segs, y));
    }
    if outputs_fault_free(w, l, segs, y) && outputs_kernel_contract_miss_free(w, l, segs, y) {
        assert forall|i: nat| i < y.len() implies #[trigger] clean_outputs(w, l, s).contains(i) by {
            let v = output_value(l, segs, i);
            assert(i < s.len() && clean(world, faults, v) && clean(world, misses, v));
        }
        assert(outputs_untainted(w, l, segs, y));
    }
}

/// **Where each declared contract is right in the run, untainted is free of faults**, both ways.
/// Nothing assumes that they are (`contract_right`).
pub proof fn lemma_untainted_iff_fault_free_if_contracts_right(
    t: SessionTrace,
    w: Served,
    k: int,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
)
    requires
        release_claim(t) && run_of(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
        forall|p: nat, c: ContractId| #[trigger]
            t.opened.declared.contains((p, c)) ==> contract_right(
                t.opened.sem,
                t.opened.d,
                read_run(t, w).r,
                c,
            ),
    ensures
        ({
            let (c, l) = (rule_run(t, w, k), t.opened.rules[k].links);
            outputs_untainted(c, l, segs, y) <==> outputs_fault_free(c, l, segs, y)
        }),
{
    let (c, l) = (rule_run(t, w, k), t.opened.rules[k].links);
    theorem_right_contracts(t, w);
    assert(c.sem == t.opened.sem && c.d == t.opened.d && c.r == seen_read(t, w).r) by {
        reveal(run_of);
    }
    lemma_seen_misses(c.sem, c.d, read_run(t, w).r, word_place(t.opened));
    lemma_run_taint_split(c.sem, c.d, c.r);
    assert(run_taint(c.sem, c.d, c.r) =~= run_faults(c.sem.codecs, c.d, c.r));
    lemma_untainted_iff_fault_free_and_miss_free(c, l, segs, y);
    lemma_clean_taint(c.sem, c.d, c.r);
    if outputs_fault_free(c, l, segs, y) {
        reveal(outputs_fault_free);
        reveal(outputs_kernel_contract_miss_free);
        assert(y.len() <= giving_steps(segs).len()) by {
            if y.len() > 0 {
                assert(clean(
                    evaluation_context_of(c.sem, c.d, c.r),
                    run_faults(c.sem.codecs, c.d, c.r),
                    output_value(l, segs, (y.len() - 1) as nat),
                ));
            }
        }
        assert forall|i: nat| i < y.len() implies clean(
            evaluation_context_of(c.sem, c.d, c.r),
            run_misses(c.sem, c.d, c.r),
            #[trigger] output_value(l, segs, i),
        ) by {
            let v = output_value(l, segs, i);
            assert(clean(
                evaluation_context_of(c.sem, c.d, c.r),
                run_faults(c.sem.codecs, c.d, c.r),
                v,
            ));
            assert(clean(evaluation_context_of(c.sem, c.d, c.r), run_taint(c.sem, c.d, c.r), v));
        }
        assert(outputs_kernel_contract_miss_free(c, l, segs, y));
    }
}

// ---------------------------------------------------------------- An answer without a tainted
// output
/// What `one_client` gives: one way to put the output together with its explanation, whatever is
/// tainted; and for each way that is so explained and has no tainted output, that the answer is
/// allowed. The second part holds without `one_client`.
pub proof fn lemma_response_untainted_witness_allowed(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    items: Seq<ItemV>,
)
    requires
        one_client(t, w, q, items),
    ensures
        ({
            let k = t.asked[q].rule.0 as int;
            let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
            &&& first_of(items, t.client_outputs[q])
            &&& was_answered(items) ==> {
                &&& exists|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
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
                &&& forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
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
                    ) && outputs_untainted(c, rule.links, segs, y) ==> answer_by(
                        reference_of(t.opened),
                        rule,
                        t.asked[q],
                        items,
                        y,
                        ISet::full(),
                    ) && allowed_by(
                        coral_semantics(reference_of(t.opened), rule),
                        t.asked[q],
                        events_of(items),
                        y,
                    )
            }
        }),
{
    reveal(one_client);
    let k = t.asked[q].rule.0 as int;
    let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
    if was_answered(items) {
        assert forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
            client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], segs, y)
                && answer_by(
                reference_of(t.opened),
                rule,
                t.asked[q],
                items,
                y,
                clean_outputs(c, rule.links, giving_steps(segs)),
            ) && outputs_untainted(c, rule.links, segs, y) implies answer_by(
            reference_of(t.opened),
            rule,
            t.asked[q],
            items,
            y,
            ISet::full(),
        ) && allowed_by(
            coral_semantics(reference_of(t.opened), rule),
            t.asked[q],
            events_of(items),
            y,
        ) by {
            reveal(outputs_untainted);
            lemma_answer_by_all_indices(
                reference_of(t.opened),
                rule,
                t.asked[q],
                items,
                y,
                clean_outputs(c, rule.links, giving_steps(segs)),
            );
            lemma_allowed_by_iff(reference_of(t.opened), rule, t.asked[q], items, y);
        }
    }
}

/// **What a client read is allowed, where it was put together from untainted outputs**, on the
/// conditions of `theorem_one_client`.
///
/// What it read is the first part of its output. If it was answered, then (first part) there is a
/// way to put that output together, `segs` and `y`, in which every output is explained that was
/// computed from no value of an item that faulted or missed; and (second part) each way that is
/// explained so, and in which that is true of **every** output (`outputs_untainted`), is explained
/// whole, and the serving specification allows the answer.
///
/// The second part is independent of the theorem's conditions: it follows from the definitions
/// alone. It says nothing of a way that `answer_by` has not explained. That all ways are untainted
/// is a stronger condition (`answer_untainted`).
pub proof fn theorem_response_untainted_witness_allowed(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    items: Seq<ItemV>,
)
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
            &&& was_answered(items) ==> {
                &&& exists|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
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
                &&& forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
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
                    ) && outputs_untainted(c, rule.links, segs, y) ==> answer_by(
                        reference_of(t.opened),
                        rule,
                        t.asked[q],
                        items,
                        y,
                        ISet::full(),
                    ) && allowed_by(
                        coral_semantics(reference_of(t.opened), rule),
                        t.asked[q],
                        events_of(items),
                        y,
                    )
            }
        }),
{
    theorem_one_client(t, w, q, items);
    lemma_response_untainted_witness_allowed(t, w, q, items);
}

/// **Empty observed stream**: `[]` is a prefix of the empty client output and is unanswered, so
/// `answer_explained` at `ISet::full()` and `answer_allowed` hold without requiring request
/// admission.
pub proof fn lemma_empty_answer_explained(m: Reference, rule: ClaimRule, request: ReqInput)
    ensures
        first_of(Seq::<ItemV>::empty(), ClientOutput { chunks: Seq::empty(), done: false }),
        !was_answered(Seq::<ItemV>::empty()),
        answer_explained(m, rule, request, Seq::<ItemV>::empty(), ISet::full()),
        answer_allowed(coral_semantics(m, rule), request, events_of(Seq::<ItemV>::empty())),
{
    let items = Seq::<ItemV>::empty();
    let empty_out = ClientOutput { chunks: Seq::empty(), done: false };
    assert(first_of(items, empty_out)) by {
        reveal(first_of);
    }
    assert(!was_answered(items)) by {
        reveal(was_answered);
    }
    reveal(answer_explained);
    lemma_answer_iff(m, rule, request, items);
}

/// **Unanswered end stream**: `[End { done: false }]` is a prefix of the empty client output and
/// is unanswered, so `answer_explained` at `ISet::full()` and `answer_allowed` hold without
/// requiring admission. When obtained through `RunningSession::answers` on nonempty `given(q)`,
/// `one_client` also supplies `first_of(items, t.client_outputs[q])`, and `!was_answered(items)`
/// takes the unanswered branch directly.
pub proof fn lemma_unanswered_end_explained(m: Reference, rule: ClaimRule, request: ReqInput)
    ensures
        first_of(
            seq![ItemV::End { done: false }],
            ClientOutput { chunks: Seq::empty(), done: false },
        ),
        !was_answered(seq![ItemV::End { done: false }]),
        answer_explained(m, rule, request, seq![ItemV::End { done: false }], ISet::full()),
        answer_allowed(
            coral_semantics(m, rule),
            request,
            events_of(seq![ItemV::End { done: false }]),
        ),
{
    let items = seq![ItemV::End { done: false }];
    let empty_out = ClientOutput { chunks: Seq::empty(), done: false };
    assert(first_of(items, empty_out)) by {
        reveal(first_of);
    }
    assert(!was_answered(items)) by {
        reveal(was_answered);
    }
    reveal(answer_explained);
    lemma_answer_iff(m, rule, request, items);
}

/// **The same of a session's client, by the served measure and by every other that fits**
/// (`answered_by_any`, which `RunningSession::answers` gives of all that was let out to a client).
/// By another measure `rel` the trace, the run, the reference and which outputs are untainted are
/// all those of `judged_by(t, rel)`: an item that did not fault and stored a result that `rel`
/// refuses missed there.
pub proof fn lemma_response_untainted_witness_allowed_by_any(
    t: SessionTrace,
    q: ReqId,
    items: Seq<ItemV>,
)
    requires
        answered_by_any(t, q, items),
    ensures
// Served interpretation:

        forall|w: Served| #[trigger]
            run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r) ==> ({
                let k = t.asked[q].rule.0 as int;
                let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
                &&& first_of(items, t.client_outputs[q])
                &&& was_answered(items) ==> {
                    &&& exists|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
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
                    &&& forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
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
                        ) && outputs_untainted(c, rule.links, segs, y) ==> answer_by(
                            reference_of(t.opened),
                            rule,
                            t.asked[q],
                            items,
                            y,
                            ISet::full(),
                        ) && allowed_by(
                            coral_semantics(reference_of(t.opened), rule),
                            t.asked[q],
                            events_of(items),
                            y,
                        )
                }
            }),
        // Every relation that fits, with the trace, the run, the reference and the taint of
        // `judged_by(t, rel)`:
        forall|rel: Accepts, w: Served| #[trigger]
            fits(t, rel) && #[trigger] run_of(judged_by(t, rel), w) && execution_assumptions(
                judged_by(t, rel),
                w.r,
            ) && kernel_assumption(judged_by(t, rel), w.r) ==> ({
                let t2 = judged_by(t, rel);
                let k = t2.asked[q].rule.0 as int;
                let (rule, c) = (t2.opened.rules[k], rule_run(t2, w, k));
                &&& first_of(items, t2.client_outputs[q])
                &&& was_answered(items) ==> {
                    &&& exists|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
                        client_output_from_segments(
                            c,
                            rule,
                            runs_after(t2, q),
                            q,
                            t2.client_outputs[q],
                            segs,
                            y,
                        ) && answer_by(
                            reference_of(t2.opened),
                            rule,
                            t2.asked[q],
                            items,
                            y,
                            clean_outputs(c, rule.links, giving_steps(segs)),
                        )
                    &&& forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
                        client_output_from_segments(
                            c,
                            rule,
                            runs_after(t2, q),
                            q,
                            t2.client_outputs[q],
                            segs,
                            y,
                        ) && answer_by(
                            reference_of(t2.opened),
                            rule,
                            t2.asked[q],
                            items,
                            y,
                            clean_outputs(c, rule.links, giving_steps(segs)),
                        ) && outputs_untainted(c, rule.links, segs, y) ==> answer_by(
                            reference_of(t2.opened),
                            rule,
                            t2.asked[q],
                            items,
                            y,
                            ISet::full(),
                        ) && allowed_by(
                            coral_semantics(reference_of(t2.opened), rule),
                            t2.asked[q],
                            events_of(items),
                            y,
                        )
                }
            }),
{
    reveal(answered_by_any);
    reveal(is_answer_so_far);
    assert forall|w: Served| #[trigger]
        run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r) implies ({
        let k = t.asked[q].rule.0 as int;
        let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
        &&& first_of(items, t.client_outputs[q])
        &&& was_answered(items) ==> {
            &&& exists|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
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
            &&& forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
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
                ) && outputs_untainted(c, rule.links, segs, y) ==> answer_by(
                    reference_of(t.opened),
                    rule,
                    t.asked[q],
                    items,
                    y,
                    ISet::full(),
                ) && allowed_by(
                    coral_semantics(reference_of(t.opened), rule),
                    t.asked[q],
                    events_of(items),
                    y,
                )
        }
    }) by {
        lemma_response_untainted_witness_allowed(t, w, q, items);
    }
    assert forall|rel: Accepts, w: Served| #[trigger]
        fits(t, rel) && #[trigger] run_of(judged_by(t, rel), w) && execution_assumptions(
            judged_by(t, rel),
            w.r,
        ) && kernel_assumption(judged_by(t, rel), w.r) implies ({
        let t2 = judged_by(t, rel);
        let k = t2.asked[q].rule.0 as int;
        let (rule, c) = (t2.opened.rules[k], rule_run(t2, w, k));
        &&& first_of(items, t2.client_outputs[q])
        &&& was_answered(items) ==> {
            &&& exists|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
                client_output_from_segments(
                    c,
                    rule,
                    runs_after(t2, q),
                    q,
                    t2.client_outputs[q],
                    segs,
                    y,
                ) && answer_by(
                    reference_of(t2.opened),
                    rule,
                    t2.asked[q],
                    items,
                    y,
                    clean_outputs(c, rule.links, giving_steps(segs)),
                )
            &&& forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
                client_output_from_segments(
                    c,
                    rule,
                    runs_after(t2, q),
                    q,
                    t2.client_outputs[q],
                    segs,
                    y,
                ) && answer_by(
                    reference_of(t2.opened),
                    rule,
                    t2.asked[q],
                    items,
                    y,
                    clean_outputs(c, rule.links, giving_steps(segs)),
                ) && outputs_untainted(c, rule.links, segs, y) ==> answer_by(
                    reference_of(t2.opened),
                    rule,
                    t2.asked[q],
                    items,
                    y,
                    ISet::full(),
                ) && allowed_by(
                    coral_semantics(reference_of(t2.opened), rule),
                    t2.asked[q],
                    events_of(items),
                    y,
                )
        }
    }) by {
        let t2 = judged_by(t, rel);
        assert(is_answer_so_far(t2, q, items));
        lemma_response_untainted_witness_allowed(t2, w, q, items);
    }
}

} // verus!
