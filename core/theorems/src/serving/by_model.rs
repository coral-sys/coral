//! **The answers of a session are answers of the model** (`theorem_session_by_model`), whatever the
//! deployment: from `theorem_one_client` and the equality of the served reference with the model
//! under one named rewrite. The rewrite is the served one, so for a set of rewrites with that one
//! alone in it the theorem speaks of this deployment. `theorem_session_by_model_any` says it by
//! every measure that fits, with the same rewrite.
//!
//! The controls below show that a rewrite brings no meaning of its own and is one of this model.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::lemma_policy_ok_exact_only;
#[cfg(verus_keep_ghost)]
use crate::serving::response::join::theorem_one_client;
#[cfg(verus_keep_ghost)]
use crate::serving::response::untainted::lemma_untainted_is_each_output_clean;
#[cfg(verus_keep_ghost)]
use crate::serving::response_semantics::{
    lemma_allowed_by_iff, lemma_answer_by_all_indices, lemma_events, response_of,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{answer_by, first_of, was_answered};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{claimed_by_any, fits, judged_by};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::{
    admissible_data, exact_in_rel, policy_ok, reference_names_full, rewrites_keep_reference,
};
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::{GraphNodeId, OpId, PartitionOps};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{
    clean_outputs, client_output_from_segments, giving_steps, graph_fits, one_client,
    outputs_untainted, reference_of,
};
use coral_spec::serving::session::ItemV;
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{Segment, client_may_have_read, rule_run, runs_after};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{execution_assumptions, kernel_assumption, run_of};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
use coral_spec::serving::request::{ChunkV, ReqId, ReqInput, Served};
use coral_spec::serving::response_semantics::AnswerRead;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response_semantics::{
    all_allowed, allowed_by, answer_allowed, answered, prefix, session_allowed,
};
use coral_spec::serving::by_model::{OperatorLibrary, ReferenceModel, Rewriting, SplitForm};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::by_model::{
    admissible, answer_untainted, answers_by_model, operators_named, may_compute, parts_added,
    parts_its_own, plain_at, plain_splits, rewritten, session_by_model,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::coral_semantics::{coral_semantics, events_of};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// **`answer_untainted` written out, without `outputs_untainted`**, both ways: every output of
/// every way to put the client's output together is clean.
pub proof fn lemma_answer_untainted_is_each_output_clean(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    a: AnswerRead<ReqInput, ChunkV>,
)
    ensures
        answer_untainted(t, w, q, a) <==> ({
            let k = t.asked[q].rule.0 as int;
            let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
            &&& a.rule == k && a.request == t.asked[q]
            &&& exists|items: Seq<ItemV>| #[trigger]
                events_of(items) == a.events && client_may_have_read(t, q, items) && (was_answered(
                    items,
                ) ==> forall|segs: Seq<Segment>, y: Seq<TensorDataV>, i: nat|
                    #![trigger client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], segs, y), clean_outputs(c, rule.links, giving_steps(segs)).contains(i)]
                    client_output_from_segments(
                        c,
                        rule,
                        runs_after(t, q),
                        q,
                        t.client_outputs[q],
                        segs,
                        y,
                    ) && i < y.len() ==> clean_outputs(c, rule.links, giving_steps(segs)).contains(
                        i,
                    ))
        }),
{
    reveal(answer_untainted);
    let k = t.asked[q].rule.0 as int;
    let (rule, c, x, again) = (
        t.opened.rules[k],
        rule_run(t, w, k),
        t.client_outputs[q],
        runs_after(t, q),
    );
    // One way to put the output together: the predicate, and each of its outputs.
    assert forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
        client_output_from_segments(c, rule, again, q, x, segs, y) implies (outputs_untainted(
        c,
        rule.links,
        segs,
        y,
    ) <==> forall|i: nat|
        i < y.len() ==> #[trigger] clean_outputs(c, rule.links, giving_steps(segs)).contains(
            i,
        )) by {
        lemma_untainted_is_each_output_clean(c, rule.links, segs, y);
    }
    let by_name = forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
        client_output_from_segments(c, rule, again, q, x, segs, y) ==> outputs_untainted(
            c,
            rule.links,
            segs,
            y,
        );
    let one_by_one = forall|segs: Seq<Segment>, y: Seq<TensorDataV>, i: nat|
        #![trigger client_output_from_segments(c, rule, again, q, x, segs, y), clean_outputs(c, rule.links, giving_steps(segs)).contains(i)]
        client_output_from_segments(c, rule, again, q, x, segs, y) && i < y.len() ==> clean_outputs(
            c,
            rule.links,
            giving_steps(segs),
        ).contains(i);
    assert(by_name ==> one_by_one);
    assert(one_by_one ==> by_name) by {
        if one_by_one {
            assert forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
                client_output_from_segments(
                    c,
                    rule,
                    again,
                    q,
                    x,
                    segs,
                    y,
                ) implies outputs_untainted(c, rule.links, segs, y) by {
                assert forall|i: nat| i < y.len() implies #[trigger] clean_outputs(
                    c,
                    rule.links,
                    giving_steps(segs),
                ).contains(i) by {}
            }
        }
    }
}

/// **An untainted answer of one client is allowed under the served rewrite.**
pub proof fn lemma_untainted_answer_allowed(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    a: AnswerRead<ReqInput, ChunkV>,
)
    requires
        release_claim(t) && run_of(t, w),
        forall|k: int| #[trigger]
            t.opened.rules.contains_key(k) ==> graph_fits(t.opened.d, t.opened.rules[k].links),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
        answer_untainted(t, w, q, a),
    ensures
        answer_allowed(
            coral_semantics(reference_of(t.opened), t.opened.rules[a.rule]),
            a.request,
            a.events,
        ),
{
    let k = t.asked[q].rule.0 as int;
    let (rule, c, m, x) = (
        t.opened.rules[k],
        rule_run(t, w, k),
        reference_of(t.opened),
        t.client_outputs[q],
    );
    reveal(answer_untainted);
    let items = choose|items: Seq<ItemV>| #[trigger]
        events_of(items) == a.events && client_may_have_read(t, q, items) && (was_answered(items)
            ==> forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
            client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], segs, y)
                ==> outputs_untainted(c, rule.links, segs, y));
    theorem_one_client(t, w, q, items);
    reveal(one_client);
    lemma_events(items, x, response_of(x));
    reveal(answer_allowed);
    assert(prefix(a.events, response_of(x)));
    if answered(a.events) {
        let (segs, y) = choose|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
            client_output_from_segments(c, rule, runs_after(t, q), q, x, segs, y) && answer_by(
                m,
                rule,
                t.asked[q],
                items,
                y,
                clean_outputs(c, rule.links, giving_steps(segs)),
            );
        let clean = clean_outputs(c, rule.links, giving_steps(segs));
        assert(outputs_untainted(c, rule.links, segs, y));
        assert(forall|i: nat| i < y.len() ==> clean.contains(i)) by {
            reveal(outputs_untainted);
        }
        lemma_answer_by_all_indices(m, rule, t.asked[q], items, y, clean);
        lemma_allowed_by_iff(m, rule, t.asked[q], items, y);
        assert(allowed_by(coral_semantics(m, rule), t.asked[q], a.events, y));
    }
}

/// The served rewrite is admissible, if the served reference is the model under it.
pub proof fn lemma_served_admissible(
    t: SessionTrace,
    m: ReferenceModel,
    lib: OperatorLibrary,
    x: Rewriting,
)
    requires
        release_claim(t),
        admissible_data(t.opened.d.reference_graph, t.opened.d.cert) && policy_ok(
            t.opened.sem.policy,
            t.opened.d.reference_graph.laws,
        ),
        operators_named(m) && reference_of(t.opened) == rewritten(m, lib, x),
    ensures
        admissible(m, lib, x),
{
    reveal(release_claim);
    reveal(rewritten);
    reveal(admissible);
}

/// **The untainted answers of a session, of all its clients together, are answers of the model
/// `m`**, for every deployment of it. `x` is the served rewrite, and `within` any set of rewrites
/// that has it: with `x` alone in it the sentence names the served one again.
pub proof fn theorem_session_by_model(
    t: SessionTrace,
    m: ReferenceModel,
    lib: OperatorLibrary,
    x: Rewriting,
    within: ISet<Rewriting>,
)
    requires
        release_claim(t),
        forall|k: int| #[trigger]
            t.opened.rules.contains_key(k) ==> graph_fits(t.opened.d, t.opened.rules[k].links),
        admissible_data(t.opened.d.reference_graph, t.opened.d.cert) && policy_ok(
            t.opened.sem.policy,
            t.opened.d.reference_graph.laws,
        ),
        operators_named(m) && reference_of(t.opened) == rewritten(m, lib, x),
        within.contains(x),
    ensures
        session_by_model(t, m, lib, within),
{
    lemma_served_admissible(t, m, lib, x);
    let ways = ISet::new(|x: Rewriting| within.contains(x) && admissible(m, lib, x));
    let s = |x: Rewriting, k: int| coral_semantics(rewritten(m, lib, x), t.opened.rules[k]);
    assert forall|w: Served, answers: IMap<ReqId, AnswerRead<ReqInput, ChunkV>>|
        #![trigger run_of(t, w), answers_by_model(m, lib, t.opened.rules, within, answers)]
        run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r) && (forall|
            q: ReqId,
        | #[trigger]
            answers.contains_key(q) ==> answer_untainted(
                t,
                w,
                q,
                answers[q],
            )) implies answers_by_model(m, lib, t.opened.rules, within, answers) by {
        assert(all_allowed(s, x, answers)) by {
            reveal(all_allowed);
            assert forall|q: ReqId| #[trigger] answers.contains_key(q) implies answer_allowed(
                s(x, answers[q].rule),
                answers[q].request,
                answers[q].events,
            ) by {
                lemma_untainted_answer_allowed(t, w, q, answers[q]);
            }
        }
        assert(ways.contains(x));
        reveal(session_allowed);
        reveal(answers_by_model);
    }
    reveal(session_by_model);
}

/// **The same by every measure that fits, and with the same rewrite.** `strict` names the operators
/// as `lib` does, with other results that count as acceptable: the reader's own.
pub proof fn theorem_session_by_model_any(
    t: SessionTrace,
    m: ReferenceModel,
    lib: OperatorLibrary,
    strict: OperatorLibrary,
    x: Rewriting,
    within: ISet<Rewriting>,
)
    requires
        claimed_by_any(t),
        forall|k: int| #[trigger]
            t.opened.rules.contains_key(k) ==> graph_fits(t.opened.d, t.opened.rules[k].links),
        admissible_data(t.opened.d.reference_graph, t.opened.d.cert) && policy_ok(
            t.opened.sem.policy,
            t.opened.d.reference_graph.laws,
        ),
        operators_named(m) && reference_of(t.opened) == rewritten(m, lib, x),
        within.contains(x),
        strict.kind == lib.kind && strict.exact == lib.exact,
        fits(t, rewritten(m, strict, x).sem.policy.rel),
    ensures
        session_by_model(judged_by(t, rewritten(m, strict, x).sem.policy.rel), m, strict, within),
{
    let rel = rewritten(m, strict, x).sem.policy.rel;
    let t2 = judged_by(t, rel);
    assert(release_claim(t2)) by {
        reveal(claimed_by_any);
    }
    assert(reference_of(t2.opened) == rewritten(m, strict, x)) by {
        reveal(rewritten);
    }
    assert(policy_ok(t2.opened.sem.policy, t2.opened.d.reference_graph.laws)) by {
        assert(exact_in_rel(t2.opened.sem.policy)) by {
            reveal(exact_in_rel);
            reveal(fits);
        }
        lemma_policy_ok_exact_only(
            t.opened.sem.policy,
            t2.opened.sem.policy,
            t.opened.d.reference_graph.laws,
        );
    }
    assert forall|k: int| #[trigger] t2.opened.rules.contains_key(k) implies graph_fits(
        t2.opened.d,
        t2.opened.rules[k].links,
    ) by {
        assert(t.opened.rules.contains_key(k));
    }
    theorem_session_by_model(t2, m, strict, x, within);
}

// ---------------------------------------------------------------- What no rewrite can bring
/// An operator that a rewrite adds accepts what the library accepts under its name, and nothing
/// else: a result that the library refuses is refused, whatever the rewrite is.
pub proof fn lemma_added_means_the_librarys(
    m: ReferenceModel,
    lib: OperatorLibrary,
    x: Rewriting,
    j: nat,
    ins: Seq<Seq<Tensor>>,
    out: Tensor,
)
    requires
        j < x.added.len(),
    ensures
        (rewritten(m, lib, x).sem.policy.rel)(OpId(m.names.len() + j), ins, out) <==> (lib.rel)(
            x.added[j as int],
            ins,
            out,
        ),
{
    reveal(rewritten);
    assert((m.names + x.added)[(m.names.len() + j) as int] == x.added[j as int]);
}

/// A rewrite never changes what one of the model's own operators accepts.
pub proof fn lemma_own_operator_stays(
    m: ReferenceModel,
    lib: OperatorLibrary,
    x: Rewriting,
    op: OpId,
    ins: Seq<Seq<Tensor>>,
    out: Tensor,
)
    requires
        op.0 < m.names.len(),
    ensures
        (rewritten(m, lib, x).sem.policy.rel)(op, ins, out) <==> (lib.rel)(
            m.names[op.0 as int],
            ins,
            out,
        ),
{
    reveal(rewritten);
    assert((m.names + x.added)[op.0 as int] == m.names[op.0 as int]);
}

/// A rewrite of another model, which says something of a node that this one does not have, is no
/// admissible one here.
pub proof fn lemma_other_models_rewrite_refused(
    m: ReferenceModel,
    lib: OperatorLibrary,
    x: Rewriting,
    n: GraphNodeId,
)
    requires
        x.cert.rewrites.contains_key(n) && !m.graph.nodes.contains_key(n),
    ensures
        !admissible(m, lib, x),
{
    reveal(rewritten);
    reveal(admissible);
}

/// A model with a node whose operator it does not name has no admissible rewrite: the name that a
/// rewrite adds would be that node's meaning.
pub proof fn lemma_unnamed_operator_refused(
    m: ReferenceModel,
    lib: OperatorLibrary,
    x: Rewriting,
    n: GraphNodeId,
)
    requires
        m.graph.nodes.contains_key(n) && m.graph.nodes[n].op.0 >= m.names.len(),
    ensures
        !admissible(m, lib, x),
{
    reveal(operators_named);
    reveal(admissible);
}

/// A rewrite that puts a law's own nodes in the place of one is none of the plain ones, whatever it
/// adds and however exact it is.
pub proof fn lemma_free_law_is_not_plain(
    m: ReferenceModel,
    lib: OperatorLibrary,
    form: SplitForm,
    x: Rewriting,
    n: GraphNodeId,
)
    requires
        x.cert.rewrites.contains_key(n) && x.cert.rewrites[n] is ProvedLaw,
    ensures
        !plain_splits(m, lib, form).contains(x),
{
    reveal(plain_splits);
    reveal(plain_at);
}

/// A split whose parts are put together by an operator that computes, and that is none of those
/// that the reader names as sums, is not plain: a "times 2^100" behind a "times 2^-100", for one.
pub proof fn lemma_computing_join_is_not_plain(
    m: ReferenceModel,
    lib: OperatorLibrary,
    form: SplitForm,
    x: Rewriting,
    n: GraphNodeId,
    po: PartitionOps,
)
    requires
        x.cert.rewrites.contains_key(n) && x.cert.rewrites[n] is Partition,
        ({
            let (rw, names) = (x.cert.rewrites[n], m.names + x.added);
            &&& (x.laws.partition)(
                m.graph.nodes[n].op,
                rw->Partition_axis,
                rw->Partition_extent,
                rw->Partition_parts,
            ) == Some(po)
            &&& po.combine.0 < names.len() && !(lib.moves)(names[po.combine.0 as int])
                && !form.sums.contains(names[po.combine.0 as int].id)
        }),
    ensures
        !plain_splits(m, lib, form).contains(x),
{
    reveal(plain_splits);
    reveal(plain_at);
    reveal(parts_added);
}

/// A split with a part that is computed by another operator, which the reader does not let stand
/// for the model's own, is not plain, however exact it is: the reader may judge that other one
/// loosely.
pub proof fn lemma_other_operators_part_is_not_plain(
    m: ReferenceModel,
    lib: OperatorLibrary,
    form: SplitForm,
    x: Rewriting,
    n: GraphNodeId,
    po: PartitionOps,
    k: int,
)
    requires
        x.cert.rewrites.contains_key(n) && x.cert.rewrites[n] is Partition,
        ({
            let (rw, names, op) = (x.cert.rewrites[n], m.names + x.added, m.graph.nodes[n].op);
            &&& (x.laws.partition)(
                op,
                rw->Partition_axis,
                rw->Partition_extent,
                rw->Partition_parts,
            ) == Some(po)
            &&& 0 <= k < po.parts.len() && !may_compute(names, form, op, po.parts[k])
        }),
    ensures
        !plain_splits(m, lib, form).contains(x),
{
    reveal(plain_splits);
    reveal(plain_at);
    reveal(parts_its_own);
}

} // verus!
