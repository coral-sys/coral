//! **Whoever takes no token on the device keeps its claim, word for word in meaning.** Here stands
//! the claim as it was asked of the run as it was, before `seen_read`: `release_claim_as_it_was`,
//! with the relations that fitted it. For an opening without a feed edge the two are one statement
//! (`theorem_unfed_claim_is_as_it_was`), and so is what each relation has to meet
//! (`theorem_unfed_fits_as_it_was`) and what each client has of its answer.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::lemma_seen_unfed;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{library_joins_tokens};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{
    collectives_on_whole_joined_groups, optimized_graph_explains_run, release_claim,
    rewrites_preserve_exact_reference, run_serves, session_trace_consistent,
    submitted_work_follows_plans,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::decisions::emitted_decisions_match;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{contracts_declared, physical_safety_holds};
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{execution_assumptions, kernel_assumption, run_of};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::serving::any_relation::Accepts;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{OpId, OpKind};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{fits, joins_words, server_computes};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, request_dependencies_and_leaves_valid};
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::{
    fed_by, feed_edge_apart, feed_edge_carries_token_alone, is_feed, join_right,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    client_output_valid, client_output_valid_in_trace, fed_by_own_steps, feeds_rule, input_whole,
    inputs_whole, of_rule, one_word_place, read_run, reads_own, rule_run, runs_after, seen_read,
    table_asked, token_place_of, tokens_from_own_steps, word_place,
};
use vstd::prelude::*;

verus! {

/// No rule of the server takes a token on the device.
// verus-lint: allow(no-new-open-spec-theorems): one count, which the theorems of this file ask
pub open spec fn feeds_nothing(t: SessionTrace) -> bool {
    word_place(t.opened).feeds.len() == 0
}

// ---------------------------------------------------------------- The claim as it was
/// The run that was read, with the requests of rule `k` alone.
spec fn rule_run_as_it_was(t: SessionTrace, w: Served, k: int) -> Served {
    let c = read_run(t, w);
    Served { m: of_rule(c.m, k), ..c }
}

/// What was claimed of one run.
spec fn run_serves_as_it_was(t: SessionTrace, w: Served) -> bool {
    let (d, c) = (t.opened.d, read_run(t, w));
    &&& execution_assumptions(t, w.r) ==> physical_safety_holds(d, c.r)
    &&& execution_assumptions(t, w.r) && kernel_assumption(t, w.r) ==> optimized_graph_explains_run(
        t.opened.sem,
        d,
        c.r,
    )
    &&& execution_assumptions(t, w.r) && kernel_assumption(t, w.r) ==> emitted_decisions_match(t, w)
    &&& forall|k: int|
        #![trigger rule_run_as_it_was(t, w, k)]
        t.opened.rules.contains_key(k) ==> {
            let x = t.opened.rules[k];
            request_dependencies_and_leaves_valid(
                rule_run_as_it_was(t, w, k),
                x.links,
                x.place,
                x.request,
            )
        }
    &&& forall|q: ReqId| #[trigger]
        t.client_outputs.contains_key(q) ==> {
            let k = t.asked[q].rule.0 as int;
            t.asked.contains_key(q) && t.opened.rules.contains_key(k) && client_output_valid(
                rule_run_as_it_was(t, w, k),
                t.opened.rules[k],
                runs_after(t, q),
                q,
                t.client_outputs[q],
            )
        }
    &&& forall|k: int, q: ReqId|
        t.opened.rules.contains_key(k) && #[trigger] rule_run_as_it_was(t, w, k).m.contains_key(q)
            ==> input_whole(
            rule_run_as_it_was(t, w, k),
            t.opened.rules[k].links,
            rule_run_as_it_was(t, w, k).m[q],
        )
    &&& table_asked(t, c.m)
    &&& submitted_work_follows_plans(t, w)
}

/// What was claimed of a whole trace.
pub closed spec fn release_claim_as_it_was(t: SessionTrace) -> bool {
    &&& exists|w: Served| #[trigger] run_of(t, w)
    &&& forall|w: Served| #[trigger] run_of(t, w) ==> run_serves_as_it_was(t, w)
    &&& rewrites_preserve_exact_reference(
        t.opened.sem.policy,
        t.opened.d.reference_graph,
        t.opened.d.cert,
    )
    &&& contracts_declared(t.opened.d, t.opened.declared)
    &&& session_trace_consistent(t)
    &&& collectives_on_whole_joined_groups(t)
}

/// What a relation had to meet to stand in the place of the served one.
pub closed spec fn fits_as_it_was(t: SessionTrace, rel: Accepts) -> bool {
    &&& forall|op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor|
        #![trigger rel(op, ins, x)]
        (t.opened.sem.policy.exact)(op, ins) == Some(x) ==> rel(op, ins, x)
    &&& forall|op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor|
        #![trigger rel(op, ins, x)]
        server_computes(t, op) && (t.opened.sem.policy.rel)(op, ins, x) ==> rel(op, ins, x)
    &&& forall|op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor|
        #![trigger rel(op, ins, x)]
        t.opened.d.reference_graph.kinds.contains_key(op)
            && t.opened.d.reference_graph.kinds[op] is Discrete && (t.opened.sem.policy.exact)(
            op,
            ins,
        ) is None && rel(op, ins, x) ==> (t.opened.sem.policy.rel)(op, ins, x)
}

// ---------------------------------------------------------------- They are one
/// The run as it is read is the run, for each rule: so what is said of a client (`one_client`,
/// `all_clients_on`) is said of the same run as before.
pub proof fn lemma_unfed_run(t: SessionTrace, w: Served)
    requires
        feeds_nothing(t),
    ensures
        seen_read(t, w) == read_run(t, w),
        forall|k: int| #[trigger]
            rule_run(t, w, k) == (Served { m: of_rule(read_run(t, w).m, k), ..read_run(t, w) }),
{
    let c = read_run(t, w);
    lemma_seen_unfed(c.r, word_place(t.opened), c.r.emitted);
}

/// The clauses that speak of a feed edge ask nothing.
proof fn lemma_unfed_asks_nothing(t: SessionTrace)
    requires
        feeds_nothing(t),
    ensures
        one_word_place(t.opened),
        join_right(t.opened.sem, t.opened.d, word_place(t.opened)),
        library_joins_tokens(t),
        forall|w: Served| #[trigger] fed_by_own_steps(t, w),
        forall|op: OpId| !#[trigger] joins_words(t, op),
{
    let (o, a) = (t.opened, word_place(t.opened));
    reveal(token_place_of);
    assert forall|k: int| !#[trigger] feeds_rule(o.rules, k) by {
        if feeds_rule(o.rules, k) {
            let j = choose|j: int| #[trigger] feeds_rule(o.rules, j);
            assert(feeds_rule(o.rules, j));
            assert(a.feeds.len() == 1);
        }
    }
    reveal(is_feed);
    reveal(feed_edge_apart);
    reveal(feed_edge_carries_token_alone);
    reveal(one_word_place);
    reveal(join_right);
    reveal(tokens_from_own_steps);
    reveal(joins_words);
}

/// One run is claimed the same.
proof fn lemma_unfed_run_serves(t: SessionTrace, w: Served)
    requires
        feeds_nothing(t),
    ensures
        run_serves(t, w) == run_serves_as_it_was(t, w),
{
    reveal(run_serves);
    reveal(inputs_whole);
    lemma_unfed_run(t, w);
    lemma_unfed_asks_nothing(t);
    assert forall|k: int| rule_run(t, w, k) == #[trigger] rule_run_as_it_was(t, w, k) by {}
    if run_serves(t, w) {
        assert forall|k: int|
            #![trigger rule_run_as_it_was(t, w, k)]
            t.opened.rules.contains_key(k) implies reads_own(t, w, k) && inputs_whole(t, w, k) by {}
        assert forall|q: ReqId| #[trigger]
            t.client_outputs.contains_key(q) implies client_output_valid_in_trace(t, w, q) by {}
        assert forall|k: int, q: ReqId|
            t.opened.rules.contains_key(k) && #[trigger] rule_run_as_it_was(t, w, k).m.contains_key(
                q,
            ) implies input_whole(
            rule_run_as_it_was(t, w, k),
            t.opened.rules[k].links,
            rule_run_as_it_was(t, w, k).m[q],
        ) by {
            assert(inputs_whole(t, w, k));
            assert(rule_run(t, w, k).m.contains_key(q));
        }
        assert(run_serves_as_it_was(t, w));
    }
    if run_serves_as_it_was(t, w) {
        assert forall|k: int| t.opened.rules.contains_key(k) implies #[trigger] reads_own(
            t,
            w,
            k,
        ) by {
            assert(rule_run(t, w, k) == rule_run_as_it_was(t, w, k));
        }
        assert forall|k: int| t.opened.rules.contains_key(k) implies #[trigger] inputs_whole(
            t,
            w,
            k,
        ) by {
            assert(rule_run(t, w, k) == rule_run_as_it_was(t, w, k));
            assert forall|q: ReqId| #[trigger]
                rule_run(t, w, k).m.contains_key(q) implies input_whole(
                rule_run(t, w, k),
                t.opened.rules[k].links,
                rule_run(t, w, k).m[q],
            ) by {
                assert(rule_run_as_it_was(t, w, k).m.contains_key(q));
            }
        }
        assert forall|q: ReqId| #[trigger]
            t.client_outputs.contains_key(q) implies client_output_valid_in_trace(t, w, q) by {}
        assert(fed_by_own_steps(t, w));
        assert(run_serves(t, w));
    }
}

/// **For a server without a feed edge the claim is the one that it was.**
pub proof fn theorem_unfed_claim_is_as_it_was(t: SessionTrace)
    requires
        feeds_nothing(t),
    ensures
        release_claim(t) == release_claim_as_it_was(t),
{
    reveal(release_claim);
    lemma_unfed_asks_nothing(t);
    assert forall|w: Served| #[trigger] run_of(t, w) implies run_serves(t, w)
        == run_serves_as_it_was(t, w) by {
        lemma_unfed_run_serves(t, w);
    }
}

/// **And the same relations fit it.** So the two theorems about the items of a call and the one by
/// the run's own measure ask of such a server what they asked (`library_joins_tokens` is true).
pub proof fn theorem_unfed_fits_as_it_was(t: SessionTrace, rel: Accepts)
    requires
        feeds_nothing(t),
    ensures
        fits(t, rel) == fits_as_it_was(t, rel),
        library_joins_tokens(t),
        forall|op: OpId| !#[trigger] joins_words(t, op),
{
    lemma_unfed_asks_nothing(t);
    reveal(fits);
    reveal(join_right);
}

} // verus!
