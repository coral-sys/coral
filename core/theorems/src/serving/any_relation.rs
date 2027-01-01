//! `theorem_release_any` proves the release claim for every admissible result relation (`fits`).
//! The served library's `OperatorSemantics::rel` checks only the result length for operators that
//! round. Anyone can choose another relation before or after the run. To satisfy `fits`, it must:
//!
//! 1. Accept every exact result, as required by the laws relating the optimized graph to the
//!    reference model graph.
//! 2. Accept every result the served relation accepts for operators the server computes itself
//!    (`host_built_ok`).
//! 3. For discrete operators with no exact result, such as expert selection, accept only choices
//!    the served relation accepts. The comparison with the reference model graph uses those
//!    choices.
//!
//! A result the relation refuses makes its item a miss (`lemma_refused_is_missed`). The dependent
//! tokens lose the value claim while other tokens retain it, subject to the run's memory, integer
//! and exact-copy assumptions. A relation that accepts any numbers at some operators leaves nothing
//! about those numbers that could be a miss (`lemma_nothing_of_the_numbers_misses`). The claim then
//! describes token provenance and says nothing on whether a kernel is right: even a wrong mask
//! satisfies it. Taken for every relation, the claim says both. A decode rule's own guarantees for
//! sampling, unmasking and block IDs require a relation that agrees with the rule on its operators.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use crate::execution::decisions::lemma_decisions_match_any;
#[cfg(verus_keep_ghost)]
use crate::end_to_end::release_claim::theorem_release;
#[cfg(verus_keep_ghost)]
use crate::optimization::eval::{lemma_policy_ok_exact_only, lemma_reference_carries, no_new_choice};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{
    claimed_by_any, host_unit_computes, fits, judged_by, sem_with, server_computes,
};
use coral_spec::serving::any_relation::Accepts;
use coral_spec::execution::plan_verifier::SemanticsEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    contract_of, env_matches, optimized_graph, policy_env_ok, seal_data, seal_physical,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    all_int_pre, body_ins, body_len, copies_exact, entry, exit, item_count, item_faulted,
    item_inputs, item_missed, item_ok, meets, mirrors_agree, numbers_stay, operand_vals,
    output_stored,
};
use coral_spec::execution::kernel_contract::{KernelContract, UnitEvent};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{rewrites_preserve_exact_reference, session_trace_consistent};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::exact_in_rel;
use coral_spec::model::eval::{Sem, Tensor};
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::handles_cover_collectives;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    output_chain_reads_own_only, output_chain_valid_from, chain_ok, entry_asked, gave,
    given_before, goes_on, input_whole, inputs_whole, later_run, resumption_ids_unique_and_fresh,
    put_out_unread, read_run, reads_own, rule_run, request_id_of_attempt, runs_after, segment_ok,
    segments_ok, table_asked, client_output_valid_in_trace, client_output_valid,
    fed_by_own_step_before, fed_by_own_steps, tokens_from_own_steps, output_tokens_in_order,
    one_word_place, word_place,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::join_right;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{feed_facts};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{reads_backed};
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    at_output_stage, outputs_owned, kernel_assumption, computed_items_listed,
    device_handles_distinct, run_of, steps_in_graph, steps_read_loaded_weights,
    executions_match_trace, execution_assumptions,
};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, shown};
use coral_spec::execution::session::{ClaimRule, SessionTrace};
use coral_spec::serving::session::{Segment, ClientOutput};
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    leaf_case, q_value, request_dependencies_and_leaves_valid, input_token_step,
};
use coral_spec::serving::request::{Depth, ReqId, ReqInput, ReqSpec, RequestMap, Served};
use coral_spec::model::graph::GraphNodeId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepId, ValueId, is_pad};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    contracts_declared, host_built_ok, reachable, unit_engine_built, unit_finished,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::device_assumptions::kernel_units_ok;
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// Proves `release_claim` for the trace as judged by each admissible result relation (`fits`).
/// Uses the same premises as `theorem_release`.
pub proof fn theorem_release_any(t: SessionTrace, pe: SemanticsEnv)
    requires
        seal_data(t.opened.d, pe) && policy_env_ok(pe) && env_matches(pe, t.opened.sem)
            && seal_physical(t.opened.d),
        exists|w: Served| #[trigger] run_of(t, w),
        forall|w: Served| #[trigger] run_of(t, w) ==> shown(t, w),
        forall|w: Served| #[trigger]
            run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r)
                ==> feed_facts(t.opened.sem, t.opened.d, read_run(t, w).r, word_place(t.opened)),
        one_word_place(t.opened) && join_right(t.opened.sem, t.opened.d, word_place(t.opened)),
        session_trace_consistent(t),
        handles_cover_collectives(t.opened.d, t.world.device_handles, t.world.joins),
        device_handles_distinct(t.world.device_handles),
        rewrites_preserve_exact_reference(
            t.opened.sem.policy,
            t.opened.d.reference_graph,
            t.opened.d.cert,
        ),
        contracts_declared(t.opened.d, t.opened.declared),
    ensures
        claimed_by_any(t),
{
    assert forall|rel: Accepts| #[trigger] fits(t, rel) implies release_claim(
        judged_by(t, rel),
    ) by {
        lemma_release_by(t, pe, rel);
    }
    reveal(claimed_by_any);
}

/// The served relation is one that fits, so the claim by each of them gives the claim by the served
/// one back.
pub proof fn lemma_claimed_by_served(t: SessionTrace)
    requires
        claimed_by_any(t) && exact_in_rel(t.opened.sem.policy) && join_right(
            t.opened.sem,
            t.opened.d,
            word_place(t.opened),
        ),
    ensures
        fits(t, t.opened.sem.policy.rel) && release_claim(t),
{
    let rel = t.opened.sem.policy.rel;
    assert(fits(t, rel)) by {
        reveal(fits);
        reveal(exact_in_rel);
    }
    assert(sem_with(t.opened.sem, rel) == t.opened.sem);
    assert(judged_by(t, rel) == t);
    reveal(claimed_by_any);
}

/// A relation between the exact results and the served one fits: it accepts each exact result and
/// nothing that the served one refuses, and is the served one where the server itself computes.
/// `fits` asks less, so that a measure may also be wider than the served one where a kernel rounds.
pub proof fn lemma_between_fits(t: SessionTrace, rel: Accepts)
    requires
        forall|op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor|
            #![trigger rel(op, ins, x)]
            (t.opened.sem.policy.exact)(op, ins) == Some(x) ==> rel(op, ins, x),
        forall|op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor| #[trigger]
            rel(op, ins, x) ==> (t.opened.sem.policy.rel)(op, ins, x),
        forall|op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor|
            #![trigger rel(op, ins, x)]
            server_computes(t, op) && (t.opened.sem.policy.rel)(op, ins, x) ==> rel(op, ins, x),
        join_right(sem_with(t.opened.sem, rel), t.opened.d, word_place(t.opened)),
    ensures
        fits(t, rel),
{
    reveal(fits);
}

/// The claim by one relation that fits.
proof fn lemma_release_by(t: SessionTrace, pe: SemanticsEnv, rel: Accepts)
    requires
        fits(t, rel),
        // What `theorem_release` asks.
        seal_data(t.opened.d, pe) && policy_env_ok(pe) && env_matches(pe, t.opened.sem)
            && seal_physical(t.opened.d),
        exists|w: Served| #[trigger] run_of(t, w),
        forall|w: Served| #[trigger] run_of(t, w) ==> shown(t, w),
        forall|w: Served| #[trigger]
            run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r)
                ==> feed_facts(t.opened.sem, t.opened.d, read_run(t, w).r, word_place(t.opened)),
        one_word_place(t.opened) && join_right(t.opened.sem, t.opened.d, word_place(t.opened)),
        session_trace_consistent(t),
        handles_cover_collectives(t.opened.d, t.world.device_handles, t.world.joins),
        device_handles_distinct(t.world.device_handles),
        rewrites_preserve_exact_reference(
            t.opened.sem.policy,
            t.opened.d.reference_graph,
            t.opened.d.cert,
        ),
        contracts_declared(t.opened.d, t.opened.declared),
    ensures
        release_claim(judged_by(t, rel)),
{
    let (t2, sem2) = (judged_by(t, rel), sem_with(t.opened.sem, rel));
    let pe2 = SemanticsEnv { policy: sem2.policy, laws: pe.laws, codecs: pe.codecs };
    assert(policy_env_ok(pe2)) by {
        assert(exact_in_rel(sem2.policy)) by {
            reveal(exact_in_rel);
            reveal(fits);
        }
        lemma_policy_ok_exact_only(pe.policy, sem2.policy, pe.laws);
    }
    let w0 = choose|w: Served| #[trigger] run_of(t, w);
    lemma_same_runs(t, rel, w0);
    assert(run_of(t2, Served { sem: sem2, ..w0 }));
    assert forall|w: Served| #[trigger] run_of(t2, w) implies shown(t2, w) by {
        let w1 = Served { sem: t.opened.sem, ..w };
        lemma_same_runs(t, rel, w);
        lemma_shown_any(t, rel, w1);
        assert(w == Served { sem: sem2, ..w1 }) by {
            reveal(run_of);
        }
    }
    assert(no_new_choice(t.opened.sem.policy, sem2.policy, t.opened.d.reference_graph)) by {
        reveal(fits);
        reveal(no_new_choice);
    }
    lemma_reference_carries(
        t.opened.sem.policy,
        sem2.policy,
        t.opened.d.reference_graph,
        t.opened.d.cert,
    );
    lemma_table_any(t, rel);
    assert(one_word_place(t2.opened)) by {
        reveal(one_word_place);
    }
    assert forall|w: Served| #[trigger]
        run_of(t2, w) && execution_assumptions(t2, w.r) && kernel_assumption(
            t2,
            w.r,
        ) implies feed_facts(
        t2.opened.sem,
        t2.opened.d,
        read_run(t2, w).r,
        word_place(t2.opened),
    ) by {
        let w1 = Served { sem: t.opened.sem, ..w };
        lemma_same_runs(t, rel, w);
        assert(kernel_assumption(t, w1.r)) by {
            reveal(kernel_units_ok);
        }
        assert(feed_facts(t.opened.sem, t.opened.d, read_run(t, w1).r, word_place(t.opened)));
        assert(read_run(t2, w).r == read_run(t, w1).r && word_place(t2.opened) == word_place(
            t.opened,
        ));
        lemma_feed_facts_any(t, rel, read_run(t, w1).r);
    }
    assert(join_right(t2.opened.sem, t2.opened.d, word_place(t2.opened))) by {
        reveal(fits);
    }
    theorem_release(t2, pe2);
}

/// What the claim asks of a server that takes tokens on the device reads the number formats, and of
/// the relation that it judges a join alike (`fits`).
proof fn lemma_feed_facts_any(t: SessionTrace, rel: Accepts, r: Run)
    requires
        fits(t, rel),
        feed_facts(t.opened.sem, t.opened.d, r, word_place(t.opened)),
    ensures
        feed_facts(sem_with(t.opened.sem, rel), t.opened.d, r, word_place(t.opened)),
{
    reveal(feed_facts);
    reveal(fits);
    reveal(reads_backed);
}

/// What is said of the steps and the requests of the trace names no result.
proof fn lemma_table_any(t: SessionTrace, rel: Accepts)
    requires
        steps_in_graph(t) && computed_items_listed(t) && outputs_owned(t)
            && steps_read_loaded_weights(t) && table_asked(t, t.table)
            && resumption_ids_unique_and_fresh(t),
    ensures
        ({
            let t2 = judged_by(t, rel);
            steps_in_graph(t2) && computed_items_listed(t2) && outputs_owned(t2)
                && steps_read_loaded_weights(t2) && table_asked(t2, t2.table)
                && resumption_ids_unique_and_fresh(t2)
        }),
{
    let t2 = judged_by(t, rel);
    assert(steps_in_graph(t2)) by {
        reveal(steps_in_graph);
        assert forall|s: StepId|
            s.0 < t2.step_graph.steps.len() && !#[trigger] is_pad(
                optimized_graph(t2.opened.d),
                t2.step_graph,
                s,
            ) implies exists|k: int|
            0 <= k < t2.submitted_invocations.len()
                && #[trigger] t2.submitted_invocations[k].steps.contains(s) by {
            let k = choose|k: int|
                0 <= k < t.submitted_invocations.len()
                    && #[trigger] t.submitted_invocations[k].steps.contains(s);
            assert(t2.submitted_invocations[k].steps.contains(s));
        }
    }
    assert(computed_items_listed(t2)) by {
        reveal(computed_items_listed);
    }
    assert(outputs_owned(t2)) by {
        reveal(outputs_owned);
        assert forall|k: int, s: StepId|
            t2.opened.rules.contains_key(k) && s.0 < t2.step_graph.steps.len()
                && #[trigger] at_output_stage(t2, t2.opened.rules[k].links, s) implies exists|
            q: ReqId,
        | #[trigger]
            t2.table.contains_key(q) && t2.table[q].first_out <= s.0 && t2.table[q].own.contains(s)
                && {
                let l = t2.opened.rules[t2.table[q].input.rule.0 as int].links;
                t2.step_graph.steps[s.0 as int].stage == l.first_stage
                    || t2.step_graph.steps[s.0 as int].stage == l.stage
            } by {
            assert(at_output_stage(t, t.opened.rules[k].links, s));
            let q = choose|q: ReqId| #[trigger]
                t.table.contains_key(q) && t.table[q].first_out <= s.0 && t.table[q].own.contains(s)
                    && {
                    let l = t.opened.rules[t.table[q].input.rule.0 as int].links;
                    t.step_graph.steps[s.0 as int].stage == l.first_stage
                        || t.step_graph.steps[s.0 as int].stage == l.stage
                };
            assert(t2.table.contains_key(q));
        }
    }
    assert(steps_read_loaded_weights(t2)) by {
        reveal(steps_read_loaded_weights);
    }
    lemma_table_asked_any(t, rel, t.table);
    assert(resumption_ids_unique_and_fresh(t2)) by {
        reveal(resumption_ids_unique_and_fresh);
        assert forall|a: ReqId, k: int, q: ReqId| #[trigger]
            later_run(t2, a, k, q) implies later_run(t, a, k, q) by {}
    }
}

/// Nor does what is said of the requests of a table.
proof fn lemma_table_asked_any(t: SessionTrace, rel: Accepts, m: RequestMap)
    requires
        table_asked(t, m),
    ensures
        table_asked(judged_by(t, rel), m),
{
    let t2 = judged_by(t, rel);
    reveal(table_asked);
    reveal(entry_asked);
    assert forall|q: ReqId| #[trigger] m.contains_key(q) implies entry_asked(t2, m, q) by {
        assert(entry_asked(t, m, q));
        if !(t.asked.contains_key(q) && m[q].input == t.asked[q]) {
            let (a, k) = choose|a: ReqId, k: int| #[trigger]
                later_run(t, a, k, q) && t.asked.contains_key(a) && m[q].input == t.asked[a];
            assert(later_run(t2, a, k, q));
        }
    }
}

/// The runs that the trace can be are the same, but for what their results are judged by.
pub proof fn lemma_same_runs(t: SessionTrace, rel: Accepts, w: Served)
    ensures
        run_of(t, w) ==> run_of(
            judged_by(t, rel),
            Served { sem: sem_with(t.opened.sem, rel), ..w },
        ),
        run_of(judged_by(t, rel), w) ==> run_of(t, Served { sem: t.opened.sem, ..w }),
{
    reveal(run_of);
    reveal(executions_match_trace);
}

/// Every unit whose result is the server's own meets its contract by `rel` too.
proof fn lemma_host_built_any(t: SessionTrace, rel: Accepts, w: Served)
    requires
        run_of(t, w) && fits(t, rel),
        host_built_ok(t.opened.sem, t.opened.d, read_run(t, w).r),
    ensures
        host_built_ok(sem_with(t.opened.sem, rel), t.opened.d, read_run(t, w).r),
{
    let (sem, sem2, d, r) = (
        t.opened.sem,
        sem_with(t.opened.sem, rel),
        t.opened.d,
        read_run(t, w).r,
    );
    assert forall|k: int, u: int|
        #![trigger r.invocations[k].units[u]]
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && unit_engine_built(
            d,
            r,
            k,
            u,
        ) && unit_finished(r, k, u) implies meets(
        contract_of(d, r.invocations[k].plan, u),
        sem2,
        r.invocations[k].units[u],
    ) && numbers_stay(
        sem2,
        contract_of(d, r.invocations[k].plan, u),
        r.invocations[k].units[u],
    ) by {
        let (c, ev) = (contract_of(d, r.invocations[k].plan, u), r.invocations[k].units[u]);
        assert(meets(c, sem, ev) && numbers_stay(sem, c, ev));
        assert(numbers_stay(sem2, c, ev)) by {
            reveal(numbers_stay);
        }
        assert forall|i: int| item_ok(sem, c, ev, i) implies #[trigger] item_ok(sem2, c, ev, i) by {
            let ins = item_inputs(sem.codecs, entry(ev), ev.args, c, i)->0;
            assert forall|b: int| 0 <= b < c.body.len() implies (sem2.policy.rel)(
                c.body[b].op,
                body_ins(c, ev, ins, i, b),
                #[trigger] ev.body_values[(i, b)],
            ) by {
                assert(ev.body_values.contains_key((i, b)));
                assert(server_computes(t, c.body[b].op)) by {
                    assert(host_unit_computes(d, r, k, u, b, c.body[b].op));
                    reveal(server_computes);
                }
                reveal(fits);
            }
        }
        lemma_meets_any(c, sem, sem2, ev);
    }
}

/// A unit that meets its contract meets it by another relation too, if each of its items does.
proof fn lemma_meets_any(c: KernelContract, sem: Sem, sem2: Sem, ev: UnitEvent)
    requires
        meets(c, sem, ev) && sem2.codecs == sem.codecs,
        forall|i: int| item_ok(sem, c, ev, i) ==> #[trigger] item_ok(sem2, c, ev, i),
    ensures
        meets(c, sem2, ev),
{
    assert forall|i: int|
        all_int_pre(c, ev) && 0 <= i < item_count(
            entry(ev),
            ev.args,
            c,
        ) implies #[trigger] copies_exact(sem2.codecs, c, ev, i) by {
        let served = item_ok(sem, c, ev, i);
        assert(!item_faulted(sem.codecs, c, ev, i) && mirrors_agree(sem.codecs, c, ev, i)
            ==> served);
    }
    assert forall|i: int|
        all_int_pre(c, ev) && 0 <= i < item_count(entry(ev), ev.args, c) && !item_faulted(
            sem2.codecs,
            c,
            ev,
            i,
        ) && mirrors_agree(sem2.codecs, c, ev, i) implies #[trigger] item_ok(sem2, c, ev, i) by {
        assert(item_ok(sem, c, ev, i));
    }
}

/// What an engine shows of a run by the served relation, it has shown by `rel`.
proof fn lemma_shown_any(t: SessionTrace, rel: Accepts, w: Served)
    requires
        run_of(t, w) && shown(t, w) && fits(t, rel),
    ensures
        shown(judged_by(t, rel), Served { sem: sem_with(t.opened.sem, rel), ..w }),
{
    let (t2, sem, sem2) = (judged_by(t, rel), t.opened.sem, sem_with(t.opened.sem, rel));
    let (w2, d, c) = (Served { sem: sem2, ..w }, t.opened.d, read_run(t, w));
    assert(w.sem == sem) by {
        reveal(run_of);
    }
    reveal(shown);
    assert(read_run(t2, w2) == Served { sem: sem2, ..c });
    if execution_assumptions(t, w.r) && kernel_assumption(t2, w.r) {
        assert(kernel_assumption(t, w.r)) by {
            reveal(kernel_units_ok);
        }
        reveal(reachable);
        lemma_host_built_any(t, rel, w);
        assert(kernel_units_ok(sem2, d, c.r)) by {
            reveal(kernel_units_ok);
        }
        assert(reachable(sem2, d, c.r));
        lemma_decisions_match_any(t, rel, w);
    }
    assert forall|k: int|
        #![trigger reads_own(t2, w2, k)]
        #![trigger inputs_whole(t2, w2, k)]
        t2.opened.rules.contains_key(k) implies reads_own(t2, w2, k) && inputs_whole(t2, w2, k) by {
        assert(reads_own(t, w, k) && inputs_whole(t, w, k));
        assert(rule_run(t2, w2, k) == Served { sem: sem2, ..rule_run(t, w, k) });
        let x = t.opened.rules[k];
        lemma_request_dependencies_and_leaves_valid_any(
            rule_run(t, w, k),
            sem2,
            x.links,
            x.place,
            x.request,
        );
        reveal(inputs_whole);
        assert forall|q: ReqId| #[trigger]
            rule_run(t2, w2, k).m.contains_key(q) implies input_whole(
            rule_run(t2, w2, k),
            x.links,
            rule_run(t2, w2, k).m[q],
        ) by {
            lemma_input_whole_any(rule_run(t, w, k), sem2, x.links, rule_run(t, w, k).m[q]);
        }
    }
    assert(fed_by_own_steps(t2, w2)) by {
        reveal(tokens_from_own_steps);
        reveal(fed_by_own_step_before);
        let (rules, c2) = (t.opened.rules, read_run(t2, w2));
        assert(fed_by_own_steps(t, w));
        assert forall|s: StepId, p: StepId| #[trigger]
            fed_by_own_step_before(rules, c, s, p) implies fed_by_own_step_before(
            rules,
            c2,
            s,
            p,
        ) by {}
    }
    assert forall|q: ReqId| #[trigger]
        t2.client_outputs.contains_key(q) implies client_output_valid_in_trace(t2, w2, q) by {
        assert(client_output_valid_in_trace(t, w, q));
        let k = t.asked[q].rule.0 as int;
        assert(rule_run(t2, w2, k) == Served { sem: sem2, ..rule_run(t, w, k) });
        lemma_client_output_valid_any(
            rule_run(t, w, k),
            sem2,
            t.opened.rules[k],
            runs_after(t, q),
            q,
            t.client_outputs[q],
        );
    }
    lemma_table_asked_any(t, rel, c.m);
}

/// `request_dependencies_and_leaves_valid` reads the number formats of `sem` and nothing else of
/// it.
proof fn lemma_request_dependencies_and_leaves_valid_any(
    w: Served,
    sem2: Sem,
    l: LinksV,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
)
    requires
        sem2.codecs == w.sem.codecs,
        request_dependencies_and_leaves_valid(w, l, place, request),
    ensures
        request_dependencies_and_leaves_valid(Served { sem: sem2, ..w }, l, place, request),
{
    let w2 = Served { sem: sem2, ..w };
    // Which set of nodes `request_dependencies_and_leaves_valid` found is left open: each of its
    // two conditions is the same for both, whichever set it was.
    assert forall|s: ISet<GraphNodeId>, q: ReqSpec, v: ValueId| #[trigger]
        q_value(w2, l, s, q, v) == q_value(w, l, s, q, v) by {}
    assert forall|q: ReqSpec, v: ValueId| #[trigger]
        leaf_case(w2, l, place, request, q, v) == leaf_case(w, l, place, request, q, v) by {
        reveal(leaf_case);
    }
    reveal(request_dependencies_and_leaves_valid);
}

/// Nor does what is said of a request's prompt.
proof fn lemma_input_whole_any(w: Served, sem2: Sem, l: LinksV, q: ReqSpec)
    requires
        sem2.codecs == w.sem.codecs,
        input_whole(w, l, q),
    ensures
        input_whole(Served { sem: sem2, ..w }, l, q),
{
    reveal(input_whole);
    reveal(input_token_step);
}

/// Nor what is said of the words that a client was given.
proof fn lemma_client_output_valid_any(
    w: Served,
    sem2: Sem,
    rule: ClaimRule,
    again: Seq<ReqId>,
    q: ReqId,
    x: ClientOutput,
)
    requires
        sem2.codecs == w.sem.codecs,
        client_output_valid(w, rule, again, q, x),
    ensures
        client_output_valid(Served { sem: sem2, ..w }, rule, again, q, x),
{
    let w2 = Served { sem: sem2, ..w };
    reveal(client_output_valid);
    if x.chunks.len() > 0 || x.done {
        let (segs, outs) = choose|segs: Seq<Segment>, outs: Seq<TensorDataV>| #[trigger]
            segments_ok(w, rule, q, again, segs, outs) && output_tokens_in_order(x, outs) && (
            rule.cut)(w.m[q].input, x, outs);
        assert(segments_ok(w2, rule, q, again, segs, outs)) by {
            reveal(segments_ok);
            assert forall|k: int| 0 <= k < segs.len() implies #[trigger] segment_ok(
                w2,
                rule,
                q,
                again,
                segs,
                outs,
                k,
            ) by {
                assert(segment_ok(w, rule, q, again, segs, outs, k));
                reveal(segment_ok);
                let c = segs[k].steps;
                lemma_chain_any(
                    w,
                    sem2,
                    rule,
                    request_id_of_attempt(q, again, segs[k].run),
                    c,
                    outs.take(c.len() as int),
                    given_before(segs, k),
                );
            }
        }
    }
}

/// Nor what is said of the chain of one run.
proof fn lemma_chain_any(
    w: Served,
    sem2: Sem,
    rule: ClaimRule,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
    from: nat,
)
    requires
        sem2.codecs == w.sem.codecs,
        output_chain_valid_from(w, rule.links, rule.valid, q, c, outs, from)
            && output_chain_reads_own_only(w, rule.links, q, c),
    ensures
        output_chain_valid_from(Served { sem: sem2, ..w }, rule.links, rule.valid, q, c, outs, from)
            && output_chain_reads_own_only(Served { sem: sem2, ..w }, rule.links, q, c),
{
    let w2 = Served { sem: sem2, ..w };
    reveal(output_chain_valid_from);
    reveal(chain_ok);
    assert forall|i: int| 0 <= i < c.len() implies w2.m[q].own.contains(#[trigger] c[i])
        && rule.valid.contains(outs[i]) && (from <= i ==> gave(w2, rule.links, c[i], outs[i])) by {
        assert(w.m[q].own.contains(c[i]));
        if from <= i {
            reveal(gave);
            assert(gave(w, rule.links, c[i], outs[i]));
            let e = choose|e: int|
                0 <= e < w.r.emitted.len() && (#[trigger] w.r.emitted[e]).value == (ValueId {
                    step: c[i],
                    node: rule.links.output,
                }) && TensorDataV::meaning(outs[i], w.sem.codecs) == Some(w.r.emitted[e].out);
            assert(w2.r.emitted[e] == w.r.emitted[e]);
        }
    }
    assert forall|i: int| 0 < i < c.len() implies goes_on(
        w2,
        rule.links,
        #[trigger] c[i],
        c[i - 1],
        outs[i - 1],
    ) by {
        assert(goes_on(w, rule.links, c[i], c[i - 1], outs[i - 1]));
    }
    assert(put_out_unread(w2, rule.links, c, from)) by {
        reveal(put_out_unread);
    }
    reveal(output_chain_reads_own_only);
}

// ---------------------------------------------------------------- What two relations say
/// **A result that `rel` refuses is a miss by `rel`**, in an item in which nothing is missing or
/// non-finite and whose copies agree: the claim by `rel` leaves out the words behind it.
pub proof fn lemma_refused_is_missed(
    sem: Sem,
    rel: Accepts,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
)
    requires
        !item_faulted(sem.codecs, k, ev, i) && mirrors_agree(sem.codecs, k, ev, i),
        0 <= b < k.body.len(),
        !rel(
            k.body[b].op,
            body_ins(k, ev, item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0, i, b),
            ev.body_values[(i, b)],
        ),
    ensures
        item_missed(sem_with(sem, rel), k, ev, i),
{
    let sem2 = sem_with(sem, rel);
    if item_ok(sem2, k, ev, i) {
        let ins = item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0;
        assert(ev.body_values.contains_key((i, b)));
        assert((sem2.policy.rel)(k.body[b].op, body_ins(k, ev, ins, i, b), ev.body_values[(i, b)]));
    }
}

/// Any numbers at the operators `ops`, and at all others what `sem` accepts.
#[verifier::opaque]
pub open spec fn accepting_any_at(sem: Sem, ops: ISet<OpId>) -> Accepts {
    |op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor| ops.contains(op) || (sem.policy.rel)(op, ins, x)
}

/// It fits, whatever `ops` is, as long as none of them decides.
pub proof fn lemma_any_at_fits(t: SessionTrace, pe: SemanticsEnv, ops: ISet<OpId>)
    requires
        policy_env_ok(pe) && env_matches(pe, t.opened.sem) && join_right(
            t.opened.sem,
            t.opened.d,
            word_place(t.opened),
        ),
        forall|op: OpId| #[trigger]
            ops.contains(op) && t.opened.d.reference_graph.kinds.contains_key(op) ==> !(
            t.opened.d.reference_graph.kinds[op] is Discrete),
    ensures
        fits(t, accepting_any_at(t.opened.sem, ops)),
{
    reveal(exact_in_rel);
    reveal(accepting_any_at);
    assert(join_right(
        sem_with(t.opened.sem, accepting_any_at(t.opened.sem, ops)),
        t.opened.d,
        word_place(t.opened),
    )) by {
        reveal(join_right);
    }
    reveal(fits);
}

/// **Nothing about the numbers of an item at the operators `ops` is a miss by `accepting_any_at`.**
/// What is left to miss is the form: a value of another length than its node has, or places that
/// hold another number than the value. So a wrong sum or a wrong mask is no miss by it.
pub proof fn lemma_nothing_of_the_numbers_misses(
    sem: Sem,
    ops: ISet<OpId>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
)
    requires
        forall|b: int| 0 <= b < k.body.len() ==> ops.contains((#[trigger] k.body[b]).op),
        // The form.
        forall|b: int|
            0 <= b < k.body.len() ==> #[trigger] ev.body_values.contains_key((i, b)) && body_len(
                entry(ev),
                ev.args,
                k,
                i,
                b,
            ) == Some(ev.body_values[(i, b)].len() as int),
        item_inputs(sem.codecs, entry(ev), ev.args, k, i) matches Some(ins) ==> forall|o: int|
            0 <= o < k.outputs.len() ==> output_stored(
                sem.codecs,
                exit(ev),
                ev.args,
                #[trigger] k.outputs[o],
                i,
                operand_vals(k, ev, ins, i, k.outputs[o].source),
            ),
    ensures
        !item_missed(sem_with(sem, accepting_any_at(sem, ops)), k, ev, i),
{
    let sem2 = sem_with(sem, accepting_any_at(sem, ops));
    reveal(accepting_any_at);
    if !item_faulted(sem2.codecs, k, ev, i) {
        let ins = item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0;
        assert forall|b: int| 0 <= b < k.body.len() implies (sem2.policy.rel)(
            k.body[b].op,
            body_ins(k, ev, ins, i, b),
            #[trigger] ev.body_values[(i, b)],
        ) by {
            assert(ops.contains(k.body[b].op));
        }
        assert(item_ok(sem2, k, ev, i));
    }
}

/// Control: **a relation that refuses an exact result does not fit.** The laws by which the plan
/// was rewritten speak of exact results, and the claim with it would call a right kernel wrong.
proof fn control_refuses_an_exact_result(
    t: SessionTrace,
    rel: Accepts,
    op: OpId,
    ins: Seq<Seq<Tensor>>,
    x: Tensor,
)
    requires
        (t.opened.sem.policy.exact)(op, ins) == Some(x) && !rel(op, ins, x),
    ensures
        !fits(t, rel),
{
    reveal(fits);
}

/// Control: **a relation that loosens a decision does not fit.** Where the served one refuses a
/// choice, such as experts that are no best ones, and there is no one exact choice, no other may
/// accept it.
proof fn control_loosens_a_decision(
    t: SessionTrace,
    rel: Accepts,
    op: OpId,
    ins: Seq<Seq<Tensor>>,
    x: Tensor,
)
    requires
        t.opened.d.reference_graph.kinds.contains_key(op)
            && t.opened.d.reference_graph.kinds[op] is Discrete && (t.opened.sem.policy.exact)(
            op,
            ins,
        ) is None,
        rel(op, ins, x) && !(t.opened.sem.policy.rel)(op, ins, x),
    ensures
        !fits(t, rel),
{
    reveal(fits);
}

} // verus!
