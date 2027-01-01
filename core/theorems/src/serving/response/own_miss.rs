//! **What takes an output out of `clean` is an item of a step that the output was computed from,
//! and of no other** (`lemma_bad_item_is_its_own`). The names of an invocation say whose value a
//! bad item is, and the names are the server's word: a server that calls its neighbour's missed
//! item a step of this client would excuse a wrong word. Three lines of the claim refuse it.
//! `computed_items_listed`: an item names a step that its invocation lists, and items with keys
//! that read no word of memory name listed steps one behind the other, from the one of item 0's key
//! on. `steps_in_graph`: no other invocation lists that step. The servers that they refuse one by
//! one are in `end_to_end/controls/item.rs` (two items swapped, an item of another invocation) and
//! `end_to_end/controls/step.rs` (a step in two invocations).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        reason = "ghost structs, read only by specs and proofs, erased by plain cargo"
    )
)]
#[cfg(verus_keep_ghost)]
use super::cone::{cone, lemma_clean_is_cone, lemma_near, lemma_valued, near, output_of, valued};
#[cfg(verus_keep_ghost)]
use crate::serving::segments::{RunChain, lemma_given_at, lemma_segment_at};
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::lemma_cut_parts;
#[cfg(verus_keep_ghost)]
use crate::execution::run::written::lemma_written_shape;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, optimized_graph, plan_unit, invocation_taint};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    body_value_id, entry, item_count, item_step, item_tainted, unit_taint,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::clean;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{operator_graph_shape_ok, step_graph_wf};
use coral_spec::model::graph::{StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::eval_affine;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{
    clean_outputs, client_output_from_segments, giving_steps, graph_fits, segment_of,
};
use coral_spec::serving::session::Segment;
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    calls_ok, execution_assumptions, executions_match_trace, kernel_assumption,
    computed_items_listed, run_of, invocations_sent_and_emissions_read_back, steps_in_graph,
    steps_read_loaded_weights, unit_items_listed,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    client_output_valid_in_trace, gave, given_before, fed_by_own_steps, inputs_whole, read_run,
    reads_own, rule_run, seen_read, word_place, request_id_of_attempt, runs_after, segment_ok,
    table_asked,
};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves};
use coral_spec::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::chain_of;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{run_taint, invocations_args_ok, evaluation_context_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::serve_holds::serve_holds;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::physical_safety::holds::physical_safety_holds;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::written;
#[cfg(verus_keep_ghost)]
use crate::serving::seen_rule::lemma_seen_taint;
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// Attribution of an uncovered output to one tainted dependency value and the collected item and
/// body node that produced it. This is a proof witness of a marked dependency, not a runtime
/// root-cause diagnosis.
pub ghost struct FaultAttribution {
    /// The tainted value in the output's dependency cone.
    pub value: ValueId,
    /// The collected plan invocation index (`0 <= record <= t.upto`).
    pub invocation: int,
    /// The plan unit index inside `record`.
    pub unit: int,
    /// The tainted item index inside `unit`.
    pub item: int,
    /// The contract body node index inside `unit` whose bound value is `value`.
    pub body: int,
}

/// Item `at.2` of unit `at.1` of invocation `at.0` faulted or missed, and `id` is one of its
/// values. Note: `bad_item` identifies the step (`id.step`), not the graph node (`id.node`); use
/// `body_value_id` with `body` to pin the exact node.
#[verifier::opaque]
pub open spec fn bad_item(t: SessionTrace, w: Served, at: (int, int, int), id: ValueId) -> bool {
    let (d, s) = (t.opened.d, t.submitted_invocations[at.0]);
    let (k, b, ev) = (
        contract_of(d, s.plan, at.1),
        plan_unit(d, s.plan, at.1).binding,
        w.r.invocations[at.0].units[at.1],
    );
    &&& 0 <= at.0 < t.submitted_invocations.len() && 0 <= at.1 < d.plans[s.plan as int].units.len()
        && 0 <= at.2 < item_count(entry(ev), s.args, k)
    &&& item_tainted(t.opened.sem, k, ev, at.2) && item_step(entry(ev), s.args, s.names, b, at.2)
        == Some(id.step)
}

/// No other invocation lists a step that invocation `k` lists.
proof fn lemma_one_invocation(t: SessionTrace, k: int, s: StepId)
    requires
        steps_in_graph(t),
        0 <= k < t.submitted_invocations.len() && t.submitted_invocations[k].steps.contains(s),
    ensures
        forall|k2: int|
            0 <= k2 < t.submitted_invocations.len()
                && #[trigger] t.submitted_invocations[k2].steps.contains(s) ==> k2 == k,
{
    reveal(steps_in_graph);
}

/// **A value tainted in the collected run comes from a tainted item and exact body node of a
/// collected invocation**, in the one invocation that lists the step. `k <= t.upto`: the invocation
/// is one of those that were read; `b` is the body node.
pub proof fn lemma_tainted_value_origin(t: SessionTrace, w: Served, id: ValueId) -> (origin: (
    (int, int, int),
    int,
))
    requires
        release_claim(t) && run_of(t, w),
        run_taint(w.sem, w.d, read_run(t, w).r).contains(id),
    ensures
        ({
            let (at, b) = origin;
            let (k, u, a) = at;
            let d = t.opened.d;
            let st = t.submitted_invocations[k];
            let c = contract_of(d, st.plan, u);
            let bind = plan_unit(d, st.plan, u).binding;
            let ev = w.r.invocations[k].units[u];
            &&& 0 <= k <= t.upto && k < t.submitted_invocations.len()
            &&& bad_item(t, w, at, id)
            &&& 0 <= b < c.body.len()
            &&& body_value_id(entry(ev), st.args, st.names, bind, a, b) == Some(id)
            &&& st.steps.contains(id.step)
            &&& forall|k2: int|
                0 <= k2 < t.submitted_invocations.len()
                    && #[trigger] t.submitted_invocations[k2].steps.contains(id.step) ==> k2 == k
            &&& bind.item_index.words.len() == 0 ==> (eval_affine(
                entry(ev),
                st.args,
                seq![0int],
                bind.item_index,
            ) matches Some(x) && 0 <= x + a < st.steps.len() && st.steps[x + a] == id.step)
            &&& match eval_affine(entry(ev), st.args, seq![a], bind.item_index) {
                Some(x) => 0 <= x < st.steps.len() && st.steps[x] == id.step,
                None => true,
            }
        }),
{
    let (d, sem, r) = (t.opened.d, t.opened.sem, read_run(t, w).r);
    assert(computed_items_listed(t) && steps_in_graph(t)) by {
        reveal(release_claim);
    }
    assert(w.sem == sem && w.d == d && executions_match_trace(t, w.r)) by {
        reveal(run_of);
    }
    reveal(executions_match_trace);
    let bodies = choose|b: coral_spec::execution::run::written::BodyValues|
        w.r.invocations == #[trigger] written(d, t.submitted_invocations, w.r.trace, b);
    lemma_written_shape(d, t.submitted_invocations, w.r.trace, bodies);
    // The last invocation that was read is one of the trace's: else the cut run would end in
    // invocations that nobody submitted.
    assert(t.upto < t.submitted_invocations.len()) by {
        reveal(release_claim);
        reveal(steps_read_loaded_weights);
    }
    lemma_cut_parts(w.r, t.upto);
    reveal(run_taint);
    let k = choose|k: int|
        0 <= k < r.invocations.len() && #[trigger] invocation_taint(
            sem,
            d,
            r.invocations[k],
        ).contains(id);
    let st = w.r.invocations[k];
    assert(w.r.invocations.len() == t.submitted_invocations.len());
    assert(r.invocations[k] == st && k <= t.upto && k < t.submitted_invocations.len());
    reveal(invocation_taint);
    let u = choose|u: int|
        0 <= u < st.units.len() && #[trigger] unit_taint(
            sem,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.units[u],
            st.names,
        ).contains(id);
    let (c, bind, ev) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding, st.units[u]);
    assert(ev.args == st.args && st.units.len() == d.plans[st.plan as int].units.len());
    reveal(unit_taint);
    let ib = choose|ib: (int, int)|
        {
            let bad = item_tainted(sem, c, ev, ib.0);
            0 <= ib.0 < item_count(entry(ev), ev.args, c) && 0 <= ib.1 < c.body.len() && bad
                && #[trigger] body_value_id(entry(ev), ev.args, st.names, bind, ib.0, ib.1) == Some(
                id,
            )
        };
    let at = (k, u, ib.0);
    assert(unit_items_listed(d, t.submitted_invocations[k], u, entry(ev))) by {
        reveal(computed_items_listed);
    }
    reveal(unit_items_listed);
    reveal(bad_item);
    assert(item_step(entry(ev), st.args, st.names, bind, ib.0) == Some(id.step));
    assert(t.submitted_invocations[at.0].steps.contains(id.step));
    lemma_one_invocation(t, k, id.step);
    (at, ib.1)
}

/// **A value that is not clean on its own account is one of a bad item that computed its own
/// step**: in the one invocation that lists the step, and, where the key of the item reads no word
/// of memory, as many places behind the unit's first item as the item says; and a picked item is
/// the item that its word of memory names: one that points past the invocation's items is nobody's.
pub proof fn lemma_bad_item_is_its_own(t: SessionTrace, w: Served, id: ValueId) -> (at: (
    int,
    int,
    int,
))
    requires
        release_claim(t) && run_of(t, w),
        run_taint(w.sem, w.d, read_run(t, w).r).contains(id),
    ensures
        bad_item(t, w, at, id),
        t.submitted_invocations[at.0].steps.contains(id.step),
        forall|k: int|
            0 <= k < t.submitted_invocations.len()
                && #[trigger] t.submitted_invocations[k].steps.contains(id.step) ==> k == at.0,
        plan_unit(
            t.opened.d,
            t.submitted_invocations[at.0].plan,
            at.1,
        ).binding.item_index.words.len() == 0 ==> (eval_affine(
            entry(w.r.invocations[at.0].units[at.1]),
            t.submitted_invocations[at.0].args,
            seq![0int],
            plan_unit(t.opened.d, t.submitted_invocations[at.0].plan, at.1).binding.item_index,
        ) matches Some(x) && 0 <= x + at.2 < t.submitted_invocations[at.0].steps.len()
            && t.submitted_invocations[at.0].steps[x + at.2] == id.step),
        forall|x: int| #[trigger]
            eval_affine(
                entry(w.r.invocations[at.0].units[at.1]),
                t.submitted_invocations[at.0].args,
                seq![at.2],
                plan_unit(t.opened.d, t.submitted_invocations[at.0].plan, at.1).binding.item_index,
            ) == Some(x) ==> 0 <= x < t.submitted_invocations[at.0].steps.len()
                && t.submitted_invocations[at.0].steps[x] == id.step,
{
    let (at, _b) = lemma_tainted_value_origin(t, w, id);
    at
}

/// **Every uncovered output has a tainted dependency value near its segment, produced by a tainted
/// item and exact body node of a collected invocation.**
///
/// Requires the full-run execution and kernel assumptions (`execution_assumptions(t, w.r)` and
/// `kernel_assumption(t, w.r)`). If those full-run trust premises fail, no valuation or containment
/// claim is made.
pub proof fn lemma_uncovered_output_fault(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
    i: nat,
) -> (r: FaultAttribution)
    requires
        release_claim(t) && run_of(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
        t.asked.contains_key(q) && t.opened.rules.contains_key(t.asked[q].rule.0 as int),
        graph_fits(t.opened.d, t.opened.rules[t.asked[q].rule.0 as int].links),
        ({
            let rule_idx = t.asked[q].rule.0 as int;
            let rule = t.opened.rules[rule_idx];
            let c = rule_run(t, w, rule_idx);
            &&& client_output_from_segments(
                c,
                rule,
                runs_after(t, q),
                q,
                t.client_outputs[q],
                segs,
                y,
            )
            &&& i < y.len()
            &&& !clean_outputs(c, rule.links, giving_steps(segs)).contains(i)
        }),
    ensures
        ({
            let rule_idx = t.asked[q].rule.0 as int;
            let rule = t.opened.rules[rule_idx];
            let c = rule_run(t, w, rule_idx);
            let j = segment_of(segs, i);
            let p = request_id_of_attempt(q, runs_after(t, q), segs[j].run);
            let s = segs[j].steps;
            let out_val = output_of(rule.links, giving_steps(segs)[i as int]);
            let st = t.submitted_invocations[r.invocation];
            let k_contract = contract_of(t.opened.d, st.plan, r.unit);
            let bind = plan_unit(t.opened.d, st.plan, r.unit).binding;
            let ev = w.r.invocations[r.invocation].units[r.unit];
            &&& cone(optimized_graph(c.d), c.r.step_graph, out_val).contains(r.value)
            &&& run_taint(c.sem, c.d, c.r).contains(r.value)
            &&& near(c, rule.links, p, s, i, r.value)
            &&& 0 <= r.invocation <= t.upto && r.invocation < t.submitted_invocations.len()
            &&& bad_item(t, w, (r.invocation, r.unit, r.item), r.value)
            &&& 0 <= r.body < k_contract.body.len()
            &&& body_value_id(entry(ev), st.args, st.names, bind, r.item, r.body) == Some(r.value)
            &&& st.steps.contains(r.value.step)
            &&& forall|k2: int|
                0 <= k2 < t.submitted_invocations.len()
                    && #[trigger] t.submitted_invocations[k2].steps.contains(r.value.step) ==> k2
                    == r.invocation
        }),
{
    let rule_idx = t.asked[q].rule.0 as int;
    let rule = t.opened.rules[rule_idx];
    let c = rule_run(t, w, rule_idx);
    let again = runs_after(t, q);
    let out_val = output_of(rule.links, giving_steps(segs)[i as int]);

    // Step 1: Reveal `client_output_from_segments`, locate the emission via `lemma_given_at`,
    // and obtain the run valuation via `run_serves` -> `lemma_valued`.
    reveal(client_output_from_segments);
    let _p_given = lemma_given_at(c, rule, q, again, segs, y, i);
    reveal(gave);
    let emit_idx = choose|e: int|
        0 <= e < c.r.emitted.len() && (#[trigger] c.r.emitted[e]).value == out_val
            && TensorDataV::meaning(y[i as int], c.sem.codecs) == Some(c.r.emitted[e].out);
    assert(c.sem == t.opened.sem && c.d == t.opened.d && c.r == seen_read(t, w).r) by {
        reveal(run_of);
    }
    lemma_seen_taint(c.sem, c.d, read_run(t, w).r, word_place(t.opened));
    assert(serve_holds(c.sem, c.d, c.r)) by {
        reveal(release_claim);
        reveal(run_serves);
    }
    let env = lemma_valued(c.sem, c.d, c.r);
    reveal(valued);
    assert(env.contains_key(out_val)) by {
        assert(c.r.emitted[emit_idx].value == out_val);
    }

    // Step 2: Derive `operator_graph_shape_ok` and `padding.pad is None` from `graph_fits`, then
    // contrapose `lemma_clean_is_cone` at `out_val` to extract a tainted dependency value `v`.
    let world = evaluation_context_of(c.sem, c.d, c.r);
    let taint = run_taint(c.sem, c.d, c.r);
    assert(operator_graph_shape_ok(world.operator_graph)
        && world.operator_graph.padding.pad is None);
    lemma_clean_is_cone(world, taint, env, taint, out_val);
    assert(!clean(world, taint, out_val)) by {
        reveal(clean_outputs);
    }
    let v = choose|v: ValueId| #[trigger]
        cone(optimized_graph(c.d), c.r.step_graph, out_val).contains(v) && taint.contains(v);

    // Step 3: Locate the giving segment via `lemma_segment_at` and apply `lemma_near` on its
    // `RunChain`.
    let j = lemma_segment_at(c, rule, q, again, segs, y, i);
    let p = request_id_of_attempt(q, again, segs[j].run);
    let s = segs[j].steps;
    let outs = y.take(s.len() as int);
    let from = given_before(segs, j);
    reveal(segment_ok);
    let run = RunChain { q: p, steps: s, outs, from };
    lemma_near(c, rule, run, i, v);

    // Step 4: Attribute `v` to a collected invocation (`k <= t.upto`), unit, tainted item, and
    // exact body node.
    let ((k, u, a), b) = lemma_tainted_value_origin(t, w, v);
    FaultAttribution { value: v, invocation: k, unit: u, item: a, body: b }
}

// ---------------------------------------------------------------- Distinguishing proof tests
/// Grouped test input naming one client output index and its segment witness.
ghost struct ClientOutputTarget {
    q: ReqId,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
    i: nat,
}

/// Test 1 (resumed request): in a resumed segment (`j > 0`, `from = given_before(segs, j) > 0`),
/// a tainted value `v` on a recomputed step `segs[j].steps[r]` before `from` (`0 <= r < from <= i`)
/// still lies in `near` for output `i` and forces output `i` out of `clean_outputs` when in its
/// cone.
proof fn test_resumed_request_recomputed_dependency(
    t: SessionTrace,
    w: Served,
    target: ClientOutputTarget,
    r: int,
    v: ValueId,
)
    requires
        release_claim(t) && run_of(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
        t.asked.contains_key(target.q) && t.opened.rules.contains_key(
            t.asked[target.q].rule.0 as int,
        ),
        graph_fits(t.opened.d, t.opened.rules[t.asked[target.q].rule.0 as int].links),
        ({
            let (q, segs, y, i) = (target.q, target.segs, target.y, target.i);
            let rule_idx = t.asked[q].rule.0 as int;
            let rule = t.opened.rules[rule_idx];
            let c = rule_run(t, w, rule_idx);
            let j = segment_of(segs, i);
            &&& client_output_from_segments(
                c,
                rule,
                runs_after(t, q),
                q,
                t.client_outputs[q],
                segs,
                y,
            )
            &&& i < y.len()
            &&& j > 0
            &&& 0 <= r < given_before(segs, j)
            &&& v.step == segs[j].steps[r]
            &&& cone(
                optimized_graph(c.d),
                c.r.step_graph,
                output_of(rule.links, giving_steps(segs)[i as int]),
            ).contains(v)
            &&& run_taint(c.sem, c.d, c.r).contains(v)
        }),
    ensures
        ({
            let (q, segs, i) = (target.q, target.segs, target.i);
            let rule_idx = t.asked[q].rule.0 as int;
            let rule = t.opened.rules[rule_idx];
            let c = rule_run(t, w, rule_idx);
            let j = segment_of(segs, i);
            let p = request_id_of_attempt(q, runs_after(t, q), segs[j].run);
            &&& near(c, rule.links, p, segs[j].steps, i, v)
            &&& !clean_outputs(c, rule.links, giving_steps(segs)).contains(i)
        }),
{
    let (q, segs, y, i) = (target.q, target.segs, target.y, target.i);
    let rule_idx = t.asked[q].rule.0 as int;
    let rule = t.opened.rules[rule_idx];
    let c = rule_run(t, w, rule_idx);
    let again = runs_after(t, q);
    let out_val = output_of(rule.links, giving_steps(segs)[i as int]);
    reveal(client_output_from_segments);
    let j = lemma_segment_at(c, rule, q, again, segs, y, i);
    let p = request_id_of_attempt(q, again, segs[j].run);
    assert(near(c, rule.links, p, segs[j].steps, i, v)) by {
        reveal(near);
        assert(0 <= r <= i && r < segs[j].steps.len() && segs[j].steps[r] == v.step);
    }
    let _p_given = lemma_given_at(c, rule, q, again, segs, y, i);
    reveal(gave);
    let emit_idx = choose|e: int|
        0 <= e < c.r.emitted.len() && (#[trigger] c.r.emitted[e]).value == out_val
            && TensorDataV::meaning(y[i as int], c.sem.codecs) == Some(c.r.emitted[e].out);
    assert(c.sem == t.opened.sem && c.d == t.opened.d && c.r == seen_read(t, w).r) by {
        reveal(run_of);
    }
    lemma_seen_taint(c.sem, c.d, read_run(t, w).r, word_place(t.opened));
    assert(serve_holds(c.sem, c.d, c.r)) by {
        reveal(release_claim);
        reveal(run_serves);
    }
    let env = lemma_valued(c.sem, c.d, c.r);
    reveal(valued);
    assert(env.contains_key(out_val)) by {
        assert(c.r.emitted[emit_idx].value == out_val);
    }
    let world = evaluation_context_of(c.sem, c.d, c.r);
    let taint = run_taint(c.sem, c.d, c.r);
    lemma_clean_is_cone(world, taint, env, taint, out_val);
    reveal(clean_outputs);
}

/// Test 2 (different operation on the same step): `bad_item` identifies only the step, so two
/// distinct operations (nodes) `v1, v2` on the same step both satisfy `bad_item`, whereas
/// `body_value_id` with the preserved body index `b` uniquely pins `v1` and excludes `v2`.
proof fn test_different_operation_same_step(
    t: SessionTrace,
    w: Served,
    at: (int, int, int),
    b: int,
    v1: ValueId,
    v2: ValueId,
)
    requires
        bad_item(t, w, at, v1),
        v1.step == v2.step && v1.node != v2.node,
        ({
            let st = t.submitted_invocations[at.0];
            let bind = plan_unit(t.opened.d, st.plan, at.1).binding;
            let ev = w.r.invocations[at.0].units[at.1];
            body_value_id(entry(ev), st.args, st.names, bind, at.2, b) == Some(v1)
        }),
    ensures
        bad_item(t, w, at, v2),
        ({
            let st = t.submitted_invocations[at.0];
            let bind = plan_unit(t.opened.d, st.plan, at.1).binding;
            let ev = w.r.invocations[at.0].units[at.1];
            body_value_id(entry(ev), st.args, st.names, bind, at.2, b) != Some(v2)
        }),
{
    reveal(bad_item);
}

/// Test 3 (unrelated fault): a fault `bad_v` in `run_taint` that lies outside the output's
/// dependency cone leaves the output in `clean_outputs` when the cone itself is untainted.
proof fn test_unrelated_fault_keeps_output_clean(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
    i: nat,
    bad_v: ValueId,
)
    requires
        release_claim(t) && run_of(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
        t.asked.contains_key(q) && t.opened.rules.contains_key(t.asked[q].rule.0 as int),
        graph_fits(t.opened.d, t.opened.rules[t.asked[q].rule.0 as int].links),
        ({
            let rule_idx = t.asked[q].rule.0 as int;
            let rule = t.opened.rules[rule_idx];
            let c = rule_run(t, w, rule_idx);
            let out_val = output_of(rule.links, giving_steps(segs)[i as int]);
            &&& client_output_from_segments(
                c,
                rule,
                runs_after(t, q),
                q,
                t.client_outputs[q],
                segs,
                y,
            )
            &&& i < y.len()
            &&& run_taint(c.sem, c.d, c.r).contains(bad_v)
            &&& !cone(optimized_graph(c.d), c.r.step_graph, out_val).contains(bad_v)
            &&& forall|u: ValueId| #[trigger]
                cone(optimized_graph(c.d), c.r.step_graph, out_val).contains(u) ==> !run_taint(
                    c.sem,
                    c.d,
                    c.r,
                ).contains(u)
        }),
    ensures
        ({
            let rule_idx = t.asked[q].rule.0 as int;
            let rule = t.opened.rules[rule_idx];
            let c = rule_run(t, w, rule_idx);
            clean_outputs(c, rule.links, giving_steps(segs)).contains(i)
        }),
{
    let rule_idx = t.asked[q].rule.0 as int;
    let rule = t.opened.rules[rule_idx];
    let c = rule_run(t, w, rule_idx);
    let again = runs_after(t, q);
    let out_val = output_of(rule.links, giving_steps(segs)[i as int]);
    reveal(client_output_from_segments);
    let _p_given = lemma_given_at(c, rule, q, again, segs, y, i);
    reveal(gave);
    let emit_idx = choose|e: int|
        0 <= e < c.r.emitted.len() && (#[trigger] c.r.emitted[e]).value == out_val
            && TensorDataV::meaning(y[i as int], c.sem.codecs) == Some(c.r.emitted[e].out);
    assert(c.sem == t.opened.sem && c.d == t.opened.d && c.r == seen_read(t, w).r) by {
        reveal(run_of);
    }
    lemma_seen_taint(c.sem, c.d, read_run(t, w).r, word_place(t.opened));
    assert(serve_holds(c.sem, c.d, c.r)) by {
        reveal(release_claim);
        reveal(run_serves);
    }
    let env = lemma_valued(c.sem, c.d, c.r);
    reveal(valued);
    assert(env.contains_key(out_val)) by {
        assert(c.r.emitted[emit_idx].value == out_val);
    }
    let world = evaluation_context_of(c.sem, c.d, c.r);
    let taint = run_taint(c.sem, c.d, c.r);
    lemma_clean_is_cone(world, taint, env, taint, out_val);
    reveal(clean_outputs);
}

/// Test 4 (affected common input-chain step): a tainted value `v` on a common input-chain step
/// `v.step` that lies in both requests' dependency cones uncovers both outputs and is `near` both
/// segments via `chain_of`.
proof fn test_affected_common_step_uncovers_both_requests(
    t: SessionTrace,
    w: Served,
    first: ClientOutputTarget,
    second: ClientOutputTarget,
    v: ValueId,
)
    requires
        release_claim(t) && run_of(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
        t.asked.contains_key(first.q) && t.asked.contains_key(second.q),
        t.asked[first.q].rule == t.asked[second.q].rule,
        t.opened.rules.contains_key(t.asked[first.q].rule.0 as int),
        graph_fits(t.opened.d, t.opened.rules[t.asked[first.q].rule.0 as int].links),
        ({
            let (q1, segs1, y1, i1) = (first.q, first.segs, first.y, first.i);
            let (q2, segs2, y2, i2) = (second.q, second.segs, second.y, second.i);
            let rule_idx = t.asked[q1].rule.0 as int;
            let rule = t.opened.rules[rule_idx];
            let c = rule_run(t, w, rule_idx);
            let p1 = request_id_of_attempt(q1, runs_after(t, q1), segs1[segment_of(segs1, i1)].run);
            let p2 = request_id_of_attempt(q2, runs_after(t, q2), segs2[segment_of(segs2, i2)].run);
            &&& client_output_from_segments(
                c,
                rule,
                runs_after(t, q1),
                q1,
                t.client_outputs[q1],
                segs1,
                y1,
            )
            &&& client_output_from_segments(
                c,
                rule,
                runs_after(t, q2),
                q2,
                t.client_outputs[q2],
                segs2,
                y2,
            )
            &&& i1 < y1.len() && i2 < y2.len()
            &&& chain_of(c.r, rule.links, c.m[p1]).contains(v.step)
            &&& chain_of(c.r, rule.links, c.m[p2]).contains(v.step)
            &&& cone(
                optimized_graph(c.d),
                c.r.step_graph,
                output_of(rule.links, giving_steps(segs1)[i1 as int]),
            ).contains(v)
            &&& cone(
                optimized_graph(c.d),
                c.r.step_graph,
                output_of(rule.links, giving_steps(segs2)[i2 as int]),
            ).contains(v)
            &&& run_taint(c.sem, c.d, c.r).contains(v)
        }),
    ensures
        ({
            let (q1, segs1, i1) = (first.q, first.segs, first.i);
            let (q2, segs2, i2) = (second.q, second.segs, second.i);
            let rule_idx = t.asked[q1].rule.0 as int;
            let rule = t.opened.rules[rule_idx];
            let c = rule_run(t, w, rule_idx);
            let j1 = segment_of(segs1, i1);
            let j2 = segment_of(segs2, i2);
            let p1 = request_id_of_attempt(q1, runs_after(t, q1), segs1[j1].run);
            let p2 = request_id_of_attempt(q2, runs_after(t, q2), segs2[j2].run);
            &&& near(c, rule.links, p1, segs1[j1].steps, i1, v)
            &&& near(c, rule.links, p2, segs2[j2].steps, i2, v)
            &&& !clean_outputs(c, rule.links, giving_steps(segs1)).contains(i1)
            &&& !clean_outputs(c, rule.links, giving_steps(segs2)).contains(i2)
        }),
{
    let (q1, segs1, y1, i1) = (first.q, first.segs, first.y, first.i);
    let (q2, segs2, y2, i2) = (second.q, second.segs, second.y, second.i);
    let rule_idx = t.asked[q1].rule.0 as int;
    let rule = t.opened.rules[rule_idx];
    let c = rule_run(t, w, rule_idx);
    let out1 = output_of(rule.links, giving_steps(segs1)[i1 as int]);
    let out2 = output_of(rule.links, giving_steps(segs2)[i2 as int]);
    reveal(client_output_from_segments);
    let j1 = lemma_segment_at(c, rule, q1, runs_after(t, q1), segs1, y1, i1);
    let j2 = lemma_segment_at(c, rule, q2, runs_after(t, q2), segs2, y2, i2);
    let p1 = request_id_of_attempt(q1, runs_after(t, q1), segs1[j1].run);
    let p2 = request_id_of_attempt(q2, runs_after(t, q2), segs2[j2].run);
    assert(near(c, rule.links, p1, segs1[j1].steps, i1, v)) by {
        reveal(near);
    }
    assert(near(c, rule.links, p2, segs2[j2].steps, i2, v)) by {
        reveal(near);
    }
    let _g1 = lemma_given_at(c, rule, q1, runs_after(t, q1), segs1, y1, i1);
    let _g2 = lemma_given_at(c, rule, q2, runs_after(t, q2), segs2, y2, i2);
    reveal(gave);
    let e1 = choose|e: int|
        0 <= e < c.r.emitted.len() && (#[trigger] c.r.emitted[e]).value == out1
            && TensorDataV::meaning(y1[i1 as int], c.sem.codecs) == Some(c.r.emitted[e].out);
    let e2 = choose|e: int|
        0 <= e < c.r.emitted.len() && (#[trigger] c.r.emitted[e]).value == out2
            && TensorDataV::meaning(y2[i2 as int], c.sem.codecs) == Some(c.r.emitted[e].out);
    assert(c.sem == t.opened.sem && c.d == t.opened.d && c.r == seen_read(t, w).r) by {
        reveal(run_of);
    }
    lemma_seen_taint(c.sem, c.d, read_run(t, w).r, word_place(t.opened));
    assert(serve_holds(c.sem, c.d, c.r)) by {
        reveal(release_claim);
        reveal(run_serves);
    }
    let env = lemma_valued(c.sem, c.d, c.r);
    reveal(valued);
    assert(env.contains_key(out1) && env.contains_key(out2)) by {
        assert(c.r.emitted[e1].value == out1 && c.r.emitted[e2].value == out2);
    }
    let world = evaluation_context_of(c.sem, c.d, c.r);
    let taint = run_taint(c.sem, c.d, c.r);
    lemma_clean_is_cone(world, taint, env, taint, out1);
    lemma_clean_is_cone(world, taint, env, taint, out2);
    reveal(clean_outputs);
}

/// Trust-premise boundary: if the full-run execution or kernel trust premise fails,
/// `run_serves(t, w)` can still hold alongside
/// `!serve_holds(t.opened.sem, t.opened.d, read_run(t, w).r)`, so no valuation or containment claim
/// is made without those full-run trust premises.
proof fn test_no_containment_without_trust_premise(t: SessionTrace, w: Served)
    requires
        !(execution_assumptions(t, w.r) && kernel_assumption(t, w.r)),
        !serve_holds(t.opened.sem, t.opened.d, read_run(t, w).r),
        execution_assumptions(t, w.r) ==> physical_safety_holds(t.opened.d, read_run(t, w).r),
        forall|k: int| t.opened.rules.contains_key(k) ==> #[trigger] reads_own(t, w, k),
        fed_by_own_steps(t, w),
        forall|q: ReqId| #[trigger]
            t.client_outputs.contains_key(q) ==> client_output_valid_in_trace(t, w, q),
        forall|k: int| t.opened.rules.contains_key(k) ==> #[trigger] inputs_whole(t, w, k),
        table_asked(t, read_run(t, w).m),
        calls_ok(t.opened.d, w.r),
        step_graph_wf(read_run(t, w).r.step_graph),
        invocations_sent_and_emissions_read_back(t.opened.d, w.r, t.world.ran, t.upto),
        invocations_args_ok(t.opened.d, w.r),
    ensures
        run_serves(t, w) && !serve_holds(t.opened.sem, t.opened.d, read_run(t, w).r),
{
    reveal(run_serves);
}

} // verus!
