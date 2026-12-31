//! **Traces an uncovered output of a session to a tainted value that it depends on, and to the item
//! that gave that value** (`CheckedExecution::attribute_uncovered_output`). It is
//! `coral_theorems::serving::response::own_miss::lemma_uncovered_output_fault` for a session: the
//! premise `graph_fits` comes from verified startup (`lemma_graph_opened`), so a caller needs none
//! of the session's private invariants.
use super::super::checked_execution::CheckedExecution;
use super::super::released::*;
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::session_gate::claim_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::premises::lemma_graph_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::gate::Gate;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seal::rule_served;
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::response::cone::{cone, near, output_of};
use coral_theorems::serving::response::own_miss::FaultAttribution;
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::response::own_miss::{bad_item, lemma_uncovered_output_fault};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, optimized_graph, plan_unit};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{body_value_id, entry};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{
    clean_outputs, client_output_from_segments, giving_steps, graph_fits, segment_of,
};
use coral_spec::serving::session::Segment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{execution_assumptions, kernel_assumption, run_of};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{rule_run, request_id_of_attempt, runs_after};
use coral_spec::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::run_taint;
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// Traces an uncovered output of request `q`, in a run `w` that the trace can be, to a tainted
/// value that it depends on, and to the collected record, unit, item and body node that gave that
/// value. `graph_fits` comes from the session's verified startup.
proof fn lemma_session_uncovered_output_fault<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    g: Gate,
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    q: ReqId,
    segs: Seq<Segment>,
    y: Seq<TensorDataV>,
    i: nat,
) -> (r: FaultAttribution)
    requires
        claim_right(&g, s),
        startup_facts(s, checkpoint_of(s)),
        ({
            let t = s.trace(Gate::opened(&g).pins);
            let k = t.asked[q].rule.0 as int;
            let rule = t.opened.rules[k];
            let c = rule_run(t, w, k);
            &&& run_of(t, w)
            &&& execution_assumptions(t, w.r) && kernel_assumption(t, w.r)
            &&& t.asked.contains_key(q) && t.opened.rules.contains_key(k)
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
            let t = s.trace(Gate::opened(&g).pins);
            let k = t.asked[q].rule.0 as int;
            let rule = t.opened.rules[k];
            let c = rule_run(t, w, k);
            let j = segment_of(segs, i);
            let p = request_id_of_attempt(q, runs_after(t, q), segs[j].run);
            let steps = segs[j].steps;
            let out_val = output_of(rule.links, giving_steps(segs)[i as int]);
            let st = t.submitted_invocations[r.invocation];
            let k_contract = contract_of(t.opened.d, st.plan, r.unit);
            let bind = plan_unit(t.opened.d, st.plan, r.unit).binding;
            let ev = w.r.invocations[r.invocation].units[r.unit];
            &&& cone(optimized_graph(c.d), c.r.step_graph, out_val).contains(r.value)
            &&& run_taint(c.sem, c.d, c.r).contains(r.value)
            &&& near(c, rule.links, p, steps, i, r.value)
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
    let (pins, v, rule) = (
        Gate::opened(&g).pins,
        s.path.startup().served(),
        s.path.startup().step_rule(),
    );
    let t = s.trace(pins);
    s.lemma_trace_from(pins);
    reveal(claim_right);
    assert forall|k: int| #[trigger] t.opened.rules.contains_key(k) implies graph_fits(
        t.opened.d,
        t.opened.rules[k].links,
    ) by {
        reveal(startup_facts);
        reveal(trace_from);
        reveal(rule_served);
        lemma_graph_opened::<L::Ops, R>(v.d(), v.pe(), rule);
    }
    lemma_uncovered_output_fault(t, w, q, segs, y, i)
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// **Traces an uncovered output of this session to a tainted value that it depends on**: it
    /// returns that value, and the number of the collected record, the unit, the item and the exact
    /// body node of the contract that gave it. `graph_fits` comes from verified startup, so no
    /// private invariant of the session is asked for. No runtime effect.
    pub fn attribute_uncovered_output(
        &self,
        w: Ghost<Served>,
        q: Ghost<ReqId>,
        segs: Ghost<Seq<Segment>>,
        y: Ghost<Seq<TensorDataV>>,
        i: Ghost<nat>,
    ) -> (r: Ghost<FaultAttribution>)
        ensures
            ({
                let t = self.execution_state().trace(Gate::opened(&self.gate()).pins);
                let k = t.asked[q@].rule.0 as int;
                let rule = t.opened.rules[k];
                let c = rule_run(t, w@, k);
                let j = segment_of(segs@, i@);
                let p = request_id_of_attempt(q@, runs_after(t, q@), segs@[j].run);
                let steps = segs@[j].steps;
                let out_val = output_of(rule.links, giving_steps(segs@)[i@ as int]);
                let a = r@;
                let st = t.submitted_invocations[a.invocation];
                let k_contract = contract_of(t.opened.d, st.plan, a.unit);
                let bind = plan_unit(t.opened.d, st.plan, a.unit).binding;
                let ev = w@.r.invocations[a.invocation].units[a.unit];
                (run_of(t, w@) && execution_assumptions(t, w@.r) && kernel_assumption(t, w@.r)
                    && t.asked.contains_key(q@) && t.opened.rules.contains_key(k)
                    && client_output_from_segments(
                    c,
                    rule,
                    runs_after(t, q@),
                    q@,
                    t.client_outputs[q@],
                    segs@,
                    y@,
                ) && i@ < y@.len() && !clean_outputs(c, rule.links, giving_steps(segs@)).contains(
                    i@,
                )) ==> (cone(optimized_graph(c.d), c.r.step_graph, out_val).contains(a.value)
                    && run_taint(c.sem, c.d, c.r).contains(a.value) && near(
                    c,
                    rule.links,
                    p,
                    steps,
                    i@,
                    a.value,
                ) && 0 <= a.invocation <= t.upto && a.invocation < t.submitted_invocations.len()
                    && bad_item(t, w@, (a.invocation, a.unit, a.item), a.value) && 0 <= a.body
                    < k_contract.body.len() && body_value_id(
                    entry(ev),
                    st.args,
                    st.names,
                    bind,
                    a.item,
                    a.body,
                ) == Some(a.value) && st.steps.contains(a.value.step) && forall|k2: int|
                    0 <= k2 < t.submitted_invocations.len()
                        && #[trigger] t.submitted_invocations[k2].steps.contains(a.value.step)
                        ==> k2 == a.invocation)
            }),
    {
        self.claimed();
        let state = self.state_ref();
        startup_known(state);
        let ghost out: FaultAttribution = {
            let t = state.trace(Gate::opened(&self.gate()).pins);
            let k = t.asked[q@].rule.0 as int;
            let rule = t.opened.rules[k];
            let c = rule_run(t, w@, k);
            if run_of(t, w@) && execution_assumptions(t, w@.r) && kernel_assumption(t, w@.r)
                && t.asked.contains_key(q@) && t.opened.rules.contains_key(k)
                && client_output_from_segments(
                c,
                rule,
                runs_after(t, q@),
                q@,
                t.client_outputs[q@],
                segs@,
                y@,
            ) && i@ < y@.len() && !clean_outputs(c, rule.links, giving_steps(segs@)).contains(i@) {
                lemma_session_uncovered_output_fault(self.gate(), *state, w@, q@, segs@, y@, i@)
            } else {
                arbitrary()
            }
        };
        Ghost(out)
    }
}

} // verus!
