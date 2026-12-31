//! A client of Coral's plan verifier: it takes the plan of any planner, asks, and states what a yes
//! gives. It knows no planner.
#![forbid(unsafe_code)]
#![allow(
    clippy::result_large_err,
    reason = "a refusal carries what a user reads"
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

use coral_decode_rules::token::sample_one::SampleOne;
use coral_format_tensor::numeric::{F32, I32, I64, U32};
use coral_op_dense::copy::Lookup;
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::leaf::{ClientWord, Weight};
use coral_op_dense::linear::{Add, Matmul};
use coral_op_dense::sample::Sample;
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::PlanData;
use coral_plan_ir::model::ModelData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::model::model_matches;
use coral_plan_ir::plugin::Plugins;
use coral_plan_ir::refusal::Refusal;
use coral_graph_ir::{list, operators};
use coral_plan_dataflow::served_library::ServedLibrary;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::output_fact::output_fact_ok;
use coral_plan_verifier::output_fact::{output_fact, OutputFact};
use coral_plan_verifier::verify::verify_plan;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lemma_plan_rule_facts, verified};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::{
    lemma_compose, lemma_seal_split, pads_present, invocation_env, invocation_fresh, invocation_has,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::lemma_rewrites_keep_reference;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::miss::{explains_named, Marks};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    entry_holds, exit_holds, optimized_graph, invocation_args_ok, invocation_exit,
    invocation_framed, invocation_names_ok, invocation_shape_ok, Deployment, SemanticsEnv,
    PlanInvocation,
};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::rewrites_keep_reference;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{sem_of, Env, EvaluationContext};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{step_graph_wf, GraphNodeId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{holds, MemAssert};
use vstd::prelude::*;

operators! {
    /// The operators of the models here. No model has the last: Coral's rule of one token a step
    /// asks that the list holds it.
    pub type Operators = [ClientWord, Weight, Lookup, Matmul, Add, Sample, FeedToken];
    /// Where the list holds each.
    pub struct Held;
}

/// What the plans are checked with: operators, no law of rewrites, number formats, and the rule of
/// one token a step.
pub type Library =
    Plugins<Operators, (), list![F32, I32, I64, U32], list![SampleOne<Operators, Held>]>;

verus! {

/// Why a plan is not taken.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum PlanCheckRefusal {
    /// Coral's plan verifier refused it.
    Plan(Refusal),
    /// It is sound, and the plan asked for does not hand the value to the host: it is empty, or
    /// computes something else.
    NoValue,
}

/// **What is asked of a run** `st` of one of `d`'s plans before anything is said of it. Its
/// arguments fit the plan's frame and its names the graph; each unit kept to the bytes of its
/// contract and copied exactly (`invocation_framed`); `before` explains the values computed
/// earlier; and what the plan finds at its start is what `before` says (`entry_holds`). `marks`
/// lists the values that faulted or missed.
#[verifier::opaque]
pub open spec fn ran(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    marks: Marks,
    before: Env,
) -> bool {
    &&& w.operator_graph == optimized_graph(d) && step_graph_wf(w.step_graph)
    &&& invocation_shape_ok(d, st) && invocation_args_ok(d, st) && invocation_names_ok(w, d, st)
    &&& invocation_framed(sem_of(w), d, st) && invocation_has(sem_of(w), d, st, marks)
    &&& explains_named(w, marks, before) && invocation_fresh(d, st, before) && pads_present(
        w,
        before,
    )
    &&& entry_holds(w.codecs, d, st, before)
}

/// **What such a run gives**: one valuation, `before` and the values of this run, explains every
/// value by the graph, but for those that `marks` names; and by it the host has the value of `node`
/// where exit fact `f` says, in the memory that the run ends in.
#[verifier::opaque]
pub open spec fn gave(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    marks: Marks,
    before: Env,
    node: GraphNodeId,
    f: OutputFact,
) -> bool {
    let after = invocation_env(w, d, st, before);
    let fact = d.plans[st.plan as int].exit[f.exit as int];
    &&& before.submap_of(after) && explains_named(w, marks, after)
    &&& (fact matches MemAssert::Stores { target, .. } && target.node == node)
    &&& holds(w.codecs, invocation_exit(st), st.args, st.names, fact, after)
}

/// **Plan `q` of `d` has units, hands the value of `node` to the host by exit fact `f`, and every
/// run of it gives that value as the graph explains it** (`gave`), whatever the order of its units
/// and wherever its values lie. The last part is an implication: it says nothing of a run that
/// `ran` does not hold of. An empty plan does not meet this.
#[verifier::opaque]
pub open spec fn gives(
    d: Deployment,
    pe: SemanticsEnv,
    q: nat,
    node: GraphNodeId,
    f: OutputFact,
) -> bool {
    &&& q < d.plans.len() && d.plans[q as int].units.len() > 0 && output_fact_ok(d, q, node, f)
    &&& forall|w: EvaluationContext, st: PlanInvocation, marks: Marks, before: Env|
        w.policy == pe.policy && st.plan == q && #[trigger] ran(w, d, st, marks, before) ==> gave(
            w,
            d,
            st,
            marks,
            before,
            node,
            f,
        )
}

/// **Whether `plan`, by whatever planner, is a plan of `model` whose plan `q` gives the value of
/// `node`.** After a yes the plan's graph is the model's, its rewrites keep the model's values, and
/// each run of plan `q` hands over the value that the graph explains. The same is said of every
/// plan, so two schedules of one model need no second proof.
pub fn check<L: ServedLibrary>(model: &ModelData, plan: &DeploymentData, q: usize, node: u64) -> (r:
    Result<OutputFact, PlanCheckRefusal>)
    ensures
        r matches Ok(f) ==> model_matches(*model, *plan) && rewrites_keep_reference(
            L::env(*plan).policy,
            plan.den().reference_graph,
            plan.den().cert,
        ) && gives(
            plan.den(),
            L::env(*plan),
            q as nat,
            GraphNodeId { base: node as nat, sub: 0 },
            f,
        ),
{
    match verify_plan::<L>(model, plan) {
        Ok(accepted) => {
            if q >= plan.plans.len() || plan.plans[q].units.is_empty() {
                return Err(PlanCheckRefusal::NoValue);
            }
            proof {
                lemma_plan_rule_facts::<L>(*plan, accepted.keys());
            }
            let mut steps: u64 = 0;
            match output_fact(plan, q, node, &mut steps) {
                Some(f) => {
                    proof {
                        reveal(PlanData::den);
                        assert(plan.den().plans[q as int] == plan.plans@[q as int].den());
                        lemma_gives(
                            plan.den(),
                            L::env(*plan),
                            q as nat,
                            GraphNodeId { base: node as nat, sub: 0 },
                            f,
                        );
                    }
                    Ok(f)
                },
                None => Err(PlanCheckRefusal::NoValue),
            }
        },
        Err(refused) => Err(PlanCheckRefusal::Plan(refused)),
    }
}

/// What the verifier says of a deployment, with a place where one of its plans hands a value over,
/// gives the statement, by the core's theorems.
pub proof fn lemma_gives(d: Deployment, pe: SemanticsEnv, q: nat, node: GraphNodeId, f: OutputFact)
    requires
        verified(d, pe),
        q < d.plans.len(),
        d.plans[q as int].units.len() > 0,
        output_fact_ok(d, q, node, f),
    ensures
        rewrites_keep_reference(pe.policy, d.reference_graph, d.cert),
        gives(d, pe, q, node, f),
{
    lemma_rewrites_keep_reference(pe.policy, d.reference_graph, d.cert);
    lemma_seal_split(pe, d);
    assert forall|w: EvaluationContext, st: PlanInvocation, marks: Marks, before: Env|
        w.policy == pe.policy && st.plan == q && #[trigger] ran(
            w,
            d,
            st,
            marks,
            before,
        ) implies gave(w, d, st, marks, before, node, f) by {
        reveal(ran);
        reveal(gave);
        reveal(output_fact_ok);
        lemma_compose(w, d, st, marks, before);
        let after = invocation_env(w, d, st, before);
        assert(exit_holds(w.codecs, d, st, after));
        assert(holds(
            w.codecs,
            invocation_exit(st),
            st.args,
            st.names,
            d.plans[st.plan as int].exit[f.exit as int],
            after,
        ));
    }
    reveal(gives);
}

} // verus!
