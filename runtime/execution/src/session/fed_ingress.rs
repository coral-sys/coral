//! **What the arrival of the engine's fed tokens rests on**: the engine feeds values only into the
//! rule's input node (`fed_at_input`), a record's input values are where the plan says when they
//! arrive (`arrivals_hold`), and what the record check compared for a fed token is the run's own
//! leaf value (`lemma_fed_values_tie`). `lemma_input_ingress_upto` reads `arrivals_hold`, for the
//! client's values and for the fed tokens.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{lemma_agrees_at, line, run_matches_log_inputs, LineageLog};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::input_value;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{optimized_graph, invocation_entry, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Env, Outcome};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{instantiated, is_pad, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    arrives, assert_node, entry_of, holds_for, input_node, is_ingress_assert, leaf_env, Run,
};
use vstd::prelude::*;

verus! {

/// The engine fed values only into the rule's input node, at steps of the record.
#[verifier::opaque]
pub closed spec fn fed_at_input(r: Run, l: LinksV, t: LineageLog) -> bool {
    forall|id: ValueId| #[trigger]
        r.engine_fed.contains(id) ==> id.node == l.input_node && id.step.0 < t.steps.len()
}

/// The definition of `fed_at_input`.
pub proof fn lemma_fed_at_input(r: Run, l: LinksV, t: LineageLog)
    ensures
        fed_at_input(r, l, t) == (forall|id: ValueId| #[trigger]
            r.engine_fed.contains(id) ==> id.node == l.input_node && id.step.0 < t.steps.len()),
{
    reveal(fed_at_input);
}

/// Every input-leaf entry fact of a record `0..=k` that arrives holds for every value it names.
/// This is the conclusion of the record check (`lemma_leaves_ingress`). The facts that it leaves to
/// be carried do not arrive.
// verus-lint: allow(no-new-open-spec): the input leaves' ingress lemma, in another module, reads one record's arrival with it
#[verifier::opaque]
pub open spec fn arrivals_hold(cx: CodecEnv, d: Deployment, r: Run, k: nat) -> bool {
    forall|k2: int, x: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= x < entry_of(d, r, k2).len()
            && is_ingress_assert(d, #[trigger] entry_of(d, r, k2)[x]) && input_node(
            d,
            assert_node(entry_of(d, r, k2)[x]),
        ) && arrives(d, r, k2, entry_of(d, r, k2)[x]) ==> holds_for(
            cx,
            invocation_entry(r.invocations[k2]),
            r.invocations[k2].args,
            r.invocations[k2].names,
            entry_of(d, r, k2)[x],
            leaf_env(d, r),
            |id: ValueId| true,
        )
}

/// **What the check compared for a fed token is the run's leaf value**: the value that the check
/// was given at a fed step's input leaf is the meaning of the token on the step's line, which the
/// run holds there (`run_matches_log_inputs`). The leaf is instantiated, belongs to a client input
/// node, and is not padding, so `leaf_env` has it.
pub(crate) proof fn lemma_fed_values_tie(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    l: LinksV,
    t: LineageLog,
    values: Env,
    s: StepId,
)
    requires
        run_matches_log_inputs(r, l, cx, t),
        s.0 < t.steps.len(),
        line(t.steps, s).fed,
        (line(t.steps, s).token matches Some(x) && x.meaning(cx) is Some),
        values.contains_key(input_value(l, s)),
        values[input_value(l, s)] == Outcome::Ok(line(t.steps, s).token->0.meaning(cx)->0),
        instantiated(optimized_graph(d), r.step_graph, input_value(l, s)),
        optimized_graph(d).kinds.contains_key(optimized_graph(d).nodes[l.input_node].op),
        input_node(d, l.input_node),
        !is_pad(optimized_graph(d), r.step_graph, s),
    ensures
        leaf_env(d, r).contains_key(input_value(l, s)),
        leaf_env(d, r)[input_value(l, s)] == values[input_value(l, s)],
{
    let id = input_value(l, s);
    lemma_agrees_at(r, l, cx, t, s);
    assert(r.ingress.contains_key(id));
    assert(id.node == l.input_node);
    assert(leaf_env(d, r).contains_key(id));
    assert(leaf_env(d, r)[id] == Outcome::Ok(r.ingress[id]));
    assert(line(t.steps, s).token->0.meaning(cx) == Some(r.ingress[id]));
}

} // verus!
