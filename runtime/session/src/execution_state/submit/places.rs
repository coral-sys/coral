//! **The leaves that hold places have, in a record's map, the places of its steps**
//! (`place_values_match_batch`). This follows from the rule's promise (`StepRule::is_place`) and
//! the batched requests' own numbers.
//!
//! The rule gives such a leaf its value at each step's own depth: the number of the batched
//! request's older steps and the step's number among the new ones. The batch has the same two
//! numbers. So what the plan's facts tie to a store holds of what the rule gives
//! (`lemma_ruled_inputs`), and of the whole map, since the tokens change nothing there
//! (`lemma_inputs_grow`). No number is compared, at a step or before.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, dead_code, reason = "only proofs")
)]
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::ahead::{run_kept, InvocationBeforeLinks};
#[cfg(verus_keep_ghost)]
use super::block::batch_as;
#[cfg(verus_keep_ghost)]
use super::parts::BatchedRequestEnds;
#[cfg(verus_keep_ghost)]
use super::runs::{lemma_in_steps, batched_requests_placed, ruled_env, ruled_batched_requests};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaf_runs::lemma_ruled_place;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::{leaf_ground, RuleLeaves};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::view::KeptSides;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    kept_block::{
        kept::late_of,
        listed::{is_late, input_runs_right},
        rows::RequestInputWords,
        step::{lemma_place_grows, place_values_match_batch},
    },
    record_writer::LeafWriteSpec,
    written::{
        block::env_grows,
        cell_laws::runs as runs_step,
        place_laws::{place_at, places_in},
        plan_laws::{asks_fit, place_asked, place_in_map},
    },
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::reference_node_id;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{leaves_covered, links_ok};
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::plain_place;
use coral_runtime_plugin::plugin::step_rule::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Env};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{LeafDependence, LinksV};
use vstd::prelude::*;

verus! {

/// The batched request of the record that has batch index `s`, where a step runs.
proof fn lemma_row_at<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<'_, R>,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
    s: int,
) -> (p: int)
    requires
        batched_requests_placed::<O, R>(c, ends, b) && 0 <= s < b.requests@.len()
            && b.requests@[s].count > 0,
    ensures
        0 <= p < c.xs.len() && b.requests@[s].first == c.xs[p].steps.first && b.requests@[s].count
            == c.xs[p].steps.count && b.requests@[s].old == c.xs[p].steps.previous_step_count,
{
    reveal(batched_requests_placed);
    reveal(batch_as);
    if forall|i: int| 0 <= i < c.requests.len() ==> (#[trigger] c.requests[i]).batch_index != s {
        assert(b.requests@[s].count == 0);
    }
    choose|i: int| 0 <= i < c.requests.len() && (#[trigger] c.requests[i]).batch_index == s
}

/// **At a node that is a plain place, what the rule gives the record is the steps' places.**
proof fn lemma_ruled_in<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<'_, R>,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
    leaves: RuleLeaves,
    cx: CodecEnv,
    n: GraphNodeId,
)
    requires
        c.known::<O>() && batched_requests_placed::<O, R>(c, ends, b) && leaves.wf(
            R::links(c.rule.words()),
        ) && plain_place::<O, R>(c.rule, n),
    ensures
        places_in(n, b, ruled_env::<O, R>(c.rule, c.a, c.xs, ends, leaves, cx)),
{
    assert(ends.len() == c.requests.len()) by {
        reveal(batched_requests_placed);
    }
    lemma_in_steps::<O, R>(c, ends);
    let (requests, env) = (
        ruled_batched_requests(c.a, c.xs, ends),
        ruled_env::<O, R>(c.rule, c.a, c.xs, ends, leaves, cx),
    );
    reveal(places_in);
    assert forall|s: int, i: int| #[trigger] runs_step(b, s, i) implies place_at(
        env,
        ValueId { step: StepId((b.requests@[s].first + i) as nat), node: n },
        b.requests@[s].old + i,
    ) by {
        let p = lemma_row_at::<O, R>(c, ends, b, s);
        assert(requests[p].first == b.requests@[s].first && requests[p].count
            == b.requests@[s].count && requests[p].chain_steps_before == b.requests@[s].old);
        lemma_ruled_place::<O, R>(c.rule, leaves, requests, cx, n, p, i);
    }
}

/// **Each of the plan's inputs that is a plain place has the steps' places in `env`**, but for
/// input `late`.
#[verifier::opaque]
pub(super) open spec fn inputs_placed<O: OpList, R: StepRule<O>>(
    rule: R,
    b: Batch,
    inputs: Seq<LeafWriteSpec>,
    late: Option<usize>,
    env: Env,
) -> bool {
    forall|x: int|
        0 <= x < inputs.len() && !is_late(late, x) && !(#[trigger] inputs[x]).picked_only
            && plain_place::<O, R>(rule, inputs[x].node.den()) ==> places_in(
            inputs[x].node.den(),
            b,
            env,
        )
}

/// `inputs_placed` holds of what the rule gives.
pub(super) proof fn lemma_ruled_inputs<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<'_, R>,
    ends: Seq<BatchedRequestEnds>,
    b: Batch,
    leaves: RuleLeaves,
    cx: CodecEnv,
    inputs: Seq<LeafWriteSpec>,
    late: Option<usize>,
)
    requires
        c.known::<O>() && batched_requests_placed::<O, R>(c, ends, b) && leaves.wf(
            R::links(c.rule.words()),
        ),
    ensures
        inputs_placed::<O, R>(
            c.rule,
            b,
            inputs,
            late,
            ruled_env::<O, R>(c.rule, c.a, c.xs, ends, leaves, cx),
        ),
{
    reveal(inputs_placed);
    assert forall|x: int|
        0 <= x < inputs.len() && !is_late(late, x) && !(#[trigger] inputs[x]).picked_only
            && plain_place::<O, R>(c.rule, inputs[x].node.den()) implies places_in(
        inputs[x].node.den(),
        b,
        ruled_env::<O, R>(c.rule, c.a, c.xs, ends, leaves, cx),
    ) by {
        lemma_ruled_in::<O, R>(c, ends, b, leaves, cx, inputs[x].node.den());
    }
}

/// **It holds of every larger map too**, such as the one with the tokens: the runs say that the
/// smaller map has every step's value. `at.0` is the input whose runs say nothing of it, the
/// tokens'. Either it is the late one, or none is late and it is no place.
pub(super) proof fn lemma_inputs_grow<O: OpList, R: StepRule<O>>(
    rule: R,
    b: Batch,
    inputs: Seq<LeafWriteSpec>,
    at: (usize, Option<usize>),
    envs: (Env, Env),
    runs: Seq<RequestInputWords<'_>>,
)
    requires
        inputs_placed::<O, R>(rule, b, inputs, None, envs.0) && input_runs_right(
            b,
            inputs,
            Some(at.0),
            envs.0,
            runs,
        ) && env_grows(envs.0, envs.1),
        at.0 < inputs.len() && (at.1 == Some(at.0) || !plain_place::<O, R>(
            rule,
            inputs[at.0 as int].node.den(),
        )),
    ensures
        inputs_placed::<O, R>(rule, b, inputs, at.1, envs.1),
{
    reveal(inputs_placed);
    assert forall|x: int|
        0 <= x < inputs.len() && !is_late(at.1, x) && !(#[trigger] inputs[x]).picked_only
            && plain_place::<O, R>(rule, inputs[x].node.den()) implies places_in(
        inputs[x].node.den(),
        b,
        envs.1,
    ) by {
        assert(x != at.0);
        lemma_place_grows((inputs, Some(at.0)), x, b, envs, runs);
    }
}

/// The same where the runs say every input, since the plan has none for the tokens.
pub(super) proof fn lemma_all_inputs_grow<O: OpList, R: StepRule<O>>(
    rule: R,
    b: Batch,
    inputs: Seq<LeafWriteSpec>,
    envs: (Env, Env),
    runs: Seq<RequestInputWords<'_>>,
)
    requires
        inputs_placed::<O, R>(rule, b, inputs, None, envs.0) && input_runs_right(
            b,
            inputs,
            None,
            envs.0,
            runs,
        ) && env_grows(envs.0, envs.1),
    ensures
        inputs_placed::<O, R>(rule, b, inputs, None, envs.1),
{
    reveal(inputs_placed);
    assert forall|x: int|
        0 <= x < inputs.len() && !(#[trigger] inputs[x]).picked_only && plain_place::<O, R>(
            rule,
            inputs[x].node.den(),
        ) implies places_in(inputs[x].node.den(), b, envs.1) by {
        lemma_place_grows((inputs, None), x, b, envs, runs);
    }
}

/// The node that takes the tokens in is no plain place: no link names it as one.
pub(super) proof fn lemma_token_input_no_place<O: OpList, R: StepRule<O>>(
    c: InvocationBeforeLinks<'_, R>,
    leaves: RuleLeaves,
    s: LeafWriteSpec,
)
    requires
        c.known::<O>() && leaves.wf(R::links(c.rule.words())) && s.node.base.0 == leaves.input().0
            && s.node.sub == 0,
    ensures
        !plain_place::<O, R>(c.rule, s.node.den()),
{
    let (l, n) = (R::links(c.rule.words()), s.node.den());
    assert(n == l.input_node) by {
        reveal(RuleLeaves::wf);
    }
    assert(!l.names(n)) by {
        reveal(run_kept);
        reveal(links_ok);
        reveal(leaves_covered);
    }
    if plain_place::<O, R>(c.rule, n) {
        reveal(plain_place);
        reveal(LinksV::names);
        let i = choose|i: int|
            0 <= i < l.leaves.len() && l.leaves[i] == (n, LeafDependence::ByPlace);
        assert(l.leaves[i].0 == n);
    }
}

/// The leaf of an auxiliary input of a request is no plain place: no link names it as one, for the
/// rule gives it nothing.
proof fn lemma_value_no_place<O: OpList, R: StepRule<O>>(rule: R, d: Deployment, kind: int)
    requires
        leaf_ground(d, R::links(rule.words())) && 0 <= kind < R::links(
            rule.words(),
        ).aux_input_kinds.len(),
    ensures
        !plain_place::<O, R>(rule, R::links(rule.words()).aux_input_kinds[kind].leaf),
{
    let l = R::links(rule.words());
    let n = l.aux_input_kinds[kind].leaf;
    assert(!l.names(n)) by {
        reveal(leaf_ground);
        reveal(links_ok);
        reveal(coral_spec::serving::aux_inputs::aux_input_kinds_ok);
        assert(coral_spec::serving::aux_inputs::value_leaf_ok(
            d.reference_graph,
            l,
            l.aux_input_kinds[kind],
        ));
    }
    if plain_place::<O, R>(rule, n) {
        reveal(plain_place);
        reveal(LinksV::names);
        let i = choose|i: int|
            0 <= i < l.leaves.len() && l.leaves[i] == (n, LeafDependence::ByPlace);
        assert(l.leaves[i].0 == n);
    }
}

/// **What the plan's facts tie to a store holds**, where the inputs that are places have the steps'
/// places: the rule said of each leaf that is tied that it is one.
pub(super) proof fn lemma_tied_places_match<O: OpList, R: StepRule<O>>(
    p: KeptSides,
    q: int,
    rule: R,
    b: Batch,
    env: Env,
)
    requires
        0 <= q < p.0.len() && q < p.1.len() && p.0[q] is Some && p.1[q] is Some && asks_fit(
            p.0[q]->0.plan.asks,
            p.1[q]->0,
        ),
        forall|j: int|
            0 <= j < p.0[q]->0.tied().len() ==> plain_place::<O, R>(
                rule,
                reference_node_id((#[trigger] p.0[q]->0.tied()[j]).0),
            ),
        inputs_placed::<O, R>(
            rule,
            b,
            p.1[q]->0.leaves_plan@,
            late_of(p.0[q]->0.columns.late),
            env,
        ),
    ensures
        place_values_match_batch(
            p.0[q]->0.plan.asks,
            p.1[q]->0,
            late_of(p.0[q]->0.columns.late),
            b,
            env,
        ),
{
    let (s, w) = (p.0[q]->0, p.1[q]->0);
    let (k, late) = (s.plan.asks, late_of(s.columns.late));
    reveal(place_values_match_batch);
    reveal(inputs_placed);
    assert forall|i: int|
        0 <= i < k.places@.len() && !is_late(
            late,
            k.places@[i].leaf as int,
        ) implies #[trigger] place_in_map(k, w, b, env, i) by {
        assert(place_asked(k, w, i)) by {
            reveal(asks_fit);
        }
        let node = w.leaves_plan@[k.places@[i].leaf as int].node;
        let j = choose|j: int| 0 <= j < k.tied@.len() && k.tied@[j] == node.base;
        assert(s.tied()[j] == node.base);
        assert(node.den() == reference_node_id(node.base.0));
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// **What plan `q` asks of its places fits the plan, and each leaf that it ties to a store is a
    /// plain place of the session's rule.** Both follow from the invariant.
    pub(super) proof fn lemma_plan_ties(&self, q: int)
        requires
            self.holds() && 0 <= q < self.path.view().kept_sides().0.len()
                && self.path.view().kept_sides().0[q] is Some,
        ensures
            ({
                let p = self.path.view().kept_sides();
                &&& q < p.1.len() && p.1[q] is Some && asks_fit(p.0[q]->0.plan.asks, p.1[q]->0)
                &&& forall|j: int|
                    0 <= j < p.0[q]->0.tied().len() ==> plain_place::<L::Ops, R>(
                        self.handle.rule(),
                        reference_node_id((#[trigger] p.0[q]->0.tied()[j]).0),
                    )
            }),
    {
        assert(self.path.inv() && self.handle.rule() == self.path.startup().step_rule()) by {
            self.lemma_path_inv();
            self.lemma_engine_right();
            reveal(super::super::clauses::engine_right);
        }
        self.path.lemma_tied();
        self.path.lemma_ties_fit(q);
        let p = self.path.view().kept_sides();
        assert forall|j: int| 0 <= j < p.0[q]->0.tied().len() implies plain_place::<L::Ops, R>(
            self.handle.rule(),
            reference_node_id((#[trigger] p.0[q]->0.tied()[j]).0),
        ) by {
            assert(self.path.view().fixed[q]->0.tied()[j] == p.0[q]->0.tied()[j]);
        }
    }

    /// **Any record that computes a value satisfies what its plan `q` asks of its places**: the
    /// plan takes in the leaf of the kind `kind` alone, and that is no place.
    pub(in crate::execution_state) proof fn lemma_value_places_match(
        &self,
        q: int,
        kind: int,
        b: Batch,
        env: Env,
    )
        requires
            self.holds() && 0 <= q < self.path.view().kept_sides().0.len()
                && self.path.view().kept_sides().0[q] is Some,
            0 <= kind < self.links().aux_input_kinds.len(),
            self.path.view().kept_sides().1[q] matches Some(w) && w.leaves_plan@.len() == 1
                && w.leaves_plan@[0].node.den() == self.links().aux_input_kinds[kind].leaf,
        ensures
            ({
                let p = self.path.view().kept_sides();
                place_values_match_batch(
                    p.0[q]->0.plan.asks,
                    p.1[q]->0,
                    late_of(p.0[q]->0.columns.late),
                    b,
                    env,
                )
            }),
    {
        let (p, rule) = (self.path.view().kept_sides(), self.handle.rule());
        self.lemma_plan_ties(q);
        assert(leaf_ground(self.path.startup().served().d(), self.links()) && self.links()
            == R::links(rule.words())) by {
            self.lemma_engine_and_leaf_ground();
            reveal(super::super::clauses::engine_right);
        }
        lemma_value_no_place::<L::Ops, R>(rule, self.path.startup().served().d(), kind);
        assert(inputs_placed::<L::Ops, R>(
            rule,
            b,
            p.1[q]->0.leaves_plan@,
            late_of(p.0[q]->0.columns.late),
            env,
        )) by {
            reveal(inputs_placed);
        }
        lemma_tied_places_match::<L::Ops, R>(p, q, rule, b, env);
    }
}

/// Control of `inputs_placed`: a map that holds one more than the step's place, at an input which
/// is a plain place, is refused.
proof fn control_a_place_one_off<O: OpList, R: StepRule<O>>(
    rule: R,
    b: Batch,
    inputs: Seq<LeafWriteSpec>,
    env: Env,
)
    requires
        inputs.len() == 1 && !inputs[0].picked_only && plain_place::<O, R>(
            rule,
            inputs[0].node.den(),
        ),
        b.requests@.len() == 1 && b.requests@[0].count == 1 && b.requests@[0].old < u32::MAX,
        env.contains_pair(
            ValueId { step: StepId(b.requests@[0].first as nat), node: inputs[0].node.den() },
            coral_spec::model::eval::Outcome::Ok(seq![(b.requests@[0].old + 1) as real]),
        ),
    ensures
        !inputs_placed::<O, R>(rule, b, inputs, None, env),
{
    reveal(inputs_placed);
    if inputs_placed::<O, R>(rule, b, inputs, None, env) {
        let n = inputs[0].node.den();
        assert(places_in(n, b, env));
        reveal(places_in);
        assert(runs_step(b, 0, 0));
        assert(seq![(b.requests@[0].old + 1) as real][0] == seq![
            (b.requests@[0].old + 0) as real,
        ][0]);
    }
}

} // verus!
