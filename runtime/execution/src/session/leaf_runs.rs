//! **The input numbers of a batched request's steps, as runs.** For one client input of its plan, a
//! batched request provides the numbers of its new steps in order, from where they are stored. No
//! list of single values is made, and no value is looked up.
//!
//! `push_runs` gives what the step rule determines, positions and settings, and reads no token.
//! `token_id_run` gives the tokens. What the rule determines is a map of its own, `rule_env`, which
//! depends only on the batched requests' numbers and on the stages of their steps. The tokens are
//! added to it, and its entries are unchanged (`lemma_rule_stays`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use crate::session::leaves_given::{
    lemma_values_given, new_id, batched_request_due, leaves_listed, rule_value, step_listed,
    value_listed, values_given, run_has_value,
};
use crate::session::leaves_given::{
    StepStage, StepInputs, RuleLeaf, RuleLeaves, BatchedRequestAddedSteps, RunLeafValues,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::staged_facts::kept_block::rows::RequestInputWords;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::kept_block::{
    leaf::steps_of,
    listed::{is_late, number_right, run_right},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::leaves::{values_env, LeafValue};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::written::{block::env_grows, place_laws::place_at};
use coral_runtime_table_checks::staged_facts::record_writer::LeafWriteSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::reference_node_id;
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::{
    checkpoint::nats,
    step_rule::{is_word, plain_place, same_depths},
};
use coral_runtime_plugin::plugin::kept_leaves::KeptLeaves;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::kept_leaves::holds_words;
use coral_runtime_plugin::plugin::step_rule::{Depths, StepRule};
use coral_runtime_plugin::plugin::Request;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Env, Outcome};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, GraphNodeId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, WordKind};
use coral_spec::serving::request::{Depth, ReqInput};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{numel, TensorDataV};
use coral_spec::model::value::{TensorCodec, WordKindData};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{LeafDependence, LinksV};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the rule gives
/// **What is required of a batched request about the rule**: `batched_request_due` without the
/// tokens that the batched request takes in. At each of its steps, `want` holds the rule's value
/// for each leaf that the step has, at the step's own position `at(k)`.
#[verifier::opaque]
pub open spec fn batched_request_ruled<O: OpList, R: StepRule<O>>(
    rule: R,
    open: RuleLeaves,
    asked: (ReqInput, u64),
    request: BatchedRequestAddedSteps,
    want: RunLeafValues,
    at: spec_fn(int) -> Depth,
) -> bool {
    &&& forall|k: int|
        0 <= k < request.count ==> #[trigger] at(k)(R::links(rule.words()).input_edge)
            == request.chain_steps_before + k
    &&& forall|k: int, j: int|
        0 <= k < request.count && 0 <= j < open.all().len() && (#[trigger] open.all()[j]).has(
            #[trigger] request.stage(k),
        ) ==> run_has_value(
            want,
            request.at(k, open.all()[j].node),
            rule_value::<O, R>(rule, asked, at(k), open.all()[j]),
        )
}

/// `batched_request_due` implies `batched_request_ruled`.
pub proof fn lemma_due_ruled<O: OpList, R: StepRule<O>>(
    rule: R,
    open: RuleLeaves,
    asked: (ReqInput, u64),
    request: BatchedRequestAddedSteps,
    want: RunLeafValues,
    at: spec_fn(int) -> Depth,
)
    requires
        batched_request_due::<O, R>(rule, open, asked, request, want, at),
    ensures
        batched_request_ruled::<O, R>(rule, open, asked, request, want, at),
        forall|k: int|
            0 <= k < request.step_inputs@.len() ==> run_has_value(
                want,
                request.at(k, open.input()),
                #[trigger] request.step_inputs@[k],
            ),
{
    reveal(batched_request_due);
    reveal(batched_request_ruled);
}

/// A batched request as the rule sees it: its steps, how many steps precede them in its token
/// sequence, their stages, and what its request asked. It has no token.
pub ghost struct RuledBatchedRequest {
    /// The first step.
    pub first: int,
    /// The number of steps.
    pub count: int,
    /// The number of steps before the first in the token sequence.
    pub chain_steps_before: int,
    /// The stage of each step but the last.
    pub inner: StepStage,
    /// The stage of the last step.
    pub last: StepStage,
    /// The request's input and its seed.
    pub asked: (ReqInput, u64),
}

impl RuledBatchedRequest {
    /// The stage of step `k`.
    // verus-lint: allow(no-new-open-spec): one case for the last step, as `BatchedRequestAddedSteps::stage`
    pub open spec fn stage(self, k: int) -> StepStage {
        if k + 1 == self.count {
            self.last
        } else {
            self.inner
        }
    }

    /// It describes batched request `request`, of a request that asked `asked`.
    // verus-lint: allow(no-new-open-spec): six comparisons
    pub open spec fn is(self, request: BatchedRequestAddedSteps, asked: (ReqInput, u64)) -> bool {
        self == (RuledBatchedRequest {
            first: request.first as int,
            count: request.count as int,
            chain_steps_before: request.chain_steps_before as int,
            inner: request.inner,
            last: request.last,
            asked: (asked.0, asked.1),
        })
    }
}

/// A step with `n` steps before it, on every edge.
// verus-lint: allow(no-new-open-spec): one number for each edge
pub open spec fn depth_of(n: int) -> Depth {
    |e: EdgeId| n as nat
}

/// The rule's value of leaf `x` at step `k` of the batched request.
// verus-lint: allow(no-new-open-spec): one case for each mark, as `rule_value`
pub open spec fn ruled_value<O: OpList, R: StepRule<O>>(
    rule: R,
    y: RuledBatchedRequest,
    k: int,
    x: RuleLeaf,
) -> TensorDataV {
    if x.by_place {
        rule.place_leaf(depth_of(y.chain_steps_before + k), reference_node_id(x.node.0))
    } else {
        rule.request_leaf(
            y.asked.0,
            y.asked.1,
            depth_of(y.chain_steps_before + k),
            reference_node_id(x.node.0),
        )
    }
}

/// Step `x.1` of batched request `x.0` has the rule's leaf `x.2`, and `id` names it.
// verus-lint: allow(no-new-open-spec): the term that `rule_env` is matched on
pub open spec fn ruled_at(
    open: RuleLeaves,
    requests: Seq<RuledBatchedRequest>,
    id: ValueId,
    x: (int, int, int),
) -> bool {
    &&& 0 <= x.0 < requests.len() && 0 <= x.1 < requests[x.0].count && 0 <= x.2 < open.all().len()
        && open.all()[x.2].has(requests[x.0].stage(x.1))
    &&& id == ValueId {
        step: StepId((requests[x.0].first + x.1) as nat),
        node: reference_node_id(open.all()[x.2].node.0),
    }
}

/// The batched request that runs step `s`, among the first `n`.
spec fn batched_request_with(requests: Seq<RuledBatchedRequest>, s: int, n: int) -> Option<int>
    decreases n,
{
    if n <= 0 {
        None
    } else if requests[n - 1].first <= s < requests[n - 1].first + requests[n - 1].count {
        Some(n - 1)
    } else {
        batched_request_with(requests, s, n - 1)
    }
}

/// The rule's leaf at `node` that a step of stage `st` has, among the first `n`.
spec fn leaf_with(open: RuleLeaves, st: StepStage, node: GraphNodeId, n: int) -> Option<int>
    decreases n,
{
    if n <= 0 {
        None
    } else if open.all()[n - 1].has(st) && reference_node_id(open.all()[n - 1].node.0) == node {
        Some(n - 1)
    } else {
        leaf_with(open, st, node, n - 1)
    }
}

/// The batched request, its step and the leaf that `id` names (`ruled_at`).
pub closed spec fn ruled_place(
    open: RuleLeaves,
    requests: Seq<RuledBatchedRequest>,
    id: ValueId,
) -> Option<(int, int, int)> {
    match batched_request_with(requests, id.step.0 as int, requests.len() as int) {
        Some(i) => {
            let k = id.step.0 - requests[i].first;
            match leaf_with(open, requests[i].stage(k), id.node, open.all().len() as int) {
                Some(j) => Some((i, k, j)),
                None => None,
            }
        },
        None => None,
    }
}

/// **What the rule gives a record's steps**, by step and leaf. It has no token, so it is the same
/// before and after the tokens are available.
#[verifier::opaque]
pub open spec fn rule_env<O: OpList, R: StepRule<O>>(
    rule: R,
    open: RuleLeaves,
    requests: Seq<RuledBatchedRequest>,
    cx: CodecEnv,
) -> Env {
    IMap::new(
        |id: ValueId| ruled_place(open, requests, id) is Some,
        |id: ValueId|
            {
                let x = ruled_place(open, requests, id)->0;
                Outcome::Ok(
                    ruled_value::<O, R>(rule, requests[x.0], x.1, open.all()[x.2]).meaning(cx)->0,
                )
            },
    )
}

/// The step ranges of the batched requests are in order and do not overlap.
#[verifier::opaque]
pub open spec fn in_steps(requests: Seq<RuledBatchedRequest>) -> bool {
    &&& forall|i: int|
        0 <= i < requests.len() ==> 0 <= (#[trigger] requests[i]).first && 0 <= requests[i].count
            && 0 <= requests[i].chain_steps_before
    &&& forall|i: int, j: int|
        0 <= i < j < requests.len() ==> (#[trigger] requests[i]).first + requests[i].count <= (
        #[trigger] requests[j]).first
}

/// What the two searches return is right.
proof fn lemma_found_with(
    open: RuleLeaves,
    requests: Seq<RuledBatchedRequest>,
    s: int,
    at: (StepStage, GraphNodeId),
    n: int,
)
    ensures
        n <= requests.len() ==> (batched_request_with(requests, s, n) matches Some(i) ==> 0 <= i < n
            && requests[i].first <= s < requests[i].first + requests[i].count),
        n <= open.all().len() ==> (leaf_with(open, at.0, at.1, n) matches Some(j) ==> 0 <= j < n
            && open.all()[j].has(at.0) && reference_node_id(open.all()[j].node.0) == at.1),
    decreases n,
{
    if n > 0 {
        lemma_found_with(open, requests, s, at, n - 1);
    }
}

/// What `ruled_place` returns is named by `id`.
proof fn lemma_place_right(open: RuleLeaves, requests: Seq<RuledBatchedRequest>, id: ValueId)
    ensures
        ruled_place(open, requests, id) matches Some(x) ==> ruled_at(open, requests, id, x),
{
    if let Some(x) = ruled_place(open, requests, id) {
        let at = (requests[x.0].stage(x.1), id.node);
        lemma_found_with(open, requests, id.step.0 as int, at, requests.len() as int);
        lemma_found_with(open, requests, id.step.0 as int, at, open.all().len() as int);
        assert(id == ValueId {
            step: StepId((requests[x.0].first + x.1) as nat),
            node: reference_node_id(open.all()[x.2].node.0),
        });
    }
}

/// The search finds the batched request of a step, since no two batched requests run the same step.
proof fn lemma_batched_request_with(requests: Seq<RuledBatchedRequest>, s: int, i: int, n: int)
    requires
        in_steps(requests) && 0 <= i < n <= requests.len() && requests[i].first <= s
            < requests[i].first + requests[i].count,
    ensures
        batched_request_with(requests, s, n) == Some(i),
    decreases n,
{
    reveal(in_steps);
    if n - 1 != i {
        assert(requests[i].first + requests[i].count <= requests[n - 1].first);
        lemma_batched_request_with(requests, s, i, n - 1);
    }
}

/// The search finds a leaf if there is one.
proof fn lemma_leaf_with(open: RuleLeaves, at: (StepStage, GraphNodeId), j: int, n: int)
    requires
        0 <= j < n <= open.all().len() && open.all()[j].has(at.0) && reference_node_id(
            open.all()[j].node.0,
        ) == at.1,
    ensures
        leaf_with(open, at.0, at.1, n) is Some,
    decreases n,
{
    if n - 1 != j {
        lemma_leaf_with(open, at, j, n - 1);
    }
}

/// If `id` names a leaf at some step, `ruled_place` finds one.
proof fn lemma_place_found(
    open: RuleLeaves,
    requests: Seq<RuledBatchedRequest>,
    id: ValueId,
    x: (int, int, int),
)
    requires
        in_steps(requests) && ruled_at(open, requests, id, x),
    ensures
        ruled_place(open, requests, id) is Some && ruled_at(
            open,
            requests,
            id,
            ruled_place(open, requests, id)->0,
        ),
{
    assert(0 <= requests[x.0].first) by {
        reveal(in_steps);
    }
    assert(id.step.0 == requests[x.0].first + x.1);
    lemma_batched_request_with(requests, id.step.0 as int, x.0, requests.len() as int);
    lemma_leaf_with(open, (requests[x.0].stage(x.1), id.node), x.2, open.all().len() as int);
    lemma_place_right(open, requests, id);
}

/// If one name stands for a leaf at a step in two ways, both have the same value.
proof fn lemma_one_value<O: OpList, R: StepRule<O>>(
    rule: R,
    open: RuleLeaves,
    requests: Seq<RuledBatchedRequest>,
    id: ValueId,
    x: (int, int, int),
    y: (int, int, int),
)
    requires
        open.wf(R::links(rule.words())) && in_steps(requests) && ruled_at(open, requests, id, x)
            && ruled_at(open, requests, id, y),
    ensures
        ruled_value::<O, R>(rule, requests[x.0], x.1, open.all()[x.2]) == ruled_value::<O, R>(
            rule,
            requests[y.0],
            y.1,
            open.all()[y.2],
        ),
{
    reveal(in_steps);
    reveal(RuleLeaves::wf);
    reveal(RuleLeaf::right);
    let l = R::links(rule.words());
    assert(x.0 == y.0 && x.1 == y.1);
    assert(open.all()[x.2].right(open.graph(), l) && open.all()[y.2].right(open.graph(), l));
}

/// The value of `rule_env` at such a name.
proof fn lemma_env_at<O: OpList, R: StepRule<O>>(
    rule: R,
    open: RuleLeaves,
    requests: Seq<RuledBatchedRequest>,
    cx: CodecEnv,
    id: ValueId,
    x: (int, int, int),
)
    requires
        open.wf(R::links(rule.words())) && in_steps(requests) && ruled_at(open, requests, id, x),
    ensures
        rule_env::<O, R>(rule, open, requests, cx).contains_key(id),
        rule_env::<O, R>(rule, open, requests, cx)[id] == Outcome::Ok(
            ruled_value::<O, R>(rule, requests[x.0], x.1, open.all()[x.2]).meaning(cx)->0,
        ),
{
    reveal(rule_env);
    lemma_place_found(open, requests, id, x);
    let y = ruled_place(open, requests, id)->0;
    lemma_one_value::<O, R>(rule, open, requests, id, x, y);
}

/// A plain position leaf is one that the links mark by place, and its value at a step with `x`
/// steps before it is the number `x`.
proof fn lemma_place_means<O: OpList, R: StepRule<O>>(
    rule: R,
    n: GraphNodeId,
    at: Depth,
    x: int,
    cx: CodecEnv,
)
    requires
        plain_place::<O, R>(rule, n) && at(R::links(rule.words()).input_edge) == x && x <= u32::MAX,
    ensures
        R::links(rule.words()).marks(n, LeafDependence::ByPlace),
        rule.place_leaf(at, n).meaning(cx) == Some(seq![x as real]),
{
    reveal(plain_place);
    let t = rule.place_leaf(at, n);
    assert(is_word(t, x));
    lemma_words_mean(t, cx);
    assert(t.words().len() == 1 && t.words()[0] == x);
    assert(t.meaning(cx)->0 =~= seq![x as real]);
}

/// **What the rule gives at a plain position leaf is the step's position**, if it gives anything
/// there. The rule states that `n` is such a leaf (`StepRule::is_place`), and step `k` of batched
/// request `i` has `context` and `k` more steps before it.
pub proof fn lemma_ruled_place<O: OpList, R: StepRule<O>>(
    rule: R,
    open: RuleLeaves,
    requests: Seq<RuledBatchedRequest>,
    cx: CodecEnv,
    n: GraphNodeId,
    i: int,
    k: int,
)
    requires
        open.wf(R::links(rule.words())) && in_steps(requests) && plain_place::<O, R>(rule, n),
        0 <= i < requests.len() && 0 <= k < requests[i].count,
    ensures
        place_at(
            rule_env::<O, R>(rule, open, requests, cx),
            ValueId { step: StepId((requests[i].first + k) as nat), node: n },
            requests[i].chain_steps_before + k,
        ),
{
    let (l, id, x) = (
        R::links(rule.words()),
        ValueId { step: StepId((requests[i].first + k) as nat), node: n },
        requests[i].chain_steps_before + k,
    );
    let env = rule_env::<O, R>(rule, open, requests, cx);
    if env.contains_key(id) && x <= u32::MAX {
        reveal(rule_env);
        reveal(in_steps);
        lemma_place_right(open, requests, id);
        let p = ruled_place(open, requests, id)->0;
        assert(ruled_at(open, requests, id, p));
        // No two batched requests run the same step.
        assert(requests[p.0].first >= 0 && requests[i].first >= 0);
        assert(p.0 == i && p.1 == k);
        let leaf = open.all()[p.2];
        let at = depth_of(requests[i].chain_steps_before + k);
        lemma_place_means::<O, R>(rule, n, at, x, cx);
        assert(leaf.by_place) by {
            reveal(RuleLeaves::wf);
            reveal(RuleLeaf::right);
            assert(leaf.right(open.graph(), l));
        }
        assert(ruled_value::<O, R>(rule, requests[p.0], p.1, leaf) == rule.place_leaf(at, n));
    }
}

/// **`rule_env` satisfies `batched_request_ruled` for each batched request**, before any token is
/// available.
pub proof fn lemma_ruled_batched_request<O: OpList, R: StepRule<O>>(
    rule: R,
    open: RuleLeaves,
    requests: Seq<RuledBatchedRequest>,
    cx: CodecEnv,
    i: int,
    request: BatchedRequestAddedSteps,
    asked: (ReqInput, u64),
)
    requires
        open.wf(R::links(rule.words())) && in_steps(requests) && 0 <= i < requests.len()
            && requests[i].is(request, asked) && rule.admits_ok(asked.0),
    ensures
        batched_request_ruled::<O, R>(
            rule,
            open,
            asked,
            request,
            RunLeafValues { cx, env: rule_env::<O, R>(rule, open, requests, cx) },
            |k: int| depth_of(request.chain_steps_before + k),
        ),
{
    reveal(batched_request_ruled);
    let l = R::links(rule.words());
    let at = |k: int| depth_of(request.chain_steps_before + k);
    let want = RunLeafValues { cx, env: rule_env::<O, R>(rule, open, requests, cx) };
    assert forall|k: int, j: int|
        0 <= k < request.count && 0 <= j < open.all().len() && (#[trigger] open.all()[j]).has(
            #[trigger] request.stage(k),
        ) implies run_has_value(
        want,
        request.at(k, open.all()[j].node),
        rule_value::<O, R>(rule, asked, at(k), open.all()[j]),
    ) by {
        let id = request.at(k, open.all()[j].node);
        assert(requests[i].stage(k) == request.stage(k));
        assert(ruled_at(open, requests, id, (i, k, j)));
        lemma_env_at::<O, R>(rule, open, requests, cx, id, (i, k, j));
        assert(l.names(reference_node_id(open.all()[j].node.0))) by {
            reveal(RuleLeaves::wf);
            reveal(LinksV::names);
            assert(l.leaves[j].0 == reference_node_id(open.all()[j].node.0));
        }
        rule.lemma_leaf_named(asked.0, asked.1, at(k), reference_node_id(open.all()[j].node.0));
    }
}

/// `env` holds what the rule gives the first `n` batched requests.
#[verifier::opaque]
pub open spec fn holds_rule<O: OpList, R: StepRule<O>>(
    rule: R,
    open: RuleLeaves,
    requests: Seq<RuledBatchedRequest>,
    cx: CodecEnv,
    env: Env,
    n: int,
) -> bool {
    forall|id: ValueId, x: (int, int, int)| #[trigger]
        ruled_at(open, requests, id, x) && x.0 < n ==> env.contains_key(id) && env[id]
            == Outcome::Ok(
            ruled_value::<O, R>(rule, requests[x.0], x.1, open.all()[x.2]).meaning(cx)->0,
        )
}

/// For no batched request, `holds_rule` requires nothing.
pub proof fn lemma_holds_none<O: OpList, R: StepRule<O>>(
    rule: R,
    open: RuleLeaves,
    requests: Seq<RuledBatchedRequest>,
    cx: CodecEnv,
    env: Env,
)
    ensures
        holds_rule::<O, R>(rule, open, requests, cx, env, 0),
{
    reveal(holds_rule);
}

/// Adds one batched request `x`, with what its request asked and the position of each step.
/// `want.env` has what this one requires, and keeps every entry of `was` for earlier steps.
pub proof fn lemma_holds_next<O: OpList, R: StepRule<O>>(
    rule: R,
    open: RuleLeaves,
    requests: Seq<RuledBatchedRequest>,
    was: Env,
    want: RunLeafValues,
    n: int,
    x: (BatchedRequestAddedSteps, (ReqInput, u64), spec_fn(int) -> Depth),
)
    requires
        open.wf(R::links(rule.words())) && in_steps(requests) && 0 <= n < requests.len()
            && requests[n].is(x.0, x.1),
        holds_rule::<O, R>(rule, open, requests, want.cx, was, n) && batched_request_ruled::<O, R>(
            rule,
            open,
            x.1,
            x.0,
            want,
            x.2,
        ),
        forall|id: ValueId|
            id.step.0 < x.0.first && #[trigger] was.contains_key(id) ==> want.env.contains_key(id)
                && want.env[id] == was[id],
    ensures
        holds_rule::<O, R>(rule, open, requests, want.cx, want.env, n + 1),
{
    reveal(holds_rule);
    let ((row, asked, at), l) = (x, R::links(rule.words()));
    assert forall|id: ValueId, x: (int, int, int)| #[trigger]
        ruled_at(open, requests, id, x) && x.0 < n + 1 implies want.env.contains_key(id)
        && want.env[id] == Outcome::Ok(
        ruled_value::<O, R>(rule, requests[x.0], x.1, open.all()[x.2]).meaning(want.cx)->0,
    ) by {
        let (k, j) = (x.1, x.2);
        if x.0 < n {
            reveal(in_steps);
            assert(requests[x.0].first + requests[x.0].count <= requests[n].first);
            assert(was.contains_key(id));
        } else {
            reveal(batched_request_ruled);
            assert(row.stage(k) == requests[n].stage(k));
            assert(open.all()[j].has(row.stage(k)));
            assert(run_has_value(
                want,
                row.at(k, open.all()[j].node),
                rule_value::<O, R>(rule, asked, at(k), open.all()[j]),
            ));
            assert(id == row.at(k, open.all()[j].node));
            assert(same_depths(at(k), depth_of(row.chain_steps_before + k), l)) by {
                reveal(same_depths);
                reveal(RuleLeaves::wf);
                assert(at(k)(l.input_edge) == row.chain_steps_before + k);
            }
            rule.lemma_leaf_by_links(
                asked.0,
                asked.1,
                at(k),
                depth_of(row.chain_steps_before + k),
                reference_node_id(open.all()[j].node.0),
            );
        }
    }
}

/// **Adding the tokens keeps what the rule gives**: a map that holds it for every batched request
/// has all entries of `rule_env`.
pub proof fn lemma_rule_stays<O: OpList, R: StepRule<O>>(
    rule: R,
    open: RuleLeaves,
    requests: Seq<RuledBatchedRequest>,
    cx: CodecEnv,
    env: Env,
)
    requires
        holds_rule::<O, R>(rule, open, requests, cx, env, requests.len() as int),
    ensures
        env_grows(rule_env::<O, R>(rule, open, requests, cx), env),
{
    reveal(env_grows);
    reveal(rule_env);
    reveal(holds_rule);
    let e = rule_env::<O, R>(rule, open, requests, cx);
    assert forall|id: ValueId| #[trigger] e.contains_key(id) implies env.contains_key(id) && env[id]
        == e[id] by {
        lemma_place_right(open, requests, id);
        assert(ruled_at(open, requests, id, ruled_place(open, requests, id)->0));
    }
}

// ---------------------------------------------------------------- The runs of one row
/// The new steps of a batched request that an input covers: all of them, or only those that give an
/// output. `gives`: the first of those and how many. Returns the first and how many.
// verus-lint: allow(no-new-open-spec): one choice
pub open spec fn input_step_range(
    request: BatchedRequestAddedSteps,
    gives: (int, int),
    picked: bool,
) -> (int, int) {
    if picked {
        gives
    } else {
        (0, request.count as int)
    }
}

/// Entry `r` of the batch runs the steps of `request`, and gives the outputs `gives`.
// verus-lint: allow(no-new-open-spec): three comparisons
pub open spec fn batch_index_runs(
    b: Batch,
    r: int,
    request: BatchedRequestAddedSteps,
    gives: (int, int),
) -> bool {
    b.requests@[r].first == request.first && b.requests@[r].count == request.count
        && b.requests@[r].emit_first() == gives.0 && b.requests@[r].emit_count() == gives.1
}

/// **The run is the batched request's for input `s`**, in any batch that contains it.
#[verifier::opaque]
pub open spec fn runs_batched_request(
    s: LeafWriteSpec,
    env: Env,
    run: RequestInputWords<'_>,
    request: BatchedRequestAddedSteps,
    gives: (int, int),
) -> bool {
    forall|b: Batch, r: int| #[trigger]
        batch_index_runs(b, r, request, gives) ==> run_right(b, s, env, run, r)
}

/// The run is right if it has a number for each step that the input covers, and each is what `env`
/// holds there.
proof fn lemma_runs_row(
    s: LeafWriteSpec,
    env: Env,
    run: RequestInputWords<'_>,
    request: BatchedRequestAddedSteps,
    gives: (int, int),
)
    requires
        ({
            let (from, n) = input_step_range(request, gives, s.picked_only);
            &&& run.covers(n, s.elem_count as int) && run.numbers_fit_kind(
                s.kind,
                n,
                s.elem_count as int,
            ) && s.node.sub == 0
            &&& forall|i: int|
                0 <= i < n ==> #[trigger] says_there(
                    env,
                    request.at(from + i, s.node.base),
                    run,
                    i,
                    s.elem_count as int,
                )
        }),
    ensures
        runs_batched_request(s, env, run, request, gives),
{
    reveal(runs_batched_request);
    assert forall|b: Batch, r: int| #[trigger]
        batch_index_runs(b, r, request, gives) implies run_right(b, s, env, run, r) by {
        reveal(run_right);
        let (from, n) = input_step_range(request, gives, s.picked_only);
        assert(steps_of(b, s.picked_only, r) == (from, n));
        assert forall|i: int| 0 <= i < n implies #[trigger] number_right(b, s, env, run, r, i) by {
            assert(says_there(env, request.at(from + i, s.node.base), run, i, s.elem_count as int));
            reveal(says_there);
            reveal(number_right);
        }
    }
}

/// `env` holds at `id` the numbers that the run has for its step `i`.
#[verifier::opaque]
pub open spec fn says_there(
    env: Env,
    id: ValueId,
    run: RequestInputWords<'_>,
    i: int,
    elems: int,
) -> bool {
    &&& env.contains_key(id) && env[id] is Ok && env[id]->Ok_0.len() >= elems
    &&& forall|j: int| 0 <= j < elems ==> #[trigger] run.at(i, j) as real == env[id]->Ok_0[j]
}

/// The meaning of an integer tensor is its words, as numbers.
proof fn lemma_words_mean(t: TensorDataV, cx: CodecEnv)
    requires
        t.codec is Int,
    ensures
        t.meaning(cx) is Some && t.meaning(cx)->0.len() == t.words().len() && forall|j: int|
            0 <= j < t.words().len() ==> #[trigger] t.meaning(cx)->0[j] == t.words()[j] as real,
{
}

/// The 32-bit number at index `k` in `text`.
// verus-lint: allow(bytes): a request's text is bytes, and this is where a run reads them as numbers
spec fn number_of(text: Seq<u8>, k: int, kind: WordKind) -> int {
    decode_word(kind, text.subrange(k * 4, k * 4 + 4))
}

/// A step's input of this shape is one number: it has no dimension, as a token of a prompt, or one
/// of size 1.
// verus-lint: allow(no-new-open-spec): two shapes, read as stated
pub open spec fn one_number(shape: Seq<nat>) -> bool {
    shape.len() == 0 || shape.len() == 1 && shape[0] == 1
}

/// A step's input of one 32-bit word is that word.
proof fn lemma_one_word(step_inputs: StepInputs<'_>, text: Seq<u8>, k: int)
    requires
        step_inputs.tokens_in_bounds() && 0 <= k < step_inputs.count && step_inputs.form.width == 4
            && one_number(nats(step_inputs.form.shape@)),
        step_inputs.form.codec matches TensorCodec::Int(x) && (x is U32 || x is I32),
        text == step_inputs.bytes@.subrange(
            step_inputs.from * 4,
            (step_inputs.from + step_inputs.count) * 4,
        ),
    ensures
        step_inputs@[k].codec is Int && step_inputs@[k].words() == seq![
            number_of(text, k, step_inputs.form.codec->Int_0.den()),
        ],
{
    reveal_with_fuel(numel, 2);
    let t = step_inputs@[k];
    assert(t.shape =~= nats(step_inputs.form.shape@));
    if t.shape.len() == 1 {
        assert(t.shape.drop_first() =~= Seq::<nat>::empty());
    }
    assert(t.count() == 1);
    assert(t.cell(0) =~= text.subrange(k * 4, k * 4 + 4));
    assert(t.words() =~= seq![number_of(text, k, step_inputs.form.codec->Int_0.den())]);
}

/// The run of the tokens that a batched request takes in. `None`: it takes in none, or they are not
/// one 32-bit number for each step, or not of the column's kind.
pub fn token_id_run<'a>(
    request: &BatchedRequestAddedSteps<'a>,
    s: &LeafWriteSpec,
    open: &RuleLeaves,
    Ghost(gives): Ghost<(int, int)>,
    want: Ghost<RunLeafValues>,
) -> (r: Option<RequestInputWords<'a>>)
    requires
        request.fits() && s.node.base.0 == open.input().0 && s.node.sub == 0 && !s.picked_only,
        forall|k: int|
            0 <= k < request.step_inputs@.len() ==> run_has_value(
                want@,
                request.at(k, open.input()),
                #[trigger] request.step_inputs@[k],
            ),
    ensures
        r matches Some(run) ==> runs_batched_request(*s, want@.env, run, *request, gives),
{
    let (step_inputs, n) = (request.step_inputs, request.count);
    let TensorCodec::Int(k) = &step_inputs.form.codec else { return None };
    let k = *k;
    if !matches!(k, WordKindData::U32 | WordKindData::I32) || step_inputs.form.width != 4
        || step_inputs.form.shape.len() > 1 || step_inputs.form.shape.len() == 1
        && step_inputs.form.shape[0] != 1 || s.elem_count != 1 || step_inputs.count != n || n == 0 {
        return None;
    }
    let len = step_inputs.bytes.len();
    assert((step_inputs.from + n) * 4 <= len);
    assert(one_number(nats(step_inputs.form.shape@)));
    let text = vstd::slice::slice_subrange(
        step_inputs.bytes,
        step_inputs.from * 4,
        (step_inputs.from + n) * 4,
    );
    let run = RequestInputWords::Text(text, k);
    if !run.check_covers_and_fits(s.kind, n, 1) {
        return None;
    }
    proof {
        assert forall|i: int| 0 <= i < n implies #[trigger] says_there(
            want@.env,
            request.at(0 + i, s.node.base),
            run,
            i,
            1,
        ) by {
            reveal(says_there);
            assert(run_has_value(want@, request.at(i, open.input()), step_inputs@[i]));
            lemma_one_word(step_inputs, text@, i);
            lemma_words_mean(step_inputs@[i], want@.cx);
            assert(run.at(i, 0) == number_of(text@, i, k.den()));
            assert(request.at(i, open.input()) == request.at(0 + i, s.node.base));
        }
        lemma_runs_row(*s, want@.env, run, *request, gives);
    }
    Some(run)
}

/// The run of a leaf that the rule gives by position is right for the batched request. `of` is the
/// rule, what was asked, and the leaf; `there` gives the position of each step that the input
/// covers.
proof fn lemma_rise_batched_request<O: OpList, R: StepRule<O>>(
    of: (R, (ReqInput, u64), RuleLeaf),
    s: LeafWriteSpec,
    want: RunLeafValues,
    request: BatchedRequestAddedSteps,
    g: (int, int),
    there: spec_fn(int) -> Depth,
    v: u32,
)
    requires
        of.2.by_place && s.elem_count == 1 && s.node.sub == 0,
        RequestInputWords::Rise(v).covers(input_step_range(request, g, s.picked_only).1, 1)
            && RequestInputWords::Rise(v).numbers_fit_kind(
            s.kind,
            input_step_range(request, g, s.picked_only).1,
            1,
        ),
        forall|k: int|
            0 <= k < input_step_range(request, g, s.picked_only).1 ==> {
                let t = of.0.place_leaf(#[trigger] there(k), reference_node_id(of.2.node.0));
                t.codec is Int && t.words() == seq![v + k]
            },
        forall|k: int|
            0 <= k < input_step_range(request, g, s.picked_only).1 ==> run_has_value(
                want,
                request.at(input_step_range(request, g, s.picked_only).0 + k, s.node.base),
                rule_value::<O, R>(of.0, of.1, #[trigger] there(k), of.2),
            ),
    ensures
        runs_batched_request(s, want.env, RequestInputWords::Rise(v), request, g),
{
    let ((from, n), run) = (
        input_step_range(request, g, s.picked_only),
        RequestInputWords::Rise(v),
    );
    assert forall|i: int| 0 <= i < n implies #[trigger] says_there(
        want.env,
        request.at(from + i, s.node.base),
        run,
        i,
        1,
    ) by {
        reveal(says_there);
        let t = of.0.place_leaf(there(i), reference_node_id(of.2.node.0));
        assert(t == rule_value::<O, R>(of.0, of.1, there(i), of.2));
        lemma_words_mean(t, want.cx);
        assert(t.words()[0] == v + i);
    }
    lemma_runs_row(s, want.env, run, request, g);
}

/// The same for a leaf that the rule gives by request. `w` are its words, the same at each of the
/// steps.
proof fn lemma_same_row<O: OpList, R: StepRule<O>>(
    of: (R, (ReqInput, u64), RuleLeaf),
    s: LeafWriteSpec,
    want: RunLeafValues,
    request: BatchedRequestAddedSteps,
    g: (int, int),
    there: spec_fn(int) -> Depth,
    w: &[u32],
)
    requires
        !of.2.by_place && s.elem_count == w@.len() && s.node.sub == 0,
        RequestInputWords::Same(w).covers(
            input_step_range(request, g, s.picked_only).1,
            w@.len() as int,
        ) && RequestInputWords::Same(w).numbers_fit_kind(
            s.kind,
            input_step_range(request, g, s.picked_only).1,
            w@.len() as int,
        ),
        forall|k: int|
            0 <= k < input_step_range(request, g, s.picked_only).1 ==> holds_words(
                of.0.request_leaf(
                    of.1.0,
                    of.1.1,
                    #[trigger] there(k),
                    reference_node_id(of.2.node.0),
                ),
                w@,
            ),
        forall|k: int|
            0 <= k < input_step_range(request, g, s.picked_only).1 ==> run_has_value(
                want,
                request.at(input_step_range(request, g, s.picked_only).0 + k, s.node.base),
                rule_value::<O, R>(of.0, of.1, #[trigger] there(k), of.2),
            ),
    ensures
        runs_batched_request(s, want.env, RequestInputWords::Same(w), request, g),
{
    let ((from, n), run) = (
        input_step_range(request, g, s.picked_only),
        RequestInputWords::Same(w),
    );
    assert forall|i: int| 0 <= i < n implies #[trigger] says_there(
        want.env,
        request.at(from + i, s.node.base),
        run,
        i,
        w@.len() as int,
    ) by {
        reveal(says_there);
        reveal(holds_words);
        let t = of.0.request_leaf(of.1.0, of.1.1, there(i), reference_node_id(of.2.node.0));
        assert(t == rule_value::<O, R>(of.0, of.1, there(i), of.2));
        lemma_words_mean(t, want.cx);
        assert forall|k: int| 0 <= k < w@.len() implies #[trigger] run.at(i, k) as real
            == t.meaning(want.cx)->0[k] by {
            assert(t.words()[k] == w@[k] as int);
        }
    }
    lemma_runs_row(s, want.env, run, request, g);
}

/// Leaf `x.0` of the rule at `x.2` steps of the batched request, from its step `x.1` on, each of
/// which has it: the position of each step, and what the leaf holds there.
proof fn lemma_rule_there<O: OpList, R: StepRule<O>>(
    rule: R,
    open: RuleLeaves,
    asked: (ReqInput, u64),
    request: BatchedRequestAddedSteps,
    want: RunLeafValues,
    at: spec_fn(int) -> Depth,
    x: (int, int, int),
)
    requires
        open.wf(R::links(rule.words())) && batched_request_ruled::<O, R>(
            rule,
            open,
            asked,
            request,
            want,
            at,
        ),
        0 <= x.0 < open.all().len() && 0 <= x.1 && 0 <= x.2 && x.1 + x.2 <= request.count,
        forall|k: int| 0 <= k < x.2 ==> open.all()[x.0].has(#[trigger] request.stage(x.1 + k)),
    ensures
        ({
            let (leaf, l) = (open.all()[x.0], R::links(rule.words()));
            &&& l.marks(
                reference_node_id(leaf.node.0),
                if leaf.by_place {
                    LeafDependence::ByPlace
                } else {
                    LeafDependence::ByRequestLocal
                },
            )
            &&& forall|k: int|
                0 <= k < x.2 ==> (#[trigger] at(x.1 + k))(l.input_edge)
                    == request.chain_steps_before + x.1
                    + k
                // The three edges of the links have the same depth, where the rule has a leaf.
            &&& forall|k: int|
                0 <= k < x.2 ==> (#[trigger] at(x.1 + k))(l.across) == request.chain_steps_before
                    + x.1 + k && at(x.1 + k)(l.within) == request.chain_steps_before + x.1 + k
            &&& forall|k: int|
                0 <= k < x.2 ==> run_has_value(
                    want,
                    request.at(x.1 + k, leaf.node),
                    rule_value::<O, R>(rule, asked, #[trigger] at(x.1 + k), leaf),
                )
        }),
{
    reveal(RuleLeaves::wf);
    reveal(RuleLeaf::right);
    reveal(batched_request_ruled);
    assert(open.all()[x.0].right(open.graph(), R::links(rule.words())));
    assert forall|k: int| 0 <= k < x.2 implies run_has_value(
        want,
        request.at(x.1 + k, open.all()[x.0].node),
        rule_value::<O, R>(rule, asked, #[trigger] at(x.1 + k), open.all()[x.0]),
    ) by {
        assert(open.all()[x.0].has(request.stage(x.1 + k)));
    }
}

/// The rule's leaf that input `s` takes, and the steps that the input covers: the first and how
/// many. `None`: the rule has no such leaf, or one of these steps does not have it.
fn leaf_there<'a>(
    open: &'a RuleLeaves,
    request: &BatchedRequestAddedSteps<'_>,
    s: &LeafWriteSpec,
    gives: (usize, usize),
) -> (r: Option<(Ghost<int>, &'a RuleLeaf, (usize, usize))>)
    requires
        gives.0 + gives.1 <= request.count,
    ensures
        r matches Some((j, x, (from, n))) ==> {
            &&& 0 <= j@ < open.all().len() && open.all()[j@] == *x && x.node == s.node.base && from
                + n <= request.count
            &&& (from as int, n as int) == input_step_range(
                *request,
                (gives.0 as int, gives.1 as int),
                s.picked_only,
            )
            &&& forall|k: int| 0 <= k < n ==> open.all()[j@].has(#[trigger] request.stage(from + k))
        },
{
    let (from, n) = if s.picked_only {
        gives
    } else {
        (0, request.count)
    };
    let (Ghost(j), x) = open.find(s.node.base)?;
    let inner = n == 0 || (n == 1 && from + 1 == request.count) || x.check_given_at_stage(
        request.inner,
    );
    let last = n == 0 || from + n < request.count || x.check_given_at_stage(request.last);
    if !inner || !last {
        return None;
    }
    Some((Ghost(j), x, (from, n)))
}

/// The first number of a position leaf at `n` steps, whose numbers rise by one from step to step.
/// `None`: the rule does not give it, or a number does not fit the column.
fn rise_from<O: OpList, R: StepRule<O>>(
    rule: &R,
    x: &RuleLeaf,
    on: &Depths,
    s: &LeafWriteSpec,
    n: usize,
    Ghost(there): Ghost<spec_fn(int) -> Depth>,
) -> (r: Option<u32>)
    requires
        R::links(rule.words()).marks(reference_node_id(x.node.0), LeafDependence::ByPlace),
        forall|k: int|
            0 <= k < n ==> on.agree_shifted_by(k, #[trigger] there(k), R::links(rule.words())),
    ensures
        r matches Some(v) ==> {
            &&& s.elem_count == 1 && RequestInputWords::Rise(v).covers(n as int, 1)
                && RequestInputWords::Rise(v).numbers_fit_kind(s.kind, n as int, 1)
            &&& forall|k: int|
                0 <= k < n ==> {
                    let t = rule.place_leaf(#[trigger] there(k), reference_node_id(x.node.0));
                    t.codec is Int && t.words() == seq![v + k]
                }
        },
{
    let v = rule.place_rises_exec(on, Ghost(there), x.node, n)?;
    let run = RequestInputWords::Rise(v);
    if s.elem_count != 1 || !run.check_covers_and_fits(s.kind, n, 1) {
        return None;
    }
    Some(v)
}

/// The words that a leaf by request has at each of `n` steps, as they were kept at the request's
/// admission. `None`: they were not kept, or one does not fit the column.
fn kept_at<'a, O: OpList, R: StepRule<O>>(
    kept: &'a KeptLeaves,
    x: &RuleLeaf,
    s: &LeafWriteSpec,
    n: usize,
    Ghost(of): Ghost<(R, (ReqInput, u64))>,
    Ghost(there): Ghost<spec_fn(int) -> Depth>,
) -> (r: Option<&'a [u32]>)
    requires
        kept.right::<O, R>(of.0, of.1.0, of.1.1),
    ensures
        r matches Some(w) ==> {
            &&& s.elem_count == w@.len() && RequestInputWords::Same(w).covers(
                n as int,
                w@.len() as int,
            ) && RequestInputWords::Same(w).numbers_fit_kind(s.kind, n as int, w@.len() as int)
            &&& forall|k: int|
                0 <= k < n ==> holds_words(
                    of.0.request_leaf(
                        of.1.0,
                        of.1.1,
                        #[trigger] there(k),
                        reference_node_id(x.node.0),
                    ),
                    w@,
                )
        },
{
    let (Ghost(j), w) = kept.find(x.node)?;
    if s.elem_count != w.len() || !RequestInputWords::Same(w).check_covers_and_fits(
        s.kind,
        n,
        w.len(),
    ) {
        return None;
    }
    proof {
        reveal(RequestInputWords::covers);
        reveal(KeptLeaves::right);
        assert forall|k: int| 0 <= k < n implies holds_words(
            of.0.request_leaf(of.1.0, of.1.1, #[trigger] there(k), reference_node_id(x.node.0)),
            w@,
        ) by {
            assert(holds_words(
                of.0.request_leaf(of.1.0, of.1.1, there(k), reference_node_id(kept.all()[j].0.0)),
                kept.all()[j].1,
            ));
        }
    }
    Some(w)
}

/// The run of a leaf that the rule gives. `None`: the rule has no run for it, a step that the input
/// covers does not have the leaf, or a number does not fit the column.
fn rule_run<'a, O: OpList, R: StepRule<O>>(
    rule: &R,
    open: &RuleLeaves,
    asked: (&Request, u64, &'a KeptLeaves),
    x: (&BatchedRequestAddedSteps<'_>, (usize, usize)),
    s: &LeafWriteSpec,
    Ghost(of): Ghost<(RunLeafValues, spec_fn(int) -> Depth)>,
) -> (r: Option<RequestInputWords<'a>>)
    requires
        open.wf(R::links(rule.words())) && rule.admits_ok(asked.0.den()) && asked.2.right::<O, R>(
            *rule,
            asked.0.den(),
            asked.1,
        ) && x.0.fits() && s.node.sub == 0,
        batched_request_ruled::<O, R>(*rule, *open, (asked.0.den(), asked.1), *x.0, of.0, of.1)
            && x.1.0 + x.1.1 <= x.0.count,
    ensures
        r matches Some(run) ==> runs_batched_request(
            *s,
            of.0.env,
            run,
            *x.0,
            (x.1.0 as int, x.1.1 as int),
        ),
{
    let (request, gives) = x;
    let ghost (want, at) = of;
    let ghost g = (gives.0 as int, gives.1 as int);
    let (Ghost(j), x, (from, n)) = leaf_there(open, request, s, gives)?;
    let ghost there = |k: int| at(from + k);
    let on = Depths {
        across: request.chain_steps_before + from as u64,
        within: request.chain_steps_before + from as u64,
        input: request.chain_steps_before + from as u64,
    };
    proof {
        lemma_rule_there::<O, R>(
            *rule,
            *open,
            (asked.0.den(), asked.1),
            *request,
            want,
            at,
            (j, from as int, n as int),
        );
        assert forall|k: int| 0 <= k < n implies on.agree_shifted_by(
            k,
            #[trigger] there(k),
            R::links(rule.words()),
        ) by {
            assert(there(k) == at(from + k));
        }
        assert forall|k: int| 0 <= k < n implies run_has_value(
            want,
            request.at(from + k, s.node.base),
            rule_value::<O, R>(*rule, (asked.0.den(), asked.1), #[trigger] there(k), *x),
        ) by {
            assert(there(k) == at(from + k));
        }
    }
    if x.by_place {
        let v = rise_from::<O, R>(rule, x, &on, s, n, Ghost(there))?;
        proof {
            lemma_rise_batched_request::<O, R>(
                (*rule, (asked.0.den(), asked.1), *x),
                *s,
                want,
                *request,
                g,
                there,
                v,
            );
        }
        Some(RequestInputWords::Rise(v))
    } else {
        let w = kept_at::<O, R>(
            asked.2,
            x,
            s,
            n,
            Ghost((*rule, (asked.0.den(), asked.1))),
            Ghost(there),
        )?;
        proof {
            lemma_same_row::<O, R>(
                (*rule, (asked.0.den(), asked.1), *x),
                *s,
                want,
                *request,
                g,
                there,
                w,
            );
        }
        Some(RequestInputWords::Same(w))
    }
}

/// **The runs from index `at` of the list on are those of the batched request**, one for each
/// input, except for input `late`.
#[verifier::opaque]
pub open spec fn runs_added(
    inputs: Seq<LeafWriteSpec>,
    late: Option<usize>,
    env: Env,
    runs: Seq<RequestInputWords<'_>>,
    at: int,
    request: BatchedRequestAddedSteps,
    gives: (int, int),
) -> bool {
    forall|x: int|
        0 <= x < inputs.len() && !is_late(late, x) ==> #[trigger] runs_batched_request(
            inputs[x],
            env,
            runs[at + x],
            request,
            gives,
        )
}

/// **Adds the runs of a batched request that the rule gives**, one for each input, in the inputs'
/// order. For input `to.1`, the tokens, it adds a placeholder, since their run comes from
/// `token_id_run`. `x.1`: the first of the steps that gives an output, and how many do. `false`: an
/// input has no run.
pub fn push_runs<'a, O: OpList, R: StepRule<O>>(
    out: &mut Vec<RequestInputWords<'a>>,
    rule: &R,
    open: &RuleLeaves,
    asked: (&Request, u64, &'a KeptLeaves),
    x: (&BatchedRequestAddedSteps<'a>, (usize, usize)),
    to: (&[LeafWriteSpec], Option<usize>),
    Ghost(of): Ghost<(RunLeafValues, spec_fn(int) -> Depth)>,
) -> (ok: bool)
    requires
        open.wf(R::links(rule.words())) && rule.admits_ok(asked.0.den()) && asked.2.right::<O, R>(
            *rule,
            asked.0.den(),
            asked.1,
        ) && x.0.fits(),
        batched_request_ruled::<O, R>(*rule, *open, (asked.0.den(), asked.1), *x.0, of.0, of.1)
            && x.1.0 + x.1.1 <= x.0.count,
    ensures
        old(out)@.is_prefix_of(final(out)@),
        ok ==> final(out)@.len() == old(out)@.len() + to.0@.len(),
        ok ==> runs_added(
            to.0@,
            to.1,
            of.0.env,
            final(out)@,
            old(out)@.len() as int,
            *x.0,
            (x.1.0 as int, x.1.1 as int),
        ),
{
    let ((inputs, late), (request, gives)) = (to, x);
    let ghost (want, at) = of;
    let ghost had = out@;
    let ghost g = (gives.0 as int, gives.1 as int);
    let mut x: usize = 0;
    while x < inputs.len()
        invariant
            g == (gives.0 as int, gives.1 as int),
            x <= inputs@.len() && to == (inputs, late) && out@.len() == had.len() + x && had == old(
                out,
            )@,
            forall|i: int| 0 <= i < had.len() ==> #[trigger] out@[i] == had[i],
            open.wf(R::links(rule.words())) && rule.admits_ok(asked.0.den()) && asked.2.right::<
                O,
                R,
            >(*rule, asked.0.den(), asked.1) && request.fits(),
            batched_request_ruled::<O, R>(
                *rule,
                *open,
                (asked.0.den(), asked.1),
                *request,
                want,
                at,
            ) && gives.0 + gives.1 <= request.count,
            forall|y: int|
                0 <= y < x && !is_late(late, y) ==> #[trigger] runs_batched_request(
                    inputs@[y],
                    want.env,
                    out@[had.len() + y],
                    *request,
                    g,
                ),
        decreases inputs@.len() - x,
    {
        let s = &inputs[x];
        let waits = match late {
            Some(y) => y == x,
            None => false,
        };
        let run = if waits {
            Some(RequestInputWords::Rise(0))
        } else if s.node.sub != 0 {
            None
        } else {
            rule_run::<O, R>(rule, open, asked, (request, gives), s, Ghost((want, at)))
        };
        let Some(run) = run else {
            assert(had.is_prefix_of(out@)) by {
                assert(had =~= out@.subrange(0, had.len() as int));
            }
            return false;
        };
        out.push(run);
        x += 1;
    }
    assert(had =~= out@.subrange(0, had.len() as int));
    assert(runs_added(inputs@, late, want.env, out@, had.len() as int, *request, g)) by {
        reveal(runs_added);
    }
    true
}

/// **The run of a table row that no request of the record uses.** The row runs no step, so the run
/// has no number.
pub fn empty_run<'a>(s: &LeafWriteSpec) -> (run: RequestInputWords<'a>)
    ensures
        forall|b: Batch, r: int, env: Env|
            b.requests@[r].count == 0 && b.requests@[r].emit_count() == 0 ==> #[trigger] run_right(
                b,
                *s,
                env,
                run,
                r,
            ),
{
    let run: RequestInputWords<'a> = RequestInputWords::Same(&[]);
    proof {
        reveal(run_right);
        reveal(RequestInputWords::covers);
        reveal(RequestInputWords::numbers_fit_kind);
    }
    run
}

} // verus!
