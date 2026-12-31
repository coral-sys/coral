//! One small run with a valuation that satisfies `Valued::ok`, the premise of what the block rule
//! says of its rounds: so those statements are not vacuous. The model has two layers, a context of
//! two prompt tokens, a block of three places and three rounds. Two requests, with prompts of one
//! and two tokens, share one graph and one step graph. Places are filled in the order 2, 0, 1.
//!
//! The model's ops are toys on exact numbers: attention adds up the places it sees and then a
//! number per place, the feed-forward passes its input on, and the head adds a number per token.
//! The run has no records and no device trace: it shows that the rule's own premises and a
//! valuation hold together, not that `reachable` of `coral_spec` holds of it.
mod controls;
mod token_ids;

#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use token_ids::*;
#[cfg(verus_keep_ghost)]
use crate::block::graph::*;
#[cfg(verus_keep_ghost)]
use crate::block::ops::*;
#[cfg(verus_keep_ghost)]
use crate::block::rule::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{GhostNamedTensor, RuleIx};
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, ReqInput, ReqSpec, RequestMap, Served, input_tokens};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{optimized_graph, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::lemma_lone_whole;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{run_taint, evaluation_context_of, Emission, Run};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The model
spec fn toy() -> BlockModel {
    BlockModel {
        context: 2,
        block: 3,
        vocab: 3,
        width: 1,
        layers: 2,
        attn_weight: 5,
        ffn_weight: 1,
    }
}

/// The mask is id 2; one more place is filled each round.
spec fn toy_unmask() -> UnmaskAttrs {
    UnmaskAttrs { places: 5, block: 3, vocab: 3, mask: 2, schedule: seq![1nat, 2, 3] }
}

/// The padding id 3 is outside the vocabulary.
#[verifier::opaque]
spec fn toy_params() -> BlockParams {
    BlockParams {
        context: 2,
        pad: 3,
        unmask: toy_unmask(),
        prompt_node: prompt_node(),
        ids_node: ids_node(),
        emit: unmask_node(toy()),
        early: true,
    }
}

/// Whether attention at place `i` sees place `j`: every place under a full mask, only `j <= i`
/// under a causal one.
spec fn sees(causal: bool, i: int, j: int) -> bool {
    !causal || j <= i
}

/// The sum of `x` over the first `n` places that place `i` sees and that are not padded.
#[verifier::opaque]
spec fn seen_sum(causal: bool, pad: nat, ids: Tensor, x: Tensor, i: int, n: nat) -> real
    decreases n,
{
    if n == 0 {
        0real
    } else {
        seen_sum(causal, pad, ids, x, i, (n - 1) as nat) + if sees(causal, i, n - 1) && ids[n - 1]
            != id_real(pad) {
            x[n - 1]
        } else {
            0real
        }
    }
}

spec fn toy_embed(ids: Tensor) -> Tensor {
    ids
}

#[verifier::opaque]
spec fn toy_attn(causal: bool, x: Tensor, w: Tensor, ids: Tensor) -> Tensor {
    Seq::new(5, |i: int| seen_sum(causal, 3, ids, x, i, 5) + w[i])
}

#[verifier::opaque]
spec fn toy_head(x: Tensor, w: Tensor) -> Tensor {
    Seq::new(9, |k: int| x[2 + k / 3] + w[k % 3])
}

/// The model's ops on inputs of the right shape: `x`, `y` and `z` are the first member of each
/// input.
spec fn toy_op(op: nat, x: Tensor, y: Tensor, z: Tensor) -> Tensor {
    if op == op_embed() {
        toy_embed(x)
    } else if op == op_attn() {
        toy_attn(false, x, y, z)
    } else if op == op_head() {
        toy_head(x, y)
    } else {
        x
    }
}

/// The exact policy: the rule's two ops, and the toys for the model's.
#[verifier::opaque]
spec fn toy_policy() -> OperatorSemantics {
    let a = toy_unmask();
    OperatorSemantics {
        exact: |op: OpId, ins: Seq<Seq<Tensor>>|
            if op.0 == op_unmask() {
                unmask_exact(a, ins[0][0], ins[1][0])
            } else if op.0 == op_ids() {
                ids_exact(ids_attrs(toy_params()), ins[0], ins[1])
            } else {
                Some(toy_op(op.0, ins[0][0], ins[1][0], ins[2][0]))
            },
        rel: |op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor|
            if op.0 == op_unmask() {
                ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1 && unmask_exact(
                    a,
                    ins[0][0],
                    ins[1][0],
                ) == Some(t)
            } else if op.0 == op_ids() {
                ins.len() == 2 && ids_exact(ids_attrs(toy_params()), ins[0], ins[1]) == Some(t)
            } else {
                t == toy_op(op.0, ins[0][0], ins[1][0], ins[2][0])
            },
    }
}

#[verifier::opaque]
spec fn toy_sem() -> Sem {
    Sem { policy: toy_policy(), codecs: no_codecs() }
}

spec fn no_laws() -> LawEnv {
    LawEnv {
        apply: |l: LawId, ns: IMap<GraphNodeId, GraphNode>, n: GraphNodeId| None,
        partition: |op: OpId, a: PartitionAxis, e: nat, ps: Seq<ISet<nat>>| None,
    }
}

spec fn toy_graph() -> OperatorGraph {
    block_graph(toy(), no_laws())
}

#[verifier::opaque]
spec fn toy_deployment() -> Deployment {
    Deployment {
        reference_graph: toy_graph(),
        cert: RewriteCert { rewrites: IMap::empty() },
        contracts: IMap::empty(),
        plans: Seq::empty(),
        devices: Seq::empty(),
    }
}

/// The weight of node `n`. Only the second attention layer and the head have numbers other than
/// zero.
#[verifier::opaque]
spec fn toy_weight(n: nat) -> Tensor {
    if n == 8 {
        seq![0real, 0real, 2real, 1real, 3real]
    } else if n == 12 {
        seq![0real, 1real, 0real]
    } else {
        zero_tensor(len_at(toy(), n))
    }
}

// ---------------------------------------------------------------- The run
spec fn prompt_of_request_a() -> Seq<u32> {
    seq![0u32]
}

spec fn prompt_of_request_b() -> Seq<u32> {
    seq![1u32, 0u32]
}

/// Step 0 is the load step; request A is steps 1 to 4, request B steps 5 to 9.
#[verifier::opaque]
spec fn toy_step_graph() -> StepGraph {
    StepGraph {
        steps: seq![weights_step()] + request_steps(1, 1, 3) + request_steps(5, 2, 3),
        group: prompt_edge(),
    }
}

/// The first step and the prompt of the request that owns step `s`.
spec fn owner(s: nat) -> (nat, Seq<u32>) {
    if s < 5 {
        (1, prompt_of_request_a())
    } else {
        (5, prompt_of_request_b())
    }
}

/// Step `s` as an offset into its request.
spec fn offset(s: nat) -> nat {
    (s - owner(s).0) as nat
}

spec fn is_prompt_step(s: nat) -> bool {
    1 <= s < 10 && offset(s) < owner(s).1.len()
}

spec fn toy_prompt_token(s: nat) -> Tensor {
    token_id_value(owner(s).1[offset(s) as int])
}

/// The blocks each request's rounds leave, the all-mask block first.
#[verifier::opaque]
spec fn toy_block(i: nat) -> Tensor {
    if i == 0 {
        seq![2real, 2real, 2real]
    } else if i == 1 {
        seq![2real, 2real, 1real]
    } else if i == 2 {
        seq![1real, 2real, 1real]
    } else {
        seq![1real, 1real, 1real]
    }
}

/// How many rounds of its request came before round step `s`.
spec fn rounds_done(s: nat) -> nat {
    (offset(s) - owner(s).1.len()) as nat
}

#[verifier::opaque]
spec fn toy_ids(s: nat) -> Tensor {
    padded(
        ids_attrs(toy_params()),
        Seq::new(owner(s).1.len(), |j: int| token_id_value(owner(s).1[j])),
    ) + toy_block(rounds_done(s))
}

#[verifier::opaque]
spec fn toy_hidden(s: nat, layers: nat) -> Tensor
    decreases layers,
{
    if layers == 0 {
        toy_embed(toy_ids(s))
    } else {
        toy_attn(false, toy_hidden(s, (layers - 1) as nat), toy_weight(4 * layers), toy_ids(s))
    }
}

/// The value node `n` has for round step `s`: its own, or a weight.
#[verifier::opaque]
spec fn round_value(s: nat, n: nat) -> Tensor {
    if n == 1 {
        toy_ids(s)
    } else if n == 3 {
        toy_hidden(s, 0)
    } else if n == 6 || n == 7 {
        toy_hidden(s, 1)
    } else if n == 10 || n == 11 {
        toy_hidden(s, 2)
    } else if n == 13 {
        toy_head(toy_hidden(s, 2), toy_weight(12))
    } else if n == 14 {
        toy_block(rounds_done(s) + 1)
    } else {
        toy_weight(n)
    }
}

#[verifier::opaque]
spec fn toy_value(id: ValueId) -> Tensor {
    if id.step.0 == 0 {
        toy_weight(id.node.base)
    } else if is_prompt_step(id.step.0) {
        toy_prompt_token(id.step.0)
    } else {
        round_value(id.step.0, id.node.base)
    }
}

/// The valuation: every value the graph has at each step.
#[verifier::opaque]
spec fn toy_env() -> Env {
    IMap::new(
        |id: ValueId|
            id.step.0 < 10 && id.node.sub == 0 && stage_has(
                toy(),
                toy_step_graph().steps[id.step.0 as int].stage,
                id.node,
            ),
        |id: ValueId| Outcome::Ok(toy_value(id)),
    )
}

/// The block read at round step `s`.
#[verifier::opaque]
spec fn toy_emission(s: nat) -> Emission {
    Emission {
        value: ValueId { step: StepId(s), node: unmask_node(toy()) },
        out: toy_block(rounds_done(s) + 1),
        invocation: 0,
        ..arbitrary()
    }
}

/// Three rounds of A and the first of B were read.
#[verifier::opaque]
spec fn toy_run() -> Run {
    Run {
        step_graph: toy_step_graph(),
        invocations: Seq::empty(),
        ingress: IMap::new(
            |id: ValueId| id.node == prompt_node() && is_prompt_step(id.step.0),
            |id: ValueId| toy_prompt_token(id.step.0),
        ),
        weights: IMap::new(|n: GraphNodeId| n.sub == 0, |n: GraphNodeId| toy_weight(n.base)),
        engine_fed: ISet::empty(),
        emitted: seq![toy_emission(2), toy_emission(7), toy_emission(3), toy_emission(4)],
        // The run has no device part: nothing here reads it.
        ..arbitrary()
    }
}

/// A request whose own steps are `lo` to `hi`: its prompt tokens, then its rounds.
spec fn toy_request(prompt: Seq<u32>, lo: nat, hi: nat) -> ReqSpec {
    ReqSpec {
        input: ReqInput {
            inputs: seq![GhostNamedTensor { name: "prompt"@, data: token_ids_tensor(prompt) }],
            params: Seq::empty(),
            rule: RuleIx(0),
        },
        resolved_seed: 0,
        base: 0,
        first_out: lo + prompt.len(),
        own: ISet::new(|s: StepId| lo <= s.0 < hi),
    }
}

#[verifier::opaque]
spec fn toy_requests() -> RequestMap {
    Map::empty().insert(ReqId(0), toy_request(prompt_of_request_a(), 1, 5)).insert(
        ReqId(1),
        toy_request(prompt_of_request_b(), 5, 10),
    )
}

/// The token ids of the block after `i` rounds.
spec fn toy_block_ids(i: nat) -> Seq<u32> {
    if i == 1 {
        seq![2u32, 2u32, 1u32]
    } else if i == 2 {
        seq![1u32, 2u32, 1u32]
    } else {
        seq![1u32, 1u32, 1u32]
    }
}

// ---------------------------------------------------------------- What the toy model computes
/// Under a full mask every place sees the same sum.
proof fn lemma_full_sum(pad: nat, ids: Tensor, x: Tensor, i: int, k: int, n: nat)
    ensures
        seen_sum(false, pad, ids, x, i, n) == seen_sum(false, pad, ids, x, k, n),
    decreases n,
{
    reveal_with_fuel(seen_sum, 2);
    if n > 0 {
        lemma_full_sum(pad, ids, x, i, k, (n - 1) as nat);
    }
}

/// The logits of the toy head: a number per place and a number per token, added to one sum.
spec fn toy_logits(sum: real) -> Tensor {
    seq![
        sum + 2real,
        sum + 3real,
        sum + 2real,
        sum + 1real,
        sum + 2real,
        sum + 1real,
        sum + 3real,
        sum + 4real,
        sum + 3real,
    ]
}

/// The toy logits pick token 1 at every place.
proof fn lemma_toy_tops(sum: real)
    ensures
        top(toy_unmask(), toy_logits(sum), 0) == 1,
        top(toy_unmask(), toy_logits(sum), 1) == 1,
        top(toy_unmask(), toy_logits(sum), 2) == 1,
{
    reveal_with_fuel(top_upto, 4);
}

/// The toy logits fill place 2 first, then 0, then 1.
proof fn lemma_toy_next(sum: real, i: nat)
    requires
        i < 3,
    ensures
        next_upto(toy_unmask(), toy_logits(sum), toy_block(i), 3) == if i == 0 {
            2int
        } else if i == 1 {
            0int
        } else {
            1int
        },
{
    reveal(toy_block);
    lemma_toy_tops(sum);
    reveal_with_fuel(next_upto, 4);
}

/// The toy block after `i` rounds has `i` places filled.
proof fn lemma_toy_filled(i: nat)
    requires
        i <= 3,
    ensures
        filled(2, toy_block(i)) == i,
{
    reveal(toy_block);
    reveal_with_fuel(filled_upto, 4);
}

/// One round of `unmask` on these logits fills one place.
proof fn lemma_toy_fill(sum: real, i: nat)
    requires
        i < 3,
    ensures
        fill(
            toy_unmask(),
            toy_logits(sum),
            toy_block(i),
            goal(toy_unmask().schedule, filled(2, toy_block(i))),
            3,
        ) =~= toy_block(i + 1),
{
    let a = toy_unmask();
    let b = toy_block(i);
    lemma_toy_filled(i);
    lemma_toy_filled(i + 1);
    lemma_toy_next(sum, i);
    lemma_toy_tops(sum);
    assert(goal(a.schedule, i) == i + 1) by {
        reveal_with_fuel(goal_upto, 4);
    }
    let j = next_upto(a, toy_logits(sum), b, 3);
    assert(b.update(j, id_real(1)) =~= toy_block(i + 1)) by {
        reveal(toy_block);
    }
    reveal_with_fuel(fill, 2);
}

proof fn lemma_toy_logits(s: nat) -> (sum: real)
    ensures
        round_value(s, 13) =~= toy_logits(sum),
{
    reveal(round_value);
    reveal(toy_attn);
    reveal(toy_head);
    reveal(toy_weight);
    reveal_with_fuel(toy_hidden, 2);
    let x = toy_hidden(s, 1);
    let ids = toy_ids(s);
    let sum = seen_sum(false, 3, ids, x, 2, 5);
    lemma_full_sum(3, ids, x, 2, 3, 5);
    lemma_full_sum(3, ids, x, 2, 4, 5);
    let h = toy_hidden(s, 2);
    assert(h[2] == sum + 2real && h[3] == sum + 1real && h[4] == sum + 3real);
    sum
}

proof fn lemma_toy_unmask_wf()
    ensures
        unmask_wf(toy_unmask()),
{
    reveal(unmask_wf);
}

/// The block after a round is `unmask` of that round's logits and ids.
proof fn lemma_toy_unmask(s: nat)
    requires
        rounds_done(s) < 3,
        owner(s).1.len() <= 2,
    ensures
        unmask_exact(toy_unmask(), round_value(s, 13), toy_ids(s)) == Some(round_value(s, 14)),
{
    let a = toy_unmask();
    let i = rounds_done(s);
    let ids = toy_ids(s);
    let sum = lemma_toy_logits(s);
    lemma_toy_fill(sum, i);
    lemma_toy_block_ids(i);
    assert(ids.len() == 5 && block_of(a, ids) =~= toy_block(i)) by {
        reveal(toy_ids);
        reveal(toy_params);
    }
    reveal(unmask_ins_ok);
    assert(round_value(s, 14) == toy_block(i + 1)) by {
        reveal(round_value);
    }
}

proof fn lemma_toy_unmask_at_first_round()
    ensures
        unmask_exact(toy_unmask(), round_value(2, 13), toy_ids(2)) == Some(toy_block(1)),
{
    reveal(round_value);
    lemma_toy_unmask(2);
}

// ---------------------------------------------------------------- The graph and the step graph
/// Without a rewrite the optimized graph has the model graph's nodes, and no others.
proof fn lemma_toy_optimized_graph()
    ensures
        ({
            let g = optimized_graph(toy_deployment());
            &&& forall|n: GraphNodeId| #[trigger] g.nodes.contains_key(n) <==> has_node(toy(), n)
            &&& forall|n: GraphNodeId|
                has_node(toy(), n) ==> #[trigger] g.nodes[n] == node_at(toy(), n.base)
            &&& g.kinds == toy_graph().kinds
            &&& g.padding == no_padding()
            &&& forall|st: StageId| #[trigger] g.stages.contains_key(st) <==> st.0 <= 2
            &&& forall|st: StageId, n: GraphNodeId|
                st.0 <= 2 ==> (#[trigger] g.stages[st].contains(n) <==> n.sub == 0 && stage_has(
                    toy(),
                    st,
                    n,
                ))
            &&& forall|id: ValueId|
                id.node.sub == 0 ==> #[trigger] (g.lens)(id) == len_at(toy(), id.node.base)
        }),
{
    reveal(node_at);
    reveal(toy_deployment);
    reveal(block_graph);
    reveal(expand);
    reveal(expand_base);
    let d = toy_deployment();
    let g = optimized_graph(d);
    assert forall|n: GraphNodeId| #[trigger] g.nodes.contains_key(n) <==> has_node(toy(), n) by {
        if d.reference_graph.nodes.contains_key(base_id(n)) {
            assert(!is_slice_node(d.reference_graph, d.cert, base_id(n), n)) by {
                if slice_wanted(
                    d.reference_graph,
                    d.cert,
                    base_id(n),
                    slice_op_of(d.cert, base_id(n), n),
                ) {
                    let (c, i, k) = choose|c: GraphNodeId, i: int, k: int| #[trigger]
                        slice_use(
                            d.reference_graph,
                            d.cert,
                            c,
                            i,
                            k,
                            base_id(n),
                            slice_op_of(d.cert, base_id(n), n),
                        );
                    assert(partition_ops_of(d.reference_graph, d.cert, c) is None);
                }
            }
            if n.sub == 0 {
                assert(base_id(n) == n);
            }
        }
    }
    assert forall|n: GraphNodeId| has_node(toy(), n) implies #[trigger] g.nodes[n] == node_at(
        toy(),
        n.base,
    ) by {
        assert(base_id(n) == n);
        assert(g.nodes.contains_key(n));
        let nd = node_at(toy(), n.base);
        assert(g.nodes[n] == rewire(d.cert, n, n, nd));
        assert(rewire(d.cert, n, n, nd).inputs =~= nd.inputs);
    }
}

proof fn lemma_toy_step_graph()
    ensures
        toy_step_graph().steps.len() == 10,
        toy_step_graph().steps[0] == weights_step(),
        holds_request(toy_step_graph(), 1, 1, 3),
        holds_request(toy_step_graph(), 5, 2, 3),
        forall|s: nat|
            1 <= s < 10 ==> #[trigger] toy_step_graph().steps[s as int] == request_step(
                owner(s).0,
                owner(s).1.len(),
                offset(s),
            ),
{
    reveal(toy_step_graph);
    let d = toy_step_graph();
    assert forall|j: nat| j < 4 implies d.steps[(1 + j) as int] == #[trigger] request_step(
        1,
        1,
        j,
    ) by {}
    assert forall|j: nat| j < 5 implies d.steps[(5 + j) as int] == #[trigger] request_step(
        5,
        2,
        j,
    ) by {}
    assert forall|s: nat| 1 <= s < 10 implies #[trigger] d.steps[s as int] == request_step(
        owner(s).0,
        owner(s).1.len(),
        offset(s),
    ) by {
        if s < 5 {
            assert(d.steps[(1 + offset(s)) as int] == request_step(1, 1, offset(s)));
        } else {
            assert(d.steps[(5 + offset(s)) as int] == request_step(5, 2, offset(s)));
        }
    }
}

proof fn lemma_toy_step_graph_wf()
    ensures
        step_graph_wf(toy_step_graph()),
{
    let d = toy_step_graph();
    lemma_toy_step_graph();
    assert forall|i: int, e: EdgeId|
        0 <= i < 10 && #[trigger] d.steps[i].parents.contains_key(e) implies d.steps[i].parents[e].0
        < i by {
        if i > 0 {
            assert(d.steps[i as nat as int] == request_step(
                owner(i as nat).0,
                owner(i as nat).1.len(),
                offset(i as nat),
            ));
        }
    }
    assert forall|i: int| 0 <= i < 10 implies (#[trigger] d.steps[i]).last == StepId(i as nat) by {
        if i > 0 {
            assert(d.steps[i as nat as int] == request_step(
                owner(i as nat).0,
                owner(i as nat).1.len(),
                offset(i as nat),
            ));
        }
    }
    lemma_lone_whole(d);
}

/// What step `s` is.
proof fn lemma_toy_step(s: nat)
    requires
        1 <= s < 10,
    ensures
        toy_step_graph().steps.len() == 10,
        toy_step_graph().steps[s as int] == request_step(owner(s).0, owner(s).1.len(), offset(s)),
        toy_step_graph().steps[s as int].stage == if is_prompt_step(s) {
            prompt_stage()
        } else {
            round_stage()
        },
{
    lemma_toy_step_graph();
}

/// No value that the valuation has is a fault.
proof fn lemma_toy_env_ok(id: ValueId)
    requires
        toy_env().contains_key(id),
    ensures
        toy_env()[id] == Outcome::Ok(toy_value(id)),
{
    reveal(toy_env);
}

/// What a round step of the toy step graph reads across steps.
proof fn lemma_toy_windows(s: nat)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
    ensures
        window_steps(toy_step_graph(), StepId(s), whole_prompt()) =~= Seq::new(
            owner(s).1.len(),
            |j: int| StepId((owner(s).0 + j) as nat),
        ),
        window_steps(toy_step_graph(), StepId(s), round_before()) =~= if rounds_done(s) == 0 {
            Seq::empty()
        } else {
            seq![StepId((s - 1) as nat)]
        },
        window_steps(toy_step_graph(), StepId(s), load_step()) =~= seq![StepId(0)],
{
    lemma_toy_step_graph();
    let i = rounds_done(s);
    if s < 5 {
        lemma_round_windows(toy_step_graph(), 1, 1, 3, i);
        assert(1 + 1 + i == s);
    } else {
        lemma_round_windows(toy_step_graph(), 5, 2, 3, i);
        assert(5 + 2 + i == s);
    }
}

// ---------------------------------------------------------------- The valuation
/// The nodes that node `n` reads, in order: weights at the load step, others at its own round. The
/// ids node reads other steps.
spec fn toy_srcs(n: nat) -> Seq<nat> {
    if n == 3 {
        seq![1nat, 2]
    } else if n == 6 {
        seq![3nat, 4, 1]
    } else if n == 7 {
        seq![6nat, 5]
    } else if n == 10 {
        seq![7nat, 8, 1]
    } else if n == 11 {
        seq![10nat, 9]
    } else if n == 13 {
        seq![11nat, 12]
    } else if n == 14 {
        seq![13nat, 1]
    } else {
        Seq::empty()
    }
}

/// Node `m`, read from the step that has it.
spec fn toy_input(m: nat) -> Input {
    if is_weight(toy(), m) {
        at_load(m)
    } else {
        at_now(m)
    }
}

/// The value of node `m` that round `s` reads: a weight at the load step, else its own.
spec fn toy_source(s: nat, m: nat) -> ValueId {
    ValueId {
        step: StepId(
            if is_weight(toy(), m) {
                0
            } else {
                s
            },
        ),
        node: node(m),
    }
}

/// The table row of node `n`, spelled out, for the nodes up to the end of the first layer.
proof fn lemma_toy_srcs_low(n: nat)
    requires
        2 <= n < 8,
    ensures
        node_at(toy(), n).inputs =~= Seq::new(
            toy_srcs(n).len(),
            |i: int| toy_input(toy_srcs(n)[i]),
        ),
{
    reveal(node_at);
}

/// `lemma_toy_srcs_low` for the nodes from the second layer on.
proof fn lemma_toy_srcs_high(n: nat)
    requires
        8 <= n < 15,
    ensures
        node_at(toy(), n).inputs =~= Seq::new(
            toy_srcs(n).len(),
            |i: int| toy_input(toy_srcs(n)[i]),
        ),
{
    reveal(node_at);
}

/// The table row of every node but the first two.
proof fn lemma_toy_srcs(n: nat)
    requires
        2 <= n < 15,
    ensures
        node_at(toy(), n).inputs =~= Seq::new(
            toy_srcs(n).len(),
            |i: int| toy_input(toy_srcs(n)[i]),
        ),
{
    if n < 8 {
        lemma_toy_srcs_low(n);
    } else {
        lemma_toy_srcs_high(n);
    }
}

/// Every source is a node.
proof fn lemma_toy_srcs_range(n: nat)
    ensures
        forall|i: int| 0 <= i < toy_srcs(n).len() ==> 1 <= #[trigger] toy_srcs(n)[i] < 15,
{
}

/// Round `s` has a value for node `m` to read.
proof fn lemma_toy_now(s: nat, m: nat)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
        1 <= m < 15,
    ensures
        toy_env().contains_key(toy_source(s, m)),
        ok_value(toy_env()[toy_source(s, m)]) == round_value(s, m),
{
    reveal(toy_env);
    reveal(toy_value);
    lemma_toy_step(s);
    lemma_toy_step_graph();
    if is_weight(toy(), m) {
        reveal(round_value);
    }
}

/// The values of nodes `srcs` at round `s`, each the one member of its input.
spec fn toy_inputs(s: nat, srcs: Seq<nat>) -> Seq<Seq<Tensor>> {
    Seq::new(srcs.len(), |i: int| seq![round_value(s, srcs[i])])
}

/// The tensors node `n` reads at step `s`, under the valuation.
#[verifier::opaque]
spec fn toy_in(s: nat, n: nat) -> Seq<Seq<Tensor>> {
    ok_values(
        toy_env(),
        input_ids(
            optimized_graph(toy_deployment()),
            toy_step_graph(),
            ValueId { step: StepId(s), node: node(n) },
        ),
    )
}

/// The valuation has every value node `n` reads at step `s`.
#[verifier::opaque]
spec fn toy_known(s: nat, n: nat) -> bool {
    let ids = input_ids(
        optimized_graph(toy_deployment()),
        toy_step_graph(),
        ValueId { step: StepId(s), node: node(n) },
    );
    forall|i: int, j: int|
        0 <= i < ids.len() && 0 <= j < ids[i].len() ==> toy_env().contains_key(#[trigger] ids[i][j])
}

/// A node reads the values of its sources.
proof fn lemma_toy_reads(s: nat, n: nat)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
        2 <= n < 15,
    ensures
        toy_known(s, n),
        toy_in(s, n) == toy_inputs(s, toy_srcs(n)),
{
    reveal(toy_in);
    reveal(toy_known);
    let g = optimized_graph(toy_deployment());
    let srcs = toy_srcs(n);
    lemma_toy_optimized_graph();
    lemma_window_now(toy_step_graph(), StepId(s));
    lemma_toy_windows(s);
    lemma_toy_srcs(n);
    lemma_toy_srcs_range(n);
    assert(has_node(toy(), node(n)));
    assert(g.nodes[node(n)] == node_at(toy(), n));
    let ids = input_ids(
        optimized_graph(toy_deployment()),
        toy_step_graph(),
        ValueId { step: StepId(s), node: node(n) },
    );
    assert(ids.len() == srcs.len());
    assert forall|i: int| 0 <= i < srcs.len() implies (#[trigger] ids[i]) =~= seq![
        toy_source(s, srcs[i]),
    ] by {
        assert(g.nodes[node(n)].inputs[i] == toy_input(srcs[i]));
    }
    assert forall|i: int| 0 <= i < srcs.len() implies toy_env().contains_key((#[trigger] ids[i])[0])
        && ok_value(toy_env()[ids[i][0]]) == round_value(s, srcs[i]) by {
        assert(ids[i][0] == toy_source(s, srcs[i]));
        lemma_toy_now(s, srcs[i]);
    }
    assert(ok_values(toy_env(), ids) =~~= toy_inputs(s, srcs));
}

/// Every toy block holds ids.
proof fn lemma_toy_block_ids(i: nat)
    ensures
        all_ids(toy_block(i), 3),
        toy_block(i).len() == 3,
{
    reveal(toy_block);
    reveal(all_ids);
    reveal(is_id);
    let b = toy_block(i);
    assert forall|j: int| 0 <= j < 3 implies is_id(#[trigger] b[j], 3) by {
        assert(b[j] == id_real(2) || b[j] == id_real(1));
    }
}

/// The op of node `n`.
spec fn toy_node_op(n: nat) -> nat {
    if n == 3 {
        op_embed()
    } else if n == 6 || n == 10 {
        op_attn()
    } else if n == 7 || n == 11 {
        op_ffn()
    } else if n == 13 {
        op_head()
    } else {
        op_unmask()
    }
}

/// The embedding and the feed-forward pass their input on.
proof fn lemma_toy_pass(s: nat, n: nat)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
        n == 3 || n == 7 || n == 11,
    ensures
        (toy_policy().rel)(OpId(toy_node_op(n)), toy_inputs(s, toy_srcs(n)), round_value(s, n)),
{
    reveal(round_value);
    reveal(toy_policy);
    let ov = toy_inputs(s, toy_srcs(n));
    assert(ov.len() == toy_srcs(n).len() && ov[0] == seq![round_value(s, toy_srcs(n)[0])]);
    reveal_with_fuel(toy_hidden, 1);
}

/// Attention adds up what it sees.
proof fn lemma_toy_attends(s: nat, n: nat)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
        n == 6 || n == 10,
    ensures
        (toy_policy().rel)(OpId(toy_node_op(n)), toy_inputs(s, toy_srcs(n)), round_value(s, n)),
{
    reveal(round_value);
    reveal(toy_policy);
    let ov = toy_inputs(s, toy_srcs(n));
    assert(ov.len() == toy_srcs(n).len() && ov[0] == seq![round_value(s, toy_srcs(n)[0])]);
    reveal_with_fuel(toy_hidden, 2);
}

/// The head adds a number per token.
proof fn lemma_toy_heads(s: nat, n: nat)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
        n == 13,
    ensures
        (toy_policy().rel)(OpId(toy_node_op(n)), toy_inputs(s, toy_srcs(n)), round_value(s, n)),
{
    reveal(round_value);
    reveal(toy_policy);
    let ov = toy_inputs(s, toy_srcs(n));
    assert(ov.len() == toy_srcs(n).len() && ov[0] == seq![round_value(s, toy_srcs(n)[0])]);
}

/// `unmask` leaves the next block.
proof fn lemma_toy_unmasks(s: nat, n: nat)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
        n == 14,
    ensures
        (toy_policy().rel)(OpId(toy_node_op(n)), toy_inputs(s, toy_srcs(n)), round_value(s, n)),
{
    reveal(round_value);
    reveal(toy_policy);
    let ov = toy_inputs(s, toy_srcs(n));
    assert(ov.len() == toy_srcs(n).len() && ov[0] == seq![round_value(s, toy_srcs(n)[0])]);
    lemma_toy_unmask(s);
}

/// Node `n`'s value at round `s` is its op applied to the values it reads.
proof fn lemma_toy_op(s: nat, n: nat)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
        1 <= n < 15,
        !is_weight(toy(), n),
    ensures
        toy_known(s, n),
        (toy_policy().rel)(node_at(toy(), n).op, toy_in(s, n), round_value(s, n)),
{
    if n == 1 {
        lemma_toy_ids_op(s);
    } else {
        assert(node_at(toy(), n).op == OpId(toy_node_op(n)) && toy_srcs(n).len() > 0) by {
            reveal(node_at);
        }
        lemma_toy_reads(s, n);
        if n == 3 || n == 7 || n == 11 {
            lemma_toy_pass(s, n);
        } else if n == 6 || n == 10 {
            lemma_toy_attends(s, n);
        } else if n == 13 {
            lemma_toy_heads(s, n);
        } else {
            lemma_toy_unmasks(s, n);
        }
    }
}

proof fn lemma_toy_ids_op(s: nat)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
    ensures
        toy_known(s, 1),
        (toy_policy().rel)(node_at(toy(), 1).op, toy_in(s, 1), round_value(s, 1)),
{
    reveal(node_at);
    reveal(round_value);
    reveal(toy_policy);
    lemma_toy_ids(s);
}

/// The values the ids node reads: its request's prompt tokens, and the block of the round before,
/// if there is one.
proof fn lemma_toy_ids_reads(s: nat)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
    ensures
        ({
            let ids = input_ids(
                optimized_graph(toy_deployment()),
                toy_step_graph(),
                ValueId { step: StepId(s), node: node(1) },
            );
            &&& ids.len() == 2
            &&& ids[0] =~= Seq::new(
                owner(s).1.len(),
                |j: int| ValueId { step: StepId((owner(s).0 + j) as nat), node: prompt_node() },
            )
            &&& ids[1] =~= blocks_before(s)
        }),
{
    reveal(toy_in);
    let g = optimized_graph(toy_deployment());
    lemma_toy_optimized_graph();
    lemma_toy_windows(s);
    assert(has_node(toy(), node(1)));
    assert(g.nodes[node(1)].inputs =~= seq![
        Input { source: prompt_node(), window: whole_prompt() },
        Input { source: unmask_node(toy()), window: round_before() },
    ]) by {
        reveal(node_at);
    }
}

/// The tensors the ids node reads.
spec fn toy_ids_in(s: nat) -> Seq<Seq<Tensor>> {
    seq![
        Seq::new(owner(s).1.len(), |j: int| token_id_value(owner(s).1[j])),
        if rounds_done(s) == 0 {
            Seq::empty()
        } else {
            seq![toy_block(rounds_done(s))]
        },
    ]
}

/// The valuation has the prompt tokens of the request that owns step `s`.
proof fn lemma_toy_prompt_in(s: nat, ids: Seq<ValueId>)
    requires
        1 <= s < 10,
        ids == Seq::new(
            owner(s).1.len(),
            |j: int| ValueId { step: StepId((owner(s).0 + j) as nat), node: prompt_node() },
        ),
    ensures
        forall|j: int| 0 <= j < ids.len() ==> toy_env().contains_key(#[trigger] ids[j]),
        ids.map_values(|id: ValueId| ok_value(toy_env()[id])) =~= toy_ids_in(s)[0],
{
    assert forall|j: int| 0 <= j < ids.len() implies toy_env().contains_key(#[trigger] ids[j])
        && ok_value(toy_env()[ids[j]]) == token_id_value(owner(s).1[j]) by {
        lemma_toy_prompt_token(s, j);
    }
}

/// The ids node reads the prompt tokens and the block of the round before.
proof fn lemma_toy_ids_in(s: nat)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
    ensures
        toy_known(s, 1),
        toy_in(s, 1) == toy_ids_in(s),
{
    let env = toy_env();
    let ids = input_ids(
        optimized_graph(toy_deployment()),
        toy_step_graph(),
        ValueId { step: StepId(s), node: node(1) },
    );
    lemma_toy_ids_reads(s);
    if rounds_done(s) > 0 {
        lemma_toy_before(s);
    }
    lemma_toy_prompt_in(s, ids[0]);
    assert(toy_known(s, 1)) by {
        reveal(toy_known);
    }
    let ov = ok_values(env, ids);
    assert(ov[0] =~= ids[0].map_values(|id: ValueId| ok_value(env[id])));
    assert(ov[1] =~= toy_ids_in(s)[1]);
    assert(ov =~= toy_ids_in(s));
    reveal(toy_in);
}

/// The ids of a round are the prompt and the block that the round before left, or masks at the
/// first round.
proof fn lemma_toy_ids(s: nat)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
    ensures
        toy_known(s, 1),
        toy_in(s, 1).len() == 2,
        ids_exact(ids_attrs(toy_params()), toy_in(s, 1)[0], toy_in(s, 1)[1]) == Some(toy_ids(s)),
{
    lemma_toy_ids_in(s);
    lemma_toy_block_ids(rounds_done(s));
    let a = ids_attrs(toy_params());
    let v = toy_ids_in(s);
    assert(a.context == 2 && a.block == 3 && a.mask == 2) by {
        reveal(toy_params);
    }
    assert(started_from(a, v[1]) =~= toy_block(rounds_done(s))) by {
        reveal(toy_block);
    }
    assert(prompt_tokens_fit(a, v[0])) by {
        reveal(prompt_tokens_fit);
    }
    reveal(toy_ids);
}

/// The block a round reads: the one of the round before, if there is one.
spec fn blocks_before(s: nat) -> Seq<ValueId> {
    if rounds_done(s) == 0 {
        Seq::empty()
    } else {
        seq![ValueId { step: StepId((s - 1) as nat), node: unmask_node(toy()) }]
    }
}

/// Prompt token `j` of the request that owns step `s`.
proof fn lemma_toy_prompt_token(s: nat, j: int)
    requires
        1 <= s < 10,
        0 <= j < owner(s).1.len(),
    ensures
        ({
            let id = ValueId { step: StepId((owner(s).0 + j) as nat), node: prompt_node() };
            toy_env().contains_key(id) && ok_value(toy_env()[id]) == token_id_value(owner(s).1[j])
        }),
{
    reveal(toy_env);
    reveal(toy_value);
    let w = (owner(s).0 + j) as nat;
    assert(owner(w) == owner(s) && offset(w) == j && is_prompt_step(w));
    lemma_toy_step(w);
}

/// The block that round step `s` reads is the one that the round before it left.
proof fn lemma_toy_before(s: nat)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
        rounds_done(s) > 0,
    ensures
        toy_env().contains_key(blocks_before(s)[0]),
        ok_value(toy_env()[blocks_before(s)[0]]) == toy_block(rounds_done(s)),
{
    let before = (s - 1) as nat;
    assert(owner(before) == owner(s) && !is_prompt_step(before) && rounds_done(before) + 1
        == rounds_done(s));
    lemma_toy_now(before, 14);
    reveal(round_value);
}

/// The toy run as core reads it.
#[verifier::opaque]
spec fn toy_world() -> EvaluationContext {
    evaluation_context_of(toy_sem(), toy_deployment(), toy_run())
}

/// A computed value is locally valid.
proof fn lemma_toy_computed(id: ValueId, faults: ISet<ValueId>)
    requires
        toy_env().contains_key(id),
        1 <= id.step.0 < 10,
        !is_prompt_step(id.step.0),
    ensures
        node_ok(toy_world(), faults, toy_env(), id),
{
    reveal(toy_node_ok);
    reveal(toy_env);
    reveal(toy_run);
    reveal(block_graph);
    reveal(toy_world);
    reveal(toy_sem);
    let (s, n) = (id.step.0, id.node.base);
    lemma_toy_optimized_graph();
    lemma_toy_step(s);
    assert(id.node == node(n) && 1 <= n < 15 && !is_weight(toy(), n));
    lemma_toy_op(s, n);
    reveal(toy_in);
    reveal(toy_known);
    lemma_toy_len(id);
    lemma_toy_env_ok(id);
    assert(toy_value(id) == round_value(s, n)) by {
        reveal(toy_value);
    }
    let ids = input_ids(
        optimized_graph(toy_deployment()),
        toy_step_graph(),
        ValueId { step: StepId(s), node: node(n) },
    );
    assert forall|i: int, j: int| 0 <= i < ids.len() && 0 <= j < ids[i].len() implies (
    #[trigger] toy_env()[ids[i][j]]) is Ok by {
        lemma_toy_env_ok(ids[i][j]);
    }
    assert(op_kind(node_at(toy(), n).op) is Continuous || op_kind(node_at(toy(), n).op) is Discrete)
        by {
        reveal(node_at);
    }
    lemma_toy_node_ok(toy(), n);
}

/// A leaf value is locally valid.
proof fn lemma_toy_given(id: ValueId, faults: ISet<ValueId>)
    requires
        toy_env().contains_key(id),
        id.step.0 == 0 || is_prompt_step(id.step.0),
    ensures
        node_ok(toy_world(), faults, toy_env(), id),
{
    reveal(toy_env);
    reveal(node_at);
    reveal(toy_value);
    reveal(round_value);
    reveal(toy_run);
    reveal(block_graph);
    reveal(toy_world);
    let s = id.step.0;
    lemma_toy_optimized_graph();
    lemma_toy_len(id);
    lemma_toy_env_ok(id);
    if s > 0 {
        lemma_toy_step(s);
    } else {
        assert(toy_step_graph().steps[0] == weights_step() && toy_step_graph().steps.len() == 10)
            by {
            lemma_toy_step_graph();
        }
    }
    lemma_toy_node_ok(toy(), id.node.base);
}

/// The valuation explains the run without a fault.
proof fn lemma_toy_explains(faults: ISet<ValueId>)
    ensures
        explains(toy_world(), faults, toy_env()),
{
    reveal(toy_env);
    assert forall|id: ValueId| #[trigger] toy_env().contains_key(id) implies node_ok(
        toy_world(),
        faults,
        toy_env(),
        id,
    ) by {
        let s = id.step.0;
        if s > 0 && !is_prompt_step(s) {
            lemma_toy_computed(id, faults);
        } else {
            lemma_toy_given(id, faults);
        }
    }
}

/// The hidden values have one element per place.
proof fn lemma_toy_hidden_len(s: nat)
    requires
        1 <= s < 10,
    ensures
        toy_ids(s).len() == 5,
        toy_hidden(s, 0).len() == 5,
        toy_hidden(s, 1).len() == 5,
        toy_hidden(s, 2).len() == 5,
{
    reveal(toy_ids);
    reveal(toy_attn);
    reveal(toy_block);
    reveal(toy_params);
    reveal_with_fuel(toy_hidden, 2);
}

proof fn lemma_toy_len(id: ValueId)
    requires
        toy_env().contains_key(id),
    ensures
        toy_value(id).len() == len_at(toy(), id.node.base),
{
    reveal(toy_env);
    reveal(toy_value);
    reveal(round_value);
    reveal(toy_head);
    reveal(toy_weight);
    reveal(toy_block);
    reveal(len_at);
    let (s, n) = (id.step.0, id.node.base);
    if s > 0 {
        lemma_toy_step(s);
        if !is_prompt_step(s) {
            lemma_toy_hidden_len(s);
            assert(1 <= n < 15);
            assert(len_at(toy(), 3) == 5 && len_at(toy(), 6) == 5 && len_at(toy(), 7) == 5
                && len_at(toy(), 10) == 5 && len_at(toy(), 11) == 5) by (compute);
            assert(len_at(toy(), 8) == 5 && len_at(toy(), 12) == 3 && len_at(toy(), 13) == 9)
                by (compute);
        }
    } else {
        assert(toy_step_graph().steps[0] == weights_step()) by {
            lemma_toy_step_graph();
        }
        assert(is_weight(toy(), n));
        assert(len_at(toy(), 8) == 5 && len_at(toy(), 12) == 3) by (compute);
    }
}

// ---------------------------------------------------------------- The rule's premises
/// The rule's parameters match the toy graph.
proof fn lemma_toy_params()
    ensures
        block_params_ok(toy_deployment(), toy_policy(), toy_params()),
        operator_graph_wf(toy_deployment().reference_graph),
{
    reveal(node_at);
    reveal(toy_policy);
    reveal(toy_deployment);
    reveal(block_graph);
    reveal(toy_params);
    lemma_block_graph_wf(toy(), no_laws());
    let d = toy_deployment();
    let p = toy_params();
    reveal(shape_ok);
    reveal(emit_shape);
    reveal(ids_shape);
    reveal(op_is_unmask);
    reveal(op_is_ids);
    lemma_toy_unmask_wf();
    assert(d.reference_graph.nodes[p.ids_node].inputs =~= seq![
        Input { source: p.prompt_node, window: whole_prompt() },
        Input { source: p.emit, window: round_before() },
    ]);
}

/// Round step `s` belongs to the request that owns it, and reads that request's prompt.
proof fn lemma_toy_round(s: nat)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
    ensures
        is_round(toy_run(), StepId(s)),
        parent(toy_step_graph(), StepId(s), round_edge()) == if rounds_done(s) == 0 {
            None::<StepId>
        } else {
            Some(StepId((s - 1) as nat))
        },
        parent(toy_step_graph(), StepId(s), prompt_edge()) == Some(
            StepId((owner(s).0 + owner(s).1.len() - 1) as nat),
        ),
{
    lemma_toy_step(s);
    assert(toy_run().step_graph == toy_step_graph()) by {
        reveal(toy_run);
    }
}

/// The toy run as served.
#[verifier::opaque]
spec fn toy_served() -> Served {
    Served { sem: toy_sem(), d: toy_deployment(), r: toy_run(), m: toy_requests() }
}

/// Round step `s` reads the prompt of the request that owns it.
proof fn lemma_toy_prompt(s: nat, q: ReqInput)
    requires
        1 <= s < 10,
        !is_prompt_step(s),
        q.inputs.len() == 1,
        q.inputs[0].data == token_ids_tensor(owner(s).1),
    ensures
        reads_prompt(toy_served(), toy_params(), q, StepId(s)),
{
    reveal(toy_run);
    reveal(toy_served);
    reveal(toy_params);
    reveal(reads_prompt);
    lemma_toy_windows(s);
    let cx = toy_served().sem.codecs;
    let words = owner(s).1;
    let ws = window_steps(toy_step_graph(), StepId(s), whole_prompt());
    lemma_token_id_row(words, 0, cx);
    assert(input_tokens(q).len() == words.len());
    assert forall|j: int| 0 <= j < ws.len() implies toy_run().ingress.contains_key(
        ValueId { step: #[trigger] ws[j], node: prompt_node() },
    ) && input_tokens(q)[j].meaning(cx) == Some(
        toy_run().ingress[ValueId { step: ws[j], node: prompt_node() }],
    ) by {
        let w = (owner(s).0 + j) as nat;
        assert(owner(w) == owner(s) && offset(w) == j && is_prompt_step(w));
        lemma_token_id_row(words, j, cx);
    }
}

/// Each of the two requests starts its own rounds.
proof fn lemma_toy_starts()
    ensures
        starts_ok(toy_served(), toy_params(), toy_requests()[ReqId(0)]),
        starts_ok(toy_served(), toy_params(), toy_requests()[ReqId(1)]),
{
    reveal(toy_served);
    reveal(toy_requests);
    let m = toy_requests();
    assert(toy_run().step_graph == toy_step_graph()) by {
        reveal(toy_run);
    }
    lemma_toy_round(2);
    lemma_toy_round(7);
    lemma_toy_prompt(2, m[ReqId(0)].input);
    lemma_toy_prompt(7, m[ReqId(1)].input);
}

/// The toy run with its valuation.
#[verifier::opaque]
spec fn toy_valued() -> Valued {
    Valued { w: toy_served(), p: toy_params(), env: toy_env() }
}

proof fn lemma_toy_ok()
    ensures
        toy_valued().ok(),
{
    reveal(toy_world);
    reveal(toy_run);
    reveal(toy_served);
    reveal(toy_valued);
    reveal(toy_sem);
    reveal(Valued::ok);
    lemma_toy_params();
    lemma_toy_explains(run_taint(toy_sem(), toy_deployment(), toy_run()));
}

} // verus!
