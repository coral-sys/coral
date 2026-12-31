//! What a block-diffusion run means to a client.
//!
//! A request's rounds are one chain of steps that all read the request's whole prompt. A delivered
//! chunk is the whole block that one round left. The chunk of the last round is settled and ends
//! the request. Earlier chunks are sent only if the deployment says so: one block for each round,
//! in round order. A request that ended as finished got the full block of its last round
//! (`block_outputs_cut_ok`).
//!
//! [`answer`] says what these blocks have to do with the model. Each block that is clean (nothing
//! it was computed from faulted or missed) is the model's value of its round, computed from the
//! whole prompt and from the block of the round before, and a place filled in one round keeps its
//! token in every later one. No clause orders the places of a block or relates one place to the
//! place before it.
#[cfg(verus_keep_ghost)]
use crate::block::graph::{
    lemma_same_prompt, lemma_window_before, lemma_window_now, one_before, prompt_edge,
    round_before, round_edge, round_links, round_stage, whole_prompt,
};
#[cfg(verus_keep_ghost)]
use crate::block::ops::*;
use crate::block::ops::UnmaskAttrs;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ChunkV, ReqInput, ReqSpec, input_tokens};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ClientOutput;
use coral_spec::serving::request::Served;
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::accepts_no_more;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::eval::Env;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::model::graph::{GraphNodeId, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{run_taint, evaluation_context_of, Run};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;

pub mod answer;

verus! {

// ---------------------------------------------------------------- Parameters
/// The rule's parameters: the attributes of its ops, the nodes that it reads, and whether unsettled
/// rounds are sent.
pub ghost struct BlockParams {
    /// The most prompt tokens.
    pub context: nat,
    /// The id of an unused prompt place.
    pub pad: nat,
    /// The `unmask` op: places, block size, vocabulary, mask id, schedule.
    pub unmask: UnmaskAttrs,
    /// The leaf that holds one prompt token.
    pub prompt_node: GraphNodeId,
    /// The node that joins prompt and block.
    pub ids_node: GraphNodeId,
    /// The emitted node.
    pub emit: GraphNodeId,
    /// Rounds before the last are sent too, unsettled. False unless the deployment asks for it.
    pub early: bool,
}

/// The rounds of one request.
// verus-lint: allow(no-new-open-spec): a short piece of the rule's stated meaning; its heavy parts are opaque
pub open spec fn rounds(p: BlockParams) -> nat {
    p.unmask.schedule.len()
}

/// The attributes of the `block_ids` op these parameters ask for.
// verus-lint: allow(no-new-open-spec): a short piece of the rule's stated meaning; its heavy parts are opaque
pub open spec fn ids_attrs(p: BlockParams) -> IdsAttrs {
    IdsAttrs { context: p.context, block: p.unmask.block, mask: p.unmask.mask, pad: p.pad }
}

/// Op `op` of the policy is `unmask` with attributes `a`: what it accepts is what that gives.
#[verifier::opaque]
pub open spec fn op_is_unmask(p: OperatorSemantics, op: OpId, a: UnmaskAttrs) -> bool {
    forall|ins: Seq<Seq<Tensor>>, t: Tensor| #[trigger]
        (p.rel)(op, ins, t) ==> ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1
            && unmask_exact(a, ins[0][0], ins[1][0]) == Some(t)
}

/// Op `op` of the policy is `block_ids` with attributes `a`: what it accepts is what that gives.
#[verifier::opaque]
pub open spec fn op_is_ids(p: OperatorSemantics, op: OpId, a: IdsAttrs) -> bool {
    forall|ins: Seq<Seq<Tensor>>, t: Tensor| #[trigger]
        (p.rel)(op, ins, t) ==> ins.len() == 2 && ids_exact(a, ins[0], ins[1]) == Some(t)
}

/// Node `n` is one of the reference graph's, of kind `k`, and no rewrite touches it.
// verus-lint: allow(no-new-open-spec): a short piece of the rule's stated meaning; its heavy parts are opaque
pub open spec fn plain_node(d: Deployment, n: GraphNodeId, k: OpKind) -> bool {
    &&& d.reference_graph.nodes.contains_key(n) && n.sub == 0
    &&& rewrite_of(d.cert, n) is Identity
    &&& d.reference_graph.kinds.contains_key(d.reference_graph.nodes[n].op)
        && d.reference_graph.kinds[d.reference_graph.nodes[n].op] == k
}

/// The emitted node reads this round's logits and ids.
#[verifier::opaque]
pub open spec fn emit_shape(d: Deployment, p: BlockParams) -> bool {
    let u = d.reference_graph.nodes[p.emit];
    &&& plain_node(d, p.emit, OpKind::Discrete)
    &&& u.inputs.len() == 2 && u.inputs[0].window == now() && u.inputs[1] == Input {
        source: p.ids_node,
        window: now(),
    }
}

/// The ids read the whole prompt and the block the round before left.
#[verifier::opaque]
pub open spec fn ids_shape(d: Deployment, p: BlockParams) -> bool {
    &&& plain_node(d, p.prompt_node, OpKind::ClientInput)
    &&& plain_node(d, p.ids_node, OpKind::Continuous)
    &&& d.reference_graph.nodes[p.ids_node].inputs == seq![
        Input { source: p.prompt_node, window: whole_prompt() },
        Input { source: p.emit, window: round_before() },
    ]
}

/// **The graph has the shape this rule needs**: no step is padding, and the padding id is no token.
#[verifier::opaque]
pub open spec fn shape_ok(d: Deployment, p: BlockParams) -> bool {
    &&& unmask_wf(p.unmask) && p.unmask.vocab <= p.pad
    &&& p.unmask.places == p.context + p.unmask.block
    &&& d.reference_graph.padding.pad is None
    &&& emit_shape(d, p) && ids_shape(d, p)
}

/// **The rule's words are this graph's**: its shape, and what its two ops mean under `policy`.
// verus-lint: allow(no-new-open-spec): a short piece of the rule's stated meaning; its heavy parts are opaque
pub open spec fn block_params_ok(d: Deployment, policy: OperatorSemantics, p: BlockParams) -> bool {
    &&& shape_ok(d, p)
    &&& op_is_unmask(policy, d.reference_graph.nodes[p.emit].op, p.unmask)
    &&& op_is_ids(policy, d.reference_graph.nodes[p.ids_node].op, ids_attrs(p))
}

/// The rule's words stay the graph's under a policy that accepts no more at the rule's two
/// operators.
pub proof fn lemma_params_no_more(
    d: Deployment,
    served: OperatorSemantics,
    policy: OperatorSemantics,
    p: BlockParams,
)
    requires
        block_params_ok(d, served, p),
        accepts_no_more(policy, served, d.reference_graph.nodes[p.emit].op) && accepts_no_more(
            policy,
            served,
            d.reference_graph.nodes[p.ids_node].op,
        ),
    ensures
        block_params_ok(d, policy, p),
{
    reveal(accepts_no_more);
    reveal(op_is_unmask);
    reveal(op_is_ids);
}

// ---------------------------------------------------------------- What was sent
/// A whole block as integer words, one for each place, each an id of the vocabulary; the mask is
/// one of them. A kernel that has no token for a place, since a logit is not a finite number, says
/// so by a number that is none.
#[verifier::opaque]
pub open spec fn block_tensor(p: BlockParams, t: TensorDataV) -> bool {
    &&& t.wf() && t.codec is Int && t.shape == seq![p.unmask.block]
    &&& forall|j: int| 0 <= j < t.count() ==> 0 <= #[trigger] t.words()[j] < p.unmask.vocab
}

/// No token of `t` is the mask id.
#[verifier::opaque]
pub open spec fn no_mask(p: BlockParams, t: TensorDataV) -> bool {
    forall|j: int| 0 <= j < t.count() ==> #[trigger] t.words()[j] != p.unmask.mask
}

/// A chunk is a whole block, settled exactly at the last round, and then without a mask.
#[verifier::opaque]
pub open spec fn chunk_ok(p: BlockParams, c: ChunkV, last: bool) -> bool {
    &&& c.at == 0
    &&& block_tensor(p, c.data)
    &&& c.settled == last
    &&& last ==> no_mask(p, c.data)
    &&& last || p.early
}

// ---------------------------------------------------------------- Rounds and requests
/// Step `s` is a round.
// verus-lint: allow(no-new-open-spec): a short piece of the rule's stated meaning; its heavy parts are opaque
pub open spec fn is_round(r: Run, s: StepId) -> bool {
    s.0 < r.step_graph.steps.len() && r.step_graph.steps[s.0 as int].stage == round_stage()
}

/// The values of a request's prompt tokens, in order.
// verus-lint: allow(no-new-open-spec): a short piece of the rule's stated meaning; its heavy parts are opaque
pub open spec fn prompt_values(cx: CodecEnv, q: ReqInput) -> Seq<Tensor> {
    Seq::new(input_tokens(q).len(), |j: int| input_tokens(q)[j].meaning(cx)->0)
}

/// Round `s` reads exactly the request's prompt, whole and in order.
#[verifier::opaque]
pub open spec fn reads_prompt(w: Served, p: BlockParams, q: ReqInput, s: StepId) -> bool {
    let ws = window_steps(w.r.step_graph, s, whole_prompt());
    &&& ws.len() == input_tokens(q).len()
    &&& forall|j: int|
        #![trigger ws[j]]
        0 <= j < ws.len() ==> w.r.ingress.contains_key(ValueId { step: ws[j], node: p.prompt_node })
            && input_tokens(q)[j].meaning(w.sem.codecs) == Some(
            w.r.ingress[ValueId { step: ws[j], node: p.prompt_node }],
        )
}

/// The prompt fits the graph, and each of its integers is a token.
#[verifier::opaque]
pub open spec fn prompt_ok(p: BlockParams, t: TensorDataV) -> bool {
    &&& t.wf() && t.codec is Int && t.shape.len() == 1
    &&& 1 <= t.count() <= p.context
    &&& forall|j: int| 0 <= j < t.count() ==> 0 <= #[trigger] t.words()[j] < p.unmask.vocab
}

/// What the rule admits: one input, the prompt, and no parameter. How many places are filled and in
/// how many rounds is the deployment's.
// verus-lint: allow(no-new-open-spec): a short piece of the rule's stated meaning; its heavy parts are opaque
pub open spec fn admitted(p: BlockParams, q: ReqInput) -> bool {
    &&& q.inputs.len() == 1 && q.params.len() == 0
    &&& prompt_ok(p, q.inputs[0].data)
}

/// The request's first output step is a round with no round before it that reads the request's
/// whole prompt.
// verus-lint: allow(no-new-open-spec): a short piece of the rule's stated meaning; its heavy parts are opaque
pub open spec fn starts_ok(w: Served, p: BlockParams, q: ReqSpec) -> bool {
    let s = StepId(q.first_out);
    is_round(w.r, s) && parent(w.r.step_graph, s, round_edge()) is None && reads_prompt(
        w,
        p,
        q.input,
        s,
    )
}

/// Round `s` follows round `b` and reads the same prompt.
// verus-lint: allow(no-new-open-spec): a short piece of the rule's stated meaning; its heavy parts are opaque
pub open spec fn next_round(r: Run, s: StepId, b: StepId) -> bool {
    parent(r.step_graph, s, round_edge()) == Some(b) && parent(r.step_graph, s, prompt_edge())
        == parent(r.step_graph, b, prompt_edge())
}

/// The steps are the first rounds of the request whose first round is step `first`, in order.
#[verifier::opaque]
pub open spec fn one_chain(r: Run, first: nat, steps: Seq<StepId>) -> bool {
    &&& steps.len() > 0 ==> steps[0] == StepId(first)
    &&& forall|i: int|
        0 <= i < steps.len() ==> is_round(r, #[trigger] steps[i]) && (i > 0 ==> next_round(
            r,
            steps[i],
            steps[i - 1],
        ))
}

/// The last chunk is settled, so it is the block of the last round.
// verus-lint: allow(no-new-open-spec): a short piece of the rule's stated meaning; its heavy parts are opaque
pub open spec fn settled_last(cs: Seq<ChunkV>) -> bool {
    cs.len() > 0 && cs.last().settled
}

/// The chunks `cs` are blocks of the rounds' outputs `outs`: chunk `j` is the whole block of round
/// `at[j]`, and the chunks came in round order.
#[verifier::opaque]
pub open spec fn blocks_at(
    p: BlockParams,
    cs: Seq<ChunkV>,
    outs: Seq<TensorDataV>,
    at: Seq<int>,
) -> bool {
    &&& at.len() == cs.len()
    &&& forall|j: int|
        0 <= j < cs.len() ==> 0 <= #[trigger] at[j] < outs.len() && cs[j].data == outs[at[j]]
            && chunk_ok(p, cs[j], at[j] + 1 == rounds(p))
    &&& forall|j: int, k: int| 0 <= j < k < at.len() ==> #[trigger] at[j] < #[trigger] at[k]
}

/// **What is delivered to a client of its rounds' outputs**: whole blocks, in round order. The
/// request is called done exactly when the settled block of the last round was sent. So a client
/// that got its whole answer is never told that it is not finished, and no answer is called
/// finished before its last block.
#[verifier::opaque]
pub open spec fn block_outputs_cut_ok(
    p: BlockParams,
    x: ClientOutput,
    outs: Seq<TensorDataV>,
) -> bool {
    &&& outs.len() <= rounds(p)
    &&& exists|at: Seq<int>| #[trigger] blocks_at(p, x.chunks, outs, at)
    &&& x.done == settled_last(x.chunks)
}

// ---------------------------------------------------------------- The claim
/// The block round `s` left, under valuation `env`.
// verus-lint: allow(no-new-open-spec): a short piece of the rule's stated meaning; its heavy parts are opaque
pub open spec fn block_at(p: BlockParams, env: Env, s: StepId) -> Tensor {
    ok_value(env[ValueId { step: s, node: p.emit }])
}

/// The logits round `s` computed, under valuation `env`.
// verus-lint: allow(no-new-open-spec): a short piece of the rule's stated meaning; its heavy parts are opaque
pub open spec fn logits_at(d: Deployment, p: BlockParams, env: Env, s: StepId) -> Tensor {
    ok_value(env[ValueId { step: s, node: optimized_graph(d).nodes[p.emit].inputs[0].source }])
}

/// The block round `i` starts from: the one round `i - 1` left, or a block of masks.
// verus-lint: allow(no-new-open-spec): a short piece of the rule's stated meaning; its heavy parts are opaque
pub open spec fn starts_from(p: BlockParams, env: Env, steps: Seq<StepId>, i: int) -> Tensor {
    if i == 0 {
        all_masks(p.unmask.block, p.unmask.mask)
    } else {
        block_at(p, env, steps[i - 1])
    }
}

/// Round `i` is the model's: `unmask` of the logits this round computed and of the ids it started
/// from, which are the whole prompt and the block the round before left (all masks at the first
/// round).
#[verifier::opaque]
pub open spec fn round_served(
    w: Served,
    p: BlockParams,
    q: ReqInput,
    env: Env,
    steps: Seq<StepId>,
    i: int,
) -> bool {
    let from = starts_from(p, env, steps, i);
    &&& env.contains_key(ValueId { step: steps[i], node: p.emit })
    &&& env[ValueId { step: steps[i], node: p.emit }] is Ok
    &&& from.len() == p.unmask.block
    &&& unmask_exact(
        p.unmask,
        logits_at(w.d, p, env, steps[i]),
        padded(ids_attrs(p), prompt_values(w.sem.codecs, q)) + from,
    ) == Some(block_at(p, env, steps[i]))
}

/// Every place filled in block `b` has the same token in block `c`.
#[verifier::opaque]
pub open spec fn keeps(mask: nat, b: Tensor, c: Tensor) -> bool {
    b.len() == c.len() && forall|j: int|
        0 <= j < b.len() && #[trigger] b[j] != id_real(mask) ==> c[j] == b[j]
}

// ---------------------------------------------------------------- The proof
/// One run as served, the rule's parameters, and a valuation of the run's values.
pub ghost struct Valued {
    /// The run.
    pub w: Served,
    /// The rule's words.
    pub p: BlockParams,
    /// The valuation.
    pub env: Env,
}

impl Valued {
    /// The valuation explains the run with no fault but the values of items that faulted or missed,
    /// and the rule's parameters match the graph.
    #[verifier::opaque]
    pub open spec fn ok(self) -> bool {
        &&& block_params_ok(self.w.d, self.w.sem.policy, self.p)
        &&& explains(
            evaluation_context_of(self.w.sem, self.w.d, self.w.r),
            run_taint(self.w.sem, self.w.d, self.w.r),
            self.env,
        )
    }

    /// Node `n`'s value at step `s` is known and no fault.
    spec fn good(self, s: StepId, n: GraphNodeId) -> bool {
        self.env.contains_key(ValueId { step: s, node: n }) && self.env[ValueId {
            step: s,
            node: n,
        }] is Ok
    }

    spec fn at(self, s: StepId, n: GraphNodeId) -> Tensor {
        ok_value(self.env[ValueId { step: s, node: n }])
    }
}

/// A node no rewrite touches keeps its op and windows in the optimized graph, and reads the image
/// of each source.
proof fn lemma_plain_node(g1: OperatorGraph, cert: RewriteCert, n: GraphNodeId)
    requires
        g1.nodes.contains_key(n),
        n.sub == 0,
        rewrite_of(cert, n) is Identity,
    ensures
        derive(g1, cert).nodes.contains_key(n),
        derive(g1, cert).nodes[n] == rewire(cert, n, n, g1.nodes[n]),
{
    reveal(expand);
    reveal(expand_base);
    assert(base_id(n) == n);
    assert(expand_base(g1, cert, n).contains_key(n));
}

/// A computed value that is no fault was computed from values that are none, by its op.
proof fn lemma_computed(w: EvaluationContext, faults: ISet<ValueId>, env: Env, id: ValueId)
    requires
        explains(w, faults, env),
        env.contains_key(id),
        env[id] is Ok,
        !is_pad(w.operator_graph, w.step_graph, id.step),
        w.operator_graph.kinds[w.operator_graph.nodes[id.node].op] is Continuous
            || w.operator_graph.kinds[w.operator_graph.nodes[id.node].op] is Discrete,
    ensures
        ({
            let ids = input_ids(w.operator_graph, w.step_graph, id);
            &&& forall|i: int, j: int|
                0 <= i < ids.len() && 0 <= j < ids[i].len() ==> env.contains_key(
                    #[trigger] ids[i][j],
                ) && env[ids[i][j]] is Ok
            &&& (w.policy.rel)(
                w.operator_graph.nodes[id.node].op,
                ok_values(env, ids),
                ok_value(env[id]),
            )
            &&& ok_value(env[id]).len() == (w.operator_graph.lens)(id)
        }),
{
    assert(node_ok(w, faults, env, id));
}

/// The values the emitted node reads at round `s`: that round's logits and ids.
proof fn lemma_unmask_inputs(x: Valued, s: StepId)
    requires
        x.ok(),
    ensures
        ({
            let g = optimized_graph(x.w.d);
            let ids = input_ids(g, x.w.r.step_graph, ValueId { step: s, node: x.p.emit });
            &&& g.nodes.contains_key(x.p.emit) && g.nodes[x.p.emit].op
                == x.w.d.reference_graph.nodes[x.p.emit].op
            &&& ids.len() == 2
            &&& ids[0] =~= seq![ValueId { step: s, node: g.nodes[x.p.emit].inputs[0].source }]
            &&& ids[1] =~= seq![ValueId { step: s, node: x.p.ids_node }]
        }),
{
    reveal(Valued::ok);
    reveal(shape_ok);
    reveal(emit_shape);
    reveal(ids_shape);
    lemma_plain_node(x.w.d.reference_graph, x.w.d.cert, x.p.emit);
    lemma_window_now(x.w.r.step_graph, s);
    assert(optimized_graph(x.w.d).nodes[x.p.emit].inputs[1] == Input {
        source: x.p.ids_node,
        window: now(),
    });
}

/// A good block was unmasked from this round's logits and ids.
proof fn lemma_unmask_read(x: Valued, s: StepId)
    requires
        x.ok(),
        is_round(x.w.r, s),
        x.good(s, x.p.emit),
    ensures
        x.good(s, x.p.ids_node),
        unmask_exact(x.p.unmask, logits_at(x.w.d, x.p, x.env, s), x.at(s, x.p.ids_node)) == Some(
            x.at(s, x.p.emit),
        ),
{
    reveal(Valued::ok);
    reveal(shape_ok);
    reveal(emit_shape);
    reveal(op_is_unmask);
    let (d, p, r, env) = (x.w.d, x.p, x.w.r, x.env);
    let id = ValueId { step: s, node: p.emit };
    let ids = input_ids(optimized_graph(d), r.step_graph, id);
    lemma_unmask_inputs(x, s);
    lemma_computed(evaluation_context_of(x.w.sem, d, r), run_taint(x.w.sem, d, r), env, id);
    assert(env.contains_key(ids[1][0]) && env[ids[1][0]] is Ok);
    let ov = ok_values(env, ids);
    assert(ov[0] =~= seq![logits_at(d, p, env, s)]);
    assert(ov[1] =~= seq![x.at(s, p.ids_node)]);
}

/// A known client token is the ingress token.
proof fn lemma_client_token(w: EvaluationContext, faults: ISet<ValueId>, env: Env, id: ValueId)
    requires
        explains(w, faults, env),
        env.contains_key(id),
        w.operator_graph.kinds[w.operator_graph.nodes[id.node].op] is ClientInput,
        w.operator_graph.padding.pad is None,
    ensures
        env[id] == Outcome::Ok(w.ingress[id]),
{
    assert(node_ok(w, faults, env, id));
}

/// The values the ids node reads at round `s`: the prompt tokens of its window, and the block of
/// the round before.
proof fn lemma_ids_inputs(x: Valued, s: StepId)
    requires
        x.ok(),
    ensures
        ({
            let ids = input_ids(
                optimized_graph(x.w.d),
                x.w.r.step_graph,
                ValueId { step: s, node: x.p.ids_node },
            );
            &&& ids.len() == 2
            &&& ids[0] =~= window_steps(x.w.r.step_graph, s, whole_prompt()).map_values(
                |v: StepId| ValueId { step: v, node: x.p.prompt_node },
            )
            &&& ids[1] =~= one_before(x.w.r.step_graph, s, round_edge()).map_values(
                |v: StepId| ValueId { step: v, node: x.p.emit },
            )
        }),
{
    reveal(Valued::ok);
    reveal(shape_ok);
    reveal(ids_shape);
    reveal(emit_shape);
    lemma_plain_node(x.w.d.reference_graph, x.w.d.cert, x.p.ids_node);
    lemma_window_before(x.w.r.step_graph, s, round_edge());
    assert(optimized_graph(x.w.d).nodes[x.p.ids_node].inputs =~= seq![
        Input { source: x.p.prompt_node, window: whole_prompt() },
        Input { source: x.p.emit, window: round_before() },
    ]);
}

/// The prompt tokens a round reads are its request's.
proof fn lemma_prompt_read(x: Valued, q: ReqInput, s: StepId, ids: Seq<ValueId>)
    requires
        x.ok(),
        reads_prompt(x.w, x.p, q, s),
        ids =~= window_steps(x.w.r.step_graph, s, whole_prompt()).map_values(
            |v: StepId| ValueId { step: v, node: x.p.prompt_node },
        ),
        forall|j: int| 0 <= j < ids.len() ==> x.env.contains_key(#[trigger] ids[j]),
    ensures
        ids.len() == prompt_values(x.w.sem.codecs, q).len(),
        forall|j: int|
            0 <= j < ids.len() ==> ok_value(x.env[#[trigger] ids[j]]) == prompt_values(
                x.w.sem.codecs,
                q,
            )[j],
{
    reveal(Valued::ok);
    reveal(shape_ok);
    reveal(ids_shape);
    reveal(reads_prompt);
    lemma_plain_node(x.w.d.reference_graph, x.w.d.cert, x.p.prompt_node);
    let ws = window_steps(x.w.r.step_graph, s, whole_prompt());
    assert forall|j: int| 0 <= j < ids.len() implies ok_value(x.env[#[trigger] ids[j]])
        == prompt_values(x.w.sem.codecs, q)[j] by {
        assert(ids[j] == (ValueId { step: ws[j], node: x.p.prompt_node }));
        lemma_client_token(
            evaluation_context_of(x.w.sem, x.w.d, x.w.r),
            run_taint(x.w.sem, x.w.d, x.w.r),
            x.env,
            ids[j],
        );
    }
}

/// Good ids join the whole prompt and the block of the round before `s`, or masks when there is
/// none.
proof fn lemma_ids_read(x: Valued, q: ReqInput, s: StepId)
    requires
        x.ok(),
        x.good(s, x.p.ids_node),
        reads_prompt(x.w, x.p, q, s),
    ensures
        ({
            let from = match parent(x.w.r.step_graph, s, round_edge()) {
                Some(b) => x.at(b, x.p.emit),
                None => all_masks(x.p.unmask.block, x.p.unmask.mask),
            };
            &&& from.len() == x.p.unmask.block
            &&& x.at(s, x.p.ids_node) == padded(ids_attrs(x.p), prompt_values(x.w.sem.codecs, q))
                + from
        }),
{
    reveal(Valued::ok);
    reveal(shape_ok);
    reveal(ids_shape);
    reveal(op_is_ids);
    let (d, p, r, env) = (x.w.d, x.p, x.w.r, x.env);
    let id = ValueId { step: s, node: p.ids_node };
    lemma_plain_node(d.reference_graph, d.cert, p.ids_node);
    let ids = input_ids(optimized_graph(d), r.step_graph, id);
    lemma_ids_inputs(x, s);
    lemma_computed(evaluation_context_of(x.w.sem, d, r), run_taint(x.w.sem, d, r), env, id);
    let ov = ok_values(env, ids);
    lemma_prompt_read(x, q, s, ids[0]);
    assert(ov[0] =~= prompt_values(x.w.sem.codecs, q)) by {
        assert forall|j: int| 0 <= j < ids[0].len() implies #[trigger] ov[0][j] == prompt_values(
            x.w.sem.codecs,
            q,
        )[j] by {
            assert(ids[0][j] == ids[0][j]);
        }
    }
    assert(ov[1] =~= one_before(r.step_graph, s, round_edge()).map_values(
        |v: StepId| x.at(v, p.emit),
    ));
    assert(ids_exact(ids_attrs(p), ov[0], ov[1]) == Some(x.at(s, p.ids_node)));
}

/// A round whose block is no fault is the model's round.
proof fn lemma_round(x: Valued, q: ReqSpec, steps: Seq<StepId>, i: int)
    requires
        x.ok(),
        one_chain(x.w.r, q.first_out, steps),
        starts_ok(x.w, x.p, q),
        0 <= i < steps.len(),
        reads_prompt(x.w, x.p, q.input, steps[i]),
        x.good(steps[i], x.p.emit),
    ensures
        round_served(x.w, x.p, q.input, x.env, steps, i),
{
    reveal(one_chain);
    reveal(round_served);
    let s = steps[i];
    assert(is_round(x.w.r, s));
    lemma_unmask_read(x, s);
    lemma_ids_read(x, q.input, s);
}

/// One served round keeps every filled place of the block it started from, and reaches its
/// schedule.
proof fn lemma_round_keeps(x: Valued, q: ReqInput, steps: Seq<StepId>, i: int)
    requires
        unmask_wf(x.p.unmask),
        0 <= i < steps.len(),
        i < rounds(x.p),
        round_served(x.w, x.p, q, x.env, steps, i),
        i > 0 ==> x.p.unmask.schedule[i - 1] <= filled(
            x.p.unmask.mask,
            block_at(x.p, x.env, steps[i - 1]),
        ),
    ensures
        block_at(x.p, x.env, steps[i]).len() == x.p.unmask.block,
        i > 0 ==> keeps(
            x.p.unmask.mask,
            block_at(x.p, x.env, steps[i - 1]),
            block_at(x.p, x.env, steps[i]),
        ),
        x.p.unmask.schedule[i] <= filled(x.p.unmask.mask, block_at(x.p, x.env, steps[i])),
{
    reveal(round_served);
    reveal(keeps);
    reveal(fills);
    reveal(place_ok);
    let a = x.p.unmask;
    let from = starts_from(x.p, x.env, steps, i);
    let ids = padded(ids_attrs(x.p), prompt_values(x.w.sem.codecs, q)) + from;
    let out = block_at(x.p, x.env, steps[i]);
    lemma_unmask_facts(a, logits_at(x.w.d, x.p, x.env, steps[i]), ids, out);
    assert(block_of(a, ids) =~= from);
    lemma_goal_reaches(a.schedule, filled(a.mask, from), i as nat, a.schedule.len());
    if i > 0 {
        assert forall|j: int|
            0 <= j < from.len() && #[trigger] from[j] != id_real(a.mask) implies out[j]
            == from[j] by {
            assert(place_ok(a, logits_at(x.w.d, x.p, x.env, steps[i]), from, out, j));
        }
    }
}

/// Every served round reaches its schedule, and a place filled in one round keeps its token in
/// every later one.
proof fn lemma_tokens_kept(x: Valued, q: ReqInput, steps: Seq<StepId>, i: int, k: int)
    requires
        unmask_wf(x.p.unmask),
        0 <= i <= k < steps.len() <= rounds(x.p),
        forall|v: int|
            0 <= v < steps.len() ==> #[trigger] round_served(x.w, x.p, q, x.env, steps, v),
    ensures
        block_at(x.p, x.env, steps[k]).len() == x.p.unmask.block,
        keeps(x.p.unmask.mask, block_at(x.p, x.env, steps[i]), block_at(x.p, x.env, steps[k])),
        x.p.unmask.schedule[k] <= filled(x.p.unmask.mask, block_at(x.p, x.env, steps[k])),
    decreases k,
{
    reveal(keeps);
    if k > 0 {
        lemma_tokens_kept(
            x,
            q,
            steps,
            if i < k {
                i
            } else {
                k - 1
            },
            k - 1,
        );
    }
    assert(round_served(x.w, x.p, q, x.env, steps, k));
    lemma_round_keeps(x, q, steps, k);
}

proof fn lemma_attrs_wf(x: Valued)
    requires
        x.ok(),
    ensures
        unmask_wf(x.p.unmask),
{
    reveal(Valued::ok);
    reveal(shape_ok);
}

/// Every round of a request reads its whole prompt: the first one does, and each later one has the
/// same prompt parent.
proof fn lemma_chain_reads(w: Served, p: BlockParams, q: ReqSpec, steps: Seq<StepId>, i: int)
    requires
        starts_ok(w, p, q),
        one_chain(w.r, q.first_out, steps),
        0 <= i < steps.len(),
    ensures
        reads_prompt(w, p, q.input, steps[i]),
    decreases i,
{
    reveal(one_chain);
    assert(is_round(w.r, steps[i]));
    if i > 0 {
        lemma_chain_reads(w, p, q, steps, i - 1);
        assert(next_round(w.r, steps[i], steps[i - 1]));
        lemma_same_prompt(w.r.step_graph, steps[i], steps[i - 1]);
        reveal(reads_prompt);
    }
}

} // verus!
