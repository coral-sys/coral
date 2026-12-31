//! A test fixture: the model graph of a small discrete block-diffusion model, as plain data, for
//! any number of layers. A step of the step graph is the load step, which holds the weights, one
//! prompt token (it holds the token and nothing else), or one round over the whole prompt and the
//! whole block.
//!
//! Nodes, in order (`GraphNodeId.base`; `L` layers): `0` the prompt token; `1` the ids of prompt
//! and block; `2` the embedding weight; `3` the embedding; then four per layer (attention weight,
//! feed-forward weight, attention, feed-forward); then the head weight, the head's logits of the
//! block's places, and the `unmask` node. Every same-step input reads a node with a smaller number.
//! A weight is read from the load step. Two more inputs look back, both of node 1: the prompt
//! tokens, along the prompt edge, and the block of the round before, which a first round does not
//! have.
//!
//! Every value has one length at every step, so one graph serves every prompt of up to `context`
//! tokens: node 1 pads the prompt, and attention, which reads node 1, leaves the padded places out.
//! Attention has no order of its own: whether a place sees the places after it is the attention
//! op's mask word.
mod run;

#[cfg(verus_keep_ghost)]
use crate::block::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::lemma_ranked_each;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::*;
use vstd::prelude::*;

verus! {

/// The sizes of one block-diffusion graph.
ghost struct BlockModel {
    /// The most prompt tokens.
    context: nat,
    /// Output places, filled together.
    block: nat,
    /// Token ids, the mask id included.
    vocab: nat,
    /// Reals per place between layers.
    width: nat,
    /// Layers.
    layers: nat,
    /// Elements of one layer's attention weight.
    attn_weight: nat,
    /// Elements of one layer's feed-forward weight.
    ffn_weight: nat,
}

// The graph's op ids: places in the deployment's op table.
spec fn op_prompt() -> nat {
    0
}

spec fn op_weight() -> nat {
    1
}

spec fn op_ids() -> nat {
    2
}

spec fn op_embed() -> nat {
    3
}

spec fn op_attn() -> nat {
    4
}

spec fn op_ffn() -> nat {
    5
}

spec fn op_head() -> nat {
    6
}

spec fn op_unmask() -> nat {
    7
}

spec fn prompt_node() -> GraphNodeId {
    node(0)
}

spec fn ids_node() -> GraphNodeId {
    node(1)
}

/// The number of the first node after the layers (the head weight).
spec fn tail_at(c: BlockModel) -> nat {
    4 + 4 * c.layers
}

spec fn unmask_node(c: BlockModel) -> GraphNodeId {
    node(tail_at(c) + 2)
}

spec fn node_count(c: BlockModel) -> nat {
    tail_at(c) + 3
}

/// Node `i` is a weight.
spec fn is_weight(c: BlockModel, i: nat) -> bool {
    i == 2 || i == tail_at(c) || (4 <= i < tail_at(c) && (i % 4 == 0 || i % 4 == 1))
}

/// Node `i` at the current step.
spec fn at_now(i: nat) -> Input {
    Input { source: node(i), window: now() }
}

/// Weight `i`, from the load step.
spec fn at_load(i: nat) -> Input {
    Input { source: node(i), window: load_step() }
}

spec fn leaf(op: nat) -> GraphNode {
    GraphNode { op: OpId(op), inputs: Seq::empty() }
}

/// Row `i` of the graph's node table.
#[verifier::opaque]
spec fn node_at(c: BlockModel, i: nat) -> GraphNode {
    let t = tail_at(c);
    if i == 0 {
        leaf(op_prompt())
    } else if i == 1 {
        GraphNode {
            op: OpId(op_ids()),
            inputs: seq![
                Input { source: prompt_node(), window: whole_prompt() },
                Input { source: unmask_node(c), window: round_before() },
            ],
        }
    } else if i == 2 {
        leaf(op_weight())
    } else if i == 3 {
        GraphNode { op: OpId(op_embed()), inputs: seq![at_now(1), at_load(2)] }
    } else if i < t {
        if i % 4 == 0 || i % 4 == 1 {
            leaf(op_weight())
        } else if i % 4 == 2 {
            GraphNode {
                op: OpId(op_attn()),
                inputs: seq![at_now((i - 3) as nat), at_load((i - 2) as nat), at_now(1)],
            }
        } else {
            GraphNode {
                op: OpId(op_ffn()),
                inputs: seq![at_now((i - 1) as nat), at_load((i - 2) as nat)],
            }
        }
    } else if i == t {
        leaf(op_weight())
    } else if i == t + 1 {
        GraphNode { op: OpId(op_head()), inputs: seq![at_now((t - 1) as nat), at_load(t)] }
    } else {
        GraphNode { op: OpId(op_unmask()), inputs: seq![at_now(t + 1), at_now(1)] }
    }
}

/// The element count of node `i`'s value, the same at every step.
#[verifier::opaque]
spec fn len_at(c: BlockModel, i: nat) -> nat {
    let t = tail_at(c);
    if i == 0 {
        1
    } else if i == 1 {
        c.context + c.block
    } else if i == 2 || i == t {
        c.vocab * c.width
    } else if i == 3 {
        (c.context + c.block) * c.width
    } else if i < t {
        if i % 4 == 0 {
            c.attn_weight
        } else if i % 4 == 1 {
            c.ffn_weight
        } else {
            (c.context + c.block) * c.width
        }
    } else if i == t + 1 {
        c.block * c.vocab
    } else {
        c.block
    }
}

spec fn op_kind(op: OpId) -> OpKind {
    if op.0 == op_prompt() {
        OpKind::ClientInput
    } else if op.0 == op_weight() {
        OpKind::Weight
    } else if op.0 == op_unmask() {
        OpKind::Discrete
    } else {
        OpKind::Continuous
    }
}

/// The nodes a step of stage `s` has.
spec fn stage_has(c: BlockModel, s: StageId, n: GraphNodeId) -> bool {
    if s == prompt_stage() {
        n == prompt_node()
    } else if s == round_stage() {
        has_node(c, n) && n != prompt_node() && !is_weight(c, n.base)
    } else {
        has_node(c, n) && is_weight(c, n.base)
    }
}

/// The nodes of the graph.
spec fn has_node(c: BlockModel, n: GraphNodeId) -> bool {
    n.sub == 0 && n.base < node_count(c)
}

/// The model graph. A prompt step has the prompt token only and emits nothing; the load step has
/// the weights; a round has every other node and emits the block it leaves.
#[verifier::opaque]
spec fn block_graph(c: BlockModel, laws: LawEnv) -> OperatorGraph {
    OperatorGraph {
        nodes: IMap::new(|n: GraphNodeId| has_node(c, n), |n: GraphNodeId| node_at(c, n.base)),
        kinds: IMap::new(|op: OpId| op.0 <= op_unmask(), |op: OpId| op_kind(op)),
        laws,
        stages: IMap::new(
            |s: StageId| s.0 <= 2,
            |s: StageId| ISet::new(|n: GraphNodeId| stage_has(c, s, n)),
        ),
        outputs: IMap::new(|s: StageId| s == round_stage(), |s: StageId| seq![unmask_node(c)]),
        lens: |id: ValueId| len_at(c, id.node.base),
        padding: no_padding(),
    }
}

/// Every node of the table is in order: a listed op, inputs that are nodes, same-step inputs with
/// smaller numbers that are no prompt token and no weight, and no input on a leaf.
#[verifier::opaque]
spec fn toy_node_ok(c: BlockModel, i: nat) -> bool {
    let x = node_at(c, i);
    &&& x.op.0 <= op_unmask()
    &&& (x.op.0 == op_prompt() || x.op.0 == op_weight()) ==> x.inputs.len() == 0
    &&& is_weight(c, i) ==> x.op.0 == op_weight()
    &&& forall|k: int|
        0 <= k < x.inputs.len() ==> has_node(c, (#[trigger] x.inputs[k]).source)
            && x.inputs[k].window.pick is Each && (x.inputs[k].window.lo == 0 ==> 0
            < x.inputs[k].source.base < i && !is_weight(c, x.inputs[k].source.base))
}

proof fn lemma_toy_node_ok(c: BlockModel, i: nat)
    requires
        i < node_count(c),
    ensures
        toy_node_ok(c, i),
{
    reveal(node_at);
    reveal(toy_node_ok);
}

/// What a node of the graph is: it is in order.
proof fn lemma_nodes(c: BlockModel, laws: LawEnv)
    ensures
        forall|n: GraphNodeId| #[trigger]
            block_graph(c, laws).nodes.contains_key(n) <==> has_node(c, n),
        forall|n: GraphNodeId|
            has_node(c, n) ==> #[trigger] block_graph(c, laws).nodes[n] == node_at(c, n.base)
                && toy_node_ok(c, n.base),
{
    reveal(block_graph);
    assert forall|n: GraphNodeId| has_node(c, n) implies toy_node_ok(c, n.base) by {
        lemma_toy_node_ok(c, n.base);
    }
}

proof fn lemma_graph_acyclic(c: BlockModel, laws: LawEnv)
    ensures
        same_step_acyclic(block_graph(c, laws)),
{
    reveal(toy_node_ok);
    lemma_nodes(c, laws);
    let g = block_graph(c, laws);
    let rank = |n: GraphNodeId| n.base;
    assert forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i
            < g.nodes[n].inputs.len() implies g.nodes[n].inputs[i].window.pick is Each && (
    g.nodes[n].inputs[i].window.lo == 0 ==> rank(g.nodes[n].inputs[i].source) < rank(n)) by {
        assert(toy_node_ok(c, n.base));
    }
    lemma_ranked_each(g, rank);
}

proof fn lemma_graph_nodes(c: BlockModel, laws: LawEnv)
    ensures
        operator_graph_nodes_ok(block_graph(c, laws)),
{
    reveal(block_graph);
    reveal(toy_node_ok);
    lemma_nodes(c, laws);
    let g = block_graph(c, laws);
    assert forall|n: GraphNodeId| #[trigger] g.nodes.contains_key(n) implies {
        &&& g.kinds.contains_key(g.nodes[n].op)
        &&& forall|i: int|
            0 <= i < g.nodes[n].inputs.len() ==> g.nodes.contains_key(
                #[trigger] g.nodes[n].inputs[i].source,
            )
        &&& forall|i: int|
            0 <= i < g.nodes[n].inputs.len() ==> window_wf(#[trigger] g.nodes[n].inputs[i].window)
        &&& (g.kinds[g.nodes[n].op] is ClientInput || g.kinds[g.nodes[n].op] is Weight)
            ==> g.nodes[n].inputs.len() == 0
    } by {
        assert(toy_node_ok(c, n.base));
    }
}

proof fn lemma_graph_stages(c: BlockModel, laws: LawEnv)
    ensures
        stage_closed(block_graph(c, laws)),
{
    reveal(block_graph);
    reveal(toy_node_ok);
    lemma_nodes(c, laws);
    let g = block_graph(c, laws);
    assert forall|s: StageId, n: GraphNodeId, i: int|
        #![trigger g.stages[s].contains(n), g.nodes[n].inputs[i]]
        g.stages.contains_key(s) && g.padding.pad != Some(s) && g.stages[s].contains(n)
            && g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len()
            && g.nodes[n].inputs[i].window.lo == 0 implies g.stages[s].contains(
        g.nodes[n].inputs[i].source,
    ) by {
        assert(toy_node_ok(c, n.base));
        if s == prompt_stage() {
            reveal(node_at);
            assert(node_at(c, 0).inputs.len() == 0);
        }
    }
}

/// The graph is well formed, for every number of layers and every size.
proof fn lemma_block_graph_wf(c: BlockModel, laws: LawEnv)
    ensures
        operator_graph_wf(block_graph(c, laws)),
{
    reveal(block_graph);
    lemma_nodes(c, laws);
    lemma_graph_acyclic(c, laws);
    lemma_graph_nodes(c, laws);
    lemma_graph_stages(c, laws);
    lemma_no_padding(block_graph(c, laws));
}

// ---------------------------------------------------------------- The step graph
/// The load step.
spec fn weights_step() -> Step {
    Step { stage: load_stage(), parents: IMap::empty(), last: StepId(0) }
}

/// The parents every step but the load step has.
spec fn loaded() -> IMap<EdgeId, StepId> {
    IMap::empty().insert(load_edge(), StepId(0))
}

/// Step `j` of a request that starts at step `base`: its `tokens` prompt tokens, then its rounds.
/// Step 0 is the load step.
spec fn request_step(base: nat, tokens: nat, j: nat) -> Step {
    if j < tokens {
        Step {
            stage: prompt_stage(),
            parents: if j == 0 {
                loaded()
            } else {
                loaded().insert(prompt_edge(), StepId((base + j - 1) as nat))
            },
            last: StepId(base + j),
        }
    } else {
        let whole = loaded().insert(prompt_edge(), StepId((base + tokens - 1) as nat));
        Step {
            stage: round_stage(),
            parents: if j == tokens {
                whole
            } else {
                whole.insert(round_edge(), StepId((base + j - 1) as nat))
            },
            last: StepId(base + j),
        }
    }
}

/// Steps `base .. base + tokens + rounds` of `d` are one request's, in order, and step 0 is the
/// load step.
spec fn holds_request(d: StepGraph, base: nat, tokens: nat, rounds: nat) -> bool {
    &&& tokens >= 1
    &&& 0 < base
    &&& d.steps[0] == weights_step()
    &&& base + tokens + rounds <= d.steps.len()
    &&& forall|j: nat|
        j < tokens + rounds ==> d.steps[(base + j) as int] == #[trigger] request_step(
            base,
            tokens,
            j,
        )
}

/// The steps of one request.
spec fn request_steps(base: nat, tokens: nat, rounds: nat) -> Seq<Step> {
    Seq::new(tokens + rounds, |j: int| request_step(base, tokens, j as nat))
}

/// Prompt token `j` has the `j` tokens before it as ancestors.
proof fn lemma_prompt_chain(d: StepGraph, base: nat, tokens: nat, rounds: nat, j: nat)
    requires
        holds_request(d, base, tokens, rounds),
        j < tokens,
    ensures
        depth(d, StepId(base + j), prompt_edge()) == j,
    decreases j,
{
    let st = request_step(base, tokens, j);
    assert(d.steps[(base + j) as int] == st);
    if j > 0 {
        lemma_prompt_chain(d, base, tokens, rounds, (j - 1) as nat);
        assert(parent(d, StepId(base + j), prompt_edge()) == Some(StepId((base + j - 1) as nat)));
    }
}

/// From a round, the ancestor at distance `k` along the prompt edge is prompt token `tokens - k`.
proof fn lemma_round_to_prompt_token(
    d: StepGraph,
    base: nat,
    tokens: nat,
    rounds: nat,
    i: nat,
    k: nat,
)
    requires
        holds_request(d, base, tokens, rounds),
        i < rounds,
        1 <= k <= tokens,
    ensures
        ancestor(d, StepId(base + tokens + i), prompt_edge(), k) == Some(
            StepId((base + tokens - k) as nat),
        ),
    decreases k,
{
    let s = StepId(base + tokens + i);
    if k == 1 {
        assert(d.steps[(base + (tokens + i)) as int] == request_step(base, tokens, tokens + i));
        reveal_with_fuel(ancestor, 2);
    } else {
        lemma_round_to_prompt_token(d, base, tokens, rounds, i, (k - 1) as nat);
        let j = (tokens - k + 1) as nat;
        assert(d.steps[(base + j) as int] == request_step(base, tokens, j));
    }
}

/// **What a round reads across steps**: every token of its own request's prompt, in order and none
/// twice, the round before it if it is not the first, and the load step.
proof fn lemma_round_windows(d: StepGraph, base: nat, tokens: nat, rounds: nat, i: nat)
    requires
        holds_request(d, base, tokens, rounds),
        i < rounds,
    ensures
        window_steps(d, StepId(base + tokens + i), whole_prompt()) =~= Seq::new(
            tokens,
            |j: int| StepId((base + j) as nat),
        ),
        window_steps(d, StepId(base + tokens + i), round_before()) =~= if i == 0 {
            Seq::empty()
        } else {
            seq![StepId((base + tokens + i - 1) as nat)]
        },
        window_steps(d, StepId(base + tokens + i), load_step()) =~= seq![StepId(0)],
{
    let s = StepId(base + tokens + i);
    assert(d.steps[(base + (tokens + i)) as int] == request_step(base, tokens, tokens + i));
    lemma_window_before(d, s, round_edge());
    lemma_window_before(d, s, load_edge());
    lemma_prompt_chain(d, base, tokens, rounds, (tokens - 1) as nat);
    assert(parent(d, s, prompt_edge()) == Some(StepId((base + tokens - 1) as nat)));
    assert(depth(d, s, prompt_edge()) == tokens);
    assert forall|j: int| 0 <= j < tokens implies #[trigger] window_steps(d, s, whole_prompt())[j]
        == StepId((base + j) as nat) by {
        lemma_round_to_prompt_token(d, base, tokens, rounds, i, (tokens - j) as nat);
    }
}

} // verus!
