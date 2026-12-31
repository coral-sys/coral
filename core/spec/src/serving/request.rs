//! A request in the claim's terms: what it asked for, which steps of the run are its own, and where
//! the words it reads came from.
#[cfg(verus_keep_ghost)]
use crate::serving::aux_inputs::{StepContext, aux_input_leaf, aux_input_step, aux_input_node};
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::optimized_graph;
use crate::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use crate::model::eval::CodecEnv;
use crate::model::eval::Sem;
#[cfg(verus_keep_ghost)]
use crate::model::graph::{
    DepWindow, OperatorGraph, GraphNodeId, StepGraph, ValueId, input_ids, instantiated, is_pad,
    parent, window_steps,
};
#[cfg(verus_keep_ghost)]
use crate::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use crate::model::graph::StageId;
use crate::model::graph::{EdgeId, StepId};
#[cfg(verus_keep_ghost)]
use crate::serving::links::{LeafDependence, LinksV, no_lookback_reads, closed_over_request_local};
#[cfg(verus_keep_ghost)]
use crate::execution::run::{input_node, leaf_env};
use crate::execution::run::Run;
#[cfg(verus_keep_ghost)]
use crate::model::value::tensor_named;
use crate::model::value::{GhostNamedTensor, RuleIx, TensorDataV};
use vstd::prelude::*;

verus! {

/// A request id, fresh when the engine admits the request.
pub struct ReqId(
    /// The id's number.
    pub u64,
);

/// `Chunk` as ghost data.
pub ghost struct ChunkV {
    /// The first output place.
    pub at: nat,
    /// The output.
    pub data: TensorDataV,
    /// The output is final.
    pub settled: bool,
}

/// `Request` as ghost data.
pub ghost struct ReqInput {
    /// The inputs.
    pub inputs: Seq<GhostNamedTensor>,
    /// The parameters.
    pub params: Seq<GhostNamedTensor>,
    /// The decode rule.
    pub rule: RuleIx,
}

impl ReqInput {
    /// The input tensor with this name.
    // verus-lint: allow(no-new-open-spec): a one-line lookup every rule reads
    pub open spec fn input(self, name: Seq<char>) -> Option<TensorDataV> {
        tensor_named(self.inputs, name)
    }

    /// The parameter with this name.
    // verus-lint: allow(no-new-open-spec): a one-line lookup every rule reads
    pub open spec fn param(self, name: Seq<char>) -> Option<TensorDataV> {
        tensor_named(self.params, name)
    }
}

/// What the request table holds of a request: what it asked for, and which steps of the run are its
/// own.
pub ghost struct ReqSpec {
    /// What the request asked for, as admitted.
    pub input: ReqInput,
    /// The seed of its random choices: the client's when it gave one (`StepRule::client_seed`),
    /// else the number the engine drew at admission.
    pub resolved_seed: u64,
    /// Where its own steps begin on its input chain; the steps before are shared with another
    /// request.
    pub base: nat,
    /// The step that yields its first output.
    pub first_out: nat,
    /// Its own steps: its input steps from `base` on, its first output step, and every step it went
    /// on to. It grows as the request goes on.
    pub own: ISet<StepId>,
}

/// The request table of a run.
pub type RequestMap = Map<ReqId, ReqSpec>;

/// How many steps come before a step on each edge.
pub type Depth = spec_fn(EdgeId) -> nat;

/// What a rule's requests were served with: the meanings, the deployment, the run, and the rule's
/// own requests.
pub ghost struct Served {
    /// What the ops and number formats mean.
    pub sem: Sem,
    /// The deployment.
    pub d: Deployment,
    /// The run.
    pub r: Run,
    /// The requests: of all rules, as in a run of a trace (`run_of`, `read_run`), or of one rule
    /// alone (`rule_run`).
    pub m: RequestMap,
}

/// The steps of a run.
// verus-lint: allow(no-new-open-spec): four fields of the run, put side by side
pub open spec fn served_step_context(w: Served) -> StepContext {
    StepContext { g: optimized_graph(w.d), cx: w.sem.codecs, d: w.r.step_graph, ing: w.r.ingress }
}

/// The depths of step `s`, for the graph `g` the run executes.
// verus-lint: allow(no-new-open-spec): one function per step
pub open spec fn steps_before_on_edges(
    g: OperatorGraph,
    step_graph: StepGraph,
    s: StepId,
) -> Depth {
    |e: EdgeId| steps_before(g, step_graph, s, e)
}

/// The step whose output step `s` takes in on the device, if it does: its parent on the feed edge.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn feed_parent(step_graph: StepGraph, l: LinksV, s: StepId) -> Option<StepId> {
    match l.feed {
        Some(f) => parent(step_graph, s, f.edge),
        None => None,
    }
}

/// Step `p` is step `s`'s parent on edge `e`.
// verus-lint: allow(no-new-open-spec): one equation
pub open spec fn follows(step_graph: StepGraph, s: StepId, p: StepId, e: EdgeId) -> bool {
    parent(step_graph, s, e) == Some(p)
}

/// Step `s` has the same parent as step `p` on each edge of `kept`.
// verus-lint: allow(no-new-open-spec): one equation an edge, which the claim reads
#[verifier::opaque]
pub open spec fn keeps_parents(
    step_graph: StepGraph,
    s: StepId,
    p: StepId,
    kept: Seq<EdgeId>,
) -> bool {
    forall|k: int|
        0 <= k < kept.len() ==> parent(step_graph, s, #[trigger] kept[k]) == parent(
            step_graph,
            p,
            kept[k],
        )
}

/// The request table of a run cut to its first `n` steps: the requests whose first output step is
/// below `n`, each with its own steps below `n`. (A request's last input step is at most its first
/// output step, so it is below `n` too.)
// verus-lint: allow(no-new-open-spec): the cut of the table that the theorem for a running server speaks of
pub open spec fn requests_before_step(m: RequestMap, n: nat) -> RequestMap {
    Map::new(
        m.dom().filter(|q: ReqId| m[q].first_out < n),
        |q: ReqId| ReqSpec { own: ISet::new(|s: StepId| m[q].own.contains(s) && s.0 < n), ..m[q] },
    )
}

/// How many steps that are not padding come before step `s` on edge `e`. Padding before a request's
/// first step shifts nothing.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn steps_before(g: OperatorGraph, step_graph: StepGraph, s: StepId, e: EdgeId) -> nat
    decreases s.0,
{
    match parent(step_graph, s, e) {
        Some(p) => if p.0 < s.0 {
            steps_before(g, step_graph, p, e) + if is_pad(g, step_graph, p) {
                0
            } else {
                1nat
            }
        } else {
            0
        },
        None => 0,
    }
}

/// Request `q`'s input chain: the one that ends at its last input step (empty if it has none).
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn chain_of(r: Run, l: LinksV, q: ReqSpec) -> Seq<StepId> {
    match last_input(r, l, q) {
        Some(x) => input_chain(r, l, x),
        None => Seq::empty(),
    }
}

/// The chain that ends at step `s` on edge `e`, first step first: `s` and every step before it on
/// `e`.
#[verifier::opaque]
pub open spec fn edge_chain(d: StepGraph, e: EdgeId, s: StepId) -> Seq<StepId> {
    window_steps(d, s, DepWindow { edge: e, lo: 0, hi: None, pick: Pick::Each })
}

/// The input chain that ends at step `s`, first step first: `s` and every step before it on the
/// input edge.
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn input_chain(r: Run, l: LinksV, s: StepId) -> Seq<StepId> {
    edge_chain(r.step_graph, l.input_edge, s)
}

/// The tokens of a request's input: token `i` is the `i`-th part of its first input tensor along
/// the first axis, what its `i`-th input step takes in.
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn input_tokens(q: ReqInput) -> Seq<TensorDataV> {
    Seq::new(input_tensor(q).rows(), |i: int| input_tensor(q).row(i))
}

/// The request's input: its first input tensor. A rule that admits a request with no input tensor
/// breaks this reading, so a rule's `admits_ok` excludes such a request.
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn input_tensor(q: ReqInput) -> TensorDataV {
    q.inputs[0].data
}

/// The value step `s` holds at the input node.
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn input_value(l: LinksV, s: StepId) -> ValueId {
    ValueId { step: s, node: l.input_node }
}

/// The last input step of request `q`: `first_out`, or the step before it on the input edge, as the
/// links say.
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn last_input(r: Run, l: LinksV, q: ReqSpec) -> Option<StepId> {
    if l.input_first {
        Some(StepId(q.first_out))
    } else {
        parent(r.step_graph, StepId(q.first_out), l.input_edge)
    }
}

/// The rule's value of leaf `n` at step `s` of request `q`: `place(at, n)` for a leaf marked by
/// place, and `request(input, resolved_seed, at, n)` for one marked by request, where `at` is the
/// step's depth on every edge (padding not counted).
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn leaf_value(
    w: Served,
    l: LinksV,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
    q: ReqSpec,
    s: StepId,
    n: GraphNodeId,
) -> TensorDataV {
    let at = steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, s);
    if l.marks(n, LeafDependence::ByPlace) {
        place(at, n)
    } else {
        request(q.input, q.resolved_seed, at, n)
    }
}

/// Step `p` is a load step: of the load stage, taking in no input token at all.
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn load_step(w: Served, l: LinksV, p: StepId) -> bool {
    p.0 < w.r.step_graph.steps.len() && w.r.step_graph.steps[p.0 as int].stage == l.load_stage
        && !takes_input_token(w.r, l, p)
}

/// Step `s` took in an input token: the run received a value for it at the input node.
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn takes_input_token(r: Run, l: LinksV, s: StepId) -> bool {
    r.ingress.contains_key(input_value(l, s))
}

/// Stage `st` is one whose steps take in an input token: the input stage, the first-output stage
/// when the first output step takes in the last token, or the going-on stage when such a step takes
/// its token at the input node.
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn input_token_stage(l: LinksV, st: StageId) -> bool {
    st == l.input_stage || l.input_first && st == l.first_stage || l.fed && st == l.stage
}

/// Step `s` computed on an input token: it has the input node (the graph instantiates it at the
/// step's stage), and its stage is one that takes in an input token and is not the load stage.
#[verifier::opaque]
pub open spec fn input_token_step(w: Served, l: LinksV, s: StepId) -> bool {
    &&& s.0 < w.r.step_graph.steps.len()
    &&& instantiated(optimized_graph(w.d), w.r.step_graph, input_value(l, s))
    &&& input_token_stage(l, w.r.step_graph.steps[s.0 as int].stage)
    &&& w.r.step_graph.steps[s.0 as int].stage != l.load_stage
}

/// The steps `c` took in exactly the tokens `tokens`, in order: each has its token's meaning at the
/// input node, and no parent on the feed edge, so that value is the word it computed on.
#[verifier::opaque]
pub open spec fn took_input_tokens(
    r: Run,
    l: LinksV,
    cx: CodecEnv,
    c: Seq<StepId>,
    tokens: Seq<TensorDataV>,
) -> bool {
    &&& c.len() == tokens.len()
    &&& forall|i: int|
        0 <= i < c.len() ==> #[trigger] takes_input_token(r, l, c[i]) && feed_parent(
            r.step_graph,
            l,
            c[i],
        ) is None && tokens[i].meaning(cx) == Some(r.ingress[input_value(l, c[i])])
}

/// What a leaf value `v` that request `q` reads is: a padding step's (a zero); a weight (the same
/// for every request); the input node at the step at place `i` of `q`'s input chain, holding `q`'s
/// token `i`; another client leaf, holding the rule's value for `q` (`leaf_value`); the leaf of a
/// kind of value, at a step that holds an auxiliary input of `q` of that kind; or the input node at
/// an own step off the chain, holding a word the engine fed.
#[verifier::opaque]
pub open spec fn leaf_case(
    w: Served,
    l: LinksV,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
    q: ReqSpec,
    v: ValueId,
) -> bool {
    let g = optimized_graph(w.d);
    let c = chain_of(w.r, l, q);
    ||| is_pad(g, w.r.step_graph, v.step)
    ||| g.kinds[g.nodes[v.node].op] is Weight
    ||| v.node == l.input_node && exists|i: int|
        0 <= i < c.len() && #[trigger] c[i] == v.step && input_tokens(q.input)[i].meaning(
            w.sem.codecs,
        ) == Some(w.r.ingress[v])
    ||| aux_input_leaf(served_step_context(w), l, q.input, v)
    ||| v.node != l.input_node && !aux_input_node(l, v.node) && input_node(w.d, v.node)
        && leaf_value(w, l, place, request, q, v.step, v.node).meaning(w.sem.codecs) == Some(
        w.r.ingress[v],
    )
    ||| v.node == l.input_node && q.own.contains(v.step) && !c.contains(v.step)
        && w.r.engine_fed.contains(v)
}

/// What a request's own settings reach stays in their step: `t` holds every leaf marked
/// `ByRequestLocal` and everything a step computes from a member at that same step, and no window
/// on an earlier step reads a member except a read of the output before (`reads_parent`,
/// `reads_feed`). `local_leaves_stay` asks for such a set that holds the output too.
// verus-lint: allow(no-new-open-spec): a named piece of `request_dependencies_and_leaves_valid`, read as stated by the rules that prove claims from it
pub open spec fn local_ok(g: OperatorGraph, l: LinksV, t: ISet<GraphNodeId>) -> bool {
    closed_over_request_local(g, l, t) && no_lookback_reads(g, l, t)
}

/// Value `v` is one request `q` may read: a value of an own step; a value of a step of `q`'s input
/// chain at a node outside `t` (a shared step's word and what it computes from words and places,
/// never another request's settings); a value of a padding step; a value of a load step (of the
/// load stage, and took no input token); or a value of a step that holds an auxiliary input of `q`.
// verus-lint: allow(no-new-open-spec): a named piece of `request_dependencies_and_leaves_valid`, read as stated by the rules that prove claims from it
pub open spec fn q_value(
    w: Served,
    l: LinksV,
    t: ISet<GraphNodeId>,
    q: ReqSpec,
    v: ValueId,
) -> bool {
    ||| q.own.contains(v.step)
    ||| chain_of(w.r, l, q).contains(v.step) && !t.contains(v.node)
    ||| is_pad(optimized_graph(w.d), w.r.step_graph, v.step)
    ||| load_step(w, l, v.step)
    ||| aux_input_step(served_step_context(w), l, q.input, v.step)
}

/// A path of reads: each value reads the next.
#[verifier::opaque]
pub open spec fn read_path(g: OperatorGraph, d: StepGraph, p: Seq<ValueId>) -> bool {
    &&& p.len() >= 1
    &&& forall|m: int| 0 <= m < p.len() - 1 ==> #[trigger] reads(g, d, p[m], p[m + 1])
}

/// The value `v` reads `u`: `v` is instantiated, and `u` is a member of the window of one of its
/// node's inputs.
#[verifier::opaque]
pub open spec fn reads(g: OperatorGraph, d: StepGraph, v: ValueId, u: ValueId) -> bool {
    instantiated(g, d, v) && exists|i: int, j: int|
        0 <= i < input_ids(g, d, v).len() && 0 <= j < input_ids(g, d, v)[i].len()
            && #[trigger] input_ids(g, d, v)[i][j] == u
}

/// **What a request's reads reach is its own, and each leaf is as its rule says**, for the links
/// `l` and the leaf values `place` and `request`: for one set `t` that `local_ok` allows, the same
/// for every request, every path of reads that starts at an own step of a request of the table
/// reads only values that request may read, and each instantiated leaf on it is as `leaf_case`
/// says.
#[verifier::opaque]
pub open spec fn request_dependencies_and_leaves_valid(
    w: Served,
    l: LinksV,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
) -> bool {
    exists|t: ISet<GraphNodeId>| #[trigger]
        local_ok(optimized_graph(w.d), l, t) && forall|qid: ReqId, p: Seq<ValueId>, m: int|
            #![trigger q_value(w, l, t, w.m[qid], p[m])]
            w.m.contains_key(qid) && read_path(optimized_graph(w.d), w.r.step_graph, p)
                && w.m[qid].own.contains(p[0].step) && 0 <= m < p.len() ==> q_value(
                w,
                l,
                t,
                w.m[qid],
                p[m],
            ) && (instantiated(optimized_graph(w.d), w.r.step_graph, p[m]) && leaf_env(
                w.d,
                w.r,
            ).contains_key(p[m]) ==> leaf_case(w, l, place, request, w.m[qid], p[m]))
}

} // verus!
