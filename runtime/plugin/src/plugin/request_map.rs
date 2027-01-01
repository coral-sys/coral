//! Which steps of a run belong to which request, and what they took in: `request_map_ok`. Every
//! claim about a request's output rests on it.
//!
//! A request's input is a tensor whose first axis is the steps that take it in: row `i` is what its
//! `i`-th input step takes in (a token prompt has one token per row). The step rule's links
//! (`LinksV`) name the edge on which an input step follows the one before it (`input_edge`), the
//! node at which a step holds its row (`input_node`), where the last input step is (`input_first`),
//! and the stages of input steps and of first output steps. The request table names each request's
//! own steps (`ReqSpec::own`). The table holds only requests that got a first output step; a
//! request that ended before it has none and is not in the table. For each request of the table,
//! with `c` the input chain that ends at its last input step:
//!
//! - R1. `first_out` is a step of the run, of the first-output stage.
//! - R2. The last input step is `first_out` itself when `input_first` (a token model), or else the
//!   step before `first_out` on the input edge, with `first_out` taking in no row and having no
//!   parent on `across` or `within` (block diffusion: the first round follows the last prompt step
//!   and no round). So a token model whose `first_out` lost its row is refused, not read as the
//!   second shape.
//! - R3. `c`, read along the input edge from its first step, took in exactly the request's rows, in
//!   order: the token at each step's input node is its row's meaning, whoever put it there. A step
//!   below `base` may hold a token the engine fed for another request (a page of generated tokens
//!   shared, as vLLM does), when that token equals this request's row at that place. No step of `c`
//!   has a parent on the feed edge: a step that took its token in on the device reads the output of
//!   the step before, which the other request sampled with its own settings, so it is never shared
//!   and never stands in a prompt. Every step of `c` has the input node (its stage instantiates
//!   it), and is of a stage that takes in a row (the input stage; the first-output stage when
//!   `input_first`; the going-on stage when `fed`) and is not the load stage; by the rule's check
//!   such a stage reads no output back. Nothing else of the other request reaches this one: a
//!   shared step's values depend only on the tokens of its chain, and its by-request leaves
//!   (settings) reach no later step (the rule's check).
//! - R4. `base` is a place on `c`, `0 <= base <= c.len()`. The steps of `c` from place `base` on
//!   are exactly its steps that are the request's own; each holds a row a client sent (the engine
//!   fed none of them), and each but `first_out` is of the input stage. The steps before are shared
//!   with an earlier request whose rows agree; one of them may hold a token the engine fed, a token
//!   that request generated. With `base == c.len()` the whole chain is shared (block diffusion may
//!   share a whole prompt; a token model always runs its own last row, by its policy's choice).
//! - R5. `first_out` is an own step; every own step is a step of the run, not of the load stage;
//!   two requests have no own step in common.
//! - R6. Every parent, on any edge, of an own step is an own step, a step of `c`, or a padding
//!   step; and every parent, on any edge, of a step of `c`, whoever owns it, is a step of `c` or a
//!   padding step. Two more parents are allowed. On the load edge: the load step, of the load
//!   stage, which takes in no row and is no request's (the rule's check keeps every node of that
//!   stage a weight, or computed from weights alone). On the edge of a kind of auxiliary input: a
//!   step that holds an auxiliary input of this request. So nothing a request's steps read comes
//!   from another request's steps. An own step has its feed parent among its own steps or padding,
//!   and so its `across` and `within` parents when its stage may read an output back over them
//!   (`reads_own`), so it never reads an output a shared step put out with another request's
//!   settings.
//! - R7. An own step that is not on `c` holds no row a client sent at the input node.
//! - R8. The auxiliary inputs of the request stand where the prompt has them (`values_ok`). A step
//!   that holds such a value is no request's own: two requests with the same bytes may read one.
//! - R9. The parent on the load edge of a step that holds such a value, if it has one, is a load
//!   step (`values_loaded`).
//!
//! Together, the own steps and `c` are every step whose values the request's output may depend on,
//! beside padding, the load step and the steps that hold its auxiliary inputs. That every step
//! delivered to the request is an own step is the engine's delivery condition (`steps_owned`). The
//! definitions behind R3, R4, R6, R8 and R9 are opaque: read them with `reveal`.
//! `leaves_ok` then fixes every other client leaf of a request's steps: its position, its sampling
//! settings, its seed. The child module `reach` proves `request_dependencies_and_leaves_valid` from
//! them. Every value read is of one of these: the request's own steps; a shared prefix step that
//! took the request's own rows, at a node that no request's settings reach; padding; the load step;
//! or a step that holds an auxiliary input of the request.
#[cfg(verus_keep_ghost)]
use super::step_rule::{lemma_map_upto, StepRule};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{load_stage_ok, weights_loaded};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    Depth, ReqId, ReqInput, ReqSpec, RequestMap, Served, chain_of, edge_chain, feed_parent,
    input_tokens, input_value, last_input, leaf_value, load_step, requests_before_step,
    input_token_stage, input_token_step, served_step_context, takes_input_token, took_input_tokens,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::decode::DecodeSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{GhostNamedTensor, TensorDataV};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{LeafDependence, LinksV};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    ancestor, step_graph_wf, depth, group_end, instantiated, is_pad, parent, reads_group,
    window_steps, DepWindow, EdgeId, OperatorGraph, GraphNodeId, StageId, StepGraph, StepId,
    ValueId,
};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{
    begun, aux_input_kinds_ok, aux_inputs_fit, aux_input_step, in_placeholder_run,
    keeps_aux_inputs, nth_named, together_end, uses, uses_kind, reads_own_aux_inputs,
    aux_input_edge,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{ends_with, group_of_one};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    groups_in_one_invocation, in_invocation, input_node, runs_last_of_group, Run,
};
use vstd::prelude::*;

pub mod resumption;
mod controls;
pub mod reach;

verus! {

/// Step `s` holds a row a client sent: one the engine did not feed.
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn client_row(r: Run, l: LinksV, s: StepId) -> bool {
    takes_input_token(r, l, s) && !r.engine_fed.contains(input_value(l, s))
}

/// R4. `base` is a place on `c`; the steps of `c` from that place on are exactly those in `q.own`;
/// each takes in a token that a client sent, and each but `first_out` is of the input stage.
#[verifier::opaque]
pub open spec fn own_input(r: Run, l: LinksV, c: Seq<StepId>, q: ReqSpec) -> bool {
    &&& q.base <= c.len()
    &&& forall|i: int| 0 <= i < c.len() ==> (#[trigger] q.own.contains(c[i]) <==> i >= q.base)
    &&& forall|i: int| q.base <= i < c.len() ==> #[trigger] client_row(r, l, c[i])
    &&& forall|i: int|
        q.base <= i < c.len() && c[i] != StepId(q.first_out) ==> r.step_graph.steps[(
        #[trigger] c[i]).0 as int].stage == l.input_stage
}

/// Every parent of step `s`, on any edge, is in `inside` or is a padding step, or it is a load step
/// on the load edge, or on the edge of a kind of value a step that holds an auxiliary input of
/// request `q`.
#[verifier::opaque]
pub open spec fn parents_in(
    w: Served,
    l: LinksV,
    q: ReqInput,
    s: StepId,
    inside: spec_fn(StepId) -> bool,
) -> bool {
    forall|e: EdgeId| #[trigger]
        parent(w.r.step_graph, s, e) matches Some(p) ==> inside(p) || is_pad(
            optimized_graph(w.d),
            w.r.step_graph,
            p,
        ) || e == l.load_edge && load_step(w, l, p) || aux_input_edge(l, e) && holds_aux_input(
            w,
            l,
            q,
            p,
        )
}

/// Step `e` of the run holds an auxiliary input of `q`.
// verus-lint: allow(no-new-open-spec): the core's word for it, of a run
pub open spec fn holds_aux_input(w: Served, l: LinksV, q: ReqInput, e: StepId) -> bool {
    aux_input_step(served_step_context(w), l, q, e)
}

/// R8. **The auxiliary inputs of the request stand where the prompt has them.** They fit the
/// prompt; each step `c[i]` reads the request's own value of each kind that row `i` has, by its
/// bytes, and none where the row has none; the rows of one value that are computed together are, up
/// to the last of them, and every other row is computed alone; and where the first output step
/// comes after the input, it reads what the last row reads.
#[verifier::opaque]
pub open spec fn values_ok(w: Served, l: LinksV, c: Seq<StepId>, q: ReqSpec) -> bool {
    &&& aux_inputs_fit(l, q.input)
    &&& forall|i: int|
        0 <= i < c.len() ==> reads_own_aux_inputs(
            served_step_context(w),
            l,
            q.input,
            #[trigger] c[i],
            i,
        ) && ends_with(w.r.step_graph, c, i, together_end(l, q.input, i))
    &&& !l.input_first && c.len() > 0 ==> keeps_aux_inputs(
        l,
        w.r.step_graph,
        StepId(q.first_out),
        c.last(),
    )
}

/// R6. The parents of an own step are own steps, steps of `c` or padding; the parents of a step of
/// `c` are steps of `c` or padding; and either may have a step that holds an auxiliary input of the
/// request, on the edge of its kind.
#[verifier::opaque]
pub open spec fn parents_stay(
    w: Served,
    l: LinksV,
    q: ReqInput,
    c: Seq<StepId>,
    own: ISet<StepId>,
) -> bool {
    &&& forall|s: StepId| #[trigger]
        own.contains(s) ==> parents_in(w, l, q, s, |p: StepId| own.contains(p) || c.contains(p))
    &&& forall|i: int|
        0 <= i < c.len() ==> parents_in(w, l, q, #[trigger] c[i], |p: StepId| c.contains(p))
}

/// An own step `s` reads back only outputs of the request's own steps, or padding, never of a
/// shared step: what it reads back was put out by this request, not sampled with another request's
/// settings.
/// - Its parent on the feed edge is own or padding, at every stage. A rule may have one stage for
///   its first output step and the later ones, so no stage can be left out.
/// - Its parents on `across` and `within` are, at every stage that may read an output over them:
///   every stage but the input stage, and the first-output stage when it takes in the last row.
///   Those two read no output there (`stages_ok`), and their parent on that edge may be the last
///   shared step: the first own step of a token model with a shared prefix follows it.
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn reads_own(w: Served, l: LinksV, own: ISet<StepId>, s: StepId) -> bool {
    let st = w.r.step_graph.steps[s.0 as int].stage;
    &&& st != l.input_stage && !(l.input_first && st == l.first_stage) ==> {
        &&& parent(w.r.step_graph, s, l.across) matches Some(p) ==> own.contains(p) || is_pad(
            optimized_graph(w.d),
            w.r.step_graph,
            p,
        )
        &&& parent(w.r.step_graph, s, l.within) matches Some(p) ==> own.contains(p) || is_pad(
            optimized_graph(w.d),
            w.r.step_graph,
            p,
        )
    }
    &&& feed_parent(w.r.step_graph, l, s) matches Some(p) ==> own.contains(p) || is_pad(
        optimized_graph(w.d),
        w.r.step_graph,
        p,
    )
}

/// Request `q` is placed in the run as R1 to R7 say.
#[verifier::opaque]
pub open spec fn request_ok(w: Served, l: LinksV, q: ReqSpec) -> bool {
    let r = w.r;
    let c = chain_of(r, l, q);
    let f = StepId(q.first_out);
    &&& q.first_out < r.step_graph.steps.len() && r.step_graph.steps[q.first_out as int].stage
        == l.first_stage
    &&& !l.input_first ==> !takes_input_token(r, l, f) && parent(r.step_graph, f, l.across) is None
        && parent(r.step_graph, f, l.within) is None
    &&& last_input(r, l, q) is Some
    &&& took_input_tokens(r, l, w.sem.codecs, c, input_tokens(q.input))
    &&& forall|i: int| 0 <= i < c.len() ==> input_token_step(w, l, #[trigger] c[i])
    &&& own_input(r, l, c, q)
    &&& q.own.contains(f)
    &&& forall|s: StepId| #[trigger]
        q.own.contains(s) ==> s.0 < r.step_graph.steps.len() && r.step_graph.steps[s.0 as int].stage
            != l.load_stage
    &&& parents_stay(w, l, q.input, c, q.own)
    &&& values_ok(w, l, c, q)
    &&& forall|s: StepId| #[trigger] q.own.contains(s) ==> reads_own(w, l, q.own, s)
    &&& forall|s: StepId| #[trigger] q.own.contains(s) && !c.contains(s) ==> !client_row(r, l, s)
}

/// R9. **A step that holds a value reads the weights of the load step**, as every other step does:
/// its parent on the load edge, if it has one, is a load step.
#[verifier::opaque]
pub open spec fn values_loaded(w: Served, l: LinksV) -> bool {
    forall|q: ReqId, s: StepId| #[trigger]
        w.m.contains_key(q) && #[trigger] holds_aux_input(w, l, w.m[q].input, s) ==> (parent(
            w.r.step_graph,
            s,
            l.load_edge,
        ) matches Some(p) ==> load_step(w, l, p))
}

/// **A rule with no kind of auxiliary input fits a graph in which every input takes each step of
/// its range**, and which has the load's stage: there is no kind to ask anything of, and no input
/// reads a whole group.
pub proof fn lemma_no_kind_fits(g: OperatorGraph, l: LinksV)
    requires
        l.aux_input_kinds.len() == 0 && weights_loaded(g, l),
        forall|n: GraphNodeId, i: int|
            #![trigger g.nodes[n].inputs[i]]
            g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len()
                ==> g.nodes[n].inputs[i].window.pick is Each,
    ensures
        aux_input_kinds_ok(g, l),
{
    assert forall|e: EdgeId| !#[trigger] reads_group(g, e) by {
        reveal(reads_group);
    }
    reveal(weights_loaded);
    reveal(load_stage_ok);
    reveal(aux_input_kinds_ok);
}

/// Under a rule with no kind of auxiliary input no step holds one, so R9 holds.
pub proof fn lemma_no_kind_loaded(w: Served, l: LinksV)
    requires
        l.aux_input_kinds.len() == 0,
    ensures
        values_loaded(w, l),
        forall|q: ReqInput, s: StepId| !#[trigger] holds_aux_input(w, l, q, s),
{
    reveal(aux_input_step);
    reveal(values_loaded);
}

/// **What is computed together stays on its request's input**: a group that begins on a request's
/// input chain ends on it; an own step that is not on the chain, and each from the first output
/// step on, is computed alone; and so is a step of padding.
#[verifier::opaque]
pub open spec fn groups_stay(w: Served, l: LinksV) -> bool {
    &&& forall|q: ReqId, s: StepId| #[trigger]
        w.m.contains_key(q) && #[trigger] chain_of(w.r, l, w.m[q]).contains(s) ==> chain_of(
            w.r,
            l,
            w.m[q],
        ).contains(group_end(w.r.step_graph, s))
    &&& forall|q: ReqId, s: StepId|
        w.m.contains_key(q) && #[trigger] w.m[q].own.contains(s) ==> group_of_one(w.r.step_graph, s)
            || chain_of(w.r, l, w.m[q]).contains(s) && s.0 < w.m[q].first_out
    &&& forall|s: StepId| #[trigger]
        is_pad(optimized_graph(w.d), w.r.step_graph, s) ==> group_of_one(w.r.step_graph, s)
}

/// Each step is computed alone: the last of its group is itself.
#[verifier::opaque]
pub open spec fn steps_lone(d: StepGraph) -> bool {
    forall|i: int| 0 <= i < d.steps.len() ==> (#[trigger] d.steps[i]).last == StepId(i as nat)
}

/// Where each step is alone and no parent comes later, the step graph is well formed.
pub proof fn lemma_lone_wf(d: StepGraph)
    requires
        steps_lone(d),
        forall|i: int, e: EdgeId|
            0 <= i < d.steps.len() && #[trigger] d.steps[i].parents.contains_key(e)
                ==> d.steps[i].parents[e].0 < i,
    ensures
        step_graph_wf(d),
{
    reveal(steps_lone);
    coral_theorems::optimization::eval::lemma_lone_whole(d);
}

/// Where each step is alone, one record computes all of a group.
pub proof fn lemma_lone_recorded(g: OperatorGraph, r: Run)
    requires
        steps_lone(r.step_graph),
        forall|k: int, s: StepId| #[trigger]
            in_invocation(r, k, s) ==> s.0 < r.step_graph.steps.len(),
    ensures
        groups_in_one_invocation(g, r),
{
    reveal(steps_lone);
    reveal(groups_in_one_invocation);
    reveal(runs_last_of_group);
    assert forall|k: int, s: StepId| #[trigger] in_invocation(r, k, s) implies runs_last_of_group(
        r,
        k,
        s,
    ) by {
        assert(r.step_graph.steps[s.0 as int].last == StepId(s.0 as int as nat));
    }
    assert forall|s: StepId| #[trigger]
        is_pad(g, r.step_graph, s) implies r.step_graph.steps[s.0 as int].last == s by {
        assert(r.step_graph.steps[s.0 as int].last == StepId(s.0 as int as nat));
    }
}

/// Where each step is alone, nothing is computed together.
pub proof fn lemma_lone_stay(w: Served, l: LinksV)
    requires
        steps_lone(w.r.step_graph),
    ensures
        groups_stay(w, l),
{
    reveal(steps_lone);
    reveal(groups_stay);
    let d = w.r.step_graph;
    assert forall|s: StepId| #[trigger] group_of_one(d, s) && group_end(d, s) == s by {
        if s.0 < d.steps.len() {
            assert(d.steps[s.0 as int].last == StepId(s.0 as int as nat));
        }
    }
    assert forall|s: StepId| #[trigger] group_end(d, s) == s by {
        assert(group_of_one(d, s));
    }
}

/// **The request map is right**: every request of the table is placed in the run as `request_ok`
/// says, what is computed together stays on its request's input, and two requests have no own step
/// in common. The table is one step rule's (`Served::m` holds the requests that named it); that
/// requests of two rules share no own step either is the engine's, which keeps one record of owners
/// per session.
#[verifier::opaque]
pub open spec fn request_map_ok(w: Served, l: LinksV) -> bool {
    &&& forall|q: ReqId| #[trigger] w.m.contains_key(q) ==> request_ok(w, l, w.m[q])
    &&& groups_stay(w, l)
    &&& forall|q1: ReqId, q2: ReqId, s: StepId|
        w.m.contains_key(q1) && w.m.contains_key(q2) && #[trigger] w.m[q1].own.contains(s)
            && #[trigger] w.m[q2].own.contains(s) ==> q1 == q2
    &&& values_loaded(w, l)
}

/// **A request of tokens alone, for a rule with no kind of auxiliary input**: beside what is asked
/// of its tokens, only that each of its steps is computed alone.
pub proof fn lemma_no_kind_values(w: Served, l: LinksV, c: Seq<StepId>, q: ReqSpec)
    requires
        l.aux_input_kinds.len() == 0 && q.input.inputs.len() <= 1,
        forall|i: int|
            0 <= i < c.len() ==> (#[trigger] c[i]).0 < w.r.step_graph.steps.len() && group_of_one(
                w.r.step_graph,
                c[i],
            ),
    ensures
        values_ok(w, l, c, q),
{
    crate::plugin::aux_inputs::lemma_tokens_alone(l, q.input);
    reveal(reads_own_aux_inputs);
    reveal(keeps_aux_inputs);
    assert forall|i: int| 0 <= i < c.len() implies reads_own_aux_inputs(
        served_step_context(w),
        l,
        q.input,
        #[trigger] c[i],
        i,
    ) && ends_with(w.r.step_graph, c, i, together_end(l, q.input, i)) by {
        assert(forall|k: int| !#[trigger] in_placeholder_run(l, q.input, i, k));
    }
    reveal(values_ok);
}

/// **A step of the prompt has, on the edge of a kind of auxiliary input, no parent, or one that
/// holds an auxiliary input of the request** (R8).
pub proof fn lemma_chain_value(w: Served, l: LinksV, q: ReqId, s: StepId, e: EdgeId)
    requires
        request_map_ok(w, l) && w.m.contains_key(q),
        chain_of(w.r, l, w.m[q]).contains(s) && aux_input_edge(l, e),
    ensures
        parent(w.r.step_graph, s, e) matches Some(p) ==> holds_aux_input(w, l, w.m[q].input, p),
{
    let (c, a) = (chain_of(w.r, l, w.m[q]), w.m[q].input);
    assert(values_ok(w, l, c, w.m[q])) by {
        reveal(request_map_ok);
        reveal(request_ok);
        assert(request_ok(w, l, w.m[q]));
    }
    reveal(values_ok);
    let i = choose|i: int| 0 <= i < c.len() && c[i] == s;
    let k = choose|k: int|
        0 <= k < l.aux_input_kinds.len() && (#[trigger] l.aux_input_kinds[k]).edge == e;
    assert(reads_own_aux_inputs(served_step_context(w), l, a, c[i], i));
    reveal(reads_own_aux_inputs);
    assert(uses_kind(served_step_context(w), l, l.aux_input_kinds[k], a, s, i));
    if let Some(p) = parent(w.r.step_graph, s, e) {
        let j = uses(l.aux_input_kinds[k], a, i)->Some_0;
        lemma_value_named(
            a.inputs,
            l.aux_input_kinds[k].name,
            if l.aux_input_kinds[k].places is Some {
                (begun(l.aux_input_kinds[k], a, i) - 1) as nat
            } else {
                0
            },
            1,
        );
        assert(a.inputs[j as int].name == l.aux_input_kinds[k].name);
        reveal(aux_input_step);
    }
}

/// **What a rule reads of the map to say which steps it kept**: where each request's first output
/// step stands, and that a step of the prompt reads, of the auxiliary inputs, only those of the
/// request. It says nothing of the tokens, nor of the feed edge. So it holds of a run whose steps
/// took tokens on the device too, and of that run as it is read alike.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): opaque: a rule reveals it, or reads `lemma_start_value`
pub open spec fn starts_placed(w: Served, l: LinksV) -> bool {
    &&& forall|q: ReqId| #[trigger]
        w.m.contains_key(q) ==> {
            let f = StepId(w.m[q].first_out);
            &&& f.0 < w.r.step_graph.steps.len() && w.r.step_graph.steps[f.0 as int].stage
                == l.first_stage
            &&& !l.input_first ==> parent(w.r.step_graph, f, l.across) is None && parent(
                w.r.step_graph,
                f,
                l.within,
            ) is None
        }
    &&& forall|q: ReqId, s: StepId, e: EdgeId|
        w.m.contains_key(q) && #[trigger] chain_of(w.r, l, w.m[q]).contains(s)
            && #[trigger] aux_input_edge(l, e) ==> (parent(w.r.step_graph, s, e) matches Some(p)
            ==> holds_aux_input(w, l, w.m[q].input, p))
}

/// The request map gives it.
pub proof fn lemma_starts_placed(w: Served, l: LinksV)
    requires
        request_map_ok(w, l),
    ensures
        starts_placed(w, l),
{
    reveal(starts_placed);
    assert forall|q: ReqId| #[trigger] w.m.contains_key(q) implies request_ok(w, l, w.m[q]) by {
        reveal(request_map_ok);
    }
    reveal(request_ok);
    assert forall|q: ReqId, s: StepId, e: EdgeId|
        w.m.contains_key(q) && #[trigger] chain_of(w.r, l, w.m[q]).contains(s)
            && #[trigger] aux_input_edge(l, e) implies (parent(w.r.step_graph, s, e) matches Some(p)
        ==> holds_aux_input(w, l, w.m[q].input, p)) by {
        lemma_chain_value(w, l, q, s, e);
    }
}

/// What a step of the prompt reads of the auxiliary inputs, from `starts_placed`.
pub proof fn lemma_start_value(w: Served, l: LinksV, q: ReqId, s: StepId, e: EdgeId)
    requires
        starts_placed(w, l) && w.m.contains_key(q),
        chain_of(w.r, l, w.m[q]).contains(s) && aux_input_edge(l, e),
    ensures
        parent(w.r.step_graph, s, e) matches Some(p) ==> holds_aux_input(w, l, w.m[q].input, p),
{
    reveal(starts_placed);
}

/// The tensor that a name and a number find has that name.
proof fn lemma_value_named(s: Seq<GhostNamedTensor>, name: Seq<char>, r: nat, from: nat)
    ensures
        nth_named(s, name, r, from) matches Some(j) ==> from <= j < s.len() && s[j as int].name
            == name,
    decreases s.len() - from,
{
    if from < s.len() {
        if s[from as int].name != name {
            lemma_value_named(s, name, r, from + 1);
        } else if r > 0 {
            lemma_value_named(s, name, (r - 1) as nat, from + 1);
        }
    }
}

/// **A request's last input step is at most its first output step**: the same step, or its parent
/// on the input edge. So a cut that keeps the first output step keeps the last input step
/// (`requests_before_step` keeps both).
pub proof fn lemma_last_input_below(r: Run, l: LinksV, q: ReqSpec)
    ensures
        last_input(r, l, q) matches Some(x) ==> x.0 <= q.first_out,
{
}

/// A right map cut to the whole step graph is the map: every request's first output step and own
/// steps are in the step graph.
pub proof fn lemma_map_upto_whole(w: Served, l: LinksV)
    requires
        request_map_ok(w, l),
    ensures
        requests_before_step(w.m, w.r.step_graph.steps.len()) == w.m,
{
    broadcast use
        vstd::map::group_map_lemmas,
        vstd::set::group_set_lemmas,
        vstd::iset::group_iset_lemmas,
    ;

    reveal(request_map_ok);
    reveal(request_ok);
    let n = w.r.step_graph.steps.len();
    let m2 = requests_before_step(w.m, n);
    lemma_map_upto(w.m, n);
    assert forall|q: ReqId| #[trigger] w.m.contains_key(q) implies m2.contains_key(q) && m2[q]
        == w.m[q] by {
        let sq = w.m[q];
        assert(request_ok(w, l, sq));
        assert(sq.first_out < n);
        assert(m2.contains_key(q));
        assert(w.m.dom().filter(|q2: ReqId| w.m[q2].first_out < n).contains(q));
        assert forall|s: StepId| m2[q].own.contains(s) == sq.own.contains(s) by {
            if sq.own.contains(s) {
                assert(s.0 < n);
            }
        }
        assert(m2[q].own =~= sq.own);
    }
    assert(m2.dom() =~= w.m.dom());
    assert(m2 =~= w.m);
}

// ---------------------------------------------------------------- The other leaves
/// **Every other leaf is right**: for each request `q` and each client leaf `n` other than the
/// input node that a step `s` has (it instantiates `n`), where `s` is an own step of `q`, or, for a
/// leaf the links mark by place, a step of `q`'s input chain below `base` (a shared step, whatever
/// became of its owner): the links name `n` and mark it by place or by request (local), and the
/// value is staged and is the meaning of the rule's value (`leaf_value`). A leaf marked by request
/// is not asked below `base`: those steps are another request's, with its settings, and the rule's
/// graph keeps such a leaf out of every window across steps (`Library::check`). For a token rule
/// the position is by place, and the sampling settings and the seed (the client's, else the drawn
/// one: `resolved_seed`) are by request.
#[verifier::opaque]
pub open spec fn leaves_ok(
    w: Served,
    l: LinksV,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
) -> bool {
    forall|q: ReqId, s: StepId, n: GraphNodeId|
        #![trigger w.m[q].own.contains(s), instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })]
        #![trigger chain_of(w.r, l, w.m[q]).contains(s), instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })]
        w.m.contains_key(q) && (w.m[q].own.contains(s) || l.marks(n, LeafDependence::ByPlace)
            && chain_of(w.r, l, w.m[q]).contains(s)) && n != l.input_node && instantiated(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: s, node: n },
        ) && input_node(w.d, n) ==> {
            &&& l.marks(n, LeafDependence::ByPlace) || l.marks(n, LeafDependence::ByRequestLocal)
            &&& w.r.ingress.contains_key(ValueId { step: s, node: n })
            &&& leaf_value(w, l, place, request, w.m[q], s, n).meaning(w.sem.codecs) == Some(
                w.r.ingress[ValueId { step: s, node: n }],
            )
        }
}

/// The table holds what the clients asked for: each request's input is what was submitted under its
/// id, the rule admits it (so it has an input tensor), and its resolved seed is the client's seed
/// when the rule finds one. It is no premise of `theorem_e2e`. The engine shows it of a table that
/// records only what it admitted (`Emitter::lemma_table_admitted`).
#[verifier::opaque]
pub open spec fn table_admitted<O: OpList, R: StepRule<O>>(
    m: RequestMap,
    submitted: Map<ReqId, ReqInput>,
    rule: R,
) -> bool {
    forall|q: ReqId| #[trigger]
        m.contains_key(q) ==> submitted.contains_key(q) && m[q].input == submitted[q]
            && rule.admits_ok(m[q].input) && (rule.client_seed(m[q].input) matches Some(s)
            ==> m[q].resolved_seed == s)
}

/// `request_map_ok` and `leaves_ok` for the step rule `rule`: its links and its leaf values.
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn rule_requests_ok<O: OpList, R: StepRule<O>>(w: Served, rule: R) -> bool {
    let l = R::links(rule.words());
    &&& request_map_ok(w, l)
    &&& leaves_ok(w, l, rule_place::<O, R>(rule), rule_request::<O, R>(rule))
}

/// The rule's value of a leaf marked by place, as `leaves_ok` reads it.
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn rule_place<O: OpList, R: StepRule<O>>(rule: R) -> spec_fn(
    Depth,
    GraphNodeId,
) -> TensorDataV {
    |at: Depth, n: GraphNodeId| rule.place_leaf(at, n)
}

/// The rule's value of a leaf marked by request, as `leaves_ok` reads it.
// verus-lint: allow(no-new-open-spec): a named piece of the request map statement, read as stated by the rules that prove claims from it
pub open spec fn rule_request<O: OpList, R: StepRule<O>>(rule: R) -> spec_fn(
    ReqInput,
    u64,
    Depth,
    GraphNodeId,
) -> TensorDataV {
    |q: ReqInput, sd: u64, at: Depth, n: GraphNodeId| rule.request_leaf(q, sd, at, n)
}

// ---------------------------------------------------------------- Chains on one edge
/// The chain of a step with no step before it on the edge is that step alone.
pub proof fn lemma_chain_first(d: StepGraph, e: EdgeId, s: StepId)
    requires
        parent(d, s, e) is None,
    ensures
        edge_chain(d, e, s) == seq![s],
{
    reveal(edge_chain);
    reveal(window_steps);
    reveal_with_fuel(depth, 1);
    reveal_with_fuel(ancestor, 1);
    assert(edge_chain(d, e, s) =~= seq![s]);
}

/// The ancestor `k + 1` steps before `s` is the one `k` steps before its parent.
pub proof fn lemma_ancestor_step(d: StepGraph, s: StepId, p: StepId, e: EdgeId, k: nat)
    requires
        parent(d, s, e) == Some(p),
    ensures
        ancestor(d, s, e, k + 1) == ancestor(d, p, e, k),
    decreases k,
{
    if k == 0 {
        reveal_with_fuel(ancestor, 2);
    } else {
        lemma_ancestor_step(d, s, p, e, (k - 1) as nat);
        reveal_with_fuel(ancestor, 1);
    }
}

/// The chain of a step that follows `p` on the edge is `p`'s chain, then the step.
pub proof fn lemma_chain_step(d: StepGraph, e: EdgeId, s: StepId, p: StepId)
    requires
        parent(d, s, e) == Some(p),
    ensures
        edge_chain(d, e, s) == edge_chain(d, e, p).push(s),
{
    reveal(edge_chain);
    reveal(window_steps);
    reveal_with_fuel(depth, 1);
    let n = depth(d, p, e) + 1;
    assert(depth(d, s, e) == n);
    let cs = edge_chain(d, e, s);
    let cp = edge_chain(d, e, p);
    assert forall|k: int| 0 <= k < n implies cs[k] == cp[k] by {
        lemma_ancestor_step(d, s, p, e, (n - 1 - k) as nat);
    }
    reveal_with_fuel(ancestor, 1);
    assert(cs =~= cp.push(s));
}

/// A chain ends at its step and rises strictly: every step of it comes before the next.
pub proof fn lemma_chain_rises(d: StepGraph, e: EdgeId, s: StepId)
    ensures
        edge_chain(d, e, s).len() >= 1,
        edge_chain(d, e, s).last() == s,
        forall|i: int, j: int|
            0 <= i < j < edge_chain(d, e, s).len() ==> (#[trigger] edge_chain(d, e, s)[i]).0 < (
            #[trigger] edge_chain(d, e, s)[j]).0,
    decreases s.0,
{
    match parent(d, s, e) {
        Some(p) => {
            lemma_chain_step(d, e, s, p);
            lemma_chain_rises(d, e, p);
            let cp = edge_chain(d, e, p);
            assert forall|i: int, j: int| 0 <= i < j < cp.len() + 1 implies (#[trigger] cp.push(
                s,
            )[i]).0 < (#[trigger] cp.push(s)[j]).0 by {
                if j == cp.len() {
                    if i < cp.len() - 1 {
                        assert(cp[i].0 < cp[cp.len() - 1].0);
                    }
                }
            }
        },
        None => lemma_chain_first(d, e, s),
    }
}

/// A chain does not change when steps are appended to the step graph.
pub proof fn lemma_chain_extends(d: StepGraph, d2: StepGraph, e: EdgeId, s: StepId)
    requires
        d.steps.is_prefix_of(d2.steps),
        s.0 < d.steps.len(),
    ensures
        edge_chain(d2, e, s) == edge_chain(d, e, s),
    decreases s.0,
{
    assert(d2.steps[s.0 as int] == d.steps[s.0 as int]);
    assert(parent(d2, s, e) == parent(d, s, e));
    match parent(d, s, e) {
        Some(p) => {
            lemma_chain_extends(d, d2, e, p);
            lemma_chain_step(d, e, s, p);
            lemma_chain_step(d2, e, s, p);
        },
        None => {
            lemma_chain_first(d, e, s);
            lemma_chain_first(d2, e, s);
        },
    }
}

/// From a step that follows `l` on edge `e`, the window that leaves out the step itself is `l`'s
/// chain: what a round of block diffusion reads of its prompt.
pub proof fn lemma_window_after(d: StepGraph, e: EdgeId, s: StepId, l: StepId)
    requires
        parent(d, s, e) == Some(l),
    ensures
        window_steps(d, s, DepWindow { edge: e, lo: 1, hi: None, pick: Pick::Each }) == edge_chain(
            d,
            e,
            l,
        ),
{
    reveal(edge_chain);
    reveal(window_steps);
    lemma_chain_step(d, e, s, l);
    let w = window_steps(d, s, DepWindow { edge: e, lo: 1, hi: None, pick: Pick::Each });
    let cs = edge_chain(d, e, s);
    assert(w =~= cs.drop_last());
    assert(cs.drop_last() =~= edge_chain(d, e, l));
}

} // verus!
