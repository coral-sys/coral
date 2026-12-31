//! **What one client's answer is**, said over the reference model, its weights, the decode rule and
//! this client's own request: `answer_explained`. No run, no batch, no invocation, no cache and no
//! other request stands in it. It is what "Outputs" in `docs/guarantee/40-statement.md` asks, for
//! the outputs that `clean` names.
//!
//! The reference comes with one admissible rewrite, and the rewritten graph is what explains an
//! output, under the allowed rounding; in exact arithmetic the two graphs have the same values.
//! Each output has an explanation of its own (`OutputExplanation`): a graph of steps of this one
//! history, the values that came in from outside, and a value for everything that the output was
//! computed from. Two outputs of one answer may have two.
#[cfg(verus_keep_ghost)]
use crate::serving::aux_inputs::{
    StepContext, aux_input_kinds_apart, aux_input_kinds_ok, aux_input_leaf, aux_inputs_fit,
    aux_input_step, keeps_aux_inputs, reads_no_aux_input, together_end, reads_own_aux_inputs,
    aux_input_edge,
};
#[cfg(verus_keep_ghost)]
use crate::model::eval::{CodecEnv, Outcome, EvaluationContext, explains};
#[cfg(verus_keep_ghost)]
use crate::optimization::preservation::{
    admissible_data, reference_names_full, rewrites_keep_reference,
};
use crate::model::eval::{Env, Sem, Tensor};
#[cfg(verus_keep_ghost)]
use crate::model::graph::{EdgeId, step_graph_pads_ok, step_graph_wf, is_pad, parent, stage_looks_back};
#[cfg(verus_keep_ghost)]
use crate::optimization::rewrite::{Rewrite, derive, rewrite_of};
use crate::model::graph::{OperatorGraph, GraphNodeId, StepGraph, StepId, ValueId};
use crate::optimization::rewrite::RewriteCert;
#[cfg(verus_keep_ghost)]
use crate::serving::links::{LeafDependence, LinksV, output_computed};
#[cfg(verus_keep_ghost)]
use crate::execution::session::ClaimRule;
#[cfg(verus_keep_ghost)]
use crate::serving::session::{ItemV, ClientOutput, ends_with, group_of_one, output_tokens_in_order};
use crate::serving::request::ReqInput;
#[cfg(verus_keep_ghost)]
use crate::serving::request::{
    steps_before_on_edges, edge_chain, feed_parent, follows, input_tokens, input_value,
    keeps_parents, input_token_stage,
};
#[cfg(verus_keep_ghost)]
use crate::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// The reference: the model as its authors define it, its weights, and what its operators and
/// number formats mean.
pub ghost struct Reference {
    /// The model's graph, with the laws by which it may be rewritten.
    pub graph: OperatorGraph,
    /// The value of each weight.
    pub weights: IMap<GraphNodeId, Tensor>,
    /// For each operator its exact result and its acceptable ones, and what the bytes of each
    /// number format mean.
    pub sem: Sem,
    /// How the graph was rewritten for the machines. One rewrite serves every output of an answer:
    /// two outputs cannot have two, of which one is looser.
    pub cert: RewriteCert,
}

/// What one client asked, with the seed of its random choices: its own, or one that was drawn for
/// it.
pub ghost struct SeededRequest {
    /// The request.
    pub input: ReqInput,
    /// The seed.
    pub seed: u64,
}

/// One explanation of one output.
pub ghost struct OutputExplanation {
    /// The graph of steps. It may hold others: `env` names no value of them.
    pub step_graph: StepGraph,
    /// The step that took in each token of the prompt.
    pub input: Seq<StepId>,
    /// The step that gave each output, up to the one that is explained.
    pub steps: Seq<StepId>,
    /// The step that holds the weights.
    pub load: StepId,
    /// The values that came in from outside.
    pub ingress: IMap<ValueId, Tensor>,
    /// The value of everything that the output was computed from.
    pub env: Env,
}

/// The steps of an explanation over the graph `g`.
pub open spec fn seen_in(g: OperatorGraph, cx: CodecEnv, x: OutputExplanation) -> StepContext {
    StepContext { g, cx, d: x.step_graph, ing: x.ingress }
}

// ---------------------------------------------------------------- The graph of steps
/// Step `s` is of a stage that takes in an input token, is no padding, and takes no token from an
/// earlier output; and over no edge but that of the input, the weights' and a padded one does a
/// node of it look back, nor over the edge of an auxiliary input that the request may have: of
/// those `reads_own_aux_inputs` speaks, token by token. A stage says which nodes a step has, never
/// what a node computes: so a step that another request's prompt or answer brought, and that took
/// in the same token at the same place, is as good.
#[verifier::opaque]
pub open spec fn input_step(g: OperatorGraph, l: LinksV, d: StepGraph, s: StepId) -> bool {
    &&& s.0 < d.steps.len() && input_token_stage(l, d.steps[s.0 as int].stage) && !is_pad(g, d, s)
        && feed_parent(d, l, s) is None
    &&& forall|e: EdgeId| #[trigger]
        stage_looks_back(g, d.steps[s.0 as int].stage, e) && e != l.input_edge && e != l.load_edge
            && !g.padding.padded.contains_key(e) && !aux_input_edge(l, e) ==> parent(
            d,
            s,
            e,
        ) is None
}

/// The first output step stands after the whole prompt `x`: it is the step of the last token itself
/// or follows it, and then it follows no output and reads what the last token reads of the
/// auxiliary inputs of the request; after a prompt without a token it reads none.
#[verifier::opaque]
pub open spec fn is_first_output_step(l: LinksV, d: StepGraph, x: Seq<StepId>, s: StepId) -> bool {
    &&& s.0 < d.steps.len() && d.steps[s.0 as int].stage == l.first_stage
    &&& if l.input_first {
        edge_chain(d, l.input_edge, s) == x
    } else {
        &&& parent(d, s, l.across) is None && parent(d, s, l.within) is None
        &&& match parent(d, s, l.input_edge) {
            Some(p) => edge_chain(d, l.input_edge, p) == x && keeps_aux_inputs(l, d, s, p),
            None => x.len() == 0 && reads_no_aux_input(l, d, s),
        }
    }
}

/// Step `s` goes on from step `p`: it follows it, and on each edge that the rule keeps it has the
/// parent of `p`, so the same prompt before it.
#[verifier::opaque]
pub open spec fn next_step(l: LinksV, d: StepGraph, s: StepId, p: StepId) -> bool {
    &&& s.0 < d.steps.len() && d.steps[s.0 as int].stage == l.stage
    &&& (follows(d, s, p, l.across) || follows(d, s, p, l.within)) && keeps_parents(d, s, p, l.kept)
    &&& feed_parent(d, l, s) matches Some(f) ==> f == p
}

/// Step `s` is one of this history: it took in a token of the prompt, or gave an output.
pub open spec fn of_history(x: OutputExplanation, s: StepId) -> bool {
    x.input.contains(s) || x.steps.contains(s)
}

/// **The steps are those of one history and no other**: one for each token of the prompt, in order;
/// then one for each output, each from the one before it, up to output `i`; each reads the weights
/// of one load step, and so does each step that holds a value which a token reads; and padding
/// stands only where the reference has it. A token is computed together with the tokens of its run,
/// all of them, and with no other: so a token of the text sees no token after it, and neither does
/// an output. The auxiliary inputs of the request fit its prompt, so each run is whole and of one
/// kind.
#[verifier::opaque]
pub open spec fn one_history(
    g: OperatorGraph,
    l: LinksV,
    q: ReqInput,
    i: nat,
    x: OutputExplanation,
) -> bool {
    let count = input_tokens(q).len();
    &&& x.input.len() == count && x.steps.len() == i + 1
    &&& aux_input_kinds_apart(l) && aux_inputs_fit(
        l,
        q,
    )
    // The prompt stands before each later output as before the first: outputs follow one another on
    // one edge, and the prompt's is that one or one on which each keeps its parent.
    &&& l.across == l.within && (l.input_edge == l.across || l.kept.contains(l.input_edge))
    &&& forall|j: int|
        0 <= j < count ==> input_step(g, l, x.step_graph, #[trigger] x.input[j]) && ends_with(
            x.step_graph,
            x.input,
            j,
            together_end(l, q, j),
        )
    &&& x.step_graph.group == l.input_edge && forall|j: int|
        0 <= j <= i ==> #[trigger] group_of_one(x.step_graph, x.steps[j])
    &&& is_first_output_step(l, x.step_graph, x.input, x.steps[0])
    &&& forall|j: int|
        0 < j <= i ==> next_step(l, x.step_graph, #[trigger] x.steps[j], x.steps[j - 1])
    &&& x.load.0 < x.step_graph.steps.len() && x.step_graph.steps[x.load.0 as int].stage
        == l.load_stage
    &&& forall|s: StepId| #[trigger]
        of_history(x, s) ==> !is_pad(g, x.step_graph, s) && parent(x.step_graph, s, l.load_edge)
            == Some(x.load)
    &&& forall|j: int, k: int|
        0 <= j < count && 0 <= k < l.aux_input_kinds.len() ==> (parent(
            x.step_graph,
            #[trigger] x.input[j],
            (#[trigger] l.aux_input_kinds[k]).edge,
        ) matches Some(e) ==> parent(x.step_graph, e, l.load_edge) == Some(x.load))
    &&& step_graph_pads_ok(g, x.step_graph)
}

// ---------------------------------------------------------------- What came in
/// The rule's value of a leaf beside the input: by its place alone, or by the settings and the seed
/// of this request.
pub open spec fn other_leaf(
    g: OperatorGraph,
    rule: ClaimRule,
    q: SeededRequest,
    d: StepGraph,
    v: ValueId,
) -> TensorDataV {
    if rule.links.marks(v.node, LeafDependence::ByPlace) {
        (rule.place)(steps_before_on_edges(g, d, v.step), v.node)
    } else {
        (rule.request)(q.input, q.seed, steps_before_on_edges(g, d, v.step), v.node)
    }
}

/// Node `n` takes its value from outside, and is no weight.
pub open spec fn from_outside(g: OperatorGraph, n: GraphNodeId) -> bool {
    g.kinds[g.nodes[n].op] is ClientInput
}

/// **Every value from outside that the explanation reads is this request's own**: step `j` of the
/// prompt took in token `j`; the step of output `j` took in output `j - 1`, whole and not as the
/// client's chunks have it, or reads it at the step before over the rule's feed edge; each token
/// reads the auxiliary inputs of the request where the prompt has one, by their bytes, and none
/// elsewhere; and every other leaf is the rule's value for this request at that place. Of the input
/// leaf of a step with a feed edge nothing is asked here: a graph in which it could matter is
/// refused at startup (`check_device_feed`, coral-plan-ir).
#[verifier::opaque]
pub open spec fn own_values(
    g: OperatorGraph,
    cx: CodecEnv,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    x: OutputExplanation,
) -> bool {
    let l = rule.links;
    &&& forall|j: int|
        0 <= j < x.input.len() && x.env.contains_key(input_value(l, #[trigger] x.input[j]))
            ==> input_tokens(q.input)[j].meaning(cx) == Some(x.ingress[input_value(l, x.input[j])])
    &&& forall|j: int|
        0 <= j < x.steps.len() && x.env.contains_key(input_value(l, #[trigger] x.steps[j]))
            && !x.input.contains(x.steps[j]) ==> j > 0 && (feed_parent(
            x.step_graph,
            l,
            x.steps[j],
        ) is Some || y[j - 1].meaning(cx) == Some(x.ingress[input_value(l, x.steps[j])]))
    &&& forall|v: ValueId| #[trigger]
        x.env.contains_key(v) && v.node != l.input_node && !aux_input_leaf(
            seen_in(g, cx, x),
            l,
            q.input,
            v,
        ) && from_outside(g, v.node) && !is_pad(g, x.step_graph, v.step) ==> other_leaf(
            g,
            rule,
            q,
            x.step_graph,
            v,
        ).meaning(cx) == Some(x.ingress[v])
    &&& forall|j: int|
        0 <= j < x.input.len() ==> reads_own_aux_inputs(
            seen_in(g, cx, x),
            l,
            q.input,
            #[trigger] x.input[j],
            j,
        )
}

// ---------------------------------------------------------------- One output
/// The value is of a step of this history, of one that holds an auxiliary input of request `q` and
/// reads the weights of the same load step, of padding, or is a weight or what the load made of
/// one, which no step of a request has.
pub open spec fn explanation_may_read(
    g: OperatorGraph,
    cx: CodecEnv,
    l: LinksV,
    q: ReqInput,
    x: OutputExplanation,
    v: ValueId,
) -> bool {
    ||| of_history(x, v.step)
    ||| is_pad(g, x.step_graph, v.step)
    ||| aux_input_step(seen_in(g, cx, x), l, q, v.step) && parent(x.step_graph, v.step, l.load_edge)
        == Some(x.load)
    ||| g.stages[l.load_stage].contains(v.node) && !g.stages[l.input_stage].contains(v.node)
        && !g.stages[l.first_stage].contains(v.node) && !g.stages[l.stage].contains(v.node)
}

/// **`x` explains output `i` of the outputs `y`**: the graph is an admissible rewrite of the
/// reference; the steps are those of the prompt and of the outputs before it; what came in is the
/// request's own, and its auxiliary inputs fit its prompt and have edges, stages and leaves of its
/// own in the graph; every value is an acceptable result of its operation on the values before it;
/// and output `i` is the value there, as is each earlier output that it was computed from.
#[verifier::opaque]
pub open spec fn explains_output(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
) -> bool {
    let (g, l, p) = (derive(m.graph, m.cert), rule.links, m.sem.policy);
    let w = EvaluationContext {
        operator_graph: g,
        step_graph: x.step_graph,
        policy: p,
        codecs: m.sem.codecs,
        ingress: x.ingress,
        weights: m.weights,
    };
    // `admissible_data`: a choice, such as a router's, is never made twice nor rewritten. The two
    // lines settle each choice in every way the policy accepts, one way for the same inputs, so of
    // two values with equal inputs that chose differently they say nothing. `step_graph_wf`: they
    // speak of such a graph of steps alone.
    &&& admissible_data(m.graph, m.cert) && step_graph_wf(x.step_graph)
    &&& rewrites_keep_reference(p, m.graph, m.cert) && reference_names_full(
        p,
        m.graph,
        m.cert,
    )
    // Said here too, so that this stands by itself: an output keeps the edge of each kind of value,
    // and no step of this history has a value's leaf.
    &&& aux_input_kinds_ok(g, l)
    &&& one_history(g, l, q.input, i, x)
    &&& own_values(
        g,
        m.sem.codecs,
        rule,
        q,
        y,
        x,
    )
    // No value may be left out as faulted: the set of excuses is empty.
    &&& explains(w, ISet::empty(), x.env) && forall|v: ValueId| #[trigger]
        x.env.contains_key(v) ==> x.env[v] is Ok && explanation_may_read(
            g,
            m.sem.codecs,
            l,
            q.input,
            x,
            v,
        )
    // The operator that gives the output is the reference's own, as it stands there: the rewrite
    // leaves it alone.
    &&& rewrite_of(m.cert, l.output) is Identity
    &&& output_computed(g, l) && x.env.contains_key(
        ValueId { step: x.steps[i as int], node: l.output },
    )
    &&& forall|j: int|
        0 <= j <= i && x.env.contains_key(ValueId { step: #[trigger] x.steps[j], node: l.output })
            ==> match y[j].meaning(m.sem.codecs) {
            Some(t) => x.env[ValueId { step: x.steps[j], node: l.output }] == Outcome::Ok(t),
            None => false,
        }
}

// ---------------------------------------------------------------- Several outputs, one valuation
/// One graph of steps, what came in from outside, and one value for each thing computed: what the
/// explanations of many outputs can be parts of.
pub ghost struct SharedValuation {
    /// The graph of steps.
    pub step_graph: StepGraph,
    /// The values that came in from outside.
    pub ingress: IMap<ValueId, Tensor>,
    /// The values.
    pub env: Env,
}

/// `x` is a part of `all`: of its steps, its values from outside and its numbers. So two
/// explanations that are parts of one valuation and both have some value have the same number for
/// it.
#[verifier::opaque]
pub open spec fn part_of(x: OutputExplanation, all: SharedValuation) -> bool {
    x.step_graph == all.step_graph && x.ingress == all.ingress && forall|v: ValueId| #[trigger]
        x.env.contains_key(v) ==> all.env.contains_key(v) && x.env[v] == all.env[v]
}

/// Each output of `y` that `clean` names has an explanation that is a part of `all` and goes over
/// the steps `on(i)` that gave output `i`, on one request and one seed.
#[verifier::opaque]
pub open spec fn explained_on(
    m: Reference,
    rule: ClaimRule,
    request: ReqInput,
    on: spec_fn(nat) -> Seq<StepId>,
    y: Seq<TensorDataV>,
    clean: ISet<nat>,
    all: SharedValuation,
) -> bool {
    exists|seed: u64| #[trigger]
        each_explained_on(m, rule, SeededRequest { input: request, seed }, on, y, clean, all) && ((
        rule.seed)(request) matches Some(z) ==> seed == z)
}

/// `explained_on`, for one seed. The steps are named because `all` has those of every request:
/// another one with the same prompt may have been given the same tokens over steps of its own, and
/// an explanation over those would say nothing of the numbers that this client's tokens were
/// computed from.
#[verifier::opaque]
pub open spec fn each_explained_on(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    on: spec_fn(nat) -> Seq<StepId>,
    y: Seq<TensorDataV>,
    clean: ISet<nat>,
    all: SharedValuation,
) -> bool {
    forall|i: nat|
        i < y.len() && #[trigger] clean.contains(i) ==> exists|x: OutputExplanation| #[trigger]
            explains_output(m, rule, q, y, i, x) && part_of(x, all) && x.steps == on(i)
}

// ---------------------------------------------------------------- The answer
/// `items` are the first of what `x` says, in order, none left out; an end comes only after all of
/// it, and it says done exactly when `x` does (`ClientOutput::done`). `client_may_have_read` is
/// this of the client's output in the trace.
#[verifier::opaque]
pub open spec fn first_of(items: Seq<ItemV>, x: ClientOutput) -> bool {
    forall|i: int|
        0 <= i < items.len() ==> match #[trigger] items[i] {
            ItemV::Chunk(c) => i < x.chunks.len() && c == x.chunks[i],
            ItemV::End { done } => i == x.chunks.len() && i == items.len() - 1 && done == x.done,
        }
}

/// The client was given something: tokens, or that its answer is finished, with or without a token.
/// So an end that is called finished before any token is no empty case: the cut has to allow it
/// (`control_empty_done`). A client that read nothing, or an end that is no finish, was not
/// answered.
#[verifier::opaque]
pub open spec fn was_answered(items: Seq<ItemV>) -> bool {
    exists|i: int|
        0 <= i < items.len() && ((#[trigger] items[i]) is Chunk || items[i] == ItemV::End {
            done: true,
        })
}

/// Each output of `y` that `clean` names has an explanation, each its own, on one request and one
/// seed.
#[verifier::opaque]
pub open spec fn each_explained(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    clean: ISet<nat>,
) -> bool {
    forall|i: nat|
        i < y.len() && #[trigger] clean.contains(i) ==> exists|x: OutputExplanation| #[trigger]
            explains_output(m, rule, q, y, i, x)
}

/// **The outputs `y` are the answer that `items` is the first part of, and each output that `clean`
/// names is explained.** The tokens are tokens of `y`, in order and each once, cut as the rule
/// says. `y` may hold outputs that a client is not shown, such as the rounds of a block model.
#[verifier::opaque]
pub open spec fn answer_by(
    m: Reference,
    rule: ClaimRule,
    request: ReqInput,
    items: Seq<ItemV>,
    y: Seq<TensorDataV>,
    clean: ISet<nat>,
) -> bool {
    &&& (rule.admits)(request) && aux_inputs_fit(rule.links, request) && forall|i: int|
        0 <= i < y.len() ==> rule.valid.contains(#[trigger] y[i])
    &&& exists|x: ClientOutput| #[trigger]
        first_of(items, x) && output_tokens_in_order(x, y) && (rule.cut)(request, x, y)
    &&& exists|seed: u64| #[trigger]
        each_explained(m, rule, SeededRequest { input: request, seed }, y, clean) && ((rule.seed)(
            request,
        ) matches Some(s) ==> seed == s)
}

/// **What one client's answer is.** If the client that sent `request` read `items`, there are
/// outputs that these are the tokens of, and each output that `clean` names is explained by the
/// rewritten graph of `m`, which is the graph that a server runs where `m` is of one
/// (`reference_of`), on this request alone: its prompt and the outputs before it. In exact
/// arithmetic that graph has the values of the reference model's.
///
/// `items` are always chunks and then one end at most. **Of a client that was not answered (no
/// item, or an end that is no finish) nothing more is said**, not even that its request was
/// admitted.
///
/// `clean` says of which outputs this is said. Whoever gives it says what it leaves out: of a
/// server's run, `clean_outputs`, the outputs with no fault and no miss of a kernel among the
/// values that they were computed from.
#[verifier::opaque]
pub open spec fn answer_explained(
    m: Reference,
    rule: ClaimRule,
    request: ReqInput,
    items: Seq<ItemV>,
    clean: ISet<nat>,
) -> bool {
    &&& exists|x: ClientOutput| #[trigger] first_of(items, x)
    &&& was_answered(items) ==> exists|y: Seq<TensorDataV>| #[trigger]
        answer_by(m, rule, request, items, y, clean)
}

} // verus!
