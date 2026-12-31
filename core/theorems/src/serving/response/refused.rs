//! Controls of `coral_spec::model::explanation`: answers that no explanation covers, and two forms
//! of the theorem that a lying server meets.
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{
    aux_input_leaf, aux_inputs_fit, in_placeholder_run, together_end, uses, uses_kind,
    reads_own_aux_inputs, aux_input_node, step_holds_aux_input,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::clean_outputs;
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{
    answer_by, answer_explained, first_of, each_explained, explains_output, is_first_output_step,
    from_outside, input_step, one_history, other_leaf, own_values, seen_in,
};
use coral_spec::model::explanation::{SeededRequest, OutputExplanation, Reference};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Outcome;
use coral_spec::model::graph::{StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::derive;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{is_pad, parent};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LeafDependence;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::output_tokens_in_order;
use coral_spec::execution::session::ClaimRule;
use coral_spec::serving::session::{ItemV, ClientOutput};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{steps_before_on_edges, edge_chain, input_tokens, input_value};
use coral_spec::serving::request::{ReqInput, Served};
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// The value of output `i` in explanation `x`.
spec fn output_at(rule: ClaimRule, x: OutputExplanation, i: nat) -> ValueId {
    ValueId { step: x.steps[i as int], node: rule.links.output }
}

/// Control: **a neighbour's word.** The client is given `y[i]`, and whatever explains this client's
/// own history has another value there: the word is right for the neighbour's prompt, and for no
/// history of this one.
proof fn control_neighbours_word(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    clean: ISet<nat>,
    i: nat,
)
    requires
        i < y.len() && clean.contains(i),
        forall|x: OutputExplanation|
            #![trigger one_history(derive(m.graph, m.cert), rule.links, q.input, i, x)]
            one_history(derive(m.graph, m.cert), rule.links, q.input, i, x) && own_values(
                derive(m.graph, m.cert),
                m.sem.codecs,
                rule,
                q,
                y,
                x,
            ) && x.env.contains_key(output_at(rule, x, i)) ==> !(y[i as int].meaning(
                m.sem.codecs,
            ) matches Some(t) && x.env[output_at(rule, x, i)] == Outcome::Ok(t)),
    ensures
        !each_explained(m, rule, q, y, clean),
{
    if each_explained(m, rule, q, y, clean) {
        reveal(each_explained);
        reveal(explains_output);
        let x = choose|x: OutputExplanation| #[trigger] explains_output(m, rule, q, y, i, x);
        assert(one_history(derive(m.graph, m.cert), rule.links, q.input, i, x));
        assert(x.steps[i as int] == output_at(rule, x, i).step);
    }
}

/// Control: **half a prompt.** Before the first output step stand fewer steps than the prompt has
/// tokens. The output may be right on what it read; it is no answer to this prompt.
proof fn control_half_a_prompt(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
)
    requires
        ({
            let (d, e, s) = (x.step_graph, rule.links.input_edge, x.steps[0]);
            if rule.links.input_first {
                edge_chain(d, e, s).len() < input_tokens(q.input).len()
            } else {
                match parent(d, s, e) {
                    Some(p) => edge_chain(d, e, p).len() < input_tokens(q.input).len(),
                    None => 0 < input_tokens(q.input).len(),
                }
            }
        }),
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
    reveal(one_history);
    reveal(is_first_output_step);
}

/// Control: **another word in the prompt**: step `j` of the prompt took in a token that is not the
/// client's token `j`, and the output was computed from it.
proof fn control_other_word_in_the_prompt(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    j: int,
)
    requires
        0 <= j < x.input.len() && x.env.contains_key(input_value(rule.links, x.input[j])),
        input_tokens(q.input)[j].meaning(m.sem.codecs) != Some(
            x.ingress[input_value(rule.links, x.input[j])],
        ),
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
    reveal(own_values);
}

/// Control: **another picture behind an answer**: token `j` of the prompt reads a step that took in
/// something else than the auxiliary input of this request for that place, of the `k`-th kind.
proof fn control_answer_reads_other_value(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    at: (int, int),
)
    requires
        0 <= at.0 < x.input.len() && 0 <= at.1 < rule.links.aux_input_kinds.len(),
        parent(x.step_graph, x.input[at.0], rule.links.aux_input_kinds[at.1].edge) matches Some(e)
            && (uses(rule.links.aux_input_kinds[at.1], q.input, at.0) matches Some(n)
            ==> q.input.inputs[n as int].data.meaning(m.sem.codecs) != Some(
            x.ingress[ValueId { step: e, node: rule.links.aux_input_kinds[at.1].leaf }],
        )),
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
    reveal(own_values);
    if explains_output(m, rule, q, y, i, x) {
        let g = derive(m.graph, m.cert);
        assert(reads_own_aux_inputs(
            seen_in(g, m.sem.codecs, x),
            rule.links,
            q.input,
            x.input[at.0],
            at.0,
        ));
        reveal(reads_own_aux_inputs);
        assert(uses_kind(
            seen_in(g, m.sem.codecs, x),
            rule.links,
            rule.links.aux_input_kinds[at.1],
            q.input,
            x.input[at.0],
            at.0,
        ));
        reveal(step_holds_aux_input);
    }
}

/// Control: **an answer whose word saw the word after it**: token `j` of the prompt has no place in
/// a value, and its step is computed together with later ones.
proof fn control_word_in_a_group(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    j: int,
)
    requires
        0 <= j < x.input.len() && forall|k: int|
            !#[trigger] in_placeholder_run(rule.links, q.input, j, k),
        x.step_graph.steps[x.input[j].0 as int].last != x.input[j],
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
    reveal(one_history);
    if explains_output(m, rule, q, y, i, x) {
        assert(together_end(rule.links, q.input, j) == j);
        assert(input_step(derive(m.graph, m.cert), rule.links, x.step_graph, x.input[j]));
    }
}

/// Control: **another request's settings at a shared step.** The output was computed from leaf `v`,
/// which hangs on the request, and what came in there is the value for another request (`of.1`),
/// not for this one (`of.0`).
proof fn control_other_settings(
    m: Reference,
    rule: ClaimRule,
    of: (SeededRequest, SeededRequest),
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    v: ValueId,
)
    requires
        ({
            let (g, at) = (
                derive(m.graph, m.cert),
                steps_before_on_edges(derive(m.graph, m.cert), x.step_graph, v.step),
            );
            &&& x.env.contains_key(v) && v.node != rule.links.input_node && !aux_input_node(
                rule.links,
                v.node,
            ) && from_outside(g, v.node) && !is_pad(g, x.step_graph, v.step)
            &&& !rule.links.marks(v.node, LeafDependence::ByPlace)
            &&& (rule.request)(of.1.input, of.1.seed, at, v.node).meaning(m.sem.codecs) == Some(
                x.ingress[v],
            )
            &&& (rule.request)(of.1.input, of.1.seed, at, v.node).meaning(m.sem.codecs) != (
            rule.request)(of.0.input, of.0.seed, at, v.node).meaning(m.sem.codecs)
        }),
    ensures
        !explains_output(m, rule, of.0, y, i, x),
{
    reveal(explains_output);
    reveal(own_values);
    if explains_output(m, rule, of.0, y, i, x) {
        let g = derive(m.graph, m.cert);
        assert(!aux_input_leaf(seen_in(g, m.sem.codecs, x), rule.links, of.0.input, v)) by {
            reveal(aux_input_leaf);
        }
        assert(other_leaf(g, rule, of.0, x.step_graph, v).meaning(m.sem.codecs) == Some(
            x.ingress[v],
        ));
    }
}

// ---------------------------------------------------------------- Two last lines that would say
// nothing
/// The words `y` cut as the rule says, for a request that it admits, and nothing said of where any
/// of them came from.
spec fn any_words(
    rule: ClaimRule,
    request: ReqInput,
    items: Seq<ItemV>,
    x: ClientOutput,
    y: Seq<TensorDataV>,
) -> bool {
    &&& (rule.admits)(request) && aux_inputs_fit(rule.links, request) && forall|i: int|
        0 <= i < y.len() ==> rule.valid.contains(#[trigger] y[i])
    &&& first_of(items, x) && output_tokens_in_order(x, y) && (rule.cut)(request, x, y)
}

/// **A theorem that ends in "for some set of clean outputs, the answer is explained" is met by a
/// server that makes up every word**: the empty set will do. So `one_client` says which outputs are
/// clean.
proof fn lemma_some_clean_says_nothing(
    m: Reference,
    rule: ClaimRule,
    request: ReqInput,
    items: Seq<ItemV>,
    x: ClientOutput,
    y: Seq<TensorDataV>,
)
    requires
        any_words(rule, request, items, x, y),
    ensures
        exists|clean: ISet<nat>| #[trigger] answer_explained(m, rule, request, items, clean),
{
    let none = ISet::<nat>::empty();
    let seed = match (rule.seed)(request) {
        Some(n) => n,
        None => 0,
    };
    assert(each_explained(m, rule, SeededRequest { input: request, seed }, y, none)) by {
        reveal(each_explained);
    }
    assert(answer_by(m, rule, request, items, y, none)) by {
        reveal(answer_by);
    }
    assert(answer_explained(m, rule, request, items, none)) by {
        reveal(answer_explained);
    }
}

/// **The same of one that ends in "the outputs of some steps that are clean in the run"**: no steps
/// will do. So `one_client` says that the steps are those of what this client's output is made of
/// (`client_output_from_segments`).
proof fn lemma_some_steps_say_nothing(
    m: Reference,
    w: Served,
    rule: ClaimRule,
    request: ReqInput,
    items: Seq<ItemV>,
    x: ClientOutput,
    y: Seq<TensorDataV>,
)
    requires
        any_words(rule, request, items, x, y),
    ensures
        exists|s: Seq<StepId>|
            answer_explained(m, rule, request, items, #[trigger] clean_outputs(w, rule.links, s)),
{
    let none = Seq::<StepId>::empty();
    let clean = clean_outputs(w, rule.links, none);
    assert(forall|i: nat| !#[trigger] clean.contains(i)) by {
        reveal(clean_outputs);
    }
    let seed = match (rule.seed)(request) {
        Some(n) => n,
        None => 0,
    };
    assert(each_explained(m, rule, SeededRequest { input: request, seed }, y, clean)) by {
        reveal(each_explained);
    }
    assert(answer_by(m, rule, request, items, y, clean)) by {
        reveal(answer_by);
    }
    assert(answer_explained(m, rule, request, items, clean)) by {
        reveal(answer_explained);
    }
}

} // verus!
