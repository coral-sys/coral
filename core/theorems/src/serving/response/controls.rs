//! What the statement about one client refuses, each from `answer_explained` alone.
use coral_spec::model::explanation::{SeededRequest, OutputExplanation, Reference};
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{
    answer_by, answer_explained, explains_output, first_of, next_step, one_history, was_answered,
};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::{admissible_data, rewrite_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{all_ok, ok_value, ok_values};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::derive;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{input_ids, is_pad, parent};
use coral_spec::model::graph::{GraphNodeId, ValueId};
use coral_spec::execution::session::ClaimRule;
use coral_spec::serving::session::{ItemV, ClientOutput};
use coral_spec::serving::request::ReqInput;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::keeps_parents;
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// Control: **a server calls an answer finished that has no word in it.** The guard does not let it
/// off, and the rule's cut refuses it, whatever outputs the server names. For the token rule the
/// premise is `cut::control_done_without_a_token`'s, of a request that asks for a token; for the
/// block rule `block_outputs_cut_ok`'s, which asks for a last block.
proof fn control_empty_done(m: Reference, rule: ClaimRule, request: ReqInput, clean: ISet<nat>)
    requires
        forall|y: Seq<TensorDataV>|
            !#[trigger] (rule.cut)(request, ClientOutput { chunks: Seq::empty(), done: true }, y),
    ensures
        !answer_explained(m, rule, request, seq![ItemV::End { done: true }], clean),
{
    let items = seq![ItemV::End { done: true }];
    assert(items[0] == ItemV::End { done: true });
    assert(was_answered(items)) by {
        reveal(was_answered);
    }
    reveal(answer_explained);
    if answer_explained(m, rule, request, items, clean) {
        let y = choose|y: Seq<TensorDataV>| #[trigger] answer_by(m, rule, request, items, y, clean);
        reveal(answer_by);
        let x = choose|x: ClientOutput| #[trigger]
            first_of(items, x) && coral_spec::serving::session::output_tokens_in_order(x, y) && (
            rule.cut)(request, x, y);
        reveal(first_of);
        assert(items[0] == ItemV::End { done: true });
        assert(x.chunks =~= Seq::empty());
        assert(x == ClientOutput { chunks: Seq::empty(), done: true });
    }
}

/// Control: **a stream with two ends**, though none is called finished: refused before the guard is
/// asked.
proof fn control_two_ends(m: Reference, rule: ClaimRule, request: ReqInput, clean: ISet<nat>)
    ensures
        !answer_explained(
            m,
            rule,
            request,
            seq![ItemV::End { done: false }, ItemV::End { done: false }],
            clean,
        ),
{
    let items = seq![ItemV::End { done: false }, ItemV::End { done: false }];
    reveal(answer_explained);
    reveal(first_of);
    assert(items[0] == ItemV::End { done: false } && items.len() == 2);
}

/// Control: **a choice made twice.** The rewrite computes a node that chooses, such as a router, in
/// two copies, which could choose two ways in one explanation. The exact values cannot tell it from
/// the reference; `admissible_data` refuses it.
proof fn control_choice_made_twice(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    n: GraphNodeId,
)
    requires
        m.cert.rewrites.contains_key(n) && m.cert.rewrites[n] is Replicate,
        m.graph.kinds[m.graph.nodes[n].op] is Discrete,
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
    if explains_output(m, rule, q, y, i, x) {
        assert(admissible_data(m.graph, m.cert));
        assert(rewrite_ok(m.graph, n, m.cert.rewrites[n]));
    }
}

/// Control: **another rewrite for one output.** The explanation has a value at a node that the
/// answer's one rewrite does not have, as one made over a second rewrite would.
proof fn control_other_rewrite(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    v: ValueId,
)
    requires
        x.env.contains_key(v) && !derive(m.graph, m.cert).nodes.contains_key(v.node),
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
}

/// Control: **another operator at the same node.** A second rewrite need not add a node: it may put
/// an operator with wider bounds where the answer's one rewrite has its own. A value that only the
/// wider one accepts is refused.
proof fn control_other_operator(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    v: ValueId,
)
    requires
        x.env.contains_key(v) && !is_pad(derive(m.graph, m.cert), x.step_graph, v.step),
        !(derive(m.graph, m.cert).kinds[derive(m.graph, m.cert).nodes[v.node].op] is ClientInput),
        !(derive(m.graph, m.cert).kinds[derive(m.graph, m.cert).nodes[v.node].op] is Weight),
        all_ok(x.env, input_ids(derive(m.graph, m.cert), x.step_graph, v)),
        !(m.sem.policy.rel)(
            derive(m.graph, m.cert).nodes[v.node].op,
            ok_values(x.env, input_ids(derive(m.graph, m.cert), x.step_graph, v)),
            ok_value(x.env[v]),
        ),
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
}

/// Control: **a later output with a part of the prompt before it.** The rule goes on over an edge
/// that is not the prompt's, and keeps no parent there: where a later step stands on the prompt's
/// edge nobody says.
proof fn control_unkept_prompt_edge(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
)
    requires
        rule.links.input_edge != rule.links.across && !rule.links.kept.contains(
            rule.links.input_edge,
        ),
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
    reveal(one_history);
}

/// Each later output's step goes on from the one before it.
proof fn lemma_goes_on_from_the_last(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    j: int,
)
    requires
        0 < j <= i && explains_output(m, rule, q, y, i, x),
    ensures
        next_step(rule.links, x.step_graph, x.steps[j], x.steps[j - 1]),
{
    reveal(explains_output);
    reveal(one_history);
}

/// Control: **a later output with another prompt before it.** Its step follows the one before, but
/// on an edge that the rule keeps, such as the one to the prompt, it has another parent than that
/// step: a neighbour's prompt, say.
proof fn control_later_output_on_other_prompt(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    j: int,
)
    requires
        0 < j <= i,
        exists|k: int|
            0 <= k < rule.links.kept.len() && parent(
                x.step_graph,
                x.steps[j],
                #[trigger] rule.links.kept[k],
            ) != parent(x.step_graph, x.steps[j - 1], rule.links.kept[k]),
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    // The whole history stays closed here: a step that may have any parent is then refused at once,
    // and not only when the solver is out of its limit.
    if explains_output(m, rule, q, y, i, x) {
        lemma_goes_on_from_the_last(m, rule, q, y, i, x, j);
        reveal(next_step);
        reveal(keeps_parents);
    }
}

} // verus!
