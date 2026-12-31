//! Controls of what the claim says of the auxiliary inputs of a request, such as its pictures
//! (`coral_spec::serving::aux_inputs`): servers that leave a value out, exchange two, take another
//! request's, compute one in the wrong order or answer a prompt that its values do not fit. And one
//! honest prompt that has all of it (`lemma_one_run`), so the words are not empty.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use super::input::lemma_claim_input;
#[cfg(verus_keep_ghost)]
use crate::serving::response::history::lemma_chain_ends;
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{
    explains_output, is_first_output_step, of_history, one_history, explanation_may_read,
};
use coral_spec::model::explanation::{OutputExplanation, Reference, SeededRequest};
use coral_spec::serving::aux_inputs::GhostAuxiliaryInputKind;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{
    begun, aux_input_kinds_apart, aux_input_kinds_ok, aux_input_leaf, aux_inputs_fit, count_named,
    kinds_apart, aux_input_node, in_placeholder_run, kind_fits, named_from, reads_no_aux_input,
    nth_named, of_kind, place_at, run_whole, text_at, together_end, uses, uses_kind,
    reads_own_aux_inputs, value_at, value_edge_ok, value_leaf_ok, value_stage_ok,
    step_holds_aux_input,
};
use coral_spec::model::graph::{OperatorGraph, GraphNodeId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::derive;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{is_pad, parent};
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{ends_with, goes_on, input_whole, rule_run};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{run_of, steps_in_graph};
use coral_spec::execution::session::{ClaimRule, SessionTrace};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    chain_of, input_tokens, keeps_parents, leaf_case, served_step_context,
};
use coral_spec::serving::request::{Depth, ReqId, ReqInput, ReqSpec, Served};
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// Token `i` of the prompt of request `q`, of the rule at place `rule`, in the run `w` of the
/// trace; and a kind of value of that rule.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "proofs: plain cargo erases what reads it"))]
ghost struct PromptToken {
    w: Served,
    rule: int,
    q: ReqId,
    i: int,
    kind: int,
}

impl PromptToken {
    /// The rule's run.
    spec fn run(self, t: SessionTrace) -> Served {
        rule_run(t, self.w, self.rule)
    }

    /// The rule's links. The name is not `links`, which is the field of a step rule that the claim
    /// reads.
    spec fn rule_links(self, t: SessionTrace) -> LinksV {
        t.opened.rules[self.rule].links
    }

    /// The kind.
    spec fn b(self, t: SessionTrace) -> GhostAuxiliaryInputKind {
        self.rule_links(t).aux_input_kinds[self.kind]
    }

    /// The request.
    spec fn input(self, t: SessionTrace) -> ReqInput {
        self.run(t).m[self.q].input
    }

    /// The step of the token.
    spec fn step(self, t: SessionTrace) -> StepId {
        chain_of(self.run(t).r, self.rule_links(t), self.run(t).m[self.q])[self.i]
    }

    /// There is such a request, token and kind.
    spec fn stands(self, t: SessionTrace) -> bool {
        &&& run_of(t, self.w) && t.opened.rules.contains_key(self.rule) && self.run(
            t,
        ).m.contains_key(self.q)
        &&& 0 <= self.i < chain_of(self.run(t).r, self.rule_links(t), self.run(t).m[self.q]).len()
            && 0 <= self.kind < self.rule_links(t).aux_input_kinds.len()
    }
}

/// What the claim says of one token and one kind.
proof fn lemma_claim_token(t: SessionTrace, at: PromptToken)
    requires
        release_claim(t) && at.stands(t),
    ensures
        uses_kind(
            served_step_context(at.run(t)),
            at.rule_links(t),
            at.b(t),
            at.input(t),
            at.step(t),
            at.i,
        ),
        ends_with(
            at.run(t).r.step_graph,
            chain_of(at.run(t).r, at.rule_links(t), at.run(t).m[at.q]),
            at.i,
            together_end(at.rule_links(t), at.input(t), at.i),
        ),
        aux_inputs_fit(at.rule_links(t), at.input(t)),
{
    lemma_claim_input(t, at.w, at.rule, at.q);
    reveal(input_whole);
    let c = at.run(t);
    assert(reads_own_aux_inputs(
        served_step_context(c),
        at.rule_links(t),
        at.input(t),
        at.step(t),
        at.i,
    ));
    reveal(reads_own_aux_inputs);
}

// ---------------------------------------------------------------- Which value a token reads
/// Control: **the server leaves the picture out**: the token stands for a place of a value, and its
/// step reads no value.
proof fn control_value_left_out(t: SessionTrace, at: PromptToken)
    requires
        at.stands(t) && uses(at.b(t), at.input(t), at.i) is Some,
        parent(at.run(t).r.step_graph, at.step(t), at.b(t).edge) is None,
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claim_token(t, at);
    }
}

/// Control: **another value in its place**: the step that the token reads took in something else
/// than the auxiliary input of the request for this place. It is the request's other picture, a
/// stranger's, or the request's own with other pixels: the claim looks at the bytes.
proof fn control_other_value(t: SessionTrace, at: PromptToken, e: StepId)
    requires
        at.stands(t) && parent(at.run(t).r.step_graph, at.step(t), at.b(t).edge) == Some(e),
        uses(at.b(t), at.input(t), at.i) matches Some(j) && at.input(
            t,
        ).inputs[j as int].data.meaning(at.run(t).sem.codecs) != Some(
            at.run(t).r.ingress[ValueId { step: e, node: at.b(t).leaf }],
        ),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claim_token(t, at);
        reveal(step_holds_aux_input);
    }
}

/// Control: **a cached beginning with another picture**: the same words, and the token's step is
/// another request's (it lies before this one's `base`), which read that one's picture.
proof fn control_cached_with_other_value(
    t: SessionTrace,
    at: PromptToken,
    e: StepId,
    theirs: ReqInput,
    j: nat,
)
    requires
        at.stands(t) && at.i < at.run(t).m[at.q].base,
        parent(at.run(t).r.step_graph, at.step(t), at.b(t).edge) == Some(e) && 0 < j
            < theirs.inputs.len(),
        // It holds the value of the other request, and that is not this one's.
        theirs.inputs[j as int].data.meaning(at.run(t).sem.codecs) == Some(
            at.run(t).r.ingress[ValueId { step: e, node: at.b(t).leaf }],
        ),
        uses(at.b(t), at.input(t), at.i) matches Some(own) && at.input(
            t,
        ).inputs[own as int].data.meaning(at.run(t).sem.codecs)
            != theirs.inputs[j as int].data.meaning(at.run(t).sem.codecs),
    ensures
        !release_claim(t),
{
    control_other_value(t, at, e);
}

/// Control: **a word of the text reads a value** that no place of the prompt asks for.
proof fn control_text_reads_a_value(t: SessionTrace, at: PromptToken, e: StepId)
    requires
        at.stands(t) && uses(at.b(t), at.input(t), at.i) is None,
        parent(at.run(t).r.step_graph, at.step(t), at.b(t).edge) == Some(e),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claim_token(t, at);
    }
}

/// Control: **an answer that goes on with another value before it**: the step of a later output has
/// another parent on a kind's edge than the step that it goes on from. So a value for the whole
/// request, such as an adapter, stands behind each output as behind the first. That the rule keeps
/// the edge is what verified startup finds (`aux_input_kinds_ok`).
proof fn control_goes_on_with_other_value(
    w: Served,
    l: LinksV,
    s: StepId,
    p: StepId,
    out: TensorDataV,
    k: int,
)
    requires
        0 <= k < l.aux_input_kinds.len() && aux_input_kinds_ok(optimized_graph(w.d), l),
        parent(w.r.step_graph, s, l.aux_input_kinds[k].edge) != parent(
            w.r.step_graph,
            p,
            l.aux_input_kinds[k].edge,
        ),
    ensures
        !goes_on(w, l, s, p, out),
{
    reveal(aux_input_kinds_ok);
    assert(value_edge_ok(optimized_graph(w.d), l, l.aux_input_kinds[k]));
    if goes_on(w, l, s, p, out) {
        reveal(keeps_parents);
        let j = choose|j: int| 0 <= j < l.kept.len() && l.kept[j] == l.aux_input_kinds[k].edge;
        assert(parent(w.r.step_graph, s, l.kept[j]) == parent(w.r.step_graph, p, l.kept[j]));
    }
}

// ---------------------------------------------------------------- What is computed together
/// A place that is computed with its run ends where the run does, if the prompt fits its values.
proof fn lemma_end_of_run(l: LinksV, q: ReqInput, i: int, k: int)
    requires
        in_placeholder_run(l, q, i, k),
        forall|k2: int| #[trigger] in_placeholder_run(l, q, i, k2) ==> k2 == k,
    ensures
        together_end(l, q, i) == i + (l.aux_input_kinds[k].places->Some_0.tokens - 1 - place_at(
            l.aux_input_kinds[k],
            q,
            i,
        )->Some_0),
{
}

/// Control: **the picture is computed as text is**: a place that is not its run's last is in a
/// group that ends at itself, so it sees none of the places after it. `alone`: no other kind has a
/// place there, as verified startup finds. A picture that is cut over two invocations is this one
/// too: the group in the first of them ends before the run does.
proof fn control_value_computed_in_order(t: SessionTrace, at: PromptToken, ends: int)
    requires
        at.stands(t) && in_placeholder_run(at.rule_links(t), at.input(t), at.i, at.kind),
        forall|k2: int| #[trigger]
            in_placeholder_run(at.rule_links(t), at.input(t), at.i, k2) ==> k2 == at.kind,
        ({
            let (c, p) = (
                chain_of(at.run(t).r, at.rule_links(t), at.run(t).m[at.q]),
                place_at(at.b(t), at.input(t), at.i)->Some_0,
            );
            &&& at.i <= ends < at.i + (at.b(t).places->Some_0.tokens - 1 - p) && ends < c.len()
            &&& at.run(t).r.step_graph.steps[at.step(t).0 as int].last == c[ends]
                && c.no_duplicates()
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claim_token(t, at);
        lemma_end_of_run(at.rule_links(t), at.input(t), at.i, at.kind);
        let c = chain_of(at.run(t).r, at.rule_links(t), at.run(t).m[at.q]);
        assert(c[ends] == c[together_end(at.rule_links(t), at.input(t), at.i)]);
    }
}

/// Control: **two words of the text are grouped**, so that a word sees the word after it: the token
/// has no place in any value, and its group ends after it.
proof fn control_words_grouped(t: SessionTrace, at: PromptToken)
    requires
        at.stands(t) && forall|k: int|
            !#[trigger] in_placeholder_run(at.rule_links(t), at.input(t), at.i, k),
        at.run(t).r.step_graph.steps[at.step(t).0 as int].last != at.step(t),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claim_token(t, at);
        assert(together_end(at.rule_links(t), at.input(t), at.i) == at.i);
    }
}

/// Control: **a group is cut over two invocations**: invocation `k` lists a step and not the last
/// one of its group.
proof fn control_group_cut_over_invocations(t: SessionTrace, k: int, s: StepId)
    requires
        0 <= k < t.submitted_invocations.len() && t.submitted_invocations[k].steps.contains(s)
            && s.0 < t.step_graph.steps.len(),
        !t.submitted_invocations[k].steps.contains(t.step_graph.steps[s.0 as int].last),
    ensures
        !steps_in_graph(t) && !release_claim(t),
{
    reveal(release_claim);
    reveal(steps_in_graph);
}

// ---------------------------------------------------------------- What fits a prompt
/// A token that stands for a place of a value is in a whole run, if the request is let in.
proof fn lemma_fits_run(l: LinksV, q: ReqInput, k: int, i: int)
    requires
        aux_inputs_fit(l, q) && 0 <= k < l.aux_input_kinds.len() && place_at(
            l.aux_input_kinds[k],
            q,
            i,
        ) is Some,
    ensures
        run_whole(l, l.aux_input_kinds[k], q, i, place_at(l.aux_input_kinds[k], q, i)->Some_0),
{
    reveal(aux_inputs_fit);
    assert(kind_fits(l, l.aux_input_kinds[k], q));
}

/// Control: **a value that no place reads**: there are more values of the kind than runs.
proof fn control_value_unplaced(l: LinksV, q: ReqInput, k: int)
    requires
        0 <= k < l.aux_input_kinds.len() && l.aux_input_kinds[k].places is Some,
        begun(l.aux_input_kinds[k], q, input_tokens(q).len() - 1) < count_named(
            q,
            l.aux_input_kinds[k].name,
        ),
    ensures
        !aux_inputs_fit(l, q),
{
    reveal(aux_inputs_fit);
    if aux_inputs_fit(l, q) {
        assert(kind_fits(l, l.aux_input_kinds[k], q));
    }
}

/// Control: **a run that is too short**: after a place that is not the last one stands something
/// else than the next place.
proof fn control_short_run(l: LinksV, q: ReqInput, k: int, i: int)
    requires
        0 <= k < l.aux_input_kinds.len() && place_at(l.aux_input_kinds[k], q, i) is Some,
        place_at(l.aux_input_kinds[k], q, i)->Some_0 + 1
            < l.aux_input_kinds[k].places->Some_0.tokens,
        place_at(l.aux_input_kinds[k], q, i + 1) != Some(
            place_at(l.aux_input_kinds[k], q, i)->Some_0 + 1,
        ),
    ensures
        !aux_inputs_fit(l, q),
{
    if aux_inputs_fit(l, q) {
        lemma_fits_run(l, q, k, i);
    }
}

/// Control: **two values that touch**, of one kind or of two: after a last place stands a first
/// one. So a picture right beside another, or beside a value of another kind, is let in by nobody.
proof fn control_runs_touch(l: LinksV, q: ReqInput, k: int, i: int, k2: int)
    requires
        0 <= k < l.aux_input_kinds.len() && 0 <= k2 < l.aux_input_kinds.len() && place_at(
            l.aux_input_kinds[k],
            q,
            i,
        ) is Some && l.aux_input_kinds[k].places->Some_0.tokens == place_at(
            l.aux_input_kinds[k],
            q,
            i,
        )->Some_0 + 1,
        place_at(l.aux_input_kinds[k2], q, i + 1) == Some(0nat),
    ensures
        !aux_inputs_fit(l, q),
{
    if aux_inputs_fit(l, q) {
        lemma_fits_run(l, q, k, i);
    }
}

/// Control: **a picture at the prompt's end**: the last token is a place.
proof fn control_value_at_the_end(l: LinksV, q: ReqInput, k: int)
    requires
        0 <= k < l.aux_input_kinds.len() && place_at(
            l.aux_input_kinds[k],
            q,
            input_tokens(q).len() - 1,
        ) is Some,
    ensures
        !aux_inputs_fit(l, q),
{
    if aux_inputs_fit(l, q) {
        lemma_fits_run(l, q, k, input_tokens(q).len() - 1);
    }
}

/// Control: **a tensor of no kind** beside the prompt: nobody would read it, and the client would
/// not be told.
proof fn control_unknown_value(l: LinksV, q: ReqInput, j: int)
    requires
        1 <= j < q.inputs.len() && forall|k: int|
            0 <= k < l.aux_input_kinds.len() ==> (#[trigger] l.aux_input_kinds[k]).name
                != q.inputs[j].name,
    ensures
        !aux_inputs_fit(l, q),
{
    reveal(aux_inputs_fit);
    if aux_inputs_fit(l, q) {
        let k = choose|k: int|
            0 <= k < l.aux_input_kinds.len() && of_kind(
                #[trigger] l.aux_input_kinds[k],
                q.inputs[j],
            );
        assert(l.aux_input_kinds[k].name == q.inputs[j].name);
    }
}

/// Control: **a value and no prompt**: no token would read the client's adapter, and no output
/// keeps what no token read; so a server could leave it out.
proof fn control_value_without_a_prompt(l: LinksV, q: ReqInput)
    requires
        q.inputs.len() > 1 && input_tokens(q).len() == 0,
    ensures
        !aux_inputs_fit(l, q),
{
    reveal(aux_inputs_fit);
}

/// What the claim says of the whole request: one whose values do not fit its prompt, as in the
/// controls above, is let in by no server.
proof fn control_misfit_let_in(t: SessionTrace, at: PromptToken)
    requires
        at.stands(t) && !aux_inputs_fit(at.rule_links(t), at.input(t)),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claim_token(t, at);
    }
}

// ---------------------------------------------------------------- What an output reads
/// Control: **a value read behind an empty prompt**: the prompt of request `q` has no token, so it
/// has no auxiliary input, and its first output step reads a value of the `kind`-th kind: a
/// stranger's.
proof fn control_empty_prompt_reads_a_value(t: SessionTrace, w: Served, k: int, q: ReqId, kind: int)
    requires
        run_of(t, w) && t.opened.rules.contains_key(k) && rule_run(t, w, k).m.contains_key(q),
        ({
            let (c, l) = (rule_run(t, w, k), t.opened.rules[k].links);
            &&& !l.input_first && chain_of(c.r, l, c.m[q]).len() == 0 && 0 <= kind
                < l.aux_input_kinds.len()
            &&& parent(
                c.r.step_graph,
                StepId(c.m[q].first_out),
                l.aux_input_kinds[kind].edge,
            ) is Some
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claim_input(t, w, k, q);
        reveal(input_whole);
        reveal(reads_no_aux_input);
    }
}

/// Control: the same of an answer read by itself.
proof fn control_answer_without_input_reads_a_value(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    kind: int,
)
    requires
        !rule.links.input_first && x.input.len() == 0 && 0 <= kind
            < rule.links.aux_input_kinds.len(),
        parent(x.step_graph, x.steps[0], rule.links.aux_input_kinds[kind].edge) is Some,
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
    reveal(one_history);
    reveal(is_first_output_step);
    reveal(reads_no_aux_input);
    if let Some(p) = parent(x.step_graph, x.steps[0], rule.links.input_edge) {
        lemma_chain_ends(x.step_graph, rule.links.input_edge, p);
    }
}

/// Control: **an answer to a request whose values do not fit its prompt**, as in the controls of
/// `aux_inputs_fit` above.
proof fn control_answer_to_a_misfit(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
)
    requires
        !aux_inputs_fit(rule.links, q.input),
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
    reveal(one_history);
}

/// Control: **a value over an edge that no output keeps**: a later output could read a picture that
/// the ones before it did not, or drop the client's adapter.
proof fn control_value_edge_not_kept(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    kind: int,
)
    requires
        0 <= kind < rule.links.aux_input_kinds.len() && !rule.links.kept.contains(
            rule.links.aux_input_kinds[kind].edge,
        ),
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
    reveal(aux_input_kinds_ok);
    if explains_output(m, rule, q, y, i, x) {
        assert(value_edge_ok(
            derive(m.graph, m.cert),
            rule.links,
            rule.links.aux_input_kinds[kind],
        ));
    }
}

/// Control: **a value's leaf at the load step**: what came in there would be no request's, and
/// nobody would have said what it is.
proof fn control_value_leaf_at_the_load(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    kind: int,
)
    requires
        0 <= kind < rule.links.aux_input_kinds.len() && derive(
            m.graph,
            m.cert,
        ).stages[rule.links.load_stage].contains(rule.links.aux_input_kinds[kind].leaf),
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
    reveal(aux_input_kinds_ok);
    if explains_output(m, rule, q, y, i, x) {
        let g = derive(m.graph, m.cert);
        assert(value_leaf_ok(g, rule.links, rule.links.aux_input_kinds[kind]) && value_stage_ok(
            g,
            rule.links,
            rule.links.aux_input_kinds[kind],
        ));
    }
}

/// Control: **a value computed without the load's weights**: the output was computed from `v`, of a
/// step that is none of this history and no padding. Whether it holds the request's own picture or
/// not, it reads the weights of another load step, or of none.
proof fn control_value_without_the_load(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
    v: ValueId,
)
    requires
        x.env.contains_key(v) && !of_history(x, v.step) && !is_pad(
            derive(m.graph, m.cert),
            x.step_graph,
            v.step,
        ),
        !derive(m.graph, m.cert).stages[rule.links.load_stage].contains(v.node),
        parent(x.step_graph, v.step, rule.links.load_edge) != Some(x.load),
    ensures
        !explains_output(m, rule, q, y, i, x),
{
    reveal(explains_output);
    if explains_output(m, rule, q, y, i, x) {
        assert(explanation_may_read(
            derive(m.graph, m.cert),
            m.sem.codecs,
            rule.links,
            q.input,
            x,
            v,
        ));
    }
}

/// Control: **another kind's leaf at a value's step**: `v` is what came in at the leaf of the
/// `kind`-th kind, at a step of another stage, such as one that holds the request's own value of
/// another kind. So a stranger's bytes beside the request's own are nobody's allowed leaf.
proof fn control_leaf_of_another_kind(
    w: Served,
    l: LinksV,
    place: spec_fn(Depth, GraphNodeId) -> TensorDataV,
    request: spec_fn(ReqInput, u64, Depth, GraphNodeId) -> TensorDataV,
    q: ReqSpec,
    v: ValueId,
    kind: int,
)
    requires
        0 <= kind < l.aux_input_kinds.len() && v.node == l.aux_input_kinds[kind].leaf && v.node
            != l.input_node,
        forall|x: int|
            0 <= x < l.aux_input_kinds.len() && x != kind ==> (#[trigger] l.aux_input_kinds[x]).leaf
                != v.node,
        w.r.step_graph.steps[v.step.0 as int].stage != l.aux_input_kinds[kind].stage,
        !is_pad(optimized_graph(w.d), w.r.step_graph, v.step) && !(optimized_graph(
            w.d,
        ).kinds[optimized_graph(w.d).nodes[v.node].op] is Weight),
    ensures
        !leaf_case(w, l, place, request, q, v),
{
    reveal(leaf_case);
    reveal(aux_input_leaf);
    reveal(step_holds_aux_input);
    assert(aux_input_node(l, v.node));
}

/// Control: **two kinds that share a word**, a name, an edge or a stage: a token could stand for a
/// place of either, and nobody could say which tokens are computed together. No claim is made for
/// such a rule.
proof fn control_kinds_not_apart(t: SessionTrace, at: PromptToken, k: int, k2: int)
    requires
        at.stands(t) && 0 <= k < k2 < at.rule_links(t).aux_input_kinds.len() && !kinds_apart(
            at.rule_links(t).aux_input_kinds[k],
            at.rule_links(t).aux_input_kinds[k2],
        ),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claim_input(t, at.w, at.rule, at.q);
        reveal(input_whole);
        assert(aux_input_kinds_apart(at.rule_links(t)));
    }
}

/// Control: the same of the history of one output, read by itself: it says how tokens are grouped,
/// so it says that the kinds are apart.
proof fn control_history_of_kinds_not_apart(
    g: OperatorGraph,
    l: LinksV,
    q: ReqInput,
    i: nat,
    x: OutputExplanation,
    k: int,
    k2: int,
)
    requires
        0 <= k < k2 < l.aux_input_kinds.len() && !kinds_apart(
            l.aux_input_kinds[k],
            l.aux_input_kinds[k2],
        ),
    ensures
        !one_history(g, l, q, i, x),
{
    reveal(one_history);
    if one_history(g, l, q, i, x) {
        assert(aux_input_kinds_apart(l));
    }
}

// ---------------------------------------------------------------- An honest prompt
/// Tokens `from .. from + p.tokens` of the prompt are the places of one value of kind `b`, in
/// order, and every other token is a word of the text; the request has that auxiliary input alone.
spec fn one_run(b: GhostAuxiliaryInputKind, q: ReqInput, from: int) -> bool {
    &&& b.places matches Some(p) && p.tokens > 0 && 0 <= from && from + p.tokens < input_tokens(
        q,
    ).len()
    &&& forall|i: int|
        (#[trigger] place_at(b, q, i)) == if from <= i < from + b.places->Some_0.tokens {
            Some((i - from) as nat)
        } else {
            None
        }
    &&& q.inputs.len() == 2 && of_kind(b, q.inputs[1])
}

/// One value begins, at token `from`.
proof fn lemma_begun(b: GhostAuxiliaryInputKind, q: ReqInput, from: int, i: int)
    requires
        one_run(b, q, from) && -1 <= i,
    ensures
        begun(b, q, i) == if i < from {
            0nat
        } else {
            1nat
        },
    decreases i + 1,
{
    if i >= 0 {
        lemma_begun(b, q, from, i - 1);
        assert(place_at(b, q, i) == Some(0nat) <==> i == from);
    }
}

/// One value of the kind is there, and it is the first tensor beside the prompt.
proof fn lemma_one_value(b: GhostAuxiliaryInputKind, q: ReqInput, from: int)
    requires
        one_run(b, q, from),
    ensures
        value_at(q, b.name, 0) == Some(1nat) && count_named(q, b.name) == 1,
{
    reveal_with_fuel(named_from, 3);
    reveal_with_fuel(nth_named, 3);
}

/// Its run is whole.
proof fn lemma_one_run_whole(l: LinksV, q: ReqInput, from: int, x: int)
    requires
        l.aux_input_kinds.len() == 1 && one_run(l.aux_input_kinds[0], q, from) && place_at(
            l.aux_input_kinds[0],
            q,
            x,
        ) is Some,
    ensures
        run_whole(l, l.aux_input_kinds[0], q, x, place_at(l.aux_input_kinds[0], q, x)->Some_0),
{
    let b = l.aux_input_kinds[0];
    assert(text_at(l, q, x - 1) == (place_at(b, q, x - 1) is None));
    assert(text_at(l, q, x + 1) == (place_at(b, q, x + 1) is None));
}

/// The honest prompt is let in.
proof fn lemma_one_run_fits(l: LinksV, q: ReqInput, from: int)
    requires
        l.aux_input_kinds.len() == 1 && one_run(l.aux_input_kinds[0], q, from),
    ensures
        aux_inputs_fit(l, q),
{
    let b = l.aux_input_kinds[0];
    lemma_begun(b, q, from, input_tokens(q).len() - 1);
    lemma_one_value(b, q, from);
    assert forall|x: int| (#[trigger] place_at(b, q, x)) is Some implies run_whole(
        l,
        b,
        q,
        x,
        place_at(b, q, x)->Some_0,
    ) by {
        lemma_one_run_whole(l, q, from, x);
    }
    assert(kind_fits(l, b, q));
    assert(of_kind(l.aux_input_kinds[0], q.inputs[1]));
    reveal(aux_inputs_fit);
}

/// **An honest prompt with one picture is let in, and the words say what a reader would**: each
/// place reads the picture, no word of the text does; the places are computed together up to the
/// last one, and each word alone. So `aux_inputs_fit` lets something in, and no server is asked for
/// a value that is not there.
proof fn lemma_one_run(l: LinksV, q: ReqInput, from: int, i: int)
    requires
        l.aux_input_kinds.len() == 1 && one_run(l.aux_input_kinds[0], q, from)
            && l.aux_input_kinds[0].places->Some_0.together,
        0 <= i < input_tokens(q).len(),
    ensures
        aux_inputs_fit(l, q),
        ({
            let tokens = l.aux_input_kinds[0].places->Some_0.tokens;
            &&& uses(l.aux_input_kinds[0], q, i) == if from <= i < from + tokens {
                Some(1nat)
            } else {
                None
            }
            &&& together_end(l, q, i) == if from <= i < from + tokens {
                from + tokens - 1
            } else {
                i
            }
        }),
{
    let b = l.aux_input_kinds[0];
    lemma_one_run_fits(l, q, from);
    assert(place_at(b, q, i) == if from <= i < from + b.places->Some_0.tokens {
        Some((i - from) as nat)
    } else {
        None
    });
    if place_at(b, q, i) is Some {
        lemma_begun(b, q, from, i);
        lemma_one_value(b, q, from);
        assert(in_placeholder_run(l, q, i, 0));
        lemma_end_of_run(l, q, i, 0);
    } else {
        assert(forall|k: int| !#[trigger] in_placeholder_run(l, q, i, k));
    }
}

/// The same prompt without a value, and any text: with no tensor beside the words and no place word
/// a request is let in, reads nothing and is computed token by token.
proof fn lemma_text_alone(l: LinksV, q: ReqInput, i: int)
    requires
        q.inputs.len() == 1 && forall|k: int, x: int|
            0 <= k < l.aux_input_kinds.len() ==> #[trigger] place_at(
                l.aux_input_kinds[k],
                q,
                x,
            ) is None,
    ensures
        aux_inputs_fit(l, q) && together_end(l, q, i) == i,
        forall|k: int|
            0 <= k < l.aux_input_kinds.len() ==> uses(
                #[trigger] l.aux_input_kinds[k],
                q,
                i,
            ) is None,
{
    assert forall|k: int| 0 <= k < l.aux_input_kinds.len() implies kind_fits(
        l,
        #[trigger] l.aux_input_kinds[k],
        q,
    ) by {
        lemma_none_begun(l.aux_input_kinds[k], q, input_tokens(q).len() - 1);
        reveal_with_fuel(named_from, 2);
    }
    assert forall|k: int| 0 <= k < l.aux_input_kinds.len() implies uses(
        #[trigger] l.aux_input_kinds[k],
        q,
        i,
    ) is None by {
        assert(place_at(l.aux_input_kinds[k], q, i) is None);
        reveal_with_fuel(nth_named, 2);
    }
    assert(forall|k: int| !#[trigger] in_placeholder_run(l, q, i, k));
    reveal(aux_inputs_fit);
}

/// No value begins where no token is a place.
proof fn lemma_none_begun(b: GhostAuxiliaryInputKind, q: ReqInput, i: int)
    requires
        forall|x: int| #[trigger] place_at(b, q, x) is None,
    ensures
        begun(b, q, i) == 0,
    decreases i + 1,
{
    if i >= 0 {
        lemma_none_begun(b, q, i - 1);
        assert(place_at(b, q, i) is None);
    }
}

} // verus!
