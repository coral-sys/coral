//! **The one-client statement, in the terms of `SampleOne`** (`SampleOne::lemma_answer_read`).
//! `answer_explained` (`coral_spec::model::explanation`) names no decode rule: on its own it speaks
//! only of a graph's output node and a rule's cut. For a server with this rule it says:
//! - of the items (`tokens_in_order`): they are the outputs' tokens in order, at most as many as
//!   the client asked for and none after a stop token; and the client was told that its answer is
//!   whole exactly when it is
//! - of the items (`token_items`), under a rule of one step a record: the client got one token a
//!   chunk, in order, none after a stop token and at most as many as it asked for; and it was told
//!   that its answer is whole exactly when the last token is a stop token or the last that it asked
//!   for. An answer of no token is never called whole.
//! - of each token whose output is clean (`token_sampled`): the operator `Sample` accepts it on the
//!   logits of its step, on this request's own settings and seed, and on its step's position
//! - of each value that came in from outside, other than the tokens and the auxiliary inputs
//!   (`leaves_own`): it is the rule's own for this request at that place
//!
//! This holds under every relation of acceptable results that accepts nothing at the sampler that
//! the served relation does not (`accepts_no_more`). At the model's other operators the relation
//! may be any.
//!
//! That the sampler reads those two leaves is checked at startup (`samples_own`). Which value the
//! logits are is up to the model: its graph names it.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::lemma_value_leaf_apart;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_input_leaf, aux_input_node};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::acceptable;
use super::*;
#[cfg(verus_keep_ghost)]
use crate::token::rule::*;
#[cfg(verus_keep_ghost)]
use crate::token::values::{lemma_op_samples, lemma_rel_at};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{
    answer_by, each_explained, explains_output, first_of, from_outside, of_history, one_history,
    other_leaf, own_values, seen_in,
};
use coral_spec::model::explanation::{SeededRequest, OutputExplanation, Reference};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::accepts_no_more;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{Deployment, SemanticsEnv};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{all_ok, node_ok, ok_value, Outcome, EvaluationContext};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::is_cur;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::derived_links::lemma_client_leaf_kept;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{leaves_covered, links_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::{admissible_data, rewrite_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{
    ancestor, base_id, is_pad, window_steps, OperatorGraph, StepGraph, ValueId,
};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::{derive, expand, expand_base, rewire, rewrite_of, Rewrite};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LeafDependence;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::steps_before_on_edges;
use coral_spec::execution::session::ClaimRule;
use coral_spec::serving::session::ItemV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ChunkV;

verus! {

/// **What the client read, item by item, under a rule of one step a record.** Item `i` is a chunk
/// of one token, that of output `i`, at place `i`, within the number asked for and not right after
/// a stop token. Or it is the end, after all outputs, and says "whole" exactly when the last token
/// is a stop token or the last one asked for.
#[verifier::opaque]
pub open spec fn token_items(q: ReqInput, items: Seq<ItemV>, y: Seq<TensorDataV>) -> bool {
    forall|i: int|
        0 <= i < items.len() ==> match #[trigger] items[i] {
            ItemV::Chunk(c) => i < y.len() && i < cut::most(q) && c.at == i && c.settled
                && c.data.words() == seq![y[i].words()[0]] && (i > 0 ==> !cut::stops(
                q,
                y[i - 1].words()[0],
            )),
            ItemV::End { done } => i == y.len() && done == (i > 0 && (i == cut::most(q)
                || cut::stops(q, y[i - 1].words()[0]))),
        }
}

/// **What the client read, under a rule of any number of steps a record**: the first of a list of
/// chunks that, joined end to end, are the tokens of the outputs `y` in order, at most as many as
/// it asked for and none after a stop token (`cut::cut_ok`). If it read an end, it was told that
/// its answer is whole exactly when it is (`cut::done_when_whole`).
#[verifier::opaque]
pub open spec fn tokens_in_order(q: ReqInput, items: Seq<ItemV>, y: Seq<TensorDataV>) -> bool {
    exists|x: ClientOutput| #[trigger]
        first_of(items, x) && cut::cut_ok(q, x, y) && cut::done_when_whole(q, x)
}

/// **`Sample` accepts the token `y`**, over a vocabulary of `vocab` tokens, for the request `q` at
/// step `s` of the explanation `x`, on the three values that the output node reads there. The
/// second is the request's own settings with its seed. The third is the step's position: how many
/// steps come before it on the input edge.
#[verifier::opaque]
pub open spec fn token_sampled(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    x: OutputExplanation,
    vocab: nat,
    s: StepId,
    y: TensorDataV,
) -> bool {
    let g = derive(m.graph, m.cert);
    let ids = input_ids(g, x.step_graph, ValueId { step: s, node: rule.links.output });
    let reads = ok_values(x.env, ids);
    &&& all_ok(x.env, ids) && (y.meaning(m.sem.codecs) matches Some(t) && acceptable::<Sample>(
        seq![vocab],
        reads,
        t,
    ))
    &&& reads.len() == 3 && reads[1].len() == 1 && reads[2].len() == 1
    &&& settings(q.input, q.seed).meaning(m.sem.codecs) == Some(reads[1][0])
    &&& position(steps_before_on_edges(g, x.step_graph, s)(rule.links.input_edge)).meaning(
        m.sem.codecs,
    ) == Some(reads[2][0])
}

/// Every value from outside that `x` names, other than the tokens, the auxiliary inputs and the
/// values of padding steps, is the rule's own for the request `q` at its place. For a token rule
/// these are the position and the settings.
#[verifier::opaque]
pub open spec fn leaves_own(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    x: OutputExplanation,
) -> bool {
    let g = derive(m.graph, m.cert);
    forall|v: ValueId| #[trigger]
        x.env.contains_key(v) && v.node != rule.links.input_node && !aux_input_node(
            rule.links,
            v.node,
        ) && from_outside(g, v.node) && !is_pad(g, x.step_graph, v.step) ==> other_leaf(
            g,
            rule,
            q,
            x.step_graph,
            v,
        ).meaning(m.sem.codecs) == Some(ok_value(x.env[v]))
}

/// If the items are the first of what was delivered, and that is cut as `SampleOne` says with one
/// token a chunk, they satisfy `token_items`.
proof fn lemma_token_items(q: ReqInput, items: Seq<ItemV>, x: ClientOutput, y: Seq<TensorDataV>)
    requires
        first_of(items, x) && cut::cut_ok(q, x, y) && cut::done_when_whole(q, x) && cut::one_by_one(
            x,
        ),
    ensures
        token_items(q, items, y),
{
    reveal(first_of);
    reveal(cut::cut_ok);
    reveal(cut::one_by_one);
    reveal(cut::done_when_whole);
    reveal(token_items);
    let n = x.chunks.len();
    cut::lemma_tokens_one_by_one(x, n);
    assert(y.len() == n);
    assert forall|i: int| 0 <= i < n implies (#[trigger] x.chunks[i]).at == i && x.chunks[i].settled
        && x.chunks[i].data.words() == seq![y[i].words()[0]] by {
        cut::lemma_tokens_one_by_one(x, i as nat);
        assert(TensorDataV::words(x.chunks[i].data).len() == 1);
        assert(TensorDataV::words(x.chunks[i].data)[0] == TensorDataV::words(
            y[cut::tokens_before(x.chunks, i as nat) + 0int],
        )[0]);
        assert(x.chunks[i].data.words() =~= seq![y[i].words()[0]]);
    }
    assert forall|i: int| 0 <= i < items.len() implies match #[trigger] items[i] {
        ItemV::Chunk(c) => i < y.len() && i < cut::most(q) && c.at == i && c.settled
            && c.data.words() == seq![y[i].words()[0]] && (i > 0 ==> !cut::stops(
            q,
            y[i - 1].words()[0],
        )),
        ItemV::End { done } => i == y.len() && done == (i > 0 && (i == cut::most(q) || cut::stops(
            q,
            y[i - 1].words()[0],
        ))),
    } by {
        if i > 0 && i < n {
            assert(!cut::stops(q, TensorDataV::words(y[i - 1])[0]));
        }
        if i > 0 && i == n {
            assert(x.chunks[n - 1].data.words()[0] == y[n - 1].words()[0] && x.chunks[n
                - 1].data.words().last() == x.chunks[n - 1].data.words()[0]);
        }
    }
}

/// In an explanation of an output, each such leaf has the value that came in, and that value is the
/// rule's own.
proof fn lemma_leaves_own(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    x: OutputExplanation,
)
    requires
        explains_output(m, rule, q, y, i, x),
    ensures
        leaves_own(m, rule, q, x),
{
    reveal(explains_output);
    reveal(own_values);
    reveal(leaves_own);
    let g = derive(m.graph, m.cert);
    let w = EvaluationContext {
        operator_graph: g,
        step_graph: x.step_graph,
        policy: m.sem.policy,
        codecs: m.sem.codecs,
        ingress: x.ingress,
        weights: m.weights,
    };
    assert forall|v: ValueId| #[trigger]
        x.env.contains_key(v) && v.node != rule.links.input_node && !aux_input_node(
            rule.links,
            v.node,
        ) && from_outside(g, v.node) && !is_pad(g, x.step_graph, v.step) implies other_leaf(
        g,
        rule,
        q,
        x.step_graph,
        v,
    ).meaning(m.sem.codecs) == Some(ok_value(x.env[v])) by {
        assert(!aux_input_leaf(seen_in(g, m.sem.codecs, x), rule.links, q.input, v)) by {
            reveal(aux_input_leaf);
        }
        assert(node_ok(w, ISet::empty(), x.env, v));
    }
}

/// An output's index, and an explanation of that output.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost value, made only in proofs"))]
ghost struct ExplainedAt {
    i: nat,
    x: OutputExplanation,
}

/// An input that a node reads at the step itself is one value: that of its source at that step.
proof fn lemma_read_at_step(g: OperatorGraph, d: StepGraph, v: ValueId, j: int)
    requires
        0 <= j < g.nodes[v.node].inputs.len(),
        is_cur(g.nodes[v.node].inputs[j].window),
    ensures
        input_ids(g, d, v).len() == g.nodes[v.node].inputs.len(),
        input_ids(g, d, v)[j] == seq![
            ValueId { step: v.step, node: g.nodes[v.node].inputs[j].source },
        ],
{
    let x = g.nodes[v.node].inputs[j];
    let at = window_steps(d, v.step, x.window);
    assert(ancestor(d, v.step, x.window.edge, 0) == Some(v.step));
    assert(at =~= seq![v.step]);
    assert(input_ids(g, d, v)[j] =~= seq![ValueId { step: v.step, node: x.source }]);
}

/// The rewritten graph has the same sampler as the reference graph, with the same two leaves: the
/// rewrite leaves the output node alone, and no rewrite copies a leaf.
proof fn lemma_sampler_kept(
    m: Reference,
    out: GraphNodeId,
    settings: GraphNodeId,
    position: GraphNodeId,
)
    requires
        admissible_data(m.graph, m.cert) && rewrite_of(m.cert, out) is Identity,
        sampler_reads(m.graph, out, settings, position),
        out.sub == 0 && settings.sub == 0 && position.sub == 0,
    ensures
        sampler_reads(derive(m.graph, m.cert), out, settings, position),
        derive(m.graph, m.cert).nodes[out].op == m.graph.nodes[out].op,
{
    let (g1, g) = (m.graph, derive(m.graph, m.cert));
    assert(g.nodes.contains_key(out) && g.nodes[out] == rewire(m.cert, out, out, g1.nodes[out]))
        by {
        reveal(expand);
        reveal(expand_base);
        assert(expand_base(g1, m.cert, out).contains_key(out));
    }
    lemma_client_leaf_kept(g1, m.cert, settings);
    lemma_client_leaf_kept(g1, m.cert, position);
    assert(!(rewrite_of(m.cert, settings) is Replicate)) by {
        assert(m.cert.rewrites.contains_key(settings) ==> rewrite_ok(
            g1,
            settings,
            m.cert.rewrites[settings],
        ));
    }
    assert(!(rewrite_of(m.cert, position) is Replicate)) by {
        assert(m.cert.rewrites.contains_key(position) ==> rewrite_ok(
            g1,
            position,
            m.cert.rewrites[position],
        ));
    }
    assert(base_id(settings) == settings && base_id(position) == position);
}

/// **The rule's words and leaves**: what `SampleOne` with the words `w` is, as a rule of the claim.
spec fn sample_one_rule(rule: ClaimRule, w: Seq<nat>) -> bool {
    &&& whole_kinds(w.len()) && rule.links == token_links(w)
    &&& forall|at: Depth, n: GraphNodeId| #[trigger]
        (rule.place)(at, n) == token_place_leaf(rule.links, at)
    &&& forall|r: ReqInput, seed: u64, at: Depth, n: GraphNodeId| #[trigger]
        (rule.request)(r, seed, at, n) == settings(r, seed)
}

/// **An explained output of this rule is a token that `Sample` accepts, on the request's own
/// settings and position.** `w` are the rule's words.
proof fn lemma_token_sampled<O: OpList + At<Sample, S>, S>(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    e: ExplainedAt,
    dd: DeploymentData,
    w: Seq<nat>,
)
    requires
        explains_output(m, rule, q, y, e.i, e.x) && leaves_own(m, rule, q, e.x),
        dd.den().reference_graph == m.graph && accepts_no_more(
            m.sem.policy,
            operator_semantics_of::<O>(dd.policy.ops@),
            m.graph.nodes[node(w[8])].op,
        ),
        ids_distinct::<O>() && emits_sample(dd, w[8], w[VOCAB_WORD as int]) && samples_own(
            dd,
            w[8],
            w[10],
            w[9],
        ),
        sample_one_rule(rule, w) && links_ok(m.graph, rule.links),
    ensures
        token_sampled(m, rule, q, e.x, w[VOCAB_WORD as int], e.x.steps[e.i as int], y[e.i as int]),
{
    let (i, x, l, vocab) = (e.i, e.x, rule.links, w[VOCAB_WORD as int]);
    reveal(explains_output);
    reveal(one_history);
    lemma_token_links(w);
    lemma_node(w[8]);
    lemma_node(w[9]);
    lemma_node(w[10]);
    let (out, set, pos) = (node(w[8]), node(w[10]), node(w[9]));
    let (g, s) = (derive(m.graph, m.cert), x.steps[i as int]);
    let world = EvaluationContext {
        operator_graph: g,
        step_graph: x.step_graph,
        policy: m.sem.policy,
        codecs: m.sem.codecs,
        ingress: x.ingress,
        weights: m.weights,
    };
    let v = ValueId { step: s, node: out };
    lemma_op_samples::<O, S>(dd, w[8], vocab);
    lemma_samples_own_nodes(dd, w[8], w[10], w[9]);
    lemma_samples_own(dd, w[8], w[10], w[9]);
    lemma_sampler_kept(m, out, set, pos);
    assert(of_history(x, s)) by {
        assert(x.steps.contains(s));
    }
    assert(node_ok(world, ISet::empty(), x.env, v));
    let t = ok_value(x.env[v]);
    assert(x.env[v] == Outcome::Ok(t) && y[i as int].meaning(m.sem.codecs) == Some(t));
    let ids = input_ids(g, x.step_graph, v);
    assert(all_ok(x.env, ids));
    lemma_rel_at(world, ISet::empty(), x.env, v, t);
    reveal(accepts_no_more);
    // The two leaves, read at the step itself: `x` names each, with the rule's own value for this
    // request.
    lemma_read_at_step(g, x.step_graph, v, 1);
    lemma_read_at_step(g, x.step_graph, v, 2);
    let (a, b) = (ValueId { step: s, node: set }, ValueId { step: s, node: pos });
    assert(ids[1][0] == a && ids[2][0] == b);
    assert(x.env.contains_key(ids[1][0]) && x.env.contains_key(ids[2][0]));
    assert(l.leaves[0] == (pos, LeafDependence::ByPlace) && l.leaves[1] == (
        set,
        LeafDependence::ByRequestLocal,
    ) && l.leaves.len() == 2);
    assert(l.input_node != set && l.input_node != pos) by {
        reveal(links_ok);
        reveal(leaves_covered);
        reveal(LinksV::names);
    }
    assert(l.marks(pos, LeafDependence::ByPlace)) by {
        assert(l.leaves.contains(l.leaves[0]));
    }
    assert(!l.marks(set, LeafDependence::ByPlace)) by {
        if l.leaves.contains((set, LeafDependence::ByPlace)) {
            let k = choose|k: int|
                0 <= k < l.leaves.len() && l.leaves[k] == (set, LeafDependence::ByPlace);
            assert(k == 0 || k == 1);
        }
    }
    assert(l.marks(set, LeafDependence::ByRequestLocal)) by {
        assert(l.leaves.contains(l.leaves[1]));
    }
    // Neither is the leaf of an auxiliary input: the rule gives such a leaf no mark.
    assert forall|n: GraphNodeId| n == set || n == pos implies !#[trigger] aux_input_node(l, n) by {
        if aux_input_node(l, n) {
            lemma_value_leaf_apart(m.graph, l, n, l.stage);
        }
    }
    reveal(leaves_own);
    assert(from_outside(g, a.node) && from_outside(g, b.node) && !is_pad(g, x.step_graph, s));
    lemma_token_place_leaf(l, steps_before_on_edges(g, x.step_graph, s));
    assert(other_leaf(g, rule, q, x.step_graph, a) == settings(q.input, q.seed));
    assert(other_leaf(g, rule, q, x.step_graph, b) == position(
        steps_before_on_edges(g, x.step_graph, s)(l.input_edge),
    ));
    reveal(token_sampled);
}

/// Some explanation of output `i` shows its token to be one that `Sample` accepts, on this
/// request's own settings and position.
#[verifier::opaque]
pub open spec fn token_explained(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    y: Seq<TensorDataV>,
    i: nat,
    vocab: nat,
) -> bool {
    exists|x: OutputExplanation| #[trigger]
        explains_output(m, rule, q, y, i, x) && leaves_own(m, rule, q, x) && token_sampled(
            m,
            rule,
            q,
            x,
            vocab,
            x.steps[i as int],
            y[i as int],
        )
}

impl<
    O: OpList + At<Sample, PlaceIn<H, Sample>> + At<FeedToken, PlaceIn<H, FeedToken>> + Send + Sync,
    H: Holds<Sample> + Holds<FeedToken> + Send + Sync,
> SampleOne<O, H> {
    /// **What a client of this rule got, in the rule's own terms.** `y` are the outputs that the
    /// statement speaks of. `d` and `pe` are the deployment and the meanings against which the rule
    /// was checked at startup. The statement about `m` may use another relation of acceptable
    /// results, if that one accepts no more at the output node.
    pub proof fn lemma_answer_read(
        &self,
        m: Reference,
        request: ReqInput,
        items: Seq<ItemV>,
        y: Seq<TensorDataV>,
        clean: ISet<nat>,
        d: Deployment,
        pe: SemanticsEnv,
    ) -> (seed: u64)
        requires
            answer_by(
                m,
                rule_served::<O, Self>(*self, Self::links(self.words())),
                request,
                items,
                y,
                clean,
            ),
            rule_checked::<O, Self>(d, pe, *self),
            d.reference_graph == m.graph && accepts_no_more(
                m.sem.policy,
                pe.policy,
                m.graph.nodes[Self::links(self.words()).output].op,
            ),
        ensures
            tokens_in_order(request, items, y),
            steps_in(self.words()) == 1 ==> token_items(request, items, y),
            forall|i: int| 0 <= i < y.len() ==> token(#[trigger] y[i], self.vocab()),
            token_client_seed(request) matches Some(s) ==> seed == s,
            forall|i: nat|
                i < y.len() && #[trigger] clean.contains(i) ==> token_explained(
                    m,
                    rule_served::<O, Self>(*self, Self::links(self.words())),
                    SeededRequest { input: request, seed },
                    y,
                    i,
                    self.vocab(),
                ),
    {
        let rule = rule_served::<O, Self>(*self, Self::links(self.words()));
        let l = token_links(self.words());
        reveal(answer_by);
        assert(rule.links == l && rule.valid == self.tokens()) by {
            reveal(rule_served);
        }
        let x = choose|x: ClientOutput| #[trigger] first_of(items, x) && (rule.cut)(request, x, y);
        assert(<Self as StepRule<O>>::output_cut_ok(self, request, x, y)) by {
            reveal(rule_served);
        }
        assert(tokens_in_order(request, items, y)) by {
            reveal(tokens_in_order);
        }
        if steps_in(self.words()) == 1 {
            lemma_token_items(request, items, x, y);
        }
        let seed = choose|seed: u64| #[trigger]
            each_explained(m, rule, SeededRequest { input: request, seed }, y, clean) && ((
            rule.seed)(request) matches Some(s) ==> seed == s);
        assert((rule.seed)(request) == token_client_seed(request)) by {
            reveal(rule_served);
        }
        reveal(rule_checked);
        let dd = choose|dd: DeploymentData|
            #![trigger dd.den()]
            dd.den() == d && pe.policy == operator_semantics_of::<O>(dd.policy.ops@) && output_kept(
                dd,
                l,
            ) && Self::matches_deployment(self.words(), dd);
        assert(self.words()[VOCAB_WORD as int] == self.vocab());
        assert(l.output == node(self.words()[8])) by {
            lemma_token_links(self.words());
        }
        assert(links_ok(m.graph, l) && samples_own(
            dd,
            self.words()[8],
            self.words()[10],
            self.words()[9],
        ));
        assert(sample_one_rule(rule, self.words())) by {
            reveal(rule_served);
        }
        let q = SeededRequest { input: request, seed };
        assert forall|i: nat| i < y.len() && #[trigger] clean.contains(i) implies token_explained(
            m,
            rule,
            q,
            y,
            i,
            self.vocab(),
        ) by {
            reveal(each_explained);
            let e = choose|e: OutputExplanation| #[trigger] explains_output(m, rule, q, y, i, e);
            lemma_leaves_own(m, rule, q, y, i, e);
            lemma_token_sampled::<O, PlaceIn<H, Sample>>(
                m,
                rule,
                q,
                y,
                ExplainedAt { i, x: e },
                dd,
                self.words(),
            );
            reveal(token_explained);
        }
        seed
    }
}

/// **One chunk of two tokens satisfies `tokens_in_order`**, for two outputs that are tokens of the
/// vocabulary, and does not satisfy `token_items`. So what is said of a server with draft tokens is
/// not vacuous, and is weaker than what is said of a server without them.
proof fn lemma_two_tokens_in_a_chunk(q: ReqInput, ch: ChunkV, y: Seq<TensorDataV>, vocab: nat)
    requires
        y.len() == 2 && y.len() <= cut::most(q) && token(y[0], vocab) && token(y[1], vocab),
        !cut::stops(q, y[0].words()[0]),
        ch.at == 0 && ch.settled && ch.data.words() == seq![y[0].words()[0], y[1].words()[0]],
    ensures
        tokens_in_order(q, seq![ItemV::Chunk(ch)], y),
        !token_items(q, seq![ItemV::Chunk(ch)], y),
{
    let items = seq![ItemV::Chunk(ch)];
    let x = ClientOutput {
        chunks: seq![ch],
        done: cut::stops(q, y[1].words()[0]) || cut::most(q) == 2,
    };
    lemma_one_chunk_cut(q, ch, y, x);
    assert(first_of(items, x)) by {
        reveal(first_of);
    }
    assert(tokens_in_order(q, items, y)) by {
        reveal(tokens_in_order);
    }
    assert(!token_items(q, items, y)) by {
        reveal(token_items);
        assert(items[0] == ItemV::Chunk(ch) && ch.data.words().len() == 2);
    }
}

/// One chunk with the tokens of two outputs is cut as the request asked, and reported whole exactly
/// when it is.
proof fn lemma_one_chunk_cut(q: ReqInput, ch: ChunkV, y: Seq<TensorDataV>, x: ClientOutput)
    requires
        y.len() == 2 && y.len() <= cut::most(q) && !cut::stops(q, y[0].words()[0]),
        ch.at == 0 && ch.settled && ch.data.words() == seq![y[0].words()[0], y[1].words()[0]],
        x.chunks == seq![ch] && x.done == (cut::stops(q, y[1].words()[0]) || cut::most(q) == 2),
    ensures
        cut::cut_ok(q, x, y) && cut::done_when_whole(q, x),
{
    reveal(cut::cut_ok);
    reveal(cut::done_when_whole);
    reveal_with_fuel(cut::tokens_before, 2);
    assert(x.chunks.len() == 1 && x.chunks[0] == ch);
    assert(cut::tokens_before(x.chunks, 0) == 0 && cut::tokens_before(x.chunks, 1) == 2);
}

/// Control: **a whole answer that is not called whole** is refused, also if a chunk has several
/// tokens. Here the second of two tokens is a stop token, and the client reads an end that is not
/// "whole".
proof fn control_whole_answer_of_a_chunk_ends_as_a_fault(
    q: ReqInput,
    ch: ChunkV,
    y: Seq<TensorDataV>,
)
    requires
        cut::stops(q, y[1].words()[0]) && ch.data.words() == seq![y[0].words()[0], y[1].words()[0]],
    ensures
        !tokens_in_order(q, seq![ItemV::Chunk(ch), ItemV::End { done: false }], y),
{
    let items = seq![ItemV::Chunk(ch), ItemV::End { done: false }];
    reveal(tokens_in_order);
    if tokens_in_order(q, items, y) {
        let x = choose|x: ClientOutput| #[trigger]
            first_of(items, x) && cut::cut_ok(q, x, y) && cut::done_when_whole(q, x);
        reveal(first_of);
        assert(items[0] == ItemV::Chunk(ch) && items[1] == (ItemV::End { done: false }));
        assert(x.chunks.len() == 1 && x.chunks[0] == ch && !x.done);
        reveal(cut::done_when_whole);
        assert(TensorDataV::words(x.chunks[0].data).last() == y[1].words()[0]);
    }
}

/// Control: **a token after a stop token** is refused, in one chunk or in several.
proof fn control_token_behind_a_stop_token(
    q: ReqInput,
    items: Seq<ItemV>,
    y: Seq<TensorDataV>,
    i: int,
)
    requires
        0 <= i < y.len() - 1 && cut::stops(q, y[i].words()[0]),
    ensures
        !tokens_in_order(q, items, y),
{
    reveal(tokens_in_order);
    reveal(cut::cut_ok);
    if tokens_in_order(q, items, y) {
        let x = choose|x: ClientOutput| #[trigger]
            first_of(items, x) && cut::cut_ok(q, x, y) && cut::done_when_whole(q, x);
        assert(!cut::stops(q, TensorDataV::words(y[i])[0]));
    }
}

/// Control: **a word that is not a token of the vocabulary** is refused by the predicate `token`.
proof fn control_no_token(y: TensorDataV, vocab: nat)
    requires
        y.words().len() == 1 && (y.words()[0] < 0 || y.words()[0] >= vocab),
    ensures
        !token(y, vocab),
{
}

/// Control: **a token that `Sample` refuses** on what its step reads does not satisfy
/// `token_sampled`.
proof fn control_token_that_sample_refuses(
    m: Reference,
    rule: ClaimRule,
    q: SeededRequest,
    x: OutputExplanation,
    vocab: nat,
    s: StepId,
    y: TensorDataV,
)
    requires
        ({
            let ids = input_ids(
                derive(m.graph, m.cert),
                x.step_graph,
                ValueId { step: s, node: rule.links.output },
            );
            y.meaning(m.sem.codecs) matches Some(t) ==> !acceptable::<Sample>(
                seq![vocab],
                ok_values(x.env, ids),
                t,
            )
        }),
    ensures
        !token_sampled(m, rule, q, x, vocab, s, y),
{
    reveal(token_sampled);
}

/// Control: **more tokens than the client asked for** are refused, whatever the chunks are.
proof fn control_more_tokens_than_asked(q: ReqInput, items: Seq<ItemV>, y: Seq<TensorDataV>)
    requires
        y.len() > cut::most(q),
    ensures
        !tokens_in_order(q, items, y),
{
    reveal(tokens_in_order);
    reveal(cut::cut_ok);
}

/// Control: **an answer of no token that is called whole** is refused, whatever number of tokens
/// the client asked for.
proof fn control_whole_without_a_token(q: ReqInput, items: Seq<ItemV>, y: Seq<TensorDataV>)
    requires
        items.len() == 1 && items[0] == (ItemV::End { done: true }),
    ensures
        !token_items(q, items, y),
{
    reveal(token_items);
    assert(items[0] == (ItemV::End { done: true }));
}

/// Control: **a whole answer that is not called whole** is refused: the client got the last token
/// that it asked for, and then an end that is not "whole".
proof fn control_whole_answer_ends_as_a_fault(q: ReqInput, items: Seq<ItemV>, y: Seq<TensorDataV>)
    requires
        y.len() == cut::most(q) && y.len() > 0,
        items.len() == y.len() + 1 && items.last() == (ItemV::End { done: false }),
    ensures
        !token_items(q, items, y),
{
    reveal(token_items);
    assert(items[y.len() as int] == (ItemV::End { done: false }));
}

} // verus!
