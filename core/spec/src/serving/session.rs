//! What the clients of a session were told, and what each of them got.
#[cfg(verus_keep_ghost)]
use crate::serving::aux_inputs::{
    aux_input_kinds_apart, aux_inputs_fit, aux_input_step, keeps_aux_inputs, reads_no_aux_input,
    together_end, reads_own_aux_inputs,
};
#[cfg(verus_keep_ghost)]
use crate::model::graph::{GraphNodeId, StepGraph, ValueId, is_pad, parent};
use crate::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use crate::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::{Deployment, optimized_graph};
#[cfg(verus_keep_ghost)]
use crate::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use crate::serving::seen::{
    TokenSources, fed_by, feed_edge_apart, feed_edge_carries_token_alone, join_right, seen_run,
    word_at,
};
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::serve_holds::serve_holds;
#[cfg(verus_keep_ghost)]
use crate::serving::request::{
    Served, chain_of, feed_parent, follows, input_tokens, keeps_parents, requests_before_step,
    read_path, request_dependencies_and_leaves_valid, input_token_step, served_step_context,
    takes_input_token, took_input_tokens, ReqSpec, ReqId, RequestMap,
};
use crate::serving::request::ChunkV;
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::cut;
#[cfg(verus_keep_ghost)]
use crate::model::value::TensorDataV;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use crate::execution::session::{ClaimRule, PinnedStartup, SessionTrace};
pub use item::ItemV;

mod item {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use crate::serving::request::ChunkV;
    use vstd::prelude::*;

    verus! {

/// What one client reads: a chunk, or its end. `done`: whether the server called the request done
/// (`ClientOutput`).
pub ghost enum ItemV {
    /// Tokens.
    Chunk(ChunkV),
    /// The end.
    End {
        /// Whether the server called the request done.
        done: bool,
    },
}

} // verus!
}

verus! {

// ---------------------------------------------------------------- What was emitted to one client
/// The output that the server gave out for one client: its chunks, in order, and whether it called
/// the request done. It is what the server noted, not what the client read (`client_may_have_read`
/// says what a client may have read of it).
pub ghost struct ClientOutput {
    /// The chunks.
    pub chunks: Seq<ChunkV>,
    /// The server called the request done. The claim ties this yes or no to the rule's `cut` and to
    /// nothing else: why the request ended is not said.
    pub done: bool,
}

/// The run emitted `out` as the output of step `s`.
#[verifier::opaque]
pub open spec fn gave(w: Served, l: LinksV, s: StepId, out: TensorDataV) -> bool {
    exists|e: int|
        0 <= e < w.r.emitted.len() && (#[trigger] w.r.emitted[e]).value == (ValueId {
            step: s,
            node: l.output,
        }) && TensorDataV::meaning(out, w.sem.codecs) == Some(w.r.emitted[e].out)
}

/// Step `s` computed on the output `out` of step `p`: it follows `p`, and where the graph takes the
/// token in at a leaf, the leaf held it. It is of the stage of the rule's steps that go on, and on
/// each edge that the rule keeps it has the parent of `p`: so where a prompt stands on such an
/// edge, each later step has the whole of it before it if the first one has.
pub open spec fn goes_on(w: Served, l: LinksV, s: StepId, p: StepId, out: TensorDataV) -> bool {
    let id = ValueId { step: s, node: l.input_node };
    &&& follows(w.r.step_graph, s, p, l.across) || follows(w.r.step_graph, s, p, l.within)
    &&& s.0 < w.r.step_graph.steps.len() && w.r.step_graph.steps[s.0 as int].stage == l.stage
        && keeps_parents(w.r.step_graph, s, p, l.kept)
    &&& l.fed ==> match feed_parent(w.r.step_graph, l, s) {
        None => w.r.engine_fed.contains(id) && w.r.ingress.contains_key(id) && TensorDataV::meaning(
            out,
            w.sem.codecs,
        ) == Some(w.r.ingress[id]),
        Some(x) => x == p,
    }
}

/// **`c` is one chain of request `q`'s own steps, and `outs` are their outputs**: it starts at the
/// request's first output step, each step goes on from the one before it, a step that the host fed
/// on the very token that the client got, and each output is a token of the vocabulary that the run
/// gave.
#[verifier::opaque]
pub open spec fn chain_ok(
    w: Served,
    l: LinksV,
    valid: ISet<TensorDataV>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
) -> bool {
    &&& c.len() == outs.len() && (c.len() > 0 ==> c[0] == StepId(w.m[q].first_out))
    &&& forall|i: int|
        0 <= i < c.len() ==> w.m[q].own.contains(#[trigger] c[i]) && valid.contains(outs[i])
            && gave(w, l, c[i], outs[i])
    &&& forall|i: int| 0 < i < c.len() ==> goes_on(w, l, #[trigger] c[i], c[i - 1], outs[i - 1])
}

/// **`c` is one chain of the own steps of run `q`, on the outputs `outs`, of which the first `from`
/// were given by an earlier run of the same text**: it starts at this run's first output step, each
/// step goes on from the one before it on the very token that the client has, which the host fed to
/// it if it was emitted before, and each output from `from` on was given here. Of what this run put
/// out at an earlier place it asks only that nothing that it gave was computed from it
/// (`put_out_unread`). A run that began the answer has none before it, and is asked `chain_ok`.
#[verifier::opaque]
pub open spec fn output_chain_valid_from(
    w: Served,
    l: LinksV,
    valid: ISet<TensorDataV>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
    from: nat,
) -> bool {
    if from == 0 {
        chain_ok(w, l, valid, q, c, outs)
    } else {
        &&& c.len() == outs.len() && (c.len() > 0 ==> c[0] == StepId(w.m[q].first_out))
        &&& forall|i: int|
            0 <= i < c.len() ==> w.m[q].own.contains(#[trigger] c[i]) && valid.contains(outs[i])
                && (from <= i ==> gave(w, l, c[i], outs[i]))
        &&& forall|i: int| 0 < i < c.len() ==> goes_on(w, l, #[trigger] c[i], c[i - 1], outs[i - 1])
        &&& forall|i: int|
            0 < i <= from && i < c.len() ==> token_came_from_host(w, l, #[trigger] c[i])
        &&& put_out_unread(w, l, c, from)
    }
}

/// Step `s` took its token from the host, and not on the GPU from the step before it.
pub open spec fn token_came_from_host(w: Served, l: LinksV, s: StepId) -> bool {
    l.fed && feed_parent(w.r.step_graph, l, s) is None
}

/// By the graph of steps, no output from `from` on was computed from the output of a step before
/// `from`: that one's token came in as the client has it.
#[verifier::opaque]
pub open spec fn put_out_unread(w: Served, l: LinksV, c: Seq<StepId>, from: nat) -> bool {
    forall|p: Seq<ValueId>, m: int, i: int, j: int|
        #![trigger read_path(optimized_graph(w.d), w.r.step_graph, p), p[m], c[i], c[j]]
        read_path(optimized_graph(w.d), w.r.step_graph, p) && 0 <= m < p.len() && 0 <= j < from <= i
            < c.len() && p[0] == (ValueId { step: c[i], node: l.output }) ==> p[m] != (ValueId {
            step: c[j],
            node: l.output,
        })
}

/// Node `n` is of the load stage alone: a weight, or what the load made of one. No step of a
/// request of this rule has a value there: each is of one of the rule's three stages. It speaks of
/// the stages of `l` alone: that no step of another rule of the same server has one is not said
/// here (`links_ok` of that rule says it).
pub open spec fn load_alone(w: Served, l: LinksV, n: GraphNodeId) -> bool {
    let st = optimized_graph(w.d).stages;
    st[l.load_stage].contains(n) && !st[l.input_stage].contains(n) && !st[l.first_stage].contains(n)
        && !st[l.stage].contains(n)
}

/// Step `s` is computed alone and not in a group with others after it: only places of the input
/// are.
pub open spec fn group_of_one(d: StepGraph, s: StepId) -> bool {
    s.0 < d.steps.len() ==> d.steps[s.0 as int].last == s
}

/// **By the graph of steps, each of the steps `c` of request `q` is in a group of its own, and
/// nothing that they read is from outside them**: each value on a path of reads from one of them is
/// of a step of `c`, of the request's input chain, of a step that holds an auxiliary input of the
/// request, of padding, or is a weight or what the load made of one. A rule that tries proposed
/// tokens refuses some of the request's own steps: so in that graph no token of `c` rests on a
/// rejected proposed token, nor on a cell that a rejected step wrote. That a GPU read what the
/// graph names and nothing else is not said here: it needs what is assumed of the devices and the
/// host (`execution_assumptions`). The input chain is said by its place in the graph and not by
/// whose steps they are: with a shared prefix another request's steps are on it, and they took this
/// one's tokens (`leaf_case`).
#[verifier::opaque]
pub open spec fn output_chain_reads_own_only(
    w: Served,
    l: LinksV,
    q: ReqId,
    c: Seq<StepId>,
) -> bool {
    &&& forall|i: int| 0 <= i < c.len() ==> #[trigger] group_of_one(w.r.step_graph, c[i])
    &&& forall|p: Seq<ValueId>, m: int|
        #![trigger read_path(optimized_graph(w.d), w.r.step_graph, p), p[m]]
        read_path(optimized_graph(w.d), w.r.step_graph, p) && c.contains(p[0].step) && 0 <= m
            < p.len() ==> {
            ||| c.contains(p[m].step)
            ||| chain_of(w.r, l, w.m[q]).contains(p[m].step)
            ||| is_pad(optimized_graph(w.d), w.r.step_graph, p[m].step)
            ||| load_alone(w, l, p[m].node)
            ||| aux_input_step(served_step_context(w), l, w.m[q].input, p[m].step)
        }
}

/// Pair `a` comes before pair `b`: by the first number, then by the second.
pub open spec fn comes_before(a: (int, int), b: (int, int)) -> bool {
    a.0 < b.0 || a.0 == b.0 && a.1 < b.1
}

/// Chunk `at.0` of what was emitted has a token `at.1`.
pub open spec fn output_has_token(x: ClientOutput, at: (int, int)) -> bool {
    0 <= at.0 < x.chunks.len() && 0 <= at.1 < TensorDataV::words(x.chunks[at.0].data).len()
}

/// `from` gives for each token that was emitted the output it is from and its place there: it is
/// that token, and a later token is from a later place.
#[verifier::opaque]
pub open spec fn tokens_placed(
    x: ClientOutput,
    outs: Seq<TensorDataV>,
    from: spec_fn((int, int)) -> (int, int),
) -> bool {
    &&& forall|a: (int, int)| #[trigger]
        output_has_token(x, a) ==> 0 <= from(a).0 < outs.len() && 0 <= from(a).1
            < TensorDataV::words(outs[from(a).0]).len() && TensorDataV::words(
            x.chunks[a.0].data,
        )[a.1] == TensorDataV::words(outs[from(a).0])[from(a).1]
    &&& forall|a: (int, int), b: (int, int)| #[trigger]
        output_has_token(x, a) && #[trigger] output_has_token(x, b) && comes_before(a, b)
            ==> comes_before(from(a), from(b))
}

/// **The tokens of a client's output are tokens of `outs`, in order.** A token is one element of an
/// integer value (`TensorDataV::words`), such as a token ID. Each is a token of one of `outs`, in
/// their order and each at most once. So none is invented, none comes twice and none out of order,
/// whatever the rule's cut allows. Tokens of `outs` may be left out: that none is, is for the cut
/// to say, since a rule may send a block early and a later one in its place. Of an output in a
/// format that has no such elements this says nothing worth having; its rule's cut has to.
#[verifier::opaque]
pub open spec fn output_tokens_in_order(x: ClientOutput, outs: Seq<TensorDataV>) -> bool {
    exists|from: spec_fn((int, int)) -> (int, int)| #[trigger] tokens_placed(x, outs, from)
}

/// **A part of an answer that one run of the text gave.** A request that was never set aside has
/// one.
pub ghost struct Segment {
    /// Which run of the text: 0 is the request's own, `k` the `k`-th later one.
    pub run: nat,
    /// The steps of that run, one for each output up to the segment's last. Those of the outputs
    /// that earlier segments gave are among them, in front: they took these tokens in.
    pub steps: Seq<StepId>,
}

/// The number under which run `k` of request `q` stands in the table. `again`: its later runs.
pub open spec fn request_id_of_attempt(q: ReqId, again: Seq<ReqId>, k: nat) -> ReqId {
    if k == 0 {
        q
    } else {
        again[k - 1]
    }
}

/// Run `p` is of the same text as run `q`: both are in the table, with one input and one seed.
pub open spec fn same_text(m: RequestMap, p: ReqId, q: ReqId) -> bool {
    m.contains_key(p) && m.contains_key(q) && m[p].input == m[q].input && m[p].resolved_seed
        == m[q].resolved_seed
}

/// How many outputs were given before segment `k`.
pub open spec fn given_before(segs: Seq<Segment>, k: int) -> nat {
    if k <= 0 {
        0
    } else {
        segs[k - 1].steps.len()
    }
}

/// Segment `k` is right: a chain of its run's own steps on the outputs up to its last, those before
/// it as the client has them, which reads from outside itself only what
/// `output_chain_reads_own_only` lets it.
#[verifier::opaque]
pub open spec fn segment_ok(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    again: Seq<ReqId>,
    segs: Seq<Segment>,
    outs: Seq<TensorDataV>,
    k: int,
) -> bool {
    let (p, c) = (request_id_of_attempt(q, again, segs[k].run), segs[k].steps);
    &&& segs[k].run <= again.len() && c.len() <= outs.len() && same_text(w.m, p, q)
    &&& output_chain_valid_from(
        w,
        rule.links,
        rule.valid,
        p,
        c,
        outs.take(c.len() as int),
        given_before(segs, k),
    ) && output_chain_reads_own_only(w, rule.links, p, c)
}

/// **The outputs `outs` are those of the segments `segs`**, which follow one another without a gap:
/// the first is of the request's own run, each later one of a later run, and it gave at least one
/// output. So there is at most one more than the times that the request was set aside.
#[verifier::opaque]
pub open spec fn segments_ok(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    again: Seq<ReqId>,
    segs: Seq<Segment>,
    outs: Seq<TensorDataV>,
) -> bool {
    &&& segs.len() > 0 && segs[0].run == 0 && segs.last().steps.len() == outs.len()
    &&& forall|k: int|
        0 <= k < segs.len() ==> #[trigger] segment_ok(w, rule, q, again, segs, outs, k)
    &&& forall|k: int|
        0 < k < segs.len() ==> segs[k - 1].run < (#[trigger] segs[k]).run && segs[k - 1].steps.len()
            < segs[k].steps.len()
}

/// **The output `x` of client `q` is valid**: it is the client's own, in order, and cut as the rule
/// says. It says nothing of the values: that a token is numerically right, or was computed on a
/// GPU, is no part of it. A request that got a chunk, or was reported done, is in the table, and
/// its output is tokens of the outputs of its segments, cut as the rule says: of one chain of its
/// own steps, if it was never set aside (`lemma_one_segment`, coral-theorems), and else of one for
/// each run of its text that gave some. By the graph of steps each chain reads nothing but itself,
/// the request's input and auxiliary inputs, padding and what the load made.
#[verifier::opaque]
pub open spec fn client_output_valid(
    w: Served,
    rule: ClaimRule,
    again: Seq<ReqId>,
    q: ReqId,
    x: ClientOutput,
) -> bool {
    x.chunks.len() > 0 || x.done ==> w.m.contains_key(q) && exists|
        segs: Seq<Segment>,
        outs: Seq<TensorDataV>,
    | #[trigger]
        segments_ok(w, rule, q, again, segs, outs) && output_tokens_in_order(x, outs) && (rule.cut)(
            w.m[q].input,
            x,
            outs,
        )
}

// ---------------------------------------------------------------- What clients got
/// Each request of the table is what its client asked, one that the rule it names serves, with the
/// client's seed when it gave one.
#[verifier::opaque]
pub open spec fn table_asked(t: SessionTrace, m: RequestMap) -> bool {
    forall|q: ReqId| #[trigger]
        m.contains_key(q) ==> {
            let k = m[q].input.rule.0 as int;
            &&& entry_asked(t, m, q) && t.opened.rules.contains_key(k)
            &&& (t.opened.rules[k].admits)(m[q].input) && ((t.opened.rules[k].seed)(
                m[q].input,
            ) matches Some(x) ==> m[q].resolved_seed == x)
        }
}

/// Entry `q` of the table is what a client asked, or a later run of what one asked.
#[verifier::opaque]
pub open spec fn entry_asked(t: SessionTrace, m: RequestMap, q: ReqId) -> bool {
    ||| t.asked.contains_key(q) && m[q].input == t.asked[q]
    ||| exists|a: ReqId, k: int| #[trigger]
        later_run(t, a, k, q) && t.asked.contains_key(a) && m[q].input == t.asked[a]
}

/// `q` is the number of the later run `k` of request `a`, the first one 0.
pub open spec fn later_run(t: SessionTrace, a: ReqId, k: int, q: ReqId) -> bool {
    t.again.contains_key(a) && 0 <= k < t.again[a].len() && t.again[a][k] == q
}

/// The later runs of request `q`.
pub open spec fn runs_after(t: SessionTrace, q: ReqId) -> Seq<ReqId> {
    if t.again.contains_key(q) {
        t.again[q]
    } else {
        Seq::empty()
    }
}

/// **A later run is of one request, and no client asked by its number.** So no tokens of one
/// client's request can be emitted to another as those of a later run.
#[verifier::opaque]
pub open spec fn resumption_ids_unique_and_fresh(t: SessionTrace) -> bool {
    &&& forall|a: ReqId, k: int, q: ReqId| #[trigger]
        later_run(t, a, k, q) ==> !t.asked.contains_key(q)
    &&& forall|a: ReqId, k: int, b: ReqId, j: int, q: ReqId| #[trigger]
        later_run(t, a, k, q) && #[trigger] later_run(t, b, j, q) ==> a == b && k == j
}

/// The requests of `m` that name rule `k`.
pub open spec fn of_rule(m: RequestMap, k: int) -> RequestMap {
    m.restrict(m.dom().filter(|q: ReqId| m[q].input.rule.0 as int == k))
}

/// The run up to the last invocation that was read, with its requests.
pub open spec fn read_run(t: SessionTrace, w: Served) -> Served {
    let r = cut(w.r, t.upto);
    Served { r, m: requests_before_step(w.m, r.step_graph.steps.len()), ..w }
}

/// Every word counts as read: the reads are those that the run emitted, and a client has each.
pub open spec fn every_word() -> spec_fn(Tensor) -> bool {
    |x: Tensor| true
}

/// Rule `k` of `rules` may take a token on the device.
pub open spec fn feeds_rule(rules: IMap<int, ClaimRule>, k: int) -> bool {
    rules.contains_key(k) && rules[k].links.feed is Some
}

/// Where the steps of this server take a token: of a rule that takes one on the device, and nowhere
/// if there is none.
pub open spec fn word_place(o: PinnedStartup) -> TokenSources {
    token_place_of(o.d, o.rules)
}

/// The same, of the deployment and the rules alone. Which feeding rule it is read from makes no
/// difference: all have one place. That is no condition on a reader. The server meets it: it is a
/// clause of what is concluded (`one_word_place`, in `release_claim`), and it is the first clause
/// of each sentence about a client that reads the run at this place and may stand alone
/// (`one_client`, `all_clients_on`, `answered_by_any`, `all_answered_by_any`).
#[verifier::opaque]
pub open spec fn token_place_of(d: Deployment, rules: IMap<int, ClaimRule>) -> TokenSources {
    if exists|k: int| #[trigger] feeds_rule(rules, k) {
        word_at(d, rules[choose|k: int| #[trigger] feeds_rule(rules, k)].links, every_word())
    } else {
        TokenSources {
            feeds: Seq::empty(),
            leaf: arbitrary(),
            joins: ISet::empty(),
            keeps: every_word(),
        }
    }
}

/// **All rules of the server that take a token on the device take it at one place, over an edge
/// that no rule uses for anything else, and over that edge goes the token alone**: so one reading
/// of the run serves all of them, and no other read is lost in it.
#[verifier::opaque]
pub open spec fn one_word_place(o: PinnedStartup) -> bool {
    &&& forall|k: int| #[trigger]
        feeds_rule(o.rules, k) ==> word_at(o.d, o.rules[k].links, every_word()) == word_place(o)
    &&& forall|k: int| #[trigger]
        o.rules.contains_key(k) ==> feed_edge_apart(o.rules[k].links, word_place(o))
    &&& feed_edge_carries_token_alone(optimized_graph(o.d), word_place(o))
}

/// **A token that a step took on the device and the same token from its leaf give one value**, by
/// what the server accepts at the nodes where a token goes in (`join_right`).
pub open spec fn fed_tokens_join(o: PinnedStartup) -> bool {
    join_right(o.sem, o.d, word_place(o))
}

/// One request owns step `s` and step `p`, its rule may take a token on the device, and `p` is the
/// step before `s`: on the rule's input edge, and on the edge that its outputs follow one another
/// on.
#[verifier::opaque]
pub open spec fn fed_by_own_step_before(
    rules: IMap<int, ClaimRule>,
    c: Served,
    s: StepId,
    p: StepId,
) -> bool {
    exists|q: ReqId| #[trigger]
        c.m.contains_key(q) && c.m[q].own.contains(s) && c.m[q].own.contains(p) && {
            let l = rules[c.m[q].input.rule.0 as int].links;
            &&& l.feed is Some && follows(c.r.step_graph, s, p, l.input_edge)
            &&& follows(c.r.step_graph, s, p, l.across) || follows(c.r.step_graph, s, p, l.within)
        }
}

/// Of the run `c`, whose steps take a token at `a`: each step that took one on the device took it
/// from the step before it, of its own request. It is asked of each step, whatever rule its request
/// names, since the run as it is read (`seen_read`) drops the edge of each.
#[verifier::opaque]
pub open spec fn tokens_from_own_steps(
    rules: IMap<int, ClaimRule>,
    c: Served,
    a: TokenSources,
) -> bool {
    forall|s: StepId, i: int|
        0 <= i < a.feeds.len() && (#[trigger] fed_by(c.r.step_graph, a, s, i)) is Some
            ==> fed_by_own_step_before(rules, c, s, fed_by(c.r.step_graph, a, s, i)->0.step)
}

/// **A step takes its token on the device only from the step before it, of its own request.** It is
/// said of the run as it was, for the run as it is read no longer names the step that fed.
pub open spec fn fed_by_own_steps(t: SessionTrace, w: Served) -> bool {
    tokens_from_own_steps(t.opened.rules, read_run(t, w), word_place(t.opened))
}

/// **The run that was read, as the claim reads it** (`seen_run`): a step that took its token on the
/// device from the step before it, whose output the host has read, stands there like one that the
/// host gave that very token. A step whose token nobody read keeps its edge.
pub open spec fn seen_read(t: SessionTrace, w: Served) -> Served {
    let c = read_run(t, w);
    Served { r: seen_run(c.r, word_place(t.opened), c.r.emitted), ..c }
}

/// **One valuation explains every value that came back** (`serve_holds`), of the run as the claim
/// reads it: a step that took a token on the device has it in its leaf, if the host has read it
/// (`seen_read`).
pub open spec fn serve_holds_as_read(t: SessionTrace, w: Served) -> bool {
    serve_holds(t.opened.sem, t.opened.d, seen_read(t, w).r)
}

/// The same with the requests of rule `k` alone, which is what
/// `request_dependencies_and_leaves_valid` and the tokens of a client speak of.
pub open spec fn rule_run(t: SessionTrace, w: Served, k: int) -> Served {
    let c = seen_read(t, w);
    Served { m: of_rule(c.m, k), ..c }
}

/// **By the graph of steps no request of rule `k` reads another's values**: each value on a path of
/// reads that starts at one of its steps, emitted or not, is one that `q_value` allows it: its own,
/// one of its input chain (whose first steps another request with the same beginning may share),
/// one of a step that holds an auxiliary input of the request (which another request with the same
/// value may share), padding, or one of the load step. It is said of the graph and of the values
/// that the run took in. That a GPU read what the graph names rests on what is assumed of the
/// devices and the host. Which token a step was fed is said of the steps that a client's tokens
/// come from (`chain_ok`), and of no other: a step that a rule rejects was fed a proposed token.
pub open spec fn reads_own(t: SessionTrace, w: Served, k: int) -> bool {
    let (x, c) = (t.opened.rules[k], rule_run(t, w, k));
    request_dependencies_and_leaves_valid(c, x.links, x.place, x.request)
}

/// **Each request was computed after its whole input**: of each request of rule `k` that has begun,
/// whether anything of it was emitted or not, the input chain has one step for each token of the
/// input, in order. Each computes at the rule's input node, at a stage where an input token is
/// taken in, and is no padding, whose values are zeros; and the leaf it reads there holds the very
/// token of its place. A step that took its token on the device counts once the host has read that
/// token: its leaf holds it then in the run as it is read (`seen_read`), and the step before it, of
/// the same request, gave it (`fed_by_own_steps`). A token that nobody has read is none. The chain
/// ends at the first output step or right before it (`last_input`), where a client's tokens begin
/// (`chain_ok`). The tokens of a cached prefix are counted in: their steps are those of the request
/// that computed them. And the first output step is of the rule's first stage and, unless it takes
/// in the last token itself, takes in none, goes on from no output, and reads of the auxiliary
/// inputs of a request what the last token reads, or none after a prompt without a token. The
/// auxiliary inputs of the request fit its prompt (`aux_inputs_fit`); each token reads the
/// request's own value of each kind where the prompt has one, and none elsewhere
/// (`reads_own_aux_inputs`); and a token is computed together with the tokens of its run, all of
/// them, and with no other (`together_end`), so a token of the text sees no token after it. That
/// the leaf holds the token is a reading of the run. Not said: that a GPU computed these steps, nor
/// that it computed them on that token. The line on values says both, under the assumptions
/// (`run_serves`).
#[verifier::opaque]
pub open spec fn inputs_whole(t: SessionTrace, w: Served, k: int) -> bool {
    let (l, c) = (t.opened.rules[k].links, rule_run(t, w, k));
    forall|q: ReqId| #[trigger] c.m.contains_key(q) ==> input_whole(c, l, c.m[q])
}

/// The same of one request.
#[verifier::opaque]
pub open spec fn input_whole(w: Served, l: LinksV, q: ReqSpec) -> bool {
    let (d, c, f) = (w.r.step_graph, chain_of(w.r, l, q), StepId(q.first_out));
    &&& took_input_tokens(w.r, l, w.sem.codecs, c, input_tokens(q.input)) && aux_input_kinds_apart(
        l,
    ) && aux_inputs_fit(l, q.input)
    &&& forall|i: int|
        0 <= i < c.len() ==> input_token_step(w, l, #[trigger] c[i]) && !is_pad(
            optimized_graph(w.d),
            d,
            c[i],
        )
    &&& forall|i: int|
        0 <= i < c.len() ==> reads_own_aux_inputs(
            served_step_context(w),
            l,
            q.input,
            #[trigger] c[i],
            i,
        ) && ends_with(d, c, i, together_end(l, q.input, i))
    &&& f.0 < d.steps.len() && d.steps[f.0 as int].stage == l.first_stage
    &&& !l.input_first ==> !takes_input_token(w.r, l, f) && parent(d, f, l.across) is None
        && parent(d, f, l.within) is None && if c.len() > 0 {
        keeps_aux_inputs(l, d, f, c.last())
    } else {
        reads_no_aux_input(l, d, f)
    }
}

/// The step of token `i` is computed together with those of the tokens after it up to token `z`,
/// which is one of them, and with none after that.
///
/// The core's clause on an operand that reads a group rests on this, asked with `together_end`: no
/// places of a picture pass for rows of text there (`execution::kernel_contract`,
/// `extended_members_exact`). Whoever changes this changes that one.
pub open spec fn ends_with(d: StepGraph, c: Seq<StepId>, i: int, z: int) -> bool {
    i <= z < c.len() && d.steps[c[i].0 as int].last == c[z]
}

/// Client `q` asked, by a rule that the server has, and its output in the trace is valid by that
/// rule (`client_output_valid`).
pub open spec fn client_output_valid_in_trace(t: SessionTrace, w: Served, q: ReqId) -> bool {
    let k = t.asked[q].rule.0 as int;
    t.asked.contains_key(q) && t.opened.rules.contains_key(k) && client_output_valid(
        rule_run(t, w, k),
        t.opened.rules[k],
        runs_after(t, q),
        q,
        t.client_outputs[q],
    )
}

// ---------------------------------------------------------------- One client
/// **`items` is what the client of `q` may have read**: the first chunks of its output in the
/// trace, in order, none left out; and an end only after all of them, and it says done exactly when
/// the server's note does (`ClientOutput::done`).
#[verifier::opaque]
pub open spec fn client_may_have_read(t: SessionTrace, q: ReqId, items: Seq<ItemV>) -> bool {
    &&& t.client_outputs.contains_key(q)
    &&& forall|i: int|
        0 <= i < items.len() ==> match #[trigger] items[i] {
            ItemV::Chunk(c) => i < t.client_outputs[q].chunks.len() && c
                == t.client_outputs[q].chunks[i],
            ItemV::End { done } => i == t.client_outputs[q].chunks.len() && i == items.len() - 1
                && done == t.client_outputs[q].done,
        }
}

} // verus!
