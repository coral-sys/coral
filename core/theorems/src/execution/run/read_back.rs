//! **A run as the claim reads it, once the host has read words back** (`seen_run`). A step may take
//! the output of the step before it on the GPU. When the host has read that output too, the run is
//! seen as one in which the host put the word into the step's own leaf: the step has no parent on
//! that edge, and its leaf holds the word. A step whose word nobody has read stays as it is.
//!
//! The submodule `run` defines that run, for a reader of the claim. Here is what it keeps of the
//! run as it was, and the claim over it.
//!
//! The claim's definitions (`took_input_tokens`, `request_dependencies_and_leaves_valid`, `clean`)
//! are asked of `seen_run`. A rule without such an edge has `seen_run(r) == r`.
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::env_facts::kept;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::run::{read_of, *}; // `graph` has a `read_of` too
use crate::execution::run::read_back::run::TokenSources;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::model::eval::Sem;
use coral_spec::execution::run::{Emission, Run};
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

pub mod left;
pub mod record;
pub mod round;
pub mod run;
pub mod serve;
pub mod step;
pub mod took;
pub mod two_gpus;
pub mod unit;

verus! {

/// **The tokens that the host has read back**, each with its invocation and the place of its read
/// (`emission_backed`: a host unit of that invocation read these very bytes). A proposed token that
/// was read and judged and went to nobody is such a token too. Nobody can put a token here that was
/// not read, and two reads of one value gave one token.
#[verifier::opaque]
pub open spec fn reads_backed(sem: Sem, d: Deployment, r: Run, rd: Seq<Emission>) -> bool {
    &&& forall|e: int| 0 <= e < rd.len() ==> emission_backed(sem.codecs, d, r, #[trigger] rd[e])
    &&& forall|e: int, f: int|
        0 <= e < rd.len() && 0 <= f < rd.len() && (#[trigger] rd[e]).value == (
        #[trigger] rd[f]).value ==> rd[e].out == rd[f].out
}

/// A run and how it is seen: what `seen_run`, its valuations and the proofs over them take.
pub ghost struct ReadRun {
    /// What the operators and the kernels mean.
    pub sem: Sem,
    /// The deployment.
    pub d: Deployment,
    /// The run as it was.
    pub r: Run,
    /// Where its steps take a word.
    pub a: TokenSources,
    /// The words that the host has read.
    pub rd: Seq<Emission>,
}

/// A read stands behind each word, and no word means no read.
proof fn lemma_word_among(rd: Seq<Emission>, a: TokenSources, id: ValueId, n: nat) -> (k: int)
    requires
        n <= rd.len(),
    ensures
        word_among(rd, a, id, n) is Some ==> read_of(rd, a, id, k) && word_among(rd, a, id, n)
            == Some(rd[k].out),
        word_among(rd, a, id, n) is None ==> forall|x: int|
            0 <= x < n ==> !#[trigger] read_of(rd, a, id, x),
    decreases n,
{
    if n == 0 || read_of(rd, a, id, n - 1) {
        n - 1
    } else {
        lemma_word_among(rd, a, id, (n - 1) as nat)
    }
}

/// A read stands behind each word.
pub proof fn lemma_word_out(rd: Seq<Emission>, a: TokenSources, id: ValueId) -> (k: int)
    requires
        word_out(rd, a, id) is Some,
    ensures
        read_of(rd, a, id, k),
        word_out(rd, a, id) == Some(rd[k].out),
{
    reveal(word_out);
    lemma_word_among(rd, a, id, rd.len())
}

/// Each read that the rule keeps gives a word.
pub proof fn lemma_read_is_out(rd: Seq<Emission>, a: TokenSources, id: ValueId, k: int)
    requires
        read_of(rd, a, id, k),
    ensures
        word_out(rd, a, id) is Some,
{
    reveal(word_out);
    let _ = lemma_word_among(rd, a, id, rd.len());
}

/// **Each step takes a word over one feed at most.** So the seen run may take all feed edges from a
/// step whose word was read: there is no other whose source would be dropped
/// (`lemma_no_feed_dropped`).
#[verifier::opaque]
pub open spec fn one_feed(step_graph: StepGraph, a: TokenSources) -> bool {
    forall|s: StepId, i: int, j: int|
        0 <= i < a.feeds.len() && 0 <= j < a.feeds.len() && #[trigger] fed_by(
            step_graph,
            a,
            s,
            i,
        ) is Some && #[trigger] fed_by(step_graph, a, s, j) is Some ==> i == j
}

/// Each step that takes a word on the GPU has a leaf value too: what the host put there in the
/// word's place. So the seen run has a leaf to hold the word.
#[verifier::opaque]
pub open spec fn leaf_filled(r: Run, a: TokenSources) -> bool {
    forall|s: StepId, i: int|
        0 <= i < a.feeds.len() && #[trigger] fed_by(r.step_graph, a, s, i) is Some
            ==> r.ingress.contains_key(ValueId { step: s, node: a.leaf })
}

/// The word over the first `n` feeds comes over one of them, and no word means that none was read.
proof fn lemma_word_over(r: Run, a: TokenSources, rd: Seq<Emission>, s: StepId, n: nat) -> (i: int)
    requires
        n <= a.feeds.len(),
    ensures
        word_over(r, a, rd, s, n) is Some ==> read_over(r, a, rd, s, i) && word_over(r, a, rd, s, n)
            == word_out(rd, a, fed_by(r.step_graph, a, s, i)->0),
        word_over(r, a, rd, s, n) is None ==> forall|x: int|
            0 <= x < n ==> !#[trigger] read_over(r, a, rd, s, x),
    decreases n,
{
    if n == 0 || read_over(r, a, rd, s, n - 1) {
        n - 1
    } else {
        lemma_word_over(r, a, rd, s, (n - 1) as nat)
    }
}

/// A step that took in a word over some feed has a word.
pub proof fn lemma_over_is_read(r: Run, a: TokenSources, rd: Seq<Emission>, s: StepId, i: int)
    requires
        read_over(r, a, rd, s, i),
    ensures
        word_read(r, a, rd, s) is Some,
{
    reveal(word_read);
    let _ = lemma_word_over(r, a, rd, s, a.feeds.len());
}

/// The leaves of the seen run.
pub proof fn lemma_seen_leaf(r: Run, a: TokenSources, rd: Seq<Emission>, v: ValueId)
    ensures
        seen_run(r, a, rd).ingress.contains_key(v) == r.ingress.contains_key(v),
        r.ingress.contains_key(v) ==> seen_run(r, a, rd).ingress[v] == if v.node == a.leaf
            && word_read(r, a, rd, v.step) is Some {
            word_read(r, a, rd, v.step)->0
        } else {
            r.ingress[v]
        },
{
}

/// **The leaf of a step whose word was read holds that word**, and the step has no feed edge: it
/// stands there like one that the host fed.
pub proof fn lemma_seen_word(r: Run, a: TokenSources, rd: Seq<Emission>, s: StepId)
    requires
        leaf_filled(r, a),
        word_read(r, a, rd, s) is Some,
    ensures
        seen_run(r, a, rd).ingress.contains_key(ValueId { step: s, node: a.leaf }),
        seen_run(r, a, rd).ingress[(ValueId { step: s, node: a.leaf })] == word_read(
            r,
            a,
            rd,
            s,
        )->0,
        forall|i: int|
            0 <= i < a.feeds.len() ==> #[trigger] fed_by(
                seen_run(r, a, rd).step_graph,
                a,
                s,
                i,
            ) is None,
{
    reveal(is_feed);
    let x = lemma_word_feed(r, a, rd, s);
    reveal(leaf_filled);
    lemma_seen_leaf(r, a, rd, ValueId { step: s, node: a.leaf });
    lemma_seen_rest(r, a, rd);
    assert forall|i: int| 0 <= i < a.feeds.len() implies #[trigger] fed_by(
        seen_run(r, a, rd).step_graph,
        a,
        s,
        i,
    ) is None by {
        assert(is_feed(a, a.feeds[i].edge));
        lemma_seen_parent(r, a, rd, s, a.feeds[i].edge);
    }
}

/// A step takes a word that was read: its word is that one.
pub proof fn lemma_fed_word(r: Run, a: TokenSources, rd: Seq<Emission>, s: StepId, i: int)
    requires
        one_feed(r.step_graph, a),
        0 <= i < a.feeds.len(),
        fed_by(r.step_graph, a, s, i) matches Some(id) && word_out(rd, a, id) is Some,
    ensures
        word_read(r, a, rd, s) == word_out(rd, a, fed_by(r.step_graph, a, s, i)->0),
{
    assert(read_over(r, a, rd, s, i));
    lemma_over_is_read(r, a, rd, s, i);
    lemma_no_feed_dropped(r, a, rd, s, i);
}

/// **No source is dropped**: each word that a step took in was read, if the seen run takes its feed
/// edges.
pub proof fn lemma_no_feed_dropped(r: Run, a: TokenSources, rd: Seq<Emission>, s: StepId, i: int)
    requires
        one_feed(r.step_graph, a),
        word_read(r, a, rd, s) is Some,
        0 <= i < a.feeds.len(),
        fed_by(r.step_graph, a, s, i) is Some,
    ensures
        word_read(r, a, rd, s) == word_out(rd, a, fed_by(r.step_graph, a, s, i)->0),
{
    let x = lemma_word_feed(r, a, rd, s);
    reveal(one_feed);
}

/// What the seen run shares with the run.
pub proof fn lemma_seen_rest(r: Run, a: TokenSources, rd: Seq<Emission>)
    ensures
        seen_run(r, a, rd).step_graph == seen_step_graph(r, a, rd),
        seen_run(r, a, rd) == (Run {
            step_graph: seen_run(r, a, rd).step_graph,
            ingress: seen_run(r, a, rd).ingress,
            ..r
        }),
        seen_step_graph(r, a, rd).steps.len() == r.step_graph.steps.len(),
        forall|i: int|
            0 <= i < r.step_graph.steps.len() ==> (#[trigger] seen_step_graph(
                r,
                a,
                rd,
            ).steps[i]).stage == r.step_graph.steps[i].stage,
{
}

/// **A word that the rule refuses stays behind its edge**: if it keeps no read of the values that
/// the step takes in, the step is seen as it is.
pub proof fn lemma_unkept_stays(r: Run, a: TokenSources, rd: Seq<Emission>, s: StepId)
    requires
        forall|i: int, k: int|
            0 <= i < a.feeds.len() && 0 <= k < rd.len() && #[trigger] fed_by(r.step_graph, a, s, i)
                == Some((#[trigger] rd[k]).value) ==> !(a.keeps)(rd[k].out),
    ensures
        word_read(r, a, rd, s) is None,
{
    if word_read(r, a, rd, s) is Some {
        let i = lemma_word_feed(r, a, rd, s);
        let k = lemma_word_out(rd, a, fed_by(r.step_graph, a, s, i)->0);
        assert(rd[k].value == fed_by(r.step_graph, a, s, i)->0);
    }
}

/// The feed over which a read word came, and the word.
pub proof fn lemma_word_feed(r: Run, a: TokenSources, rd: Seq<Emission>, s: StepId) -> (i: int)
    requires
        word_read(r, a, rd, s) is Some,
    ensures
        read_over(r, a, rd, s, i),
        word_read(r, a, rd, s) == word_out(rd, a, fed_by(r.step_graph, a, s, i)->0),
{
    reveal(word_read);
    lemma_word_over(r, a, rd, s, a.feeds.len())
}

/// **The host's run of the same invocations**: `h` differs from `r` in what fed the steps, and in
/// that alone. No step of `h` has a feed edge, and each step whose word was read has that word in
/// its leaf.
#[verifier::opaque]
pub open spec fn fed_by_host(r: Run, h: Run, a: TokenSources, rd: Seq<Emission>) -> bool {
    &&& h == (Run { step_graph: h.step_graph, ingress: h.ingress, ..r })
    &&& h.step_graph.steps.len() == r.step_graph.steps.len() && h.step_graph.group
        == r.step_graph.group
    &&& h.ingress.dom() == r.ingress.dom()
    &&& forall|i: int|
        0 <= i < r.step_graph.steps.len() ==> #[trigger] h.step_graph.steps[i] == (Step {
            parents: r.step_graph.steps[i].parents.remove_keys(
                ISet::new(|e: EdgeId| is_feed(a, e)),
            ),
            ..r.step_graph.steps[i]
        })
    &&& forall|v: ValueId| #[trigger]
        r.ingress.contains_key(v) ==> h.ingress[v] == if v.node == a.leaf && word_read(
            r,
            a,
            rd,
            v.step,
        ) is Some {
            word_read(r, a, rd, v.step)->0
        } else {
            r.ingress[v]
        }
}

/// Every step that takes a word on the GPU, its word was read.
#[verifier::opaque]
pub open spec fn all_read(r: Run, a: TokenSources, rd: Seq<Emission>) -> bool {
    forall|s: StepId, i: int|
        0 <= i < a.feeds.len() && #[trigger] fed_by(r.step_graph, a, s, i) is Some ==> word_read(
            r,
            a,
            rd,
            s,
        ) is Some
}

/// **A round that the GPU fed, once it was read, is the round that the host fed.** So what is asked
/// of a run (`clean`, `took_input_tokens`, `committed_fed_ok`) is asked of the same run either way,
/// for one token a step and for proposed tokens alike.
pub proof fn lemma_seen_is_the_hosts(r: Run, h: Run, a: TokenSources, rd: Seq<Emission>)
    requires
        fed_by_host(r, h, a, rd),
        all_read(r, a, rd),
        forall|i: int, e: EdgeId|
            0 <= i < r.step_graph.steps.len()
                && #[trigger] r.step_graph.steps[i].parents.contains_key(e)
                ==> r.step_graph.steps[i].parents[e].0 < i,
    ensures
        seen_run(r, a, rd) == h,
{
    reveal(is_feed);
    reveal(fed_by_host);
    reveal(all_read);
    let z = seen_run(r, a, rd);
    assert forall|i: int| 0 <= i < r.step_graph.steps.len() implies #[trigger] z.step_graph.steps[i]
        == h.step_graph.steps[i] by {
        let s = StepId(i as nat);
        if word_read(r, a, rd, s) is None {
            assert forall|e: EdgeId| #[trigger]
                r.step_graph.steps[i].parents.contains_key(e) implies !is_feed(a, e) by {
                if is_feed(a, e) {
                    let x = choose|x: int|
                        0 <= x < a.feeds.len() && #[trigger] a.feeds[x].edge == e;
                    assert(fed_by(r.step_graph, a, s, x) is Some);
                }
            }
            assert(h.step_graph.steps[i].parents =~= r.step_graph.steps[i].parents);
        }
    }
    assert(z.step_graph.steps =~= h.step_graph.steps);
    assert(z.ingress =~= h.ingress);
}

/// **Without a feed edge the run is seen as it is.** So it is for a rule that has no feeds at all.
pub proof fn lemma_seen_unfed(r: Run, a: TokenSources, rd: Seq<Emission>)
    requires
        forall|s: StepId, i: int|
            0 <= i < a.feeds.len() ==> #[trigger] fed_by(r.step_graph, a, s, i) is None,
    ensures
        seen_run(r, a, rd) == r,
{
    assert forall|s: StepId| #[trigger] word_read(r, a, rd, s) is None by {
        if word_read(r, a, rd, s) is Some {
            let i = lemma_word_feed(r, a, rd, s);
            assert(fed_by(r.step_graph, a, s, i) is None);
        }
    }
    assert(seen_step_graph(r, a, rd).steps =~= r.step_graph.steps) by {
        assert forall|i: int| 0 <= i < r.step_graph.steps.len() implies #[trigger] seen_step_graph(
            r,
            a,
            rd,
        ).steps[i] == r.step_graph.steps[i] by {
            assert(word_read(r, a, rd, StepId(i as nat)) is None);
        }
    }
    assert(seen_run(r, a, rd).ingress =~= r.ingress);
}

/// The parents in the seen run: the feed edges are gone where the word was read, and nothing else
/// changes.
pub proof fn lemma_seen_parent(r: Run, a: TokenSources, rd: Seq<Emission>, s: StepId, e: EdgeId)
    ensures
        parent(seen_step_graph(r, a, rd), s, e) == if is_feed(a, e) && word_read(
            r,
            a,
            rd,
            s,
        ) is Some {
            None
        } else {
            parent(r.step_graph, s, e)
        },
{
    reveal(is_feed);
}

// ---------------------------------------------------------------- What the serving claim asks for
/// The join's inputs when only the leaf has a value, `y`.
// verus-lint: allow(no-new-open-spec-theorems): one sequence of inputs, written out
pub open spec fn from_leaf(a: TokenSources, y: Tensor) -> Seq<Seq<Tensor>> {
    Seq::new(
        (a.feeds.len() + 1) as nat,
        |n: int|
            if n == 0 {
                seq![y]
            } else {
                Seq::<Tensor>::empty()
            },
    )
}

/// The join's inputs when the leaf has `x` and feed `i` has `y`.
// verus-lint: allow(no-new-open-spec-theorems): one sequence of inputs, written out
pub open spec fn from_feed(a: TokenSources, x: Tensor, i: int, y: Tensor) -> Seq<Seq<Tensor>> {
    Seq::new(
        (a.feeds.len() + 1) as nat,
        |n: int|
            if n == 0 {
                seq![x]
            } else if n == i + 1 {
                seq![y]
            } else {
                Seq::<Tensor>::empty()
            },
    )
}

/// **A word from any feed and the same word from the leaf give one value.**
#[verifier::opaque]
pub open spec fn join_right(sem: Sem, d: Deployment, a: TokenSources) -> bool {
    forall|join: GraphNodeId, x: Tensor, i: int, y: Tensor, v: Tensor|
        a.joins.contains(join) && 0 <= i < a.feeds.len() && #[trigger] (sem.policy.rel)(
            optimized_graph(d).nodes[join].op,
            from_feed(a, x, i, y),
            v,
        ) ==> (sem.policy.rel)(optimized_graph(d).nodes[join].op, from_leaf(a, y), v)
}

/// Node `n` is the output of a feed.
#[verifier::opaque]
pub open spec fn is_source(a: TokenSources, n: GraphNodeId) -> bool {
    exists|i: int| 0 <= i < a.feeds.len() && #[trigger] a.feeds[i].output == n
}

/// What copy `join` of the join reads: the leaf at its own step (over any edge), and each feed's
/// output one step back.
#[verifier::opaque]
pub open spec fn join_reads(g: OperatorGraph, a: TokenSources, join: GraphNodeId) -> bool {
    &&& g.nodes.contains_key(join) && g.nodes[join].inputs.len() == a.feeds.len() + 1
    &&& g.nodes[join].inputs[0].source == a.leaf && g.nodes[join].inputs[0].window.lo == 0
        && g.nodes[join].inputs[0].window.hi == Some(1nat)
        && g.nodes[join].inputs[0].window.pick is Each
    &&& forall|i: int|
        #![trigger a.feeds[i]]
        0 <= i < a.feeds.len() ==> g.nodes[join].inputs[i + 1] == (Input {
            source: a.feeds[i].output,
            window: DepWindow { edge: a.feeds[i].edge, lo: 1, hi: Some(2), pick: Pick::Each },
        })
}

/// **Where the words go in the graph.** Each copy of the join takes the leaf at its own step and
/// each feed's output one step back (`join_reads`). Nothing else looks back over a feed edge or
/// takes a group along one, nothing else reads the leaf, and the leaf is no output. The leaf is as
/// long as each output, and an output is no weight. The leaf is a client's input, and no two feeds
/// have one edge.
#[verifier::opaque]
pub open spec fn join_placed(d: Deployment, a: TokenSources) -> bool {
    let g = optimized_graph(d);
    &&& !a.joins.contains(a.leaf) && forall|join: GraphNodeId| #[trigger]
        a.joins.contains(join) ==> join_reads(g, a, join)
    &&& forall|i: int|
        #![trigger a.feeds[i]]
        0 <= i < a.feeds.len() ==> {
            &&& a.feeds[i].output != a.leaf && !a.joins.contains(a.feeds[i].output)
            &&& kind_of(g, g.nodes[a.feeds[i].output].op) != Some(OpKind::Weight)
            &&& forall|s: StepId, p: StepId| #[trigger]
                (g.lens)(ValueId { step: s, node: a.leaf }) == #[trigger] (g.lens)(
                    ValueId { step: p, node: a.feeds[i].output },
                )
        }
    &&& forall|i: int, j: int|
        0 <= i < a.feeds.len() && 0 <= j < a.feeds.len() && (#[trigger] a.feeds[i]).edge == (
        #[trigger] a.feeds[j]).edge ==> i == j
    &&& g.nodes.contains_key(a.leaf) && g.kinds.contains_key(g.nodes[a.leaf].op)
        && g.kinds[g.nodes[a.leaf].op] is ClientInput
    &&& forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() && !a.joins.contains(n)
            ==> g.nodes[n].inputs[i].source != a.leaf && (is_feed(
            a,
            g.nodes[n].inputs[i].window.edge,
        ) ==> !looks_back(g.nodes[n].inputs[i]))
    &&& forall|g0: StageId, i: int|
        g.outputs.contains_key(g0) && 0 <= i < g.outputs[g0].len() ==> #[trigger] g.outputs[g0][i]
            != a.leaf
}

/// The unit bound by `b` computes copy `join` of the join.
// verus-lint: allow(no-new-open-spec-theorems): two memberships
pub open spec fn joins_as(b: Binding, a: TokenSources, join: GraphNodeId) -> bool {
    a.joins.contains(join) && b.body_nodes.contains(join)
}

/// The unit bound by `b` computes a copy of the join.
#[verifier::opaque]
pub open spec fn has_join(b: Binding, a: TokenSources) -> bool {
    exists|join: GraphNodeId| #[trigger] joins_as(b, a, join)
}

/// **Where the word goes in the plans.** A unit that computes a copy of the join computes nothing
/// else, so one copy at most, reads the leaf and the outputs of the feeds alone and stores that
/// copy alone. Any other unit that names the leaf only copies: it computes nothing.
#[verifier::opaque]
pub open spec fn join_apart(d: Deployment, a: TokenSources) -> bool {
    &&& forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && has_join(
            (#[trigger] d.plans[q].units[u]).binding,
            a,
        ) ==> d.plans[q].units[u].binding.body_nodes.len() == 1
    &&& forall|q: int, u: int, p: int|
        #![trigger d.plans[q].units[u].binding.inputs[p]]
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= p
            < d.plans[q].units[u].binding.inputs.len() ==> {
            let b = d.plans[q].units[u].binding;
            &&& has_join(b, a) ==> b.inputs[p].node == a.leaf || is_source(a, b.inputs[p].node)
            &&& !has_join(b, a) && b.inputs[p].node == a.leaf ==> b.body_nodes.len() == 0
        }
    &&& forall|q: int, u: int, o: int|
        #![trigger d.plans[q].units[u].binding.outputs[o]]
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= o
            < d.plans[q].units[u].binding.outputs.len() && has_join(d.plans[q].units[u].binding, a)
            ==> joins_as(
            d.plans[q].units[u].binding,
            a,
            d.plans[q].units[u].binding.outputs[o].node,
        )
}

/// What the host has read, as a valuation: the words, and of every other value nothing (`Fault`
/// says nothing about memory).
// verus-lint: allow(no-new-open-spec-theorems): one map, read where a port is stored
pub open spec fn read_words(rd: Seq<Emission>, a: TokenSources) -> Env {
    IMap::new(
        |id: ValueId| true,
        |id: ValueId|
            match word_out(rd, a, id) {
                Some(t) => Outcome::Ok(t),
                None => Outcome::Fault,
            },
    )
}

/// **The bytes that a join takes over the edge are the bytes that the host read**, whether the
/// value behind them is right, a miss or a fault: at the entry of each unit that computes a copy of
/// the join, each port that names a feed's output holds the read words. `theorem_joins_took` gives
/// it: a unit that computes a fed output leaves one word for it (`sources_left`), each copy of the
/// word is exact (`meets_frame`), nothing writes in between (`reaching_values_ok`), and the host
/// read that word (`reads_backed`).
#[verifier::opaque]
pub open spec fn joins_took_words(
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
) -> bool {
    forall|k: int, u: int, p: int|
        #![trigger plan_unit(d, r.invocations[k].plan, u).binding.inputs[p]]
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && 0 <= p
            < contract_of(d, r.invocations[k].plan, u).inputs.len() && has_join(
            plan_unit(d, r.invocations[k].plan, u).binding,
            a,
        ) && is_source(a, plan_unit(d, r.invocations[k].plan, u).binding.inputs[p].node)
            ==> port_stored(
            sem.codecs,
            entry(r.invocations[k].units[u]),
            r.invocations[k].units[u].args,
            r.invocations[k].names,
            contract_of(d, r.invocations[k].plan, u).inputs[p],
            plan_unit(d, r.invocations[k].plan, u).binding.inputs[p],
            read_words(rd, a),
        )
}

/// The join of step `s` is a fault only if its own item is: its word was read.
// verus-lint: allow(no-new-open-spec-theorems): a name for one case, which a planted fault changes
pub open spec fn own_faults(r: Run, a: TokenSources, rd: Seq<Emission>, s: StepId) -> bool {
    word_read(r, a, rd, s) is Some
}

/// The valuation after one unit over the seen run: `extend`, but the join of a step whose word was
/// read is a fault only if its own item is. `extend` asks for faults by the names in memory, and
/// memory still names the output that the word came from, though the seen run has no such input.
pub closed spec fn seen_extend(sn: ReadRun, st: PlanInvocation, u: int, env0: Env) -> Env {
    let (k, un, ev) = (contract_of(sn.d, st.plan, u), plan_unit(sn.d, st.plan, u), st.units[u]);
    let plain = extend(evaluation_context_of(sn.sem, sn.d, sn.r), un, k, ev, st.names, env0);
    IMap::new(
        |id: ValueId| plain.contains_key(id),
        |id: ValueId|
            if defines(k, un.binding, ev, st.names, id) && sn.a.joins.contains(id.node)
                && own_faults(sn.r, sn.a, sn.rd, id.step) {
                let ib = item_and_body_index_of(k, un.binding, ev, st.names, id);
                if item_tainted(sn.sem, k, ev, ib.0) {
                    Outcome::Fault
                } else {
                    Outcome::Ok(ev.body_values[ib])
                }
            } else {
                plain[id]
            },
    )
}

/// The valuation after the first `n` units of an invocation over the seen run.
// verus-lint: allow(no-new-open-spec-theorems): a fold over the units, unfolded one unit at a time
pub open spec fn seen_fold(sn: ReadRun, st: PlanInvocation, env0: Env, n: nat) -> Env
    decreases n,
{
    if n == 0 {
        env0
    } else {
        seen_extend(sn, st, n - 1, seen_fold(sn, st, env0, (n - 1) as nat))
    }
}

/// The valuation after `k` invocations over the seen run.
// verus-lint: allow(no-new-open-spec-theorems): a fold over the invocations, unfolded one invocation at a time
pub open spec fn seen_env(
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    k: nat,
) -> Env
    decreases k,
{
    if k == 0 {
        leaf_env(d, seen_run(r, a, rd))
    } else {
        seen_fold(
            ReadRun { sem, d, r, a, rd },
            r.invocations[k - 1],
            seen_env(sem, d, r, a, rd, (k - 1) as nat),
            r.invocations[k - 1].units.len(),
        )
    }
}

/// `env` with the leaves as memory holds them: what the host put there, not the word. Every fact
/// about memory is said of this valuation.
// verus-lint: allow(no-new-open-spec-theorems): one map, whose two cases each proof reads
pub open spec fn as_held(d: Deployment, r: Run, a: TokenSources, env: Env) -> Env {
    IMap::new(
        |id: ValueId| env.contains_key(id),
        |id: ValueId|
            if id.node == a.leaf && leaf_env(d, r).contains_key(id) {
                leaf_env(d, r)[id]
            } else {
                env[id]
            },
    )
}

/// **The serving claim over the run as it is seen**: `serve_holds`, the claim of every run, asked
/// of the seen run, with every token that the host read as what it gave: the tokens that went to
/// clients, and each proposed token that was judged and went to nobody. Its taint is that of the
/// run as it was, since the invocations are (`run_taint` reads them alone). It is for a run with
/// `one_feed`, and for the list of all tokens that the session read (`reads_backed`). A shorter
/// list keeps more edges and says less: a token that went to a client and is not in `rd` is outside
/// this claim, so who states it has to put every token of `r.emitted` in.
// verus-lint: allow(no-new-open-spec-theorems): serve_holds of the seen run, one call
pub open spec fn serve_holds_seen(
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
) -> bool {
    coral_spec::execution::run::emissions_explained::serve_holds::serve_holds(
        sem,
        d,
        Run { emitted: rd, ..seen_run(r, a, rd) },
    )
}

/// Without a feed edge it is the run's own claim, word for word.
pub proof fn lemma_serve_holds_unfed(sem: Sem, d: Deployment, r: Run, a: TokenSources)
    requires
        forall|s: StepId, i: int|
            0 <= i < a.feeds.len() ==> #[trigger] fed_by(r.step_graph, a, s, i) is None,
    ensures
        serve_holds_seen(sem, d, r, a, r.emitted)
            == coral_spec::execution::run::emissions_explained::serve_holds::serve_holds(sem, d, r),
{
    lemma_seen_unfed(r, a, r.emitted);
    assert(Run { emitted: r.emitted, ..seen_run(r, a, r.emitted) } == r);
}

/// `serve_inv` over the seen run: its clauses but `run_invocation_matches_env`, over `seen_env`,
/// with the taint of the run as it was (`run_taint`). What the exits hold in memory is said of the
/// leaves as memory holds them (`as_held`).
#[verifier::opaque]
pub open spec fn seen_inv(
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    k: nat,
) -> bool {
    let env = seen_env(sem, d, r, a, rd, k);
    &&& explains(evaluation_context_of(sem, d, seen_run(r, a, rd)), run_taint(sem, d, r), env)
    &&& kept(leaf_env(d, seen_run(r, a, rd)), env)
    &&& forall|id: ValueId| #[trigger]
        env.contains_key(id) ==> leaf_env(d, r).contains_key(id) || exists|j: int|
            0 <= j < k && #[trigger] in_invocation(r, j, id.step)
    &&& forall|j: int, y: int|
        #![trigger exit_of(d, r, j)[y]]
        0 <= j < k && 0 <= y < exit_of(d, r, j).len() ==> holds(
            sem.codecs,
            invocation_exit(r.invocations[j]),
            r.invocations[j].args,
            r.invocations[j].names,
            exit_of(d, r, j)[y],
            as_held(d, r, a, env),
        )
    &&& forall|j: int, u: int, id: ValueId|
        0 <= j < k && 0 <= u < r.invocations[j].units.len() && #[trigger] defines(
            contract_of(d, r.invocations[j].plan, u),
            plan_unit(d, r.invocations[j].plan, u).binding,
            r.invocations[j].units[u],
            r.invocations[j].names,
            id,
        ) ==> env.contains_key(id)
}

/// What the step over the seen run (`step.rs`) and the serving claim ask.
// verus-lint: allow(no-new-open-spec-theorems): the premise list, which the next files take apart
pub open spec fn seen_asks(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
) -> bool {
    &&& seal_data(d, pe) && policy_env_ok(pe) && env_matches(pe, sem) && reachable(sem, d, r)
    &&& join_right(sem, d, a) && join_placed(d, a) && join_apart(d, a) && one_feed(r.step_graph, a)
        && leaf_filled(r, a) && reads_backed(sem, d, r, rd) && joins_took_words(sem, d, r, a, rd)
}

} // verus!
