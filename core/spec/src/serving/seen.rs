//! **A run as the claim reads it, once the host has read words back**: its definitions, whole.
//!
//! A step may take the output of the step before it on the GPU (`WordFeed`). When the host has read
//! that output too (`word_out`), the run is seen as one in which the host put the word into the
//! step's own leaf: the step has no parent on that edge, and its leaf holds the word (`seen_run`).
//! A step whose word nobody has read stays as it is.
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::model::eval::Sem;
use crate::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use crate::model::graph::*;
use crate::model::graph::{EdgeId, GraphNodeId};
#[cfg(verus_keep_ghost)]
use crate::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use crate::serving::links::{reads_feed, LinksV};
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
use vstd::prelude::*;

pub mod joins;
pub mod promised;

verus! {

/// One way for a token to reach a step on the GPU: over `edge` from node `output` of the step
/// before. A rule that takes proposed tokens has several: the token that the step before gave, and
/// each one that its proposing heads gave.
pub ghost struct WordFeed {
    /// The feed edge.
    pub edge: EdgeId,
    /// The node whose value is fed.
    pub output: GraphNodeId,
}

/// Where the steps of a rule take a word: over one of the `feeds`, or from their own leaf `leaf`. A
/// join picks. On several GPUs each has a copy of the join, and all copies read the one leaf and
/// the one output of each feed. All of it is the deployment's.
pub ghost struct TokenSources {
    /// The feeds, in the order of the join's inputs.
    pub feeds: Seq<WordFeed>,
    /// The input leaf.
    pub leaf: GraphNodeId,
    /// The nodes that take one of them: the join, and its copy on each other GPU.
    pub joins: ISet<GraphNodeId>,
    /// The words that the rule keeps.
    pub keeps: spec_fn(Tensor) -> bool,
}

/// Node `n` takes a word in over the feed edge of a rule with links `l`.
#[verifier::opaque]
pub open spec fn takes_feed(g: OperatorGraph, l: LinksV, n: GraphNodeId) -> bool {
    g.nodes.contains_key(n) && exists|i: int|
        0 <= i < g.nodes[n].inputs.len() && reads_feed(#[trigger] g.nodes[n].inputs[i], l)
}

/// Where a rule with links `l`, which keeps the words `keeps`, takes a word: its joins are the
/// nodes that take one in over the feed edge, on whatever GPU. A rule without a feed edge has no
/// feed and no join, and its run is seen as it is (`lemma_seen_unfed`).
pub open spec fn word_at(d: Deployment, l: LinksV, keeps: spec_fn(Tensor) -> bool) -> TokenSources {
    let feeds = match l.feed {
        Some(f) => seq![WordFeed { edge: f.edge, output: f.from }],
        None => Seq::empty(),
    };
    TokenSources {
        feeds,
        leaf: l.input_node,
        joins: ISet::new(|n: GraphNodeId| takes_feed(optimized_graph(d), l, n)),
        keeps,
    }
}

/// Read `k` is the value `id`, and the rule keeps it. A word that the rule does not keep was not
/// read in this sense: the edge that takes it stays, and all that rests on it stays behind it.
pub open spec fn read_of(rd: Seq<Emission>, a: TokenSources, id: ValueId, k: int) -> bool {
    0 <= k < rd.len() && rd[k].value == id && (a.keeps)(rd[k].out)
}

/// The word that is value `id`, by the last of the first `n` reads that gave it.
pub open spec fn word_among(rd: Seq<Emission>, a: TokenSources, id: ValueId, n: nat) -> Option<
    Tensor,
>
    decreases n,
{
    if n == 0 {
        None
    } else if read_of(rd, a, id, n - 1) {
        Some(rd[n - 1].out)
    } else {
        word_among(rd, a, id, (n - 1) as nat)
    }
}

/// The word that is value `id`, if the host has read it. Two reads of one value gave one word
/// (`reads_backed`), so it does not matter which one is named.
#[verifier::opaque]
pub open spec fn word_out(rd: Seq<Emission>, a: TokenSources, id: ValueId) -> Option<Tensor> {
    word_among(rd, a, id, rd.len())
}

/// What step `s` takes in over feed `i`.
pub open spec fn fed_by(step_graph: StepGraph, a: TokenSources, s: StepId, i: int) -> Option<
    ValueId,
> {
    match parent(step_graph, s, a.feeds[i].edge) {
        Some(p) => Some(ValueId { step: p, node: a.feeds[i].output }),
        None => None,
    }
}

/// The feed over which step `s` took a word that the host has read.
pub open spec fn read_over(r: Run, a: TokenSources, rd: Seq<Emission>, s: StepId, i: int) -> bool {
    0 <= i < a.feeds.len() && (fed_by(r.step_graph, a, s, i) matches Some(id) && word_out(
        rd,
        a,
        id,
    ) is Some)
}

/// The word that step `s` took in over one of the first `n` feeds, if the host has read it.
pub open spec fn word_over(r: Run, a: TokenSources, rd: Seq<Emission>, s: StepId, n: nat) -> Option<
    Tensor,
>
    decreases n,
{
    if n == 0 {
        None
    } else if read_over(r, a, rd, s, n - 1) {
        word_out(rd, a, fed_by(r.step_graph, a, s, n - 1)->0)
    } else {
        word_over(r, a, rd, s, (n - 1) as nat)
    }
}

/// The word that step `s` took in on the GPU, if the host has read it. A step takes a word over one
/// feed at most (`one_feed`).
#[verifier::opaque]
pub open spec fn word_read(r: Run, a: TokenSources, rd: Seq<Emission>, s: StepId) -> Option<
    Tensor,
> {
    word_over(r, a, rd, s, a.feeds.len())
}

/// `e` is a feed edge.
#[verifier::opaque]
pub open spec fn is_feed(a: TokenSources, e: EdgeId) -> bool {
    exists|i: int| 0 <= i < a.feeds.len() && #[trigger] a.feeds[i].edge == e
}

/// Step `i` of the run without its feed edges, if its word was read.
pub open spec fn step_seen(r: Run, a: TokenSources, rd: Seq<Emission>, i: int) -> Step {
    if word_read(r, a, rd, StepId(i as nat)) is Some {
        Step {
            parents: r.step_graph.steps[i].parents.remove_keys(
                ISet::new(|e: EdgeId| is_feed(a, e)),
            ),
            ..r.step_graph.steps[i]
        }
    } else {
        r.step_graph.steps[i]
    }
}

/// What leaf `v` of the run holds: the word that was read, in the leaf of a step that took one;
/// else what the host put there.
pub open spec fn leaf_seen(r: Run, a: TokenSources, rd: Seq<Emission>, v: ValueId) -> Tensor {
    if v.node == a.leaf && word_read(r, a, rd, v.step) is Some {
        word_read(r, a, rd, v.step)->0
    } else {
        r.ingress[v]
    }
}

/// The step graph without the feed edges of the steps whose word was read.
pub open spec fn seen_step_graph(r: Run, a: TokenSources, rd: Seq<Emission>) -> StepGraph {
    StepGraph {
        steps: Seq::new(r.step_graph.steps.len(), |i: int| step_seen(r, a, rd, i)),
        group: r.step_graph.group,
    }
}

/// **The run as the claim reads it**: a step whose word was read has no feed edge, and its leaf
/// holds the word.
///
/// The run's graph names the TRUE parent of a step: the step whose cells it really read, kept or
/// not, though nobody may have known it when the step was submitted. A rejected proposed token
/// stays in the run as a step that nobody goes on from, with the token that it really took; that no
/// step that counts reads it is not said here.
pub open spec fn seen_run(r: Run, a: TokenSources, rd: Seq<Emission>) -> Run {
    Run {
        step_graph: seen_step_graph(r, a, rd),
        ingress: IMap::new(
            |v: ValueId| r.ingress.contains_key(v),
            |v: ValueId| leaf_seen(r, a, rd, v),
        ),
        ..r
    }
}

// ---------------------------------------------------------------- What goes over a feed edge
/// The feed edge is none of the rule's other edges, nor that of an auxiliary input.
#[verifier::opaque]
pub open spec fn feed_edge_apart(l: LinksV, a: TokenSources) -> bool {
    &&& !is_feed(a, l.across) && !is_feed(a, l.within)
    &&& !is_feed(a, l.input_edge) && !is_feed(a, l.load_edge)
    &&& forall|k: int| 0 <= k < l.kept.len() ==> !is_feed(a, #[trigger] l.kept[k])
    &&& forall|k: int|
        0 <= k < l.aux_input_kinds.len() ==> !is_feed(a, (#[trigger] l.aux_input_kinds[k]).edge)
}

/// Input `inp` reads the output of feed `i`, one step back.
pub open spec fn reads_token_of(inp: Input, a: TokenSources, i: int) -> bool {
    &&& 0 <= i < a.feeds.len() && inp.source == a.feeds[i].output
    &&& inp.window == DepWindow { edge: a.feeds[i].edge, lo: 1, hi: Some(2), pick: Pick::Each }
}

/// **Over a feed edge goes the token and nothing else**: whatever node of the graph looks back over
/// one reads that feed's output, one step back. So the run as it is read, which drops the edge,
/// hides no other read.
#[verifier::opaque]
pub open spec fn feed_edge_carries_token_alone(g: OperatorGraph, a: TokenSources) -> bool {
    forall|n: GraphNodeId, j: int|
        #![trigger g.nodes[n].inputs[j]]
        g.nodes.contains_key(n) && 0 <= j < g.nodes[n].inputs.len() && looks_back(
            g.nodes[n].inputs[j],
        ) && is_feed(a, g.nodes[n].inputs[j].window.edge) ==> exists|i: int| #[trigger]
            reads_token_of(g.nodes[n].inputs[j], a, i)
}

// ---------------------------------------------------------------- What a join gives
/// The join's inputs when only the leaf has a value, `y`.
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

} // verus!
