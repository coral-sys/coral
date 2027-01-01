//! **Where a token goes in that a step took on the device** (`feed_facts`): in the graph, in the
//! plans and in the units, as the premises of the claim's theorem ask it. A session shows all of it
//! from what its opening checked.
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::model::eval::*;
#[cfg(verus_keep_ghost)]
use crate::model::graph::*;
#[cfg(verus_keep_ghost)]
use crate::optimization::preservation::exact_in_rel;
#[cfg(verus_keep_ghost)]
use crate::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use crate::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use crate::serving::seen::promised::sources_promised;
#[cfg(verus_keep_ghost)]
use crate::serving::session::word_place;
#[cfg(verus_keep_ghost)]
use crate::serving::seen::*;
use vstd::prelude::*;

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
pub open spec fn joins_as(b: Binding, a: TokenSources, join: GraphNodeId) -> bool {
    a.joins.contains(join) && b.body_nodes.contains(join)
}

/// The unit bound by `b` computes a copy of the join.
#[verifier::opaque]
pub open spec fn has_join(b: Binding, a: TokenSources) -> bool {
    exists|join: GraphNodeId| #[trigger] joins_as(b, a, join)
}

/// Port `p` of the unit bound by `b` names the leaf or the output of a feed: a side of the join.
pub open spec fn is_word_port(b: Binding, a: TokenSources, p: nat) -> bool {
    b.inputs[p as int].node == a.leaf || is_source(a, b.inputs[p as int].node)
}

/// Operand `o` may take a value from a port that is a side of the join. Every operand has its line
/// here, so that a new one cannot be forgotten.
pub open spec fn takes_word_port(b: Binding, a: TokenSources, o: Operand) -> bool {
    match o {
        Operand::Input(p) => is_word_port(b, a, p),
        Operand::Body(_) => false,
        Operand::Carry { init, .. } => is_word_port(b, a, init),
        Operand::Extended { init, .. } => is_word_port(b, a, init),
    }
}

/// Operand `x` of body node `bi`: a join takes it from a port, and no other node takes it from a
/// port that is a side of the join.
pub open spec fn operand_apart(
    k: KernelContract,
    b: Binding,
    a: TokenSources,
    bi: int,
    x: int,
) -> bool {
    if a.joins.contains(b.body_nodes[bi]) {
        k.body[bi].args[x] is Input
    } else {
        !takes_word_port(b, a, k.body[bi].args[x])
    }
}

/// **Where the word goes in one unit.** A unit may compute the join beside other nodes. Then each
/// joining node takes both sides from the unit's ports, so from the memory as the unit found it,
/// and no other node takes a value from one of these ports: it sees the token through the join's
/// value alone. A unit that computes something and does not join names the leaf at no port.
#[verifier::opaque]
pub open spec fn unit_apart(k: KernelContract, b: Binding, a: TokenSources) -> bool {
    &&& has_join(b, a) ==> forall|bi: int, x: int|
        0 <= bi < k.body.len() && 0 <= x < k.body[bi].args.len() ==> #[trigger] operand_apart(
            k,
            b,
            a,
            bi,
            x,
        )
    &&& !has_join(b, a) && k.body.len() > 0 ==> forall|p: int|
        0 <= p < b.inputs.len() ==> (#[trigger] b.inputs[p]).node != a.leaf
}

/// **Where the word goes in the plans**: each unit is `unit_apart`.
#[verifier::opaque]
pub open spec fn join_apart(d: Deployment, a: TokenSources) -> bool {
    forall|q: nat, u: int|
        #![trigger plan_unit(d, q, u)]
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() ==> unit_apart(
            contract_of(d, q, u),
            plan_unit(d, q, u).binding,
            a,
        )
}

/// **A unit that computes something stores a fed output from its own body**: only a unit that
/// computes nothing copies one. And a fed output is computed: it is no input of a client and no
/// weight.
#[verifier::opaque]
pub open spec fn sources_apart(d: Deployment, a: TokenSources) -> bool {
    &&& forall|q: nat, u: int, o: int|
        #![trigger contract_of(d, q, u).outputs[o]]
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= o < contract_of(
            d,
            q,
            u,
        ).outputs.len() && !(contract_of(d, q, u).outputs[o].source is Body) && is_source(
            a,
            plan_unit(d, q, u).binding.outputs[o].node,
        ) ==> contract_of(d, q, u).body.len() == 0
    &&& forall|n: GraphNodeId| #[trigger]
        is_source(a, n) ==> !(optimized_graph(d).kinds[optimized_graph(
            d,
        ).nodes[n].op] is ClientInput) && !(optimized_graph(d).kinds[optimized_graph(
            d,
        ).nodes[n].op] is Weight)
}

/// **What the serving claim over the run as it is read asks beside `reachable`**, of a server that
/// takes words on the GPU: where the words go in the graph and in the plans, that the plans promise
/// each such word, that each such step has a leaf for it, and that a value was read as one word.
#[verifier::opaque]
pub open spec fn feed_facts(sem: Sem, d: Deployment, r: Run, a: TokenSources) -> bool {
    a.feeds.len() > 0 ==> {
        &&& join_right(sem, d, a) && join_placed(d, a) && join_apart(d, a) && sources_promised(
            sem.codecs,
            d,
            a,
        ) && sources_apart(d, a)
        &&& one_feed(r.step_graph, a) && leaf_filled(r, a) && reads_backed(sem, d, r, r.emitted)
    }
}

/// What a measure needs of the library's relation at the node where a token goes in: that it holds
/// every exact result, and gives one value for a token from either side. Of a server that takes no
/// token on the device it asks nothing.
pub open spec fn library_joins_tokens(t: SessionTrace) -> bool {
    word_place(t.opened).feeds.len() > 0 ==> exact_in_rel(t.opened.sem.policy) && join_right(
        t.opened.sem,
        t.opened.d,
        word_place(t.opened),
    )
}

} // verus!
