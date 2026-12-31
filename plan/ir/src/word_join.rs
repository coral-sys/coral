//! **Where a rule's steps take a word, from the checks of the graph and of the plans**
//! (`TokenSources`, for a run that is read once its words are known). The graph half
//! (`join_placed`) follows from `links_ok` of the derived graph. The plans' half (`join_apart`) is
//! a check of its own over the units (`check_join_apart`): a unit that joins the words computes
//! nothing else.
use coral_graph_ir::data::*;
use crate::data::*;
use crate::plugin::links::*;
#[cfg(verus_keep_ghost)]
use crate::derived_links::{lemma_join_copies, links_at_bases, output_alone, words_kept};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::parts::lemma_rewrite_of_data;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::read_back::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::read_back::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::*;
use vstd::prelude::*;

verus! {

/// Over the feed edge a joining node reads what the links say, and it is `join` or its copy.
proof fn lemma_join_reads(d: Deployment, l: LinksV, a: TokenSources, n: GraphNodeId)
    requires
        device_feed_ok(optimized_graph(d), l),
        l.feed is Some,
        a == word_at(d, l, a.keeps),
        a.joins.contains(n),
    ensures
        join_copy(n, l.feed->0.join) && join_reads(optimized_graph(d), a, n),
{
    let (g, f) = (optimized_graph(d), l.feed->0);
    reveal(takes_feed);
    reveal(join_reads);
    reveal(device_feed_ok);
    reveal(word_node_ok);
    assert(takes_feed(g, l, n) && word_node_ok(g, l, n));
    let ins = g.nodes[n].inputs;
    assert(feeds(ins, l)) by {
        reveal(feeds);
    }
    assert(joins_in_order(ins, l));
    assert forall|i: int| #![trigger a.feeds[i]] 0 <= i < a.feeds.len() implies ins[i + 1] == (
    Input {
        source: a.feeds[i].output,
        window: DepWindow { edge: a.feeds[i].edge, lo: 1, hi: Some(2), pick: Pick::Each },
    }) by {
        assert(i == 0 && reads_feed(ins[1], l));
    }
}

/// **Where the words go in the graph**, for a rule with a feed edge whose links fit the derived
/// graph.
pub proof fn lemma_join_placed(d: Deployment, l: LinksV, keeps: spec_fn(Tensor) -> bool)
    requires
        links_ok(optimized_graph(d), l),
        links_at_bases(l),
        l.feed is Some,
    ensures
        join_placed(d, word_at(d, l, keeps)),
{
    let (g, f, a) = (optimized_graph(d), l.feed->0, word_at(d, l, keeps));
    reveal(links_ok);
    reveal(links_at_bases);
    reveal(device_feed_ok);
    reveal(takes_feed);
    reveal(is_feed);
    reveal(join_reads);
    assert(a.feeds.len() == 1 && a.feeds[0] == WordFeed { edge: f.edge, output: f.from });
    assert forall|join: GraphNodeId| #[trigger] a.joins.contains(join) implies join_reads(
        g,
        a,
        join,
    ) && join != l.input_node && join != f.from by {
        lemma_join_reads(d, l, a, join);
        assert(base_id(l.input_node) == l.input_node && base_id(l.output) == l.output);
    }
    assert(is_client_leaf(g, a.leaf)) by {
        reveal(leaves_covered);
    }
    assert forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() && !a.joins.contains(
            n,
        ) implies g.nodes[n].inputs[i].source != a.leaf && (is_feed(
        a,
        g.nodes[n].inputs[i].window.edge,
    ) ==> !looks_back(g.nodes[n].inputs[i])) by {
        let ins = g.nodes[n].inputs;
        assert(word_node_ok(g, l, n) && !takes_feed(g, l, n));
        reveal(word_node_ok);
        reveal(joins_words);
        reveal(feeds);
        reveal(feed_alone);
        assert(!feeds(ins, l));
    }
    reveal(leaf_takes_output);
    reveal(join_placed);
}

// ---------------------------------------------------------------- The plans
/// Node `n` is the reference-graph node `b`, or a copy or part of it.
spec fn of_base(n: NodeIdData, b: u64) -> bool {
    n.base.0 == b
}

/// Node `n` is the reference-graph node `b` itself.
spec fn is_base(n: NodeIdData, b: u64) -> bool {
    n.base.0 == b && n.sub == 0
}

/// Body node `i` of `b` is the joining node of `f`, or one of its `copies`. A slice of the joining
/// node has a higher sub: it takes no word, so it is none.
spec fn joins_at(b: BindingData, f: FeedLink, copies: nat, i: int) -> bool {
    0 <= i < b.body_nodes@.len() && of_base(b.body_nodes@[i], f.join.0) && b.body_nodes@[i].sub
        <= copies
}

/// How many copies of the joining node the certificate makes for other ranks; `None` if it rewrites
/// the node in another way.
fn join_copies(cert: &[RewriteData], f: FeedLink) -> (r: Option<u64>)
    ensures
        r matches Some(c) ==> c == rewrite_sub_count(cert_den(cert@), reference_node_id(f.join.0)),
{
    proof {
        lemma_rewrite_of_data(cert@, f.join.0 as nat);
        assert(reference_node_id(f.join.0) == nid(f.join.0 as nat, 0));
    }
    if f.join.0 >= cert.len() as u64 {
        return Some(0);
    }
    match &cert[f.join.0 as usize] {
        RewriteData::Identity => Some(0),
        RewriteData::Replicate { copies, .. } => Some(*copies),
        _ => None,
    }
}

/// **A unit bound by `b` that joins the words does that alone**: it has one body node, reads the
/// leaf and the output alone, and stores that node alone. A unit that does not join them and reads
/// the leaf only copies: it has no body.
#[verifier::opaque]
spec fn unit_apart(b: BindingData, leaf: u64, f: FeedLink, copies: nat) -> bool {
    if exists|i: int| joins_at(b, f, copies, i) {
        &&& b.body_nodes@.len() == 1
        &&& forall|p: int|
            0 <= p < b.inputs@.len() ==> is_base((#[trigger] b.inputs@[p]).node, leaf) || is_base(
                b.inputs@[p].node,
                f.from.0,
            )
        &&& forall|o: int|
            0 <= o < b.outputs@.len() ==> (#[trigger] b.outputs@[o]).node.den()
                == b.body_nodes@[0].den()
    } else {
        b.body_nodes@.len() == 0 || forall|p: int|
            0 <= p < b.inputs@.len() ==> !is_base((#[trigger] b.inputs@[p]).node, leaf)
    }
}

/// **Every unit of every plan is `unit_apart`**, for a rule with a feed edge.
#[verifier::opaque]
pub closed spec fn units_apart(d: DeploymentData, l: Links) -> bool {
    l.feed matches Some(f) ==> forall|q: int, u: int|
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() ==> unit_apart(
            (#[trigger] d.plans@[q].units@[u]).binding,
            l.input_node.0,
            f,
            rewrite_sub_count(cert_den(d.cert@), reference_node_id(f.join.0)),
        )
}

/// Whether some body node joins the words.
fn check_has_join(b: &BindingData, f: FeedLink, copies: u64) -> (r: bool)
    ensures
        r == exists|i: int| joins_at(*b, f, copies as nat, i),
{
    let mut i: usize = 0;
    while i < b.body_nodes.len()
        invariant
            i <= b.body_nodes@.len(),
            forall|k: int| 0 <= k < i ==> !joins_at(*b, f, copies as nat, k),
        decreases b.body_nodes.len() - i,
    {
        if b.body_nodes[i].base.0 == f.join.0 && b.body_nodes[i].sub <= copies {
            assert(joins_at(*b, f, copies as nat, i as int));
            return true;
        }
        i += 1;
    }
    false
}

/// `unit_apart`, decided.
fn check_unit(b: &BindingData, leaf: u64, f: FeedLink, copies: u64) -> (r: bool)
    ensures
        r ==> unit_apart(*b, leaf, f, copies as nat),
{
    proof {
        reveal(unit_apart);
    }
    let joins = check_has_join(b, f, copies);
    if joins && b.body_nodes.len() != 1 {
        return false;
    }
    if !joins && b.body_nodes.is_empty() {
        return true;
    }
    let mut p: usize = 0;
    while p < b.inputs.len()
        invariant
            p <= b.inputs@.len(),
            joins ==> forall|k: int|
                0 <= k < p ==> is_base((#[trigger] b.inputs@[k]).node, leaf) || is_base(
                    b.inputs@[k].node,
                    f.from.0,
                ),
            !joins ==> forall|k: int| 0 <= k < p ==> !is_base((#[trigger] b.inputs@[k]).node, leaf),
        decreases b.inputs.len() - p,
    {
        let n = &b.inputs[p].node;
        let is_leaf = n.sub == 0 && n.base.0 == leaf;
        let is_output = n.sub == 0 && n.base.0 == f.from.0;
        if (joins && !is_leaf && !is_output) || (!joins && is_leaf) {
            return false;
        }
        p += 1;
    }
    if !joins {
        return true;
    }
    let mut o: usize = 0;
    while o < b.outputs.len()
        invariant
            o <= b.outputs@.len(),
            b.body_nodes@.len() == 1,
            forall|k: int|
                0 <= k < o ==> (#[trigger] b.outputs@[k]).node.den() == b.body_nodes@[0].den(),
        decreases b.outputs.len() - o,
    {
        let (n, j) = (&b.outputs[o].node, &b.body_nodes[0]);
        if n.base.0 != j.base.0 || n.sub != j.sub {
            return false;
        }
        o += 1;
    }
    true
}

/// Why the plans of a rule with a feed edge are refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinRefusal {
    /// The certificate splits the node that joins the words.
    JoinSplit,
    /// This unit of this plan joins the words and does something else, or reads the leaf and
    /// computes something else.
    Unit {
        /// The plan.
        plan: usize,
        /// The unit.
        unit: usize,
    },
}

/// **Checks where the words go in the plans** (`units_apart`), once at verified startup.
pub fn check_join_apart(d: &DeploymentData, l: &Links) -> (r: Result<(), JoinRefusal>)
    ensures
        r is Ok ==> units_apart(*d, *l),
{
    proof {
        reveal(units_apart);
    }
    let Some(f) = l.feed else { return Ok(()) };
    let Some(copies) = join_copies(d.cert.as_slice(), f) else { return Err(JoinRefusal::JoinSplit)
    };
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|k: int, u: int|
                0 <= k < q && 0 <= u < d.plans@[k].units@.len() ==> unit_apart(
                    (#[trigger] d.plans@[k].units@[u]).binding,
                    l.input_node.0,
                    f,
                    copies as nat,
                ),
        decreases d.plans.len() - q,
    {
        let units = &d.plans[q].units;
        let mut u: usize = 0;
        while u < units.len()
            invariant
                q < d.plans@.len(),
                u <= units@.len(),
                units@ == d.plans@[q as int].units@,
                forall|k: int, v: int|
                    0 <= k < q && 0 <= v < d.plans@[k].units@.len() ==> unit_apart(
                        (#[trigger] d.plans@[k].units@[v]).binding,
                        l.input_node.0,
                        f,
                        copies as nat,
                    ),
                forall|v: int|
                    0 <= v < u ==> unit_apart(
                        (#[trigger] d.plans@[q as int].units@[v]).binding,
                        l.input_node.0,
                        f,
                        copies as nat,
                    ),
            decreases units.len() - u,
        {
            if !check_unit(&units[u].binding, l.input_node.0, f, copies) {
                return Err(JoinRefusal::Unit { plan: q, unit: u });
            }
            assert(units@[u as int] == d.plans@[q as int].units@[u as int]);
            u += 1;
        }
        q += 1;
    }
    Ok(())
}

/// A unit's own part of `join_apart`.
proof fn lemma_unit_apart(d: Deployment, l: Links, a: TokenSources, b: BindingData, copies: nat)
    requires
        l.feed is Some,
        a == word_at(d, l@, a.keeps),
        forall|n: GraphNodeId| #[trigger]
            a.joins.contains(n) <==> base_id(n) == reference_node_id(l.feed->0.join.0) && n.sub
                <= copies,
        unit_apart(b, l.input_node.0, l.feed->0, copies),
    ensures
        has_join(b.den(), a) ==> {
            &&& b.den().body_nodes.len() == 1
            &&& forall|p: int|
                0 <= p < b.den().inputs.len() ==> (#[trigger] b.den().inputs[p]).node == a.leaf
                    || is_source(a, b.den().inputs[p].node)
            &&& forall|o: int|
                0 <= o < b.den().outputs.len() ==> joins_as(
                    b.den(),
                    a,
                    (#[trigger] b.den().outputs[o]).node,
                )
        },
        !has_join(b.den(), a) ==> forall|p: int|
            0 <= p < b.den().inputs.len() && (#[trigger] b.den().inputs[p]).node == a.leaf
                ==> b.den().body_nodes.len() == 0,
{
    reveal(unit_apart);
    reveal(has_join);
    reveal(is_source);
    let (f, bd) = (l.feed->0, b.den());
    assert(l@.feed == Some(
        DeviceFeedLink {
            edge: EdgeId(f.edge as nat),
            join: reference_node_id(f.join.0),
            from: reference_node_id(f.from.0),
        },
    ));
    if has_join(bd, a) {
        let join = choose|join: GraphNodeId| #[trigger] joins_as(bd, a, join);
        let i = choose|i: int| 0 <= i < bd.body_nodes.len() && bd.body_nodes[i] == join;
        assert(bd.body_nodes[i] == b.body_nodes@[i].den());
        assert(joins_at(b, f, copies, i));
        assert forall|p: int| 0 <= p < bd.inputs.len() implies (#[trigger] bd.inputs[p]).node
            == a.leaf || is_source(a, bd.inputs[p].node) by {
            assert(bd.inputs[p].node == b.inputs@[p].node.den());
            assert(a.feeds[0].output == reference_node_id(f.from.0));
        }
        assert forall|o: int| 0 <= o < bd.outputs.len() implies joins_as(
            bd,
            a,
            (#[trigger] bd.outputs[o]).node,
        ) by {
            assert(bd.outputs[o].node == b.outputs@[o].node.den());
        }
    } else {
        assert forall|i: int| !joins_at(b, f, copies, i) by {
            if joins_at(b, f, copies, i) {
                assert(bd.body_nodes[i] == b.body_nodes@[i].den());
                assert(joins_as(bd, a, bd.body_nodes[i]));
            }
        }
        assert forall|p: int|
            0 <= p < bd.inputs.len() && (#[trigger] bd.inputs[p]).node
                == a.leaf implies bd.body_nodes.len() == 0 by {
            assert(bd.inputs[p].node == b.inputs@[p].node.den());
            assert(is_base(b.inputs@[p].node, l.input_node.0));
        }
    }
}

/// `lemma_unit_apart` for unit `u` of plan `q`.
proof fn lemma_plan_unit_apart(d: DeploymentData, l: Links, a: TokenSources, q: int, u: int)
    requires
        units_apart(d, l),
        l.feed is Some,
        a == word_at(d.den(), l@, a.keeps),
        forall|n: GraphNodeId| #[trigger]
            a.joins.contains(n) <==> base_id(n) == reference_node_id(l.feed->0.join.0) && n.sub
                <= rewrite_sub_count(d.den().cert, reference_node_id(l.feed->0.join.0)),
        0 <= q < d.den().plans.len(),
        0 <= u < d.den().plans[q].units.len(),
    ensures
        ({
            let b = d.den().plans[q].units[u].binding;
            &&& has_join(b, a) ==> {
                &&& b.body_nodes.len() == 1
                &&& forall|p: int|
                    0 <= p < b.inputs.len() ==> (#[trigger] b.inputs[p]).node == a.leaf
                        || is_source(a, b.inputs[p].node)
                &&& forall|o: int|
                    0 <= o < b.outputs.len() ==> joins_as(b, a, (#[trigger] b.outputs[o]).node)
            }
            &&& !has_join(b, a) ==> forall|p: int|
                0 <= p < b.inputs.len() && (#[trigger] b.inputs[p]).node == a.leaf
                    ==> b.body_nodes.len() == 0
        }),
{
    reveal(units_apart);
    reveal(PlanData::den);
    assert(d.den().plans[q].units[u] == d.plans@[q].units@[u].den());
    lemma_unit_apart(
        d.den(),
        l,
        a,
        d.plans@[q].units@[u].binding,
        rewrite_sub_count(d.den().cert, reference_node_id(l.feed->0.join.0)),
    );
}

/// **Where the words go in the plans**, for links checked on the model's graph and a certificate
/// that keeps the nodes that take words in.
pub proof fn lemma_join_apart(d: DeploymentData, l: Links, keeps: spec_fn(Tensor) -> bool)
    requires
        units_apart(d, l),
        admissible_data(d.den().reference_graph, d.den().cert),
        links_at_bases(l@),
        output_alone(optimized_graph(d.den()), l@),
        words_kept(d.den().reference_graph, d.den().cert, l@),
        links_ok(d.den().reference_graph, l@),
        l.feed is Some,
    ensures
        join_apart(d.den(), word_at(d.den(), l@, keeps)),
{
    let (e, a) = (d.den(), word_at(d.den(), l@, keeps));
    assert forall|n: GraphNodeId| #[trigger]
        a.joins.contains(n) <==> base_id(n) == reference_node_id(l.feed->0.join.0) && n.sub
            <= rewrite_sub_count(e.cert, reference_node_id(l.feed->0.join.0)) by {
        lemma_join_copies(e.reference_graph, e.cert, l@, n);
        reveal(takes_feed);
        reveal(feeds);
    }
    assert forall|q: int, u: int|
        0 <= q < e.plans.len() && 0 <= u < e.plans[q].units.len() && has_join(
            (#[trigger] e.plans[q].units[u]).binding,
            a,
        ) implies e.plans[q].units[u].binding.body_nodes.len() == 1 by {
        lemma_plan_unit_apart(d, l, a, q, u);
    }
    assert forall|q: int, u: int, p: int|
        #![trigger e.plans[q].units[u].binding.inputs[p]]
        0 <= q < e.plans.len() && 0 <= u < e.plans[q].units.len() && 0 <= p
            < e.plans[q].units[u].binding.inputs.len() implies {
        let b = e.plans[q].units[u].binding;
        &&& has_join(b, a) ==> b.inputs[p].node == a.leaf || is_source(a, b.inputs[p].node)
        &&& !has_join(b, a) && b.inputs[p].node == a.leaf ==> b.body_nodes.len() == 0
    } by {
        lemma_plan_unit_apart(d, l, a, q, u);
    }
    assert forall|q: int, u: int, o: int|
        #![trigger e.plans[q].units[u].binding.outputs[o]]
        0 <= q < e.plans.len() && 0 <= u < e.plans[q].units.len() && 0 <= o
            < e.plans[q].units[u].binding.outputs.len() && has_join(
            e.plans[q].units[u].binding,
            a,
        ) implies joins_as(
        e.plans[q].units[u].binding,
        a,
        e.plans[q].units[u].binding.outputs[o].node,
    ) by {
        lemma_plan_unit_apart(d, l, a, q, u);
    }
    reveal(join_apart);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{join_copies, check_unit};
    use coral_graph_ir::data::{NodeIdData, RewriteData};
    use crate::data::{AffineData, BindingData, LinearData, TargetData};
    use coral_graph_ir::ids::NodeIx;
    use crate::plugin::links::FeedLink;

    const LEAF: u64 = 0;
    const OUT: u64 = 4;
    const JOIN: u64 = 6;
    const FEED: FeedLink = FeedLink {
        edge: 8,
        join: NodeIx(JOIN),
        from: NodeIx(OUT),
    };

    fn node((base, sub): (u64, u64)) -> NodeIdData {
        NodeIdData {
            base: NodeIx(base),
            sub,
        }
    }

    fn affine() -> AffineData {
        AffineData {
            linear: LinearData {
                constant: 0,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        }
    }

    fn named(n: (u64, u64)) -> TargetData {
        TargetData {
            node: node(n),
            group: affine(),
            index: affine(),
            element: affine(),
            pin: None,
        }
    }

    /// Whether a unit with these body nodes, inputs and outputs passes; the certificate makes one
    /// copy of the join.
    fn passes(body: &[(u64, u64)], inputs: &[(u64, u64)], outputs: &[(u64, u64)]) -> bool {
        let b = BindingData {
            body_nodes: body.iter().copied().map(node).collect(),
            item_group: affine(),
            item_index: affine(),
            inputs: inputs.iter().copied().map(named).collect(),
            outputs: outputs.iter().copied().map(named).collect(),
        };
        check_unit(&b, LEAF, FEED, 1)
    }

    /// Two GPUs: each has a unit for its own copy of the join, and both read the one leaf and the
    /// one output.
    #[test]
    fn a_unit_that_joins_the_words_does_that_alone() {
        for rank in [0, 1] {
            let join = (JOIN, rank);
            assert!(passes(&[join], &[(LEAF, 0), (OUT, 0)], &[join]));
            assert!(
                !passes(&[join, (3, 0)], &[(LEAF, 0), (OUT, 0)], &[join]),
                "it computes the state as well"
            );
            assert!(
                !passes(&[join], &[(LEAF, 0), (OUT, 0), (3, 0)], &[join]),
                "it reads the state"
            );
            assert!(
                !passes(&[join], &[(LEAF, 0), (OUT, 1)], &[join]),
                "it reads a copy of the output"
            );
            assert!(
                !passes(&[join], &[(LEAF, 0), (OUT, 0)], &[(JOIN, 1 - rank)]),
                "it stores the other GPU's node"
            );
        }
    }

    #[test]
    fn any_other_unit_that_reads_the_leaf_only_copies() {
        assert!(passes(&[], &[(LEAF, 0)], &[]), "the upload of the leaf");
        assert!(passes(&[(3, 0)], &[(JOIN, 0)], &[(3, 0)]));
        assert!(
            !passes(&[(3, 0)], &[(JOIN, 0), (LEAF, 0)], &[(3, 0)]),
            "it computes from what the host put in the word's place"
        );
        assert!(
            !passes(&[(JOIN, 2)], &[(LEAF, 0), (OUT, 0)], &[(JOIN, 2)]),
            "a slice of the join takes no word, so it is no join"
        );
    }

    /// A certificate that splits the joining node is `JoinRefusal::JoinSplit`.
    #[test]
    fn the_joining_node_is_kept_or_copied() {
        let cert = |last: RewriteData| {
            let mut v: Vec<RewriteData> = (0..JOIN).map(|_| RewriteData::Identity).collect();
            v.push(last);
            v
        };
        assert_eq!(
            join_copies(&[], FEED),
            Some(0),
            "the certificate names no rewrite of it"
        );
        assert_eq!(join_copies(&cert(RewriteData::Identity), FEED), Some(0));
        assert_eq!(
            join_copies(
                &cert(RewriteData::Replicate {
                    copies: 1,
                    uses: vec![]
                }),
                FEED
            ),
            Some(1)
        );
        assert_eq!(
            join_copies(&cert(RewriteData::ProvedLaw { law: 0, added: 1 }), FEED),
            None
        );
    }
}
