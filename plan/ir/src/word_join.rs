//! **Where a rule's steps take a word, from the checks of the graph and of the plans**
//! (`TokenSources`, for a run that is read once its words are known). The graph half
//! (`join_placed`) follows from `links_ok` of the derived graph. The plans' half (`join_apart`) is
//! a check of its own over the units (`check_join_apart`): what a unit computes beside the join
//! sees the token through the join's value alone.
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
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::*;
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

/// Port `p` of `b` names the leaf or the fed output: the token as the host or the step before gave
/// it. A port that `b` does not name counts as one, so nothing may read it.
spec fn word_port(b: BindingData, leaf: u64, f: FeedLink, p: u64) -> bool {
    p < b.inputs@.len() ==> is_base(b.inputs@[p as int].node, leaf) || is_base(
        b.inputs@[p as int].node,
        f.from.0,
    )
}

/// Operand `o` takes a value from a port that is a `word_port`. A carried or an extended value
/// begins at its port.
spec fn takes_word(b: BindingData, leaf: u64, f: FeedLink, o: OperandData) -> bool {
    match o {
        OperandData::Input(p) => word_port(b, leaf, f, p),
        OperandData::Body(_) => false,
        OperandData::Carry { init, .. } => word_port(b, leaf, f, init),
        OperandData::Extended { init, .. } => word_port(b, leaf, f, init),
    }
}

/// **Body node `i` of a unit that joins the words**: a joining node takes all it reads from the
/// unit's ports, so from the memory as the unit found it, and any other node reads neither the leaf
/// nor the fed output.
spec fn node_apart(
    k: ContractData,
    b: BindingData,
    leaf: u64,
    f: FeedLink,
    copies: nat,
    i: int,
) -> bool {
    forall|x: int|
        #![trigger k.body@[i].args@[x]]
        0 <= x < k.body@[i].args@.len() ==> if joins_at(b, f, copies, i) {
            k.body@[i].args@[x] is Input
        } else {
            !takes_word(b, leaf, f, k.body@[i].args@[x])
        }
}

/// **A unit of contract `k`, bound by `b`, that joins the words has `node_apart` of each body
/// node**, whatever else it computes: what it computes sees the token through the join's value
/// alone. A unit that computes something and does not join the words names the leaf at no port.
#[verifier::opaque]
spec fn unit_data_apart(
    k: ContractData,
    b: BindingData,
    leaf: u64,
    f: FeedLink,
    copies: nat,
) -> bool {
    &&& k.body@.len() == b.body_nodes@.len()
    &&& if exists|i: int| joins_at(b, f, copies, i) {
        forall|i: int| 0 <= i < k.body@.len() ==> #[trigger] node_apart(k, b, leaf, f, copies, i)
    } else {
        k.body@.len() == 0 || forall|p: int|
            0 <= p < b.inputs@.len() ==> !is_base((#[trigger] b.inputs@[p]).node, leaf)
    }
}

/// Unit `x` names a contract of `d` and is `unit_data_apart`.
spec fn unit_of_apart(d: DeploymentData, x: UnitData, leaf: u64, f: FeedLink, copies: nat) -> bool {
    x.contract.0 < d.contracts@.len() && unit_data_apart(
        d.contracts@[x.contract.0 as int],
        x.binding,
        leaf,
        f,
        copies,
    )
}

/// **Every unit of every plan is `unit_data_apart`**, for a rule with a feed edge.
#[verifier::opaque]
pub closed spec fn units_apart(d: DeploymentData, l: Links) -> bool {
    l.feed matches Some(f) ==> forall|q: int, u: int|
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() ==> unit_of_apart(
            d,
            #[trigger] d.plans@[q].units@[u],
            l.input_node.0,
            f,
            rewrite_sub_count(cert_den(d.cert@), reference_node_id(f.join.0)),
        )
}

/// `joins_at`, decided.
fn check_joins_at(b: &BindingData, f: FeedLink, copies: u64, i: usize) -> (r: bool)
    requires
        i < b.body_nodes@.len(),
    ensures
        r == joins_at(*b, f, copies as nat, i as int),
{
    b.body_nodes[i].base.0 == f.join.0 && b.body_nodes[i].sub <= copies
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
        if check_joins_at(b, f, copies, i) {
            return true;
        }
        i += 1;
    }
    false
}

/// `word_port`, decided.
fn check_word_port(b: &BindingData, leaf: u64, f: FeedLink, p: u64) -> (r: bool)
    ensures
        r == word_port(*b, leaf, f, p),
{
    if p >= b.inputs.len() as u64 {
        return true;
    }
    let n = &b.inputs[p as usize].node;
    n.sub == 0 && (n.base.0 == leaf || n.base.0 == f.from.0)
}

/// `node_apart`, decided: one look at each operand.
fn check_node(
    k: &ContractData,
    b: &BindingData,
    leaf: u64,
    f: FeedLink,
    copies: u64,
    i: usize,
) -> (r: Result<(), JoinFault>)
    requires
        i < k.body@.len() == b.body_nodes@.len(),
    ensures
        r is Ok ==> node_apart(*k, *b, leaf, f, copies as nat, i as int),
{
    let joins = check_joins_at(b, f, copies, i);
    let args = &k.body[i].args;
    let mut x: usize = 0;
    while x < args.len()
        invariant
            x <= args@.len(),
            i < k.body@.len(),
            args@ == k.body@[i as int].args@,
            joins == joins_at(*b, f, copies as nat, i as int),
            forall|y: int|
                0 <= y < x ==> if joins {
                    (#[trigger] args@[y]) is Input
                } else {
                    !takes_word(*b, leaf, f, args@[y])
                },
        decreases args.len() - x,
    {
        if joins {
            if !matches!(args[x], OperandData::Input(_)) {
                return Err(JoinFault::JoinsNoPort { node: i });
            }
        } else {
            let word = match &args[x] {
                OperandData::Input(p) => check_word_port(b, leaf, f, *p),
                OperandData::Body(_) => false,
                OperandData::Carry { init, .. } => check_word_port(b, leaf, f, *init),
                OperandData::Extended { init, .. } => check_word_port(b, leaf, f, *init),
            };
            if word {
                return Err(JoinFault::ReadsBesideJoin { node: i });
            }
        }
        x += 1;
    }
    Ok(())
}

/// `unit_data_apart`, decided: one pass over the body, or over the ports of a unit without a join.
fn check_unit(k: &ContractData, b: &BindingData, leaf: u64, f: FeedLink, copies: u64) -> (r: Result<
    (),
    JoinFault,
>)
    ensures
        r is Ok ==> unit_data_apart(*k, *b, leaf, f, copies as nat),
{
    proof {
        reveal(unit_data_apart);
    }
    if k.body.len() != b.body_nodes.len() {
        return Err(JoinFault::BodyUnnamed);
    }
    if check_has_join(b, f, copies) {
        let mut i: usize = 0;
        while i < k.body.len()
            invariant
                i <= k.body@.len() == b.body_nodes@.len(),
                forall|j: int|
                    0 <= j < i ==> #[trigger] node_apart(*k, *b, leaf, f, copies as nat, j),
            decreases k.body.len() - i,
        {
            check_node(k, b, leaf, f, copies, i)?;
            i += 1;
        }
        return Ok(());
    }
    if k.body.is_empty() {
        return Ok(());
    }
    let mut p: usize = 0;
    while p < b.inputs.len()
        invariant
            p <= b.inputs@.len(),
            forall|j: int| 0 <= j < p ==> !is_base((#[trigger] b.inputs@[j]).node, leaf),
        decreases b.inputs.len() - p,
    {
        let n = &b.inputs[p].node;
        if n.sub == 0 && n.base.0 == leaf {
            return Err(JoinFault::LeafWithoutJoin { port: p });
        }
        p += 1;
    }
    Ok(())
}

/// What is wrong with a unit, where the words go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinFault {
    /// The unit names no contract, or not one node for each body node of its contract.
    BodyUnnamed,
    /// A joining node takes an operand from the launch itself and not from a port.
    JoinsNoPort {
        /// The body node.
        node: usize,
    },
    /// The unit joins the words, and a body node that is no join reads the leaf or the fed output.
    ReadsBesideJoin {
        /// The body node.
        node: usize,
    },
    /// The unit computes something, does not join the words, and names the leaf.
    LeafWithoutJoin {
        /// The port that names the leaf.
        port: usize,
    },
}

/// Why the plans of a rule with a feed edge are refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinRefusal {
    /// The certificate splits the node that joins the words.
    JoinSplit,
    /// This unit of this plan is not `unit_data_apart`.
    Unit {
        /// The plan.
        plan: usize,
        /// The unit.
        unit: usize,
        /// What is wrong with it, and at which body node or port.
        why: JoinFault,
    },
}

/// `unit_of_apart`, decided.
fn check_unit_of(d: &DeploymentData, x: &UnitData, leaf: u64, f: FeedLink, copies: u64) -> (r:
    Result<(), JoinFault>)
    ensures
        r is Ok ==> unit_of_apart(*d, *x, leaf, f, copies as nat),
{
    if x.contract.0 >= d.contracts.len() as u64 {
        return Err(JoinFault::BodyUnnamed);
    }
    check_unit(&d.contracts[x.contract.0 as usize], &x.binding, leaf, f, copies)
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
                0 <= k < q && 0 <= u < d.plans@[k].units@.len() ==> unit_of_apart(
                    *d,
                    #[trigger] d.plans@[k].units@[u],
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
                    0 <= k < q && 0 <= v < d.plans@[k].units@.len() ==> unit_of_apart(
                        *d,
                        #[trigger] d.plans@[k].units@[v],
                        l.input_node.0,
                        f,
                        copies as nat,
                    ),
                forall|v: int|
                    0 <= v < u ==> unit_of_apart(
                        *d,
                        #[trigger] d.plans@[q as int].units@[v],
                        l.input_node.0,
                        f,
                        copies as nat,
                    ),
            decreases units.len() - u,
        {
            if let Err(why) = check_unit_of(d, &units[u], l.input_node.0, f, copies) {
                return Err(JoinRefusal::Unit { plan: q, unit: u, why });
            }
            assert(units@[u as int] == d.plans@[q as int].units@[u as int]);
            u += 1;
        }
        q += 1;
    }
    Ok(())
}

/// The joining nodes of the sources that a rule with links `l` has, by their numbers.
spec fn joins_are(d: Deployment, l: Links, a: TokenSources, copies: nat) -> bool {
    &&& l.feed is Some && a == word_at(d, l@, a.keeps)
    &&& forall|n: GraphNodeId| #[trigger]
        a.joins.contains(n) <==> base_id(n) == reference_node_id(l.feed->0.join.0) && n.sub
            <= copies
}

/// A node of the data that is the leaf or the fed output, as the core names them, is one by its
/// number.
proof fn lemma_word_node(d: Deployment, l: Links, a: TokenSources, copies: nat, n: NodeIdData)
    requires
        joins_are(d, l, a, copies),
    ensures
        n.den() == a.leaf <==> is_base(n, l.input_node.0),
        is_source(a, n.den()) ==> is_base(n, l.feed->0.from.0),
{
    reveal(is_source);
    let f = l.feed->0;
    assert(l@.feed == Some(
        DeviceFeedLink {
            edge: EdgeId(f.edge as nat),
            join: reference_node_id(f.join.0),
            from: reference_node_id(f.from.0),
        },
    ));
    assert(a.feeds[0].output == reference_node_id(f.from.0));
}

/// An operand that takes no word by the data takes none by the core.
proof fn lemma_takes_word(
    d: Deployment,
    l: Links,
    a: TokenSources,
    b: BindingData,
    copies: nat,
    o: OperandData,
)
    requires
        joins_are(d, l, a, copies),
        !takes_word(b, l.input_node.0, l.feed->0, o),
    ensures
        !takes_word_port(b.den(), a, o.den()),
{
    let from = match o {
        OperandData::Input(p) => Some(p),
        OperandData::Body(_) => None,
        OperandData::Carry { init, .. } => Some(init),
        OperandData::Extended { init, .. } => Some(init),
    };
    if let Some(p) = from {
        assert(b.den().inputs[p as int] == b.inputs@[p as int].den());
        lemma_word_node(d, l, a, copies, b.inputs@[p as int].node);
    }
}

/// Body node `i` joins the words as the core says it, where it does by the data.
proof fn lemma_joins_at(
    d: Deployment,
    l: Links,
    a: TokenSources,
    b: BindingData,
    copies: nat,
    i: int,
)
    requires
        joins_are(d, l, a, copies),
        0 <= i < b.body_nodes@.len(),
    ensures
        a.joins.contains(b.den().body_nodes[i]) == joins_at(b, l.feed->0, copies, i),
{
    assert(b.den().body_nodes[i] == b.body_nodes@[i].den());
}

/// **What the check decided of one unit is the core's sentence of it.**
proof fn lemma_unit_apart(
    d: Deployment,
    l: Links,
    a: TokenSources,
    k: ContractData,
    b: BindingData,
    copies: nat,
)
    requires
        joins_are(d, l, a, copies),
        unit_data_apart(k, b, l.input_node.0, l.feed->0, copies),
    ensures
        unit_apart(k.den(), b.den(), a),
{
    reveal(unit_data_apart);
    reveal(unit_apart);
    reveal(has_join);
    reveal(ContractData::den);
    let (leaf, f, kd, bd) = (l.input_node.0, l.feed->0, k.den(), b.den());
    if has_join(bd, a) {
        let join = choose|join: GraphNodeId| #[trigger] joins_as(bd, a, join);
        let i = choose|i: int| 0 <= i < bd.body_nodes.len() && bd.body_nodes[i] == join;
        lemma_joins_at(d, l, a, b, copies, i);
        assert(joins_at(b, f, copies, i));
        assert forall|bi: int, x: int|
            0 <= bi < kd.body.len() && 0 <= x
                < kd.body[bi].args.len() implies #[trigger] operand_apart(kd, bd, a, bi, x) by {
            assert(node_apart(k, b, leaf, f, copies, bi));
            assert(kd.body[bi] == k.body@[bi].den());
            assert(kd.body[bi].args[x] == k.body@[bi].args@[x].den());
            lemma_joins_at(d, l, a, b, copies, bi);
            if !joins_at(b, f, copies, bi) {
                lemma_takes_word(d, l, a, b, copies, k.body@[bi].args@[x]);
            }
        }
    } else {
        assert forall|i: int| !joins_at(b, f, copies, i) by {
            if joins_at(b, f, copies, i) {
                lemma_joins_at(d, l, a, b, copies, i);
                assert(joins_as(bd, a, bd.body_nodes[i]));
            }
        }
        if kd.body.len() > 0 {
            assert forall|p: int| 0 <= p < bd.inputs.len() implies (#[trigger] bd.inputs[p]).node
                != a.leaf by {
                assert(bd.inputs[p] == b.inputs@[p].den());
                lemma_word_node(d, l, a, copies, b.inputs@[p].node);
            }
        }
    }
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
    let copies = rewrite_sub_count(e.cert, reference_node_id(l.feed->0.join.0));
    assert forall|n: GraphNodeId| #[trigger]
        a.joins.contains(n) <==> base_id(n) == reference_node_id(l.feed->0.join.0) && n.sub
            <= copies by {
        lemma_join_copies(e.reference_graph, e.cert, l@, n);
        reveal(takes_feed);
        reveal(feeds);
    }
    assert forall|q: nat, u: int|
        #![trigger plan_unit(e, q, u)]
        q < e.plans.len() && 0 <= u < e.plans[q as int].units.len() implies unit_apart(
        contract_of(e, q, u),
        plan_unit(e, q, u).binding,
        a,
    ) by {
        reveal(units_apart);
        reveal(PlanData::den);
        let x = d.plans@[q as int].units@[u];
        assert(plan_unit(e, q, u) == x.den());
        assert(unit_of_apart(d, x, l.input_node.0, l.feed->0, copies));
        lemma_unit_apart(e, l, a, d.contracts@[x.contract.0 as int], x.binding, copies);
    }
    reveal(join_apart);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{join_copies, check_unit, JoinFault};
    use coral_graph_ir::data::{NodeIdData, RewriteData};
    use crate::data::OperandData::{self, Body, Input};
    use crate::data::{
        AffineData, BindingData, BodyNodeData, ContractData, LinearData, OwnItemsData, TargetData,
    };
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

    /// The operand that begins at port `init`, in each of the two forms that go on from a port.
    fn begins_at(init: u64) -> [OperandData; 2] {
        [
            OperandData::Carry {
                init,
                body: 0,
                cont: affine(),
            },
            OperandData::Extended {
                init,
                body: 0,
                count: affine(),
                own: OwnItemsData::up_to_reader(),
            },
        ]
    }

    /// What the check says of a unit with these body nodes, each with its operands, and these
    /// inputs; the certificate makes one copy of the join.
    fn said(body: &[((u64, u64), &[OperandData])], inputs: &[(u64, u64)]) -> Result<(), JoinFault> {
        let b = BindingData {
            body_nodes: body.iter().map(|n| node(n.0)).collect(),
            item_group: affine(),
            item_index: affine(),
            inputs: inputs.iter().copied().map(named).collect(),
            outputs: vec![],
        };
        let k = ContractData {
            events: vec![],
            items: affine(),
            inputs: vec![],
            body: body
                .iter()
                .map(|n| BodyNodeData {
                    op: 0,
                    args: n.1.to_vec(),
                    len: affine(),
                })
                .collect(),
            outputs: vec![],
        };
        check_unit(&k, &b, LEAF, FEED, 1)
    }

    /// A unit may join the words and compute from the join's value; two GPUs have a copy of the
    /// join each.
    #[test]
    fn a_unit_computes_beside_the_join() {
        let words = [Input(0), Input(1)];
        let ports = [(LEAF, 0), (OUT, 0), (3, 0)];
        for rank in [0, 1] {
            let join = (JOIN, rank);
            assert_eq!(said(&[(join, &words)], &ports), Ok(()), "the join alone");
            assert_eq!(
                said(&[(join, &words), ((7, 0), &[Body(0), Input(2)])], &ports),
                Ok(()),
                "a node after it takes its value"
            );
            for o in begins_at(2) {
                assert_eq!(
                    said(&[(join, &words), ((7, 0), &[Body(0), o])], &ports),
                    Ok(()),
                    "a node goes on from a port of the state"
                );
            }
        }
    }

    /// Beside a join no other node reads the leaf or the fed output, in any form of an operand; the
    /// refusal names the node.
    #[test]
    fn a_node_beside_the_join_reads_no_word() {
        let words = [Input(0), Input(1)];
        let ports = [(LEAF, 0), (OUT, 0), (3, 0)];
        let refused = Err(JoinFault::ReadsBesideJoin { node: 2 });
        let with = |o: OperandData| {
            said(
                &[
                    ((JOIN, 0), &words),
                    ((7, 0), &[Body(0)]),
                    ((8, 0), &[Body(1), o]),
                ],
                &ports,
            )
        };
        for port in [0, 1] {
            assert_eq!(with(Input(port)), refused);
            for o in begins_at(port) {
                assert_eq!(with(o), refused);
            }
        }
        assert_eq!(with(Input(3)), refused, "a port that is not there");
        assert_eq!(with(Input(2)), Ok(()));
    }

    /// A joining node takes nothing from the launch itself.
    #[test]
    fn a_join_reads_ports_alone() {
        let ports = [(LEAF, 0), (OUT, 0)];
        let refused = Err(JoinFault::JoinsNoPort { node: 1 });
        let with = |o: OperandData| said(&[((7, 0), &[]), ((JOIN, 0), &[Input(0), o])], &ports);
        assert_eq!(with(Input(1)), Ok(()));
        assert_eq!(with(Body(0)), refused);
        for o in begins_at(1) {
            assert_eq!(with(o), refused);
        }
    }

    #[test]
    fn any_other_unit_that_reads_the_leaf_only_copies() {
        assert_eq!(said(&[], &[(LEAF, 0)]), Ok(()), "the upload of the leaf");
        assert_eq!(said(&[((3, 0), &[Input(0)])], &[(JOIN, 0)]), Ok(()));
        assert_eq!(
            said(&[((3, 0), &[Input(0)])], &[(JOIN, 0), (LEAF, 0)]),
            Err(JoinFault::LeafWithoutJoin { port: 1 }),
            "it computes from what the host put in the word's place"
        );
        assert_eq!(
            said(
                &[((JOIN, 2), &[Input(0), Input(1)])],
                &[(LEAF, 0), (OUT, 0)]
            ),
            Err(JoinFault::LeafWithoutJoin { port: 0 }),
            "a slice of the join takes no word, so it is no join"
        );
    }

    /// A binding that names no node for a body node is refused before anything is read of it.
    #[test]
    fn a_body_node_without_a_name_is_refused() {
        let b = BindingData {
            body_nodes: vec![node((JOIN, 0))],
            item_group: affine(),
            item_index: affine(),
            inputs: vec![],
            outputs: vec![],
        };
        let k = ContractData {
            events: vec![],
            items: affine(),
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        };
        assert_eq!(
            check_unit(&k, &b, LEAF, FEED, 1),
            Err(JoinFault::BodyUnnamed)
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
