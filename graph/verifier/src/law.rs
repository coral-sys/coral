//! A node replaced by a proved law: `check_law` gives the core's `laws_wf` and `law_covers` for one
//! application.
//!
//! A law replaces node `b` by a small graph: `b` itself (number 0, the full value) and internal
//! nodes, numbered from 1.
//! - Every node has a kind and is no leaf. Each of its inputs is an input of the replaced node,
//!   with the same window, or a lower internal node read in the same step. So the law's nodes have
//!   no cycle.
//! - Every internal node, and nothing else, has a length rule, which reads the replaced node or one
//!   of its sources.
//! - The value depends on every input of the replaced node. Otherwise a wrong input could go
//!   unnoticed.
//!
//! The rewrite says how many nodes the law adds, and the use lists exactly them and `b`, each
//! number once. So a table as long as the use finds a node by its number. A law whose numbers have
//! a gap is refused here, though the core would take it. One pass visits node 0 and then the others
//! from the highest number down. An internal node is read only by node 0 or by a higher one, so
//! when the pass reaches a node, it is known whether the law's value depends on it. The work is
//! linear in the law's inputs, times the number of inputs of the replaced node. Only acceptance is
//! proved right.
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use crate::model_graph::{refuse_node, same_input};
use coral_graph_ir::refusal::*;
use coral_graph_ir::steps::count;
use crate::split::computed;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use vstd::prelude::*;

verus! {

/// A law's nodes at replaced node `b`: the use's list, and where in it each number is.
struct Law<'a> {
    b: u64,
    node: &'a NodeData,
    nodes: &'a [(NodeIdData, NodeData)],
    at: Vec<Option<usize>>,
}

/// What the law's value is known to depend on: its nodes by number, and the replaced node's inputs
/// by position.
struct Used {
    nodes: Vec<bool>,
    inputs: Vec<bool>,
}

// ---------------------------------------------------------------- Statements over the data
spec fn node_tab(nl: Seq<(NodeIdData, NodeData)>) -> Seq<(GraphNodeId, GraphNode)> {
    nl.map_values(|p: (NodeIdData, NodeData)| (p.0.den(), p.1.den()))
}

spec fn rule_tab(ll: Seq<(NodeIdData, LenRuleData)>) -> Seq<(GraphNodeId, LenRule)> {
    ll.map_values(|p: (NodeIdData, LenRuleData)| (p.0.den(), p.1.den()))
}

spec fn law_id(b: u64, s: int) -> GraphNodeId {
    GraphNodeId { base: b as nat, sub: s as nat }
}

/// `at` finds the first `k` nodes of the list by number: all belong to `b`, and no number is listed
/// twice.
spec fn found(b: u64, nl: Seq<(NodeIdData, NodeData)>, k: int, at: Seq<Option<usize>>) -> bool {
    &&& forall|q: int|
        0 <= q < k ==> (#[trigger] nl[q]).0.base.0 == b && nl[q].0.sub < at.len()
            && at[nl[q].0.sub as int] == Some(q as usize)
    &&& forall|s: int|
        0 <= s < at.len() ==> (#[trigger] at[s] matches Some(q) ==> q < k && nl[q as int].0.sub
            == s)
}

impl Law<'_> {
    spec fn map(&self) -> IMap<GraphNodeId, GraphNode> {
        imap_of(node_tab(self.nodes@))
    }

    spec fn ok(&self) -> bool {
        self.at@.len() == self.nodes@.len() > 0 && found(
            self.b,
            self.nodes@,
            self.nodes@.len() as int,
            self.at@,
        ) && self.at@[0] is Some
    }

    /// Input `inp` of the node numbered `s`: one of the replaced node's, or a lower internal node
    /// in the same step.
    spec fn input_ok(&self, s: int, inp: InputData) -> bool {
        ||| ext_pos(self.node.den(), inp.den()) is Some
        ||| {
            let from = inp.source;
            &&& from.base.0 == self.b && 1 <= from.sub < self.at@.len() && (s == 0 || from.sub < s)
            &&& self.at@[from.sub as int] is Some
            &&& inp.lo == 0 && inp.hi == Some(1u64) && inp.pick is Each
        }
    }

    spec fn node_ok(&self, g: GraphData, q: int) -> bool {
        &&& computed_kind(g.den(), OpId(self.nodes@[q].1.op as nat))
        &&& forall|j: int|
            0 <= j < self.nodes@[q].1.inputs@.len() ==> self.input_ok(
                self.nodes@[q].0.sub as int,
                #[trigger] self.nodes@[q].1.inputs@[j],
            )
    }

    /// The marks are right: the law's value depends on what is marked.
    spec fn used_ok(&self, used: Used) -> bool {
        let (n, node, m) = (law_id(self.b, 0), self.node.den(), self.map());
        &&& used.nodes@.len() == self.at@.len()
        &&& used.inputs@.len() == self.node.inputs@.len()
        &&& forall|s: int|
            0 <= s < self.at@.len() && #[trigger] used.nodes@[s] ==> law_cone(n, node, m).contains(
                law_id(self.b, s),
            )
        &&& forall|p: int|
            0 <= p < used.inputs@.len() && #[trigger] used.inputs@[p] ==> law_reads(
                n,
                node,
                m,
                self.node.inputs@[p].den(),
            )
    }

    /// Length rule `e` is for an internal node, and reads the replaced node or one of its sources.
    spec fn rule_ok(&self, e: (NodeIdData, LenRuleData)) -> bool {
        &&& e.0.base.0 == self.b && 1 <= e.0.sub < self.at@.len()
            && self.at@[e.0.sub as int] is Some
        &&& e.1.of.den() == law_id(self.b, 0) || exists|i: int|
            0 <= i < self.node.inputs@.len() && (#[trigger] self.node.inputs@[i]).source.den()
                == e.1.of.den()
    }

    spec fn rules_ok(&self, ll: Seq<(NodeIdData, LenRuleData)>) -> bool {
        &&& forall|i: int| 0 <= i < ll.len() ==> self.rule_ok(#[trigger] ll[i])
        &&& forall|s: int|
            1 <= s < self.at@.len() && #[trigger] self.at@[s] is Some ==> exists|i: int|
                0 <= i < ll.len() && (#[trigger] ll[i]).0.sub == s
    }
}

// ---------------------------------------------------------------- The law's nodes, by number
/// Different numbers from `lo` up to but not `hi` are at most `hi - lo`.
proof fn lemma_distinct_len(s: Seq<int>, lo: int, hi: int)
    requires
        lo <= hi,
        forall|i: int| 0 <= i < s.len() ==> lo <= #[trigger] s[i] < hi,
        forall|i: int, j: int| 0 <= i < j < s.len() ==> #[trigger] s[i] != #[trigger] s[j],
    ensures
        s.len() <= hi - lo,
    decreases hi - lo,
{
    if hi == lo {
        if s.len() > 0 {
            assert(lo <= s[0] < hi);
        }
    } else if exists|k: int| 0 <= k < s.len() && #[trigger] s[k] == hi - 1 {
        let k = choose|k: int| 0 <= k < s.len() && #[trigger] s[k] == hi - 1;
        let t = s.remove(k);
        assert forall|i: int| 0 <= i < t.len() implies lo <= #[trigger] t[i] < hi - 1 by {
            let from = if i < k {
                i
            } else {
                i + 1
            };
            assert(t[i] == s[from] && s[from] != s[k]);
        }
        assert forall|i: int, j: int| 0 <= i < j < t.len() implies #[trigger] t[i]
            != #[trigger] t[j] by {
            let (x, y) = (
                if i < k {
                    i
                } else {
                    i + 1
                },
                if j < k {
                    j
                } else {
                    j + 1
                },
            );
            assert(t[i] == s[x] && t[j] == s[y] && s[x] != s[y]);
        }
        lemma_distinct_len(t, lo, hi - 1);
    } else {
        lemma_distinct_len(s, lo, hi - 1);
    }
}

/// A use that lists as many different numbers as its table has places lists the replaced node,
/// number 0.
proof fn lemma_top_listed(b: u64, nl: Seq<(NodeIdData, NodeData)>, at: Seq<Option<usize>>)
    requires
        found(b, nl, nl.len() as int, at),
        0 < nl.len() == at.len() <= usize::MAX,
    ensures
        at[0] is Some,
{
    if at[0] is None {
        let s = Seq::new(nl.len(), |q: int| nl[q].0.sub as int);
        assert forall|i: int| 0 <= i < s.len() implies 1 <= #[trigger] s[i] < at.len() by {
            assert(at[nl[i].0.sub as int] == Some(i as usize));
        }
        assert forall|i: int, j: int| 0 <= i < j < s.len() implies #[trigger] s[i]
            != #[trigger] s[j] by {
            assert(at[nl[i].0.sub as int] == Some(i as usize) && at[nl[j].0.sub as int] == Some(
                j as usize,
            ));
        }
        lemma_distinct_len(s, 1, at.len() as int);
    }
}

/// Finds every node of use `u` by its number: as many as the law adds, and the replaced node.
fn index_nodes<'a>(
    g: &'a GraphData,
    b: usize,
    u: &'a LawUseData,
    added: u64,
    steps: &mut u64,
) -> (r: Result<Law<'a>, GraphRefusal>)
    requires
        b < g.nodes@.len(),
    ensures
        r matches Ok(law) ==> law.ok() && law.b == b && *law.node == g.nodes@[b as int]
            && law.nodes@ == u.nodes@ && law.nodes@.len() == added + 1,
{
    let node = Some(NodeIx(b as u64));
    let nodes = u.nodes.as_slice();
    let n = nodes.len();
    if n == 0 || (n - 1) as u64 != added {
        return Err(
            refuse_node("law adds another number of nodes than its rewrite says", node, n as u64),
        );
    }
    let mut at: Vec<Option<usize>> = Vec::new();
    while at.len() < n
        invariant
            at@.len() <= n,
            forall|s: int| 0 <= s < at@.len() ==> #[trigger] at@[s] is None,
        decreases n - at@.len(),
    {
        count(steps, 1);
        at.push(None);
    }
    let mut q: usize = 0;
    while q < nodes.len()
        invariant
            q <= nodes@.len() == n,
            at@.len() == n,
            found(b as u64, nodes@, q as int, at@),
        decreases nodes@.len() - q,
    {
        count(steps, 1);
        let id = &nodes[q].0;
        if id.base.0 != b as u64 || id.sub >= n as u64 {
            return Err(
                refuse_node("law's node is not numbered under the replaced node", node, id.sub),
            );
        }
        if at[id.sub as usize].is_some() {
            return Err(refuse_node("law lists a node twice", node, id.sub));
        }
        let ghost was = at@;
        at.set(id.sub as usize, Some(q));
        proof {
            assert forall|p: int| 0 <= p < q + 1 implies (#[trigger] nodes@[p]).0.base.0 == b
                && nodes@[p].0.sub < n && at@[nodes@[p].0.sub as int] == Some(p as usize) by {
                if p < q {
                    assert(was[nodes@[p].0.sub as int] == Some(p as usize));
                }
            }
        }
        q += 1;
    }
    proof {
        lemma_top_listed(b as u64, nodes@, at@);
    }
    Ok(Law { b: b as u64, node: &g.nodes[b], nodes, at })
}

/// The law's map holds the listed nodes, each with its own content, and nothing else.
proof fn lemma_map(law: Law)
    requires
        law.ok(),
    ensures
        forall|q: int|
            0 <= q < law.nodes@.len() ==> law.map().contains_key((#[trigger] law.nodes@[q]).0.den())
                && law.map()[law.nodes@[q].0.den()] == law.nodes@[q].1.den(),
        forall|x: GraphNodeId| #[trigger]
            law.map().contains_key(x) ==> x.base == law.b && x.sub < law.at@.len() && (
            law.at@[x.sub as int] matches Some(q) && law.nodes@[q as int].0.den() == x
                && law.map()[x] == law.nodes@[q as int].1.den()),
{
    let t = node_tab(law.nodes@);
    assert(law.at@.len() == law.at.len());
    assert forall|q: int| 0 <= q < law.nodes@.len() implies law.map().contains_key(
        (#[trigger] law.nodes@[q]).0.den(),
    ) && law.map()[law.nodes@[q].0.den()] == law.nodes@[q].1.den() by {
        let k = law.nodes@[q].0.den();
        assert(t[q] == (k, law.nodes@[q].1.den()));
        lemma_find(t, k, t.len());
        let v = find(t, k, t.len())->Some_0;
        let i = choose|i: int| 0 <= i < t.len() && #[trigger] t[i] == (k, v);
        assert(law.nodes@[i].0.den() == k);
        assert(law.at@[law.nodes@[i].0.sub as int] == Some(i as usize));
        assert(law.at@[law.nodes@[q].0.sub as int] == Some(q as usize));
    }
    assert forall|x: GraphNodeId| #[trigger] law.map().contains_key(x) implies x.base == law.b
        && x.sub < law.at@.len() && (law.at@[x.sub as int] matches Some(q)
        && law.nodes@[q as int].0.den() == x && law.map()[x] == law.nodes@[q as int].1.den()) by {
        lemma_find(t, x, t.len());
        let v = find(t, x, t.len())->Some_0;
        let i = choose|i: int| 0 <= i < t.len() && #[trigger] t[i] == (x, v);
        assert(law.nodes@[i].0.den() == x);
        assert(law.at@[law.nodes@[i].0.sub as int] == Some(i as usize));
    }
}

// ---------------------------------------------------------------- Inputs
/// Where `inp` is among the replaced node's inputs.
fn external(node: &NodeData, inp: &InputData, steps: &mut u64) -> (r: Option<usize>)
    ensures
        r matches Some(p) ==> p < node.inputs@.len() && node.inputs@[p as int].den() == inp.den(),
        r is Some <==> ext_pos(node.den(), inp.den()) is Some,
{
    let mut p: usize = 0;
    while p < node.inputs.len()
        invariant
            p <= node.inputs@.len(),
            forall|i: int| 0 <= i < p ==> (#[trigger] node.inputs@[i]).den() != inp.den(),
        decreases node.inputs@.len() - p,
    {
        count(steps, 1);
        if same_input(&node.inputs[p], inp) {
            proof {
                lemma_ext_pos(node.den(), inp.den());
                assert(node.den().inputs[p as int] == node.inputs@[p as int].den());
            }
            return Some(p);
        }
        p += 1;
    }
    assert forall|i: int| 0 <= i < node.den().inputs.len() implies node.den().inputs[i]
        != inp.den() by {
        assert(node.den().inputs[i] == node.inputs@[i].den());
    }
    proof {
        lemma_ext_pos(node.den(), inp.den());
    }
    None
}

/// The law's value depends on the source of an internal input of a node it depends on.
proof fn lemma_cone_step(law: Law, s: int, inp: InputData, j: int)
    requires
        law.map().contains_key(law_id(law.b, s)),
        0 <= j < law.map()[law_id(law.b, s)].inputs.len(),
        law.map()[law_id(law.b, s)].inputs[j] == inp.den(),
        ext_pos(law.node.den(), inp.den()) is None,
        law_cone(law_id(law.b, 0), law.node.den(), law.map()).contains(law_id(law.b, s)),
    ensures
        law_cone(law_id(law.b, 0), law.node.den(), law.map()).contains(inp.source.den()),
{
    reveal(law_cone);
    reveal(law_closed);
    let (n, node, m, from) = (law_id(law.b, 0), law.node.den(), law.map(), law_id(law.b, s));
    assert forall|t: ISet<GraphNodeId>| #[trigger]
        law_closed(node, m, t) && t.contains(n) implies t.contains(inp.source.den()) by {
        assert(t.contains(from));
        assert(m[from].inputs[j].source == inp.source.den());
    }
}

/// Input `j` of the law's node `q`, and what the law's value depends on through it.
fn check_input(law: &Law, q: usize, j: usize, used: &mut Used, steps: &mut u64) -> (r: Result<
    (),
    GraphRefusal,
>)
    requires
        law.ok(),
        q < law.nodes@.len(),
        j < law.nodes@[q as int].1.inputs@.len(),
        law.used_ok(*old(used)),
    ensures
        r is Ok ==> law.input_ok(
            law.nodes@[q as int].0.sub as int,
            law.nodes@[q as int].1.inputs@[j as int],
        ),
        r is Ok ==> law.used_ok(*final(used)),
{
    count(steps, 1);
    let s = law.nodes[q].0.sub;
    let inp = &law.nodes[q].1.inputs[j];
    let depends = used.nodes[s as usize];
    let ghost (n, node, m, me) = (
        law_id(law.b, 0),
        law.node.den(),
        law.map(),
        law_id(law.b, s as int),
    );
    proof {
        lemma_map(*law);
        assert(law.nodes@[q as int].0.den() == me);
        assert(m[me].inputs[j as int] == inp.den());
    }
    if let Some(p) = external(law.node, inp, steps) {
        if depends {
            proof {
                reveal(law_reads);
                assert(law_cone(n, node, m).contains(me) && m[me].inputs[j as int]
                    == law.node.inputs@[p as int].den());
            }
            used.inputs.set(p, true);
        }
        return Ok(());
    }
    let from = &inp.source;
    let current = inp.lo == 0 && inp.pick.is_each() && match inp.hi {
        Some(h) => h == 1,
        None => false,
    };
    let lower = s == 0 || from.sub < s;
    if from.base.0 != law.b || from.sub < 1 || from.sub >= law.at.len() as u64 || !lower || !current
        || law.at[from.sub as usize].is_none() {
        let cause =
            "law's input is neither the replaced node's nor a lower node of the law in the same step";
        return Err(refuse_node(cause, Some(NodeIx(law.b)), s));
    }
    if depends {
        proof {
            lemma_cone_step(*law, s as int, *inp, j as int);
            assert(inp.source.den() == law_id(law.b, from.sub as int));
        }
        used.nodes.set(from.sub as usize, true);
    }
    Ok(())
}

/// The law's node `q`.
fn check_law_node(g: &GraphData, law: &Law, q: usize, used: &mut Used, steps: &mut u64) -> (r:
    Result<(), GraphRefusal>)
    requires
        law.ok(),
        q < law.nodes@.len(),
        law.used_ok(*old(used)),
    ensures
        r is Ok ==> law.node_ok(*g, q as int) && law.used_ok(*final(used)),
{
    let nd = &law.nodes[q].1;
    if !computed(g, nd.op) {
        return Err(
            refuse_node(
                "law's operation is a leaf, a decision or has no kind",
                Some(NodeIx(law.b)),
                nd.op,
            ),
        );
    }
    let mut j: usize = 0;
    while j < nd.inputs.len()
        invariant
            law.ok(),
            q < law.nodes@.len(),
            *nd == law.nodes@[q as int].1,
            law.used_ok(*used),
            j <= nd.inputs@.len(),
            forall|i: int|
                0 <= i < j ==> law.input_ok(
                    law.nodes@[q as int].0.sub as int,
                    #[trigger] nd.inputs@[i],
                ),
        decreases nd.inputs@.len() - j,
    {
        check_input(law, q, j, used, steps)?;
        j += 1;
    }
    Ok(())
}

/// After `k` visits of a law with `n` numbers: node 0, then the numbers from the highest down.
spec fn visited(n: int, k: int, s: int) -> bool {
    k >= 1 && (s == 0 || s >= n + 1 - k)
}

/// Every node of the law, and that the law's value depends on every input of the replaced node.
fn check_law_nodes(g: &GraphData, law: &Law, steps: &mut u64) -> (r: Result<(), GraphRefusal>)
    requires
        law.ok(),
    ensures
        r is Ok ==> forall|q: int| 0 <= q < law.nodes@.len() ==> #[trigger] law.node_ok(*g, q),
        r is Ok ==> law_covers(law_id(law.b, 0), law.node.den(), law.map()),
{
    let n = law.at.len();
    let mut used = Used { nodes: Vec::new(), inputs: Vec::new() };
    while used.nodes.len() < n
        invariant
            used.nodes@.len() <= n,
            used.inputs@.len() == 0,
            forall|s: int| 0 <= s < used.nodes@.len() ==> (#[trigger] used.nodes@[s] ==> s == 0),
        decreases n - used.nodes@.len(),
    {
        count(steps, 1);
        let top = used.nodes.is_empty();
        used.nodes.push(top);
    }
    while used.inputs.len() < law.node.inputs.len()
        invariant
            used.inputs@.len() <= law.node.inputs@.len(),
            used.nodes@.len() == n,
            forall|s: int| 0 <= s < n ==> (#[trigger] used.nodes@[s] ==> s == 0),
            forall|p: int| 0 <= p < used.inputs@.len() ==> !#[trigger] used.inputs@[p],
        decreases law.node.inputs@.len() - used.inputs@.len(),
    {
        count(steps, 1);
        used.inputs.push(false);
    }
    proof {
        reveal(law_cone);
        assert(law_cone(law_id(law.b, 0), law.node.den(), law.map()).contains(law_id(law.b, 0)));
    }
    let mut k: usize = 0;
    while k < n
        invariant
            k <= n,
            n == law.at@.len(),
            law.ok(),
            law.used_ok(used),
            forall|q: int|
                0 <= q < law.nodes@.len() && visited(n as int, k as int, law.nodes@[q].0.sub as int)
                    ==> #[trigger] law.node_ok(*g, q),
        decreases n - k,
    {
        count(steps, 1);
        let s = if k == 0 {
            0
        } else {
            n - k
        };
        if let Some(q) = law.at[s] {
            check_law_node(g, law, q, &mut used, steps)?;
        }
        proof {
            assert forall|q: int|
                0 <= q < law.nodes@.len() && visited(
                    n as int,
                    k + 1,
                    law.nodes@[q].0.sub as int,
                ) implies #[trigger] law.node_ok(*g, q) by {
                if law.nodes@[q].0.sub == s {
                    assert(law.at@[s as int] == Some(q as usize));
                }
            }
        }
        k += 1;
    }
    proof {
        assert forall|q: int| 0 <= q < law.nodes@.len() implies #[trigger] law.node_ok(*g, q) by {
            assert(law.nodes@[q].0.sub < n);
            assert(visited(n as int, n as int, law.nodes@[q].0.sub as int));
        }
    }
    let mut i: usize = 0;
    while i < law.node.inputs.len()
        invariant
            law.used_ok(used),
            i <= law.node.inputs@.len(),
            forall|p: int|
                0 <= p < i ==> law_reads(
                    law_id(law.b, 0),
                    law.node.den(),
                    law.map(),
                    (#[trigger] law.node.inputs@[p]).den(),
                ),
        decreases law.node.inputs@.len() - i,
    {
        // An input listed twice is marked at its first place.
        let read = match external(law.node, &law.node.inputs[i], steps) {
            Some(p) => used.inputs[p],
            None => false,
        };
        if !read {
            return Err(
                refuse_node(
                    "law's value does not depend on an input of the replaced node",
                    Some(NodeIx(law.b)),
                    i as u64,
                ),
            );
        }
        i += 1;
    }
    proof {
        reveal(law_covers);
        assert forall|p: int| 0 <= p < law.node.den().inputs.len() implies law_reads(
            law_id(law.b, 0),
            law.node.den(),
            law.map(),
            #[trigger] law.node.den().inputs[p],
        ) by {
            assert(law.node.den().inputs[p] == law.node.inputs@[p].den());
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- Length rules
/// `of` is the replaced node, or the source of one of its inputs.
fn rule_source(law: &Law, of: &NodeIdData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> of.den() == law_id(law.b, 0) || exists|i: int|
            0 <= i < law.node.inputs@.len() && (#[trigger] law.node.inputs@[i]).source.den()
                == of.den(),
{
    if of.base.0 == law.b && of.sub == 0 {
        return true;
    }
    let mut i: usize = 0;
    while i < law.node.inputs.len()
        decreases law.node.inputs@.len() - i,
    {
        count(steps, 1);
        let from = &law.node.inputs[i].source;
        if from.base.0 == of.base.0 && from.sub == of.sub {
            assert(law.node.inputs@[i as int].source.den() == of.den());
            return true;
        }
        i += 1;
    }
    false
}

/// Rule `i` noted: every number marked has a rule among the first `i + 1`.
proof fn lemma_ruled(
    rules: Seq<(NodeIdData, LenRuleData)>,
    i: int,
    was: Seq<bool>,
    ruled: Seq<bool>,
)
    requires
        0 <= i < rules.len(),
        rules[i].0.sub < was.len(),
        ruled == was.update(rules[i].0.sub as int, true),
        forall|s: int|
            0 <= s < was.len() && #[trigger] was[s] ==> exists|k: int|
                0 <= k < i && (#[trigger] rules[k]).0.sub == s,
    ensures
        forall|s: int|
            0 <= s < was.len() && #[trigger] ruled[s] ==> exists|k: int|
                0 <= k < i + 1 && (#[trigger] rules[k]).0.sub == s,
{
    assert forall|s: int| 0 <= s < was.len() && #[trigger] ruled[s] implies exists|k: int|
        0 <= k < i + 1 && (#[trigger] rules[k]).0.sub == s by {
        if s == rules[i].0.sub {
            assert(rules[i].0.sub == s);
        } else {
            assert(was[s]);
            let k = choose|k: int| 0 <= k < i && (#[trigger] rules[k]).0.sub == s;
            assert(0 <= k < i + 1);
        }
    }
}

fn check_rules(law: &Law, rules: &[(NodeIdData, LenRuleData)], steps: &mut u64) -> (r: Result<
    (),
    GraphRefusal,
>)
    requires
        law.ok(),
    ensures
        r is Ok ==> law.rules_ok(rules@),
{
    let node = Some(NodeIx(law.b));
    let n = law.at.len();
    let mut ruled: Vec<bool> = Vec::new();
    while ruled.len() < n
        invariant
            ruled@.len() <= n,
            forall|s: int| 0 <= s < ruled@.len() ==> !#[trigger] ruled@[s],
        decreases n - ruled@.len(),
    {
        count(steps, 1);
        ruled.push(false);
    }
    let mut i: usize = 0;
    while i < rules.len()
        invariant
            law.ok(),
            n == law.at@.len(),
            i <= rules@.len(),
            ruled@.len() == n,
            forall|k: int| 0 <= k < i ==> law.rule_ok(#[trigger] rules@[k]),
            forall|s: int|
                0 <= s < n && #[trigger] ruled@[s] ==> exists|k: int|
                    0 <= k < i && (#[trigger] rules@[k]).0.sub == s,
        decreases rules@.len() - i,
    {
        count(steps, 1);
        let (id, rule) = &rules[i];
        if id.base.0 != law.b || id.sub < 1 || id.sub >= n as u64
            || law.at[id.sub as usize].is_none() {
            return Err(
                refuse_node("law's length rule is not for one of its internal nodes", node, id.sub),
            );
        }
        if ruled[id.sub as usize] {
            return Err(refuse_node("law has two length rules for one node", node, id.sub));
        }
        if !rule_source(law, &rule.of, steps) {
            return Err(
                refuse_node(
                    "law's length rule reads neither the replaced node nor one of its sources",
                    node,
                    id.sub,
                ),
            );
        }
        let ghost was = ruled@;
        ruled.set(id.sub as usize, true);
        proof {
            lemma_ruled(rules@, i as int, was, ruled@);
        }
        i += 1;
    }
    let mut s: usize = 1;
    while s < n
        invariant
            1 <= s <= n,
            law.ok(),
            n == law.at@.len(),
            ruled@.len() == n,
            forall|x: int|
                0 <= x < n && #[trigger] ruled@[x] ==> exists|k: int|
                    0 <= k < rules@.len() && (#[trigger] rules@[k]).0.sub == x,
            forall|x: int|
                1 <= x < s && #[trigger] law.at@[x] is Some ==> exists|k: int|
                    0 <= k < rules@.len() && (#[trigger] rules@[k]).0.sub == x,
        decreases n - s,
    {
        count(steps, 1);
        if law.at[s].is_some() && !ruled[s] {
            return Err(refuse_node("law's internal node has no length rule", node, s as u64));
        }
        s += 1;
    }
    Ok(())
}

// ---------------------------------------------------------------- One application
/// **Law use `u` at node `b`**, which says that it adds `added` nodes (module doc).
pub fn check_law(g: &GraphData, b: usize, u: &LawUseData, added: u64, steps: &mut u64) -> (r:
    Result<(), GraphRefusal>)
    requires
        b < g.nodes@.len(),
        operator_graph_wf(g.den()),
    ensures
        r is Ok ==> laws_wf(g.den(), reference_node_id(b as u64), added as nat, Some(u.den())),
        r is Ok ==> law_covers(reference_node_id(b as u64), g.nodes@[b as int].den(), u.den().0),
{
    if !computed(g, g.nodes[b].op) {
        return Err(
            refuse_node(
                "law replaces a client input, a weight or a decision",
                Some(NodeIx(b as u64)),
                g.nodes[b].op,
            ),
        );
    }
    let law = index_nodes(g, b, u, added, steps)?;
    check_law_nodes(g, &law, steps)?;
    check_rules(&law, u.lens.as_slice(), steps)?;
    proof {
        lemma_law(*g, b as int, *u, law, added as nat);
    }
    Ok(())
}

/// The length rules' map holds the internal nodes, and each rule reads what it may.
proof fn lemma_rules(law: Law, ll: Seq<(NodeIdData, LenRuleData)>)
    requires
        law.ok(),
        law.rules_ok(ll),
    ensures
        forall|x: GraphNodeId| #[trigger]
            imap_of(rule_tab(ll)).contains_key(x) <==> (law.map().contains_key(x) && x.sub >= 1),
        forall|x: GraphNodeId| #[trigger]
            imap_of(rule_tab(ll)).contains_key(x) ==> imap_of(rule_tab(ll))[x].of == law_id(
                law.b,
                0,
            ) || exists|i: int|
                0 <= i < law.node.den().inputs.len() && #[trigger] law.node.den().inputs[i].source
                    == imap_of(rule_tab(ll))[x].of,
{
    lemma_map(law);
    let (t, rules, m) = (rule_tab(ll), imap_of(rule_tab(ll)), law.map());
    assert forall|x: GraphNodeId| #[trigger] rules.contains_key(x) implies m.contains_key(x)
        && x.sub >= 1 && (rules[x].of == law_id(law.b, 0) || exists|i: int|
        0 <= i < law.node.den().inputs.len() && #[trigger] law.node.den().inputs[i].source
            == rules[x].of) by {
        lemma_find(t, x, t.len());
        let k = choose|k: int| 0 <= k < t.len() && #[trigger] t[k] == (x, rules[x]);
        assert(law.rule_ok(ll[k]));
        assert(ll[k].0.den() == x && ll[k].1.den() == rules[x]);
        let q = law.at@[x.sub as int]->Some_0 as int;
        assert(law.nodes@[q].0.den() == x);
        if ll[k].1.of.den() != law_id(law.b, 0) {
            let i = choose|i: int|
                0 <= i < law.node.inputs@.len() && (#[trigger] law.node.inputs@[i]).source.den()
                    == ll[k].1.of.den();
            assert(law.node.den().inputs[i].source == rules[x].of);
        }
    }
    assert forall|x: GraphNodeId|
        m.contains_key(x) && x.sub >= 1 implies #[trigger] rules.contains_key(x) by {
        assert(law.at@[x.sub as int] is Some);
        let k = choose|k: int| 0 <= k < ll.len() && (#[trigger] ll[k]).0.sub == x.sub;
        assert(law.rule_ok(ll[k]));
        assert(t[k].0 == x);
        lemma_find(t, x, t.len());
    }
}

/// The checks together are the core's clause.
proof fn lemma_law(g: GraphData, b: int, u: LawUseData, law: Law, added: nat)
    requires
        0 <= b < g.nodes@.len(),
        b <= u64::MAX,
        operator_graph_wf(g.den()),
        computed_kind(g.den(), OpId(g.nodes@[b].op as nat)),
        law.ok(),
        law.b == b,
        *law.node == g.nodes@[b],
        law.nodes@ == u.nodes@ && law.nodes@.len() == added + 1,
        forall|q: int| 0 <= q < law.nodes@.len() ==> #[trigger] law.node_ok(g, q),
        law.rules_ok(u.lens@),
    ensures
        laws_wf(g.den(), reference_node_id(b as u64), added, Some(u.den())),
        law.map() == u.den().0,
{
    reveal(laws_wf);
    reveal(law_shape_ok);
    lemma_map(law);
    lemma_rules(law, u.lens@);
    let (g1, n, m) = (g.den(), reference_node_id(b as u64), law.map());
    let node = g.nodes@[b].den();
    assert(g1.nodes.contains_key(n) && g1.nodes[n] == node) by {
        reveal(GraphData::den);
    }
    let rules = imap_of(rule_tab(u.lens@));
    assert(u.den().1 == rules) by {
        assert(rule_tab(u.lens@) =~= u.lens@.map_values(
            |p: (NodeIdData, LenRuleData)| (p.0.den(), p.1.den()),
        ));
    }
    assert forall|x: GraphNodeId| #[trigger] rules.contains_key(x) implies rules[x].of == n
        || exists|i: int|
        0 <= i < g1.nodes[n].inputs.len() && #[trigger] g1.nodes[n].inputs[i].source
            == rules[x].of by {
        if rules[x].of != n {
            let i = choose|i: int|
                0 <= i < law.node.den().inputs.len() && #[trigger] law.node.den().inputs[i].source
                    == rules[x].of;
            assert(g1.nodes[n].inputs[i].source == rules[x].of);
        }
    }
    let top = law.at@[0]->Some_0 as int;
    assert(law.nodes@[top].0.den() == n);
    assert forall|x: GraphNodeId, i: int|
        #![trigger m[x].inputs[i]]
        m.contains_key(x) && 0 <= i < m[x].inputs.len() implies (ext_pos(
        node,
        m[x].inputs[i],
    ) is Some && g1.nodes.contains_key(m[x].inputs[i].source)) || (law_internal_ok(
        x,
        m[x].inputs[i].source,
    ) && m.contains_key(m[x].inputs[i].source) && is_cur(m[x].inputs[i].window)) by {
        let q = law.at@[x.sub as int]->Some_0 as int;
        assert(law.node_ok(g, q));
        let inp = law.nodes@[q].1.inputs@[i];
        assert(m[x].inputs[i] == inp.den());
        assert(law.input_ok(x.sub as int, inp));
        if ext_pos(node, inp.den()) is Some {
            lemma_ext_pos(node, inp.den());
            reveal(operator_graph_wf);
            reveal(operator_graph_shape_ok);
            reveal(operator_graph_nodes_ok);
            let p = ext_pos(node, inp.den())->Some_0;
            assert(g1.nodes[n].inputs[p].source == inp.den().source);
        } else {
            let to = law.at@[inp.source.sub as int]->Some_0 as int;
            assert(law.nodes@[to].0.den() == inp.source.den());
        }
    }
    assert forall|x: GraphNodeId| #[trigger] m.contains_key(x) implies x.base == n.base && x.sub
        <= added && g1.kinds.contains_key(m[x].op) && computed_kind(g1, m[x].op) by {
        let q = law.at@[x.sub as int]->Some_0 as int;
        assert(law.node_ok(g, q));
    }
}

} // verus!
