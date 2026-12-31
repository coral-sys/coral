//! **The order that a captured graph keeps.** A capture is given packed ops and gives their order
//! back ([`crate::device_order`]): one entry an op, with its lane and the ops of the same graph
//! that it waits for. `keeps_order` is what it promises of the graph that it records: where the
//! order puts one op before another, a path of the graph's edges leads from every call of the one
//! to every call of the other. Of two ops that the order leaves unordered it says nothing.
#[cfg(verus_keep_ghost)]
use crate::device_order::{before, LaneCall};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    library_calls_in_line, node_before, node_link, nothing_beside_a_collective, RecordedGraph,
};
use coral_spec::execution::run::Sent;
use vstd::prelude::*;

verus! {

/// **The calls of each op of a graph**, for `n` ops.
pub ghost struct OpCalls {
    /// How many ops.
    pub n: nat,
    /// The calls of op `i`, for `i` below `n`.
    pub of: spec_fn(int) -> Seq<Sent>,
}

impl OpCalls {
    /// The calls of op `i`.
    // verus-lint: allow(no-new-open-spec): the accessor of a plain ghost struct, which a trait's ensures names
    pub open spec fn get(self, i: int) -> Seq<Sent> {
        (self.of)(i)
    }

    /// The calls of the first `i` ops, one op after the other.
    // verus-lint: allow(no-new-open-spec): one sum, which whoever counts a graph's calls another way compares with its own
    pub open spec fn upto(self, i: int) -> Seq<Sent>
        decreases i,
    {
        if i <= 0 {
            Seq::empty()
        } else {
            self.upto(i - 1) + self.get(i - 1)
        }
    }

    /// The calls of all ops: the nodes of their graph.
    // verus-lint: allow(no-new-open-spec): as `upto`, at its end
    pub open spec fn all(self) -> Seq<Sent> {
        self.upto(self.n as int)
    }
}

/// The node of call `k` of op `i`: the calls of the ops before it come first.
// verus-lint: allow(no-new-open-spec): one sum, which whoever counts a graph's calls another way compares with its own
pub open spec fn call_node(ops: OpCalls, i: int, k: int) -> nat {
    (ops.upto(i).len() + k) as nat
}

/// **Graph `c` is the calls of `ops`, in the order `l` of the ops**: its nodes are the calls, one a
/// call, in the ops' order; its edges join nodes that are there; and along them every call of an op
/// comes before every call of each op that `l` puts behind it, and each call of an op before the
/// op's next.
// verus-lint: allow(no-new-open-spec): opaque: what a capture promises; the engine's proof reveals it to say it of a run's events
#[verifier::opaque]
pub open spec fn keeps_order(c: RecordedGraph, ops: OpCalls, l: Seq<LaneCall>) -> bool {
    &&& c.nodes == ops.all()
    &&& forall|a: nat, b: nat| #[trigger]
        c.edges.contains((a, b)) ==> a < c.nodes.len() && b < c.nodes.len()
    &&& forall|i: int, j: int, k: int, m: int|
        #![trigger call_node(ops, i, k), call_node(ops, j, m)]
        0 <= i < ops.n && 0 <= j < ops.n && before(l, i, j) && 0 <= k < ops.get(i).len() && 0 <= m
            < ops.get(j).len() ==> node_before(c, call_node(ops, i, k), call_node(ops, j, m))
    &&& forall|i: int, k: int|
        0 <= i < ops.n && 0 <= k && k + 1 < ops.get(i).len() ==> node_before(
            c,
            #[trigger] call_node(ops, i, k),
            call_node(ops, i, k + 1),
        )
}

/// The ops' calls lie one op after the other, and all within the list.
pub proof fn lemma_op_ends(ops: OpCalls, i: int, j: int)
    requires
        0 <= i < j <= ops.n,
    ensures
        ops.upto(i + 1) == ops.upto(i) + ops.get(i),
        ops.upto(i).len() + ops.get(i).len() <= ops.upto(j).len() <= ops.all().len(),
    decreases ops.n - i,
{
    if i + 1 < j {
        lemma_op_ends(ops, i + 1, j);
    } else if j < ops.n {
        lemma_op_ends(ops, j, ops.n as int);
    }
}

/// Two lists of the same calls: a graph keeps the order for the one as for the other.
pub proof fn lemma_same_calls(c: RecordedGraph, a: OpCalls, b: OpCalls, l: Seq<LaneCall>)
    requires
        a.n == b.n,
        forall|i: int| 0 <= i < a.n ==> #[trigger] a.get(i) == b.get(i),
        keeps_order(c, a, l),
    ensures
        keeps_order(c, b, l),
{
    reveal(keeps_order);
    assert forall|i: int| 0 <= i <= a.n implies #[trigger] a.upto(i) == b.upto(i) by {
        lemma_same_upto(a, b, i);
    }
    assert forall|i: int, k: int| 0 <= i < a.n implies #[trigger] call_node(b, i, k) == call_node(
        a,
        i,
        k,
    ) by {
        assert(a.upto(i) == b.upto(i));
    }
    assert(a.upto(a.n as int) == b.upto(b.n as int));
    assert forall|i: int| 0 <= i < a.n implies #[trigger] b.get(i) == a.get(i) by {
        assert(a.get(i) == b.get(i));
    }
}

proof fn lemma_same_upto(a: OpCalls, b: OpCalls, i: int)
    requires
        0 <= i <= a.n,
        forall|k: int| 0 <= k < i ==> #[trigger] a.get(k) == b.get(k),
    ensures
        a.upto(i) == b.upto(i),
    decreases i,
{
    if i > 0 {
        lemma_same_upto(a, b, i - 1);
        assert(a.get(i - 1) == b.get(i - 1));
    }
}

/// One edge.
pub proof fn lemma_edge_before(c: RecordedGraph, a: nat, b: nat)
    requires
        c.edges.contains((a, b)),
    ensures
        node_before(c, a, b),
{
    reveal(node_before);
    let p = seq![a, b];
    assert(node_link(c, p, 0));
    assert(p.len() == 2 && p[0] == a && p.last() == b);
}

/// One path after the other.
pub proof fn lemma_before_on(c: RecordedGraph, a: nat, m: nat, b: nat)
    requires
        node_before(c, a, m) && node_before(c, m, b),
    ensures
        node_before(c, a, b),
{
    reveal(node_before);
    let p = choose|p: Seq<nat>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == a && p.last() == m && forall|k: int|
            0 <= k < p.len() - 1 ==> #[trigger] node_link(c, p, k);
    let q = choose|q: Seq<nat>|
        #![trigger q.len(), q[0]]
        q.len() >= 2 && q[0] == m && q.last() == b && forall|k: int|
            0 <= k < q.len() - 1 ==> #[trigger] node_link(c, q, k);
    let r = p.drop_last() + q;
    let n = p.len() - 1;
    assert forall|k: int| 0 <= k < r.len() - 1 implies #[trigger] node_link(c, r, k) by {
        if k < n {
            assert(node_link(c, p, k));
            assert(r[k] == p[k] && r[k + 1] == p[k + 1]);
        } else {
            assert(node_link(c, q, k - n));
            assert(r[k] == q[k - n] && r[k + 1] == q[k - n + 1]);
        }
    }
    assert(r.len() >= 2 && r[0] == a && r.last() == b);
}

/// Along a chain, over any number of calls.
proof fn lemma_chain_before(c: RecordedGraph, a: int, b: int)
    requires
        forall|j: int|
            0 <= j && j + 1 < c.nodes.len() ==> #[trigger] c.edges.contains(
                (j as nat, (j + 1) as nat),
            ),
        0 <= a < b < c.nodes.len(),
    ensures
        node_before(c, a as nat, b as nat),
    decreases b - a,
{
    assert(c.edges.contains((a as nat, (a + 1) as nat)));
    lemma_edge_before(c, a as nat, (a + 1) as nat);
    if a + 1 < b {
        lemma_chain_before(c, a + 1, b);
        lemma_before_on(c, a as nat, (a + 1) as nat, b as nat);
    }
}

/// Within an op, over any number of its calls.
proof fn lemma_op_before(c: RecordedGraph, ops: OpCalls, l: Seq<LaneCall>, i: int, k: int, m: int)
    requires
        keeps_order(c, ops, l),
        0 <= i < ops.n && 0 <= k < m < ops.get(i).len(),
    ensures
        node_before(c, call_node(ops, i, k), call_node(ops, i, m)),
    decreases m - k,
{
    assert(node_before(c, call_node(ops, i, k), call_node(ops, i, k + 1))) by {
        reveal(keeps_order);
    }
    if k + 1 < m {
        lemma_op_before(c, ops, l, i, k + 1, m);
        lemma_before_on(c, call_node(ops, i, k), call_node(ops, i, k + 1), call_node(ops, i, m));
    }
}

/// Node `a` of the first `n` ops' calls is call `r.1` of op `r.0`.
proof fn lemma_node_call(ops: OpCalls, n: int, a: int) -> (r: (int, int))
    requires
        0 <= n && 0 <= a < ops.upto(n).len(),
    ensures
        0 <= r.0 < n && 0 <= r.1 < ops.get(r.0).len(),
        a == call_node(ops, r.0, r.1) && ops.upto(n)[a] == ops.get(r.0)[r.1],
    decreases n,
{
    let s = ops.upto(n - 1).len();
    if a < s {
        lemma_node_call(ops, n - 1, a)
    } else {
        (n - 1, a - s)
    }
}

/// Which calls nodes `a` and `b` are, and that `a` comes before `b` where the order puts the op of
/// the one before the op of the other.
proof fn lemma_two_nodes(c: RecordedGraph, ops: OpCalls, l: Seq<LaneCall>, a: nat, b: nat) -> (r: (
    (int, int),
    (int, int),
))
    requires
        keeps_order(c, ops, l),
        a < b < c.nodes.len(),
    ensures
        ({
            let ((i, k), (j, m)) = r;
            &&& 0 <= i <= j < ops.n && 0 <= k < ops.get(i).len() && 0 <= m < ops.get(j).len()
            &&& a == call_node(ops, i, k) && c.nodes[a as int] == ops.get(i)[k]
            &&& b == call_node(ops, j, m) && c.nodes[b as int] == ops.get(j)[m]
            &&& i == j || before(l, i, j) ==> node_before(c, a, b)
        }),
{
    let n = ops.n as int;
    assert(c.nodes == ops.upto(n)) by {
        reveal(keeps_order);
    }
    let (i, k) = lemma_node_call(ops, n, a as int);
    let (j, m) = lemma_node_call(ops, n, b as int);
    if i == j {
        lemma_op_before(c, ops, l, i, k, m);
    } else {
        if j < i {
            lemma_op_ends(ops, j, i);
        }
        if before(l, i, j) {
            assert(node_before(c, call_node(ops, i, k), call_node(ops, j, m))) by {
                reveal(keeps_order);
            }
        }
    }
    ((i, k), (j, m))
}

/// **Nothing of a graph runs beside a collective, if its order of the ops lets nothing**: what a
/// backend shows of its order, and then promises of the graph.
pub proof fn lemma_nothing_beside_a_collective(c: RecordedGraph, ops: OpCalls, l: Seq<LaneCall>)
    requires
        keeps_order(c, ops, l),
        forall|i: int, j: int, k: int, m: int|
            #![trigger ops.get(i)[k], ops.get(j)[m]]
            0 <= i < j < ops.n && 0 <= k < ops.get(i).len() && 0 <= m < ops.get(j).len() && (
            ops.get(i)[k].comm is Some || ops.get(j)[m].comm is Some) ==> before(l, i, j),
    ensures
        nothing_beside_a_collective(c),
{
    assert forall|a: nat, b: nat|
        #![trigger node_before(c, a, b)]
        a < b < c.nodes.len() && (c.nodes[a as int].comm is Some
            || c.nodes[b as int].comm is Some) implies node_before(c, a, b) by {
        let ((i, k), (j, m)) = lemma_two_nodes(c, ops, l, a, b);
        assert(ops.get(i)[k].comm is Some || ops.get(j)[m].comm is Some);
    }
    reveal(nothing_beside_a_collective);
}

/// **A graph's library calls run one after the other, if its order of the ops puts them so**: as
/// `lemma_nothing_beside_a_collective`, of the nodes that the graph marks.
pub proof fn lemma_library_calls_in_line(c: RecordedGraph, ops: OpCalls, l: Seq<LaneCall>)
    requires
        keeps_order(c, ops, l),
        forall|i: int, j: int, k: int, m: int|
            #![trigger call_node(ops, i, k), call_node(ops, j, m)]
            0 <= i < j < ops.n && 0 <= k < ops.get(i).len() && 0 <= m < ops.get(j).len()
                && c.library.contains(call_node(ops, i, k)) && c.library.contains(
                call_node(ops, j, m),
            ) ==> before(l, i, j),
    ensures
        library_calls_in_line(c),
{
    assert forall|a: nat, b: nat|
        #![trigger node_before(c, a, b)]
        a < b < c.nodes.len() && c.library.contains(a) && c.library.contains(b) implies node_before(
        c,
        a,
        b,
    ) by {
        let ((i, k), (j, m)) = lemma_two_nodes(c, ops, l, a, b);
        assert(c.library.contains(call_node(ops, i, k)) && c.library.contains(
            call_node(ops, j, m),
        ));
    }
    reveal(library_calls_in_line);
}

/// **A chain of the calls keeps every order**, and lets no two run at one time: what a device that
/// runs one call after the other records.
pub proof fn lemma_chain_keeps(c: RecordedGraph, ops: OpCalls, l: Seq<LaneCall>)
    requires
        c.nodes == ops.all(),
        forall|a: nat, b: nat| #[trigger]
            c.edges.contains((a, b)) ==> a < c.nodes.len() && b < c.nodes.len(),
        forall|j: int|
            0 <= j && j + 1 < c.nodes.len() ==> #[trigger] c.edges.contains(
                (j as nat, (j + 1) as nat),
            ),
    ensures
        keeps_order(c, ops, l) && nothing_beside_a_collective(c) && library_calls_in_line(c),
{
    assert(nothing_beside_a_collective(c) && library_calls_in_line(c)) by {
        assert forall|a: nat, b: nat|
            #![trigger node_before(c, a, b)]
            a < b < c.nodes.len() implies node_before(c, a, b) by {
            lemma_chain_before(c, a as int, b as int);
        }
        reveal(nothing_beside_a_collective);
        reveal(library_calls_in_line);
    }
    reveal(keeps_order);
    let n = ops.n as int;
    assert forall|i: int, j: int, k: int, m: int|
        #![trigger call_node(ops, i, k), call_node(ops, j, m)]
        0 <= i < n && 0 <= j < n && before(l, i, j) && 0 <= k < ops.get(i).len() && 0 <= m
            < ops.get(j).len() implies node_before(
        c,
        call_node(ops, i, k),
        call_node(ops, j, m),
    ) by {
        crate::device_order::lemma_before_later(l, i, j);
        lemma_op_ends(ops, i, j);
        lemma_op_ends(ops, j, n);
        lemma_chain_before(c, call_node(ops, i, k) as int, call_node(ops, j, m) as int);
    }
    assert forall|i: int, k: int|
        0 <= i < n && 0 <= k && k + 1 < ops.get(i).len() implies node_before(
        c,
        #[trigger] call_node(ops, i, k),
        call_node(ops, i, k + 1),
    ) by {
        lemma_op_ends(ops, i, n);
        lemma_chain_before(c, call_node(ops, i, k) as int, call_node(ops, i, k + 1) as int);
    }
}

} // verus!
