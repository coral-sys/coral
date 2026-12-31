//! **From the order of a capture's ops to its calls, and back**: [`calls_order`] lays the calls of
//! the ops on the ops' lanes, for the recording; `keeps` holds the edges between the calls that the
//! graph then has against the order of the ops (`keeps_order`).
//!
//! An op has one call or more, and they run one after the other. So [`calls_order`] needs one wait
//! an op and lane at most: the last op of the other lane that ends before it. A wrong list of waits
//! there refuses a graph and never passes one, for `keeps` asks the order of the ops itself.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::device_order::{before, directly_before};
use coral_runtime_plugin::device_order::{LaneCall, LaneOrder};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::kept_order::{
    call_node, keeps_order, lemma_before_on, lemma_edge_before, lemma_op_ends,
};
use coral_runtime_plugin::plugin::kept_order::OpCalls;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{node_before, RecordedGraph};
use vstd::prelude::*;

verus! {

/// One lane more than the last that a call of `calls` is on, and one at least.
fn lanes_of(calls: &[LaneCall]) -> (r: Option<usize>)
    ensures
        r matches Some(n) ==> forall|i: int|
            0 <= i < calls@.len() ==> (#[trigger] calls@[i]).lane < n,
{
    let mut n: usize = 1;
    let mut i: usize = 0;
    while i < calls.len()
        invariant
            i <= calls@.len() && forall|k: int| 0 <= k < i ==> (#[trigger] calls@[k]).lane < n,
        decreases calls@.len() - i,
    {
        if calls[i].lane >= n {
            n = calls[i].lane.checked_add(1)?;
        }
        i += 1;
    }
    Some(n)
}

/// The last op on `lane` that has a call and ends before op `j`.
fn last_before(ops: &LaneOrder, lens: &[usize], lane: usize, j: usize) -> (r: Option<usize>)
    requires
        ops.wf() && ops.view().len() == lens@.len() && j < lens@.len(),
    ensures
        r matches Some(i) ==> i < j && lens@[i as int] > 0,
{
    let mut i = j;
    while i > 0
        invariant
            ops.wf() && ops.view().len() == lens@.len() && i <= j < lens@.len(),
        decreases i,
    {
        i -= 1;
        if lens[i] > 0 && ops.calls()[i].lane == lane && ops.is_before(i, j) {
            return Some(i);
        }
    }
    None
}

/// The calls that the first call of op `j` waits for, where `last` names the last call of each op
/// before it and `n` calls stand before it: of each other lane one at most, and none that the op
/// before on its own lane is behind already.
fn first_waits(
    ops: &LaneOrder,
    lens: &[usize],
    lanes: usize,
    j: usize,
    last: &[usize],
    Ghost(n): Ghost<int>,
) -> (r: Vec<usize>)
    requires
        ops.wf() && ops.view().len() == lens@.len() && j < lens@.len() && last@.len() == j,
        forall|i: int| 0 <= i < j && lens@[i] > 0 ==> #[trigger] last@[i] < n,
    ensures
        forall|k: int| 0 <= k < r@.len() ==> #[trigger] r@[k] < n,
{
    let own = ops.calls()[j].lane;
    let tail = last_before(ops, lens, own, j);
    let mut r: Vec<usize> = Vec::new();
    let mut lane: usize = 0;
    while lane < lanes
        invariant
            ops.wf() && ops.view().len() == lens@.len() && j < lens@.len() && last@.len() == j,
            forall|i: int| 0 <= i < j && lens@[i] > 0 ==> #[trigger] last@[i] < n,
            tail matches Some(t) ==> t < j,
            forall|k: int| 0 <= k < r@.len() ==> #[trigger] r@[k] < n,
        decreases lanes - lane,
    {
        if lane != own {
            if let Some(i) = last_before(ops, lens, lane, j) {
                let known = match tail {
                    Some(t) => ops.is_before(i, t),
                    None => false,
                };
                if !known {
                    r.push(last[i]);
                }
            }
        }
        lane += 1;
    }
    r
}

/// **The order of the calls of ops that have `lens` calls each**, where `ops` is the order of the
/// ops: every call on its op's lane, and an op's first call behind the last call of the other
/// lanes' last ops that end before it, where the call before it on its lane is not behind them
/// already. Where `lens` is of another number of ops it is an order of no call, which no capture
/// takes.
///
/// That it keeps the order of the ops is not promised here: `keeps` asks that of the graph.
#[must_use]
pub fn calls_order(ops: &LaneOrder, lens: &[usize]) -> (r: LaneOrder)
    requires
        ops.wf(),
    ensures
        r.wf(),
{
    let calls = ops.calls();
    if calls.len() != lens.len() {
        return LaneOrder::one_lane(0);
    }
    let Some(lanes) = lanes_of(calls) else {
        return LaneOrder::one_lane(0);
    };
    let mut all = LaneOrder::new(lanes);
    // Of each op the number of its last call.
    let mut last: Vec<usize> = Vec::new();
    let mut j: usize = 0;
    while j < lens.len()
        invariant
            ops.wf() && calls@ == ops.view() && calls@.len() == lens@.len() && j <= lens@.len(),
            forall|i: int| 0 <= i < calls@.len() ==> (#[trigger] calls@[i]).lane < lanes,
            all.wf() && all.lanes() == lanes && last@.len() == j,
            forall|i: int| 0 <= i < j && lens@[i] > 0 ==> #[trigger] last@[i] < all.view().len(),
        decreases lens@.len() - j,
    {
        let lane = calls[j].lane;
        let ghost n = all.view().len();
        let mut after = first_waits(ops, lens, lanes, j, last.as_slice(), Ghost(n as int));
        let mut k: usize = 0;
        while k < lens[j]
            invariant
                j < lens@.len() && k <= lens@[j as int] && lane < lanes,
                all.wf() && all.lanes() == lanes && all.view().len() == n + k,
                forall|m: int| 0 <= m < after@.len() ==> #[trigger] after@[m] < n + k,
            decreases lens@[j as int] - k,
        {
            let e = LaneCall { lane, after };
            assert(e.fits(lanes as nat, all.view().len() as int)) by {
                reveal(LaneCall::fits);
            }
            let clock = all.clock_for(&e);
            all.add(e, clock);
            after = Vec::new();
            k += 1;
        }
        last.push(all.calls().len().saturating_sub(1));
        j += 1;
    }
    all
}

/// The edges a vector of index pairs names.
pub closed spec fn edge_set(v: Seq<(u64, u64)>) -> ISet<(nat, nat)> {
    ISet::new(
        |e: (nat, nat)|
            exists|k: int|
                0 <= k < v.len() && v[k].0 as nat == e.0 && #[trigger] v[k].1 as nat == e.1,
    )
}

/// `l` is the calls of a graph with the edges `es`: each on a lane of its own, and it waits only
/// for calls from which an edge leads to it.
spec fn from_edges(l: Seq<LaneCall>, es: Seq<(u64, u64)>) -> bool {
    &&& forall|b: int| 0 <= b < l.len() ==> (#[trigger] l[b]).lane == b
    &&& forall|b: int, k: int|
        0 <= b < l.len() && 0 <= k < l[b].after@.len() ==> edge_set(es).contains(
            (#[trigger] l[b].after@[k] as nat, b as nat),
        )
}

/// Then what ends before a call is joined to it by a path of the edges.
proof fn lemma_edge_path(l: Seq<LaneCall>, es: Seq<(u64, u64)>, c: RecordedGraph, a: int, b: int)
    requires
        from_edges(l, es) && c.edges == edge_set(es) && before(l, a, b),
    ensures
        node_before(c, a as nat, b as nat),
    decreases b - a,
{
    reveal(before);
    reveal(LaneCall::waits_for);
    let m = if directly_before(l, a, b) {
        a
    } else {
        choose|m: int| a < m < b && before(l, a, m) && #[trigger] directly_before(l, m, b)
    };
    assert(l[m].lane == m && l[b].lane == b);
    assert(l[b].waits_for(m));
    lemma_edge_before(c, m as nat, b as nat);
    if m != a {
        lemma_edge_path(l, es, c, a, m);
        lemma_before_on(c, a as nat, m as nat, b as nat);
    }
}

/// The calls from which an edge leads to call `b`.
fn into_call(edges: &[(u64, u64)], b: usize) -> (r: Vec<usize>)
    requires
        forall|k: int|
            0 <= k < edges@.len() ==> (#[trigger] edges@[k]).0 < edges@[k].1 <= usize::MAX,
    ensures
        forall|i: int|
            0 <= i < r@.len() ==> #[trigger] r@[i] < b && edge_set(edges@).contains(
                (r@[i] as nat, b as nat),
            ),
{
    let mut r: Vec<usize> = Vec::new();
    let mut k: usize = 0;
    while k < edges.len()
        invariant
            k <= edges@.len(),
            forall|k: int|
                0 <= k < edges@.len() ==> (#[trigger] edges@[k]).0 < edges@[k].1 <= usize::MAX,
            forall|i: int|
                0 <= i < r@.len() ==> #[trigger] r@[i] < b && edge_set(edges@).contains(
                    (r@[i] as nat, b as nat),
                ),
        decreases edges@.len() - k,
    {
        if edges[k].1 == b as u64 {
            assert(edges@[k as int].1 as nat == b as nat);
            r.push(edges[k].0 as usize);
        }
        k += 1;
    }
    r
}

/// **The order of `n` calls that `edges` give**, or `None` for an edge that names no call or does
/// not go to a later one.
fn order_of(edges: &[(u64, u64)], n: usize) -> (r: Option<LaneOrder>)
    ensures
        r matches Some(o) ==> o.wf() && o.view().len() == n && from_edges(o.view(), edges@)
            && forall|a: nat, b: nat| #[trigger]
            edge_set(edges@).contains((a, b)) ==> a < n && b < n,
{
    let mut k: usize = 0;
    while k < edges.len()
        invariant
            k <= edges@.len(),
            forall|i: int| 0 <= i < k ==> (#[trigger] edges@[i]).0 < edges@[i].1 < n,
        decreases edges@.len() - k,
    {
        if edges[k].0 >= edges[k].1 || edges[k].1 >= n as u64 {
            return None;
        }
        k += 1;
    }
    let mut o = LaneOrder::new(n);
    let mut b: usize = 0;
    while b < n
        invariant
            b <= n && o.wf() && o.lanes() == n && o.view().len() == b && from_edges(
                o.view(),
                edges@,
            ),
            forall|i: int| 0 <= i < edges@.len() ==> (#[trigger] edges@[i]).0 < edges@[i].1 < n,
        decreases n - b,
    {
        let e = LaneCall { lane: b, after: into_call(edges, b) };
        assert(e.fits(n as nat, b as int)) by {
            reveal(LaneCall::fits);
        }
        let c = o.clock_for(&e);
        let ghost (was, waits) = (o.view(), e.after@);
        o.add(e, c);
        proof {
            let l = o.view();
            assert forall|x: int| 0 <= x < l.len() implies (#[trigger] l[x]).lane == x by {
                if x < b {
                    assert(l[x] == was[x]);
                }
            }
            assert forall|x: int, k: int|
                0 <= x < l.len() && 0 <= k < l[x].after@.len() implies edge_set(edges@).contains(
                (#[trigger] l[x].after@[k] as nat, x as nat),
            ) by {
                if x < b {
                    assert(l[x] == was[x]);
                } else {
                    assert(l[x].after@ == waits);
                }
            }
        }
        b += 1;
    }
    Some(o)
}

/// Where each op's calls begin, and the end of the last: `None` past `usize`.
pub(crate) fn starts(lens: &[usize], Ghost(ops): Ghost<OpCalls>) -> (r: Option<Vec<usize>>)
    requires
        lens@.len() == ops.n && forall|i: int|
            0 <= i < ops.n ==> #[trigger] lens@[i] == ops.get(i).len(),
    ensures
        r matches Some(v) ==> begins(v@, ops),
{
    let mut r: Vec<usize> = vec![0];
    let mut i: usize = 0;
    assert(ops.upto(0).len() == 0);
    while i < lens.len()
        invariant
            i <= lens@.len() && r@.len() == i + 1 && lens@.len() == ops.n,
            forall|k: int| 0 <= k < ops.n ==> #[trigger] lens@[k] == ops.get(k).len(),
            forall|k: int| 0 <= k <= i ==> #[trigger] r@[k] == ops.upto(k).len(),
        decreases lens@.len() - i,
    {
        proof {
            lemma_op_ends(ops, i as int, i + 1);
        }
        assert(r@[i as int] == ops.upto(i as int).len());
        let end = r[i].checked_add(lens[i])?;
        r.push(end);
        i += 1;
    }
    Some(r)
}

/// `v` says where each op's calls begin, and at its end how many there are.
pub(crate) closed spec fn begins(v: Seq<usize>, ops: OpCalls) -> bool {
    v.len() == ops.n + 1 && forall|k: int| 0 <= k <= ops.n ==> #[trigger] v[k] == ops.upto(k).len()
}

/// The calls of each of the first `n` ops run one after the other.
spec fn ops_in_line(g: Seq<LaneCall>, at: Seq<usize>, n: int) -> bool {
    forall|i: int, x: int|
        0 <= i < n && #[trigger] at[i] <= x && x + 1 < at[i + 1] ==> #[trigger] before(g, x, x + 1)
}

/// Op `i` has no call, or op `j` has none, or the last call of `i` ends before the first of `j`
/// starts.
spec fn op_before(g: Seq<LaneCall>, at: Seq<usize>, i: int, j: int) -> bool {
    at[i] < at[i + 1] && at[j] < at[j + 1] ==> before(g, at[i + 1] - 1, at[j] as int)
}

/// [`ops_in_line`] of all.
fn in_line(g: &LaneOrder, at: &[usize]) -> (r: bool)
    requires
        g.wf() && at@.len() > 0 && forall|k: int|
            0 <= k < at@.len() ==> #[trigger] at@[k] <= g.view().len(),
    ensures
        r ==> ops_in_line(g.view(), at@, at@.len() - 1),
{
    let mut i: usize = 0;
    while i < at.len() - 1
        invariant
            g.wf() && i <= at@.len() - 1 && forall|k: int|
                0 <= k < at@.len() ==> #[trigger] at@[k] <= g.view().len(),
            ops_in_line(g.view(), at@, i as int),
        decreases at@.len() - i,
    {
        let end = at[i + 1];
        let mut x = at[i];
        while x < end && x + 1 < end
            invariant
                g.wf() && i + 1 < at@.len() && end == at@[i + 1] && end <= g.view().len()
                    && at@[i as int] <= x,
                forall|z: int|
                    at@[i as int] <= z < x && z + 1 < end ==> #[trigger] before(g.view(), z, z + 1),
            decreases end - x,
        {
            if !g.is_before(x, x + 1) {
                return false;
            }
            x += 1;
        }
        i += 1;
    }
    true
}

/// [`op_before`] wherever `order` puts one op before another.
fn ops_before(g: &LaneOrder, at: &[usize], order: &LaneOrder) -> (r: bool)
    requires
        g.wf() && order.wf() && at@.len() == order.view().len() + 1 && forall|k: int|
            0 <= k < at@.len() ==> #[trigger] at@[k] <= g.view().len(),
    ensures
        r ==> forall|i: int, j: int| #[trigger]
            before(order.view(), i, j) ==> op_before(g.view(), at@, i, j),
{
    let n = at.len() - 1;
    let mut j: usize = 0;
    while j < n
        invariant
            g.wf() && order.wf() && at@.len() == n + 1 && n == order.view().len() && j <= n,
            forall|k: int| 0 <= k < at@.len() ==> #[trigger] at@[k] <= g.view().len(),
            forall|p: int, q: int|
                0 <= p && 0 <= q < j && #[trigger] before(order.view(), p, q) ==> op_before(
                    g.view(),
                    at@,
                    p,
                    q,
                ),
        decreases n - j,
    {
        let mut i: usize = 0;
        while i < j
            invariant
                g.wf() && order.wf() && at@.len() == n + 1 && n == order.view().len() && i <= j < n,
                forall|k: int| 0 <= k < at@.len() ==> #[trigger] at@[k] <= g.view().len(),
                forall|p: int|
                    0 <= p < i && #[trigger] before(order.view(), p, j as int) ==> op_before(
                        g.view(),
                        at@,
                        p,
                        j as int,
                    ),
            decreases j - i,
        {
            if order.is_before(i, j) && at[i] < at[i + 1] && at[j] < at[j + 1] && !g.is_before(
                at[i + 1] - 1,
                at[j],
            ) {
                return false;
            }
            i += 1;
        }
        proof {
            assert forall|p: int, q: int|
                0 <= p && 0 <= q < j + 1 && #[trigger] before(order.view(), p, q) implies op_before(
                g.view(),
                at@,
                p,
                q,
            ) by {
                coral_runtime_plugin::device_order::lemma_before_later(order.view(), p, q);
            }
        }
        j += 1;
    }
    proof {
        assert forall|p: int, q: int| #[trigger] before(order.view(), p, q) implies op_before(
            g.view(),
            at@,
            p,
            q,
        ) by {
            coral_runtime_plugin::device_order::lemma_before_later(order.view(), p, q);
        }
    }
    true
}

/// Within an op, over any number of calls.
proof fn lemma_in_op(
    g: Seq<LaneCall>,
    es: Seq<(u64, u64)>,
    c: RecordedGraph,
    at: Seq<usize>,
    i: int,
    x: int,
    y: int,
)
    requires
        from_edges(g, es) && c.edges == edge_set(es) && ops_in_line(g, at, at.len() - 1) && 0 <= i
            < at.len() - 1 && at[i] <= x < y < at[i + 1],
    ensures
        node_before(c, x as nat, y as nat),
    decreases y - x,
{
    assert(before(g, x, x + 1));
    lemma_edge_path(g, es, c, x, x + 1);
    if x + 1 < y {
        lemma_in_op(g, es, c, at, i, x + 1, y);
        lemma_before_on(c, x as nat, (x + 1) as nat, y as nat);
    }
}

/// What the two looks at the calls give for the ops.
proof fn lemma_keeps(
    c: RecordedGraph,
    ops: OpCalls,
    order: Seq<LaneCall>,
    g: Seq<LaneCall>,
    es: Seq<(u64, u64)>,
    at: Seq<usize>,
)
    requires
        c.nodes == ops.all() && c.edges == edge_set(es) && g.len() == c.nodes.len() && from_edges(
            g,
            es,
        ) && begins(at, ops) && order.len() == ops.n,
        forall|a: nat, b: nat| #[trigger]
            edge_set(es).contains((a, b)) ==> a < c.nodes.len() && b < c.nodes.len(),
        ops_in_line(g, at, ops.n as int),
        forall|i: int, j: int| #[trigger] before(order, i, j) ==> op_before(g, at, i, j),
    ensures
        keeps_order(c, ops, order),
{
    reveal(keeps_order);
    let n = ops.n as int;
    assert forall|i: int, k: int|
        0 <= i < n && 0 <= k < ops.get(i).len() implies #[trigger] call_node(ops, i, k) == at[i] + k
        && at[i + 1] == at[i] + ops.get(i).len() by {
        lemma_op_ends(ops, i, i + 1);
        assert(at[i] == ops.upto(i).len() && at[i + 1] == ops.upto(i + 1).len());
    }
    assert forall|i: int, j: int, k: int, m: int|
        #![trigger call_node(ops, i, k), call_node(ops, j, m)]
        0 <= i < n && 0 <= j < n && before(order, i, j) && 0 <= k < ops.get(i).len() && 0 <= m
            < ops.get(j).len() implies node_before(
        c,
        call_node(ops, i, k),
        call_node(ops, j, m),
    ) by {
        let (x, y) = (call_node(ops, i, k), call_node(ops, j, m));
        let (e, s) = ((at[i + 1] - 1) as nat, at[j] as nat);
        assert(op_before(g, at, i, j));
        lemma_edge_path(g, es, c, e as int, s as int);
        if x != e {
            lemma_in_op(g, es, c, at, i, x as int, e as int);
            lemma_before_on(c, x, e, s);
        }
        if s != y {
            lemma_in_op(g, es, c, at, j, s as int, y as int);
            lemma_before_on(c, x, s, y);
        }
    }
    assert forall|i: int, k: int|
        0 <= i < n && 0 <= k && k + 1 < ops.get(i).len() implies node_before(
        c,
        #[trigger] call_node(ops, i, k),
        call_node(ops, i, k + 1),
    ) by {
        let x = call_node(ops, i, k) as int;
        assert(call_node(ops, i, k + 1) == x + 1);
        lemma_in_op(g, es, c, at, i, x, x + 1);
    }
}

/// **Whether `edges` between the calls of `ops` keep the order `order` of the ops.** `at` says
/// where each op's calls begin. Which of the graph's nodes are marked as a library's (`library`)
/// makes no difference to it.
///
/// The time grows with the calls times the edges, and with the square of the ops: in a release
/// build 0.7 ms for a graph of 216 calls and 44 ms for one of 1,700, about as long as the check of
/// its nodes ([`super::order::check`]). It is spent once a graph, when the server starts.
pub(crate) fn keeps(
    edges: &[(u64, u64)],
    at: &[usize],
    order: &LaneOrder,
    Ghost(ops): Ghost<OpCalls>,
    Ghost(library): Ghost<ISet<nat>>,
) -> (r: bool)
    requires
        order.wf() && order.view().len() == ops.n && begins(at@, ops),
    ensures
        r ==> keeps_order(
            RecordedGraph { nodes: ops.all(), edges: edge_set(edges@), library },
            ops,
            order.view(),
        ),
{
    let n = at[at.len() - 1];
    let ghost c = RecordedGraph { nodes: ops.all(), edges: edge_set(edges@), library };
    let Some(g) = order_of(edges, n) else {
        return false;
    };
    assert forall|k: int| 0 <= k < at@.len() implies #[trigger] at@[k] <= n by {
        if k < ops.n {
            lemma_op_ends(ops, k, ops.n as int);
        }
    }
    let r = in_line(&g, at) && ops_before(&g, at, order);
    proof {
        if r {
            lemma_keeps(c, ops, order.view(), g.view(), edges@, at@);
        }
    }
    r
}

} // verus!
#[cfg(test)]
#[path = "kept_tests.rs"]
mod tests;
