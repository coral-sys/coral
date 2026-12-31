//! **Which edges of a captured graph its other edges already imply.** In a capture RCCL lets each
//! collective wait for the node before it and for the collective before it. The second edge orders
//! nothing new, but ROCm hands a graph to the GPU in one piece for each run of nodes with one edge
//! in and one out, so 64 such edges cut a step's graph into about 130 pieces.
//!
//! [`needless_edges`] names edges between two calls that may be removed, and it is proved that
//! without them the same nodes run before the same ones. The driver removes them
//! (`coral_driver_ffi::gpu::VendorGraph::end_capture_without`). The check of the graph as it is
//! read back from its executable ([`super::order::check`]) does not rely on this: it still asks for
//! every edge that the order needs.
//!
//! **A graph with a typed edge keeps all its edges.** Such an edge lets the second kernel start
//! before the first has ended, so it orders nothing, and a path over it would be no reason to
//! remove a plain edge.
//!
//! The search starts where the edge starts and always goes on to the nearest node, the one of least
//! height. In a chain, which every graph that the backend captures is, this finds each edge that
//! may be removed. In another graph it can miss some, which costs only time.
#[cfg(verus_keep_ghost)]
use super::order::{lemma_edge_runs, lemma_runs_on, path, runs_before};
use super::order::GraphEdge;
use vstd::prelude::*;

verus! {

/// Edge `e` is one of `s`: the same two ends, and typed or not as there.
pub closed spec fn among(s: Seq<GraphEdge>, e: GraphEdge) -> bool {
    exists|j: int| 0 <= j < s.len() && #[trigger] s[j] == e
}

/// No edge of `es` is typed, so each orders its two ends.
pub closed spec fn all_plain(es: Seq<GraphEdge>) -> bool {
    forall|k: int| 0 <= k < es.len() ==> !(#[trigger] es[k]).typed
}

/// The driver's list of edges, each `(from, to, typed)`.
pub closed spec fn graph_of(edges: Seq<(usize, usize, bool)>) -> Seq<GraphEdge> {
    edges.map_values(|e: (usize, usize, bool)| GraphEdge { from: e.0, to: e.1, typed: e.2 })
}

/// **`s` is `es` without the edges whose numbers `out` names**, in any order: what the vendor has
/// to list after it removed them.
pub closed spec fn is_without(es: Seq<GraphEdge>, out: Seq<usize>, s: Seq<GraphEdge>) -> bool {
    &&& forall|k: usize| k < es.len() && !out.contains(k) ==> among(s, #[trigger] es[k as int])
    &&& forall|j: int| 0 <= j < s.len() ==> among(es, #[trigger] s[j])
}

/// How far edge `k` goes up in `height`.
spec fn rise(es: Seq<GraphEdge>, height: Seq<usize>, k: int) -> nat {
    let d = height[es[k].to as int] - height[es[k].from as int];
    if d > 0 {
        d as nat
    } else {
        0
    }
}

/// Edge `w[i]` is there, goes less far than edge `k`, and begins where the one before it ended.
spec fn step(es: Seq<GraphEdge>, height: Seq<usize>, k: int, w: Seq<usize>, i: int) -> bool {
    &&& w[i] < es.len()
    &&& rise(es, height, w[i] as int) < rise(es, height, k)
    &&& es[w[i] as int].from == if i == 0 {
        es[k].from
    } else {
        es[w[i - 1] as int].to
    }
}

/// The edges `w`, one after the other, lead from the start of edge `k` to its end, and each is
/// shorter than edge `k`.
spec fn way(es: Seq<GraphEdge>, height: Seq<usize>, k: int, w: Seq<usize>) -> bool {
    &&& w.len() > 0 && es[w.last() as int].to == es[k].to
    &&& forall|i: int| 0 <= i < w.len() ==> #[trigger] step(es, height, k, w, i)
}

/// A path of shorter edges leads round edge `k`.
spec fn has_way(es: Seq<GraphEdge>, height: Seq<usize>, k: int) -> bool {
    exists|w: Seq<usize>| way(es, height, k, w)
}

/// There is a way round every edge that `out` names.
spec fn all_have_ways(es: Seq<GraphEdge>, height: Seq<usize>, out: Seq<usize>) -> bool {
    forall|k: usize| #[trigger] out.contains(k) ==> has_way(es, height, k as int)
}

/// If each edge that `out` names has a way round it and edge `k` has one, so has each edge of `out`
/// with `k`.
proof fn lemma_one_more(es: Seq<GraphEdge>, height: Seq<usize>, out: Seq<usize>, k: usize)
    requires
        all_have_ways(es, height, out) && has_way(es, height, k as int),
    ensures
        all_have_ways(es, height, out.push(k)),
{
    assert forall|z: usize| #[trigger] out.push(k).contains(z) implies has_way(
        es,
        height,
        z as int,
    ) by {
        if z != k {
            let i = choose|i: int| 0 <= i < out.push(k).len() && out.push(k)[i] == z;
            assert(out[i] == z);
            assert(out.contains(z));
        }
    }
}

/// Edge `k` is still there, or edges that stayed lead round it. An edge of that way may have been
/// removed too, but it is shorter than edge `k`, so the induction ends.
proof fn lemma_detour(
    es: Seq<GraphEdge>,
    height: Seq<usize>,
    out: Seq<usize>,
    s: Seq<GraphEdge>,
    k: int,
)
    requires
        is_without(es, out, s) && all_have_ways(es, height, out) && 0 <= k < es.len() <= usize::MAX,
    ensures
        runs_before(s, es[k].from as int, es[k].to as int),
    decreases rise(es, height, k), 1nat, 0nat,
{
    if out.contains(k as usize) {
        assert(has_way(es, height, k as usize as int));
        let w = choose|w: Seq<usize>| way(es, height, k, w);
        lemma_way(es, height, out, s, k, w, (w.len() - 1) as nat);
    } else {
        assert(among(s, es[k as usize as int]));
        let j = choose|j: int| 0 <= j < s.len() && #[trigger] s[j] == es[k];
        lemma_edge_runs(s, j);
    }
}

/// `lemma_detour` for the first `i + 1` edges of the way `w` round edge `k`.
proof fn lemma_way(
    es: Seq<GraphEdge>,
    height: Seq<usize>,
    out: Seq<usize>,
    s: Seq<GraphEdge>,
    k: int,
    w: Seq<usize>,
    i: nat,
)
    requires
        is_without(es, out, s) && all_have_ways(es, height, out) && 0 <= k < es.len() <= usize::MAX,
        way(es, height, k, w) && i < w.len(),
    ensures
        runs_before(s, es[k].from as int, es[w[i as int] as int].to as int),
    decreases rise(es, height, k), 0nat, i,
{
    assert(step(es, height, k, w, i as int));
    lemma_detour(es, height, out, s, w[i as int] as int);
    if i > 0 {
        lemma_way(es, height, out, s, k, w, (i - 1) as nat);
        lemma_runs_on(
            s,
            es[k].from as int,
            es[w[i as int] as int].from as int,
            es[w[i as int] as int].to as int,
        );
    }
}

/// A path along `a` is one along `b`, if `b` leads from the start to the end of each edge of `a`.
proof fn lemma_carried(a: Seq<GraphEdge>, b: Seq<GraphEdge>, x: int, y: int, n: nat)
    requires
        forall|k: int|
            0 <= k < a.len() ==> runs_before(b, (#[trigger] a[k]).from as int, a[k].to as int),
        n > 0 && path(a, x, y, n),
    ensures
        runs_before(b, x, y),
    decreases n,
{
    reveal_with_fuel(path, 2);
    let k = choose|k: int|
        0 <= k < a.len() && (#[trigger] a[k]).from == x && path(
            a,
            a[k].to as int,
            y,
            (n - 1) as nat,
        );
    if n > 1 {
        lemma_carried(a, b, a[k].to as int, y, (n - 1) as nat);
        lemma_runs_on(b, x, a[k].to as int, y);
    }
}

/// **Without the edges that `out` names the same nodes run before the same ones.**
proof fn lemma_same_order(
    es: Seq<GraphEdge>,
    height: Seq<usize>,
    out: Seq<usize>,
    s: Seq<GraphEdge>,
    x: int,
    y: int,
)
    requires
        is_without(es, out, s) && all_have_ways(es, height, out) && es.len() <= usize::MAX,
    ensures
        runs_before(s, x, y) <==> runs_before(es, x, y),
{
    if runs_before(es, x, y) {
        assert forall|k: int| 0 <= k < es.len() implies runs_before(
            s,
            (#[trigger] es[k]).from as int,
            es[k].to as int,
        ) by {
            lemma_detour(es, height, out, s, k);
        }
        reveal(runs_before);
        let n = choose|n: nat| n > 0 && path(es, x, y, n);
        lemma_carried(es, s, x, y, n);
    }
    if runs_before(s, x, y) {
        assert forall|j: int| 0 <= j < s.len() implies runs_before(
            es,
            (#[trigger] s[j]).from as int,
            s[j].to as int,
        ) by {
            let k = choose|k: int| 0 <= k < es.len() && #[trigger] es[k] == s[j];
            lemma_edge_runs(es, k);
        }
        reveal(runs_before);
        let n = choose|n: nat| n > 0 && path(s, x, y, n);
        lemma_carried(s, es, x, y, n);
    }
}

/// Every edge joins two of the first `n` nodes.
spec fn ends_below(es: Seq<GraphEdge>, n: int) -> bool {
    forall|k: int| 0 <= k < es.len() ==> (#[trigger] es[k]).from < n && es[k].to < n
}

/// Whether [`ends_below`] and [`all_plain`] hold.
fn fits(es: &[GraphEdge], n: usize) -> (r: bool)
    ensures
        r <==> ends_below(es@, n as int) && all_plain(es@),
{
    let mut k: usize = 0;
    while k < es.len()
        invariant
            k <= es@.len() && ends_below(es@.take(k as int), n as int) && all_plain(
                es@.take(k as int),
            ),
        decreases es@.len() - k,
    {
        if es[k].from >= n || es[k].to >= n || es[k].typed {
            return false;
        }
        assert(es@.take(k as int + 1) =~= es@.take(k as int).push(es@[k as int]));
        k += 1;
    }
    assert(es@.take(k as int) =~= es@);
    true
}

/// The next edge on the way round edge `k`, which goes from `a` to `b`. Of the edges from `at` up
/// to a node below `b`, or to `b` itself once `at` is no longer `a`, it is the one whose end is the
/// lowest.
fn next_on(es: &[GraphEdge], height: &[usize], k: usize, at: usize) -> (r: Option<usize>)
    requires
        k < es@.len() && at < height@.len() && ends_below(es@, height@.len() as int),
    ensures
        r matches Some(j) ==> j < es@.len() && es@[j as int].from == at && height@[at as int]
            < height@[es@[j as int].to as int] && (height@[es@[j as int].to as int]
            < height@[es@[k as int].to as int] || (es@[j as int].to == es@[k as int].to && at
            != es@[k as int].from)),
{
    let (a, b) = (es[k].from, es[k].to);
    let mut best: Option<usize> = None;
    let mut j: usize = 0;
    while j < es.len()
        invariant
            j <= es@.len() && k < es@.len() && at < height@.len() && ends_below(
                es@,
                height@.len() as int,
            ),
            a == es@[k as int].from && b == es@[k as int].to,
            best matches Some(i) ==> i < es@.len() && es@[i as int].from == at && height@[at as int]
                < height@[es@[i as int].to as int] && (height@[es@[i as int].to as int]
                < height@[b as int] || (es@[i as int].to == b && at != a)),
        decreases es@.len() - j,
    {
        let e = es[j];
        if e.from == at && height[at] < height[e.to] && (height[e.to] < height[b] || (e.to == b
            && at != a)) {
            let nearer = match best {
                Some(i) => height[e.to] < height[es[i].to],
                None => true,
            };
            if nearer {
                best = Some(j);
            }
        }
        j += 1;
    }
    best
}

/// Whether going on from node to nearest node leads round edge `k`.
fn goes_round(es: &[GraphEdge], height: &[usize], k: usize) -> (r: bool)
    requires
        k < es@.len() && ends_below(es@, height@.len() as int),
    ensures
        r ==> has_way(es@, height@, k as int),
{
    let (a, b) = (es[k].from, es[k].to);
    let mut at = a;
    let ghost mut w: Seq<usize> = seq![];
    while height[at] < height[b]
        invariant
            k < es@.len() && ends_below(es@, height@.len() as int) && at < height@.len(),
            a == es@[k as int].from && b == es@[k as int].to && b < height@.len(),
            forall|i: int| 0 <= i < w.len() ==> #[trigger] step(es@, height@, k as int, w, i),
            w.len() == 0 ==> at == a,
            w.len() > 0 ==> at == es@[w.last() as int].to && height@[a as int] < height@[at as int],
        decreases height@[b as int] - height@[at as int],
    {
        let Some(j) = next_on(es, height, k, at) else {
            return false;
        };
        proof {
            let v = w.push(j);
            assert forall|i: int| 0 <= i < v.len() implies #[trigger] step(
                es@,
                height@,
                k as int,
                v,
                i,
            ) by {
                if i < w.len() {
                    assert(step(es@, height@, k as int, w, i));
                }
            }
            w = v;
        }
        at = es[j].to;
        if at == b {
            assert(way(es@, height@, k as int, w));
            return true;
        }
    }
    false
}

/// **The numbers of the edges between two calls that the other edges imply**, in order. `calls`
/// says which call each node belongs to. `height` should go up along the edges; where it does not,
/// an edge may stay that could be removed. An edge inside one call stays, and so does one at a node
/// of no call. When any edge is typed, all stay.
fn needless(calls: &[Option<u64>], es: &[GraphEdge], height: &[usize]) -> (out: Vec<usize>)
    ensures
        out@.len() > 0 ==> all_plain(es@),
        forall|s: Seq<GraphEdge>, x: int, y: int| #[trigger]
            is_without(es@, out@, s) ==> (#[trigger] runs_before(s, x, y) <==> runs_before(
                es@,
                x,
                y,
            )),
        forall|i: int|
            0 <= i < out@.len() ==> (#[trigger] out@[i]) < es@.len()
                && calls@[es@[out@[i] as int].from as int] is Some
                && calls@[es@[out@[i] as int].to as int] is Some
                && calls@[es@[out@[i] as int].from as int] != calls@[es@[out@[i] as int].to as int],
        forall|i: int, j: int| 0 <= i < j < out@.len() ==> out@[i] < out@[j],
{
    let mut out: Vec<usize> = Vec::new();
    if calls.len() == height.len() && fits(es, height.len()) {
        let mut k: usize = 0;
        while k < es.len()
            invariant
                k <= es@.len() && calls@.len() == height@.len() && ends_below(
                    es@,
                    height@.len() as int,
                ) && all_plain(es@),
                all_have_ways(es@, height@, out@),
                forall|i: int|
                    0 <= i < out@.len() ==> (#[trigger] out@[i]) < k
                        && calls@[es@[out@[i] as int].from as int] is Some
                        && calls@[es@[out@[i] as int].to as int] is Some
                        && calls@[es@[out@[i] as int].from as int]
                        != calls@[es@[out@[i] as int].to as int],
                forall|i: int, j: int| 0 <= i < j < out@.len() ==> out@[i] < out@[j],
            decreases es@.len() - k,
        {
            let between = match (calls[es[k].from], calls[es[k].to]) {
                (Some(c), Some(d)) => c != d,
                _ => false,
            };
            let round = between && goes_round(es, height, k);
            if round {
                let ghost old = out@;
                out.push(k);
                proof {
                    lemma_one_more(es@, height@, old, k);
                }
            }
            k += 1;
        }
    }
    let _edges = es.len();
    proof {
        assert(es@.len() == _edges);
        assert forall|s: Seq<GraphEdge>, x: int, y: int| #[trigger]
            is_without(es@, out@, s) implies (#[trigger] runs_before(s, x, y) <==> runs_before(
            es@,
            x,
            y,
        )) by {
            lemma_same_order(es@, height@, out@, s, x, y);
        }
    }
    out
}

/// `n` numbers, all 0.
fn zeros(n: usize) -> (r: Vec<usize>)
    ensures
        r@.len() == n && forall|i: int| 0 <= i < n ==> #[trigger] r@[i] == 0,
{
    let mut r: Vec<usize> = Vec::with_capacity(n);
    while r.len() < n
        invariant
            r@.len() <= n && forall|i: int| 0 <= i < r@.len() ==> #[trigger] r@[i] == 0,
        decreases n - r@.len(),
    {
        r.push(0);
    }
    r
}

/// For each of `n` nodes, how many of `es` enter it. An edge with an end that is not among them is
/// left out.
fn entered(n: usize, es: &[GraphEdge]) -> (waits: Vec<usize>)
    ensures
        waits@.len() == n,
{
    let mut waits = zeros(n);
    let mut k: usize = 0;
    while k < es.len()
        invariant
            k <= es@.len() && waits@.len() == n && forall|i: int|
                0 <= i < n ==> #[trigger] waits@[i] <= k,
        decreases es@.len() - k,
    {
        let e = es[k];
        if e.from < n && e.to < n {
            waits.set(e.to, waits[e.to] + 1);
        }
        k += 1;
    }
    waits
}

/// **A number for each of `n` nodes that goes up along every edge**, for `needless` and for
/// [`super::order::check`]. Each checks it again, so nothing is promised of it. The nodes of a
/// cycle, and those behind one, all get 0: the check refuses an edge between them.
pub fn heights(n: usize, es: &[GraphEdge]) -> (height: Vec<usize>)
    ensures
        height@.len() == n,
{
    let mut waits = entered(n, es);
    let mut height = zeros(n);
    let mut ready: Vec<usize> = Vec::new();
    let mut x: usize = 0;
    while x < n
        invariant
            x <= n && waits@.len() == n && forall|i: int|
                0 <= i < ready@.len() ==> #[trigger] ready@[i] < n,
        decreases n - x,
    {
        if waits[x] == 0 {
            ready.push(x);
        }
        x += 1;
    }
    let mut next: usize = 0;
    // Each node becomes ready at most once, so after `n` rounds none is left waiting here.
    while next < n
        invariant
            next <= n && waits@.len() == n && height@.len() == n && forall|i: int|
                0 <= i < ready@.len() ==> #[trigger] ready@[i] < n,
        decreases n - next,
    {
        let Some(at) = ready.pop() else {
            return height;
        };
        next += 1;
        height.set(at, next);
        let mut k: usize = 0;
        while k < es.len()
            invariant
                k <= es@.len() && waits@.len() == n && forall|i: int|
                    0 <= i < ready@.len() ==> #[trigger] ready@[i] < n,
            decreases es@.len() - k,
        {
            let e = es[k];
            if e.from == at && e.to < n && waits[e.to] > 0 {
                waits.set(e.to, waits[e.to] - 1);
                if waits[e.to] == 0 {
                    ready.push(e.to);
                }
            }
            k += 1;
        }
    }
    height
}

/// **The numbers of the edges between two calls that the others imply** (`needless`), of a graph as
/// the driver lists it: node `x` belongs to call `calls[x]`. For every list that holds all edges
/// that are not named and none that was not there, the same nodes run before the same ones.
pub fn needless_edges(calls: &[Option<u64>], edges: &[(usize, usize, bool)]) -> (out: Vec<usize>)
    ensures
        out@.len() > 0 ==> all_plain(graph_of(edges@)),
        forall|s: Seq<GraphEdge>, x: int, y: int| #[trigger]
            is_without(graph_of(edges@), out@, s) ==> (#[trigger] runs_before(s, x, y)
                <==> runs_before(graph_of(edges@), x, y)),
        forall|i: int|
            0 <= i < out@.len() ==> (#[trigger] out@[i]) < edges@.len()
                && calls@[edges@[out@[i] as int].0 as int] is Some
                && calls@[edges@[out@[i] as int].1 as int] is Some
                && calls@[edges@[out@[i] as int].0 as int]
                != calls@[edges@[out@[i] as int].1 as int],
        forall|i: int, j: int| 0 <= i < j < out@.len() ==> out@[i] < out@[j],
{
    let mut es: Vec<GraphEdge> = Vec::new();
    let mut k: usize = 0;
    while k < edges.len()
        invariant
            k <= edges@.len() && es@ =~= graph_of(edges@).take(k as int),
        decreases edges@.len() - k,
    {
        let (from, to, typed) = edges[k];
        es.push(GraphEdge { from, to, typed });
        k += 1;
    }
    assert(es@ =~= graph_of(edges@));
    needless(calls, &es, &heights(calls.len(), &es))
}

} // verus!
#[cfg(test)]
#[path = "needless_tests.rs"]
mod tests;
