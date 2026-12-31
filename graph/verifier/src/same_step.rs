//! No node of the model graph depends on itself within one step, nor within one group of steps:
//! `check_same_step` gives the core's `same_step_acyclic`. Along an edge on which some input reads
//! whole groups, a read of an earlier step can land in the reader's own group, so every input along
//! it counts here.
//!
//! A depth-first search follows same-step inputs from reader to source, with its own stack, so a
//! deep graph cannot overflow the thread's. A node is not seen, on the stack, or finished. A node
//! finishes when all its same-step sources have, so the order of finishing is the rank the core
//! asks for. Meeting a node on the stack is a cycle.
//!
//! Each node keeps a cursor over its inputs. When a source finishes, its reader looks at the same
//! input again, finds it finished and moves on, so the search needs no fact about why a node is on
//! the stack. The work is linear in nodes and inputs. Only acceptance is proved right; that a
//! refusal names a real cycle is tested.
use coral_graph_ir::data::*;
use coral_graph_ir::ids::*;
use crate::model_graph::*;
use coral_graph_ir::refusal::*;
use coral_graph_ir::steps::count;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// How far the search is with a node.
#[derive(Clone, Copy)]
enum Visit {
    NotSeen,
    OnStack,
    Finished,
}

spec fn nodes_ok(g: GraphData) -> bool {
    forall|b: int| 0 <= b < g.nodes@.len() ==> #[trigger] node_ok(g, b)
}

/// Input `i` of node `b` reads whole groups along edge `e`.
spec fn group_read(g: GraphData, e: u64, b: int, i: int) -> bool {
    0 <= b < g.nodes@.len() && 0 <= i < g.nodes@[b].inputs@.len()
        && g.nodes@[b].inputs@[i].pick is Group && g.nodes@[b].inputs@[i].edge == e
}

/// Some input reads whole groups along edge `e`.
spec fn groups_on(g: GraphData, e: u64) -> bool {
    exists|b: int, i: int| #[trigger] group_read(g, e, b, i)
}

/// Input `i` of node `b` can land in the current step or in its group: its window starts at offset
/// 0, or lies on an edge on which whole groups are read.
spec fn same_step(g: GraphData, b: int, i: int) -> bool {
    g.nodes@[b].inputs@[i].lo == 0 || groups_on(g, g.nodes@[b].inputs@[i].edge)
}

/// The node input `i` of node `b` reads.
spec fn source(g: GraphData, b: int, i: int) -> int {
    g.nodes@[b].inputs@[i].source.base.0 as int
}

/// `rank` strictly increases along every same-step input of the model graph (data form of
/// `ranked_by`).
spec fn ranked(g: GraphData, rank: spec_fn(int) -> nat) -> bool {
    forall|b: int, i: int|
        0 <= b < g.nodes@.len() && 0 <= i < g.nodes@[b].inputs@.len() && #[trigger] same_step(
            g,
            b,
            i,
        ) ==> rank(source(g, b, i)) < rank(b)
}

/// A rank over the data is a rank of the core's graph.
proof fn lemma_ranked(g: GraphData, rank: spec_fn(int) -> nat)
    requires
        ranked(g, rank),
    ensures
        same_step_acyclic(g.den()),
{
    reveal(same_step_acyclic);
    reveal(ranked_by);
    reveal(GraphData::den);
    let d = g.den();
    let r = |n: GraphNodeId| rank(n.base as int);
    assert forall|n: GraphNodeId, i: int|
        #![trigger d.nodes[n].inputs[i]]
        d.nodes.contains_key(n) && 0 <= i < d.nodes[n].inputs.len() && in_group(
            d,
            d.nodes[n].inputs[i].window,
        ) implies r(d.nodes[n].inputs[i].source) < r(n) by {
        let b = n.base as int;
        assert(d.nodes[n].inputs[i] == g.nodes@[b].inputs@[i].den());
        if d.nodes[n].inputs[i].window.lo != 0 {
            reveal(reads_group);
            let e = d.nodes[n].inputs[i].window.edge;
            let (m, j) = choose|m: GraphNodeId, j: int|
                #![trigger d.nodes[m].inputs[j]]
                d.nodes.contains_key(m) && 0 <= j < d.nodes[m].inputs.len()
                    && d.nodes[m].inputs[j].window.pick is Group && d.nodes[m].inputs[j].window.edge
                    == e;
            assert(d.nodes[m].inputs[j] == g.nodes@[m.base as int].inputs@[j].den());
            assert(group_read(g, g.nodes@[b].inputs@[i].edge, m.base as int, j));
        }
        assert(same_step(g, b, i));
    }
    assert(ranked_by(d, r));
}

// ---------------------------------------------------------------- The search's invariant
/// A finished node finished after each of its same-step sources.
spec fn finished_ok(g: GraphData, color: Seq<Visit>, time: Seq<nat>, clock: nat, b: int) -> bool {
    color[b] is Finished ==> {
        &&& time[b] < clock
        &&& forall|i: int|
            0 <= i < g.nodes@[b].inputs@.len() && #[trigger] same_step(g, b, i) ==> color[source(
                g,
                b,
                i,
            )] is Finished && time[source(g, b, i)] < time[b]
    }
}

/// Node `b`'s cursor is in range, an unvisited node's is 0, and the same-step sources before a
/// stacked node's cursor are finished.
spec fn cursor_ok(g: GraphData, color: Seq<Visit>, cur: Seq<usize>, b: int) -> bool {
    &&& cur[b] <= g.nodes@[b].inputs@.len()
    &&& color[b] is NotSeen ==> cur[b] == 0
    &&& color[b] is OnStack ==> forall|i: int|
        0 <= i < cur[b] && #[trigger] same_step(g, b, i) ==> color[source(g, b, i)] is Finished
}

/// Node `b` is on the stack.
spec fn on_stack(stack: Seq<usize>, b: int) -> bool {
    exists|j: int| 0 <= j < stack.len() && #[trigger] stack[j] == b
}

/// The search's invariant (opaque: the loop sees it only through the lemmas below).
#[verifier::opaque]
spec fn search_ok(
    g: GraphData,
    color: Seq<Visit>,
    cur: Seq<usize>,
    time: Seq<nat>,
    clock: nat,
    stack: Seq<usize>,
) -> bool {
    let n = g.nodes@.len();
    &&& color.len() == n
    &&& cur.len() == n
    &&& time.len() == n
    &&& forall|b: int| 0 <= b < n ==> #[trigger] finished_ok(g, color, time, clock, b)
    &&& forall|b: int| 0 <= b < n ==> #[trigger] cursor_ok(g, color, cur, b)
    &&& forall|j: int|
        0 <= j < stack.len() ==> (#[trigger] stack[j] as int) < n
            && color[stack[j] as int] is OnStack
    &&& forall|b: int| #![trigger color[b]] 0 <= b < n && color[b] is OnStack ==> on_stack(stack, b)
    &&& forall|j1: int, j2: int|
        #![trigger stack[j1], stack[j2]]
        0 <= j1 < j2 < stack.len() ==> stack[j1] != stack[j2]
}

proof fn lemma_init(g: GraphData, color: Seq<Visit>, cur: Seq<usize>, time: Seq<nat>)
    requires
        color.len() == g.nodes@.len(),
        cur.len() == g.nodes@.len(),
        time.len() == g.nodes@.len(),
        forall|x: int|
            #![trigger color[x]]
            #![trigger cur[x]]
            0 <= x < color.len() ==> color[x] is NotSeen && cur[x] == 0,
    ensures
        search_ok(g, color, cur, time, 0, Seq::empty()),
{
    reveal(search_ok);
    assert forall|b: int| 0 <= b < g.nodes@.len() implies #[trigger] cursor_ok(
        g,
        color,
        cur,
        b,
    ) by {}
    assert forall|b: int| 0 <= b < g.nodes@.len() implies #[trigger] finished_ok(
        g,
        color,
        time,
        0,
        b,
    ) by {}
}

/// Pushing an unvisited node (the source at the top's cursor, or a root on an empty stack) keeps
/// the invariant.
proof fn lemma_push(
    g: GraphData,
    color: Seq<Visit>,
    cur: Seq<usize>,
    time: Seq<nat>,
    clock: nat,
    stack: Seq<usize>,
    s: usize,
)
    requires
        search_ok(g, color, cur, time, clock, stack),
        (s as int) < g.nodes@.len(),
        color[s as int] is NotSeen,
    ensures
        search_ok(g, color.update(s as int, Visit::OnStack), cur, time, clock, stack.push(s)),
{
    reveal(search_ok);
    let n = g.nodes@.len();
    let c2 = color.update(s as int, Visit::OnStack);
    let st2 = stack.push(s);
    let l = stack.len() as int;
    assert(cursor_ok(g, color, cur, s as int));
    assert forall|b: int| 0 <= b < n implies #[trigger] finished_ok(g, c2, time, clock, b) by {
        assert(finished_ok(g, color, time, clock, b));
        if c2[b] is Finished {
            assert forall|i: int|
                0 <= i < g.nodes@[b].inputs@.len() && #[trigger] same_step(
                    g,
                    b,
                    i,
                ) implies c2[source(g, b, i)] is Finished && time[source(g, b, i)] < time[b] by {}
        }
    }
    assert forall|b: int| 0 <= b < n implies #[trigger] cursor_ok(g, c2, cur, b) by {
        assert(cursor_ok(g, color, cur, b));
        if b != s as int && c2[b] is OnStack {
            assert forall|i: int|
                0 <= i < cur[b] && #[trigger] same_step(g, b, i) implies c2[source(
                g,
                b,
                i,
            )] is Finished by {}
        }
    }
    assert forall|j: int| 0 <= j < st2.len() implies (#[trigger] st2[j] as int) < n
        && c2[st2[j] as int] is OnStack by {
        if j < l {
            assert(st2[j] == stack[j]);
        }
    }
    assert forall|b: int| #![trigger c2[b]] 0 <= b < n && c2[b] is OnStack implies on_stack(
        st2,
        b,
    ) by {
        if b == s as int {
            assert(st2[l] == s);
        } else {
            assert(color[b] is OnStack);
            let j = choose|j: int| 0 <= j < stack.len() && #[trigger] stack[j] == b;
            assert(st2[j] == stack[j]);
        }
    }
    assert forall|j1: int, j2: int|
        #![trigger st2[j1], st2[j2]]
        0 <= j1 < j2 < st2.len() implies st2[j1] != st2[j2] by {
        assert(st2[j1] == stack[j1]);
        if j2 < l {
            assert(st2[j2] == stack[j2]);
        } else {
            assert(color[stack[j1] as int] is OnStack);
        }
    }
}

/// Moving the top's cursor past a finished or earlier-step input keeps the invariant.
proof fn lemma_advance(
    g: GraphData,
    color: Seq<Visit>,
    cur: Seq<usize>,
    time: Seq<nat>,
    clock: nat,
    stack: Seq<usize>,
)
    requires
        search_ok(g, color, cur, time, clock, stack),
        stack.len() > 0,
        cur[stack.last() as int] < g.nodes@[stack.last() as int].inputs@.len(),
        same_step(g, stack.last() as int, cur[stack.last() as int] as int) ==> color[source(
            g,
            stack.last() as int,
            cur[stack.last() as int] as int,
        )] is Finished,
    ensures
        search_ok(
            g,
            color,
            cur.update(stack.last() as int, (cur[stack.last() as int] + 1) as usize),
            time,
            clock,
            stack,
        ),
{
    reveal(search_ok);
    let n = g.nodes@.len();
    let top = stack.last() as int;
    let l = stack.len() as int;
    let cur2 = cur.update(top, (cur[top] + 1) as usize);
    assert(stack[l - 1] as int == top);
    assert forall|b: int| 0 <= b < n implies #[trigger] cursor_ok(g, color, cur2, b) by {
        assert(cursor_ok(g, color, cur, b));
    }
}

/// Finishing the top, whose cursor is at its end, keeps the invariant.
proof fn lemma_finish(
    g: GraphData,
    color: Seq<Visit>,
    cur: Seq<usize>,
    time: Seq<nat>,
    clock: nat,
    stack: Seq<usize>,
)
    requires
        nodes_ok(g),
        search_ok(g, color, cur, time, clock, stack),
        stack.len() > 0,
        cur[stack.last() as int] == g.nodes@[stack.last() as int].inputs@.len(),
    ensures
        search_ok(
            g,
            color.update(stack.last() as int, Visit::Finished),
            cur,
            time.update(stack.last() as int, clock),
            clock + 1,
            stack.drop_last(),
        ),
{
    reveal(search_ok);
    let n = g.nodes@.len();
    let top = stack.last() as int;
    let l = stack.len() as int;
    let st2 = stack.drop_last();
    let c2 = color.update(top, Visit::Finished);
    let t2 = time.update(top, clock);
    assert(stack[l - 1] as int == top);
    assert(cursor_ok(g, color, cur, top));
    assert(node_ok(g, top));
    assert forall|b: int| 0 <= b < n implies #[trigger] finished_ok(g, c2, t2, clock + 1, b) by {
        assert(finished_ok(g, color, time, clock, b));
        if c2[b] is Finished {
            assert forall|i: int|
                0 <= i < g.nodes@[b].inputs@.len() && #[trigger] same_step(
                    g,
                    b,
                    i,
                ) implies c2[source(g, b, i)] is Finished && t2[source(g, b, i)] < t2[b] by {
                if b == top {
                    let x = source(g, b, i);
                    assert(g.nodes@[b].inputs@[i].source.base.0 < n);
                    assert(finished_ok(g, color, time, clock, x));
                }
            }
        }
    }
    assert forall|b: int| 0 <= b < n implies #[trigger] cursor_ok(g, c2, cur, b) by {
        assert(cursor_ok(g, color, cur, b));
        if c2[b] is OnStack {
            assert forall|i: int|
                0 <= i < cur[b] && #[trigger] same_step(g, b, i) implies c2[source(
                g,
                b,
                i,
            )] is Finished by {}
        }
    }
    assert forall|j: int| 0 <= j < st2.len() implies (#[trigger] st2[j] as int) < n
        && c2[st2[j] as int] is OnStack by {
        assert(st2[j] == stack[j]);
        assert(stack[j] != stack[l - 1]);
    }
    assert forall|b: int| #![trigger c2[b]] 0 <= b < n && c2[b] is OnStack implies on_stack(
        st2,
        b,
    ) by {
        assert(color[b] is OnStack);
        let j = choose|j: int| 0 <= j < stack.len() && #[trigger] stack[j] == b;
        assert(j != l - 1);
        assert(st2[j] == stack[j]);
    }
    assert forall|j1: int, j2: int|
        #![trigger st2[j1], st2[j2]]
        0 <= j1 < j2 < st2.len() implies st2[j1] != st2[j2] by {
        assert(st2[j1] == stack[j1]);
        assert(st2[j2] == stack[j2]);
    }
}

/// Every node finished: finishing time is a rank.
proof fn lemma_done(
    g: GraphData,
    color: Seq<Visit>,
    cur: Seq<usize>,
    time: Seq<nat>,
    clock: nat,
    stack: Seq<usize>,
)
    requires
        search_ok(g, color, cur, time, clock, stack),
        forall|x: int| 0 <= x < g.nodes@.len() ==> color[x] is Finished,
    ensures
        same_step_acyclic(g.den()),
{
    reveal(search_ok);
    let rank = |x: int| time[x];
    assert forall|b: int, i: int|
        0 <= b < g.nodes@.len() && 0 <= i < g.nodes@[b].inputs@.len() && #[trigger] same_step(
            g,
            b,
            i,
        ) implies rank(source(g, b, i)) < rank(b) by {
        assert(finished_ok(g, color, time, clock, b));
    }
    lemma_ranked(g, rank);
}

/// Ground facts of the invariant at node `b`.
proof fn lemma_at(
    g: GraphData,
    color: Seq<Visit>,
    cur: Seq<usize>,
    time: Seq<nat>,
    clock: nat,
    stack: Seq<usize>,
    b: int,
)
    requires
        search_ok(g, color, cur, time, clock, stack),
        0 <= b < g.nodes@.len(),
    ensures
        color.len() == g.nodes@.len(),
        cur.len() == g.nodes@.len(),
        cur[b] <= g.nodes@[b].inputs@.len(),
        color[b] is NotSeen ==> cur[b] == 0,
        stack.len() == 0 ==> !(color[b] is OnStack),
{
    reveal(search_ok);
    assert(cursor_ok(g, color, cur, b));
    if stack.len() == 0 && color[b] is OnStack {
        assert(on_stack(stack, b));
    }
}

/// Ground facts of the invariant at the stack's top.
proof fn lemma_top(
    g: GraphData,
    color: Seq<Visit>,
    cur: Seq<usize>,
    time: Seq<nat>,
    clock: nat,
    stack: Seq<usize>,
)
    requires
        search_ok(g, color, cur, time, clock, stack),
        stack.len() > 0,
    ensures
        color.len() == g.nodes@.len(),
        cur.len() == g.nodes@.len(),
        (stack.last() as int) < g.nodes@.len(),
        color[stack.last() as int] is OnStack,
        cur[stack.last() as int] <= g.nodes@[stack.last() as int].inputs@.len(),
{
    reveal(search_ok);
    assert(stack[stack.len() - 1] == stack.last());
    assert(cursor_ok(g, color, cur, stack.last() as int));
}

// ---------------------------------------------------------------- The search ends
/// The search's remaining work at node `b`: an unvisited node still owes its push, its inputs and
/// its finish; a stacked node owes its inputs past the cursor and its finish. Each loop turn lowers
/// the total.
spec fn work(g: GraphData, color: Seq<Visit>, cur: Seq<usize>, b: int) -> int {
    if color[b] is NotSeen {
        g.nodes@[b].inputs@.len() + 2int
    } else if color[b] is OnStack {
        g.nodes@[b].inputs@.len() - cur[b] + 1int
    } else {
        0
    }
}

/// `work` summed over nodes `0..k`.
spec fn work_sum(g: GraphData, color: Seq<Visit>, cur: Seq<usize>, k: int) -> int
    decreases k,
{
    if k <= 0 {
        0
    } else {
        work_sum(g, color, cur, k - 1) + work(g, color, cur, k - 1)
    }
}

/// Changing one node's color or cursor changes the sum by that node's change.
proof fn lemma_work_update(
    g: GraphData,
    c1: Seq<Visit>,
    u1: Seq<usize>,
    c2: Seq<Visit>,
    u2: Seq<usize>,
    i: int,
    k: int,
)
    requires
        forall|b: int| 0 <= b < k && b != i ==> c2[b] == c1[b] && u2[b] == u1[b],
    ensures
        work_sum(g, c2, u2, k) == work_sum(g, c1, u1, k) + (if 0 <= i < k {
            work(g, c2, u2, i) - work(g, c1, u1, i)
        } else {
            0
        }),
    decreases k,
{
    if k > 0 {
        lemma_work_update(g, c1, u1, c2, u2, i, k - 1);
        if k - 1 != i {
            assert(work(g, c2, u2, k - 1) == work(g, c1, u1, k - 1));
        }
    }
}

proof fn lemma_work_nonneg(g: GraphData, color: Seq<Visit>, cur: Seq<usize>, k: int)
    requires
        k <= g.nodes@.len(),
        forall|b: int| 0 <= b < g.nodes@.len() ==> #[trigger] cursor_ok(g, color, cur, b),
    ensures
        work_sum(g, color, cur, k) >= 0,
    decreases k,
{
    if k > 0 {
        lemma_work_nonneg(g, color, cur, k - 1);
        assert(cursor_ok(g, color, cur, k - 1));
    }
}

/// The search's remaining work is never negative.
proof fn lemma_work_left(
    g: GraphData,
    color: Seq<Visit>,
    cur: Seq<usize>,
    time: Seq<nat>,
    clock: nat,
    stack: Seq<usize>,
)
    requires
        search_ok(g, color, cur, time, clock, stack),
    ensures
        work_sum(g, color, cur, g.nodes@.len() as int) >= 0,
{
    reveal(search_ok);
    lemma_work_nonneg(g, color, cur, g.nodes@.len() as int);
}

/// Moving a stacked node's cursor lowers the remaining work.
proof fn lemma_work_advance(g: GraphData, c: Seq<Visit>, u: Seq<usize>, i: int)
    requires
        c.len() == g.nodes@.len(),
        u.len() == g.nodes@.len(),
        u[i] < usize::MAX,
        0 <= i < g.nodes@.len(),
        c[i] is OnStack,
        u[i] < g.nodes@[i].inputs@.len(),
    ensures
        work_sum(g, c, u.update(i, (u[i] + 1) as usize), g.nodes@.len() as int) < work_sum(
            g,
            c,
            u,
            g.nodes@.len() as int,
        ),
{
    let u2 = u.update(i, (u[i] + 1) as usize);
    assert(work(g, c, u, i) == g.nodes@[i].inputs@.len() - u[i] + 1);
    assert(work(g, c, u2, i) == g.nodes@[i].inputs@.len() - u[i]);
    lemma_work_update(g, c, u, c, u2, i, g.nodes@.len() as int);
}

/// Pushing an unvisited node lowers the remaining work.
proof fn lemma_work_push(g: GraphData, c: Seq<Visit>, u: Seq<usize>, i: int)
    requires
        c.len() == g.nodes@.len(),
        u.len() == g.nodes@.len(),
        0 <= i < g.nodes@.len(),
        c[i] is NotSeen,
        u[i] == 0,
    ensures
        work_sum(g, c.update(i, Visit::OnStack), u, g.nodes@.len() as int) < work_sum(
            g,
            c,
            u,
            g.nodes@.len() as int,
        ),
{
    assert(work(g, c, u, i) == g.nodes@[i].inputs@.len() + 2);
    assert(work(g, c.update(i, Visit::OnStack), u, i) == g.nodes@[i].inputs@.len() + 1);
    lemma_work_update(g, c, u, c.update(i, Visit::OnStack), u, i, g.nodes@.len() as int);
}

/// Finishing a stacked node whose cursor is at its end lowers the remaining work.
proof fn lemma_work_finish(g: GraphData, c: Seq<Visit>, u: Seq<usize>, i: int)
    requires
        c.len() == g.nodes@.len(),
        u.len() == g.nodes@.len(),
        0 <= i < g.nodes@.len(),
        c[i] is OnStack,
        u[i] == g.nodes@[i].inputs@.len(),
    ensures
        work_sum(g, c.update(i, Visit::Finished), u, g.nodes@.len() as int) < work_sum(
            g,
            c,
            u,
            g.nodes@.len() as int,
        ),
{
    assert(work(g, c, u, i) == 1);
    assert(work(g, c.update(i, Visit::Finished), u, i) == 0);
    lemma_work_update(g, c, u, c.update(i, Visit::Finished), u, i, g.nodes@.len() as int);
}

// ---------------------------------------------------------------- The search
/// The search's start: every node unvisited, every cursor 0.
fn start(n: usize) -> (r: (Vec<Visit>, Vec<usize>))
    ensures
        r.0@.len() == n,
        r.1@.len() == n,
        forall|x: int|
            #![trigger r.0@[x]]
            #![trigger r.1@[x]]
            0 <= x < n ==> r.0@[x] is NotSeen && r.1@[x] == 0,
{
    let mut color: Vec<Visit> = Vec::new();
    let mut cur: Vec<usize> = Vec::new();
    let mut k: usize = 0;
    while k < n
        invariant
            k <= n,
            color@.len() == k,
            cur@.len() == k,
            forall|x: int|
                #![trigger color@[x]]
                #![trigger cur@[x]]
                0 <= x < k ==> color@[x] is NotSeen && cur@[x] == 0,
        decreases n - k,
    {
        color.push(Visit::NotSeen);
        cur.push(0);
        k += 1;
    }
    (color, cur)
}

/// `e` is in the list.
fn listed(v: &[u64], e: u64) -> (r: bool)
    ensures
        r == v@.contains(e),
{
    let mut k: usize = 0;
    while k < v.len()
        invariant
            k <= v@.len(),
            forall|j: int| 0 <= j < k ==> v@[j] != e,
        decreases v@.len() - k,
    {
        if v[k] == e {
            return true;
        }
        k += 1;
    }
    false
}

/// What a list holds, a longer one that begins with it holds.
proof fn lemma_goes_on_listed(was: Seq<u64>, now: Seq<u64>)
    requires
        was.is_prefix_of(now),
    ensures
        forall|e: u64| was.contains(e) ==> now.contains(e),
{
    assert forall|e: u64| was.contains(e) implies now.contains(e) by {
        let k = choose|k: int| 0 <= k < was.len() && was[k] == e;
        assert(now[k] == e);
    }
}

/// The edges on which some input reads whole groups, each once: none in a graph of text alone.
fn group_edges(g: &GraphData) -> (v: Vec<u64>)
    ensures
        forall|e: u64| #[trigger] groups_on(*g, e) ==> v@.contains(e),
{
    let mut v: Vec<u64> = Vec::new();
    let mut b: usize = 0;
    while b < g.nodes.len()
        invariant
            b <= g.nodes@.len(),
            forall|e: u64, b2: int, i2: int| #[trigger]
                group_read(*g, e, b2, i2) && b2 < b ==> v@.contains(e),
        decreases g.nodes@.len() - b,
    {
        let inputs = &g.nodes[b].inputs;
        let mut i: usize = 0;
        while i < inputs.len()
            invariant
                b < g.nodes@.len(),
                inputs@ == g.nodes@[b as int].inputs@,
                i <= inputs@.len(),
                forall|e: u64, b2: int, i2: int| #[trigger]
                    group_read(*g, e, b2, i2) && (b2 < b || b2 == b && i2 < i) ==> v@.contains(e),
            decreases inputs@.len() - i,
        {
            let ghost was = v@;
            if matches!(inputs[i].pick, PickData::Group) && !listed(v.as_slice(), inputs[i].edge) {
                v.push(inputs[i].edge);
            }
            proof {
                lemma_goes_on_listed(was, v@);
                assert(inputs@[i as int].pick is Group ==> v@.contains(inputs@[i as int].edge)) by {
                    if v@.len() > was.len() {
                        assert(v@[was.len() as int] == inputs@[i as int].edge);
                    }
                }
            }
            i += 1;
        }
        b += 1;
    }
    v
}

/// **No same-step cycle** (module doc).
pub(crate) fn check_same_step(g: &GraphData, steps: &mut u64) -> (r: Result<(), GraphRefusal>)
    requires
        forall|b: int| 0 <= b < g.nodes@.len() ==> #[trigger] node_ok(*g, b),
    ensures
        r is Ok ==> same_step_acyclic(g.den()),
{
    let n = g.nodes.len();
    let groups = group_edges(g);
    let (mut color, mut cur) = start(n);
    let ghost mut time: Seq<nat> = Seq::new(n as nat, |x: int| 0nat);
    let ghost mut clock: nat = 0;
    let mut stack: Vec<usize> = Vec::new();
    proof {
        lemma_init(*g, color@, cur@, time);
    }
    let mut r: usize = 0;
    while r < n
        invariant
            n == g.nodes@.len(),
            nodes_ok(*g),
            forall|e: u64| #[trigger] groups_on(*g, e) ==> groups@.contains(e),
            r <= n,
            stack@.len() == 0,
            forall|x: int| 0 <= x < r ==> color@[x] is Finished,
            search_ok(*g, color@, cur@, time, clock, stack@),
        decreases n - r,
    {
        proof {
            lemma_at(*g, color@, cur@, time, clock, stack@, r as int);
        }
        count(steps, 1);
        if matches!(color[r], Visit::NotSeen) {
            proof {
                lemma_push(*g, color@, cur@, time, clock, stack@, r);
            }
            color.set(r, Visit::OnStack);
            stack.push(r);
            while !stack.is_empty()
                invariant
                    n == g.nodes@.len(),
                    nodes_ok(*g),
                    forall|e: u64| #[trigger] groups_on(*g, e) ==> groups@.contains(e),
                    r < n,
                    forall|x: int| 0 <= x < r ==> color@[x] is Finished,
                    !(color@[r as int] is NotSeen),
                    search_ok(*g, color@, cur@, time, clock, stack@),
                decreases work_sum(*g, color@, cur@, n as int),
            {
                proof {
                    lemma_work_left(*g, color@, cur@, time, clock, stack@);
                    lemma_top(*g, color@, cur@, time, clock, stack@);
                    assert(stack@[stack@.len() - 1] == stack@.last());
                }
                count(steps, 1);
                let top = stack[stack.len() - 1];
                let node = &g.nodes[top];
                let c = cur[top];
                if c >= node.inputs.len() {
                    proof {
                        lemma_finish(*g, color@, cur@, time, clock, stack@);
                        lemma_work_finish(*g, color@, cur@, top as int);
                        time = time.update(top as int, clock);
                        clock = clock + 1;
                    }
                    color.set(top, Visit::Finished);
                    stack.pop();
                    proof {
                        lemma_work_left(*g, color@, cur@, time, clock, stack@);
                    }
                    continue;
                }
                let inp = &node.inputs[c];
                let s = inp.source.base.0 as usize;
                proof {
                    assert(node_ok(*g, top as int));
                    assert(g.nodes@[top as int].inputs@[c as int] == *inp);
                    lemma_at(*g, color@, cur@, time, clock, stack@, s as int);
                }
                let done = matches!(color[s], Visit::Finished);
                let not_own_step = inp.lo != 0 && !listed(groups.as_slice(), inp.edge);
                if not_own_step || done {
                    proof {
                        lemma_advance(*g, color@, cur@, time, clock, stack@);
                        lemma_work_advance(*g, color@, cur@, top as int);
                    }
                    cur.set(top, c + 1);
                } else if matches!(color[s], Visit::OnStack) {
                    return Err(
                        refuse_node(
                            "node depends on itself within one step",
                            Some(NodeIx(top as u64)),
                            c as u64,
                        ),
                    );
                } else {
                    proof {
                        lemma_push(*g, color@, cur@, time, clock, stack@, s);
                        lemma_work_push(*g, color@, cur@, s as int);
                    }
                    color.set(s, Visit::OnStack);
                    stack.push(s);
                }
                proof {
                    lemma_work_left(*g, color@, cur@, time, clock, stack@);
                }
            }
        }
        proof {
            lemma_at(*g, color@, cur@, time, clock, stack@, r as int);
        }
        r += 1;
    }
    proof {
        lemma_done(*g, color@, cur@, time, clock, stack@);
    }
    Ok(())
}

} // verus!
