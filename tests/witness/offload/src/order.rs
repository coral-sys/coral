//! What is ordered in the run: by the two queues, by the two waits on the card, and by chains of
//! them. Four pairs are not: (1, 2), (2, 3), (2, 5) and (4, 5).
#[cfg(verus_keep_ghost)]
use super::deploy::*;
#[cfg(verus_keep_ghost)]
use super::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Record `j` waits for record `i`: they are on one queue, or `j` waits for `i` on the card.
pub open spec fn edge(i: int, j: int) -> bool {
    0 <= i < j < 6 && (queue_of(i) == queue_of(j) || waited(j) == Some(i))
}

/// Record `i` ends before record `j` starts.
pub open spec fn before(i: int, j: int) -> bool {
    0 <= i < j < 6 && !(i == 1 && j == 2) && !(i == 2 && j == 3) && !(i == 2 && j == 5) && !(i == 4
        && j == 5)
}

/// Where no wait joins the two, one record stands between them.
spec fn between(i: int, j: int) -> int {
    if i == 0 {
        1
    } else {
        3
    }
}

proof fn lemma_steps(i: int, j: int, k: int)
    ensures
        edge(i, j) ==> before(i, j),
        before(i, j) && edge(j, k) ==> before(i, k),
        before(i, j) && !edge(i, j) ==> edge(i, between(i, j)) && edge(between(i, j), j),
{
    if 0 <= i < 6 && 0 <= j < 6 && 0 <= k < 6 {
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5);
        assert(j == 0 || j == 1 || j == 2 || j == 3 || j == 4 || j == 5);
        assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5);
    }
}

/// **The waits of the log are the edges**, and no others.
pub proof fn lemma_waits(e: EventRef, x: DeviceId, e2: EventRef, y: DeviceId)
    ensures
        waits_for(page_run().logs, (e, x), (e2, y)) <==> x == card() && y == card() && edge(
            e.step as int,
            e2.step as int,
        ) && e == ref_of(e.step as int) && e2 == ref_of(e2.step as int),
{
    let logs = page_run().logs;
    lemma_log();
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(host_seen_wait);
    let (i, j) = (e.step as int, e2.step as int);
    if x == card() && y == card() && edge(i, j) && e == ref_of(i) && e2 == ref_of(j) {
        assert(logs[card()][i] == entry_at(i) && logs[card()][j] == entry_at(j));
        assert(logged(logs, card(), i, e) && logged(logs, card(), j, e2));
        if waited(j) == Some(i) {
            assert(entry_waits(logs[card()][j]).contains(Wait::Device(e, card())));
        }
    }
    assert forall|n: int| logs.contains_key(y) && 0 <= n < logs[y].len() implies entry_saw(
        #[trigger] logs[y][n],
    ) == ISet::<EventRef>::empty() && entry_edges(logs[y][n]) == ISet::<
        (EventRef, EventRef),
    >::empty() && entry_waits(logs[y][n]) == waits_of(n) && entry_stream(logs[y][n]) == Some(
        queue_of(n),
    ) by {
        assert(logs[y][n] == entry_at(n));
    }
}

/// The same of the fences.
pub proof fn lemma_fences(e: EventRef, e2: EventRef)
    ensures
        run_fences(page_run()).contains((e, e2)) <==> edge(e.step as int, e2.step as int) && e
            == ref_of(e.step as int) && e2 == ref_of(e2.step as int),
        run_fences(page_run()) == submitted_waits(page_run().logs),
{
    let r = page_run();
    reveal(run_fences);
    reveal(submitted_waits);
    let p = (e, e2);
    if run_fences(r).contains(p) {
        let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger]
            waits_for(r.logs, (p.0, x), (p.1, y));
        lemma_waits(e, x, e2, y);
    }
    lemma_waits(e, card(), e2, card());
    if edge(e.step as int, e2.step as int) && e == ref_of(e.step as int) && e2 == ref_of(
        e2.step as int,
    ) {
        assert(waits_for(r.logs, (p.0, card()), (p.1, card())));
    }
}

/// A happens-before edge is an edge.
pub proof fn lemma_edge(i: int, j: int)
    requires
        0 <= i < 6 && 0 <= j < 6,
    ensures
        hb_edge(offload(), run_fences(page_run()), page_run().trace.ops[i], page_run().trace.ops[j])
            <==> edge(i, j),
{
    lemma_shape(i);
    lemma_shape(j);
    lemma_plan(i);
    lemma_fences(ref_of(i), ref_of(j));
    if op_at(i).step == op_at(j).step {
        assert(i == j);
    }
}

proof fn lemma_chain(path: Seq<int>, k: int)
    requires
        1 <= k < path.len(),
        forall|i: int| 0 <= i < path.len() ==> 0 <= #[trigger] path[i] < 6,
        forall|i: int|
            #![trigger path[i]]
            0 <= i < path.len() - 1 ==> hb_edge(
                offload(),
                run_fences(page_run()),
                page_run().trace.ops[path[i]],
                page_run().trace.ops[path[i + 1]],
            ),
    ensures
        before(path[0], path[k]),
    decreases k,
{
    let (i, j) = (path[k - 1], path[k]);
    assert(path[(k - 1) + 1] == j);
    lemma_edge(i, j);
    lemma_steps(i, j, j);
    if k > 1 {
        lemma_chain(path, k - 1);
        lemma_steps(path[0], i, j);
    }
}

/// What happens before a record is an earlier one that a chain of edges joins to it.
proof fn lemma_hb_is_before(i: int, j: int)
    requires
        hb(offload(), run_fences(page_run()), page_run().trace, i, j),
    ensures
        before(i, j),
{
    let (d, r) = (offload(), page_run());
    let f = run_fences(r);
    lemma_shape(0);
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == j && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                d,
                f,
                r.trace.ops[path[k]],
                r.trace.ops[path[k + 1]],
            ));
    lemma_chain(path, path.len() - 1);
}

/// A list of records, each joined to the next by an edge, orders its ends.
proof fn lemma_path(path: Seq<int>)
    requires
        path.len() >= 2,
        forall|k: int| 0 <= k < path.len() ==> 0 <= #[trigger] path[k] < 6,
        forall|k: int| #![trigger path[k]] 0 <= k < path.len() - 1 ==> edge(path[k], path[k + 1]),
    ensures
        hb(offload(), run_fences(page_run()), page_run().trace, path[0], path.last()),
{
    let ops = page_run().trace.ops;
    lemma_shape(0);
    assert forall|k: int| #![trigger path[k]] 0 <= k < path.len() - 1 implies hb_edge(
        offload(),
        run_fences(page_run()),
        ops[path[k]],
        ops[path[k + 1]],
    ) by {
        lemma_edge(path[k], path[k + 1]);
    }
}

/// **What happens before what.**
pub proof fn lemma_hb_iff_ends_before(i: int, j: int)
    ensures
        hb(offload(), run_fences(page_run()), page_run().trace, i, j) <==> before(i, j),
{
    hide(hb);
    if hb(offload(), run_fences(page_run()), page_run().trace, i, j) {
        lemma_hb_is_before(i, j);
    }
    if before(i, j) {
        lemma_steps(i, j, j);
        if edge(i, j) {
            lemma_path(seq![i, j]);
        } else {
            lemma_path(seq![i, between(i, j), j]);
        }
    }
}

/// No plan has an edge.
proof fn lemma_no_edges()
    ensures
        plan_edges_logged(offload(), page_run()),
{
    let (d, r) = (offload(), page_run());
    reveal(plan_edges_logged);
    assert forall|e1: EventRef, e2: EventRef| !#[trigger] plan_edge(d, r, e1, e2) by {
        if plan_edge(d, r, e1, e2) {
            lemma_only_refs(e2);
            lemma_ref(e2.step as int);
            lemma_plan(e2.step as int);
            lemma_shape(e2.step as int);
        }
    }
}

/// **Every order that is asked is a chain of the log's waits.**
pub proof fn lemma_waited()
    ensures
        waits_cover_hb(offload(), page_run()),
        fences_forward(page_run()),
{
    let (d, r) = (offload(), page_run());
    lemma_no_edges();
    lemma_shape(0);
    lemma_fences(ref_of(0), ref_of(0));
    assert(ordered_parts_have_waits(d, r)) by {
        reveal(ordered_parts_have_waits);
        assert forall|i: int, i2: int, d1: DeviceId, d2: DeviceId|
            0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] hb(
                d,
                submitted_waits(r.logs),
                r.trace,
                i,
                i2,
            ) && parts(d, r, op_ref(r.trace.ops[i])).contains(d1) && parts(
                d,
                r,
                op_ref(r.trace.ops[i2]),
            ).contains(d2) && #[trigger] order_meet(
                d,
                r,
                (op_ref(r.trace.ops[i]), d1),
                (op_ref(r.trace.ops[i2]), d2),
            ) implies part_path(
            r.logs,
            (op_ref(r.trace.ops[i]), d1),
            (op_ref(r.trace.ops[i2]), d2),
        ) by {
            lemma_shape(i);
            lemma_shape(i2);
            lemma_ref(i);
            lemma_ref(i2);
            lemma_hb_iff_ends_before(i, i2);
            lemma_part_path(i, i2);
        }
    }
    assert forall|e: EventRef, e2: EventRef| #[trigger]
        run_fences(r).contains((e, e2)) implies ref_lt(e, e2) by {
        lemma_fences(e, e2);
    }
}

proof fn lemma_part_path(i: int, j: int)
    requires
        before(i, j),
    ensures
        part_path(page_run().logs, (ref_of(i), card()), (ref_of(j), card())),
{
    let logs = page_run().logs;
    let (a, b) = ((ref_of(i), card()), (ref_of(j), card()));
    lemma_steps(i, j, j);
    if edge(i, j) {
        lemma_waits(a.0, a.1, b.0, b.1);
        let p = seq![a, b];
        assert(part_link(logs, p, 0));
        assert(p.len() == 2 && p[0] == a && p.last() == b);
    } else {
        let m = (ref_of(between(i, j)), card());
        lemma_waits(a.0, a.1, m.0, m.1);
        lemma_waits(m.0, m.1, b.0, b.1);
        let p = seq![a, m, b];
        assert(part_link(logs, p, 0) && part_link(logs, p, 1));
        assert(p.len() == 3 && p[0] == a && p.last() == b);
    }
}

} // verus!
