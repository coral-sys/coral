//! **A fact has its source under other names too**, if the fact and every fact that can be its
//! source name their step by a key below 0. Such a key is one of the record's own rows (`(-2, t)`,
//! `(-3, t)`), never a position in a request's chain. Nothing is said of the other keys: at those
//! the names of the two runs may differ.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::GraphNodeId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    emissions_explained::points::{entry_carried, point_carried, points_sourced},
    *,
};
#[cfg(verus_keep_ghost)]
use crate::stores::{entry_fact, entry_there};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    states_by_rows::{key_of_a_row, left_by_rows, states_named_by_rows, state_by_row},
    stores::StoreList,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::*;
use vstd::prelude::*;

verus! {

/// The two maps name the same step at each key below 0.
#[verifier::opaque]
pub open spec fn agree_below_zero(a: Names, b: Names) -> bool {
    forall|k: ItemKey|
        #![trigger a.contains_key(k)]
        #![trigger b.contains_key(k)]
        k.group < 0 ==> a.contains_key(k) == b.contains_key(k) && (a.contains_key(k) ==> a[k]
            == b[k])
}

/// Run `s` is run `r` but for the names of its records, and those agree at each key below 0.
#[verifier::opaque]
pub open spec fn renamed(r: Run, s: Run) -> bool {
    &&& s.step_graph == r.step_graph && s.invocations.len() == r.invocations.len()
    &&& forall|j: int|
        0 <= j < r.invocations.len() ==> {
            let (a, b) = (#[trigger] r.invocations[j], s.invocations[j]);
            &&& b == PlanInvocation { names: b.names, ..a }
            &&& agree_below_zero(a.names, b.names)
        }
}

/// The group of the target's key is below 0 wherever it has a value.
#[verifier::opaque]
pub open spec fn keyed_below_zero(t: TargetName) -> bool {
    forall|m: Mem, args: Args, pt: Point| #[trigger]
        eval_affine(m, args, pt, t.group) matches Some(g) ==> g < 0
}

/// **No plan names a value of node `n` by a position of a request**, in what it leaves.
#[verifier::opaque]
pub open spec fn left_below_zero(d: Deployment, n: GraphNodeId) -> bool {
    forall|p: int, y: int|
        0 <= p < d.plans.len() && 0 <= y < d.plans[p].exit.len() ==> (
        #[trigger] d.plans[p].exit[y] matches MemAssert::Stores { target, .. } ==> target.node == n
            ==> keyed_below_zero(target))
}

/// A target with a key below 0 names the same value under both maps.
proof fn lemma_same_id(m: Mem, args: Args, a: Names, b: Names, t: TargetName, pt: Point)
    requires
        agree_below_zero(a, b) && keyed_below_zero(t),
    ensures
        target_id(m, args, a, t, pt) == target_id(m, args, b, t, pt),
{
    reveal(agree_below_zero);
    reveal(keyed_below_zero);
    if let (Some(g), Some(i)) = (
        eval_affine(m, args, pt, t.group),
        eval_affine(m, args, pt, t.index),
    ) {
        let k = ItemKey { group: g, index: i };
        assert(a.contains_key(k) == b.contains_key(k));
    }
}

/// One record of the two runs.
proof fn lemma_one(r: Run, s: Run, j: int)
    requires
        renamed(r, s),
        0 <= j < r.invocations.len(),
    ensures
        s.invocations[j] == (PlanInvocation { names: s.invocations[j].names, ..r.invocations[j] }),
        agree_below_zero(s.invocations[j].names, r.invocations[j].names),
{
    reveal(renamed);
    reveal(agree_below_zero);
}

/// What no record in between stores into is the same in both runs.
proof fn lemma_same_protected(r: Run, s: Run, j: int, k: int, fp: ISet<Addr>)
    requires
        renamed(r, s) && protected(s, j, k, fp),
        0 <= j && k <= r.invocations.len(),
    ensures
        protected(r, j, k, fp),
{
    assert forall|k2: int, u: int, e: int|
        #![trigger r.invocations[k2].units[u].events[e]]
        j < k2 < k && 0 <= u < r.invocations[k2].units.len() && 0 <= e
            < r.invocations[k2].units[u].events.len() implies r.invocations[k2].units[u].events[e].stores.disjoint(
    fp) by {
        lemma_one(r, s, k2);
        assert(s.invocations[k2].units[u].events[e].stores.disjoint(fp));
    }
}

/// One point's source: point `from.2` of exit fact `from.1` of record `from.0`.
proof fn lemma_point(
    d: Deployment,
    r: Run,
    s: Run,
    at: (int, int),
    p1: Point,
    from: (int, int, Point),
)
    requires
        renamed(r, s) && point_carried(d, s, at, p1, from.0, from.1, from.2),
        0 <= from.0 < at.0 < r.invocations.len(),
        r.invocations[from.0].plan < d.plans.len() && 0 <= from.1 < exit_of(d, r, from.0).len(),
        entry_of(d, r, at.0)[at.1] matches MemAssert::Stores { target, .. } ==> keyed_below_zero(
            target,
        ) && left_below_zero(d, target.node),
    ensures
        point_carried(d, r, at, p1, from.0, from.1, from.2),
{
    reveal(point_carried);
    let (k, x) = at;
    let (j, y, p0) = from;
    lemma_one(r, s, j);
    lemma_one(r, s, k);
    let (sj, sk) = (s.invocations[j], s.invocations[k]);
    let (rj, rk) = (r.invocations[j], r.invocations[k]);
    assert(invocation_exit(sj) == invocation_exit(rj));
    assert(invocation_entry(sk) == invocation_entry(rk));
    let e = d.plans[rj.plan as int].exit[y];
    assert(e == exit_of(d, r, j)[y] && e == exit_of(d, s, j)[y]);
    let (t0, t1) = (e->Stores_target, entry_of(d, r, k)[x]->Stores_target);
    let v0 = e->Stores_view;
    assert(t0.node == t1.node);
    assert(keyed_below_zero(t0)) by {
        reveal(left_below_zero);
    }
    lemma_same_id(invocation_exit(rj), rj.args, sj.names, rj.names, t0, p0);
    lemma_same_id(invocation_entry(rk), rk.args, sk.names, rk.names, t1, p1);
    lemma_same_protected(r, s, j, k, cells_bytes(invocation_exit(rj), rj.args, p0, v0.cells));
}

/// A fact carried whole.
proof fn lemma_whole(d: Deployment, r: Run, s: Run, at: (int, int), j: int, y: int)
    requires
        renamed(r, s) && carried(d, s, j, y, at.0, at.1),
        0 <= j < at.0 < r.invocations.len(),
        r.invocations[j].plan < d.plans.len() && 0 <= y < exit_of(d, r, j).len(),
        entry_of(d, r, at.0)[at.1] matches MemAssert::Stores { target, .. } && keyed_below_zero(
            target,
        ) && left_below_zero(d, target.node),
    ensures
        carried(d, r, j, y, at.0, at.1),
{
    let (k, x) = at;
    lemma_one(r, s, j);
    lemma_one(r, s, k);
    let (sj, sk) = (s.invocations[j], s.invocations[k]);
    let (rj, rk) = (r.invocations[j], r.invocations[k]);
    let (mj, mk) = (invocation_exit(rj), invocation_entry(rk));
    assert(invocation_exit(sj) == mj && invocation_entry(sk) == mk);
    let e = d.plans[rj.plan as int].exit[y];
    assert(e == exit_of(d, r, j)[y] && e == exit_of(d, s, j)[y]);
    lemma_same_protected(r, s, j, k, footprint(mj, rj.args, e));
    assert(entry_of(d, r, k)[x] == entry_of(d, s, k)[x]);
    if e is Stores {
        let (v0, t0) = (e->Stores_view, e->Stores_target);
        let (v1, t1) = (entry_of(d, r, k)[x]->Stores_view, entry_of(d, r, k)[x]->Stores_target);
        assert(selects(mk, rj.args, sj.names, v0, t0, rk.args, sk.names, v1, t1));
        assert forall|p1: Point| #[trigger]
            in_box(rk.args, p1, v1.rank, v1.bounds) && guards_hold(
                mk,
                rk.args,
                p1,
                v1.guards,
            ) implies exists|p0: Point| #[trigger]
            point_ok(mk, rj.args, v0, p0) && (forall|c: int|
                0 <= c < v0.cells.len() ==> #[trigger] cell_addr(mk, rk.args, p1, v1.cells[c])
                    == cell_addr(mk, rj.args, p0, v0.cells[c])) && eval_linear(rk.args, p1, v1.lane)
                == eval_linear(rj.args, p0, v0.lane) && target_id(mk, rk.args, rk.names, t1, p1)
                == target_id(mk, rj.args, rj.names, t0, p0) && target_id(
                mk,
                rj.args,
                rj.names,
                t0,
                p0,
            ) is Some by {
            let p0 = choose|p0: Point| #[trigger]
                point_ok(mk, rj.args, v0, p0) && (forall|c: int|
                    0 <= c < v0.cells.len() ==> #[trigger] cell_addr(mk, rk.args, p1, v1.cells[c])
                        == cell_addr(mk, rj.args, p0, v0.cells[c])) && eval_linear(
                    rk.args,
                    p1,
                    v1.lane,
                ) == eval_linear(rj.args, p0, v0.lane) && target_id(mk, rk.args, sk.names, t1, p1)
                    == target_id(mk, rj.args, sj.names, t0, p0) && target_id(
                    mk,
                    rj.args,
                    sj.names,
                    t0,
                    p0,
                ) is Some;
            assert(t0.node == t1.node);
            assert(keyed_below_zero(t0)) by {
                reveal(left_below_zero);
            }
            lemma_same_id(mk, rj.args, sj.names, rj.names, t0, p0);
            lemma_same_id(mk, rk.args, sk.names, rk.names, t1, p1);
        }
    }
}

/// A fact carried point by point.
proof fn lemma_points(d: Deployment, r: Run, s: Run, k: int, x: int)
    requires
        renamed(r, s) && points_sourced(d, s, k, x),
        0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len(),
        forall|j: int| 0 <= j < k ==> (#[trigger] r.invocations[j]).plan < d.plans.len(),
        entry_of(d, r, k)[x] matches MemAssert::Stores { target, .. } && keyed_below_zero(target)
            && left_below_zero(d, target.node),
    ensures
        points_sourced(d, r, k, x),
{
    lemma_one(r, s, k);
    let rk = r.invocations[k];
    let view = entry_of(d, r, k)[x]->Stores_view;
    assert(entry_of(d, s, k)[x] == entry_of(d, r, k)[x]);
    assert(invocation_entry(s.invocations[k]) == invocation_entry(rk));
    let sk = s.invocations[k];
    assert(sk.args == rk.args && sk.plan == rk.plan);
    reveal(points_sourced);
    assert forall|p1: Point| #[trigger]
        in_box(rk.args, p1, view.rank, view.bounds) && guards_hold(
            invocation_entry(rk),
            rk.args,
            p1,
            view.guards,
        ) implies exists|j: int, y: int, p0: Point|
        0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] point_carried(
            d,
            r,
            (k, x),
            p1,
            j,
            y,
            p0,
        ) by {
        assert(in_box(sk.args, p1, view.rank, view.bounds));
        let (j, y, p0) = choose|j: int, y: int, p0: Point|
            0 <= j < k && 0 <= y < exit_of(d, s, j).len() && #[trigger] point_carried(
                d,
                s,
                (k, x),
                p1,
                j,
                y,
                p0,
            );
        lemma_one(r, s, j);
        lemma_point(d, r, s, (k, x), p1, (j, y, p0));
    }
}

/// **An entry fact that has its source in run `s` has it in run `r`**, which differs from `s` in
/// the names of its records alone, if the fact names its step by a key below 0 and no plan leaves a
/// value of the same node under a position of a request. This is all that a proof about run `s`
/// gives for run `r`: the two maps of names are not said to be equal.
pub proof fn lemma_sourced_renamed(d: Deployment, r: Run, s: Run, k: int, x: int)
    requires
        renamed(r, s) && entry_sourced(d, s, k, x),
        0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len(),
        forall|j: int| 0 <= j < k ==> (#[trigger] r.invocations[j]).plan < d.plans.len(),
        entry_of(d, r, k)[x] matches MemAssert::Stores { target, .. } && keyed_below_zero(target)
            && left_below_zero(d, target.node),
    ensures
        entry_sourced(d, r, k, x),
{
    lemma_one(r, s, k);
    let (rk, sk) = (r.invocations[k], s.invocations[k]);
    let a = entry_of(d, r, k)[x];
    let (view, target) = (a->Stores_view, a->Stores_target);
    assert(entry_of(d, s, k)[x] == a && invocation_entry(sk) == invocation_entry(rk));
    if is_ingress_assert(d, a) && arrives(d, s, k, a) {
        assert(arrives(d, r, k, a)) by {
            assert forall|pt: Point| #[trigger]
                point_ok(invocation_entry(rk), rk.args, view, pt) implies target_id(
                invocation_entry(rk),
                rk.args,
                rk.names,
                target,
                pt,
            ) == target_id(invocation_entry(rk), rk.args, sk.names, target, pt) by {
                lemma_same_id(invocation_entry(rk), rk.args, sk.names, rk.names, target, pt);
            }
        }
    } else {
        reveal(entry_carried);
        assert(entry_carried(d, s, k, x));
        if points_sourced(d, s, k, x) {
            lemma_points(d, r, s, k, x);
        } else {
            let (j, y) = choose|j: int, y: int|
                0 <= j < k && 0 <= y < exit_of(d, s, j).len() && #[trigger] carried(
                    d,
                    s,
                    j,
                    y,
                    k,
                    x,
                );
            lemma_one(r, s, j);
            lemma_whole(d, r, s, (k, x), j, y);
        }
    }
}

/// The start's word about a key is the one that the carry asks.
proof fn lemma_key_of_a_row(t: TargetData)
    requires
        key_of_a_row(t),
    ensures
        keyed_below_zero(t.den()),
{
    reveal(keyed_below_zero);
    let g = t.den().group;
    assert(g.linear.terms.len() == 0 && g.linear.stride_terms.len() == 0 && g.words.len() == 0);
    assert forall|m: Mem, args: Args, pt: Point| #[trigger]
        eval_affine(m, args, pt, g) is Some implies eval_affine(m, args, pt, g)->0 < 0 by {
        assert(eval_linear(args, pt, g.linear) == Some(g.linear.constant + 0 + 0));
        assert(sum_words(m, args, pt, g.words, g.words.len()) == Some(0int));
    }
}

/// **A fact about a state that has its source in run `s` has it in run `r`**, where the start found
/// that every value of a state is named by a row of its record.
pub proof fn lemma_state_sourced_renamed<S: StoreList>(
    d: DeploymentData,
    r: Run,
    s: Run,
    k: nat,
    at: (int, int),
)
    requires
        states_named_by_rows::<S>(d) && renamed(r, s),
        entry_there(d, r, k, at) && S::knows(entry_fact(d, r, at)),
        forall|j: int| 0 <= j <= k ==> (#[trigger] r.invocations[j]).plan < d.plans@.len(),
        entry_sourced(d.den(), s, at.0, at.1),
    ensures
        entry_sourced(d.den(), r, at.0, at.1),
{
    let (dd, m, x) = (d.den(), at.0, at.1);
    let q = r.invocations[m].plan as int;
    let a = d.plans@[q].entry@[x];
    assert(state_by_row::<S>(d, a)) by {
        reveal(states_named_by_rows);
    }
    reveal(PlanData::den);
    reveal(AssertData::den);
    assert(entry_of(dd, r, m)[x] == a.den());
    let t = a->Stores_target;
    assert(a.den()->Stores_target == t.den());
    lemma_key_of_a_row(t);
    assert(left_below_zero(dd, t.den().node)) by {
        reveal(left_below_zero);
        reveal(left_by_rows);
        assert forall|p: int, y: int|
            0 <= p < dd.plans.len() && 0 <= y < dd.plans[p].exit.len() implies (
        #[trigger] dd.plans[p].exit[y] matches MemAssert::Stores { target, .. } ==> target.node
            == t.den().node ==> keyed_below_zero(target)) by {
            let e = d.plans@[p].exit@[y];
            assert(dd.plans[p].exit[y] == e.den());
            if let AssertData::Stores { target, .. } = e {
                if target.node.den() == t.node.den() {
                    lemma_key_of_a_row(target);
                }
            }
        }
    }
    lemma_sourced_renamed(dd, r, s, m, x);
}

} // verus!
