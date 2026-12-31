//! Proofs about what `coral_spec::execution::run::emissions_explained::points` defines, and what
//! only they name.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
use coral_spec::execution::run::emissions_explained::points::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::frame_proof::{
    lemma_affine_agree, lemma_cells_at_agree, lemma_guards_agree, lemma_read_agree,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::carry_proof::{lemma_agree_sub, lemma_invocations_keep};
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

mod retained_controls;

verus! {

/// What `entry_carried` gives, by kind of fact.
pub proof fn lemma_entry_carried(d: Deployment, r: Run, k: int, x: int)
    requires
        entry_carried(d, r, k, x),
    ensures
        (entry_of(d, r, k)[x] is Stores && points_sourced(d, r, k, x)) || exists|j: int, y: int|
            0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(d, r, j, y, k, x),
{
    reveal(entry_carried);
}

/// An entry fact carried whole from one earlier exit fact is carried.
pub proof fn lemma_whole_carry(d: Deployment, r: Run, j: int, y: int, k: int, x: int)
    requires
        0 <= j < k,
        0 <= y < exit_of(d, r, j).len(),
        carried(d, r, j, y, k, x),
    ensures
        entry_carried(d, r, k, x),
{
    reveal(entry_carried);
}

/// A sourced integer entry fact of a later invocation is carried whole (it is no ingress, and only
/// invocation 0 takes startup facts).
pub proof fn lemma_entry_int(d: Deployment, r: Run, k: int, x: int)
    requires
        0 < k,
        entry_sourced(d, r, k, x),
        !(entry_of(d, r, k)[x] is Stores),
    ensures
        exists|j: int, y: int|
            0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(d, r, j, y, k, x),
{
    assert(!is_ingress_assert(d, entry_of(d, r, k)[x]));
    lemma_entry_carried(d, r, k, x);
}

/// Every `Stores` entry fact of a reachable run is sourced point by point (`points_sourced`), but
/// for a leaf's fact that arrives at the invocation (`arrives`).
///
/// Instantiated per `(k, x)` so callers can quantify over retained entries without unfolding
/// `reachable` or `runtime_ok` directly.
pub proof fn lemma_reachable_points_sourced(sem: Sem, d: Deployment, r: Run, k: int, x: int)
    requires
        reachable(sem, d, r),
        0 <= k < r.invocations.len(),
        0 <= x < entry_of(d, r, k).len(),
        entry_of(d, r, k)[x] is Stores,
        !(is_ingress_assert(d, entry_of(d, r, k)[x]) && arrives(d, r, k, entry_of(d, r, k)[x])),
    ensures
        points_sourced(d, r, k, x),
{
    reveal(reachable);
    assert(entry_sourced(d, r, k, x));
    lemma_entry_carried(d, r, k, x);
    if !points_sourced(d, r, k, x) {
        let (j, y) = choose|j: int, y: int|
            0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(d, r, j, y, k, x);
        lemma_carried_points(d, r, j, y, k, x);
    }
}

// ---------------------------------------------------------------- One point carries its element
/// Two points that read the same cells (same addresses and widths), with the same codec and lane,
/// decode the same element on memories that agree on those cells' bytes.
proof fn lemma_scalar_same(cx: CodecEnv, p0: (Mem, Args, View, Point), p1: (Mem, Args, View, Point))
    requires
        p1.2.codec == p0.2.codec,
        p1.2.cells.len() == p0.2.cells.len(),
        eval_linear(p1.1, p1.3, p1.2.lane) == eval_linear(p0.1, p0.3, p0.2.lane),
        forall|c: int|
            0 <= c < p0.2.cells.len() ==> #[trigger] p1.2.cells[c].dtype == p0.2.cells[c].dtype
                && cell_addr(p1.0, p1.1, p1.3, p1.2.cells[c]) == cell_addr(
                p0.0,
                p0.1,
                p0.3,
                p0.2.cells[c],
            ),
        agree_on(p0.0, p1.0, cells_bytes(p0.0, p0.1, p0.3, p0.2.cells)),
    ensures
        view_scalar(cx, p1.0, p1.1, p1.2, p1.3) == view_scalar(cx, p0.0, p0.1, p0.2, p0.3),
{
    let (m0, a0, v0, q0) = p0;
    let (m1, a1, v1, q1) = p1;
    assert forall|c: int| 0 <= c < v0.cells.len() implies #[trigger] cell_value(
        m1,
        a1,
        q1,
        v1.cells[c],
    ) == cell_value(m0, a0, q0, v0.cells[c]) by {
        assert(v1.cells[c].dtype == v0.cells[c].dtype);
        if let Some(a) = cell_addr(m0, a0, q0, v0.cells[c]) {
            let w = v0.cells[c].dtype.width;
            assert forall|z: Addr| #[trigger] byte_range(a, w).contains(z) implies cells_bytes(
                m0,
                a0,
                q0,
                v0.cells,
            ).contains(z) by {
                assert(cell_bytes(m0, a0, q0, v0.cells[c]).contains(z));
            }
            lemma_agree_sub(m0, m1, cells_bytes(m0, a0, q0, v0.cells), byte_range(a, w));
            lemma_read_agree(m0, m1, a, w);
        }
    }
    let c0 = forall|c: int|
        0 <= c < v0.cells.len() ==> (#[trigger] cell_value(m0, a0, q0, v0.cells[c])) is Some;
    let c1 = forall|c: int|
        0 <= c < v1.cells.len() ==> (#[trigger] cell_value(m1, a1, q1, v1.cells[c])) is Some;
    if c0 {
        assert forall|c: int| 0 <= c < v1.cells.len() implies (#[trigger] cell_value(
            m1,
            a1,
            q1,
            v1.cells[c],
        )) is Some by {
            assert(cell_value(m1, a1, q1, v1.cells[c]) == cell_value(m0, a0, q0, v0.cells[c]));
        }
        let s0 = Seq::new(v0.cells.len(), |c: int| cell_value(m0, a0, q0, v0.cells[c]).unwrap());
        let s1 = Seq::new(v1.cells.len(), |c: int| cell_value(m1, a1, q1, v1.cells[c]).unwrap());
        assert forall|c: int| 0 <= c < v0.cells.len() implies s0[c] == s1[c] by {
            assert(cell_value(m1, a1, q1, v1.cells[c]) == cell_value(m0, a0, q0, v0.cells[c]));
        }
        assert(s0 =~= s1);
    } else if c1 {
        assert forall|c: int| 0 <= c < v0.cells.len() implies (#[trigger] cell_value(
            m0,
            a0,
            q0,
            v0.cells[c],
        )) is Some by {
            assert(cell_value(m1, a1, q1, v1.cells[c]) == cell_value(m0, a0, q0, v0.cells[c]));
        }
    }
}

/// A sourced point stores its element at the later invocation's entry: the earlier exit fact stores
/// it at `pt0` (`holds` at invocation `j`'s exit), the cells' bytes are unchanged since, and the
/// two points read the same cells and name the same element. A faulted value constrains no byte on
/// either side.
proof fn lemma_point_stores(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    at: (int, int),
    pt1: Point,
    src: (int, int, Point),
    env: Env,
)
    requires
        run_wf(d, r),
        device_trace_submits_ok(d, r),
        0 <= src.0 < at.0 < r.invocations.len(),
        0 <= src.1 < exit_of(d, r, src.0).len(),
        0 <= at.1 < entry_of(d, r, at.0).len(),
        point_carried(d, r, at, pt1, src.0, src.1, src.2),
        holds(
            cx,
            invocation_exit(r.invocations[src.0]),
            r.invocations[src.0].args,
            r.invocations[src.0].names,
            exit_of(d, r, src.0)[src.1],
            env,
        ),
    ensures
        ({
            let sk = r.invocations[at.0];
            let a1 = entry_of(d, r, at.0)[at.1];
            &&& target_id(invocation_entry(sk), sk.args, sk.names, a1->Stores_target, pt1) is Some
            &&& stores_at(
                cx,
                invocation_entry(sk),
                sk.args,
                sk.names,
                a1->Stores_view,
                a1->Stores_target,
                env,
                pt1,
            )
        }),
{
    reveal(point_carried);
    let (k, x) = at;
    let (j, y, pt0) = src;
    let sj = r.invocations[j];
    let sk = r.invocations[k];
    let mj = invocation_exit(sj);
    let mk = invocation_entry(sk);
    let v0 = exit_of(d, r, j)[y]->Stores_view;
    let t0 = exit_of(d, r, j)[y]->Stores_target;
    let v1 = entry_of(d, r, k)[x]->Stores_view;
    let t1 = entry_of(d, r, k)[x]->Stores_target;
    lemma_invocations_keep(d, r, j, k, cells_bytes(mj, sj.args, pt0, v0.cells));
    assert(in_box(sj.args, pt0, v0.rank, v0.bounds) && guards_hold(mj, sj.args, pt0, v0.guards));
    lemma_scalar_same(cx, (mj, sj.args, v0, pt0), (mk, sk.args, v1, pt1));
}

/// **A stored entry fact sourced point by point holds at its invocation's entry**, given that every
/// earlier invocation's exit facts hold at that invocation's exit.
pub proof fn lemma_points_carry(cx: CodecEnv, d: Deployment, r: Run, k: int, x: int, env: Env)
    requires
        run_wf(d, r),
        device_trace_submits_ok(d, r),
        0 <= k < r.invocations.len(),
        0 <= x < entry_of(d, r, k).len(),
        points_sourced(d, r, k, x),
        forall|j: int, y: int|
            0 <= j < k && 0 <= y < exit_of(d, r, j).len() ==> #[trigger] holds(
                cx,
                invocation_exit(r.invocations[j]),
                r.invocations[j].args,
                r.invocations[j].names,
                exit_of(d, r, j)[y],
                env,
            ),
    ensures
        holds(
            cx,
            invocation_entry(r.invocations[k]),
            r.invocations[k].args,
            r.invocations[k].names,
            entry_of(d, r, k)[x],
            env,
        ),
{
    reveal(points_sourced);
    let sk = r.invocations[k];
    let mk = invocation_entry(sk);
    let a1 = entry_of(d, r, k)[x];
    let v1 = a1->Stores_view;
    let t1 = a1->Stores_target;
    assert forall|pt1: Point| #[trigger]
        in_box(sk.args, pt1, v1.rank, v1.bounds) implies guards_defined(mk, sk.args, pt1, v1.guards)
        && (guards_hold(mk, sk.args, pt1, v1.guards) ==> match target_id(
        mk,
        sk.args,
        sk.names,
        t1,
        pt1,
    ) {
        Some((id, e)) => stores_at(cx, mk, sk.args, sk.names, v1, t1, env, pt1),
        None => false,
    }) by {
        if guards_hold(mk, sk.args, pt1, v1.guards) {
            let (j, y, pt0) = choose|j: int, y: int, pt0: Point|
                0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] point_carried(
                    d,
                    r,
                    (k, x),
                    pt1,
                    j,
                    y,
                    pt0,
                );
            assert(holds(
                cx,
                invocation_exit(r.invocations[j]),
                r.invocations[j].args,
                r.invocations[j].names,
                exit_of(d, r, j)[y],
                env,
            ));
            lemma_point_stores(cx, d, r, (k, x), pt1, (j, y, pt0), env);
        }
    }
}

// ---------------------------------------------------------------- A fact carried whole is sourced
// point by point
/// A whole carried stored fact is sourced point by point: the memories at invocation `j`'s exit and
/// invocation `k`'s entry agree on the earlier fact's footprint, so its guards, cells and names at
/// the selected point are the same at either memory, and its cells' bytes lie in that footprint.
pub proof fn lemma_carried_points(d: Deployment, r: Run, j: int, y: int, k: int, x: int)
    requires
        run_wf(d, r),
        device_trace_submits_ok(d, r),
        0 <= j < k < r.invocations.len(),
        0 <= y < exit_of(d, r, j).len(),
        0 <= x < entry_of(d, r, k).len(),
        entry_of(d, r, k)[x] is Stores,
        carried(d, r, j, y, k, x),
    ensures
        points_sourced(d, r, k, x),
{
    reveal(points_sourced);
    let sj = r.invocations[j];
    let sk = r.invocations[k];
    let mj = invocation_exit(sj);
    let mk = invocation_entry(sk);
    let a0 = exit_of(d, r, j)[y];
    let a1 = entry_of(d, r, k)[x];
    let fp = footprint(mj, sj.args, a0);
    lemma_invocations_keep(d, r, j, k, fp);
    let v0 = a0->Stores_view;
    let t0 = a0->Stores_target;
    let v1 = a1->Stores_view;
    let t1 = a1->Stores_target;
    assert(a0 is Stores);
    assert forall|pt1: Point| #[trigger]
        in_box(sk.args, pt1, v1.rank, v1.bounds) implies guards_defined(mk, sk.args, pt1, v1.guards)
        && (guards_hold(mk, sk.args, pt1, v1.guards) ==> exists|j2: int, y2: int, pt0: Point|
        0 <= j2 < k && 0 <= y2 < exit_of(d, r, j2).len() && #[trigger] point_carried(
            d,
            r,
            (k, x),
            pt1,
            j2,
            y2,
            pt0,
        )) by {
        if guards_hold(mk, sk.args, pt1, v1.guards) {
            let pt0 = choose|pt0: Point| #[trigger]
                point_ok(mk, sj.args, v0, pt0) && (forall|c: int|
                    0 <= c < v0.cells.len() ==> #[trigger] cell_addr(mk, sk.args, pt1, v1.cells[c])
                        == cell_addr(mk, sj.args, pt0, v0.cells[c])) && eval_linear(
                    sk.args,
                    pt1,
                    v1.lane,
                ) == eval_linear(sj.args, pt0, v0.lane) && target_id(mk, sk.args, sk.names, t1, pt1)
                    == target_id(mk, sj.args, sj.names, t0, pt0) && target_id(
                    mk,
                    sj.args,
                    sj.names,
                    t0,
                    pt0,
                ) is Some;
            lemma_point_at_exit(d, r, (j, y), k, pt0);
            reveal(point_carried);
            assert(point_carried(d, r, (k, x), pt1, j, y, pt0));
        }
    }
}

/// At a point of the earlier fact that the later invocation's entry selects, its guards, cell
/// addresses and name are the same at invocation `j`'s exit (the memories agree on the fact's
/// footprint), and its cells' bytes are protected.
proof fn lemma_point_at_exit(d: Deployment, r: Run, src: (int, int), k: int, pt0: Point)
    requires
        0 <= src.0 < k < r.invocations.len(),
        0 <= src.1 < exit_of(d, r, src.0).len(),
        exit_of(d, r, src.0)[src.1] is Stores,
        agree_on(
            invocation_exit(r.invocations[src.0]),
            invocation_entry(r.invocations[k]),
            footprint(
                invocation_exit(r.invocations[src.0]),
                r.invocations[src.0].args,
                exit_of(d, r, src.0)[src.1],
            ),
        ),
        protected(
            r,
            src.0,
            k,
            footprint(
                invocation_exit(r.invocations[src.0]),
                r.invocations[src.0].args,
                exit_of(d, r, src.0)[src.1],
            ),
        ),
        point_ok(
            invocation_entry(r.invocations[k]),
            r.invocations[src.0].args,
            exit_of(d, r, src.0)[src.1]->Stores_view,
            pt0,
        ),
    ensures
        ({
            let (j, y) = src;
            let sj = r.invocations[j];
            let (mj, mk) = (invocation_exit(sj), invocation_entry(r.invocations[k]));
            let v0 = exit_of(d, r, j)[y]->Stores_view;
            let t0 = exit_of(d, r, j)[y]->Stores_target;
            &&& point_ok(mj, sj.args, v0, pt0)
            &&& forall|c: int|
                0 <= c < v0.cells.len() ==> #[trigger] cell_addr(mj, sj.args, pt0, v0.cells[c])
                    == cell_addr(mk, sj.args, pt0, v0.cells[c])
            &&& target_id(mj, sj.args, sj.names, t0, pt0) == target_id(
                mk,
                sj.args,
                sj.names,
                t0,
                pt0,
            )
            &&& protected(r, j, k, cells_bytes(mj, sj.args, pt0, v0.cells))
        }),
{
    let (j, y) = src;
    let sj = r.invocations[j];
    let (mj, mk) = (invocation_exit(sj), invocation_entry(r.invocations[k]));
    let a0 = exit_of(d, r, j)[y];
    let v0 = a0->Stores_view;
    let t0 = a0->Stores_target;
    let fp = footprint(mj, sj.args, a0);
    assert forall|z: Addr| #[trigger]
        guards_reads(sj.args, pt0, v0.guards).contains(z) implies fp.contains(z) by {}
    lemma_agree_sub(mj, mk, fp, guards_reads(sj.args, pt0, v0.guards));
    lemma_guards_agree(mj, mk, sj.args, pt0, v0.guards);
    assert forall|z: Addr| #[trigger]
        cells_reads(sj.args, pt0, v0.cells).contains(z) implies fp.contains(z) by {}
    lemma_agree_sub(mj, mk, fp, cells_reads(sj.args, pt0, v0.cells));
    lemma_cells_at_agree(mj, mk, sj.args, pt0, v0.cells);
    assert forall|z: Addr| #[trigger]
        target_reads(sj.args, pt0, t0).contains(z) implies fp.contains(z) by {}
    assert forall|z: Addr| #[trigger]
        affine_reads(sj.args, pt0, t0.group).contains(z) implies fp.contains(z) by {
        assert(target_reads(sj.args, pt0, t0).contains(z));
    }
    assert forall|z: Addr| #[trigger]
        affine_reads(sj.args, pt0, t0.index).contains(z) implies fp.contains(z) by {
        assert(target_reads(sj.args, pt0, t0).contains(z));
    }
    assert forall|z: Addr| #[trigger]
        affine_reads(sj.args, pt0, t0.element).contains(z) implies fp.contains(z) by {
        assert(target_reads(sj.args, pt0, t0).contains(z));
    }
    lemma_agree_sub(mj, mk, fp, affine_reads(sj.args, pt0, t0.group));
    lemma_agree_sub(mj, mk, fp, affine_reads(sj.args, pt0, t0.index));
    lemma_agree_sub(mj, mk, fp, affine_reads(sj.args, pt0, t0.element));
    lemma_affine_agree(mj, mk, sj.args, pt0, t0.group);
    lemma_affine_agree(mj, mk, sj.args, pt0, t0.index);
    lemma_affine_agree(mj, mk, sj.args, pt0, t0.element);
    assert forall|z: Addr| #[trigger]
        cells_bytes(mj, sj.args, pt0, v0.cells).contains(z) implies fp.contains(z) by {}
    assert forall|k2: int, u: int, e: int|
        #![trigger r.invocations[k2].units[u].events[e]]
        j < k2 < k && 0 <= u < r.invocations[k2].units.len() && 0 <= e
            < r.invocations[k2].units[u].events.len() implies r.invocations[k2].units[u].events[e].stores.disjoint(
    cells_bytes(mj, sj.args, pt0, v0.cells)) by {
        assert(r.invocations[k2].units[u].events[e].stores.disjoint(fp));
    }
}

} // verus!
