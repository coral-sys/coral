//! **Point-by-point sources** of a later invocation's entry facts that store values (`Stores`).
//! Each point whose guards hold at the invocation's entry names the same element and reads the same
//! cells as a point of some earlier invocation's exit fact did at that invocation's own exit, and
//! no invocation in between stored into those cells' bytes (`point_carried`). Each request may have
//! its own source invocation, and the index words of an older fact need not survive: only the bytes
//! of the cells themselves must. An integer fact is still carried whole (`carried`). An entry fact
//! that mixes ingress points and kept points in one view is not covered (none exists in the plans).
//!
//! A stored fact that is carried whole (`carried`) counts too. For a run that meets the run
//! premises that implies the form point by point (`lemma_carried_points`).
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::*;
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The source of one point
/// Point `pt1` of entry fact `at.1` of invocation `at.0` has its source at point `pt0` of exit fact
/// `y` of invocation `j`. Both facts store values. The earlier one speaks of `pt0` at invocation
/// `j`'s own exit (its guards hold there and it names an element). The two points have the same
/// codec, lane and cell widths, read the same cells and name the same element, each side evaluated
/// at its own invocation's memory and arguments (lane and addresses compared as `Option` values).
/// No invocation in between stored into those cells' bytes.
#[verifier::opaque]
pub open spec fn point_carried(
    d: Deployment,
    r: Run,
    at: (int, int),
    pt1: Point,
    j: int,
    y: int,
    pt0: Point,
) -> bool {
    let (k, x) = at;
    let sj = r.invocations[j];
    let sk = r.invocations[k];
    match (exit_of(d, r, j)[y], entry_of(d, r, k)[x]) {
        (
            MemAssert::Stores { view: v0, target: t0 },
            MemAssert::Stores { view: v1, target: t1 },
        ) => {
            &&& v1.codec == v0.codec && v1.cells.len() == v0.cells.len()
            &&& forall|c: int|
                0 <= c < v0.cells.len() ==> #[trigger] v1.cells[c].dtype == v0.cells[c].dtype
                    && cell_addr(invocation_entry(sk), sk.args, pt1, v1.cells[c]) == cell_addr(
                    invocation_exit(sj),
                    sj.args,
                    pt0,
                    v0.cells[c],
                )
            &&& point_ok(invocation_exit(sj), sj.args, v0, pt0) && eval_linear(
                sk.args,
                pt1,
                v1.lane,
            ) == eval_linear(sj.args, pt0, v0.lane)
            &&& target_id(invocation_exit(sj), sj.args, sj.names, t0, pt0) is Some && target_id(
                invocation_entry(sk),
                sk.args,
                sk.names,
                t1,
                pt1,
            ) == target_id(invocation_exit(sj), sj.args, sj.names, t0, pt0)
            &&& protected(r, j, k, cells_bytes(invocation_exit(sj), sj.args, pt0, v0.cells))
        },
        _ => false,
    }
}

/// Stored entry fact `x` of invocation `k` has every guard defined over its box at the invocation's
/// entry, and every point whose guards hold there has a source in an earlier invocation's exit fact
/// (`point_carried`).
#[verifier::opaque]
pub open spec fn points_sourced(d: Deployment, r: Run, k: int, x: int) -> bool {
    let sk = r.invocations[k];
    match entry_of(d, r, k)[x] {
        MemAssert::Stores { view, target } => forall|pt1: Point| #[trigger]
            in_box(sk.args, pt1, view.rank, view.bounds) ==> guards_defined(
                invocation_entry(sk),
                sk.args,
                pt1,
                view.guards,
            ) && (guards_hold(invocation_entry(sk), sk.args, pt1, view.guards) ==> exists|
                j: int,
                y: int,
                pt0: Point,
            |
                0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] point_carried(
                    d,
                    r,
                    (k, x),
                    pt1,
                    j,
                    y,
                    pt0,
                )),
        _ => false,
    }
}

/// Entry fact `x` of invocation `k` is carried from earlier invocations' exit facts: a stored fact
/// point by point (`points_sourced`), or any fact whole from one exit fact (`carried`). An integer
/// fact has the whole form alone. Of a stored fact the whole form implies the other, for every run
/// that meets the run premises (`lemma_carried_points`).
#[verifier::opaque]
pub open spec fn entry_carried(d: Deployment, r: Run, k: int, x: int) -> bool {
    ||| (entry_of(d, r, k)[x] is Stores && points_sourced(d, r, k, x))
    ||| exists|j: int, y: int|
        0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] carried(d, r, j, y, k, x)
}

} // verus!
