//! Controls of the point-by-point source (`point_carried`): a cell another record overwrote in
//! between is refused, and a point that names another element than its source is refused. A third
//! lemma shows that rewritten guard words of the older fact break the whole-fact `carried` and are
//! not asked by `point_carried`; it does not show that such a point exists. No verified example has
//! a point-by-point source yet; the runs on real plans are the CPU test's.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::points::point_carried;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// (a) A record between the source and the fact stored into a byte of the source point's cells:
/// refused.
pub proof fn lemma_overwritten_cell_refused(
    d: Deployment,
    r: Run,
    at: (int, int),
    pt1: Point,
    src: (int, int, Point),
    hit: (int, int, int, Addr),
)
    requires
        src.0 < hit.0 < at.0,
        0 <= hit.1 < r.invocations[hit.0].units.len(),
        0 <= hit.2 < r.invocations[hit.0].units[hit.1].events.len(),
        r.invocations[hit.0].units[hit.1].events[hit.2].stores.contains(hit.3),
        cells_bytes(
            invocation_exit(r.invocations[src.0]),
            r.invocations[src.0].args,
            src.2,
            exit_of(d, r, src.0)[src.1]->Stores_view.cells,
        ).contains(hit.3),
    ensures
        !point_carried(d, r, at, pt1, src.0, src.1, src.2),
{
    reveal(point_carried);
    assert(!r.invocations[hit.0].units[hit.1].events[hit.2].stores.disjoint(
        cells_bytes(
            invocation_exit(r.invocations[src.0]),
            r.invocations[src.0].args,
            src.2,
            exit_of(d, r, src.0)[src.1]->Stores_view.cells,
        ),
    ));
}

/// (b) The fact's point names another element than its source point did: refused.
pub proof fn lemma_other_element_refused(
    d: Deployment,
    r: Run,
    at: (int, int),
    pt1: Point,
    src: (int, int, Point),
)
    requires
        entry_of(d, r, at.0)[at.1] is Stores,
        exit_of(d, r, src.0)[src.1] is Stores,
        target_id(
            invocation_entry(r.invocations[at.0]),
            r.invocations[at.0].args,
            r.invocations[at.0].names,
            entry_of(d, r, at.0)[at.1]->Stores_target,
            pt1,
        ) != target_id(
            invocation_exit(r.invocations[src.0]),
            r.invocations[src.0].args,
            r.invocations[src.0].names,
            exit_of(d, r, src.0)[src.1]->Stores_target,
            src.2,
        ),
    ensures
        !point_carried(d, r, at, pt1, src.0, src.1, src.2),
{
    reveal(point_carried);
}

/// (c) Where a record in between rewrote the older fact's guard words, the whole fact is not
/// carried (`carried` asks its whole footprint kept), and a point source, if there is one, stands.
/// It assumes the point source; it does not show that one exists.
pub proof fn lemma_guard_words_not_asked(
    d: Deployment,
    r: Run,
    at: (int, int),
    pt1: Point,
    src: (int, int, Point),
)
    requires
        point_carried(d, r, at, pt1, src.0, src.1, src.2),
        !protected(
            r,
            src.0,
            at.0,
            footprint(
                invocation_exit(r.invocations[src.0]),
                r.invocations[src.0].args,
                exit_of(d, r, src.0)[src.1],
            ),
        ),
    ensures
        point_carried(d, r, at, pt1, src.0, src.1, src.2),
        !carried(d, r, src.0, src.1, at.0, at.1),
{
}

} // verus!
