//! A partition's parts are consecutive runs of its axis: each part is one interval, the first
//! starts at 0, each other one starts where the part before it ends, none is empty, and the last
//! ends at the extent. Any other partition is refused, with the reason.
use coral_graph_ir::data::IntervalsData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{intervals_den, parts_den};
#[cfg(verus_keep_ghost)]
use coral_math::partition::{lemma_parts_are_runs, lemma_runs_wf, parts_are_runs, runs_wf};
use vstd::prelude::*;

verus! {

/// Why a row's parts are not a split of the axis.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SplitRefusal {
    /// There is no part.
    NoParts,
    /// This part is not one interval.
    NotOneInterval(usize),
    /// This part holds no index.
    EmptyPart(usize),
    /// This part starts before the part ahead of it ends, so an index is in two parts or the parts
    /// are out of order.
    Overlap(usize),
    /// This part starts after the part ahead of it ends, so an index is in no part.
    Gap(usize),
    /// The last part does not end at the extent.
    WrongEnd,
}

/// The first index of part `k`, for a part that is one interval.
// verus-lint: allow(no-new-open-spec): names a piece of what a part list may be; the check and its refusals are stated with it
pub open spec fn lo_of(parts: Seq<IntervalsData>, k: int) -> nat {
    parts[k].ranges@[0].0 as nat
}

/// One past the last index of part `k`, for a part that is one interval.
// verus-lint: allow(no-new-open-spec): names a piece of what a part list may be; the check and its refusals are stated with it
pub open spec fn hi_of(parts: Seq<IntervalsData>, k: int) -> nat {
    parts[k].ranges@[0].1 as nat
}

/// The runs' bounds: each part's first index, then the extent.
// verus-lint: allow(no-new-open-spec): names a piece of what a part list may be; the check and its refusals are stated with it
pub open spec fn bounds_of(parts: Seq<IntervalsData>, extent: nat) -> Seq<nat> {
    Seq::new(
        parts.len() + 1,
        |k: int|
            if k < parts.len() {
                lo_of(parts, k)
            } else {
                extent
            },
    )
}

/// Where part `k` must start.
// verus-lint: allow(no-new-open-spec): names a piece of what a part list may be; the check and its refusals are stated with it
pub open spec fn due(parts: Seq<IntervalsData>, k: int) -> nat {
    if k <= 0 {
        0
    } else {
        hi_of(parts, k - 1)
    }
}

/// Part `k` is one interval, not empty, and starts where the part ahead of it ends.
// verus-lint: allow(no-new-open-spec): names a piece of what a part list may be; the check and its refusals are stated with it
pub open spec fn run_ok(parts: Seq<IntervalsData>, k: int) -> bool {
    parts[k].ranges@.len() == 1 && lo_of(parts, k) == due(parts, k) && lo_of(parts, k) < hi_of(
        parts,
        k,
    )
}

/// The first `n` parts are consecutive runs from 0.
#[verifier::opaque]
pub open spec fn runs_to(parts: Seq<IntervalsData>, n: int) -> bool {
    forall|k: int| 0 <= k < n ==> #[trigger] run_ok(parts, k)
}

/// The reason is true of the parts.
// verus-lint: allow(no-new-open-spec): names a piece of what a part list may be; the check and its refusals are stated with it
pub open spec fn refused_for(parts: Seq<IntervalsData>, extent: nat, r: SplitRefusal) -> bool {
    match r {
        SplitRefusal::NoParts => parts.len() == 0,
        SplitRefusal::NotOneInterval(k) => k < parts.len() && parts[k as int].ranges@.len() != 1,
        SplitRefusal::EmptyPart(k) => k < parts.len() && lo_of(parts, k as int) >= hi_of(
            parts,
            k as int,
        ),
        SplitRefusal::Overlap(k) => k < parts.len() && lo_of(parts, k as int) < due(
            parts,
            k as int,
        ),
        SplitRefusal::Gap(k) => k < parts.len() && lo_of(parts, k as int) > due(parts, k as int),
        SplitRefusal::WrongEnd => parts.len() > 0 && hi_of(parts, parts.len() - 1) != extent,
    }
}

/// **The parts are the runs of `bounds_of`**, from 0 to the extent, or the first reason they are
/// not.
pub fn check_runs(parts: &[IntervalsData], extent: u64) -> (r: Result<(), SplitRefusal>)
    ensures
        match r {
            Ok(()) => parts@.len() > 0 && runs_to(parts@, parts@.len() as int) && hi_of(
                parts@,
                parts@.len() - 1,
            ) == extent,
            Err(e) => refused_for(parts@, extent as nat, e),
        },
{
    let n = parts.len();
    if n == 0 {
        return Err(SplitRefusal::NoParts);
    }
    let mut end: u64 = 0;
    let mut k: usize = 0;
    assert(runs_to(parts@, 0)) by {
        reveal(runs_to);
    }
    while k < parts.len()
        invariant
            0 <= k <= parts@.len(),
            parts@.len() > 0,
            runs_to(parts@, k as int),
            end == due(parts@, k as int),
        decreases parts@.len() - k,
    {
        let p = &parts[k];
        if p.ranges.len() != 1 {
            return Err(SplitRefusal::NotOneInterval(k));
        }
        let (lo, hi) = p.ranges[0];
        if lo < end {
            return Err(SplitRefusal::Overlap(k));
        }
        if lo > end {
            return Err(SplitRefusal::Gap(k));
        }
        if lo >= hi {
            return Err(SplitRefusal::EmptyPart(k));
        }
        end = hi;
        assert(runs_to(parts@, k + 1)) by {
            reveal(runs_to);
            assert(run_ok(parts@, k as int));
        }
        k += 1;
    }
    if end != extent {
        return Err(SplitRefusal::WrongEnd);
    }
    Ok(())
}

/// The bounds and the indices of one part of consecutive runs.
pub proof fn lemma_run_at(parts: Seq<IntervalsData>, extent: nat, k: int)
    requires
        runs_to(parts, parts.len() as int),
        0 <= k < parts.len(),
        hi_of(parts, parts.len() - 1) == extent,
    ensures
        k == 0 ==> lo_of(parts, k) == 0,
        bounds_of(parts, extent)[k] == lo_of(parts, k),
        bounds_of(parts, extent)[k + 1] == hi_of(parts, k),
        lo_of(parts, k) < hi_of(parts, k),
        forall|x: nat| #[trigger]
            parts_den(parts)[k].contains(x) <==> lo_of(parts, k) <= x < hi_of(parts, k),
{
    reveal(runs_to);
    assert(run_ok(parts, k));
    if k + 1 < parts.len() {
        assert(run_ok(parts, k + 1));
    }
    lemma_interval_den(parts[k].ranges@);
}

/// A checked part is one interval.
pub proof fn lemma_one_interval(parts: Seq<IntervalsData>, k: int)
    requires
        runs_to(parts, parts.len() as int),
        0 <= k < parts.len(),
    ensures
        parts[k].ranges@.len() == 1,
{
    reveal(runs_to);
    assert(run_ok(parts, k));
}

/// The indices of a single interval.
proof fn lemma_interval_den(r: Seq<(u64, u64)>)
    requires
        r.len() == 1,
    ensures
        forall|x: nat| #[trigger] intervals_den(r).contains(x) <==> r[0].0 <= x < r[0].1,
{
    reveal(intervals_den);
    assert forall|x: nat| #[trigger] intervals_den(r).contains(x) <==> r[0].0 <= x < r[0].1 by {
        let i = 0int;
        if r[i].0 <= x < r[i].1 {
            assert(exists|i: int| 0 <= i < r.len() && (#[trigger] r[i]).0 <= x < r[i].1);
        }
    }
}

/// The bounds of checked parts are those of runs that cover the axis.
// verus-lint: allow(spinoff-prover-cap): rlimit 405k -> 50k at seed 2; one quantifier over neighbouring bounds, nothing to split
#[verifier::spinoff_prover]
proof fn lemma_checked_bounds(parts: Seq<IntervalsData>, extent: nat)
    requires
        parts.len() > 0,
        runs_to(parts, parts.len() as int),
        hi_of(parts, parts.len() - 1) == extent,
    ensures
        runs_wf(bounds_of(parts, extent), parts.len()),
        bounds_of(parts, extent)[parts.len() as int] == extent,
{
    let b = bounds_of(parts, extent);
    lemma_run_at(parts, extent, 0);
    assert forall|p: int| 0 <= p < parts.len() implies #[trigger] b[p] <= b[p + 1] by {
        lemma_run_at(parts, extent, p);
    }
    lemma_runs_wf(b, parts.len());
}

/// **Checked parts are `coral-math`'s runs.**
pub proof fn lemma_checked_runs(parts: Seq<IntervalsData>, extent: nat)
    requires
        parts.len() > 0,
        runs_to(parts, parts.len() as int),
        hi_of(parts, parts.len() - 1) == extent,
    ensures
        parts_are_runs(parts_den(parts), bounds_of(parts, extent)),
        runs_wf(bounds_of(parts, extent), parts.len()),
        bounds_of(parts, extent)[parts.len() as int] == extent,
{
    let (b, d) = (bounds_of(parts, extent), parts_den(parts));
    lemma_checked_bounds(parts, extent);
    assert forall|k: int, x: nat| 0 <= k < d.len() implies (#[trigger] d[k].contains(x) <==> b[k]
        <= x < b[k + 1]) by {
        lemma_run_at(parts, extent, k);
    }
    lemma_parts_are_runs(d, b);
}

} // verus!
