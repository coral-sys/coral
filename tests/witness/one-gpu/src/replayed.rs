//! **A token record of the example went out as a replay** (`record_replayed`): a stretch of its
//! launches, two or more, stands in one entry of the GPU's log, and that entry runs a graph that
//! the session captured at its startup. That the engine sends such a stretch so is its own clause
//! of the path (`lemma_slice_for_reader`). It speaks of a plan that has slices, and of a record
//! whose buffers lie where the capture had them; a look at the session shows both
//! (`slice_matches`).
use super::plan_numbers::{BLOCK, LOGITS, PICKED, TABLE};
#[cfg(verus_keep_ghost)]
use super::plan_numbers::TOKEN_PLAN;
use super::told::ON_GPU;
use coral_runtime_execution::session::path::look::GhostPlanReplay;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::path::for_reader::{lemma_slice_for_reader, places_at},
    coral_runtime_execution::session::path::groups::path_state,
    coral_runtime_execution::session::path::look::matches_plan_replay,
    coral_runtime_execution::session::path::view::PathView,
    coral_runtime_runner::runner::record::{
        built_of::lemma_events_in_order_lines,
        events_in_order,
        kept::{lemma_submission_logged, submissions_logged},
        listed::{lemma_listed_entries, listed},
        log_of, occurrence,
    },
    coral_kernel_host::fill::FillKernel,
    coral_runtime_plugin::plugin::backend::Backend,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    super::deploy::*,
    super::fit::*,
    super::like::steps_like,
    super::run::*,
    super::world::*,
    vstd::view::View as _,
};
use vstd::prelude::*;

verus! {

/// Items `at.0` to `at.1 - 1` of record `k`, two or more, went out in one entry of a log, a replay
/// of two launches or more.
pub open spec fn stretch_replayed<B: Backend>(
    p: PathView<B, FillKernel>,
    k: nat,
    at: (int, int),
) -> bool {
    let x = p.lists.0[k as int];
    let e = log_of(p.sides, x.placed[at.0].0)[x.placed[at.0].1 as int];
    &&& 0 <= at.0 && at.0 + 2 <= at.1 <= x.ws.len() && x.placed.len() == x.ws.len()
    &&& forall|i: int| at.0 <= i < at.1 ==> #[trigger] x.placed[i] == x.placed[at.0]
    &&& e is Replay && e->Replay_launches.len() >= 2
}

/// **Record `k` has such a stretch.**
pub open spec fn record_replayed<B: Backend>(p: PathView<B, FillKernel>, k: nat) -> bool {
    exists|at: (int, int)| #[trigger] stretch_replayed(p, k, at)
}

/// Each token record of the run has.
pub open spec fn all_replayed<B: Backend>(p: PathView<B, FillKernel>) -> bool {
    forall|k: nat| 1 <= k < n_records() ==> #[trigger] record_replayed(p, k)
}

/// Two items of one record that stand in one replay are two launches of it.
pub proof fn lemma_two_launches<B: Backend>(
    p: PathView<B, FillKernel>,
    r: Run,
    k: nat,
    at: (int, int),
)
    requires
        path_facts(p, r),
        k < n_records(),
        ({
            let x = p.lists.0[k as int];
            &&& 0 <= at.0 && at.0 + 2 <= at.1 <= x.ws.len() && x.placed.len() == x.ws.len()
            &&& forall|i: int| at.0 <= i < at.1 ==> #[trigger] x.placed[i] == x.placed[at.0]
            &&& log_of(p.sides, x.placed[at.0].0)[x.placed[at.0].1 as int] is Replay
        }),
    ensures
        stretch_replayed(p, k, at) && record_replayed(p, k),
{
    hide(one_d);
    let (recs, x) = (p.lists.0, p.lists.0[k as int]);
    let (i, i2) = (at.0, at.0 + 1);
    let e = log_of(p.sides, x.placed[i].0)[x.placed[i].1 as int];
    assert(x.placed[i2] == x.placed[i]);
    assert(p.sides.inv() && listed(p.host, p.sides, p.lists, one_d()) && recs.len() == n_records()
        && record_like(x, k)) by {
        reveal(path_facts);
    }
    assert(submissions_logged(p.sides, recs)) by {
        reveal(listed);
    }
    lemma_submission_logged(p.sides, recs, k as int, i);
    lemma_submission_logged(p.sides, recs, k as int, i2);
    lemma_listed_entries(p.host, p.sides, p.lists, one_d());
    assert(events_in_order(recs[k as int].k, recs[k as int].ws));
    lemma_events_in_order_lines(x.k, x.ws);
    assert(occurrence(x.k, x.ws[i]) != occurrence(x.k, x.ws[i2]));
    let (o, o2) = (occurrence(x.k, x.ws[i]), occurrence(x.k, x.ws[i2]));
    assert(entry_has(e, o) && entry_has(e, o2));
    reveal(entry_has);
    let ls = e->Replay_launches;
    let j = choose|j: int| 0 <= j < ls.len() && (#[trigger] ls[j]).0 == o;
    let j2 = choose|j: int| 0 <= j < ls.len() && (#[trigger] ls[j]).0 == o2;
    assert(0 <= j < ls.len() && 0 <= j2 < ls.len() && ls[j].0 == o && ls[j2].0 == o2 && j != j2);
    assert(ls.len() >= 2);
    assert(at.1 <= x.ws.len() && x.placed.len() == x.ws.len());
    assert(stretch_replayed(p, k, at));
}

// ---------------------------------------------------------------- What a look compares
/// Buffer `x.0` of the token plan lies on the GPU, `x.1`, at its slot's first byte, `x.2`.
pub open spec fn at_its_slot(x: (u64, u64, u64)) -> bool {
    x.1 == 1 && (x.0 == TABLE && x.2 == ON_GPU.0 || x.0 == PICKED && x.2 == ON_GPU.1 || x.0 == BLOCK
        && x.2 == ON_GPU.2 || x.0 == LOGITS && x.2 == ON_GPU.3)
}

/// The token plan has a slice, its first one of two events or more, and was captured with its
/// buffers in the example's slots.
pub open spec fn slice_here(v: GhostPlanReplay) -> bool {
    &&& v.slices@.len() > 0 && v.slices@[0].0 + 2 <= v.slices@[0].1
    &&& forall|j: int| 0 <= j < v.places@.len() ==> at_its_slot(#[trigger] v.places@[j])
}

/// Refused: a first slice of one event, so a replay of one launch never counts.
proof fn refuses_one_event(v: GhostPlanReplay)
    requires
        v.slices@.len() > 0 && v.slices@[0].1 == v.slices@[0].0 + 1,
    ensures
        !slice_here(v),
{
}

/// Refused: a buffer that was elsewhere at the capture.
proof fn refuses_moved_buffer(v: GhostPlanReplay, j: int)
    requires
        0 <= j < v.places@.len() && v.places@[j] == (LOGITS, 1u64, ON_GPU.0),
    ensures
        !slice_here(v),
{
    assert(!at_its_slot(v.places@[j]));
}

/// **Whether the look shows that.**
pub fn slice_matches(v: &GhostPlanReplay) -> (b: bool)
    ensures
        b ==> slice_here(*v),
{
    if v.slices.is_empty() || v.slices[0].0 >= v.slices[0].1 {
        return false;
    }
    if v.slices[0].1 - v.slices[0].0 < 2 {
        return false;
    }
    let mut j: usize = 0;
    while j < v.places.len()
        invariant
            j <= v.places@.len(),
            forall|i: int| 0 <= i < j ==> at_its_slot(#[trigger] v.places@[i]),
        decreases v.places@.len() - j,
    {
        let x = v.places[j];
        let here = x.1 == 1 && (x.0 == TABLE && x.2 == ON_GPU.0 || x.0 == PICKED && x.2 == ON_GPU.1
            || x.0 == BLOCK && x.2 == ON_GPU.2 || x.0 == LOGITS && x.2 == ON_GPU.3);
        if !here {
            return false;
        }
        j += 1;
    }
    true
}

/// The token plan of path `p` was shown so.
pub open spec fn plan_replays<B: Backend>(p: PathView<B, FillKernel>) -> bool {
    exists|v: GhostPlanReplay| #[trigger]
        matches_plan_replay(p.replays[TOKEN_PLAN as int], v) && slice_here(v)
}

/// A token record's buffers lie where the capture had them.
proof fn lemma_places_here(v: GhostPlanReplay, k: nat)
    requires
        slice_here(v),
        1 <= k < n_records(),
    ensures
        places_at(v.places@, run_args(k)),
{
    lemma_run_args(k);
    reveal(places_at);
    assert forall|j: int| 0 <= j < v.places@.len() implies run_args(k).base.contains_key(
        BufferId((#[trigger] v.places@[j]).0 as nat),
    ) && run_args(k).base[BufferId(v.places@[j].0 as nat)] == (Addr {
        device: DeviceId(v.places@[j].1 as nat),
        offset: v.places@[j].2 as int,
    }) by {
        assert(at_its_slot(v.places@[j]));
    }
}

/// **Each token record went out as a replay**, in a path of the example that sent its records
/// whole.
pub proof fn lemma_replayed<B: Backend>(p: PathView<B, FillKernel>, r: Run)
    requires
        path_state(p, one_d()) && state_like(p) && steps_like(r),
        p.next == n_records() && plan_replays(p),
    ensures
        all_replayed(p),
{
    hide(one_d);
    lemma_path_facts(p, r);
    let v = choose|v: GhostPlanReplay| #[trigger]
        matches_plan_replay(p.replays[TOKEN_PLAN as int], v) && slice_here(v);
    let at = (v.slices@[0].0 as int, v.slices@[0].1 as int);
    assert forall|k: nat| 1 <= k < n_records() implies #[trigger] record_replayed(p, k) by {
        assert(p.lists.2[k as int].plan == plan_of(k) && p.lists.2[k as int].args == run_args(k));
        lemma_places_here(v, k);
        lemma_slice_for_reader(p, one_d(), k as int, v, 0);
        lemma_two_launches(p, r, k, at);
    }
}

} // verus!
