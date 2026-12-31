//! **The path's clauses about a run depend only on what was submitted**: if two runs have the same
//! logs, memory, captures and plan invocations, and their records have the same units and events,
//! the same clauses hold of both. So a clause that the path proves of one run holds of every run.
//!
//! `lemma_path_holds` (`path/run_half.rs`) uses this: it gets `runs_agree_on_path` and `same_shape`
//! of two runs from `lemma_two_runs` (`path/groups.rs`). The clause about the weights is
//! `lemma_same_facts`, beside the closed `facts_given` in `session/pinned_ingress.rs`.
#[cfg(verus_keep_ghost)]
use crate::session::args_given::{range_given_by_backend, ranges_from_open, made_given, names_logged};
#[cfg(verus_keep_ghost)]
use crate::session::homes::{opened::host_row, AllocationRange};
#[cfg(verus_keep_ghost)]
use crate::session::host_writes::placed::marked_ranges;
#[cfg(verus_keep_ghost)]
use crate::session::host_writes::{records_placed, SessionPlaces};
#[cfg(verus_keep_ghost)]
use crate::session::path::groups::{runs_agree_on_path, same_shape, same_steps};
#[cfg(verus_keep_ghost)]
use crate::session::path::released_slots::seen::{lemma_seen_upto_grew, same_upto};
#[cfg(verus_keep_ghost)]
use crate::session::pool_rows::pools_held;
#[cfg(verus_keep_ghost)]
use crate::session::records_seen::{lemma_unseen_refused, seen_upto};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::held::logs_extended;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayout;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{Deployment, PlanInvocation};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::UnitEvent;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// What `runs_agree_on_path` and `same_shape` say, for a proof outside the path: the same session
/// and logs, and record by record the same plan, arguments and numbers of units and events.
pub proof fn lemma_same_sent(r0: Run, r1: Run)
    requires
        runs_agree_on_path(r0, r1),
        same_shape(r0, r1),
    ensures
        r1.sid == r0.sid && r1.logs == r0.logs && r1.invocations.len() == r0.invocations.len(),
        forall|k: int|
            #![trigger r1.invocations[k]]
            #![trigger r0.invocations[k]]
            0 <= k < r0.invocations.len() ==> r1.invocations[k].plan == r0.invocations[k].plan
                && r1.invocations[k].args == r0.invocations[k].args && r1.invocations[k].units.len()
                == r0.invocations[k].units.len(),
        forall|k: int, u: int|
            #![trigger r1.invocations[k].units[u]]
            #![trigger r0.invocations[k].units[u]]
            0 <= k < r0.invocations.len() && 0 <= u < r0.invocations[k].units.len()
                ==> r1.invocations[k].units[u].events.len()
                == r0.invocations[k].units[u].events.len(),
{
    reveal(runs_agree_on_path);
    reveal(same_steps);
    reveal(same_shape);
    assert forall|k: int, u: int|
        #![trigger r0.invocations[k].units[u]]
        0 <= k < r0.invocations.len() && 0 <= u
            < r0.invocations[k].units.len() implies r1.invocations[k].units[u].events.len()
        == r0.invocations[k].units[u].events.len() by {
        assert(r1.invocations[k].units[u].events.len() == r0.invocations[k].units[u].events.len());
    }
}

/// The clauses about the homes, the names and the pools depend only on the plan invocations.
pub proof fn lemma_same_homes(
    d: DeploymentData,
    r0: Run,
    r1: Run,
    p: SessionPlaces,
    made: Seq<AllocationRange>,
    names: Seq<AllocationRange>,
    ps: Seq<(PagedCacheLayout, int)>,
)
    requires
        same_steps(r0, r1),
    ensures
        records_placed(d.den(), r0, p) ==> records_placed(d.den(), r1, p),
        ranges_from_open(d, r0, p, made) ==> ranges_from_open(d, r1, p, made),
        r1.given == r0.given && made_given(d, r0, made) ==> made_given(d, r1, made),
        names_logged(r0, p, names) ==> names_logged(r1, p, names),
        marked_ranges(r0, p, made) ==> marked_ranges(r1, p, made),
        pools_held(d.den(), r0, ps) ==> pools_held(d.den(), r1, ps),
{
    reveal(same_steps);
    reveal(records_placed);
    reveal(ranges_from_open);
    reveal(made_given);
    reveal(names_logged);
    reveal(marked_ranges);
    reveal(pools_held);
    if r1.given == r0.given && made_given(d, r0, made) {
        assert forall|i: int|
            0 <= i < made.len() && !host_row(
                d,
                made[i].device,
            ) implies #[trigger] range_given_by_backend(r1, made[i]) by {
            assert(range_given_by_backend(r0, made[i]));
            reveal(range_given_by_backend);
            let g = choose|g: int|
                0 <= g < r0.given.len() && #[trigger] r0.given[g].0 == DeviceId(
                    made[i].device as nat,
                ) && r0.given[g].1 <= made[i].first && made[i].first + made[i].size <= r0.given[g].1
                    + r0.given[g].2;
            assert(r1.given[g].0 == DeviceId(made[i].device as nat));
        }
    }
}

/// What was seen also depends on the shape of the records.
pub proof fn lemma_same_seen(d: Deployment, r0: Run, r1: Run, k: nat)
    requires
        runs_agree_on_path(r0, r1),
        same_shape(r0, r1),
        seen_upto(d, r0, k),
    ensures
        seen_upto(d, r1, k),
{
    lemma_same_sent(r0, r1);
    reveal(seen_upto);
    let n = r0.invocations.len();
    if n > 0 {
        // Past the last record there is nothing to see.
        let last = if k < n {
            k
        } else {
            (n - 1) as nat
        };
        assert(logs_extended(r0.logs, r1.logs)) by {
            reveal(logs_extended);
        }
        assert(same_upto(r0, r1, last + 1)) by {
            reveal(same_upto);
        }
        assert(seen_upto(d, r0, last));
        lemma_seen_upto_grew(d, r0, r1, last);
    }
}

/// `r` with the unit `more` after the units of its first record.
spec fn one_unit_more(r: Run, more: UnitEvent) -> Run {
    let s = r.invocations[0];
    Run { invocations: seq![PlanInvocation { units: s.units.push(more), ..s }], ..r }
}

/// Control of `same_shape`, proved: a run of one record that was seen, and the same run with one
/// more unit in that record, whose event `j` has a part on `dev` that is in no log. The same was
/// submitted in both, and the second was not seen.
proof fn control_one_unit_more(d: Deployment, r: Run, more: UnitEvent, j: nat, dev: DeviceId)
    requires
        r.invocations.len() == 1,
        seen_upto(d, r, 0),
        j < more.events.len(),
        parts(d, r, EventRef { step: 0, unit: r.invocations[0].units.len(), local: j }).contains(
            dev,
        ),
        forall|m: int|
            !#[trigger] logged(
                r.logs,
                dev,
                m,
                EventRef { step: 0, unit: r.invocations[0].units.len(), local: j },
            ),
    ensures
        runs_agree_on_path(r, one_unit_more(r, more)),
        !same_shape(r, one_unit_more(r, more)),
        !seen_upto(d, one_unit_more(r, more), 0),
{
    let r1 = one_unit_more(r, more);
    let e = EventRef { step: 0, unit: r.invocations[0].units.len(), local: j };
    reveal(runs_agree_on_path);
    reveal(same_steps);
    assert(r1.invocations[0].units.len() == r.invocations[0].units.len() + 1);
    assert(!same_shape(r, r1)) by {
        reveal(same_shape);
    }
    assert(parts(d, r1, e) == parts(d, r, e));
    lemma_unseen_refused(d, r1, 0, e, dev);
}

} // verus!
