//! **Every entry fact about outputs that the GPUs keep has its source** (`kept_sourced`), which
//! `lemma_others_sourced` needs for facts of this kind.
//!
//! If the list of kept outputs has entries, the last record that wrote them left each one
//! (`kept_entry::lemma_kept_entry`, `sources::lemma_outputs_sourced`).
//!
//! If it is empty, because no record wrote them yet or the last one had no output, the fact says
//! nothing (`sources::lemma_no_outputs_sourced`).
//!
//! Under a rule without a feed edge no plan has such a fact (`no_last_picks`), so there is nothing
//! to show.
#[cfg(verus_keep_ghost)]
use {
    super::kept_outputs_run::*,
    super::kept_entry::lemma_kept_entry,
    super::opened_rule::{lemma_no_last_pick, no_last_picks},
    super::others_join::lemma_entry_of,
    super::buffer_part_sources::entry_data,
    super::sources::{lemma_no_outputs_sourced, lemma_outputs_sourced},
    super::weights_sourced::{RunUpToInvocation, weights_ready},
    coral_runtime_table_checks::staged_facts::record_params::param_is,
    coral_runtime_table_checks::staged_facts::rows_param::param_term,
    coral_plan_ir::data::*,
    coral_plan_dataflow::kept_picks::*,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::unfinished_run::unfinished_physical,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **Each entry fact of records 1 to `k` about kept outputs has its source.**
#[verifier::opaque]
pub open spec fn kept_sourced(dx: DeploymentData, r: Run, k: nat) -> bool {
    forall|m: int, e: int|
        0 < m <= k && m < r.invocations.len() && 0 <= e
            < dx.plans@[r.invocations[m].plan as int].entry@.len() && kept_pick(
            (#[trigger] entry_data(dx, r, m, e)).den(),
        ) ==> entry_sourced(dx.den(), r, m, e)
}

/// **`kept_sourced` holds for a session that states what its records name and count**
/// (`kept_records_match`).
pub proof fn lemma_kept_sourced(dx: DeploymentData, w: RunUpToInvocation, x: KeptOutputsRun)
    requires
        weights_ready(dx, w) && picks_followed(dx, x.key_params) && kept_records_match(
            dx,
            w.r,
            x,
            w.last_record,
        ),
    ensures
        kept_sourced(dx, w.r, w.last_record),
{
    let (d, r, k) = (dx.den(), w.r, w.last_record);
    reveal(kept_records_match);
    assert(unfinished_physical(d, r, k)) by {
        reveal(weights_ready);
    }
    lemma_finished_invocations(d, r, k);
    assert forall|m: int, e: int|
        0 < m <= k && m < r.invocations.len() && 0 <= e
            < dx.plans@[r.invocations[m].plan as int].entry@.len() && kept_pick(
            (#[trigger] entry_data(dx, r, m, e)).den(),
        ) implies entry_sourced(d, r, m, e) by {
        if x.before(m).len() > 0 {
            let jy = lemma_kept_entry(dx, w, x, (m, e));
            lemma_outputs_sourced(d, r, (m, e), jy);
        } else {
            assert(invocation_physical(d, r.invocations[m]));
            assert(args_ok(d, r.invocations[m].plan, r.invocations[m].args)) by {
                reveal(invocation_physical);
            }
            lemma_entry_of(dx, r, m, e);
            assert(reader_counts(r, x, m));
            lemma_empty_list(dx, r, x, m, e);
        }
    }
    reveal(kept_sourced);
}

/// If the list of kept outputs is empty, the fact says nothing: it counts its entries by the
/// parameter `x.n.prev`, which is 0.
proof fn lemma_empty_list(dx: DeploymentData, r: Run, x: KeptOutputsRun, m: int, e: int)
    requires
        picks_followed(dx, x.key_params) && reader_counts(r, x, m),
        x.before(m).len() == 0,
        r.invocations[m].plan < dx.plans@.len() && 0 <= e
            < dx.plans@[r.invocations[m].plan as int].entry@.len(),
        kept_pick(entry_data(dx, r, m, e).den()),
        entry_of(dx.den(), r, m)[e] == entry_data(dx, r, m, e).den(),
    ensures
        entry_sourced(dx.den(), r, m, e),
{
    let (q, p) = (r.invocations[m].plan as int, x.key_params.prev);
    assert(pick_form(dx, x.key_params, q, dx.plans@[q].entry@[e])) by {
        reveal(picks_followed);
        assert(pick_followed(dx, x.key_params, q, e));
        reveal(pick_followed);
    }
    assert(param_is(r.invocations[m].args.ints, p, 0)) by {
        reveal(reader_counts);
    }
    if let MemAssert::Stores { view, .. } = entry_data(dx, r, m, e).den() {
        reveal(pick_form);
        assert(view.bounds[0] == param_term(p as nat)) by {
            assert(view.bounds[0].terms =~= param_term(p as nat).terms
                && view.bounds[0].stride_terms =~= param_term(p as nat).stride_terms);
        }
        lemma_no_outputs_sourced(dx.den(), r, m, e, p);
    }
}

/// **`kept_sourced` also holds for a session whose rule has no feed edge**, since no plan states
/// such a fact.
pub proof fn lemma_none_sourced(dx: DeploymentData, r: Run, k: nat)
    requires
        no_last_picks(dx),
        forall|m: int|
            0 <= m <= k && m < r.invocations.len() ==> (#[trigger] r.invocations[m]).plan
                < dx.plans@.len(),
    ensures
        kept_sourced(dx, r, k),
{
    reveal(kept_sourced);
    assert forall|m: int, e: int|
        0 < m <= k && m < r.invocations.len() && 0 <= e
            < dx.plans@[r.invocations[m].plan as int].entry@.len() implies !kept_pick(
        (#[trigger] entry_data(dx, r, m, e)).den(),
    ) by {
        assert(r.invocations[m].plan < dx.plans@.len());
        lemma_no_last_pick(dx, r.invocations[m].plan as int, e);
        reveal(AssertData::den);
    }
}

} // verus!
