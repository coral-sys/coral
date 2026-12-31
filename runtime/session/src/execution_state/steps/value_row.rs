//! **The one batch entry of a record that computes a value** ([`lemma_one_row`]). It has one step,
//! which is its whole chain and gives no output, and the unit that the batch names holds this
//! step's value.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::value::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{lemma_value_at, is_value_record};
use coral_runtime_table_checks::batch::{Batch, BatchEntry};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{batch_steps, first_token_index, BatchedRequest};
use coral_runtime_table_checks::staged_facts::rows_most::BatchNumbers;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{record_picks::output_count_before, rows_most::most_of};
use coral_runtime_session_tables::lineage::requests::HeldValue;
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// The batch entry of step `n0`, as the call makes it.
// verus-lint: allow(no-new-open-spec): the fields of one entry
pub(in crate::execution_state) open spec fn entry_of_value(e: BatchEntry, n0: nat) -> bool {
    e.first == n0 && e.count == 1 && e.old == 0 && e.gives.first == 0 && e.gives.count == 0
        && e.way is None && e.chain@ == seq![StepId(n0)]
}

/// **A batch with this one entry is that of a value's record, and its numbers are those that the
/// call gives with it.**
pub(in crate::execution_state) proof fn lemma_one_row(
    b: Batch,
    v: HeldValue,
    unit: nat,
    n0: nat,
    m: BatchNumbers,
)
    requires
        b.requests@.len() == 1 && entry_of_value(b.requests@[0], n0) && n0 < usize::MAX,
        b.load@ == StepId(0) && b.held@ == Map::<(nat, nat), StepId>::empty().insert(
            (v.kind, unit),
            StepId(n0),
        ),
        m == (BatchNumbers { requests: 1, steps: 1, outputs: 0, count: 1, least: 1, end: 1 }),
    ensures
        b.wf() && row_of_value(b, v, unit, n0) && most_of(m, b),
{
    let e = b.requests@[0];
    b.lemma_batch();
    e.lemma_den();
    e.lemma_gives();
    let d = b.den()[0];
    assert(b.den() =~= seq![d] && d.chain == seq![StepId(n0)] && d.first == n0 && d.count == 1);
    assert(e.wf()) by {
        reveal(BatchEntry::wf);
        reveal(BatchedRequest::wf);
    }
    reveal_with_fuel(first_token_index, 2);
    assert(b.wf()) by {
        reveal(Batch::wf);
    }
    lemma_value_at(b, (v.kind, unit));
    assert(is_value_record(b)) by {
        reveal(is_value_record);
    }
    assert(b.steps() =~= seq![StepId(n0)]) by {
        reveal_with_fuel(batch_steps, 2);
    }
    reveal(row_of_value);
    assert(most_of(m, b)) by {
        reveal(most_of);
        reveal_with_fuel(output_count_before, 2);
    }
}

} // verus!
