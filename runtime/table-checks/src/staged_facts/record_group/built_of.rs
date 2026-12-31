//! A [`CheckedStepInvocations`] as a ghost value, from its parts. It is for one use alone: the
//! check that a session's open premises do not contradict each other needs a value to speak of. No
//! code can run with it: `with_tables` alone makes a real one.
use super::*;

verus! {

/// The changes `c` are what the step of `record` does to the tables of `s`, and `tables` says so:
/// the lines of `CheckedStepInvocations::checked_against_tables`.
pub closed spec fn checked_on(
    c: Seq<TableChanges>,
    record: CheckedBlock,
    tables: Seq<Option<StepTableUpdate>>,
    s: TableState,
) -> bool {
    made_of(c, tables, s.tables()) && counts_made(c, record.made())
}

/// **The checked record that has these fields.** `changes`: the words of each block table that it
/// changes; `sent`: the runs that send them. The `requires` is the type's invariant.
pub proof fn lemma_checked_record_of(
    changes: Vec<TableChanges>,
    sent: Ragged<TableRun>,
    record: CheckedBlock,
    tables: Seq<Option<StepTableUpdate>>,
) -> (x: CheckedStepInvocations)
    requires
        changes@.len() == tables.len() && step_checked(record, sent, tables),
    ensures
        x.record() == record && x.tables() == tables && x.updates() == sent,
        forall|s: TableState|
            checked_on(changes@, record, tables, s) ==> #[trigger] x.checked_against_tables(s),
{
    CheckedStepInvocations { changes, sent, record, tables: Ghost(tables) }
}

} // verus!
