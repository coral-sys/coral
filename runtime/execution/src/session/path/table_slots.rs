//! **How many staging slots the updates of the block tables take**: of one table and of all tables,
//! and that one table's share is within the sum. A submission may update every table, so the path
//! keeps the slots of all of them for each submission.
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_runs::{slot_rows, RUNS_MOST};
use coral_plan_ir::data::DeploymentData;
use vstd::prelude::*;

verus! {

/// What the slot counts depend on: the plans, the load plan's number, and the shape of each block
/// table (rows, entries per row).
pub type SlotCountInputs = (DeploymentData, int, Seq<(int, int)>);

/// `sizes` holds the shapes of the block tables as machine numbers.
#[verifier::opaque]
pub open(super) spec fn sizes_are(sizes: Seq<(usize, usize)>, shapes: Seq<(int, int)>) -> bool {
    sizes.len() == shapes.len() && forall|t: int|
        0 <= t < shapes.len() ==> #[trigger] shapes[t] == (sizes[t].0 as int, sizes[t].1 as int)
}

/// Some run that is less than the whole of a block table of shape `shape` is `n` bytes long.
#[verifier::opaque]
pub open(super) spec fn is_partial_run_len(shape: (int, int), n: int) -> bool {
    exists|r: int| 0 < r < shape.0 && #[trigger] slot_rows(r, shape.0) && n == 4 * (shape.1 * r)
}

/// How many staging slots of `n` bytes one update of a block table may take on a GPU. A run that
/// covers the whole table is the only run of its update.
#[verifier::opaque]
pub open(super) spec fn table_update_slot_count(shape: (int, int), n: int) -> nat {
    if n == 4 * (shape.1 * shape.0) {
        1
    } else if is_partial_run_len(shape, n) {
        RUNS_MOST as nat
    } else {
        0
    }
}

/// How many slots an update of every table may take: the sum over the tables. Two tables of one
/// shape take twice as many.
#[verifier::opaque]
pub open(super) spec fn all_tables_slot_count(shapes: Seq<(int, int)>, n: int) -> nat
    decreases shapes.len(),
{
    if shapes.len() == 0 {
        0
    } else {
        all_tables_slot_count(shapes.drop_last(), n) + table_update_slot_count(shapes.last(), n)
    }
}

/// The sum over `t + 1` tables is the sum over `t` tables plus the share of table `t`.
pub(super) proof fn lemma_table_more(shapes: Seq<(int, int)>, t: int, n: int)
    requires
        0 <= t < shapes.len(),
    ensures
        all_tables_slot_count(shapes.take(0), n) == 0,
        all_tables_slot_count(shapes.take(t + 1), n) == all_tables_slot_count(shapes.take(t), n)
            + table_update_slot_count(shapes[t], n),
{
    reveal(all_tables_slot_count);
    assert(shapes.take(t + 1).drop_last() =~= shapes.take(t) && shapes.take(t + 1).last()
        == shapes[t]);
}

/// If the sum is positive, some table has a positive share.
pub(super) proof fn lemma_some_table(shapes: Seq<(int, int)>, n: int) -> (t: int)
    requires
        all_tables_slot_count(shapes, n) > 0,
    ensures
        0 <= t < shapes.len() && table_update_slot_count(shapes[t], n) > 0,
    decreases shapes.len(),
{
    reveal(all_tables_slot_count);
    if table_update_slot_count(shapes.last(), n) > 0 {
        shapes.len() - 1
    } else {
        lemma_some_table(shapes.drop_last(), n)
    }
}

/// **The share of table `t` is within the sum.**
pub(super) proof fn lemma_table_within(shapes: Seq<(int, int)>, t: int, n: int)
    requires
        0 <= t < shapes.len(),
    ensures
        table_update_slot_count(shapes[t], n) <= all_tables_slot_count(shapes, n),
    decreases shapes.len(),
{
    reveal_with_fuel(all_tables_slot_count, 2);
    if t < shapes.len() - 1 {
        assert(shapes.drop_last()[t] == shapes[t]);
        lemma_table_within(shapes.drop_last(), t, n);
    }
}

} // verus!
