//! **A run of table words that a record sent is the one that its update gave.**
use super::*;

verus! {

/// **What `table_sent::lemma_run_call` requires for run `j` of noted update `i`**, for every copy
/// of the update plan `made.0[x]`: the plan as it was read, a run inside the table and of the
/// plan's length, its bytes, and the record's plan, integers and given bytes. `at`: `next`, `i` and
/// `j`.
pub proof fn lemma_run_given<U>(
    of: (DeploymentData, int, Option<(int, int)>),
    plans: Seq<PlanOpened<U>>,
    made: (Seq<UpdatePlan>, Seq<Option<PlanBlockWriter>>, int),
    homes: (Ragged<usize>, Seq<AllocationRange>),
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    at: (nat, int, int),
) -> (x: int)
    requires
        table_matches_notes(of, plans, made, homes, tables, records, at.0),
        0 <= at.1 < tables.0.len() && 0 <= at.2 < tables.0[at.1].update.sent.len(),
    ensures
        0 <= x < made.0.len() && of.2 is Some && update_opened(
            of.0,
            made.0[x],
            of.2->Some_0.0,
            of.2->Some_0.1,
        ),
        ({
            let run = tables.0[at.1].update.sent[at.2];
            let k = record_of_noted_run(tables, at.1, at.2);
            &&& run_sent_by_plan(made.0[x], of.2->Some_0.1, run, records.0[k], records.1[k].plan)
                && runs_no_step(records, k)
            &&& 0 <= run.spec_first_row() && run.spec_row_count() == made.0[x].rows
                && run.spec_first_row() + run.spec_row_count() <= of.2->Some_0.0
            &&& run.spec_bytes().len() == 4 * (of.2->Some_0.1 * run.spec_row_count())
        }),
{
    let (_, i, j) = at;
    let (t, u) = (tables.0[i], tables.0[i].update);
    let run = u.sent[j];
    let k = record_of_noted_run(tables, i, j);
    reveal(table_matches_notes);
    assert(of.2 == Some((t.rows, u.width)) && u.after.len() == u.width * t.rows) by {
        reveal(tables_shaped);
    }
    assert(run_right(run, u.width, u.after) && runs_no_step(records, k)) by {
        reveal(table_updates_sent_whole);
        reveal(update_of);
        assert(runs_no_step(records, tables.2[i] + j));
    }
    reveal(update_given);
    assert(run_sent(made.0, u.width, run, records.0[k], records.1[k].plan));
    reveal(run_sent);
    let x = choose|x: int|
        0 <= x < made.0.len() && run_sent_by_plan(
            #[trigger] made.0[x],
            u.width,
            run,
            records.0[k],
            records.1[k].plan,
        );
    assert(run_sent_by_plan(made.0[x], u.width, run, records.0[k], records.1[k].plan));
    assert(run.spec_row_count() == made.0[x].rows) by {
        reveal(run_sent_by_plan);
    }
    assert(update_opened(of.0, made.0[x], t.rows, u.width)) by {
        reveal(table_opened);
        reveal(updates_opened);
    }
    assert(0 < u.width) by {
        reveal(update_opened);
    }
    lemma_run_inside(run, u.width, t.rows, u.after);
    x
}

/// A run of a table's words lies in its rows.
pub proof fn lemma_run_inside(run: TableRun, width: int, rows: int, words: Seq<u32>)
    requires
        run_right(run, width, words) && words.len() == width * rows && 0 < width,
    ensures
        0 <= run.spec_first_row() && run.spec_first_row() + run.spec_row_count() <= rows
            && run.spec_bytes().len() == 4 * (width * run.spec_row_count()),
{
    reveal(holds_words);
    let (a, n) = (run.spec_first_row(), run.spec_row_count());
    lemma_mul_is_distributive_add(width, a, n);
    lemma_mul_is_commutative(width, a);
    lemma_mul_inequality_converse(0, a, width);
    lemma_mul_is_commutative(width, a + n);
    lemma_mul_is_commutative(width, rows);
    lemma_mul_inequality_converse(a + n, rows, width);
}

} // verus!
