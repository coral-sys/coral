//! **How many staging slots the runs of a submission's table updates take** (`runs_slot_count`):
//! one per run, of the run's length, on each GPU, and no outbox. So they are never more than the
//! path counted for one update of every table (`lemma_group_within`), and the token record after
//! them still finds its own slots.
#[cfg(verus_keep_ghost)]
use {
    super::StepSubmissionInvocations,
    crate::session::names::plan_takes::copies_plan,
    crate::session::path::groups::*,
    crate::session::path::each_table::{ahead, lemma_run_from},
    coral_runtime_table_checks::staged_facts::record_group::{all_runs, runs_of_tables_below},
    crate::session::path::table_slots::{
        lemma_table_more, is_partial_run_len, table_update_slot_count, all_tables_slot_count,
        SlotCountInputs,
    },
    crate::session::path::send::{joins_flying, room_for},
    crate::session::path::slots::counts::{
        ticket_has_length, lemma_flying_push, lemma_one_back, within_plan,
    },
    crate::session::path::InFlightSubmission,
    coral_collections::ragged::Ragged,
    coral_runtime_table_checks::staged_facts::device_table::{of_table, TableRun},
    coral_runtime_table_checks::staged_facts::table_open::UpdatePlan,
    coral_runtime_table_checks::staged_facts::table_runs::{doubled, slot_rows, RUNS_MOST},
    coral_runtime_runner::runner::record::between::DeviceTickets,
    coral_plan_ir::data::DeploymentData,
    coral_runtime_plugin::plugin::backend::Backend,
    vstd::arithmetic::mul::lemma_mul_equality_converse,
};
use vstd::prelude::*;

verus! {

/// The slots of `n` bytes that a run of `rows` rows of `width` words takes on a GPU: one staging
/// slot of its own length, no outbox.
// verus-lint: allow(no-new-open-spec): one choice
pub open(in crate::session::path) spec fn run_slot_count(
    width: int,
    rows: int,
    n: int,
    back: bool,
) -> nat {
    if !back && n == 4 * (width * rows) {
        1
    } else {
        0
    }
}

/// The slots that the first `i` runs take, each as wide as a row of its own table. `shapes`: the
/// rows of each table and the entries in one.
#[verifier::opaque]
pub open(in crate::session::path) spec fn runs_slot_count(
    shapes: Seq<(int, int)>,
    runs: Seq<TableRun>,
    i: int,
    n: int,
    back: bool,
) -> nat
    decreases i,
{
    if i <= 0 {
        0
    } else {
        runs_slot_count(shapes, runs, i - 1, n, back) + run_slot_count(
            shapes[runs[i - 1].spec_table()].1,
            runs[i - 1].spec_row_count(),
            n,
            back,
        )
    }
}

/// **A record of update plan `u` takes no more slots than its run**, on any GPU.
#[verifier::opaque]
pub open(in crate::session::path) spec fn update_within_run_slots(
    raw: DeploymentData,
    u: UpdatePlan,
    width: int,
) -> bool {
    forall|x: u64, n: int, back: bool| #[trigger]
        plan_slot_count(raw, u.plan as int, x, n, back) <= run_slot_count(
            width,
            u.rows as int,
            n,
            back,
        )
}

/// **The runs are those of one update** of a table of `rows` rows: at most `RUNS_MOST`, in order,
/// without overlap, each of a length that has a slot.
#[verifier::opaque]
pub open(in crate::session::path) spec fn runs_ordered(runs: Seq<TableRun>, rows: int) -> bool {
    &&& runs.len() <= RUNS_MOST
    &&& forall|i: int|
        0 <= i < runs.len() ==> 0 <= (#[trigger] runs[i]).spec_first_row() && 0
            < runs[i].spec_row_count() && runs[i].spec_first_row() + runs[i].spec_row_count()
            <= rows && slot_rows(runs[i].spec_row_count(), rows)
    &&& forall|i: int, j: int|
        0 <= i < j < runs.len() ==> (#[trigger] runs[i]).spec_first_row() + runs[i].spec_row_count()
            <= (#[trigger] runs[j]).spec_first_row()
}

/// The first `i` runs take at most `i` slots, and no outbox.
proof fn lemma_most_one(shapes: Seq<(int, int)>, runs: Seq<TableRun>, i: int, n: int, back: bool)
    requires
        0 <= i,
    ensures
        runs_slot_count(shapes, runs, i, n, back) <= i,
        back ==> runs_slot_count(shapes, runs, i, n, back) == 0,
    decreases i,
{
    reveal(runs_slot_count);
    if i > 0 {
        lemma_most_one(shapes, runs, i - 1, n, back);
    }
}

/// If no run has the length, no slot of that length is taken.
proof fn lemma_none_so_long(
    shapes: Seq<(int, int)>,
    runs: Seq<TableRun>,
    i: int,
    n: int,
    back: bool,
)
    requires
        forall|j: int|
            0 <= j < i ==> run_slot_count(
                shapes[(#[trigger] runs[j]).spec_table()].1,
                runs[j].spec_row_count(),
                n,
                back,
            ) == 0,
    ensures
        runs_slot_count(shapes, runs, i, n, back) == 0,
    decreases i,
{
    reveal(runs_slot_count);
    if i > 0 {
        lemma_none_so_long(shapes, runs, i - 1, n, back);
    }
}

/// **The runs of one table's update take no more than the path counted for it**, since a run that
/// covers the whole table is the only one.
proof fn lemma_runs_within(shapes: Seq<(int, int)>, t: int, runs: Seq<TableRun>, i: int, n: int)
    requires
        0 <= t < shapes.len() && of_table(runs, t),
        runs_ordered(runs, shapes[t].0),
        0 < shapes[t].1,
        0 <= i <= runs.len(),
    ensures
        runs_slot_count(shapes, runs, i, n, false) <= table_update_slot_count(shapes[t], n),
{
    let (rows, w) = shapes[t];
    reveal(of_table);
    reveal(runs_ordered);
    reveal(table_update_slot_count);
    lemma_most_one(shapes, runs, i, n, false);
    if forall|j: int|
        0 <= j < i ==> run_slot_count(
            shapes[(#[trigger] runs[j]).spec_table()].1,
            runs[j].spec_row_count(),
            n,
            false,
        ) == 0 {
        lemma_none_so_long(shapes, runs, i, n, false);
    } else {
        let j = choose|j: int|
            0 <= j < i && run_slot_count(
                shapes[(#[trigger] runs[j]).spec_table()].1,
                runs[j].spec_row_count(),
                n,
                false,
            ) != 0;
        let r = runs[j].spec_row_count();
        assert(runs[j].spec_table() == t);
        assert(n == 4 * (w * r));
        if n == 4 * (w * rows) {
            lemma_mul_equality_converse(w, r, rows);
            // This run has every row, so no other run has any.
            if runs.len() > 1 {
                let o = if j == 0 {
                    1int
                } else {
                    0
                };
                assert(0 < runs[o].spec_row_count() && 0 <= runs[o].spec_first_row()
                    && runs[o].spec_first_row() + runs[o].spec_row_count() <= rows);
                assert(false);
            }
        } else {
            assert(r < rows);
            assert(slot_rows(r, rows) && n == 4 * (w * r));
            reveal(is_partial_run_len);
        }
    }
}

// ---------------------------------------------------------------- The runs of every table
/// The runs of table `t` in a submission: each names table `t`, and if there are any, they are
/// those of an update of a table of this shape, each with the bytes of its rows.
#[verifier::opaque]
pub open(in crate::session::path) spec fn list_fits(
    shape: (int, int),
    t: int,
    runs: Seq<TableRun>,
) -> bool {
    &&& of_table(runs, t)
    &&& runs.len() > 0 ==> 0 < shape.1 && runs_ordered(runs, shape.0) && forall|i: int|
        0 <= i < runs.len() ==> (#[trigger] runs[i]).spec_bytes().len() == 4 * (shape.1
            * runs[i].spec_row_count())
}

/// **The runs of a submission are those of one update of each table**, table after table.
#[verifier::opaque]
pub open(in crate::session::path) spec fn lists_fit(g: StepSubmissionInvocations) -> bool {
    &&& g.lists@.len() == g.shapes.len() && g.runs == all_runs(g.lists)
    &&& forall|t: int| 0 <= t < g.lists@.len() ==> list_fits(g.shapes[t], t, #[trigger] g.lists@[t])
}

/// **A record of any update plan of any table takes no more slots than its run**
/// (`update_within_run_slots`).
#[verifier::opaque]
pub open(in crate::session::path) spec fn plans_light(
    raw: DeploymentData,
    update: Ragged<UpdatePlan>,
    shapes: Seq<(int, int)>,
) -> bool {
    forall|t: int, x: int|
        0 <= t < shapes.len() && 0 <= x < update@[t].len() ==> update_within_run_slots(
            raw,
            #[trigger] update@[t][x],
            shapes[t].1,
        )
}

/// **Run `i` of a submission is a run of its own table**: within its rows, of a length that has a
/// slot, with the bytes of its rows.
pub(in crate::session::path) proof fn lemma_run_here(g: StepSubmissionInvocations, i: int)
    requires
        lists_fit(g) && 0 <= i < g.runs.len(),
    ensures
        0 <= g.table_at(i) < g.shapes.len() && 0 < g.width_at(i),
        ({
            let (run, rows) = (g.runs[i], g.shapes[g.table_at(i)].0);
            &&& 0 <= run.spec_first_row() && 0 < run.spec_row_count() && run.spec_first_row()
                + run.spec_row_count() <= rows && slot_rows(run.spec_row_count(), rows)
            &&& run.spec_bytes().len() == 4 * (g.width_at(i) * run.spec_row_count())
        }),
{
    reveal(lists_fit);
    let (t, j) = lemma_run_from(g.lists, g.lists@.len() as int, i);
    assert(list_fits(g.shapes[t], t, g.lists@[t]));
    reveal(list_fits);
    reveal(of_table);
    reveal(runs_ordered);
    assert(g.lists@[t][j].spec_table() == t);
}

/// Run `j` in table `t`'s own list names table `t`.
pub(in crate::session::path) proof fn lemma_run_table(g: StepSubmissionInvocations, t: int, j: int)
    requires
        lists_fit(g) && 0 <= t < g.lists@.len() && 0 <= j < g.lists@[t].len(),
    ensures
        g.lists@[t][j].spec_table() == t && g.runs == all_runs(g.lists),
{
    reveal(lists_fit);
    assert(list_fits(g.shapes[t], t, g.lists@[t]));
    reveal(list_fits);
    reveal(of_table);
}

/// Two lists with the same first `i` runs take the same slots for them.
proof fn lemma_slots_same(
    shapes: Seq<(int, int)>,
    a: Seq<TableRun>,
    b: Seq<TableRun>,
    i: int,
    n: int,
    back: bool,
)
    requires
        i <= a.len() && i <= b.len() && forall|j: int| 0 <= j < i ==> a[j] == b[j],
    ensures
        runs_slot_count(shapes, a, i, n, back) == runs_slot_count(shapes, b, i, n, back),
    decreases i,
{
    reveal(runs_slot_count);
    if i > 0 {
        lemma_slots_same(shapes, a, b, i - 1, n, back);
    }
}

/// The slots of two joined lists are the sum of both.
proof fn lemma_slots_both(
    shapes: Seq<(int, int)>,
    a: Seq<TableRun>,
    b: Seq<TableRun>,
    j: int,
    n: int,
    back: bool,
)
    requires
        0 <= j <= b.len(),
    ensures
        runs_slot_count(shapes, a + b, a.len() + j, n, back) == runs_slot_count(
            shapes,
            a,
            a.len() as int,
            n,
            back,
        ) + runs_slot_count(shapes, b, j, n, back),
    decreases j,
{
    if j == 0 {
        lemma_slots_same(shapes, a + b, a, a.len() as int, n, back);
        assert(runs_slot_count(shapes, b, 0, n, back) == 0) by {
            reveal(runs_slot_count);
        }
    } else {
        lemma_slots_both(shapes, a, b, j - 1, n, back);
        reveal(runs_slot_count);
        assert((a + b)[a.len() + j - 1] == b[j - 1]);
    }
}

/// More runs take at least as many slots.
proof fn lemma_slots_grow(
    shapes: Seq<(int, int)>,
    runs: Seq<TableRun>,
    i: int,
    j: int,
    n: int,
    back: bool,
)
    requires
        0 <= i <= j,
    ensures
        runs_slot_count(shapes, runs, i, n, back) <= runs_slot_count(shapes, runs, j, n, back),
    decreases j - i,
{
    if i < j {
        lemma_slots_grow(shapes, runs, i, j - 1, n, back);
        reveal(runs_slot_count);
    }
}

/// The runs of the first `m` tables take no more than the path counted for these tables.
proof fn lemma_lists_within(shapes: Seq<(int, int)>, lists: Ragged<TableRun>, m: int, n: int)
    requires
        0 <= m <= lists@.len() && lists@.len() == shapes.len(),
        forall|t: int| 0 <= t < lists@.len() ==> list_fits(shapes[t], t, #[trigger] lists@[t]),
    ensures
        runs_slot_count(shapes, runs_of_tables_below(lists, m), ahead(lists, m) as int, n, false)
            <= all_tables_slot_count(shapes.take(m), n),
    decreases m,
{
    if m == 0 {
        reveal(runs_of_tables_below);
        reveal(runs_slot_count);
    } else {
        let t = m - 1;
        let (before, own) = (runs_of_tables_below(lists, t), lists@[t]);
        lemma_lists_within(shapes, lists, t, n);
        assert(runs_of_tables_below(lists, m) == before + own) by {
            reveal(runs_of_tables_below);
        }
        lemma_table_more(shapes, t, n);
        lemma_slots_both(shapes, before, own, own.len() as int, n, false);
        assert(list_fits(shapes[t], t, own));
        reveal(list_fits);
        if own.len() > 0 {
            lemma_runs_within(shapes, t, own, own.len() as int, n);
        } else {
            reveal(runs_slot_count);
        }
    }
}

/// **The runs of a submission take no more than the path counted for one**, and no outbox, since
/// each table's runs stay within that table's share.
proof fn lemma_group_within(g: StepSubmissionInvocations, i: int, n: int, back: bool)
    requires
        lists_fit(g) && 0 <= i <= g.runs.len(),
    ensures
        runs_slot_count(g.shapes, g.runs, i, n, back) <= if back {
            0
        } else {
            all_tables_slot_count(g.shapes, n)
        },
{
    if back {
        lemma_most_one(g.shapes, g.runs, i, n, back);
    } else {
        reveal(lists_fit);
        lemma_lists_within(g.shapes, g.lists, g.lists@.len() as int, n);
        assert(g.shapes.take(g.shapes.len() as int) =~= g.shapes);
        lemma_slots_grow(g.shapes, g.runs, i, g.runs.len() as int, n, back);
    }
}

/// The tickets of the first `i` runs hold no more slots than those runs take, and no outbox.
#[verifier::opaque]
pub open(in crate::session::path) spec fn tickets_within_run_slots<B: Backend>(
    devs: int,
    fs: Seq<DeviceTickets<B>>,
    g: StepSubmissionInvocations,
    i: int,
) -> bool {
    &&& forall|j: int| 0 <= j < fs.len() ==> (#[trigger] fs[j]).reads@.len() == 0
    &&& forall|d: int, n: int, back: bool|
        0 <= d < devs ==> #[trigger] flying_slots(fs, d, n, back) <= runs_slot_count(
            g.shapes,
            g.runs,
            i,
            n,
            back,
        )
}

/// Without tickets no slot is held.
pub(in crate::session::path) proof fn lemma_light_start<B: Backend>(
    devs: int,
    g: StepSubmissionInvocations,
)
    ensures
        tickets_within_run_slots(devs, Seq::<DeviceTickets<B>>::empty(), g, 0),
{
    reveal(tickets_within_run_slots);
    reveal(flying_slots);
}

/// A record of an update plan has no ticket of a readback, since that would hold an outbox.
pub(in crate::session::path) proof fn lemma_no_outbox<B: Backend>(
    raw: DeploymentData,
    u: UpdatePlan,
    width: int,
    devs: Seq<B>,
    f: DeviceTickets<B>,
)
    requires
        within_plan(raw, u.plan as int, devs, f),
        update_within_run_slots(raw, u, width),
        forall|j: int| 0 <= j < f.reads@.len() ==> (#[trigger] f.reads@[j]).0 < devs.len(),
    ensures
        f.reads@.len() == 0,
{
    if f.reads@.len() > 0 {
        let t = f.reads@[0];
        let (d, n) = (t.0 as int, ticket_len::<B>(t.1));
        reveal(within_plan);
        reveal(update_within_run_slots);
        assert(flying_slots(seq![f], d, n, true) <= plan_slot_count(
            raw,
            u.plan as int,
            devs[d].view().device.0 as u64,
            n,
            true,
        ));
        assert(flying_slots(seq![f], d, n, true) == 0);
        lemma_one_back(f, d, n);
        f.reads@.lemma_filter_contains(ticket_has_length::<B>(d, n), 0);
    }
}

/// **After run `i`**, its tickets hold no more than what the first `i + 1` runs take.
pub(in crate::session::path) proof fn lemma_light_more<B: Backend>(
    raw: DeploymentData,
    u: UpdatePlan,
    devs: Seq<B>,
    fs: Seq<DeviceTickets<B>>,
    f: DeviceTickets<B>,
    g: StepSubmissionInvocations,
    i: int,
)
    requires
        tickets_within_run_slots(devs.len() as int, fs, g, i),
        within_plan(raw, u.plan as int, devs, f),
        update_within_run_slots(raw, u, g.width_at(i)),
        0 <= i < g.runs.len() && g.runs[i].spec_row_count() == u.rows,
        forall|j: int| 0 <= j < f.reads@.len() ==> (#[trigger] f.reads@[j]).0 < devs.len(),
    ensures
        tickets_within_run_slots(devs.len() as int, fs.push(f), g, i + 1),
{
    lemma_no_outbox(raw, u, g.width_at(i), devs, f);
    reveal(tickets_within_run_slots);
    let gs = fs.push(f);
    assert forall|d: int, n: int, back: bool| 0 <= d < devs.len() implies #[trigger] flying_slots(
        gs,
        d,
        n,
        back,
    ) <= runs_slot_count(g.shapes, g.runs, i + 1, n, back) by {
        lemma_flying_push(fs, f, d, n, back);
        reveal(within_plan);
        reveal(update_within_run_slots);
        reveal_with_fuel(runs_slot_count, 2);
        assert(flying_slots(fs, d, n, back) <= runs_slot_count(g.shapes, g.runs, i, n, back));
        assert(plan_slot_count(raw, u.plan as int, devs[d].view().device.0 as u64, n, back)
            <= run_slot_count(g.width_at(i), u.rows as int, n, back));
    }
}

/// **There is room for run `i`** in a submission whose token record has plan `g.plan`.
pub(in crate::session::path) proof fn lemma_room_run<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    out: Seq<InFlightSubmission<B>>,
    u: UpdatePlan,
    g: StepSubmissionInvocations,
    i: int,
)
    requires
        of.2 == g.shapes && lists_fit(g),
        0 <= i < g.runs.len() && g.runs[i].spec_row_count() == u.rows,
        update_within_run_slots(of.0, u, g.width_at(i)),
        tickets_within_run_slots(devs.len() as int, joins_flying(out, i == 0), g, i),
        0 <= g.plan < of.0.plans@.len() && g.plan != of.1,
    ensures
        room_for(of, devs, joins_flying(out, i == 0), u.plan as int, g.plan),
{
    let fs = joins_flying(out, i == 0);
    reveal(room_for);
    assert forall|d: int, n: int, back: bool| 0 <= d < devs.len() implies #[trigger] flying_slots(
        fs,
        d,
        n,
        back,
    ) + plan_slot_count(of.0, u.plan as int, devs[d].view().device.0 as u64, n, back)
        <= max_submission_slots(of, g.plan, devs[d].view().device.0 as u64, n, back) by {
        reveal(tickets_within_run_slots);
        reveal(update_within_run_slots);
        reveal(max_submission_slots);
        reveal_with_fuel(runs_slot_count, 2);
        lemma_group_within(g, i + 1, n, back);
        assert(plan_slot_count(of.0, u.plan as int, devs[d].view().device.0 as u64, n, back)
            <= run_slot_count(g.width_at(i), u.rows as int, n, back));
        assert(runs_slot_count(g.shapes, g.runs, i + 1, n, back) == runs_slot_count(
            g.shapes,
            g.runs,
            i,
            n,
            back,
        ) + run_slot_count(g.width_at(i), u.rows as int, n, back));
    }
}

/// **There is room for the token record** after all the runs, or alone.
pub(in crate::session::path) proof fn lemma_room_token<B: Backend>(
    of: SlotCountInputs,
    devs: Seq<B>,
    out: Seq<InFlightSubmission<B>>,
    g: StepSubmissionInvocations,
)
    requires
        of.2 == g.shapes && lists_fit(g),
        tickets_within_run_slots(
            devs.len() as int,
            joins_flying(out, g.runs.len() == 0),
            g,
            g.runs.len() as int,
        ),
        0 <= g.plan < of.0.plans@.len() && g.plan != of.1 && !copies_plan(of.0, g.plan),
    ensures
        room_for(of, devs, joins_flying(out, g.runs.len() == 0), g.plan, g.plan),
{
    let (u, fs) = (g.runs.len() as int, joins_flying(out, g.runs.len() == 0));
    reveal(room_for);
    assert forall|d: int, n: int, back: bool| 0 <= d < devs.len() implies #[trigger] flying_slots(
        fs,
        d,
        n,
        back,
    ) + plan_slot_count(of.0, g.plan, devs[d].view().device.0 as u64, n, back)
        <= max_submission_slots(of, g.plan, devs[d].view().device.0 as u64, n, back) by {
        reveal(tickets_within_run_slots);
        reveal(max_submission_slots);
        lemma_group_within(g, u, n, back);
        assert(flying_slots(fs, d, n, back) <= runs_slot_count(g.shapes, g.runs, u, n, back));
    }
}

} // verus!
