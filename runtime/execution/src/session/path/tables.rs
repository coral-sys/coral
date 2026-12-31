//! **`each_table::tables_each` still holds after every call of the path**
//! (`send::send_preserves_tables`), and **a new update joins it** once its last record was
//! submitted (`lemma_each_noted`).
//!
//! A single record notes nothing. Between two runs of one update, and after an update that failed
//! half way, the updates noted earlier still hold: their records lie below `next`, and the lists
//! only grow (`lemma_each_grow`). Waiting and reading change nothing that the group reads.
//!
//! An update is noted only after its token record was submitted. `update_follows_notes` is what the
//! note itself must say: it starts from the words of the last noted update, and has the table's
//! shape and pages of its pool. `group_out` and `runs_given` are what the lists must say: the runs
//! lie one after the other before the token record, those of later tables after them, each run was
//! sent right, and all these records were submitted whole.
#[cfg(verus_keep_ghost)]
use {
    crate::session::homes::opened::names_grew,
    crate::session::homes::AllocationRange,
    crate::session::path::calls::{path_later, read_gives, wait_gives},
    crate::session::path::each_table::{
        ahead, lemma_ahead_ends, lemma_noted_at, lemma_update_given, noted_all, one_table,
        tables_each, updates_given,
    },
    crate::session::path::groups::*,
    crate::session::path::send::{
        names_give, names_moved, refused, sent_one, send_preserves_tables,
        submitted_record_applied, SubmittedInvocationStep,
    },
    crate::session::path::view::{PathTables, PathView, TableNotes},
    crate::session::path::PathFault,
    crate::session::opened_plans::PlanOpened,
    coral_collections::ragged::Ragged,
    coral_runtime_table_checks::staged_facts::block_table::{slots_fit, words_below},
    coral_runtime_table_checks::staged_facts::device_table::update_of,
    coral_runtime_table_checks::staged_facts::device_table::TableRun,
    coral_runtime_table_checks::staged_facts::record_group::{
        all_runs, lemma_part_noted, lemma_tables_of, step_checked, table_checked,
        CheckedStepInvocations, StepTableUpdate, TableState,
    },
    coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter,
    coral_runtime_table_checks::staged_facts::table_open::UpdatePlan,
    coral_runtime_runner::runner::record::kept::InvocationSubmission,
    coral_runtime_runner::runner::record::listed::owners::lemma_listed_number,
    coral_plan_ir::data::DeploymentData,
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel},
    coral_runtime_plugin::plugin::host::HostReadBytes,
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::execution::run::written::SubmittedInvocation,
    coral_spec::execution::run::EventRef,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The lists grow
/// **The noted updates still hold in longer lists**: each of their records lies below `next.0`, so
/// it is the same record there.
proof fn lemma_tables_grow<U>(
    of: (DeploymentData, int, Option<(int, int)>),
    plans: Seq<PlanOpened<U>>,
    made: (Seq<UpdatePlan>, Seq<Option<PlanBlockWriter>>, int),
    homes: (Ragged<usize>, Seq<AllocationRange>),
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    r: (
        (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
        (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    ),
    next: (nat, nat),
)
    requires
        table_matches_notes(of, plans, made, homes, tables, r.0, next.0),
        next.0 <= next.1 && next.0 <= r.0.1.len(),
        r.0.0.is_prefix_of(r.1.0) && r.0.1.is_prefix_of(r.1.1),
    ensures
        table_matches_notes(of, plans, made, homes, tables, r.1, next.1),
{
    reveal(table_matches_notes);
    assert(tables.1.len() == tables.0.len() && tables.2.len() == tables.0.len()) by {
        reveal(tables_chain);
    }
    assert(table_updates_sent_whole(tables, r.1, next.1)) by {
        lemma_whole_grow(tables, r.0, r.1, next);
    }
    assert(update_given(made.0, tables, r.1)) by {
        lemma_given_grow(made.0, tables, r.0, r.1, next.0);
    }
}

/// **`tables_each` still holds in longer lists**, table by table.
proof fn lemma_each_grow<U>(
    of: (DeploymentData, int),
    plans: Seq<PlanOpened<U>>,
    made: (Ragged<UpdatePlan>, Seq<Option<PlanBlockWriter>>),
    homes: (Ragged<usize>, Seq<AllocationRange>),
    tables: Seq<TableNotes>,
    r: (
        (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
        (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    ),
    next: (nat, nat),
)
    requires
        tables_each(of, plans, made, homes, tables, r.0, next.0),
        next.0 <= next.1 && next.0 <= r.0.1.len(),
        r.0.0.is_prefix_of(r.1.0) && r.0.1.is_prefix_of(r.1.1),
    ensures
        tables_each(of, plans, made, homes, tables, r.1, next.1),
{
    reveal(tables_each);
    assert forall|i: int| 0 <= i < tables.len() implies #[trigger] one_table(
        of,
        plans,
        made,
        homes,
        tables,
        r.1,
        (next.1, i),
    ) by {
        let t = tables[i];
        assert(one_table(of, plans, made, homes, tables, r.0, (next.0, i)));
        lemma_tables_grow(
            (of.0, of.1, Some(t.shape)),
            plans,
            (made.0@[i], made.1, t.page_count),
            homes,
            t.notes,
            r,
            next,
        );
    }
}

/// `table_updates_sent_whole` still holds in longer lists.
proof fn lemma_whole_grow(
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    r0: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    r1: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    next: (nat, nat),
)
    requires
        tables.1.len() == tables.0.len() && tables.2.len() == tables.0.len()
            && table_updates_sent_whole(tables, r0, next.0),
        next.0 <= next.1 && next.0 <= r0.1.len(),
        r0.0.is_prefix_of(r1.0) && r0.1.is_prefix_of(r1.1),
    ensures
        table_updates_sent_whole(tables, r1, next.1),
{
    reveal(table_updates_sent_whole);
    assert forall|i: int| 0 <= i < tables.0.len() implies update_of((#[trigger] tables.0[i]).update)
        && slots_fit(tables.0[i].update.sent, tables.0[i].rows) && 0 < tables.2[i] && tables.2[i]
        + tables.0[i].update.sent.len() <= tables.1[i] < next.1 && sent_whole(
        r1.0,
        tables.1[i] as int,
    ) by {
        assert(update_of(tables.0[i].update));
        assert(sent_whole(r0.0, tables.1[i] as int));
    }
    assert forall|i: int, j: int|
        0 <= i < tables.0.len() && 0 <= j < tables.0[i].update.sent.len() implies runs_no_step(
        r1,
        #[trigger] (tables.2[i] + j),
    ) by {
        assert(tables.1[i] < next.0);
        assert(runs_no_step(r0, tables.2[i] + j));
    }
}

/// `update_given` still holds in longer lists.
proof fn lemma_given_grow(
    update: Seq<UpdatePlan>,
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    r0: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    r1: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    next: nat,
)
    requires
        update_given(update, tables, r0),
        table_updates_sent_whole(tables, r0, next),
        next <= r0.1.len(),
        r0.0.is_prefix_of(r1.0) && r0.1.is_prefix_of(r1.1),
    ensures
        update_given(update, tables, r1),
{
    reveal(update_given);
    assert forall|i: int, j: int|
        0 <= i < tables.0.len() && 0 <= j < tables.0[i].update.sent.len() implies run_sent(
        update,
        tables.0[i].update.width,
        #[trigger] tables.0[i].update.sent[j],
        r1.0[record_of_noted_run(tables, i, j)],
        r1.1[record_of_noted_run(tables, i, j)].plan,
    ) by {
        let k = record_of_noted_run(tables, i, j);
        assert(0 <= k < next && k < r0.0.len()) by {
            reveal(table_updates_sent_whole);
            assert(tables.2[i] + tables.0[i].update.sent.len() <= tables.1[i]);
            assert(runs_no_step(r0, tables.2[i] + j));
        }
        assert(r1.0[k] == r0.0[k] && r1.1[k] == r0.1[k]);
        assert(run_sent(
            update,
            tables.0[i].update.width,
            tables.0[i].update.sent[j],
            r0.0[k],
            r0.1[k].plan,
        ));
    }
}

// ---------------------------------------------------------------- One record
/// What the path's state says of its lists: they have the same length, and `next` is at most that
/// length.
proof fn lemma_lists_even<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        p.lists.0.len() == p.lists.2.len() && p.next <= p.lists.2.len(),
{
    lemma_state(p, d);
    lemma_listed_number(p.host, p.sides, p.lists, d);
}

/// `tables_each` over the fields of a path.
// verus-lint: allow(no-new-open-spec): the group at the view's fields, as `path_state` has it
spec fn path_tables_valid<B: Backend, K: HostKernel<B>>(p: PathView<B, K>) -> bool {
    tables_each(
        (p.opened.1.raw, p.opened.1.load_plan),
        p.opened.0.spec_plans(),
        (p.update, p.writers),
        (p.homes.allocation_ranges_of_plans(), p.homes.at_open()),
        p.tables,
        (p.lists.0, p.lists.2),
        p.next,
    )
}

/// The path's state includes `path_tables_valid`.
proof fn lemma_tables_of_state<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        path_tables_valid(p),
{
    reveal(path_state);
}

/// The group still holds after a record that reached the runner, on `Ok` and on `Err`: the lists
/// only got one more entry at the end.
proof fn lemma_tables_after_submitted_record<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_state(p0, d),
        submitted_record_applied(p0, p1, d, w),
    ensures
        path_tables_valid(p1),
{
    lemma_tables_of_state(p0, d);
    lemma_lists_even(p0, d);
    reveal(submitted_record_applied);
    assert(p1.homes.allocation_ranges_of_plans() == p0.homes.allocation_ranges_of_plans()
        && p1.homes.at_open() == p0.homes.at_open()) by {
        reveal(names_give);
        reveal(names_grew);
    }
    lemma_each_grow(
        (p0.opened.1.raw, p0.opened.1.load_plan),
        p0.opened.0.spec_plans(),
        (p0.update, p0.writers),
        (p0.homes.allocation_ranges_of_plans(), p0.homes.at_open()),
        p0.tables,
        ((p0.lists.0, p0.lists.2), (p1.lists.0, p1.lists.2)),
        (p0.next, p1.next),
    );
}

/// A refusal before the runner changes nothing that the group reads.
proof fn lemma_tables_refused<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p0, d),
        refused(p0, p1),
    ensures
        path_tables_valid(p1),
{
    lemma_tables_of_state(p0, d);
    reveal(refused);
    assert(p1.homes.allocation_ranges_of_plans() == p0.homes.allocation_ranges_of_plans()
        && p1.homes.at_open() == p0.homes.at_open()) by {
        reveal(names_moved);
        reveal(names_give);
        reveal(names_grew);
    }
}

/// **`tables_each` still holds after one record** (`send::send_preserves_tables`).
pub(super) proof fn lemma_tables_sent<B: Backend, K: HostKernel<B>>()
    ensures
        send_preserves_tables::<B, K>(),
{
    reveal(send_preserves_tables);
    assert forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) implies tables_each(
        (p1.opened.1.raw, p1.opened.1.load_plan),
        p1.opened.0.spec_plans(),
        (p1.update, p1.writers),
        (p1.homes.allocation_ranges_of_plans(), p1.homes.at_open()),
        p1.tables,
        (p1.lists.0, p1.lists.2),
        p1.next,
    ) by {
        reveal(sent_one);
        match w {
            Some(w) => lemma_tables_after_submitted_record(p0, p1, d, w),
            None => lemma_tables_refused(p0, p1, d),
        }
    }
}

// ---------------------------------------------------------------- A wait and a read
/// `tables_each` still holds after `wait_oldest`, on `Ok` and on `Err`.
pub(super) proof fn lemma_tables_waited<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    tables: (PathTables, PathTables),
    wait: bool,
    r: Result<Option<u64>, PathFault>,
)
    requires
        path_state(p.0, d),
        wait_gives(p, tables, wait, r),
    ensures
        tables_each(
            (p.1.opened.1.raw, p.1.opened.1.load_plan),
            p.1.opened.0.spec_plans(),
            (p.1.update, p.1.writers),
            (p.1.homes.allocation_ranges_of_plans(), p.1.homes.at_open()),
            p.1.tables,
            (p.1.lists.0, p.1.lists.2),
            p.1.next,
        ),
{
    lemma_tables_of_state(p.0, d);
    reveal(wait_gives);
    reveal(path_later);
}

/// `tables_each` still holds after `read_outbox`, on `Ok` and on `Err`.
// verus-lint: allow(bytes): the code is the core's Launch.digest, as `read_gives` has it
pub(super) proof fn lemma_tables_read<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    tables: (PathTables, PathTables),
    j: int,
    call: (EventRef, Seq<u8>),
    r: Result<HostReadBytes, PathFault>,
)
    requires
        path_state(p.0, d),
        read_gives(p, tables, j, call, r),
    ensures
        tables_each(
            (p.1.opened.1.raw, p.1.opened.1.load_plan),
            p.1.opened.0.spec_plans(),
            (p.1.update, p.1.writers),
            (p.1.homes.allocation_ranges_of_plans(), p.1.homes.at_open()),
            p.1.tables,
            (p.1.lists.0, p.1.lists.2),
            p.1.next,
        ),
{
    lemma_tables_of_state(p.0, d);
    reveal(read_gives);
    reveal(path_later);
}

// ---------------------------------------------------------------- An update joins the notes
/// **What a note must say to follow `tables`**: what changed is what was sent, in runs that a slot
/// can hold. It starts from the words of the last noted update. Exactly if there is none, it relies
/// on nothing that a GPU holds. It has the table's shape, with a page of the pool in every word.
#[verifier::opaque]
pub(super) open spec fn update_follows_notes(
    t: StepTableUpdate,
    tables: Seq<StepTableUpdate>,
    shape: Option<(int, int)>,
    pool: int,
) -> bool {
    &&& update_of(t.update) && slots_fit(t.update.sent, t.rows)
    &&& t.update.held <==> tables.len() > 0
    &&& tables.len() > 0 ==> t.update.before == tables.last().update.after
    &&& shape == Some((t.rows, t.update.width)) && t.update.after.len() == t.update.width * t.rows
        && words_below(t.update.after, pool)
}

/// **Each table's part of a checked step may join that table's notes**, given the state on which
/// the step was made.
pub(super) proof fn lemma_joins(
    c: CheckedStepInvocations,
    s: TableState,
    live: bool,
    tables: Seq<TableNotes>,
    i: int,
)
    requires
        table_kept(Some(s), live, tables),
        c.checked_against_tables(s) && step_checked(c.record(), c.updates(), c.tables()),
        0 <= i < tables.len(),
    ensures
        c.tables().len() == tables.len() && c.updates()@.len() == tables.len(),
        c.tables()[i] matches Some(t) ==> update_follows_notes(
            t,
            tables[i].notes.0,
            Some(tables[i].shape),
            tables[i].page_count,
        ) && t.update.sent == c.updates()@[i],
{
    reveal(table_kept);
    reveal(step_checked);
    reveal(table_checked);
    reveal(update_follows_notes);
    lemma_part_noted(c, s, i);
    assert(table_checked(c.record().made(), i, c.updates()@[i], c.tables()[i]));
    assert(tables[i].shape == s.shapes()[i]);
}

/// **The table state that `settle` returns is the one that the path keeps** (`n`, after `s`), once
/// each update is noted. The notes of a table that the step does not use stay the same.
pub(super) proof fn lemma_kept_settled(
    s: TableState,
    n: TableState,
    tables: Seq<TableNotes>,
    parts: Seq<Option<StepTableUpdate>>,
    lists: Ragged<TableRun>,
    k: int,
)
    requires
        table_kept(Some(s), true, tables) && parts.len() == tables.len(),
        n.wf() && n.shapes() == s.shapes() && n.pools() == s.pools() && n.submitted().len()
            == tables.len(),
        forall|i: int|
            0 <= i < parts.len() ==> n.submitted()[i] == match #[trigger] parts[i] {
                Some(t) => Some(t.update.after),
                None => s.submitted()[i],
            },
    ensures
        table_kept(Some(n), true, noted_all(tables, parts, lists, k)),
{
    reveal(table_kept);
    lemma_tables_of(s);
    lemma_tables_of(n);
    let b = noted_all(tables, parts, lists, k);
    assert(b.len() == tables.len()) by {
        reveal(noted_all);
    }
    assert forall|i: int| 0 <= i < b.len() implies n.shapes()[i] == (#[trigger] b[i]).shape
        && n.pools()[i] == b[i].page_count && n.submitted()[i] == last_words(b[i].notes.0) by {
        lemma_noted_at(tables, parts, lists, k, i);
        assert(s.shapes()[i] == tables[i].shape);
        assert(parts[i] is Some || parts[i] is None);
    }
}

/// **The records of an update were submitted whole**: `u` runs from record `k` on, none of which
/// runs a step, and the token record `token` somewhere after them.
#[verifier::opaque]
pub(super) open spec fn group_out(
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    k: int,
    u: int,
    token: int,
) -> bool {
    &&& forall|j: int| k <= j < k + u ==> #[trigger] runs_no_step(records, j)
    &&& k + u <= token && sent_whole(records.0, token) && token < records.1.len()
}

/// The notes with one more update: the note, its token record and its first record.
// verus-lint: allow(no-new-open-spec): three pushes
pub(super) open spec fn noted(
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    t: StepTableUpdate,
    first: nat,
    token: nat,
) -> (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>) {
    (tables.0.push(t), tables.1.push(token), tables.2.push(first))
}

/// **An update joins its table's notes once all records of its submission were submitted.** `r`:
/// the lists before the submission, and after its token record. `on`: the submission's first record
/// (never record 0, the load), the update's own first record, the token record, and the note.
/// `submit` uses this only on `Ok`: an update that failed half way does not meet the premises.
proof fn lemma_tables_noted<U>(
    of: (DeploymentData, int, Option<(int, int)>),
    plans: Seq<PlanOpened<U>>,
    made: (Seq<UpdatePlan>, Seq<Option<PlanBlockWriter>>, int),
    homes: (Ragged<usize>, Seq<AllocationRange>),
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    r: (
        (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
        (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    ),
    on: ((nat, nat, nat), StepTableUpdate),
)
    requires
        table_matches_notes(of, plans, made, homes, tables, r.0, on.0.0),
        1 <= on.0.0 <= on.0.1 && on.0.0 <= r.0.1.len() && r.0.0.is_prefix_of(r.1.0)
            && r.0.1.is_prefix_of(r.1.1),
        update_follows_notes(on.1, tables.0, of.2, made.2),
        group_out(r.1, on.0.1 as int, on.1.update.sent.len() as int, on.0.2 as int),
        runs_given(made.0, on.1.update.width, on.1.update.sent, r.1, on.0.1 as int),
    ensures
        table_matches_notes(
            of,
            plans,
            made,
            homes,
            noted(tables, on.1, on.0.1, on.0.2),
            r.1,
            on.0.2 + 1,
        ),
{
    let ((k, first, token), t) = on;
    let next = token + 1;
    assert(first + t.update.sent.len() <= token) by {
        reveal(group_out);
    }
    lemma_tables_grow(of, plans, made, homes, tables, r, (k, next));
    reveal(table_matches_notes);
    assert(tables.1.len() == tables.0.len() && tables.2.len() == tables.0.len()) by {
        reveal(tables_chain);
    }
    lemma_chain_noted(tables, r.0, (k, first, token), t, of.2, made.2);
    lemma_shaped_noted(tables.0, t, of.2, made.2);
    lemma_whole_noted(tables, r.1, (first, token), t, of.2, made.2);
    lemma_given_noted(made.0, tables, r.1, (first, token), t);
}

/// `tables_chain` still holds with one more update.
proof fn lemma_chain_noted(
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    r0: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    at: (nat, nat, nat),
    t: StepTableUpdate,
    shape: Option<(int, int)>,
    pool: int,
)
    requires
        tables_chain(tables),
        table_updates_sent_whole(tables, r0, at.0),
        at.0 <= at.1 <= at.2,
        update_follows_notes(t, tables.0, shape, pool),
    ensures
        tables_chain(noted(tables, t, at.1, at.2)),
{
    reveal(tables_chain);
    let (n, k) = (tables.0.len() as int, at.0);
    let (a, b, f) = noted(tables, t, at.1, at.2);
    assert forall|i: int| 0 <= i < n implies tables.1[i] < k by {
        reveal(table_updates_sent_whole);
        assert(tables.2[i] + tables.0[i].update.sent.len() <= tables.1[i]);
    }
    assert((t.update.held <==> n > 0) && (n > 0 ==> t.update.before == tables.0[n
        - 1].update.after)) by {
        reveal(update_follows_notes);
    }
    assert forall|i: int| 0 <= i && i + 1 < a.len() implies (#[trigger] a[i]).update.after == a[i
        + 1].update.before && b[i] < f[i + 1] by {
        assert(a[i] == tables.0[i] && b[i] == tables.1[i]);
        if i + 1 < n {
            assert(a[i + 1] == tables.0[i + 1] && f[i + 1] == tables.2[i + 1]);
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < b.len() implies #[trigger] b[i]
        < #[trigger] b[j] by {
        assert(b[i] == tables.1[i]);
        if j < n {
            assert(b[j] == tables.1[j]);
        }
    }
}

/// `tables_shaped` still holds with one more update.
proof fn lemma_shaped_noted(
    tables: Seq<StepTableUpdate>,
    t: StepTableUpdate,
    shape: Option<(int, int)>,
    pool: int,
)
    requires
        tables_shaped(tables, shape, pool),
        update_follows_notes(t, tables, shape, pool),
    ensures
        tables_shaped(tables.push(t), shape, pool),
{
    reveal(tables_shaped);
    reveal(update_follows_notes);
}

/// `table_updates_sent_whole` still holds with one more update.
proof fn lemma_whole_noted(
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    at: (nat, nat),
    t: StepTableUpdate,
    shape: Option<(int, int)>,
    pool: int,
)
    requires
        tables.1.len() == tables.0.len() && tables.2.len() == tables.0.len(),
        table_updates_sent_whole(tables, records, at.1 + 1),
        1 <= at.0,
        update_follows_notes(t, tables.0, shape, pool),
        group_out(records, at.0 as int, t.update.sent.len() as int, at.1 as int),
    ensures
        table_updates_sent_whole(noted(tables, t, at.0, at.1), records, at.1 + 1),
{
    reveal(table_updates_sent_whole);
    let (n, k) = (tables.0.len() as int, at.0);
    let (a, b, f) = noted(tables, t, at.0, at.1);
    let next = at.1 + 1;
    assert(update_of(t.update) && slots_fit(t.update.sent, t.rows)) by {
        reveal(update_follows_notes);
    }
    reveal(group_out);
    assert forall|i: int| 0 <= i < a.len() implies update_of((#[trigger] a[i]).update) && slots_fit(
        a[i].update.sent,
        a[i].rows,
    ) && 0 < f[i] && f[i] + a[i].update.sent.len() <= b[i] < next && sent_whole(
        records.0,
        b[i] as int,
    ) by {
        if i < n {
            assert(a[i] == tables.0[i] && b[i] == tables.1[i] && f[i] == tables.2[i]);
        }
    }
    assert forall|i: int, j: int|
        0 <= i < a.len() && 0 <= j < a[i].update.sent.len() implies runs_no_step(
        records,
        #[trigger] (f[i] + j),
    ) by {
        if i < n {
            assert(a[i] == tables.0[i] && f[i] == tables.2[i]);
            assert(runs_no_step(records, tables.2[i] + j));
        } else {
            assert(f[i] == k);
            assert(runs_no_step(records, k + j));
        }
    }
}

/// `update_given` still holds with one more update.
proof fn lemma_given_noted(
    update: Seq<UpdatePlan>,
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    at: (nat, nat),
    t: StepTableUpdate,
)
    requires
        tables.1.len() == tables.0.len() && tables.2.len() == tables.0.len(),
        update_given(update, tables, records),
        runs_given(update, t.update.width, t.update.sent, records, at.0 as int),
        group_out(records, at.0 as int, t.update.sent.len() as int, at.1 as int),
    ensures
        update_given(update, noted(tables, t, at.0, at.1), records),
{
    reveal(update_given);
    let k = at.0;
    let now = noted(tables, t, at.0, at.1);
    let (n, a) = (tables.0.len() as int, now.0);
    assert forall|i: int, j: int|
        0 <= i < a.len() && 0 <= j < a[i].update.sent.len() implies run_sent(
        update,
        a[i].update.width,
        #[trigger] a[i].update.sent[j],
        records.0[record_of_noted_run(now, i, j)],
        records.1[record_of_noted_run(now, i, j)].plan,
    ) by {
        if i < n {
            assert(a[i] == tables.0[i] && record_of_noted_run(now, i, j) == record_of_noted_run(
                tables,
                i,
                j,
            ));
            assert(run_sent(
                update,
                tables.0[i].update.width,
                tables.0[i].update.sent[j],
                records.0[record_of_noted_run(tables, i, j)],
                records.1[record_of_noted_run(tables, i, j)].plan,
            ));
        } else {
            assert(a[i] == t && record_of_noted_run(now, i, j) == k + j);
            assert(k + j < records.1.len()) by {
                reveal(group_out);
            }
            reveal(runs_given);
            assert(run_sent(
                update,
                t.update.width,
                t.update.sent[j],
                records.0[k + j],
                records.1[k + j].plan,
            ));
        }
    }
}

/// **Every update of a submission joins the notes of its own table**, once all records of the
/// submission were submitted whole: `lemma_tables_noted`, table by table. `on`: the submission's
/// first record, the runs of each table, and each table's part.
pub(super) proof fn lemma_each_noted<U>(
    of: (DeploymentData, int),
    plans: Seq<PlanOpened<U>>,
    made: (Ragged<UpdatePlan>, Seq<Option<PlanBlockWriter>>),
    homes: (Ragged<usize>, Seq<AllocationRange>),
    tables: Seq<TableNotes>,
    r: (
        (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
        (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    ),
    on: (nat, Ragged<TableRun>, Seq<Option<StepTableUpdate>>),
)
    requires
        tables_each(of, plans, made, homes, tables, r.0, on.0),
        1 <= on.0 <= r.0.1.len() && r.0.0.is_prefix_of(r.1.0) && r.0.1.is_prefix_of(r.1.1),
        on.1@.len() == tables.len() && on.2.len() == tables.len(),
        forall|i: int|
            0 <= i < tables.len() ==> (#[trigger] on.2[i] matches Some(t) ==> update_follows_notes(
                t,
                tables[i].notes.0,
                Some(tables[i].shape),
                tables[i].page_count,
            ) && t.update.sent == on.1@[i]),
        group_out(
            r.1,
            on.0 as int,
            all_runs(on.1).len() as int,
            on.0 + all_runs(on.1).len() as int,
        ),
        updates_given(made.0, tables, on.1, r.1, on.0 as int),
    ensures
        tables_each(
            of,
            plans,
            made,
            homes,
            noted_all(tables, on.2, on.1, on.0 as int),
            r.1,
            on.0 + all_runs(on.1).len() + 1,
        ),
{
    let (k, lists, parts) = on;
    let token = k + all_runs(lists).len();
    let now = noted_all(tables, parts, lists, k as int);
    lemma_each_grow(of, plans, made, homes, tables, r, (k, token + 1));
    assert(now.len() == tables.len()) by {
        reveal(noted_all);
    }
    assert forall|i: int| 0 <= i < now.len() implies #[trigger] one_table(
        of,
        plans,
        made,
        homes,
        now,
        r.1,
        (token + 1, i),
    ) by {
        let (t, own) = (tables[i], (of.0, of.1, Some(tables[i].shape)));
        let first = k + ahead(lists, i);
        lemma_noted_at(tables, parts, lists, k as int, i);
        lemma_ahead_ends(lists, i);
        if let Some(u) = parts[i] {
            assert(one_table(of, plans, made, homes, tables, r.0, (k, i))) by {
                reveal(tables_each);
            }
            assert(u.update.width == t.shape.1) by {
                reveal(update_follows_notes);
            }
            lemma_update_given(made.0, tables, lists, r.1, k as int, i);
            assert(group_out(r.1, first as int, u.update.sent.len() as int, token as int)) by {
                reveal(group_out);
            }
            lemma_tables_noted(
                own,
                plans,
                (made.0@[i], made.1, t.page_count),
                homes,
                t.notes,
                r,
                ((k, first, token), u),
            );
        } else {
            assert(one_table(of, plans, made, homes, tables, r.1, (token + 1, i))) by {
                reveal(tables_each);
            }
        }
    }
    reveal(tables_each);
}

// ---------------------------------------------------------------- What the notes refuse
/// An update whose token record was submitted only in part cannot be noted: its submission failed
/// half way. `at`: `next`, the first record of the submission, and the note.
proof fn lemma_half_sent_refused<U>(
    of: (DeploymentData, int, Option<(int, int)>),
    plans: Seq<PlanOpened<U>>,
    made: (Seq<UpdatePlan>, Seq<Option<PlanBlockWriter>>, int),
    homes: (Ragged<usize>, Seq<AllocationRange>),
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    at: (nat, nat, StepTableUpdate),
)
    requires
        tables.1.len() == tables.0.len() && tables.2.len() == tables.0.len(),
        !sent_whole(records.0, at.1 + at.2.update.sent.len() as int),
    ensures
        !table_matches_notes(
            of,
            plans,
            made,
            homes,
            noted(tables, at.2, at.1, at.1 + at.2.update.sent.len()),
            records,
            at.0,
        ),
{
    reveal(table_matches_notes);
    reveal(table_updates_sent_whole);
    let (next, k, t) = at;
    let (a, b, f) = noted(tables, t, k, k + t.update.sent.len());
    let n = tables.0.len() as int;
    if table_matches_notes(of, plans, made, homes, (a, b, f), records, next) {
        assert(a[n] == t && b[n] == k + t.update.sent.len());
        assert(update_of(a[n].update) && sent_whole(records.0, b[n] as int));
    }
}

/// An update that starts from other words than the last noted one left is refused, since a GPU may
/// lack what changed between them.
proof fn lemma_other_words_refused<U>(
    of: (DeploymentData, int, Option<(int, int)>),
    plans: Seq<PlanOpened<U>>,
    made: (Seq<UpdatePlan>, Seq<Option<PlanBlockWriter>>, int),
    homes: (Ragged<usize>, Seq<AllocationRange>),
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    records: (Seq<InvocationSubmission<'static>>, Seq<SubmittedInvocation>),
    at: (nat, nat, StepTableUpdate),
)
    requires
        tables.0.len() > 0 && tables.1.len() == tables.0.len() && tables.2.len() == tables.0.len(),
        at.2.update.before != tables.0.last().update.after,
    ensures
        !table_matches_notes(
            of,
            plans,
            made,
            homes,
            noted(tables, at.2, at.1, at.1 + at.2.update.sent.len()),
            records,
            at.0,
        ),
{
    reveal(table_matches_notes);
    reveal(tables_chain);
    let (next, k, t) = at;
    let (a, b, f) = noted(tables, t, k, k + t.update.sent.len());
    let n = tables.0.len() as int;
    if table_matches_notes(of, plans, made, homes, (a, b, f), records, next) {
        assert(a[n] == t && a[n - 1] == tables.0.last());
        assert(a[n - 1].update.after == a[n - 1 + 1].update.before);
    }
}

} // verus!
