//! **The end of a submission**: the updates of the block tables are noted if every record was
//! submitted whole (`lemma_state_noted`), and the guarantee of `submit` follows from the lists
//! (`lemma_submit_ok`, `lemma_submit_err`).
#[cfg(verus_keep_ghost)]
use {
    super::counts::{list_fits, lists_fit, runs_ordered},
    super::listed::*,
    super::StepSubmissionInvocations,
    crate::session::path::calls::{
        ended_stays, reached, lasts_of, lemma_later_same, no_step_record_keys, path_later,
        records_added, submit_gives, TokenInvocationTarget,
    },
    crate::session::path::each_table::{
        ahead, lemma_noted_later, lemma_run_placed, noted_all, tables_each, updates_given,
    },
    crate::session::path::groups::*,
    crate::session::path::send::{refused, sent_one},
    crate::session::path::tables::{
        group_out, update_follows_notes, lemma_each_noted, lemma_joins, lemma_kept_settled,
    },
    crate::session::path::view::{PathTables, PathView},
    crate::session::path::{InFlightSubmission, PathFault},
    coral_runtime_table_checks::staged_facts::block_table::slots_fit,
    coral_runtime_table_checks::staged_facts::device_table::{of_table, update_of},
    coral_runtime_table_checks::staged_facts::record_group::{
        all_runs, all_vouched, lemma_part_noted, lemma_vouched_after, lemma_parts_len,
        step_checked, table_checked, CheckedStepInvocations, TableState,
    },
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel},
    coral_spec::execution::plan_verifier::Deployment,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

verus! {

/// The path with the updates of the checked record `c` noted. `k`: the first record of its
/// submission.
// verus-lint: allow(no-new-open-spec): one constructor
pub open(in crate::session::path) spec fn with_updates<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    c: CheckedStepInvocations,
    k: int,
) -> PathView<B, K> {
    PathView { tables: noted_all(p.tables, c.tables(), c.updates(), k), ..p }
}

/// What a submission uses of the table state: its invariant holds, and it has the shapes that the
/// path notes.
pub(in crate::session::path) proof fn lemma_table_open<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    s: TableState,
)
    requires
        table_kept(Some(s), true, p.tables),
    ensures
        s.wf() && s.shapes() == p.shapes(),
{
    reveal(table_kept);
    assert(s.shapes() =~= p.shapes()) by {
        assert forall|i: int| 0 <= i < p.tables.len() implies s.shapes()[i] == p.shapes()[i] by {
            assert(p.tables[i].shape == s.shapes()[i]);
        }
    }
}

/// The submission of a checked record on path `p`.
#[verifier::opaque]
pub open(in crate::session::path) spec fn group_of<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    c: CheckedStepInvocations,
    at: TokenInvocationTarget,
) -> StepSubmissionInvocations {
    StepSubmissionInvocations {
        first_record: p.lists.0.len() as int,
        lists: c.updates(),
        runs: all_runs(c.updates()),
        shapes: p.shapes(),
        plan: at.plan as int,
        ints: c.record().made().params,
        steps: at.steps@,
        block: (c.record().made().parts, c.record().block()),
    }
}

/// The parts of `group_of` that the body of `submit` reads.
pub(in crate::session::path) proof fn lemma_group_is<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    c: CheckedStepInvocations,
    at: TokenInvocationTarget,
)
    ensures
        ({
            let g = group_of(p, c, at);
            g.first_record == p.lists.0.len() && g.lists == c.updates() && g.runs == all_runs(
                c.updates(),
            ) && g.plan == at.plan && g.shapes == p.shapes()
        }),
{
    reveal(group_of);
}

/// **What a checked record says about its submission `g`**: the runs are those of one update of
/// each table, and the shapes are the path's.
#[verifier::opaque]
pub open(in crate::session::path) spec fn submission_matches_step(
    g: StepSubmissionInvocations,
    c: CheckedStepInvocations,
    at: TokenInvocationTarget,
    shapes: Seq<(int, int)>,
) -> bool {
    &&& g.lists == c.updates() && g.plan == at.plan && g.ints == c.record().made().params && g.steps
        == at.steps@
    &&& g.block == (c.record().made().parts, c.record().block()) && g.shapes == shapes && lists_fit(
        g,
    )
}

/// `submission_matches_step` holds for the path whose table state the record was checked against.
pub(in crate::session::path) proof fn lemma_submission_matches_step<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    s: TableState,
    live: bool,
    c: CheckedStepInvocations,
    at: TokenInvocationTarget,
)
    requires
        table_kept(Some(s), live, p.tables),
        c.checked_against_tables(s) && step_checked(c.record(), c.updates(), c.tables()),
    ensures
        submission_matches_step(group_of(p, c, at), c, at, p.shapes()),
{
    let g = group_of(p, c, at);
    reveal(group_of);
    assert(c.updates()@.len() == p.tables.len() && c.tables().len() == p.tables.len()) by {
        reveal(table_kept);
        lemma_parts_len(c, s);
        reveal(step_checked);
    }
    assert forall|t: int| 0 <= t < g.lists@.len() implies list_fits(
        g.shapes[t],
        t,
        #[trigger] g.lists@[t],
    ) by {
        lemma_list_for(p, s, live, c, t);
    }
    reveal(lists_fit);
    reveal(submission_matches_step);
}

/// The runs of table `t` fit that table.
proof fn lemma_list_for<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    s: TableState,
    live: bool,
    c: CheckedStepInvocations,
    t: int,
)
    requires
        table_kept(Some(s), live, p.tables),
        c.checked_against_tables(s) && step_checked(c.record(), c.updates(), c.tables()),
        0 <= t < p.tables.len() && c.updates()@.len() == p.tables.len() && c.tables().len()
            == p.tables.len(),
    ensures
        list_fits(p.tables[t].shape, t, c.updates()@[t]),
{
    let runs = c.updates()@[t];
    assert(s.wf() && s.tables().len() == p.tables.len() && s.shapes()[t] == p.tables[t].shape) by {
        reveal(table_kept);
        assert(p.tables[t].shape == s.shapes()[t]);
    }
    lemma_part_noted(c, s, t);
    assert(table_checked(c.record().made(), t, runs, c.tables()[t])) by {
        reveal(step_checked);
    }
    reveal(table_checked);
    reveal(list_fits);
    if let Some(u) = c.tables()[t] {
        let (w, rows) = (u.update.width, u.rows);
        reveal(update_of);
        reveal(slots_fit);
        assert(runs_ordered(runs, rows)) by {
            reveal(runs_ordered);
            assert forall|i: int| 0 <= i < runs.len() implies 0 <= (
            #[trigger] runs[i]).spec_first_row() && 0 < runs[i].spec_row_count()
                && runs[i].spec_first_row() + runs[i].spec_row_count() <= rows by {
                lemma_run_inside(runs[i], w, rows, u.update.after);
                reveal(coral_runtime_table_checks::staged_facts::table_runs::doubled);
            }
        }
        assert forall|i: int| 0 <= i < runs.len() implies (#[trigger] runs[i]).spec_bytes().len()
            == 4 * (w * runs[i].spec_row_count()) by {
            lemma_run_inside(runs[i], w, rows, u.update.after);
        }
    } else {
        reveal(of_table);
    }
}

/// `records_added` and `updates_given`, from `submission_listed_below`.
pub(in crate::session::path) proof fn lemma_added<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    g: StepSubmissionInvocations,
    m: int,
)
    requires
        submission_listed_below(p0, p, g, m) && 0 <= g.plan,
        m > 0 ==> lists_fit(g) && g.shapes == p0.shapes(),
    ensures
        path_later(p0, p) && p.lists.1 == p0.lists.1 && p.landed == p0.landed && p.finished_records
            == p0.finished_records && p.tables == p0.tables,
        records_added(
            p0.opened.0.spec_plans(),
            p0.lists.2,
            p.lists.2,
            g.runs.len(),
            g.plan,
            g.steps,
        ),
        updates_given(p0.update, p0.tables, g.lists, (p.lists.0, p.lists.2), g.first_record),
        p.lists.0.len() == g.first_record + m && p0.lists.0.len() == g.first_record
            && p.lists.2.len() == g.first_record + m && p0.lists.2.len() == g.first_record && 0 <= m
            <= g.runs.len() + 1,
        m == g.runs.len() + 1 ==> g.first_record + g.runs.len() < u64::MAX
            && crate::session::path::calls::record_given(
            p,
            g.first_record + g.runs.len(),
            g.plan,
            g.ints,
            g.steps,
            g.block,
        ),
{
    let u = g.runs.len();
    reveal(submission_listed_below);
    assert(p0.lists.2.is_prefix_of(p.lists.2)) by {
        reveal(path_later);
    }
    reveal(run_listed);
    assert(updates_given(p0.update, p0.tables, g.lists, (p.lists.0, p.lists.2), g.first_record))
        by {
        reveal(updates_given);
        assert forall|t: int| 0 <= t < g.lists@.len() implies runs_given(
            p0.update@[t],
            p0.tables[t].shape.1,
            #[trigger] g.lists@[t],
            (p.lists.0, p.lists.2),
            g.first_record + ahead(g.lists, t),
        ) by {
            if m > 0 {
                lemma_list_given(p0, p, g, m, t);
            } else {
                reveal(runs_given);
            }
        }
    }
    assert forall|i: int|
        p0.lists.2.len() <= i < p.lists.2.len() && i < p0.lists.2.len() + u implies {
        &&& (#[trigger] p.lists.2[i]).steps == no_step_record_keys().steps && p.lists.2[i].names
            == no_step_record_keys().names
        &&& p.lists.2[i].plan < p0.opened.0.spec_plans().len()
            && p0.opened.0.spec_plans()[p.lists.2[i].plan as int].spec_plan_invocation_kind() is Update
    } by {
        assert(run_listed(p0, p, g, i - g.first_record));
    }
    if m == u + 1 {
        assert(p.lists.2.last() == p.lists.2[g.first_record + u]);
        reveal(crate::session::path::calls::record_given);
    }
    reveal(records_added);
}

/// `runs_given` of one table, from `submission_listed_below`.
proof fn lemma_list_given<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    g: StepSubmissionInvocations,
    m: int,
    t: int,
)
    requires
        submission_listed_below(p0, p, g, m) && lists_fit(g) && g.shapes == p0.shapes(),
        0 <= t < g.lists@.len(),
    ensures
        runs_given(
            p0.update@[t],
            p0.tables[t].shape.1,
            g.lists@[t],
            (p.lists.0, p.lists.2),
            g.first_record + ahead(g.lists, t),
        ),
{
    let (own, k) = (g.lists@[t], g.first_record + ahead(g.lists, t));
    reveal(lists_fit);
    assert(list_fits(g.shapes[t], t, own));
    reveal(runs_given);
    assert forall|j: int| 0 <= j < own.len() && k + j < p.lists.2.len() implies run_sent(
        p0.update@[t],
        p0.tables[t].shape.1,
        #[trigger] own[j],
        p.lists.0[k + j],
        p.lists.2[k + j].plan,
    ) by {
        let i = ahead(g.lists, t) + j;
        lemma_run_placed(g.lists, t, j);
        assert(g.runs[i] == own[j] && own[j].spec_table() == t) by {
            reveal(list_fits);
            reveal(of_table);
        }
        assert(run_listed(p0, p, g, i)) by {
            reveal(submission_listed_below);
        }
        reveal(run_listed);
        assert(g.first_record + i == k + j);
    }
}

/// **The checked record fits the path**: `lemma_submission_matches_step`, and there are as many
/// lists of runs and as many checked updates as tables.
pub(in crate::session::path) proof fn lemma_step_fits<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    s: TableState,
    live: bool,
    c: CheckedStepInvocations,
    at: TokenInvocationTarget,
)
    requires
        table_kept(Some(s), live, p.tables),
        c.checked_against_tables(s) && step_checked(c.record(), c.updates(), c.tables()),
    ensures
        submission_matches_step(group_of(p, c, at), c, at, p.shapes()),
        c.updates()@.len() == p.tables.len() && c.tables().len() == p.tables.len(),
{
    lemma_submission_matches_step(p, s, live, c, at);
    lemma_parts_len(c, s);
    reveal(table_kept);
    reveal(step_checked);
}

/// **After an error**: what was sent is on the list, no update is noted, and there is no table
/// state.
pub(in crate::session::path) proof fn lemma_submit_err<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    tables: (PathTables, PathTables),
    c: CheckedStepInvocations,
    at: TokenInvocationTarget,
    r: Result<(), PathFault>,
    m: int,
)
    requires
        path_state(p.0, d) && path_state(p.1, d) && submission_listed_below(
            p.0,
            p.1,
            group_of(p.0, c, at),
            m,
        ),
        m > 0 ==> submission_matches_step(group_of(p.0, c, at), c, at, p.0.shapes())
            && p.0.tables.len() == c.updates()@.len(),
        r is Err && !p.1.sides.live() && tables.1 is None && p.1.next <= p.0.lists.0.len()
            + all_runs(c.updates()).len(),
        !p.0.sides.live() ==> p.1 == p.0,
        r matches Err(e) ==> (p.1.lists.0.len() == p.0.lists.0.len() + all_runs(c.updates()).len()
            + 1 <==> reached(e, (p.0.lists.0.len() + all_runs(c.updates()).len()) as int)),
    ensures
        submit_gives(p, tables, c, at, r),
{
    reveal(group_of);
    reveal(submission_matches_step);
    lemma_added(p.0, p.1, group_of(p.0, c, at), m);
    reveal(ended_stays);
    reveal(submit_gives);
}

/// **The updates may be noted**, since their whole submission was sent: `tables_each` holds with
/// them, and no other part of `path_state` reads them.
proof fn lemma_state_noted<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    d: Deployment,
    c: CheckedStepInvocations,
    g: StepSubmissionInvocations,
    s: TableState,
)
    requires
        path_state(p0, d) && path_state(p, d) && p.sides.live(),
        submission_listed_below(p0, p, g, g.runs.len() as int + 1) && submission_in_flight_below(
            p0,
            p,
            g,
            g.runs.len() as int + 1,
        ),
        lists_fit(g) && g.lists == c.updates() && 0 <= g.plan && g.shapes == p0.shapes(),
        step_checked(c.record(), c.updates(), c.tables()) && table_kept(Some(s), true, p0.tables)
            && c.checked_against_tables(s),
    ensures
        path_state(with_updates(p, c, g.first_record), d),
{
    let u = g.runs.len() as int;
    let (r0, r1) = ((p0.lists.0, p0.lists.2), (p.lists.0, p.lists.2));
    let of = (p0.opened.1.raw, p0.opened.1.load_plan);
    let made = (p0.update, p0.writers);
    let homes = (p0.homes.allocation_ranges_of_plans(), p0.homes.at_open());
    lemma_state(p, d);
    lemma_added(p0, p, g, u + 1);
    assert(g.runs == all_runs(g.lists)) by {
        reveal(lists_fit);
    }
    assert(p.next == g.first_record + u + 1 && 1 <= g.first_record && p0.next == g.first_record)
        by {
        reveal(submission_in_flight_below);
    }
    assert(r0.0.is_prefix_of(r1.0) && r0.1.is_prefix_of(r1.1) && p.opened == p0.opened && p.update
        == p0.update && p.writers == p0.writers && homes == (
        p.homes.allocation_ranges_of_plans(),
        p.homes.at_open(),
    ) && p.tables == p0.tables) by {
        reveal(path_later);
    }
    assert(tables_each(
        of,
        p0.opened.0.spec_plans(),
        made,
        homes,
        p0.tables,
        r0,
        g.first_record as nat,
    )) by {
        reveal(path_state);
    }
    assert(group_out(r1, g.first_record, u, g.first_record + u)) by {
        assert forall|j: int|
            g.first_record <= j < g.first_record + u implies #[trigger] runs_no_step(r1, j) by {
            assert(run_listed(p0, p, g, j - g.first_record)) by {
                reveal(submission_listed_below);
            }
            reveal(run_listed);
            assert(sent_whole(p.lists.0, j));
        }
        assert(sent_whole(p.lists.0, g.first_record + u));
        reveal(group_out);
    }
    assert(c.updates()@.len() == p0.tables.len() && c.tables().len() == p0.tables.len()) by {
        reveal(table_kept);
        lemma_parts_len(c, s);
        reveal(step_checked);
    }
    assert forall|i: int| 0 <= i < p0.tables.len() implies (#[trigger] c.tables()[i] matches Some(t)
        ==> update_follows_notes(
        t,
        p0.tables[i].notes.0,
        Some(p0.tables[i].shape),
        p0.tables[i].page_count,
    ) && t.update.sent == g.lists@[i]) by {
        lemma_joins(c, s, true, p0.tables, i);
    }
    lemma_each_noted(
        of,
        p0.opened.0.spec_plans(),
        made,
        homes,
        p0.tables,
        (r0, r1),
        (g.first_record as nat, g.lists, c.tables()),
    );
    lemma_noted_later(p.tables, c.tables(), c.updates(), g.first_record);
    reveal(path_state);
}

/// **After the last record**: `path_state` holds with the updates noted, and `submit` guarantees
/// what it states.
pub(in crate::session::path) proof fn lemma_submit_ok<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>, PathView<B, K>),
    d: Deployment,
    tables: (TableState, TableState),
    c: CheckedStepInvocations,
    at: TokenInvocationTarget,
    g: StepSubmissionInvocations,
)
    requires
        path_state(p.0, d) && path_state(p.1, d) && p.0.sides.live() && p.1.sides.live(),
        submission_listed_below(p.0, p.1, g, g.runs.len() as int + 1) && submission_in_flight_below(
            p.0,
            p.1,
            g,
            g.runs.len() as int + 1,
        ),
        submission_matches_step(g, c, at, p.0.shapes()) && step_checked(
            c.record(),
            c.updates(),
            c.tables(),
        ),
        table_kept(Some(tables.0), true, p.0.tables) && c.checked_against_tables(tables.0),
        tables.1.wf() && tables.1.shapes() == tables.0.shapes() && tables.1.pools()
            == tables.0.pools(),
        c.tables().len() == p.0.tables.len() && tables.1.submitted().len() == p.0.tables.len(),
        forall|i: int|
            0 <= i < c.tables().len() ==> tables.1.submitted()[i]
                == match #[trigger] c.tables()[i] {
                Some(t) => Some(t.update.after),
                None => tables.0.submitted()[i],
            },
        p.2 == with_updates(p.1, c, g.first_record),
        tables.1.tables_sent_for_step(tables.0, c.record().made()),
    ensures
        path_state(p.2, d),
        table_kept(Some(tables.1), true, p.2.tables),
        submit_gives((p.0, p.2), (Some(tables.0), Some(tables.1)), c, at, Ok(())),
{
    let (p0, p1, p2) = p;
    let k = g.first_record + g.runs.len();
    assert(lists_fit(g) && g.lists == c.updates() && g.plan == at.plan && g.shapes == p0.shapes())
        by {
        reveal(submission_matches_step);
    }
    assert(g.runs == all_runs(c.updates()) && c.updates()@.len() == p0.tables.len()) by {
        reveal(lists_fit);
    }
    lemma_added(p0, p1, g, g.runs.len() as int + 1);
    lemma_state(p1, d);
    lemma_state_noted(p0, p1, d, c, g, tables.0);
    lemma_kept_settled(tables.0, tables.1, p0.tables, c.tables(), c.updates(), g.first_record);
    lemma_noted_later(p0.tables, c.tables(), c.updates(), g.first_record);
    assert(path_later(p0, p2)) by {
        reveal(path_later);
    }
    assert(crate::session::path::calls::record_given(p2, k, g.plan, g.ints, g.steps, g.block)) by {
        reveal(crate::session::path::calls::record_given);
    }
    reveal(submission_in_flight_below);
    assert(lasts_of(p2.in_flight) =~= lasts_of(p0.in_flight).push(k as nat)) by {
        assert forall|i: int| 0 <= i < p0.in_flight.len() implies p1.in_flight[i]
            == p0.in_flight[i] by {
            assert(p1.in_flight.drop_last()[i] == p1.in_flight[i]);
        }
    }
    assert(sent_whole(p2.lists.0, k));
    reveal(submission_matches_step);
    reveal(ended_stays);
    assert forall|id: Loc|
        tables.0.vouched(id) && #[trigger] all_vouched(
            c.record().made().pages,
            id,
        ) implies tables.1.vouched(id) by {
        lemma_vouched_after(tables.0, tables.1, c, id);
    }
    reveal(submit_gives);
}

/// `submission_listed_below` after a refusal before the submission's first record: nothing was
/// added to the list.
pub(in crate::session::path) proof fn lemma_listed_refused<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    d: Deployment,
    g: StepSubmissionInvocations,
)
    requires
        path_state(p0, d) && path_state(p, d) && g.first_record == p0.lists.0.len(),
        sent_one(p0, p, d, None),
    ensures
        submission_listed_below(p0, p, g, 0) && p.next <= g.first_record && p.lists.0.len()
            == g.first_record,
{
    lemma_listed_none(p0, d, g);
    lemma_sent_later(p0, p, d, None);
    lemma_state(p, d);
    reveal(sent_one);
    reveal(refused);
    reveal(submission_listed_below);
}

} // verus!
