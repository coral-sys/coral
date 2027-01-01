//! **What a record that computes a value leaves of the lists and the readouts**
//! ([`lemma_value_sent`], [`lemma_value_numbers`]): one more record, which runs the one new step
//! and owes nobody an output. Its block was built with no pages, so no update of a block table goes
//! out before it.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::run::*;
use super::super::steps::value::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::readouts_sent::lemma_owed_kept;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::inbox_given::inbox_given;
use coral_runtime_execution::session::opened_plans::PlanOpened;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_build_checked, lemma_later_parts, lemma_submit_listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
use coral_runtime_execution::session::readouts::Readouts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::lemma_next_record;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{lemma_ran, steps_ran};
use coral_runtime_table_checks::staged_facts::device_table::TableRun;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    record_check::block_checked,
    record_group::{
        all_runs, judged_for, plan_reads_block_table, runs_of_tables_below, step_checked,
        table_checked,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
use coral_spec::model::graph::StepId;
use coral_spec::execution::run::written::SubmittedInvocation;
use vstd::prelude::*;

verus! {

/// No table has a run, so there is none.
proof fn lemma_no_run(lists: Ragged<TableRun>, m: int)
    requires
        m <= lists@.len(),
        forall|i: int| 0 <= i < lists@.len() ==> (#[trigger] lists@[i]).len() == 0,
    ensures
        runs_of_tables_below(lists, m).len() == 0,
    decreases m,
{
    reveal(runs_of_tables_below);
    if m > 0 {
        lemma_no_run(lists, m - 1);
        assert(lists@[m - 1].len() == 0);
    }
}

/// **A block that was built with no pages reads no block table, and its step updates none.**
pub(super) proof fn lemma_value_alone<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        values_out(t, s),
    ensures
        all_runs(s.c.updates()).len() == 0 && s.c.record().made().cells.len() == 0
            && s.c.record().made().pages.len() == 0,
        judged_for(s.c.record(), s.g) && block_checked(s.c.record().block(), s.c.record().made()),
{
    let (p, m) = (t.old.path.view(), s.c.record().made());
    reveal(values_out);
    reveal(values_judged);
    lemma_build_checked((p, p), (s.tables.0, s.tables.0), s.g, s.c);
    assert(m.pages.len() == 0) by {
        reveal(judged_for);
    }
    assert(block_checked(s.c.record().block(), m)) by {
        reveal(step_checked);
    }
    assert(m.cells.len() == 0) by {
        reveal(block_checked);
    }
    let (lists, parts) = (s.c.updates(), s.c.tables());
    assert(lists@.len() == parts.len() && forall|i: int|
        0 <= i < parts.len() ==> table_checked(m, i, #[trigger] lists@[i], parts[i])) by {
        reveal(step_checked);
    }
    assert forall|i: int| 0 <= i < lists@.len() implies (#[trigger] lists@[i]).len() == 0 by {
        assert(table_checked(m, i, lists@[i], parts[i]));
        reveal(table_checked);
        assert(!plan_reads_block_table(m, i));
    }
    lemma_no_run(lists, lists@.len() as int);
}

/// **The path before and after a record of a value, and the engine's steps**: what the calls'
/// contracts give of both, once. The session went on, so every listed record was submitted whole,
/// and every linked step had run.
pub(in crate::execution_state) proof fn lemma_value_sent<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        ({
            let (p0, p1, d) = (
                t.old.path.view(),
                t.new.path.view(),
                t.old.path.startup().served().d(),
            );
            let (l0, l1, a, b) = (
                p0.lists.2,
                p1.lists.2,
                t.old.handle.steps(),
                t.new.handle.steps(),
            );
            let n = a.step_graph().steps.len();
            &&& t.new.path.startup() == t.old.path.startup() && t.new.links() == t.old.links()
                && path_state(p0, d) && path_state(p1, d)
            &&& path_later(p0, p1) && p1.opened == p0.opened && p1.stores == p0.stores && p1.landed
                == p0.landed && p1.finished_records == p0.finished_records && p1.sides.live() == (
            s.r is Ok)
            &&& 1 <= p0.next == l0.len() && t.old.kinds@.len() == l0.len() && p0.lists.0.len()
                == l0.len() && p1.lists.0.len() == l1.len()
            &&& l0.is_prefix_of(l1) && p0.lists.0.is_prefix_of(p1.lists.0) && l0.len() <= l1.len()
                <= l0.len() + 1 && t.new.kinds@.len()
                == l1.len()
            // The record.
            &&& values_listed(t) ==> {
                let (x, y, m) = (l1.last(), p1.lists.0.last(), s.c.record().made());
                &&& x.plan == s.plan && s.plan < p1.opened.0.spec_plans().len() && x.steps == seq![
                    StepId(n),
                ] && x.names == s.g.keys.names() && x.args.ints == ints_den(m.params)
                &&& inbox_given(y.frame, y.ws, m.parts, s.c.record().block()) && t.new.kinds@.last()
                    == s.kind()
            }
            &&& s.r is Ok ==> values_listed(t) && p1.next == p0.next + 1
            &&& s.r is Err ==> p1.next == p0.next && p1.tables
                == p0.tables
            // The engine.
            &&& t.old.fault is None && t.new.fault is Some == (s.r is Err) && t.old.ran() == n
                && t.old.handle.taken().len() <= p0.next
            &&& t.new.ran() == if values_listed(t) {
                n + 1
            } else {
                n
            }
            &&& a.inv() && b.inv() && b.schema() == a.schema() && b.step_graph().steps.len() == n
                + 1 && t.new.reads.collected() == t.old.reads.collected()
        }),
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    let (l0, l1, a, b) = (p0.lists.2, p1.lists.2, t.old.handle.steps(), t.new.handle.steps());
    let n = a.step_graph().steps.len();
    lemma_value_alone(t, s);
    reveal(values_out);
    assert(path_state(p0, d) && numbers_right(t.old.reads, p0, false) && written_right(
        t.old.written(),
    ) && caught_up(t.old.handle, t.old.ran(), p0.next) && t.old.handle.inv()) by {
        t.old.lemma_path_state_and_numbers();
        t.old.lemma_written_right();
        t.old.lemma_caught_up();
        t.old.lemma_engine_right();
        reveal(engine_right);
    }
    lemma_state(p0, d);
    lemma_state(p1, d);
    lemma_listed_number(p0.host, p0.sides, p0.lists, d);
    lemma_listed_number(p1.host, p1.sides, p1.lists, d);
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at(), s.r, d);
    lemma_later_parts(p0, p1);
    assert(t.old.kinds@.len() == l0.len()) by {
        reveal(written_right);
    }
    reveal(numbers_right);
    reveal(caught_up);
    t.old.handle.lemma_steps();
    t.new.handle.lemma_steps();
    Lineage::lemma_value_linked(b, a, s.value, s.unit);
    assert(s.at().steps@.steps == seq![StepId(n)] && s.plan < p0.opened.0.spec_plans().len()) by {
        reveal(values_judged);
        reveal(row_of_value);
        s.batch.lemma_batch();
        assert(s.at().steps@.steps == s.batch.steps());
    }
    lemma_ran(l0, l1, 0, s.at().steps@.steps);
    if values_listed(t) {
        assert(l1.last() == l1[l0.len() as int] && p1.lists.0.last()
            == p1.lists.0[l0.len() as int]);
    }
}

/// **The flight of such a record leaves `owed_right`**: the last record of the list is it, and its
/// flight owes nothing.
proof fn lemma_value_owes_none<U>(
    a: Readouts,
    b: Readouts,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    opened: Seq<PlanOpened<U>>,
)
    requires
        owed_right(a, kinds, records, opened),
        b.owed() == a.owed() && b.collected() == a.collected() && b.flights() == a.flights().push(
            b.flights().last(),
        ),
        kinds.len() == records.len() == a.collected() + a.flights().len() + 1
            && kinds.last() is Values,
        ({
            let f = b.flights().last();
            f.output_count == 0 && (f.plan matches Some(p) && p == records.last().plan)
                && f.steps_through as nat == steps_ran(records)
        }),
    ensures
        owed_right(b, kinds, records, opened),
{
    reveal(owed_right);
    let n = a.flights().len() as int;
    assert forall|j: int| 0 <= j < n implies #[trigger] b.flights()[j] == a.flights()[j] by {}
    assert(records.take(b.collected() + n + 1) =~= records);
}

/// `lemma_values_numbers`: the readouts count the new record as the path does, and nobody waits for
/// an output of it.
pub(in crate::execution_state) proof fn lemma_value_numbers<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        numbers_right(t.new.reads, t.new.path.view(), t.new.fault is Some) && places_named(
            t.new.reads,
        ) && notes_ran(t.new.reads, t.new.ran()),
        owed_right(
            t.new.reads,
            t.new.kinds@,
            t.new.path.view().lists.2,
            t.new.path.view().opened.0.spec_plans(),
        ),
{
    let (a, b, k0, k1) = (t.old.reads, t.new.reads, t.old.kinds@, t.new.kinds@);
    let (l0, l1, opened) = (
        t.old.path.view().lists.2,
        t.new.path.view().lists.2,
        t.new.path.view().opened.0.spec_plans(),
    );
    lemma_value_sent(t, s);
    assert(numbers_right(a, t.old.path.view(), false) && owed_right(a, k0, l0, opened)
        && places_named(a) && notes_ran(a, t.old.ran())) by {
        t.old.lemma_numbers_right();
        t.old.lemma_owed_right();
        t.old.lemma_places_named();
        t.old.lemma_notes_ran();
    }
    reveal(values_out);
    lemma_next_record(a);
    lemma_next_record(b);
    assert(numbers_right(b, t.new.path.view(), t.new.fault is Some)) by {
        reveal(numbers_right);
    }
    assert(places_named(b)) by {
        reveal(places_named);
    }
    assert(notes_ran(b, t.new.ran())) by {
        reveal(notes_ran);
    }
    assert(k1.subrange(0, k0.len() as int) =~= k0);
    lemma_owed_kept(a, (k0, k1), (l0, l1), opened);
    if s.r is Ok {
        assert(a.collected() + a.flights().len() == l0.len()) by {
            reveal(numbers_right);
        }
        assert(b.flights().last() == b.flights()[a.flights().len() as int]);
        lemma_value_owes_none(a, b, k1, l1, opened);
    }
}

} // verus!
