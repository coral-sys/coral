//! **After a value's record the run has its step, and the step has taken in the bytes that the
//! block has** ([`lemma_value_ran`], [`lemma_value_env`]): what `lemma_value_went` needs before
//! `values_out` stands.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::*;
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::submit::took_env;
use super::value::*;
#[cfg(verus_keep_ghost)]
use super::value_go::env_of_value;
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    calls::{
        given::{lemma_build_checked, lemma_submit_listed},
        submit_gives,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    leaves_given::leaf_value_rules,
    steps_took::{lemma_ran, took_next, values_from},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    record_check::block_checked,
    record_group::{
        all_runs, judged_for, plan_reads_block_table, runs_of_tables_below, step_checked,
        table_checked,
    },
    written::block::env_grows,
};
use coral_runtime_table_checks::staged_facts::device_table::TableRun;
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::line;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepId, ValueId};
use vstd::prelude::*;

verus! {

/// If no list has a table run, all of them together have none.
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

/// **A block that was judged with no pages has no update of a block table before it.**
pub(in crate::execution_state) proof fn lemma_judged_alone<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(old: ExecutionState<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        values_judged(old, s),
    ensures
        all_runs(s.c.updates()).len() == 0,
{
    let (p, m) = (old.path.view(), s.c.record().made());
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

/// **The run before the record had every step, and if the record is on the list the run after it
/// has one more.**
pub(in crate::execution_state) proof fn lemma_value_ran<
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
        t.before() && t.old.fault is None && values_judged(t.old, s),
        submit_gives((t.old.path.view(), t.new.path.view()), s.tables, s.c, s.at(), s.r),
        t.new.path.inv() && t.new.path.startup() == t.old.path.startup(),
    ensures
        t.old.ran() == t.old.handle.steps().step_graph().steps.len(),
        values_listed(t) ==> t.new.ran() == t.old.ran() + 1,
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    let (l0, l1, n) = (p0.lists.2, p1.lists.2, t.old.handle.steps().step_graph().steps.len());
    lemma_judged_alone(t.old, s);
    assert(path_state(p0, d) && caught_up(t.old.handle, t.old.ran(), p0.next)) by {
        t.old.lemma_path_state();
        t.old.lemma_caught_up();
    }
    t.new.path.lemma_inv_state();
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at(), s.r, d);
    reveal(caught_up);
    assert(s.at().steps@.steps == seq![StepId(n)]) by {
        reveal(values_judged);
        reveal(row_of_value);
        s.batch.lemma_batch();
        assert(s.at().steps@.steps == s.batch.steps());
    }
    lemma_ran(l0, l1, 0, s.at().steps@.steps);
}

/// **What the block has for the leaf is what the step took in.** `now` is the lineage with the
/// value's step, which the run `t.w` does not have. `n` is the number of steps with it.
pub(in crate::execution_state) proof fn lemma_value_env<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent, now: Lineage, n: nat)
    requires
        t.before() && t.old.ran() == t.old.handle.steps().step_graph().steps.len() && n
            == t.old.ran() + 1,
        now.value_linked(t.old.handle.steps(), s.value, s.unit) && s.value.kind
            < t.links().aux_input_kinds.len(),
        env_of_value(s, t.links(), t.old.path.startup().served().pe().codecs, t.old.ran()),
    ensures
        env_grows(
            s.g.leaves.env@,
            took_env(
                took_next(
                    now,
                    t.w,
                    t.links(),
                    leaf_value_rules::<L::Ops, R>(t.old.handle.rule()),
                    n,
                ),
            ),
        ),
{
    let (a, l, cx) = (t.old.handle.steps(), t.links(), t.old.path.startup().served().pe().codecs);
    let n0 = a.step_graph().steps.len();
    let id = ValueId { step: StepId(n0), node: l.aux_input_kinds[s.value.kind as int].leaf };
    let took = took_next(now, t.w, l, leaf_value_rules::<L::Ops, R>(t.old.handle.rule()), n);
    assert(t.w.r.step_graph.steps.len() == n0 && t.w.sem.codecs == cx) by {
        reveal(ExecutionState::is_run);
    }
    assert(t.old.handle.inv()) by {
        t.old.lemma_engine_right();
        reveal(engine_right);
    }
    t.old.handle.lemma_steps();
    a.lemma_lines();
    Lineage::lemma_value_linked(now, a, s.value, s.unit);
    let there = values_from(now.requests(), l, cx, n0, n);
    assert(there.contains_key(id) && Some(there[id]) == s.value.data.meaning(cx)) by {
        assert(line(now.requests().steps, id.step) == a.value_line(s.value));
        reveal(env_of_value);
        reveal(values_from);
    }
    assert(took.values.contains_key(id) && took.values[id] == there[id]);
    reveal(env_of_value);
    reveal(env_grows);
}

} // verus!
