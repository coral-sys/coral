//! **What the token record was given** (`lemma_record_sent_written`), which is the second half of
//! `lemma_submit_written`. The older records and the updates of the block table are in `written`.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::run::SessionTransition;
use super::super::steps::submit::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::names_sent::{lemma_kept_listed, lemma_plan_known};
#[cfg(verus_keep_ghost)]
use super::own_stores::lemma_words_sent;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::inbox_given::inbox_given;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::written::block::env_grows;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    feeds::{batch_tokens_match_step_graph, batch_token_matches_step_graph},
    batched_requests_of_kind,
    step_across::{lemma_names_over, names_over},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{opened_ok, plan_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::params_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::submit_gives;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_build_asked, lemma_build_checked, lemma_later_parts, lemma_submit_listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::lemma_noted_at;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
use coral_runtime_table_checks::staged_facts::record_check::CheckedBlock;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::block_checked;
use coral_runtime_table_checks::staged_facts::record_group::CheckedStep;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_aux_inputs::no_value_read;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::{
    in_ranges, judged_for, plan_reads_block_table, step_checked, table_checked, record_page_lists,
};
use coral_runtime_table_checks::staged_facts::record_leaves::LeafInputs;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_params::{param_is, rows_counted};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
use coral_spec::model::eval::Outcome;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_states::no_store;
use vstd::prelude::*;

verus! {

/// **The token record's place**: the last on the list, right after the update records of the
/// tables, and noted as what it is.
proof fn lemma_sent_last<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
        on_list(t, s),
    ensures
        path_state(t.old.path.view(), t.old.path.startup().served().d()) && path_state(
            t.new.path.view(),
            t.old.path.startup().served().d(),
        ),
        t.old.path.view().next == t.old.path.view().lists.2.len() && t.old.kinds@.len()
            == t.old.path.view().lists.2.len(),
        t.new.path.view().lists.2.len() == t.old.path.view().lists.2.len() + s.updates() + 1,
        t.new.kinds@.len() == t.new.path.view().lists.2.len(),
        t.new.kinds@.last() == s.kind,
{
    let (p0, d) = (t.old.path.view(), t.old.path.startup().served().d());
    t.old.lemma_path_state_and_numbers();
    t.old.lemma_written_right();
    reveal(sent_path);
    lemma_state(p0, d);
    assert(p0.next == p0.lists.2.len()) by {
        reveal(sent_links);
        reveal(numbers_right);
        lemma_listed_number(p0.host, p0.sides, p0.lists, d);
    }
    assert(t.old.kinds@.len() == p0.lists.2.len()) by {
        reveal(written_right);
    }
    reveal(sent_ghosts);
}

/// **What the block has for the leaves is what the steps took in.**
pub(super) proof fn lemma_block_values<'t>(c: CheckedBlock, g: CheckedStep<'t>, took: TookIn)
    requires
        judged_for(c, g),
        env_grows(g.leaves.env@, took_env(took)),
    ensures
        forall|id: ValueId| #[trigger]
            c.made().leaves.values.contains_key(id) ==> took.values.contains_key(id)
                && c.made().leaves.values[id] == Outcome::Ok(took.values[id]),
{
    reveal(judged_for);
    reveal(env_grows);
}

/// **Each table that the plan reads went out with the pages that the block was checked with**,
/// noted before the token record, if all of the submission went out.
proof fn lemma_table_noted<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
        on_list(t, s),
    ensures
        ({
            let (x, m, k) = (t.new.written(), s.c.record().made(), t.new.kinds@.len() - 1);
            k < x.next ==> forall|i: int| #[trigger]
                plan_reads_block_table(m, i) ==> 0 <= i < x.tables.len() && table_words_noted(
                    x.tables[i].notes,
                    k,
                    record_page_lists(m, i),
                )
        }),
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    let (m, k) = (s.c.record().made(), t.new.kinds@.len() - 1);
    lemma_sent_last(t, s);
    assert(submit_gives((p0, p1), s.tables, s.c, s.at, s.r)) by {
        reveal(sent_path);
    }
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
    if k < p1.next {
        let (tables, lists, parts, k0) = (
            t.new.written().tables,
            s.c.updates(),
            s.c.tables(),
            p0.lists.2.len() as int,
        );
        assert(step_checked(s.c.record(), lists, parts)) by {
            reveal(sent_record);
            lemma_build_checked((p0, p0), (s.tables.0, s.tables.0), s.g, s.c);
        }
        reveal(step_checked);
        assert(forall|i: int|
            0 <= i < p0.tables.len() ==> notes_written(
                t.old.kinds@,
                (#[trigger] p0.tables[i]).notes,
            )) by {
            t.old.lemma_written_right();
            reveal(written_right);
        }
        assert forall|i: int| #[trigger] plan_reads_block_table(m, i) implies 0 <= i < tables.len()
            && table_words_noted(tables[i].notes, k, record_page_lists(m, i)) by {
            assert(table_checked(m, i, lists@[i], parts[i]));
            reveal(table_checked);
            lemma_noted_at(p0.tables, parts, lists, k0, i);
            let a = p0.tables[i].notes;
            assert(notes_written(t.old.kinds@, a));
            reveal(notes_written);
            assert(tables[i].notes.1[a.0.len() as int] == k && tables[i].notes.0[a.0.len() as int]
                == parts[i]->Some_0);
            reveal(table_words_noted);
        }
    }
}

/// **Each unit that a batch token of the block reads holds a value for the record**: the step graph
/// has it there (`batch_tokens_match_step_graph`), and the batch has what it holds. Without a kind
/// of value no token says anything, and the tokens of a one-request record read none.
proof fn lemma_read_units_hold_values<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
        on_list(t, s),
    ensures
        units_read(s.kind, s.c.record().made().token_aux_inputs),
{
    let (p0, m, now) = (t.old.path.view(), s.c.record().made(), s.linked.steps());
    lemma_sent_last(t, s);
    reveal(sent_record);
    lemma_build_checked((p0, p0), (s.tables.0, s.tables.0), s.g, s.c);
    assert(*s.g.keys is Last ==> no_value_read(m.token_aux_inputs)) by {
        reveal(judged_for);
    }
    match s.kind {
        SubmittedAs::Tokens(b) => if now.schema().values@.len() > 0 {
            reveal(batch_tokens_match_step_graph);
            let steps = s.at.steps@.steps;
            assert forall|i: int| 0 <= i < m.token_aux_inputs.len() implies ((
            #[trigger] m.token_aux_inputs[i]).unit matches Some(u) ==> b.held@.contains_key(
                (u.0 as nat, u.1 as nat),
            )) by {
                assert(batch_token_matches_step_graph(
                    now.step_graph(),
                    now.schema(),
                    steps[i],
                    b.held@,
                    m.token_aux_inputs[i],
                ));
            }
        },
        _ => {
            reveal(no_value_read);
        },
    }
}

/// **The plan of a submission's token record hands out what its last batch tokens give**: only a
/// plan that computes a value hands out nothing, and this record's kind is its plan's.
proof fn lemma_token_gives<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
        on_list(t, s),
        s.at.plan < t.old.path.view().opened.0.spec_plans().len(),
    ensures
        t.old.path.view().opened.0.spec_plans()[s.at.plan as int].spec_table_places().gives && !(
        s.kind is Values),
{
    let (p0, plan) = (t.old.path.view(), s.at.plan as int);
    lemma_sent_last(t, s);
    lemma_state(p0, t.old.path.startup().served().d());
    reveal(sent_record);
    reveal(opened_ok);
    assert(plan_ok::<B, K>(
        p0.opened.0.spec_plans()[plan],
        p0.opened.1,
        p0.host.0,
        p0.opened.0.spec_hosts(),
        plan,
    ));
    reveal(plan_ok);
}

/// **The arguments of a batch's token record (`Tokens`) name no buffer part**: verified startup
/// found none for its plan (`params_opened`), and no list of parameters is that long.
proof fn lemma_token_record_names_no_buffer_part<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
        on_list(t, s),
    ensures
        s.kind is Tokens ==> param_is(
            ints_den(s.c.record().made().params),
            s.g.params.names.buffer_part,
            0,
        ),
{
    let (p0, plan) = (t.old.path.view(), s.at.plan as int);
    lemma_sent_last(t, s);
    lemma_state(p0, t.old.path.startup().served().d());
    reveal(sent_record);
    lemma_build_checked((p0, p0), (s.tables.0, s.tables.0), s.g, s.c);
    lemma_build_asked(p0, s.g, plan);
    lemma_plan_known::<B, K>(p0.opened.0, p0.opened.1, p0.host.0, plan);
    reveal(params_opened);
    reveal(judged_for);
    reveal(in_ranges);
    assert(vstd::slice::spec_slice_len(s.g.ranges) == s.g.ranges@.len());
}

/// **What the block was checked for is what the record is noted as**: the plan's own places and
/// facts, the batched requests, their steps and names, the values that the steps took in, and the
/// cells that the engine's record took.
pub(super) proof fn lemma_checked_as_kind<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
        on_list(t, s),
    ensures
        ({
            let (m, kind, p) = (s.c.record().made(), s.kind, t.old.path.view());
            let po = p.opened.0.spec_plans()[s.at.plan as int];
            let at = po.spec_table_places();
            &&& s.at.plan < p.opened.0.spec_plans().len() && block_checked(s.c.record().block(), m)
                && (kind is Tokens || kind is OneRequest)
            &&& po.spec_params() matches Some(ps) && rows_counted(
                ps.names,
                ints_den(m.params),
                batched_requests_of_kind(kind),
                counted_as(kind).0,
                counted_as(kind).1,
            )
            &&& m.parts == at.parts@ && m.cells == at.cells@ && m.picks == at.picks && m.feed
                == at.feed && m.every_step == at.every_step
            &&& m.requests_param == at.requests_param && m.picks_param == at.picks_param
                && m.aux_inputs == at.aux_inputs && m.recurrent_states == at.recurrent_states@
                && units_read(kind, m.token_aux_inputs)
            &&& m.leaves.steps == s.at.steps@.steps && names_over(
                s.at.steps@.names,
                kind,
                m.leaves.names,
                t.old.kept_now(),
            )
            &&& m.leaves.names == m.leaves.batch.names(m.leaves.load)
            &&& m.leaves.facts == po.spec_plan_entry_facts().facts() && m.leaves.graph
                == po.spec_plan_entry_facts().graph() && m.leaves.cx
                == po.spec_plan_entry_facts().cx()
            &&& m.leaves.load == StepId(0) && m.leaves.batch == batched_requests_of_kind(kind) && (
            m.carried.len() > 0 ==> kind is OneRequest)
            &&& m.batch == match kind {
                SubmittedAs::Tokens(b) | SubmittedAs::Values(b) => Some(b),
                _ => None,
            }
            &&& forall|id: ValueId| #[trigger]
                m.leaves.values.contains_key(id) ==> t.new.took@.values.contains_key(id)
                    && m.leaves.values[id] == Outcome::Ok(t.new.took@.values[id])
            &&& cells_named(t.new.written(), m, t.new.kinds@.len() - 1)
        }),
{
    let p0 = t.old.path.view();
    lemma_sent_last(t, s);
    reveal(sent_record);
    lemma_build_checked((p0, p0), (s.tables.0, s.tables.0), s.g, s.c);
    lemma_build_asked(p0, s.g, s.at.plan as int);
    lemma_block_values(s.c.record(), s.g, t.new.took@);
    assert(block_checked(s.c.record().block(), s.c.record().made())) by {
        reveal(step_checked);
    }
    assert(t.new.kinds@.len() - 1 == p0.next + s.updates());
    reveal(judged_for);
    reveal(LeafInputs::wf);
    lemma_token_record_names_no_buffer_part(t, s);
    reveal(rows_counted);
    reveal(sent_record);
    lemma_names_over(
        s.kind,
        s.g.keys.names(),
        across_told(t.old.handle.steps(), s.links, s.g.keys.steps().len()),
        t.old.kept_now(),
    );
    lemma_read_units_hold_values(t, s);
}

/// **The token record was given the block that was checked for its batched requests**, also when
/// the submission failed half way through it, and when it starts the GPU holds what it held before
/// the call. The block's own words come from the check (`judged_for`). That its bytes are the
/// sources of the record's host units comes from the path (`record_given`). That its cells are
/// those that the engine's record took comes from `sent_record`.
pub(super) proof fn lemma_token_made<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
        on_list(t, s),
    ensures
        s.kind is Tokens || s.kind is OneRequest,
        t.new.path.view().lists.2.len() == t.old.path.view().lists.2.len() + s.updates() + 1,
        t.new.kinds@.len() == t.new.path.view().lists.2.len(),
        t.new.kinds@.last() == s.kind,
        record_written(t.new.written(), t.new.kinds@.len() - 1),
        record_made(
            t.new.written(),
            t.new.kinds@.len() - 1,
            s.c.record().made(),
            s.c.record().block(),
        ),
        t.new.written().kept_at(t.new.kinds@.len() - 1) == t.old.kept_now(),
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    let (x, k, m, block) = (
        t.new.written(),
        t.new.kinds@.len() - 1,
        s.c.record().made(),
        s.c.record().block(),
    );
    lemma_sent_last(t, s);
    lemma_table_noted(t, s);
    lemma_checked_as_kind(t, s);
    lemma_words_sent(t, s);
    lemma_kept_listed(t, s, k);
    assert(x.kept_at(k) == t.old.kept_now());
    // The same `let` as in `record_made`: the solver matches the terms that it makes.
    let (sub, kind, tables) = (x.lists.2[k], x.kinds[k], x.tables);
    assert(sub.plan == s.at.plan && sub.steps == s.at.steps@.steps && sub.names == s.at.steps@.names
        && sub.args.ints == ints_den(m.params) && inbox_given(
        x.lists.0[k].frame,
        x.lists.0[k].ws,
        m.parts,
        block,
    ) && x.opened == p0.opened.0.spec_plans()) by {
        reveal(sent_path);
        lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
        lemma_later_parts(p0, p1);
    }
    assert(kind == s.kind && block_sent(x.lists.0[k], m, block));
    let po = x.opened[sub.plan as int];
    let at = po.spec_table_places();
    assert(po.spec_params() matches Some(ps) && rows_counted(
        ps.names,
        sub.args.ints,
        batched_requests_of_kind(kind),
        counted_as(kind).0,
        counted_as(kind).1,
    ));
    assert(m.parts == at.parts@ && m.cells == at.cells@ && m.picks == at.picks && m.feed == at.feed
        && m.every_step == at.every_step);
    assert(m.recurrent_states == at.recurrent_states@ && ((x.gave)(k, m.words) || no_store(
        at.recurrent_states@,
    )));
    assert(m.leaves.steps == sub.steps && names_over(
        sub.names,
        kind,
        m.leaves.names,
        x.kept_at(k),
    ));
    assert(m.leaves.facts == po.spec_plan_entry_facts().facts() && m.leaves.graph
        == po.spec_plan_entry_facts().graph() && m.leaves.cx == po.spec_plan_entry_facts().cx());
    assert(record_made(x, k, m, block));
    lemma_token_gives(t, s);
    reveal(record_written);
}

/// **So the record is what it is noted as** (`record_written`).
pub(in crate::execution_state) proof fn lemma_record_sent_written<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
        on_list(t, s),
    ensures
        s.kind is Tokens || s.kind is OneRequest,
        t.new.path.view().lists.2.len() == t.old.path.view().lists.2.len() + s.updates() + 1,
        t.new.kinds@.len() == t.new.path.view().lists.2.len(),
        t.new.kinds@.last() == s.kind,
        record_written(t.new.written(), t.new.kinds@.len() - 1),
{
    lemma_token_made(t, s);
}

} // verus!
