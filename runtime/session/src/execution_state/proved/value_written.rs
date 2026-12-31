//! **What the record of a value was given** ([`lemma_value_written`]): the block that was judged at
//! its plan's own places, for its one batch entry, for the bytes that the run takes in at its step,
//! and for its unit. What the older records were given stays.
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
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::took_env;
use super::super::steps::value::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::value_sent::{lemma_value_alone, lemma_value_sent};
#[cfg(verus_keep_ghost)]
use super::written::{goes_on, lemma_note_goes_on, lemma_record_goes_on, lemma_update_goes_on};
#[cfg(verus_keep_ghost)]
use super::written_tokens::lemma_block_values;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    leaves_given::leaf_value_rules,
    names::{
        lemma_named_lines, lemma_value_steps, batched_requests_of_kind, value_at, is_value_record,
        step_across::names_over,
    },
    opened_ok::{opened_ok, plan_ok},
    path::calls::given::{
        lemma_build_asked, lemma_build_checked, lemma_later_parts, lemma_submit_listed,
    },
    path::each_table::{lemma_noted_at, tables_later},
    path::groups::lemma_state,
    request_table::table_next,
    steps_took::{inputs_below, lemma_took, settled, took_next},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    record_group::{judged_for, plan_reads_block_table, step_checked, table_checked},
    record_leaves::LeafInputs,
    record_params::rows_counted,
    record_picks::output_count_before,
    record_states::SpecUnitWords,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{record_below, Lineage};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
use coral_spec::model::graph::{StepGraph, StepId};
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

/// **What the steps took in stays**: the record adds the value at its own step alone
/// (`lemma_took`).
proof fn lemma_value_took<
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
        t.old.took@.values.submap_of(t.new.took@.values),
{
    let (b, w, l, v, n) = (
        t.new.handle.steps(),
        t.w,
        t.links(),
        leaf_value_rules::<L::Ops, R>(t.old.handle.rule()),
        t.new.ran(),
    );
    lemma_value_sent(t, s);
    assert(inputs_below(w.r)) by {
        reveal(ExecutionState::run_holds);
        reveal(requests_right);
        assert(t.old.run_holds(w));
    }
    assert(w.r.step_graph.steps.len() == t.old.ran() && w.r.ingress == t.old.took@.values) by {
        reveal(ExecutionState::is_run);
    }
    let tn = took_next(b, w, l, v, n);
    let step_graph = StepGraph { steps: b.step_graph().steps.take(n as int), ..b.step_graph() };
    let w2 = Served {
        r: Run { step_graph, ingress: tn.values, engine_fed: tn.fed, ..w.r },
        m: table_next(w.m, record_below(b.requests(), n), step_graph, l),
        ..w
    };
    assert(settled(b, w, w2, l, v, n)) by {
        reveal(settled);
    }
    // The step graph of the lineage is still the rule's, and each step has its line.
    super::requests::lemma_ground_of(t.old, w);
    b.lemma_lines();
    lemma_took(b, w, w2, l, v, n);
    assert(t.new.took@ == tn) by {
        reveal(values_out);
    }
}

/// The state after the record goes on from the one before it.
pub(in crate::execution_state) proof fn lemma_value_goes_on<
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
        goes_on(t.old.written(), t.new.written()),
{
    let (x0, x1) = (t.old.written(), t.new.written());
    lemma_value_sent(t, s);
    lemma_value_took(t, s);
    lemma_later_parts(t.old.path.view(), t.new.path.view());
    reveal(values_out);
    Lineage::lemma_value_linked(t.new.handle.steps(), t.old.handle.steps(), s.value, s.unit);
    assert(x1.chain =~= x0.chain);
    assert forall|k: int, w: Seq<SpecUnitWords>| #[trigger] (x0.gave)(k, w) implies (x1.gave)(
        k,
        w,
    ) by {
        assert(t.old.own.gave(k, w));
        assert(t.new.own.recorded_actions()[k] == t.old.own.recorded_actions()[k]);
        assert(t.new.own.gave(k, w));
    }
    assert(x0.kinds.is_prefix_of(x1.kinds)) by {
        assert(x0.kinds =~= x1.kinds.subrange(0, x0.kinds.len() as int));
    }
    reveal(goes_on);
}

/// **The notes of the tables are what they were**: the record's plan reads none, so its step
/// updates none.
proof fn lemma_value_notes<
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
        t.new.path.view().tables == t.old.path.view().tables,
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    let (m, lists, parts, k) = (
        s.c.record().made(),
        s.c.updates(),
        s.c.tables(),
        p0.lists.2.len() as int,
    );
    lemma_value_sent(t, s);
    lemma_value_alone(t, s);
    if s.r is Ok {
        reveal(values_out);
        assert(step_checked(s.c.record(), lists, parts)) by {
            reveal(values_judged);
            lemma_build_checked((p0, p0), (s.tables.0, s.tables.0), s.g, s.c);
        }
        lemma_submit_listed((p0, p1), s.tables, s.c, s.at(), s.r, d);
        assert forall|i: int| 0 <= i < p0.tables.len() implies #[trigger] p1.tables[i]
            == p0.tables[i] by {
            lemma_noted_at(p0.tables, parts, lists, k, i);
            assert(parts[i] is None) by {
                assert(!plan_reads_block_table(m, i));
                assert(table_checked(m, i, lists@[i], parts[i])) by {
                    reveal(step_checked);
                }
                reveal(table_checked);
            }
        }
        lemma_later_parts(p0, p1);
        assert(p1.tables =~= p0.tables);
    }
}

/// **The new record is what it is noted as** (`record_written`), also when the submission failed
/// half way through it.
proof fn lemma_value_given<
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
        values_listed(t),
    ensures
        record_written(t.new.written(), t.new.kinds@.len() - 1),
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    let (x, k, m, block, bt) = (
        t.new.written(),
        t.new.kinds@.len() - 1,
        s.c.record().made(),
        s.c.record().block(),
        s.batch,
    );
    lemma_value_sent(t, s);
    lemma_value_alone(t, s);
    reveal(values_out);
    reveal(values_judged);
    // The same `let` as in `record_made`: the solver matches the terms that it makes.
    let (sub, kind, tables) = (x.lists.2[k], x.kinds[k], x.tables);
    let po = x.opened[sub.plan as int];
    let at = po.spec_table_places();
    assert(kind == SubmittedAs::Values(bt) && sub == p1.lists.2.last() && x.lists.0[k]
        == p1.lists.0.last() && x.opened == p0.opened.0.spec_plans() && sub.plan == s.plan);
    assert(block_sent(x.lists.0[k], m, block));
    assert(!at.gives) by {
        lemma_state(p0, d);
        reveal(opened_ok);
        assert(plan_ok::<B, K>(
            p0.opened.0.spec_plans()[s.plan as int],
            p0.opened.1,
            p0.host.0,
            p0.opened.0.spec_hosts(),
            s.plan as int,
        ));
        reveal(plan_ok);
    }
    lemma_build_asked(p0, s.g, s.plan as int);
    lemma_block_values(s.c.record(), s.g, t.new.took@);
    reveal(judged_for);
    reveal(LeafInputs::wf);
    // The one batch entry has one step, which gives no output, and the unit that the record's own
    // number says.
    assert(bt.load@ == StepId(0) && is_value_record(bt) && value_at(bt) == (s.value.kind, s.unit)
        && s.g.buffer_part == s.unit) by {
        reveal(row_of_value);
    }
    assert(output_count_before(bt, bt.requests@.len() as int) == 0) by {
        reveal(is_value_record);
        reveal_with_fuel(output_count_before, 2);
    }
    assert(counted_as(kind) == (0int, s.g.buffer_part));
    assert(po.spec_params() matches Some(ps) && rows_counted(
        ps.names,
        sub.args.ints,
        batched_requests_of_kind(kind),
        counted_as(kind).0,
        counted_as(kind).1,
    ));
    assert(m.parts == at.parts@ && m.cells == at.cells@ && m.picks == at.picks && m.feed == at.feed
        && m.every_step == at.every_step);
    assert(m.requests_param == at.requests_param && m.picks_param == at.picks_param && m.aux_inputs
        == at.aux_inputs && m.token_aux_inputs.len() == 0);
    assert(m.recurrent_states == at.recurrent_states@ && (
    po.spec_computed_value_kind() matches Some(made) && made == value_at(bt).0 && value_at(bt).1
        <= u32::MAX));
    // The keys' steps are the one step of the batched request.
    lemma_value_steps(bt);
    assert(bt.den()[0].first == t.old.handle.steps().step_graph().steps.len()) by {
        reveal(row_of_value);
    }
    assert(ints_den(m.params) == sub.args.ints);
    assert(m.leaves.steps == sub.steps);
    assert(ints_den(m.params) == sub.args.ints && m.leaves.steps == sub.steps && names_over(
        sub.names,
        kind,
        m.leaves.names,
        x.kept_at(k),
    ));
    assert(m.leaves.facts == po.spec_plan_entry_facts().facts() && m.leaves.graph
        == po.spec_plan_entry_facts().graph() && m.leaves.cx == po.spec_plan_entry_facts().cx());
    assert(m.leaves.load == StepId(0) && m.leaves.batch == batched_requests_of_kind(kind)
        && m.carried.len() == 0);
    assert(m.leaves.names == m.leaves.batch.names(m.leaves.load) && m.batch == Some(bt));
    assert forall|i: int| #[trigger] plan_reads_block_table(m, i) implies 0 <= i < tables.len()
        && table_words_noted(
        tables[i].notes,
        k,
        coral_runtime_table_checks::staged_facts::record_group::record_page_lists(m, i),
    ) by {}
    assert(record_made(x, k, m, block));
    reveal(record_written);
}

/// `lemma_values_written`.
pub(in crate::execution_state) proof fn lemma_value_written<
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
        written_right(t.new.written()),
{
    let (x0, x1) = (t.old.written(), t.new.written());
    let n = x0.kinds.len();
    lemma_value_sent(t, s);
    lemma_value_goes_on(t, s);
    lemma_value_notes(t, s);
    if values_listed(t) {
        lemma_value_given(t, s);
    }
    assert(written_right(x0)) by {
        reveal(ExecutionState::state_holds);
    }
    assert(x1.stopped == (s.r is Err) && !x0.stopped && x1.taken == x0.taken && x0.taken.len() <= n
        && (x1.kinds.len() > n ==> x1.kinds[n as int] is Values) && forall|k: int|
        0 <= k < n ==> #[trigger] x1.kinds[k] == x0.kinds[k]) by {
        reveal(values_out);
    }
    reveal(written_right);
    assert forall|k: int|
        0 <= k < x1.kinds.len() && ((#[trigger] x1.kinds[k]) is Tokens || x1.kinds[k] is OneRequest
            || x1.kinds[k] is Values) implies record_written(x1, k) by {
        if k < n {
            assert(record_written(x0, k));
            lemma_record_goes_on(x0, x1, k);
        }
    }
    assert forall|i: int| 0 <= i < x1.tables.len() implies notes_written(
        x1.kinds,
        (#[trigger] x1.tables[i]).notes,
    ) by {
        let notes = x0.tables[i].notes;
        assert(notes_written(x0.kinds, notes));
        reveal(notes_written);
        reveal(goes_on);
        assert forall|j: int| 0 <= j < notes.0.len() implies update_written(
            x1.kinds,
            (#[trigger] notes.0[j]).update,
            notes.2[j],
            notes.1[j],
        ) by {
            lemma_update_goes_on(x0.kinds, x1.kinds, notes.0[j].update, notes.2[j], notes.1[j]);
        }
    }
    assert(updates_noted(x1.kinds, x1.tables, x1.next)) by {
        reveal(updates_noted);
        assert forall|q: int, k: int|
            0 <= q < k < x1.next && k < x1.kinds.len() && (#[trigger] x1.kinds[q]) is Update && ((
            #[trigger] x1.kinds[k]) is Tokens || x1.kinds[k] is OneRequest) implies run_of_some(
            x1.tables,
            q,
            k,
        ) by {
            assert(x0.kinds[q] is Update && k < x0.next && x0.kinds[k] == x1.kinds[k]);
        }
    }
    assert(all_noted(x1.kinds, x1.tables)) by {
        assert(all_noted(x0.kinds, x0.tables));
        reveal(all_noted);
        assert(tables_later(x0.tables, x1.tables)) by {
            reveal(goes_on);
        }
        assert forall|q: int|
            0 <= q < x1.kinds.len() && (#[trigger] x1.kinds[q]) is Update implies run_of_some(
            x1.tables,
            q,
            x1.kinds.len() as int,
        ) by {
            assert(q < n && x0.kinds[q] is Update);
            lemma_note_goes_on(x0.tables, x1.tables, q, n as int, x1.kinds.len() as int);
        }
    }
}

} // verus!
