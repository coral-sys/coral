//! **What a record that computes a value names** (the second half of `lemma_values_names`): the
//! load step and its own step. Its batch has one entry, and that step is the entry's whole chain,
//! of the stage of the value's kind. The older records are named as they were.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use crate::execution_state::steps::submit::run_later;
use super::super::*;
use super::run::*;
use super::value::*;
#[cfg(verus_keep_ghost)]
use super::super::proved::{
    names_sent::{
        lemma_names_made, lemma_names_read, lemma_named_kept, lemma_plan_known, named_at,
    },
    value_sent::lemma_value_sent,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    names::{
        counted,
        in_session::{kept_for, lemma_counted_from, named_run},
        items::record_kind,
        kept_before::{keeps_at, lemma_kept_same},
        lemma_named_lines, lemma_batched_requests_lines, batched_requests_in_step_graph,
        batched_requests_of_kind,
        staged::ends_staged,
        value_at, is_value_record,
    },
    opened_plans::params_opened,
    path::{calls::given::lemma_build_checked, groups::lemma_state},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::leaf_ground;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    record_group::{in_ranges, judged_for},
    record_params::rows_counted,
    record_picks::output_count_before,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links, schema_links, input_edge, keys::value_links, lemma_chain_first,
    lemma_step_graph_links, lemma_input_edge, value_stage, Lineage,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{links_ok, load_edge_apart, weights_loaded};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::run_extends;
use coral_spec::model::graph::{EdgeId, StageId, StepId};
use coral_spec::execution::memory::ParamId;
use vstd::prelude::*;

verus! {

/// The new step is the whole chain of the record's one batch entry, because it reads the load step
/// alone. It is of the stage of the value's kind.
proof fn lemma_value_chain<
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
        batched_requests_in_step_graph(
            t.new.handle.steps().step_graph(),
            t.new.handle.steps().schema(),
            s.kind(),
        ) && ends_staged(t.new.handle.steps().step_graph(), t.new.links(), s.kind()),
{
    let (a, b, l, d) = (
        t.old.handle.steps(),
        t.new.handle.steps(),
        t.old.links(),
        t.old.path.startup().served().d(),
    );
    let (n, g, bt) = (StepId(a.step_graph().steps.len()), a.schema(), s.batch);
    lemma_value_sent(t, s);
    assert(schema_links(g) == step_graph_links(l) && leaf_ground(d, l)) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    assert(load_edge_apart(l)) by {
        reveal(leaf_ground);
        reveal(links_ok);
        reveal(weights_loaded);
    }
    assert(values_judged(t.old, s) && b.value_linked(a, s.value, s.unit)) by {
        reveal(values_out);
    }
    Lineage::lemma_value_linked(b, a, s.value, s.unit);
    lemma_step_graph_links(l);
    assert(g.links() == value_links(l) && EdgeId(g.load_edge as nat) == l.load_edge && EdgeId(
        g.edges@[g.input as int].id as nat,
    ) == l.input_edge) by {
        reveal(schema_links);
    }
    assert(t.old.handle.inv()) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    t.old.handle.lemma_schema();
    lemma_input_edge(g);
    let k = s.value.kind as int;
    assert(bt.den().len() == 1 && bt.den()[0].chain == seq![n] && bt.requests@.len() == 1 && 0 <= k
        < l.aux_input_kinds.len()) by {
        reveal(values_judged);
        reveal(row_of_value);
        reveal(is_value_record);
        bt.lemma_batch();
    }
    assert(value_links(l)[k].stage == l.aux_input_kinds[k].stage);
    assert(g.links().len() == g.values@.len() && value_links(l).len() == l.aux_input_kinds.len());
    assert(g.links()[k] == g.values@[k].link());
    assert(g.links()[k].stage == StageId(g.values@[k].stage as nat));
    let e = input_edge(g)->Some_0;
    assert(b.step_graph().steps[n.0 as int].parents == IMap::empty().insert(
        EdgeId(g.load_edge as nat),
        StepId(0),
    ));
    lemma_chain_first(b.step_graph(), n, e);
    assert(Seq::<StepId>::empty().push(n) =~= seq![n]);
    lemma_batched_requests_lines(b.step_graph(), b.schema(), s.kind());
    assert(value_stage(l, l.aux_input_kinds[k].stage));
    reveal(ends_staged);
}

/// The arguments under which the block was judged count one batch entry and no output, and name the
/// unit that the value goes to.
proof fn lemma_value_counts<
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
            let h = t.old.session();
            &&& s.plan < h.opened.0.spec_plans().len() && record_kind(s.kind())
                == h.opened.0.spec_plans()[s.plan as int].spec_plan_invocation_kind()
            &&& counted(
                (named_run(h).param_names)(s.plan as nat),
                ints_den(s.c.record().made().params),
                s.kind(),
            )
        }),
{
    let (h, p, d, bt) = (
        t.old.session(),
        t.old.path.view(),
        t.old.path.startup().served().d(),
        s.batch,
    );
    let ints = ints_den(s.c.record().made().params);
    lemma_value_sent(t, s);
    lemma_state(p, d);
    assert(values_judged(t.old, s)) by {
        reveal(values_out);
    }
    reveal(values_judged);
    lemma_build_checked((p, p), (s.tables.0, s.tables.0), s.g, s.c);
    lemma_plan_known::<B, K>(p.opened.0, p.opened.1, p.host.0, s.plan as int);
    assert(counted(s.g.params.names, ints, s.kind()) && !ints.contains_key(
        ParamId(u64::MAX as nat),
    )) by {
        reveal(judged_for);
        reveal(rows_counted);
        reveal(in_ranges);
        reveal(row_of_value);
        reveal(is_value_record);
        assert(vstd::slice::spec_slice_len(s.g.ranges) == s.g.ranges@.len());
        reveal_with_fuel(output_count_before, 2);
        assert(output_count_before(bt, 1) == 0);
        assert(value_at(bt).1 as u32 == s.g.buffer_part);
    }
    reveal(params_opened);
    lemma_counted_from(h, s.plan as nat, s.g.params.names, ints, s.kind());
}

/// The new record is named as its batch is.
proof fn lemma_value_named<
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
        t.turned(),
        values_out(t, s),
        values_listed(t),
    ensures
        named_at(t.new.session(), t.w2.r, t.old.path.view().lists.2.len() as int),
{
    let (h, q, bt, kind) = (
        t.new.session(),
        t.old.path.view().lists.2.len() as int,
        s.batch,
        s.kind(),
    );
    let (sub, b) = (h.lists.2[q], t.new.handle.steps());
    lemma_value_sent(t, s);
    lemma_value_chain(t, s);
    lemma_value_counts(t, s);
    assert(t.w2.r.step_graph == b.step_graph()) by {
        reveal(ExecutionState::is_run);
        assert(b.step_graph().steps.take(b.step_graph().steps.len() as int)
            =~= b.step_graph().steps);
    }
    assert(sub == h.lists.2.last() && h.kinds[q] == kind);
    let n = StepId(t.old.handle.steps().step_graph().steps.len());
    assert(bt.wf() && is_value_record(bt) && sub.names == batched_requests_of_kind(kind).names(
        StepId(0),
    ) && batched_requests_of_kind(kind).steps() == seq![n]) by {
        reveal(values_out);
        reveal(values_judged);
        reveal(row_of_value);
        bt.lemma_batch();
    }
    lemma_named_lines(sub, q, kind, kept_for(h, q));
    assert((named_run(h).param_names)(sub.plan) == (named_run(t.old.session()).param_names)(
        sub.plan,
    ));
    reveal(named_at);
    reveal(coral_runtime_execution::session::names::rows_run);
}

/// **The records are named as their batches are**, the new one included.
pub(super) proof fn lemma_value_names<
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
        t.turned(),
        values_out(t, s),
        run_later(t.w, t.w2),
    ensures
        names_right(t.new.session(), t.w2, t.new.path.view().lists.2.len()),
{
    let (a, b, p0, p1) = (t.old.session(), t.new.session(), t.old.path.view(), t.new.path.view());
    let n = p0.lists.2.len() as int;
    lemma_value_sent(t, s);
    assert(t.w.r.step_graph.steps.is_prefix_of(t.w2.r.step_graph.steps)) by {
        reveal(run_later);
        reveal(run_extends);
    }
    assert(names_right(a, t.w, p0.lists.2.len())) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    lemma_names_read(a, t.w, p0.lists.2.len(), 0);
    let (wa, wb) = (
        keeps_at(a.lists.2, p0.opened.0.spec_plans()),
        keeps_at(b.lists.2, p0.opened.0.spec_plans()),
    );
    assert forall|j: int|
        #![trigger b.kinds[j]]
        #![trigger b.lists.2[j]]
        0 <= j < n implies b.kinds[j] == a.kinds[j] && b.lists.2[j] == a.lists.2[j] by {
        reveal(values_out);
        assert(a.lists.2[j] == b.lists.2.subrange(0, n)[j]);
    }
    assert forall|q: int| 0 <= q < b.lists.2.len() implies #[trigger] named_at(b, t.w2.r, q) by {
        if q < n {
            lemma_names_read(a, t.w, p0.lists.2.len(), q);
            lemma_kept_same((a.kinds, wa), (b.kinds, wb), q);
            lemma_named_kept(a, b, t.w.r, t.w2.r, q);
        } else {
            lemma_value_named(t, s);
        }
    }
    lemma_names_made(b, t.w2, p1.lists.2.len());
}

} // verus!
