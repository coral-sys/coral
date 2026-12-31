//! **What each step took in, after a record that computes a value** (`lemma_values_requests`). The
//! older steps took in what they did before. The new one, which belongs to no request, took in the
//! bytes that its number names.
//!
//! The proof goes as after a submission (`submit::lemma_submit_requests`): first the lineage with
//! the new step, which the run does not have (`lemma_moved`), and then the steps that the list runs
//! after the call (`lemma_settled`). The new step holds a value with a meaning (`values_meant`):
//! the call judged it, and the graph has no padding stage.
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
use super::super::proved::value_sent::lemma_value_sent;
use super::super::*;
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::submit::{run_later, took_in_right};
#[cfg(verus_keep_ghost)]
use super::value_grew_proof::lemma_value_more;
use super::value::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::admission::reqs_admitted,
    leaves_given::{
        askers_admitted, leaf_value_rules, leaf_ground, lemma_values_mean, values_mean,
    },
    path::calls::given::lemma_runs_later,
    request_table::table_whole,
    steps_took::{
        inputs_below, lemma_moved, lemma_settled, settled, steps_ground, steps_right, values_meant,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{step_graph_links, schema_links, line, Lineage};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{requests_kept, run_extends, same_inputs};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::lemma_derive_fields;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::is_pad;
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// What the lemmas of `steps_took` ask of the two lineages, of the rule and of the run before.
#[verifier::opaque]
spec fn value_ground<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    let (a, b, l, v) = (
        t.old.handle.steps(),
        t.new.handle.steps(),
        t.links(),
        leaf_value_rules::<L::Ops, R>(t.old.handle.rule()),
    );
    &&& t.new.links() == l && t.new.path.startup().step_rule() == t.old.handle.rule() && a.inv()
        && b.inv()
    &&& steps_ground(a.schema(), t.w.d, l) && steps_ground(b.schema(), t.w.d, l)
        && b.schema().input_form.codec is Int && values_mean(l, v, b.requests(), t.w.sem.codecs)
    &&& requests_right(a, t.w, t.old.handle.rule()) && t.w.r.step_graph.steps.len()
        == a.step_graph().steps.len() && t.w.d.reference_graph.padding.pad is None
    &&& t.w.sem.codecs == t.old.path.startup().served().pe().codecs
}

/// The two lineages, the rule and the run before satisfy `value_ground`.
proof fn lemma_value_ground<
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
        value_ground(t),
{
    let (h, a, b, l) = (t.old.handle, t.old.handle.steps(), t.new.handle.steps(), t.links());
    let (rule, d, e) = (h.rule(), t.old.path.startup().served().d(), t.old.delivery.emitter());
    lemma_value_sent(t, s);
    assert(b.value_linked(a, s.value, s.unit)) by {
        reveal(values_out);
    }
    Lineage::lemma_value_linked(b, a, s.value, s.unit);
    assert(rule == t.old.path.startup().step_rule() && schema_links(a.schema()) == step_graph_links(
        l,
    ) && a.schema().input_form.codec is Int && leaf_ground(d, l)
        && d.reference_graph.padding.pad is None && requests_admitted(e, h, t.old.later())) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
    }
    assert(t.w.d == d && t.w.r.step_graph.steps.len() == a.step_graph().steps.len()
        && t.w.sem.codecs == t.old.path.startup().served().pe().codecs) by {
        reveal(ExecutionState::is_run);
    }
    assert(steps_ground(a.schema(), t.w.d, l) && steps_ground(b.schema(), t.w.d, l)) by {
        reveal(steps_ground);
    }
    assert(t.old.run_holds(t.w));
    assert(requests_right(a, t.w, rule) && e.inv(&rule)) by {
        reveal(ExecutionState::run_holds);
        reveal(delivery_right);
        t.old.delivery.lemma_emit::<L::Ops, R>(
            &h.outputs(),
            &rule,
            a.schema(),
            t.old.stitched(t.w),
        );
    }
    // The rule admits what each registered request asked for, because the emitter admitted it. The
    // new step registers none.
    assert(askers_admitted::<L::Ops, R>(rule, b.requests())) by {
        lemma_registered_admitted::<L::Ops, R, W>(e, h, t.old.later(), rule);
        reveal(askers_admitted);
    }
    lemma_values_mean::<L::Ops, R>(rule, b.requests(), t.w.sem.codecs);
    reveal(value_ground);
}

/// The run of the state after the record has the steps that the list runs, and the table and the
/// values that the session noted.
proof fn lemma_value_settled<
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
    ensures
        settled(
            t.new.handle.steps(),
            t.w,
            t.w2,
            t.links(),
            leaf_value_rules::<L::Ops, R>(t.old.handle.rule()),
            t.new.ran(),
        ),
{
    lemma_value_sent(t, s);
    reveal(values_out);
    reveal(ExecutionState::is_run);
    reveal(settled);
}

/// The new step's value has a meaning, and the step is no padding.
proof fn lemma_value_meant<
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
        value_ground(t),
    ensures
        values_meant(t.new.handle.steps(), t.w, t.links(), t.new.ran()),
{
    let (a, b, n0) = (
        t.old.handle.steps(),
        t.new.handle.steps(),
        t.old.handle.steps().step_graph().steps.len(),
    );
    lemma_value_sent(t, s);
    reveal(values_out);
    reveal(values_judged);
    reveal(value_ground);
    Lineage::lemma_value_linked(b, a, s.value, s.unit);
    a.lemma_lines();
    assert(line(b.requests().steps, StepId(n0)) == a.value_line(s.value));
    lemma_derive_fields(t.w.d.reference_graph, t.w.d.cert);
    assert(!is_pad(optimized_graph(t.w.d), b.step_graph(), StepId(n0)));
    reveal(values_meant);
}

/// **The run goes on**: the older records and steps stay, and what they took in.
proof fn lemma_value_run<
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
        same_inputs(t.w.r, t.w2.r) && requests_kept(t.w.m, t.w2.m),
    ensures
        run_later(t.w, t.w2),
{
    lemma_value_sent(t, s);
    lemma_value_more(t, s);
    let (a, b, w, w2) = (
        t.old.handle.steps().step_graph().steps,
        t.new.handle.steps().step_graph().steps,
        t.w,
        t.w2,
    );
    assert(t.new.handle.steps().value_linked(t.old.handle.steps(), s.value, s.unit)) by {
        reveal(values_out);
    }
    Lineage::lemma_value_linked(t.new.handle.steps(), t.old.handle.steps(), s.value, s.unit);
    reveal(ExecutionState::is_run);
    lemma_runs_later(t.old.path.view(), t.new.path.view(), w.d, w.r, w2.r);
    assert(w2.r.emitted == w.r.emitted) by {
        reveal(values_out);
    }
    assert(run_extends(w.r, w2.r)) by {
        reveal(run_extends);
        assert(w.r.step_graph.steps =~= w2.r.step_graph.steps.subrange(
            0,
            w.r.step_graph.steps.len() as int,
        ));
        assert(w.r.emitted =~= w2.r.emitted.subrange(0, w.r.emitted.len() as int));
    }
    reveal(run_later);
}

/// `lemma_values_requests`.
pub(super) proof fn lemma_value_took_in<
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
    ensures
        took_in_right(t) && run_later(t.w, t.w2) && requests_right(
            t.new.handle.steps(),
            t.w2,
            t.new.path.startup().step_rule(),
        ),
{
    let (a, b, l, v) = (
        t.old.handle.steps(),
        t.new.handle.steps(),
        t.links(),
        leaf_value_rules::<L::Ops, R>(t.old.handle.rule()),
    );
    lemma_value_ground(t, s);
    lemma_value_settled(t, s);
    lemma_value_meant(t, s);
    lemma_value_sent(t, s);
    lemma_value_more(t, s);
    assert(steps_right(a, t.w, l, v) && inputs_below(t.w.r)) by {
        reveal(value_ground);
        reveal(requests_right);
    }
    assert(t.w2.r.step_graph.steps.len() == t.new.ran()) by {
        reveal(ExecutionState::is_run);
    }
    reveal(value_ground);
    lemma_moved(a, b, t.w, t.w, l, v);
    lemma_settled(b, t.w, t.w2, l, v, t.new.ran());
    lemma_value_run(t, s);
    reveal(requests_right);
}

} // verus!
