//! **What the steps took in, in another run, over a call that submits nothing, and when the session
//! opens** (`lemma_requests_alike`, `lemma_quiet_run`, `lemma_quiet_requests`,
//! `lemma_open_requests` and `lemma_leaves_ground`, as `steps` states them).
//!
//! What the steps took in is read off the lineage's lines, the request table and the run's inputs,
//! and no call that submits nothing changes these. So each lemma here shows that the run is the
//! same in them, and then the lemmas of `steps_took` give the clause.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::lines::*;
use super::super::steps::open::*;
use super::super::steps::quiet::*;
use super::super::steps::run::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::run_later;
use super::super::*;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::reqs_admitted;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::delivered::lemma_same_agrees;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::fed_ingress::lemma_fed_at_input;
use coral_runtime_execution::session::leaves_given::LeafValueRules;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::{
    askers_admitted, leaf_value_rules, leaf_due, leaf_held, run_leaves, value_due, values_mean,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::load_names;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::lemma_runs_later;
use coral_runtime_execution::session::path::calls::InvocationSteps;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::lemma_load_listed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_path;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::run_half::lemma_path_holds;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::{
    first_lines, has_first, lemma_table_stays, says_same, table_whole,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{
    inputs_below, lemma_moved, lemma_none_ran, lemma_settled, reqs_aux_inputs_keyed, rows_right,
    settled, steps_ground, steps_right, values_meant,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    linked_steps::lemma_row_stage, plain_lines::lemma_load_plain, requests::map::values_held,
};
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    first_out_ok, schema_links, last_ok, line, step_owners_ok, record_below, reqs_later,
    steps_asked,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{records_extend, run_extends, same_inputs};
use coral_spec::serving::request::ReqId;
use coral_spec::model::graph::{StageId, StepId};
#[cfg(verus_keep_ghost)]
use super::super::steps::propose::*;
#[cfg(verus_keep_ghost)]
use super::passed::lemma_passed;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Two runs that took in the same
/// The two runs have the same deployment, meaning, request table and steps, and the steps took in
/// the same.
spec fn same_took(a: Served, b: Served) -> bool {
    &&& b.d == a.d && b.sem == a.sem && b.m == a.m
    &&& b.r.step_graph == a.r.step_graph && b.r.ingress == a.r.ingress && b.r.engine_fed
        == a.r.engine_fed
}

/// A run that has the records and the first outputs of `a`, and took in the same, goes on from `a`.
proof fn lemma_goes_on(a: Served, b: Served)
    requires
        same_took(a, b),
        a.r.weights == b.r.weights && a.r.emitted.is_prefix_of(b.r.emitted),
        records_extend(a.r.invocations, b.r.invocations),
    ensures
        run_later(a, b),
        run_extends(a.r, b.r) && requests_kept(a.m, b.m),
{
    reveal(run_extends);
    reveal(same_inputs);
    reveal(requests_kept);
    reveal(run_later);
    assert(a.r.step_graph.steps =~= b.r.step_graph.steps.subrange(
        0,
        a.r.step_graph.steps.len() as int,
    ));
}

/// `steps_right` reads the deployment, the meaning, the table, the steps and what they took in, and
/// nothing else of a run.
proof fn lemma_right_alike(s: Lineage, a: Served, b: Served, l: LinksV, v: LeafValueRules)
    requires
        same_took(a, b),
        steps_right(s, a, l, v),
    ensures
        steps_right(s, b, l, v),
{
    reveal(steps_right);
    let (t, n) = (s.requests(), a.r.step_graph.steps.len());
    assert(says_same(t, t, n)) by {
        reveal(says_same);
    }
    lemma_table_stays(a, b, l, t, t);
    assert(rows_right(b, l, t)) by {
        reveal(rows_right);
        let x = record_below(t, n);
        lemma_fed_at_input(a.r, l, x);
        lemma_fed_at_input(b.r, l, x);
        lemma_same_agrees(a, b.r, l, x);
    }
    let tn = first_lines(t, n);
    assert(run_leaves(b, l, v, tn)) by {
        reveal(run_leaves);
        assert forall|id: ValueId| #[trigger] leaf_due(b, l, id) implies leaf_held(
            b,
            l,
            v,
            tn,
            id,
        ) by {
            assert(leaf_due(a, l, id));
            assert(leaf_held(a, l, v, tn, id));
        }
        assert forall|id: ValueId| #[trigger] b.r.ingress.contains_key(id) implies id.node
            == l.input_node || leaf_due(b, l, id) || value_due(l, tn, id) by {
            assert(a.r.ingress.contains_key(id));
            assert(id.node == l.input_node || leaf_due(a, l, id) || value_due(l, tn, id));
        }
    }
    assert(values_held(b, l, record_below(t, n))) by {
        reveal(values_held);
    }
}

/// `requests_right` holds of another run too (`lemma_moved` has the first of its three facts).
pub(in crate::execution_state) proof fn lemma_requests_alike<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
>(h: EngineHandle<L::Ops, R>, a: Served, b: Served, rule: R)
    requires
        h.inv() && h.rule() == rule,
        alike(a, b),
        requests_right(h.steps(), a, rule),
    ensures
        requests_right(h.steps(), b, rule),
{
    let (s, l) = (h.steps(), R::links(rule.words()));
    h.lemma_steps();
    s.lemma_lines();
    reveal(alike);
    reveal(requests_right);
    lemma_right_alike(s, a, b, l, leaf_value_rules::<L::Ops, R>(rule));
    assert(inputs_below(b.r)) by {
        reveal(inputs_below);
    }
    assert(table_whole(b, l, s.requests())) by {
        reveal(table_whole);
    }
}

// ---------------------------------------------------------------- A call that submits nothing
/// The run has the same steps and records, and its first outputs are the ones that were written
/// down before.
pub(in crate::execution_state) proof fn lemma_quiet_run<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.turned(),
        quiet_beside(t),
        t.old.reads.emitted().is_prefix_of(t.new.reads.emitted()),
    ensures
        same_steps_run(t.w, t.w2),
        run_later(t.w, t.w2),
{
    let (old, new, w, w2) = (t.old, t.new, t.w, t.w2);
    let (p0, p1) = (old.path.view(), new.path.view());
    reveal(quiet_beside);
    assert(old.run_holds(w));
    assert(path_holds(p0, w.d, w.r)) by {
        reveal(ExecutionState::run_holds);
    }
    assert(new.ran() == old.ran());
    assert(is_run_of_path(p1, w2.d, w2.r) && same_took(w, w2) && w.d
        == new.path.startup().served().d() && w.r.weights == w2.r.weights && w.r.emitted
        == old.reads.emitted() && w2.r.emitted == new.reads.emitted()) by {
        reveal(ExecutionState::is_run);
    }
    lemma_path(p0, w.d, w.r);
    lemma_path_holds(p1, w2.d, w2.r);
    lemma_path(p1, w2.d, w2.r);
    lemma_records_are(p0.lists.2, w.r);
    lemma_records_are(p1.lists.2, w2.r);
    lemma_runs_later(p0, p1, w.d, w.r, w2.r);
    lemma_goes_on(w, w2);
    reveal(same_steps_run);
}

/// **A request that was registered in the call has no first output step yet**: its last input step
/// would be a client's step of a request that was not registered, and there is no such step.
proof fn lemma_no_new_first(s: Lineage, s2: Lineage, w: Served, w2: Served, l: LinksV)
    requires
        s.inv() && s2.inv(),
        s2.schema() == s.schema() && s2.step_graph() == s.step_graph() && s2.requests().steps
            == s.requests().steps,
        forall|q: ReqId| #[trigger]
            s.requests().reqs.contains_key(q) ==> s2.requests().reqs[q] == s.requests().reqs[q],
        w2.m == w.m && w2.r.step_graph == w.r.step_graph,
        table_whole(w, l, s.requests()),
    ensures
        table_whole(w2, l, s2.requests()),
{
    let (t, t2, d, n) = (s.requests(), s2.requests(), w.r.step_graph, w.r.step_graph.steps.len());
    let (x, x2) = (record_below(t, n), record_below(t2, n));
    s.lemma_steps_asked();
    s2.lemma_lines();
    reveal(table_whole);
    assert forall|q: ReqId|
        t2.reqs.contains_key(q) && #[trigger] has_first(x2, d, l, q) implies w2.m.contains_key(
        q,
    ) by {
        if t.reqs.contains_key(q) {
            assert(x2.reqs[q] == x.reqs[q]);
            assert(x2.steps == x.steps);
            let last = x.reqs[q].last->0;
            let f = choose|f: StepId| #[trigger] first_out_ok(x2, d, l, q, last, f);
            assert(first_out_ok(x, d, l, q, last, f));
            assert(has_first(x, d, l, q));
        } else {
            let last = t2.reqs[q].last->0;
            assert(last_ok(t2, q)) by {
                reveal(step_owners_ok);
            }
            assert(line(t2.steps, last).client_of(q));
            assert(s2.step_graph().steps[last.0 as int].stage != StageId(
                s.schema().load_stage as nat,
            )) by {
                lemma_row_stage(s2, last);
                reveal(schema_links);
            }
            assert(t.reqs.contains_key(line(t.steps, last).req->0)) by {
                reveal(steps_asked);
            }
            assert(false);
        }
    }
}

/// What each step took in is the same, since the lineage's lines stay (`lemma_moved`).
pub(in crate::execution_state) proof fn lemma_quiet_requests<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.turned(),
        quiet_beside(t),
        same_steps_run(t.w, t.w2),
        run_later(t.w, t.w2),
    ensures
        requests_right(t.new.handle.steps(), t.w2, t.new.path.startup().step_rule()),
{
    let (old, new, w, w2) = (t.old, t.new, t.w, t.w2);
    let (s, s2, l, rule) = (
        old.handle.steps(),
        new.handle.steps(),
        old.links(),
        old.path.startup().step_rule(),
    );
    let n = w.r.step_graph.steps.len();
    reveal(quiet_beside);
    reveal(same_steps_run);
    assert(old.run_holds(w));
    assert(requests_right(s, w, rule)) by {
        reveal(ExecutionState::run_holds);
    }
    assert(old.handle.inv() && steps_ground(s.schema(), w.d, l)) by {
        lemma_ground_of(old, w);
    }
    old.handle.lemma_steps();
    new.handle.lemma_steps();
    s.lemma_lines();
    reveal(requests_right);
    assert(s.step_graph().steps.is_prefix_of(s2.step_graph().steps));
    assert(s.requests().steps.is_prefix_of(s2.requests().steps));
    lemma_moved(s, s2, w, w2, l, leaf_value_rules::<L::Ops, R>(rule));
    lemma_no_new_first(s, s2, w, w2, l);
    assert(inputs_below(w2.r)) by {
        reveal(inputs_below);
    }
}

// ---------------------------------------------------------------- The open
/// The load step takes in no token, and there is no request (`lemma_none_ran`, then `lemma_settled`
/// for the load's step).
pub(in crate::execution_state) proof fn lemma_open_requests<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, o: OpenedWith<B, K>, w: Served)
    requires
        opened(s, o),
        s.is_run(w),
    ensures
        requests_right(s.handle.steps(), w, s.path.startup().step_rule()),
{
    let (x, none, l, rule) = (s.handle.steps(), o.none, s.links(), s.path.startup().step_rule());
    let (v, t) = (leaf_value_rules::<L::Ops, R>(rule), x.requests());
    reveal(opened);
    // One step ran, the load's.
    lemma_load_listed(
        o.path,
        o.tables,
        InvocationSteps { steps: seq![StepId(0)], names: load_names() },
    );
    assert(s.ran() == 1) by {
        reveal_with_fuel(steps_ran, 2);
    }
    s.handle.lemma_steps();
    x.lemma_lines();
    assert(settled(x, none, w, l, v, 1)) by {
        reveal(ExecutionState::is_run);
        reveal(settled);
        assert(w.r.step_graph.steps =~= x.step_graph().steps);
        assert(w.r.step_graph == x.step_graph());
    }
    assert(steps_ground(x.schema(), none.d, l)) by {
        reveal(steps_ground);
    }
    assert(values_mean(l, v, t, none.sem.codecs)) by {
        reveal(values_mean);
    }
    assert(inputs_below(none.r)) by {
        reveal(inputs_below);
    }
    // The empty run groups its steps on the engine's edge, which is the rule's.
    x.lemma_group_edge(l);
    lemma_none_ran(x, none, l, v);
    assert(values_meant(x, none, l, 1)) by {
        lemma_load_plain(x);
        reveal(values_meant);
        assert forall|s: StepId| 0 <= s.0 < 1 implies (#[trigger] line(
            t.steps,
            s,
        )).value is None by {
            assert(s == StepId(0));
        }
    }
    lemma_settled(x, none, w, l, v, 1);
    reveal(requests_right);
}

// ---------------------------------------------------------------- What the claim's lemma asks
/// The lineage's invariant, and that its graph and the rule's links are verified startup's.
pub(in crate::execution_state) proof fn lemma_ground_of<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served)
    requires
        s.state_holds(),
        s.is_run(w),
    ensures
        s.handle.inv() && s.handle.rule() == s.path.startup().step_rule(),
        steps_ground(s.handle.steps().schema(), w.d, s.links()),
{
    reveal(ExecutionState::state_holds);
    reveal(engine_right);
    reveal(steps_ground);
    assert(w.d == s.path.startup().served().d()) by {
        reveal(ExecutionState::is_run);
    }
}

/// **What `steps_took::lemma_steps_serve` asks**: the graph is the rule's, and every registered
/// request is one that the rule admits, since the emitter admitted it (`requests_admitted`).
pub(in crate::execution_state) proof fn lemma_leaves_ground<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        read_at(s, w, k),
        startup_facts(s, ck),
    ensures
        s.handle.steps().inv(),
        steps_ground(s.handle.steps().schema(), w.d, s.links()),
        askers_admitted::<L::Ops, R>(s.path.startup().step_rule(), s.handle.steps().requests())
            && reqs_aux_inputs_keyed(s.links(), s.handle.steps().requests()),
{
    let (d, h, rule) = (s.delivery, s.handle, s.path.startup().step_rule());
    lemma_ground_of(s, w);
    h.lemma_steps();
    assert(s.run_holds(w));
    assert(delivery_right(d, h, s.stitched(w))) by {
        reveal(ExecutionState::run_holds);
    }
    assert(requests_admitted(d.emitter(), h, s.later())) by {
        reveal(ExecutionState::state_holds);
    }
    assert(d.emitter().inv(&rule)) by {
        reveal(delivery_right);
        d.lemma_emit::<L::Ops, R>(&h.outputs(), &h.rule(), h.steps().schema(), s.stitched(w));
    }
    lemma_registered_admitted::<L::Ops, R, W>(d.emitter(), h, s.later(), rule);
    reveal(requests_admitted);
}

// ---------------------------------------------------------------- A pass
/// **What each step took in is as it was**: the pass runs none, and the lineage, the table and the
/// values are the old ones.
pub(in crate::execution_state) proof fn lemma_passed_requests<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.turned(),
        passed_out(t, s),
        run_later(t.w, t.w2),
    ensures
        requests_right(t.new.handle.steps(), t.w2, t.new.path.startup().step_rule()),
{
    let (old, new, w, w2) = (t.old, t.new, t.w, t.w2);
    let (st, l, rule) = (old.handle.steps(), old.links(), old.path.startup().step_rule());
    let n = w.r.step_graph.steps.len();
    lemma_passed(t, s);
    assert(old.run_holds(w));
    assert(requests_right(st, w, rule)) by {
        reveal(ExecutionState::run_holds);
    }
    assert(old.handle.inv() && steps_ground(st.schema(), w.d, l)) by {
        lemma_ground_of(old, w);
    }
    assert(w2.d == w.d && w2.sem == w.sem && w2.m == w.m && w2.r.step_graph == w.r.step_graph
        && w2.r.ingress == w.r.ingress && w2.r.engine_fed == w.r.engine_fed) by {
        reveal(passed_out);
        reveal(ExecutionState::is_run);
    }
    old.handle.lemma_steps();
    st.lemma_lines();
    reveal(requests_right);
    assert(st.step_graph().steps.is_prefix_of(st.step_graph().steps)
        && st.requests().steps.is_prefix_of(st.requests().steps));
    assert(reqs_later(st.requests(), st.requests())) by {
        reveal(reqs_later);
    }
    lemma_moved(st, st, w, w2, l, leaf_value_rules::<L::Ops, R>(rule));
    lemma_no_new_first(st, st, w, w2, l);
    assert(inputs_below(w2.r)) by {
        reveal(inputs_below);
    }
}

} // verus!
