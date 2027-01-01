//! **The stitched run of a session, over a call that adds steps**: a submission, or a record that
//! computes a value. The stitched run grows as the run does (`lemma_stitched_grows`), and each
//! later run stays right. What its steps took in at the places of delivered tokens is read off the
//! lineage, which states it of every step of the run (`lemma_place_in_list`), whichever call made
//! the step.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::preempt::{may_resume, runs_right, delivered_matches_outputs};
use super::super::preempt::Runs;
use super::super::clauses::*;
use super::super::steps::run::*;
use super::super::steps::submit::*;
use super::super::steps::value::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::requests_sent::lemma_submit_new_first;
#[cfg(verus_keep_ghost)]
use super::stitched::{lemma_runs_placed, lemma_delivered_kept};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::reqs_admitted;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::leaf_ground;
use coral_runtime_execution::session::control::OpList;
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::{
    lemma_first_seen, lemma_old_owner, lemma_own_line, lemma_table_drawn, lemma_table_placed,
    table_right,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{rows_right, steps_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links, schema_links, lemma_agrees_at, line, plain_lines::lemma_no_value_read,
    record_below, lemma_linked_in_turn, linked_in_turn, reqs_later, reqs_same,
    run_matches_log_inputs,
};
use coral_runtime_session_tables::lineage::{Lineage, LineageLog};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{keeps_values, links_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::{
    preemption::kept_noted,
    request_inputs::{by_original_request, lemma_by_runs},
    grows::lemma_stitched_grows,
    is_later,
    stitch::lemma_stitched_none,
    keeps_first, later_at, later_of, later_right, steps_placed, stitched, took_delivered,
};
use coral_runtime_plugin::plugin::request_map::resumption::ResumedRuns;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::lemma_chain_extends;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{requests_kept, run_extends};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::same_text;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::aux_input_edge;
use coral_spec::model::graph::{EdgeId, OperatorGraph, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::parent;
use coral_spec::serving::links::LinksV;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    feed_parent, input_chain, input_tokens, input_value, keeps_parents, takes_input_token,
};
use vstd::prelude::*;

verus! {

/// What the lemmas here read of a run `w` of the lineage `s`: the lineage is right, the run has its
/// first steps, and each took in what its line says.
pub(super) open spec fn delivered_ground(
    s: Lineage,
    g: OperatorGraph,
    w: Served,
    l: LinksV,
) -> bool {
    &&& s.inv() && schema_links(s.schema()) == step_graph_links(l) && links_ok(g, l) && l.fed
        && l.input_first
    &&& w.r.step_graph.steps.is_prefix_of(s.step_graph().steps) && steps_placed(w)
    &&& table_right(w, l, s.requests()) && rows_right(w, l, s.requests())
}

/// **A step of a later run at the place of a delivered token took in that token from the host**, so
/// it is the output that its client had there.
proof fn lemma_took_delivered(
    s: Lineage,
    g: OperatorGraph,
    w: Served,
    l: LinksV,
    a: ResumedRuns,
    q: ReqId,
    k: int,
)
    requires
        delivered_ground(s, g, w, l),
        delivered_matches_outputs(a, s.requests(), w.sem.codecs),
        0 <= k < later_of(a, q).len() && w.m.contains_key(q),
        later_of(a, q)[k].first_at() + 1 == input_tokens(w.m[q].input).len(),
        w.m.contains_key(later_of(a, q)[k].run) ==> w.m[later_of(a, q)[k].run].input
            == w.m[q].input,
    ensures
        took_delivered(w, l, later_of(a, q)[k]),
{
    let (x, t, d) = (later_of(a, q)[k], s.requests(), w.r.step_graph);
    s.lemma_lines();
    reveal(took_delivered);
    assert forall|e: StepId| #[trigger]
        w.m[x.run].own.contains(e) && w.m.contains_key(x.run) && x.first_at() < input_chain(
            w.r,
            l,
            e,
        ).len() - 1 <= x.before.len() implies ({
        let (i, id) = (input_chain(w.r, l, e).len() - 1 - x.first_at(), input_value(l, e));
        &&& w.r.step_graph.steps[e.0 as int].stage == l.stage && feed_parent(
            w.r.step_graph,
            l,
            e,
        ) is None
        &&& w.r.engine_fed.contains(id) && w.r.ingress.contains_key(id) && x.outs[i - 1].meaning(
            w.sem.codecs,
        ) == Some(w.r.ingress[id])
    }) by {
        lemma_own_line(w, l, t, x.run, e);
        lemma_chain_extends(d, s.step_graph(), l.input_edge, e);
        Lineage::lemma_place_in_list(s, l, e);
        s.lemma_rows_counted(x.run);
        assert(s.step_graph().steps[e.0 as int] == d.steps[e.0 as int]);
        let i = input_chain(w.r, l, e).len() - 1 - x.first_at();
        assert(t.reqs[x.run].delivered.len() == x.outs.len() && x.outs[i - 1].meaning(w.sem.codecs)
            == t.reqs[x.run].delivered[i - 1].meaning(w.sem.codecs)) by {
            reveal(delivered_matches_outputs);
        }
        let tn = record_below(t, d.steps.len());
        assert(line(tn.steps, e) == line(t.steps, e));
        assert(run_matches_log_inputs(w.r, l, w.sem.codecs, tn)) by {
            reveal(rows_right);
        }
        lemma_agrees_at(w.r, l, w.sem.codecs, tn, e);
    }
}

/// **Each step of a later run after its first output step has the parents of that step on the edges
/// that the rule keeps**: none, since no step that gives an output or takes in a delivered token
/// has a parent there.
proof fn lemma_keeps_first(
    s: Lineage,
    g: OperatorGraph,
    w: Served,
    l: LinksV,
    a: ResumedRuns,
    q: ReqId,
    k: int,
)
    requires
        delivered_ground(s, g, w, l),
        0 <= k < later_of(a, q).len() && w.m.contains_key(q),
        later_of(a, q)[k].first_at() + 1 == input_tokens(w.m[q].input).len(),
        w.m.contains_key(later_of(a, q)[k].run) ==> w.m[later_of(a, q)[k].run].input
            == w.m[q].input,
    ensures
        keeps_first(w, l, later_of(a, q)[k]),
{
    let (x, t, d) = (later_of(a, q)[k], s.requests(), w.r.step_graph);
    s.lemma_lines();
    reveal(keeps_first);
    assert(keeps_values(l)) by {
        reveal(links_ok);
    }
    assert forall|e: StepId| #[trigger]
        w.m[x.run].own.contains(e) && w.m.contains_key(x.run) && x.first_at() < input_chain(
            w.r,
            l,
            e,
        ).len() - 1 implies keeps_parents(
        w.r.step_graph,
        e,
        StepId(w.m[x.run].first_out),
        l.kept,
    ) by {
        let f = StepId(w.m[x.run].first_out);
        assert(w.m[x.run].own.contains(f)) by {
            reveal(steps_placed);
        }
        lemma_own_line(w, l, t, x.run, e);
        lemma_own_line(w, l, t, x.run, f);
        lemma_chain_extends(d, s.step_graph(), l.input_edge, e);
        Lineage::lemma_place_in_list(s, l, e);
        s.lemma_rows_counted(x.run);
        lemma_no_value_read(s, l, e);
        lemma_no_value_read(s, l, f);
        assert(s.step_graph().steps[e.0 as int] == d.steps[e.0 as int]
            && s.step_graph().steps[f.0 as int] == d.steps[f.0 as int]);
        reveal(keeps_parents);
        reveal(keeps_values);
        assert forall|j: int| 0 <= j < l.kept.len() implies parent(d, e, #[trigger] l.kept[j])
            == parent(d, f, l.kept[j]) by {
            assert(aux_input_edge(l, l.kept[j]));
            let i = choose|i: int|
                0 <= i < l.aux_input_kinds.len() && (#[trigger] l.aux_input_kinds[i]).edge
                    == l.kept[j];
            assert(parent(s.step_graph(), e, l.aux_input_kinds[i].edge) is None && parent(
                s.step_graph(),
                f,
                l.aux_input_kinds[i].edge,
            ) is None);
        }
    }
}

/// Each later run that is registered asked for what its client asked, with the same seed.
#[verifier::opaque]
pub(super) open spec fn later_texts(a: ResumedRuns, t: LineageLog) -> bool {
    forall|q: ReqId, k: int|
        0 <= k < later_of(a, q).len() ==> {
            let p = (#[trigger] later_of(a, q)[k]).run;
            t.reqs.contains_key(p) && t.reqs.contains_key(q) ==> t.reqs[p].input == t.reqs[q].input
                && t.reqs[p].resolved_seed == t.reqs[q].resolved_seed
        }
}

/// **The stitched run goes on with the run, and each later run stays right**: `w` a run of the
/// lineage `s`, `w2` one of `s2`, which has its steps and more of them.
pub(super) proof fn lemma_grown_stitched(
    s: (Lineage, Lineage),
    g: OperatorGraph,
    w: Served,
    w2: Served,
    l: LinksV,
    a: ResumedRuns,
)
    requires
        delivered_ground(s.1, g, w2, l),
        steps_placed(w) && later_right(w, l, a) && run_later(w, w2),
        table_right(w, l, s.0.requests()) && w.r.step_graph.steps.len()
            <= s.0.requests().steps.len() && w2.r.step_graph.steps.len()
            <= s.1.requests().steps.len(),
        s.0.requests().steps.is_prefix_of(s.1.requests().steps) && reqs_later(
            s.0.requests(),
            s.1.requests(),
        ),
        delivered_matches_outputs(a, s.1.requests(), w2.sem.codecs) && later_texts(
            a,
            s.1.requests(),
        ),
        forall|q: ReqId| #[trigger]
            w2.m.contains_key(q) && !w.m.contains_key(q) ==> w.r.step_graph.steps.len()
                <= w2.m[q].first_out,
    ensures
        later_right(w2, l, a),
        run_later(stitched(w, l, a), stitched(w2, l, a)),
{
    let (t, t2) = (s.0.requests(), s.1.requests());
    assert(w2.d == w.d && w2.sem == w.sem && run_extends(w.r, w2.r) && requests_kept(w.m, w2.m))
        by {
        reveal(run_later);
    }
    assert(w.r.step_graph.steps.is_prefix_of(w2.r.step_graph.steps)) by {
        reveal(run_extends);
    }
    lemma_old_owner(w, w2, l, t, t2);
    lemma_table_drawn(w2, l, t2);
    assert forall|q: ReqId, k: int| 0 <= k < later_of(a, q).len() implies took_delivered(
        w2,
        l,
        #[trigger] later_of(a, q)[k],
    ) && keeps_first(w2, l, later_of(a, q)[k]) && (w2.m.contains_key(later_of(a, q)[k].run)
        ==> same_text(w2.m, later_of(a, q)[k].run, q)) by {
        let x = later_of(a, q)[k];
        assert(w.m.contains_key(q) && x.first_at() + 1 == input_tokens(w.m[q].input).len()) by {
            reveal(later_right);
            assert(later_at(w, l, a, q, k));
            reveal(later_at);
        }
        assert(w2.m.contains_key(q) && w2.m[q].input == w.m[q].input) by {
            reveal(requests_kept);
        }
        assert(w2.m.contains_key(x.run) ==> same_text(w2.m, x.run, q)) by {
            reveal(later_texts);
        }
        lemma_took_delivered(s.1, g, w2, l, a, q, k);
        lemma_keeps_first(s.1, g, w2, l, a, q, k);
    }
    assert forall|q: ReqId, x: StepId|
        w.m.contains_key(q) && x.0 < w.r.step_graph.steps.len() && #[trigger] w2.m[q].own.contains(
            x,
        ) implies w.m[q].own.contains(x) by {
        assert(w2.m.contains_key(q)) by {
            reveal(requests_kept);
        }
    }
    lemma_stitched_grows(w, w2, l, a);
    reveal(run_later);
}

// ---------------------------------------------------------------- Of a session
/// Each registered later run asked for what its client asked: admission fixed the one, and the
/// other was registered from it.
proof fn lemma_texts<O: OpList, R: StepRule<O>, W>(
    emit: Emitter<R::ReqState, W>,
    h: EngineHandle<O, R>,
    r: Runs,
    allowed: bool,
)
    requires
        requests_admitted(emit, h, r.later@),
        runs_right(r, h.outputs().client_by_later_run(), allowed, emit.submitted(), emit.next_id()),
    ensures
        later_texts(r.later@, h.steps().requests()),
{
    let (a, m, t) = (r.later@, emit.admitted(), h.steps().requests());
    reveal(requests_admitted);
    reveal(reqs_admitted);
    reveal(runs_right);
    lemma_by_runs(m, a);
    assert forall|q: ReqId, k: int|
        0 <= k < later_of(a, q).len() && t.reqs.contains_key((#[trigger] later_of(a, q)[k]).run)
            && t.reqs.contains_key(q) implies t.reqs[later_of(a, q)[k].run].input == t.reqs[q].input
        && t.reqs[later_of(a, q)[k].run].resolved_seed == t.reqs[q].resolved_seed by {
        assert(later_of(a, q).len() > 0);
        assert(!is_later(a, q)) by {
            reveal(is_later);
        }
        assert(by_original_request(m, a).contains_key(q) && by_original_request(m, a).contains_key(
            later_of(a, q)[k].run,
        ));
    }
    reveal(later_texts);
}

/// **After a call that adds steps and preempts no request**: the stitched run before it goes on to
/// the one after it, and each later run is right.
proof fn lemma_more_stitched<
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
        t.turned() && t.new.state_holds(),
        took_in_right(t) && run_later(t.w, t.w2),
        t.new.runs == t.old.runs && t.new.links() == t.old.links() && t.new.path.startup()
            == t.old.path.startup(),
        t.old.handle.steps().requests().steps.is_prefix_of(t.new.handle.steps().requests().steps)
            && reqs_later(t.old.handle.steps().requests(), t.new.handle.steps().requests()),
        t.links().input_first ==> forall|q: ReqId| #[trigger]
            t.w2.m.contains_key(q) && !t.w.m.contains_key(q) ==> t.w.r.step_graph.steps.len()
                <= t.w2.m[q].first_out,
    ensures
        later_right(t.w2, t.new.links(), t.new.later()),
        run_later(t.old.stitched(t.w), t.new.stitched(t.w2)),
{
    let (h0, h1, l, a, startup) = (
        t.old.handle,
        t.new.handle,
        t.new.links(),
        t.new.later(),
        t.new.path.startup(),
    );
    let e = t.new.delivery.emitter();
    assert(h1.inv() && schema_links(h1.steps().schema()) == step_graph_links(l) && leaf_ground(
        startup.served().d(),
        l,
    ) && requests_admitted(e, h1, a) && runs_right(
        t.new.runs,
        h1.outputs().client_by_later_run(),
        may_resume(l),
        e.submitted(),
        e.next_id(),
    ) && delivered_matches_outputs(a, h1.steps().requests(), startup.served().pe().codecs)) by {
        t.new.lemma_engine_and_leaf_ground();
        t.new.lemma_requests_admitted();
        t.new.lemma_runs_right();
        t.new.lemma_delivered_matches_outputs();
        reveal(engine_right);
    }
    assert(t.old.run_holds(t.w));
    lemma_runs_placed::<P, L, R, F, B, K, W>(t.old, t.w);
    if exists|q: ReqId| #[trigger] later_of(a, q).len() > 0 {
        assert(l.fed && l.input_first) by {
            reveal(runs_right);
        }
        assert(h0.inv()) by {
            t.old.lemma_engine_right();
            reveal(engine_right);
        }
        h0.lemma_steps();
        h1.lemma_steps();
        h0.steps().lemma_lines();
        h1.steps().lemma_lines();
        assert(requests_right(h0.steps(), t.w, startup.step_rule())) by {
            reveal(ExecutionState::run_holds);
        }
        reveal(requests_right);
        reveal(steps_right);
        lemma_table_placed(h1.steps(), t.w2, l);
        reveal(leaf_ground);
        assert(t.w2.sem.codecs == startup.served().pe().codecs) by {
            reveal(ExecutionState::is_run);
        }
        lemma_texts::<L::Ops, R, W>(e, h1, t.new.runs, may_resume(l));
        lemma_grown_stitched(
            (h0.steps(), h1.steps()),
            startup.served().d().reference_graph,
            t.w,
            t.w2,
            l,
            a,
        );
    } else {
        assert forall|q: ReqId| #[trigger] later_of(a, q).len() == 0 by {
            assert(!(later_of(a, q).len() > 0));
        }
        lemma_stitched_none(t.w, l, a);
        lemma_stitched_none(t.w2, l, a);
    }
}

/// `lemma_more_stitched`, of a submission.
pub(in crate::execution_state) proof fn lemma_submit_stitched<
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
        t.turned() && t.new.state_holds(),
        submitted(t, s),
        took_in_right(t) && run_later(t.w, t.w2),
    ensures
        t.new.runs == t.old.runs && t.new.handle.outputs() == t.old.handle.outputs(),
        later_right(t.w2, t.new.links(), t.new.later()),
        run_later(t.old.stitched(t.w), t.new.stitched(t.w2)),
{
    assert(t.new.runs == t.old.runs) by {
        reveal(sent_ghosts);
    }
    assert(t.new.path.startup() == t.old.path.startup()) by {
        reveal(sent_path);
    }
    assert(t.new.handle.outputs() == t.old.handle.outputs() && t.new.handle.steps()
        == s.linked.steps() && linked_in_turn(
        t.old.handle.steps(),
        s.links,
        s.linked.steps(),
        s.tokens,
    )) by {
        reveal(sent_links);
    }
    lemma_linked_in_turn(t.old.handle.steps(), s.links, s.linked.steps(), s.tokens);
    if t.links().input_first {
        lemma_submit_new_first::<P, L, R, F, B, K, W>(t, s);
    }
    lemma_more_stitched::<P, L, R, F, B, K, W>(t);
}

/// The clauses about the later runs that name no run, after a submission: it registers nobody.
pub(in crate::execution_state) proof fn lemma_submit_later<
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
    ensures
        runs_right(
            t.new.runs,
            t.new.handle.outputs().client_by_later_run(),
            may_resume(t.new.links()),
            t.new.delivery.emitter().submitted(),
            t.new.delivery.emitter().next_id(),
        ),
        delivered_matches_outputs(
            t.new.later(),
            t.new.handle.steps().requests(),
            t.new.path.startup().served().pe().codecs,
        ),
        kept_noted(t.new.later(), t.new.delivery.history()),
{
    let (e0, e1, x, y) = (
        t.old.delivery.emitter(),
        t.new.delivery.emitter(),
        t.old.handle.steps().requests(),
        t.new.handle.steps().requests(),
    );
    let cx = t.old.path.startup().served().pe().codecs;
    assert(kept_noted(t.old.later(), t.old.delivery.history())) by {
        t.old.lemma_kept_noted();
    }
    assert(t.new.delivery.history() == t.old.delivery.history()) by {
        reveal(sent_notes);
    }
    assert(runs_right(
        t.old.runs,
        t.old.handle.outputs().client_by_later_run(),
        may_resume(t.old.links()),
        e0.submitted(),
        e0.next_id(),
    ) && delivered_matches_outputs(t.old.later(), x, cx)) by {
        t.old.lemma_runs_right();
        t.old.lemma_delivered_matches_outputs();
    }
    assert(t.new.runs == t.old.runs) by {
        reveal(sent_ghosts);
    }
    assert(t.new.path.startup() == t.old.path.startup()) by {
        reveal(sent_path);
    }
    assert(e1.admitted() == e0.admitted() && e1.next_id() == e0.next_id()) by {
        reveal(sent_notes);
    }
    Emitter::lemma_submitted_same(&e0, &e1);
    assert(t.new.handle.outputs() == t.old.handle.outputs() && t.new.handle.steps()
        == s.linked.steps() && linked_in_turn(
        t.old.handle.steps(),
        s.links,
        s.linked.steps(),
        s.tokens,
    )) by {
        reveal(sent_links);
    }
    lemma_linked_in_turn(t.old.handle.steps(), s.links, s.linked.steps(), s.tokens);
    assert(forall|q: ReqId| #[trigger]
        y.reqs.contains_key(q) ==> x.reqs.contains_key(q) && y.reqs[q].delivered
            == x.reqs[q].delivered) by {
        reveal(reqs_same);
    }
    lemma_delivered_kept(t.old.later(), x, y, cx);
}

/// The same after a record that computes a value: its step is of no request.
pub(in crate::execution_state) proof fn lemma_value_later<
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
        t.new.runs == t.old.runs && t.new.links() == t.old.links() && t.new.path.startup()
            == t.old.path.startup(),
        runs_right(
            t.new.runs,
            t.new.handle.outputs().client_by_later_run(),
            may_resume(t.new.links()),
            t.new.delivery.emitter().submitted(),
            t.new.delivery.emitter().next_id(),
        ),
        delivered_matches_outputs(
            t.new.later(),
            t.new.handle.steps().requests(),
            t.new.path.startup().served().pe().codecs,
        ),
        kept_noted(t.new.later(), t.new.delivery.history()),
{
    reveal(values_out);
    t.old.lemma_runs_right();
    t.old.lemma_delivered_matches_outputs();
    t.old.lemma_kept_noted();
    Lineage::lemma_value_linked(t.new.handle.steps(), t.old.handle.steps(), s.value, s.unit);
    lemma_delivered_kept(
        t.old.later(),
        t.old.handle.steps().requests(),
        t.new.handle.steps().requests(),
        t.old.path.startup().served().pe().codecs,
    );
}

/// `lemma_more_stitched`, of such a record: no request begins with it.
pub(in crate::execution_state) proof fn lemma_value_stitched<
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
        t.turned() && t.new.state_holds(),
        values_out(t, s),
        took_in_right(t) && run_later(t.w, t.w2),
    ensures
        t.new.runs == t.old.runs,
        later_right(t.w2, t.new.links(), t.new.later()),
        run_later(t.old.stitched(t.w), t.new.stitched(t.w2)),
{
    let (a, b, l, n0) = (
        t.old.handle.steps(),
        t.new.handle.steps(),
        t.new.links(),
        t.w.r.step_graph.steps.len(),
    );
    lemma_value_later::<P, L, R, F, B, K, W>(t, s);
    assert(b.value_linked(a, s.value, s.unit)) by {
        reveal(values_out);
    }
    Lineage::lemma_value_linked(b, a, s.value, s.unit);
    assert(t.old.handle.inv() && t.new.handle.inv()) by {
        t.old.lemma_engine_right();
        t.new.lemma_engine_right();
        reveal(engine_right);
    }
    t.old.handle.lemma_steps();
    t.new.handle.lemma_steps();
    a.lemma_lines();
    b.lemma_lines();
    assert(reqs_later(a.requests(), b.requests())) by {
        reveal(reqs_later);
    }
    assert(t.old.run_holds(t.w));
    assert(requests_right(a, t.w, t.old.path.startup().step_rule())) by {
        reveal(ExecutionState::run_holds);
    }
    reveal(requests_right);
    reveal(steps_right);
    assert(t.w.r.step_graph.steps.is_prefix_of(t.w2.r.step_graph.steps)) by {
        reveal(run_later);
        reveal(run_extends);
    }
    assert forall|q: ReqId| #[trigger] t.w2.m.contains_key(q) && !t.w.m.contains_key(q) implies n0
        <= t.w2.m[q].first_out by {
        if t.w2.m[q].first_out < n0 {
            lemma_first_seen((t.w, t.w2), l, a.requests(), b.requests(), q);
        }
    }
    lemma_more_stitched::<P, L, R, F, B, K, W>(t);
}

} // verus!
