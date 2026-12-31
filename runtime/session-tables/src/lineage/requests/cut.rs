//! The request map of a cut run: a run that holds the session's first `n` steps, cut to its first
//! `m` (`Lineage::lemma_request_map_below`).
//!
//! The session links steps before a record runs them, so its list of step lines may be ahead of the
//! run: the run and its request table agree only with the lines of the run's own steps. The cut run
//! agrees with the lines cut to `m` steps (`record_below`), which are right whatever the later
//! steps are, and `lemma_request_map` reads the map off them. So nothing is asked here of a record
//! that is in flight or that failed half way. A request whose first output step is at or after the
//! cut is in no table of the cut run, even when its last input step is before it.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::map::lemma_request_map;
use super::record_below::*;
use super::*;
#[cfg(verus_keep_ghost)]
use crate::lineage::{schema_links, lemma_seen};
#[cfg(verus_keep_ghost)]
use super::values::*;
use crate::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::links_ok;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::lemma_map_upto;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{input_value, requests_before_step, takes_input_token};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::ValueId;
use vstd::prelude::*;

mod values_below;

verus! {

/// The two runs took in the same values at every leaf of the first `m` steps, and the engine fed
/// the same ones.
#[verifier::opaque]
pub open spec fn same_below(r: Run, r2: Run, m: nat) -> bool {
    forall|id: ValueId|
        #![trigger r2.ingress.contains_key(id)]
        #![trigger r2.engine_fed.contains(id)]
        id.step.0 < m ==> {
            &&& r2.ingress.contains_key(id) == r.ingress.contains_key(id) && (
            r.ingress.contains_key(id) ==> r2.ingress[id] == r.ingress[id])
            &&& r2.engine_fed.contains(id) == r.engine_fed.contains(id)
        }
}

/// A run that agrees with the first `n` lines agrees with the record cut to `m` of them.
proof fn lemma_run_agrees_below(
    r: Run,
    r2: Run,
    l: LinksV,
    cx: CodecEnv,
    t: LineageLog,
    n: nat,
    m: nat,
)
    requires
        m <= n <= t.steps.len(),
        run_matches_log_inputs(
            r,
            l,
            cx,
            LineageLog { steps: t.steps.take(n as int), reqs: t.reqs },
        ),
        same_below(r, r2, m),
    ensures
        run_matches_log_inputs(r2, l, cx, record_below(t, m)),
{
    let tn = LineageLog { steps: t.steps.take(n as int), reqs: t.reqs };
    let tm = record_below(t, m);
    reveal(run_matches_log_inputs);
    reveal(same_below);
    assert forall|s: StepId| s.0 < tm.steps.len() implies {
        &&& #[trigger] takes_input_token(r2, l, s) == (line(tm.steps, s).token is Some)
        &&& line(tm.steps, s).token is Some ==> held_step_input(
            crate::lineage::keys::value_links(l),
            line(tm.steps, s),
        ).meaning(cx) == Some(r2.ingress[input_value(l, s)])
        &&& r2.engine_fed.contains(input_value(l, s)) == line(tm.steps, s).fed
    } by {
        lemma_agrees_at(r, l, cx, tn, s);
        assert(line(tm.steps, s) == line(tn.steps, s));
        assert(r2.ingress.contains_key(input_value(l, s)) == r.ingress.contains_key(
            input_value(l, s),
        ));
    }
}

/// The table's entry of request `q`, whose first output step is below `m`, also agrees with the cut
/// record, with the request's own steps below `m`.
proof fn lemma_entry_below(w: Served, w2: Served, l: LinksV, t: LineageLog, q: ReqId, m: nat)
    requires
        m <= w.r.step_graph.steps.len() <= t.steps.len(),
        w2.r.step_graph == step_graph_upto(w.r.step_graph, m),
        entry_agrees(
            w,
            l,
            LineageLog { steps: t.steps.take(w.r.step_graph.steps.len() as int), reqs: t.reqs },
            q,
            w.m[q],
        ),
        w.m.contains_key(q),
        w.m[q].first_out < m,
        w2.m == requests_before_step(w.m, m),
    ensures
        entry_agrees(w2, l, record_below(t, m), q, w2.m[q]),
{
    reveal(entry_agrees);
    let (d, d2) = (w.r.step_graph, w2.r.step_graph);
    let tn = LineageLog { steps: t.steps.take(d.steps.len() as int), reqs: t.reqs };
    let tm = record_below(t, m);
    let x = t.reqs[q].last->0;
    let f = StepId(w.m[q].first_out);
    lemma_map_upto(w.m, m);
    assert(w2.m.contains_key(q));
    assert(x.0 <= f.0);
    assert(tm.reqs[q].last == Some(x));
    assert(d2.steps.is_prefix_of(d.steps));
    lemma_chain_extends(d2, d, l.input_edge, x);
    assert(line(tm.steps, x) == line(tn.steps, x));
    assert(line(tm.steps, f) == line(tn.steps, f));
    assert(d2.steps[f.0 as int] == d.steps[f.0 as int]);
    assert(first_out_ok(tm, d2, l, q, x, f));
    let own = own_steps_of(tm, d2, l.input_edge, q, x);
    assert forall|s: StepId| #[trigger] w2.m[q].own.contains(s) == own.contains(s) by {
        assert(w2.m[q].own.contains(s) <==> w.m[q].own.contains(s) && s.0 < m);
        if s.0 < m {
            assert(line(tm.steps, s) == line(tn.steps, s));
        }
    }
    assert(w2.m[q].own =~= own);
}

/// A table that agrees with the first `n` lines of the record, cut at step `m`, agrees with the
/// record cut there.
proof fn lemma_map_agrees_below(w: Served, w2: Served, l: LinksV, t: LineageLog, m: nat)
    requires
        m <= w.r.step_graph.steps.len() <= t.steps.len(),
        w2.r.step_graph == step_graph_upto(w.r.step_graph, m),
        w2.m == requests_before_step(w.m, m),
        map_agrees(
            w,
            l,
            LineageLog { steps: t.steps.take(w.r.step_graph.steps.len() as int), reqs: t.reqs },
        ),
    ensures
        map_agrees(w2, l, record_below(t, m)),
{
    reveal(map_agrees);
    lemma_map_upto(w.m, m);
    assert forall|q: ReqId| #[trigger] w2.m.contains_key(q) implies entry_agrees(
        w2,
        l,
        record_below(t, m),
        q,
        w2.m[q],
    ) by {
        assert(w.m.contains_key(q));
        lemma_entry_below(w, w2, l, t, q, m);
    }
}

impl Lineage {
    /// What the values say holds of the run's first `m` steps too, as the host has read them.
    proof fn lemma_right_below(&self, d: StepGraph, l: LinksV, m: nat)
        requires
            self.inv(),
            schema_links(self.schema()) == step_graph_links(l),
            m <= self.step_graph().steps.len() && d.steps == self.seen().steps.take(m as int)
                && d.group == self.step_graph().group,
            self.no_group_crosses(m),
        ensures
            values_right(d, step_graph_links(l), record_below(self.known_requests(), m)),
    {
        let (t, tm) = (self.known_requests(), record_below(self.known_requests(), m));
        lemma_seen(self.step_graph(), schema_links(self.schema()), self.learned());
        self.lemma_known_lines();
        if self.schema().values@.len() == 0 {
            self.lemma_steps_alone();
            reveal(steps_lone);
            crate::lineage::lemma_kinds_none(self.schema());
            crate::lineage::requests::values::lemma_lone_values(
                self.step_graph(),
                schema_links(self.schema()),
                t,
            );
            assert forall|i: int| 0 <= i < m implies (#[trigger] d.steps[i]).last == StepId(
                i as nat,
            ) by {
                assert(self.seen().steps[i].last == self.step_graph().steps[i].last);
            }
            assert(no_value_held(tm)) by {
                reveal(no_value_held);
                assert forall|s: StepId| s.0 < tm.steps.len() implies (#[trigger] line(
                    tm.steps,
                    s,
                )).value is None by {
                    assert(line(t.steps, s).value is None);
                }
            }
            lemma_no_values(d, step_graph_links(l), tm);
        } else {
            self.lemma_values_begin(d, l, m);
        }
    }

    /// **The request map of the run cut to its first `m` steps is right.** `w` is a served run, as
    /// the host has read it, whose steps are the session's first ones. The run and its table agree
    /// with the lines of those steps, its groups follow the input edge that the rule's links name,
    /// and the links fit the deployment (a clause of `rule_checked`). `w2` is `w` with its step
    /// graph and its table cut at step `m`, and with the same leaf values at the steps that stay.
    pub proof fn lemma_request_map_below(&self, w: Served, w2: Served, l: LinksV, m: nat)
        requires
            self.inv(),
            schema_links(self.schema()) == step_graph_links(l),
            links_ok(optimized_graph(w.d), l),
            w.r.step_graph.steps.is_prefix_of(self.seen().steps) && w.r.step_graph.group
                == l.input_edge,
            run_matches_log_inputs(
                w.r,
                l,
                w.sem.codecs,
                LineageLog {
                    steps: self.known_requests().steps.take(w.r.step_graph.steps.len() as int),
                    reqs: self.known_requests().reqs,
                },
            ),
            map_agrees(
                w,
                l,
                LineageLog {
                    steps: self.known_requests().steps.take(w.r.step_graph.steps.len() as int),
                    reqs: self.known_requests().reqs,
                },
            ),
            m <= w.r.step_graph.steps.len(),
            w2.d == w.d,
            w2.sem == w.sem,
            w2.r.step_graph == step_graph_upto(w.r.step_graph, m),
            w2.m == requests_before_step(w.m, m),
            same_below(w.r, w2.r, m),
            self.no_group_crosses(m),
            super::map::values_held(w2, l, record_below(self.known_requests(), m))
                && super::map::table_keyed(w2, l, record_below(self.known_requests(), m)),
        ensures
            request_map_ok(w2, l),
    {
        let t = self.known_requests();
        self.lemma_known_lines();
        self.lemma_kept();
        self.lemma_record_step_graph_upto(m);
        lemma_seen(self.step_graph(), schema_links(self.schema()), self.learned());
        self.lemma_group_edge(l);
        assert(step_graph_upto(self.seen(), m).steps =~= w2.r.step_graph.steps);
        assert(step_graph_links(l).input_edge == l.input_edge);
        self.lemma_right_below(w2.r.step_graph, l, m);
        lemma_run_agrees_below(w.r, w2.r, l, w.sem.codecs, t, w.r.step_graph.steps.len(), m);
        lemma_map_agrees_below(w, w2, l, t, m);
        lemma_request_map(w2, l, record_below(t, m));
    }
}

} // verus!
