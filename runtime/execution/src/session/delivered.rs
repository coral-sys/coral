//! The session delivers only from finished records (`delivered_upto`). This module has the fact
//! that the delivery side keeps of its history (`history_ran`), and shows why it gives
//! `delivered_upto` at a record `k` if every emission of the run is of a record at most `k`. A
//! record in flight, or one that failed half way, emitted nothing, so no step that the history
//! committed is one of its steps.
#[cfg(verus_keep_ghost)]
use super::premises::delivered_upto;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::lemma_none;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    entry_agrees, keys::value_links, line, map_agrees, requests::values::held_step_input,
    run_matches_log_inputs, LineageLog,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    ReqId, RequestMap, Served, input_value, requests_before_step, takes_input_token,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::cut;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Some entry of `h` committed request `q`'s first output step, and nothing else.
spec fn first_delivered<S>(m: RequestMap, h: Deliveries<S>, q: ReqId) -> bool {
    exists|i: int|
        0 <= i < h.len() && (#[trigger] h[i]).req == q && h[i].commit.steps == seq![
            StepId(m[q].first_out),
        ]
}

/// **What was delivered ran**: the steps of every entry ran in the entry's record, which emitted
/// their outputs as node `output`'s values, and the first output step of every request with an
/// entry was delivered.
pub closed spec fn history_ran<S>(w: Served, output: GraphNodeId, h: Deliveries<S>) -> bool {
    forall|i: int|
        0 <= i < h.len() ==> commit_ran(w.sem, w.r, output, #[trigger] h[i]) && first_delivered(
            w.m,
            h,
            h[i].req,
        )
}

/// What `history_ran` says of entry `i`.
pub proof fn lemma_ran_at<S>(w: Served, output: GraphNodeId, h: Deliveries<S>, i: int)
    requires
        history_ran(w, output, h),
        0 <= i < h.len(),
    ensures
        commit_ran(w.sem, w.r, output, h[i]),
{
}

/// `history_ran` holds if nothing was delivered.
pub proof fn lemma_ran_none<S>(w: Served, output: GraphNodeId)
    ensures
        history_ran(w, output, Deliveries::<S>::empty()),
{
}

/// A delivery keeps `history_ran`: `delivered` says that the steps of the new entry ran, and that
/// the entry is its request's first or comes after one.
pub proof fn lemma_ran_push<S>(x: RuleShape, w: Served, h: Deliveries<S>, s: Delivered<S>)
    requires
        history_ran(w, x.links.output, h),
        delivered(x, w, h, s),
    ensures
        history_ran(w, x.links.output, h.push(s)),
{
    reveal(delivered::<()>);
    let h2 = h.push(s);
    assert(h2[h.len() as int] == s);
    assert forall|q: ReqId| #[trigger] first_delivered(w.m, h, q) implies first_delivered(
        w.m,
        h2,
        q,
    ) by {
        let i = choose|i: int|
            0 <= i < h.len() && (#[trigger] h[i]).req == q && h[i].commit.steps == seq![
                StepId(w.m[q].first_out),
            ];
        assert(h2[i] == h[i]);
    }
    assert(first_delivered(w.m, h2, s.req)) by {
        if s.judged is Some {
            // The rule's state before it is that of an earlier entry of the same request.
            if forall|i: int| 0 <= i < h.len() ==> (#[trigger] h[i]).req != s.req {
                lemma_none(h, s.req);
            }
            let i = choose|i: int| 0 <= i < h.len() && (#[trigger] h[i]).req == s.req;
            assert(first_delivered(w.m, h, h[i].req));
        }
    }
    assert forall|i: int| 0 <= i < h2.len() implies commit_ran(
        w.sem,
        w.r,
        x.links.output,
        #[trigger] h2[i],
    ) && first_delivered(w.m, h2, h2[i].req) by {
        if i < h.len() {
            assert(h2[i] == h[i]);
        }
    }
}

/// `history_ran` still holds when the run and the request table grow.
pub proof fn lemma_ran_later<S>(w: Served, w2: Served, output: GraphNodeId, h: Deliveries<S>)
    requires
        history_ran(w, output, h),
        steps_owned(w.m, h),
        w2.sem == w.sem,
        run_extends(w.r, w2.r),
        requests_kept(w.m, w2.m),
    ensures
        history_ran(w2, output, h),
{
    reveal(commit_ran::<()>);
    reveal(steps_owned::<()>);
    reveal(entry_owned::<()>);
    reveal(requests_kept);
    assert forall|i: int| 0 <= i < h.len() implies commit_ran(w2.sem, w2.r, output, #[trigger] h[i])
        && first_delivered(w2.m, h, h[i].req) by {
        assert(entry_owned(w.m, h[i]));
        assert(w.m.contains_key(h[i].req));
        let s = h[i];
        assert(commit_ran(w.sem, w.r, output, s));
        assert forall|j: int|
            #![trigger s.commit.steps[j]]
            0 <= j < s.commit.steps.len() implies in_invocation(
            w2.r,
            s.record as int,
            s.commit.steps[j],
        ) && emitted_at(w2.sem, w2.r, s.record, s.commit.steps[j], output, s.commit.outs[j]) by {
            lemma_emitted_extends(
                w.sem,
                w.r,
                w2.r,
                s.record,
                s.commit.steps[j],
                output,
                s.commit.outs[j],
            );
            reveal(run_extends);
            reveal(records_extend);
            assert(w2.r.invocations[s.record as int].steps
                == w.r.invocations[s.record as int].steps);
        }
        assert(first_delivered(w.m, h, h[i].req));
        let f = choose|f: int|
            0 <= f < h.len() && (#[trigger] h[f]).req == s.req && h[f].commit.steps == seq![
                StepId(w.m[s.req].first_out),
            ];
        assert(h[f].commit.steps == seq![StepId(w2.m[s.req].first_out)]);
    }
}

/// The run `r2` extends the run `r` if the engine chose the same in both, whatever the devices did:
/// the same steps, inputs, weights and emissions, and records with the same steps, plan, arguments
/// and names. So what the history says of the session's run also holds of the run that includes
/// what the devices did.
pub proof fn lemma_same_choices(r: Run, r2: Run)
    requires
        r2.step_graph == r.step_graph && r2.emitted == r.emitted && r2.weights == r.weights,
        r2.ingress == r.ingress && r2.engine_fed == r.engine_fed,
        r2.invocations.len() == r.invocations.len(),
        forall|k: int|
            0 <= k < r.invocations.len() ==> {
                let st = #[trigger] r2.invocations[k];
                st.steps == r.invocations[k].steps && st.plan == r.invocations[k].plan && st.args
                    == r.invocations[k].args && st.names == r.invocations[k].names
            },
    ensures
        run_extends(r, r2),
{
    reveal(run_extends);
    reveal(records_extend);
    reveal(same_inputs);
}

/// If the run agrees with the lines, and the request table with the request record, for the
/// session's run, then both do for the run `r2`. Both facts read only the steps and what they took
/// in, never what a device did.
pub proof fn lemma_same_agrees(w: Served, r2: Run, l: LinksV, t: LineageLog)
    requires
        r2.step_graph == w.r.step_graph && r2.ingress == w.r.ingress && r2.engine_fed
            == w.r.engine_fed,
    ensures
        run_matches_log_inputs(w.r, l, w.sem.codecs, t) ==> run_matches_log_inputs(
            r2,
            l,
            w.sem.codecs,
            t,
        ),
        map_agrees(w, l, t) ==> map_agrees(Served { r: r2, ..w }, l, t),
{
    let w2 = Served { r: r2, ..w };
    if run_matches_log_inputs(w.r, l, w.sem.codecs, t) {
        reveal(run_matches_log_inputs);
        assert forall|s: StepId|
            #![trigger takes_input_token(r2, l, s)]
            #![trigger line(t.steps, s)]
            #![trigger input_value(l, s)]
            s.0 < t.steps.len() implies {
            &&& takes_input_token(r2, l, s) == (line(t.steps, s).token is Some)
            &&& line(t.steps, s).token is Some ==> held_step_input(
                value_links(l),
                line(t.steps, s),
            ).meaning(w.sem.codecs) == Some(r2.ingress[input_value(l, s)])
            &&& r2.engine_fed.contains(input_value(l, s)) == line(t.steps, s).fed
        } by {
            assert(takes_input_token(w.r, l, s) == (line(t.steps, s).token is Some));
        }
    }
    if map_agrees(w, l, t) {
        reveal(map_agrees);
        assert forall|q: ReqId| #[trigger] w2.m.contains_key(q) implies entry_agrees(
            w2,
            l,
            t,
            q,
            w2.m[q],
        ) by {
            assert(w.m.contains_key(q));
            assert(entry_agrees(w, l, t, q, w.m[q]));
            reveal(entry_agrees);
        }
    }
}

/// The last record of `r` that may have emitted, for a history read at record `k`: `k`.
// verus-lint: allow(no-new-open-spec): one number, `k`, which callers read as stated
pub open spec fn last_emitting(r: Run, k: nat) -> nat {
    let last = k;
    last
}

/// **Every delivery is from records `0..=k`**, if the run emitted nothing after record `k`: a
/// delivered step was emitted by its entry's record, that record is at most `k`, and the cut after
/// record `k` keeps every step that its records ran. So `k` is the last collected record, or a
/// later one that has finished. For an earlier record this is false.
pub proof fn lemma_delivered_through<S>(w: Served, output: GraphNodeId, h: Deliveries<S>, k: nat)
    requires
        k < w.r.invocations.len(),
        run_below(w.r, cut(w.r, k), k + 1),
        history_ran(w, output, h),
        steps_owned(w.m, h),
        forall|i: int|
            0 <= i < w.r.emitted.len() ==> (#[trigger] w.r.emitted[i]).invocation <= last_emitting(
                w.r,
                k,
            ),
    ensures
        delivered_upto(w, h, k),
{
    let c = cut(w.r, k);
    let n = c.step_graph.steps.len();
    lemma_map_upto(w.m, n);
    reveal(delivered_upto);
    reveal(entries_in);
    reveal(steps_owned::<()>);
    reveal(entry_owned::<()>);
    assert forall|i: int, j: int| 0 <= i < h.len() && 0 <= j < h[i].commit.steps.len() implies (
    #[trigger] h[i].commit.steps[j]).0 < n by {
        lemma_step_below(w, output, h[i], k, j);
    }
    assert forall|i: int| 0 <= i < h.len() implies requests_before_step(w.m, n).contains_key(
        (#[trigger] h[i]).req,
    ) by {
        let q = h[i].req;
        assert(entry_owned(w.m, h[i]) && first_delivered(w.m, h, q));
        let f = choose|f: int|
            0 <= f < h.len() && (#[trigger] h[f]).req == q && h[f].commit.steps == seq![
                StepId(w.m[q].first_out),
            ];
        assert(h[f].commit.steps[0].0 < n);
    }
}

/// The cut keeps one step of one entry.
proof fn lemma_step_below<S>(w: Served, output: GraphNodeId, s: Delivered<S>, k: nat, j: int)
    requires
        commit_ran(w.sem, w.r, output, s),
        run_below(w.r, cut(w.r, k), k + 1),
        forall|i: int|
            0 <= i < w.r.emitted.len() ==> (#[trigger] w.r.emitted[i]).invocation <= last_emitting(
                w.r,
                k,
            ),
        0 <= j < s.commit.steps.len(),
    ensures
        s.commit.steps[j].0 < cut(w.r, k).step_graph.steps.len(),
{
    reveal(commit_ran::<()>);
    reveal(emitted_at);
    reveal(run_below);
    let c = cut(w.r, k);
    let x = s.commit.steps[j];
    assert(in_invocation(w.r, s.record as int, x) && emitted_at(
        w.sem,
        w.r,
        s.record,
        x,
        output,
        s.commit.outs[j],
    ));
    assert(s.record <= k);
    assert(c.invocations[s.record as int] == w.r.invocations[s.record as int]);
    assert(in_invocation(c, s.record as int, x));
}

} // verus!
