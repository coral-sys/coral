//! **The state after a request was preempted** (`ExecutionState::preempt`): all that is said of it
//! without a run. A preemption links no step and delivers nothing, so most clauses are those of a
//! call that submits nothing (`quiet_beside`). Three things are its own: the list of the later runs
//! has one more, the engine has it under its client's number, and the lineage has its request, with
//! the tokens delivered to the client.
//!
//! The first part is about the lists alone.
//!
//! | Lemma | A false state that it refuses |
//! | --- | --- |
//! | `lemma_preempt_quiet` | a record is listed that nobody submitted |
//! | `lemma_preempt_number` | the new run has the number of another request |
//! | `lemma_later_more` | the new run takes the place of an older one |
//! | `lemma_preempt_runs` | the new run has a number that a client asked by |
//! | `lemma_preempt_delivered` | the new run is to take in tokens that were not delivered to its client |
//! | `lemma_preempt_admitted` | the new run asks another text, or with another seed, than its client did |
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
#[cfg(verus_keep_ghost)]
use super::preemption::preempt_out;
use super::preemption::Preemption;
#[cfg(verus_keep_ghost)]
use super::quiet::*;
use super::run::SessionTransition;
#[cfg(verus_keep_ghost)]
use super::super::proved::{
    copies_kept::lemma_quiet_copies,
    feeds_kept::lemma_quiet_feeds,
    first::{lemma_quiet_caught_up, lemma_quiet_engine},
    own_stores::lemma_quiet_own,
    request_buffers::lemma_quiet_request_buffers,
    values_kept::lemma_quiet_values,
    written::lemma_quiet_written,
};
#[cfg(verus_keep_ghost)]
use super::super::preempt::{may_resume, runs_right, delivered_matches_outputs, GoesOn, Runs};
use coral_runtime_execution::session::control::{EngineHandle, OpList, Outputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    admission::reqs_admitted,
    deliver::{places::lemma_same_places, said::input_tokens_mean},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{calls::lemma_later_same, groups::lemma_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::reqs_aux_inputs_keyed;
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    reqs_later,
    requests::{map::aux_inputs_keyed, ReqLine},
    LineageLog,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::{request_map::lemma_chain_rises, step_rule::steps_kept};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::{
    preemption::{kept_noted, lemma_kept_noted_more},
    request_inputs::{by_original_request, lemma_by_runs, lemma_by_runs_more, runs_apart},
    is_later, later_of, ResumedRun,
};
use coral_runtime_plugin::plugin::request_map::resumption::ResumedRuns;
use coral_spec::model::eval::CodecEnv;
use coral_spec::serving::request::{ReqId, ReqInput};
use vstd::prelude::*;

verus! {

/// The later runs with `x` as the newest of client `c`.
pub(crate) open spec fn one_more(a: ResumedRuns, c: ReqId, x: ResumedRun) -> ResumedRuns {
    a.insert(c, later_of(a, c).push(x))
}

/// Every older run is where it was, `x` is the last one of `c`, and its number is the only new one.
pub(in crate::execution_state) proof fn lemma_later_more(a: ResumedRuns, c: ReqId, x: ResumedRun)
    ensures
        later_of(one_more(a, c, x), c) == later_of(a, c).push(x),
        forall|d: ReqId| d != c ==> #[trigger] later_of(one_more(a, c, x), d) == later_of(a, d),
        forall|n: ReqId| #[trigger]
            is_later(one_more(a, c, x), n) == (is_later(a, n) || n == x.run),
{
    reveal(is_later);
    let b = one_more(a, c, x);
    let last = later_of(a, c).len() as int;
    assert(later_of(b, c) == later_of(a, c).push(x));
    assert forall|d: ReqId| d != c implies #[trigger] later_of(b, d) == later_of(a, d) by {}
    assert forall|n: ReqId| #[trigger] is_later(b, n) == (is_later(a, n) || n == x.run) by {
        if is_later(a, n) {
            let (d, k) = choose|d: ReqId, k: int|
                0 <= k < later_of(a, d).len() && (#[trigger] later_of(a, d)[k]).run == n;
            assert(later_of(b, d)[k].run == n);
        }
        if n == x.run {
            assert(later_of(b, c)[last].run == n);
        }
        if is_later(b, n) && n != x.run {
            let (d, k) = choose|d: ReqId, k: int|
                0 <= k < later_of(b, d).len() && (#[trigger] later_of(b, d)[k]).run == n;
            assert(later_of(a, d)[k].run == n);
        }
    }
}

/// An entry of the longer list is the new one, or one that was there before.
proof fn lemma_more_at(a: ResumedRuns, c: ReqId, x: ResumedRun, d: ReqId, k: int)
    requires
        0 <= k < later_of(one_more(a, c, x), d).len(),
    ensures
        d == c && k == later_of(a, c).len() && later_of(one_more(a, c, x), d)[k] == x || k
            < later_of(a, d).len() && later_of(one_more(a, c, x), d)[k] == later_of(a, d)[k],
{
    lemma_later_more(a, c, x);
}

/// **`runs_right` with one more**: the new number is one that nobody had, and it runs for a client
/// that asked.
pub(in crate::execution_state) proof fn lemma_preempt_runs(
    was: (Runs, Map<u64, u64>, u64),
    now: (Runs, Map<u64, u64>, u64),
    allowed: bool,
    asked: Map<ReqId, ReqInput>,
    c: ReqId,
    x: ResumedRun,
    g: GoesOn,
)
    requires
        runs_right(was.0, was.1, allowed, asked, was.2),
        allowed && asked.contains_key(c) && !asked.contains_key(x.run) && was.2 <= x.run.0 < now.2,
        now.0.later@ == one_more(was.0.later@, c, x),
        g.run == x.run.0 && g.behind == x.before.last().0 && now.0.now@ == was.0.now@.insert(
            c.0,
            g,
        ),
        now.1 == was.1.insert(x.run.0, c.0),
    ensures
        runs_right(now.0, now.1, allowed, asked, now.2),
        !is_later(was.0.later@, x.run),
{
    reveal(runs_right);
    let (a, b, p) = (was.0.later@, now.0.later@, x.run);
    lemma_later_more(a, c, x);
    // Every older number is below those that were not given out.
    assert(!is_later(a, p)) by {
        reveal(is_later);
        if is_later(a, p) {
            let (d, k) = choose|d: ReqId, k: int|
                0 <= k < later_of(a, d).len() && (#[trigger] later_of(a, d)[k]).run == p;
            assert(later_of(a, d)[k].run.0 < was.2);
        }
    }
    assert forall|d: ReqId, k: int| 0 <= k < later_of(b, d).len() implies ({
        let n = (#[trigger] later_of(b, d)[k]).run;
        !asked.contains_key(n) && n.0 < now.2 && now.1.contains_key(n.0) && now.1[n.0] == d.0
    }) by {
        lemma_more_at(a, c, x, d, k);
        if later_of(b, d)[k] != x {
            assert(later_of(a, d)[k].run.0 < was.2);
        }
    }
    assert forall|d: ReqId| #[trigger] later_of(b, d).len() > 0 implies asked.contains_key(d)
        && now.0.now@.contains_key(d.0) && now.0.now@[d.0].run == later_of(b, d).last().run.0
        && now.0.now@[d.0].behind == later_of(b, d).last().before.last().0 by {
        if d != c {
            assert(later_of(a, d).len() > 0);
        }
    }
    assert forall|d: u64| #[trigger] now.0.now@.contains_key(d) implies later_of(b, ReqId(d)).len()
        > 0 by {
        if ReqId(d) != c {
            assert(was.0.now@.contains_key(d));
        }
    }
    assert forall|n: u64| #[trigger] now.1.contains_key(n) implies is_later(b, ReqId(n)) by {
        if n != p.0 {
            assert(was.1.contains_key(n));
        }
    }
}

/// **`delivered_matches_outputs` with one more**: the new request has the tokens that the client
/// had.
pub(in crate::execution_state) proof fn lemma_preempt_delivered(
    a: ResumedRuns,
    c: ReqId,
    x: ResumedRun,
    t: LineageLog,
    t2: LineageLog,
    line: ReqLine,
    cx: CodecEnv,
)
    requires
        delivered_matches_outputs(a, t, cx),
        !is_later(a, x.run) && t2.reqs == t.reqs.insert(x.run, line),
        line.delivered.len() == x.outs.len(),
        forall|i: int|
            0 <= i < x.outs.len() ==> x.outs[i].meaning(cx) == (
            #[trigger] line.delivered[i]).meaning(cx),
    ensures
        delivered_matches_outputs(one_more(a, c, x), t2, cx),
{
    reveal(delivered_matches_outputs);
    let b = one_more(a, c, x);
    lemma_later_more(a, c, x);
    assert forall|q: ReqId| #[trigger]
        t2.reqs.contains_key(q) && !is_later(b, q) implies t2.reqs[q].delivered.len() == 0 by {
        assert(t.reqs.contains_key(q));
    }
    assert forall|d: ReqId, k: int| 0 <= k < later_of(b, d).len() implies ({
        let y = #[trigger] later_of(b, d)[k];
        t2.reqs.contains_key(y.run) ==> t2.reqs[y.run].delivered.len() == y.outs.len() && forall|
            i: int,
        |
            0 <= i < y.outs.len() ==> y.outs[i].meaning(cx) == (
            #[trigger] t2.reqs[y.run].delivered[i]).meaning(cx)
    }) by {
        lemma_more_at(a, c, x, d, k);
        if later_of(b, d)[k] != x {
            let y = later_of(a, d)[k];
            assert(y.run != x.run) by {
                reveal(is_later);
            }
        }
    }
}

/// The auxiliary inputs of a request depend only on its input, its tokens and the values that it
/// named.
proof fn lemma_brings_same(l: LinksV, a: ReqLine, b: ReqLine)
    requires
        aux_inputs_keyed(l, a),
        b.input == a.input && b.tokens == a.tokens && b.aux_inputs == a.aux_inputs,
    ensures
        aux_inputs_keyed(l, b),
{
    reveal(aux_inputs_keyed);
}

/// `n` is the number of request `c` or of one of its later runs.
pub(in crate::execution_state) open spec fn is_of(a: ResumedRuns, c: ReqId, n: ReqId) -> bool {
    n == c || exists|k: int|
        0 <= k < later_of(a, c).len() && (#[trigger] later_of(a, c)[k]).run == n
}

/// Under each of its numbers a request asks what its client asked.
proof fn lemma_runs_ask<V>(m: Map<ReqId, V>, a: ResumedRuns, c: ReqId, from: ReqId)
    requires
        runs_apart(a) && !is_later(a, c),
        m.contains_key(c),
        is_of(a, c, from),
    ensures
        by_original_request(m, a).contains_key(from) && by_original_request(m, a)[from] == m[c],
{
    lemma_by_runs(m, a);
    if from != c {
        let k = choose|k: int|
            0 <= k < later_of(a, c).len() && (#[trigger] later_of(a, c)[k]).run == from;
        assert(later_of(a, c)[k].run == from);
        assert(is_later(a, from)) by {
            reveal(is_later);
        }
        assert(by_original_request(m, a)[later_of(a, c)[k].run] == m[c]);
    }
    assert(by_original_request(m, a).contains_key(from));
}

/// **`requests_admitted` with one more**: the new run asks what `from` asked, the run that served
/// the client before, and it was admitted with the client's request.
pub(in crate::execution_state) proof fn lemma_preempt_admitted<O: OpList, R: StepRule<O>, W>(
    e: (Emitter<R::ReqState, W>, Emitter<R::ReqState, W>),
    h: (EngineHandle<O, R>, EngineHandle<O, R>),
    a: ResumedRuns,
    c: ReqId,
    x: ResumedRun,
    from: ReqId,
    line: ReqLine,
)
    requires
        requests_admitted(e.0, h.0, a),
        e.1.admitted() == e.0.admitted() && e.0.admitted().contains_key(c)
            && !e.0.admitted().contains_key(x.run),
        !is_later(a, c) && !is_later(a, x.run),
        h.1.rule() == h.0.rule() && h.1.steps().requests().reqs
            == h.0.steps().requests().reqs.insert(x.run, line),
        h.1.steps().next_req() <= e.1.next_id(),
        is_of(a, c, from),
        h.0.steps().requests().reqs.contains_key(from),
        line.input == h.0.steps().requests().reqs[from].input && line.resolved_seed
            == h.0.steps().requests().reqs[from].resolved_seed,
        line.tokens == h.0.steps().requests().reqs[from].tokens && line.aux_inputs
            == h.0.steps().requests().reqs[from].aux_inputs,
    ensures
        requests_admitted(e.1, h.1, one_more(a, c, x)),
{
    let (m, t0, t1, b) = (
        e.0.admitted(),
        h.0.steps().requests(),
        h.1.steps().requests(),
        one_more(a, c, x),
    );
    reveal(requests_admitted);
    lemma_by_runs_more(m, a, c, x);
    lemma_by_runs(m, a);
    lemma_runs_ask(m, a, c, from);
    lemma_later_more(a, c, x);
    assert(reqs_admitted(by_original_request(m, b), t1)) by {
        reveal(reqs_admitted);
        assert forall|q: ReqId| #[trigger] t1.reqs.contains_key(q) implies by_original_request(
            m,
            b,
        ).contains_key(q) && by_original_request(m, b)[q].input == t1.reqs[q].input
            && by_original_request(m, b)[q].resolved_seed == t1.reqs[q].resolved_seed by {
            assert(t0.reqs.contains_key(from));
            if q != x.run {
                assert(t0.reqs.contains_key(q));
            }
        }
    }
    assert(reqs_aux_inputs_keyed(R::links(h.1.rule().words()), t1)) by {
        reveal(reqs_aux_inputs_keyed);
        assert forall|q: ReqId| #[trigger] t1.reqs.contains_key(q) implies aux_inputs_keyed(
            R::links(h.1.rule().words()),
            t1.reqs[q],
        ) by {
            assert(t0.reqs.contains_key(from));
            if q != x.run {
                assert(t0.reqs.contains_key(q));
            } else {
                lemma_brings_same(R::links(h.1.rule().words()), t0.reqs[from], line);
            }
        }
    }
    assert forall|q: ReqId| #[trigger] later_of(b, q).len() > 0 implies e.1.admitted().contains_key(
        q,
    ) && t1.reqs.contains_key(q) && !is_later(b, q) by {
        if q != c || from != c {
            assert(later_of(a, q).len() > 0);
        }
    }
}

// ---------------------------------------------------------------- The session
/// **A preemption links no step**, so it leaves what every such call leaves (`quiet_beside`).
pub(super) proof fn lemma_preempt_quiet<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, a: Preemption)
    requires
        t.before() && preempt_out(t, a),
    ensures
        quiet_beside(t),
{
    broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

    let (old, p) = (t.old, t.old.path.view());
    let d = old.path.startup().served().d();
    reveal(preempt_out);
    assert(path_state(p, d) && old.path.inv() && old.policy.inv(old.handle.name())) by {
        old.lemma_path_state();
        old.lemma_path_inv();
        old.lemma_engine_right();
        reveal(engine_right);
    }
    lemma_state(p, d);
    lemma_later_same(p);
    // No registered request has the new number, since theirs are all below the next one.
    let (r0, r1) = (old.handle.steps().requests(), t.new.handle.steps().requests());
    assert(!r0.reqs.contains_key(a.x.run)) by {
        lemma_preempt_number(t, a);
    }
    assert(reqs_later(r0, r1)) by {
        reveal(reqs_later);
    }
    reveal(quiet_beside);
}

/// **The new number is nobody's**: no client asked by it, no later run has it, and no request is
/// registered under it.
proof fn lemma_preempt_number<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, a: Preemption)
    requires
        t.before() && preempt_out(t, a),
    ensures
        ({
            let (e, p) = (t.old.delivery.emitter(), a.x.run);
            !e.submitted().contains_key(p) && !is_later(t.old.later(), p)
                && !t.old.handle.steps().requests().reqs.contains_key(p)
        }),
{
    let (e, p, l) = (t.old.delivery.emitter(), a.x.run, t.old.later());
    reveal(preempt_out);
    t.old.lemma_runs_right();
    t.old.lemma_requests_admitted();
    e.lemma_submitted(p);
    assert(!is_later(l, p)) by {
        reveal(runs_right);
        reveal(is_later);
    }
    assert(requests_admitted(e, t.old.handle, l));
    reveal(requests_admitted);
    lemma_by_runs(e.admitted(), l);
    reveal(reqs_admitted);
}

/// **What the lists say after a preemption**: the later runs, their delivered tokens, what each
/// client had when it was preempted, and who asked for what.
proof fn lemma_preempt_lists<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, a: Preemption)
    requires
        t.before() && preempt_out(t, a),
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
        requests_admitted(t.new.delivery.emitter(), t.new.handle, t.new.later()),
{
    let (old, new, c, x) = (t.old, t.new, a.c, a.x);
    let (h0, h1, e0, e1) = (old.handle, new.handle, old.delivery.emitter(), new.delivery.emitter());
    let (l, t0, t1, z) = (
        old.later(),
        h0.steps().requests(),
        h1.steps().requests(),
        old.stitched(t.w),
    );
    lemma_preempt_number(t, a);
    reveal(preempt_out);
    old.lemma_runs_right();
    old.lemma_delivered_matches_outputs();
    old.lemma_kept_noted();
    old.lemma_requests_admitted();
    new.delivery.lemma_emit::<L::Ops, R>(&h1.outputs(), &h1.rule(), h1.steps().schema(), z);
    e1.lemma_live_admitted::<L::Ops, R>(&h1.rule(), c);
    e0.lemma_submitted(c);
    e0.lemma_submitted(x.run);
    Emitter::lemma_submitted_same(&e0, &e1);
    let from = h0.steps().fact_of(a.from).req;
    assert(!is_later(l, c)) by {
        reveal(runs_right);
        reveal(is_later);
    }
    assert(is_of(l, c, from)) by {
        reveal(runs_right);
        reveal(is_later);
        if from != c {
            assert(h0.outputs().client_by_later_run().contains_key(from.0));
            let (d, k) = choose|d: ReqId, k: int|
                0 <= k < later_of(l, d).len() && (#[trigger] later_of(l, d)[k]).run == from;
            assert(ReqId(d.0) == d);
        }
    }
    // The chain of the new entry ends in the last step that the client kept.
    lemma_chain_rises(
        z.r.step_graph,
        old.links().input_edge,
        steps_kept(old.delivery.history(), c).last(),
    );
    let g = GoesOn { run: x.run.0, behind: a.step };
    assert(new.runs.now@ == old.runs.now@.insert(c.0, g));
    lemma_preempt_runs(
        (old.runs, h0.outputs().client_by_later_run(), e0.next_id()),
        (new.runs, h1.outputs().client_by_later_run(), e1.next_id()),
        may_resume(old.links()),
        e0.submitted(),
        c,
        x,
        g,
    );
    let line = t1.reqs[x.run];
    assert(t1.reqs == t0.reqs.insert(x.run, line));
    // What the engine keeps of the client is all that it kept, token for token.
    new.delivery.lemma_delivered_tokens_kept::<L::Ops, R>(
        &h1.outputs(),
        &h1.rule(),
        h1.steps().schema(),
        z,
        c,
    );
    assert(z.sem.codecs == old.path.startup().served().pe().codecs) by {
        reveal(ExecutionState::is_run);
    }
    reveal(input_tokens_mean);
    lemma_preempt_delivered(l, c, x, t0, t1, line, old.path.startup().served().pe().codecs);
    lemma_kept_noted_more(l, old.delivery.history(), c, x);
    lemma_preempt_admitted::<L::Ops, R, W>((e0, e1), (h0, h1), l, c, x, from, line);
}

/// **Every clause without a run holds after it.**
pub(super) proof fn lemma_preempt_state<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, a: Preemption)
    requires
        t.before() && preempt_out(t, a),
    ensures
        t.new.state_holds(),
{
    lemma_preempt_quiet::<P, L, R, F, B, K, W>(t, a);
    lemma_quiet_engine::<P, L, R, F, B, K, W>(t);
    lemma_quiet_written::<P, L, R, F, B, K, W>(t);
    lemma_quiet_feeds::<P, L, R, F, B, K, W>(t);
    lemma_quiet_request_buffers::<P, L, R, F, B, K, W>(t);
    lemma_quiet_own::<P, L, R, F, B, K, W>(t);
    lemma_quiet_copies::<P, L, R, F, B, K, W>(t);
    lemma_quiet_values::<P, L, R, F, B, K, W>(t);
    assert(t.new.fault is None) by {
        reveal(preempt_out);
    }
    lemma_quiet_caught_up::<P, L, R, F, B, K, W>(t);
    lemma_preempt_lists::<P, L, R, F, B, K, W>(t, a);
    assert(own_state(t.new)) by {
        reveal(preempt_out);
        reveal(ExecutionState::state_holds);
        lemma_same_places(t.old.delivery.emitter(), t.new.delivery.emitter());
        // Each client goes on from where it did before.
        Outputs::lemma_others_kept(&t.new.handle.outputs(), &t.old.handle.outputs(), ReqId(0));
        reveal(begun_right);
        reveal(ends_right);
        reveal(watermark_right);
        reveal(queue_right);
        reveal(places_right);
        reveal(gave_right);
    }
    assert(pass_positions_by_passes(t.new.handle, t.new.kinds@)) by {
        reveal(preempt_out);
        reveal(ExecutionState::state_holds);
        super::super::proved::pass_names::lemma_names_same(t.old.handle, t.new.handle);
        super::super::proved::pass_names::lemma_rows_go_on(
            (t.old.handle, t.new.handle),
            (t.old.kinds@, t.new.kinds@),
            None,
        );
    }
    reveal(preempt_out);
    reveal(ExecutionState::state_holds);
}

} // verus!
