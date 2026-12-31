//! **What preempting a request shows** ([`ExecutionState::preempt`]): one more later run of its
//! text is registered, under a number that nobody has. No request is let in or ended, nothing is
//! delivered, and no step runs.
//!
//! | Lemma | A false run that it refuses |
//! | --- | --- |
//! | `lemma_preempt_state` | the later run asks for another text than its client did, or a second client has its number |
//! | `lemma_preempt_run` | the later run is said to stand behind an output that was not delivered to its client |
//! | `lemma_preempt_right` | the root is of the run that was preempted |
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
use super::super::names::{ReqName, StepName};
use super::super::preempt::GoesOn;
#[cfg(verus_keep_ghost)]
use super::super::preempt::{may_resume, runs_right};
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::{grown::lemma_grew_same, has_run::lemma_has_run};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::said::input_tokens_mean;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use super::{
    admit::{lemma_admit_holds, request_admitted},
    preemption_run::lemma_preempt_run,
    preemption_state::{lemma_preempt_quiet, lemma_preempt_state},
    quiet::quiet_beside,
    run::lemma_holds_from_one,
};
use super::run::SessionTransition;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::{answer::terms_of, one_more_asked};
use coral_runtime_execution::session::control::StepHandle;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{input_tokens_of, is_root_of, register_req};
use coral_runtime_plugin::plugin::request_map::resumption::ResumedRun;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::{later_of, numbers_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{outputs_kept, steps_kept};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::input_chain;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use coral_spec::serving::request::ReqId;
use vstd::prelude::*;

verus! {

/// Which request was preempted, and the later run that goes on for it.
pub(crate) ghost struct Preemption {
    /// The client's request.
    pub(crate) c: ReqId,
    /// The root of the run that it had.
    pub(crate) from: StepHandle,
    /// The root of the later run.
    pub(crate) first: StepHandle,
    /// The tokens delivered to the client, in the form of input tokens.
    pub(crate) delivered: Seq<u8>,
    /// The step that gave the last output that the client has.
    pub(crate) step: usize,
    /// The later run, as the proofs have it.
    pub(crate) x: ResumedRun,
}

/// **What the call did**, in the words of `EngineHandle::resume_run` and of its own checks.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn preempt_out<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, a: Preemption) -> bool {
    let (h0, h1, d0, d1) = (t.old.handle, t.new.handle, t.old.delivery, t.new.delivery);
    let (e0, e1, l0, l1, p) = (d0.emitter(), d1.emitter(), h0.steps(), h1.steps(), a.x.run);
    &&& t.new == (ExecutionState {
        handle: h1,
        delivery: d1,
        own: t.new.own,
        runs: t.new.runs,
        ..t.old
    })
    &&& own_quiet(
        t.old.own,
        t.new.own,
        (t.old.reads.collected() as nat, t.old.reads.collected() as nat),
    )
    // The call is allowed: the session goes on, no output of the request is in flight or waits, its
    // rule allows it, and the root is that of its newest run.
    &&& t.old.fault is None && e0.request_is_served(a.c) && t.old.reads.waits().count(a.c) == 0
        && may_resume(t.old.links())
    &&& l0.fact(a.from) matches Some(f) && f.step is None && t.old.run_for(a.c) == f.req
        && h0.outputs().client(f.req) == a.c && l0.requests().reqs.contains_key(
        f.req,
    )
    // The engine: one request more, which asks what the old run did, and has the delivered tokens.
    &&& h1.inv() && h1.name() == h0.name() && h1.states_name() == h0.states_name() && h1.rule()
        == h0.rule() && h1.pages() == h0.pages() && h1.broken() == h0.broken()
    &&& h1.chain_stores() == h0.chain_stores() && h1.issuer() == h0.issuer()
    &&& l1.same_steps(l0) && l1.ledger() == l0.ledger() && l1.names() == l0.names()
        && l1.all_steps_unchanged(l0) && l1.next_req() == p.0 + 1
    &&& ({
        let r = l0.requests().reqs[l0.fact_of(a.from).req];
        l1.requests() == register_req(
            l0.requests(),
            p,
            r.tokens,
            r.input,
            r.resolved_seed,
            r.aux_inputs,
            input_tokens_of(l0.schema(), a.delivered),
        )
    })
    &&& is_root_of(l1, a.first, p, l0.fact_of(a.from).input) && l1.fact_of(a.first).delivered
        == a.delivered
    // What requests go on from is unchanged. The delivered tokens are what the engine keeps of the
    // client, and the client goes on from one step.
    &&& h1.outputs().table() == h0.outputs().table() && h1.outputs().said() == h0.outputs().said()
        && h1.outputs().client_by_later_run() == h0.outputs().client_by_later_run().insert(
        p.0,
        a.c.0,
    )
    &&& h0.outputs().said().contains_key(a.c.0) && h0.outputs().said()[a.c.0].input_tokens@
        == a.delivered && h0.outputs().said()[a.c.0].step == a.step && a.delivered.len() > 0
    &&& h0.outputs().table().contains_key(a.c.0) && h0.outputs().table()[a.c.0]@.len() == 1
        && h0.outputs().table()[a.c.0]@[0].step
        == a.step
    // That step is the last one that it kept.
    &&& steps_kept(d0.history(), a.c).len() > 0 && steps_kept(d0.history(), a.c).last() == StepId(
        a.step as nat,
    )
    // The queues: a number was drawn, and nothing else.
    &&& d1.inv(&h1.outputs(), &h1.rule(), l1.schema(), t.old.stitched(t.w)) && d1.history()
        == d0.history() && e1.extends(&e0) && e1.admitted() == e0.admitted()
    &&& p.0 == e0.next_id() && p.0 < u64::MAX && !e0.admitted().contains_key(p) && e1.next_id()
        >= l1.next_req()
    &&& e1.numbers() == e0.numbers() && e1.gate() == e0.gate() && e1.emitter_id() == e0.emitter_id()
        && terms_of(e1, h1) == terms_of(e0, h0)
    &&& forall|q: ReqId| #[trigger] e1.request_is_served(q) == e0.request_is_served(q)
    &&& forall|q: ReqId| #[trigger] e1.reserved_places(q) == e0.reserved_places(q)
    &&& forall|q: ReqId| #[trigger] e1.end_of(q) == e0.end_of(q)
    &&& forall|q: ReqId| #[trigger] e1.sent_to(q) == e0.sent_to(q)
    &&& forall|q: ReqId| #[trigger]
        e1.released_items_id(q) == e0.released_items_id(
            q,
        )
    // The list of the later runs.
    &&& a.x.before == input_chain(
        t.old.stitched(t.w).r,
        t.old.links(),
        steps_kept(d0.history(), a.c).last(),
    ) && a.x.outs == outputs_kept(d0.history(), a.c)
    &&& t.new.runs.now@ == t.old.runs.now@.insert(a.c.0, GoesOn { run: p.0, behind: a.step })
    &&& t.new.runs.later@ == t.old.runs.later@.insert(
        a.c,
        later_of(t.old.runs.later@, a.c).push(a.x),
    )
}

/// **It keeps the invariant.**
pub(in crate::execution_state) proof fn lemma_preempt_holds<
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
        t.new.holds(),
{
    lemma_preempt_state::<P, L, R, F, B, K, W>(t, a);
    lemma_has_run(t.new);
    let w2 = choose|w2: Served| #[trigger] t.new.is_run(w2);
    let t2 = SessionTransition { w2, ..t };
    assert(preempt_out(t2, a)) by {
        reveal(preempt_out);
    }
    lemma_preempt_run::<P, L, R, F, B, K, W>(t2, a);
    lemma_holds_from_one::<P, L, R, F, B, K, W>(t.new, w2);
}

/// **The session is a later state of itself**: one more request is registered, and a number was
/// drawn.
proof fn lemma_preempt_grew<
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
        t.new.grew(&t.old),
{
    lemma_grew_same(t.old);
    lemma_preempt_quiet::<P, L, R, F, B, K, W>(t, a);
    reveal(preempt_out);
    reveal(quiet_beside);
}

/// **It is what the call promises** (`ExecutionState::preempt_right`).
pub(in crate::execution_state) proof fn lemma_preempt_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, a: Preemption, q: ReqName, r: StepName)
    requires
        t.before() && preempt_out(t, a) && t.new.holds() && a.c == ReqId(q.number) && q.session
            == t.old.number() && t.new.step_name_right(a.first, r),
    ensures
        t.new.preempt_right(&t.old, q, Some(r)),
{
    let (old, new, c, p) = (t.old, t.new, a.c, a.x.run);
    let (e0, e1, l0, l1) = (
        old.delivery.emitter(),
        new.delivery.emitter(),
        old.handle.steps(),
        new.handle.steps(),
    );
    lemma_preempt_grew::<P, L, R, F, B, K, W>(t, a);
    reveal(preempt_out);
    Emitter::lemma_submitted_same(&e0, &e1);
    e0.lemma_submitted(p);
    assert(new.same_clients(&old)) by {
        assert forall|d: ReqId| #[trigger] new.live(d) == old.live(d) by {
            assert(e1.request_is_served(d) == e0.request_is_served(d));
        }
    }
    // What was delivered to the client is what the request kept, and that is not empty.
    assert(outputs_kept(old.history(), c).len() > 0) by {
        assert(old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
        reveal(delivery_right);
        old.delivery.lemma_delivered_tokens_kept::<L::Ops, R>(
            &old.handle.outputs(),
            &old.handle.rule(),
            l0.schema(),
            old.stitched(t.w),
            c,
        );
        reveal(input_tokens_mean);
        vstd::arithmetic::mul::lemma_mul_basics(l0.schema().input_form.width as int);
    }
    new.lemma_named(a.first, r);
    let (m0, m1) = (old.runs.later@, new.runs.later@);
    assert(later_of(m1, c) == later_of(m0, c).push(a.x));
    assert(numbers_of(m1, c) =~= numbers_of(m0, c).push(p));
    assert(numbers_of(m1, c).last() == p);
    assert forall|d: ReqId| d != c implies #[trigger] new.runs_of(d) == old.runs_of(d) by {
        assert(later_of(m1, d) == later_of(m0, d));
    }
    assert forall|d: ReqId| !(#[trigger] old.runs_of(d)).contains(p) by {
        assert(runs_right(
            old.runs,
            old.handle.outputs().client_by_later_run(),
            may_resume(old.links()),
            e0.submitted(),
            e0.next_id(),
        )) by {
            reveal(ExecutionState::state_holds);
        }
        reveal(runs_right);
        if old.runs_of(d).contains(p) {
            let k = choose|k: int| 0 <= k < numbers_of(m0, d).len() && numbers_of(m0, d)[k] == p;
            assert(later_of(m0, d)[k].run == p);
        }
    }
    reveal(ExecutionState::preempt_right);
}

/// The call gave up, before or after it drew a number, and all requests have what they had.
pub(in crate::execution_state) proof fn lemma_not_preempted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, q: ReqName)
    requires
        t.before() && request_admitted(t),
        t.new == (ExecutionState { delivery: t.new.delivery, own: t.new.own, ..t.old }),
        t.new.delivery.emitter().admitted() == t.old.delivery.emitter().admitted()
            && t.new.delivery.history() == t.old.delivery.history(),
        forall|q: ReqId| #[trigger]
            t.new.delivery.emitter().request_is_served(q)
                == t.old.delivery.emitter().request_is_served(q),
    ensures
        t.new.preempt_right(&t.old, q, None),
{
    lemma_admit_holds::<P, L, R, F, B, K, W>(t);
    Emitter::lemma_submitted_same(&t.old.delivery.emitter(), &t.new.delivery.emitter());
    assert forall|d: ReqId| #[trigger] t.new.live(d) == t.old.live(d) by {
        assert(t.new.delivery.emitter().request_is_served(d)
            == t.old.delivery.emitter().request_is_served(d));
    }
    reveal(ExecutionState::preempt_right);
}

} // verus!
