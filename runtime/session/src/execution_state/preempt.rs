//! **A request is preempted and goes on later** (`ExecutionState::preempt`). What was delivered
//! stays delivered; the later run of its text has a number and a root of its own, takes in the
//! tokens that the client has, and produces the ones after them. Only one number runs for a client
//! at a time: its newest run.
//!
//! The session's clauses about deliveries and outputs are stated of the stitched run (`stitched`),
//! in which a client has one chain. If no request was preempted, that is the run itself.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "specifications: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::grown::lemma_grew_same;
use super::names::{ReqName, StepName};
use super::*;
#[cfg(verus_keep_ghost)]
use super::clauses::{delivery_right, engine_right};
#[cfg(verus_keep_ghost)]
use super::steps::{
    admit::request_admitted,
    preemption::{
        preempt_out, lemma_preempt_holds, lemma_preempt_right, lemma_not_preempted, Preemption,
    },
    run::SessionTransition,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::steps_kept;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::input_chain;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::{
    is_later, later_of, later_right, numbers_of, stitched, ResumedRun,
};
use coral_runtime_plugin::plugin::request_map::resumption::ResumedRuns;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::request_inputs::{
    by_original_request, lemma_by_runs, runs_apart,
};
#[cfg(verus_keep_ghost)]
use super::clauses::requests_admitted;
use coral_runtime_execution::session::control::{OpList, Outputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::one_more_asked;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::places::lemma_same_places;
use coral_runtime_output_streams::emit::Emitter;
use coral_runtime_execution::session::control::StepHandle;
use coral_runtime_execution::session::readouts::collect::ReadoutCalls;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::readouts_holds;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::AdmissionRecord;
use coral_runtime_plugin::plugin::{kept_leaves::KeptLeaves, Request};
use coral_runtime_plugin::plugin::step_rule::Deliveries;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::outputs_kept;
use coral_runtime_session_tables::lineage::LineageLog;
use coral_spec::model::eval::CodecEnv;
use coral_spec::serving::request::{ReqId, ReqInput};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use coral_spec::model::value::TensorDataV;

verus! {

/// Which run of a client's text goes on, and from where: what the host keeps of the later runs.
pub(crate) struct GoesOn {
    /// The number of the newest run.
    pub(crate) run: u64,
    /// The last step whose output the client has: after it the delivery sees the run's first token.
    pub(crate) behind: usize,
}

/// The later runs of the session. The engine keeps which client each one belongs to, with the
/// outputs (`Outputs::client_by_later_run`).
pub(crate) struct Runs {
    /// By the client's number.
    pub(crate) now: NumberMap<GoesOn>,
    /// All of them, for the proofs.
    pub(crate) later: Ghost<ResumedRuns>,
}

/// The later runs as the proofs of a submission read them: what the host has of them, all of them,
/// and which client each number belongs to, which the engine keeps.
pub(crate) ghost struct GhostResumptions {
    /// By the client's number.
    pub(crate) now: Map<u64, GoesOn>,
    /// All of them.
    pub(crate) later: ResumedRuns,
    /// For each later number, the number of its client.
    pub(crate) whose: Map<u64, u64>,
}

/// [`GhostResumptions`], made from its two parts.
pub(crate) open spec fn runs_view(r: Runs, whose: Map<u64, u64>) -> GhostResumptions {
    GhostResumptions { now: r.now@, later: r.later@, whose }
}

/// **A text may be run again under the rule at `l`**: its steps are fed their tokens, so the host
/// can give the ones that the client has, and its first output step takes in the prompt's last
/// token.
// verus-lint: allow(no-new-open-spec): two flags of the links, which `preempt` tests
pub open spec fn may_resume(l: LinksV) -> bool {
    l.fed && l.input_first
}

/// **What the emitter keeps of a request, found by the number of any of its runs**: a later run
/// asks for what its client's request asked for.
#[verifier::reject_recursive_types(S)]
#[verifier::reject_recursive_types(W)]
pub(crate) struct RequestsByRun<'s, S, W> {
    /// The live requests.
    pub(crate) emit: &'s Emitter<S, W>,
    /// Which client each later run goes on for.
    pub(crate) outs: &'s Outputs,
    /// The later runs, for the proofs.
    pub(crate) later: Ghost<ResumedRuns>,
}

/// The engine's list of the later numbers agrees with the proofs' later runs.
#[verifier::opaque]
pub(crate) open spec fn whose_right(whose: Map<u64, u64>, a: ResumedRuns) -> bool {
    &&& runs_apart(a)
    &&& forall|c: ReqId, k: int|
        0 <= k < later_of(a, c).len() ==> whose.contains_key((#[trigger] later_of(a, c)[k]).run.0)
            && whose[later_of(a, c)[k].run.0] == c.0
    &&& forall|p: u64| #[trigger] whose.contains_key(p) ==> is_later(a, ReqId(p))
}

impl<'s, S, W> RequestsByRun<'s, S, W> {
    /// What admission fixed, by the number of any run.
    pub(crate) open spec fn admitted(self) -> Map<ReqId, AdmissionRecord> {
        by_original_request(self.emit.admitted(), self.later@)
    }

    /// The emitter keeps its invariant, and the list of the later numbers is right.
    pub(crate) open spec fn right<O: OpList, R: StepRule<O, ReqState = S>>(self, rule: R) -> bool {
        self.emit.inv(&rule) && whose_right(self.outs.client_by_later_run(), self.later@)
    }

    /// What admission fixed for number `q` is what it fixed for the client of that number.
    proof fn lemma_admitted_of_client(self, q: ReqId)
        requires
            whose_right(self.outs.client_by_later_run(), self.later@),
        ensures
            self.emit.admitted().contains_key(self.outs.client(q)) ==> self.admitted().contains_key(
                q,
            ) && self.admitted()[q] == self.emit.admitted()[self.outs.client(q)],
    {
        let a = self.later@;
        reveal(whose_right);
        reveal(is_later);
        lemma_by_runs(self.emit.admitted(), a);
        assert(ReqId(q.0) == q);
        if self.outs.client_by_later_run().contains_key(q.0) {
            assert(is_later(a, q));
            let (d, k) = choose|d: ReqId, k: int|
                0 <= k < later_of(a, d).len() && (#[trigger] later_of(a, d)[k]).run == q;
            assert(d == self.outs.client(q));
        } else {
            assert(!is_later(a, q));
        }
    }

    /// What number `q` asked for, its resolved seed, and what its own leaves hold at each of its
    /// steps, while its client's request is served ([`Emitter::served_request`]).
    pub(crate) fn asked<O: OpList, R: StepRule<O, ReqState = S>>(&self, rule: &R, q: &ReqId) -> (a:
        Option<(&'s Request, u64, &'s KeptLeaves)>)
        requires
            self.right::<O, R>(*rule),
        ensures
            a matches Some(a) ==> self.admitted().contains_key(*q) && a.0.den()
                == self.admitted()[*q].input && a.1 == self.admitted()[*q].resolved_seed
                && rule.admits_ok(a.0.den()) && a.2.right::<O, R>(*rule, a.0.den(), a.1),
    {
        let c = self.outs.client_at(q);
        let emit: &'s Emitter<S, W> = self.emit;
        proof {
            self.lemma_admitted_of_client(*q);
            if emit.request_is_served(c) {
                emit.lemma_live_admitted::<O, R>(rule, c);
            }
        }
        emit.served_request::<O, R>(rule, &c)
    }

    /// The most steps that the chain of number `q` may have, while its client's request is served
    /// ([`Emitter::max_steps_of`]).
    pub(crate) fn most_steps_of<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: Ghost<R>,
        q: &ReqId,
    ) -> (n: Option<u64>)
        requires
            self.right::<O, R>(rule@),
        ensures
            n matches Some(n) ==> self.admitted().contains_key(*q) && n == rule@.max_steps(
                self.admitted()[*q].input,
            ),
    {
        let c = self.outs.client_at(q);
        proof {
            self.lemma_admitted_of_client(*q);
            if self.emit.request_is_served(c) {
                self.emit.lemma_live_admitted::<O, R>(&rule@, c);
            }
        }
        self.emit.max_steps_of::<O, R>(rule, &c)
    }
}

/// **What the host has of the later runs is what the proofs have**: a client that was preempted
/// runs by its newest number, after the step that gave its last output at that time, and each later
/// number belongs to one client. No client's own request has such a number. And only a rule whose
/// links allow it has any later runs (`allowed`: [`may_resume`]).
#[verifier::opaque]
pub(crate) open spec fn runs_right(
    r: Runs,
    whose: Map<u64, u64>,
    allowed: bool,
    asked: Map<ReqId, ReqInput>,
    next: u64,
) -> bool {
    &&& forall|c: ReqId| #[trigger] later_of(r.later@, c).len() > 0 ==> allowed
    &&& forall|c: ReqId| #[trigger]
        later_of(r.later@, c).len() > 0 ==> asked.contains_key(c) && r.now@.contains_key(c.0)
            && r.now@[c.0].run == later_of(r.later@, c).last().run.0 && r.now@[c.0].behind
            == later_of(r.later@, c).last().before.last().0
    &&& forall|c: u64| #[trigger] r.now@.contains_key(c) ==> later_of(r.later@, ReqId(c)).len() > 0
    &&& forall|c: ReqId, k: int|
        0 <= k < later_of(r.later@, c).len() ==> {
            let p = (#[trigger] later_of(r.later@, c)[k]).run;
            !asked.contains_key(p) && p.0 < next && whose.contains_key(p.0) && whose[p.0] == c.0
        }
    &&& forall|p: u64| #[trigger] whose.contains_key(p) ==> is_later(r.later@, ReqId(p))
}

/// **The tokens that a later run has to take in are its client's outputs**, one for one: what the
/// table says was delivered to the client under the run's number (`ReqLine::delivered`), and what
/// the client had when it was preempted. For a request that is no later run nothing was delivered
/// before it, so its first output is the first that its client gets.
#[verifier::opaque]
pub(crate) open spec fn delivered_matches_outputs(
    a: ResumedRuns,
    t: LineageLog,
    cx: CodecEnv,
) -> bool {
    &&& forall|q: ReqId| #[trigger]
        t.reqs.contains_key(q) && !is_later(a, q) ==> t.reqs[q].delivered.len() == 0
    &&& forall|c: ReqId, k: int|
        0 <= k < later_of(a, c).len() ==> {
            let x = #[trigger] later_of(a, c)[k];
            t.reqs.contains_key(x.run) ==> t.reqs[x.run].delivered.len() == x.outs.len() && forall|
                i: int,
            |
                0 <= i < x.outs.len() ==> x.outs[i].meaning(cx) == (
                #[trigger] t.reqs[x.run].delivered[i]).meaning(cx)
        }
}

/// No request was preempted.
#[verifier::opaque]
pub(crate) open spec fn none_preempted(r: Runs) -> bool {
    r.later@ == Map::<ReqId, Seq<ResumedRun>>::empty() && r.now@ == Map::<u64, GoesOn>::empty()
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// The later runs.
    pub(crate) open(in crate::execution_state) spec fn later(&self) -> ResumedRuns {
        self.runs.later@
    }

    /// [`GhostResumptions`] of this session.
    pub(crate) open(in crate::execution_state) spec fn resumptions(&self) -> GhostResumptions {
        runs_view(self.runs, self.handle.outputs().client_by_later_run())
    }

    /// The run `w` as the rule's log speaks of it.
    pub(crate) open(in crate::execution_state) spec fn stitched(&self, w: Served) -> Served {
        stitched(w, self.links(), self.later())
    }

    /// The later runs of request `c`, by their numbers.
    // verus-lint: allow(no-new-open-spec): open to the checked execution's own proofs alone
    pub open(in crate::execution_state) spec fn runs_of(&self, c: ReqId) -> Seq<ReqId> {
        numbers_of(self.later(), c)
    }

    /// **The one number that runs for client `c`**: its newest run.
    // verus-lint: allow(no-new-open-spec): open to the checked execution's own proofs alone
    pub open(in crate::execution_state) spec fn run_for(&self, c: ReqId) -> ReqId {
        if self.runs_of(c).len() > 0 {
            self.runs_of(c).last()
        } else {
            c
        }
    }

    /// **What `preempt` promises from the state `old`**: nothing is delivered, nobody is asked
    /// anything, no step runs, and every request is served as before. If it returns a root, that is
    /// the root of a new run of the request's text, under a number that nobody has: from then on it
    /// alone runs for the client, and it has every output that the client's request kept. `None`:
    /// nothing changed.
    #[verifier::opaque]
    pub open(super) spec fn preempt_right(
        &self,
        old: &Self,
        q: ReqName,
        r: Option<StepName>,
    ) -> bool {
        &&& self.holds() && self.grew(old) && self.same_clients(old) && self.in_flight()
            == old.in_flight() && self.no_new_step(old)
        &&& match r {
            None => forall|c: ReqId| #[trigger] self.runs_of(c) == old.runs_of(c),
            Some(root) => {
                let c = ReqId(q.number);
                &&& q.session == old.number() && old.live(c) && old.reads.waits().count(c) == 0
                &&& outputs_kept(old.history(), c).len() > 0 && may_resume(old.links())
                &&& self.step(root) matches Some(f) && {
                    &&& f.step is None && self.run_for(c) == f.req && self.runs_of(c)
                        == old.runs_of(c).push(f.req)
                    &&& !old.submitted().contains_key(f.req) && forall|d: ReqId|
                        !(#[trigger] old.runs_of(d)).contains(f.req)
                    &&& later_of(self.later(), c).last().outs == outputs_kept(old.history(), c)
                    &&& forall|d: ReqId| d != c ==> #[trigger] self.runs_of(d) == old.runs_of(d)
                }
            },
        }
    }

    /// The number under which the outputs of request `q` stand, and by which the session names it:
    /// the client's for a later run of its text, and `q` itself for every other request.
    // verus-lint: allow(no-new-open-spec): open to the checked execution's own proofs alone
    pub open(in crate::execution_state) spec fn client(&self, q: ReqId) -> ReqId {
        self.handle.outputs().client(q)
    }

    /// The call may do nothing and return `None`.
    proof fn lemma_none_preempted(&self, q: ReqName)
        requires
            self.holds(),
        ensures
            self.preempt_right(self, q, None),
    {
        lemma_grew_same(*self);
        reveal(ExecutionState::preempt_right);
    }

    /// What the call uses of the invariant.
    proof fn lemma_preempt_ground(&self, w: Served)
        requires
            self.holds() && self.is_run(w),
        ensures
            self.handle.inv() && readouts_holds(self.reads) && self.delivery.links()
                == self.links(),
            self.own.right() && forall|n: u64|
                self.reads.collected() as nat <= n
                    ==> #[trigger] self.own.drivers().frontiers_at_most(n),
            self.delivery.emitter().next_id() >= self.handle.steps().next_req(),
            self.delivery.inv(
                &self.handle.outputs(),
                &self.handle.rule(),
                self.handle.steps().schema(),
                self.stitched(w),
            ),
    {
        assert(self.run_holds(w));
        self.lemma_engine_right();
        self.lemma_readouts_holds();
        self.lemma_own_right();
        self.lemma_requests_admitted();
        reveal(ExecutionState::run_holds);
        reveal(engine_right);
        reveal(delivery_right);
        reveal(requests_admitted);
        self.delivery.lemma_own_links::<L::Ops, R>(
            &self.handle.outputs(),
            &self.handle.rule(),
            self.handle.steps().schema(),
            self.stitched(w),
        );
    }

    /// **Request `q` is preempted**: returns the root of a later run of its text, or `None`, and
    /// then everything is as it was: an output of it is in flight, it has produced no token yet, it
    /// is over, or the rule does not allow it (`may_resume`). `root`: that of the run that it has
    /// now, from which the later one takes its text, its seed and what it brought. That run is then
    /// over: its number is refused from then on.
    pub(super) fn preempt(&mut self, q: ReqName, root: StepName) -> (r: Option<StepName>)
        requires
            old(self).holds(),
        ensures
            final(self).preempt_right(&*old(self), q, r),
    {
        let ghost old = *self;
        let ghost w = self.lemma_a_run();
        let ghost n = self.reads.collected() as nat;
        proof {
            // For every place where it gives up before it changed anything.
            self.lemma_none_preempted(q);
            self.lemma_preempt_ground(w);
        }
        let c = ReqId(q.number);
        let l = self.delivery.links_ref();
        let may = l.fed && l.input_first;
        if q.session != self.session_num || self.fault.is_some() || !may
            || !self.delivery.emit_ref().is_live(&c) || ReadoutCalls::waits_for(&self.reads, &c) {
            return None;
        }
        let from = self.token_of(root)?;
        let was = self.handle.request_of(&from)?;
        let newest = match self.client_of(was.0) {
            Some(d) => d == c.0,
            None => false,
        };
        if !newest {
            return None;
        }
        // It goes on after the last step that it kept, and from no other: the outputs that it may
        // go on from say so.

        let (delivered, step) = self.handle.delivered_tokens_of(&c)?;
        let from_there = match self.handle.goes_on_from(&c) {
            Some(s) => s == step,
            None => false,
        };
        if delivered.is_empty() || !from_there {
            return None;
        }
        // The library's stores know a run by its own number, and need a place for one more.

        if !self.own.has_room() {
            return None;
        }
        let ghost delivered_tokens = delivered@;
        let made = self.handle.resume_run(
            &mut self.delivery,
            &from,
            delivered,
            Ghost(old.stitched(w)),
        );
        let Some((p, first)) = made else {
            proof {
                let t = SessionTransition { old, new: *self, w, w2: w };
                lemma_same_places(old.delivery.emitter(), self.delivery.emitter());
                assert(one_more_asked(
                    old.delivery.emitter().admitted(),
                    self.delivery.emitter().admitted(),
                    old.delivery.emitter().next_id(),
                    old.handle.steps().requests(),
                    self.handle.steps().requests(),
                )) by {
                    reveal(one_more_asked);
                }
                assert(request_admitted(t)) by {
                    reveal(request_admitted);
                }
                lemma_not_preempted::<P, L, R, F, B, K, W>(t, q);
            }
            return None;
        };
        self.enter_stores(p.0, Ghost(n));
        self.release_store_places(was.0, Ghost(n));
        let ghost x = ResumedRun {
            run: p,
            before: input_chain(
                old.stitched(w).r,
                old.links(),
                steps_kept(old.history(), c).last(),
            ),
            outs: outputs_kept(old.history(), c),
        };
        self.runs.now.insert(c.0, GoesOn { run: p.0, behind: step });
        proof {
            self.runs.later@ = old.later().insert(c, later_of(old.later(), c).push(x));
            let t = SessionTransition { old, new: *self, w, w2: w };
            let a = Preemption { c, from, first, delivered: delivered_tokens, step, x };
            old.delivery.lemma_delivered_tokens_kept::<L::Ops, R>(
                &old.handle.outputs(),
                &old.handle.rule(),
                old.handle.steps().schema(),
                old.stitched(w),
                c,
            );
            assert(preempt_out(t, a)) by {
                reveal(preempt_out);
            }
            lemma_preempt_holds::<P, L, R, F, B, K, W>(t, a);
        }
        let r = self.step_name(&first);
        proof {
            lemma_preempt_right::<P, L, R, F, B, K, W>(
                SessionTransition { old, new: *self, w, w2: w },
                Preemption { c, from, first, delivered: delivered_tokens, step, x },
                q,
                r,
            );
        }
        Some(r)
    }

    /// The number that runs for client `c`: its newest run's, or its own.
    pub(super) fn run_of(&self, c: u64) -> (n: u64) {
        match self.runs.now.get(&c) {
            Some(x) => x.run,
            None => c,
        }
    }

    /// Client `c`, which the list gives for number `n` (or `n` itself where it gives none), runs by
    /// its newest run, or by its own number where it has no later run; and in that case the number
    /// is `n`.
    proof fn lemma_client_of(&self, n: u64, c: u64)
        requires
            self.holds(),
            ReqId(c) == self.handle.outputs().client(ReqId(n)),
        ensures
            self.runs.now@.contains_key(c) ==> self.run_for(ReqId(c)) == ReqId(
                self.runs.now@[c].run,
            ),
            !self.runs.now@.contains_key(c) ==> self.run_for(ReqId(c)) == ReqId(c) && c == n,
    {
        let (r, a, whose) = (
            self.runs,
            self.runs.later@,
            self.handle.outputs().client_by_later_run(),
        );
        self.lemma_runs_right();
        reveal(runs_right);
        reveal(is_later);
        if whose.contains_key(n) {
            assert(is_later(a, ReqId(n)));
            let (d, k) = choose|d: ReqId, k: int|
                0 <= k < later_of(a, d).len() && (#[trigger] later_of(a, d)[k]).run == ReqId(n);
            assert(whose[later_of(a, d)[k].run.0] == d.0);
            assert(ReqId(c) == d && r.now@.contains_key(c));
        }
        if r.now@.contains_key(c) {
            let s = later_of(a, ReqId(c));
            assert(s.len() > 0 && numbers_of(a, ReqId(c)).last() == s.last().run);
        } else {
            assert(later_of(a, ReqId(c)).len() == 0);
        }
    }

    /// **Whether the client of the run that `root` begins has an output**: one in flight, one that
    /// came back and waits, or a delivered one that its steps go on from. It is `true` also where
    /// there is no client.
    pub(super) fn has_an_output(&self, n: StepName, root: &StepHandle) -> (b: bool)
        requires
            self.holds(),
            n.session == self.session_num && root.place() == (n.slot as nat, n.generation),
        ensures
            self.has_output(n) ==> b,
    {
        let ghost w = self.lemma_a_run();
        proof {
            reveal(ExecutionState::has_output);
            self.lemma_preempt_ground(w);
            self.lemma_step_of(n, *root);
        }
        let Some(run) = self.handle.request_of(root) else {
            return true;
        };
        let Some(c) = self.client_of(run.0) else {
            return true;
        };
        let c = ReqId(c);
        ReadoutCalls::waits_for(&self.reads, &c) || self.handle.goes_on_from(&c).is_some()
    }

    /// The client for whom run `n` runs. `None`: its client is over, or a newer run took the place
    /// of `n`.
    pub(super) fn client_of(&self, n: u64) -> (c: Option<u64>)
        requires
            self.holds(),
        ensures
            c matches Some(c) ==> self.live(ReqId(c)) && self.run_for(ReqId(c)) == ReqId(n)
                && self.client(ReqId(n)) == ReqId(c),
    {
        let c = self.handle.client_of(&ReqId(n)).0;
        proof {
            self.lemma_client_of(n, c);
        }
        if !self.delivery.emit_ref().is_live(&ReqId(c)) {
            return None;
        }
        match self.runs.now.get(&c) {
            Some(x) => if x.run == n {
                Some(c)
            } else {
                None
            },
            None => Some(c),
        }
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// What the emitter keeps of the requests, found by the number of any run.
    pub(crate) open(in crate::execution_state) spec fn spec_requests_by_run(&self) -> RequestsByRun<
        '_,
        R::ReqState,
        W,
    > {
        RequestsByRun {
            emit: &self.delivery.emitter(),
            outs: &self.handle.outputs(),
            later: self.runs.later,
        }
    }

    /// `spec_requests_by_run`, for running code.
    pub(super) fn requests_by_run(&self) -> (r: RequestsByRun<'_, R::ReqState, W>)
        ensures
            r == self.spec_requests_by_run(),
    {
        requests_by_run_of(&self.delivery, &self.handle, Ghost(self.later()))
    }

    /// The list of the later numbers is right.
    pub(in crate::execution_state) proof fn lemma_whose_right(&self)
        requires
            self.state_holds(),
        ensures
            whose_right(self.handle.outputs().client_by_later_run(), self.later()),
    {
        self.lemma_runs_right();
        self.lemma_requests_admitted();
        reveal(runs_right);
        reveal(whose_right);
        reveal(requests_admitted);
    }
}

/// `requests_by_run`, from only the two parts of the session that it reads, so the others may be
/// written meanwhile.
pub(super) fn requests_by_run_of<'s, O: OpList, R: StepRule<O>, W>(
    d: &'s Delivery<R::ReqState, W>,
    h: &'s EngineHandle<O, R>,
    later: Ghost<ResumedRuns>,
) -> (r: RequestsByRun<'s, R::ReqState, W>)
    ensures
        r == (RequestsByRun { emit: &d.emitter(), outs: &h.outputs(), later }),
{
    RequestsByRun { emit: d.emit_ref(), outs: h.outputs_ref(), later }
}

impl Runs {
    /// No later runs.
    pub(crate) fn none() -> (r: Self)
        ensures
            none_preempted(r),
    {
        proof {
            reveal(none_preempted);
        }
        Runs { now: NumberMap::new(), later: Ghost(Map::empty()) }
    }
}

} // verus!
