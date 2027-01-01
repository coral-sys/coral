//! **What the batched requests of a request that was computed again give**
//! ([`ExecutionState::lemma_later_batched_requests`]): the first new token at the step that takes
//! in the last of the tokens that the client has, and each further token after that one. No output
//! at its input or at a token told before is read. The lineage says this of each link, by what the
//! run still owes. That a batched request is of the client's newest run is looked up for each one
//! (`newest_batched_requests`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::clauses::{engine_right, lemma_run_asked, requests_admitted, requests_right};
#[cfg(verus_keep_ghost)]
use super::super::proved::readouts_noted::lemma_links_are;
use super::super::preempt::GhostResumptions;
#[cfg(verus_keep_ghost)]
use super::super::preempt::{may_resume, runs_right, delivered_matches_outputs};
#[cfg(verus_keep_ghost)]
use super::super::theorem::lemma_emitter_kept;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::linked::later_batched_requests;
use super::parts::BatchedRequestEnds;
#[cfg(verus_keep_ghost)]
use super::parts::stages_match_link;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    rows::{lemma_next_first, lemma_next_parent, link_ready, next_are},
    writes::ready,
};
use coral_runtime_execution::session::control::{
    rows::{InvocationPart, BatchedRequestNumbers},
    writes::ResolvedBatchedRequests,
    LinkInputs, CallRefusal,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{request_table::lemma_table_drawn, steps_took::steps_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::feeds_input_tokens;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::{
    is_later, later_at, later_of, later_right, numbers_of,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
use coral_spec::serving::request::Served;
use vstd::prelude::*;

verus! {

/// **Each batched request of a later run is of its client's newest one, and takes tokens in.** An
/// older run was preempted, so it runs no more. And a rule that lets a request run again feeds each
/// token.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn newest_batched_requests(
    r: GhostResumptions,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
) -> bool {
    forall|i: int|
        0 <= i < xs.len() && r.whose.contains_key((#[trigger] xs[i]).steps.req.0) ==> {
            let c = r.whose[xs[i].steps.req.0];
            r.now.contains_key(c) && r.now[c].run == xs[i].steps.req.0 && !(
            parts[i].link.take is Parent)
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
    /// **Checks each batched request against its client.** Refused as `NotLive`: one of a run that
    /// a newer run replaced, and one whose client is over. Refused as `BadBinding`: one of a later
    /// run that takes no token in, for such a one may follow any step of its run, and the client's
    /// request has another step at the places of the delivered tokens.
    pub(in crate::execution_state) fn newest(
        &self,
        parts: &[InvocationPart<'_>],
        xs: &[BatchedRequestNumbers],
    ) -> (r: Result<(), CallRefusal>)
        requires
            self.holds() && parts@.len() == xs@.len(),
        ensures
            r is Ok ==> newest_batched_requests(self.resumptions(), parts@, xs@),
            r matches Err(why) ==> why is NotLive || why is BadBinding,
    {
        proof {
            reveal(newest_batched_requests);
        }
        let mut i: usize = 0;
        while i < xs.len()
            invariant
                self.holds() && i <= xs@.len() == parts@.len(),
                newest_batched_requests(self.resumptions(), parts@, xs@.take(i as int)),
            decreases xs@.len() - i,
        {
            let n = xs[i].steps.req.0;
            match self.client_of(n) {
                Some(c) => {
                    proof {
                        self.lemma_newest(n, c);
                    }
                },
                None => return Err(CallRefusal::NotLive),
            }
            if matches!(parts[i].link.take, LinkInputs::Parent) && self.handle.later_for(
                n,
            ).is_some() {
                return Err(CallRefusal::BadBinding);
            }
            proof {
                assert(xs@.take(i + 1) =~= xs@.take(i as int).push(xs@[i as int]));
                reveal(newest_batched_requests);
                assert forall|j: int| 0 <= j < i implies xs@.take(i + 1)[j] == #[trigger] xs@.take(
                    i as int,
                )[j] by {}
            }
            i += 1;
        }
        proof {
            assert(xs@.take(xs@.len() as int) =~= xs@);
        }
        Ok(())
    }

    /// The client that `client_of` gives for number `n` is the one of that run, and the run is its
    /// newest.
    proof fn lemma_newest(&self, n: u64, c: u64)
        requires
            self.holds() && self.live(ReqId(c)) && self.run_for(ReqId(c)) == ReqId(n),
        ensures
            self.handle.outputs().client_by_later_run().contains_key(n) ==> ({
                let d = self.handle.outputs().client_by_later_run()[n];
                self.runs.now@.contains_key(d) && self.runs.now@[d].run == n
            }),
    {
        let (whose, a, emit) = (
            self.handle.outputs().client_by_later_run(),
            self.runs.later@,
            self.delivery.emitter(),
        );
        assert(runs_right(
            self.runs,
            whose,
            may_resume(self.links()),
            emit.submitted(),
            emit.next_id(),
        )) by {
            self.lemma_runs_right();
        }
        assert(emit.submitted().contains_key(ReqId(c))) by {
            lemma_emitter_kept(*self);
            emit.lemma_live_admitted::<L::Ops, R>(&self.path.startup().step_rule(), ReqId(c));
            emit.lemma_submitted(ReqId(c));
        }
        reveal(runs_right);
        reveal(is_later);
        let s = later_of(a, ReqId(c));
        if s.len() > 0 {
            assert(numbers_of(a, ReqId(c)).last() == s.last().run);
        } else if whose.contains_key(n) {
            assert(is_later(a, ReqId(n)));
            let (d, k) = choose|d: ReqId, k: int|
                0 <= k < later_of(a, d).len() && (#[trigger] later_of(a, d)[k]).run == ReqId(n);
            assert(!emit.submitted().contains_key(later_of(a, d)[k].run));
        }
    }

    /// **How many steps come before the tokens that newest run `p` of client `c` gives**: those of
    /// the input and of the delivered tokens, except the last. `delivered_matches_outputs` gives
    /// the delivered tokens, and the later run's note gives the input.
    proof fn lemma_delivered_before(&self, w: Served, p: ReqId, c: ReqId)
        requires
            self.holds() && self.is_run(w),
            self.handle.outputs().client_by_later_run().contains_key(p.0)
                && self.handle.outputs().client_by_later_run()[p.0] == c.0
                && self.runs.now@.contains_key(c.0) && self.runs.now@[c.0].run == p.0,
            self.handle.steps().requests().reqs.contains_key(p),
        ensures
            ({
                let (x, q) = (
                    later_of(self.runs.later@, c).last(),
                    self.handle.steps().requests().reqs[p],
                );
                q.delivered.len() > 0 && x.before.len() + 1 == q.tokens.len() + q.delivered.len()
            }),
            may_resume(self.links()),
    {
        let (a, t, l) = (self.runs.later@, self.handle.steps().requests(), self.links());
        let (s, emit) = (later_of(a, c), self.delivery.emitter());
        let (k, x) = (s.len() - 1, s.last());
        assert(self.run_holds(w));
        assert(runs_right(
            self.runs,
            self.handle.outputs().client_by_later_run(),
            may_resume(l),
            emit.submitted(),
            emit.next_id(),
        ) && delivered_matches_outputs(a, t, self.path.startup().served().pe().codecs)
            && requests_admitted(emit, self.handle, a) && self.handle.inv()) by {
            self.lemma_runs_right();
            self.lemma_delivered_matches_outputs();
            self.lemma_requests_admitted();
            self.lemma_engine_right();
            reveal(engine_right);
        }
        assert(s.len() > 0 && x.run == p) by {
            reveal(runs_right);
        }
        assert(t.reqs[p].delivered.len() == x.outs.len()) by {
            reveal(delivered_matches_outputs);
            assert(s[k].run == p);
        }
        lemma_run_asked(emit, self.handle, a, c, k);
        assert(later_at(w, l, a, c, k)) by {
            reveal(ExecutionState::run_holds);
            reveal(later_right);
        }
        reveal(later_at);
        assert(w.m[c].input == t.reqs[c].input) by {
            assert(requests_right(self.handle.steps(), w, self.path.startup().step_rule())) by {
                reveal(ExecutionState::run_holds);
            }
            reveal(requests_right);
            reveal(steps_right);
            lemma_table_drawn(w, l, t);
        }
        self.handle.lemma_steps();
        self.handle.steps().lemma_rows_counted(p);
        assert(may_resume(l)) by {
            reveal(runs_right);
        }
    }

    /// **What the batched requests of later runs give** (`later_batched_requests`), before the
    /// record is linked.
    pub(in crate::execution_state) proof fn lemma_later_batched_requests(
        &self,
        w: Served,
        parts: Seq<InvocationPart>,
        x: ResolvedBatchedRequests,
        ends: Seq<BatchedRequestEnds>,
    )
        requires
            self.holds() && self.is_run(w),
            ready(self.handle, parts, x) && ends.len() == parts.len(),
            forall|i: int|
                0 <= i < parts.len() ==> stages_match_link(
                    self.handle.steps(),
                    (#[trigger] parts[i]).link,
                    self.links(),
                    ends[i],
                ),
            newest_batched_requests(self.resumptions(), parts, x.requests@),
        ensures
            later_batched_requests(self.resumptions(), parts, x.requests@, ends),
    {
        let (r, xs, d) = (self.resumptions(), x.requests@, self.handle.steps());
        assert(self.handle.inv()) by {
            self.lemma_engine_right();
            reveal(engine_right);
        }
        self.handle.lemma_steps();
        lemma_links_are(*self);
        assert forall|i: int|
            0 <= i < xs.len() && r.whose.contains_key((#[trigger] xs[i]).steps.req.0) implies ({
            let (c, g, at) = (
                r.whose[xs[i].steps.req.0],
                ends[i].gives,
                xs[i].steps.previous_step_count + ends[i].gives.first,
            );
            let delivered = later_of(r.later, ReqId(c)).last().before.len();
            &&& !ends[i].first && r.now.contains_key(c) && r.now[c].run == xs[i].steps.req.0
            &&& g.count > 0 ==> delivered <= at && (at == delivered) == (
            parts[i].link.take is Delivered) && (parts[i].link.take is Delivered ==> g.count == 1)
                && feeds_input_tokens(parts[i].link)
        }) by {
            let (p, k, e) = (xs[i].steps.req, parts[i].link, ends[i]);
            let c = ReqId(r.whose[p.0]);
            reveal(newest_batched_requests);
            assert(link_ready(d, k) && next_are(d, k, xs[i].steps.first as int, xs[i].steps));
            lemma_next_first(d, k, xs[i].steps.first as int, xs[i].steps);
            lemma_next_parent(d, k, xs[i].steps);
            d.lemma_linked_request_known(k);
            self.lemma_delivered_before(w, p, c);
            d.lemma_delivered_outputs(k);
            assert(stages_match_link(d, k, self.links(), e));
            reveal(stages_match_link);
        }
        reveal(later_batched_requests);
    }
}

} // verus!
