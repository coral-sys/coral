//! **What a submission takes of the record that was built, and what it answers once that is out**,
//! each by a lemma of its own: so the proof of a caller that sends does not have all that
//! `built_right` and `submit_plan_right` say in view at once.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;

verus! {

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
    /// What was built has the block of its plan here, and each batched request that takes a token
    /// on the GPU names an output that is still there.
    pub(super) proof fn lemma_built_says(
        &self,
        w: Served,
        plan: usize,
        requests: Seq<NamedBatchedRequest>,
        parts: Seq<InvocationPart<'_>>,
        v: Looked,
        b: (
            CheckedStepInvocations,
            Option<Vec<usize>>,
            Ghost<Judged>,
            <DriverListOf<L> as StoreDrivers>::Actions,
        ),
    )
        requires
            self.holds() && self.looked_right(plan, parts, v) && self.built_right(
                w,
                plan,
                parts,
                v,
                b,
            ),
            requests.len() == parts.len() && forall|i: int|
                0 <= i < requests.len() ==> self.unread_named(
                    #[trigger] requests[i],
                    parts[i].link,
                ),
        ensures
            block_belongs_to_side(b.0.record(), self.path.view().fixed),
            forall|i: int|
                0 <= i < requests.len() ==> (#[trigger] requests[i]).take is FromStep
                    ==> self.feeds_unread(requests[i]),
    {
        self.lemma_rows_counted(plan, parts, v);
        assert(self.feed_right(plan, parts, v.x.requests@, b.2@)) by {
            reveal(ExecutionState::built_right);
        }
        self.lemma_left_on_gpu(plan, requests, parts, v.x.requests@, b.2@);
        self.lemma_built_home(w, plan, parts, v, b);
    }

    /// What was built is all that `send` asks, of the session `old` and of what its stores do.
    pub(super) proof fn lemma_built_goes(
        &self,
        old: Self,
        w: Served,
        v: ReadyInvocation<'_, '_>,
        l: Looked,
        own: <DriverListOf<L> as StoreDrivers>::Actions,
    )
        requires
            old.holds() && old.is_run(w) && old.running(),
            *self == (ExecutionState { path: self.path, delivery: self.delivery, ..old }),
            self.path.view() == old.path.view() && self.path.table() == old.path.table()
                && self.path.startup() == old.path.startup() && self.path.inv(),
            self.places_held(
                old,
                w,
                notes::emit_reqs(
                    old.resumptions(),
                    l.x.requests@,
                    l.ends@,
                    l.x.requests@.len() as int,
                ),
            ),
            old.looked_right(v.plan, v.parts@, l) && old.built_right(
                w,
                v.plan,
                v.parts@,
                l,
                (v.c, v.left, v.judged, own),
            ),
            *v.x == l.x && v.ends@ == l.ends@ && v.one == l.one,
            forall|i: int| 0 <= i < v.parts@.len() ==> fed_marked((#[trigger] v.parts@[i]).link),
            steps_in_flight(old.path.view().in_flight) < old.path.view().depth
                && old.path.view().next + all_runs(v.c.updates()).len() + 1 < u64::MAX,
        ensures
            self.can_send(old, w, v),
            old.own_ready(v, own),
    {
        reveal(ExecutionState::built_right);
        self.lemma_can_send(old, w, v, l);
    }

    /// The answer of a record that went out, or of one that stopped the session.
    pub(super) proof fn lemma_went_answer(
        &self,
        old: Self,
        plan: u32,
        parts: Seq<InvocationPart<'_>>,
        ends: Seq<BatchedRequestEnds>,
        requests: Seq<NamedBatchedRequest>,
        r: Result<SentInvocation, CallErr>,
    )
        requires
            old.running() && old.submit_refusal(plan, requests) is None && parts.len()
                == requests.len(),
            self.holds() && self.grew(&old) && self.same_clients(&old) && self.collected()
                == old.collected(),
            match r {
                Ok(x) => {
                    &&& self.running() && x.invocation.0 >= old.next_record() && self.next_record()
                        == x.invocation.0 + 1
                    &&& self.in_flight() == old.in_flight() + 1
                    &&& x.steps@.len() == parts.len() && reads_in_turn(
                        x.steps@,
                        old.number(),
                        x.invocation.0,
                    )
                    &&& forall|i: int|
                        0 <= i < parts.len() ==> (#[trigger] x.steps@[i]).reads@.len()
                            == ends[i].gives.count
                    &&& batch_sent(self.kinds@, parts, ends)
                    &&& forall|i: int, j: int|
                        0 <= i < parts.len() && 0 <= j < x.steps@[i].steps@.len() ==> self.step(
                            #[trigger] x.steps@[i].steps@[j],
                        ) is Some
                    &&& Self::new_names(&old, x.steps@)
                },
                Err(e) => !self.running() && (e matches CallErr::Stopped(why) && self.stopped_for()
                    == Some(why)),
            },
            forall|i: int|
                0 <= i < requests.len() ==> (#[trigger] requests[i]).take is Fed ==> old.feeds(
                    requests[i],
                ),
            forall|i: int|
                0 <= i < requests.len() ==> (#[trigger] requests[i]).take is FromStep
                    ==> old.feeds_unread(requests[i]),
            forall|i: int|
                0 <= i < requests.len() ==> gives_right(
                    #[trigger] requests[i],
                    ends[i].gives.count as int,
                ),
            forall|i: int|
                0 <= i < requests.len() ==> parts[i].batch_index == (
                #[trigger] requests[i]).batch_index,
            old.live_parents(requests),
        ensures
            self.submit_plan_right(&old, plan, requests, r),
            r matches Ok(x) ==> last_record_matches_submission(self.kinds@, requests, x.steps@),
    {
        self.lemma_grew(&old);
        reveal(ExecutionState::submit_plan_right);
        if let Ok(x) = r {
            self.lemma_rows_sent(parts, ends, requests, x.steps@);
        }
    }
}

} // verus!
