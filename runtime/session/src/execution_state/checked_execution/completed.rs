//! **The oldest submitted batch has completed**, handled in two halves.
//! [`CheckedExecution::read_oldest_outputs`]: the wait takes in that one submission and no other,
//! and each of its batched requests that gave a token is read out, in the batch's order. No client
//! is given anything yet. [`CheckedExecution::deliver_batched_requests`]: each token that was read
//! goes to the request that had the request slot at the launch. A batched request whose request is
//! over by then gets nothing. Its output is only tested for being a token, since others may read
//! the pages that it went into.
//!
//! They are [`CheckedExecution::wait_for`] of one batch, [`CheckedExecution::readback`] and
//! [`CheckedExecution::deliver`], and promise what those do.
use super::go::ActiveRequest;
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::grown::lemma_grew_same;
use coral_collections::few::Few;
use coral_runtime_session_tables::request_slots::flights::LaunchedBatchedRequest;
use coral_runtime_plugin::plugin::End;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensor::u32_bytes;

#[cfg(verus_keep_ghost)]
use super::super::steps::observe::waited;

verus! {

/// What became of a batched request: its tokens were delivered, none was delivered yet (`delivered`
/// is `None`), or its request is over (`gone`).
pub struct BatchedRequestResult<W> {
    /// The request slot that it ran for.
    pub request_slot: u16,
    /// The request that had the request slot at the launch. Its tokens go to that request, whoever
    /// has the slot since.
    pub who: ReqName,
    /// Its request slot took its token in when it was read, before the delivery, so the next step
    /// of its request may be in flight. The request slot never takes it in again.
    pub taken: bool,
    /// The names of the outputs that its tokens came as. A batched request that feeds one of them
    /// uses this name.
    pub ids: Few<HostOutputName>,
    /// Its tokens, in order, up to the first output that is no token, such as the -1 that a kernel
    /// gives for a fault. Then there are fewer tokens than outputs. Empty where no client gets
    /// them.
    pub token_ids: Few<u32>,
    /// The result of the delivery. `None`: it was not delivered yet, it gave no token, as a piece
    /// in the middle of a prompt does, or it is `gone`.
    pub delivered: Option<Result<Handed<W>, CallErr>>,
    /// The request was already over, and none of its tokens is delivered. It is also set for a
    /// batched request without a token: no record may name the request any more.
    pub gone: bool,
    /// No page of its request is spoiled. For a batched request whose tokens were delivered, the
    /// end of its request says so (`pages_stay_reusable`): a request that goes on, or that got a
    /// whole answer, has nothing of an output after a wrong proposed token or after that answer.
    /// Before the delivery, and where nobody gets the outputs, it says that each of them was a
    /// token.
    pub pages_reusable: bool,
    /// Each of its outputs was one that the rule can use, a token or a block, when the batched
    /// request was read. The delivery does not change this. No round of a request goes on from a
    /// block that the rule cannot use.
    pub usable: bool,
}

/// How many steps of a batched request stay: those up to the last output that the request may go on
/// from (`Handed::next`).
pub(super) fn stays(next: &[u32]) -> (m: usize)
    ensures
        next@.len() == 0 ==> m == 0,
        forall|i: int| 0 <= i < next@.len() ==> (#[trigger] next@[i]) < m || m == usize::MAX,
{
    let mut m: usize = 0;
    let mut i: usize = 0;
    while i < next.len()
        invariant
            i <= next@.len() && (i == 0 ==> m == 0),
            forall|j: int| 0 <= j < i ==> (#[trigger] next@[j]) < m || m == usize::MAX,
        decreases next@.len() - i,
    {
        let x = next[i] as usize;
        if x >= m {
            m =
            if x < usize::MAX {
                x + 1
            } else {
                x
            };
        }
        i += 1;
    }
    m
}

impl<W> BatchedRequestResult<W> {
    /// **The tokens that its request goes on with**: with proposed tokens, those before the first
    /// rejection. If the request ended with these tokens, all of them are here; its client got
    /// those up to its end.
    pub fn stay(&self) -> (w: &[u32]) {
        let all = self.token_ids.as_slice();
        if let Some(Ok(x)) = &self.delivered {
            let m = stays(x.next.as_slice());
            if x.ended.is_none() && m < all.len() {
                return vstd::slice::slice_subrange(all, 0, m);
            }
        }
        all
    }
}

/// The request of each request slot.
pub(super) open spec fn who_of(active_requests: Seq<ActiveRequest>) -> Seq<ReqName> {
    active_requests.map_values(|s: ActiveRequest| s.who)
}

/// The name of output `k` of the batched request `w` of record `record`.
pub(super) open spec fn name_of(
    session: u64,
    record: u64,
    w: LaunchedBatchedRequest,
    k: int,
) -> PendingOutputName {
    PendingOutputName { session, record, index: (w.out + k) as u64 }
}

/// **The outputs `ids` of the batched request were read out**: `run[0]` is the session before,
/// `run[k + 1]` the one after output `k`.
pub(super) open spec fn read_in_turn<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>,
    record: u64,
    w: LaunchedBatchedRequest,
    ids: Seq<HostOutputName>,
) -> bool {
    &&& run.len() == ids.len() + 1
    &&& forall|k: int|
        0 <= k < ids.len() ==> #[trigger] run[k + 1].readback_right(
            &run[k],
            name_of(run[0].number(), record, w, k),
            Ok(ids[k]),
        )
}

/// The outputs of the rule of session `s` are tokens, which its next steps take in.
pub(super) open spec fn feeds_output_tokens<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
    R::links(s.path.startup().step_rule().words()).fed
}

/// Each output of the batched request is one that the rule can use, though its request is over.
#[verifier::opaque]
pub(super) open spec fn outputs_are_valid<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, record: u64, w: LaunchedBatchedRequest) -> bool {
    forall|k: int|
        0 <= k < w.gives ==> s.good_late(#[trigger] name_of(s.number(), record, w, k))
            || s.good_waits(name_of(s.number(), record, w, k))
}

/// **A batched request was read out, and nobody was told**: from session `a` to `b`, for the
/// request `q` that had the request slot at the launch.
#[verifier::opaque]
pub(super) open spec fn batched_request_read<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    a: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: ExecutionState<'a, P, L, R, F, B, K, W>,
    record: u64,
    w: LaunchedBatchedRequest,
    q: ReqName,
    j: BatchedRequestResult<W>,
) -> bool {
    &&& j.request_slot == w.request_slot && j.who == q && b.holds() && b.grew(&a) && b.same_clients(
        &a,
    ) && b.handle == a.handle && b.own == a.own
    &&& b.path.view() == a.path.view() && b.path.table() == a.path.table() && b.path.startup()
        == a.path.startup()
    &&& j.gone == !(q.session == a.number() && a.live(ReqId(q.number)))
    &&& j.taken ==> j.delivered is None && j.token_ids@.len() == w.gives && w.gives > 0
        && b.valid_proposed_prefix_ensures(j.token_ids@, j.token_ids@.len() as usize)
    &&& match j.delivered {
        // Nobody gets it, or its outputs wait: they are those of this record, in their order, and
        // the tokens are what they say.
        None => if j.gone || w.gives == 0 {
            b == a && j.ids@.len() == 0 && j.token_ids@.len() == 0 && (j.pages_reusable || j.usable
                ==> outputs_are_valid(a, record, w))
        } else {
            &&& j.ids@.len() == w.gives && j.token_ids@.len() <= w.gives && (j.pages_reusable
                ==> j.token_ids@.len() == w.gives)
            &&& if feeds_output_tokens(a) {
                j.usable ==> j.token_ids@.len() == w.gives
            } else {
                j.token_ids@.len() == 0 && !j.taken && (j.usable ==> forall|k: int|
                    0 <= k < w.gives ==> b.valid_waits(#[trigger] j.ids@[k]))
            }
            &&& exists|run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
                read_in_turn(run, record, w, j.ids@) && run[0] == a && run.last() == b
            &&& forall|k: int|
                0 <= k < j.token_ids@.len() ==> b.undelivered_output_is_token(
                    #[trigger] j.ids@[k],
                    j.token_ids@[k],
                )
        },
        // One of the outputs was not there.
        Some(r) => r is Err && !j.gone && w.gives > 0 && !j.pages_reusable && !j.usable,
    }
}

/// **All batched requests of record `record` were read, one after another**: `run[0]` is the
/// session after the wait, `run[i + 1]` the one after batched request `i`.
pub(super) open spec fn rows_read<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>,
    record: u64,
    requests: Seq<LaunchedBatchedRequest>,
    reqs: Seq<ReqName>,
    js: Seq<BatchedRequestResult<W>>,
) -> bool {
    &&& run.len() == requests.len() + 1 && js.len() == requests.len()
    &&& forall|i: int|
        0 <= i < requests.len() ==> #[trigger] read_at(run, record, requests, reqs, js, i)
}

/// Batched request `i` of the record was read, for the request that had its request slot.
pub(super) open spec fn read_at<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>,
    record: u64,
    requests: Seq<LaunchedBatchedRequest>,
    reqs: Seq<ReqName>,
    js: Seq<BatchedRequestResult<W>>,
    i: int,
) -> bool {
    requests[i].request_slot < reqs.len() && batched_request_read(
        run[i],
        run[i + 1],
        record,
        requests[i],
        reqs[requests[i].request_slot as int],
        js[i],
    )
}

/// **`rows_read` also holds with `ks` for `js`**: they are the same except for `taken`, which may
/// be false where it was true.
pub(super) proof fn lemma_read_taken<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>,
    record: u64,
    requests: Seq<LaunchedBatchedRequest>,
    reqs: Seq<ReqName>,
    js: Seq<BatchedRequestResult<W>>,
    ks: Seq<BatchedRequestResult<W>>,
)
    requires
        rows_read(run, record, requests, reqs, js) && ks.len() == js.len(),
        forall|k: int|
            0 <= k < js.len() ==> #[trigger] ks[k] == (BatchedRequestResult {
                taken: ks[k].taken,
                ..js[k]
            }) && (ks[k].taken ==> js[k].taken),
    ensures
        rows_read(run, record, requests, reqs, ks),
{
    assert forall|i: int| 0 <= i < requests.len() implies #[trigger] read_at(
        run,
        record,
        requests,
        reqs,
        ks,
        i,
    ) by {
        assert(read_at(run, record, requests, reqs, js, i));
        assert(ks[i] == (BatchedRequestResult { taken: ks[i].taken, ..js[i] }) && (ks[i].taken
            ==> js[i].taken));
        reveal(batched_request_read);
    }
}

/// The batched request waits for its delivery: its outputs were read, and none of them was given to
/// a client.
pub(super) open spec fn undelivered<W>(j: BatchedRequestResult<W>) -> bool {
    j.delivered is None && j.ids@.len() > 0
}

/// Whether the pages of a request may stay for others, by how it ended with this batched request
/// (`None`: it goes on). `tokens`: each output was a token of the rule. The steps that a request
/// goes on with, and those of a whole answer, passed the rule's test. Any other end but a fault,
/// such as a client that left, says nothing of the outputs, so `tokens` decides. The caller passes
/// `taken`, which may be false though the outputs were tokens. Then the pages are dropped, which
/// harms nobody.
pub(super) open spec fn pages_stay_reusable(ended: Option<End>, tokens: bool) -> bool {
    match ended {
        None | Some(End::Done) => true,
        Some(End::Fault) => false,
        Some(_) => tokens,
    }
}

/// **A batched request that was read is told**: from session `a` to `b`, `j` before and `k` after
/// it. The outputs that were read go to the request that the batched request ran for, whoever has
/// its request slot by now.
#[verifier::opaque]
pub(super) open spec fn batched_request_delivered<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    a: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: ExecutionState<'a, P, L, R, F, B, K, W>,
    j: BatchedRequestResult<W>,
    k: BatchedRequestResult<W>,
) -> bool {
    &&& k.request_slot == j.request_slot && k.who == j.who && k.taken == j.taken && k.ids == j.ids
        && k.token_ids == j.token_ids && k.gone == j.gone && k.usable == j.usable
    &&& b.holds() && b.grew(&a) && b.submitted()
        == a.submitted()
    // Only this request may be over after it.
    &&& forall|p: ReqId| p != ReqId(j.who.number) ==> #[trigger] b.live(p) == a.live(p)
    &&& if undelivered(j) {
        match k.delivered {
            Some(Ok(x)) => b.deliver_right(&a, j.who, j.ids@, Ok(x)) && k.pages_reusable
                == pages_stay_reusable(x.ended, j.taken),
            Some(Err(_)) => b.same_clients(&a) && !k.pages_reusable,
            None => false,
        }
    } else {
        b == a && k == j
    }
}

/// **All batched requests were delivered, one after another**: `run[0]` is the session before,
/// `run[i + 1]` the one after batched request `i`.
pub(super) open spec fn batched_requests_delivered<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>,
    js: Seq<BatchedRequestResult<W>>,
    ks: Seq<BatchedRequestResult<W>>,
) -> bool {
    &&& run.len() == js.len() + 1 && ks.len() == js.len()
    &&& forall|i: int|
        0 <= i < js.len() ==> #[trigger] batched_request_delivered(run[i], run[i + 1], js[i], ks[i])
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// Whether a record may add more than one step to a request. If so, no step is submitted while
    /// an output of the request is not delivered yet.
    pub(super) fn adds_several_steps(&self) -> (b: bool) {
        self.state.handle.rule_ref().width_exec() > 1
    }

    /// **Waits for record `record`, takes it in with the copies that went before it, and reads out
    /// each of its tokens.** No client is given anything, and no request ends by it: the outputs
    /// wait in the session (`CheckedExecution::deliver_batched_requests`), and a batched request
    /// may go on from one that waits. `js` is emptied first and gets one entry for each batched
    /// request. `taken`: its outputs are tokens of the rule, so its request slot may take them in.
    ///
    /// If the wait fails, nothing of the record is taken in and `js` stays empty.
    pub(super) fn read_oldest_outputs(
        self,
        record: u64,
        requests: &[LaunchedBatchedRequest],
        active_requests: &[ActiveRequest],
        js: &mut Vec<BatchedRequestResult<W>>,
    ) -> (o: (Self, Result<(), CallErr>))
        requires
            forall|i: int|
                0 <= i < requests@.len() ==> (#[trigger] requests@[i]).request_slot
                    < active_requests@.len(),
        ensures
            o.0.gate() == self.gate(),
            o.0.execution_state().grew(&self.execution_state()) && o.0.execution_state().submitted()
                == self.execution_state().submitted(),
            o.0.execution_state().history() == self.execution_state().history(),
            o.1 is Ok ==> waited(self.execution_state(), o.0.execution_state()),
            match o.1 {
                Ok(_) => exists|run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
                    rows_read(run, record, requests@, who_of(active_requests@), final(js)@)
                        && run[0].wait_for_ensures(
                        &self.execution_state(),
                        InvocationId(record),
                        Ok(()),
                    ) && run[0].late_right(&self.execution_state()) && run.last()
                        == o.0.execution_state(),
                Err(e) => final(js)@.len() == 0 && o.0.execution_state().wait_for_ensures(
                    &self.execution_state(),
                    InvocationId(record),
                    Err(e),
                ),
            },
    {
        let ghost (first, gate0) = (self.execution_state(), self.gate());
        js.clear();
        let (mut owner, seen) = self.wait_for_kept(InvocationId(record));
        proof {
            reveal(ExecutionState::collect_records_ensures);
        }
        if let Err(e) = seen {
            return (owner, Err(e));
        }
        let ghost mut run = seq![owner.execution_state()];
        let mut i: usize = 0;
        while i < requests.len()
            invariant
                i <= requests@.len() && js@.len() == i && run.len() == i + 1 && run.last()
                    == owner.execution_state(),
                forall|i: int|
                    0 <= i < requests@.len() ==> (#[trigger] requests@[i]).request_slot
                        < active_requests@.len(),
                owner.gate() == gate0 && waited(first, owner.execution_state()),
                owner.execution_state().grew(&first) && owner.execution_state().submitted()
                    == first.submitted() && owner.execution_state().history() == first.history(),
                run[0].wait_for_ensures(&first, InvocationId(record), Ok(())) && run[0].late_right(
                    &first,
                ),
                forall|k: int|
                    0 <= k < i ==> #[trigger] read_at(
                        run,
                        record,
                        requests@,
                        who_of(active_requests@),
                        js@,
                        k,
                    ),
            decreases requests@.len() - i,
        {
            let w = requests[i];
            let ghost (was, before, had) = (run, owner.execution_state(), js@);
            let (next, j) = owner.batched_request_out(
                record,
                w,
                active_requests[w.request_slot as usize].who,
            );
            owner = next;
            js.push(j);
            proof {
                assert(owner.execution_state().grew(&before) && owner.execution_state().submitted()
                    == before.submitted() && owner.execution_state().history() == before.history()
                    && waited(first, owner.execution_state())) by {
                    reveal(batched_request_read);
                }
                lemma_grew_trans(first, before, owner.execution_state());
                run = run.push(owner.execution_state());
                assert forall|k: int| 0 <= k <= i implies #[trigger] read_at(
                    run,
                    record,
                    requests@,
                    who_of(active_requests@),
                    js@,
                    k,
                ) by {
                    assert(run[k] == was[k] && requests@[k].request_slot < active_requests@.len());
                    if k < i {
                        assert(read_at(was, record, requests@, who_of(active_requests@), had, k));
                        assert(run[k + 1] == was[k + 1] && js@[k] == had[k]);
                    }
                }
            }
            i += 1;
        }
        assert(rows_read(run, record, requests@, who_of(active_requests@), js@));
        (owner, Ok(()))
    }

    /// Reads out the outputs of the batched request `w` of record `record`, for request `q`, which
    /// had its request slot.
    fn batched_request_out(self, record: u64, w: LaunchedBatchedRequest, q: ReqName) -> (o: (
        Self,
        BatchedRequestResult<W>,
    ))
        ensures
            batched_request_read(self.execution_state(), o.0.execution_state(), record, w, q, o.1),
            o.0.gate() == self.gate(),
    {
        let ghost (a, g0) = (self.execution_state(), self.gate());
        proof {
            use_type_invariant(&self);
            reveal(ExecutionState::readback_right);
            reveal(batched_request_read);
            lemma_grew_same(a);
        }
        let mut token_ids: Few<u32> = Few::new();
        let gone = !self.state.serves(q);
        if w.gives == 0 || gone {
            let good = self.all_good(record, w);
            return (
                self,
                BatchedRequestResult {
                    request_slot: w.request_slot,
                    who: q,
                    taken: false,
                    ids: Few::new(),
                    token_ids,
                    delivered: None,
                    gone,
                    pages_reusable: good,
                    usable: good,
                },
            );
        }
        let mut ids: Few<HostOutputName> = Few::new();
        let words = self.state.path.startup_ref().links().fed;
        let ghost mut run = seq![a];
        let mut owner = self;
        let mut k: u32 = 0;
        while k < w.gives
            invariant
                !gone && w.gives > 0 && k <= w.gives && a == self.execution_state() && g0
                    == self.gate() && ids@.len() == k && run.len() == k + 1 && run.last()
                    == owner.execution_state() && run[0] == a,
                read_in_turn(run, record, w, ids@),
                owner.execution_state().holds() && owner.execution_state().grew(&a)
                    && owner.execution_state().same_clients(&a) && owner.execution_state().handle
                    == a.handle && owner.execution_state().own == a.own,
                owner.execution_state().path.view() == a.path.view()
                    && owner.execution_state().path.table() == a.path.table()
                    && owner.execution_state().path.startup() == a.path.startup(),
                owner.gate() == g0 && gone == !(q.session == a.number() && a.live(ReqId(q.number))),
            decreases w.gives - k,
        {
            let ghost (was, before) = (run, owner.execution_state());
            let name = PendingOutputName {
                session: owner.state.session_num,
                record,
                index: w.out as u64 + k as u64,
            };
            let (next, one) = owner.readback_kept(name);
            owner = next;
            proof {
                reveal(ExecutionState::readback_right);
                reveal(batched_request_read);
                lemma_grew_trans(a, before, owner.execution_state());
                owner.execution_state().lemma_clients_kept(&before);
                assert(owner.execution_state().same_clients(&a));
            }
            match one {
                Ok(n) => {
                    ids.push(n);
                    proof {
                        before.lemma_grew(&a);
                        run = run.push(owner.execution_state());
                        assert(read_in_turn(run, record, w, ids@)) by {
                            assert forall|j: int| 0 <= j < ids@.len() implies #[trigger] run[j
                                + 1].readback_right(
                                &run[j],
                                name_of(run[0].number(), record, w, j),
                                Ok(ids@[j]),
                            ) by {
                                assert(run[j] == was[j]);
                                if j < k {
                                    assert(run[j + 1] == was[j + 1]);
                                }
                            }
                        }
                    }
                },
                Err(e) => {
                    return (
                        owner,
                        BatchedRequestResult {
                            request_slot: w.request_slot,
                            who: q,
                            taken: false,
                            ids,
                            token_ids,
                            delivered: Some(Err(e)),
                            gone,
                            pages_reusable: false,
                            usable: false,
                        },
                    );
                },
            }
            k += 1;
        }
        if !words {
            // A block is no token. The rule says whether it can use it, and no request slot takes
            // in anything of it before it is told.
            let mut usable = true;
            let mut k: usize = 0;
            while k < ids.as_slice().len() && usable
                invariant
                    owner.execution_state().holds() && k <= ids@.len(),
                    usable ==> forall|j: int|
                        0 <= j < k ==> owner.execution_state().valid_waits(#[trigger] ids@[j]),
                decreases ids@.len() - k,
            {
                usable = owner.state.waits_valid(ids.as_slice()[k]);
                k += 1;
            }
            return (
                owner,
                BatchedRequestResult {
                    request_slot: w.request_slot,
                    who: q,
                    taken: false,
                    ids,
                    token_ids,
                    delivered: None,
                    gone,
                    pages_reusable: false,
                    usable,
                },
            );
        }
        let mut n: usize = 0;
        let mut whole = true;
        while n < ids.as_slice().len() && whole
            invariant
                owner.execution_state().holds() && n <= ids@.len() && token_ids@.len() == n && (
                whole || n < ids@.len()),
                forall|j: int|
                    0 <= j < n ==> owner.execution_state().undelivered_output_is_token(
                        #[trigger] ids@[j],
                        token_ids@[j],
                    ),
            decreases
                    ids@.len() - n + if whole {
                        1int
                    } else {
                        0
                    },
        {
            match owner.state.waiting_token_id(ids.as_slice()[n]) {
                Some(x) => {
                    token_ids.push(x);
                    n += 1;
                },
                None => whole = false,
            }
        }
        // The rule alone knows what is a token: -1 of 32 bits is a number too.
        let fits = whole && owner.state.fitting(token_ids.as_slice()) == token_ids.as_slice().len();
        (
            owner,
            BatchedRequestResult {
                request_slot: w.request_slot,
                who: q,
                taken: fits,
                ids,
                token_ids,
                delivered: None,
                gone,
                pages_reusable: whole,
                usable: whole,
            },
        )
    }

    /// **Delivers each token that was read to the request that its batched request ran for**, in
    /// batch order. The delivery is the judge of a token: every output goes there, even one that is
    /// no token, and one of a request that ended since it was read, so that none of them waits on.
    #[allow(clippy::ptr_arg, reason = "the rows are a Vec, whose view the statements speak of")]
    pub(super) fn deliver_batched_requests(self, js: &mut Vec<BatchedRequestResult<W>>) -> (o: Self)
        ensures
            released_extends(&o.gate(), &self.gate()),
            o.execution_state().grew(&self.execution_state()) && o.execution_state().submitted()
                == self.execution_state().submitted(),
            exists|run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
                batched_requests_delivered(run, old(js)@, final(js)@) && run[0]
                    == self.execution_state() && run.last() == o.execution_state(),
    {
        let ghost (first, gate0, had) = (self.execution_state(), self.gate(), js@);
        proof {
            use_type_invariant(&self);
            reveal(released_extends);
            lemma_grew_same(first);
        }
        let mut owner = self;
        let ghost mut run = seq![first];
        let mut i: usize = 0;
        while i < js.len()
            invariant
                i <= js@.len() == had.len() && run.len() == i + 1 && run[0] == first && run.last()
                    == owner.execution_state(),
                released_extends(&owner.gate(), &gate0),
                owner.execution_state().grew(&first) && owner.execution_state().submitted()
                    == first.submitted(),
                forall|k: int| i <= k < had.len() ==> js@[k] == #[trigger] had[k],
                forall|k: int|
                    0 <= k < i ==> #[trigger] batched_request_delivered(
                        run[k],
                        run[k + 1],
                        had[k],
                        js@[k],
                    ),
            decreases js@.len() - i,
        {
            let ghost (was, g, before, pass_positions_then) = (
                run,
                owner.gate(),
                owner.execution_state(),
                js@,
            );
            proof {
                use_type_invariant(&owner);
                lemma_grew_same(before);
                reveal(released_extends);
            }
            if js[i].delivered.is_none() && !js[i].ids.as_slice().is_empty() {
                let (next, r) = owner.deliver_kept(js[i].who, js[i].ids.as_slice());
                owner = next;
                proof {
                    reveal(ExecutionState::deliver_right);
                    if r is Err {
                        owner.execution_state().lemma_clients_kept(&before);
                    }
                }
                let good = match &r {
                    Ok(x) => match x.ended {
                        None | Some(End::Done) => true,
                        Some(End::Fault) => false,
                        Some(_) => js[i].taken,
                    },
                    Err(_) => false,
                };
                js[i].pages_reusable = good;
                js[i].delivered = Some(r);
            }
            proof {
                assert(released_extends(&owner.gate(), &g)) by {
                    reveal(released_extends);
                }
                lemma_released_extends(&gate0, &g, &owner.gate());
                assert(batched_request_delivered(
                    before,
                    owner.execution_state(),
                    had[i as int],
                    js@[i as int],
                )) by {
                    reveal(batched_request_delivered);
                    reveal(ExecutionState::deliver_right);
                }
                assert(owner.execution_state().grew(&before) && owner.execution_state().submitted()
                    == before.submitted()) by {
                    reveal(batched_request_delivered);
                }
                lemma_grew_trans(first, before, owner.execution_state());
                run = run.push(owner.execution_state());
                assert forall|k: int| 0 <= k <= i implies #[trigger] batched_request_delivered(
                    run[k],
                    run[k + 1],
                    had[k],
                    js@[k],
                ) by {
                    assert(run[k] == was[k]);
                    if k < i {
                        assert(run[k + 1] == was[k + 1]);
                        assert(js@[k] == pass_positions_then[k]);
                    }
                }
            }
            i += 1;
        }
        assert(batched_requests_delivered(run, had, js@));
        owner
    }

    /// Whether each output of a batched request whose request is over was a token. Ask right after
    /// the wait.
    fn all_good(&self, record: u64, w: LaunchedBatchedRequest) -> (b: bool)
        ensures
            b ==> outputs_are_valid(self.execution_state(), record, w),
    {
        let mut k: u32 = 0;
        while k < w.gives
            invariant
                k <= w.gives,
                forall|i: int|
                    0 <= i < k ==> self.execution_state().good_late(
                        #[trigger] name_of(self.execution_state().number(), record, w, i),
                    ) || self.execution_state().good_waits(
                        name_of(self.execution_state().number(), record, w, i),
                    ),
            decreases w.gives - k,
        {
            assert(name_of(self.execution_state().number(), record, w, k as int) == (
            PendingOutputName {
                session: self.state.session_num,
                record,
                index: (w.out as u64 + k as u64) as u64,
            }));
            if !self.was_good(
                PendingOutputName {
                    session: self.state.session_num,
                    record,
                    index: w.out as u64 + k as u64,
                },
            ) {
                return false;
            }
            k += 1;
        }
        proof {
            reveal(outputs_are_valid);
        }
        true
    }
}

/// `released_extends` is transitive: what a gate gave out stays given, from one state to the next.
proof fn lemma_released_extends(a: &Gate, b: &Gate, c: &Gate)
    requires
        released_extends(b, a) && released_extends(c, b),
    ensures
        released_extends(c, a),
{
    reveal(released_extends);
    assert forall|p: ReqId| Gate::given(a, p).is_prefix_of(#[trigger] Gate::given(c, p)) by {
        assert(Gate::given(a, p).is_prefix_of(Gate::given(b, p)));
        assert(Gate::given(b, p).is_prefix_of(Gate::given(c, p)));
    }
}

} // verus!
