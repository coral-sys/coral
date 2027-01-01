//! **The next record is launched after the tokens of the last one are read, and the clients get
//! those tokens after the launch.** [`CheckedExecution::wait_and_maybe_submit`] waits for the
//! oldest record, reads its tokens, lets each request take its token in and sends the next record.
//! [`CheckedExecution::deliver_completed_tokens`] delivers the tokens that were read, and requests
//! that end with them leave.
//!
//! **Between the two calls a record is read and not delivered.** It still counts as in flight, so
//! none of its request slots is reassigned, and each of its outputs goes to the request that its
//! batched request ran for, once, in order.
use super::super::completed::*;
use super::super::go::*;
use super::super::super::names::{InvocationId, BlockOrigin};
#[cfg(verus_keep_ghost)]
use super::super::super::steps::observe::waited;
use super::super::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::request_slots::flights::LaunchedBatchedRequest;

pub mod gives;

verus! {

/// `b` are the active requests `a` after their oldest record was read: each of its batched requests
/// was read out for the request that had the request slot, and what was read waits for its
/// delivery.
#[verifier::opaque]
pub closed spec fn batched_requests_read_as<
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
    a: ServedActiveRequests<W>,
    b: ServedActiveRequests<W>,
) -> bool {
    let f = a.ghost_slot_table().flights.flight(0);
    rows_read(
        run,
        f.record,
        f.requests@,
        who_of(a.ghost_slot_table().active_requests@),
        b.ghost_slot_table().returned_requests(),
    )
}

/// **What the first call reads**, from session `a` to `b` and from the request slots `s` to `t`:
/// step names were released, the oldest record was taken in, and each of its batched requests was
/// read out.
#[verifier::opaque]
pub open spec fn oldest_record_read_ensures<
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
    s: ServedActiveRequests<W>,
    t: ServedActiveRequests<W>,
) -> bool {
    &&& t.there() && t.ghost_slot_table().has_read()
    &&& exists|
        run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>,
        start: ExecutionState<'a, P, L, R, F, B, K, W>,
    | #[trigger]
        batched_requests_read_as(run, s, t) && #[trigger] steps_let_go(a, start)
            && run[0].wait_for_ensures(&start, awaited(s), Ok(())) && run.last() == b
}

/// `t` are the active requests `s` after the record that was read was delivered: the tokens of each
/// batched request went to the request that it ran for.
#[verifier::opaque]
pub closed spec fn requests_after_delivery<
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
    s: ServedActiveRequests<W>,
    t: ServedActiveRequests<W>,
) -> bool {
    batched_requests_delivered(
        run,
        s.ghost_slot_table().returned_requests(),
        t.ghost_slot_table().returned_requests(),
    )
}

/// **What the second call delivers**, from session `a` to `b` and from the request slots `s` to
/// `t`: a step that took its token on the device may learn it, and only from a row that was read;
/// then each batched request that was read is delivered, in batch order, and step names were
/// released.
#[verifier::opaque]
pub open spec fn deliver_completed_tokens_ensures<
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
    s: ServedActiveRequests<W>,
    t: ServedActiveRequests<W>,
) -> bool {
    exists|run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
        requests_after_delivery(run, s, t) && tokens_learned(
            a,
            run[0],
            s.ghost_slot_table().returned_requests(),
        ) && steps_let_go(run.last(), b)
}

/// The first call did what `oldest_record_read_ensures` says: `lent` is the session at the wait,
/// `b` the one after the last batched request.
proof fn lemma_read_back<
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
    lent: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: ExecutionState<'a, P, L, R, F, B, K, W>,
    s: ServedActiveRequests<W>,
    t: ServedActiveRequests<W>,
)
    requires
        steps_let_go(a, lent) && t.there() && t.ghost_slot_table().has_read(),
        exists|run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
            rows_read(
                run,
                s.ghost_slot_table().flights.flight(0).record,
                s.ghost_slot_table().flights.flight(0).requests@,
                who_of(s.ghost_slot_table().active_requests@),
                t.ghost_slot_table().returned_requests(),
            ) && run[0].wait_for_ensures(&lent, awaited(s), Ok(())) && run.last() == b,
    ensures
        oldest_record_read_ensures(a, b, s, t),
{
    let f = s.ghost_slot_table().flights.flight(0);
    let run = choose|run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
        rows_read(
            run,
            f.record,
            f.requests@,
            who_of(s.ghost_slot_table().active_requests@),
            t.ghost_slot_table().returned_requests(),
        ) && run[0].wait_for_ensures(&lent, InvocationId(f.record), Ok(())) && run.last() == b;
    assert(batched_requests_read_as(run, s, t)) by {
        reveal(batched_requests_read_as);
    }
    reveal(oldest_record_read_ensures);
}

/// The batched requests still count as read if some `taken` became false since
/// (`lemma_read_taken`): from `start`, the session at the wait, to `now`.
proof fn lemma_still_read<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    start: ExecutionState<'a, P, L, R, F, B, K, W>,
    now: ExecutionState<'a, P, L, R, F, B, K, W>,
    record: u64,
    requests: Seq<LaunchedBatchedRequest>,
    reqs: Seq<ReqName>,
    js: Seq<BatchedRequestResult<W>>,
    ks: Seq<BatchedRequestResult<W>>,
)
    requires
        exists|run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
            rows_read(run, record, requests, reqs, js) && run[0].wait_for_ensures(
                &start,
                InvocationId(record),
                Ok(()),
            ) && run.last() == now,
        ks.len() == js.len(),
        forall|k: int|
            0 <= k < js.len() ==> #[trigger] ks[k] == (BatchedRequestResult {
                taken: ks[k].taken,
                ..js[k]
            }) && (ks[k].taken ==> js[k].taken),
    ensures
        exists|run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
            rows_read(run, record, requests, reqs, ks) && run[0].wait_for_ensures(
                &start,
                InvocationId(record),
                Ok(()),
            ) && run.last() == now,
{
    let run = choose|run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
        rows_read(run, record, requests, reqs, js) && run[0].wait_for_ensures(
            &start,
            InvocationId(record),
            Ok(()),
        ) && run.last() == now;
    lemma_read_taken(run, record, requests, reqs, js, ks);
}

/// The second call did what `deliver_completed_tokens_ensures` says: `mid` is the session after the
/// last batched request, and only step names were released since. `learned`: the session once the
/// steps had learned their tokens, before the first batched request was delivered.
proof fn lemma_deliver_completed_tokens_ensures<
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
    learned: ExecutionState<'a, P, L, R, F, B, K, W>,
    mid: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: ExecutionState<'a, P, L, R, F, B, K, W>,
    s: ServedActiveRequests<W>,
    t: ServedActiveRequests<W>,
)
    requires
        tokens_learned(a, learned, s.ghost_slot_table().returned_requests()),
        exists|run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
            batched_requests_delivered(
                run,
                s.ghost_slot_table().returned_requests(),
                t.ghost_slot_table().returned_requests(),
            ) && run[0] == learned && run.last() == mid,
        steps_let_go(mid, b),
    ensures
        deliver_completed_tokens_ensures(a, b, s, t),
{
    let run = choose|run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
        batched_requests_delivered(
            run,
            s.ghost_slot_table().returned_requests(),
            t.ghost_slot_table().returned_requests(),
        ) && run[0] == learned && run.last() == mid;
    assert(requests_after_delivery(run, s, t)) by {
        reveal(requests_after_delivery);
    }
    reveal(deliver_completed_tokens_ensures);
}

/// **The batched requests of the record `next` were looked up in session `lent`, and the request
/// slots `s` still have them** (`early`; `look`: the batched requests as they were asked for).
/// `None`: none was looked up.
#[verifier::opaque]
spec fn looked_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    lent: ExecutionState<'a, P, L, R, F, B, K, W>,
    look: Seq<NamedBatchedRequest>,
    early: Option<Early<L>>,
    next: Option<(u32, &[u32])>,
    s: ActiveRequestTable<W>,
) -> bool {
    early matches Some(e) ==> next matches Some(n) && {
        &&& lent.holds() && lent.early_right(look, s.room.on@, e) && no_request_slot_twice(
            s.room.on@,
        ) && order_right(s.request_slot_table.order(), s.active_requests@.len())
        &&& batched_requests_stand(
            s.active_requests@,
            s.request_slot_table,
            n.1@,
            s.shape,
            look,
            e.fed@,
        ) && on_stand(s.request_slot_table.order(), n.1@, s.room.on@)
    }
}

/// The request slots still have the batched requests that were looked up after each took its token
/// in.
proof fn lemma_looked_stands<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    lent: ExecutionState<'a, P, L, R, F, B, K, W>,
    look: Seq<NamedBatchedRequest>,
    early: Option<Early<L>>,
    next: Option<(u32, &[u32])>,
    s: ActiveRequestTable<W>,
    t: ActiveRequestTable<W>,
)
    requires
        looked_right(lent, look, early, next, s) && t.stands_as(s),
    ensures
        looked_right(lent, look, early, next, t),
{
    reveal(looked_right);
    if early is Some {
        lemma_batched_requests_stand(
            s.active_requests@,
            s.request_slot_table,
            t.active_requests@,
            t.request_slot_table,
            (next->0).1@,
            t.shape,
            (look, early->0.fed@),
        );
    }
}

/// The number of the oldest record that the request slots have in flight: the one that the next
/// step waits for.
pub closed spec fn awaited<W>(s: ServedActiveRequests<W>) -> InvocationId {
    InvocationId(s.ghost_slot_table().flights.flight(0).record)
}

/// The request slots have a record in flight whose tokens were not read.
pub closed spec fn waits_for<W>(s: ServedActiveRequests<W>) -> bool {
    s.there() && s.ghost_slot_table().records_in_flight() > 0 && !s.ghost_slot_table().has_read()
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
    /// **Waits for the oldest record, reads its tokens, and submits the next record from them**
    /// (`next`: its plan, and the steps of each batched request). No client gets the tokens before
    /// [`CheckedExecution::deliver_completed_tokens`].
    ///
    /// While the devices work, the batched requests of the next record are written and looked up,
    /// so that after the wait only their tokens are missing. `joins`: a request slot is free, so a
    /// waiting request could take it. Then nothing is submitted if a request waits. This is asked
    /// after the wait, so one that came while the devices worked is seen. The same holds without a
    /// free request slot if the client of a request that has one has left by then: that slot will
    /// be free for the next request. Nothing is submitted either for a rule with proposed tokens,
    /// when nothing was in flight, or when a record was read before and is not delivered yet.
    pub fn wait_and_maybe_submit(
        self,
        active_requests: &mut ServedActiveRequests<W>,
        next: Option<(u32, &[u32])>,
        joins: bool,
    ) -> (o: (Self, Result<NextSubmitResult, CallErr>))
        ensures
            Gate::same_server(&o.0.gate(), &self.gate()),
            o.0.execution_state().grew(&self.execution_state()) && o.0.execution_state().submitted()
                == self.execution_state().submitted(),
            // No client was given anything.
            o.0.execution_state().history() == self.execution_state().history(),
            final(active_requests).there() == old(active_requests).there(),
            match o.1 {
                Ok(r) => if waits_for(*old(active_requests)) {
                    exists|mid: ExecutionState<'a, P, L, R, F, B, K, W>, t: ServedActiveRequests<W>|
                     #[trigger]
                        oldest_record_read_ensures(
                            self.execution_state(),
                            mid,
                            *old(active_requests),
                            t,
                        ) && old(active_requests).there() && t.ghost_slot_table().unread_records()
                            == old(active_requests).ghost_slot_table().unread_records() - 1
                            && final(active_requests).ghost_slot_table().returned_requests()
                            == t.ghost_slot_table().returned_requests()
                            && final(active_requests).ghost_slot_table().has_read() && match r {
                            NextSubmitResult::No => nothing_new(mid, o.0.execution_state()),
                            NextSubmitResult::Asked(x, _) => next matches Some(n)
                                && submit_batch_ensures(
                                mid,
                                o.0.execution_state(),
                                t,
                                n.0,
                                n.1@,
                                x,
                            ),
                        }
                } else {
                    r is No && steps_let_go(self.execution_state(), o.0.execution_state())
                },
                Err(e) => exists|start: ExecutionState<'a, P, L, R, F, B, K, W>| #[trigger]
                    steps_let_go(self.execution_state(), start)
                        && o.0.execution_state().wait_for_ensures(
                        &start,
                        awaited(*old(active_requests)),
                        Err(e),
                    ),
            },
    {
        let ghost first = self.execution_state();
        proof {
            use_type_invariant(&self);
            lemma_grew_same(first);
            lemma_let_go_none(first);
            reveal(Gate::same_server);
        }
        let Some(mut s) = active_requests.out() else {
            return (self, Ok(NextSubmitResult::No));
        };
        if s.read {
            active_requests.put(s);
            return (self, Ok(NextSubmitResult::No));
        }
        let (owner, early, looked) = self.before_the_wait(&mut s, next);
        let ghost lent = owner.execution_state();
        if s.flights.count() == 0 {
            active_requests.put(s);
            return (owner, Ok(NextSubmitResult::No));
        }
        let ghost seen = *s;
        let (owner, r) = owner.steps_read(&mut s);
        proof {
            lemma_grew_trans(first, lent, owner.execution_state());
        }
        if let Err(e) = r {
            // The path has ended with the wait, so nobody asks for the buffer of the record that
            // was made ahead.
            active_requests.put(s);
            return (owner, Err(e));
        }
        let ghost mid = owner.execution_state();
        let ghost t = ServedActiveRequests { of: Some(s) };
        proof {
            assert(old(active_requests).ghost_slot_table().flights == seen.flights && who_of(
                old(active_requests).ghost_slot_table().active_requests@,
            ) == who_of(seen.active_requests@) && t.ghost_slot_table().returned_requests()
                == s.returned_requests());
            lemma_read_back(first, lent, mid, *old(active_requests), t);
            lemma_looked_stands(lent, looked@, early, next, seen, *s);
        }
        let (owner, sent) = owner.submit_after_read(
            &mut s,
            next,
            joins,
            early,
            Ghost((lent, looked@, t)),
        );
        proof {
            lemma_grew_trans(first, mid, owner.execution_state());
        }
        active_requests.put(s);
        (owner, Ok(sent))
    }

    /// The work done while the devices work, or while nothing is in flight: step names are
    /// released, and the part of the record `next` that does not depend on its tokens is written
    /// and looked up.
    fn before_the_wait(self, s: &mut ActiveRequestTable<W>, next: Option<(u32, &[u32])>) -> (o: (
        Self,
        Option<Early<L>>,
        Ghost<Seq<NamedBatchedRequest>>,
    ))
        requires
            old(s).inv(),
        ensures
            final(s).inv() && final(s).flights == old(s).flights && final(s).read == old(s).read
                && final(s).returned_requests().len() == 0,
            who_of(final(s).active_requests@) == who_of(old(s).active_requests@),
            o.0.gate() == self.gate() && steps_let_go(
                self.execution_state(),
                o.0.execution_state(),
            ),
            o.0.execution_state().grew(&self.execution_state()) && o.0.execution_state().submitted()
                == self.execution_state().submitted() && o.0.execution_state().history()
                == self.execution_state().history(),
            looked_right(o.0.execution_state(), o.2@, o.1, next, *final(s)),
    {
        let ghost first = self.execution_state();
        s.back.clear();
        s.ends.clear();
        // The devices still work, or nothing is in flight: names are released here, not between the
        // tokens and the launch.
        let owner = self.lets_go(s.owed.as_slice());
        s.owed.clear();
        let ghost named = owner.execution_state();
        let owner = owner.release_request_slots(s.left.as_slice());
        s.left.clear();
        let ghost start = owner.execution_state();
        proof {
            lemma_let_go_twice(first, named, start);
        }
        let ghost was = *s;
        // Look up what the next record needs apart from its tokens. With one record in flight the
        // batched requests wait for its tokens. With more, the GPU gives them the tokens, and none
        // waits.
        let looks = s.flights.count() == 1 && !owner.adds_several_steps();
        let (owner, early, looked) = match (looks, next) {
            (true, Some((plan, takes))) => {
                proof {
                    s.lemma_has_batched_request();
                    lemma_no_more(s.order(), s.active_requests@.len());
                }
                let ActiveRequestTable {
                    request_slot_table: lines,
                    active_requests: active,
                    room: space,
                    shape: form,
                    ..
                } = &mut *s;
                owner.look_rows(plan, takes, &*lines, active, space, form)
            },
            _ => {
                proof {
                    use_type_invariant(&owner);
                    start.lemma_lent_none();
                }
                (owner, None, Ghost(Seq::empty()))
            },
        };
        proof {
            if s.shape.form.apart {
                lemma_ledger_same(was.active_requests@, s.active_requests@, s.request_slot_table);
            }
            lemma_lent_submitted(start, owner.execution_state());
            lemma_let_go_twice(first, start, owner.execution_state());
            assert(who_of(s.active_requests@) =~= who_of(was.active_requests@)) by {
                assert forall|x: int| 0 <= x < was.active_requests@.len() implies (
                #[trigger] s.active_requests@[x]).who == was.active_requests@[x].who by {
                    assert(same_active_request(was.active_requests@[x], s.active_requests@[x]));
                }
            }
            reveal(steps_let_go);
            reveal(looked_right);
        }
        (owner, early, looked)
    }

    /// Whether the client of a request that has a request slot left. A client may leave at any
    /// time, so nothing is promised of the answer: it only decides whether the record that is ready
    /// is submitted, or one that is chosen anew.
    fn some_client_left(&self, s: &ActiveRequestTable<W>) -> (b: bool) {
        let taken = s.request_slot_table.request_slots_in_order();
        let mut i = 0;
        while i < taken.len()
            decreases taken.len() - i,
        {
            let slot = taken[i] as usize;
            if slot < s.active_requests.len() && !self.is_live(s.active_requests[slot].who) {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Submits the record `next` from the tokens that were just read, unless a request waits that
    /// can have a request slot: one is free (`joins`), or the client of a request that has one
    /// left. `early`: what was looked up of its batched requests before their tokens were there.
    /// `look`: the session and the batched requests at that time, and the request slots as they
    /// are.
    #[allow(clippy::type_complexity, reason = "for the proof: the session and the rows when they were looked up, and the active requests")]
    fn submit_after_read(
        self,
        s: &mut ActiveRequestTable<W>,
        next: Option<(u32, &[u32])>,
        joins: bool,
        early: Option<Early<L>>,
        Ghost(look): Ghost<
            (
                ExecutionState<'a, P, L, R, F, B, K, W>,
                Seq<NamedBatchedRequest>,
                ServedActiveRequests<W>,
            ),
        >,
    ) -> (o: (Self, NextSubmitResult))
        requires
            old(s).inv() && look.2.there() && look.2.ghost_slot_table() == *old(s),
            waited(look.0, self.execution_state()) && looked_right(
                look.0,
                look.1,
                early,
                next,
                *old(s),
            ),
        ensures
            final(s).inv() && final(s).returned_requests() == old(s).returned_requests()
                && final(s).read == old(s).read,
            Gate::same_server(&o.0.gate(), &self.gate()),
            o.0.execution_state().grew(&self.execution_state()) && o.0.execution_state().submitted()
                == self.execution_state().submitted(),
            o.0.execution_state().history() == self.execution_state().history(),
            match o.1 {
                NextSubmitResult::No => nothing_new(self.execution_state(), o.0.execution_state()),
                NextSubmitResult::Asked(x, _) => next matches Some(n) && submit_batch_ensures(
                    self.execution_state(),
                    o.0.execution_state(),
                    look.2,
                    n.0,
                    n.1@,
                    x,
                ),
            },
    {
        let ghost mid = self.execution_state();
        // Asked after the wait, right before the launch.
        let goes = next.is_some() && !(self.adds_several_steps() || self.state.somebody_waits() && (
        joins || self.some_client_left(&*s)));
        let (true, Some(asked)) = (goes, next) else {
            proof {
                reveal(looked_right);
                look.0.lemma_early_block_on_side(self.execution_state(), look.1, s.room.on@, early);
            }
            let owner = self.gives_back(early);
            proof {
                reveal(nothing_new);
                reveal(Gate::same_server);
            }
            return (owner, NextSubmitResult::No);
        };
        proof {
            reveal(looked_right);
        }
        let (owner, x) = self.steps_go(s, asked, early, Ghost((look.0, look.1)));
        let made = if x.is_ok() {
            s.room.made
        } else {
            BlockOrigin::Never
        };
        let x = match x {
            Ok(k) => Ok(k),
            Err(no) => Err(BatchRefusal::Row(no)),
        };
        assert(submit_batch_ensures(mid, owner.execution_state(), look.2, asked.0, asked.1@, x))
            by {
            reveal(submit_batch_ensures);
        }
        (owner, NextSubmitResult::Asked(x, made))
    }

    /// Waits for the oldest record of the request slots `s`, reads its tokens, and lets each
    /// request slot take its token in.
    fn steps_read(self, s: &mut ActiveRequestTable<W>) -> (o: (Self, Result<(), CallErr>))
        requires
            old(s).inv() && old(s).records_in_flight() > 0 && !old(s).read && old(
                s,
            ).returned_requests().len() == 0,
        ensures
            o.0.gate() == self.gate(),
            o.0.execution_state().grew(&self.execution_state()) && o.0.execution_state().submitted()
                == self.execution_state().submitted(),
            o.0.execution_state().history() == self.execution_state().history(),
            final(s).inv() && final(s).stands_as(*old(s)) && final(s).flights == old(s).flights,
            o.1 is Ok ==> waited(self.execution_state(), o.0.execution_state()),
            match o.1 {
                Ok(_) => final(s).read && exists|run: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>|
                 #[trigger]
                    rows_read(
                        run,
                        old(s).flights.flight(0).record,
                        old(s).flights.flight(0).requests@,
                        who_of(old(s).active_requests@),
                        final(s).returned_requests(),
                    ) && run[0].wait_for_ensures(
                        &self.execution_state(),
                        InvocationId(old(s).flights.flight(0).record),
                        Ok(()),
                    ) && run.last() == o.0.execution_state(),
                Err(e) => !final(s).read && o.0.execution_state().wait_for_ensures(
                    &self.execution_state(),
                    InvocationId(old(s).flights.flight(0).record),
                    Err(e),
                ),
            },
    {
        let ghost was = *s;
        let mut js: Vec<BatchedRequestResult<W>> = Vec::new();
        core::mem::swap(&mut js, &mut s.back);
        let f = s.flights.oldest_flight();
        assert(*f == was.flights.flight(0));
        assert forall|i: int| 0 <= i < f.requests@.len() implies (
        #[trigger] f.requests@[i]).request_slot < s.active_requests@.len() by {
            assert(was.flights.flight(0).requests@[i].request_slot < was.active_requests@.len());
        }
        let ghost start = self.execution_state();
        let (owner, r) = self.read_oldest_outputs(
            f.record,
            f.requests.as_slice(),
            s.active_requests.as_slice(),
            &mut js,
        );
        let ghost brought = js@;
        core::mem::swap(&mut js, &mut s.back);
        if r.is_err() {
            return (owner, r);
        }
        let mut i: usize = 0;
        while i < s.back.len()
            invariant
                i <= s.returned_requests().len() == brought.len() && s.inv() && s.flights
                    == was.flights && !s.read && s.stands_as(was),
                forall|k: int|
                    0 <= k < brought.len() ==> #[trigger] s.returned_requests()[k] == (
                    BatchedRequestResult { taken: s.returned_requests()[k].taken, ..brought[k] })
                        && (s.returned_requests()[k].taken ==> brought[k].taken),
            decreases s.back@.len() - i,
        {
            let ghost (before, mid) = (s.returned_requests(), *s);
            s.takes_in(i);
            proof {
                assert forall|k: int|
                    0 <= k < brought.len() implies #[trigger] s.returned_requests()[k] == (
                BatchedRequestResult { taken: s.returned_requests()[k].taken, ..brought[k] }) && (
                s.returned_requests()[k].taken ==> brought[k].taken) by {
                    assert(before[k] == (BatchedRequestResult {
                        taken: before[k].taken,
                        ..brought[k]
                    }));
                }
                assert forall|x: int| 0 <= x < was.active_requests@.len() implies waits_as_before(
                    was.active_requests@[x],
                    #[trigger] s.active_requests@[x],
                ) && s.request_slot_table.row(x).old == was.request_slot_table.row(x).old
                    && s.request_slot_table.row(x).prompt == was.request_slot_table.row(x).prompt
                    && s.request_slot_table.form() == was.request_slot_table.form() by {
                    assert(waits_as_before(was.active_requests@[x], mid.active_requests@[x]));
                }
            }
            i += 1;
        }
        s.read = true;
        proof {
            let f = was.flights.flight(0);
            lemma_still_read(
                start,
                owner.execution_state(),
                f.record,
                f.requests@,
                who_of(was.active_requests@),
                brought,
                s.returned_requests(),
            );
        }
        (owner, Ok(()))
    }

    /// **Delivers the tokens that were read to the requests that they ran for**; requests that end
    /// with them leave. A step of such a request may already be in flight: its request slot is then
    /// free once that record is delivered. If nothing was read, nothing is done.
    pub fn deliver_completed_tokens(self, active_requests: &mut ServedActiveRequests<W>) -> (o:
        Self)
        ensures
            released_extends(&o.gate(), &self.gate()),
            o.execution_state().grew(&self.execution_state()) && o.execution_state().submitted()
                == self.execution_state().submitted(),
            final(active_requests).there() == old(active_requests).there() && (
            final(active_requests).there()
                ==> !final(active_requests).ghost_slot_table().has_read()),
            if old(active_requests).there() && old(active_requests).ghost_slot_table().has_read() {
                deliver_completed_tokens_ensures(
                    self.execution_state(),
                    o.execution_state(),
                    *old(active_requests),
                    *final(active_requests),
                )
            } else {
                o.execution_state() == self.execution_state()
            },
    {
        let ghost first = self.execution_state();
        proof {
            use_type_invariant(&self);
            reveal(released_extends);
            lemma_grew_same(first);
        }
        let Some(mut s) = active_requests.out() else {
            return self;
        };
        if !s.read {
            s.back.clear();
            active_requests.put(s);
            return self;
        }
        let ghost was = *s;
        // The delivery takes the outputs out, so the steps learn their tokens first.
        let owner = self.learn_read_tokens(&mut s);
        let ghost learned = owner.execution_state();
        proof {
            lemma_tokens_learned(first, learned, was.returned_requests());
        }
        let owner = owner.deliver_batched_requests(&mut s.back);
        let ghost (after_read, requests) = (owner.execution_state(), s.returned_requests());
        let owner = owner.settle_oldest_batch_pages(&mut s);
        let ghost judged = owner.execution_state();
        let owner = owner.finish_oldest_record(&mut s);
        proof {
            lemma_let_go_twice(after_read, judged, owner.execution_state());
            assert(owner.execution_state().grew(&after_read) && owner.execution_state().submitted()
                == after_read.submitted()) by {
                reveal(steps_let_go);
            }
            lemma_grew_trans(first, learned, after_read);
            lemma_grew_trans(first, after_read, owner.execution_state());
        }
        active_requests.put(s);
        proof {
            assert(active_requests.ghost_slot_table().returned_requests() == requests && old(
                active_requests,
            ).ghost_slot_table().returned_requests() == was.returned_requests());
            lemma_deliver_completed_tokens_ensures(
                first,
                learned,
                after_read,
                owner.execution_state(),
                *old(active_requests),
                *active_requests,
            );
        }
        owner
    }

    /// The clients have the tokens of the oldest record of `s`: its steps are judged, the pages
    /// that they filled are offered to the cache, and the pages before the window leave.
    fn settle_oldest_batch_pages(self, s: &mut ActiveRequestTable<W>) -> (o: Self)
        requires
            old(s).inv() && old(s).has_read(),
        ensures
            final(s).inv() && final(s).returned_requests() == old(s).returned_requests()
                && final(s).has_read(),
            steps_let_go(self.execution_state(), o.execution_state()) && o.gate() == self.gate(),
    {
        let ghost first = self.execution_state();
        let f = s.flights.oldest_flight();
        let owner = self.settle_batched_requests(f.requests.as_slice(), s.back.as_slice());
        let ghost verdict = owner.execution_state();
        // The pages of a request with a fault are not for the cache: those that wait are no longer
        // offered.
        faults_wait_not(s.back.as_slice(), &mut s.waits, &mut s.owed);
        // A request whose first token is its last one leaves in this call and takes its pages
        // along. So its pages are offered before any token is delivered. No page of the record that
        // was launched meanwhile is judged yet, so none of those is offered.
        let (owner, kept) = owner.offer_waiting_pages(&mut s.waits, 0, true);
        s.early = s.early.saturating_add(kept);
        let ghost offered = owner.execution_state();
        // If no page waits, those before the window leave: a request slot holds there what a
        // request is counted for, however long its prompt is. A page waits if a batched request
        // with proposed tokens filled it, for its step comes with the verdict. Then all pages
        // before the window leave after that page (`cache_full_pages`).
        let owner = owner.release_window_pages(s.request_slot_table.request_slots_in_order());
        proof {
            lemma_let_go_twice(first, verdict, offered);
            lemma_let_go_twice(first, offered, owner.execution_state());
        }
        owner
    }

    /// The oldest record of `s` is over (`ActiveRequestTable::retire_oldest_batch`): the request
    /// slots that this frees give their pages back, and with nothing in flight the names that are
    /// owed are let go.
    fn finish_oldest_record(self, s: &mut ActiveRequestTable<W>) -> (o: Self)
        requires
            old(s).inv() && old(s).has_read(),
        ensures
            final(s).inv() && final(s).returned_requests() == old(s).returned_requests()
                && !final(s).has_read(),
            steps_let_go(self.execution_state(), o.execution_state()) && o.gate() == self.gate(),
    {
        s.retire_oldest_batch();
        let owner = self.release_request_slots(s.left.as_slice());
        s.left.clear();
        if s.flights.count() != 0 {
            return owner;
        }
        // There may be no other record that would let them go.

        let ghost freed = owner.execution_state();
        let owner = owner.lets_go(s.owed.as_slice());
        s.owed.clear();
        proof {
            lemma_let_go_twice(self.execution_state(), freed, owner.execution_state());
        }
        owner
    }
}

impl<W> ActiveRequestTable<W> {
    /// The oldest record is over and its tokens are heard: a request that is over by them leaves,
    /// and a request slot that nothing in flight names any more is free.
    fn retire_oldest_batch(&mut self)
        requires
            old(self).inv() && old(self).records_in_flight() > 0,
        ensures
            final(self).inv() && final(self).returned_requests() == old(self).returned_requests()
                && !final(self).has_read(),
    {
        self.record_over();
        self.hears();
        wait_too(&mut self.waits, &mut self.ends);
        self.free_up();
    }
}

} // verus!
pub use answer::NextSubmitResult;

/// What `wait_and_maybe_submit` answers.
mod answer {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::super::super::super::names::{InvocationId, BlockOrigin};
    use super::super::super::go::BatchRefusal;
    use vstd::prelude::*;

    verus! {

/// What became of the record that was to be submitted.
pub enum NextSubmitResult {
    /// None was asked for, or a request waits that can have a request slot, or nothing may be
    /// submitted yet: nothing was.
    No,
    /// It was asked for, and the answer is that of `submit_batch`. With it: how the record's block
    /// came about, if it went.
    Asked(Result<InvocationId, BatchRefusal>, BlockOrigin),
}

} // verus!
}
