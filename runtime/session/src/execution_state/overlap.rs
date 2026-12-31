//! **A stop, a cancel or a fault while a later record runs.** With two records in flight, the host
//! learns that a request is over when the next record, which still has a batched request of it, is
//! already running. The following holds then, at any depth and for any order of the session's
//! calls:
//!
//! - **1. Its client gets nothing more** (`theorem_over_stays`): the request stays over, no later
//!   delivery is its own, and what was sent to its client stays as it was. After a `wait_for` or
//!   `poll` that returns `Ok`, no output waits for it (`lemma_over_dropped`).
//! - **2. No page that a record in flight took is given back, and no unit of a state that it reads
//!   or writes** (`lemma_record_page_kept`, `lemma_record_unit_kept`), in every state of the
//!   session. The log has both by record, and each has a stamp of at least that record
//!   (`RequestSlotPages::inv`); one with the stamp of a record in flight is not free
//!   (`lemma_page_kept`, `lemma_unit_kept`). Pages and units are counted by one number,
//!   `Stores::last_invocations`. A request slot is given to another request only when nothing in
//!   flight has a batched request of it
//!   (`checked_execution::active_requests::lemma_free_request_slot_runs_nothing`), and the
//!   library's own stores are not told that a record is over before it came back
//!   (`clauses::own_right`).
//!
//! **1 needs no list of calls.** Every call of `CheckedExecution` promises that the session grew
//! (`ExecutionState::grew`), and 1 follows from that alone, over one call or many. The test
//! `grew_stays.rs` of coral-runtime-serving finds a call that does not say so.
use super::*;
#[cfg(verus_keep_ghost)]
use super::names::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::CallErr;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;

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
    /// Request `q` was admitted and is no longer served: it stopped, was cancelled, or a fault
    /// ended it.
    // verus-lint: allow(no-new-open-spec): what the theorem of this file asks of a request, two facts
    pub(super) open spec fn over(&self, q: ReqId) -> bool {
        let ended = !self.live(q);
        self.submitted().contains_key(q) && ended
    }

    /// **`q`, which was over in `old`, is over in this later state, and its client got nothing
    /// since.**
    // verus-lint: allow(no-new-open-spec): what the theorem of this file says, read as stated
    pub(super) open spec fn over_stays(&self, old: &Self, q: ReqId) -> bool {
        &&& self.over(q) && old.history().is_prefix_of(self.history())
        &&& forall|i: int|
            old.history().len() <= i < self.history().len() ==> (#[trigger] self.history()[i]).req
                != q
        &&& self.delivery.emitter().sent_to(q) == old.delivery.emitter().sent_to(q)
    }

    /// The emitter keeps its invariant in every state that holds.
    proof fn lemma_emitter_right(&self)
        requires
            self.holds(),
        ensures
            self.delivery.emitter().inv(&self.handle.rule()),
    {
        let w = self.lemma_a_run();
        let h = self.handle;
        assert(delivery_right(self.delivery, h, self.stitched(w))) by {
            assert(self.run_holds(w));
            reveal(ExecutionState::run_holds);
        }
        reveal(delivery_right);
        self.delivery.lemma_emit::<L::Ops, R>(
            &h.outputs(),
            &h.rule(),
            h.steps().schema(),
            self.stitched(w),
        );
    }
}

/// **1. Once a request is over, its client gets nothing more, whatever is called after that and
/// however many records were in flight.** `a`: the session where it is over; `b`: the same session
/// later, after any of its calls, one or many (`grown::lemma_grew_trans`).
pub(super) proof fn theorem_over_stays<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(a: ExecutionState<'a, P, L, R, F, B, K, W>, b: ExecutionState<'a, P, L, R, F, B, K, W>, q: ReqId)
    requires
        a.holds() && b.holds() && b.grew(&a) && a.over(q),
    ensures
        b.over_stays(&a, q),
{
    b.lemma_grew(&a);
    a.lemma_emitter_right();
    b.lemma_emitter_right();
    a.delivery.lemma_history();
    b.delivery.lemma_history();
    let (e0, e1) = (a.delivery.emitter(), b.delivery.emitter());
    assert(e1.extends(&e0) && b.handle.rule() == a.handle.rule());
    assert(e0.admitted().contains_key(q)) by {
        e0.lemma_submitted(q);
    }
    Emitter::lemma_over_silent(&e0, &e1, &a.handle.rule(), q);
}

/// **After a `wait_for` or a `poll` that returns `Ok` no output waits for a request that is over**:
/// what the last records brought for it is dropped.
pub(super) proof fn lemma_over_dropped<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    n: HostOutputName,
)
    requires
        s.collect_records_ensures(&old, Ok(())),
    ensures
        s.waiting(n) matches Some(x) ==> s.live(x.req),
{
    reveal(ExecutionState::collect_records_ensures);
    if s.waiting(n) is Some {
        assert(s.reads.output(n.number) is Some);
    }
}

/// What the engine says of the request slots' pages in a state that holds: they count no record as
/// over that has not come back.
proof fn lemma_ended_records_collected<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        s.holds(),
    ensures
        s.engine().inv(),
        s.engine().pages().inv() && s.engine().pages().stores().inv()
            && s.engine().pages().stores().last_invocations().1 <= s.reads.collected(),
{
    let w = s.lemma_a_run();
    assert(s.state_holds());
    assert(engine_right(
        s.handle,
        s.policy,
        s.path.startup().step_rule(),
        s.path.startup().opened_from().row_shape,
        s.ran(),
    ) && s.handle.finished_record_count() <= s.reads.collected()) by {
        reveal(ExecutionState::state_holds);
        reveal(watermark_right);
    }
    assert(s.handle.inv()) by {
        reveal(engine_right);
    }
    s.handle.lemma_pages();
    s.handle.pages().lemma_parts();
}

/// **2. A page that has the stamp of a record in flight is not free**, in every state of the
/// session. `used`: record `k` of the session is `k + 1` there.
pub(super) proof fn lemma_page_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, e: int, p: int)
    requires
        s.holds(),
        0 <= e < s.engine().pages().stores().count() && 0 <= p < s.engine().pages().stores().store(
            e,
        ).pool().pages() && s.engine().pages().stores().store(e).pool().used(p)
            > s.reads.collected(),
    ensures
        !(s.engine().pages().stores().store(e).pool().owner(p) is Free),
{
    lemma_ended_records_collected(s);
    let x = s.engine().pages();
    x.stores().lemma_records();
    x.stores().store(e).pool().lemma_not_free(p);
}

/// **2, whole: no page that a record in flight took is free**, in every state of the session.
/// Batched request `r` of record `n`, which has not come back yet, lists page `k` of its request in
/// store `e`.
pub(super) proof fn lemma_record_page_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, n: int, e: int, r: int, k: int)
    requires
        s.holds(),
        0 <= e < s.engine().pages().stores().count(),
        s.reads.collected() <= n < s.engine().taken().len(),
        0 <= r < s.engine().taken()[n].requests.len() && (s.engine().taken()[n].unit)(e, r, k) >= 0,
    ensures
        !(s.engine().pages().stores().store(e).pool().owner(
            (s.engine().taken()[n].unit)(e, r, k),
        ) is Free),
{
    lemma_ended_records_collected(s);
    s.engine().lemma_pages();
    s.engine().pages().lemma_taken_kept(n, e, r, k);
}

/// **2, for the units that keep the request slots' states**: a unit that has the stamp of a record
/// in flight is not free, and a unit that a request slot has was last used, before the request slot
/// got it, by a record that came back.
pub(super) proof fn lemma_unit_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, u: int)
    requires
        s.holds(),
        s.engine().pages().stores().units() matches Some(t) && 0 <= u < t.units(),
    ensures
        ({
            let t = s.engine().pages().stores().units()->0.at(u);
            &&& t.used > s.reads.collected() ==> !(t.owner is Free)
            &&& t.owner is Own || t.owner is UnjudgedStep ==> t.before <= s.reads.collected()
        }),
{
    lemma_ended_records_collected(s);
    let x = s.engine().pages();
    x.stores().lemma_records();
    x.stores().units()->0.lemma_not_free(u);
}

/// **2, for whole units: none that a record in flight reads or writes is free**, in every state of
/// the session. The log has them by record (`CellLog::units`), as the launch gave them to the
/// block.
pub(super) proof fn lemma_record_unit_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, n: int, u: int)
    requires
        s.holds(),
        s.engine().pages().stores().units() matches Some(t) && 0 <= u < t.units()
            && s.reads.collected() <= n < s.engine().pages().log().units.len()
            && s.engine().pages().log().units[n].contains(u),
    ensures
        !(s.engine().pages().stores().units()->0.at(u).owner is Free),
{
    lemma_ended_records_collected(s);
    s.engine().pages().lemma_noted_kept(n, u);
}

} // verus!
