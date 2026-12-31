//! The checked calls of a serving root (`super::root`): one text, compiled once for each root by
//! the module of its card.
use super::root::{LmClosed, LmIntake, LmNotStarted, LmActiveRequests, LmSeen, LmStream};
#[cfg(verus_keep_ghost)]
use super::root::{ended, started, SEVERAL_DEPTH, SEVERAL_FEED};
#[cfg(verus_keep_ghost)]
use crate::claimed::{as_claimed, covered};
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::claim::claimed;
use coral_runtime_executor::{PendingAdmission, RequestQueue, Executor, ItemStream, BatchExecutor};
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire, SessionConfig};
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::{
    longest_fits, request_of, item_of_wire, ItemV, RunningSession, ServingSession,
    DeviceRecordsSeen,
};
use coral_runtime_requests::{
    AdmittedWire, CallErrWire, FaultWire, RequestWire, BatchedRequestResultWire, StreamItemWire,
};
use vstd::prelude::*;

/// An open target of this root.
type LmSession = super::root::LmSession<super::Picks>;

/// A running session of this root.
type LmRunningSession = super::root::LmRunningSession<super::Picks>;

verus! {

/// A session that started has the most rows that its settings name, and is coral-runtime-serving's;
/// one that did not says why, and how the close of the devices of `s` ended. On more than one GPU
/// it has no more submissions on their way than its root's constant, and takes no word on the GPU
/// unless the root says that it may.
#[allow(clippy::result_large_err, reason = "a refusal is built once, when the session starts, and ends it")]
pub fn starts(s: LmSession, c: SessionConfig) -> (r: Result<
    LmRunningSession,
    (OpenRefusedWire, Result<LmClosed, FaultWire>),
>)
    ensures
        r matches Ok(x) ==> x.session().whole() && x.session().runs_as(c)
            && x.session().execution_state().spec_max_request_steps() == c.max_request_tokens
            && longest_fits(c),
        // It keeps the target, so the pins that the root's `open` ensures, and what it was opened
        // for: with them `claimed` says whose pins.
        r matches Ok(x) ==> x.session().target() == s.target() && forall|given: OpenConfig|
         #[trigger]
            s.opened_for(given) ==> x.session().opened_for(given),
        // The root picks how a row of a request's input is written: as a token.
        r matches Ok(x) ==> x.rows_are_tokens(),
        r matches Ok(x) ==> x.on_several() ==> c.max_submissions_in_flight <= SEVERAL_DEPTH && (
        x.feeds() ==> SEVERAL_FEED),
        r matches Err((_, Ok(k))) ==> s.session().whole() && s.session().ended_by(k.end()),
{
    proof {
        reveal(ServingSession::running_says);
        s.lemma_session();
    }
    let r = s.running(c);
    let ghost told = started(r);
    match r {
        Ok(x) => {
            proof {
                x.lemma_session();
                assert(told == Ok::<_, coral_runtime_serving::NotStarted>(x.session()));
            }
            Ok(x)
        },
        Err(n) => Err(parts(n)),
    }
}

/// What a start that was refused says, both parts.
fn parts(n: LmNotStarted) -> (r: (OpenRefusedWire, Result<LmClosed, FaultWire>))
    ensures
        started(Err::<LmRunningSession, _>(n)) == Err::<_, coral_runtime_serving::NotStarted>(
            coral_runtime_serving::NotStarted { why: r.0, closed: ended(r.1) },
        ),
        r.1 == n.closed(),
{
    n.into_parts()
}

/// The close that comes back is the one of this session's devices.
pub fn ends(s: LmRunningSession) -> (r: Result<LmClosed, FaultWire>)
    ensures
        r matches Ok(k) ==> s.session().whole() && s.session().ended_by(k.end()),
{
    proof {
        reveal(RunningSession::close_says);
        s.lemma_session();
    }
    s.close()
}

/// **A record that comes back by request slots takes back nothing that a client was given**,
/// whether the next one goes right after it or not, and the session is still the one that was
/// opened, whose clients' words are claimed.
pub fn take_record_back(
    s: &mut LmRunningSession,
    active_requests: &mut LmActiveRequests,
    next: Option<(u32, &[u32])>,
    js: &mut Vec<BatchedRequestResultWire>,
) -> (r: Result<(), CallErrWire>)
    ensures
        old(s).whole() ==> final(s).whole() && old(
            s,
        ).session().execution_state().history().is_prefix_of(
            final(s).session().execution_state().history(),
        ),
        forall|c: OpenConfig| #[trigger] final(s).opened_for(c) == old(s).opened_for(c),
        final(s).whole() ==> final(s).all_claimed(),
{
    let mut ends = Vec::new();
    let _went = s.wait_and_maybe_submit(active_requests, next, true, &mut ends);
    let ghost mid = s.session();
    let r = s.deliver_completed_tokens(active_requests, js);
    proof {
        // Whose files and whose words they are stands in the root's own contract. What was given
        // before is one layer down.
        if old(s).whole() {
            assert(old(s).session().execution_state().history().is_prefix_of(
                s.session().execution_state().history(),
            )) by {
                reveal(RunningSession::wait_and_maybe_submit_says);
                reveal(RunningSession::deliver_completed_tokens_says);
                old(s).lemma_session();
                mid.execution_state().lemma_grew(&old(s).session().execution_state());
                s.session().execution_state().lemma_grew(&mid.execution_state());
            }
        }
    }
    r
}

/// The clients' end of the queue is the one of this session, and its streams come from the
/// session's own maker.
pub fn asks(s: &LmRunningSession) -> (r: Option<LmIntake>)
    ensures
        r matches Some(f) ==> s.session().execution_state().served_by(f.queue().front())
            && f.session() == s.session().clients_at(),
{
    proof {
        reveal(RunningSession::intake_says);
    }
    let r = s.intake();
    proof {
        if let Some(f) = &r {
            f.lemma_queue();
        }
    }
    r
}

/// The client of a stream that this session made was told what the session was given for it.
pub fn claims_for_stream(s: &LmRunningSession, x: &LmStream)
    ensures
        s.whole() && x.session() == s.clients_at() ==> s.session().client_read_sent_chunks(
            x.stream(),
        ) && x.stream().items() == x.items(),
{
    proof {
        reveal(RunningSession::stream_read_and_claimed);
        s.lemma_session();
        x.lemma_stream();
    }
    s.claim_for_stream(x);
}

/// **One client of the root**: its stream, all that it read from it, and what it asked
/// (`crate::claimed::OneClient`, through the root).
pub struct LmClient {
    /// Its stream.
    pub stream: LmStream,
    /// Every item that it read, in order.
    pub got: Vec<StreamItemWire>,
    /// What it asked.
    pub asked: Ghost<RequestWire>,
}

impl LmClient {
    /// It holds all that was read from its stream, which answers what it asked.
    pub open spec fn right(&self) -> bool {
        self.stream.read() == as_claimed(self.got@) && self.stream.request() == request_of(
            self.asked@,
        )
    }

    /// The client that asked `asked` and was given `stream`, from which nothing was read.
    pub fn new(stream: LmStream, asked: Ghost<RequestWire>) -> (r: Self)
        requires
            stream.read() == Seq::<ItemV>::empty() && stream.request() == request_of(asked@),
        ensures
            r.right() && r.stream == stream && r.asked == asked && r.got@.len() == 0,
    {
        let got: Vec<StreamItemWire> = Vec::new();
        assert(as_claimed(got@) =~= Seq::<ItemV>::empty());
        LmClient { stream, got, asked }
    }

    /// Reads on: `most` items, or what lies there now if that is less.
    pub fn hear(&mut self, most: usize)
        requires
            old(self).right(),
        ensures
            final(self).right() && final(self).asked == old(self).asked,
            final(self).stream.gate() == old(self).stream.gate() && final(self).stream.req() == old(
                self,
            ).stream.req(),
    {
        let mut left = most;
        while left > 0
            invariant
                self.right() && self.asked == old(self).asked,
                self.stream.gate() == old(self).stream.gate() && self.stream.req() == old(
                    self,
                ).stream.req(),
            decreases left,
        {
            let ghost before = self.got@;
            let Some(w) = self.stream.try_next() else {
                return;
            };
            self.got.push(w);
            assert(as_claimed(self.got@) =~= as_claimed(before).push(item_of_wire(w)));
            left -= 1;
        }
    }

    /// **What it holds now is covered**, whatever was done with the session `s` since it asked, if
    /// its stream is of the gate of `s`. None: the state of `s` is lost.
    pub fn claims(&self, s: &LmRunningSession, Ghost(c): Ghost<OpenConfig>) -> (seen: Option<
        LmSeen,
    >)
        requires
            self.right() && s.opened_for(c) && self.stream.gate() == s.gate(),
        ensures
            seen is Some == s.whole(),
            seen matches Some(w) ==> {
                let is = s.session();
                &&& claimed(is, c) && covered(is, self.stream.stream(), self.asked@, self.got@)
                &&& DeviceRecordsSeen::says(&w.seen()) == is.trace().world
            },
    {
        let seen = s.claim_for_stream(&self.stream)?;
        proof {
            reveal(claimed);
            s.lemma_session();
            self.stream.lemma_stream();
            seen.lemma_of(s);
            s.session().lemma_client_tokens_claimed(self.stream.stream());
            let _of = s.session().lemma_opened_from(c);
        }
        Some(seen)
    }
}

/// The first one of `new` gets a request slot.
fn admit_new(s: &LmRunningSession, active_requests: &mut LmActiveRequests, new: &AdmittedWire) {
    if !new.requests.as_slice().is_empty() {
        let root = new.requests[0].root;
        let _request_slot = s.try_admit_request(active_requests, root, 1);
    }
}

/// **What two clients got is covered by the release claim, as a caller of this root can say it**
/// (`crate::claimed::reach`, through the root). The caller has the root's values alone, its own
/// `OpenConfig`, its own two requests and the items that were returned to it. Between the asking
/// and the reading it makes the calls of the serving loop, in an order that asks more than the
/// loop's: while the first one's record runs the second one asks, so none goes right behind it;
/// that one is let in, gets a request slot and is in the next record, and only then are the words
/// of the record before told. The loop tells them before it lets anybody get a request slot. The
/// two were served as two requests. None: the session's state is lost, or one of the two was not
/// let in.
///
/// It asks one thing, that the session was opened for `c`, which the root's `open` and `running`
/// ensure. What the claim itself takes for true of devices, host and kernels stands in
/// `crate::claimed::lemma_what_is_still_assumed`.
#[allow(clippy::type_complexity, reason = "what the caller holds of each client, and the witness")]
pub fn reach(
    s: &mut LmRunningSession,
    Ghost(c): Ghost<OpenConfig>,
    asked: (RequestWire, RequestWire),
    active_requests: &mut LmActiveRequests,
    next: (u32, &[u32]),
) -> (r: Option<(LmClient, LmClient, LmSeen)>)
    requires
        old(s).opened_for(c),
    ensures
        r matches Some((a, b, w)) ==> {
            let is = final(s).session();
            &&& claimed(is, c)
            &&& covered(is, a.stream.stream(), asked.0, a.got@) && covered(
                is,
                b.stream.stream(),
                asked.1,
                b.got@,
            )
            &&& a.stream.req() != b.stream.req()
            &&& DeviceRecordsSeen::says(&w.seen()) == is.trace().world
        },
{
    let ghost (r0, r1) = asked;
    let front = s.intake()?;
    let (plan, takes) = next;
    let (mut js, mut ends) = (Vec::new(), Vec::new());
    let mut one = front.ask(asked.0);
    let _let_in = s.admit_waiting();
    let _went = s.submit_batch(active_requests, plan, takes, &mut ends);
    let mut two = front.ask(asked.1);
    let _back = s.wait_and_maybe_submit(active_requests, Some((plan, takes)), true, &mut ends);
    let new = s.admit_waiting();
    admit_new(&*s, active_requests, &new);
    let _went = s.submit_batch(active_requests, plan, takes, &mut ends);
    let _told = s.deliver_completed_tokens(active_requests, &mut js);
    let (Some(Ok(mut x)), Some(Ok(y))) = (one.take(), two.take()) else {
        return None;
    };
    x.apart(&y);
    let (mut a, mut b) = (LmClient::new(x, Ghost(r0)), LmClient::new(y, Ghost(r1)));
    let mut wake = Vec::new();
    let _out = s.deliver_tokens(&mut wake);
    a.hear(1000);
    b.hear(1000);
    let seen = a.claims(&*s, Ghost(c))?;
    let _same = b.claims(&*s, Ghost(c));
    Some((a, b, seen))
}

} // verus!
