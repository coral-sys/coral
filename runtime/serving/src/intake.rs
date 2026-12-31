//! How plain code asks a running session for a request's output.
#[cfg(verus_keep_ghost)]
use crate::convert::request_of;
use crate::convert::{refusal_out, request};
use crate::RequestStream;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::StreamItem;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqInput;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::release::as_client_items;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ItemV;
use coral_runtime_requests::{RequestWire, SubmitErrorWire, WaitingClient};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

verus! {

/// **The clients' end of a session's queue.** Threads share one in an `Arc`: it has no `Clone`,
/// because Verus's API check of this crate refuses every use of that trait. It has no public
/// constructor: the session that it asks gives it out.
pub struct Intake {
    /// The engine's.
    inner: coral_runtime_execution::session::control::intake::SubmissionSender<WaitingClient>,
}

impl Intake {
    /// The engine's own end of the queue.
    pub closed spec fn front(
        &self,
    ) -> coral_runtime_execution::session::control::intake::SubmissionSender<WaitingClient> {
        self.inner
    }

    /// The engine's end of a session's queue, as plain code may ask it.
    pub(crate) fn of(
        inner: coral_runtime_execution::session::control::intake::SubmissionSender<WaitingClient>,
    ) -> (r: Self)
        ensures
            r.front() == inner && r.session() == inner.session() && r.gate() == inner.gate(),
    {
        Intake { inner }
    }

    /// Which requests the session serves.
    pub closed spec fn serves(&self) -> spec_fn(ReqInput) -> bool {
        self.inner.serves()
    }

    /// The emitter that makes its streams: one for each session.
    pub closed spec fn session(&self) -> Loc {
        self.inner.session()
    }

    /// The names of the session's gate, which lets the tokens of its streams out.
    pub closed spec fn gate(&self) -> (Loc, Loc) {
        self.inner.gate()
    }

    /// **Asks for request `r`**, and gives the place where its answer comes. Never waits. The
    /// engine is asked for what `r` says, field by field. Its label comes back with its root, and
    /// nothing is promised of it.
    pub fn ask(&self, r: RequestWire) -> (a: PendingAnswer)
        ensures
            a.serves() == self.serves() && a.session() == self.session() && a.gate() == self.gate(),
            a.request() == request_of(r) && !a.answer_taken(),
    {
        let label = r.label;
        PendingAnswer { inner: self.inner.ask(request(r), label) }
    }
}

/// **The place where one request's answer comes.** Not `Clone`. A client that stops waiting has to
/// call [`PendingAnswer::give_up`]: a forgotten one leaves the request running with nobody to read
/// it.
pub struct PendingAnswer {
    /// The engine's.
    inner: coral_runtime_execution::session::control::intake::AnswerReader<WaitingClient>,
}

impl PendingAnswer {
    /// Which requests the session that was asked serves.
    pub closed spec fn serves(&self) -> spec_fn(ReqInput) -> bool {
        self.inner.serves()
    }

    /// The emitter of the session that was asked.
    pub closed spec fn session(&self) -> Loc {
        self.inner.session()
    }

    /// The names of its gate.
    pub closed spec fn gate(&self) -> (Loc, Loc) {
        self.inner.gate()
    }

    /// The request that asked.
    pub closed spec fn request(&self) -> ReqInput {
        self.inner.request()
    }

    /// The answer was taken.
    pub closed spec fn answer_taken(&self) -> bool {
        self.inner.answer_taken()
    }

    /// **Takes the answer.** Never waits. `None`: there is none yet, so look again later; it may
    /// never come. The answer comes once, and a later call gets `Faulted`. The stream was made by
    /// the session that was asked, for a request that asks for the same and that the session
    /// serves, and nothing of it was read. **It gives the tokens of the session's one gate**, where
    /// this very request was asked.
    pub fn take(&mut self) -> (a: Option<Result<RequestStream, SubmitErrorWire>>)
        ensures
            final(self).serves() == old(self).serves() && final(self).session() == old(
                self,
            ).session(),
            final(self).gate() == old(self).gate(),
            final(self).request() == old(self).request() && final(self).answer_taken() == a is Some,
            old(self).answer_taken() ==> a matches Some(Err(SubmitErrorWire::Faulted)),
            a matches Some(Ok(s)) ==> {
                &&& (old(self).serves())(old(self).request())
                &&& s.session() == old(self).session() && s.request() == old(self).request()
                &&& s.items() == Seq::<StreamItem>::empty() && !s.ended()
                &&& s.gate() == old(self).gate() && s.read() == Seq::<ItemV>::empty()
            },
    {
        match self.inner.take() {
            None => None,
            Some(Err(e)) => Some(Err(refusal_out(e))),
            Some(Ok(s)) => {
                assert(as_client_items(s.items()) =~= Seq::<ItemV>::empty());
                Some(Ok(RequestStream::of(s)))
            },
        }
    }

    /// Keeps the number `waiter` until the answer comes; the session then returns it, so that this
    /// client is woken. It keeps none for an answer that is there already, so the client takes once
    /// more after this call and before it sleeps.
    pub fn wake_on(&mut self, waiter: WaitingClient)
        ensures
            *final(self) == *old(self),
    {
        let _ready = self.inner.park(waiter);
    }

    /// **Gives the answer up.** The request ends as one whose client left.
    pub fn give_up(self) {
        self.inner.give_up()
    }
}

} // verus!
