//! A third party's engine behind Coral's `Engine` trait: no session and no device of Coral's, and
//! still Coral's server runs it.
use coral_runtime_executor::{PendingAdmission, RequestQueue, Engine, ItemStream, NextPoll};
use coral_runtime_requests::{
    EndWire, FaultWire, ModelInfo, RequestWire, ServerEndReason, StreamItemWire, SubmitErrorWire,
    WaitingClient,
};
use vstd::prelude::*;

verus! {

/// An engine that runs so many turns and has no device.
pub struct Countdown {
    left: u64,
}

/// Its clients' end: every request ends at once.
pub struct RequestSender;

/// An answer, once.
pub struct Told(bool);

/// The items of a request that ends at once.
pub struct Over(bool);

impl RequestQueue for RequestSender {
    type Answer = Told;

    fn ask(&self, _r: RequestWire) -> Told {
        Told(false)
    }
}

impl PendingAdmission for Told {
    type Stream = Over;

    fn take(&mut self) -> Option<Result<Over, SubmitErrorWire>> {
        if self.0 {
            return None;
        }
        self.0 = true;
        Some(Ok(Over(false)))
    }

    fn give_up(self) {
    }
}

impl ItemStream for Over {
    fn try_next(&mut self) -> Option<StreamItemWire> {
        if self.0 {
            return None;
        }
        self.0 = true;
        Some(StreamItemWire::End(EndWire::Done))
    }

    fn wake_on(&mut self, _number: WaitingClient) {
    }

    fn stop(self, _k: u32) {
    }
}

/// That it ended.
pub struct Ended;

impl Countdown {
    /// It runs `turns` turns.
    pub fn new(turns: u64) -> Self {
        Countdown { left: turns }
    }
}

impl Engine for Countdown {
    type Client = RequestSender;

    type Closed = Ended;

    fn client(&self) -> Result<RequestSender, FaultWire> {
        Ok(RequestSender)
    }

    fn model_info(&self) -> Option<ModelInfo> {
        Some(ModelInfo { name: Vec::new(), rules: Vec::new(), max_request_tokens: 0, width: 1 })
    }

    fn poll(&mut self) -> Result<NextPoll, FaultWire> {
        if self.left == 0 {
            return Ok(NextPoll::Idle);
        }
        self.left = self.left - 1;
        Ok(NextPoll::Now)
    }

    fn close(self, _why: ServerEndReason) -> Result<Ended, FaultWire> {
        Ok(Ended)
    }
}

} // verus!
