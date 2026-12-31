//! Coral's standard engine over a third party's own executor and controller: [`runtime`] makes an
//! [`Engine`] of the two, and Coral's server runs it.
use crate::countdown::RequestSender;
use coral_runtime_executor::{runtime, Controller, Engine, Executor, NextPoll};
use coral_runtime_requests::{
    AdmittedWire, CallErrWire, InvocationIdWire, FaultWire, ModelInfo, PassWire, ReqIdWire,
    ServerEndReason, StepIdWire, StepSchemaWire, WaitingClient, CallRefusalWire,
};
use vstd::prelude::*;

verus! {

/// An executor that has no device and lets nobody in. It has a number, by which its close is known.
pub struct Numbered {
    number: u64,
    stopped: bool,
}

/// That the executor of this number came to rest.
pub struct AtRest {
    number: u64,
}

impl Numbered {
    /// The executor `number`.
    pub fn new(number: u64) -> Self {
        Numbered { number, stopped: false }
    }

    /// `c` is of this executor, and of no other.
    pub closed spec fn rests(&self, c: AtRest) -> bool {
        c.number == self.number
    }
}

impl Executor for Numbered {
    type Client = RequestSender;

    type Closed = AtRest;

    closed spec fn closed_by(&self, c: AtRest) -> bool {
        self.rests(c)
    }

    fn broken(&self) -> Option<FaultWire> {
        if self.stopped {
            Some(FaultWire::GivenUp)
        } else {
            None
        }
    }

    fn intake(&self) -> Option<RequestSender> {
        Some(RequestSender)
    }

    fn model_info(&self) -> Option<ModelInfo> {
        Some(ModelInfo { name: Vec::new(), rules: Vec::new(), max_request_tokens: 0, width: 1 })
    }

    fn give_up(&mut self) {
        self.stopped = true;
    }

    fn shutdown(&mut self, _why: ServerEndReason) -> Vec<WaitingClient> {
        Vec::new()
    }

    fn close(self) -> Result<AtRest, FaultWire> {
        Ok(AtRest { number: self.number })
    }

    fn admit_waiting(&mut self) -> AdmittedWire {
        AdmittedWire { requests: Vec::new(), wake: Vec::new() }
    }

    fn request_of(&self, _step: StepIdWire) -> Option<ReqIdWire> {
        None
    }

    fn is_live(&self, _q: ReqIdWire) -> bool {
        false
    }

    fn end_request(&mut self, _q: ReqIdWire, _why: ServerEndReason) -> Option<WaitingClient> {
        None
    }

    fn deliver_tokens(&mut self, _wake: &mut Vec<WaitingClient>) -> bool {
        true
    }

    fn shape(&self) -> Option<StepSchemaWire> {
        None
    }

    fn propose(&mut self, _pass: &PassWire) -> Result<InvocationIdWire, CallErrWire> {
        Err(CallErrWire::Refused(CallRefusalWire::NotLive))
    }

    fn proposals(&self, _record: InvocationIdWire) -> Option<Vec<u8>> {
        None
    }

    fn wait_for(&mut self, _record: InvocationIdWire) -> Result<(), CallErrWire> {
        Err(CallErrWire::Refused(CallRefusalWire::NotLive))
    }

    fn try_wait_for(&mut self, _record: InvocationIdWire) -> Result<bool, CallErrWire> {
        Err(CallErrWire::Refused(CallRefusalWire::NotLive))
    }

    fn fitting(&self, _tokens: &[u32]) -> usize {
        0
    }

    fn can_reserve(&self, _q: ReqIdWire) -> bool {
        false
    }

    fn input_token_count(&self, _root: StepIdWire) -> Option<u64> {
        None
    }

    fn max_places(&self, _root: StepIdWire) -> Option<u64> {
        None
    }

    fn drop_step(&mut self, _step: StepIdWire) -> Result<(), CallErrWire> {
        Err(CallErrWire::Refused(CallRefusalWire::NotLive))
    }
}

/// A controller that goes round so many times and then waits for somebody to ask.
pub struct Rounds {
    left: u64,
}

impl Rounds {
    /// It goes round `left` times.
    pub fn new(left: u64) -> Self {
        Rounds { left }
    }
}

impl<E: Executor> Controller<E> for Rounds {
    fn run_iteration(&mut self, executor: &mut E) -> Option<NextPoll> {
        let _nobody = executor.admit_waiting();
        if self.left == 0 {
            return Some(NextPoll::Idle);
        }
        self.left = self.left - 1;
        Some(NextPoll::Now)
    }

    fn pause(&mut self, _wake: Vec<WaitingClient>) {
    }

    fn ended(&mut self, _wake: Vec<WaitingClient>, _all: bool) {
    }
}

/// **What a caller may rely on before the first iteration**: the engine closes the executor that it
/// was made of.
pub fn close_unserved(executor: Numbered, controller: Rounds) -> (r: Result<AtRest, FaultWire>)
    ensures
        r matches Ok(c) ==> executor.rests(c),
{
    runtime(executor, controller).close(ServerEndReason::Cancelled)
}

/// **And after one**: the close is of the executor that the engine holds then, `r.0`. That this is
/// still `executor` nobody promises, for a controller may change it.
pub fn close_after_an_iteration(executor: Numbered, controller: Rounds) -> (r: (
    Ghost<Numbered>,
    Result<AtRest, FaultWire>,
))
    ensures
        r.1 matches Ok(c) ==> r.0@.rests(c),
{
    let mut engine = runtime(executor, controller);
    let _next = engine.poll();
    let ghost held = engine.executor();
    proof {
        engine.lemma_says();
    }
    (Ghost(held), engine.close(ServerEndReason::Cancelled))
}

} // verus!
/// Runs any engine for so many iterations at the most, then closes it: what a server of one's own
/// does. It knows the engine by its trait alone.
///
/// # Errors
/// Why the engine runs no more, or why its close failed.
pub fn run_and_close<E: Engine>(
    mut engine: E,
    most: usize,
) -> Result<(E::Client, E::Closed), FaultWire> {
    let client = engine.client()?;
    for _ in 0..most {
        if engine.poll()? == NextPoll::Idle {
            break;
        }
    }
    Ok((client, engine.close(ServerEndReason::Stopped)?))
}

/// An engine as whoever serves it gets it: by its trait, with no other name.
pub fn numbered(number: u64) -> impl Engine<Client = RequestSender, Closed = AtRest> {
    runtime(Numbered::new(number), Rounds::new(3))
}

#[cfg(test)]
mod tests {
    use super::{numbered, run_and_close};
    use coral_runtime_executor::RequestQueue;
    use coral_runtime_requests::RequestWire;

    #[test]
    fn an_engine_of_ones_own_parts_runs_and_closes() {
        let (client, at_rest) = run_and_close(numbered(7), 10).expect("it runs and comes to rest");
        assert_eq!(at_rest.number, 7);
        let _answer = client.ask(RequestWire {
            inputs: Vec::new(),
            params: Vec::new(),
            rule: 0,
            label: 0,
        });
    }
}
