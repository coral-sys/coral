//! **How the parts fit together**: an opaque device, Coral's `Runtime`, and a small controller that
//! knows no device and no GPU. The compiler checks it.
//!
//! No step runs here. There is no device: [`NoDevice`] refuses its program, and its states and
//! steps are of a type that has no value, so it cannot pretend to run one.
use coral_runtime_executor::{runtime, BatchExecutor, Controller, Engine, NextPoll};
use coral_executor_compiled::device::{CompiledDevice, StepDone, SubmitFailed};
use coral_executor_compiled::executor::{CompiledClosed, CompiledExecutor, NoClients, NotOpened};
use coral_runtime_requests::{
    DeviceFaultWire, FaultKindWire, FaultOriginWire, ServerEndReason, StepIdWire, WaitingClient,
};
use std::convert::Infallible;

/// Runs one request after the other, over any batch executor. `tokens_per_step`: the most that a
/// step takes in.
struct OneByOne<S: BatchExecutor> {
    tokens_per_step: u64,
    /// The request slot, the root of the request in it, and how many tokens of its prompt are still
    /// to go in.
    active: Option<(S::ActiveRequests, StepIdWire, u64)>,
}

impl<S: BatchExecutor> Controller<S> for OneByOne<S> {
    fn run_iteration(&mut self, s: &mut S) -> Option<NextPoll> {
        let Some((active, root, prompt)) = &mut self.active else {
            let Some(root) = s.admit_waiting().roots().pop() else {
                return Some(NextPoll::Idle);
            };
            let mut active = s.new_active_requests(1, 1, 1, u32::MAX)?;
            let _slot = s.try_admit_request(&mut active, root, u32::MAX)?;
            self.active = Some((active, root, s.input_token_count(root)?));
            return Some(NextPoll::Now);
        };
        // One piece of the prompt, or the token that was given last.
        let take = (*prompt).clamp(1, self.tokens_per_step);
        let takes = [u32::try_from(take).ok()?];
        let mut results = vec![];
        s.submit_batch(active, 0, &takes, &mut vec![]).ok()?;
        s.wait_and_maybe_submit(active, None, false, &mut vec![])
            .ok()?;
        s.deliver_completed_tokens(active, &mut results).ok()?;
        *prompt -= take.min(*prompt);
        if results.iter().any(|r| r.over || r.ended.is_some()) {
            s.drop_step(*root).ok()?;
            self.active = None;
        }
        Some(NextPoll::Now)
    }

    fn pause(&mut self, _wake: Vec<WaitingClient>) {}

    fn ended(&mut self, _wake: Vec<WaitingClient>, _all: bool) {}
}

/// **Coral's `Runtime` over any compiled device**, as a server gets it: an engine, by its trait
/// alone. The program takes in at most 128 tokens at once.
fn compose<D: CompiledDevice>(
    device: D,
    program: &[u8],
    prompt: Vec<u32>,
) -> Result<impl Engine<Client = NoClients, Closed = CompiledClosed<D>>, NotOpened> {
    let executor = CompiledExecutor::open(device, program, 128, prompt, 16)?;
    let controller = OneByOne {
        tokens_per_step: 128,
        active: None,
    };
    Ok(runtime(executor, controller))
}

/// No device.
struct NoDevice;

const WHY: DeviceFaultWire = DeviceFaultWire {
    device: None,
    kind: FaultKindWire::NotEnqueued,
    origin: FaultOriginWire::Backend,
    code: None,
    reason: "there is no device here",
    index: None,
};

impl CompiledDevice for NoDevice {
    type Program = Infallible;
    type State = Infallible;
    type Running = Infallible;

    fn load(&mut self, _image: &[u8]) -> Result<Infallible, DeviceFaultWire> {
        Err(WHY)
    }

    fn make_empty_state(&mut self) -> Result<Infallible, DeviceFaultWire> {
        Err(WHY)
    }

    fn submit(
        &mut self,
        program: &Infallible,
        _state: Infallible,
        _tokens: &[u32],
    ) -> Result<Infallible, SubmitFailed<Infallible>> {
        match *program {}
    }

    fn finish(&mut self, running: Infallible) -> Result<StepDone<Infallible>, DeviceFaultWire> {
        match running {}
    }

    fn close(self) -> Result<(), DeviceFaultWire> {
        Ok(())
    }
}

/// The one thing that can be run without a device: the start is refused, with the device's own
/// reason.
#[test]
fn without_a_device_the_start_is_refused() {
    match compose(NoDevice, b"a program that nobody reads", vec![1, 2, 3]) {
        Err(refused) => assert_eq!((refused.why, refused.closed), (WHY, Ok(()))),
        Ok(engine) => {
            let _closed = engine.close(ServerEndReason::Stopped);
            unreachable!("a program of a type without values was loaded");
        }
    }
}
