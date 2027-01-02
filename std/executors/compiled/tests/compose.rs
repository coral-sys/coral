//! **How the parts fit together**: an opaque device, Coral's `Runtime`, and a small controller that
//! knows no device and no GPU, tested end-to-end with both normal completion and an injected
//! earlier-step device fault confirming nothing after the failed step is released.
use coral_runtime_executor::{runtime, BatchExecutor, Controller, Engine, Executor, NextPoll};
use coral_executor_compiled::device::{CompiledDevice, StepDone, SubmitFailed};
use coral_executor_compiled::executor::{CompiledClosed, CompiledExecutor, NoClients, NotOpened};
use coral_runtime_requests::{
    CallErrWire, DeviceFaultWire, FaultKindWire, FaultOriginWire, FaultWire, InvocationIdWire,
    ServerEndReason, StepIdWire, WaitingClient,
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

const STEP_FAULT: DeviceFaultWire = DeviceFaultWire {
    device: Some(0),
    kind: FaultKindWire::Device,
    origin: FaultOriginWire::Driver,
    code: Some(-1),
    reason: "earlier device step failed",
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

/// A deterministic in-memory compiled device for end-to-end executor tests. Each step advances a
/// running state sum and emits `sum + 1`; if `fail_on_step` is set, that 1-based step fails in
/// `finish`, poisoning every later step under the all-before-good completion duty.
struct StepDevice {
    fail_on_step: Option<u32>,
    steps_finished: u32,
    poisoned: bool,
}

struct StepProgram;
struct StepState(u32);
struct StepRunning {
    step_no: u32,
    next_state: u32,
    next_token: u32,
}

impl CompiledDevice for StepDevice {
    type Program = StepProgram;
    type State = StepState;
    type Running = StepRunning;

    fn load(&mut self, _image: &[u8]) -> Result<StepProgram, DeviceFaultWire> {
        Ok(StepProgram)
    }

    fn make_empty_state(&mut self) -> Result<StepState, DeviceFaultWire> {
        Ok(StepState(0))
    }

    fn submit(
        &mut self,
        _program: &StepProgram,
        state: StepState,
        tokens: &[u32],
    ) -> Result<StepRunning, SubmitFailed<StepState>> {
        if self.poisoned {
            return Err(SubmitFailed::Uncertain(STEP_FAULT));
        }
        let step_no = self.steps_finished + 1;
        let sum = tokens.iter().fold(state.0, |acc, &t| acc.wrapping_add(t));
        Ok(StepRunning {
            step_no,
            next_state: sum,
            next_token: sum.wrapping_add(1),
        })
    }

    fn finish(&mut self, running: StepRunning) -> Result<StepDone<StepState>, DeviceFaultWire> {
        if self.poisoned || self.fail_on_step == Some(running.step_no) {
            self.poisoned = true;
            return Err(STEP_FAULT);
        }
        self.steps_finished = running.step_no;
        Ok(StepDone {
            state: StepState(running.next_state),
            next_token: running.next_token,
        })
    }

    fn close(self) -> Result<(), DeviceFaultWire> {
        Ok(())
    }
}

/// A controller that ignores executor errors and returns `Some(NextPoll::Now)` to test that
/// `Runtime::poll` and `CompiledExecutor` still stop on a fault and release nothing after it.
struct FaultIgnoringController {
    inner: OneByOne<CompiledExecutor<StepDevice>>,
    iterations: u32,
}

impl Controller<CompiledExecutor<StepDevice>> for FaultIgnoringController {
    fn run_iteration(&mut self, s: &mut CompiledExecutor<StepDevice>) -> Option<NextPoll> {
        self.iterations += 1;
        assert!(
            self.iterations <= 3,
            "Runtime::poll must not invoke the controller after stopping on a fault"
        );
        let _ignored = self.inner.run_iteration(s);
        // Even if the controller tries to call wait_for / deliver_completed_tokens after the
        // fault, the executor must refuse both with Stopped.
        if let Some((active, _, _)) = &mut self.inner.active {
            if s.broken().is_some() {
                let mut late = vec![];
                assert!(matches!(
                    s.deliver_completed_tokens(active, &mut late),
                    Err(CallErrWire::Stopped(_))
                ));
                assert!(late.is_empty());
                assert!(matches!(
                    s.wait_for(InvocationIdWire(2)),
                    Err(CallErrWire::Stopped(_))
                ));
                assert!(matches!(
                    s.try_wait_for(InvocationIdWire(2)),
                    Err(CallErrWire::Stopped(_))
                ));
            }
        }
        Some(NextPoll::Now)
    }

    fn pause(&mut self, _wake: Vec<WaitingClient>) {}

    fn ended(&mut self, _wake: Vec<WaitingClient>, _all: bool) {}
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

/// Positive end-to-end slice: prompt + 3 decode steps run through `CompiledExecutor` and
/// `Runtime`, emitting every expected token and closing cleanly.
#[test]
fn compiled_executor_runs_end_to_end_and_closes() {
    let device = StepDevice {
        fail_on_step: None,
        steps_finished: 0,
        poisoned: false,
    };
    let executor = CompiledExecutor::open(device, b"step-program", 4, vec![10, 20], 3)
        .unwrap_or_else(|_| panic!("open should succeed"));
    let mut engine = runtime(
        executor,
        OneByOne {
            tokens_per_step: 4,
            active: None,
        },
    );
    let mut polls = 0;
    loop {
        polls += 1;
        assert!(polls < 16, "engine did not reach idle");
        match engine.poll() {
            Ok(NextPoll::Now) => continue,
            Ok(NextPoll::Idle) => break,
            other => panic!("unexpected poll result: {other:?}"),
        }
    }
    assert!(!engine.is_stopped());
    // Step 1: sum([10, 20]) = 30 -> token 31.
    // Step 2: 30 + 31 = 61 -> token 62.
    // Step 3: 61 + 62 = 123 -> token 124.
    assert_eq!(engine.executor_ref().answers(), &[31, 62, 124]);
    assert!(engine.executor_ref().broken().is_none());
    assert!(engine.close(ServerEndReason::Stopped).is_ok());
}

/// Negative control (all-before-good completion duty): when step 2 fails on the device, only step
/// 1's pre-fault token is delivered. Neither step 2 nor any later step releases a token, the
/// engine stops even when an untrusted controller ignores the error, subsequent `poll` calls stay
/// stopped without invoking the controller again, and `close` still shuts the device down cleanly.
#[test]
fn failed_earlier_step_stops_engine_and_releases_nothing_after() {
    let device = StepDevice {
        fail_on_step: Some(2),
        steps_finished: 0,
        poisoned: false,
    };
    let executor = CompiledExecutor::open(device, b"step-program", 4, vec![10, 20], 4)
        .unwrap_or_else(|_| panic!("open should succeed"));
    let controller = FaultIgnoringController {
        inner: OneByOne {
            tokens_per_step: 4,
            active: None,
        },
        iterations: 0,
    };
    let mut engine = runtime(executor, controller);
    // Iteration 1: admits the request.
    assert_eq!(engine.poll(), Ok(NextPoll::Now));
    // Iteration 2: step 1 succeeds -> token 31 delivered.
    assert_eq!(engine.poll(), Ok(NextPoll::Now));
    assert_eq!(engine.executor_ref().answers(), &[31]);
    // Iteration 3: step 2 fails in `finish` -> even though FaultIgnoringController returns
    // `Some(NextPoll::Now)`, `Runtime::poll` sees `executor.broken()`, poisons itself, and returns
    // the device fault.
    let err = engine.poll().expect_err("step 2 fault must stop engine");
    assert_eq!(
        err,
        FaultWire::Device {
            cause: Some(STEP_FAULT)
        }
    );
    assert!(engine.is_stopped());
    assert_eq!(engine.executor_ref().broken(), Some(err));
    // Only the pre-fault token from step 1 was ever released; nothing from step 2 or later.
    assert_eq!(engine.executor_ref().answers(), &[31]);
    // A subsequent poll stays stopped and returns the same fault without driving the executor.
    assert_eq!(engine.poll(), Err(err));
    assert!(engine.client().is_err());
    assert_eq!(engine.executor_ref().answers(), &[31]);
    assert!(engine.close(ServerEndReason::Stopped).is_ok());
}
