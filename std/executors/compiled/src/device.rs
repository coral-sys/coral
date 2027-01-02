//! What a binding of a device that runs whole steps has to do. Its program, its state and a running
//! step are opaque: nobody above it looks into one.
use coral_runtime_requests::DeviceFaultWire;
use vstd::prelude::*;

pub use failed::SubmitFailed;

/// Why a step did not start, in a module of its own: Verus generates undocumented accessors for a
/// variant that carries data.
mod failed {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use coral_runtime_requests::DeviceFaultWire;
    use vstd::prelude::*;

    verus! {

/// Why a step did not start.
pub enum SubmitFailed<S> {
    /// Nothing was sent, and here is the state as it was.
    Refused(S, DeviceFaultWire),
    /// Neither that it was sent nor that it was not is known. The state is not used again.
    Uncertain(DeviceFaultWire),
}

} // verus!
}

verus! {

/// What a step gave.
pub struct StepDone<S> {
    /// The state after it.
    pub state: S,
    /// The token that follows the last one that went in. What a program puts out for places that
    /// were only filled up stays in the binding.
    pub next_token: u32,
}

/// **A device that runs one precompiled program for a whole step.** A step takes the request's
/// state away and gives the next one, so nobody can name a state that a step has or had, whether
/// the device takes the buffer over (PJRT's donation) or writes another one (a tensor set of the
/// Neuron runtime). Nothing is proved of an implementation.
pub trait CompiledDevice: Sized {
    /// A program that is loaded.
    type Program;

    /// The state of one request.
    type State;

    /// A step that is on its way. It has the state.
    type Running;

    /// Loads a program, whose bytes only the binding reads.
    fn load(&mut self, image: &[u8]) -> Result<Self::Program, DeviceFaultWire>;

    /// The state of a request that took in nothing.
    fn make_empty_state(&mut self) -> Result<Self::State, DeviceFaultWire>;

    /// Starts a step that takes in `tokens`, and does not wait for it. The binding fills them up to
    /// the program's shape.
    fn submit(&mut self, program: &Self::Program, state: Self::State, tokens: &[u32]) -> Result<
        Self::Running,
        SubmitFailed<Self::State>,
    >;

    /// Waits for the step under the all-before-good completion duty: `Ok` is returned only when
    /// this step and every earlier step it depends on finished good. `Err`: this step or an
    /// earlier one failed, its state is gone, and no later step's output may be released.
    fn finish(&mut self, running: Self::Running) -> Result<StepDone<Self::State>, DeviceFaultWire>;

    /// Waits until nothing that was ever submitted runs any more, and frees all. `Err`: the device
    /// did not come to rest.
    fn close(self) -> Result<(), DeviceFaultWire>;
}

} // verus!
