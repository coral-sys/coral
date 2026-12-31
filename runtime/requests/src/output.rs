//! What a request's stream gives, and how a request ends.
use crate::TensorDataWire;

/// What a stream yields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamItemWire {
    /// Output for some of the request's places.
    Chunk(ChunkWire),
    /// The request's end.
    End(EndWire),
}

/// Output for the places `at .. at + n`, where `n` is the rows of `data`: row `i` is place
/// `at + i`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkWire {
    /// The first output place the rows fill.
    pub at: u64,
    /// The output.
    pub data: TensorDataWire,
    /// The output is final; a later chunk may replace one that is not.
    pub settled: bool,
}

/// The one end of an admitted request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndWire {
    /// The step rule ended the request.
    Done,
    /// The client left.
    Cancelled,
    /// The engine is shutting down.
    Shutdown,
    /// The engine refused a record (one batch of steps) that held this request alone; the server
    /// itself goes on. A request with more steps than the deployment has places for is refused at
    /// submission instead ([`SubmitErrorWire::TooLarge`](crate::SubmitErrorWire::TooLarge)).
    Unserved,
    /// The engine faulted.
    Fault,
}

/// Why the server ends a request. It has no variant for a request that the step rule ended, or for
/// an engine that faulted: only the engine knows those.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServerEndReason {
    /// The client left.
    Cancelled,
    /// The server stops.
    Stopped,
    /// The engine refused a record that held this request alone, as in [`EndWire::Unserved`].
    Unserved,
}

/// Why a session cannot go on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultWire {
    /// A call did not return: something in it panicked.
    Panicked,
    /// A call to a device failed or was refused. The device's memory is given up, never freed.
    Device {
        /// What the failed call reports. `None`: the device was given up before anybody closed it.
        cause: Option<DeviceFaultWire>,
    },
    /// One of the server's own checks failed. No call to a device did.
    Own {
        /// What the check found, in words.
        reason: &'static str,
    },
    /// The server gave the session up, because it could not go on with it.
    GivenUp,
}

/// How a call to a device failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultKindWire {
    /// It was refused before anything was sent.
    NotEnqueued,
    /// It failed part way: the device may have some of its work.
    MaybeEnqueued,
    /// The device reported an error.
    Device,
}

/// Who reports a device's fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultOriginWire {
    /// A rule that every backend has.
    Contract,
    /// A rule or a check of this backend.
    Backend,
    /// The driver, or another library of the vendor.
    Driver,
}

/// **The cause of a device's fault, for the operator.** It is reported, not promised: no contract
/// speaks of its content, and no answer of the server depends on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceFaultWire {
    /// The device, by its place in the session. `None`: the call that failed does not say which.
    pub device: Option<u32>,
    /// How the call failed.
    pub kind: FaultKindWire,
    /// Who reports it.
    pub origin: FaultOriginWire,
    /// The vendor's own code, if the fault is the vendor's.
    pub code: Option<i32>,
    /// The cause in words.
    pub reason: &'static str,
    /// The index, in the failed call, of the launch or copy that the fault is about, if it is about
    /// one.
    pub index: Option<u32>,
}
