//! coral-frontend-traits: the plain traits between a frontend and what serves its requests. A
//! frontend implements [`Frontend`] and sees the engine only through [`EngineClient`] and
//! [`OutputStream`].
//!
//! Nothing here is a promise that a proof uses. What a stream gives is proved where the session
//! makes it (`coral-runtime-serving`); an implementation only passes it on.
//!
//! The author of a frontend imports these; `Console` in `tests/external/engine` is a complete
//! example.
//!
//! ```
//! use coral_frontend_traits::{EngineClient, Frontend, Listen, OutputStream, ServeFault, Stopped, WakeOn};
//! ```
#![forbid(unsafe_code)]

use coral_runtime_requests::{ModelInfo, RequestWire, StreamItemWire, SubmitErrorWire};

/// The client side of the engine: what a frontend uses of it.
pub trait EngineClient: Sized + Send + Sync {
    /// One request's stream.
    type Stream: OutputStream;

    /// Submits the request `r` and waits for the answer: its stream, or why it is refused. The
    /// engine checks whatever it is given.
    fn submit(&self, r: RequestWire) -> Result<Self::Stream, SubmitErrorWire>;

    /// The same for a request whose client asks that draft tokens come from its own text alone and
    /// that none of its answer be tried for another request. An engine that searches no other
    /// request's text has nothing to do for it.
    fn submit_own_text(&self, r: RequestWire) -> Result<Self::Stream, SubmitErrorWire> {
        self.submit(r)
    }

    /// What the engine serves.
    fn model_info(&self) -> ModelInfo;

    /// Whether the engine can admit requests. It answers at once, whatever the engine is doing, so
    /// that a load balancer gets an answer even while a step hangs.
    fn health(&self) -> Health;

    /// The version of the GPU's driver, if the server runs on one that it was not tested on, for
    /// which it makes no claim. A frontend says so beside [`EngineClient::health`].
    fn untested_driver(&self) -> Option<&str> {
        None
    }

    /// Serving counters.
    fn metrics(&self) -> Metrics;

    /// What the engine counted so far, under its own names. A frontend may show a count under
    /// another server's name for it. Empty unless the engine counts.
    fn counts(&self) -> Vec<EngineCount> {
        Vec::new()
    }

    /// Tells the engine that one more request waits in the frontend (`more`), or one fewer. The
    /// engine has not seen that request; it only counts it.
    fn waits_outside(&self, _more: bool) {}

    /// Stops admitting and ends every stream with `EndWire::Shutdown`.
    fn shutdown(&self);
}

/// Whether an engine can admit requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Health {
    /// It can.
    Serving,
    /// It was told to stop: it admits nothing more and ends what runs.
    Draining,
    /// It stopped by itself, or a step has not ended within its limit. It will not serve again.
    Failed,
}

/// One request's output, in order, ending with its one `End`. A frontend can read only the streams
/// it was given.
pub trait OutputStream: Sized + Send {
    /// Never blocks. `None`: nothing to read yet, or the end was read.
    fn try_next(&mut self) -> Option<StreamItemWire>;

    /// The text completed stop string `k`: the request ends.
    fn stop(self, k: u32);

    /// How many tokens of the prompt came from the prefix cache and were not computed. Known once
    /// the first output was read. `None`: not known yet, or this engine does not report it.
    fn cached(&self) -> Option<u32> {
        None
    }

    /// What became of the draft tokens of the decode steps whose tokens were read. It takes all of
    /// those tokens to be in the answer; a frontend that ends the answer inside a step corrects it
    /// with [`ProposedTokens::without_last`]. `None`: no speculative decoding, or this engine does
    /// not report it.
    fn proposed_tokens(&self) -> Option<ProposedTokens> {
        None
    }
}

/// The draft tokens that a request's decode steps submitted, by whether the answer has them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProposedTokens {
    /// Accepted draft tokens that are in the answer.
    pub kept: u64,
    /// All others: rejected ones, and accepted ones after the end of the answer.
    pub refused: u64,
}

impl ProposedTokens {
    /// The counts for an answer that ends before the last `n` tokens that were read. Each of those
    /// is an accepted draft token that is not in the answer.
    #[must_use]
    pub fn without_last(self, n: u64) -> Self {
        let behind = n.min(self.kept);
        ProposedTokens {
            kept: self.kept - behind,
            refused: self.refused + behind,
        }
    }
}

/// What an engine reports about a request beside its tokens, for the usage of the reply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UsageDetails {
    /// [`OutputStream::cached`].
    pub cached: Option<u32>,
    /// [`OutputStream::proposed_tokens`].
    pub proposed_tokens: Option<ProposedTokens>,
}

/// A stream that can wake its reader when an item arrives. `W` is the waker.
pub trait WakeOn<W> {
    /// Keeps `w` until an item arrives, and wakes it then. An item that is there already may not
    /// wake `w`, so the reader must read once more after this call before it sleeps.
    fn wake_on(&mut self, w: W);
}

/// A frontend serves one engine at one address.
pub trait Frontend {
    /// Serves `engine` at `at` until it is told to stop or a fault.
    fn serve<E: EngineClient + 'static>(self, engine: E, at: Listen) -> Result<Stopped, ServeFault>
    where
        E::Stream: WakeOn<std::task::Waker> + 'static;
}

/// Where a frontend listens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Listen {
    /// The IPv4 address to bind, as four bytes (0.0.0.0: every interface).
    pub host: [u8; 4],
    /// The TCP port.
    pub port: u16,
}

/// Why a frontend stopped serving, without a fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stopped {
    /// The process got this signal. The frontend does not print it: the server does.
    Signal(StopSignal),
    /// The frontend had nothing more to serve.
    Finished,
}

/// The signals that a frontend closes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopSignal {
    /// SIGTERM.
    Terminate,
    /// SIGINT.
    Interrupt,
}

/// A fault that ends serving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServeFault;

/// One number that an engine counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineCount {
    /// Its name: lower-case words with `_` between them. The name is the engine's own; a frontend
    /// that shows the count under another server's name keeps the table for that.
    pub name: &'static str,
    /// What it counts.
    pub help: &'static str,
    /// The name of the label that holds [`EngineCount::why`].
    pub label: &'static str,
    /// What this number counts in particular, such as a reason or a position, where one name has
    /// several numbers. Those follow each other in the list.
    pub why: Option<String>,
    /// The number now.
    pub value: u64,
}

/// Serving counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Metrics {
    /// Requests that the engine is working on.
    pub running: u64,
    /// Requests that wait: submitted ones that the engine has not started, and those that wait in
    /// the frontend ([`EngineClient::waits_outside`]).
    pub waiting: u64,
}
