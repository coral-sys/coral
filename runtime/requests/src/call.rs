//! What a session's calls take and give beside the names in `id.rs`: why a call failed, what a
//! record added, what a delivery did, and the prefix cache's questions and answers. Names and
//! numbers only: no token of a request is in here.
use crate::{
    EndWire, InvocationIdWire, FaultWire, ReadbackId, RequestSlot, StepIdWire, StoreIdWire,
    WaitingClient, CallRefusalWire,
};

/// Why a call of a session failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallErrWire {
    /// The session refused the call, and is as it was before it.
    Refused(CallRefusalWire),
    /// The session has stopped in this call. Nothing can be submitted any more; it can be shut down
    /// and closed.
    Stopped(FaultWire),
}

/// A request that was let in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmittedRequestWire {
    /// Its root: the request's first step links to it.
    pub root: StepIdWire,
    /// The label that it was asked with ([`RequestWire::label`](crate::RequestWire::label)).
    pub label: u64,
}

/// The requests let in by one look at the queue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedWire {
    /// Each of them, in the order of admission. One that was refused is not among them.
    pub requests: Vec<AdmittedRequestWire>,
    /// The numbers of the clients that waited for an answer that is ready.
    pub wake: Vec<WaitingClient>,
}

impl AdmittedWire {
    /// The root of each request that was let in, in the order of admission.
    pub fn roots(&self) -> Vec<StepIdWire> {
        self.requests.iter().map(|r| r.root).collect()
    }
}

/// An invocation was submitted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcceptedInvocation {
    /// Which one it is.
    pub invocation: InvocationIdWire,
    /// The steps that each batched request added and the outputs that it brings back, in the order
    /// of the batched requests.
    pub steps: Vec<RowSteps>,
}

impl AcceptedInvocation {
    /// The outputs that the record brings back, in the order of its batched requests.
    pub fn reads(&self) -> Vec<ReadbackId> {
        self.steps
            .iter()
            .flat_map(|r| r.reads.iter().copied())
            .collect()
    }
}

/// What became of a batched request once its record was back: a token, no token so far, or its
/// request was over already.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchedRequestResultWire {
    /// The request slot that it ran for.
    pub request_slot: RequestSlot,
    /// Its token. `None`: it gave none, or nobody is there to read it.
    pub token_id: Option<u32>,
    /// How its request ended, if it ended with this token or for want of a valid one.
    pub ended: Option<EndWire>,
    /// The number of the client that sleeps on the request's stream.
    pub wake: Option<WaitingClient>,
    /// Its request was over before, and its request slot was given up. If this is `false` and there
    /// is no token, its request goes on or has ended without one: it took in a piece of a prompt,
    /// or its output is no token, such as the block of a round.
    pub over: bool,
    /// No page of its request is spoiled, as one would be by an output that is no token of the
    /// vocabulary.
    pub good: bool,
}

/// Why no record was submitted. Unless the session stopped, it is as it was before the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchRefusedWire {
    /// **A record in flight has to be over first, then the same batch may go**: as many are in
    /// flight as are allowed, or one of them has what this batch needs. It is said only while a
    /// record in flight can still be waited for, so that a wait always changes something. One that
    /// was waited for already does not count, even before its tokens are delivered. What no wait
    /// lifts is told as `Refused`.
    Busy,
    /// The list of step counts is no batch: there is not exactly one entry for each batched
    /// request, or no batched request runs anything.
    InvalidStepCounts,
    /// The batched request with this batch index cannot make so many steps: it has too few tokens,
    /// or its client has no room, its steps are not judged yet, it has another number of proposed
    /// tokens, or the piece goes past the end of its prompt or of its answer. Some of these pass by
    /// themselves and some do not, and this does not tell which: ask only for steps that the
    /// request can make now.
    RequestCannotStep(usize),
    /// The engine refused it, for a reason that no wait for a record lifts now, and the session
    /// goes on: never `Faulted`.
    Refused(CallRefusalWire),
    /// The session has stopped, in this call or before it, and says why.
    Stopped(FaultWire),
}

/// The step at the end of a page that a record filled: what the prefix cache may keep once the
/// record's tokens are judged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageEndWire {
    /// The request slot.
    pub request_slot: RequestSlot,
    /// How many steps its request had at that end.
    pub len: u32,
    /// The step.
    pub step: StepIdWire,
}

/// **How a session keeps the recurrent states of token sequences** for later requests, where the
/// model keeps a state for each request. This is advice: whatever it says, the answers are the
/// same, and only the tokens that have to run again differ. It has no default, so whoever starts a
/// server has to give each number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatesKept {
    /// A token sequence keeps one intermediate state in each stretch of so many tokens, beside its
    /// last one. 0: it keeps the last one alone.
    pub tokens_between_states: u32,
    /// Used when there are no stretches: a state is freed for a later one that is at most so many
    /// pages after it.
    pub lookback: u32,
    /// One call looks through at most so many pages for a later state, since a launch may be
    /// waiting for it.
    pub max_pages_searched: u32,
    /// Of the pages that a window has passed, those before the end of a token sequence's last
    /// prompt are copied to the host's memory too, like those before the sequence's own end. This
    /// helps a client that does not send an answer back as it got it. The pages before the ends of
    /// earlier prompts are then given up.
    pub prompt_ends_offloaded: bool,
}

/// What one batched request of a record added: its steps, and the outputs that they give.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowSteps {
    /// The steps that the batched request marks, then its last one.
    pub steps: Vec<StepIdWire>,
    /// Its outputs, in the order of their steps. Empty if it gives none.
    pub reads: Vec<ReadbackId>,
}

/// What a delivery did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeliveredWire {
    /// How the request ended, if it is over. An output that comes after the end of its request is
    /// told that end until the next `wait_for` that ends `Ok`; after that its name is refused as
    /// `NotLive`.
    pub ended: Option<EndWire>,
    /// The number of the client that sleeps on the request's stream.
    pub wake: Option<WaitingClient>,
    /// The outputs that the request may go on from, each by its place in the list that was
    /// delivered: its next batched request feeds one of these, after the step that gave it
    /// (`RowSteps` has the steps and their outputs in one order). Empty: the request is over, or
    /// the decode rule kept none of them.
    pub next: Vec<u32>,
}

/// What the server needs to know of the step schema to link steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepSchemaWire {
    /// The parent edges, by number, in the graph's order.
    pub edges: Vec<u64>,
    /// The edge on which a new step follows its predecessor: its place in `edges`.
    pub chain: u64,
    /// The edge over which a step takes in a token that only the GPU has, by its place in `edges`.
    /// `None`: the host feeds every step.
    pub feed: Option<u64>,
    /// The stores that a step writes, in rising order, each once.
    pub stores: Vec<StoreSchema>,
}

/// A store of the session's state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreSchema {
    /// Which store.
    pub store: StoreIdWire,
    /// How many cached positions a unit of it holds.
    pub cells: u32,
    /// The units of its pool that a request can have.
    pub max_request_units: u32,
    /// The most units that one row of its block table lists.
    pub width: u32,
    /// The most steps that a step reads in it, itself among them: it reads no older one. `None`:
    /// some step reads all steps before it.
    pub window: Option<u32>,
}
