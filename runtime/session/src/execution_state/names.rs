//! **What a caller of the running session holds**: names, which anybody can copy or make up, and
//! batched requests made of them. A call looks each name up, and refuses one of another session,
//! one that was used up and one that names nothing. The wire types of `coral-runtime-requests` have
//! the same fields, so a conversion copies field by field.
//!
//! No batched request has the token in it that it goes on from: it names the output, and the
//! session takes the token from there.
#![allow(
    missing_docs,
    reason = "only the accessors Verus generates for an enum's fields lack docs"
)]
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::SubmittedAs;
use coral_collections::few::Few;
pub use coral_runtime_session_tables::ids::{CompletedInvocations, InvocationId};
use coral_runtime_plugin::plugin::End;
use vstd::prelude::*;

verus! {

/// A step: the root of a request, or a step that a record added.
#[derive(Clone, Copy)]
pub struct StepName {
    /// The session that gave it out.
    pub session: u64,
    /// Its slot in the table of steps.
    pub slot: u64,
    /// Which of the slot's steps.
    pub generation: u64,
}

/// An output that a record brings back, before the record has finished.
#[derive(Clone, Copy)]
pub struct PendingOutputName {
    /// The session that gave it out.
    pub session: u64,
    /// The record.
    pub record: u64,
    /// Which of the record's outputs, in the order of its rows.
    pub index: u64,
}

/// An output that has reached the host.
#[derive(Clone, Copy)]
pub struct HostOutputName {
    /// The session that gave it out.
    pub session: u64,
    /// Its number.
    pub number: u64,
}

/// An admitted request. The numbers rise in the order of admission.
#[derive(Clone, Copy)]
pub struct ReqName {
    /// The session that gave it out.
    pub session: u64,
    /// Its number.
    pub number: u64,
}

/// Why a caller ends a request. It cannot say that the step rule ended one, or that the session
/// faulted.
#[derive(Clone, Copy)]
pub enum RequestEndReason {
    /// The client left, or another request needs its room.
    Cancelled,
    /// The server stops.
    Shutdown,
    /// The server cannot serve the request, though it was admitted: none of its plans can take the
    /// request.
    Unserved,
}

/// What the new steps of a batched request take in.
#[derive(Clone, Copy)]
pub enum InputSource {
    /// Tokens `lo..hi` of the request's own input, one per new step.
    Input {
        /// The request's root.
        root: StepName,
        /// The first token.
        lo: u32,
        /// One past the last token.
        hi: u32,
    },
    /// Tokens `lo..hi` of those already delivered to a request's client, one per new step. They are
    /// for the later run of the request's text whose root this is. The session has the tokens: the
    /// batched request names positions, and no token. Refused unless they are the run's next ones.
    Delivered {
        /// The later run's root.
        root: StepName,
        /// The first token.
        lo: u32,
        /// One past the last token.
        hi: u32,
    },
    /// Tokens `lo..hi` of an output that has reached the host, delivered or not, one per new step.
    Fed {
        /// The output.
        readout: HostOutputName,
        /// The first token.
        lo: u32,
        /// One past the last token.
        hi: u32,
    },
    /// The output of a step that the host has not read, which only the GPU has. Refused by name on
    /// a plan without a feed table (`Unsupported`), and if the outputs of a later record took its
    /// place (`NotCompleted`). Then the caller waits for the output and feeds that.
    FromStep {
        /// The step.
        parent: StepName,
    },
    /// One step that reads its parent's output through a window of the graph.
    Parent,
}

/// One request's part of a record. It names no page: those are its request slot's.
pub struct NamedBatchedRequest {
    /// Its index in the batch and in the block tables. No other batched request of the record has
    /// it.
    pub batch_index: u32,
    /// The parents of its first step, one for each edge, in the graph's order: the edge and the
    /// step. A root stands for no parent.
    pub parents: Vec<(u64, StepName)>,
    /// What its new steps take in.
    pub take: InputSource,
    /// Proposed tokens for the positions after the token that `take` feeds, one for each further
    /// step. They are hints: no name says where one came from, and the step rule keeps a proposed
    /// step only if the step before it gave that very token. They are allowed only beside one token
    /// of an output (`InputSource::Fed`).
    pub proposed_tokens: Vec<u32>,
    /// The new steps whose names are wanted, in rising order. The last step is left out, since its
    /// name always comes.
    pub marks: Vec<u32>,
}

/// **How many outputs the batched request `x` gives**: `n`. One that reads its input gives at most
/// one, with the last token of the input. One that reads delivered tokens gives at most one too,
/// with the last of them all. One that is fed tokens gives one for each token, also for each
/// proposed token. Any other gives one.
// verus-lint: allow(no-new-open-spec): what a caller of `submit_plan` is told of the outputs of its rows
pub open spec fn gives_right(x: NamedBatchedRequest, n: int) -> bool {
    match x.take {
        InputSource::Input { .. } | InputSource::Delivered { .. } => 0 <= n <= 1,
        InputSource::Fed { lo, hi, .. } => n == hi - lo + x.proposed_tokens@.len(),
        _ => n == 1,
    }
}

/// **The last submitted record has the batched requests that were sent.** If it is a record of
/// tokens, the batched request at the batch index of each sent one gives as many outputs as the
/// answer `x` names for it. `kinds`: what the session's records are, in order. Where each step
/// gives an output, this says how many steps each batched request runs, and, with the record's own
/// count, that there is no other batched request.
// verus-lint: allow(no-new-open-spec): what a proof in another crate reads of the rows of a record that it sent
#[verifier::opaque]
pub open spec fn last_record_matches_submission(
    kinds: Seq<SubmittedAs>,
    requests: Seq<NamedBatchedRequest>,
    x: Seq<AddedSteps>,
) -> bool {
    kinds.len() > 0 && (kinds.last() matches SubmittedAs::Tokens(b) ==> forall|i: int|
        0 <= i < requests.len() ==> (#[trigger] requests[i]).batch_index < b.requests@.len()
            && b.requests@[requests[i].batch_index as int].emit_count() == x[i].reads@.len())
}

/// What one batched request added: its steps, and the outputs that they give.
pub struct AddedSteps {
    /// The steps that it marks, then its last one.
    pub steps: Few<StepName>,
    /// Its outputs, in the order of their steps. A batched request that gives none has none.
    pub reads: Few<PendingOutputName>,
}

/// How many outputs the first `i` batched requests of a record give.
#[verifier::opaque]
pub open spec fn reads_before(added_steps: Seq<AddedSteps>, i: int) -> int
    decreases i,
{
    if i <= 0 {
        0
    } else {
        reads_before(added_steps, i - 1) + added_steps[i - 1].reads@.len()
    }
}

/// **The outputs of invocation `invocation` are numbered through its batched requests, in their
/// order**, so each name says which batched request it belongs to.
#[verifier::opaque]
pub open spec fn reads_in_turn(added_steps: Seq<AddedSteps>, session: u64, record: u64) -> bool {
    forall|i: int, j: int|
        0 <= i < added_steps.len() && 0 <= j < added_steps[i].reads@.len() ==> (
        #[trigger] added_steps[i].reads@[j]) == (PendingOutputName {
            session,
            record,
            index: (reads_before(added_steps, i) + j) as u64,
        })
}

/// How a record's block was made, for a count that says whether records are made ahead at all. No
/// promise speaks of it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockOrigin {
    /// It was opened before its tokens were there, and completed with them.
    Closed,
    /// It was opened for another plan, and made anew.
    AnewPlan,
    /// It was opened, but the tokens that came do not fit the plan, or a batched request takes in
    /// one that the GPU does not keep.
    AnewValue,
    /// It was opened, but the path refused the tokens.
    AnewBlock,
    /// Its batched requests were looked up before their tokens were there, but no record was
    /// opened: the plan takes no late token, or refused it. The block was made after its tokens
    /// came.
    Looked,
    /// Nothing was done before its tokens were there.
    Never,
}

/// An invocation was submitted.
pub struct SentInvocation {
    /// Which one it is.
    pub invocation: InvocationId,
    /// The steps that each batched request added and the outputs that it brings back, in the order
    /// of the batched requests.
    pub steps: Vec<AddedSteps>,
    /// How its block was made.
    pub made: BlockOrigin,
}

/// A request that was let in.
#[derive(Clone, Copy)]
pub struct LetInRequest {
    /// Its root.
    pub root: StepName,
    /// The label that it was asked with. Nothing is promised of it.
    pub label: u64,
}

/// The requests let in by one look at the queue. `W`: what a client leaves so that it can be woken.
pub struct LetIn<W> {
    /// Each of them, in the order of admission.
    pub requests: Vec<LetInRequest>,
    /// The clients to wake.
    pub wake: Vec<W>,
}

/// What a delivery did.
pub struct Handed<W> {
    /// How the request ended, if it is over.
    pub ended: Option<End>,
    /// The client to wake. `None` before the tokens are released, and if no client waits.
    pub wake: Option<W>,
    /// The outputs that the request may go on from, each by its index in the list that was
    /// delivered. A batched request feeds one of these, after the step that gave it. Empty: the
    /// request is over, or the rule kept none of them.
    pub next: Few<u32>,
}

/// What linking a step needs of the step schema.
pub struct GraphShape {
    /// The parent edges, by number, in the graph's order.
    pub edges: Vec<u64>,
    /// The edge on which a new step follows its predecessor: its index in `edges`.
    pub chain: u64,
    /// The edge over which a step takes in a token that only the GPU has: its index in `edges`.
    /// `None`: the host feeds every step.
    pub feed: Option<u64>,
    /// The stores that a step writes, in rising order, each once.
    pub stores: Vec<StoreRoom>,
}

/// A store of the session, as a caller that links steps needs it.
#[derive(Clone, Copy)]
pub struct StoreRoom {
    /// Its number.
    pub store: u32,
    /// The cells of a unit.
    pub cells: u32,
    /// The units of it that a request can have.
    pub units: u32,
    /// The most units that a batched request lists.
    pub width: u32,
    /// How many steps back the graph's steps read the store, counting the reading step. `None`: one
    /// of them reads back to the first step.
    pub window: Option<u32>,
}

} // verus!
