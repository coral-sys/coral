//! The draft model proposes token IDs after a target batch. The scheduler supplies
//! the source tokens in a [`DraftBatch`], and the target decode rule verifies them.
//!
//! A draft pass goes right behind its target batch, since it reads what that batch left on the
//! device. The scheduler submits no other batch between the two, and the next target batch waits
//! for the pass.
use coral_runtime_requests::{InvocationIdWire, PassWire, PassValue, BatchIndex};
use std::sync::MutexGuard;

/// Prepares draft-model passes and decodes their output buffers.
pub trait Drafter: Send + Sync {
    /// Prepares a draft pass for a completed target batch using target plan `plan`.
    /// Returns `None` when the batch has no draft pass.
    ///
    /// # Errors
    /// The pass does not fit in the plan buffer. The scheduler continues without draft tokens.
    fn prepare_draft_pass(
        &self,
        plan: u32,
        batch: &DraftBatch,
    ) -> Result<Option<MutexGuard<'_, PassWire>>, String>;

    /// Reads the proposed token IDs from `left`, the raw bytes that the pass left for the host, and
    /// calls `each` with the batch index of a request and its output. A request without a
    /// [`DraftRequest::resume_step`] takes no draft tokens, but its output can still be
    /// [invalid](DraftOutput::has_invalid_output): the scheduler counts that, and if the request
    /// goes on, its pages leave the prefix cache.
    fn read_draft_outputs(
        &self,
        plan: u32,
        batch: &DraftBatch,
        left: &[u8],
        each: &mut dyn FnMut(BatchIndex, DraftOutput),
    );

    /// Whether the pass behind a batch of target plan `plan` proposes draft tokens. `false`: it
    /// only keeps cached positions for later passes and leaves nothing for the host.
    fn proposes_draft_tokens(&self, _plan: u32) -> bool {
        true
    }

    /// Whether a cached position of the network is made from the token after it too. If so, the
    /// position in the last place of a page is made with
    /// [`BEHIND_A_PAGE`](coral_runtime_requests::BEHIND_A_PAGE) for that token, which a request
    /// that finds the page in the prefix cache need not have.
    ///
    /// `false`: each cached position is made from the model's own output at that position alone.
    ///
    /// Either way whoever finds a page finds valid positions. The exception is a batch that no pass
    /// followed: its positions were not written, which can make later draft tokens worse but no
    /// output token wrong.
    fn needs_next_token(&self) -> bool {
        true
    }

    /// Whether draft tokens can continue from the last place of a page. They cannot if the first
    /// one is made from the cached position itself, which lacks the token after it there
    /// ([`Self::needs_next_token`]). They can if a pass of its own makes it, from
    /// [`DraftRequest::resume_token`].
    fn drafts_behind_a_page(&self) -> bool {
        !self.needs_next_token()
    }

    /// The most positions that a pass writes for a request past the step that the request continues
    /// from, where up to `judged` draft tokens are verified at once. The default is for a network
    /// that proposes token by token: one position for each draft token but the last, after which
    /// nothing is computed.
    fn past(&self, judged: u32) -> u32 {
        judged.saturating_sub(1)
    }
}

/// Draft-model output for one request of the target batch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DraftOutput {
    /// Proposed token IDs in generation order.
    pub token_ids: Vec<u32>,
    /// The drafter takes this output for invalid: the pass computed a number for it that is not
    /// finite, or its token IDs look like that, where the pick does not report it. The cause may
    /// lie in positions that the drafter cached earlier, also in pages that the request found in
    /// the prefix cache.
    pub has_invalid_output: bool,
}

/// The requests of a finished target batch, as the input of its draft pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftBatch {
    /// The number of the batch that was submitted for the target.
    pub invocation: InvocationIdWire,
    /// All requests of the batch, also those that have ended.
    pub requests: Vec<DraftRequest>,
}

/// One request of a [`DraftBatch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftRequest {
    /// Its index among the requests of the batch, by which the tables of the pass's block name it.
    pub batch_index: BatchIndex,
    /// The position of its first step in the request.
    pub first: u32,
    /// One draft-pass input per target step. Rejected steps use a zero placeholder, and so do
    /// requests that left while the batch ran.
    pub step_inputs: Vec<PassValue>,
    /// The step whose token drafting continues from, counted from the request's first step in this
    /// batch. The request then has pages for as many positions after that step as the pass writes
    /// for it ([`Drafter::past`]). `None`: no draft tokens are wanted. The request is still in
    /// prefill, has finished, has one token left, has draft tokens from its text or lacks those
    /// pages, or the step is the last one of a page and the
    /// network drafts from none of those ([`Drafter::drafts_behind_a_page`]).
    pub resume_step: Option<u32>,
    /// The token after `resume_step`, also at the last place of a page, where `step_inputs` lacks
    /// it. The draft tokens are made from it, and the positions behind that step that go with them:
    /// the next pass writes those again, and no other request finds them. 0 without `resume_step`.
    pub resume_token: PassValue,
}
