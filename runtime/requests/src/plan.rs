//! What the server asks a record to run, and how large a record a plan takes.
use crate::{BatchIndex, InvocationIdWire, IntKind, StepIdWire};

/// The most that one record of a plan may hold, and what its requests may take in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanLimits {
    /// The most requests in one record.
    pub max_requests: u64,
    /// The most steps in one record, over all its requests.
    pub max_steps: u64,
    /// The plan takes steps that give no output, such as a prompt's step before its last. A plan
    /// that does not runs one step a request and reads an output from each, so the engine refuses
    /// it a step that gives none.
    pub takes_silent_steps: bool,
    /// The most proposed tokens that one request may have in a record. After each step of a request
    /// with proposed tokens the plan gives an output and keeps the state that the request goes on
    /// from, a recurrent state included, so any of those steps may be the last one that counts. 0:
    /// a request takes one token, which is not a proposed one.
    pub max_proposed_tokens: u64,
    /// Whether a request may take in tokens of its input. `false`: each request starts from a state
    /// that it left before, or the plan keeps a state only after each of its first steps, so a
    /// request has at most `max_proposed_tokens + 1` steps.
    pub takes_prompts: bool,
    /// Whether a request whose prompt is in may have a step. `false`: the plan runs prompts alone,
    /// so what goes on after them goes by another plan.
    pub takes_answers: bool,
}

/// **The lists of rows that a plan's block has room for**, where its programs work on a request's
/// rows in groups: a group is rows of one request that follow one another, cut from its first row
/// on, and a request with few rows in a record stands in a list of its own. They are the lengths of
/// the plan's own tables. The session refuses a record with more entries than a list has places.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowListsWire {
    /// The places for groups.
    pub groups: u32,
    /// The most rows of a group.
    pub rows: u32,
    /// The most rows of a request that needs no group.
    pub small: u32,
    /// The places for such requests, one for each.
    pub small_requests: u32,
}

/// A record of a plan that only proposes, such as a small model that proposes a request's next
/// tokens. It runs no step of a request and gives no output: the tokens that it leaves for the host
/// still have to be judged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassWire {
    /// The plan.
    pub plan: u32,
    /// The record that this one directly follows, since it reads what that record left on the GPU.
    /// Refused if another record was submitted in between.
    pub behind: InvocationIdWire,
    /// The plan's parameters.
    pub params: Vec<i64>,
    /// Every word of the record's block, in order.
    pub runs: Vec<PassRunWire>,
    /// What each pass of the record does in the plan's own cache, in the order in which the passes
    /// run. Empty for a plan that has no cache of its own.
    pub stages: Vec<PassStageWire>,
}

/// One pass of a record whose plan keeps keys and values of its own. Two passes are not checked
/// against each other: a later one may write where an earlier one did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassStageWire {
    /// One entry for each request that the plan has room for: entry `s` is for the batched request
    /// with batch index `s` in the record that this one follows.
    pub requests: Vec<PassPositionsWire>,
    /// How many positions of a request its kernels look back over at most, those that the record
    /// adds included; 0: as many as there are. All passes of a record begin to read at one
    /// position, so the largest counts for each. The session then takes the start of a page for it.
    pub reach: u32,
}

/// What a pass does for one request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassPositionsWire {
    /// The cached positions that are there before the pass.
    pub old: u32,
    /// The positions that the pass adds after them; 0 for a request that is not in the pass.
    /// `old + count` may not go past the pages that the request has in the record that this one
    /// follows.
    pub count: u32,
}

/// Consecutive words of one kind in a pass's block, in the part that goes to one buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassRunWire {
    /// The buffer of the plan.
    pub buffer: u64,
    /// The kind of its words.
    pub kind: IntKind,
    /// The words.
    pub words: Vec<PassValue>,
}

/// **The word that a pass's block must hold for the next token at the last position of a page**:
/// token 0, which every vocabulary has. The next token belongs to the next page, and another
/// request that shares only this page may have a different one, so nothing in the page may depend
/// on it. The session refuses any other word there.
pub const BEHIND_A_PAGE: i64 = 0;

/// One word of a pass's block. A token of a request is named, never given by its value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassValue {
    /// The caller's own number, such as a length, an index or a page.
    Number(i64),
    /// Token `token_index` of the input of the request with root `root`.
    Input {
        /// The request's root.
        root: StepIdWire,
        /// The token's index in the input.
        token_index: u32,
    },
    /// The token that was delivered at this step, which its request goes on from. Refused while
    /// that output waits for its delivery.
    Delivered(StepIdWire),
    /// The cache position of place `at` of batched request `batch_index`, by the engine's own block
    /// table as the record before the pass left it, so the caller names no page. Refused past the
    /// pages that the request has there.
    Cell {
        /// The batch index in the record that the pass follows.
        batch_index: BatchIndex,
        /// The place in the request.
        at: u32,
    },
    /// The positions of batched request `batch_index` up to `to`, counted from the first page that
    /// the record before the pass lists for it. Its kernels take a length so, since they find a
    /// page by its place in that list. It is `to` itself where the store keeps every page of a
    /// request, and 0 if `to` lies before that page.
    HeldLength {
        /// The batch index in the record that the pass follows.
        batch_index: BatchIndex,
        /// The end, counted from the start of the request.
        to: u32,
    },
    /// The first position from which the plan's own cache may be read for batched request
    /// `batch_index`: every position from there on was written by a pass for this request, or for
    /// the prefix that it shares, and none lies further back than [`PassStageWire::reach`]. The
    /// engine fills in the number, counted as [`Self::HeldLength`] is; the caller names none.
    OwnFirst {
        /// The batch index in the record that the pass follows.
        batch_index: BatchIndex,
    },
}
