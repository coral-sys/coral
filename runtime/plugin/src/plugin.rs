//! The plugin traits, and the form of a request and its output that a plugin sees. A step rule
//! decides how a request advances and what its output means to a client ([`StepRule`]); a
//! checkpoint format lists a weight file's tensors ([`CheckpointFormat`]). What a trait leaves open
//! is a named premise with a file of its own in `core/spec/premises/`.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
use coral_spec::model::value::RuleIx;
use vstd::prelude::*;

pub mod arena;
pub mod backend;
pub mod aux_inputs;
pub mod checkpoint;
pub mod close;
pub mod dense_rows;
pub mod eager;
pub mod fill;
pub mod held;
pub mod host;
pub mod host_sources;
pub mod joined;
pub mod kept_order;
pub mod open;
pub mod open_check;
pub mod pinned;
pub mod records;
pub mod target;
pub mod open_group;
pub mod out_row;
pub mod resolve;
pub mod spans;
pub mod step_rule;
pub mod device_state;
pub mod kept_leaves;
pub mod tensor;
pub mod request_map;
pub mod serving;
/// A session's authority and its device registrations: what a device handle and a host side are
/// opened from. Only these types are exported, so a crate that opens a device does not see the
/// functions that write into a log.
pub use coral_runtime_submission::registration;

pub use checkpoint::*;
pub use out_row::StepOutput;
pub use step_rule::*;
pub use tensor::*;
pub use stream_item::StreamItem;
pub use submit_error::SubmitError;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqInput;
use coral_spec::serving::request::{ChunkV, ReqId};

/// Why a request was refused, in a module of its own for the same reason as [`StreamItem`].
mod submit_error {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// A refusal, before any output.
pub enum SubmitError {
    /// The request names no decode rule of the deployment, or the rule does not serve it.
    Invalid,
    /// The request may take more steps than the deployment has places for one request.
    TooLarge {
        /// The steps it may take (`StepRule::max_steps`), or the largest `u64` when the count does
        /// not fit one.
        asked: u64,
        /// The most steps of one request, as set when the session was opened.
        limit: u64,
    },
    /// A word of the request's input does not fit the number format of the graph's input node.
    OutOfRange {
        /// Which word, counted from 0 over the words of the input tensor: the first that does not
        /// fit.
        position: u64,
    },
    /// Its auxiliary inputs do not fit the prompt.
    AuxiliaryInputRefused {
        /// Why.
        why: crate::plugin::aux_inputs::AuxiliaryInputRefusal,
        /// Where: which input, row or kind, as `why` says.
        at: u64,
    },
    /// The engine has no room for it now.
    Busy,
    /// The engine has faulted.
    Faulted,
}

} // verus!
}

/// What a stream yields, in a module of its own: Verus generates accessors for its data variants,
/// which carry no documentation, so the module allows that and holds nothing else.
mod stream_item {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::{Chunk, End};
    use vstd::prelude::*;

    verus! {

/// What a stream yields.
pub enum StreamItem {
    /// Output for some of the request's places.
    Chunk(Chunk),
    /// The request's end.
    End(End),
}

} // verus!
}

verus! {

/// What a client asks for: named input tensors, named parameters, and which of the deployment's
/// decode rules serves it. Which names there are, and what they may hold, is that rule's
/// (`StepRule::admits`); this crate knows none.
///
/// An input's first axis is the steps that take it in: row `i` is what the `i`-th input step takes.
/// A parameter of one number is a tensor with no axis.
pub struct Request {
    /// The inputs.
    pub inputs: Vec<NamedTensor>,
    /// The parameters.
    pub params: Vec<NamedTensor>,
    /// The decode rule: its place in the deployment's decode table.
    pub rule: RuleIx,
}

impl Request {
    /// The request's ghost fields.
    // verus-lint: allow(no-new-open-spec): a one-line view of a request as its ghost fields
    pub open spec fn den(&self) -> ReqInput {
        ReqInput { inputs: named(self.inputs@), params: named(self.params@), rule: self.rule }
    }

    /// The input tensor with this name.
    pub fn input(&self, name: &str) -> (t: Option<TensorRef<'_>>)
        ensures
            match t {
                Some(x) => self.den().input(name@) == Some(x@),
                None => self.den().input(name@) is None,
            },
    {
        find_tensor(self.inputs.as_slice(), name)
    }

    /// The parameter with this name.
    pub fn param(&self, name: &str) -> (t: Option<TensorRef<'_>>)
        ensures
            match t {
                Some(x) => self.den().param(name@) == Some(x@),
                None => self.den().param(name@) is None,
            },
    {
        find_tensor(self.params.as_slice(), name)
    }
}

/// The one end of an admitted request.
#[derive(Clone, Copy)]
pub enum End {
    /// The step rule ended the request.
    Done,
    /// The client left.
    Cancelled,
    /// The engine is shutting down.
    Shutdown,
    /// The engine refused a record (one batch of steps) that held this request alone; the server
    /// itself goes on. A request with more steps than the deployment has places for is refused at
    /// submission instead ([`SubmitError::TooLarge`]).
    Unserved,
    /// The engine faulted.
    Fault,
}

/// Output for the places `at .. at + n`, where `n` is the rows of `data`: row `i` is place
/// `at + i`. `settled`: it is final; a later chunk may replace one that is not.
pub struct Chunk {
    /// The first output place the rows fill.
    pub at: u64,
    /// The output.
    pub data: StepOutput,
    /// The output is final.
    pub settled: bool,
}

impl View for Chunk {
    type V = ChunkV;

    open spec fn view(&self) -> ChunkV {
        ChunkV { at: self.at as nat, data: self.data@, settled: self.settled }
    }
}

/// The chunks delivered, in the order they were logged, each with its request.
pub type OutputLog = Seq<(ReqId, ChunkV)>;

} // verus!
