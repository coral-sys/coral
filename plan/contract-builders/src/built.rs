//! What a finished text gives ([`BuiltContract`]): the contract, and what stands beside it.
use crate::contract::{BufferSaid, OpSaid};
use crate::key::PortKey;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::plugin::kernels::OwnRead;
use vstd::prelude::*;

verus! {

/// A finished contract, and what stands beside it.
pub struct BuiltContract {
    /// The contract.
    pub contract: ContractData,
    /// The build of each launch.
    pub builds: Vec<&'static str>,
    /// The operations.
    pub ops: Vec<OpSaid>,
    /// For each output that stores or gathers a value the operation that says so.
    pub copies: Vec<Option<u64>>,
    /// The buffers.
    pub buffers: Vec<BufferSaid>,
    /// The names of the parameters.
    pub params: Vec<&'static str>,
    /// The cells that a launch loads and that count for nothing.
    pub masked: Vec<ViewData>,
    /// The reads of its own scratch that the text names.
    pub own_reads: Vec<OwnRead>,
    /// The facts that a launch asks for the value alone.
    pub for_value: Vec<AssertData>,
    /// The inputs whose numbers place other rows.
    pub places: Vec<u64>,
    /// The tables that name the items.
    pub keyed: Vec<BufferIx>,
    /// How many launches, the first ones, run once in a step.
    pub once: usize,
    /// The inputs with a key of their own.
    pub keys: Vec<(u64, PortKey)>,
    /// How many GPUs, of a contract that several make together.
    pub together: Option<u64>,
    /// The buffers that are no value on a GPU, each by its place, with the GPU.
    pub idle: Vec<(u64, u64)>,
}

} // verus!
