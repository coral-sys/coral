//! **Where a contract of a plan comes from**: which kernel's declaration it is, at which sizes, and
//! which number of the plan stands for each number of the declaration. A plan builder writes it as
//! it puts a contract into a frame. **A proposal**, like the rest of a plan: startup builds the
//! declaration's contract with these numbers and compares the whole of it.
use crate::data::LinearWire;
use crate::ids::{BufferIxWire, ParamIxWire};

/// The origin of one contract. The declaration numbers its own buffers, parameters, operators,
/// formats and ranks from 0.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeclarationOriginWire {
    /// The name of the declared contract, with [`ONCE`](crate::declared::ONCE) behind it for its
    /// first launch alone.
    pub name: String,
    /// Its variant.
    pub variant: u64,
    /// The sizes that the variant is taken at, in the order in which the declaration asks for them.
    pub sizes: Vec<i64>,
    /// Where each of its buffers lies in the frame. As a contract is built, before it has a frame:
    /// which buffer of the contract each is.
    pub places: Vec<OriginPlaceWire>,
    /// The plan's number of each of its parameters. Two may be one number: a step of one row a
    /// request counts both once.
    pub params: Vec<ParamIxWire>,
    /// The plan's row of each of its operators.
    pub ops: Vec<u64>,
    /// Its number of each format that its views name, and the plan's.
    pub codecs: Vec<(u64, u64)>,
    /// For each of its ranks, the plan's rank and the device there.
    pub rank_devices: Vec<(u64, u64)>,
    /// Whether the plan says what the contract computes. `false`: it has the events of the
    /// declaration and no port, no node and no output, as in a plan whose values nobody states.
    pub states_values: bool,
    /// What the contract asks for the value alone: each such fact by its event and its place among
    /// what that event asks. A builder that takes the values out of a plan takes these out too. A
    /// start does not go by it: it has them from the declaration.
    pub for_value: Vec<(u64, u64)>,
}

/// Where a declared buffer begins.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OriginPlaceWire {
    /// The frame's buffer.
    pub buffer: BufferIxWire,
    /// The byte of it. It reads parameters only.
    pub offset: LinearWire,
}
