//! What a deployment of RWKV-7 links: Coral's operators that the model uses, this plugin's own,
//! Coral's number formats and its rule of one token a step. No law: the model runs on one device as
//! its graph stands.
#![forbid(unsafe_code)]
use coral::author::library::{
    Add, ClientWord, F32, FeedToken, I32, I64, KeptBufferParts, KeptPages, KeptPicks, KeptStates,
    Lookup, Matmul, NoKernels, Plugins, Sample, SampleOne, SectionSlice, SessionLibrary, Slice,
    U32, Weight, list, operators,
};
use rwkv7_ops::meanings::{
    GroupNormOp, LowRankOp, SquareReluOp, StateReadOp, StateStepOp, TimeOutOp, TokenMixOp,
};
use vstd::prelude::*;

operators! {
    /// The operators. The model's graph names none of the last three: the rule of one token asks
    /// for `FeedToken`, and the host's kernel, which copies the weights, for the two slices.
    pub type Operators = [
        ClientWord,
        Weight,
        Lookup,
        Matmul,
        Add,
        Sample,
        GroupNormOp,
        TokenMixOp,
        LowRankOp,
        StateStepOp,
        StateReadOp,
        TimeOutOp,
        SquareReluOp,
        FeedToken,
        Slice,
        SectionSlice,
    ];
    /// Where the list holds each.
    pub struct Held;
}

/// The step rule: one token a step.
pub type Rule = SampleOne<Operators, Held>;

/// What a deployment keeps. The model has states alone. A library that has a kind of its own lists
/// the session's three before it, pages too.
pub type Kept = list![KeptPages, KeptBufferParts, KeptPicks, KeptStates];

/// The library, with the kernels `K` that its root declares; without one it has none, and no plan
/// with a kernel opens.
pub type Library<K = NoKernels> =
    Plugins<Operators, (), list![F32, I32, I64, U32], list![Rule], Kept, K>;

verus! {

/// A session serves with a library that has this bound.
fn serves<L: SessionLibrary>() {
}

/// The library has it.
pub fn is_served() {
    serves::<Library>()
}

} // verus!
