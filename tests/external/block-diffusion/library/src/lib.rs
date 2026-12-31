//! What a deployment of block diffusion links, as a third party's plugin: Coral's dense operators
//! that the model uses, the block rule's own, and the number formats, with prompts of 32-bit words
//! beside those of 64 bits, which Coral's own `coral-block-diffusion-plugins` takes alone.
#![forbid(unsafe_code)]
pub mod answer_blocks;
pub mod kept_rows;

use answer_blocks::{OpenLogits, OpenMarks};
use kept_rows::KeptRows;
use coral::author::library::{
    Add, Attend, BlockIds, BlockMarks, BlockPlaces, BlockRefine, ClientWord, F32, GatedSilu, I32,
    I64, KeptBufferParts, KeptPages, KeptPicks, KeptStates, Lookup, Matmul, NoKernels, Plugins,
    RepeatSlice, RmsNorm, SessionLibrary, U32, Unmask, Weight, list, operators,
};
use vstd::prelude::*;

operators! {
    /// The operators: the dense ones, the block rule's four, `BlockIds` to `Unmask`, and this
    /// library's three: two for an answer of several blocks, and the rows of a prompt that are
    /// kept.
    pub type Operators = [
        ClientWord,
        Weight,
        Lookup,
        Matmul,
        RmsNorm,
        Add,
        RepeatSlice,
        GatedSilu,
        Attend,
        BlockIds,
        BlockPlaces,
        BlockMarks,
        Unmask,
        OpenMarks,
        OpenLogits,
        KeptRows,
    ];
    /// Where the list holds each.
    pub struct Held;
}

/// The step rule: an answer of a fixed number of places, filled over a fixed number of rounds. A
/// round follows the round before it on one parent edge, and the last step of its request's prompt
/// on another.
pub type Rounds = BlockRefine<Held>;

/// What a deployment keeps: a request's prompt and answer in parts of a buffer, one request a
/// record; or the prompt in pages and the answer as a state, for records of several.
pub type Kept = list![KeptPages, KeptBufferParts, KeptPicks, KeptStates];

/// The library, with the kernels `K` that its root declares; without one it has none, and no plan
/// with a kernel opens.
pub type Library<K = NoKernels> =
    Plugins<Operators, (), list![F32, I32, I64, U32], list![Rounds], Kept, K>;

verus! {

/// A session serves with a library that has this bound.
fn serves<L: SessionLibrary>() {
}

/// The library has it.
pub fn is_served() {
    serves::<Library>()
}

} // verus!
