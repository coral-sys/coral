//! What a link's steps take in. In a file of its own: Verus generates accessors for an enum's
//! fields that carry no docs.
#![allow(
    missing_docs,
    reason = "only the accessors Verus generates for `Take`'s fields lack docs"
)]
use super::StepHandle;
use vstd::prelude::*;

verus! {

/// The token of a fed row, and where it is. What a step takes in is an output of an earlier one:
/// the host has read it, or only the GPU has it.
#[derive(Clone, Copy)]
pub enum FedToken<'t> {
    /// Its bytes: the host has read them.
    Known(&'t [u8]),
    /// The output of this step, which only the GPU has. The leaf holds the graph's filler.
    FromStep(usize),
}

/// What the new steps take in.
pub enum LinkInputs<'t> {
    /// Rows `lo..hi` of a registered input, one per new step.
    Input {
        /// The request's root.
        root: &'t StepHandle,
        /// The first row.
        lo: u32,
        /// One past the last row.
        hi: u32,
    },
    /// Rows the caller supplies, one per new step, as bytes: `rows` rows of the request's row
    /// width, the first row first. New step `j` takes in row `j` and follows new step `j - 1`
    /// (`Lineage::lemma_linked_known`). The step rule says which rows must equal an output already
    /// delivered; the others are proposed tokens that it judges later.
    Fed {
        /// How many rows: one, when the host has not read the token, or when the input edge does
        /// not chain.
        token_count: u32,
        /// Where their tokens are.
        token_id: FedToken<'t>,
    },
    /// Rows `lo..hi` of the tokens that were already delivered to a request's client, for a later
    /// run of its text. The run's root has them, so a link names places and no token. There is one
    /// row for each new step, and only the step that takes in the last of all these tokens has its
    /// output read.
    Delivered {
        /// The later run's root.
        root: &'t StepHandle,
        /// The first row.
        lo: u32,
        /// One past the last row.
        hi: u32,
    },
    /// One step that reads the parent's output through a window of the graph.
    Parent,
}

} // verus!
