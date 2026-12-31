//! What a deployment of the model of three values links: Coral's operators that it uses, its own
//! ([`advance`]), Coral's number formats and its rule of one token a step. What a request keeps is
//! a recurrent state of Coral's own kind.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod advance;

use advance::AdvanceOp;
use coral_decode_rules::token::sample_one::SampleOne;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_format_tensor::numeric::{F32, I32, I64, U32};
use coral_op_dense::copy::{Lookup, Slice};
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::leaf::{ClientWord, Weight};
use coral_op_dense::linear::Matmul;
use coral_op_dense::norm::RmsNorm;
use coral_op_dense::sample::Sample;
use coral_op_dense::sections::SectionSlice;
use coral_plan_ir::plugin::kernels::NoKernels;
use coral_plan_ir::plugin::Plugins;
use coral_graph_ir::{list, operators};
use coral_plan_dataflow::kept_states::KeptStates;
use coral_plan_dataflow::std_stores::{KeptBufferParts, KeptPages, KeptPicks};
use vstd::prelude::*;

operators! {
    /// The operators. The model's graph names neither of the last two: the rule of one token asks
    /// for `FeedToken`, and the host's kernel, which copies the weights, for `SectionSlice` and for
    /// `Slice`, which the graph has too.
    pub type Operators = [
        ClientWord,
        Weight,
        Lookup,
        Matmul,
        Sample,
        Slice,
        RmsNorm,
        AdvanceOp,
        FeedToken,
        SectionSlice,
    ];
    /// Where the list holds each.
    pub struct Held;
}

/// The step rule: one token a step.
pub type Rule = SampleOne<Operators, Held>;

/// What a deployment keeps. The model has states alone; the session's own three stand before them.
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
