//! Why a plan has no module. The emitter refuses what it does not know; it never leaves a part out.
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
use crate::calls::{CallRole, Generation};
use crate::ir::{Element, Number, Type};
use vstd::prelude::*;

verus! {

/// A refusal.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum EmitError {
    /// The deployment has no such plan, contract or operator: which list, and the number.
    NoSuch(&'static str, u64),
    /// Unit `unit` computes an operator that has no lowering.
    Operator {
        /// The unit.
        unit: u64,
        /// The operator's id.
        id: String,
    },
    /// An operator's words or its inputs' shapes do not fit: which operator, and what was asked.
    Shape {
        /// The operation that refused.
        at: &'static str,
        /// What did not hold.
        why: &'static str,
    },
    /// A text has no characters for this constant: a fraction without a short decimal that is not
    /// in the table (`crate::meaning::text::RATIOS`), or a whole float of more than fifteen digits.
    NoText {
        /// The constant.
        number: Number,
        /// Its type.
        element: Element,
    },
    /// A port or an output of unit `unit` is laid out in a way that no array has.
    View {
        /// The unit.
        unit: u64,
        /// The buffer that it reads or writes.
        buffer: u64,
        /// What did not hold.
        why: &'static str,
    },
    /// Unit `unit` leaves a fact about integers that its text is not known to keep.
    Fact {
        /// The unit.
        unit: u64,
        /// The buffer that has the integers.
        buffer: u64,
        /// The operator that makes them, with its words.
        of: String,
        /// The fact, with `x` for the table.
        fact: String,
        /// What did not hold.
        why: &'static str,
    },
    /// Unit `unit` is no single run of one program over whole arrays.
    Unit {
        /// The unit.
        unit: u64,
        /// What did not hold.
        why: &'static str,
    },
    /// Two pinned kernels for the program's chips fit an operator.
    TwoKernels {
        /// The first of them in the list.
        one: String,
        /// The next.
        other: String,
    },
    /// The pinned kernels that fit an operator are all for other chips than the program.
    OtherChips {
        /// The first of them.
        kernel: String,
        /// The chips that it is for.
        of: Generation,
        /// The program's chips.
        wanted: Option<Generation>,
    },
    /// The program was given a list of pinned kernels, and none of them fits an operator.
    NoKernel {
        /// What it would have to compute.
        role: CallRole,
        /// The types that it would have to take.
        inputs: Vec<Type>,
    },
    /// No array is given for a buffer that the unit touches, or two are.
    NoArray(u64),
}

} // verus!
