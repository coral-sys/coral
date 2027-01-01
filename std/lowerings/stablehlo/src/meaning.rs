//! **What a program means**: the values that its steps make, one after another, on all chips at
//! once (`values`), over the exact real numbers or over the integers alone (`RunStart::exact`).
//!
//! [`num`] has one element, [`ops`] a whole value, [`border`] the bytes that a program takes and
//! leaves, [`mod@unit`] the statement: the program that the emitter returns meets its unit's
//! contract.
use crate::calls::PinnedKernel;
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::ir::{Operation, Instruction, Ty};
use crate::meaning::num::HloNum;
#[cfg(verus_keep_ghost)]
use crate::meaning::drawn::*;
use crate::meaning::ops::{HloIndex, HloValue};
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::*;
use vstd::prelude::*;

pub mod believed;
pub mod border;
pub mod drawn;
pub mod lines;
pub mod lines_say;
pub mod means;
pub mod num;
pub mod ops;
pub mod readings;
pub mod requests;
pub mod text;
pub mod unit;
pub mod wire;

verus! {

/// The elements of a value: what a chip has at an index.
pub type HloElements = spec_fn(int, HloIndex) -> HloNum;

/// What a pinned kernel makes of its operands: its results by their number.
pub type KernelResults = spec_fn(PinnedKernel, Seq<HloValue>, int) -> HloElements;

/// In what order a sort put the places of a line: by the number of the sort's first result, the
/// chip, the line's index without the last dimension, and the line's length.
pub type SortOrders = spec_fn(int, int, HloIndex, nat) -> Seq<int>;

/// An integer at each place of an operation's result: by the number of the result, the chip and the
/// index.
pub type OwnIntegers = spec_fn(int, int, HloIndex) -> int;

/// A real number at each place of an operation's result, by the same three.
pub type OwnNumbers = spec_fn(int, int, HloIndex) -> real;

/// **What a run has of its own**: what a chip chose, where the meaning says only between which
/// things. A program is believed to run so for SOME of these, and another run may have others. So a
/// proof holds for all of them, and never learns that two runs, or two operations of one run, chose
/// alike.
pub ghost struct RunsOwn {
    /// The orders that this run's sorts by integers have, read where the keys are not known. **They
    /// are no function of the keys**: two sorts whose keys are not known have the same keys here,
    /// and they do not choose alike.
    pub orders: SortOrders,
    /// The integers that this run's clamps were given, read where the meaning does not know them,
    /// and moved between the clamp's bounds there. **Two clamps have two**, also of one operand,
    /// and so have two chips.
    pub integers: OwnIntegers,
    /// The numbers that this run drew. **They are no function of what they were drawn from**, so no
    /// proof learns that two draws are alike.
    pub numbers: OwnNumbers,
}

/// What a run of a program starts from, and what the meaning takes from outside.
pub ghost struct RunStart {
    /// How many chips run it.
    pub chips: nat,
    /// The elements of the program's inputs. Their types are the program's.
    pub inputs: Seq<HloElements>,
    /// Whether the numbers are read over the exact reals; else nothing is said of a float (`said`).
    pub exact: bool,
    /// The number that an integer's bits are in a float format.
    pub decode: spec_fn(Element, int) -> HloNum,
    /// What a pinned kernel gives as its result of this number. Uninterpreted: a proof about an
    /// operator that calls one assumes the contract of the kernel's role.
    pub kernels: KernelResults,
    /// What the run has of its own.
    pub own: RunsOwn,
}

/// A value of a program under construction, as a function of what the program starts from.
pub type HloMeaning = spec_fn(RunStart) -> HloValue;

/// What an operation makes of `xs`, of type `to`. `at`: the number of its first result, and which
/// of its results it is.
#[verifier::opaque]
pub open spec fn result(
    w: RunStart,
    op: Operation,
    calls: Seq<PinnedCall>,
    xs: Seq<HloValue>,
    at: (int, int),
    to: Ty,
) -> HloValue {
    match op {
        Operation::Constant(n) => constant(w, n, to),
        Operation::Iota { dim } => iota(w, dim as int, to),
        Operation::ChipIndex => chip_index(w, to),
        Operation::Convert => convert(w, xs[0], to),
        Operation::BitcastConvert => bits_as(w, xs[0], to),
        Operation::Unary(op) => unary(w, op, xs[0], to),
        Operation::Binary(op) => binary(w, op, xs[0], xs[1], to),
        Operation::Compare(order) => compare(w, order, xs[0], xs[1], to),
        Operation::Select => select(w, xs[0], xs[1], xs[2], to),
        Operation::Reshape => reshape(w, xs[0], to),
        Operation::Barrier => barrier(w, xs[0], to),
        Operation::Transpose { perm } => transpose(w, perm@, xs[0], to),
        Operation::BroadcastInDim { dims } => broadcast(w, dims@, xs[0], to),
        Operation::Slice { from, to: _ } => slice(w, from@, xs[0], to),
        Operation::Concatenate { dim } => concatenate(w, dim as int, xs, to),
        Operation::DotGeneral { batch, contract } => dot(
            w,
            (batch.first@, batch.second@),
            (contract.first@, contract.second@),
            xs[0],
            xs[1],
            to,
        ),
        Operation::TakeRows => take_rows(w, xs[0], xs[1], to),
        Operation::TakeAlong => take_along(w, xs[0], xs[1], to),
        Operation::PutRows => put_rows(w, xs[0], xs[1], xs[2], to),
        Operation::PutRowsAllDiffer => put_rows_all_differ(w, xs[0], xs[1], xs[2], to),
        Operation::Reduce { fold, dims } => reduce(w, fold, dims@, xs[0], to),
        Operation::IsNone => is_none(w, xs[0], to),
        Operation::Luck => luck(w, at.0, to),
        Operation::RankKey { .. } => rank_key(w, xs[0], xs[1], to),
        Operation::Front { bits } => front(w, bits as int, (xs[0], xs[1], xs[2], xs[3]), to),
        Operation::Clamp { least, most } => clamp(w, at.0, (least as int, most as int), xs[0], to),
        Operation::SortDescending => sorted(w, at.0, xs[0], xs[at.1], to),
        Operation::AllReduce { parts } => all_reduce(w, parts as int, xs[0], to),
        Operation::AllGather(cut) => all_gather(w, cut, xs[0], to),
        Operation::AllToAll { from, to: along } => all_to_all(w, from, along as int, xs[0], to),
        Operation::Call { call } => called(w, calls[call as int].kernel(), xs, at.1, to),
    }
}

/// **The values of a program**: its inputs, of the types `inputs`, then what each step gives, in
/// order.
#[verifier::opaque]
pub open spec fn values(
    w: RunStart,
    inputs: Seq<Ty>,
    calls: Seq<PinnedCall>,
    steps: Seq<Instruction>,
) -> Seq<HloValue>
    decreases steps.len(),
{
    if steps.len() == 0 {
        Seq::new(inputs.len(), |i: int| made(w, inputs[i], w.inputs[i]))
    } else {
        let before = values(w, inputs, calls, steps.drop_last());
        let s = steps.last();
        before + Seq::new(
            s.results@.len(),
            |k: int|
                result(
                    w,
                    s.op,
                    calls,
                    Seq::new(s.operands@.len(), |j: int| before[s.operands@[j].0 as int]),
                    (before.len() as int, k),
                    s.results@[k].spec(),
                ),
        )
    }
}

} // verus!
