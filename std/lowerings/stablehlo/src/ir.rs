//! A StableHLO module as data: the few operations that the emitter uses, each in the one form in
//! which it uses it. [`Module::text`] writes them down, [`crate::meaning`] says what each means.
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
pub use crate::ids::Val;
use crate::layout::Cut;
pub use coral_plan_schema::program::ElementWire as Element;
use coral_plan_schema::program::{ProgramGivesWire, ProgramTakesWire};
use vstd::prelude::*;

verus! {

/// An element stands for a real number, and not for an integer or a truth value.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn float_format(e: Element) -> bool {
    e is Bf16 || e is F16 || e is F32 || e is F8E4M3Fn
}

/// `float_format`, for running code.
#[must_use]
pub fn is_float(e: Element) -> (r: bool)
    ensures
        r == float_format(e),
{
    matches!(
        e,
        Element::Bf16 | Element::F16 | Element::F32 | Element::F8E4M3Fn
    )
}

/// The type of a value on one chip.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Type {
    /// The element.
    pub element: Element,
    /// The shape, outermost dimension first. Empty: one number.
    pub shape: Vec<u64>,
}

/// One number, the same at every place of a constant.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Number {
    /// An integer or a truth value (0 or 1).
    Int(i64),
    /// A quotient of two integers, as an operator's words give a real number.
    Ratio(i64, u64),
    /// `2 sqrt(2 / pi)`, of a float type: the factor in GELU's `tanh` form. It is no fraction.
    TwiceRootOfTwoOverPi,
    /// The least number of a float type, minus infinity: what a maximum over nothing is.
    MinusInfinity,
}

/// Operations on each element alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(missing_docs, reason = "each is the StableHLO operation of its name")]
pub enum UnaryOperation {
    Negate,
    Exponential,
    Log,
    LogPlusOne,
    Sqrt,
    Rsqrt,
    Not,
}

/// Operations on two elements at the same place.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(missing_docs, reason = "each is the StableHLO operation of its name")]
pub enum BinaryOperation {
    Add,
    Subtract,
    Multiply,
    Divide,
    Maximum,
    Minimum,
    And,
    Or,
    Xor,
    ShiftRightLogical,
}

/// How two elements are compared.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(missing_docs, reason = "the usual names")]
pub enum Order {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// What a reduction gathers up.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(missing_docs, reason = "the usual names")]
pub enum Fold {
    Add,
    Maximum,
    Minimum,
}

/// Dimensions of the two operands of a product, one list each.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DimensionLists {
    /// The first operand's.
    pub first: Vec<usize>,
    /// The second operand's.
    pub second: Vec<usize>,
}

/// An operation. Its result's type stands in [`Instruction::results`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Operation {
    /// The same number everywhere.
    Constant(Number),
    /// Each element is its index along dimension `dim`.
    Iota {
        /// The dimension.
        dim: usize,
    },
    /// The chip's own number, one u32.
    ChipIndex,
    /// The same numbers in another element type. One that it has not: a float goes to the nearest,
    /// from the middle to the even one; to an integer the part behind the point is dropped. A truth
    /// value is 1 for all but 0.
    Convert,
    /// The same bits in another element type of the same size.
    BitcastConvert,
    /// Each element alone.
    Unary(UnaryOperation),
    /// Two at the same place.
    Binary(BinaryOperation),
    /// A truth value a place.
    Compare(Order),
    /// The second operand where the first is true, else the third.
    Select,
    /// The same elements, in the same order, under another shape.
    Reshape,
    /// The value of its operand, on every chip. The compiler moves nothing across it: what is made
    /// in front of it is made whole. A float keeps its number, not surely its bits, as where a bf16
    /// number is moved.
    Barrier,
    /// Dimension `i` of the result is dimension `perm[i]` of the operand.
    Transpose {
        /// The permutation.
        perm: Vec<usize>,
    },
    /// Dimension `i` of the operand is dimension `dims[i]` of the result; the elements repeat along
    /// the others.
    BroadcastInDim {
        /// The places of the operand's dimensions, ascending.
        dims: Vec<usize>,
    },
    /// The indices `from[i] .. to[i]` of each dimension.
    Slice {
        /// The first index of each.
        from: Vec<u64>,
        /// The first one behind it.
        to: Vec<u64>,
    },
    /// The operands one behind the other along `dim`.
    Concatenate {
        /// The dimension.
        dim: usize,
    },
    /// Sums of products over the contracted dimensions, for each index of the batch dimensions. The
    /// result has the batch dimensions, then those left of the first operand, then those left of
    /// the second. Of f32 operands all digits are asked for.
    DotGeneral {
        /// Batch dimensions of the first and of the second operand.
        batch: DimensionLists,
        /// Contracted dimensions of each.
        contract: DimensionLists,
    },
    /// `gather` in one form: whole entries of the first dimension. For an operand `[N, rest..]` and
    /// i32 indices `[I..]` the result is `[I.., rest..]`. An index outside `0..N` is taken to the
    /// nearest one inside.
    TakeRows,
    /// `gather` in one form: one element a row. For an operand `[R.., N]` and i32 indices
    /// `[R.., K]` the result is `[R.., K]`, by the index along the last dimension. An index outside
    /// `0..N` is taken to the nearest one inside.
    TakeAlong,
    /// `scatter` in one form: whole entries of the first dimension are replaced. For an operand
    /// `[N, rest..]`, i32 indices `[U]` and updates `[U, rest..]` the result is `[N, rest..]`.
    /// Where two indices are equal, either update may stand there; an index outside `0..N` writes
    /// nothing.
    PutRows,
    /// The same with the promise that no two indices are equal, those outside `0..N` too: the
    /// compiler need not put one row behind the other. Where the promise is false on one chip
    /// nothing is known of the result on any, so whoever makes one has to have it from the launch.
    PutRowsAllDiffer,
    /// The dimensions `dims` folded away, from the fold's neutral number, which is also what a fold
    /// over nothing gives. No sum of truth values.
    Reduce {
        /// How.
        fold: Fold,
        /// The dimensions, ascending.
        dims: Vec<usize>,
    },
    /// Whether the integer is the bits of no number of its size's float, bf16 or f32: the lines of
    /// `builder::nonfinite` in the text.
    IsNone,
    /// A number at each token of a row, drawn from the row's stream of random words, by the low and
    /// the high half of the stream's number, whether it is seeded, and the position: the lines of
    /// `builder::luck` in the text. Its meaning is any real number, the run's own.
    Luck,
    /// An integer that stands in the order of the number, bf16 or f32, equal where the numbers are:
    /// the lines of `builder::rank` in the text. Its operands are the numbers and their bits in
    /// f32. **No line names the first**: the lines take its type, which says how wide the key is.
    /// Two modules with one text can differ in what is known, never in a known value. A sort and
    /// [`Operation::Front`] may read the key, and nothing else.
    RankKey {
        /// Whether bits that are no number get the largest key, whatever their sign: the row that
        /// has them goes first, so that it is chosen and what is made of it is no number either.
        /// That is what the flag is for; no theorem says it, and none says that such a row is
        /// refused. Over exact numbers there are none, so the meaning does not read this.
        none_first: bool,
    },
    /// Which places of a row stay when it is ranked and cut: the lines of `builder::front` in the
    /// text. Its operands are the keys, which places take part, a measure of each, and for each row
    /// the limit that the measures before a place stay below.
    Front {
        /// How many bits a key has, 16 or 32.
        bits: u32,
    },
    /// The integer, moved into `least..=most`, two numbers of its type: the lines of
    /// `builder::pressed` in the text.
    Clamp {
        /// The smallest that it gives.
        least: i64,
        /// The largest.
        most: i64,
    },
    /// The operands in the descending order of the first, along the last dimension; equal ones keep
    /// their order.
    SortDescending,
    /// The sum over the parts of a cut into `parts`, on each chip. The chips stand in groups that
    /// have each part once ([`Cut`]).
    AllReduce {
        /// How many parts.
        parts: u64,
    },
    /// The parts of a cut one behind the other, on each chip.
    AllGather(Cut),
    /// A value that lies cut so is cut along dimension `to` afterwards, into as many parts: each
    /// chip gives every other one that one's part of its own, and puts what it gets one behind the
    /// other along the cut's dimension.
    AllToAll {
        /// How the operand is cut.
        from: Cut,
        /// The dimension that the result is cut along.
        to: usize,
    },
    /// Kernel `call` of [`Module::calls`].
    Call {
        /// Its place in the list.
        call: usize,
    },
}

/// One operation of the module, with its operands and the types of its results.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Instruction {
    /// What it does.
    pub op: Operation,
    /// What it reads, each made before it.
    pub operands: Vec<Val>,
    /// What it gives: one value, but for a sort and a call.
    pub results: Vec<Type>,
}

/// A program for all chips of a mesh: each runs it on its own arrays.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Module {
    /// How many chips run it.
    pub chips: u64,
    /// The arrays that the launch's pointers give, on all chips. Input `i` of the text is on each
    /// chip the `i`-th of those that lie on it.
    pub takes: Vec<ProgramTakesWire>,
    /// The type of each input on one chip, the same on all: values `0..inputs.len()`.
    pub inputs: Vec<Type>,
    /// The operations, in order.
    pub steps: Vec<Instruction>,
    /// The arrays that it leaves, on all chips. Output `i` of the text is on each chip the `i`-th
    /// of those that lie on it.
    pub gives: Vec<ProgramGivesWire>,
    /// The value of each output.
    pub outputs: Vec<Val>,
    /// For each output the input whose memory it goes into, if it does.
    pub in_place: Vec<Option<usize>>,
    /// The kernels that it calls.
    pub calls: Vec<crate::calls::PinnedCall>,
}

/// A type, for what is said of a program.
pub ghost struct Ty {
    /// The element.
    pub element: Element,
    /// The shape, outermost dimension first.
    pub shape: Seq<u64>,
}

impl Type {
    /// The type, for what is said of a program.
    // verus-lint: allow(no-new-open-spec): one view of a type, which every operator's proof unfolds
    pub open spec fn spec(self) -> Ty {
        Ty { element: self.element, shape: self.shape@ }
    }
}

} // verus!
impl Module {
    /// The type of a value of this module; `None` where it has no such value.
    #[must_use]
    pub fn type_of(&self, v: Val) -> Option<&Type> {
        let made = self.steps.iter().flat_map(|s| &s.results);
        self.inputs.iter().chain(made).nth(v.0 as usize)
    }
}
