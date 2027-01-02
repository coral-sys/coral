//! **A StableHLO program as a list of lines**: data alone. What a line means is in `value`.
//!
//! A value is a place in `ProgramText::values`. The program's arguments come first, in order; then
//! what each line gives, in the text's order. A line with several results stands at the first, and
//! the others are [`Line::Part`]s directly behind it.
use coral_tpu_words::shapes::Element;
use vstd::prelude::*;

verus! {

/// **A constant, as its characters are**, so that its number needs no proof: it is made of the same
/// digits.
#[derive(Clone, Copy)]
pub enum Number {
    /// `true` or `false`.
    Truth(bool),
    /// `-5`: the size behind a sign.
    Whole {
        /// The number is below 0.
        minus: bool,
        /// The number without its sign.
        size: u64,
    },
    /// `-1.0625e-3`: `(whole + part / 10^places) * 10^power`, behind a sign. `part` stands with
    /// just `places` digits, zeros in front among them, and is below `10^places`. The power has a
    /// sign of its own, `low`.
    Decimal {
        /// The number is below 0.
        minus: bool,
        /// The digits before the point, as a number.
        whole: u64,
        /// The digits behind the point, as a number.
        part: u64,
        /// How many digits stand behind the point.
        places: u32,
        /// The power is below 0.
        low: bool,
        /// The power of ten without its sign.
        power: u64,
    },
    /// Of a float type, by its bits.
    Infinity {
        /// It is minus infinity.
        minus: bool,
    },
    /// `2 root(2 / pi)` of a float type, which the gelu function needs: a number that no digits
    /// are. It means the number itself. The printer writes 16 digits for it, and refuses the
    /// decimal with those digits, which is another number.
    TwiceRootOfTwoOverPi,
}

/// An operation on one element.
#[derive(Clone, Copy)]
pub enum UnaryOp {
    /// `-x`.
    Negate,
    /// `e^x`.
    Exponential,
    /// The natural logarithm of `x`.
    Log,
    /// The natural logarithm of `1 + x`.
    LogPlusOne,
    /// The square root of `x`.
    Sqrt,
    /// 1 over the square root of `x`.
    Rsqrt,
    /// The cosine of `x`.
    Cosine,
    /// The sine of `x`.
    Sine,
    /// The opposite truth value, or every bit turned.
    Not,
}

/// An operation on two elements.
#[derive(Clone, Copy)]
pub enum BinaryOp {
    /// `x + y`.
    Add,
    /// `x - y`.
    Subtract,
    /// `x y`.
    Multiply,
    /// `x / y`.
    Divide,
    /// The larger of both.
    Maximum,
    /// The smaller of both.
    Minimum,
    /// Both, bit by bit.
    And,
    /// One or both, bit by bit.
    Or,
    /// Just one of both, bit by bit.
    Xor,
    /// `x` moved right by `y` bits, with zeros from the left.
    ShiftRightLogical,
}

/// How two elements are compared.
#[derive(Clone, Copy)]
pub enum Comparison {
    /// `x = y`.
    Eq,
    /// `x` and `y` differ.
    Ne,
    /// `x < y`.
    Lt,
    /// `x <= y`.
    Le,
    /// `x > y`.
    Gt,
    /// `x >= y`.
    Ge,
}

/// How a reduction folds, and so from which number it starts.
#[derive(Clone, Copy)]
pub enum Reduction {
    /// The sum.
    Add,
    /// The largest.
    Maximum,
    /// The smallest.
    Minimum,
}

/// What a value is. `x`, `y` and the like are earlier values. An attribute of StableHLO
/// that is not here has one fixed value in this language, or follows from the types.
pub enum Line {
    /// The program's argument of this number, which is the value's own.
    Argument(usize),
    /// Result `which`, from 1, of the line at value `of`.
    Part {
        /// The value at which the line stands.
        of: usize,
        /// The number of the result, from 1.
        which: usize,
    },
    /// One number at every place.
    Constant(Number),
    /// At each place its index in dimension `dim`.
    Iota {
        /// The dimension.
        dim: u64,
    },
    /// The chip's own number.
    ChipIndex,
    /// The number in another type.
    Convert(usize),
    /// The same bits in another type.
    BitcastConvert(usize),
    /// True of every number, false of both infinities and of what is none.
    IsFinite(usize),
    /// An operation on each element.
    Unary(UnaryOp, usize),
    /// An operation on each two elements at one place.
    Binary(BinaryOp, usize, usize),
    /// Whether the comparison holds, at each place.
    Compare(Comparison, usize, usize),
    /// Where the first is true the second, else the third.
    Select(usize, usize, usize),
    /// The same elements in the same flat order, in another shape.
    Reshape(usize),
    /// The operand itself.
    Barrier(usize),
    /// Dimension `p` of the result is dimension `from[p]` of the operand.
    Transpose {
        /// The operand.
        x: usize,
        /// The operand's dimension for each of the result.
        from: Vec<u64>,
    },
    /// Dimension `p` of the operand is dimension `to[p]` of the result.
    Broadcast {
        /// The operand.
        x: usize,
        /// The result's dimension for each of the operand.
        to: Vec<u64>,
    },
    /// From `starts` on, as far as the result is long, one after the other.
    Slice {
        /// The operand.
        x: usize,
        /// The first index in each dimension.
        starts: Vec<u64>,
    },
    /// All of `xs`, one behind the other along dimension `dim`.
    Concatenate {
        /// The operands.
        xs: Vec<usize>,
        /// The dimension.
        dim: u64,
    },
    /// The result has the batch dimensions, then the others of `x`, then those of `y`. Of f32
    /// operands the text asks for the highest precision.
    Dot {
        /// The first operand.
        x: usize,
        /// The second operand.
        y: usize,
        /// The batch dimensions of `x`.
        batch_x: Vec<u64>,
        /// The batch dimensions of `y`, in the same order.
        batch_y: Vec<u64>,
        /// The dimensions of `x` that are summed.
        sum_x: Vec<u64>,
        /// The dimensions of `y` that are summed, in the same order.
        sum_y: Vec<u64>,
    },
    /// What `x` has at places of its first `k` dimensions: the last dimension of `at` has length
    /// `k` and holds a place's numbers. Each of them is held inside its own range by itself.
    TakeRows {
        /// The array that is read.
        x: usize,
        /// The places.
        at: usize,
    },
    /// For each place of `at` the element of `x` in the same row, the number being the last index.
    TakeAlong {
        /// The array that is read.
        x: usize,
        /// The indices.
        at: usize,
    },
    /// `x` with each row of `new` put at one place of its first `k` dimensions: row `u` at the `k`
    /// numbers of row `u` of `at`, whose shape is the rows and `k`. A row of which one number is
    /// out of its range is put nowhere. `differ`: the text promises the compiler that no two rows
    /// have the same `k` numbers, those that are put nowhere among them.
    PutRows {
        /// The array as it was.
        x: usize,
        /// The places.
        at: usize,
        /// The new rows.
        new: usize,
        /// No two rows have the same place.
        differ: bool,
    },
    /// `x` folded by `by` over the dimensions `dims`, which go away.
    Reduce {
        /// The operand.
        x: usize,
        /// How it folds.
        by: Reduction,
        /// The dimensions that go away.
        dims: Vec<u64>,
    },
    /// All of `xs` in the order that puts the first one's numbers from the largest on, along the
    /// last dimension; what is equal keeps its order. As many results as operands.
    Sort {
        /// The operands.
        xs: Vec<usize>,
    },
    /// The sum over all chips.
    AllReduce(usize),
    /// What all chips have, one behind the other along `dim`.
    AllGather {
        /// The operand.
        x: usize,
        /// The dimension.
        dim: u64,
    },
    /// Cut along `split` into as many parts as there are chips, part `c` to chip `c`; what comes in
    /// one behind the other along `concat`.
    AllToAll {
        /// The operand.
        x: usize,
        /// The dimension along which the parts are joined.
        concat: u64,
        /// The dimension along which the operand is cut.
        split: u64,
    },
    /// The external kernel of this number in `ProgramText::kernels`.
    Call {
        /// The kernel's number.
        kernel: usize,
        /// The operands.
        xs: Vec<usize>,
        /// How many results it has.
        results: usize,
    },
}

/// One value of a program.
pub struct ProgramValue {
    /// The type of its elements.
    pub element: Element,
    /// Its lengths.
    pub shape: Vec<u64>,
    /// The line that gives it.
    pub line: Line,
}

/// An external kernel: a function with a text of its own, which this language does not read.
pub struct ExternalKernel {
    /// The name of its function.
    pub name: Vec<u8>,
    /// Its own text.
    pub text: Vec<u8>,
}

/// A whole text.
pub struct ProgramText {
    /// How many chips run it.
    pub chips: u64,
    /// For each argument of the program on one chip the result that goes into its memory, if one
    /// does. So there are as many arguments as this is long.
    pub into: Vec<Option<u64>>,
    /// All its values, in the text's order.
    pub values: Vec<ProgramValue>,
    /// The values that come back.
    pub results: Vec<usize>,
    /// The external kernels that it calls.
    pub kernels: Vec<ExternalKernel>,
}

} // verus!
