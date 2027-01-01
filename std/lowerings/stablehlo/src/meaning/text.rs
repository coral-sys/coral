//! **The text of a module, as a specification** (`text_of`), and the statement that a text says one
//! module alone (`says_one_module`).
//!
//! What stays believed is one sentence: **XLA reads a text of this form as the module that it is
//! the text of.** Nobody believes the printer: checked code writes `text_of` of a finished module's
//! lines (`Module::checked_text`), and the check of a text compares. That no other module has the
//! same text is proved too: else the sentence would promise two things of one text.
//!
//! The text is the head (`plan/program-head`), then lines of characters: the opening, a line a
//! step, the return, and the bodies of the pinned kernels as they are. A line has the generic form
//! of every operation: `result = "name"(operands) <{attributes}> (region) : (types) -> type`.
//!
//! **What a text does not say**, and so is asked beside it:
//! - A fraction is written as its decimal where it has a short one (`first_decimal`), and else as
//!   the characters that a table has for it (`RATIOS`). That the compiler takes them for the
//!   nearest number of the constant's format is rounding, and believed. So `1/100000` in the module
//!   is not the number that a chip has.
//! - `2 sqrt(2 / pi)`, the one constant that is no fraction, is written as its value rounded to 16
//!   digits. That these are its digits is tested, and no proof says it.
//! - A pinned kernel is called by its name. What it computes is the list's word for that name
//!   (`one_kernel_a_name`).
//!
//! **A step that stands for several lines** (`Clamp`, `IsNone`, `Luck`, `RankKey`, `Front`) has no
//! line of its own, so `text_of` speaks of a module where they are written out. The meaning of the
//! module before may be more than that of its lines, and never other. For the reading that knows no
//! float, the one in which a file is believed, that is proved of the whole module
//! (`crate::proofs::text::file_lines`), and the belief is said of the lines alone. Over exact
//! numbers it is proved of each such step, for every integer or bit pattern that the chip could
//! have there, and read for the whole module.
#[cfg(verus_keep_ghost)]
use crate::ir::{
    float_format, BinaryOperation, Element, Fold, Instruction, Module, Number, Operation, Order,
    Ty, UnaryOperation, Val,
};
#[cfg(verus_keep_ghost)]
use crate::layout::Cut;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::width, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::module::specs;
#[cfg(verus_keep_ghost)]
use coral_plan_program_head::{head, said_by};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power::pow;
#[cfg(verus_keep_ghost)]
use vstd::utf8::encode_utf8;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Numbers and lists
/// `n` in decimal digits.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn decimal(n: nat) -> Seq<char>
    decreases n,
{
    if n < 10 {
        seq![((48 + n) as u8) as char]
    } else {
        decimal(n / 10).push(((48 + n % 10) as u8) as char)
    }
}

/// The same with its sign.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn whole_number(n: int) -> Seq<char> {
    if n < 0 {
        "-"@ + decimal(-n as nat)
    } else {
        decimal(n as nat)
    }
}

/// Digits without the zeros at their end, one digit at least.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn without_zeros(digits: Seq<char>) -> Seq<char>
    decreases digits.len(),
{
    if digits.len() > 1 && digits.last() == '0' {
        without_zeros(digits.drop_last())
    } else {
        digits
    }
}

/// The number `d / 10^k` as a float: `4.096e3`, `1.0e-5`. It has one digit before the point, one at
/// least behind it, and no zeros at its end but that one.
#[verifier::opaque]
pub open spec fn scientific(d: int, k: nat) -> Seq<char> {
    let all = decimal(vstd::math::abs(d) as nat);
    let own = without_zeros(all);
    let behind = if own.len() == 1 {
        "0"@
    } else {
        own.drop_first()
    };
    let exponent = if d == 0 {
        0
    } else {
        all.len() - 1 - k
    };
    (if d < 0 {
        "-"@
    } else {
        ""@
    }) + own.take(1) + "."@ + behind + "e"@ + whole_number(exponent)
}

/// `over / under` is `d / 10^k`, with 18 places behind the point at the most and 15 digits. Of so
/// few digits none is lost on the way through a 64-bit float.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn is_decimal(over: int, under: int, d: int, k: nat) -> bool {
    k <= 18 && over * pow(10, k) == d * under && -1_000_000_000_000_000 < d < 1_000_000_000_000_000
}

/// The first such decimal, by its places from `k` on: its digits and how many places; none of what
/// is no fraction. Each other one has the same characters (`lemma_one_decimal`).
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn first_decimal(over: int, under: int, k: nat) -> Option<(int, nat)>
    decreases 19 - k,
{
    let d = over * pow(10, k) / under;
    if under <= 0 || k > 18 {
        None
    } else if is_decimal(over, under, d, k) {
        Some((d, k))
    } else {
        first_decimal(over, under, (k + 1) as nat)
    }
}

/// A fraction without a short decimal that a module may have as a constant, and its characters.
pub struct RatioText {
    /// Above the line.
    pub over: i64,
    /// Below it.
    pub under: u64,
    /// The characters.
    pub text: &'static str,
}

/// **The fractions that a text may have and that have no short decimal.** Any other is refused by
/// the builder, by its value. No two entries are one fraction, no two have the same characters, and
/// none has those of a short decimal (`lemma_ratios_apart`, `lemma_no_decimal`).
pub const RATIOS: [RatioText; 11] = [
// One of the 2^32 numbers that a draw takes.

    RatioText { over: 1, under: 0x1_0000_0000, text: "2.3283064365386963e-10" },
    // The series of a sine and of a cosine, and the angle of one part of 2^32.
    RatioText { over: -1, under: 6, text: "-1.6666666666666666e-1" },
    RatioText { over: 1, under: 24, text: "4.1666666666666664e-2" },
    RatioText { over: 1, under: 120, text: "8.333333333333333e-3" },
    RatioText { over: -1, under: 720, text: "-1.388888888888889e-3" },
    RatioText { over: -1, under: 5_040, text: "-1.984126984126984e-4" },
    RatioText { over: 1, under: 40_320, text: "2.48015873015873e-5" },
    RatioText { over: 1, under: 362_880, text: "2.7557319223985893e-6" },
    RatioText { over: -1, under: 3_628_800, text: "-2.755731922398589e-7" },
    RatioText {
        over: 7_853_981_634,
        under: 5_368_709_120_000_000_000,
        text: "1.4629180792719126e-9",
    },
    // By what an attention over latents scales its scores.
    RatioText {
        over: 1_419_538_855_528_081,
        under: 0x4_0000_0000_0000,
        text: "1.2608037774058554e0",
    },
];

/// Entry `k` of the table is the fraction `over / under`.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn is_entry(k: int, over: int, under: int) -> bool {
    0 <= k < RATIOS@.len() && RATIOS@[k].over * under == over * RATIOS@[k].under
}

/// The first entry of the table from `k` on that is the fraction. There is one at the most
/// (`lemma_fractions_apart`).
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn first_entry(over: int, under: int, k: nat) -> Option<nat>
    decreases RATIOS@.len() - k,
{
    if under <= 0 || k >= RATIOS@.len() {
        None
    } else if is_entry(k as int, over, under) {
        Some(k)
    } else {
        first_entry(over, under, (k + 1) as nat)
    }
}

/// The characters of a fraction: its short decimal, else those of the table, else none.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn ratio_text(over: int, under: int) -> Option<Seq<char>> {
    match first_decimal(over, under, 0) {
        Some((d, k)) => Some(scientific(d, k)),
        None => match first_entry(over, under, 0) {
            Some(k) => Some(RATIOS@[k as int].text@),
            None => None,
        },
    }
}

/// The characters of a constant of type `e`; none of one that no module may have.
#[verifier::opaque]
pub open spec fn constant_text(n: Number, e: Element) -> Option<Seq<char>> {
    match n {
        Number::Int(i) => if e is Bool {
            if i == 0 {
                Some("false"@)
            } else if i == 1 {
                Some("true"@)
            } else {
                None
            }
        } else if !float_format(e) {
            Some(whole_number(i as int))
        } else {
            ratio_text(i as int, 1)
        },
        Number::Ratio(over, under) => if float_format(e) {
            ratio_text(over as int, under as int)
        } else {
            None
        },
        // The number rounded to 16 digits (`tests::constants::the_characters_of_the_root`).
        Number::TwiceRootOfTwoOverPi => match e {
            Element::Bf16 | Element::F32 => Some("1.595769121605731e0"@),
            _ => None,
        },
        Number::MinusInfinity => match e {
            Element::Bf16 => Some("0xFF80"@),
            Element::F32 => Some("0xFF800000"@),
            _ => None,
        },
    }
}

/// Texts with a comma and a space between them.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn listed(items: Seq<Seq<char>>) -> Seq<char>
    decreases items.len(),
{
    if items.len() == 0 {
        ""@
    } else if items.len() == 1 {
        items[0]
    } else {
        listed(items.drop_last()) + ", "@ + items.last()
    }
}

/// Numbers in a list.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn numbers(ns: Seq<nat>) -> Seq<char> {
    listed(ns.map_values(|n: nat| decimal(n)))
}

/// Dimensions as numbers.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn dims_of(dims: Seq<usize>) -> Seq<nat> {
    dims.map_values(|d: usize| d as nat)
}

/// Lengths as numbers.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn lengths_of(shape: Seq<u64>) -> Seq<nat> {
    shape.map_values(|d: u64| d as nat)
}

/// The numbers from `a` up to, not including, `b`.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn from_to(a: nat, b: int) -> Seq<nat> {
    Seq::new(
        if b > a {
            (b - a) as nat
        } else {
            0
        },
        |i: int| (a + i) as nat,
    )
}

/// Numbers as an attribute. The empty list has no colon.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn number_array(ns: Seq<nat>) -> Seq<char> {
    if ns.len() == 0 {
        "array<i64>"@
    } else {
        "array<i64: "@ + numbers(ns) + ">"@
    }
}

// ---------------------------------------------------------------- Types
/// The word for an element type.
#[verifier::opaque]
pub open spec fn element_text(e: Element) -> Seq<char> {
    match e {
        Element::Bool => "i1"@,
        Element::I8 => "i8"@,
        Element::I32 => "i32"@,
        Element::I64 => "i64"@,
        Element::U8 => "ui8"@,
        Element::U16 => "ui16"@,
        Element::U32 => "ui32"@,
        Element::Bf16 => "bf16"@,
        Element::F16 => "f16"@,
        Element::F32 => "f32"@,
        Element::F8E4M3Fn => "f8E4M3FN"@,
    }
}

/// Lengths, each with an `x` behind it.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn lengths_text(shape: Seq<u64>) -> Seq<char>
    decreases shape.len(),
{
    if shape.len() == 0 {
        ""@
    } else {
        lengths_text(shape.drop_last()) + decimal(shape.last() as nat) + "x"@
    }
}

/// A type: `tensor<4x8xf32>`.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn type_text(t: Ty) -> Seq<char> {
    "tensor<"@ + lengths_text(t.shape) + element_text(t.element) + ">"@
}

/// The type of one number.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn one_text(e: Element) -> Seq<char> {
    "tensor<"@ + element_text(e) + ">"@
}

/// Types in a list.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn types_text(ts: Seq<Ty>) -> Seq<char> {
    listed(ts.map_values(|t: Ty| type_text(t)))
}

// ---------------------------------------------------------------- The values before a step
/// The types of the values that `steps` have made, the inputs first.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn types_made(inputs: Seq<Ty>, steps: Seq<Instruction>) -> Seq<Ty>
    decreases steps.len(),
{
    if steps.len() == 0 {
        inputs
    } else {
        types_made(inputs, steps.drop_last()) + specs(steps.last().results@)
    }
}

/// Their names: `%arg2` for an input, `%v7` for the one result of step 7, `%v7#1` for the second of
/// several.
#[verifier::opaque]
pub open spec fn names_made(inputs: nat, steps: Seq<Instruction>) -> Seq<Seq<char>>
    decreases steps.len(),
{
    if steps.len() == 0 {
        Seq::new(inputs, |i: int| "%arg"@ + decimal(i as nat))
    } else {
        let (own, many) = ("%v"@ + decimal((steps.len() - 1) as nat), steps.last().results@.len());
        names_made(inputs, steps.drop_last()) + Seq::new(
            many,
            |k: int|
                if many == 1 {
                    own
                } else {
                    own + "#"@ + decimal(k as nat)
                },
        )
    }
}

/// The values that a step reads.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn picked<T>(made: Seq<T>, of: Seq<Val>) -> Seq<T> {
    of.map_values(|v: Val| made[v.0 as int])
}

// ---------------------------------------------------------------- One operation
/// An operation as its line has it: the name, the attributes, and the region, each empty where
/// there is none.
pub ghost struct LineText {
    /// The name, with its dialect.
    pub name: Seq<char>,
    /// The attributes.
    pub attributes: Seq<char>,
    /// The region.
    pub region: Seq<char>,
}

/// An operation without a region.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn plain_line(name: Seq<char>, attributes: Seq<char>) -> LineText {
    LineText { name: "stablehlo."@ + name, attributes, region: ""@ }
}

/// The name of an operation on each element.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn unary_text(op: UnaryOperation) -> Seq<char> {
    match op {
        UnaryOperation::Negate => "negate"@,
        UnaryOperation::Exponential => "exponential"@,
        UnaryOperation::Log => "log"@,
        UnaryOperation::LogPlusOne => "log_plus_one"@,
        UnaryOperation::Sqrt => "sqrt"@,
        UnaryOperation::Rsqrt => "rsqrt"@,
        UnaryOperation::Not => "not"@,
    }
}

/// The name of an operation on two elements.
#[verifier::opaque]
pub open spec fn binary_text(op: BinaryOperation) -> Seq<char> {
    match op {
        BinaryOperation::Add => "add"@,
        BinaryOperation::Subtract => "subtract"@,
        BinaryOperation::Multiply => "multiply"@,
        BinaryOperation::Divide => "divide"@,
        BinaryOperation::Maximum => "maximum"@,
        BinaryOperation::Minimum => "minimum"@,
        BinaryOperation::And => "and"@,
        BinaryOperation::Or => "or"@,
        BinaryOperation::Xor => "xor"@,
        BinaryOperation::ShiftRightLogical => "shift_right_logical"@,
    }
}

/// The word for an order.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn order_text(o: Order) -> Seq<char> {
    match o {
        Order::Eq => "EQ"@,
        Order::Ne => "NE"@,
        Order::Lt => "LT"@,
        Order::Le => "LE"@,
        Order::Gt => "GT"@,
        Order::Ge => "GE"@,
    }
}

/// The operation that a reduction folds by.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn fold_text(f: Fold) -> Seq<char> {
    match f {
        Fold::Add => "add"@,
        Fold::Maximum => "maximum"@,
        Fold::Minimum => "minimum"@,
    }
}

/// The number that a fold starts from.
#[verifier::opaque]
pub open spec fn neutral_text(f: Fold, e: Element) -> Seq<char> {
    let ends = match e {
        Element::Bool => ("false"@, "true"@),
        Element::I8 => ("-128"@, "127"@),
        Element::I32 => ("-2147483648"@, "2147483647"@),
        Element::I64 => ("-9223372036854775808"@, "9223372036854775807"@),
        Element::U8 => ("0"@, "255"@),
        Element::U16 => ("0"@, "65535"@),
        Element::U32 => ("0"@, "4294967295"@),
        Element::Bf16 => ("0xFF80"@, "0x7F80"@),
        Element::F16 => ("0xFC00"@, "0x7C00"@),
        Element::F32 => ("0xFF800000"@, "0x7F800000"@),
        Element::F8E4M3Fn => ("0xFE"@, "0x7E"@),
    };
    match f {
        Fold::Add => if e is Bool {
            "false"@
        } else if float_format(e) {
            "0.0e0"@
        } else {
            "0"@
        },
        Fold::Maximum => ends.0,
        Fold::Minimum => ends.1,
    }
}

/// A region that makes one number of two by `op`.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn folding(op: Seq<char>, e: Element) -> Seq<char> {
    let t = one_text(e);
    "({\n  ^bb0(%a: "@ + t + ", %b: "@ + t + "):\n    %c = \"stablehlo."@ + op + "\"(%a, %b) : ("@
        + t + ", "@ + t + ") -> "@ + t + "\n    \"stablehlo.return\"(%c) : ("@ + t
        + ") -> ()\n  })"@
}

/// The chips in groups that have each of `parts` parts once, in the order of the parts: chip `c`
/// has part `c * parts / chips`.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn groups_text(chips: int, parts: int) -> Seq<char> {
    let copies = chips / parts;
    let group = |copy: int|
        "["@ + numbers(Seq::new(parts as nat, |p: int| (p * copies + copy) as nat)) + "]"@;
    "replica_groups = dense<["@ + listed(Seq::new(copies as nat, group)) + "]> : tensor<"@
        + decimal(copies as nat) + "x"@ + decimal(parts as nat) + "xi64>"@
}

/// The pair of numbers that a sort's region takes for operand `i`.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn sorted_pair(i: int, e: Element) -> Seq<char> {
    let (n, t) = (decimal(i as nat), one_text(e));
    "%a"@ + n + ": "@ + t + ", %b"@ + n + ": "@ + t
}

/// **The operation of a step**, where `xs` are the types of its operands and `to` that of its first
/// result.
#[verifier::opaque]
pub open spec fn operation_text(m: Module, op: Operation, xs: Seq<Ty>, to: Ty) -> LineText {
    match op {
        Operation::Constant(n) => plain_line(
            "constant"@,
            "value = dense<"@ + constant_text(n, to.element)->0 + "> : "@ + type_text(to),
        ),
        Operation::Iota { dim } => plain_line(
            "iota"@,
            "iota_dimension = "@ + decimal(dim as nat) + " : i64"@,
        ),
        Operation::ChipIndex => plain_line("replica_id"@, ""@),
        Operation::Convert => plain_line("convert"@, ""@),
        Operation::BitcastConvert => plain_line("bitcast_convert"@, ""@),
        Operation::Unary(op) => plain_line(unary_text(op), ""@),
        Operation::Binary(op) => plain_line(binary_text(op), ""@),
        Operation::Compare(o) => plain_line(
            "compare"@,
            "comparison_direction = #stablehlo<comparison_direction "@ + order_text(o) + ">"@,
        ),
        Operation::Select => plain_line("select"@, ""@),
        Operation::Reshape => plain_line("reshape"@, ""@),
        Operation::Barrier => plain_line("optimization_barrier"@, ""@),
        Operation::Transpose { perm } => plain_line(
            "transpose"@,
            "permutation = "@ + number_array(dims_of(perm@)),
        ),
        Operation::BroadcastInDim { dims } => plain_line(
            "broadcast_in_dim"@,
            "broadcast_dimensions = "@ + number_array(dims_of(dims@)),
        ),
        Operation::Slice { from, to } => plain_line(
            "slice"@,
            "start_indices = "@ + number_array(lengths_of(from@)) + ", limit_indices = "@
                + number_array(lengths_of(to@)) + ", strides = "@ + number_array(
                Seq::new(from@.len(), |i: int| 1nat),
            ),
        ),
        Operation::Concatenate { dim } => plain_line(
            "concatenate"@,
            "dimension = "@ + decimal(dim as nat) + " : i64"@,
        ),
        Operation::DotGeneral { batch, contract } => plain_line(
            "dot_general"@,
            "dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = ["@ + numbers(
                dims_of(batch.first@),
            ) + "], rhs_batching_dimensions = ["@ + numbers(dims_of(batch.second@))
                + "], lhs_contracting_dimensions = ["@ + numbers(dims_of(contract.first@))
                + "], rhs_contracting_dimensions = ["@ + numbers(dims_of(contract.second@)) + "]>"@
                + if xs[0].element is F32 {
                ", precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"@
            } else {
                ""@
            },
        ),
        Operation::TakeRows => {
            let (rest, k) = (lengths_of(xs[0].shape.drop_first()), xs[1].shape.len());
            plain_line(
                "gather"@,
                "dimension_numbers = #stablehlo.gather<offset_dims = ["@ + numbers(
                    from_to(k, (k + rest.len()) as int),
                ) + "], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = "@
                    + decimal(k) + ">, slice_sizes = "@ + number_array(seq![1nat] + rest)
                    + ", indices_are_sorted = false"@,
            )
        },
        Operation::TakeAlong => {
            let last = (xs[0].shape.len() - 1) as nat;
            plain_line(
                "gather"@,
                "dimension_numbers = #stablehlo.gather<collapsed_slice_dims = ["@ + decimal(last)
                    + "], operand_batching_dims = ["@ + numbers(from_to(0, last as int))
                    + "], start_indices_batching_dims = ["@ + numbers(from_to(0, last as int))
                    + "], start_index_map = ["@ + decimal(last) + "], index_vector_dim = "@
                    + decimal(last + 1) + ">, slice_sizes = "@ + number_array(
                    Seq::new(last + 1, |i: int| 1nat),
                ) + ", indices_are_sorted = false"@,
            )
        },
        // Several lines and none of its own: `writes` refuses a module that has one.
        Operation::Clamp { .. }
        | Operation::IsNone
        | Operation::Luck
        | Operation::RankKey { .. }
        | Operation::Front { .. } => plain_line(""@, ""@),
        Operation::PutRows | Operation::PutRowsAllDiffer => LineText {
            name: "stablehlo.scatter"@,
            attributes: "scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = ["@
                + numbers(from_to(1, xs[0].shape.len() as int))
                + "], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = "@
                + (if op is PutRowsAllDiffer {
                "true"@
            } else {
                "false"@
            }),
            region: "({\n  ^bb0(%a: "@ + one_text(xs[0].element) + ", %b: "@ + one_text(
                xs[0].element,
            ) + "):\n    \"stablehlo.return\"(%b) : ("@ + one_text(xs[0].element)
                + ") -> ()\n  })"@,
        },
        Operation::Reduce { fold, dims } => LineText {
            name: "stablehlo.reduce"@,
            attributes: "dimensions = "@ + number_array(dims_of(dims@)),
            region: folding(fold_text(fold), xs[0].element),
        },
        Operation::SortDescending => LineText {
            name: "stablehlo.sort"@,
            attributes: "dimension = "@ + decimal((xs[0].shape.len() - 1) as nat)
                + " : i64, is_stable = true"@,
            region: "({\n  ^bb0("@ + listed(
                Seq::new(xs.len(), |i: int| sorted_pair(i, xs[i].element)),
            )
                + "):\n    %c = \"stablehlo.compare\"(%a0, %b0) <{comparison_direction = #stablehlo<comparison_direction GT>}> : ("@
                + one_text(xs[0].element) + ", "@ + one_text(xs[0].element)
                + ") -> tensor<i1>\n    \"stablehlo.return\"(%c) : (tensor<i1>) -> ()\n  })"@,
        },
        Operation::AllReduce { parts } => LineText {
            name: "stablehlo.all_reduce"@,
            attributes: groups_text(m.chips as int, parts as int),
            region: folding("add"@, xs[0].element),
        },
        Operation::AllGather(Cut { axis, parts }) => plain_line(
            "all_gather"@,
            "all_gather_dim = "@ + decimal(axis as nat) + " : i64, "@ + groups_text(
                m.chips as int,
                parts as int,
            ),
        ),
        Operation::AllToAll { from, to } => plain_line(
            "all_to_all"@,
            "concat_dimension = "@ + decimal(from.axis as nat) + " : i64, "@ + groups_text(
                m.chips as int,
                from.parts as int,
            ) + ", split_count = "@ + decimal(from.parts as nat) + " : i64, split_dimension = "@
                + decimal(to as nat) + " : i64"@,
        ),
        Operation::Call { call } => LineText {
            name: "func.call"@,
            attributes: "callee = @"@ + m.calls@[call as int].name@,
            region: ""@,
        },
    }
}

/// **The line of step `at`**; in front of a reduction's the line of the number that it starts from.
#[verifier::opaque]
pub open spec fn step_text(m: Module, at: int) -> Seq<char> {
    let (s, before, n) = (m.steps@[at], m.steps@.take(at), decimal(at as nat));
    let xs = picked(types_made(specs(m.inputs@), before), s.operands@);
    let given = picked(names_made(m.inputs@.len(), before), s.operands@);
    let to = specs(s.results@);
    let line = operation_text(m, s.op, xs, to[0]);
    let start = match s.op {
        Operation::Reduce { fold, dims: _ } => Some((fold, one_text(xs[0].element))),
        _ => None,
    };
    let (first, reads, takes) = match start {
        Some((fold, t)) => (
            "  %i"@ + n + " = \"stablehlo.constant\"() <{value = dense<"@ + neutral_text(
                fold,
                xs[0].element,
            ) + "> : "@ + t + "}> : () -> "@ + t + "\n"@,
            given.push("%i"@ + n),
            xs.map_values(|t: Ty| type_text(t)).push(t),
        ),
        None => (""@, given, xs.map_values(|t: Ty| type_text(t))),
    };
    first + "  %v"@ + n + (if to.len() == 1 {
        ""@
    } else {
        ":"@ + decimal(to.len())
    }) + " = \""@ + line.name + "\"("@ + listed(reads) + ")"@ + (if line.attributes.len() == 0 {
        ""@
    } else {
        " <{"@ + line.attributes + "}>"@
    }) + (if line.region.len() == 0 {
        ""@
    } else {
        " "@ + line.region
    }) + " : ("@ + listed(takes) + ") -> "@ + (if to.len() == 1 {
        type_text(to[0])
    } else {
        "("@ + types_text(to) + ")"@
    }) + "\n"@
}

/// The lines of the first `n` steps.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn steps_text(m: Module, n: int) -> Seq<char>
    decreases n,
{
    if n <= 0 {
        ""@
    } else {
        steps_text(m, n - 1) + step_text(m, n - 1)
    }
}

// ---------------------------------------------------------------- The module
/// The first result from `o` on that is written over argument `i`.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn first_over(in_place: Seq<Option<usize>>, i: usize, o: nat) -> Option<nat>
    decreases in_place.len() - o,
{
    if o >= in_place.len() {
        None
    } else if in_place[o as int] == Some(i) {
        Some(o)
    } else {
        first_over(in_place, i, (o + 1) as nat)
    }
}

/// Argument `i` of `@main`. One that a result is written over says which, the first one.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn argument_text(m: Module, i: int) -> Seq<char> {
    "%arg"@ + decimal(i as nat) + ": "@ + type_text(m.inputs@[i].spec()) + match first_over(
        m.in_place@,
        i as usize,
        0,
    ) {
        Some(o) => " {tf.aliasing_output = "@ + decimal(o) + " : i32}"@,
        None => ""@,
    }
}

/// The bodies of the first `n` kernels, a new line behind each.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn kernels_text(m: Module, n: int) -> Seq<char>
    decreases n,
{
    if n <= 0 {
        ""@
    } else {
        kernels_text(m, n - 1) + m.calls@[n - 1].text@ + "\n"@
    }
}

/// The characters behind the head.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn body_text(m: Module) -> Seq<char> {
    let types = picked(types_made(specs(m.inputs@), m.steps@), m.outputs@);
    let names = picked(names_made(m.inputs@.len(), m.steps@), m.outputs@);
    "module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = "@ + decimal(
        m.chips as nat,
    ) + " : i32} {\nfunc.func public @main("@ + listed(
        Seq::new(m.inputs@.len(), |i: int| argument_text(m, i)),
    ) + ") -> ("@ + types_text(types) + ") {\n"@ + steps_text(m, m.steps@.len() as int)
        + "  \"func.return\"("@ + listed(names) + ") : ("@ + types_text(types) + ") -> ()\n}\n"@
        + kernels_text(m, m.calls@.len() as int) + "}\n"@
}

// verus-lint: allow(bytes): a text is bytes, as its digest takes them
/// **The text of a module**: its head, and the characters behind it.
#[verifier::opaque]
pub open spec fn text_of(m: Module) -> Seq<u8> {
    head(said_by(m.own_data()), encode_utf8(body_text(m)))
}

/// **An operation that only moves elements gives elements of its operands' type**, and one that
/// reads bits anew some of the same width, a truth value from truth values alone. `xs` are the
/// types of what it reads, `to` those of what it gives.
#[verifier::opaque]
pub open spec fn keeps_elements(op: Operation, xs: Seq<Ty>, to: Seq<Ty>) -> bool {
    match op {
        Operation::BitcastConvert => width(xs[0].element) == width(to[0].element) && (
        to[0].element is Bool ==> xs[0].element is Bool),
        Operation::Select => xs[1].element == to[0].element && xs[2].element == to[0].element,
        Operation::PutRows | Operation::PutRowsAllDiffer => xs[0].element == to[0].element
            && xs[2].element == to[0].element,
        Operation::Reshape
        | Operation::Barrier
        | Operation::Transpose { .. }
        | Operation::BroadcastInDim { .. }
        | Operation::Slice { .. }
        | Operation::TakeRows
        | Operation::TakeAlong
        | Operation::Reduce { .. }
        | Operation::AllReduce { .. }
        | Operation::AllGather(_)
        | Operation::AllToAll { .. } => xs[0].element == to[0].element,
        Operation::Concatenate { .. } => forall|i: int|
            0 <= i < xs.len() ==> (#[trigger] xs[i]).element == to[0].element,
        Operation::SortDescending => forall|i: int|
            0 <= i < xs.len() ==> (#[trigger] xs[i]).element == to[i].element,
        Operation::Constant(_)
        | Operation::Iota { .. }
        | Operation::ChipIndex
        | Operation::Convert
        | Operation::Unary(_)
        | Operation::Binary(_)
        | Operation::Compare(_)
        | Operation::DotGeneral { .. }
        | Operation::Clamp { .. }
        | Operation::IsNone
        | Operation::Luck
        | Operation::RankKey { .. }
        | Operation::Front { .. }
        | Operation::Call { .. } => true,
    }
}

// ---------------------------------------------------------------- Which modules have a text
/// The step can be written: it reads values that there are, as many as its form names, and it has a
/// result; its constant has characters, its parts fill the mesh, and its kernel is one of the
/// module's.
#[verifier::opaque]
pub open spec fn step_writes(m: Module, at: int) -> bool {
    let (s, made) = (m.steps@[at], types_made(specs(m.inputs@), m.steps@.take(at)));
    let xs = picked(made, s.operands@);
    let parts_fill = |parts: u64| parts > 0 && m.chips as int % parts as int == 0;
    &&& forall|j: int| 0 <= j < s.operands@.len() ==> (#[trigger] s.operands@[j]).0 < made.len()
    &&& s.op is Call || s.op is SortDescending || s.results@.len() == 1
    &&& keeps_elements(s.op, xs, specs(s.results@))
    &&& match s.op {
        Operation::Constant(n) => xs.len() == 0 && constant_text(
            n,
            s.results@[0].spec().element,
        ) is Some,
        Operation::DotGeneral { .. } => xs.len() == 2,
        Operation::TakeRows => xs.len() == 2 && xs[0].shape.len() > 0,
        Operation::TakeAlong => xs.len() == 2 && xs[0].shape.len() > 0,
        Operation::PutRows | Operation::PutRowsAllDiffer => xs.len() == 3 && xs[0].shape.len() > 0,
        Operation::Reduce { .. } => xs.len() == 1,
        Operation::SortDescending => xs.len() > 0 && xs[0].shape.len() > 0 && s.results@.len()
            == xs.len(),
        Operation::AllReduce { parts } => xs.len() == 1 && parts_fill(parts),
        Operation::AllGather(cut) => xs.len() == 1 && parts_fill(cut.parts),
        Operation::AllToAll { from, .. } => xs.len() == 1 && parts_fill(from.parts),
        Operation::Call { call } => call < m.calls@.len() && xs == specs(
            m.calls@[call as int].inputs@,
        ) && specs(s.results@) == specs(m.calls@[call as int].outputs@),
        Operation::Clamp { .. }
        | Operation::IsNone
        | Operation::Luck
        | Operation::RankKey { .. }
        | Operation::Front { .. } => false,
        Operation::Iota { .. } | Operation::ChipIndex => xs.len() == 0,
        Operation::Convert
        | Operation::BitcastConvert
        | Operation::Unary(_)
        | Operation::Reshape
        | Operation::Barrier
        | Operation::Transpose { .. }
        | Operation::BroadcastInDim { .. }
        | Operation::Slice { .. } => xs.len() == 1,
        Operation::Binary(_) | Operation::Compare(_) => xs.len() == 2,
        Operation::Select => xs.len() == 3,
        Operation::Concatenate { .. } => xs.len() > 0,
    }
}

/// A character that a kernel's name may have.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn in_name(c: char) -> bool {
    'a' <= c <= 'z' || 'A' <= c <= 'Z' || '0' <= c <= '9' || c == '_'
}

/// **The module can be written**: each step, each output is a value that there is, and each
/// kernel's name is a word. Checked code asks it of the module before it prints.
#[verifier::opaque]
pub open spec fn writes(m: Module) -> bool {
    &&& m.chips <= u32::MAX
    &&& forall|at: int| 0 <= at < m.steps@.len() ==> #[trigger] step_writes(m, at)
    &&& forall|o: int|
        0 <= o < m.outputs@.len() ==> (#[trigger] m.outputs@[o]).0 < types_made(
            specs(m.inputs@),
            m.steps@,
        ).len()
    &&& forall|k: int, j: int|
        #![trigger m.calls@[k].name@[j]]
        0 <= k < m.calls@.len() && 0 <= j < m.calls@[k].name@.len() ==> in_name(
            m.calls@[k].name@[j],
        )
}

/// **One name, one kernel**: a name that both modules call is that of one kernel, by its role and
/// the digest of its body. It is so of all kernels of one list whose names differ.
#[verifier::opaque]
pub open spec fn one_kernel_a_name(m: Module, m2: Module) -> bool {
    forall|k: int, j: int|
        0 <= k < m.calls@.len() && 0 <= j < m2.calls@.len() && (#[trigger] m.calls@[k]).name@ == (
        #[trigger] m2.calls@[j]).name@ ==> m.calls@[k].kernel() == m2.calls@[j].kernel()
}

// ---------------------------------------------------------------- The statement
/// **What two modules with one text have in common: they are one program**, in both readings, that
/// of exact numbers and that which says nothing of floats.
#[verifier::opaque]
pub open spec fn one_meaning(m: Module, m2: Module) -> bool {
    let (p, p2) = (m.program(), m2.program());
    &&& p.chips == p2.chips && p.takes == p2.takes && p.gives == p2.gives
    &&& p.outputs.len() == p2.outputs.len()
    &&& forall|o: int, w: RunStart|
        0 <= o < p.outputs.len() ==> #[trigger] p.outputs[o](w) == p2.outputs[o](w)
}

/// **A text says one module**: two modules that can be written, whose kernels have their names from
/// one list, and that have one text, are one program. To be proved, as is that the printer writes
/// `text_of`.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn says_one_module(m: Module, m2: Module) -> bool {
    writes(m) && writes(m2) && one_kernel_a_name(m, m2) && text_of(m) == text_of(m2)
        ==> one_meaning(m, m2)
}

} // verus!
