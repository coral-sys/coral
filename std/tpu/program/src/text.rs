//! Byte serialization for a list of StableHLO program lines.
//!
//! This module defines Coral's serialization rule: which exact bytes a list of
//! lines is written as. The running printer is proved to follow this rule and
//! write just those bytes.
//!
//! That a compiler reads these bytes as the model does is a condition of the
//! model, not a claim that any compiler does so.
//!
//! A form is the text itself, with `$` where something is put in. What is put in stands beside it,
//! in order, each `push` one more. What is in no field of a line is fixed in its form: the steps of
//! a slice, `indices_are_sorted`, a sort's order, the chips of an exchange (all of them). A text
//! has one program.
//!
//! The bodies of these definitions are not visible outside. What a proof may use of a printed text
//! are the lemmas at the end.
#[cfg(verus_keep_ghost)]
use crate::lines::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::Element;
#[cfg(verus_keep_ghost)]
use crate::number::{is_float, ten_to};
#[cfg(verus_keep_ghost)]
use crate::value::{operands, reads_back};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::string::StringSliceAdditionalSpecFns;

pub mod print;

verus! {

// ---------------------------------------------------------------- Forms
/// The bytes of a string.
#[verifier::opaque]
spec fn b(word: &str) -> Seq<u8> {
    word.spec_bytes()
}

/// One piece of a text, which goes into a form or stands between commas.
pub ghost struct TextPart {
    /// Its bytes.
    pub bytes: Seq<u8>,
}

spec fn piece(bytes: Seq<u8>) -> TextPart {
    TextPart { bytes }
}

/// A form with its holes filled, the first `$` (36) by the first of `holes`, and so on.
spec fn filled(form: Seq<u8>, holes: Seq<TextPart>) -> Seq<u8>
    decreases form.len(),
{
    if form.len() == 0 {
        seq![]
    } else if form[0] != 36 {
        seq![form[0]] + filled(form.skip(1), holes)
    } else if holes.len() == 0 {
        filled(form.skip(1), holes)
    } else {
        holes[0].bytes + filled(form.skip(1), holes.skip(1))
    }
}

spec fn form(word: &str, holes: Seq<TextPart>) -> Seq<u8> {
    filled(b(word), holes)
}

/// The parts with a comma between them.
spec fn commas(parts: Seq<TextPart>) -> Seq<u8>
    decreases parts.len(),
{
    if parts.len() == 0 {
        seq![]
    } else if parts.len() == 1 {
        parts[0].bytes
    } else {
        commas(parts.drop_last()) + b(", ") + parts.last().bytes
    }
}

/// A number in decimal digits, the highest first.
spec fn number(n: nat) -> Seq<u8>
    decreases n,
{
    (if n < 10 {
        seq![]
    } else {
        number(n / 10)
    }).push((48 + n % 10) as u8)
}

/// The last `places` decimal digits of a number, zeros in front among them.
spec fn digits(n: nat, places: nat) -> Seq<u8>
    decreases places,
{
    if places == 0 {
        seq![]
    } else {
        digits(n / 10, (places - 1) as nat).push((48 + n % 10) as u8)
    }
}

spec fn each_number(all: Seq<u64>) -> Seq<TextPart> {
    Seq::new(all.len(), |i: int| piece(number(all[i] as nat)))
}

spec fn numbers(all: Seq<u64>) -> Seq<u8> {
    commas(each_number(all))
}

/// An empty one has no colon.
spec fn array(all: Seq<u64>) -> Seq<u8> {
    if all.len() == 0 {
        b("array<i64>")
    } else {
        form("array<i64: $>", seq![piece(numbers(all))])
    }
}

// ---------------------------------------------------------------- Types and names
spec fn element(e: Element) -> Seq<u8> {
    match e {
        Element::Bool => b("i1"),
        Element::I8 => b("i8"),
        Element::I32 => b("i32"),
        Element::I64 => b("i64"),
        Element::U8 => b("ui8"),
        Element::U16 => b("ui16"),
        Element::U32 => b("ui32"),
        Element::F8E4M3Fn => b("f8E4M3FN"),
        Element::Bf16 => b("bf16"),
        Element::F16 => b("f16"),
        Element::F32 => b("f32"),
    }
}

/// `2x3x`.
spec fn lengths(shape: Seq<u64>) -> Seq<u8>
    decreases shape.len(),
{
    if shape.len() == 0 {
        seq![]
    } else {
        lengths(shape.drop_last()) + number(shape.last() as nat) + b("x")
    }
}

/// `tensor<2x3xf32>`, and of one number `tensor<f32>`.
spec fn kind(e: Element, shape: Seq<u64>) -> Seq<u8> {
    form("tensor<$$>", seq![piece(lengths(shape))].push(piece(element(e))))
}

spec fn shape_of(t: ProgramText, v: int) -> Seq<u64> {
    t.values@[v].shape@
}

spec fn element_of(t: ProgramText, v: int) -> Element {
    t.values@[v].element
}

spec fn each_kind(t: ProgramText, all: Seq<usize>) -> Seq<TextPart> {
    Seq::new(
        all.len(),
        |i: int| piece(kind(element_of(t, all[i] as int), shape_of(t, all[i] as int))),
    )
}

spec fn kinds(t: ProgramText, all: Seq<usize>) -> Seq<u8> {
    commas(each_kind(t, all))
}

/// How many results the line has.
spec fn results(line: Line) -> nat {
    match line {
        Line::Sort { xs } => xs@.len(),
        Line::Call { results, .. } => results as nat,
        _ => 1,
    }
}

/// How many lines stand before value `v`, behind the arguments. By this number it is called.
spec fn lines_before(t: ProgramText, v: int) -> nat
    decreases v,
{
    if v <= t.into@.len() {
        0
    } else if t.values@[v - 1].line is Part {
        lines_before(t, v - 1)
    } else {
        lines_before(t, v - 1) + 1
    }
}

/// `%arg3`, `%v7`, and of a line with several results `%v7#0`, `%v7#1`.
spec fn name(t: ProgramText, v: int) -> Seq<u8> {
    match t.values@[v].line {
        Line::Argument(n) => form("%arg$", seq![piece(number(n as nat))]),
        Line::Part { of, which } => form(
            "%v$#$",
            seq![piece(number(lines_before(t, of as int)))].push(piece(number(which as nat))),
        ),
        line => if results(line) == 1 {
            form("%v$", seq![piece(number(lines_before(t, v)))])
        } else {
            form("%v$#0", seq![piece(number(lines_before(t, v)))])
        },
    }
}

spec fn each_name(t: ProgramText, all: Seq<usize>) -> Seq<TextPart> {
    Seq::new(all.len(), |i: int| piece(name(t, all[i] as int)))
}

spec fn names(t: ProgramText, all: Seq<usize>) -> Seq<u8> {
    commas(each_name(t, all))
}

// ---------------------------------------------------------------- Constants
spec fn sign(minus: bool) -> Seq<u8> {
    if minus {
        b("-")
    } else {
        b("")
    }
}

spec fn truth(yes: bool) -> Seq<u8> {
    if yes {
        b("true")
    } else {
        b("false")
    }
}

/// An infinity by its bits. The other types have none.
spec fn infinity(e: Element, minus: bool) -> Option<Seq<u8>> {
    match (e, minus) {
        (Element::Bf16, true) => Some(b("0xFF80")),
        (Element::Bf16, false) => Some(b("0x7F80")),
        (Element::F16, true) => Some(b("0xFC00")),
        (Element::F16, false) => Some(b("0x7C00")),
        (Element::F32, true) => Some(b("0xFF800000")),
        (Element::F32, false) => Some(b("0x7F800000")),
        _ => None,
    }
}

spec fn constant(n: Number, e: Element) -> Seq<u8> {
    match n {
        Number::Truth(yes) => truth(yes),
        Number::Whole { minus, size } => form(
            "$$",
            seq![piece(sign(minus))].push(piece(number(size as nat))),
        ),
        Number::Decimal { minus, whole, part, places, low, power } => form(
            "$$.$e$$",
            seq![piece(sign(minus))].push(piece(number(whole as nat))).push(
                piece(digits(part as nat, places as nat)),
            ).push(piece(sign(low))).push(piece(number(power as nat))),
        ),
        Number::Infinity { minus } => infinity(e, minus)->0,
        Number::TwiceRootOfTwoOverPi => b("1.595769121605731e0"),
    }
}

/// The decimal that is written as `TwiceRootOfTwoOverPi` is, with 16 digits. The two are different
/// numbers.
spec fn has_named_digits(n: Number) -> bool {
    n == (Number::Decimal {
        minus: false,
        whole: 1,
        part: 595_769_121_605_731,
        places: 15,
        low: false,
        power: 0,
    })
}

/// The type has such a number, the digits are all there, and they are not those that stand for the
/// number with a name.
spec fn constant_fits(n: Number, e: Element) -> bool {
    match n {
        Number::Truth(_) => e is Bool,
        Number::Whole { .. } => !is_float(e) && !(e is Bool),
        Number::Decimal { part, places, .. } => is_float(e) && places > 0 && (part as real)
            < ten_to(places as nat) && !has_named_digits(n),
        Number::Infinity { minus } => infinity(e, minus) is Some,
        Number::TwiceRootOfTwoOverPi => is_float(e),
    }
}

// ---------------------------------------------------------------- Words of an operation
spec fn order(by: Comparison) -> Seq<u8> {
    match by {
        Comparison::Eq => b("EQ"),
        Comparison::Ne => b("NE"),
        Comparison::Lt => b("LT"),
        Comparison::Le => b("LE"),
        Comparison::Gt => b("GT"),
        Comparison::Ge => b("GE"),
    }
}

spec fn fold(by: Reduction) -> Seq<u8> {
    match by {
        Reduction::Add => b("add"),
        Reduction::Maximum => b("maximum"),
        Reduction::Minimum => b("minimum"),
    }
}

/// The number that a fold starts from: 0, the least of the type, or the largest. It is the
/// meaning's own (`lemma_start`).
spec fn start(by: Reduction, e: Element) -> Option<Number> {
    let whole = |minus: bool, size: u64| Some(Number::Whole { minus, size });
    match (by, e) {
        (Reduction::Add, Element::I32)
        | (Reduction::Add, Element::I64)
        | (Reduction::Add, Element::U32) => whole(false, 0),
        (Reduction::Add, _) => if is_float(e) {
            Some(
                Number::Decimal {
                    minus: false,
                    whole: 0,
                    part: 0,
                    places: 1,
                    low: false,
                    power: 0,
                },
            )
        } else {
            None
        },
        (Reduction::Maximum, Element::Bool) => Some(Number::Truth(false)),
        (Reduction::Minimum, Element::Bool) => Some(Number::Truth(true)),
        (Reduction::Maximum, Element::I32) => whole(true, 0x8000_0000),
        (Reduction::Minimum, Element::I32) => whole(false, 0x7FFF_FFFF),
        (Reduction::Maximum, Element::I64) => whole(true, 0x8000_0000_0000_0000),
        (Reduction::Minimum, Element::I64) => whole(false, 0x7FFF_FFFF_FFFF_FFFF),
        (Reduction::Maximum, Element::U32) => whole(false, 0),
        (Reduction::Minimum, Element::U32) => whole(false, 0xFFFF_FFFF),
        (Reduction::Maximum, _) => if infinity(e, true) is Some {
            Some(Number::Infinity { minus: true })
        } else {
            None
        },
        (Reduction::Minimum, _) => if infinity(e, false) is Some {
            Some(Number::Infinity { minus: false })
        } else {
            None
        },
    }
}

/// The name of the line's operation.
spec fn operation(line: Line) -> Seq<u8> {
    match line {
        Line::Argument(_) | Line::Part { .. } => b(""),
        Line::Constant(_) => b("stablehlo.constant"),
        Line::Iota { .. } => b("stablehlo.iota"),
        Line::ChipIndex => b("stablehlo.replica_id"),
        Line::Convert(_) => b("stablehlo.convert"),
        Line::BitcastConvert(_) => b("stablehlo.bitcast_convert"),
        Line::IsFinite(_) => b("stablehlo.is_finite"),
        Line::Unary(UnaryOp::Negate, _) => b("stablehlo.negate"),
        Line::Unary(UnaryOp::Exponential, _) => b("stablehlo.exponential"),
        Line::Unary(UnaryOp::Log, _) => b("stablehlo.log"),
        Line::Unary(UnaryOp::LogPlusOne, _) => b("stablehlo.log_plus_one"),
        Line::Unary(UnaryOp::Sqrt, _) => b("stablehlo.sqrt"),
        Line::Unary(UnaryOp::Rsqrt, _) => b("stablehlo.rsqrt"),
        Line::Unary(UnaryOp::Cosine, _) => b("stablehlo.cosine"),
        Line::Unary(UnaryOp::Sine, _) => b("stablehlo.sine"),
        Line::Unary(UnaryOp::Not, _) => b("stablehlo.not"),
        Line::Binary(BinaryOp::Add, _, _) => b("stablehlo.add"),
        Line::Binary(BinaryOp::Subtract, _, _) => b("stablehlo.subtract"),
        Line::Binary(BinaryOp::Multiply, _, _) => b("stablehlo.multiply"),
        Line::Binary(BinaryOp::Divide, _, _) => b("stablehlo.divide"),
        Line::Binary(BinaryOp::Maximum, _, _) => b("stablehlo.maximum"),
        Line::Binary(BinaryOp::Minimum, _, _) => b("stablehlo.minimum"),
        Line::Binary(BinaryOp::And, _, _) => b("stablehlo.and"),
        Line::Binary(BinaryOp::Or, _, _) => b("stablehlo.or"),
        Line::Binary(BinaryOp::Xor, _, _) => b("stablehlo.xor"),
        Line::Binary(BinaryOp::ShiftRightLogical, _, _) => b("stablehlo.shift_right_logical"),
        Line::Compare(_, _, _) => b("stablehlo.compare"),
        Line::Select(_, _, _) => b("stablehlo.select"),
        Line::Reshape(_) => b("stablehlo.reshape"),
        Line::Barrier(_) => b("stablehlo.optimization_barrier"),
        Line::Transpose { .. } => b("stablehlo.transpose"),
        Line::Broadcast { .. } => b("stablehlo.broadcast_in_dim"),
        Line::Slice { .. } => b("stablehlo.slice"),
        Line::Concatenate { .. } => b("stablehlo.concatenate"),
        Line::Dot { .. } => b("stablehlo.dot_general"),
        Line::TakeRows { .. } | Line::TakeAlong { .. } => b("stablehlo.gather"),
        Line::PutRows { .. } => b("stablehlo.scatter"),
        Line::Reduce { .. } => b("stablehlo.reduce"),
        Line::Sort { .. } => b("stablehlo.sort"),
        Line::AllReduce(_) => b("stablehlo.all_reduce"),
        Line::AllGather { .. } => b("stablehlo.all_gather"),
        Line::AllToAll { .. } => b("stablehlo.all_to_all"),
        Line::Call { .. } => b("func.call"),
    }
}

// ---------------------------------------------------------------- Attributes and bodies
/// `n` numbers from `from` on.
spec fn run(from: nat, n: nat) -> Seq<u64> {
    Seq::new(n, |i: int| (from + i) as u64)
}

spec fn ones(n: nat) -> Seq<u64> {
    Seq::new(n, |d: int| 1u64)
}

/// Where a slice ends: as far behind its start as the result is long.
spec fn ends(starts: Seq<u64>, shape: Seq<u64>) -> Seq<u64> {
    Seq::new(starts.len(), |d: int| (starts[d] + shape[d]) as u64)
}

/// All chips, as one group.
spec fn all_chips(chips: nat) -> Seq<u8> {
    form(
        "replica_groups = dense<[[$]]> : tensor<1x$xi64>",
        seq![piece(numbers(run(0, chips)))].push(piece(number(chips))),
    )
}

/// The body that makes one number of two.
spec fn folding(by: Seq<u8>, e: Element) -> Seq<u8> {
    let one = kind(e, seq![]);
    form(
        " ({\n  ^bb0(%a: $, %b: $):\n    %c = \"stablehlo.$\"(%a, %b) : ($, $) -> $\n    \"stablehlo.return\"(%c) : ($) -> ()\n  })",
        seq![piece(one)].push(piece(one)).push(piece(by)).push(piece(one)).push(piece(one)).push(
            piece(one),
        ).push(piece(one)),
    )
}

/// Of each operand of a sort the two numbers that are compared.
spec fn each_pair(t: ProgramText, xs: Seq<usize>) -> Seq<TextPart> {
    Seq::new(
        xs.len(),
        |i: int|
            piece(
                form(
                    "%a$: $, %b$: $",
                    seq![piece(number(i as nat))].push(
                        piece(kind(element_of(t, xs[i] as int), seq![])),
                    ).push(piece(number(i as nat))).push(
                        piece(kind(element_of(t, xs[i] as int), seq![])),
                    ),
                ),
            ),
    )
}

/// What stands between the operands of the line at `v` and its types.
spec fn inside(t: ProgramText, v: int) -> Seq<u8> {
    match t.values@[v].line {
        Line::Constant(n) => form(
            " <{value = dense<$> : $}>",
            seq![piece(constant(n, element_of(t, v)))].push(
                piece(kind(element_of(t, v), shape_of(t, v))),
            ),
        ),
        Line::Iota { dim } => form(
            " <{iota_dimension = $ : i64}>",
            seq![piece(number(dim as nat))],
        ),
        Line::Compare(by, _, _) => form(
            " <{comparison_direction = #stablehlo<comparison_direction $>}>",
            seq![piece(order(by))],
        ),
        Line::Transpose { from, .. } => form(" <{permutation = $}>", seq![piece(array(from@))]),
        Line::Broadcast { to, .. } => form(
            " <{broadcast_dimensions = $}>",
            seq![piece(array(to@))],
        ),
        Line::Slice { starts, .. } => form(
            " <{start_indices = $, limit_indices = $, strides = $}>",
            seq![piece(array(starts@))].push(piece(array(ends(starts@, shape_of(t, v))))).push(
                piece(array(ones(starts@.len()))),
            ),
        ),
        Line::Concatenate { dim, .. } => form(
            " <{dimension = $ : i64}>",
            seq![piece(number(dim as nat))],
        ),
        Line::Dot { x, batch_x, batch_y, sum_x, sum_y, .. } => form(
            " <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [$], rhs_batching_dimensions = [$], lhs_contracting_dimensions = [$], rhs_contracting_dimensions = [$]>$}>",
            seq![piece(numbers(batch_x@))].push(piece(numbers(batch_y@))).push(
                piece(numbers(sum_x@)),
            ).push(piece(numbers(sum_y@))).push(
                piece(
                    if element_of(t, x as int) is F32 {
                        b(
                            ", precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]",
                        )
                    } else {
                        b("")
                    },
                ),
            ),
        ),
        // The last dimension of `at` has a place in the first `k` dimensions of `x`.
        Line::TakeRows { x, at } => {
            let (k, all) = (shape_of(t, at as int).last() as nat, shape_of(t, x as int));
            let front = (shape_of(t, at as int).len() - 1) as nat;
            form(
                " <{dimension_numbers = #stablehlo.gather<offset_dims = [$], collapsed_slice_dims = [$], start_index_map = [$], index_vector_dim = $>, slice_sizes = $, indices_are_sorted = false}>",
                seq![piece(numbers(run(front, (all.len() - k) as nat)))].push(
                    piece(numbers(run(0, k))),
                ).push(piece(numbers(run(0, k)))).push(piece(number(front))).push(
                    piece(array(ones(k) + all.skip(k as int))),
                ),
            )
        },
        Line::TakeAlong { x, .. } => {
            let last = (shape_of(t, x as int).len() - 1) as nat;
            form(
                " <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [$], operand_batching_dims = [$], start_indices_batching_dims = [$], start_index_map = [$], index_vector_dim = $>, slice_sizes = $, indices_are_sorted = false}>",
                seq![piece(number(last))].push(piece(numbers(run(0, last)))).push(
                    piece(numbers(run(0, last))),
                ).push(piece(number(last))).push(piece(number(last + 1))).push(
                    piece(array(ones(last + 1))),
                ),
            )
        },
        Line::PutRows { x, at, differ, .. } => {
            let (k, axes) = (shape_of(t, at as int).last() as nat, shape_of(t, x as int).len());
            let one = kind(element_of(t, x as int), seq![]);
            form(
                " <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [$], inserted_window_dims = [$], scatter_dims_to_operand_dims = [$], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = $}> ({\n  ^bb0(%a: $, %b: $):\n    \"stablehlo.return\"(%b) : ($) -> ()\n  })",
                seq![piece(numbers(run(1, (axes - k) as nat)))].push(
                    piece(numbers(run(0, k))),
                ).push(piece(numbers(run(0, k)))).push(piece(truth(differ))).push(piece(one)).push(
                    piece(one),
                ).push(piece(one)),
            )
        },
        // Floats in total order: with a number that is none the other order is no order.
        Line::Sort { xs } => {
            let e = element_of(t, xs@[0] as int);
            form(
                " <{dimension = $ : i64, is_stable = true}> ({\n  ^bb0($):\n    %c = \"stablehlo.compare\"(%a0, %b0) <{$comparison_direction = #stablehlo<comparison_direction GT>}> : ($, $) -> tensor<i1>\n    \"stablehlo.return\"(%c) : (tensor<i1>) -> ()\n  })",
                seq![piece(number((shape_of(t, xs@[0] as int).len() - 1) as nat))].push(
                    piece(commas(each_pair(t, xs@))),
                ).push(
                    piece(
                        if is_float(e) {
                            b("compare_type = #stablehlo<comparison_type TOTALORDER>, ")
                        } else {
                            b("")
                        },
                    ),
                ).push(piece(kind(e, seq![]))).push(piece(kind(e, seq![]))),
            )
        },
        Line::AllReduce(x) => form(
            " <{$}>$",
            seq![piece(all_chips(t.chips as nat))].push(
                piece(folding(b("add"), element_of(t, x as int))),
            ),
        ),
        Line::AllGather { dim, .. } => form(
            " <{all_gather_dim = $ : i64, $}>",
            seq![piece(number(dim as nat))].push(piece(all_chips(t.chips as nat))),
        ),
        Line::AllToAll { concat, split, .. } => form(
            " <{concat_dimension = $ : i64, $, split_count = $ : i64, split_dimension = $ : i64}>",
            seq![piece(number(concat as nat))].push(piece(all_chips(t.chips as nat))).push(
                piece(number(t.chips as nat)),
            ).push(piece(number(split as nat))),
        ),
        Line::Call { kernel, .. } => form(
            " <{callee = @$}>",
            seq![piece(t.kernels@[kernel as int].name@)],
        ),
        _ => b(""),
    }
}

// ---------------------------------------------------------------- A line
/// The values that the line at `v` gives.
spec fn given_by(t: ProgramText, v: int) -> Seq<usize> {
    Seq::new(results(t.values@[v].line), |k: int| (v + k) as usize)
}

/// The line at value `v`. An argument stands in the program's head, a further result at its line.
/// In front of a reduction stands its start, called by the same number.
spec fn line(t: ProgramText, v: int) -> Seq<u8> {
    let own = t.values@[v].line;
    let (n, xs, many) = (number(lines_before(t, v)), operands(own), results(own));
    match own {
        Line::Argument(_) | Line::Part { .. } => b(""),
        Line::Reduce { x, by, dims } => {
            let (e, one) = (element_of(t, x as int), kind(element_of(t, x as int), seq![]));
            form(
                "  %i$ = \"stablehlo.constant\"() <{value = dense<$> : $}> : () -> $\n  %v$ = \"stablehlo.reduce\"($, %i$) <{dimensions = $}>$ : ($, $) -> $\n",
                seq![piece(n)].push(piece(constant(start(by, e)->0, e))).push(piece(one)).push(
                    piece(one),
                ).push(piece(n)).push(piece(names(t, xs))).push(piece(n)).push(
                    piece(array(dims@)),
                ).push(piece(folding(fold(by), e))).push(piece(kinds(t, xs))).push(piece(one)).push(
                    piece(kinds(t, given_by(t, v))),
                ),
            )
        },
        _ => if many == 1 {
            form(
                "  %v$ = \"$\"($)$ : ($) -> $\n",
                seq![piece(n)].push(piece(operation(own))).push(piece(names(t, xs))).push(
                    piece(inside(t, v)),
                ).push(piece(kinds(t, xs))).push(piece(kinds(t, given_by(t, v)))),
            )
        } else {
            form(
                "  %v$:$ = \"$\"($)$ : ($) -> ($)\n",
                seq![piece(n)].push(piece(number(many))).push(piece(operation(own))).push(
                    piece(names(t, xs)),
                ).push(piece(inside(t, v))).push(piece(kinds(t, xs))).push(
                    piece(kinds(t, given_by(t, v))),
                ),
            )
        },
    }
}

/// The lines of the first `n` values.
spec fn lines(t: ProgramText, n: nat) -> Seq<u8>
    decreases n,
{
    if n == 0 {
        seq![]
    } else {
        lines(t, (n - 1) as nat) + line(t, n - 1)
    }
}

// ---------------------------------------------------------------- The whole
/// Each argument with its type, and with the result that goes into its memory.
spec fn each_argument(t: ProgramText) -> Seq<TextPart> {
    Seq::new(
        t.into@.len(),
        |n: int|
            piece(
                match t.into@[n] {
                    Some(result) => form(
                        "%arg$: $ {tf.aliasing_output = $ : i32}",
                        seq![piece(number(n as nat))].push(
                            piece(kind(element_of(t, n), shape_of(t, n))),
                        ).push(piece(number(result as nat))),
                    ),
                    None => form(
                        "%arg$: $",
                        seq![piece(number(n as nat))].push(
                            piece(kind(element_of(t, n), shape_of(t, n))),
                        ),
                    ),
                },
            ),
    )
}

/// The external kernels, each as its own text.
spec fn kernels(all: Seq<ExternalKernel>) -> Seq<u8>
    decreases all.len(),
{
    if all.len() == 0 {
        seq![]
    } else {
        kernels(all.drop_last()) + all.last().text@ + b("\n")
    }
}

/// **The bytes of a text**: one module with one program, and the kernels that it calls.
pub closed spec fn bytes_of(t: ProgramText) -> Seq<u8> {
    form(
        "module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = $ : i32} {\nfunc.func public @main($) -> ($) {\n$  \"func.return\"($) : ($) -> ()\n}\n$}\n",
        seq![piece(number(t.chips as nat))].push(piece(commas(each_argument(t)))).push(
            piece(kinds(t, t.results@)),
        ).push(piece(lines(t, t.values@.len()))).push(piece(names(t, t.results@))).push(
            piece(kinds(t, t.results@)),
        ).push(piece(kernels(t.kernels@))),
    )
}

// ---------------------------------------------------------------- Well made
/// What the list has to be at value `v`, so that its bytes say what it says.
spec fn value_fits(t: ProgramText, v: int) -> bool {
    let own = t.values@[v];
    &&& (own.line is Argument <==> v < t.into@.len())
    &&& forall|k: int| 0 <= k < operands(own.line).len() ==> (#[trigger] operands(own.line)[k]) < v
    &&& 1 <= results(own.line) && v + results(own.line) <= t.values@.len()
    &&& match own.line {
        Line::Argument(n) => n == v,
        Line::Part { of, which } => {
            let line = t.values@[of as int].line;
            of + which == v && 1 <= which < results(line) && (line is Sort || line is Call)
        },
        Line::Constant(n) => constant_fits(n, own.element),
        Line::Reduce { x, by, .. } => start(by, element_of(t, x as int)) is Some,
        Line::TakeRows { x, at } => {
            let places = shape_of(t, at as int);
            0 < places.len() && places.last() <= shape_of(t, x as int).len()
        },
        Line::PutRows { x, at, new, .. } => {
            let (all, places) = (shape_of(t, x as int), shape_of(t, at as int));
            element_of(t, new as int) == element_of(t, x as int) && places.len() == 2 && places[1]
                <= all.len() && shape_of(t, new as int) == seq![places[0]] + all.skip(
                places[1] as int,
            )
        },
        // StableHLO's own check takes the next five with other types and shapes too, and a put with
        // rows of another type; what a chip makes of those is not what the lines mean here.
        Line::Dot { x, y, .. } => {
            let e = element_of(t, x as int);
            is_float(e) && element_of(t, y as int) == e && (own.element == e || own.element is F32)
        },
        Line::AllGather { x, dim } => {
            let (part, all, d) = (shape_of(t, x as int), shape_of(t, v), dim as int);
            d < part.len() && d < all.len() && all[d] == t.chips * part[d]
        },
        Line::TakeAlong { x, at } => 0 < shape_of(t, x as int).len() == shape_of(
            t,
            at as int,
        ).len(),
        Line::Select(on, _, _) => shape_of(t, on as int) == shape_of(t, v),
        Line::BitcastConvert(x) => shape_of(t, x as int) == shape_of(t, v),
        Line::Sort { .. } => has_parts(t, v),
        Line::Call { kernel, .. } => has_parts(t, v) && kernel < t.kernels@.len(),
        _ => true,
    }
}

/// Behind the line at `v` stand its further results.
spec fn has_parts(t: ProgramText, v: int) -> bool {
    forall|k: int|
        1 <= k < results(t.values@[v].line) ==> (#[trigger] t.values@[v + k]).line == (Line::Part {
            of: v as usize,
            which: k as usize,
        })
}

/// The result that goes into argument `n`'s memory is there, and is such an array.
spec fn into_fits(t: ProgramText, n: int) -> bool {
    t.into@[n] matches Some(g) ==> {
        &&& g < t.results@.len()
        &&& element_of(t, t.results@[g as int] as int) == element_of(t, n)
        &&& shape_of(t, t.results@[g as int] as int) == shape_of(t, n)
    }
}

/// **The list is well made.** Each value reads earlier ones alone (`reads_back`), the arguments
/// stand first, a further result stands behind its line, and what comes back is there.
pub closed spec fn well_made(t: ProgramText) -> bool {
    &&& 0 < t.chips && t.into@.len() <= t.values@.len()
    &&& forall|v: int| 0 <= v < t.values@.len() ==> #[trigger] value_fits(t, v)
    &&& forall|n: int| 0 <= n < t.into@.len() ==> #[trigger] into_fits(t, n)
    &&& forall|n: int, m: int|
        0 <= n < m < t.into@.len() && #[trigger] t.into@[n] is Some ==> t.into@[n]
            != #[trigger] t.into@[m]
    &&& forall|g: int| 0 <= g < t.results@.len() ==> (#[trigger] t.results@[g]) < t.values@.len()
}

/// The list has this kernel, its name and its own bytes as one pair.
pub closed spec fn is_listed(own: ExternalKernel, known: Seq<ExternalKernel>) -> bool {
    exists|j: int|
        0 <= j < known.len() && (#[trigger] known[j]).name@ == own.name@ && known[j].text@
            == own.text@
}

/// **Each kernel of the text is on the list** as such a pair: with the name alone its text could be
/// another, and with the text alone a call of one kernel would run the other.
pub closed spec fn kernels_known(t: ProgramText, known: Seq<ExternalKernel>) -> bool {
    forall|k: int| 0 <= k < t.kernels@.len() ==> is_listed(#[trigger] t.kernels@[k], known)
}

// ---------------------------------------------------------------- What others may use
/// What the meaning asks of a list: each value reads earlier ones alone.
pub proof fn lemma_reads_back(t: ProgramText, v: int)
    requires
        well_made(t),
        0 <= v < t.values@.len(),
    ensures
        reads_back(t.values@, v),
{
    reveal(reads_back);
    reveal(crate::value::line_of);
    reveal(operands);
    assert(value_fits(t, v));
    if let Line::Part { of, which } = t.values@[v].line {
        assert(value_fits(t, of as int));
    }
}

/// The arguments stand first, in order, and none later.
pub proof fn lemma_arguments(t: ProgramText, v: int)
    requires
        well_made(t),
        0 <= v < t.values@.len(),
    ensures
        t.into@.len() <= t.values@.len(),
        v < t.into@.len() <==> t.values@[v].line is Argument,
        t.values@[v].line matches Line::Argument(n) ==> n == v,
{
    assert(value_fits(t, v));
}

/// What the program gives back are values of the list.
pub proof fn lemma_results(t: ProgramText, g: int)
    requires
        well_made(t),
        0 <= g < t.results@.len(),
    ensures
        t.results@[g] < t.values@.len(),
{
}

/// A take's places name so many of the first dimensions as `x` has.
pub proof fn lemma_take_fits(t: ProgramText, v: int, x: usize, at: usize)
    requires
        well_made(t),
        0 <= v < t.values@.len(),
        t.values@[v].line == (Line::TakeRows { x, at }),
    ensures
        0 < t.values@[at as int].shape@.len(),
        t.values@[at as int].shape@.last() <= t.values@[x as int].shape@.len(),
{
    assert(value_fits(t, v));
}

/// A put has a row of `k` numbers for each new row, and a new row is as long as the rest of `x`.
pub proof fn lemma_put_fits(t: ProgramText, v: int, x: usize, at: usize, new: usize, differ: bool)
    requires
        well_made(t),
        0 <= v < t.values@.len(),
        t.values@[v].line == (Line::PutRows { x, at, new, differ }),
    ensures
        ({
            let (all, places) = (t.values@[x as int].shape@, t.values@[at as int].shape@);
            &&& places.len() == 2 && places[1] <= all.len()
            &&& t.values@[new as int].element == t.values@[x as int].element
            &&& t.values@[new as int].shape@ == seq![places[0]] + all.skip(places[1] as int)
        }),
{
    assert(value_fits(t, v));
}

/// A call's kernel is one of the text's, and stands on the list that the text was held against.
pub proof fn lemma_call_is_listed(t: ProgramText, known: Seq<ExternalKernel>, v: int)
    requires
        well_made(t),
        kernels_known(t, known),
        0 <= v < t.values@.len(),
    ensures
        t.values@[v].line matches Line::Call { kernel, .. } ==> {
            &&& kernel < t.kernels@.len()
            &&& exists|j: int|
                0 <= j < known.len() && (#[trigger] known[j]).name@
                    == t.kernels@[kernel as int].name@ && known[j].text@
                    == t.kernels@[kernel as int].text@
        },
{
    assert(value_fits(t, v));
    if let Line::Call { kernel, .. } = t.values@[v].line {
        assert(is_listed(t.kernels@[kernel as int], known));
    }
}

/// A product is of two arrays of one float type, and is of that type or of f32.
pub proof fn lemma_product_types(t: ProgramText, v: int, x: usize)
    requires
        well_made(t),
        0 <= v < t.values@.len(),
        t.values@[v].line matches Line::Dot { x: own, .. } && own == x,
    ensures
        is_float(t.values@[x as int].element),
        t.values@[v].line matches Line::Dot { y, .. } ==> t.values@[y as int].element
            == t.values@[x as int].element,
        t.values@[v].element == t.values@[x as int].element || t.values@[v].element is F32,
{
    assert(value_fits(t, v));
}

/// What all chips have is as long as all chips' parts.
pub proof fn lemma_gather_fits(t: ProgramText, v: int, x: usize, dim: u64)
    requires
        well_made(t),
        0 <= v < t.values@.len(),
        t.values@[v].line == (Line::AllGather { x, dim }),
    ensures
        dim < t.values@[x as int].shape@.len(),
        dim < t.values@[v].shape@.len(),
        t.values@[v].shape@[dim as int] == t.chips * t.values@[x as int].shape@[dim as int],
{
    assert(value_fits(t, v));
}

/// A take along has a list of as many dimensions as the array.
pub proof fn lemma_take_along_fits(t: ProgramText, v: int, x: usize, at: usize)
    requires
        well_made(t),
        0 <= v < t.values@.len(),
        t.values@[v].line == (Line::TakeAlong { x, at }),
    ensures
        0 < t.values@[x as int].shape@.len() == t.values@[at as int].shape@.len(),
{
    assert(value_fits(t, v));
}

/// A choice by truth values asks one for each place, and bits are read again place by place.
pub proof fn lemma_same_shape(t: ProgramText, v: int, x: usize)
    requires
        well_made(t),
        0 <= v < t.values@.len(),
        t.values@[v].line matches Line::Select(on, _, _) && on == x || t.values@[v].line
            == Line::BitcastConvert(x),
    ensures
        t.values@[x as int].shape@ == t.values@[v].shape@,
{
    assert(value_fits(t, v));
}

/// A result that goes into an argument's memory is there, is such an array, and no other one goes
/// there.
pub proof fn lemma_into(t: ProgramText, n: int, m: int)
    requires
        well_made(t),
        0 <= n < t.into@.len(),
        0 <= m < t.into@.len(),
        t.into@[n] is Some,
    ensures
        t.into@[n]->0 < t.results@.len(),
        t.values@[t.results@[t.into@[n]->0 as int] as int].element == t.values@[n].element,
        t.values@[t.results@[t.into@[n]->0 as int] as int].shape@ == t.values@[n].shape@,
        t.into@[m] == t.into@[n] ==> m == n,
{
    assert(into_fits(t, n));
}

/// **The number that a printed fold starts from is the meaning's.**
proof fn lemma_start(by: Reduction, e: Element)
    ensures
        start(by, e) matches Some(n) ==> {
            &&& constant_fits(n, e)
            &&& crate::number::constant(n, e) == crate::number::neutral(by, e)
        },
{
    reveal_with_fuel(ten_to, 2);
    reveal(crate::number::constant);
    reveal(crate::number::truth);
    reveal(crate::number::neutral);
    reveal(crate::number::signed);
    reveal(crate::number::whole);
    reveal(crate::number::in_range);
    reveal(crate::number::range);
    reveal(crate::number::patterns);
    reveal(coral_tpu_words::shapes::width);
    reveal(crate::number::is_signed);
    reveal(is_float);
    // The decimal 0.0e0 is 0.
    assert(ten_to(0) == 1real && ten_to(1) == 10real);
    let zero = 0 as real + 0 as real / ten_to(1);
    assert(0real / 10real == 0real);
    assert(zero == 0real);
    crate::laws::lemma_real_times_0(zero, ten_to(0));
    match by {
        Reduction::Add => {},
        Reduction::Maximum => {},
        Reduction::Minimum => {},
    }
}

} // verus!
