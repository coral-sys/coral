//! **An operation's name says its kind** (`lemma_kind`), and of those on single elements which one
//! it is. Names are told apart by a mark, how long they are and three of their characters, so that
//! no two of the forty have to be compared.
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Module, Operation, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::meaning::lines::is_abbreviation;
#[cfg(verus_keep_ghost)]
use crate::meaning::text::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::text::{cut::*, lists::*};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What short texts are made of
/// The `n` characters of `s` from place `i` on are of `p`.
pub(crate) open spec fn made_from(s: Seq<char>, p: spec_fn(char) -> bool, i: int, n: nat) -> bool
    decreases n,
{
    n == 0 || (p(s[i]) && made_from(s, p, i + 1, (n - 1) as nat))
}

/// So is each of them.
proof fn lemma_made_from(s: Seq<char>, p: spec_fn(char) -> bool, i: int, n: nat, j: int)
    requires
        made_from(s, p, i, n),
        i <= j < i + n,
    ensures
        p(s[j]),
    decreases n,
{
    if j > i {
        lemma_made_from(s, p, i + 1, (n - 1) as nat, j);
    }
}

/// A text whose characters are of `p`, one by one.
pub(crate) proof fn lemma_made(s: Seq<char>, p: spec_fn(char) -> bool)
    requires
        made_from(s, p, 0, s.len()),
    ensures
        made_of(s, p),
{
    reveal(made_of);
    assert forall|j: int| 0 <= j < s.len() implies p(#[trigger] s[j]) by {
        lemma_made_from(s, p, 0, s.len(), j);
    }
}

// ---------------------------------------------------------------- Names
/// The name of an operation without its dialect. A call has a name of another one.
spec fn short_name(op: Operation) -> Seq<char> {
    match op {
        Operation::Unary(op) => unary_text(op),
        Operation::Binary(op) => binary_text(op),
        Operation::Constant(_) => "constant"@,
        Operation::Iota { .. } => "iota"@,
        Operation::ChipIndex => "replica_id"@,
        Operation::Convert => "convert"@,
        Operation::BitcastConvert => "bitcast_convert"@,
        Operation::Compare(_) => "compare"@,
        Operation::Select => "select"@,
        Operation::Reshape => "reshape"@,
        Operation::Barrier => "optimization_barrier"@,
        Operation::Transpose { .. } => "transpose"@,
        Operation::BroadcastInDim { .. } => "broadcast_in_dim"@,
        Operation::Slice { .. } => "slice"@,
        Operation::Concatenate { .. } => "concatenate"@,
        Operation::DotGeneral { .. } => "dot_general"@,
        Operation::TakeRows => "gather"@,
        Operation::TakeAlong => "gather"@,
        Operation::PutRows | Operation::PutRowsAllDiffer => "scatter"@,
        Operation::Reduce { .. } => "reduce"@,
        Operation::SortDescending => "sort"@,
        Operation::AllReduce { .. } => "all_reduce"@,
        Operation::AllGather(_) => "all_gather"@,
        Operation::AllToAll { .. } => "all_to_all"@,
        Operation::Call { .. }
        | Operation::Clamp { .. }
        | Operation::IsNone
        | Operation::Luck
        | Operation::RankKey { .. }
        | Operation::Front { .. } => ""@,
    }
}

/// The mark of a text: how many characters it has, the first two, and the last.
spec fn name_mark(s: Seq<char>) -> (nat, char, char, char) {
    (s.len(), s[0], s[1], s.last())
}

/// The mark of an operation's short name.
spec fn mark_of(op: Operation) -> (nat, char, char, char) {
    match op {
        Operation::Unary(UnaryOperation::Negate) => (6, 'n', 'e', 'e'),
        Operation::Unary(UnaryOperation::Exponential) => (11, 'e', 'x', 'l'),
        Operation::Unary(UnaryOperation::Log) => (3, 'l', 'o', 'g'),
        Operation::Unary(UnaryOperation::LogPlusOne) => (12, 'l', 'o', 'e'),
        Operation::Unary(UnaryOperation::Sqrt) => (4, 's', 'q', 't'),
        Operation::Unary(UnaryOperation::Rsqrt) => (5, 'r', 's', 't'),
        Operation::Unary(UnaryOperation::Not) => (3, 'n', 'o', 't'),
        Operation::Binary(BinaryOperation::Add) => (3, 'a', 'd', 'd'),
        Operation::Binary(BinaryOperation::Subtract) => (8, 's', 'u', 't'),
        Operation::Binary(BinaryOperation::Multiply) => (8, 'm', 'u', 'y'),
        Operation::Binary(BinaryOperation::Divide) => (6, 'd', 'i', 'e'),
        Operation::Binary(BinaryOperation::Maximum) => (7, 'm', 'a', 'm'),
        Operation::Binary(BinaryOperation::Minimum) => (7, 'm', 'i', 'm'),
        Operation::Binary(BinaryOperation::And) => (3, 'a', 'n', 'd'),
        Operation::Binary(BinaryOperation::Or) => (2, 'o', 'r', 'r'),
        Operation::Binary(BinaryOperation::Xor) => (3, 'x', 'o', 'r'),
        Operation::Binary(BinaryOperation::ShiftRightLogical) => (19, 's', 'h', 'l'),
        Operation::Constant(_) => (8, 'c', 'o', 't'),
        Operation::Iota { .. } => (4, 'i', 'o', 'a'),
        Operation::ChipIndex => (10, 'r', 'e', 'd'),
        Operation::Convert => (7, 'c', 'o', 't'),
        Operation::BitcastConvert => (15, 'b', 'i', 't'),
        Operation::Compare(_) => (7, 'c', 'o', 'e'),
        Operation::Select => (6, 's', 'e', 't'),
        Operation::Reshape => (7, 'r', 'e', 'e'),
        Operation::Barrier => (20, 'o', 'p', 'r'),
        Operation::Transpose { .. } => (9, 't', 'r', 'e'),
        Operation::BroadcastInDim { .. } => (16, 'b', 'r', 'm'),
        Operation::Slice { .. } => (5, 's', 'l', 'e'),
        Operation::Concatenate { .. } => (11, 'c', 'o', 'e'),
        Operation::DotGeneral { .. } => (11, 'd', 'o', 'l'),
        Operation::TakeRows => (6, 'g', 'a', 'r'),
        Operation::TakeAlong => (6, 'g', 'a', 'r'),
        Operation::PutRows | Operation::PutRowsAllDiffer => (7, 's', 'c', 'r'),
        Operation::Reduce { .. } => (6, 'r', 'e', 'e'),
        Operation::SortDescending => (4, 's', 'o', 't'),
        Operation::AllReduce { .. } => (10, 'a', 'l', 'e'),
        Operation::AllGather(_) => (10, 'a', 'l', 'r'),
        Operation::AllToAll { .. } => (10, 'a', 'l', 'l'),
        Operation::Call { .. }
        | Operation::Clamp { .. }
        | Operation::IsNone
        | Operation::Luck
        | Operation::RankKey { .. }
        | Operation::Front { .. } => (0, ' ', ' ', ' '),
    }
}

/// The name has the operation's mark and no quotation mark.
spec fn marked(s: Seq<char>, op: Operation) -> bool {
    name_mark(s) == mark_of(op) && made_of(s, |c: char| c != '"')
}

/// The names of operations on each element.
proof fn lemma_unary_marked(u: UnaryOperation)
    ensures
        marked(unary_text(u), Operation::Unary(u)),
{
    reveal_with_fuel(made_from, 21);
    match u {
        UnaryOperation::Negate => {
            reveal_strlit("negate");
        },
        UnaryOperation::Exponential => {
            reveal_strlit("exponential");
        },
        UnaryOperation::Log => {
            reveal_strlit("log");
        },
        UnaryOperation::LogPlusOne => {
            reveal_strlit("log_plus_one");
        },
        UnaryOperation::Sqrt => {
            reveal_strlit("sqrt");
        },
        UnaryOperation::Rsqrt => {
            reveal_strlit("rsqrt");
        },
        UnaryOperation::Not => {
            reveal_strlit("not");
        },
    }
    lemma_made(unary_text(u), |c: char| c != '"');
}

/// Those of operations on two.
proof fn lemma_binary_marked(b: BinaryOperation)
    ensures
        marked(binary_text(b), Operation::Binary(b)),
{
    reveal(binary_text);
    reveal_with_fuel(made_from, 21);
    match b {
        BinaryOperation::Add => {
            reveal_strlit("add");
        },
        BinaryOperation::Subtract => {
            reveal_strlit("subtract");
        },
        BinaryOperation::Multiply => {
            reveal_strlit("multiply");
        },
        BinaryOperation::Divide => {
            reveal_strlit("divide");
        },
        BinaryOperation::Maximum => {
            reveal_strlit("maximum");
        },
        BinaryOperation::Minimum => {
            reveal_strlit("minimum");
        },
        BinaryOperation::And => {
            reveal_strlit("and");
        },
        BinaryOperation::Or => {
            reveal_strlit("or");
        },
        BinaryOperation::Xor => {
            reveal_strlit("xor");
        },
        BinaryOperation::ShiftRightLogical => {
            reveal_strlit("shift_right_logical");
        },
    }
    lemma_made(binary_text(b), |c: char| c != '"');
}

/// The first of the others.
proof fn lemma_first_marked(op: Operation)
    requires
        op is Constant || op is Iota || op is ChipIndex || op is Convert || op is BitcastConvert
            || op is Compare || op is Select || op is Reshape || op is Barrier || op is Transpose
            || op is BroadcastInDim || op is Slice,
    ensures
        marked(short_name(op), op),
{
    reveal_with_fuel(made_from, 21);
    match op {
        Operation::Constant(_) => {
            reveal_strlit("constant");
        },
        Operation::Iota { .. } => {
            reveal_strlit("iota");
        },
        Operation::ChipIndex => {
            reveal_strlit("replica_id");
        },
        Operation::Convert => {
            reveal_strlit("convert");
        },
        Operation::BitcastConvert => {
            reveal_strlit("bitcast_convert");
        },
        Operation::Compare(_) => {
            reveal_strlit("compare");
        },
        Operation::Select => {
            reveal_strlit("select");
        },
        Operation::Reshape => {
            reveal_strlit("reshape");
        },
        Operation::Barrier => {
            reveal_strlit("optimization_barrier");
        },
        Operation::Transpose { .. } => {
            reveal_strlit("transpose");
        },
        Operation::BroadcastInDim { .. } => {
            reveal_strlit("broadcast_in_dim");
        },
        Operation::Slice { .. } => {
            reveal_strlit("slice");
        },
        _ => {},
    }
    lemma_made(short_name(op), |c: char| c != '"');
}

/// The second of them.
proof fn lemma_second_marked(op: Operation)
    requires
        op is Concatenate || op is DotGeneral || op is TakeRows || op is TakeAlong || op is PutRows
            || op is PutRowsAllDiffer || op is Reduce || op is SortDescending || op is AllReduce
            || op is AllGather || op is AllToAll,
    ensures
        marked(short_name(op), op),
{
    reveal_with_fuel(made_from, 21);
    match op {
        Operation::Concatenate { .. } => {
            reveal_strlit("concatenate");
        },
        Operation::DotGeneral { .. } => {
            reveal_strlit("dot_general");
        },
        Operation::TakeRows => {
            reveal_strlit("gather");
        },
        Operation::TakeAlong => {
            reveal_strlit("gather");
        },
        Operation::PutRows | Operation::PutRowsAllDiffer => {
            reveal_strlit("scatter");
        },
        Operation::Reduce { .. } => {
            reveal_strlit("reduce");
        },
        Operation::SortDescending => {
            reveal_strlit("sort");
        },
        Operation::AllReduce { .. } => {
            reveal_strlit("all_reduce");
        },
        Operation::AllGather(_) => {
            reveal_strlit("all_gather");
        },
        Operation::AllToAll { .. } => {
            reveal_strlit("all_to_all");
        },
        _ => {},
    }
    lemma_made(short_name(op), |c: char| c != '"');
}

/// Each has.
proof fn lemma_marked(op: Operation)
    requires
        !(op is Call) && !is_abbreviation(op),
    ensures
        marked(short_name(op), op),
{
    match op {
        Operation::Unary(u) => lemma_unary_marked(u),
        Operation::Binary(b) => lemma_binary_marked(b),
        _ => if op is Constant || op is Iota || op is ChipIndex || op is Convert
            || op is BitcastConvert || op is Compare || op is Select || op is Reshape
            || op is Barrier || op is Transpose || op is BroadcastInDim || op is Slice {
            lemma_first_marked(op);
        } else {
            lemma_second_marked(op);
        },
    }
}

/// The names that stand whole in the specification.
proof fn lemma_whole_names()
    ensures
        "stablehlo.scatter"@ == "stablehlo."@ + "scatter"@,
        "stablehlo.reduce"@ == "stablehlo."@ + "reduce"@,
        "stablehlo.sort"@ == "stablehlo."@ + "sort"@,
        "stablehlo.all_reduce"@ == "stablehlo."@ + "all_reduce"@,
{
    reveal_strlit("stablehlo.");
    reveal_strlit("scatter");
    reveal_strlit("reduce");
    reveal_strlit("sort");
    reveal_strlit("all_reduce");
    reveal_strlit("stablehlo.scatter");
    reveal_strlit("stablehlo.reduce");
    reveal_strlit("stablehlo.sort");
    reveal_strlit("stablehlo.all_reduce");
    assert("stablehlo.scatter"@ =~= "stablehlo."@ + "scatter"@);
    assert("stablehlo.reduce"@ =~= "stablehlo."@ + "reduce"@);
    assert("stablehlo.sort"@ =~= "stablehlo."@ + "sort"@);
    assert("stablehlo.all_reduce"@ =~= "stablehlo."@ + "all_reduce"@);
}

/// The name of one of the first kinds is its dialect and its short name.
proof fn lemma_name_first(m: Module, op: Operation, xs: Seq<Ty>, to: Ty)
    requires
        op is Constant || op is Iota || op is ChipIndex || op is Convert || op is BitcastConvert
            || op is Compare || op is Select || op is Reshape || op is Barrier || op is Transpose
            || op is BroadcastInDim || op is Slice,
    ensures
        operation_text(m, op, xs, to).name == "stablehlo."@ + short_name(op),
{
    reveal(operation_text);
}

/// So is that of one of the other kinds without a region.
proof fn lemma_name_second(m: Module, op: Operation, xs: Seq<Ty>, to: Ty)
    requires
        op is Concatenate || op is DotGeneral || op is TakeRows || op is TakeAlong
            || op is AllGather || op is AllToAll,
    ensures
        operation_text(m, op, xs, to).name == "stablehlo."@ + short_name(op),
{
    if op is Concatenate || op is TakeRows || op is TakeAlong {
        reveal(operation_text);
    } else {
        lemma_name_third(m, op, xs, to);
    }
}

/// The last three of them.
proof fn lemma_name_third(m: Module, op: Operation, xs: Seq<Ty>, to: Ty)
    requires
        op is DotGeneral || op is AllGather || op is AllToAll,
    ensures
        operation_text(m, op, xs, to).name == "stablehlo."@ + short_name(op),
{
    reveal(operation_text);
}

/// And that of one with a region, whose name the text has in one word.
proof fn lemma_name_with_region(m: Module, op: Operation, xs: Seq<Ty>, to: Ty)
    requires
        op is PutRows || op is PutRowsAllDiffer || op is Reduce || op is SortDescending
            || op is AllReduce,
    ensures
        operation_text(m, op, xs, to).name == "stablehlo."@ + short_name(op),
{
    lemma_whole_names();
    assert(operation_text(m, op, xs, to).name == if op is PutRows || op is PutRowsAllDiffer {
        "stablehlo.scatter"@
    } else if op is Reduce {
        "stablehlo.reduce"@
    } else if op is SortDescending {
        "stablehlo.sort"@
    } else {
        "stablehlo.all_reduce"@
    }) by {
        reveal(operation_text);
    }
}

/// And that of an operation on single elements; a call's is of another dialect.
proof fn lemma_name_element(m: Module, op: Operation, xs: Seq<Ty>, to: Ty)
    requires
        op is Unary || op is Binary || op is Call,
    ensures
        operation_text(m, op, xs, to).name == if op is Call {
            "func.call"@
        } else {
            "stablehlo."@ + short_name(op)
        },
{
    reveal(operation_text);
}

/// The name of an operation is its dialect and its short name.
proof fn lemma_name_of(m: Module, op: Operation, xs: Seq<Ty>, to: Ty)
    requires
        !is_abbreviation(op),
    ensures
        operation_text(m, op, xs, to).name == if op is Call {
            "func.call"@
        } else {
            "stablehlo."@ + short_name(op)
        },
{
    if op is Constant || op is Iota || op is ChipIndex || op is Convert || op is BitcastConvert
        || op is Compare || op is Select || op is Reshape || op is Barrier || op is Transpose
        || op is BroadcastInDim || op is Slice {
        lemma_name_first(m, op, xs, to);
    } else if op is Unary || op is Binary || op is Call {
        lemma_name_element(m, op, xs, to);
    } else if op is PutRows || op is PutRowsAllDiffer || op is Reduce || op is SortDescending
        || op is AllReduce {
        lemma_name_with_region(m, op, xs, to);
    } else {
        lemma_name_second(m, op, xs, to);
    }
}

/// No name has a quotation mark.
pub(crate) proof fn lemma_name_is(m: Module, op: Operation, xs: Seq<Ty>, to: Ty)
    requires
        !is_abbreviation(op),
    ensures
        made_of(operation_text(m, op, xs, to).name, |c: char| c != '"'),
{
    let p = |c: char| c != '"';
    lemma_name_of(m, op, xs, to);
    reveal_with_fuel(made_from, 11);
    if op is Call {
        reveal_strlit("func.call");
        lemma_made("func.call"@, p);
    } else {
        reveal_strlit("stablehlo.");
        lemma_made("stablehlo."@, p);
        lemma_marked(op);
        lemma_made_of_both("stablehlo."@, short_name(op), p);
    }
}

/// The number of an operation's kind.
#[verifier::opaque]
pub open spec fn kind(op: Operation) -> int {
    match op {
        Operation::Constant(_) => 0,
        Operation::Iota { .. } => 1,
        Operation::ChipIndex => 2,
        Operation::Convert => 3,
        Operation::BitcastConvert => 4,
        Operation::Unary(_) => 5,
        Operation::Binary(_) => 6,
        Operation::Compare(_) => 7,
        Operation::Select => 8,
        Operation::Reshape => 9,
        Operation::Barrier => 10,
        Operation::Transpose { .. } => 11,
        Operation::BroadcastInDim { .. } => 12,
        Operation::Slice { .. } => 13,
        Operation::Concatenate { .. } => 14,
        Operation::DotGeneral { .. } => 15,
        Operation::TakeRows => 16,
        Operation::TakeAlong => 17,
        Operation::PutRows => 18,
        Operation::PutRowsAllDiffer => 27,
        Operation::Reduce { .. } => 19,
        Operation::IsNone => 20,
        Operation::Clamp { .. } => 21,
        Operation::Luck => 28,
        Operation::RankKey { .. } => 29,
        Operation::Front { .. } => 30,
        Operation::SortDescending => 22,
        Operation::AllReduce { .. } => 23,
        Operation::AllGather(_) => 24,
        Operation::AllToAll { .. } => 25,
        Operation::Call { .. } => 26,
    }
}

/// One of the two scatters of rows, which have one name.
// verus-lint: allow(no-new-open-spec): the words of a lemma, which each piece's proof unfolds
pub open spec fn puts(op: Operation) -> bool {
    op is PutRows || op is PutRowsAllDiffer
}

/// **The same name, the same kind of operation**, but for the two forms of a gather, and of those
/// on single elements the same one.
pub(crate) proof fn lemma_kind(
    (m, m2): (Module, Module),
    (a, b): (Operation, Operation),
    xs: Seq<Ty>,
    (to, to2): (Ty, Ty),
)
    requires
        operation_text(m, a, xs, to).name == operation_text(m2, b, xs, to2).name,
        !is_abbreviation(a) && !is_abbreviation(b),
    ensures
        kind(a) == kind(b) || a is TakeRows && b is TakeAlong || a is TakeAlong && b is TakeRows
            || puts(a) && puts(b),
        a is Unary ==> a == b,
        a is Binary ==> a == b,
{
    reveal(kind);
    lemma_name_of(m, a, xs, to);
    lemma_name_of(m2, b, xs, to2);
    reveal_strlit("stablehlo.");
    reveal_strlit("func.call");
    let (s, t) = (short_name(a), short_name(b));
    if a is Call || b is Call {
        lemma_first("stablehlo."@, s);
        lemma_first("stablehlo."@, t);
    } else {
        lemma_behind("stablehlo."@, s, t);
        lemma_marked(a);
        lemma_marked(b);
        assert(mark_of(a) == mark_of(b));
    }
}

} // verus!
