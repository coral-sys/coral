//! **An operation's name and its attributes say the operation** (`lemma_operation`), if its
//! operands are known. That the name says the kind is [`crate::proofs::text::operation_names`]'s.
#[cfg(verus_keep_ghost)]
use crate::ir::{DimensionLists, Element, Fold, Module, Number, Operation, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::layout::Cut;
#[cfg(verus_keep_ghost)]
use crate::meaning::num::number;
#[cfg(verus_keep_ghost)]
use crate::meaning::text::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::text::{cut::*, fractions::lemma_constant, lists::*, numbers::*, operation_names::*};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Pieces of attributes
/// An attribute of numbers behind the same beginning.
proof fn lemma_array_there(l: Seq<char>, a: Seq<nat>, x: Seq<char>, b: Seq<nat>, y: Seq<char>)
    requires
        l + number_array(a) + x == l + number_array(b) + y,
    ensures
        a == b,
        x == y,
{
    lemma_joined(l, number_array(a), x);
    lemma_joined(l, number_array(b), y);
    lemma_behind(l, number_array(a) + x, number_array(b) + y);
    lemma_number_array(a, x, b, y);
}

/// Dimensions as numbers are the dimensions.
proof fn lemma_dims(a: Seq<usize>, b: Seq<usize>)
    requires
        dims_of(a) == dims_of(b),
    ensures
        a == b,
{
    assert(dims_of(a).len() == a.len() && dims_of(b).len() == b.len());
    assert forall|i: int| 0 <= i < a.len() implies a[i] == b[i] by {
        assert(dims_of(a)[i] == a[i] as nat && dims_of(b)[i] == b[i] as nat);
        assert(dims_of(a)[i] == dims_of(b)[i]);
    }
    assert(a =~= b);
}

/// Lengths as numbers are the lengths.
proof fn lemma_same_lengths(a: Seq<u64>, b: Seq<u64>)
    requires
        lengths_of(a) == lengths_of(b),
    ensures
        a == b,
{
    assert(lengths_of(a).len() == a.len() && lengths_of(b).len() == b.len());
    assert forall|i: int| 0 <= i < a.len() implies a[i] == b[i] by {
        assert(lengths_of(a)[i] == a[i] as nat && lengths_of(b)[i] == b[i] as nat);
        assert(lengths_of(a)[i] == lengths_of(b)[i]);
    }
    assert(a =~= b);
}

/// The groups of the chips, up to the sizes behind them.
spec fn groups_listed(chips: int, parts: int) -> Seq<char> {
    let copies = chips / parts;
    let group = |copy: int|
        "["@ + numbers(Seq::new(parts as nat, |p: int| (p * copies + copy) as nat)) + "]"@;
    listed(Seq::new(copies as nat, group))
}

/// They have no sign of a type.
proof fn lemma_groups_listed(chips: int, parts: int)
    ensures
        made_of(groups_listed(chips, parts) + "]"@, |c: char| c != '>'),
{
    let copies = chips / parts;
    let q = |c: char| c != '>';
    let of = |copy: int| Seq::new(parts as nat, |p: int| (p * copies + copy) as nat);
    let group = |copy: int|
        "["@ + numbers(Seq::new(parts as nat, |p: int| (p * copies + copy) as nat)) + "]"@;
    let items = TextList { many: copies as nat, get: group };
    assert(made_of("["@, q) && made_of("]"@, q)) by {
        reveal_strlit("[");
        reveal_strlit("]");
        reveal(made_of);
    }
    assert(all_made_of(items, q)) by {
        reveal(all_made_of);
        assert forall|i: int| 0 <= i < items.many implies made_of(#[trigger] (items.get)(i), q) by {
            lemma_numbers_is(of(i));
            lemma_made_of_more(numbers(of(i)), |c: char| is_digit(c) || c == ',' || c == ' ', q);
            lemma_made_of_both("["@, numbers(of(i)), q);
            lemma_made_of_both("["@ + numbers(of(i)), "]"@, q);
            assert((items.get)(i) == "["@ + numbers(of(i)) + "]"@);
        }
    }
    lemma_listed_of(items, q);
    lemma_made_of_both(items.text(), "]"@, q);
}

/// What stands behind the groups' list.
spec fn sizes_text(chips: int, parts: int, x: Seq<char>) -> Seq<char> {
    "> : tensor<"@ + (decimal((chips / parts) as nat) + ("x"@ + (decimal(parts as nat) + ("xi64>"@
        + x))))
}

/// The groups, up to the sizes and from there.
proof fn lemma_groups_parts(l: Seq<char>, chips: int, parts: int, x: Seq<char>)
    ensures
        l + groups_text(chips, parts) + x == l + ("replica_groups = dense<["@ + ((groups_listed(
            chips,
            parts,
        ) + "]"@) + sizes_text(chips, parts, x))),
{
    let (r, g) = ("replica_groups = dense<["@, groups_listed(chips, parts));
    let (n, p) = (decimal((chips / parts) as nat), decimal(parts as nat));
    let (b, t) = ("]"@, "> : tensor<"@);
    assert("]> : tensor<"@ == b + t) by {
        reveal_strlit("]> : tensor<");
        reveal_strlit("]");
        reveal_strlit("> : tensor<");
        assert("]> : tensor<"@ =~= "]"@ + "> : tensor<"@);
    }
    let rest = n + ("x"@ + (p + ("xi64>"@ + x)));
    lemma_joined(l, groups_text(chips, parts), x);
    let back = "xi64>"@ + x;
    lemma_right_7(r, g, b + t, n, "x"@, p, back);
    let front = r + g + (b + t) + n + "x"@ + p;
    lemma_joined(front, "xi64>"@, x);
    lemma_joined(b, t, rest);
    lemma_joined(g, b, t + rest);
}

/// The sizes say how many parts.
proof fn lemma_sizes(chips: int, a: int, x: Seq<char>, b: int, y: Seq<char>)
    requires
        a > 0 && b > 0,
        sizes_text(chips, a, x) == sizes_text(chips, b, y),
    ensures
        a == b,
        x == y,
{
    reveal_strlit("x");
    reveal_strlit("xi64>");
    let (u, v) = ("xi64>"@ + x, "xi64>"@ + y);
    let (s, t) = ("x"@ + (decimal(a as nat) + u), "x"@ + (decimal(b as nat) + v));
    let (n, k) = ((chips / a) as nat, (chips / b) as nat);
    lemma_first("x"@, decimal(a as nat) + u);
    lemma_first("x"@, decimal(b as nat) + v);
    lemma_first("xi64>"@, x);
    lemma_first("xi64>"@, y);
    lemma_behind("> : tensor<"@, decimal(n) + s, decimal(k) + t);
    lemma_decimal_then(n, s, k, t);
    lemma_behind("x"@, decimal(a as nat) + u, decimal(b as nat) + v);
    lemma_decimal_then(a as nat, u, b as nat, v);
    lemma_behind("xi64>"@, x, y);
}

/// **The groups say how many parts there are.**
proof fn lemma_groups(l: Seq<char>, chips: int, a: int, x: Seq<char>, b: int, y: Seq<char>)
    requires
        a > 0 && b > 0 && chips >= 0,
        l + groups_text(chips, a) + x == l + groups_text(chips, b) + y,
    ensures
        a == b,
        x == y,
{
    let r = "replica_groups = dense<["@;
    let (g, h) = (groups_listed(chips, a) + "]"@, groups_listed(chips, b) + "]"@);
    let (s, t) = (sizes_text(chips, a, x), sizes_text(chips, b, y));
    lemma_groups_parts(l, chips, a, x);
    lemma_groups_parts(l, chips, b, y);
    lemma_behind(l, r + (g + s), r + (h + t));
    lemma_behind(r, g + s, h + t);
    lemma_groups_listed(chips, a);
    lemma_groups_listed(chips, b);
    assert(s.len() > 0 && s[0] == '>' && t.len() > 0 && t[0] == '>') by {
        reveal_strlit("> : tensor<");
    }
    lemma_until(g, s, h, t, |c: char| c != '>');
    lemma_sizes(chips, a, x, b, y);
}

// ---------------------------------------------------------------- The same operation
/// **The two operations are one**, as far as their meaning goes: the same numbers and dimensions,
/// a constant of the same number, a call of the same kernel. Which fold it is the region says.
#[verifier::opaque]
pub open spec fn same_operation(m: Module, a: Operation, m2: Module, b: Operation, to: Ty) -> bool {
    match (a, b) {
        (Operation::Constant(n), Operation::Constant(k)) => number(n, to.element) == number(
            k,
            to.element,
        ),
        (Operation::Iota { dim }, Operation::Iota { dim: d }) => dim == d,
        (Operation::Unary(_), _) | (Operation::Binary(_), _) => a == b,
        (Operation::Compare(o), Operation::Compare(p)) => o == p,
        (Operation::Transpose { perm }, Operation::Transpose { perm: p }) => perm@ == p@,
        (Operation::BroadcastInDim { dims }, Operation::BroadcastInDim { dims: d }) => dims@ == d@,
        (Operation::Slice { from, to: _ }, Operation::Slice { from: f, to: _ }) => from@ == f@,
        (Operation::Concatenate { dim }, Operation::Concatenate { dim: d }) => dim == d,
        (
            Operation::DotGeneral { batch, contract },
            Operation::DotGeneral { batch: c, contract: d },
        ) => batch.first@ == c.first@ && batch.second@ == c.second@ && contract.first@ == d.first@
            && contract.second@ == d.second@,
        (Operation::Reduce { fold: _, dims }, Operation::Reduce { fold: _, dims: d }) => dims@
            == d@,
        (Operation::AllReduce { parts }, Operation::AllReduce { parts: p }) => parts == p,
        (Operation::AllGather(c), Operation::AllGather(d)) => c == d,
        (Operation::AllToAll { from, to }, Operation::AllToAll { from: f, to: t }) => from == f
            && to == t,
        (Operation::Call { call }, Operation::Call { call: c }) => m.calls@[call as int].kernel()
            == m2.calls@[c as int].kernel(),
        _ => kind(a) == kind(b),
    }
}

/// Such operations are of one kind.
pub(crate) proof fn lemma_same_kind(m: Module, a: Operation, m2: Module, b: Operation, to: Ty)
    requires
        same_operation(m, a, m2, b, to),
    ensures
        kind(a) == kind(b),
{
    reveal(same_operation);
    reveal(kind);
}

/// What the lemma asks of an operation: that it can be written.
#[verifier::opaque]
pub open spec fn op_writes(m: Module, op: Operation, to: Ty) -> bool {
    match op {
        Operation::Constant(n) => constant_text(n, to.element) is Some,
        Operation::AllReduce { parts } => parts > 0,
        Operation::AllGather(cut) => cut.parts > 0,
        Operation::AllToAll { from, .. } => from.parts > 0,
        Operation::Call { call } => call < m.calls@.len(),
        Operation::Clamp { .. }
        | Operation::IsNone
        | Operation::Luck
        | Operation::RankKey { .. }
        | Operation::Front { .. } => false,
        Operation::Iota { .. }
        | Operation::ChipIndex
        | Operation::Convert
        | Operation::BitcastConvert
        | Operation::Unary(_)
        | Operation::Binary(_)
        | Operation::Compare(_)
        | Operation::Select
        | Operation::Reshape
        | Operation::Barrier
        | Operation::Transpose { .. }
        | Operation::BroadcastInDim { .. }
        | Operation::Slice { .. }
        | Operation::Concatenate { .. }
        | Operation::DotGeneral { .. }
        | Operation::TakeRows
        | Operation::TakeAlong
        | Operation::PutRows
        | Operation::PutRowsAllDiffer
        | Operation::Reduce { .. }
        | Operation::SortDescending => true,
    }
}

/// A constant's characters have no `>`.
proof fn lemma_constant_text_is(n: Number, e: Element)
    requires
        constant_text(n, e) is Some,
    ensures
        made_of(constant_text(n, e)->0, |c: char| c != '>'),
{
    reveal(constant_text);
    let p = |c: char| c != '>';
    let s = constant_text(n, e)->0;
    reveal(made_of);
    reveal_strlit("false");
    reveal_strlit("true");
    reveal_strlit("0xFF80");
    reveal_strlit("0xFF800000");
    match n {
        Number::Int(i) => if e is Bool {
        } else if !crate::ir::float_format(e) {
            lemma_whole_number_is(i as int);
        } else {
            crate::proofs::text::fractions::lemma_ratio_is(i as int, 1);
        },
        Number::Ratio(over, under) => {
            crate::proofs::text::fractions::lemma_ratio_is(over as int, under as int);
        },
        Number::TwiceRootOfTwoOverPi => {
            reveal_strlit("1.595769121605731e0");
        },
        Number::MinusInfinity => {},
    }
}

/// The same characters, the same order.
proof fn lemma_order(a: Order, x: Seq<char>, b: Order, y: Seq<char>)
    requires
        order_text(a) + x == order_text(b) + y,
    ensures
        a == b,
{
    reveal_strlit("EQ");
    reveal_strlit("NE");
    reveal_strlit("LT");
    reveal_strlit("LE");
    reveal_strlit("GT");
    reveal_strlit("GE");
    let (s, t) = (order_text(a) + x, order_text(b) + y);
    assert(s[0] == order_text(a)[0] && s[1] == order_text(a)[1]);
    assert(t[0] == order_text(b)[0] && t[1] == order_text(b)[1]);
}

/// What the attributes of a gather of rows begin with.
proof fn lemma_rows_begin(m: Module, xs: Seq<Ty>, to: Ty, x: Seq<char>)
    ensures
        ({
            let s = operation_text(m, Operation::TakeRows, xs, to).attributes + x;
            s.len() > 38 && s[38] == 'o'
        }),
{
    reveal(operation_text);
    reveal_strlit("dimension_numbers = #stablehlo.gather<offset_dims = [");
}

/// What those of one element a row begin with.
proof fn lemma_elements_begin(m: Module, xs: Seq<Ty>, to: Ty, x: Seq<char>)
    ensures
        ({
            let s = operation_text(m, Operation::TakeAlong, xs, to).attributes + x;
            s.len() > 38 && s[38] == 'c'
        }),
{
    reveal(operation_text);
    reveal_strlit("dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [");
}

/// The attributes of a constant, with its type.
spec fn constant_attributes(n: Number, to: Ty) -> Seq<char> {
    "value = dense<"@ + constant_text(n, to.element)->0 + "> : "@ + type_text(to)
}

/// They say its type and its number.
proof fn lemma_constants(a: Number, to: Ty, x: Seq<char>, b: Number, to2: Ty, y: Seq<char>)
    requires
        constant_text(a, to.element) is Some && constant_text(b, to2.element) is Some,
        constant_attributes(a, to) + x == constant_attributes(b, to2) + y,
    ensures
        to == to2,
        number(a, to.element) == number(b, to.element),
        x == y,
{
    reveal(constant_text);
    let (s, t) = (constant_text(a, to.element)->0, constant_text(b, to2.element)->0);
    let (u, v) = (type_text(to) + x, type_text(to2) + y);
    let (l, r) = ("value = dense<"@, "> : "@);
    lemma_right_5(l, s, r, type_text(to), x);
    lemma_right_5(l, t, r, type_text(to2), y);
    lemma_behind(l, s + (r + u), t + (r + v));
    lemma_constant_text_is(a, to.element);
    lemma_constant_text_is(b, to2.element);
    assert(r.len() > 0 && r[0] == '>') by {
        reveal_strlit("> : ");
    }
    lemma_first(r, u);
    lemma_first(r, v);
    lemma_until(s, r + u, t, r + v, |c: char| c != '>');
    lemma_behind(r, u, v);
    lemma_type(to, x, to2, y);
    lemma_constant(a, b, to.element);
}

/// The attributes of a slice: where it begins, where it ends, and a step of 1 for each.
spec fn slice_attributes(from: Seq<u64>, to: Seq<u64>) -> Seq<char> {
    "start_indices = "@ + number_array(lengths_of(from)) + ", limit_indices = "@ + number_array(
        lengths_of(to),
    ) + ", strides = "@ + number_array(Seq::new(from.len(), |i: int| 1nat))
}

/// They say both.
proof fn lemma_slices(a: (Seq<u64>, Seq<u64>), x: Seq<char>, b: (Seq<u64>, Seq<u64>), y: Seq<char>)
    requires
        slice_attributes(a.0, a.1) + x == slice_attributes(b.0, b.1) + y,
    ensures
        a.0 == b.0 && a.1 == b.1,
        x == y,
{
    let (l, r, e) = ("start_indices = "@, ", limit_indices = "@, ", strides = "@);
    let (p, q) = (Seq::new(a.0.len(), |i: int| 1nat), Seq::new(b.0.len(), |i: int| 1nat));
    let (a0, a1) = (lengths_of(a.0), lengths_of(a.1));
    let (b0, b1) = (lengths_of(b.0), lengths_of(b.1));
    let (x1, y1) = (number_array(p) + x, number_array(q) + y);
    let (x0, y0) = (number_array(a1) + (e + x1), number_array(b1) + (e + y1));
    lemma_right_7(l, number_array(a0), r, number_array(a1), e, number_array(p), x);
    lemma_right_7(l, number_array(b0), r, number_array(b1), e, number_array(q), y);
    lemma_behind(l, number_array(a0) + (r + x0), number_array(b0) + (r + y0));
    lemma_number_array(a0, r + x0, b0, r + y0);
    lemma_behind(r, x0, y0);
    lemma_number_array(a1, e + x1, b1, e + y1);
    lemma_behind(e, x1, y1);
    lemma_number_array(p, x, q, y);
    lemma_same_lengths(a.0, b.0);
    lemma_same_lengths(a.1, b.1);
}

/// The attributes of a product, `tail` behind them. `d` has its dimensions: those of the batch and
/// the contracted ones, of each operand.
spec fn product_attributes(
    d: (Seq<usize>, Seq<usize>, Seq<usize>, Seq<usize>),
    tail: Seq<char>,
) -> Seq<char> {
    "dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = ["@ + numbers(dims_of(d.0))
        + "], rhs_batching_dimensions = ["@ + numbers(dims_of(d.1))
        + "], lhs_contracting_dimensions = ["@ + numbers(dims_of(d.2))
        + "], rhs_contracting_dimensions = ["@ + numbers(dims_of(d.3)) + "]>"@ + tail
}

/// Two lists of numbers, each up to a bracket that begins `r`.
proof fn lemma_list_then(a: Seq<nat>, x: Seq<char>, b: Seq<nat>, y: Seq<char>, r: Seq<char>)
    requires
        r.len() > 0 && r[0] == ']',
        numbers(a) + (r + x) == numbers(b) + (r + y),
    ensures
        a == b,
        x == y,
{
    lemma_first(r, x);
    lemma_first(r, y);
    lemma_numbers_is(a);
    lemma_numbers_is(b);
    lemma_until(
        numbers(a),
        r + x,
        numbers(b),
        r + y,
        |c: char| is_digit(c) || c == ',' || c == ' ',
    );
    lemma_numbers(a, b);
    lemma_behind(r, x, y);
}

/// They say the four lists.
proof fn lemma_products(
    a: (Seq<usize>, Seq<usize>, Seq<usize>, Seq<usize>),
    x: Seq<char>,
    b: (Seq<usize>, Seq<usize>, Seq<usize>, Seq<usize>),
    y: Seq<char>,
    tail: Seq<char>,
)
    requires
        product_attributes(a, tail) + x == product_attributes(b, tail) + y,
    ensures
        a.0 == b.0 && a.1 == b.1 && a.2 == b.2 && a.3 == b.3,
        x == y,
{
    let (l, r1, r2, r3, r4) = (
        "dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = ["@,
        "], rhs_batching_dimensions = ["@,
        "], lhs_contracting_dimensions = ["@,
        "], rhs_contracting_dimensions = ["@,
        "]>"@,
    );
    assert(r1.len() > 0 && r1[0] == ']' && r2.len() > 0 && r2[0] == ']' && r3.len() > 0 && r3[0]
        == ']' && r4.len() > 0 && r4[0] == ']') by {
        reveal_strlit("], rhs_batching_dimensions = [");
        reveal_strlit("], lhs_contracting_dimensions = [");
        reveal_strlit("], rhs_contracting_dimensions = [");
        reveal_strlit("]>");
    }
    let n = |d: Seq<usize>| numbers(dims_of(d));
    let (x4, y4) = (tail + x, tail + y);
    let (x3, y3) = (n(a.3) + (r4 + x4), n(b.3) + (r4 + y4));
    let (x2, y2) = (n(a.2) + (r3 + x3), n(b.2) + (r3 + y3));
    let (x1, y1) = (n(a.1) + (r2 + x2), n(b.1) + (r2 + y2));
    let back = r3 + (n(a.3) + (r4 + (tail + x)));
    lemma_right_7(l, n(a.0), r1, n(a.1), r2, n(a.2), back);
    let front = l + n(a.0) + r1 + n(a.1) + r2 + n(a.2);
    lemma_right_6(front, r3, n(a.3), r4, tail, x);
    let back = r3 + (n(b.3) + (r4 + (tail + y)));
    lemma_right_7(l, n(b.0), r1, n(b.1), r2, n(b.2), back);
    let front = l + n(b.0) + r1 + n(b.1) + r2 + n(b.2);
    lemma_right_6(front, r3, n(b.3), r4, tail, y);
    lemma_behind(l, n(a.0) + (r1 + x1), n(b.0) + (r1 + y1));
    lemma_list_then(dims_of(a.0), x1, dims_of(b.0), y1, r1);
    lemma_list_then(dims_of(a.1), x2, dims_of(b.1), y2, r2);
    lemma_list_then(dims_of(a.2), x3, dims_of(b.2), y3, r3);
    lemma_list_then(dims_of(a.3), x4, dims_of(b.3), y4, r4);
    lemma_behind(tail, x, y);
    lemma_dims(a.0, b.0);
    lemma_dims(a.1, b.1);
    lemma_dims(a.2, b.2);
    lemma_dims(a.3, b.3);
}

/// The attributes of an exchange between the chips.
spec fn exchange_attributes(chips: int, from: Cut, to: usize) -> Seq<char> {
    "concat_dimension = "@ + decimal(from.axis as nat) + " : i64, "@ + groups_text(
        chips,
        from.parts as int,
    ) + ", split_count = "@ + decimal(from.parts as nat) + " : i64, split_dimension = "@ + decimal(
        to as nat,
    ) + " : i64"@
}

/// The first signs of what stands behind a number.
proof fn lemma_signs()
    ensures
        " : i64"@.len() > 0 && " : i64"@[0] == ' ',
        " : i64, "@.len() > 0 && " : i64, "@[0] == ' ',
{
    reveal_strlit(" : i64");
    reveal_strlit(" : i64, ");
}

/// A number up to a sign that is no digit.
proof fn lemma_number_then(a: nat, x: Seq<char>, b: nat, y: Seq<char>, r: Seq<char>)
    requires
        r.len() > 0 && !is_digit(r[0]),
        decimal(a) + (r + x) == decimal(b) + (r + y),
    ensures
        a == b,
        x == y,
{
    lemma_first(r, x);
    lemma_first(r, y);
    lemma_decimal_then(a, r + x, b, r + y);
    lemma_behind(r, x, y);
}

/// They say how it is cut before and along what afterwards.
proof fn lemma_exchanges(chips: int, a: (Cut, usize), x: Seq<char>, b: (Cut, usize), y: Seq<char>)
    requires
        chips >= 0 && a.0.parts > 0 && b.0.parts > 0,
        exchange_attributes(chips, a.0, a.1) + x == exchange_attributes(chips, b.0, b.1) + y,
    ensures
        a == b,
        x == y,
{
    lemma_signs();
    let (l, g, k, h, e) = (
        "concat_dimension = "@,
        " : i64, "@,
        ", split_count = "@,
        " : i64, split_dimension = "@,
        " : i64"@,
    );
    let (n, p, t) = (decimal(a.0.axis as nat), a.0.parts as int, decimal(a.1 as nat));
    let (n2, p2, t2) = (decimal(b.0.axis as nat), b.0.parts as int, decimal(b.1 as nat));
    let (u, v) = (groups_text(chips, p), groups_text(chips, p2));
    let (x2, y2) = (h + (t + (e + x)), h + (t2 + (e + y)));
    let (x1, y1) = (k + (decimal(p as nat) + x2), k + (decimal(p2 as nat) + y2));
    let back = h + (t + (e + x));
    lemma_right_7(l, n, g, u, k, decimal(p as nat), back);
    let front = l + n + g + u + k + decimal(p as nat);
    lemma_right_5(front, h, t, e, x);
    let back = h + (t2 + (e + y));
    lemma_right_7(l, n2, g, v, k, decimal(p2 as nat), back);
    let front = l + n2 + g + v + k + decimal(p2 as nat);
    lemma_right_5(front, h, t2, e, y);
    lemma_behind(l, n + (g + (u + x1)), n2 + (g + (v + y1)));
    lemma_number_then(a.0.axis as nat, u + x1, b.0.axis as nat, v + y1, g);
    let none = Seq::<char>::empty();
    lemma_nothing_first(u);
    lemma_nothing_first(v);
    lemma_groups(none, chips, p, x1, p2, y1);
    lemma_behind(k, decimal(p as nat) + x2, decimal(p2 as nat) + y2);
    lemma_behind(decimal(p as nat), x2, y2);
    lemma_behind(h, t + (e + x), t2 + (e + y));
    lemma_number_then(a.1 as nat, x, b.1 as nat, y, e);
}

/// The attributes of a list over the chips.
spec fn gathered_attributes(chips: int, c: Cut) -> Seq<char> {
    "all_gather_dim = "@ + decimal(c.axis as nat) + " : i64, "@ + groups_text(chips, c.parts as int)
}

/// They say its cut.
proof fn lemma_gathered(chips: int, c: Cut, x: Seq<char>, d: Cut, y: Seq<char>)
    requires
        chips >= 0 && c.parts > 0 && d.parts > 0,
        gathered_attributes(chips, c) + x == gathered_attributes(chips, d) + y,
    ensures
        c == d,
        x == y,
{
    lemma_signs();
    let (l, g) = ("all_gather_dim = "@, " : i64, "@);
    let (u, v) = (groups_text(chips, c.parts as int), groups_text(chips, d.parts as int));
    let (n, k) = (decimal(c.axis as nat), decimal(d.axis as nat));
    lemma_right_5(l, n, g, u, x);
    lemma_right_5(l, k, g, v, y);
    lemma_behind(l, n + (g + (u + x)), k + (g + (v + y)));
    lemma_number_then(c.axis as nat, u + x, d.axis as nat, v + y, g);
    lemma_nothing_first(u);
    lemma_nothing_first(v);
    lemma_groups(Seq::empty(), chips, c.parts as int, x, d.parts as int, y);
}

/// A call's attributes say the kernel's name.
proof fn lemma_calls(m: Module, a: int, x: Seq<char>, m2: Module, b: int, y: Seq<char>)
    requires
        0 <= a < m.calls@.len() && 0 <= b < m2.calls@.len(),
        writes(m) && writes(m2) && one_kernel_a_name(m, m2),
        "callee = @"@ + m.calls@[a].name@ + x == "callee = @"@ + m2.calls@[b].name@ + y,
        x.len() > 0 && x[0] == '}' && y.len() > 0 && y[0] == '}',
    ensures
        m.calls@[a].kernel() == m2.calls@[b].kernel(),
        x == y,
{
    let (s, t) = (m.calls@[a].name@, m2.calls@[b].name@);
    let l = "callee = @"@;
    lemma_joined(l, s, x);
    lemma_joined(l, t, y);
    lemma_behind(l, s + x, t + y);
    assert(made_of(s, |c: char| in_name(c)) && made_of(t, |c: char| in_name(c))) by {
        reveal(writes);
        reveal(made_of);
    }
    lemma_until(s, x, t, y, |c: char| in_name(c));
    reveal(one_kernel_a_name);
}

/// Two orders, each with its sign behind it.
proof fn lemma_compares(a: Order, x: Seq<char>, b: Order, y: Seq<char>)
    requires
        "comparison_direction = #stablehlo<comparison_direction "@ + order_text(a) + ">"@ + x
            == "comparison_direction = #stablehlo<comparison_direction "@ + order_text(b) + ">"@
            + y,
    ensures
        a == b,
        x == y,
{
    let l = "comparison_direction = #stablehlo<comparison_direction "@;
    lemma_right_4(l, order_text(a), ">"@, x);
    lemma_right_4(l, order_text(b), ">"@, y);
    lemma_behind(l, order_text(a) + (">"@ + x), order_text(b) + (">"@ + y));
    lemma_order(a, ">"@ + x, b, ">"@ + y);
    lemma_behind(order_text(a), ">"@ + x, ">"@ + y);
    lemma_behind(">"@, x, y);
}

/// A number of 64 bits behind the same name.
proof fn lemma_named_number(l: Seq<char>, a: usize, x: Seq<char>, b: usize, y: Seq<char>)
    requires
        l + decimal(a as nat) + " : i64"@ + x == l + decimal(b as nat) + " : i64"@ + y,
    ensures
        a == b,
        x == y,
{
    let e = " : i64"@;
    lemma_signs();
    lemma_right_4(l, decimal(a as nat), e, x);
    lemma_right_4(l, decimal(b as nat), e, y);
    lemma_behind(l, decimal(a as nat) + (e + x), decimal(b as nat) + (e + y));
    lemma_number_then(a as nat, x, b as nat, y, e);
}

/// Dimensions behind the same name.
proof fn lemma_named_dims(l: Seq<char>, a: Seq<usize>, x: Seq<char>, b: Seq<usize>, y: Seq<char>)
    requires
        l + number_array(dims_of(a)) + x == l + number_array(dims_of(b)) + y,
    ensures
        a == b,
        x == y,
{
    lemma_array_there(l, dims_of(a), x, dims_of(b), y);
    lemma_dims(a, b);
}

// ---------------------------------------------------------------- Each kind of operation
/// What each lemma of a kind has: two operations of one kind, the attributes of both with what
/// follows, and the same operands.
spec fn same_attributes(
    (m, m2): (Module, Module),
    (a, b): (Operation, Operation),
    xs: Seq<Ty>,
    (to, to2): (Ty, Ty),
    (x, y): (Seq<char>, Seq<char>),
) -> bool {
    &&& operation_text(m, a, xs, to).attributes + x == operation_text(m2, b, xs, to2).attributes + y
    &&& x.len() > 0 && x[0] == '}' && y.len() > 0 && y[0] == '}'
    &&& m.chips == m2.chips && op_writes(m, a, to) && op_writes(m2, b, to2)
}

/// What the attributes of each kind are, one known operation at a time: a count.
proof fn lemma_says_iota(m: Module, dim: usize, xs: Seq<Ty>, to: Ty)
    ensures
        operation_text(m, Operation::Iota { dim }, xs, to).attributes == "iota_dimension = "@
            + decimal(dim as nat) + " : i64"@,
{
    reveal(operation_text);
}

/// Of arrays put together.
proof fn lemma_says_concatenate(m: Module, dim: usize, xs: Seq<Ty>, to: Ty)
    ensures
        operation_text(m, Operation::Concatenate { dim }, xs, to).attributes == "dimension = "@
            + decimal(dim as nat) + " : i64"@,
{
    reveal(operation_text);
}

/// Of a permutation.
proof fn lemma_says_transpose(m: Module, perm: Vec<usize>, xs: Seq<Ty>, to: Ty)
    ensures
        operation_text(m, Operation::Transpose { perm }, xs, to).attributes == "permutation = "@
            + number_array(dims_of(perm@)),
{
    reveal(operation_text);
}

/// Of a broadcast.
proof fn lemma_says_broadcast(m: Module, dims: Vec<usize>, xs: Seq<Ty>, to: Ty)
    ensures
        operation_text(m, Operation::BroadcastInDim { dims }, xs, to).attributes
            == "broadcast_dimensions = "@ + number_array(dims_of(dims@)),
{
    reveal(operation_text);
}

/// Of a slice.
proof fn lemma_says_slice(m: Module, from: Vec<u64>, end: Vec<u64>, xs: Seq<Ty>, to: Ty)
    ensures
        operation_text(m, Operation::Slice { from, to: end }, xs, to).attributes
            == slice_attributes(from@, end@),
{
    reveal(operation_text);
}

/// Of a constant.
proof fn lemma_says_constant(m: Module, n: Number, xs: Seq<Ty>, to: Ty)
    ensures
        operation_text(m, Operation::Constant(n), xs, to).attributes == constant_attributes(n, to),
{
    reveal(operation_text);
}

/// Of a comparison.
proof fn lemma_says_compare(m: Module, o: Order, xs: Seq<Ty>, to: Ty)
    ensures
        operation_text(m, Operation::Compare(o), xs, to).attributes
            == "comparison_direction = #stablehlo<comparison_direction "@ + order_text(o) + ">"@,
{
    reveal(operation_text);
}

/// Of a reduction.
proof fn lemma_says_reduce(m: Module, fold: Fold, dims: Vec<usize>, xs: Seq<Ty>, to: Ty)
    ensures
        operation_text(m, Operation::Reduce { fold, dims }, xs, to).attributes == "dimensions = "@
            + number_array(dims_of(dims@)),
{
    reveal(operation_text);
}

/// Of a product.
proof fn lemma_says_product(
    m: Module,
    batch: DimensionLists,
    contract: DimensionLists,
    xs: Seq<Ty>,
    to: Ty,
)
    ensures
        operation_text(m, Operation::DotGeneral { batch, contract }, xs, to).attributes
            == product_attributes(
            (batch.first@, batch.second@, contract.first@, contract.second@),
            precision_text(xs),
        ),
{
    reveal(operation_text);
}

/// Of a sum over the chips.
proof fn lemma_says_all_reduce(m: Module, parts: u64, xs: Seq<Ty>, to: Ty)
    ensures
        operation_text(m, Operation::AllReduce { parts }, xs, to).attributes == groups_text(
            m.chips as int,
            parts as int,
        ),
{
    reveal(operation_text);
}

/// Of a list over the chips.
proof fn lemma_says_all_gather(m: Module, cut: Cut, xs: Seq<Ty>, to: Ty)
    ensures
        operation_text(m, Operation::AllGather(cut), xs, to).attributes == gathered_attributes(
            m.chips as int,
            cut,
        ),
{
    reveal(operation_text);
}

/// Of an exchange between the chips.
proof fn lemma_says_all_to_all(m: Module, from: Cut, along: usize, xs: Seq<Ty>, to: Ty)
    ensures
        operation_text(m, Operation::AllToAll { from, to: along }, xs, to).attributes
            == exchange_attributes(m.chips as int, from, along),
{
    reveal(operation_text);
}

/// Of a call.
proof fn lemma_says_call(m: Module, call: usize, xs: Seq<Ty>, to: Ty)
    ensures
        operation_text(m, Operation::Call { call }, xs, to).attributes == "callee = @"@
            + m.calls@[call as int].name@,
{
    reveal(operation_text);
}

/// Of an operation on single elements, and of a few others: none.
proof fn lemma_says_nothing(m: Module, op: Operation, xs: Seq<Ty>, to: Ty)
    requires
        op is ChipIndex || op is Convert || op is BitcastConvert || op is Unary || op is Binary
            || op is Select || op is Reshape || op is Barrier,
    ensures
        operation_text(m, op, xs, to).attributes == ""@,
{
    reveal(operation_text);
}

/// Of these they follow from what is read.
proof fn lemma_says_by_reads(ms: (Module, Module), op: Operation, xs: Seq<Ty>, tos: (Ty, Ty))
    requires
        op is TakeRows || op is TakeAlong || op is SortDescending,
    ensures
        operation_text(ms.0, op, xs, tos.0).attributes == operation_text(
            ms.1,
            op,
            xs,
            tos.1,
        ).attributes,
{
    reveal(operation_text);
}

/// What a product of f32 says of its precision.
spec fn precision_text(xs: Seq<Ty>) -> Seq<char> {
    if xs[0].element is F32 {
        ", precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"@
    } else {
        ""@
    }
}

/// Those that move whole dimensions.
proof fn lemma_moves(
    ms: (Module, Module),
    ops: (Operation, Operation),
    xs: Seq<Ty>,
    tos: (Ty, Ty),
    rest: (Seq<char>, Seq<char>),
)
    requires
        same_attributes(ms, ops, xs, tos, rest),
        kind(ops.0) == kind(ops.1),
        ops.0 is Iota || ops.0 is Transpose || ops.0 is BroadcastInDim || ops.0 is Slice
            || ops.0 is Concatenate,
    ensures
        same_operation(ms.0, ops.0, ms.1, ops.1, tos.0),
        rest.0 == rest.1,
{
    reveal(same_operation);
    reveal(kind);
    reveal(op_writes);
    let ((x, y), (m, m2), (to, to2)) = (rest, ms, tos);
    match ops {
        (Operation::Iota { dim: a }, Operation::Iota { dim: b }) => {
            lemma_says_iota(m, a, xs, to);
            lemma_says_iota(m2, b, xs, to2);
            lemma_named_number("iota_dimension = "@, a, x, b, y);
        },
        (Operation::Concatenate { dim: a }, Operation::Concatenate { dim: b }) => {
            lemma_says_concatenate(m, a, xs, to);
            lemma_says_concatenate(m2, b, xs, to2);
            lemma_named_number("dimension = "@, a, x, b, y);
        },
        (Operation::Transpose { perm: a }, Operation::Transpose { perm: b }) => {
            lemma_says_transpose(m, a, xs, to);
            lemma_says_transpose(m2, b, xs, to2);
            lemma_named_dims("permutation = "@, a@, x, b@, y);
        },
        (Operation::BroadcastInDim { dims: a }, Operation::BroadcastInDim { dims: b }) => {
            lemma_says_broadcast(m, a, xs, to);
            lemma_says_broadcast(m2, b, xs, to2);
            lemma_named_dims("broadcast_dimensions = "@, a@, x, b@, y);
        },
        (Operation::Slice { from: a, to: c }, Operation::Slice { from: b, to: d }) => {
            lemma_says_slice(m, a, c, xs, to);
            lemma_says_slice(m2, b, d, xs, to2);
            lemma_slices((a@, c@), x, (b@, d@), y);
        },
        _ => {},
    }
}

/// Those that say a number or an order.
proof fn lemma_works(
    ms: (Module, Module),
    ops: (Operation, Operation),
    xs: Seq<Ty>,
    tos: (Ty, Ty),
    rest: (Seq<char>, Seq<char>),
)
    requires
        same_attributes(ms, ops, xs, tos, rest),
        kind(ops.0) == kind(ops.1),
        ops.0 is Constant || ops.0 is Compare,
    ensures
        same_operation(ms.0, ops.0, ms.1, ops.1, tos.0),
        rest.0 == rest.1,
{
    reveal(same_operation);
    reveal(kind);
    reveal(op_writes);
    let ((x, y), (m, m2), (to, to2)) = (rest, ms, tos);
    match ops {
        (Operation::Constant(a), Operation::Constant(b)) => {
            lemma_says_constant(m, a, xs, to);
            lemma_says_constant(m2, b, xs, to2);
            lemma_constants(a, tos.0, x, b, tos.1, y);
        },
        (Operation::Compare(a), Operation::Compare(b)) => {
            lemma_says_compare(m, a, xs, to);
            lemma_says_compare(m2, b, xs, to2);
            lemma_compares(a, x, b, y);
        },
        _ => {},
    }
}

/// Those that fold.
proof fn lemma_folds_and_products(
    ms: (Module, Module),
    ops: (Operation, Operation),
    xs: Seq<Ty>,
    tos: (Ty, Ty),
    rest: (Seq<char>, Seq<char>),
)
    requires
        same_attributes(ms, ops, xs, tos, rest),
        kind(ops.0) == kind(ops.1),
        ops.0 is Reduce || ops.0 is DotGeneral,
    ensures
        same_operation(ms.0, ops.0, ms.1, ops.1, tos.0),
        rest.0 == rest.1,
{
    reveal(same_operation);
    reveal(kind);
    reveal(op_writes);
    let ((x, y), (m, m2), (to, to2)) = (rest, ms, tos);
    match ops {
        (Operation::Reduce { fold: p, dims: a }, Operation::Reduce { fold: q, dims: b }) => {
            lemma_says_reduce(m, p, a, xs, to);
            lemma_says_reduce(m2, q, b, xs, to2);
            lemma_named_dims("dimensions = "@, a@, x, b@, y);
        },
        (
            Operation::DotGeneral { batch: a, contract: c },
            Operation::DotGeneral { batch: b, contract: d },
        ) => {
            lemma_says_product(m, a, c, xs, to);
            lemma_says_product(m2, b, d, xs, to2);
            lemma_products(
                (a.first@, a.second@, c.first@, c.second@),
                x,
                (b.first@, b.second@, d.first@, d.second@),
                y,
                precision_text(xs),
            );
        },
        _ => {},
    }
}

/// Those that put the chips' parts together.
proof fn lemma_between_chips(
    ms: (Module, Module),
    ops: (Operation, Operation),
    xs: Seq<Ty>,
    tos: (Ty, Ty),
    rest: (Seq<char>, Seq<char>),
)
    requires
        same_attributes(ms, ops, xs, tos, rest),
        writes(ms.0) && writes(ms.1) && one_kernel_a_name(ms.0, ms.1),
        kind(ops.0) == kind(ops.1),
        ops.0 is AllReduce || ops.0 is AllGather,
    ensures
        same_operation(ms.0, ops.0, ms.1, ops.1, tos.0),
        rest.0 == rest.1,
{
    reveal(same_operation);
    reveal(kind);
    reveal(op_writes);
    let ((x, y), (m, m2), (to, to2)) = (rest, ms, tos);
    let chips = ms.0.chips as int;
    match ops {
        (Operation::AllReduce { parts: a }, Operation::AllReduce { parts: b }) => {
            lemma_says_all_reduce(m, a, xs, to);
            lemma_says_all_reduce(m2, b, xs, to2);
            lemma_nothing_first(groups_text(chips, a as int));
            lemma_nothing_first(groups_text(chips, b as int));
            lemma_groups(Seq::empty(), chips, a as int, x, b as int, y);
        },
        (Operation::AllGather(a), Operation::AllGather(b)) => {
            lemma_says_all_gather(m, a, xs, to);
            lemma_says_all_gather(m2, b, xs, to2);
            lemma_gathered(chips, a, x, b, y);
        },
        _ => {},
    }
}

/// An exchange between the chips.
proof fn lemma_exchange(
    ms: (Module, Module),
    ops: (Operation, Operation),
    xs: Seq<Ty>,
    tos: (Ty, Ty),
    rest: (Seq<char>, Seq<char>),
)
    requires
        same_attributes(ms, ops, xs, tos, rest),
        kind(ops.0) == kind(ops.1),
        ops.0 is AllToAll,
    ensures
        same_operation(ms.0, ops.0, ms.1, ops.1, tos.0),
        rest.0 == rest.1,
{
    reveal(same_operation);
    reveal(kind);
    reveal(op_writes);
    let ((x, y), (m, m2), (to, to2)) = (rest, ms, tos);
    let chips = ms.0.chips as int;
    match ops {
        (Operation::AllToAll { from: a, to: c }, Operation::AllToAll { from: b, to: d }) => {
            lemma_says_all_to_all(m, a, c, xs, to);
            lemma_says_all_to_all(m2, b, d, xs, to2);
            lemma_exchanges(chips, (a, c), x, (b, d), y);
        },
        _ => {},
    }
}

/// A kernel's call.
proof fn lemma_call(
    ms: (Module, Module),
    ops: (Operation, Operation),
    xs: Seq<Ty>,
    tos: (Ty, Ty),
    rest: (Seq<char>, Seq<char>),
)
    requires
        same_attributes(ms, ops, xs, tos, rest),
        writes(ms.0) && writes(ms.1) && one_kernel_a_name(ms.0, ms.1),
        kind(ops.0) == kind(ops.1),
        ops.0 is Call,
    ensures
        same_operation(ms.0, ops.0, ms.1, ops.1, tos.0),
        rest.0 == rest.1,
{
    reveal(same_operation);
    reveal(kind);
    reveal(op_writes);
    let ((x, y), (m, m2), (to, to2)) = (rest, ms, tos);
    match ops {
        (Operation::Call { call: a }, Operation::Call { call: b }) => {
            lemma_says_call(m, a, xs, to);
            lemma_says_call(m2, b, xs, to2);
            lemma_calls(m, a as int, x, m2, b as int, y);
        },
        _ => {},
    }
}

/// The attributes of a scatter of rows, up to the word that says whether it promises anything.
spec fn put_attributes(xs: Seq<Ty>) -> Seq<char> {
    "scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = ["@ + numbers(
        from_to(1, xs[0].shape.len() as int),
    )
        + "], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = "@
}

/// That word.
spec fn put_word(op: Operation) -> Seq<char> {
    if op is PutRowsAllDiffer {
        "true"@
    } else {
        "false"@
    }
}

/// Of a scatter of rows.
proof fn lemma_says_put(m: Module, op: Operation, xs: Seq<Ty>, to: Ty)
    requires
        puts(op),
    ensures
        operation_text(m, op, xs, to).attributes == put_attributes(xs) + put_word(op),
{
    reveal(operation_text);
}

/// **The word at the end tells the two scatters apart.**
proof fn lemma_puts(
    ms: (Module, Module),
    ops: (Operation, Operation),
    xs: Seq<Ty>,
    tos: (Ty, Ty),
    rest: (Seq<char>, Seq<char>),
)
    requires
        same_attributes(ms, ops, xs, tos, rest),
        puts(ops.0) && puts(ops.1),
    ensures
        ops.0 == ops.1,
        rest.0 == rest.1,
{
    let (l, s, t) = (put_attributes(xs), put_word(ops.0), put_word(ops.1));
    lemma_says_put(ms.0, ops.0, xs, tos.0);
    lemma_says_put(ms.1, ops.1, xs, tos.1);
    lemma_joined(l, s, rest.0);
    lemma_joined(l, t, rest.1);
    lemma_behind(l, s + rest.0, t + rest.1);
    reveal_strlit("true");
    reveal_strlit("false");
    lemma_first(s, rest.0);
    lemma_first(t, rest.1);
    assert(s[0] == t[0]);
    assert(ops.0 == ops.1);
    lemma_behind(s, rest.0, rest.1);
}

/// Those whose attributes follow from what they read alone.
proof fn lemma_plain_kinds(
    ms: (Module, Module),
    ops: (Operation, Operation),
    xs: Seq<Ty>,
    tos: (Ty, Ty),
    rest: (Seq<char>, Seq<char>),
)
    requires
        same_attributes(ms, ops, xs, tos, rest),
        kind(ops.0) == kind(ops.1),
        ops.0 is ChipIndex || ops.0 is Convert || ops.0 is BitcastConvert || ops.0 is Unary
            || ops.0 is Binary || ops.0 is Select || ops.0 is Reshape || ops.0 is Barrier
            || ops.0 is TakeRows || ops.0 is TakeAlong || ops.0 is SortDescending,
    ensures
        rest.0 == rest.1,
{
    reveal(kind);
    let ((m, m2), (a, b), (to, to2)) = (ms, ops, tos);
    if a is TakeRows || a is TakeAlong || a is SortDescending {
        assert(a == b);
        lemma_says_by_reads(ms, a, xs, tos);
    } else {
        lemma_says_nothing(m, a, xs, to);
        lemma_says_nothing(m2, b, xs, to2);
    }
    lemma_behind(operation_text(m, a, xs, to).attributes, rest.0, rest.1);
}

/// **The same name and the same attributes, the same operation**, between modules on as many chips
/// that call one kernel by one name. `to` and `to2` are the types of the first results: a
/// constant's attributes say its own. `x` and `y` are what follows, first the sign that ends
/// attributes. Which fold a reduction takes is said by its region.
pub proof fn lemma_operation(
    (m, m2): (Module, Module),
    (a, b): (Operation, Operation),
    xs: Seq<Ty>,
    (to, to2): (Ty, Ty),
    (x, y): (Seq<char>, Seq<char>),
)
    requires
        m.chips == m2.chips && writes(m) && writes(m2) && one_kernel_a_name(m, m2),
        op_writes(m, a, to) && op_writes(m2, b, to2),
        operation_text(m, a, xs, to).name == operation_text(m2, b, xs, to2).name,
        operation_text(m, a, xs, to).attributes + x == operation_text(m2, b, xs, to2).attributes
            + y,
        x.len() > 0 && x[0] == '}' && y.len() > 0 && y[0] == '}',
    ensures
        same_operation(m, a, m2, b, to),
        x == y,
{
    reveal(same_operation);
    reveal(kind);
    reveal(op_writes);
    let (ms, ops, tos, rest) = ((m, m2), (a, b), (to, to2), (x, y));
    lemma_kind(ms, ops, xs, tos);
    assert(same_attributes(ms, ops, xs, tos, rest));
    if a is TakeRows && b is TakeAlong {
        lemma_rows_begin(m, xs, to, x);
        lemma_elements_begin(m2, xs, to2, y);
    } else if a is TakeAlong && b is TakeRows {
        lemma_elements_begin(m, xs, to, x);
        lemma_rows_begin(m2, xs, to2, y);
    } else if puts(a) {
        lemma_puts(ms, ops, xs, tos, rest);
    } else if a is Iota || a is Transpose || a is BroadcastInDim || a is Slice || a is Concatenate {
        lemma_moves(ms, ops, xs, tos, rest);
    } else if a is Constant || a is Compare {
        lemma_works(ms, ops, xs, tos, rest);
    } else if a is DotGeneral || a is Reduce {
        lemma_folds_and_products(ms, ops, xs, tos, rest);
    } else if a is AllReduce || a is AllGather {
        lemma_between_chips(ms, ops, xs, tos, rest);
    } else if a is AllToAll {
        lemma_exchange(ms, ops, xs, tos, rest);
    } else if a is Call {
        lemma_call(ms, ops, xs, tos, rest);
    } else {
        lemma_plain_kinds(ms, ops, xs, tos, rest);
    }
}

} // verus!
