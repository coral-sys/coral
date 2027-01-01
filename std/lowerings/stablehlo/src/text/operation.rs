//! **An operation as characters, in checked code**: its name, its attributes and its region.
#![allow(
    clippy::single_char_add_str,
    reason = "the statement adds it as a text, `+ \"(\"@`, and the proof says it in the same words"
)]
use super::lists::*;
use super::numbers::{put_constant, put_decimal};
use crate::builder::{
    fits::{same_element, width},
    same_types,
};
use crate::ir::{
    is_float, BinaryOperation, Element, Fold, Module, Operation, Order, Type, UnaryOperation,
};
#[cfg(verus_keep_ghost)]
use crate::meaning::text::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::module::specs;
#[cfg(verus_keep_ghost)]
use crate::proofs::text::cut::*;
#[cfg(verus_keep_ghost)]
use coral_math::fractions::lemma_place_in_rows;
use vstd::prelude::*;

verus! {

/// An operation as its line has it.
pub(super) struct LineStrings {
    /// The name, with its dialect.
    pub name: String,
    /// The attributes.
    pub attributes: String,
    /// The region.
    pub region: String,
}

impl LineStrings {
    /// It is what the specification has.
    // verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
    pub(super) open spec fn is(self, t: LineText) -> bool {
        self.name@ == t.name && self.attributes@ == t.attributes && self.region@ == t.region
    }
}

/// An operation without a region.
fn plain(name: &'static str, attributes: String) -> (r: LineStrings)
    ensures
        r.is(plain_line(name@, attributes@)),
{
    let mut full = String::new();
    full.push_str("stablehlo.");
    full.push_str(name);
    proof {
        reveal_strlit("");
        assert(full@ =~= "stablehlo."@ + name@);
        assert(Seq::<char>::empty() =~= ""@);
    }
    LineStrings { name: full, attributes, region: String::new() }
}

/// An operation without attributes and without a region.
fn bare(name: &'static str) -> (r: LineStrings)
    ensures
        r.is(plain_line(name@, ""@)),
{
    proof {
        reveal_strlit("");
        assert(Seq::<char>::empty() =~= ""@);
    }
    plain(name, String::new())
}

/// An operation with a region.
fn with_region(name: &'static str, attributes: String, region: String) -> (r: LineStrings)
    ensures
        r.is(LineText { name: name@, attributes: attributes@, region: region@ }),
{
    let mut full = String::new();
    full.push_str(name);
    proof {
        assert(full@ =~= name@);
    }
    LineStrings { name: full, attributes, region }
}

fn unary(op: UnaryOperation) -> (r: &'static str)
    ensures
        r@ == unary_text(op),
{
    match op {
        UnaryOperation::Negate => "negate",
        UnaryOperation::Exponential => "exponential",
        UnaryOperation::Log => "log",
        UnaryOperation::LogPlusOne => "log_plus_one",
        UnaryOperation::Sqrt => "sqrt",
        UnaryOperation::Rsqrt => "rsqrt",
        UnaryOperation::Not => "not",
    }
}

fn binary(op: BinaryOperation) -> (r: &'static str)
    ensures
        r@ == binary_text(op),
{
    proof {
        reveal(binary_text);
    }
    match op {
        BinaryOperation::Add => "add",
        BinaryOperation::Subtract => "subtract",
        BinaryOperation::Multiply => "multiply",
        BinaryOperation::Divide => "divide",
        BinaryOperation::Maximum => "maximum",
        BinaryOperation::Minimum => "minimum",
        BinaryOperation::And => "and",
        BinaryOperation::Or => "or",
        BinaryOperation::Xor => "xor",
        BinaryOperation::ShiftRightLogical => "shift_right_logical",
    }
}

fn order(o: Order) -> (r: &'static str)
    ensures
        r@ == order_text(o),
{
    match o {
        Order::Eq => "EQ",
        Order::Ne => "NE",
        Order::Lt => "LT",
        Order::Le => "LE",
        Order::Gt => "GT",
        Order::Ge => "GE",
    }
}

fn fold_word(f: Fold) -> (r: &'static str)
    ensures
        r@ == fold_text(f),
{
    match f {
        Fold::Add => "add",
        Fold::Maximum => "maximum",
        Fold::Minimum => "minimum",
    }
}

/// The number that a fold starts from.
pub(super) fn neutral(f: Fold, e: Element) -> (r: &'static str)
    ensures
        r@ == neutral_text(f, e),
{
    proof {
        reveal(neutral_text);
    }
    let (least, most) = match e {
        Element::Bool => ("false", "true"),
        Element::I8 => ("-128", "127"),
        Element::I32 => ("-2147483648", "2147483647"),
        Element::I64 => ("-9223372036854775808", "9223372036854775807"),
        Element::U8 => ("0", "255"),
        Element::U16 => ("0", "65535"),
        Element::U32 => ("0", "4294967295"),
        Element::Bf16 => ("0xFF80", "0x7F80"),
        Element::F16 => ("0xFC00", "0x7C00"),
        Element::F32 => ("0xFF800000", "0x7F800000"),
        // It has no infinity: its ends are -448 and 448.
        Element::F8E4M3Fn => ("0xFE", "0x7E"),
    };
    match f {
        Fold::Add => if matches!(e, Element::Bool) {
            "false"
        } else if is_float(e) {
            "0.0e0"
        } else {
            "0"
        },
        Fold::Maximum => least,
        Fold::Minimum => most,
    }
}

/// A region that makes one number of two by `op`.
fn folded_by(op: &'static str, e: Element) -> (r: String)
    ensures
        r@ == folding(op@, e),
{
    let mut out = String::new();
    out.push_str("({\n  ^bb0(%a: ");
    put_one(&mut out, e);
    out.push_str(", %b: ");
    put_one(&mut out, e);
    out.push_str("):\n    %c = \"stablehlo.");
    out.push_str(op);
    out.push_str("\"(%a, %b) : (");
    put_one(&mut out, e);
    out.push_str(", ");
    put_one(&mut out, e);
    out.push_str(") -> ");
    put_one(&mut out, e);
    out.push_str("\n    \"stablehlo.return\"(%c) : (");
    put_one(&mut out, e);
    out.push_str(") -> ()\n  })");
    proof {
        assert(out@ =~= folding(op@, e));
    }
    out
}

/// Adds the chips in groups that have each of `parts` parts once.
fn put_groups(out: &mut String, chips: u64, parts: u64)
    requires
        parts > 0,
    ensures
        final(out)@ == old(out)@ + groups_text(chips as int, parts as int),
{
    let ghost was = out@;
    let copies = chips / parts;
    let ghost group = |copy: int|
        "["@ + numbers(Seq::new(parts as nat, |p: int| (p * copies + copy) as nat)) + "]"@;
    let mut items: Vec<String> = Vec::new();
    let mut copy: u64 = 0;
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(chips as int, parts as int);
    }
    while copy < copies
        invariant
            copy <= copies,
            copies == chips / parts,
            parts > 0,
            parts * copies <= chips,
            items@.len() == copy,
            group == |copy: int|
                "["@ + numbers(Seq::new(parts as nat, |p: int| (p * copies + copy) as nat)) + "]"@,
            forall|j: int| 0 <= j < copy ==> (#[trigger] items@[j])@ == group(j),
        decreases copies - copy,
    {
        let mut chips_of: Vec<u64> = Vec::new();
        let mut p: u64 = 0;
        while p < parts
            invariant
                p <= parts,
                copy < copies,
                parts * copies <= chips,
                chips_of@.len() == p,
                forall|j: int| 0 <= j < p ==> (#[trigger] chips_of@[j]) == j * copies + copy,
            decreases parts - p,
        {
            proof {
                lemma_place_in_rows(p as int, parts as int, copy as int, copies as int);
            }
            chips_of.push(p * copies + copy);
            p += 1;
        }
        let mut one = String::new();
        one.push_str("[");
        put_numbers(&mut one, chips_of.as_slice());
        one.push_str("]");
        proof {
            assert(whole_ones(chips_of@) =~= Seq::new(
                parts as nat,
                |p: int| (p * copies + copy) as nat,
            ));
            assert(one@ =~= group(copy as int));
        }
        items.push(one);
        copy += 1;
    }
    proof {
        assert(views(items@) =~= Seq::new(copies as nat, group));
    }
    out.push_str("replica_groups = dense<[");
    put_listed(out, items.as_slice());
    out.push_str("]> : tensor<");
    put_decimal(out, copies);
    out.push_str("x");
    put_decimal(out, parts);
    out.push_str("xi64>");
    proof {
        lemma_added_6(
            was,
            "replica_groups = dense<["@,
            listed(Seq::new(copies as nat, group)),
            "]> : tensor<"@,
            decimal(copies as nat),
            "x"@,
            decimal(parts as nat),
        );
        let front = "replica_groups = dense<["@ + listed(Seq::new(copies as nat, group))
            + "]> : tensor<"@ + decimal(copies as nat) + "x"@ + decimal(parts as nat);
        lemma_joined(was, front, "xi64>"@);
    }
}

/// A list of numbers behind its name.
fn named_array(name: &'static str, ns: &[u64]) -> (r: String)
    ensures
        r@ == name@ + number_array(whole_ones(ns@)),
{
    let mut out = String::new();
    out.push_str(name);
    put_array(&mut out, ns);
    proof {
        assert(out@ =~= name@ + number_array(whole_ones(ns@)));
    }
    out
}

/// A number of 64 bits behind its name.
fn named_number(name: &'static str, n: u64) -> (r: String)
    ensures
        r@ == name@ + decimal(n as nat) + " : i64"@,
{
    let mut out = String::new();
    out.push_str(name);
    put_decimal(&mut out, n);
    out.push_str(" : i64");
    proof {
        assert(out@ =~= name@ + decimal(n as nat) + " : i64"@);
    }
    out
}

/// The attributes of a gather of rows.
fn rows_taken(xs: &[Type]) -> (r: String)
    requires
        xs@.len() == 2 && xs@[0].shape@.len() > 0,
        xs@[0].shape@.len() + xs@[1].shape@.len() <= u64::MAX,
    ensures
        forall|m: Module, to: crate::ir::Ty|
            r@ == #[trigger] operation_text(m, Operation::TakeRows, specs(xs@), to).attributes,
{
    let shape = &xs[0].shape;
    let k = xs[1].shape.len() as u64;
    let n = shape.len();
    let mut sizes: Vec<u64> = Vec::new();
    sizes.push(1);
    let mut d: usize = 1;
    while d < n
        invariant
            1 <= d <= n == shape@.len(),
            sizes@.len() == d && sizes@[0] == 1,
            forall|j: int| 1 <= j < d ==> (#[trigger] sizes@[j]) == shape@[j],
        decreases n - d,
    {
        sizes.push(shape[d]);
        d += 1;
    }
    let mut out = String::new();
    out.push_str("dimension_numbers = #stablehlo.gather<offset_dims = [");
    let offsets = between(k, k + (n - 1) as u64);
    put_numbers(&mut out, offsets.as_slice());
    out.push_str("], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = ");
    put_decimal(&mut out, k);
    out.push_str(">, slice_sizes = ");
    put_array(&mut out, sizes.as_slice());
    out.push_str(", indices_are_sorted = false");
    proof {
        reveal(operation_text);
        let s = specs(xs@);
        assert(s[0].shape == shape@ && s[1].shape == xs@[1].shape@);
        assert(whole_ones(sizes@) =~= seq![1nat] + lengths_of(shape@.drop_first()));
        assert forall|m: Module, to: crate::ir::Ty|
            out@ == #[trigger] operation_text(m, Operation::TakeRows, s, to).attributes by {
            assert(out@ =~= operation_text(m, Operation::TakeRows, s, to).attributes);
        }
    }
    out
}

/// The attributes of a gather of one element a row.
fn elements_taken(rank: usize) -> (r: String)
    requires
        rank > 0,
    ensures
        forall|m: Module, xs: Seq<crate::ir::Ty>, to: crate::ir::Ty|
            xs.len() == 2 && xs[0].shape.len() == rank ==> r@ == #[trigger] operation_text(
                m,
                Operation::TakeAlong,
                xs,
                to,
            ).attributes,
{
    let last = (rank - 1) as u64;
    let before = between(0, last);
    let sizes = ones(rank);
    let mut out = String::new();
    proof {
        assert(out@ =~= Seq::<char>::empty());
        lemma_nothing_first("dimension_numbers = #stablehlo.gather<collapsed_slice_dims = ["@);
    }
    out.push_str("dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [");
    put_decimal(&mut out, last);
    out.push_str("], operand_batching_dims = [");
    put_numbers(&mut out, before.as_slice());
    out.push_str("], start_indices_batching_dims = [");
    put_numbers(&mut out, before.as_slice());
    out.push_str("], start_index_map = [");
    put_decimal(&mut out, last);
    out.push_str("], index_vector_dim = ");
    put_decimal(&mut out, rank as u64);
    out.push_str(">, slice_sizes = ");
    put_array(&mut out, sizes.as_slice());
    out.push_str(", indices_are_sorted = false");
    proof {
        reveal(operation_text);
        assert forall|m: Module, xs: Seq<crate::ir::Ty>, to: crate::ir::Ty|
            xs.len() == 2 && xs[0].shape.len() == rank implies out@ == #[trigger] operation_text(
            m,
            Operation::TakeAlong,
            xs,
            to,
        ).attributes by {
            assert(out@ == operation_text(m, Operation::TakeAlong, xs, to).attributes);
        }
    }
    out
}

/// The scatter of rows, `once` with the promise that no two go to one entry.
spec fn put_of(once: bool) -> Operation {
    if once {
        Operation::PutRowsAllDiffer
    } else {
        Operation::PutRows
    }
}

/// A scatter of rows.
fn rows_put(x: &Type, once: bool) -> (r: LineStrings)
    ensures
        forall|m: Module, xs: Seq<crate::ir::Ty>, to: crate::ir::Ty|
            xs.len() > 0 && xs[0] == x.spec() ==> r.is(
                #[trigger] operation_text(m, put_of(once), xs, to),
            ),
{
    let rest = between(1, x.shape.len() as u64);
    let mut out = String::new();
    out.push_str("scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [");
    put_numbers(&mut out, rest.as_slice());
    out.push_str(
        "], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = ",
    );
    out.push_str(
        if once {
            "true"
        } else {
            "false"
        },
    );
    let mut region = String::new();
    region.push_str("({\n  ^bb0(%a: ");
    put_one(&mut region, x.element);
    region.push_str(", %b: ");
    put_one(&mut region, x.element);
    region.push_str("):\n    \"stablehlo.return\"(%b) : (");
    put_one(&mut region, x.element);
    region.push_str(") -> ()\n  })");
    let ghost (a, b) = (out@, region@);
    let line = with_region("stablehlo.scatter", out, region);
    proof {
        reveal(operation_text);
        assert forall|m: Module, xs: Seq<crate::ir::Ty>, to: crate::ir::Ty|
            xs.len() > 0 && xs[0] == x.spec() implies line.is(
            #[trigger] operation_text(m, put_of(once), xs, to),
        ) by {
            let t = operation_text(m, put_of(once), xs, to);
            assert(a =~= t.attributes);
            assert(b =~= t.region);
        }
    }
    line
}

/// A sort by the first of its operands.
fn sorted_by(xs: &[Type]) -> (r: LineStrings)
    requires
        xs@.len() > 0 && xs@[0].shape@.len() > 0,
    ensures
        forall|m: Module, to: crate::ir::Ty|
            r.is(#[trigger] operation_text(m, Operation::SortDescending, specs(xs@), to)),
{
    let ghost s = specs(xs@);
    let ghost pairs = Seq::new(s.len(), |i: int| sorted_pair(i, s[i].element));
    let mut items: Vec<String> = Vec::new();
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len(),
            s == specs(xs@),
            items@.len() == i,
            forall|j: int| 0 <= j < i ==> (#[trigger] items@[j])@ == sorted_pair(j, s[j].element),
        decreases xs@.len() - i,
    {
        let mut one = String::new();
        one.push_str("%a");
        put_decimal(&mut one, i as u64);
        one.push_str(": ");
        put_one(&mut one, xs[i].element);
        one.push_str(", %b");
        put_decimal(&mut one, i as u64);
        one.push_str(": ");
        put_one(&mut one, xs[i].element);
        proof {
            assert(s[i as int].element == xs@[i as int].element);
            assert(one@ =~= sorted_pair(i as int, s[i as int].element));
        }
        items.push(one);
        i += 1;
    }
    proof {
        assert(views(items@) =~= pairs);
    }
    let key = xs[0].element;
    let mut out = String::new();
    out.push_str("dimension = ");
    put_decimal(&mut out, (xs[0].shape.len() - 1) as u64);
    out.push_str(" : i64, is_stable = true");
    let mut region = String::new();
    region.push_str("({\n  ^bb0(");
    put_listed(&mut region, items.as_slice());
    region.push_str(
        "):\n    %c = \"stablehlo.compare\"(%a0, %b0) <{comparison_direction = #stablehlo<comparison_direction GT>}> : (",
    );
    put_one(&mut region, key);
    region.push_str(", ");
    put_one(&mut region, key);
    region.push_str(") -> tensor<i1>\n    \"stablehlo.return\"(%c) : (tensor<i1>) -> ()\n  })");
    let ghost (a, b) = (out@, region@);
    let line = with_region("stablehlo.sort", out, region);
    proof {
        reveal(operation_text);
        assert(s[0].element == key && s[0].shape == xs@[0].shape@);
        assert forall|m: Module, to: crate::ir::Ty|
            line.is(#[trigger] operation_text(m, Operation::SortDescending, s, to)) by {
            let t = operation_text(m, Operation::SortDescending, s, to);
            assert(a =~= t.attributes);
            assert(b =~= t.region);
        }
    }
    line
}

/// The attributes of a product.
fn product(batch: (&[usize], &[usize]), contract: (&[usize], &[usize]), first: Element) -> (r:
    String)
    ensures
        r@ == "dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = ["@ + numbers(
            dims_of(batch.0@),
        ) + "], rhs_batching_dimensions = ["@ + numbers(dims_of(batch.1@))
            + "], lhs_contracting_dimensions = ["@ + numbers(dims_of(contract.0@))
            + "], rhs_contracting_dimensions = ["@ + numbers(dims_of(contract.1@)) + "]>"@
            + if first is F32 {
            ", precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"@
        } else {
            ""@
        },
{
    let (a, b) = (dimensions(batch.0), dimensions(batch.1));
    let (c, d) = (dimensions(contract.0), dimensions(contract.1));
    let mut out = String::new();
    out.push_str("dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [");
    put_numbers(&mut out, a.as_slice());
    out.push_str("], rhs_batching_dimensions = [");
    put_numbers(&mut out, b.as_slice());
    out.push_str("], lhs_contracting_dimensions = [");
    put_numbers(&mut out, c.as_slice());
    out.push_str("], rhs_contracting_dimensions = [");
    put_numbers(&mut out, d.as_slice());
    out.push_str("]>");
    // Without this the chips multiply f32 operands with fewer digits: measured on a v5e, off by up
    // to 7e-2 of a result, and by up to 5e-6 with it.
    if matches!(first, Element::F32) {
        out.push_str(
            ", precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]",
        );
    }
    proof {
        reveal_strlit("");
        assert(out@ =~= "dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = ["@
            + numbers(dims_of(batch.0@)) + "], rhs_batching_dimensions = ["@ + numbers(
            dims_of(batch.1@),
        ) + "], lhs_contracting_dimensions = ["@ + numbers(dims_of(contract.0@))
            + "], rhs_contracting_dimensions = ["@ + numbers(dims_of(contract.1@)) + "]>"@
            + if first is F32 {
            ", precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"@
        } else {
            ""@
        });
    }
    out
}

/// The attributes of a constant of type `t`; `None` for a number that no text may have.
fn constant(n: crate::ir::Number, t: &Type) -> (r: Option<String>)
    ensures
        r is Some <==> constant_text(n, t.spec().element) is Some,
        r matches Some(s) ==> s@ == "value = dense<"@ + constant_text(n, t.spec().element)->0
            + "> : "@ + type_text(t.spec()),
{
    proof {
        reveal(constant_text);
    }
    let mut out = String::new();
    out.push_str("value = dense<");
    if !put_constant(&mut out, n, t.element) {
        return None;
    }
    out.push_str("> : ");
    put_type(&mut out, t);
    proof {
        assert(out@ =~= "value = dense<"@ + constant_text(n, t.spec().element)->0 + "> : "@
            + type_text(t.spec()));
    }
    Some(out)
}

/// The parts fill the mesh.
fn fill(chips: u64, parts: u64) -> (r: bool)
    ensures
        r == (parts > 0 && chips as int % parts as int == 0),
{
    parts > 0 && chips.is_multiple_of(parts)
}

/// Value `i` of what is read has the element of result `k`, and both are there.
fn alike(xs: &[Type], i: usize, to: &[Type], k: usize) -> (r: bool)
    ensures
        r ==> i < xs@.len() && k < to@.len() && specs(xs@)[i as int].element == specs(
            to@,
        )[k as int].element,
{
    if i >= xs.len() || k >= to.len() {
        return false;
    }
    proof {
        lemma_types_there(xs@);
        lemma_types_there(to@);
        assert(specs(xs@)[i as int] == xs@[i as int].spec());
        assert(specs(to@)[k as int] == to@[k as int].spec());
    }
    same_element(xs[i].element, to[k].element)
}

/// Each value that is read has the element of the first result, or `by_place` that of its own.
fn all_alike(xs: &[Type], to: &[Type], by_place: bool) -> (r: bool)
    ensures
        r ==> forall|i: int|
            0 <= i < xs@.len() ==> (#[trigger] specs(xs@)[i]).element == specs(to@)[if by_place {
                i
            } else {
                0
            }].element,
{
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] specs(xs@)[j]).element == specs(to@)[if by_place {
                    j
                } else {
                    0
                }].element,
        decreases xs@.len() - i,
    {
        if !alike(
            xs,
            i,
            to,
            if by_place {
                i
            } else {
                0
            },
        ) {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether an operation that moves elements gives those of its operands' type.
fn elements_kept(op: &Operation, xs: &[Type], to: &[Type]) -> (r: bool)
    ensures
        r ==> keeps_elements(*op, specs(xs@), specs(to@)),
{
    proof {
        reveal(keeps_elements);
    }
    match op {
        Operation::BitcastConvert => {
            if xs.is_empty() || to.is_empty() {
                return false;
            }
            proof {
                lemma_types_there(xs@);
                lemma_types_there(to@);
                assert(specs(xs@)[0] == xs@[0].spec() && specs(to@)[0] == to@[0].spec());
            }
            let (from, given) = (xs[0].element, to[0].element);
            width(from) == width(given) && (!matches!(given, Element::Bool)
                || matches!(
                from,
                Element::Bool
            ))
        },
        Operation::Select => alike(xs, 1, to, 0) && alike(xs, 2, to, 0),
        Operation::PutRows | Operation::PutRowsAllDiffer => alike(xs, 0, to, 0) && alike(
            xs,
            2,
            to,
            0,
        ),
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
        | Operation::AllToAll { .. } => alike(xs, 0, to, 0),
        Operation::Concatenate { .. } => all_alike(xs, to, false),
        Operation::SortDescending => all_alike(xs, to, true),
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

/// Whether the operation has as many operands and results as its form names, and what else a line
/// of it needs.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub(super) open spec fn has_form(
    m: Module,
    op: Operation,
    xs: Seq<crate::ir::Ty>,
    to: Seq<crate::ir::Ty>,
) -> bool {
    let parts_fill = |parts: u64| parts > 0 && m.chips as int % parts as int == 0;
    &&& op is Call || op is SortDescending || to.len() == 1
    &&& keeps_elements(op, xs, to)
    &&& match op {
        Operation::Constant(n) => xs.len() == 0 && constant_text(n, to[0].element) is Some,
        Operation::DotGeneral { .. } => xs.len() == 2,
        Operation::TakeRows => xs.len() == 2 && xs[0].shape.len() > 0,
        Operation::TakeAlong => xs.len() == 2 && xs[0].shape.len() > 0,
        Operation::PutRows | Operation::PutRowsAllDiffer => xs.len() == 3 && xs[0].shape.len() > 0,
        Operation::Reduce { .. } => xs.len() == 1,
        Operation::SortDescending => xs.len() > 0 && xs[0].shape.len() > 0 && to.len() == xs.len(),
        Operation::AllReduce { parts } => xs.len() == 1 && parts_fill(parts),
        Operation::AllGather(cut) => xs.len() == 1 && parts_fill(cut.parts),
        Operation::AllToAll { from, .. } => xs.len() == 1 && parts_fill(from.parts),
        Operation::Call { call } => call < m.calls@.len() && xs == specs(
            m.calls@[call as int].inputs@,
        ) && to == specs(m.calls@[call as int].outputs@),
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

/// The attributes of a slice.
fn sliced(from: &[u64], end: &[u64]) -> (r: String)
    ensures
        r@ == "start_indices = "@ + number_array(lengths_of(from@)) + ", limit_indices = "@
            + number_array(lengths_of(end@)) + ", strides = "@ + number_array(
            Seq::new(from@.len(), |i: int| 1nat),
        ),
{
    let steps = ones(from.len());
    let mut a = String::new();
    a.push_str("start_indices = ");
    put_array(&mut a, from);
    a.push_str(", limit_indices = ");
    put_array(&mut a, end);
    a.push_str(", strides = ");
    put_array(&mut a, steps.as_slice());
    proof {
        assert(whole_ones(from@) =~= lengths_of(from@));
        assert(whole_ones(end@) =~= lengths_of(end@));
        assert(a@ =~= "start_indices = "@ + number_array(lengths_of(from@)) + ", limit_indices = "@
            + number_array(lengths_of(end@)) + ", strides = "@ + number_array(
            Seq::new(from@.len(), |i: int| 1nat),
        ));
    }
    a
}

/// An operation of one form reads as many values as that has. Of those that ask more, the rest is
/// asked where their text is made.
spec fn reads_well(op: Operation, n: int) -> bool {
    match op {
        Operation::Iota { .. } | Operation::ChipIndex => n == 0,
        Operation::Convert
        | Operation::BitcastConvert
        | Operation::Unary(_)
        | Operation::Reshape
        | Operation::Barrier
        | Operation::Transpose { .. }
        | Operation::BroadcastInDim { .. }
        | Operation::Slice { .. } => n == 1,
        Operation::Binary(_) | Operation::Compare(_) => n == 2,
        Operation::Select => n == 3,
        Operation::Concatenate { .. } => n > 0,
        _ => true,
    }
}

/// Whether it does.
fn reads_right(op: &Operation, n: usize) -> (r: bool)
    ensures
        r ==> reads_well(*op, n as int),
{
    match op {
        Operation::Iota { .. } | Operation::ChipIndex => n == 0,
        Operation::Convert
        | Operation::BitcastConvert
        | Operation::Unary(_)
        | Operation::Reshape
        | Operation::Barrier
        | Operation::Transpose { .. }
        | Operation::BroadcastInDim { .. }
        | Operation::Slice { .. } => n == 1,
        Operation::Binary(_) | Operation::Compare(_) => n == 2,
        Operation::Select => n == 3,
        Operation::Concatenate { .. } => n > 0,
        _ => true,
    }
}

/// The attributes of a list over the chips.
fn gathered(chips: u64, axis: u64, parts: u64) -> (r: String)
    requires
        parts > 0,
    ensures
        r@ == "all_gather_dim = "@ + decimal(axis as nat) + " : i64, "@ + groups_text(
            chips as int,
            parts as int,
        ),
{
    let mut a = String::new();
    a.push_str("all_gather_dim = ");
    put_decimal(&mut a, axis);
    a.push_str(" : i64, ");
    put_groups(&mut a, chips, parts);
    proof {
        assert(a@ =~= "all_gather_dim = "@ + decimal(axis as nat) + " : i64, "@ + groups_text(
            chips as int,
            parts as int,
        ));
    }
    a
}

/// The attributes of an exchange between the chips.
fn exchanged(chips: u64, axis: u64, parts: u64, along: u64) -> (r: String)
    requires
        parts > 0,
    ensures
        r@ == "concat_dimension = "@ + decimal(axis as nat) + " : i64, "@ + groups_text(
            chips as int,
            parts as int,
        ) + ", split_count = "@ + decimal(parts as nat) + " : i64, split_dimension = "@ + decimal(
            along as nat,
        ) + " : i64"@,
{
    let mut a = String::new();
    a.push_str("concat_dimension = ");
    put_decimal(&mut a, axis);
    a.push_str(" : i64, ");
    put_groups(&mut a, chips, parts);
    a.push_str(", split_count = ");
    put_decimal(&mut a, parts);
    a.push_str(" : i64, split_dimension = ");
    put_decimal(&mut a, along);
    a.push_str(" : i64");
    proof {
        assert(a@ =~= "concat_dimension = "@ + decimal(axis as nat) + " : i64, "@ + groups_text(
            chips as int,
            parts as int,
        ) + ", split_count = "@ + decimal(parts as nat) + " : i64, split_dimension = "@ + decimal(
            along as nat,
        ) + " : i64"@);
    }
    a
}

/// The types' specifications, one by one.
proof fn lemma_types_there(xs: Seq<Type>)
    ensures
        specs(xs).len() == xs.len(),
        forall|i: int| 0 <= i < xs.len() ==> #[trigger] specs(xs)[i] == xs[i].spec(),
{
}

/// Those of an operation on single elements, and of others that say nothing of themselves.
fn bare_strings(
    Ghost(m): Ghost<Module>,
    op: &Operation,
    Ghost(xs): Ghost<Seq<crate::ir::Ty>>,
    Ghost(to): Ghost<Seq<crate::ir::Ty>>,
) -> (r: Option<LineStrings>)
    requires
        *op is Call || *op is SortDescending || to.len() == 1,
        reads_well(*op, xs.len() as int),
        keeps_elements(*op, xs, to),
    ensures
        r matches Some(line) ==> has_form(m, *op, xs, to) && line.is(
            operation_text(m, *op, xs, to[0]),
        ),
{
    proof {
        reveal_strlit("");
        reveal(operation_text);
    }
    match op {
        Operation::ChipIndex => Some(bare("replica_id")),
        Operation::Convert => Some(bare("convert")),
        Operation::BitcastConvert => Some(bare("bitcast_convert")),
        Operation::Unary(u) => Some(bare(unary(*u))),
        Operation::Binary(b) => Some(bare(binary(*b))),
        Operation::Select => Some(bare("select")),
        Operation::Reshape => Some(bare("reshape")),
        Operation::Barrier => Some(bare("optimization_barrier")),
        _ => None,
    }
}

/// Those of an operation that says a number or an order of its own.
fn own_strings(Ghost(m): Ghost<Module>, op: &Operation, xs: &[Type], to: &[Type]) -> (r: Option<
    LineStrings,
>)
    requires
        *op is Call || *op is SortDescending || to@.len() == 1,
        reads_well(*op, xs@.len() as int),
        keeps_elements(*op, specs(xs@), specs(to@)),
    ensures
        r matches Some(line) ==> has_form(m, *op, specs(xs@), specs(to@)) && line.is(
            operation_text(m, *op, specs(xs@), specs(to@)[0]),
        ),
{
    proof {
        reveal_strlit("");
        reveal(operation_text);
        lemma_types_there(xs@);
        lemma_types_there(to@);
    }
    match op {
        Operation::Constant(n) => {
            if !xs.is_empty() {
                return None;
            }
            let attributes = constant(*n, &to[0])?;
            Some(plain("constant", attributes))
        },
        Operation::Iota { dim } => Some(
            plain("iota", named_number("iota_dimension = ", *dim as u64)),
        ),
        Operation::Compare(o) => {
            let mut a = String::new();
            a.push_str("comparison_direction = #stablehlo<comparison_direction ");
            a.push_str(order(*o));
            a.push_str(">");
            proof {
                assert(a@ =~= "comparison_direction = #stablehlo<comparison_direction "@
                    + order_text(*o) + ">"@);
            }
            Some(plain("compare", a))
        },
        Operation::Concatenate { dim } => Some(
            plain("concatenate", named_number("dimension = ", *dim as u64)),
        ),
        _ => None,
    }
}

/// Those of an operation that says its dimensions.
fn dims_strings(
    Ghost(m): Ghost<Module>,
    op: &Operation,
    xs: &[Type],
    Ghost(to): Ghost<Seq<crate::ir::Ty>>,
) -> (r: Option<LineStrings>)
    requires
        *op is Call || *op is SortDescending || to.len() == 1,
        reads_well(*op, xs@.len() as int),
        keeps_elements(*op, specs(xs@), to),
    ensures
        r matches Some(line) ==> has_form(m, *op, specs(xs@), to) && line.is(
            operation_text(m, *op, specs(xs@), to[0]),
        ),
{
    proof {
        reveal_strlit("");
        reveal(operation_text);
        lemma_types_there(xs@);
    }
    match op {
        Operation::Transpose { perm } => Some(
            plain(
                "transpose",
                named_array("permutation = ", dimensions(perm.as_slice()).as_slice()),
            ),
        ),
        Operation::BroadcastInDim { dims } => Some(
            plain(
                "broadcast_in_dim",
                named_array("broadcast_dimensions = ", dimensions(dims.as_slice()).as_slice()),
            ),
        ),
        Operation::Slice { from, to: end } => {
            Some(plain("slice", sliced(from.as_slice(), end.as_slice())))
        },
        _ => None,
    }
}

/// Those of a reduction.
fn reduce_strings(
    Ghost(m): Ghost<Module>,
    op: &Operation,
    xs: &[Type],
    Ghost(to): Ghost<Seq<crate::ir::Ty>>,
) -> (r: Option<LineStrings>)
    requires
        *op is Call || *op is SortDescending || to.len() == 1,
        reads_well(*op, xs@.len() as int),
        keeps_elements(*op, specs(xs@), to),
    ensures
        r matches Some(line) ==> has_form(m, *op, specs(xs@), to) && line.is(
            operation_text(m, *op, specs(xs@), to[0]),
        ),
{
    proof {
        reveal_strlit("");
        reveal(operation_text);
        lemma_types_there(xs@);
    }
    match op {
        Operation::Reduce { fold, dims } => {
            if xs.len() != 1 {
                return None;
            }
            let a = named_array("dimensions = ", dimensions(dims.as_slice()).as_slice());
            Some(with_region("stablehlo.reduce", a, folded_by(fold_word(*fold), xs[0].element)))
        },
        _ => None,
    }
}

/// Those of a product.
fn product_strings(
    Ghost(m): Ghost<Module>,
    op: &Operation,
    xs: &[Type],
    Ghost(to): Ghost<Seq<crate::ir::Ty>>,
) -> (r: Option<LineStrings>)
    requires
        *op is Call || *op is SortDescending || to.len() == 1,
        reads_well(*op, xs@.len() as int),
        keeps_elements(*op, specs(xs@), to),
    ensures
        r matches Some(line) ==> has_form(m, *op, specs(xs@), to) && line.is(
            operation_text(m, *op, specs(xs@), to[0]),
        ),
{
    proof {
        reveal_strlit("");
        reveal(operation_text);
        lemma_types_there(xs@);
    }
    match op {
        Operation::DotGeneral { batch, contract } => {
            if xs.len() != 2 {
                return None;
            }
            let a = product(
                (batch.first.as_slice(), batch.second.as_slice()),
                (contract.first.as_slice(), contract.second.as_slice()),
                xs[0].element,
            );
            Some(plain("dot_general", a))
        },
        _ => None,
    }
}

/// Those of one that takes, puts or sorts elements.
fn rows_strings(Ghost(m): Ghost<Module>, op: &Operation, xs: &[Type], to: &[Type]) -> (r: Option<
    LineStrings,
>)
    requires
        *op is Call || *op is SortDescending || to@.len() == 1,
        reads_well(*op, xs@.len() as int),
        keeps_elements(*op, specs(xs@), specs(to@)),
    ensures
        r matches Some(line) ==> has_form(m, *op, specs(xs@), specs(to@)) && line.is(
            operation_text(m, *op, specs(xs@), specs(to@)[0]),
        ),
{
    proof {
        reveal_strlit("");
        reveal(operation_text);
        lemma_types_there(xs@);
        lemma_types_there(to@);
    }
    match op {
        Operation::TakeRows => {
            if xs.len() != 2 || xs[0].shape.is_empty() {
                return None;
            }
            if xs[0].shape.len() as u64 > u64::MAX - xs[1].shape.len() as u64 {
                return None;
            }
            Some(plain("gather", rows_taken(xs)))
        },
        Operation::TakeAlong => {
            if xs.len() != 2 || xs[0].shape.is_empty() {
                return None;
            }
            Some(plain("gather", elements_taken(xs[0].shape.len())))
        },
        Operation::PutRows | Operation::PutRowsAllDiffer => {
            if xs.len() != 3 || xs[0].shape.is_empty() {
                return None;
            }
            Some(rows_put(&xs[0], matches!(op, Operation::PutRowsAllDiffer)))
        },
        Operation::SortDescending => {
            if xs.is_empty() || xs[0].shape.is_empty() || to.len() != xs.len() {
                return None;
            }
            Some(sorted_by(xs))
        },
        _ => None,
    }
}

/// Those of one that puts the chips' parts together.
fn chips_strings(m: &Module, op: &Operation, xs: &[Type], to: &[Type]) -> (r: Option<LineStrings>)
    requires
        *op is Call || *op is SortDescending || to@.len() == 1,
        reads_well(*op, xs@.len() as int),
        keeps_elements(*op, specs(xs@), specs(to@)),
    ensures
        r matches Some(line) ==> has_form(*m, *op, specs(xs@), specs(to@)) && line.is(
            operation_text(*m, *op, specs(xs@), specs(to@)[0]),
        ),
{
    proof {
        reveal_strlit("");
        reveal(operation_text);
        lemma_types_there(xs@);
        lemma_types_there(to@);
    }
    match op {
        Operation::AllReduce { parts } => {
            if xs.len() != 1 || !fill(m.chips, *parts) {
                return None;
            }
            let mut a = String::new();
            put_groups(&mut a, m.chips, *parts);
            proof {
                assert(a@ =~= groups_text(m.chips as int, *parts as int));
            }
            Some(with_region("stablehlo.all_reduce", a, folded_by("add", xs[0].element)))
        },
        Operation::AllGather(cut) => {
            if xs.len() != 1 || !fill(m.chips, cut.parts) {
                return None;
            }
            Some(plain("all_gather", gathered(m.chips, cut.axis as u64, cut.parts)))
        },
        _ => None,
    }
}

/// Those of an exchange between the chips.
fn exchange_strings(m: &Module, op: &Operation, xs: &[Type], to: &[Type]) -> (r: Option<
    LineStrings,
>)
    requires
        *op is Call || *op is SortDescending || to@.len() == 1,
        reads_well(*op, xs@.len() as int),
        keeps_elements(*op, specs(xs@), specs(to@)),
    ensures
        r matches Some(line) ==> has_form(*m, *op, specs(xs@), specs(to@)) && line.is(
            operation_text(*m, *op, specs(xs@), specs(to@)[0]),
        ),
{
    proof {
        reveal_strlit("");
        reveal(operation_text);
        lemma_types_there(xs@);
        lemma_types_there(to@);
    }
    match op {
        Operation::AllToAll { from, to: along } => {
            if xs.len() != 1 || !fill(m.chips, from.parts) {
                return None;
            }
            let a = exchanged(m.chips, from.axis as u64, from.parts, *along as u64);
            Some(plain("all_to_all", a))
        },
        _ => None,
    }
}

/// Those of a kernel's call.
fn call_strings(m: &Module, op: &Operation, xs: &[Type], to: &[Type]) -> (r: Option<LineStrings>)
    requires
        *op is Call || *op is SortDescending || to@.len() == 1,
        reads_well(*op, xs@.len() as int),
        keeps_elements(*op, specs(xs@), specs(to@)),
    ensures
        r matches Some(line) ==> has_form(*m, *op, specs(xs@), specs(to@)) && line.is(
            operation_text(*m, *op, specs(xs@), specs(to@)[0]),
        ),
{
    proof {
        reveal_strlit("");
        reveal(operation_text);
        lemma_types_there(xs@);
        lemma_types_there(to@);
    }
    match op {
        Operation::Call { call } => {
            if *call >= m.calls.len() {
                return None;
            }
            let kernel = &m.calls[*call];
            if !same_types(xs, kernel.inputs.as_slice()) || !same_types(
                to,
                kernel.outputs.as_slice(),
            ) {
                return None;
            }
            let mut a = String::new();
            a.push_str("callee = @");
            a.push_str(m.calls[*call].name.as_str());
            proof {
                assert(a@ =~= "callee = @"@ + m.calls@[*call as int].name@);
                assert(Seq::<char>::empty() =~= ""@);
            }
            Some(with_region("func.call", a, String::new()))
        },
        _ => None,
    }
}

/// **The operation as its line has it**; `None` where it has no such form.
pub(super) fn operation_strings(m: &Module, op: &Operation, xs: &[Type], to: &[Type]) -> (r: Option<
    LineStrings,
>)
    ensures
        r matches Some(line) ==> has_form(*m, *op, specs(xs@), specs(to@)) && line.is(
            operation_text(*m, *op, specs(xs@), specs(to@)[0]),
        ),
{
    if !matches!(op, Operation::Call { .. } | Operation::SortDescending) && to.len() != 1 {
        return None;
    }
    if !reads_right(op, xs.len()) {
        return None;
    }
    proof {
        lemma_types_there(xs@);
        lemma_types_there(to@);
    }
    if !elements_kept(op, xs, to) {
        return None;
    }
    match op {
        Operation::ChipIndex
        | Operation::Convert
        | Operation::BitcastConvert
        | Operation::Unary(_)
        | Operation::Binary(_)
        | Operation::Select
        | Operation::Reshape
        | Operation::Barrier => bare_strings(Ghost(*m), op, Ghost(specs(xs@)), Ghost(specs(to@))),
        Operation::Constant(_)
        | Operation::Iota { .. }
        | Operation::Compare(_)
        | Operation::Concatenate { .. } => own_strings(Ghost(*m), op, xs, to),
        Operation::Transpose { .. }
        | Operation::BroadcastInDim { .. }
        | Operation::Slice { .. } => dims_strings(Ghost(*m), op, xs, Ghost(specs(to@))),
        Operation::Reduce { .. } => reduce_strings(Ghost(*m), op, xs, Ghost(specs(to@))),
        Operation::DotGeneral { .. } => product_strings(Ghost(*m), op, xs, Ghost(specs(to@))),
        Operation::TakeRows
        | Operation::TakeAlong
        | Operation::PutRows
        | Operation::PutRowsAllDiffer
        | Operation::SortDescending => rows_strings(Ghost(*m), op, xs, to),
        Operation::AllReduce { .. } | Operation::AllGather(_) => chips_strings(m, op, xs, to),
        Operation::AllToAll { .. } => exchange_strings(m, op, xs, to),
        Operation::Call { .. } => call_strings(m, op, xs, to),
        Operation::Clamp { .. }
        | Operation::IsNone
        | Operation::Luck
        | Operation::RankKey { .. }
        | Operation::Front { .. } => None,
    }
}

} // verus!
