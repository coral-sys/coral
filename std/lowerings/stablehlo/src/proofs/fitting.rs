//! **In a run that says nothing of floats, every integer that is known fits its type**
//! (`lemma_values_fit`): so each result of a module has bytes that hold what the meaning says, and
//! there is a run that keeps the words which are believed of a compiled file.
//!
//! It is asked of each step that what it moves or compares is of the type that it gives
//! (`all_alike`). A step that works out a new integer says it only where it fits (`whole`). The
//! chip's own number is the one that may not: it is `c` for every chip `c`, also for none of the
//! run, which a gather may name outside its result. So nothing but a conversion may read it.
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::{
    float_format, BinaryOperation, Element, Fold, Instruction, Operation, Ty, UnaryOperation, Val,
};
#[cfg(verus_keep_ghost)]
use crate::meaning::{drawn::*, num::*, ops::*, result, text::*, values, KernelResults, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::module::specs;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma_pow2_pos, pow2};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What fits
/// Nothing is known of the element, or it is an integer that its type has.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn fits_type(e: Element, n: HloNum) -> bool {
    match n {
        HloNum::Unknown => true,
        HloNum::Int(q) => !float_format(e) && range(e).0 <= q <= range(e).1,
        _ => false,
    }
}

/// Every element of the value is so, at each index and for each number of a chip.
#[verifier::opaque]
pub open spec fn fits(x: HloValue) -> bool {
    forall|c: int, i: HloIndex| fits_type(x.ty.element, #[trigger] (x.at)(c, i))
}

/// **Of which type the integers are that a pinned kernel leaves as its result `r`**, by the types
/// that it is given. One that does a recurrent layer's step takes twelve operands and gives two of
/// its stores back, each as it was given: the kept inputs, of 16 bits, and the memories, of 32. An
/// attention gives a pool back, of 16.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn left_as(xs: Seq<Ty>, r: int) -> Element {
    if xs.len() == 12 && r == 0 {
        xs[3].element
    } else if xs.len() == 12 && r == 1 {
        xs[4].element
    } else {
        Element::U16
    }
}

/// **Kernels that leave no more than bits**: given values that fit, what they leave fits the type
/// of the store that it is.
#[verifier::opaque]
pub open spec fn kernels_fit(kernels: KernelResults) -> bool {
    forall|k: crate::calls::PinnedKernel, xs: Seq<HloValue>, r: int, c: int, i: HloIndex|
        (forall|j: int| 0 <= j < xs.len() ==> fits(#[trigger] xs[j])) ==> fits_type(
            left_as(types_of(xs), r),
            #[trigger] kernels(k, xs, r)(c, i),
        )
}

/// What a value of type `to` is made of fits, if the type is of integers at all.
pub(crate) proof fn lemma_made_fits(w: RunStart, to: Ty, at: spec_fn(int, HloIndex) -> HloNum)
    requires
        !w.exact,
        !float_format(to.element) ==> forall|c: int, i: HloIndex|
            fits_type(to.element, #[trigger] at(c, i)),
    ensures
        fits(made(w, to, at)),
{
    let x = made(w, to, at);
    assert forall|c: int, i: HloIndex| fits_type(x.ty.element, #[trigger] (x.at)(c, i)) by {
        if !float_format(to.element) {
            assert(fits_type(to.element, at(c, i)));
        }
    }
    reveal(fits);
}

/// One element of a value that fits.
proof fn lemma_one_fits(x: HloValue, c: int, i: HloIndex)
    requires
        fits(x),
    ensures
        fits_type(x.ty.element, (x.at)(c, i)),
{
    reveal(fits);
}

// ---------------------------------------------------------------- One element
/// Bits from 0 on are an integer of their type or of none.
proof fn lemma_pattern_fits(e: Element, p: int)
    requires
        0 <= p && !float_format(e),
    ensures
        fits_type(e, of_pattern(e, p)),
{
}

/// A conversion says only what fits, whatever it is given.
proof fn lemma_converted_fits(x: HloNum, e: Element)
    requires
        !float_format(e),
    ensures
        fits_type(e, converted(x, e)),
{
    reveal(converted);
}

/// Bits in another type.
proof fn lemma_rebitten_fits(
    decode: spec_fn(Element, int) -> HloNum,
    x: HloNum,
    from: Element,
    e: Element,
)
    requires
        fits_type(from, x) && !float_format(e),
    ensures
        fits_type(e, rebitten(decode, x, from, e)),
{
    reveal(rebitten);
    if let HloNum::Int(n) = x {
        assert(0 <= pattern(from, n));
        lemma_pattern_fits(e, pattern(from, n));
    }
}

/// An operation on one element.
proof fn lemma_one_op_fits(op: UnaryOperation, e: Element, x: HloNum)
    requires
        fits_type(e, x) || !(op is Not) && !(x is Real) && !(x is Low),
        !float_format(e),
    ensures
        fits_type(e, one(op, e, x)),
{
    reveal(one);
    if let HloNum::Int(n) = x {
        let p = pattern(e, n);
        assert(0 <= p < patterns(e));
        lemma_pattern_fits(e, patterns(e) - 1 - p);
    }
}

/// Bits shifted down.
proof fn lemma_shifted_fits(e: Element, a: int, b: int)
    requires
        !float_format(e),
    ensures
        fits_type(e, two_integers(BinaryOperation::ShiftRightLogical, e, a, b)),
{
    reveal(two_integers);
    if 0 <= b {
        let p = pattern(e, a);
        lemma_pow2_pos(b as nat);
        let q = pow2(b as nat) as int;
        assert(0 <= p / q) by {
            vstd::arithmetic::div_mod::lemma_div_pos_is_pos(p, q);
        }
        lemma_pattern_fits(e, p / q);
    }
}

/// Two integers of one type.
proof fn lemma_two_integers_fit(op: BinaryOperation, e: Element, a: int, b: int)
    requires
        fits_type(e, HloNum::Int(a)) && fits_type(e, HloNum::Int(b)) && !float_format(e),
    ensures
        fits_type(e, two_integers(op, e, a, b)),
{
    if op is ShiftRightLogical {
        lemma_shifted_fits(e, a, b);
    } else {
        reveal(two_integers);
    }
}

/// An operation on two elements of one type.
proof fn lemma_two_fits(op: BinaryOperation, e: Element, x: HloNum, y: HloNum)
    requires
        fits_type(e, x) && fits_type(e, y) && !float_format(e),
    ensures
        fits_type(e, two(op, e, x, y)),
{
    reveal(two);
    if let (HloNum::Int(a), HloNum::Int(b)) = (x, y) {
        lemma_two_integers_fit(op, e, a, b);
    }
}

/// A product says only what fits, whatever its factors are.
proof fn lemma_product_fits(e: Element, x: HloNum, y: HloNum)
    requires
        !float_format(e) && (x is Int || x is Unknown) && (y is Int || y is Unknown),
    ensures
        fits_type(e, two(BinaryOperation::Multiply, e, x, y)),
{
    reveal(two);
    reveal(two_integers);
}

/// Elements that fit, folded.
proof fn lemma_folded_fits(f: Fold, e: Element, g: spec_fn(int) -> HloNum, n: int)
    requires
        !float_format(e) && forall|k: int| fits_type(e, #[trigger] g(k)),
    ensures
        fits_type(e, folded(f, e, g, n)),
    decreases n,
{
    if n <= 0 {
        reveal(neutral);
    } else if n > 1 {
        lemma_folded_fits(f, e, g, n - 1);
        assert(fits_type(e, g(n - 1)));
        lemma_two_fits(repeated(f), e, folded(f, e, g, n - 1), g(n - 1));
    } else {
        assert(fits_type(e, g(0)));
    }
}

/// A truth value is of every integer type.
proof fn lemma_truth_fits(e: Element, n: HloNum)
    requires
        !float_format(e) && (n is Unknown || n == HloNum::Int(0) || n == HloNum::Int(1)),
    ensures
        fits_type(e, n),
{
}

// ---------------------------------------------------------------- One step
/// **What a step has to be so that what it gives fits**, if what it reads does: of `xs`, the types
/// of what it reads, those whose elements it hands on or takes the greater of are of the type
/// `to`, that of its result `k`.
pub(crate) open spec fn is_alike(op: Operation, xs: Seq<Ty>, k: int, to: Ty) -> bool {
    let e = to.element;
    match op {
        Operation::Constant(_) | Operation::Iota { .. } | Operation::ChipIndex => true,
        Operation::Luck => float_format(e),
        Operation::RankKey { .. } => xs.len() > 1,
        Operation::Front { .. } => true,
        Operation::Convert | Operation::BitcastConvert | Operation::Compare(_) => xs.len() > 0,
        Operation::IsNone => xs.len() > 0,
        Operation::Unary(_)
        | Operation::Clamp { .. }
        | Operation::Reshape
        | Operation::Barrier
        | Operation::Transpose { .. }
        | Operation::BroadcastInDim { .. }
        | Operation::Slice { .. }
        | Operation::Reduce { .. }
        | Operation::AllReduce { .. }
        | Operation::AllGather(_)
        | Operation::AllToAll { .. } => xs.len() > 0 && xs[0].element == e,
        Operation::Binary(_) => xs.len() > 1 && xs[0].element == e && xs[1].element == e,
        Operation::DotGeneral { .. } => xs.len() > 1,
        Operation::TakeRows | Operation::TakeAlong => xs.len() > 1 && xs[0].element == e,
        Operation::Select => xs.len() > 2 && xs[1].element == e && xs[2].element == e,
        Operation::PutRows | Operation::PutRowsAllDiffer => xs.len() > 2 && xs[0].element == e
            && xs[2].element == e,
        Operation::Concatenate { .. } => forall|j: int|
            0 <= j < xs.len() ==> (#[trigger] xs[j]).element == e,
        Operation::SortDescending => 0 <= k < xs.len() && xs[k].element == e,
        Operation::Call { .. } => float_format(e) || e == left_as(xs, k),
    }
}

/// The types of values.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn types_of(xs: Seq<HloValue>) -> Seq<Ty> {
    xs.map_values(|x: HloValue| x.ty)
}

/// Steps that work out each element from those at the same place.
proof fn lemma_each_fits(
    w: RunStart,
    op: Operation,
    calls: Seq<PinnedCall>,
    xs: Seq<HloValue>,
    at: (int, int),
    to: Ty,
)
    requires
        !w.exact && is_alike(op, types_of(xs), at.1, to),
        op is Convert || forall|j: int| 0 <= j < xs.len() ==> fits(#[trigger] xs[j]),
        op is Constant || op is Iota || op is Convert || op is BitcastConvert || op is Unary
            || op is Binary || op is Compare || op is Clamp || op is IsNone || op is Select,
    ensures
        fits(result(w, op, calls, xs, at, to)),
{
    reveal(result);
    let e = to.element;
    let (x, y, z) = (xs[0], xs[1], xs[2]);
    match op {
        Operation::Constant(n) => {
            let g = |c: int, i: HloIndex| number(n, e);
            reveal(number);
            lemma_made_fits(w, to, g);
        },
        Operation::Iota { dim } => {
            let g = |c: int, i: HloIndex| converted(HloNum::Int(i[dim as int]), e);
            assert forall|c: int, i: HloIndex| !float_format(e) implies fits_type(
                e,
                #[trigger] g(c, i),
            ) by {
                lemma_converted_fits(HloNum::Int(i[dim as int]), e);
            }
            lemma_made_fits(w, to, g);
        },
        Operation::Convert => {
            let g = |c: int, i: HloIndex| converted((x.at)(c, i), e);
            assert forall|c: int, i: HloIndex| !float_format(e) implies fits_type(
                e,
                #[trigger] g(c, i),
            ) by {
                lemma_converted_fits((x.at)(c, i), e);
            }
            lemma_made_fits(w, to, g);
        },
        Operation::BitcastConvert => {
            let g = |c: int, i: HloIndex| rebitten(w.decode, (x.at)(c, i), x.ty.element, e);
            assert forall|c: int, i: HloIndex| !float_format(e) implies fits_type(
                e,
                #[trigger] g(c, i),
            ) by {
                lemma_one_fits(x, c, i);
                lemma_rebitten_fits(w.decode, (x.at)(c, i), x.ty.element, e);
            }
            lemma_made_fits(w, to, g);
        },
        Operation::Unary(o) => {
            let g = |c: int, i: HloIndex| one(o, e, (x.at)(c, i));
            assert(types_of(xs)[0] == x.ty);
            assert forall|c: int, i: HloIndex| !float_format(e) implies fits_type(
                e,
                #[trigger] g(c, i),
            ) by {
                lemma_one_fits(x, c, i);
                lemma_one_op_fits(o, e, (x.at)(c, i));
            }
            lemma_made_fits(w, to, g);
        },
        Operation::Binary(o) => {
            let g = |c: int, i: HloIndex| two(o, e, (x.at)(c, i), (y.at)(c, i));
            assert(types_of(xs)[0] == x.ty && types_of(xs)[1] == y.ty);
            assert forall|c: int, i: HloIndex| !float_format(e) implies fits_type(
                e,
                #[trigger] g(c, i),
            ) by {
                lemma_one_fits(x, c, i);
                lemma_one_fits(y, c, i);
                lemma_two_fits(o, e, (x.at)(c, i), (y.at)(c, i));
            }
            lemma_made_fits(w, to, g);
        },
        Operation::Compare(order) => {
            let g = |c: int, i: HloIndex| compared(order, (x.at)(c, i), (y.at)(c, i));
            assert forall|c: int, i: HloIndex| !float_format(e) implies fits_type(
                e,
                #[trigger] g(c, i),
            ) by {
                reveal(compared);
                lemma_truth_fits(e, g(c, i));
            }
            lemma_made_fits(w, to, g);
        },
        Operation::IsNone => {
            let g = |c: int, i: HloIndex| none_in((x.at)(c, i), x.ty.element);
            assert forall|c: int, i: HloIndex| !float_format(e) implies fits_type(
                e,
                #[trigger] g(c, i),
            ) by {
                reveal(none_in);
                lemma_truth_fits(e, g(c, i));
            }
            lemma_made_fits(w, to, g);
        },
        Operation::Clamp { least, most } => {
            let bounds = (least as int, most as int);
            let g = |c: int, i: HloIndex|
                pressed((x.at)(c, i), (w.own.integers)(at.0, c, i), x.ty.element, bounds);
            assert(types_of(xs)[0] == x.ty);
            reveal(pressed);
            lemma_made_fits(w, to, g);
        },
        _ => {
            let g = |c: int, i: HloIndex|
                match (x.at)(c, i) {
                    HloNum::Int(b) => if b == 0 {
                        (z.at)(c, i)
                    } else {
                        (y.at)(c, i)
                    },
                    _ => HloNum::Unknown,
                };
            assert(types_of(xs)[1] == y.ty && types_of(xs)[2] == z.ty);
            assert forall|c: int, i: HloIndex| !float_format(e) implies fits_type(
                e,
                #[trigger] g(c, i),
            ) by {
                lemma_one_fits(y, c, i);
                lemma_one_fits(z, c, i);
            }
            reveal(select);
            lemma_made_fits(w, to, g);
        },
    }
}

/// An element of the parts one behind the other is one of a part's, or none.
proof fn lemma_behind_fits(parts: Seq<HloValue>, dim: int, c: int, i: HloIndex, e: Element)
    requires
        forall|j: int|
            0 <= j < parts.len() ==> fits(#[trigger] parts[j]) && parts[j].ty.element == e,
    ensures
        fits_type(e, behind(parts, dim, c, i)),
    decreases parts.len(),
{
    if parts.len() > 0 {
        assert(fits(parts[0]) && parts[0].ty.element == e);
        lemma_one_fits(parts[0], c, i);
        let rest = parts.drop_first();
        assert forall|j: int| 0 <= j < rest.len() implies fits(#[trigger] rest[j])
            && rest[j].ty.element == e by {
            assert(rest[j] == parts[j + 1]);
        }
        lemma_behind_fits(rest, dim, c, i.update(dim, i[dim] - parts[0].ty.shape[dim]), e);
    }
}

/// A join along a dimension.
proof fn lemma_joined_fits(w: RunStart, dim: int, xs: Seq<HloValue>, to: Ty)
    requires
        !w.exact,
        forall|j: int|
            0 <= j < xs.len() ==> fits(#[trigger] xs[j]) && xs[j].ty.element == to.element,
    ensures
        fits(concatenate(w, dim, xs, to)),
{
    let g = |c: int, i: HloIndex| behind(xs, dim, c, i);
    assert forall|c: int, i: HloIndex| fits_type(to.element, #[trigger] g(c, i)) by {
        lemma_behind_fits(xs, dim, c, i, to.element);
    }
    lemma_made_fits(w, to, g);
}

/// Steps that hand elements of one operand on.
proof fn lemma_moved_fits(
    w: RunStart,
    op: Operation,
    calls: Seq<PinnedCall>,
    xs: Seq<HloValue>,
    at: (int, int),
    to: Ty,
)
    requires
        !w.exact && is_alike(op, types_of(xs), at.1, to),
        forall|j: int| 0 <= j < xs.len() ==> fits(#[trigger] xs[j]),
        op is Reshape || op is Barrier || op is Transpose || op is BroadcastInDim || op is Slice
            || op is Concatenate || op is TakeRows || op is TakeAlong || op is SortDescending
            || op is AllGather || op is AllToAll,
    ensures
        fits(result(w, op, calls, xs, at, to)),
{
    reveal(result);
    let v = result(w, op, calls, xs, at, to);
    let k = if op is SortDescending {
        at.1
    } else {
        0
    };
    if op is Concatenate {
        assert forall|j: int| 0 <= j < xs.len() implies fits(#[trigger] xs[j]) && xs[j].ty.element
            == to.element by {
            assert(types_of(xs)[j] == xs[j].ty);
        }
        lemma_joined_fits(w, op->Concatenate_dim as int, xs, to);
    } else {
        let x = xs[k];
        assert(types_of(xs)[k] == x.ty && x.ty.element == to.element);
        assert forall|c: int, i: HloIndex| fits_type(v.ty.element, #[trigger] (v.at)(c, i)) by {
            reveal(take_along);
            reveal(sorted);
            reveal(all_gather);
            reveal(all_to_all);
            reveal(fits);
        }
        reveal(fits);
    }
}

/// Steps that put rows into a value.
proof fn lemma_put_fits(
    w: RunStart,
    op: Operation,
    calls: Seq<PinnedCall>,
    xs: Seq<HloValue>,
    at: (int, int),
    to: Ty,
)
    requires
        !w.exact && is_alike(op, types_of(xs), at.1, to),
        forall|j: int| 0 <= j < xs.len() ==> fits(#[trigger] xs[j]),
        op is PutRows || op is PutRowsAllDiffer,
    ensures
        fits(result(w, op, calls, xs, at, to)),
{
    reveal(result);
    let (x, rows, v) = (xs[0], xs[2], put_rows(w, xs[0], xs[1], xs[2], to));
    assert(types_of(xs)[0] == x.ty && types_of(xs)[2] == rows.ty);
    assert(fits(x) && fits(rows));
    assert forall|c: int, i: HloIndex| fits_type(v.ty.element, #[trigger] (v.at)(c, i)) by {
        reveal(put_rows);
        reveal(fits);
    }
    assert(fits(v)) by {
        reveal(fits);
    }
    if op is PutRowsAllDiffer {
        let u = put_rows_all_differ(w, xs[0], xs[1], xs[2], to);
        assert forall|c: int, i: HloIndex| fits_type(u.ty.element, #[trigger] (u.at)(c, i)) by {
            reveal(put_rows_all_differ);
            lemma_one_fits(v, c, i);
            assert(v.ty == to) by {
                reveal(put_rows);
            }
        }
        reveal(fits);
    }
}

/// Steps that fold.
proof fn lemma_many_fits(
    w: RunStart,
    op: Operation,
    calls: Seq<PinnedCall>,
    xs: Seq<HloValue>,
    at: (int, int),
    to: Ty,
)
    requires
        !w.exact && is_alike(op, types_of(xs), at.1, to),
        forall|j: int| 0 <= j < xs.len() ==> fits(#[trigger] xs[j]),
        op is DotGeneral || op is Reduce || op is AllReduce,
    ensures
        fits(result(w, op, calls, xs, at, to)),
{
    reveal(result);
    let (v, e, x) = (result(w, op, calls, xs, at, to), to.element, xs[0]);
    assert(types_of(xs)[0] == x.ty && fits(x));
    assert forall|c: int, i: HloIndex| fits_type(v.ty.element, #[trigger] (v.at)(c, i)) by {
        if !float_format(e) {
            match op {
                Operation::Reduce { fold, dims } => {
                    let sizes = lengths(x.ty.shape, dims@);
                    let g = |k: int| (x.at)(c, woven(x.ty.shape.len(), dims@, unflat(sizes, k), i));
                    assert forall|k: int| fits_type(e, #[trigger] g(k)) by {
                        lemma_one_fits(x, c, woven(x.ty.shape.len(), dims@, unflat(sizes, k), i));
                    }
                    lemma_folded_fits(fold, e, g, volume(sizes));
                    reveal(reduce);
                },
                Operation::AllReduce { parts } => {
                    let g = |p: int| (x.at)(holder(w.chips as int, parts as int, c, p), i);
                    assert forall|p: int| fits_type(e, #[trigger] g(p)) by {
                        lemma_one_fits(x, holder(w.chips as int, parts as int, c, p), i);
                    }
                    lemma_folded_fits(Fold::Add, e, g, parts as int);
                    reveal(all_reduce);
                },
                Operation::DotGeneral { batch, contract } => {
                    let y = xs[1];
                    assert(fits(y));
                    let (rx, ry) = (x.ty.shape.len(), y.ty.shape.len());
                    let (dx, dy) = (
                        batch.first@ + contract.first@,
                        batch.second@ + contract.second@,
                    );
                    let sizes = lengths(x.ty.shape, contract.first@);
                    let n = batch.first@.len() as int;
                    let m = n + left_of(rx, dx).len();
                    let g = |k: int|
                        two(
                            BinaryOperation::Multiply,
                            e,
                            (x.at)(
                                c,
                                woven(rx, dx, i.take(n) + unflat(sizes, k), i.subrange(n, m)),
                            ),
                            (y.at)(c, woven(ry, dy, i.take(n) + unflat(sizes, k), i.skip(m))),
                        );
                    assert forall|k: int| fits_type(e, #[trigger] g(k)) by {
                        let (a, b) = (
                            woven(rx, dx, i.take(n) + unflat(sizes, k), i.subrange(n, m)),
                            woven(ry, dy, i.take(n) + unflat(sizes, k), i.skip(m)),
                        );
                        lemma_one_fits(x, c, a);
                        lemma_one_fits(y, c, b);
                        lemma_product_fits(e, (x.at)(c, a), (y.at)(c, b));
                    }
                    lemma_folded_fits(Fold::Add, e, g, volume(sizes));
                    reveal(dot);
                },
                _ => {},
            }
        } else {
            reveal(reduce);
            reveal(all_reduce);
            reveal(dot);
        }
    }
    reveal(fits);
}

/// The three steps by which a token is drawn: a number is a float, of which nothing is said here;
/// a key is known only of a number, and a front only where floats are.
proof fn lemma_drawn_fits(
    w: RunStart,
    op: Operation,
    calls: Seq<PinnedCall>,
    xs: Seq<HloValue>,
    at: (int, int),
    to: Ty,
)
    requires
        !w.exact && is_alike(op, types_of(xs), at.1, to),
        forall|j: int| 0 <= j < xs.len() ==> fits(#[trigger] xs[j]),
        op is Luck || op is RankKey || op is Front,
    ensures
        fits(result(w, op, calls, xs, at, to)),
{
    reveal(result);
    let e = to.element;
    match op {
        Operation::Luck => {
            let g = |c: int, i: HloIndex| HloNum::Real((w.own.numbers)(at.0, c, i));
            lemma_made_fits(w, to, g);
        },
        Operation::RankKey { .. } => {
            let (x, bits) = (xs[0], xs[1]);
            let g = |c: int, i: HloIndex|
                ranked_by_bits((x.at)(c, i), x.ty.element, (bits.at)(c, i));
            assert forall|c: int, i: HloIndex| fits_type(e, #[trigger] g(c, i)) by {
                lemma_one_fits(x, c, i);
                reveal(ranked_by_bits);
            }
            lemma_made_fits(w, to, g);
        },
        Operation::Front { bits } => {
            let of = (xs[0], xs[1], xs[2], xs[3]);
            let g = |c: int, i: HloIndex| front_of(w, bits as int, of, (c, i));
            assert forall|c: int, i: HloIndex| fits_type(e, #[trigger] g(c, i)) by {
                reveal(front_of);
            }
            lemma_made_fits(w, to, g);
        },
        _ => {},
    }
}

/// **What one step gives fits**, if what it reads does; a conversion's does whatever it reads.
pub(crate) proof fn lemma_step_fits(
    w: RunStart,
    op: Operation,
    calls: Seq<PinnedCall>,
    xs: Seq<HloValue>,
    at: (int, int),
    to: Ty,
)
    requires
        !w.exact && kernels_fit(w.kernels) && is_alike(op, types_of(xs), at.1, to),
        op is Convert || forall|j: int| 0 <= j < xs.len() ==> fits(#[trigger] xs[j]),
        !(op is ChipIndex),
    ensures
        fits(result(w, op, calls, xs, at, to)),
{
    match op {
        Operation::Call { call } => {
            let k = calls[call as int].kernel();
            let g = (w.kernels)(k, xs, at.1);
            assert forall|c: int, i: HloIndex| !float_format(to.element) implies fits_type(
                to.element,
                #[trigger] g(c, i),
            ) by {
                reveal(kernels_fit);
            }
            reveal(result);
            lemma_made_fits(w, to, g);
        },
        Operation::PutRows | Operation::PutRowsAllDiffer => lemma_put_fits(
            w,
            op,
            calls,
            xs,
            at,
            to,
        ),
        Operation::DotGeneral { .. } | Operation::Reduce { .. } | Operation::AllReduce { .. } => {
            lemma_many_fits(w, op, calls, xs, at, to)
        },
        Operation::Reshape
        | Operation::Barrier
        | Operation::Transpose { .. }
        | Operation::BroadcastInDim { .. }
        | Operation::Slice { .. }
        | Operation::Concatenate { .. }
        | Operation::TakeRows
        | Operation::TakeAlong
        | Operation::SortDescending
        | Operation::AllGather(_)
        | Operation::AllToAll { .. } => lemma_moved_fits(w, op, calls, xs, at, to),
        Operation::Luck | Operation::RankKey { .. } | Operation::Front { .. } => {
            lemma_drawn_fits(w, op, calls, xs, at, to)
        },
        _ => lemma_each_fits(w, op, calls, xs, at, to),
    }
}

/// What a step gives is of the type that it names.
pub(crate) proof fn lemma_type_of(
    w: RunStart,
    op: Operation,
    calls: Seq<PinnedCall>,
    xs: Seq<HloValue>,
    at: (int, int),
    to: Ty,
)
    ensures
        result(w, op, calls, xs, at, to).ty == to,
{
    reveal(result);
    reveal(select);
    reveal(take_along);
    reveal(put_rows);
    reveal(put_rows_all_differ);
    reveal(dot);
    reveal(reduce);
    reveal(sorted);
    reveal(all_reduce);
    reveal(all_gather);
    reveal(all_to_all);
}

// ---------------------------------------------------------------- All steps
/// Which values are the chip's own number.
pub(crate) open spec fn chips_own(inputs: nat, steps: Seq<Instruction>) -> Seq<bool>
    decreases steps.len(),
{
    if steps.len() == 0 {
        Seq::new(inputs, |i: int| false)
    } else {
        chips_own(inputs, steps.drop_last()) + Seq::new(
            steps.last().results@.len(),
            |k: int| steps.last().op is ChipIndex,
        )
    }
}

/// One step is as [`is_alike`] asks, of values that are there, and reads no chip's own number
/// unless it converts.
pub(crate) open spec fn step_alike(before: Seq<Ty>, own: Seq<bool>, s: Instruction) -> bool {
    let xs = Seq::new(s.operands@.len(), |j: int| before[s.operands@[j].0 as int]);
    &&& forall|j: int|
        0 <= j < s.operands@.len() ==> (#[trigger] s.operands@[j]).0 < before.len() && (
        s.op is Convert || !own[s.operands@[j].0 as int])
    &&& forall|k: int|
        0 <= k < s.results@.len() ==> is_alike(s.op, xs, k, (#[trigger] s.results@[k]).spec())
}

/// **Each step is.** A module that the emitter makes is of this form, and running code asks it.
pub(crate) open spec fn all_alike(inputs: Seq<Ty>, steps: Seq<Instruction>) -> bool
    decreases steps.len(),
{
    steps.len() == 0 || {
        let front = steps.drop_last();
        all_alike(inputs, front) && step_alike(
            types_made(inputs, front),
            chips_own(inputs.len(), front),
            steps.last(),
        )
    }
}

/// What the run was given for inputs of integers fits.
#[verifier::opaque]
pub(crate) open spec fn inputs_fit(w: RunStart, inputs: Seq<Ty>) -> bool {
    forall|v: int, c: int, i: HloIndex|
        0 <= v < inputs.len() && !float_format(inputs[v].element) ==> fits_type(
            inputs[v].element,
            #[trigger] w.inputs[v](c, i),
        )
}

/// What a step reads.
pub(crate) open spec fn read_of(s: Instruction, before: Seq<HloValue>) -> Seq<HloValue> {
    Seq::new(s.operands@.len(), |j: int| before[s.operands@[j].0 as int])
}

/// Result `k` of a step fits, if what is before it does.
proof fn lemma_result_fits(
    w: RunStart,
    calls: Seq<PinnedCall>,
    s: Instruction,
    before: Seq<HloValue>,
    (types, own): (Seq<Ty>, Seq<bool>),
    k: int,
)
    requires
        !w.exact && kernels_fit(w.kernels) && step_alike(types, own, s),
        before.len() == types.len() && own.len() == types.len() && 0 <= k < s.results@.len(),
        forall|v: int|
            0 <= v < types.len() ==> (#[trigger] before[v]).ty == types[v] && (own[v] || fits(
                before[v],
            )),
    ensures
        ({
            let to = s.results@[k].spec();
            let v = result(w, s.op, calls, read_of(s, before), (before.len() as int, k), to);
            v.ty == to && (s.op is ChipIndex || fits(v))
        }),
{
    let (xs, to, at) = (read_of(s, before), s.results@[k].spec(), (before.len() as int, k));
    lemma_type_of(w, s.op, calls, xs, at, to);
    if !(s.op is ChipIndex) {
        let kinds = Seq::new(s.operands@.len(), |j: int| types[s.operands@[j].0 as int]);
        assert(types_of(xs) =~= kinds) by {
            assert forall|j: int| 0 <= j < s.operands@.len() implies (#[trigger] xs[j]).ty
                == types[s.operands@[j].0 as int] by {
                assert(s.operands@[j].0 < types.len());
            }
        }
        assert(is_alike(s.op, types_of(xs), k, to));
        if !(s.op is Convert) {
            assert forall|j: int| 0 <= j < xs.len() implies fits(#[trigger] xs[j]) by {
                assert(s.operands@[j].0 < types.len() && !own[s.operands@[j].0 as int]);
            }
        }
        lemma_step_fits(w, s.op, calls, xs, at, to);
    }
}

/// **Every value of the module fits**, but for a chip's own number, in a run that says nothing of
/// floats; and each is of the type that its step names.
pub(crate) proof fn lemma_values_fit(
    w: RunStart,
    inputs: Seq<Ty>,
    calls: Seq<PinnedCall>,
    steps: Seq<Instruction>,
)
    requires
        !w.exact && kernels_fit(w.kernels) && inputs_fit(w, inputs),
        all_alike(inputs, steps),
    ensures
        values(w, inputs, calls, steps).len() == types_made(inputs, steps).len(),
        chips_own(inputs.len(), steps).len() == types_made(inputs, steps).len(),
        forall|v: int|
            0 <= v < types_made(inputs, steps).len() ==> (#[trigger] values(
                w,
                inputs,
                calls,
                steps,
            )[v]).ty == types_made(inputs, steps)[v] && (chips_own(inputs.len(), steps)[v] || fits(
                values(w, inputs, calls, steps)[v],
            )),
    decreases steps.len(),
{
    let all = values(w, inputs, calls, steps);
    reveal(values);
    if steps.len() == 0 {
        assert forall|v: int| 0 <= v < inputs.len() implies fits(#[trigger] all[v]) by {
            reveal(inputs_fit);
            lemma_made_fits(w, inputs[v], w.inputs[v]);
        }
    } else {
        let (front, s) = (steps.drop_last(), steps.last());
        lemma_values_fit(w, inputs, calls, front);
        let before = values(w, inputs, calls, front);
        let (types, own) = (types_made(inputs, front), chips_own(inputs.len(), front));
        assert(step_alike(types, own, s));
        assert forall|k: int| 0 <= k < s.results@.len() implies {
            let v = #[trigger] all[before.len() + k];
            v.ty == s.results@[k].spec() && (s.op is ChipIndex || fits(v))
        } by {
            assert(all[before.len() + k] == result(
                w,
                s.op,
                calls,
                read_of(s, before),
                (before.len() as int, k),
                s.results@[k].spec(),
            ));
            lemma_result_fits(w, calls, s, before, (types, own), k);
        }
        let n = before.len() as int;
        assert forall|v: int| 0 <= v < types_made(inputs, steps).len() implies (
        #[trigger] all[v]).ty == types_made(inputs, steps)[v] && (chips_own(inputs.len(), steps)[v]
            || fits(all[v])) by {
            if v < n {
                assert(all[v] == before[v]);
            } else {
                assert(all[n + (v - n)] == all[v]);
            }
        }
    }
}

} // verus!
