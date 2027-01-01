//! **What an operator's lowering owes** (`lowers`): given its operands as arrays, each item's row
//! of the array that it makes is the operator's exact value on that item's tensors, on every chip.
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
use crate::meaning::num::HloNum;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::*;
use crate::meaning::{HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// A member of an item's list: the numbers of one tensor, as the program has them. Two members may
/// be of different lengths.
#[verifier::ext_equal]
pub ghost struct TensorNumbers {
    /// The numbers, in order.
    pub numbers: Seq<HloNum>,
}

impl TensorNumbers {
    /// How many numbers it has.
    #[verifier::inline]
    // verus-lint: allow(no-new-open-spec): a field's length by a short name
    pub open spec fn len(self) -> nat {
        self.numbers.len()
    }

    /// Number `e` of it.
    #[verifier::inline]
    // verus-lint: allow(no-new-open-spec): a field's element by a short name
    pub open spec fn get(self, e: int) -> HloNum {
        self.numbers[e]
    }
}

/// The `n` numbers that `at` names.
#[verifier::inline]
// verus-lint: allow(no-new-open-spec): a member by a short name
pub open spec fn numbers_at(n: nat, at: spec_fn(int) -> HloNum) -> TensorNumbers {
    TensorNumbers { numbers: Seq::new(n, at) }
}

/// A list of members for each item: in run `w`, on chip `c`, for item `i`. Two items may have lists
/// of different lengths.
pub type ListMeaning = spec_fn(RunStart, int, int) -> Seq<TensorNumbers>;

/// An operand of an operator, as [`crate::emit::OperatorInput`], by what it is and not by its
/// number.
pub ghost enum OperandMeaning {
    /// Each item's own: row `i` for item `i`.
    Rows(HloMeaning),
    /// The same for all items, as its array lies.
    Flat(HloMeaning),
    /// Each item's own list, one tensor a member, of numbers of this type: the keys at all
    /// positions of the row's request.
    List(Element, ListMeaning),
}

/// **The element is known**, as its type has numbers: in an array of floats a real number, in one
/// of integers an integer. An integer in an array of floats is no known number. The bits of a float
/// that came from memory are the integer that they are, and not the float: a node's value is taken
/// behind the cast. Bits that the program made of a float (`HloNum::Held`) are not known.
// verus-lint: allow(no-new-open-spec): the statement of a lowering, which each operator's proof unfolds
pub open spec fn is_known(e: Element, n: HloNum) -> bool {
    if float_format(e) {
        n is Real
    } else {
        n is Int
    }
}

/// The number that an element is; 0 for one that is not known, so that a caller first asks
/// `is_row`.
// verus-lint: allow(no-new-open-spec): the statement of a lowering, which each operator's proof unfolds
pub open spec fn real_of(n: HloNum) -> real {
    match n {
        HloNum::Real(r) => r,
        HloNum::Int(k) => k as real,
        _ => 0real,
    }
}

/// The element of row `i` at `e`.
// verus-lint: allow(no-new-open-spec): the statement of a lowering, which each operator's proof unfolds
pub open spec fn cell(v: HloValue, c: int, i: int, e: int) -> HloNum {
    (v.at)(c, seq![i, e])
}

/// Row `i` that chip `c` has of the value.
#[verifier::opaque]
pub open spec fn row_of(v: HloValue, c: int, i: int) -> Tensor {
    Seq::new(v.ty.shape[1] as nat, |e: int| real_of(cell(v, c, i, e)))
}

/// Each element of that row is known.
#[verifier::opaque]
pub open spec fn is_row(v: HloValue, c: int, i: int) -> bool {
    v.ty.shape.len() == 2 && forall|e: int|
        0 <= e < v.ty.shape[1] ==> is_known(v.ty.element, #[trigger] cell(v, c, i, e))
}

/// All that chip `c` has of the value, row-major.
#[verifier::opaque]
pub open spec fn flat_of(v: HloValue, c: int) -> Tensor {
    Seq::new(volume(v.ty.shape) as nat, |x: int| real_of((v.at)(c, unflat(v.ty.shape, x))))
}

/// Each element of it is known.
#[verifier::opaque]
pub open spec fn is_flat(v: HloValue, c: int) -> bool {
    volume(v.ty.shape) >= 0 && forall|x: int|
        0 <= x < volume(v.ty.shape) ==> is_known(
            v.ty.element,
            #[trigger] (v.at)(c, unflat(v.ty.shape, x)),
        )
}

/// Each number of the list is known, as one of type `of`.
#[verifier::opaque]
pub open spec fn is_list(of: Element, l: Seq<TensorNumbers>) -> bool {
    forall|j: int, e: int|
        0 <= j < l.len() && 0 <= e < l[j].len() ==> is_known(of, #[trigger] l[j].get(e))
}

/// The list's tensors.
#[verifier::opaque]
pub open spec fn list_of(l: Seq<TensorNumbers>) -> Seq<Tensor> {
    Seq::new(l.len(), |j: int| Seq::new(l[j].len(), |e: int| real_of(l[j].get(e))))
}

/// The one tensor that an operand is to item `i` on chip `c`, if every element is known. A list is
/// no one tensor (`tensors_at`).
#[verifier::opaque]
pub open spec fn tensor_of(x: OperandMeaning, w: RunStart, c: int, i: int) -> Option<Tensor> {
    match x {
        OperandMeaning::Rows(m) => if is_row(m(w), c, i) {
            Some(row_of(m(w), c, i))
        } else {
            None
        },
        OperandMeaning::Flat(m) => if is_flat(m(w), c) {
            Some(flat_of(m(w), c))
        } else {
            None
        },
        OperandMeaning::List(..) => None,
    }
}

/// The tensors that an operand is to item `i` on chip `c`, if every element is known: one of rows
/// or of a flat array, a list's all.
#[verifier::opaque]
pub open spec fn tensors_at(x: OperandMeaning, w: RunStart, c: int, i: int) -> Option<Seq<Tensor>> {
    match x {
        OperandMeaning::List(of, l) => if is_list(of, l(w, c, i)) {
            Some(list_of(l(w, c, i)))
        } else {
            None
        },
        _ => match tensor_of(x, w, c, i) {
            Some(t) => Some(seq![t]),
            None => None,
        },
    }
}

/// Every operand is known to item `i`.
#[verifier::opaque]
pub open spec fn all_known(xs: Seq<OperandMeaning>, w: RunStart, c: int, i: int) -> bool {
    forall|a: int|
        #![trigger tensor_of(xs[a], w, c, i)]
        #![trigger tensors_at(xs[a], w, c, i)]
        0 <= a < xs.len() ==> tensors_at(xs[a], w, c, i) is Some
}

/// In every run the value has this type.
#[verifier::opaque]
pub open spec fn typed_as(m: HloMeaning, to: Ty) -> bool {
    forall|w: RunStart| (#[trigger] m(w)).ty == to
}

/// The operands as an operator takes them.
// verus-lint: allow(no-new-open-spec): the statement of a lowering, which each operator's proof unfolds
pub open spec fn tensors_of(xs: Seq<OperandMeaning>, w: RunStart, c: int, i: int) -> Seq<
    Seq<Tensor>,
> {
    Seq::new(xs.len(), |a: int| tensors_at(xs[a], w, c, i)->0)
}

/// Item `i`'s row of `out` on chip `c` is the exact value of operator `A` on its tensors, if the
/// operator has one.
#[verifier::opaque]
pub open spec fn lowers_at<A: OpSpec>(
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    out: HloMeaning,
    w: RunStart,
    c: int,
    i: int,
) -> bool {
    all_known(xs, w, c, i) ==> match A::exact(words, tensors_of(xs, w, c, i)) {
        Some(t) => is_row(out(w), c, i) && row_of(out(w), c, i) == t,
        None => true,
    }
}

/// **`out` is operator `A` with these words of `xs`, for each of `rows` items on each chip**, over
/// the exact reals. It is what an operator's proof shows of the value that its lowering returns.
#[verifier::opaque]
pub open spec fn lowers<A: OpSpec>(
    words: Seq<nat>,
    rows: int,
    xs: Seq<OperandMeaning>,
    out: HloMeaning,
) -> bool {
    forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows ==> #[trigger] lowers_at::<A>(
            words,
            xs,
            out,
            w,
            c,
            i,
        )
}

} // verus!
