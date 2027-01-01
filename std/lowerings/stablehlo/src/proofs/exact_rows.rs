//! **The value of a node that no line of the text has** (`exact_rows`): the operator's own value,
//! of the operands that a chip has. Where the program computes several of the contract's nodes at
//! once, the ones between have no array; the contract speaks of each all the same, so the proof
//! gives it the value that the contract asks for, and what the program makes at the end is held
//! against that. No output may name such a node.
//!
//! It is unknown wherever an operand is, or where the operator has no value. So from a value that
//! is known all that it was made of is known too (`lemma_made_of_known`).
#[cfg(verus_keep_ghost)]
use crate::ir::{is_float, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::lemma_row_is, joins::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::{Meaning, ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// Rows of `length` numbers in f32.
pub(crate) open spec fn rows_of(rows: u64, length: nat) -> Ty {
    Ty { element: Element::F32, shape: seq![rows, length as u64] }
}

/// Number `e` of what there is.
pub(crate) open spec fn number_of(t: Option<Tensor>, e: int) -> HloNum {
    match t {
        Some(t) => HloNum::Real(t[e]),
        None => HloNum::Unknown,
    }
}

/// The operator's value of item `i`'s operands on chip `c`, if all are known and it has one.
pub(crate) open spec fn exact_at<A: OpSpec>(
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    w: RunStart,
    c: int,
    i: int,
) -> Option<Tensor> {
    if all_known(xs, w, c, i) {
        A::exact(words, tensors_of(xs, w, c, i))
    } else {
        None
    }
}

/// **The operator's value, on each chip of the operands that this chip has.**
pub(crate) open spec fn exact_rows<A: OpSpec>(
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    to: Ty,
) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: to,
            at: |c: int, i: HloIndex| number_of(exact_at::<A>(words, xs, w, c, i[0]), i[1]),
        }
}

/// The operator's value of the parts that the chips have, if every one is known.
pub(crate) open spec fn joined_at<A: OpSpec>(
    words: Seq<nat>,
    chips: int,
    x: HloMeaning,
    w: RunStart,
    i: int,
) -> Option<Tensor> {
    if w.chips == chips && parts_known(x, w, i) {
        A::exact(words, parts_of(x, w, i))
    } else {
        None
    }
}

/// **The operator's value of all chips' parts**, the same on every chip.
pub(crate) open spec fn exact_join<A: OpSpec>(
    words: Seq<nat>,
    chips: int,
    x: HloMeaning,
    to: Ty,
) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: to,
            at: |c: int, i: HloIndex| number_of(joined_at::<A>(words, chips, x, w, i[0]), i[1]),
        }
}

/// Where the operator has a value it is `length` numbers.
#[verifier::opaque]
pub(crate) open spec fn is_long<A: OpSpec>(words: Seq<nat>, length: nat) -> bool {
    forall|ins: Seq<Seq<Tensor>>|
        (#[trigger] A::exact(words, ins)) matches Some(t) ==> t.len() == length
}

/// **An operator that says its shapes says how long its value is.**
pub(crate) proof fn lemma_shaped_is_long<M: Meaning>(words: Seq<nat>)
    ensures
        is_long::<ShapedOp<M>>(words, M::gives(words)),
{
    reveal(is_long);
}

/// Row `i` of a value whose elements are those of `t`.
pub(crate) proof fn lemma_known_row(v: HloValue, c: int, i: int, t: Option<Tensor>, length: nat)
    requires
        v.ty.element is F32 && v.ty.shape.len() == 2 && v.ty.shape[1] == length,
        t is Some ==> t->0.len() == length,
        forall|e: int| #[trigger] cell(v, c, i, e) == number_of(t, e),
    ensures
        t is Some ==> is_row(v, c, i) && row_of(v, c, i) == t->0,
        is_row(v, c, i) && length > 0 ==> t is Some,
{
    if t is Some {
        lemma_row_is(v, c, i, t->0);
    } else if length > 0 {
        assert(cell(v, c, i, 0) is Unknown);
        reveal(is_row);
    }
}

/// **It is the lowering of its node**: nothing is left to show but where its operands are.
pub(crate) proof fn lemma_exact_lowers<A: OpSpec>(
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    rows: u64,
    length: nat,
)
    requires
        is_long::<A>(words, length),
        length <= u64::MAX,
    ensures
        lowers::<A>(words, rows as int, xs, exact_rows::<A>(words, xs, rows_of(rows, length))),
{
    let out = exact_rows::<A>(words, xs, rows_of(rows, length));
    reveal(lowers);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows implies #[trigger] lowers_at::<A>(
        words,
        xs,
        out,
        w,
        c,
        i,
    ) by {
        reveal(lowers_at);
        reveal(is_long);
        lemma_known_row(out(w), c, i, exact_at::<A>(words, xs, w, c, i), length);
    }
}

/// The same of a node that joins the chips.
pub(crate) proof fn lemma_exact_joins<A: OpSpec>(
    words: Seq<nat>,
    chips: int,
    x: HloMeaning,
    rows: u64,
    length: nat,
)
    requires
        is_long::<A>(words, length),
        length <= u64::MAX,
    ensures
        joins::<A>(
            words,
            chips,
            rows as int,
            x,
            exact_join::<A>(words, chips, x, rows_of(rows, length)),
        ),
{
    let out = exact_join::<A>(words, chips, x, rows_of(rows, length));
    reveal(joins);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && w.chips == chips && 0 <= c < chips && 0 <= i
            < rows implies #[trigger] joins_at::<A>(words, x, out, w, c, i) by {
        reveal(joins_at);
        reveal(is_long);
        lemma_known_row(out(w), c, i, joined_at::<A>(words, chips, x, w, i), length);
    }
}

/// **What is known was made of what is known**, and is the operator's value of it. A row of no
/// numbers says nothing, so there has to be one.
pub(crate) proof fn lemma_made_of_known<A: OpSpec>(
    words: Seq<nat>,
    xs: Seq<OperandMeaning>,
    rows: u64,
    length: nat,
    w: RunStart,
    c: int,
    i: int,
)
    requires
        is_long::<A>(words, length),
        0 < length <= u64::MAX,
        is_row(exact_rows::<A>(words, xs, rows_of(rows, length))(w), c, i),
    ensures
        all_known(xs, w, c, i),
        A::exact(words, tensors_of(xs, w, c, i)) == Some(
            row_of(exact_rows::<A>(words, xs, rows_of(rows, length))(w), c, i),
        ),
{
    reveal(tensors_at);
    let out = exact_rows::<A>(words, xs, rows_of(rows, length));
    reveal(is_long);
    lemma_known_row(out(w), c, i, exact_at::<A>(words, xs, w, c, i), length);
}

/// The same of all chips' parts.
pub(crate) proof fn lemma_joined_of_known<A: OpSpec>(
    words: Seq<nat>,
    chips: int,
    x: HloMeaning,
    (rows, length): (u64, nat),
    w: RunStart,
    (c, i): (int, int),
)
    requires
        is_long::<A>(words, length),
        0 < length <= u64::MAX,
        is_row(exact_join::<A>(words, chips, x, rows_of(rows, length))(w), c, i),
    ensures
        w.chips == chips && parts_known(x, w, i),
        A::exact(words, parts_of(x, w, i)) == Some(
            row_of(exact_join::<A>(words, chips, x, rows_of(rows, length))(w), c, i),
        ),
{
    let out = exact_join::<A>(words, chips, x, rows_of(rows, length));
    reveal(is_long);
    lemma_known_row(out(w), c, i, joined_at::<A>(words, chips, x, w, i), length);
}

// ---------------------------------------------------------------- Some numbers of an array
/// **The `n` numbers from number `first` on of an array all of whose elements are numbers.** Of an
/// array with one that is none it is unknown, also where that one stands elsewhere: the program
/// multiplies with the whole array.
pub(crate) open spec fn some_of(m: HloMeaning, first: nat, n: nat) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: Ty { element: m(w).ty.element, shape: seq![n as u64] },
            at: |c: int, i: HloIndex|
                if is_flat(m(w), c) {
                    (m(w).at)(c, unflat(m(w).ty.shape, first + i[0]))
                } else {
                    HloNum::Unknown
                },
        }
}

/// Where these are known the whole array is, and they are its numbers there.
pub(crate) proof fn lemma_some_of(m: HloMeaning, (first, n): (nat, nat), w: RunStart, c: int)
    requires
        0 < n <= u64::MAX,
        first + n <= volume(m(w).ty.shape),
        is_flat(some_of(m, first, n)(w), c),
    ensures
        is_flat(m(w), c),
        flat_of(some_of(m, first, n)(w), c) == flat_of(m(w), c).subrange(
            first as int,
            (first + n) as int,
        ),
{
    let v = some_of(m, first, n)(w);
    let s = seq![n as u64];
    assert(s.drop_last() =~= Seq::<u64>::empty());
    reveal_with_fuel(volume, 2);
    reveal_with_fuel(unflat, 2);
    assert(volume(s) == n);
    assert forall|k: int| 0 <= k < n implies #[trigger] unflat(s, k)[0] == k by {
        vstd::arithmetic::div_mod::lemma_small_mod(k as nat, n);
        assert(unflat(s, k) =~= seq![k]);
    }
    reveal(is_flat);
    assert(is_known(v.ty.element, (v.at)(c, unflat(s, 0))));
    assert(is_flat(m(w), c));
    reveal(flat_of);
    assert(flat_of(v, c) =~= flat_of(m(w), c).subrange(first as int, (first + n) as int)) by {
        assert forall|k: int| 0 <= k < n implies flat_of(v, c)[k] == #[trigger] flat_of(
            m(w),
            c,
        ).subrange(first as int, (first + n) as int)[k] by {
            assert(unflat(s, k)[0] == k);
        }
    }
}

} // verus!
