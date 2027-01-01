//! **An operator over the parts that the chips have**, one part a chip, in the chips' order: that
//! the sum over the chips is `coral/add` of them, and that the parts one behind the other are
//! `coral/concat` of them. A part is what the chip has, however it came to it.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::layout::Cut;
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::*,
    indices::lemma_folded_sum,
    outputs::{has_row, is_number},
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_empty, lemma_sum_range_last, sum_range};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_index_digits, lemma_row, lemma_split_digits, row};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    copy::{concat_exact, pieces_at, width_upto},
    linear::{add_exact, Add},
    places::{by_row, lemma_by_row_at, lemma_by_row_len},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_div_by_self,
    mul::{lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way},
};
use vstd::prelude::*;

verus! {

/// Item `i`'s row on each chip, in the chips' order, as an operator takes them.
pub(crate) open spec fn parts_of(x: HloMeaning, w: RunStart, i: int) -> Seq<Seq<Tensor>> {
    Seq::new(w.chips, |p: int| seq![row_of(x(w), p, i)])
}

/// Every chip knows its part of item `i`.
#[verifier::opaque]
pub(crate) open spec fn parts_known(x: HloMeaning, w: RunStart, i: int) -> bool {
    forall|p: int| 0 <= p < w.chips ==> #[trigger] is_row(x(w), p, i)
}

/// Item `i`'s row of `out` on chip `c` is the exact value of operator `A` on all chips' parts, if
/// the operator has one. The value does not name `c`: it is one on all chips.
#[verifier::opaque]
pub(crate) open spec fn joins_at<A: OpSpec>(
    words: Seq<nat>,
    x: HloMeaning,
    out: HloMeaning,
    w: RunStart,
    c: int,
    i: int,
) -> bool {
    parts_known(x, w, i) ==> match A::exact(words, parts_of(x, w, i)) {
        Some(t) => is_row(out(w), c, i) && row_of(out(w), c, i) == t,
        None => true,
    }
}

/// **`out` is, on each of `chips` chips and for each of `rows` items, operator `A` with these words
/// of the parts `x`**, of which chip `p` has the one that is operand `p`. It is what `lowers` is
/// where a chip has all operands.
#[verifier::opaque]
pub(crate) open spec fn joins<A: OpSpec>(
    words: Seq<nat>,
    chips: int,
    rows: int,
    x: HloMeaning,
    out: HloMeaning,
) -> bool {
    forall|w: RunStart, c: int, i: int|
        w.exact && w.chips == chips && 0 <= c < chips && 0 <= i < rows ==> #[trigger] joins_at::<A>(
            words,
            x,
            out,
            w,
            c,
            i,
        )
}

/// Two chips have the same row of a join.
pub(crate) proof fn lemma_one_on_all_chips<A: OpSpec>(
    words: Seq<nat>,
    x: HloMeaning,
    out: HloMeaning,
    w: RunStart,
    chips: (int, int),
    i: int,
)
    requires
        joins_at::<A>(words, x, out, w, chips.0, i),
        joins_at::<A>(words, x, out, w, chips.1, i),
        parts_known(x, w, i),
        A::exact(words, parts_of(x, w, i)) is Some,
    ensures
        row_of(out(w), chips.0, i) == row_of(out(w), chips.1, i),
{
    reveal(joins_at);
}

/// `y` is the sum of the parts `x` over all `chips` chips: by a call, or `x` itself where there is
/// one chip.
pub(crate) open spec fn summed(y: HloMeaning, x: HloMeaning, chips: int, to: Ty) -> bool {
    if chips == 1 {
        y == x
    } else {
        y == means::all_reduce(chips, x, to)
    }
}

/// Where there are as many parts as chips, chip `p` has part `p`.
proof fn lemma_own_part(chips: int, c: int, p: int)
    requires
        chips > 0,
    ensures
        holder(chips, chips, c, p) == p,
{
    lemma_div_by_self(chips);
    assert(c % 1 == 0);
}

/// One element of the sum.
pub(crate) proof fn lemma_summed(
    y: HloMeaning,
    x: HloMeaning,
    to: Ty,
    w: RunStart,
    c: int,
    at: HloIndex,
    f: spec_fn(int) -> real,
)
    requires
        w.exact,
        0 <= c < w.chips,
        float_format(to.element),
        summed(y, x, w.chips as int, to),
        forall|p: int| 0 <= p < w.chips ==> (#[trigger] (x(w).at)(p, at)) == HloNum::Real(f(p)),
    ensures
        (y(w).at)(c, at) == HloNum::Real(sum_range(f, 0, w.chips as int)),
{
    let n = w.chips as int;
    if n == 1 {
        assert((x(w).at)(0, at) == HloNum::Real(f(0)));
        lemma_sum_range_empty(f, 0, 0);
        lemma_sum_range_last(f, 0, 1);
    } else {
        let v = x(w);
        let g = |p: int| (v.at)(holder(w.chips as int, n, c, p), at);
        assert forall|p: int| 0 <= p < n implies #[trigger] g(p) == HloNum::Real(f(p)) by {
            lemma_own_part(n, c, p);
            assert((v.at)(p, at) == HloNum::Real(f(p)));
        }
        lemma_folded_sum(to.element, g, f, n);
        reveal(all_reduce);
    }
}

/// The values of a sum over the chips, in their order.
pub ghost struct SummedValues {
    /// The parts, as they are given.
    pub x: HloMeaning,
    /// The parts in the format that they are added in.
    pub same: HloMeaning,
    /// Their sum.
    pub sum: HloMeaning,
    /// The sum in the format that it is stored in.
    pub out: HloMeaning,
}

/// **A barrier keeps the numbers of floats.** Of the bits of a float nothing is said, here as where
/// one is moved.
pub(crate) proof fn lemma_barrier(x: HloMeaning, to: Ty)
    requires
        typed_as(x, to) && float_format(to.element),
    ensures
        same_numbers(means::barrier(x, to), x),
{
    reveal(typed_as);
    reveal(same_numbers);
}

/// **The sum over the chips is `coral/add` on the parts.**
pub(crate) proof fn lemma_sum_over_chips(
    words: Seq<nat>,
    chips: int,
    v: SummedValues,
    given: Ty,
    to: Ty,
    stored: Ty,
)
    requires
        words.len() == 3 && words[1] == chips,
        float_format(to.element) && to.shape.len() == 2 && to.shape[1] == words[0],
        typed_as(v.x, given) && given.shape == to.shape,
        typed_as(v.sum, to),
        typed_as(v.out, stored) && stored.shape == to.shape && float_format(stored.element),
        same_numbers(v.same, v.x),
        summed(v.sum, v.same, chips, to),
        same_numbers(v.out, v.sum),
    ensures
        joins::<Add>(words, chips, to.shape[0] as int, v.x, v.out),
{
    reveal(joins);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && w.chips == chips && 0 <= c < chips && 0 <= i
            < to.shape[0] implies #[trigger] joins_at::<Add>(words, v.x, v.out, w, c, i) by {
        reveal(joins_at);
        reveal(add_exact);
        let ins = parts_of(v.x, w, i);
        if parts_known(v.x, w, i) && add_exact(words, ins) is Some {
            let want = add_exact(words, ins)->0;
            assert((v.x)(w).ty.shape == to.shape && (v.out)(w).ty == stored && (v.sum)(w).ty == to)
                by {
                reveal(typed_as);
            }
            assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell((v.out)(w), c, i, e)
                == HloNum::Real(want[e]) by {
                let f = |k: int| ins[k][0][e];
                let at = seq![i, e];
                assert forall|p: int| 0 <= p < w.chips implies (#[trigger] ((v.same)(w).at)(p, at))
                    == HloNum::Real(f(p)) by {
                    reveal(parts_known);
                    assert(is_row((v.x)(w), p, i));
                    reveal(is_row);
                    reveal(row_of);
                    assert(is_known((v.x)(w).ty.element, cell((v.x)(w), p, i, e)));
                    reveal(same_numbers);
                }
                lemma_summed(v.sum, v.same, to, w, c, at, f);
                reveal(same_numbers);
            }
            lemma_row_is((v.out)(w), c, i, want);
        }
    }
}

// ---------------------------------------------------------------- One behind the other
/// **Each row of `out` is the chips' rows of `own` elements one behind the other**, in the chips'
/// order: number `q` of chip `p`'s part, whatever it is, stands on every chip at `p * own + q`. Of
/// integers it is said in both readings, so of the bits of a number too.
#[verifier::opaque]
pub(crate) open spec fn in_order(out: HloMeaning, x: HloMeaning, chips: int, own: int) -> bool {
    forall|w: RunStart, c: int, i: int, p: int, q: int|
        (w.exact || !float_format(x(w).ty.element)) && w.chips == chips && 0 <= c < chips && 0 <= p
            < chips && 0 <= q < own ==> #[trigger] cell(out(w), c, i, p * own + q)
            == #[trigger] cell(x(w), p, i, q)
}

/// The parts of an item as an operator takes them.
pub(crate) open spec fn each_alone(parts: Seq<Tensor>) -> Seq<Seq<Tensor>> {
    parts.map_values(|t: Tensor| seq![t])
}

/// **`out` is `coral/concat` of the parts**: where chip `p` has the numbers `parts[p]` of an item
/// in format `f`, as floats or as their bits, every chip has the operator's value of them, in the
/// same form.
#[verifier::opaque]
pub(crate) open spec fn concats(
    words: Seq<nat>,
    chips: int,
    rows: int,
    x: HloMeaning,
    out: HloMeaning,
) -> bool {
    forall|w: RunStart, c: int, i: int, f: Element, parts: Seq<Tensor>|
        #![trigger has_row(out(w), c, i, f, concat_exact(words, each_alone(parts))->0)]
        w.exact && w.chips == chips && 0 <= c < chips && 0 <= i < rows && parts.len() == chips && (
        forall|p: int| 0 <= p < chips ==> #[trigger] has_row(x(w), p, i, f, parts[p]))
            && concat_exact(words, each_alone(parts)) is Some ==> has_row(
            out(w),
            c,
            i,
            f,
            concat_exact(words, each_alone(parts))->0,
        )
}

/// `y` is the parts `x` of all chips one behind the other: by a call, or `x` itself where there is
/// one chip.
pub(crate) open spec fn gathered(y: HloMeaning, x: HloMeaning, chips: u64, to: Ty) -> bool {
    if chips == 1 {
        y == x
    } else {
        y == means::all_gather(Cut { axis: 1, parts: chips }, x, to)
    }
}

/// What the call makes is in order.
pub(crate) proof fn lemma_gathered(y: HloMeaning, x: HloMeaning, chips: u64, given: Ty, to: Ty)
    requires
        typed_as(x, given) && given.shape.len() == 2 && given.element == to.element,
        gathered(y, x, chips, to),
    ensures
        in_order(y, x, chips as int, given.shape[1] as int),
{
    reveal(in_order);
    let (n, own) = (chips as int, given.shape[1] as int);
    assert forall|w: RunStart, c: int, i: int, p: int, q: int|
        (w.exact || !float_format(x(w).ty.element)) && w.chips == n && 0 <= c < n && 0 <= p < n && 0
            <= q < own implies #[trigger] cell(y(w), c, i, p * own + q) == #[trigger] cell(
        x(w),
        p,
        i,
        q,
    ) by {
        reveal(typed_as);
        assert(x(w).ty == given);
        if n == 1 {
            assert(p == 0 && 0 * own + q == q);
        } else {
            reveal(all_gather);
            lemma_split_digits(p as nat, q as nat, own as nat);
            lemma_own_part(n, c, p);
            assert(seq![i, p * own + q].update(1, q) =~= seq![i, q]);
        }
    }
}

/// Rows of one length one behind the other.
proof fn lemma_equal_behind(parts: Seq<Tensor>, own: nat)
    requires
        forall|p: int| 0 <= p < parts.len() ==> (#[trigger] parts[p]).len() == own,
    ensures
        parts.flatten().len() == parts.len() * own,
        forall|p: int, q: int|
            0 <= p < parts.len() && 0 <= q < own ==> parts.flatten()[p * own + q]
                == #[trigger] parts[p][q],
    decreases parts.len(),
{
    if parts.len() == 0 {
        assert(parts.flatten().len() == 0);
    } else {
        let (n, first, last) = ((parts.len() - 1) as nat, parts.drop_last(), parts.last());
        assert forall|p: int| 0 <= p < first.len() implies (#[trigger] first[p]).len() == own by {
            assert(first[p] == parts[p]);
        }
        lemma_equal_behind(first, own);
        first.lemma_flatten_push(last);
        assert(first.push(last) =~= parts);
        lemma_mul_is_distributive_add_other_way(own as int, n as int, 1);
        assert forall|p: int, q: int| 0 <= p < parts.len() && 0 <= q < own implies parts.flatten()[p
            * own + q] == #[trigger] parts[p][q] by {
            if p < n {
                lemma_digits(p as nat, n, q as nat, own);
                assert(first[p][q] == parts[p][q]);
            }
        }
    }
}

/// So many equal widths, from the second word on.
proof fn lemma_equal_widths(words: Seq<nat>, own: nat, k: nat)
    requires
        k < words.len(),
        forall|j: int| 1 <= j < words.len() ==> #[trigger] words[j] == own,
    ensures
        width_upto(words, k) == k * own,
    decreases k,
{
    if k > 0 {
        lemma_equal_widths(words, own, (k - 1) as nat);
        lemma_mul_is_distributive_add_other_way(own as int, k - 1, 1);
    }
}

/// The operator's value where each part is one place of one width: the parts one behind the other.
proof fn lemma_one_place(words: Seq<nat>, parts: Seq<Tensor>, own: nat)
    requires
        words.len() == parts.len() + 1 && words[0] == 1,
        forall|j: int| 1 <= j < words.len() ==> #[trigger] words[j] == own,
        forall|p: int| 0 <= p < parts.len() ==> (#[trigger] parts[p]).len() == own,
        concat_exact(words, each_alone(parts)) is Some,
    ensures
        concat_exact(words, each_alone(parts))->0 == parts.flatten(),
{
    reveal(concat_exact);
    let (n, ins) = (parts.len(), each_alone(parts));
    let f = |p: nat| pieces_at(words, ins, p).flatten();
    lemma_equal_widths(words, own, n);
    lemma_equal_behind(parts, own);
    let width = width_upto(words, n);
    assert(pieces_at(words, ins, 0) =~= parts) by {
        assert forall|k: int| 0 <= k < n implies #[trigger] row(ins[k][0], words[k + 1], 0)
            == parts[k] by {
            assert(words[k + 1] == own);
            lemma_row(parts[k], 1, own, 0);
            assert(row(parts[k], own, 0) =~= parts[k]);
        }
    }
    lemma_by_row_len(1, width, f);
    let made = by_row(1, width, f);
    assert forall|e: int| 0 <= e < width implies #[trigger] made[e] == parts.flatten()[e] by {
        lemma_by_row_at(1, width, f, 0, e as nat);
    }
    assert(made =~= parts.flatten());
}

/// Of one number from each part the first is the first part's.
pub(crate) proof fn lemma_first_part(words: Seq<nat>, parts: Seq<Tensor>)
    requires
        words.len() == parts.len() + 1 && words[0] == 1 && 0 < parts.len(),
        forall|j: int| 1 <= j < words.len() ==> #[trigger] words[j] == 1,
        forall|p: int| 0 <= p < parts.len() ==> (#[trigger] parts[p]).len() == 1,
        concat_exact(words, each_alone(parts)) is Some,
    ensures
        concat_exact(words, each_alone(parts))->0.len() == parts.len(),
        concat_exact(words, each_alone(parts))->0[0] == parts[0][0],
{
    lemma_one_place(words, parts, 1);
    lemma_equal_behind(parts, 1);
    assert(0 * 1 + 0 == 0);
    assert(parts.flatten()[0] == parts[0][0]);
}

/// **What is in order is `coral/concat` of the parts.**
pub(crate) proof fn lemma_concats(
    words: Seq<nat>,
    chips: int,
    rows: int,
    v: (HloMeaning, HloMeaning),
    given: Ty,
    made: Ty,
)
    requires
        chips > 0,
        words.len() == chips + 1 && words[0] == 1,
        given.shape.len() == 2 && made.shape.len() == 2 && made.element == given.element,
        forall|j: int| 1 <= j < words.len() ==> #[trigger] words[j] == given.shape[1],
        made.shape[1] == given.shape[1] * chips,
        typed_as(v.0, given) && typed_as(v.1, made),
        in_order(v.1, v.0, chips, given.shape[1] as int),
    ensures
        concats(words, chips, rows, v.0, v.1),
{
    let (x, out, own) = (v.0, v.1, given.shape[1]);
    reveal(concats);
    assert forall|w: RunStart, c: int, i: int, f: Element, parts: Seq<Tensor>|
        #![trigger has_row(out(w), c, i, f, concat_exact(words, each_alone(parts))->0)]
        w.exact && w.chips == chips && 0 <= c < chips && 0 <= i < rows && parts.len() == chips && (
        forall|p: int| 0 <= p < chips ==> #[trigger] has_row(x(w), p, i, f, parts[p]))
            && concat_exact(words, each_alone(parts)) is Some implies has_row(
        out(w),
        c,
        i,
        f,
        concat_exact(words, each_alone(parts))->0,
    ) by {
        let want = parts.flatten();
        assert(x(w).ty == given && out(w).ty == made) by {
            reveal(typed_as);
        }
        assert forall|p: int| 0 <= p < parts.len() implies (#[trigger] parts[p]).len() == own by {
            assert(has_row(x(w), p, i, f, parts[p]));
            reveal(has_row);
        }
        lemma_one_place(words, parts, own as nat);
        lemma_equal_behind(parts, own as nat);
        lemma_mul_is_commutative(chips, own as int);
        assert forall|e: int| 0 <= e < want.len() implies is_number(
            #[trigger] cell(out(w), c, i, e),
            made.element,
            f,
            want[e],
        ) by {
            lemma_index_digits(e as nat, chips as nat, own as nat);
            let (p, q) = (e / own as int, e % own as int);
            assert(cell(out(w), c, i, p * own + q) == cell(x(w), p, i, q)) by {
                reveal(in_order);
            }
            assert(has_row(x(w), p, i, f, parts[p]));
            reveal(has_row);
            assert(want[p * own + q] == parts[p][q]);
        }
        reveal(has_row);
    }
}

} // verus!
