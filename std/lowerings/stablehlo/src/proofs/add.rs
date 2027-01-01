//! `coral/add`: what the lowering in [`crate::emit::dense`] adds up is the operator's sum.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_empty, lemma_sum_range_ext, lemma_sum_range_last, sum_range};
#[cfg(verus_keep_ghost)]
use coral_op_dense::linear::{add_exact, added, Add};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// Element `e` of row `i` of term `k`.
// verus-lint: allow(no-new-open-spec): the summand, which two proofs here name
pub open spec fn term(xs: Seq<HloMeaning>, w: RunStart, c: int, i: int, e: int) -> spec_fn(
    int,
) -> real {
    |k: int| real_of(cell(xs[k](w), c, i, e))
}

/// `sum` is the first `n` terms added up, wherever those are known.
#[verifier::opaque]
pub open spec fn adds_up(sum: HloMeaning, xs: Seq<HloMeaning>, n: int) -> bool {
    forall|w: RunStart, c: int, i: int, e: int|
        w.exact && (forall|k: int|
            0 <= k < n ==> is_known(xs[k](w).ty.element, #[trigger] cell(xs[k](w), c, i, e)))
            ==> #[trigger] cell(sum(w), c, i, e) == HloNum::Real(
            sum_range(term(xs, w, c, i, e), 0, n),
        )
}

/// The first term alone.
pub proof fn lemma_first(sum: HloMeaning, xs: Seq<HloMeaning>)
    requires
        xs.len() > 0,
        same_numbers(sum, xs[0]),
    ensures
        adds_up(sum, xs, 1),
{
    reveal(adds_up);
    reveal(same_numbers);
    assert forall|w: RunStart, c: int, i: int, e: int|
        w.exact && (forall|k: int|
            0 <= k < 1 ==> is_known(
                xs[k](w).ty.element,
                #[trigger] cell(xs[k](w), c, i, e),
            )) implies #[trigger] cell(sum(w), c, i, e) == HloNum::Real(
        sum_range(term(xs, w, c, i, e), 0, 1),
    ) by {
        assert(is_known(xs[0](w).ty.element, cell(xs[0](w), c, i, e)));
        lemma_sum_range_empty(term(xs, w, c, i, e), 0, 0);
        lemma_sum_range_last(term(xs, w, c, i, e), 0, 1);
    }
}

/// One term more.
pub proof fn lemma_next(sum: HloMeaning, x: HloMeaning, to: Ty, xs: Seq<HloMeaning>, n: int)
    requires
        0 < n < xs.len(),
        adds_up(sum, xs, n),
        same_numbers(x, xs[n]),
        float_format(to.element),
    ensures
        adds_up(means::binary(BinaryOperation::Add, sum, x, to), xs, n + 1),
{
    reveal(adds_up);
    reveal(same_numbers);
    let more = means::binary(BinaryOperation::Add, sum, x, to);
    assert forall|w: RunStart, c: int, i: int, e: int|
        w.exact && (forall|k: int|
            0 <= k < n + 1 ==> is_known(
                xs[k](w).ty.element,
                #[trigger] cell(xs[k](w), c, i, e),
            )) implies #[trigger] cell(more(w), c, i, e) == HloNum::Real(
        sum_range(term(xs, w, c, i, e), 0, n + 1),
    ) by {
        reveal(two);
        reveal(two_reals);
        assert(is_known(xs[n](w).ty.element, cell(xs[n](w), c, i, e)));
        assert(cell(sum(w), c, i, e) == HloNum::Real(sum_range(term(xs, w, c, i, e), 0, n)));
        lemma_sum_range_last(term(xs, w, c, i, e), 0, n + 1);
    }
}

/// The values of a step have the shape `[rows, length]`.
#[verifier::opaque]
pub open spec fn has_rows(m: HloMeaning, rows: u64, length: u64) -> bool {
    forall|w: RunStart| (#[trigger] m(w)).ty.shape == seq![rows, length]
}

/// The value is an array of floats, in every run.
#[verifier::opaque]
pub open spec fn in_floats(m: HloMeaning) -> bool {
    forall|w: RunStart| float_format((#[trigger] m(w)).ty.element)
}

/// The sum of the known terms is the operator's value, for one item.
proof fn lemma_add_at(
    words: Seq<nat>,
    xs: Seq<HloMeaning>,
    sum: HloMeaning,
    out: HloMeaning,
    w: RunStart,
    c: int,
    i: int,
)
    requires
        words.len() == 3,
        xs.len() == words[1],
        w.exact,
        adds_up(sum, xs, xs.len() as int),
        same_numbers(out, sum),
        float_format(sum(w).ty.element) && float_format(out(w).ty.element),
        out(w).ty.shape.len() == 2,
        out(w).ty.shape[1] == words[0],
        forall|k: int|
            0 <= k < xs.len() ==> (#[trigger] xs[k](w)).ty.shape.len() == 2 && xs[k](w).ty.shape[1]
                == words[0],
    ensures
        lowers_at::<Add>(
            words,
            xs.map_values(|x: HloMeaning| OperandMeaning::Rows(x)),
            out,
            w,
            c,
            i,
        ),
{
    reveal(tensors_at);
    let given = xs.map_values(|x: HloMeaning| OperandMeaning::Rows(x));
    let ins = tensors_of(given, w, c, i);
    let n = xs.len() as int;
    reveal(lowers_at);
    reveal(add_exact);
    if all_known(given, w, c, i) && add_exact(words, ins) is Some {
        reveal(all_known);
        reveal(tensor_of);
        assert forall|e: int| 0 <= e < words[0] implies #[trigger] cell(out(w), c, i, e)
            == HloNum::Real(added(ins, words[1], e)) by {
            let f = term(xs, w, c, i, e);
            let own = |k: int| ins[k][0][e];
            assert forall|k: int| 0 <= k < n implies is_known(
                xs[k](w).ty.element,
                #[trigger] cell(xs[k](w), c, i, e),
            ) && own(k) == f(k) by {
                assert(tensor_of(given[k], w, c, i) is Some);
                reveal(is_row);
                reveal(row_of);
            }
            assert(cell(sum(w), c, i, e) == HloNum::Real(sum_range(f, 0, n))) by {
                reveal(adds_up);
            }
            assert(cell(out(w), c, i, e) == cell(sum(w), c, i, e)) by {
                reveal(same_numbers);
            }
            assert forall|k: int| 0 <= k < n implies #[trigger] own(k) == f(k) by {
                assert(is_known(xs[k](w).ty.element, cell(xs[k](w), c, i, e)));
            }
            lemma_sum_range_ext(own, f, 0, n);
        }
        assert(is_row(out(w), c, i)) by {
            reveal(is_row);
        }
        assert(row_of(out(w), c, i) =~= add_exact(words, ins)->0) by {
            reveal(row_of);
        }
    }
}

/// **All terms added up are the operator's value.**
pub proof fn lemma_add(
    words: Seq<nat>,
    rows: u64,
    length: u64,
    xs: Seq<HloMeaning>,
    sum: HloMeaning,
    out: HloMeaning,
)
    requires
        words.len() == 3,
        words[0] == length,
        words[1] == xs.len(),
        adds_up(sum, xs, xs.len() as int),
        same_numbers(out, sum),
        in_floats(sum) && in_floats(out),
        has_rows(out, rows, length),
        forall|k: int| 0 <= k < xs.len() ==> has_rows(#[trigger] xs[k], rows, length),
    ensures
        lowers::<Add>(
            words,
            rows as int,
            xs.map_values(|x: HloMeaning| OperandMeaning::Rows(x)),
            out,
        ),
{
    reveal(lowers);
    let given = xs.map_values(|x: HloMeaning| OperandMeaning::Rows(x));
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < rows implies #[trigger] lowers_at::<Add>(
        words,
        given,
        out,
        w,
        c,
        i,
    ) by {
        assert forall|k: int| 0 <= k < xs.len() implies (#[trigger] xs[k](w)).ty.shape == seq![
            rows,
            length,
        ] by {
            assert(has_rows(xs[k], rows, length));
            reveal(has_rows);
        }
        assert(out(w).ty.shape == seq![rows, length]) by {
            reveal(has_rows);
        }
        assert(float_format(sum(w).ty.element) && float_format(out(w).ty.element)) by {
            reveal(in_floats);
        }
        lemma_add_at(words, xs, sum, out, w, c, i);
    }
}

} // verus!
