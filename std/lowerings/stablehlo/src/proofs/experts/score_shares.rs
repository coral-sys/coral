//! `coral/routed-weights` (`routed_weights` in [`crate::emit::experts::routed`]): the score of each
//! expert that a row takes, over the sum of their scores, times the factor. The bias that the
//! choice adds is in none of them. Each score is above 0, so the sum is, and the quotient is a
//! number.
#[cfg(verus_keep_ghost)]
use super::{score::*, weights::*};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Number, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::*, greedy::lemma_row_folded, indices::lemma_folded_sum, norm::OneLine, rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::sum::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    experts::names_experts,
    routed::{routed_chosen, routed_scores, routed_weights_exact, RoutedWeights},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The scores of the experts `ids` of a row.
pub(crate) open spec fn scores_of(l: Tensor, ids: Seq<int>) -> Tensor {
    Seq::new(ids.len(), |j: int| score(l[ids[j]]))
}

/// **Their sum is above 0.**
proof fn lemma_scores_add_up(l: Tensor, ids: Seq<int>)
    requires
        ids.len() >= 1,
    ensures
        sum(scores_of(l, ids)) > 0real,
{
    let v = scores_of(l, ids);
    let f = |j: int| v[j];
    assert forall|j: int| 0 <= j < v.len() implies #[trigger] f(j) > 0real by {
        lemma_score_pos(l[ids[j]]);
    }
    assert(f(0) > 0real);
    lemma_sum_range_pos(f, 0, v.len() as int, 0);
    lemma_sum(v);
}

/// The calls: `scores` are those of the taken experts.
pub(crate) open spec fn shares_by_score(s: WeightSizes, scores: HloMeaning) -> HloMeaning {
    let to = s.each(s.chosen);
    let whole = means::broadcast(
        seq![0usize],
        means::reduce(Fold::Add, seq![1usize], scores, s.one()),
        to,
    );
    means::binary(
        BinaryOperation::Multiply,
        means::binary(BinaryOperation::Divide, scores, whole, to),
        means::constant(Number::Ratio(s.factor.0, s.factor.1), to),
        to,
    )
}

/// **Number `j` of a row**, by the scores of the row's experts.
proof fn lemma_share_by_score(
    s: WeightSizes,
    scores: HloMeaning,
    at: OneLine,
    (l, ids): (Tensor, Seq<int>),
    j: int,
)
    requires
        s.fit() && at.w.exact && 0 <= j < s.chosen && ids.len() == s.chosen,
        scores(at.w).ty == s.each(s.chosen),
        forall|k: int|
            0 <= k < s.chosen ==> #[trigger] cell(scores(at.w), at.c, at.a, k) == HloNum::Real(
                scores_of(l, ids)[k],
            ),
    ensures
        ({
            let (f, v) = (s.factor.0 as real / s.factor.1 as real, scores_of(l, ids));
            cell(shares_by_score(s, scores)(at.w), at.c, at.a, j) == HloNum::Real(
                (f * v[j]) / sum(v),
            )
        }),
{
    let (f, v) = (s.factor.0 as real / s.factor.1 as real, scores_of(l, ids));
    let g = |k: int| cell(scores(at.w), at.c, at.a, k);
    let own = |k: int| v[k];
    assert forall|k: int| 0 <= k < s.chosen implies #[trigger] g(k) == HloNum::Real(own(k)) by {
        assert(cell(scores(at.w), at.c, at.a, k) == HloNum::Real(v[k]));
    }
    lemma_row_folded(Fold::Add, scores, s.one(), (s.rows, s.chosen), at.w, (at.c, at.a));
    lemma_folded_sum(Element::F32, g, own, s.chosen as int);
    lemma_sum(v);
    lemma_scores_add_up(l, ids);
    let i = seq![at.a, j];
    assert(Seq::new(1, |d: int| i[seq![0usize][d] as int]) =~= seq![at.a]);
    lemma_factor_out(f, v[j], sum(v));
    assert(cell(scores(at.w), at.c, at.a, j) == HloNum::Real(v[j]));
    reveal(two);
    reveal(two_reals);
    reveal(number);
}

/// The operator's words for these sizes, with the format that its result has.
pub(crate) open spec fn routed_words(s: WeightSizes, format: nat) -> Seq<nat> {
    seq![s.experts as nat, s.chosen as nat, s.factor.0 as nat, s.factor.1 as nat, format]
}

/// **`near` has the experts' numbers of `ids` as i32**, as a gather wants them: the same value, or
/// integers of 64 bits taken to 32. Each integer that 32 bits have is there as it was, one below 0
/// too, and where both have an integer it is one.
#[verifier::opaque]
pub(crate) open spec fn are_near(near: HloMeaning, ids: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        #![trigger (near(w).at)(c, i)]
        #![trigger (ids(w).at)(c, i)]
        (ids(w).at)(c, i) matches HloNum::Int(n) ==> {
            &&& i32::MIN <= n <= i32::MAX ==> (near(w).at)(c, i) == HloNum::Int(n)
            &&& (near(w).at)(c, i) is Int ==> (near(w).at)(c, i) == HloNum::Int(n)
        }
}

/// A value has its own numbers, and so has one that was converted.
pub(crate) proof fn lemma_near(ids: HloMeaning, shape: Seq<u64>)
    ensures
        are_near(ids, ids),
        are_near(means::convert(ids, Ty { element: Element::I32, shape }), ids),
{
    reveal(are_near);
    reveal(converted);
}

/// Such a row has the same experts.
proof fn lemma_near_row(
    s: WeightSizes,
    (near, ids): (HloMeaning, HloMeaning),
    of: Element,
    at: OneLine,
)
    requires
        s.experts <= i32::MAX && (of is I32 || of is I64) && are_near(near, ids),
        typed_as(near, Ty { element: Element::I32, shape: seq![s.rows, s.chosen] }),
        typed_as(ids, Ty { element: of, shape: seq![s.rows, s.chosen] }),
        is_row(ids(at.w), at.c, at.a),
        names_experts(row_of(ids(at.w), at.c, at.a), s.experts as nat),
    ensures
        is_row(near(at.w), at.c, at.a),
        row_of(near(at.w), at.c, at.a) == row_of(ids(at.w), at.c, at.a),
{
    let (v, x) = (near(at.w), ids(at.w));
    reveal(typed_as);
    reveal(is_row);
    reveal(row_of);
    reveal(names_experts);
    let t = row_of(x, at.c, at.a);
    assert forall|j: int| 0 <= j < s.chosen implies #[trigger] cell(v, at.c, at.a, j) == cell(
        x,
        at.c,
        at.a,
        j,
    ) && cell(v, at.c, at.a, j) is Int by {
        assert(is_known(of, cell(x, at.c, at.a, j)));
        assert(0 <= t[j].floor() < s.experts);
        reveal(are_near);
    }
    assert(row_of(v, at.c, at.a) =~= t);
}

/// One row, where the operator has a value of it.
proof fn lemma_routed_row(
    words: Seq<nat>,
    s: WeightSizes,
    given: (HloMeaning, HloMeaning),
    (logits, near, scores, out): (HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    of: Element,
    at: OneLine,
)
    requires
        s.fit() && s.factor.0 >= 0 && at.w.exact,
        words == routed_words(s, words.last()),
        typed_as(given.0, Ty { element: given.0(at.w).ty.element, shape: seq![s.rows, s.experts] }),
        s.experts <= i32::MAX && (of is I32 || of is I64) && are_near(near, given.1),
        typed_as(given.1, Ty { element: of, shape: seq![s.rows, s.chosen] }),
        typed_as(near, Ty { element: Element::I32, shape: seq![s.rows, s.chosen] }),
        typed_as(logits, s.each(s.experts)) && same_numbers(logits, given.0),
        typed_as(scores, s.each(s.chosen)) && is_score(scores, s.taken(logits, near)),
        same_numbers(out, shares_by_score(s, scores)),
        float_format(out(at.w).ty.element) && out(at.w).ty.shape == seq![s.rows, s.chosen],
    ensures
        lowers_at::<RoutedWeights>(
            words,
            seq![OperandMeaning::Rows(given.0), OperandMeaning::Rows(given.1)],
            out,
            at.w,
            at.c,
            at.a,
        ),
{
    reveal(tensors_at);
    let xs = seq![OperandMeaning::Rows(given.0), OperandMeaning::Rows(given.1)];
    let ins = tensors_of(xs, at.w, at.c, at.a);
    reveal(lowers_at);
    if all_known(xs, at.w, at.c, at.a) && routed_weights_exact(words, ins) is Some {
        let want = routed_weights_exact(words, ins)->0;
        let (l, t) = (ins[0][0], ins[1][0]);
        let ids = ids_of(t);
        reveal(routed_weights_exact);
        assert(l == row_of(given.0(at.w), at.c, at.a) && t == row_of(given.1(at.w), at.c, at.a)
            && is_row(given.0(at.w), at.c, at.a) && is_row(given.1(at.w), at.c, at.a)) by {
            reveal(all_known);
            reveal(tensor_of);
            assert(tensor_of(xs[0], at.w, at.c, at.a) is Some);
            assert(tensor_of(xs[1], at.w, at.c, at.a) is Some);
        }
        lemma_near_row(s, (near, given.1), of, at);
        lemma_has_row(s, (given.0, near), logits, at);
        lemma_taken_scores(s, near, (logits, scores), at, (l, ids));
        let v = scores_of(l, ids);
        assert(routed_chosen(words, ins) =~= v) by {
            lemma_ids_in(s, logits, near, at, l, ids);
            assert forall|j: int| 0 <= j < v.len() implies routed_chosen(words, ins)[j] == v[j] by {
                assert(routed_scores(l)[ids[j]] == score(l[ids[j]]));
            }
        }
        assert forall|j: int| 0 <= j < want.len() implies #[trigger] cell(out(at.w), at.c, at.a, j)
            == HloNum::Real(want[j]) by {
            lemma_share_by_score(s, scores, at, (l, ids), j);
            reveal(same_numbers);
            assert(cell(shares_by_score(s, scores)(at.w), at.c, at.a, j) is Real);
        }
        lemma_row_is(out(at.w), at.c, at.a, want);
    }
}

/// The numbers of such a row are of its experts.
proof fn lemma_ids_in(
    s: WeightSizes,
    logits: HloMeaning,
    numbers: HloMeaning,
    at: OneLine,
    l: Tensor,
    ids: Seq<int>,
)
    requires
        has_row(s, logits, numbers, at, l, ids),
    ensures
        ids.len() == s.chosen,
        forall|j: int| 0 <= j < ids.len() ==> 0 <= #[trigger] ids[j] < l.len(),
{
    reveal(has_row);
    assert forall|j: int| 0 <= j < ids.len() implies 0 <= #[trigger] ids[j] < l.len() by {
        assert(cell(numbers(at.w), at.c, at.a, j) == HloNum::Int(ids[j]));
    }
}

/// The scores that the program made of the taken logits, in their row.
proof fn lemma_taken_scores(
    s: WeightSizes,
    numbers: HloMeaning,
    (logits, scores): (HloMeaning, HloMeaning),
    at: OneLine,
    (l, ids): (Tensor, Seq<int>),
)
    requires
        has_row(s, logits, numbers, at, l, ids) && at.w.exact,
        typed_as(scores, s.each(s.chosen)) && is_score(scores, s.taken(logits, numbers)),
    ensures
        ids.len() == s.chosen && scores(at.w).ty == s.each(s.chosen),
        forall|k: int|
            0 <= k < s.chosen ==> #[trigger] cell(scores(at.w), at.c, at.a, k) == HloNum::Real(
                scores_of(l, ids)[k],
            ),
{
    lemma_ids_in(s, logits, numbers, at, l, ids);
    s.lemma_of(logits, numbers, at, l, ids);
    reveal(typed_as);
    assert forall|k: int| 0 <= k < s.chosen implies #[trigger] cell(scores(at.w), at.c, at.a, k)
        == HloNum::Real(scores_of(l, ids)[k]) by {
        assert(cell(s.taken(logits, numbers)(at.w), at.c, at.a, k) == HloNum::Real(l[ids[k]]));
        reveal(is_score);
    }
}

/// **The calls give each row the operator's weights.**
pub(crate) proof fn lemma_routed_weights(
    words: Seq<nat>,
    s: WeightSizes,
    given: (HloMeaning, HloMeaning),
    (logits, near, scores, out): (HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    (from, of, to): (Element, Element, Element),
)
    requires
        s.fit() && s.factor.0 >= 0 && float_format(to),
        words == routed_words(s, words.last()),
        typed_as(given.0, Ty { element: from, shape: seq![s.rows, s.experts] }),
        s.experts <= i32::MAX && (of is I32 || of is I64) && are_near(near, given.1),
        typed_as(given.1, Ty { element: of, shape: seq![s.rows, s.chosen] }),
        typed_as(near, Ty { element: Element::I32, shape: seq![s.rows, s.chosen] }),
        typed_as(logits, s.each(s.experts)) && same_numbers(logits, given.0),
        typed_as(scores, s.each(s.chosen)) && is_score(scores, s.taken(logits, near)),
        typed_as(out, Ty { element: to, shape: seq![s.rows, s.chosen] }),
        same_numbers(out, shares_by_score(s, scores)),
    ensures
        lowers::<RoutedWeights>(
            words,
            s.rows as int,
            seq![OperandMeaning::Rows(given.0), OperandMeaning::Rows(given.1)],
            out,
        ),
{
    reveal(lowers);
    let xs = seq![OperandMeaning::Rows(given.0), OperandMeaning::Rows(given.1)];
    assert forall|w: RunStart, c: int, i: int|
        w.exact && 0 <= c < w.chips && 0 <= i < s.rows implies #[trigger] lowers_at::<
        RoutedWeights,
    >(words, xs, out, w, c, i) by {
        assert(given.0(w).ty.element == from && out(w).ty == (Ty {
            element: to,
            shape: seq![s.rows, s.chosen],
        })) by {
            reveal(typed_as);
        }
        lemma_routed_row(words, s, given, (logits, near, scores, out), of, OneLine { w, c, a: i });
    }
}

} // verus!
