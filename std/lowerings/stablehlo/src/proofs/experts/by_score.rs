//! `coral/routed-choice`: which experts the lowering in [`crate::emit::experts::routed`] takes. It
//! sorts the ranking, the score and the bias together, as `coral/expert-choice` sorts the logits,
//! and what is shown there of a sort holds here ([`super::choice`]). Here is that the experts with
//! the largest ranking are a choice that the operator accepts, and that nothing of its slack is
//! used.
#[cfg(verus_keep_ghost)]
use super::{choice::*, score::*};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{given_bits::counts_given, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    choice::{lemma_chooses_within_slack, names_in, within_slack},
    experts::choice::{distinct_below, held},
    places::lemma_each_is_one,
    routed::{routed_choice_fits, routed_ranking, routed_scores, routed_slack, RoutedChoice},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// A number for each expert, the same for all rows.
pub(crate) open spec fn is_bias(t: Ty, experts: u64) -> bool {
    float_format(t.element) && t.shape == seq![experts]
}

/// **On each chip `out` has the experts with the largest ranking**, by what the chip has of the
/// logits and of the bias: some value has the ranking of each row, and `out` its largest.
#[verifier::opaque]
pub(crate) open spec fn ranks_by_score(
    out: HloMeaning,
    logits: HloMeaning,
    bias: HloMeaning,
    (rows, experts, chosen): (u64, u64, u64),
) -> bool {
    exists|by: HloMeaning| #[trigger]
        is_ranking(by, logits, bias) && typed_as(
            by,
            Ty { element: Element::F32, shape: seq![rows, experts] },
        ) && takes_largest(out, by, chosen as nat)
}

/// **They are the experts with the largest ranking**, as the first chip has the logits and the
/// bias.
#[verifier::opaque]
pub(crate) open spec fn chooses_by_score(
    out: HloMeaning,
    logits: HloMeaning,
    bias: HloMeaning,
    (chips, rows): (int, int),
    chosen: nat,
) -> bool {
    forall|w: RunStart, r: int|
        w.exact && is_own(w.own) && w.chips == chips && 0 <= r < rows && #[trigger] is_row(
            logits(w),
            0,
            r,
        ) && is_flat(bias(w), 0) ==> exists|ids: Seq<int>|
            {
                let s = biased(row_of(logits(w), 0, r), flat_of(bias(w), 0));
                &&& distinct_below(ids, chosen, s.len()) && none_larger_left(s, ids)
                &&& #[trigger] all_hold_ids(out(w), chips, r, ids)
            }
}

/// What has the largest of the ranking has it by the logits and the bias.
pub(crate) proof fn lemma_chooses_by_score(
    (out, ranking): (HloMeaning, HloMeaning),
    (logits, bias): (HloMeaning, HloMeaning),
    (chips, rows): (int, int),
    chosen: nat,
)
    requires
        chips > 0,
        chooses_largest(out, ranking, (chips, rows), chosen),
        is_ranking(ranking, logits, bias),
    ensures
        chooses_by_score(out, logits, bias, (chips, rows), chosen),
{
    reveal(chooses_by_score);
    reveal(chooses_largest);
    reveal(is_ranking);
    assert forall|w: RunStart, r: int|
        w.exact && is_own(w.own) && w.chips == chips && 0 <= r < rows && #[trigger] is_row(
            logits(w),
            0,
            r,
        ) && is_flat(bias(w), 0) implies exists|ids: Seq<int>|
        {
            let s = biased(row_of(logits(w), 0, r), flat_of(bias(w), 0));
            &&& distinct_below(ids, chosen, s.len()) && none_larger_left(s, ids)
            &&& #[trigger] all_hold_ids(out(w), chips, r, ids)
        } by {
        assert(is_row(ranking(w), 0, r));
        let s = row_of(ranking(w), 0, r);
        let ids = choose|ids: Seq<int>|
            {
                &&& distinct_below(ids, chosen, s.len()) && none_larger_left(s, ids)
                &&& #[trigger] all_hold_ids(out(w), chips, r, ids)
            };
        assert(all_hold_ids(out(w), chips, r, ids));
    }
}

/// **The first chip's choice by the score, given to all, is one for all**, and that of the first
/// one's logits and bias.
pub(crate) proof fn lemma_ranked_for_all(
    (out, own): (HloMeaning, HloMeaning),
    of: (HloMeaning, HloMeaning),
    (chips, rows): (int, u64),
    (experts, chosen): (u64, u64),
)
    requires
        counts_given(out, own, chips) && chips > 0 && experts <= i32::MAX,
        typed_as(own, Ty { element: Element::I32, shape: seq![rows, chosen] }),
        takes_experts(own, experts as nat, chosen as nat),
        ranks_by_score(own, of.0, of.1, (rows, experts, chosen)),
    ensures
        chooses_for_all(out, chips, rows as int, experts as nat, chosen as nat),
        chooses_by_score(out, of.0, of.1, (chips, rows as int), chosen as nat),
{
    reveal(ranks_by_score);
    let to = Ty { element: Element::F32, shape: seq![rows, experts] };
    let by = choose|by: HloMeaning| #[trigger]
        is_ranking(by, of.0, of.1) && typed_as(by, to) && takes_largest(own, by, chosen as nat);
    lemma_chooses_for_all((out, own, by), (chips, rows), (experts, chosen), to);
    lemma_chooses_by_score((out, by), of, (chips, rows as int), chosen as nat);
}

/// **Experts of which none left out has a larger ranking are a choice that the operator accepts.**
pub(crate) proof fn theorem_routed_choice_accepted(
    words: Seq<nat>,
    (l, by): (Tensor, Tensor),
    ids: Seq<int>,
)
    requires
        RoutedChoice::wf(words),
        l.len() == words[0] && by.len() == words[0],
        distinct_below(ids, words[1], l.len()),
        none_larger_left(biased(l, by), ids),
    ensures
        acceptable::<RoutedChoice>(words, seq![seq![l], seq![by]], held(ids)),
{
    let ins = seq![seq![l], seq![by]];
    let s = routed_ranking(ins);
    assert(ins[0][0] == l && ins[1][0] == by);
    assert(s =~= biased(l, by)) by {
        assert forall|e: int| 0 <= e < l.len() implies s[e] == biased(l, by)[e] by {
            assert(routed_scores(l)[e] == score(l[e]));
        }
    }
    assert(ids.len() == words[1]) by {
        reveal(distinct_below);
    }
    assert(within_slack(s, words[1], routed_slack(), ids)) by {
        reveal(within_slack);
        assert forall|j: int, e: int|
            0 <= j < ids.len() && 0 <= e < s.len() && !#[trigger] ids.contains(
                e,
            ) implies #[trigger] s[ids[j]] + 2real * routed_slack() >= s[e] by {
            assert(s[ids[j]] >= s[e]);
        }
    }
    lemma_chooses_within_slack(s, words[1], routed_slack(), ids);
    assert(names_in(ids, words[1]) =~= held(ids));
    assert(routed_choice_fits(words, ins)) by {
        reveal(routed_choice_fits);
        lemma_each_is_one(ins, 2);
    }
}

} // verus!
