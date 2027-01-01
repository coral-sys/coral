//! **A choice by scores is a choice of the whole text** (`lemma_choice_by_scores`): what
//! `coral/choice-by-scores` takes by the lists of all parts is what `coral/block-choice` allows for
//! the same inputs. The list of a part is the `coral/concat` of its `coral/block-scores` and its
//! `coral/entries-of-part`. The scores are the exact ones but for the root that all entries share,
//! which changes no order.
//!
//! **It speaks of exact scores, and a real step rounds them.** So it says what the graph asks for,
//! and nothing of a run: there the count of each part is exact and its scores are near these.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::copy::Concat;
#[cfg(verus_keep_ghost)]
use coral_math::sum::lemma_sum_range_ext;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use search_proof::Search;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_mod_bound};
use vstd::prelude::*;

pub mod closed;
mod search_proof;
#[cfg(verus_keep_ghost)]
pub use search_proof::lemma_entries_of;

verus! {

/// The words of the scores of part `p`, for the `coral/block-choice` with the words `w`.
// verus-lint: allow(no-new-open-spec): the words of one node
pub open spec fn score_words(w: Seq<nat>, run: nat, parts: nat, p: nat, places: nat) -> Seq<nat> {
    seq![w[0], w[1], w[2], w[4], run, parts, p, places]
}

/// The one tensor of `list` is the list of part `p`: the scores of its places, and behind them how
/// many entries the part has.
#[verifier::opaque]
pub open spec fn is_list(
    w: Seq<nat>,
    (run, parts, places): (nat, nat, nat),
    p: nat,
    ins: Seq<Seq<Tensor>>,
    list: Seq<Tensor>,
) -> bool {
    match (
        BlockScores::exact(score_words(w, run, parts, p, places), ins),
        EntriesOfPart::exact(seq![run, parts, p, places], seq![ins[3]]),
    ) {
        (Some(scores), Some(count)) => list.len() == 1 && Concat::exact(
            seq![1, places, 1],
            seq![seq![scores], seq![count]],
        ) == Some(list[0]),
        _ => false,
    }
}

/// The numbers `out` are the truths of the entries `ids`, 32 in each.
// verus-lint: allow(no-new-open-spec): the two forms of one choice
#[verifier::opaque]
pub open spec fn truths_of(ids: Seq<int>, out: Tensor) -> bool {
    forall|q: int|
        0 <= q < out.len() ==> #[trigger] out[q] == word_of(|i: int| ids.contains(32 * q + i))
}

/// **A choice by the scores of all parts is a choice of the whole text.** If each list is that of
/// its part ([`is_list`]), over the inputs of a `coral/block-choice` with the words `w`,
/// then the truths that `coral/choice-by-scores` gives for them are those of entries which that
/// `coral/block-choice` allows.
pub proof fn lemma_choice_by_scores(
    w: Seq<nat>,
    parts: nat,
    places: nat,
    ins: Seq<Seq<Tensor>>,
    lists: Seq<Seq<Tensor>>,
    out: Tensor,
)
    requires
        BlockChoice::wf(w),
        ChoiceByScores::wf(seq![parts, w[3], 32, places]),
        lists.len() == parts,
        forall|p: int|
            0 <= p < parts ==> is_list(w, (32, parts, places), p as nat, ins, #[trigger] lists[p]),
        ChoiceByScores::exact(seq![parts, w[3], 32, places], lists) == Some(out),
    ensures
        exists|ids: Seq<int>| #[trigger]
            truths_of(ids, out) && BlockChoice::decides(w, ins, names_in(ids, w[3])),
{
    let of = Search { w, parts, places, ins, lists };
    assert(of.wf());
    of.lemma_ids();
    let (ids, s, k) = (of.ids(), block_scores(w, ins), w[3]);
    let v = seq![parts, k, 32, places];
    reveal(choice_by_scores_exact);
    assert(truths_of(ids, out)) by {
        reveal(truths_of);
        assert forall|q: int| 0 <= q < out.len() implies #[trigger] out[q] == word_of(
            |i: int| ids.contains(32 * q + i),
        ) by {
            let bit = |on: spec_fn(int) -> bool|
                |i: int|
                    if on(i) {
                        pow2(i as nat) as real
                    } else {
                        0real
                    };
            let (a, b) = (
                |i: int| takes_entry(v, lists, 32 * q + i),
                |i: int| ids.contains(32 * q + i),
            );
            assert(32 * q + 32 <= parts * places) by {
                lemma_fundamental_div_mod((parts * places) as int, 32);
                lemma_mod_bound((parts * places) as int, 32);
            }
            assert forall|i: int| 0 <= i < 32 implies #[trigger] bit(a)(i) == bit(b)(i) by {
                assert(of.cell(32 * q + i) == cell_of(32, parts, places, 32 * q + i));
            }
            lemma_sum_range_ext(bit(a), bit(b), 0, 32);
        }
    }
    assert(BlockChoice::decides(w, ins, names_in(ids, k))) by {
        reveal(block_scores_exact);
        reveal(is_list);
        assert(is_list(w, (32, parts, places), 0, ins, lists[0]));
        assert(as_choice(score_words(w, 32, parts, 0, places)) =~= seq![w[0], w[1], w[2], 1, w[4]]);
        assert(block_choice_fits(w, ins)) by {
            reveal(block_choice_fits);
        }
        lemma_most_of(score_sizes(w, ins));
        reveal(moved_scores);
        reveal(chooses);
        assert(best_few(s, k, ids) && moved_scores(s, s, index_slack(w, ins)));
    }
}

} // verus!
