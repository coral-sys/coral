//! **A choice by scores sets no truth at or past the closed entries of its row**
//! (`lemma_no_truth_past_closed`), whatever stands in the lists behind their counts. So a reader of
//! the truths that looks at every one that is set reads closed entries alone. A row without closed
//! entries has none (`lemma_no_truth_of_no_entries`). Both go by the counts at the lists' ends.
#[cfg(verus_keep_ghost)]
use super::super::{how_many::lemma_bit_of_word, *};
#[cfg(verus_keep_ghost)]
use super::{
    is_list, score_words,
    search_proof::{
        lemma_entries_of, lemma_one_behind, lemma_place_in_its_part, place_in_its_part,
    },
};
#[cfg(verus_keep_ghost)]
use crate::copy::Concat;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::*, mul::*};
use vstd::prelude::*;

verus! {

/// Each part's list ends with how many of the first `closed` entries of the text are the part's.
/// `w` are the words of the choice.
// verus-lint: allow(no-new-open-spec): the premise of the promise, which a reader of the choice shows
pub open spec fn counts_closed(w: Seq<nat>, lists: Seq<Seq<Tensor>>, closed: nat) -> bool {
    forall|p: int|
        0 <= p < w[0] ==> (#[trigger] lists[p])[0][w[3] as int] == entries_of(
            32,
            w[0],
            p,
            closed,
        ) as real
}

/// **Lists that are joined of a part's scores and its count are such lists**, whatever the scores
/// are: part `p` has the scores `parts[p].0`, a number for each place, and behind them what
/// `coral/entries-of-part` says of the text's `entries`. So it holds of scores that are rounded
/// too.
pub proof fn lemma_joined_count_closed(
    choice: Seq<nat>,
    entries: Seq<Tensor>,
    parts: Seq<(Tensor, Tensor)>,
    lists: Seq<Seq<Tensor>>,
)
    requires
        forall|p: int|
            0 <= p < choice[0] ==> joins_its_count(
                choice,
                entries,
                p as nat,
                parts[p],
                (#[trigger] lists[p])[0],
            ),
    ensures
        counts_closed(choice, lists, entries.len()),
{
    assert forall|p: int| 0 <= p < choice[0] implies (#[trigger] lists[p])[0][choice[3] as int]
        == entries_of(32, choice[0], p, entries.len()) as real by {
        let (scores, count) = parts[p];
        assert(joins_its_count(choice, entries, p as nat, parts[p], lists[p][0]));
        assert(count =~= seq![entries_of(32, choice[0], p, entries.len()) as real]) by {
            reveal(entries_of_part_exact);
        }
        lemma_one_behind(choice[3], scores, count);
        assert((scores + count)[choice[3] as int] == count[0]);
    }
}

/// `list` is the `coral/concat` of the scores of part `p`, a number for each of its places, and of
/// how many of the `entries` the part has.
// verus-lint: allow(no-new-open-spec): the premise of the promise, which a reader of the choice shows
pub open spec fn joins_its_count(
    choice: Seq<nat>,
    entries: Seq<Tensor>,
    p: nat,
    of: (Tensor, Tensor),
    list: Tensor,
) -> bool {
    &&& of.0.len() == choice[3]
    &&& EntriesOfPart::exact(seq![32, choice[0], p, choice[3]], seq![entries]) == Some(of.1)
    &&& Concat::exact(seq![1, choice[3], 1], seq![seq![of.0], seq![of.1]]) == Some(list)
}

/// The lists that the operators give for the parts of a text with these closed entries
/// ([`is_list`]) count them.
pub proof fn lemma_scores_count_closed(
    w: Seq<nat>,
    choice: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
    lists: Seq<Seq<Tensor>>,
)
    requires
        forall|p: int|
            0 <= p < choice[0] ==> is_list(
                w,
                (32, choice[0], choice[3]),
                p as nat,
                ins,
                #[trigger] lists[p],
            ),
    ensures
        counts_closed(choice, lists, ins[3].len()),
{
    let parts = Seq::new(
        choice[0],
        |p: int|
            (
                BlockScores::exact(score_words(w, 32, choice[0], p as nat, choice[3]), ins)->0,
                EntriesOfPart::exact(seq![32, choice[0], p as nat, choice[3]], seq![ins[3]])->0,
            ),
    );
    assert forall|p: int| 0 <= p < choice[0] implies joins_its_count(
        choice,
        ins[3],
        p as nat,
        parts[p],
        (#[trigger] lists[p])[0],
    ) by {
        assert(is_list(w, (32, choice[0], choice[3]), p as nat, ins, lists[p]));
        reveal(is_list);
        assert(parts[p].0.len() == choice[3]) by {
            reveal(block_scores_exact);
        }
    }
    lemma_joined_count_closed(choice, ins[3], parts, lists);
}

/// An entry of the longest text has its place inside its part's list.
proof fn lemma_place_inside(parts: nat, places: nat, e: int)
    requires
        1 <= parts && places % 32 == 0 && 0 <= e < parts * places,
    ensures
        0 <= place_in_its_part(32, parts, e) < places,
{
    let (n, m) = (parts as int, places as int / 32);
    let (b, a) = (e / 32, e / 32 / n);
    lemma_place_in_its_part(32, parts, e);
    lemma_fundamental_div_mod(places as int, 32);
    lemma_fundamental_div_mod(b, n);
    lemma_mod_bound(b, n);
    if a >= m {
        lemma_mul_inequality(m, a, n);
        lemma_mul_is_commutative(a, n);
        lemma_mul_is_associative(n, m, 32);
        lemma_mul_is_commutative(m, n);
        assert(n * places == (n * m) * 32);
    }
}

/// **No truth at or past `closed`**: bit `i` of number `q` is 0 where entry `32 q + i` is not one
/// of the first `closed`.
pub proof fn lemma_no_truth_past_closed(
    w: Seq<nat>,
    lists: Seq<Seq<Tensor>>,
    closed: nat,
    out: Tensor,
    (q, i): (int, int),
)
    requires
        1 <= w[0] && w[2] == 32 && w[3] >= 1 && w[3] % 32 == 0,
        ChoiceByScores::exact(w, lists) == Some(out) && counts_closed(w, lists, closed),
        0 <= q < out.len() && 0 <= i < 32 && closed <= 32 * q + i,
    ensures
        out[q].floor() / (pow2(i as nat) as int) % 2 == 0,
{
    let (n, k, e) = (w[0], w[3] as int, 32 * q + i);
    reveal(choice_by_scores_exact);
    let on = |i: int| takes_entry(w, lists, 32 * q + i);
    assert(out[q] == word_of(on));
    lemma_bit_of_word(on, i);
    lemma_fundamental_div_mod((n * k) as int, 32);
    lemma_mod_bound((n * k) as int, 32);
    assert(0 <= e < n * k);
    let (p, j) = (e / 32 % n as int, place_in_its_part(32, n, e));
    lemma_place_in_its_part(32, n, e);
    lemma_place_inside(n, w[3], e);
    lemma_fundamental_div_mod_converse(p * k + j, k, p, j);
    assert(cell_of(32, n, w[3], e) == p * k + j);
    lemma_entries_of(32, n, p, closed, j);
    let count = entries_of(32, n, p, closed);
    assert(lists[p][0][k] == count as real);
    assert((j as real) < count as real <==> j < count);
    assert(!has_entry(lists, w[3])(p * k + j));
    assert(!on(i));
}

/// **A row without closed entries has no truth at all.** That is each row past the live ones, where
/// the contract's table of the closed entries says 0 or less.
pub proof fn lemma_no_truth_of_no_entries(
    w: Seq<nat>,
    lists: Seq<Seq<Tensor>>,
    closed: int,
    out: Tensor,
)
    requires
        1 <= w[0] && w[2] == 32 && w[3] >= 1 && w[3] % 32 == 0,
        ChoiceByScores::exact(w, lists) == Some(out) && closed <= 0,
        counts_closed(
            w,
            lists,
            if closed < 0 {
                0
            } else {
                closed as nat
            },
        ),
    ensures
        forall|q: int, i: int|
            #![trigger out[q], pow2(i as nat)]
            0 <= q < out.len() && 0 <= i < 32 ==> out[q].floor() / (pow2(i as nat) as int) % 2 == 0,
{
    assert forall|q: int, i: int|
        #![trigger out[q], pow2(i as nat)]
        0 <= q < out.len() && 0 <= i < 32 implies out[q].floor() / (pow2(i as nat) as int) % 2
        == 0 by {
        lemma_no_truth_past_closed(w, lists, 0, out, (q, i));
    }
}

} // verus!
