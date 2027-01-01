//! **How many entries a part has, as `coral/entries-of-part` says it**
//! (`lemma_count_is_the_parts`): the text counts the places of the part that have an entry which
//! the row may read ([`super::counted_list`]), and that is the part's share of the row's closed
//! entries (`lemma_counts_its_share`).
#[cfg(verus_keep_ghost)]
use super::{
    counted_list::*, elements::lemma_row_is, rows::*, search_entries::*, search_list::*,
    search_places::*, search_scores::*,
};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_dense::choice_by_scores::{
    entries_of, entries_of_part_exact, law::lemma_entries_of, EntriesOfPart,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod_converse,
    mul::{lemma_mul_inequality, lemma_mul_nonnegative},
};
use vstd::prelude::*;

verus! {

/// **The count is the part's share of the row's closed entries**, in every row whose number of them
/// is known: a live one's `n`, and none where the number is 0 or less, as it is for a row behind
/// the live ones. It asks nothing of the index, of the queries or of the weights, so a row whose
/// scores are no numbers has the right count too.
pub(crate) proof fn lemma_counts_its_share(
    (s, z): (ScoreSizes, IndexSizes),
    (closed, part): (HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (t, p, n): (int, int, int),
)
    requires
        w.exact && scores_fit(s, z) && 0 <= t < s.rows && 0 <= p < z.parts,
        (part(w).at)(c, Seq::<int>::empty()) == HloNum::Int(p),
        index_at(closed(w), c, t) == HloNum::Int(n) && n <= z.pages * z.parts * z.each,
        s.places <= i32::MAX,
    ensures
        ({
            let all = if n < 0 {
                0nat
            } else {
                n as nat
            };
            let share = entries_of(z.each as nat, z.parts as nat, p, all);
            let seen = seen_entries(places_text(s, z), (closed, part));
            &&& 0 <= share <= s.places && (n <= 0 ==> share == 0)
            &&& cell(counted_up(seen, (s.rows, s.places))(w), c, t, 0) == HloNum::Real(
                share as real,
            )
        }),
{
    let all = if n < 0 {
        0nat
    } else {
        n as nat
    };
    let (run, parts, places) = (z.each as nat, z.parts as nat, s.places as int);
    let seen = seen_entries(places_text(s, z), (closed, part));
    let share = entries_of(run, parts, p, all);
    lemma_none_below(z, p, all);
    lemma_share_fits(z, p, all);
    if n <= 0 {
        lemma_entries_of(run, parts, p, all, 0);
        lemma_entry_listed(z, p, 0);
    }
    assert forall|j: int| 0 <= j < places implies #[trigger] cell(seen(w), c, t, j) == truth(
        j < share,
    ) by {
        lemma_seen_at(places_text(s, z), (closed, part), (w, c), (t, j), (p, n));
        lemma_entries_of(run, parts, p, all, j);
        lemma_entry_listed(z, p, j);
    }
    lemma_counted_row(seen, (s.rows, s.places), (w, c, t), share);
}

/// The words of a count: entries of a page, parts, which part, and the places of it.
pub(crate) open spec fn count_words(
    words: Seq<nat>,
    (s, z): (ScoreSizes, IndexSizes),
    p: int,
) -> bool {
    &&& words.len() == 4 && words[0] == z.each && words[1] == z.parts && words[2] == p
    &&& words[3] == s.places
}

/// **The node of a part's count is the operator's**, for a row of which the contract lists as many
/// entries, `l`, as the program reads of it. What the entries are is not asked.
pub(crate) proof fn lemma_count_is_the_parts(
    words: Seq<nat>,
    (s, z): (ScoreSizes, IndexSizes),
    (closed, part): (HloMeaning, HloMeaning),
    (of, l): (Element, ListMeaning),
    (w, c): (RunStart, int),
    (p, t): (int, int),
)
    requires
        count_words(words, (s, z), p) && w.exact && scores_fit(s, z) && 0 <= t < s.rows,
        0 <= p < z.parts && s.places <= i32::MAX,
        (part(w).at)(c, Seq::<int>::empty()) == HloNum::Int(p),
        index_at(closed(w), c, t) == HloNum::Int(l(w, c, t).len() as int),
        l(w, c, t).len() <= z.pages * z.parts * z.each,
    ensures
        lowers_at::<EntriesOfPart>(
            words,
            seq![OperandMeaning::List(of, l)],
            counted_up(seen_entries(places_text(s, z), (closed, part)), (s.rows, s.places)),
            w,
            c,
            t,
        ),
{
    reveal(tensors_at);
    let xs = seq![OperandMeaning::List(of, l)];
    let out = counted_up(seen_entries(places_text(s, z), (closed, part)), (s.rows, s.places));
    let n = l(w, c, t).len();
    reveal(lowers_at);
    if all_known(xs, w, c, t) {
        lemma_counts_its_share((s, z), (closed, part), (w, c), (t, p, n as int));
        reveal(all_known);
        reveal(tensor_of);
        assert(tensors_at(xs[0], w, c, t) is Some);
        let ins = tensors_of(xs, w, c, t);
        assert(ins =~= seq![list_of(l(w, c, t))]);
        assert(ins[0].len() == n) by {
            reveal(list_of);
        }
        reveal(entries_of_part_exact);
        let share = entries_of(z.each as nat, z.parts as nat, p, n);
        assert(EntriesOfPart::exact(words, ins) == Some(seq![share as real]));
        lemma_row_is(out(w), c, t, seq![share as real]);
    }
}

/// A part has places for its share of as many entries as a text has room for.
proof fn lemma_share_fits(z: IndexSizes, p: int, n: nat)
    requires
        z.fit() && 0 <= p < z.parts && n <= z.pages * z.parts * z.each,
    ensures
        entries_of(z.each as nat, z.parts as nat, p, n) <= z.places(),
{
    let (each, parts, pages) = (z.each as int, z.parts as int, z.pages as int);
    let places = pages * each;
    lemma_mul_nonnegative(pages, each);
    lemma_entries_of(z.each as nat, z.parts as nat, p, n, places);
    // The place behind the last is the first line of page `pages * parts + p`.
    lemma_fundamental_div_mod_converse(places, each, pages, 0);
    lemma_mul_inequality(pages * parts, pages * parts + p, each);
}

} // verus!
