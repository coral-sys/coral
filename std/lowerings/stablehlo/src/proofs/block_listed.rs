//! **The lists of the entries that the rows of a step have taken, a few rows at a time**
//! (`alone_by_pages` in `emit/blocks/kept.rs`): `listed` makes them for all rows that read alone,
//! and each round cuts out those of its rows.
//!
//! What a list says is of its row alone, whichever rows stand beside it (`places_list_rows`). So it
//! holds of each cut (`lemma_cut_lists`), and gives what the reader of taken entries asks of the
//! rows of a round (`lemma_rows_listed_of`, for [`super::block_taken`]).
#[cfg(verus_keep_ghost)]
use super::{
    block_asks::*, block_groups::*, block_in_order::*, block_rounds::at2, block_step::*,
    block_taken::*, entries_told::*, indices::lemma_two, last_rows::*, picked::lemma_row_taken,
    places_of_truths::*, rows::typed_as, rows_stand::line_of_i32,
};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
use vstd::prelude::*;

verus! {

/// Lists of `most` places, by what is said of one list.
pub(crate) open spec fn list_sizes(most: u64) -> TakenSizes {
    TakenSizes { rows: 0, most, pages: 0, page: 0, wide: 0, codes: 0, group: 0 }
}

/// The same lists, by their values.
pub(crate) open spec fn list_values(places: HloMeaning) -> TakenValues {
    TakenValues { pools: (places, places), lines: 0, pages: places, at: places, counts: places }
}

/// The row of the step that stands alone at place `m`.
pub(crate) open spec fn row_named(row: HloMeaning, at: (RunStart, int), m: int) -> int {
    told_at(row(at.0), at.1, (m, 0))->Int_0
}

/// **List `m` has the entries that the row at place `m` has taken**, where that is a row of the
/// step and what it has taken is right.
#[verifier::opaque]
pub(crate) open spec fn places_list_rows(
    (row, places): (HloMeaning, HloMeaning),
    tr: Truths,
    (n, rows, most): (int, int, u64),
) -> bool {
    forall|at: (RunStart, int), m: int, closed: int| #[trigger]
        tr.right(at, row_named(row, at, m), closed) && at.0.exact && 0 <= m < n && told_at(
            row(at.0),
            at.1,
            (m, 0),
        ) is Int && 0 <= row_named(row, at, m) < rows ==> lists_its_entries(
            list_sizes(most),
            list_values(places),
            tr,
            at,
            m,
            row_named(row, at, m),
        )
}

/// A list of single places, in a line.
proof fn lemma_in_a_line(row: HloMeaning, n: u64, (w, c): (RunStart, int), m: int)
    requires
        0 <= m < n && typed_as(row, laid_type(n, 1)),
    ensures
        index_at(means::reshape(row, line_of_i32(n))(w), c, m) == told_at(row(w), c, (m, 0)),
{
    lemma_two(n, 1, m, 0);
    let one = seq![n];
    assert(flat(one, seq![m]) == m) by {
        reveal_with_fuel(flat, 2);
        assert(seq![m].drop_last() =~= Seq::<int>::empty());
        assert(one.drop_last() =~= Seq::<u64>::empty());
    }
    assert(row(w).ty.shape == seq![n, 1u64]) by {
        reveal(typed_as);
    }
    assert(unflat(seq![n, 1u64], m) == seq![m, 0int]);
}

/// **What `listed` makes of the rows' words are such lists.**
pub(crate) proof fn lemma_places_list_rows(
    (row, places): (HloMeaning, HloMeaning),
    tr: Truths,
    (n, rows, many, most): (u64, u64, u64, u64),
)
    requires
        typed_as(row, laid_type(n, 1)),
        typed_as(tr.words, Ty { element: Element::U32, shape: seq![rows, many] }),
        tr.many == many && tr.most <= most && many * 32 <= u64::MAX,
        lists_the_taken(
            (
                means::take_rows(
                    tr.words,
                    means::reshape(row, line_of_i32(n)),
                    Ty { element: Element::U32, shape: seq![n, many] },
                ),
                places,
            ),
            (n, many, most),
        ),
    ensures
        places_list_rows((row, places), tr, (n as int, rows as int, most)),
{
    let (line, to) = (
        means::reshape(row, line_of_i32(n)),
        Ty { element: Element::U32, shape: seq![n, many] },
    );
    let words = means::take_rows(tr.words, line, to);
    let s = TakenSizes { rows: n, ..list_sizes(most) };
    assert forall|at: (RunStart, int), m: int, closed: int| #[trigger]
        tr.right(at, row_named(row, at, m), closed) && at.0.exact && 0 <= m < n && told_at(
            row(at.0),
            at.1,
            (m, 0),
        ) is Int && 0 <= row_named(row, at, m) < rows implies lists_its_entries(
        list_sizes(most),
        list_values(places),
        tr,
        at,
        m,
        row_named(row, at, m),
    ) by {
        let ((w, c), t) = (at, row_named(row, at, m));
        lemma_in_a_line(row, n, at, m);
        assert((tr.words)(w).ty.shape == seq![rows, many]) by {
            reveal(typed_as);
        }
        assert forall|p: int| 0 <= p < many implies #[trigger] told_at(words(w), c, (m, p)) == at2(
            (tr.words)(w),
            c,
            t,
            p,
        ) by {
            let rest = seq![p];
            lemma_row_taken(w, (tr.words)(w), line(w), to, c, m, rest);
            assert(seq![m] + rest =~= seq![m, p] && seq![t] + rest =~= seq![t, p]);
        }
        lemma_one_row_listed(s, list_values(places), (tr, t), (words, many), at, (m, closed));
    }
    reveal(places_list_rows);
}

/// **The lists of some of the rows, one behind the other, are those of these rows.**
pub(crate) proof fn lemma_cut_lists(
    (row, places): (HloMeaning, HloMeaning),
    tr: Truths,
    (n, rows, most): (int, int, u64),
    (from, to): (u64, u64),
    (rows_cut, places_cut): (Ty, Ty),
)
    requires
        places_list_rows((row, places), tr, (n, rows, most)) && from <= to <= n,
        rows_cut.element is I32 && places_cut.element is I32,
    ensures
        places_list_rows(
            (
                means::slice(seq![from, 0u64], row, rows_cut),
                means::slice(seq![from, 0u64], places, places_cut),
            ),
            tr,
            (to - from, rows, most),
        ),
{
    let by = seq![from, 0u64];
    let (r, q) = (means::slice(by, row, rows_cut), means::slice(by, places, places_cut));
    assert forall|at: (RunStart, int), m: int, closed: int| #[trigger]
        tr.right(at, row_named(r, at, m), closed) && at.0.exact && 0 <= m < to - from && told_at(
            r(at.0),
            at.1,
            (m, 0),
        ) is Int && 0 <= row_named(r, at, m) < rows implies lists_its_entries(
        list_sizes(most),
        list_values(q),
        tr,
        at,
        m,
        row_named(r, at, m),
    ) by {
        let ((w, c), k) = (at, from + m);
        assert forall|j: int| #[trigger]
            told_at(q(w), c, (m, j)) == told_at(places(w), c, (k, j)) by {
            let i = seq![m, j];
            assert(Seq::new(i.len(), |d: int| i[d] + by[d]) =~= seq![k, j]);
        }
        let i = seq![m, 0int];
        assert(Seq::new(i.len(), |d: int| i[d] + by[d]) =~= seq![k, 0int]);
        assert(told_at(r(w), c, (m, 0)) == told_at(row(w), c, (k, 0)));
        assert(row_named(r, at, m) == row_named(row, at, k));
        assert(tr.right(at, row_named(row, at, k), closed));
        reveal(places_list_rows);
        let (x, y) = (list_values(places), list_values(q));
        assert(lists_its_entries(list_sizes(most), x, tr, at, k, row_named(row, at, k)));
        assert(listed_at(y, at, m) =~= listed_at(x, at, k));
    }
    reveal(places_list_rows);
}

/// **They are what the reader of taken entries asks of its rows.**
pub(crate) proof fn lemma_rows_listed_of(
    (a, l): (BlocksAsked, RowsLaid),
    (s, x): (TakenSizes, TakenValues),
    tr: Truths,
    (rows, requests): (int, int),
)
    requires
        a.taken == Some(tr) && tables_of_step(a, (rows, requests)),
        l.many == 1 && l.groups == s.rows,
        places_list_rows((l.row, x.at), tr, (s.rows as int, rows, s.most)),
    ensures
        rows_listed(s, x, a, l),
{
    assert forall|at: (RunStart, int), live: int, m: int, closed: int|
        #![trigger StepAsks::Entries(a).lists_right(at, live), tr.right(at, l.row_at(at, (m, 0)), closed)]
        at.0.exact && is_a_step(a, l, at, live) && 0 <= m < s.rows && l.counts_at(at, (m, 0))
            && tr.right(at, l.row_at(at, (m, 0)), closed) implies lists_its_entries(
        s,
        x,
        tr,
        at,
        m,
        l.row_at(at, (m, 0)),
    ) by {
        lemma_counted_row_is_one((a, l), (rows, requests), (at, live), (m, 0));
        reveal(places_list_rows);
        assert(row_named(l.row, at, m) == l.row_at(at, (m, 0)));
        assert(tr.right(at, row_named(l.row, at, m), closed));
        assert(listed_at(x, at, m) =~= listed_at(list_values(x.at), at, m));
    }
    reveal(rows_listed);
}

} // verus!
