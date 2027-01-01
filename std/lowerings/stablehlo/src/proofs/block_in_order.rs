//! **A piece whose places are the request's entries in their order** (`lemma_in_order`) has what a
//! piece of entries has to hold ([`super::block_entries`]): all closed entries
//! (`lemma_sees_closed`), or of them those that each row has taken.
//!
//! Whole pages are read, so behind the closed entries of a request there are places with whatever
//! its last page has, and behind those of one row the entries that other rows of the group read. Of
//! a place that no row sees nothing is asked.
#[cfg(verus_keep_ghost)]
use super::{
    attention::*,
    block_asks::*,
    block_attention::*,
    block_entries::*,
    block_of_pages::*,
    block_groups::*,
    block_rounds::*,
    block_softmax::*,
    block_step::*,
    block_told::*,
    block_turns::same_inside,
    entries_told::*,
    first_entries::*,
    last_pages::*,
    last_rows::*,
    picked::lemma_row_taken,
    rows::{real_of, typed_as},
    rows_stand::line_of_i32,
};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use coral_math::sum::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_inequality;
use vstd::prelude::*;

verus! {

/// Row `t` of the step sees its closed entry `k`.
pub(crate) open spec fn sees_entry(a: BlocksAsked, at: (RunStart, int), t: int, k: int) -> bool {
    k < (a.far)(at.0, at.1).has(t) && a.reads(at, t, k)
}

/// **In a group that has a row at all, each row sees the entries that it reads, at their own
/// places**, and a row that does not count sees none.
#[verifier::opaque]
pub(crate) open spec fn sees_in_order(
    a: BlocksAsked,
    l: RowsLaid,
    (sees, places): (HloMeaning, int),
) -> bool {
    forall|at: (RunStart, int), live: int, m: int, p: int, r: int, b: int, k: int|
        #![trigger StepAsks::Entries(a).lists_right(at, live), StepAsks::Entries(a).call(at).is_row_of(l.row_at(at, (m, p)), r), at3(sees(at.0), at.1, m, b, k)]
        StepAsks::Entries(a).lists_right(at, live) && of_one_request(
            l,
            StepAsks::Entries(a).call(at),
            at,
            live,
        ) && a.choice_known(at, r) && 0 <= m < l.groups && 0 <= p < l.many && l.counts_at(
            at,
            (m, p),
        ) && StepAsks::Entries(a).call(at).is_row_of(l.row_at(at, (m, p)), r) && 0 <= b < l.many
            && 0 <= k < places ==> at3(sees(at.0), at.1, m, b, k) == truth(
            l.counts_at(at, (m, b)) && sees_entry(a, at, l.row_at(at, (m, b)), k),
        )
}

/// The groups read the pages of their requests' lists, all of them: page `n` of the list at page
/// `n` of the group.
#[verifier::opaque]
pub(crate) open spec fn reads_the_lists(
    a: BlocksAsked,
    l: RowsLaid,
    (read, pages): (HloMeaning, int),
) -> bool {
    forall|at: (RunStart, int), live: int, m: int, b: int, r: int, n: int|
        #![trigger StepAsks::Entries(a).lists_right(at, live), StepAsks::Entries(a).call(at).is_row_of(l.row_at(at, (m, b)), r), told_at(read(at.0), at.1, (m, n))]
        StepAsks::Entries(a).lists_right(at, live) && of_one_request(
            l,
            StepAsks::Entries(a).call(at),
            at,
            live,
        ) && 0 <= m < l.groups && 0 <= b < l.many && l.counts_at(at, (m, b)) && StepAsks::Entries(
            a,
        ).call(at).is_row_of(l.row_at(at, (m, b)), r) && 0 <= n < pages ==> told_at(
            read(at.0),
            at.1,
            (m, n),
        ) == (a.far)(at.0, at.1).page_of(r, n)
}

/// The step's tables of entries are of the pages that were read.
pub(crate) open spec fn calls_of_entries(a: BlocksAsked, u: GroupsRead) -> bool {
    forall|w: RunStart, c: int|
        {
            let x = #[trigger] (a.far)(w, c);
            &&& x.page == u.z.lists.page && x.listed == u.z.pages && x.pages * x.page == u.lines
            &&& x.chip == c
        }
}

/// The piece is what was read, in every run.
#[verifier::opaque]
pub(crate) open spec fn is_what_was_read(
    u: GroupsRead,
    z: RoundSizes,
    far: spec_fn(RunStart) -> PieceAt,
) -> bool {
    forall|w: RunStart|
        {
            let q = #[trigger] far(w);
            &&& q.keys == (u.keys)(w) && q.sees == (u.sees)(w)
            &&& match u.marked {
                None => q.marked is None,
                Some(v) => q.marked == Some(v(w)),
            }
            &&& with_places(z, q).places == u.z.places()
        }
}

/// A place whose entry is a closed one of some row of the request has the entry, and no mark.
proof fn lemma_entry_at(
    (a, l, u): (BlocksAsked, RowsLaid, GroupsRead),
    (at, live): ((RunStart, int), int),
    (m, b, r): (int, int, int),
    k: int,
)
    requires
        at.0.exact && StepAsks::Entries(a).lists_right(at, live) && of_one_request(
            l,
            StepAsks::Entries(a).call(at),
            at,
            live,
        ),
        keys_of_pages(u, a.entries, a.near.width) && calls_of_entries(a, u),
        reads_the_lists(a, l, (u.read, u.z.pages)) && u.z.groups == l.groups,
        0 <= m < l.groups && 0 <= b < l.many && l.counts_at(at, (m, b)),
        StepAsks::Entries(a).call(at).is_row_of(l.row_at(at, (m, b)), r),
        a.entries_known(at, r) && 0 <= k < (a.far)(at.0, at.1).has(l.row_at(at, (m, b))),
    ensures
        0 <= k < u.z.places(),
        forall|e: int|
            0 <= e < a.near.width ==> (#[trigger] number_at(
                (u.keys)(at.0),
                at.1,
                (m, k),
                e,
            )) is Real && number_at((u.keys)(at.0), at.1, (m, k), e) == a.number(at, r, k, e),
        u.marked matches Some(v) ==> told_at(v(at.0), at.1, (m, k)) == HloNum::Int(0),
{
    let ((w, c), t) = (at, l.row_at(at, (m, b)));
    let (x, page) = ((a.far)(w, c), u.z.lists.page);
    lemma_counted_row_is_live((a, l), (at, live), (m, b));
    assert(0 < page && 0 <= x.has(t) <= x.listed * x.page) by {
        reveal(EntryCall::right);
    }
    lemma_on_its_page(k, u.z.pages, page);
    let n = k / page;
    assert(told_at((u.read)(w), c, (m, n)) == x.page_of(r, n)) by {
        reveal(reads_the_lists);
    }
    assert(x.page_of(r, n) is Int && 0 <= x.page_of(r, n)->Int_0 < x.pages) by {
        reveal(EntryCall::right);
    }
    let of = x.page_of(r, n)->Int_0;
    lemma_mul_inequality(of + 1, x.pages, page);
    let line = of * page + k % page;
    assert(line == x.line(r, k));
    assert(line_is_numbers(a.entries, at, line, a.near.width)) by {
        reveal(line_is_numbers);
        assert forall|e: int| 0 <= e < a.near.width implies (#[trigger] (a.entries.number)(
            w,
            c,
            line,
            e,
        )) is Real by {
            reveal(BlocksAsked::entries_known);
            assert((a.near.calls)(at.0, at.1).is_row_of(t, r) && a.number(at, r, k, e) is Real);
        }
    }
    assert(place_is_kept(u, a.entries, at, (m, k), a.near.width)) by {
        reveal(keys_of_pages);
    }
    reveal(line_is_numbers);
}

/// A row that counts is one of the live ones.
pub(crate) proof fn lemma_counted_row_is_live(
    (a, l): (BlocksAsked, RowsLaid),
    (at, live): ((RunStart, int), int),
    (m, b): (int, int),
)
    requires
        of_one_request(l, StepAsks::Entries(a).call(at), at, live),
        0 <= m < l.groups && 0 <= b < l.many && l.counts_at(at, (m, b)),
    ensures
        0 <= l.row_at(at, (m, b)) < live,
        stands_with_the_first(l, StepAsks::Entries(a).call(at), at, live, (m, b)),
{
    reveal(of_one_request);
}

/// A row's sum over its places is that over the entries that it reads.
proof fn lemma_sum_in_order(
    (a, l): (BlocksAsked, RowsLaid),
    at: (RunStart, int),
    (t, r): (int, int),
    s: ShownPlaces,
    f: spec_fn(Tensor) -> real,
)
    requires
        0 <= (a.far)(at.0, at.1).has(t) <= s.many,
        forall|k: int| 0 <= k < s.many ==> #[trigger] (s.sees)(k) == sees_entry(a, at, t, k),
        forall|k: int|
            0 <= k < (a.far)(at.0, at.1).has(t) ==> #[trigger] (s.key)(k) == a.entry(at, r, k),
    ensures
        s.over(f) == over_its_entries(a, at, (t, r), f),
{
    let closed = (a.far)(at.0, at.1).has(t);
    let here = |k: int|
        if (s.sees)(k) {
            f((s.key)(k))
        } else {
            0real
        };
    let there = |k: int|
        if a.reads(at, t, k) {
            f(a.entry(at, r, k))
        } else {
            0real
        };
    lemma_sum_range_split(here, 0, closed, s.many);
    assert forall|k: int| 0 <= k < closed implies #[trigger] here(k) == there(k) by {
        assert((s.sees)(k) == sees_entry(a, at, t, k));
        assert((s.key)(k) == a.entry(at, r, k));
    }
    lemma_sum_range_ext(here, there, 0, closed);
    assert forall|k: int| closed <= k < s.many implies #[trigger] here(k) == 0real by {
        assert((s.sees)(k) == sees_entry(a, at, t, k));
    }
    lemma_sum_range_zero(here, closed, s.many);
}

/// **A piece whose places are the entries in their order is a piece of entries.**
pub(crate) proof fn lemma_in_order(
    (a, l, u): (BlocksAsked, RowsLaid, GroupsRead),
    (z, far): (RoundSizes, spec_fn(RunStart) -> PieceAt),
)
    requires
        sees_in_order(a, l, (u.sees, u.z.places())) && reads_the_lists(a, l, (u.read, u.z.pages)),
        keys_of_pages(u, a.entries, a.near.width) && calls_of_entries(a, u),
        is_what_was_read(u, z, far) && u.z.groups == l.groups,
        z.rows == l.many && z.width == a.near.width,
    ensures
        piece_of_entries(a, l, z, far),
{
    let asks = StepAsks::Entries(a);
    assert forall|at: (RunStart, int), live: int, m: int, p: int, r: int|
        #![trigger of_one_request(l, asks.call(at), at, live), asks.call(at).is_row_of(l.row_at(at, (m, p)), r)]
        at.0.exact && asks.lists_right(at, live) && of_one_request(l, asks.call(at), at, live) && 0
            <= m < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)) && asks.call(
            at,
        ).is_row_of(l.row_at(at, (m, p)), r) && a.entries_known(at, r) && a.choice_known(
            at,
            r,
        ) implies shows_its_entries(
        a,
        l,
        at,
        (m, p, r),
        (with_places(z, far(at.0)), far(at.0)),
    ) by {
        let q = far(at.0);
        assert(q.keys == (u.keys)(at.0) && q.sees == (u.sees)(at.0) && with_places(z, q).places
            == u.z.places() && (u.marked is None ==> q.marked is None) && (u.marked matches Some(v)
            ==> q.marked == Some(v(at.0)))) by {
            reveal(is_what_was_read);
        }
        lemma_group_in_order((a, l, u), (z, q), (at, live), (m, p, r));
    }
    reveal(piece_of_entries);
}

/// One row of one group.
proof fn lemma_group_in_order(
    (a, l, u): (BlocksAsked, RowsLaid, GroupsRead),
    (base, q): (RoundSizes, PieceAt),
    (at, live): ((RunStart, int), int),
    (m, p, r): (int, int, int),
)
    requires
        sees_in_order(a, l, (u.sees, u.z.places())) && reads_the_lists(a, l, (u.read, u.z.pages)),
        keys_of_pages(u, a.entries, a.near.width) && calls_of_entries(a, u),
        u.z.groups == l.groups && base.rows == l.many && base.width == a.near.width,
        q.keys == (u.keys)(at.0) && q.sees == (u.sees)(at.0),
        u.marked is None ==> q.marked is None,
        u.marked matches Some(v) ==> q.marked == Some(v(at.0)),
        with_places(base, q).places == u.z.places(),
        at.0.exact && StepAsks::Entries(a).lists_right(at, live) && of_one_request(
            l,
            StepAsks::Entries(a).call(at),
            at,
            live,
        ),
        0 <= m < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)),
        StepAsks::Entries(a).call(at).is_row_of(l.row_at(at, (m, p)), r),
        a.entries_known(at, r) && a.choice_known(at, r),
    ensures
        shows_its_entries(a, l, at, (m, p, r), (with_places(base, q), q)),
{
    let ((w, c), t, z) = (at, l.row_at(at, (m, p)), with_places(base, q));
    let x = StepAsks::Entries(a).call(at);
    lemma_counted_row_is_live((a, l), (at, live), (m, p));
    // What each row of the group sees.
    assert forall|b: int, k: int| 0 <= b < z.rows && 0 <= k < z.places implies #[trigger] at3(
        q.sees,
        c,
        m,
        b,
        k,
    ) == truth(l.counts_at(at, (m, b)) && sees_entry(a, at, l.row_at(at, (m, b)), k)) by {
        reveal(sees_in_order);
        assert(at3((u.sees)(at.0), at.1, m, b, k) == at3(q.sees, c, m, b, k));
        assert(x.is_row_of(l.row_at(at, (m, p)), r));
    }
    // What some row sees is one of the request's entries.
    assert forall|k: int| 0 <= k < z.places && is_read(z, q, c, m, k) implies #[trigger] has_entry(
        (a, u),
        at,
        (m, r),
        k,
    ) by {
        let b = choose|b: int|
            0 <= b < z.rows && #[trigger] at3(q.sees, c, m, b, k) == HloNum::Int(1);
        assert(at3(q.sees, c, m, b, k) == truth(
            l.counts_at(at, (m, b)) && sees_entry(a, at, l.row_at(at, (m, b)), k),
        ));
        lemma_counted_row_is_live((a, l), (at, live), (m, b));
        assert(x.is_row_of(l.row_at(at, (m, 0)), r));
        assert(x.is_row_of(l.row_at(at, (m, b)), r));
        lemma_entry_at((a, l, u), (at, live), (m, b, r), k);
    }
    assert forall|k: int, e: int|
        0 <= k < z.places && 0 <= e < z.width && is_read(z, q, c, m, k) implies (#[trigger] at3(
        q.keys,
        c,
        m,
        k,
        e,
    )) is Real by {
        assert(has_entry((a, u), at, (m, r), k));
        assert(number_at((u.keys)(w), c, (m, k), e) == at3(q.keys, c, m, k, e));
    }
    if let Some(v) = q.marked {
        assert forall|k: int| 0 <= k < z.places && is_read(z, q, c, m, k) implies #[trigger] at2(
            v,
            c,
            m,
            k,
        ) == HloNum::Int(0) by {
            assert(has_entry((a, u), at, (m, r), k));
            assert(told_at(v, c, (m, k)) == at2(v, c, m, k));
        }
    }
    assert forall|h: int, f: spec_fn(Tensor) -> real| #[trigger]
        shown(z, q, HeadAt { c, m, b: p, h }).over(f) == over_its_entries(a, at, (t, r), f) by {
        let head = HeadAt { c, m, b: p, h };
        let s = shown(z, q, head);
        let closed = (a.far)(w, c).has(t);
        assert(0 <= closed <= u.z.places()) by {
            reveal(EntryCall::right);
        }
        assert forall|k: int| 0 <= k < s.many implies #[trigger] (s.sees)(k) == sees_entry(
            a,
            at,
            t,
            k,
        ) by {
            assert(at3(q.sees, c, m, p, k) == truth(
                l.counts_at(at, (m, p)) && sees_entry(a, at, t, k),
            ));
        }
        assert forall|k: int| 0 <= k < closed implies #[trigger] (s.key)(k) == a.entry(
            at,
            r,
            k,
        ) by {
            lemma_entry_at((a, l, u), (at, live), (m, p, r), k);
            assert forall|e: int| 0 <= e < z.width implies #[trigger] key_at(z, q, head, k)[e]
                == a.entry(at, r, k)[e] by {
                assert(key_at(z, q, head, k)[e] == real_of(number_at(q.keys, c, (m, k), e)));
            }
            assert(key_at(z, q, head, k) =~= a.entry(at, r, k));
        }
        lemma_sum_in_order((a, l), at, (t, r), s, f);
    }
}

/// Place `k` of group `m` has the numbers of entry `k` of request `r`, and no mark.
pub(crate) open spec fn has_entry(
    (a, u): (BlocksAsked, GroupsRead),
    at: (RunStart, int),
    (m, r): (int, int),
    k: int,
) -> bool {
    &&& forall|e: int|
        0 <= e < a.near.width ==> (#[trigger] number_at((u.keys)(at.0), at.1, (m, k), e)) is Real
    &&& u.marked matches Some(v) ==> told_at(v(at.0), at.1, (m, k)) == HloNum::Int(0)
}

// ---------------------------------------------------------------- What the groups are asked for
/// The step's tables of entries in a run on a chip, by the values of the program: the lists of
/// pages, and how many blocks are closed at each row.
pub(crate) open spec fn entry_calls(
    (page, listed, pages): (int, int, int),
    (lists, closed): (HloMeaning, HloMeaning),
) -> spec_fn(RunStart, int) -> EntryCall {
    |w: RunStart, c: int|
        EntryCall { page, listed, pages, lists: lists(w), closed: closed(w), chip: c }
}

/// **The groups are of these requests**: where a row of a group counts, `request` has its request
/// for the group.
#[verifier::opaque]
pub(crate) open spec fn groups_are_of(a: BlocksAsked, l: RowsLaid, request: HloMeaning) -> bool {
    forall|at: (RunStart, int), live: int, m: int, b: int, r: int|
        #![trigger StepAsks::Entries(a).lists_right(at, live), StepAsks::Entries(a).call(at).is_row_of(l.row_at(at, (m, b)), r)]
        StepAsks::Entries(a).lists_right(at, live) && of_one_request(
            l,
            StepAsks::Entries(a).call(at),
            at,
            live,
        ) && 0 <= m < l.groups && 0 <= b < l.many && l.counts_at(at, (m, b)) && StepAsks::Entries(
            a,
        ).call(at).is_row_of(l.row_at(at, (m, b)), r) ==> index_at(request(at.0), at.1, m)
            == HloNum::Int(r)
}

/// The requests and the rows that the step's tables are of.
pub(crate) open spec fn tables_of_step(a: BlocksAsked, (rows, requests): (int, int)) -> bool {
    forall|w: RunStart, c: int|
        (#[trigger] (a.near.calls)(w, c)).z.rows == rows && (a.near.calls)(w, c).z.requests
            == requests
}

/// A row that counts is one of the step's, and its request one of the tables'.
pub(crate) proof fn lemma_counted_row_is_one(
    (a, l): (BlocksAsked, RowsLaid),
    (rows, requests): (int, int),
    (at, live): ((RunStart, int), int),
    (m, b): (int, int),
)
    requires
        tables_of_step(a, (rows, requests)),
        StepAsks::Entries(a).lists_right(at, live) && of_one_request(
            l,
            StepAsks::Entries(a).call(at),
            at,
            live,
        ),
        0 <= m < l.groups && 0 <= b < l.many && l.counts_at(at, (m, b)),
    ensures
        told_at((l.row)(at.0), at.1, (m, b)) == HloNum::Int(l.row_at(at, (m, b))),
        0 <= l.row_at(at, (m, b)) < rows,
{
    lemma_counted_row_is_live((a, l), (at, live), (m, b));
    reveal(PagedCall::tables_right);
    reveal(PagedCall::rows_by_request);
}

/// **A text that takes the closed counts of the groups' rows asks for their entries.**
pub(crate) proof fn lemma_groups_ask(
    (a, l): (BlocksAsked, RowsLaid),
    (request, closed): (HloMeaning, HloMeaning),
    (rows, groups, many): (u64, u64, u64),
    requests: int,
)
    requires
        groups_are_of(a, l, request) && tables_of_step(a, (rows as int, requests)),
        l.groups == groups && l.many == many && typed_as(l.row, laid_type(groups, many)),
        typed_as(closed, line_of_i32(rows)),
    ensures
        groups_ask_entries(
            (a, l),
            (
                EntriesAsked {
                    request,
                    closed: means::take_rows(closed, l.row, laid_type(groups, many)),
                    counts: l.counts,
                },
                requests,
            ),
            closed,
        ),
{
    let asks = StepAsks::Entries(a);
    let taken = means::take_rows(closed, l.row, laid_type(groups, many));
    let q = EntriesAsked { request, closed: taken, counts: l.counts };
    assert forall|at: (RunStart, int), live: int, m: int, b: int, r: int|
        #![trigger asks.lists_right(at, live), asks.call(at).is_row_of(l.row_at(at, (m, b)), r)]
        asks.lists_right(at, live) && of_one_request(l, asks.call(at), at, live) && 0 <= m
            < l.groups && 0 <= b < l.many && l.counts_at(at, (m, b)) && asks.call(at).is_row_of(
            l.row_at(at, (m, b)),
            r,
        ) implies is_group_of(q, at, m, r) && 0 <= r < requests && told_at(
        (q.closed)(at.0),
        at.1,
        (m, b),
    ) == index_at(closed(at.0), at.1, l.row_at(at, (m, b))) by {
        let (w, c) = at;
        let (t, none) = (l.row_at(at, (m, b)), Seq::<int>::empty());
        lemma_counted_row_is_one((a, l), (rows as int, requests), (at, live), (m, b));
        assert(index_at(request(w), c, m) == HloNum::Int(r)) by {
            reveal(groups_are_of);
        }
        assert(closed(w).ty == line_of_i32(rows) && (l.row)(w).ty == laid_type(groups, many)) by {
            reveal(typed_as);
        }
        super::block_groups::lemma_gathered(
            (closed, l.row),
            laid_type(groups, many),
            at,
            (m, b),
            none,
        );
        assert(seq![m, b] + none =~= seq![m, b] && seq![t] + none =~= seq![t]);
        assert((a.near.calls)(w, c).z.requests == requests);
    }
    reveal(groups_ask_entries);
}

/// **A text that takes the lists of the groups' requests reads their pages**, whether the lists
/// have waited or not.
pub(crate) proof fn lemma_reads_own_lists(
    (a, l): (BlocksAsked, RowsLaid),
    (request, lists, read): (HloMeaning, HloMeaning, HloMeaning),
    (rows, requests, groups, pages): (u64, u64, u64, u64),
)
    requires
        groups_are_of(a, l, request) && tables_of_step(a, (rows as int, requests as int)),
        l.groups == groups && typed_as(request, line_of_i32(groups)),
        typed_as(lists, Ty { element: Element::I32, shape: seq![requests, pages] }),
        same_inside(
            read,
            means::take_rows(
                lists,
                request,
                Ty { element: Element::I32, shape: seq![groups, pages] },
            ),
            seq![groups, pages],
        ),
        forall|w: RunStart, c: int|
            (#[trigger] (a.far)(w, c)).lists == lists(w) && (a.far)(w, c).chip == c,
    ensures
        reads_the_lists(a, l, (read, pages as int)),
{
    let asks = StepAsks::Entries(a);
    let to = Ty { element: Element::I32, shape: seq![groups, pages] };
    assert forall|at: (RunStart, int), live: int, m: int, b: int, r: int, n: int|
        #![trigger asks.lists_right(at, live), asks.call(at).is_row_of(l.row_at(at, (m, b)), r), told_at(read(at.0), at.1, (m, n))]
        asks.lists_right(at, live) && of_one_request(l, asks.call(at), at, live) && 0 <= m
            < l.groups && 0 <= b < l.many && l.counts_at(at, (m, b)) && asks.call(at).is_row_of(
            l.row_at(at, (m, b)),
            r,
        ) && 0 <= n < pages implies told_at(read(at.0), at.1, (m, n)) == (a.far)(
        at.0,
        at.1,
    ).page_of(r, n) by {
        let ((w, c), rest, i) = (at, seq![n], seq![m, n]);
        assert(index_at(request(w), c, m) == HloNum::Int(r)) by {
            reveal(groups_are_of);
        }
        assert((a.near.calls)(w, c).z.requests == requests);
        assert(lists(w).ty.shape == seq![requests, pages] && request(w).ty == line_of_i32(groups))
            by {
            reveal(typed_as);
        }
        lemma_row_taken(w, lists(w), request(w), to, c, m, rest);
        assert(seq![m] + rest =~= i && seq![r] + rest =~= seq![r, n]);
        assert(inside(seq![groups, pages], i)) by {
            reveal(inside);
        }
        reveal(same_inside);
        assert((read(w).at)(c, i) == (means::take_rows(lists, request, to)(w).at)(c, i));
    }
    reveal(reads_the_lists);
}

// ---------------------------------------------------------------- All closed entries
/// What the read of entries is asked for by the groups `l`: each group by the request of its rows,
/// each row by how many of its request's blocks are closed at it.
#[verifier::opaque]
pub(crate) open spec fn groups_ask_entries(
    (a, l): (BlocksAsked, RowsLaid),
    (q, requests): (EntriesAsked, int),
    closed: HloMeaning,
) -> bool {
    &&& forall|at: (RunStart, int), live: int, m: int, b: int, r: int|
        #![trigger StepAsks::Entries(a).lists_right(at, live), StepAsks::Entries(a).call(at).is_row_of(l.row_at(at, (m, b)), r)]
        StepAsks::Entries(a).lists_right(at, live) && of_one_request(
            l,
            StepAsks::Entries(a).call(at),
            at,
            live,
        ) && 0 <= m < l.groups && 0 <= b < l.many && l.counts_at(at, (m, b)) && StepAsks::Entries(
            a,
        ).call(at).is_row_of(l.row_at(at, (m, b)), r) ==> is_group_of(q, at, m, r) && 0 <= r
            < requests && told_at((q.closed)(at.0), at.1, (m, b)) == index_at(
            closed(at.0),
            at.1,
            l.row_at(at, (m, b)),
        )
}

/// What a read of entries has found for one group. Its pairs stay whole: in a statement about all
/// groups the solver does not find a value that has to be taken out of one first.
proof fn lemma_found(
    z: EntryPages,
    of: (EntriesAsked, HloMeaning),
    found: (HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (g, r): (int, int),
)
    requires
        finds_entries(z, of, found) && is_group_of(of.0, (w, c), g, r),
        0 <= g < z.groups && 0 <= r < z.lists.requests,
    ensures
        forall|n: int|
            0 <= n < z.pages ==> #[trigger] told_at((found.0)(w), c, (g, n)) == ((of.1)(w).at)(
                c,
                seq![r, z.from + n],
            ),
        forall|i: int, k: int|
            0 <= i < z.rows && 0 <= k < z.places() ==> {
                let (yes, many) = (
                    told_at((of.0.counts)(w), c, (g, i)),
                    told_at((of.0.closed)(w), c, (g, i)),
                );
                let told = #[trigger] number_at((found.1)(w), c, (g, i), k);
                &&& yes == truth(false) ==> told == truth(false)
                &&& yes == truth(true) && many is Int ==> told == truth(
                    z.before() + k < many->Int_0,
                )
            },
{
    reveal(finds_entries);
    reveal(finds_entries_of);
}

/// One place of one row.
proof fn lemma_one_sees_closed(
    (a, l): (BlocksAsked, RowsLaid),
    (z, q, lists): (EntryPages, EntriesAsked, HloMeaning),
    (read, sees): (HloMeaning, HloMeaning),
    closed: HloMeaning,
    (at, live): ((RunStart, int), int),
    (m, b, r, k): (int, int, int, int),
)
    requires
        finds_entries(z, (q, lists), (read, sees)) && z.from == 0 && a.taken is None,
        z.groups == l.groups && z.rows == l.many && q.counts == l.counts,
        groups_ask_entries((a, l), (q, z.lists.requests), closed),
        forall|w: RunStart, c: int|
            (#[trigger] (a.far)(w, c)).lists == lists(w) && (a.far)(w, c).closed == closed(w) && (
            a.far)(w, c).chip == c,
        StepAsks::Entries(a).lists_right(at, live) && of_one_request(
            l,
            StepAsks::Entries(a).call(at),
            at,
            live,
        ),
        0 <= m < l.groups && 0 <= b < l.many && 0 <= k < z.places(),
        is_group_of(q, at, m, r) && 0 <= r < z.lists.requests,
        !l.counts_at(at, (m, b)) || StepAsks::Entries(a).call(at).is_row_of(
            l.row_at(at, (m, b)),
            r,
        ),
    ensures
        at3(sees(at.0), at.1, m, b, k) == truth(
            l.counts_at(at, (m, b)) && sees_entry(a, at, l.row_at(at, (m, b)), k),
        ),
{
    let (w, c) = at;
    lemma_found(z, (q, lists), (read, sees), (w, c), (m, r));
    assert(number_at(sees(w), c, (m, b), k) == at3(sees(w), c, m, b, k));
    assert(z.before() == 0) by {
        vstd::arithmetic::mul::lemma_mul_basics(z.lists.page);
    }
    assert(is_truth(told_at((l.counts)(w), c, (m, b)))) by {
        reveal(of_one_request);
    }
    if l.counts_at(at, (m, b)) {
        let t = l.row_at(at, (m, b));
        lemma_counted_row_is_live((a, l), (at, live), (m, b));
        assert((a.far)(w, c).closed_at(t) is Int) by {
            reveal(EntryCall::right);
        }
        assert(told_at((q.closed)(w), c, (m, b)) == (a.far)(w, c).closed_at(t)) by {
            reveal(groups_ask_entries);
        }
    }
}

/// **Where the places less than each row's closed count are seen**, the rows see all their closed
/// entries, at their own places; and the pages are those of their requests' lists.
pub(crate) proof fn lemma_sees_closed(
    (a, l): (BlocksAsked, RowsLaid),
    (z, q, lists): (EntryPages, EntriesAsked, HloMeaning),
    (read, sees): (HloMeaning, HloMeaning),
    closed: HloMeaning,
)
    requires
        finds_entries(z, (q, lists), (read, sees)) && z.from == 0 && a.taken is None,
        z.groups == l.groups && z.rows == l.many && q.counts == l.counts,
        groups_ask_entries((a, l), (q, z.lists.requests), closed),
        forall|w: RunStart, c: int|
            (#[trigger] (a.far)(w, c)).lists == lists(w) && (a.far)(w, c).closed == closed(w) && (
            a.far)(w, c).chip == c,
    ensures
        sees_in_order(a, l, (sees, z.places())),
        reads_the_lists(a, l, (read, z.pages)),
{
    let asks = StepAsks::Entries(a);
    assert forall|at: (RunStart, int), live: int, m: int, p: int, r: int, b: int, k: int|
        #![trigger asks.lists_right(at, live), asks.call(at).is_row_of(l.row_at(at, (m, p)), r), at3(sees(at.0), at.1, m, b, k)]
        asks.lists_right(at, live) && of_one_request(l, asks.call(at), at, live) && a.choice_known(
            at,
            r,
        ) && 0 <= m < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)) && asks.call(
            at,
        ).is_row_of(l.row_at(at, (m, p)), r) && 0 <= b < l.many && 0 <= k < z.places() implies at3(
        sees(at.0),
        at.1,
        m,
        b,
        k,
    ) == truth(l.counts_at(at, (m, b)) && sees_entry(a, at, l.row_at(at, (m, b)), k)) by {
        assert(is_group_of(q, at, m, r) && 0 <= r < z.lists.requests) by {
            reveal(groups_ask_entries);
        }
        if l.counts_at(at, (m, b)) {
            lemma_counted_row_is_live((a, l), (at, live), (m, p));
            lemma_counted_row_is_live((a, l), (at, live), (m, b));
            assert(asks.call(at).is_row_of(l.row_at(at, (m, 0)), r));
        }
        lemma_one_sees_closed(
            (a, l),
            (z, q, lists),
            (read, sees),
            closed,
            (at, live),
            (m, b, r, k),
        );
    }
    assert forall|at: (RunStart, int), live: int, m: int, b: int, r: int, n: int|
        #![trigger asks.lists_right(at, live), asks.call(at).is_row_of(l.row_at(at, (m, b)), r), told_at(read(at.0), at.1, (m, n))]
        asks.lists_right(at, live) && of_one_request(l, asks.call(at), at, live) && 0 <= m
            < l.groups && 0 <= b < l.many && l.counts_at(at, (m, b)) && asks.call(at).is_row_of(
            l.row_at(at, (m, b)),
            r,
        ) && 0 <= n < z.pages implies told_at(read(at.0), at.1, (m, n)) == (a.far)(
        at.0,
        at.1,
    ).page_of(r, n) by {
        assert(is_group_of(q, at, m, r) && 0 <= r < z.lists.requests) by {
            reveal(groups_ask_entries);
        }
        let (w, c) = at;
        lemma_found(z, (q, lists), (read, sees), (w, c), (m, r));
        assert(told_at(read(w), c, (m, n)) == (lists(w).at)(c, seq![r, z.from + n]));
    }
    reveal(sees_in_order);
    reveal(reads_the_lists);
}

} // verus!
