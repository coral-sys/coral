//! **The whole pages that a group of rows reads are the contract's window to each of its rows**
//! (`lemma_piece_stretch`), and they are a piece that the attention can work with
//! (`lemma_piece_right`): what stands between the read of pages ([`super::last_pages`]) and the
//! attention over pieces ([`super::block_rounds`]).
//!
//! What a kept row's numbers are made of is not said: they are those that `KeptLines` has for the
//! line of the place. **Of a place it is asked only where the whole kept row is numbers**
//! (`keys_of_pages`): then the place has them and no mark. Of a row that has no number somewhere
//! nothing is asked: the text may make a number of it, and mark the place.
#[cfg(verus_keep_ghost)]
use super::{
    attended::*, attention::*, block_rounds::*, block_window::stretch, last_pages::*, last_rows::*,
};
#[cfg(verus_keep_ghost)]
use super::{block_told::*, rows::real_of};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
use crate::proofs::{
    last_pages::{GroupedRows, PageSizes},
    last_rows::LastRows,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is read
/// A read of whole pages for groups of rows, in the program's values.
pub ghost struct GroupsRead {
    /// How much is read.
    pub z: PageSizes,
    /// How the rows stand in the groups.
    pub q: GroupedRows,
    /// The requests' lists of pages.
    pub lists: HloMeaning,
    /// The pages, `[groups, pages]`.
    pub read: HloMeaning,
    /// Who sees what, `[groups, rows, places]`.
    pub sees: HloMeaning,
    /// The kept rows at the places, as numbers, `[groups, places, width]`.
    pub keys: HloMeaning,
    /// Whether a place is marked, `[groups, places]`, if the kept rows have marks.
    pub marked: Option<HloMeaning>,
    /// Lines of the pool.
    pub lines: int,
    /// An array of the pool.
    pub array: LastRows,
}

/// A kept row is numbers, all `width` of them.
#[verifier::opaque]
pub open spec fn line_is_numbers(
    kept: KeptLines,
    (w, c): (RunStart, int),
    line: int,
    width: int,
) -> bool {
    forall|e: int| 0 <= e < width ==> (#[trigger] (kept.number)(w, c, line, e)) is Real
}

/// Place `k` of group `g` has the numbers of this line, and no mark.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn has_the_line(
    u: GroupsRead,
    kept: KeptLines,
    (w, c): (RunStart, int),
    (g, k): (int, int),
    (line, width): (int, int),
) -> bool {
    &&& forall|e: int|
        0 <= e < width ==> #[trigger] number_at((u.keys)(w), c, (g, k), e) == (kept.number)(
            w,
            c,
            line,
            e,
        )
    &&& u.marked matches Some(v) ==> told_at(v(w), c, (g, k)) == HloNum::Int(0)
}

/// A place of a page of the pool has that page's kept row, if it is numbers.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn place_is_kept(
    u: GroupsRead,
    kept: KeptLines,
    (w, c): (RunStart, int),
    (g, k): (int, int),
    width: int,
) -> bool {
    let of = told_at((u.read)(w), c, (g, k / u.z.lists.page));
    let line = of->Int_0 * u.z.lists.page + k % u.z.lists.page;
    of is Int && 0 <= of->Int_0 && (of->Int_0 + 1) * u.z.lists.page <= u.lines && line_is_numbers(
        kept,
        (w, c),
        line,
        width,
    ) ==> has_the_line(u, kept, (w, c), (g, k), (line, width))
}

/// **Each place has the kept row of its line, if that is numbers**: place `k` of a group that of
/// place `k mod page` of the page that was read there.
#[verifier::opaque]
pub open spec fn keys_of_pages(u: GroupsRead, kept: KeptLines, width: int) -> bool {
    forall|w: RunStart, c: int, g: int, k: int|
        w.exact && 0 <= g < u.z.groups && 0 <= k < u.z.places() ==> #[trigger] place_is_kept(
            u,
            kept,
            (w, c),
            (g, k),
            width,
        )
}

/// The read is of what the rows ask: their window, out of the pages that their requests have.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn reads_what_is_asked(u: GroupsRead, a: WindowAsked) -> bool {
    &&& finds_pages(u.z, (u.q, u.lists), (u.read, u.sees)) && keys_of_pages(u, a.kept, a.width)
    &&& calls_of(a.calls, (u.z.lists, u.lines, u.array), u.lists)
    &&& u.z.reach_all() && u.z.window == a.window && u.array.places == a.window
}

/// **Group `g` is of request `r` alone**, its first row at `o`: each of its rows counts and is row
/// `step(b)` of the step, one of that request, or it does not count.
#[verifier::opaque]
pub open spec fn is_of_one_request(
    u: GroupsRead,
    x: PagedCall,
    (w, c): (RunStart, int),
    (g, r, o): (int, int, int),
    step: spec_fn(int) -> int,
) -> bool {
    forall|b: int|
        0 <= b < u.z.rows ==> #[trigger] told_at((u.q.counts)(w), c, (g, b)) == truth(false)
            || row_of_group((u.z, u.q), x, (w, c), (g, b), (step(b), r, o))
}

/// The piece of a group in one run, and its sizes.
pub(crate) open spec fn is_piece_of(
    u: GroupsRead,
    a: WindowAsked,
    w: RunStart,
    (z, p): (RoundSizes, PieceAt),
) -> bool {
    &&& p.keys == (u.keys)(w) && p.sees == (u.sees)(w)
    &&& match u.marked {
        None => p.marked is None,
        Some(v) => p.marked == Some(v(w)),
    }
    &&& z.rows == u.z.rows && z.places == u.z.places() && z.width == a.width && z.heads == a.heads
}

// ---------------------------------------------------------------- One place
/// Where place `k` lies among the request's positions.
pub(crate) open spec fn position_at(z: PageSizes, o: int, k: int) -> int {
    (oldest(o, z.window) / z.lists.page) * z.lists.page + k
}

/// A place of a group at a position that its request has, and where the kept row is numbers: the
/// place has that row, and no mark.
proof fn lemma_key_at(
    (u, a): (GroupsRead, WindowAsked),
    (w, c, live): (RunStart, int, int),
    (g, r, o): (int, int, int),
    k: int,
)
    requires
        w.exact && reads_what_is_asked(u, a) && (a.calls)(w, c).tables_right(live),
        0 <= g < u.z.groups && 0 <= k < u.z.places(),
        begins_at(u.q, (w, c), g, (r, o)) && 0 <= r < u.z.lists.requests,
        0 <= o < u.z.lists.listed * u.z.lists.page,
        position_at(u.z, o, k) < u.z.lists.listed * u.z.lists.page,
        forall|e: int|
            0 <= e < a.width ==> (#[trigger] a.number(
                (w, c),
                r,
                position_at(u.z, o, k),
                e,
            )) is Real,
    ensures
        forall|e: int|
            0 <= e < a.width ==> #[trigger] number_at((u.keys)(w), c, (g, k), e) == a.number(
                (w, c),
                r,
                position_at(u.z, o, k),
                e,
            ),
        u.marked matches Some(v) ==> told_at(v(w), c, (g, k)) == HloNum::Int(0),
        0 <= position_at(u.z, o, k),
{
    let (x, page, j) = ((a.calls)(w, c), u.z.lists.page, position_at(u.z, o, k));
    lemma_page_read(
        (u.z, u.q, u.lists),
        (u.lines, u.array),
        a.calls,
        (u.read, u.sees),
        (w, c, live),
        (g, r),
        (o, k),
    );
    assert(x.z.page == page && x.chip == c) by {
        reveal(calls_of);
    }
    let line = line_at(x, r, j);
    assert(line == line_of(x, r, j));
    assert(line_is_numbers(a.kept, (w, c), line, a.width)) by {
        reveal(line_is_numbers);
        assert forall|e: int| 0 <= e < a.width implies (#[trigger] (a.kept.number)(
            w,
            c,
            line,
            e,
        )) is Real by {
            assert(a.number((w, c), r, j, e) is Real);
        }
    }
    assert(place_is_kept(u, a.kept, (w, c), (g, k), a.width)) by {
        reveal(keys_of_pages);
    }
}

/// What a row of the group that counts sees: the positions of its window, which its request has.
proof fn lemma_row_sees(
    (u, a): (GroupsRead, WindowAsked),
    (w, c, live): (RunStart, int, int),
    (g, b): (int, int),
    (t, r, o): (int, int, int),
    k: int,
)
    requires
        reads_what_is_asked(u, a) && (a.calls)(w, c).tables_right(live),
        row_of_group((u.z, u.q), (a.calls)(w, c), (w, c), (g, b), (t, r, o)),
        0 <= k < u.z.places(),
    ensures
        ({
            let (own, j) = ((a.calls)(w, c).position(t, r), position_at(u.z, o, k));
            &&& number_at((u.sees)(w), c, (g, b), k) == truth(own - a.window < j <= own)
            &&& own < u.z.lists.listed * u.z.lists.page && 0 <= r < u.z.lists.requests
        }),
{
    let (x, page) = ((a.calls)(w, c), u.z.lists.page);
    let own = x.position(t, r);
    lemma_place_of_row(x, live, t, r);
    assert(x.z.requests == u.z.lists.requests && own < u.z.lists.listed * page) by {
        reveal(calls_of);
        reveal(PagedCall::tables_right);
        reveal(PagedCall::lengths_right);
    }
    assert(finds_group(
        u.z,
        (u.q, u.lists),
        (u.read, u.sees),
        (w, c),
        (g, r, oldest(o, u.z.window) / page),
    )) by {
        reveal(finds_pages);
    }
}

// ---------------------------------------------------------------- The row's window
/// A place that a row of the group sees: it has the kept row at a position of that row's window,
/// all numbers, and no mark.
proof fn lemma_seen_place(
    (u, a): (GroupsRead, WindowAsked),
    (w, c, live): (RunStart, int, int),
    (g, b): (int, int),
    (t, r, o): (int, int, int),
    k: int,
)
    requires
        w.exact && reads_what_is_asked(u, a) && (a.calls)(w, c).tables_right(live),
        row_of_group((u.z, u.q), (a.calls)(w, c), (w, c), (g, b), (t, r, o)),
        a.request_known((w, c), r) && 0 <= k < u.z.places(),
        number_at((u.sees)(w), c, (g, b), k) == HloNum::Int(1),
    ensures
        forall|e: int|
            0 <= e < a.width ==> (#[trigger] number_at((u.keys)(w), c, (g, k), e)) is Real
                && number_at((u.keys)(w), c, (g, k), e) == a.number(
                (w, c),
                r,
                position_at(u.z, o, k),
                e,
            ),
        u.marked matches Some(v) ==> told_at(v(w), c, (g, k)) == HloNum::Int(0),
{
    let (x, j) = ((a.calls)(w, c), position_at(u.z, o, k));
    lemma_row_sees((u, a), (w, c, live), (g, b), (t, r, o), k);
    lemma_first_page(oldest(o, u.z.window), u.z.lists.page);
    assert forall|e: int| 0 <= e < a.width implies (#[trigger] a.number(
        (w, c),
        r,
        j,
        e,
    )) is Real by {
        reveal(WindowAsked::request_known);
        assert(x.is_row_of(t, r));
    }
    lemma_key_at((u, a), (w, c, live), (g, r, o), k);
}

/// **What a row of a group is shown is its window**: one stretch of the places, and in it the kept
/// rows at its request's positions from `reads_from` on up to its own.
pub(crate) proof fn lemma_piece_stretch(
    (u, a): (GroupsRead, WindowAsked),
    (w, live): (RunStart, int),
    (z, p): (RoundSizes, PieceAt),
    at: HeadAt,
    (t, r, o): (int, int, int),
)
    requires
        w.exact && reads_what_is_asked(u, a) && (a.calls)(w, at.c).tables_right(live),
        is_piece_of(u, a, w, (z, p)),
        row_of_group((u.z, u.q), (a.calls)(w, at.c), (w, at.c), (at.m, at.b), (t, r, o)),
        a.request_known((w, at.c), r),
    ensures
        ({
            let own = (a.calls)(w, at.c).position(t, r);
            let from = reads_from(own, a.window);
            stretch(
                shown(z, p, at),
                place_in_pages(u.z, o, from),
                Seq::new((own + 1 - from) as nat, |m: int| a.row((w, at.c), r, from + m)),
            )
        }),
{
    let (x, c, g, page) = ((a.calls)(w, at.c), at.c, at.m, u.z.lists.page);
    let own = x.position(t, r);
    let from = reads_from(own, a.window);
    let (first, n, s) = (place_in_pages(u.z, o, from), own + 1 - from, shown(z, p, at));
    let rows = Seq::new(n as nat, |m: int| a.row((w, c), r, from + m));
    lemma_first_page(oldest(o, u.z.window), page);
    assert(0 <= first && 0 < n && first + n <= u.z.places());
    lemma_row_sees((u, a), (w, c, live), (g, at.b), (t, r, o), 0);
    assert forall|k: int| 0 <= k < s.many implies #[trigger] (s.sees)(k) == (first <= k < first
        + rows.len()) by {
        lemma_row_sees((u, a), (w, c, live), (g, at.b), (t, r, o), k);
        assert((s.sees)(k) == (number_at(p.sees, c, (g, at.b), k) == HloNum::Int(1)));
    }
    assert forall|k: int| first <= k < first + rows.len() implies #[trigger] (s.key)(k) == rows[k
        - first] by {
        let j = position_at(u.z, o, k);
        assert(j == from + (k - first));
        lemma_row_sees((u, a), (w, c, live), (g, at.b), (t, r, o), k);
        lemma_seen_place((u, a), (w, c, live), (g, at.b), (t, r, o), k);
        assert forall|e: int| 0 <= e < z.width implies #[trigger] key_at(z, p, at, k)[e] == a.row(
            (w, c),
            r,
            j,
        )[e] by {
            assert(key_at(z, p, at, k)[e] == real_of(number_at(p.keys, c, (g, k), e)));
        }
        assert(key_at(z, p, at, k) =~= a.row((w, c), r, j));
    }
}

/// **The piece is right for the row**, if the rows of its request read numbers in this step and its
/// own query is numbers: every truth of its group is known, and each place that one of the group's
/// rows reads has numbers, with no mark.
pub(crate) proof fn lemma_piece_right(
    (u, a): (GroupsRead, WindowAsked),
    (w, live): (RunStart, int),
    (z, query, p): (RoundSizes, HloValue, PieceAt),
    at: HeadAt,
    (t, r, o): (int, int, int),
    step: spec_fn(int) -> int,
)
    requires
        w.exact && reads_what_is_asked(u, a) && (a.calls)(w, at.c).tables_right(live),
        is_piece_of(u, a, w, (z, p)),
        row_of_group((u.z, u.q), (a.calls)(w, at.c), (w, at.c), (at.m, at.b), (t, r, o)),
        is_of_one_request(u, (a.calls)(w, at.c), (w, at.c), (at.m, r, o), step),
        a.request_known((w, at.c), r) && a.row_known((w, at.c), t) && 0 <= at.h < a.heads,
        forall|e: int|
            0 <= e < a.width ==> #[trigger] at4(query, at.c, at.m, at.b, at.h, e) == at3(
                (a.query)(w),
                at.c,
                t,
                at.h,
                e,
            ),
    ensures
        piece_right(z, query, p, at),
{
    let (x, c, g) = ((a.calls)(w, at.c), at.c, at.m);
    lemma_row_sees((u, a), (w, c, live), (g, at.b), (t, r, o), 0);
    assert forall|b: int, k: int| 0 <= b < z.rows && 0 <= k < z.places implies is_truth(
        #[trigger] at3(p.sees, c, g, b, k),
    ) by {
        lemma_group_sees((u, a), (w, c, live), (g, r, o), step, (b, k));
        assert(at3(p.sees, c, g, b, k) == number_at((u.sees)(w), c, (g, b), k));
    }
    assert forall|k: int, e: int|
        0 <= k < z.places && 0 <= e < z.width && is_read(z, p, c, g, k) implies (#[trigger] at3(
        p.keys,
        c,
        g,
        k,
        e,
    )) is Real by {
        lemma_read_place((u, a), (w, live), (z, p), at, (r, o), step, k);
    }
    if let Some(v) = p.marked {
        assert forall|k: int| 0 <= k < z.places && is_read(z, p, c, g, k) implies #[trigger] at2(
            v,
            c,
            g,
            k,
        ) == HloNum::Int(0) by {
            lemma_read_place((u, a), (w, live), (z, p), at, (r, o), step, k);
        }
        assert forall|k: int|
            0 <= k < z.places && (#[trigger] at3(p.sees, c, g, at.b, k)) == HloNum::Int(
                1,
            ) implies !is_marked(p, c, g, k) by {
            assert(is_read(z, p, c, g, k));
            assert(at2(v, c, g, k) == HloNum::Int(0));
        }
    }
    reveal(WindowAsked::row_known);
    reveal(piece_right);
}

/// A place that some row of a group of one request reads has numbers, and no mark.
proof fn lemma_read_place(
    (u, a): (GroupsRead, WindowAsked),
    (w, live): (RunStart, int),
    (z, p): (RoundSizes, PieceAt),
    at: HeadAt,
    (r, o): (int, int),
    step: spec_fn(int) -> int,
    k: int,
)
    requires
        w.exact && reads_what_is_asked(u, a) && (a.calls)(w, at.c).tables_right(live),
        is_piece_of(u, a, w, (z, p)) && a.request_known((w, at.c), r),
        is_of_one_request(u, (a.calls)(w, at.c), (w, at.c), (at.m, r, o), step),
        begins_at(u.q, (w, at.c), at.m, (r, o)) && 0 <= at.m < u.z.groups && 0 <= r
            < u.z.lists.requests,
        0 <= o < u.z.lists.listed * u.z.lists.page,
        0 <= k < z.places && is_read(z, p, at.c, at.m, k),
    ensures
        forall|e: int| 0 <= e < z.width ==> (#[trigger] at3(p.keys, at.c, at.m, k, e)) is Real,
        p.marked matches Some(v) ==> at2(v, at.c, at.m, k) == HloNum::Int(0),
{
    let (c, g) = (at.c, at.m);
    let b = choose|b: int| 0 <= b < z.rows && #[trigger] at3(p.sees, c, g, b, k) == HloNum::Int(1);
    lemma_group_sees((u, a), (w, c, live), (g, r, o), step, (b, k));
    assert(at3(p.sees, c, g, b, k) == number_at((u.sees)(w), c, (g, b), k));
    lemma_seen_place((u, a), (w, c, live), (g, b), (step(b), r, o), k);
    assert forall|e: int| 0 <= e < z.width implies (#[trigger] at3(p.keys, c, g, k, e)) is Real by {
        assert(at3(p.keys, c, g, k, e) == number_at((u.keys)(w), c, (g, k), e));
    }
    if let Some(v) = u.marked {
        assert(at2(v(w), c, g, k) == told_at(v(w), c, (g, k)));
    }
}

/// What any row of a group of one request sees at a place is known; and if it sees it, it counts.
proof fn lemma_group_sees(
    (u, a): (GroupsRead, WindowAsked),
    (w, c, live): (RunStart, int, int),
    (g, r, o): (int, int, int),
    step: spec_fn(int) -> int,
    (b, k): (int, int),
)
    requires
        reads_what_is_asked(u, a) && (a.calls)(w, c).tables_right(live),
        is_of_one_request(u, (a.calls)(w, c), (w, c), (g, r, o), step),
        begins_at(u.q, (w, c), g, (r, o)) && 0 <= g < u.z.groups && 0 <= r < u.z.lists.requests,
        0 <= o < u.z.lists.listed * u.z.lists.page,
        0 <= b < u.z.rows && 0 <= k < u.z.places(),
    ensures
        is_truth(number_at((u.sees)(w), c, (g, b), k)),
        number_at((u.sees)(w), c, (g, b), k) == HloNum::Int(1) ==> row_of_group(
            (u.z, u.q),
            (a.calls)(w, c),
            (w, c),
            (g, b),
            (step(b), r, o),
        ),
{
    reveal(is_of_one_request);
    if told_at((u.q.counts)(w), c, (g, b)) == truth(false) {
        assert(finds_group(
            u.z,
            (u.q, u.lists),
            (u.read, u.sees),
            (w, c),
            (g, r, oldest(o, u.z.window) / u.z.lists.page),
        )) by {
            reveal(finds_pages);
        }
    } else {
        lemma_row_sees((u, a), (w, c, live), (g, b), (step(b), r, o), k);
    }
}

} // verus!
