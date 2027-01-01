//! **The first entries of a request, where a group of rows reads whole pages of them**
//! (`lemma_reads_entries`): DeepSeek-V4 keeps one entry for each closed block of a request, and a
//! row reads those of the blocks that are closed at its position, from the first one on.
//!
//! The pages lie one behind the other in the order of the request's list, so what a row reads is
//! the front of its group's places: its truth values are true of the first ones and false of every
//! other, and what stands there is the pool's, to the bit. A text may read a request's pages in
//! pieces, one behind the other (`EntryPages::from`); each has its own part of the entries, and
//! two parts that meet are one (`lemma_parts_meet`).
//!
//! How many entries a row reads is a number that the text has, `EntriesAsked::closed`. That it is
//! how many blocks are closed is the contract's to say.
//!
//! What a text has to do for it is two statements by values: it finds the pages and who sees what
//! (`finds_entries`), and it takes them (`last_pages::takes_pages`).
#[cfg(verus_keep_ghost)]
use super::{
    last_pages::*,
    last_rows::*,
    rows::{numbers_at, TensorNumbers},
};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
use crate::proofs::last_rows::ListSizes;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse},
    mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is read
/// How much is read. `lists.page` is how many entries a page has.
pub ghost struct EntryPages {
    /// Groups.
    pub groups: int,
    /// Rows of a group.
    pub rows: int,
    /// The first page of a request's list that is read.
    pub from: int,
    /// How many are read.
    pub pages: int,
    /// The lists.
    pub lists: ListSizes,
}

impl EntryPages {
    /// Places that a group reads.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn places(self) -> int {
        self.pages * self.lists.page
    }

    /// Entries of a request in front of the pages that are read.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn before(self) -> int {
        self.from * self.lists.page
    }

    /// The same pages, as those of a window are fetched.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn fetched(self) -> PageSizes {
        PageSizes {
            groups: self.groups,
            rows: self.rows,
            window: 1,
            pages: self.pages,
            lists: self.lists,
        }
    }
}

/// How the rows stand in groups, and how much each reads.
pub ghost struct EntriesAsked {
    /// `[groups]`: the request of each.
    pub request: HloMeaning,
    /// `[groups, rows]`: how many entries of its request each row reads.
    pub closed: HloMeaning,
    /// The same shape: whether the row is one of the group.
    pub counts: HloMeaning,
}

/// Group `g` is of request `r`.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn is_group_of(q: EntriesAsked, (w, c): (RunStart, int), g: int, r: int) -> bool {
    index_at((q.request)(w), c, g) == HloNum::Int(r)
}

/// **The text finds the pages and who sees what**: the pages of the group's request from page
/// `from` on, and for each row the places whose entry is less than its number.
#[verifier::opaque]
pub open spec fn finds_entries(
    z: EntryPages,
    (q, lists): (EntriesAsked, HloMeaning),
    (read, sees): (HloMeaning, HloMeaning),
) -> bool {
    forall|w: RunStart, c: int, g: int, r: int| #[trigger]
        is_group_of(q, (w, c), g, r) && 0 <= g < z.groups && 0 <= r < z.lists.requests
            ==> finds_entries_of(z, (q, lists), (read, sees), (w, c), (g, r))
}

/// The same of one group.
#[verifier::opaque]
pub open spec fn finds_entries_of(
    z: EntryPages,
    (q, lists): (EntriesAsked, HloMeaning),
    (read, sees): (HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (g, r): (int, int),
) -> bool {
    &&& forall|n: int|
        0 <= n < z.pages ==> #[trigger] told_at(read(w), c, (g, n)) == (lists(w).at)(
            c,
            seq![r, z.from + n],
        )
    &&& forall|i: int, k: int|
        0 <= i < z.rows && 0 <= k < z.places() ==> {
            let (yes, of) = (told_at((q.counts)(w), c, (g, i)), told_at((q.closed)(w), c, (g, i)));
            let told = #[trigger] number_at(sees(w), c, (g, i), k);
            &&& yes == truth(false) ==> told == truth(false)
            &&& yes == truth(true) && of is Int ==> told == truth(z.before() + k < of->Int_0)
        }
}

// ---------------------------------------------------------------- What it comes to
/// The line of the array that entry `j` of request `r` has: the place on the page that the list
/// names, its pages laid one behind the other.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn entry_line((lists, c): (HloValue, int), page: int, (r, j): (int, int)) -> int {
    (lists.at)(c, seq![r, j / page])->Int_0 * page + j % page
}

/// **Entries `from .. to` of request `r`**, the oldest first, as the array `x` has them.
#[verifier::opaque]
pub open spec fn entries_of(
    (x, wide): (HloValue, int),
    (lists, page, c): (HloValue, int, int),
    r: int,
    (from, to): (int, int),
) -> Seq<TensorNumbers> {
    Seq::new(
        (to - from) as nat,
        |m: int|
            numbers_at(
                wide as nat,
                |e: int|
                    (x.at)(
                        c,
                        in_line(x.ty.shape, wide, entry_line((lists, c), page, (r, from + m)), e),
                    ),
            ),
    )
}

/// How far a row with `n` entries reads in the pages.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn read_up_to(z: EntryPages, n: int) -> int {
    if n < z.before() {
        z.before()
    } else if n < z.before() + z.places() {
        n
    } else {
        z.before() + z.places()
    }
}

/// The pages that hold the first `n` entries of request `r` are named by its list, and the pool
/// has `pages` pages.
#[verifier::opaque]
pub open spec fn entries_listed(
    (lists, page, c): (HloValue, int, int),
    pages: int,
    (r, n): (int, int),
) -> bool {
    forall|p: int|
        0 <= p && p * page < n ==> {
            let named = #[trigger] told_at(lists, c, (r, p));
            named is Int && 0 <= named->Int_0 < pages
        }
}

/// Place `k` of pages that begin with page `from`: which page it is on, and where.
proof fn lemma_entry_of(from: int, k: int, (pages, page): (int, int))
    requires
        0 <= from && 0 < page && 0 <= k < pages * page,
    ensures
        (from * page + k) / page == from + k / page && (from * page + k) % page == k % page,
        0 <= k / page < pages && (from + k / page) * page <= from * page + k && 0 <= from * page,
{
    lemma_on_its_page(k, pages, page);
    lemma_mul_is_distributive_add_other_way(page, from, k / page);
    lemma_fundamental_div_mod(k, page);
    lemma_mul_is_commutative(page, k / page);
    lemma_fundamental_div_mod_converse(from * page + k, page, from + k / page, k % page);
    lemma_mul_nonnegative(from, page);
}

/// A place whose entry the request has shows the numbers of that entry.
proof fn lemma_one_entry(
    (z, q, lists): (EntryPages, EntriesAsked, HloMeaning),
    (array, wide, pages): (HloMeaning, int, int),
    (seen, read, sees): (HloMeaning, HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (g, r, n): (int, int, int),
    (k, e): (int, int),
)
    requires
        finds_entries(z, (q, lists), (read, sees)),
        takes_pages(z.fetched(), (array, wide, pages * z.lists.page), read, seen),
        is_group_of(q, (w, c), g, r) && 0 <= g < z.groups && 0 <= r < z.lists.requests,
        0 <= z.from && 0 < z.lists.page && 0 <= k < z.places() && 0 <= e < wide,
        z.before() + k < n && entries_listed((lists(w), z.lists.page, c), pages, (r, n)),
    ensures
        number_at(seen(w), c, (g, k), e) == (array(w).at)(
            c,
            in_line(
                array(w).ty.shape,
                wide,
                entry_line((lists(w), c), z.lists.page, (r, z.before() + k)),
                e,
            ),
        ),
{
    reveal(finds_entries_of);
    let page = z.lists.page;
    let p = k / page;
    lemma_entry_of(z.from, k, (z.pages, page));
    assert(finds_entries_of(z, (q, lists), (read, sees), (w, c), (g, r))) by {
        reveal(finds_entries);
    }
    let named = told_at(lists(w), c, (r, z.from + p));
    assert(named is Int && 0 <= named->Int_0 < pages) by {
        reveal(entries_listed);
    }
    assert(told_at(read(w), c, (g, p)) == named);
    lemma_mul_inequality(named->Int_0 + 1, pages, page);
    reveal(takes_pages);
}

/// **A text that finds the pages and takes them shows each row that counts its request's first
/// entries**, as far as they lie on these pages: they stand in front.
pub proof fn lemma_reads_entries(
    (z, q, lists): (EntryPages, EntriesAsked, HloMeaning),
    (array, wide, pages): (HloMeaning, int, int),
    (seen, read, sees): (HloMeaning, HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (g, i): (int, int),
    (r, n): (int, int),
)
    requires
        finds_entries(z, (q, lists), (read, sees)),
        takes_pages(z.fetched(), (array, wide, pages * z.lists.page), read, seen),
        is_group_of(q, (w, c), g, r) && 0 <= g < z.groups && 0 <= r < z.lists.requests,
        0 <= z.from && 0 <= z.pages && 0 < z.lists.page && 0 <= i < z.rows && 0 <= wide,
        told_at((q.counts)(w), c, (g, i)) == truth(true),
        told_at((q.closed)(w), c, (g, i)) == HloNum::Int(n),
        entries_listed((lists(w), z.lists.page, c), pages, (r, n)),
    ensures
        stands_in_pages(
            (seen(w), sees(w)),
            (c, g, i),
            (z.places(), 0),
            entries_of(
                (array(w), wide),
                (lists(w), z.lists.page, c),
                r,
                (z.before(), read_up_to(z, n)),
            ),
        ),
{
    reveal(entries_of);
    reveal(finds_entries_of);
    let (of, to) = ((lists(w), z.lists.page, c), read_up_to(z, n));
    let members = entries_of((array(w), wide), of, r, (z.before(), to));
    lemma_mul_nonnegative(z.pages, z.lists.page);
    assert(finds_entries_of(z, (q, lists), (read, sees), (w, c), (g, r))) by {
        reveal(finds_entries);
    }
    assert(members.len() == to - z.before());
    assert forall|k: int, e: int|
        0 <= k < members.len() && 0 <= e < members[k - 0].len() implies #[trigger] number_at(
        seen(w),
        c,
        (g, k),
        e,
    ) == members[k - 0].get(e) by {
        lemma_one_entry(
            (z, q, lists),
            (array, wide, pages),
            (seen, read, sees),
            (w, c),
            (g, r, n),
            (k, e),
        );
    }
}

/// **Two parts of a request's entries that meet are one part.** So pages read in pieces, one
/// behind the other, have all entries, and each once.
pub proof fn lemma_parts_meet(
    x: (HloValue, int),
    of: (HloValue, int, int),
    r: int,
    (from, mid, to): (int, int, int),
)
    requires
        from <= mid <= to,
    ensures
        entries_of(x, of, r, (from, mid)) + entries_of(x, of, r, (mid, to)) == entries_of(
            x,
            of,
            r,
            (from, to),
        ),
{
    reveal(entries_of);
    let (a, b, all) = (
        entries_of(x, of, r, (from, mid)),
        entries_of(x, of, r, (mid, to)),
        entries_of(x, of, r, (from, to)),
    );
    assert forall|m: int| 0 <= m < all.len() implies (a + b)[m] == all[m] by {
        if m >= mid - from {
            assert(mid + (m - (mid - from)) == from + m);
        }
    }
    assert(a + b =~= all);
}

/// A row that reads three of the four entries on two pages, and one of the second piece's.
proof fn example_read_up_to()
    ensures
        ({
            let lists = ListSizes { requests: 1, listed: 4, page: 2 };
            let first = EntryPages { groups: 1, rows: 1, from: 0, pages: 2, lists };
            let next = EntryPages { from: 2, ..first };
            &&& read_up_to(first, 3) == 3 && read_up_to(next, 3) == 4 && next.before() == 4
            &&& read_up_to(first, 5) == 4 && read_up_to(next, 5) == 5
        }),
{
}

} // verus!
