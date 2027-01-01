//! **The places of a row's taken entries as a list** (`lists_the_taken`): the words of a statement,
//! and the counting that it rests on.
//!
//! A row's truths stand in pages of 32. Place `j` of the list is behind `P` whole pages, those that
//! have, with all before them, at most `j` true; and on page `P` behind `B` bits, those that have
//! too few in the same way. Then entry `32 P + B` is true and has just `j` true ones before it
//! (`lemma_place`), and a list of such entries is the one asked (`lemma_row_listed`). Nothing of a
//! program is in this file.
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::HloValue, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::truth_words::opened_by;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::{one_each_token, sum_among};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::{lemma_int_range, set_int_range};

verus! {

// ---------------------------------------------------------------- The statement
/// Place `j` of row `t`'s list.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn place_at(places: HloValue, c: int, t: int, j: int) -> HloNum {
    (places.at)(c, seq![t, j])
}

/// Entry `k` is taken by row `t`: its truth is set.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn is_taken(on: HloValue, c: int, t: int, k: int) -> bool {
    (on.at)(c, seq![t, k]) == truth(true)
}

/// **The list of row `t` has each taken entry once, in their order, and -1 elsewhere.**
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn row_is_listed(
    on: HloValue,
    places: HloValue,
    (c, t): (int, int),
    (entries, most): (int, int),
) -> bool {
    &&& forall|j: int|
        0 <= j < most ==> (#[trigger] place_at(places, c, t, j)) is Int && -1 <= place_at(
            places,
            c,
            t,
            j,
        )->Int_0 < entries
    &&& forall|j: int|
        0 <= j < most && 0 <= (#[trigger] place_at(places, c, t, j))->Int_0 ==> is_taken(
            on,
            c,
            t,
            place_at(places, c, t, j)->Int_0,
        )
    &&& forall|i: int, j: int|
        0 <= i < j < most && 0 <= place_at(places, c, t, i)->Int_0 && 0 <= place_at(
            places,
            c,
            t,
            j,
        )->Int_0 ==> (#[trigger] place_at(places, c, t, i))->Int_0 < (#[trigger] place_at(
            places,
            c,
            t,
            j,
        ))->Int_0
    &&& forall|k: int|
        0 <= k < entries && #[trigger] is_taken(on, c, t, k) ==> exists|j: int|
            0 <= j < most && (#[trigger] place_at(places, c, t, j)) == HloNum::Int(k)
}

/// **Of each row whose words are there and that has taken no more than `most`, `places` lists the
/// entries that the bits of its words name.** Of another row it says nothing, and such a row takes
/// nothing from those beside it.
#[verifier::opaque]
pub open spec fn lists_the_taken(
    (words, places): (HloMeaning, HloMeaning),
    (rows, pages, most): (u64, u64, u64),
) -> bool {
    forall|w: RunStart, c: int, t: int|
        w.exact && 0 <= t < rows && (forall|p: int|
            0 <= p < pages ==> (#[trigger] place_at(words(w), c, t, p)) is Int) && set_int_range(
            0,
            pages * 32,
        ).filter(|k: int| is_taken(opened_by(words, rows, pages)(w), c, t, k)).len() <= most
            ==> #[trigger] row_is_listed(
            opened_by(words, rows, pages)(w),
            places(w),
            (c, t),
            (pages * 32, most as int),
        )
}

// ---------------------------------------------------------------- Counting
/// How many of the first `n` are true.
pub(crate) open spec fn count(p: spec_fn(int) -> bool, n: int) -> int {
    sum_among(p, one_each_token(), n)
}

/// A count grows by none or one at each step.
pub(crate) proof fn lemma_count_grows(p: spec_fn(int) -> bool, a: int, b: int)
    requires
        0 <= a <= b,
    ensures
        0 <= count(p, a) <= count(p, b) <= count(p, a) + (b - a),
    decreases b,
{
    if a < b {
        lemma_count_grows(p, a, b - 1);
    } else if 0 < a {
        lemma_count_grows(p, a - 1, a - 1);
    }
}

/// Two counts of the same truths are one.
pub(crate) proof fn lemma_count_same(p: spec_fn(int) -> bool, q: spec_fn(int) -> bool, n: int)
    requires
        forall|k: int| 0 <= k < n ==> #[trigger] p(k) == q(k),
    ensures
        count(p, n) == count(q, n),
    decreases n,
{
    if 0 < n {
        lemma_count_same(p, q, n - 1);
        assert(p(n - 1) == q(n - 1));
    }
}

/// The count from `a` on is the difference of two from the start.
pub(crate) proof fn lemma_count_from(p: spec_fn(int) -> bool, a: int, n: int)
    requires
        0 <= a && 0 <= n,
    ensures
        count(|i: int| p(a + i), n) == count(p, a + n) - count(p, a),
    decreases n,
{
    if 0 < n {
        lemma_count_from(p, a, n - 1);
    }
}

/// The count is the number of members.
pub(crate) proof fn lemma_count_members(p: spec_fn(int) -> bool, n: int)
    requires
        0 <= n,
    ensures
        set_int_range(0, n).filter(p).len() == count(p, n),
    decreases n,
{
    lemma_int_range(0, n);
    let all = set_int_range(0, n).filter(p);
    if 0 < n {
        lemma_count_members(p, n - 1);
        lemma_int_range(0, n - 1);
        let before = set_int_range(0, n - 1).filter(p);
        assert(!before.contains(n - 1));
        if p(n - 1) {
            assert(all =~= before.insert(n - 1));
        } else {
            assert(all =~= before);
        }
    } else {
        assert(all =~= Set::<int>::empty());
    }
}

/// **Where `h` grows, those at most `j` stand in front**, as many as there are.
pub(crate) proof fn lemma_in_front(h: spec_fn(int) -> int, j: int, n: int)
    requires
        0 <= n,
        forall|a: int, b: int| 0 <= a <= b < n ==> #[trigger] h(a) <= #[trigger] h(b),
    ensures
        0 <= count(|q: int| h(q) <= j, n) <= n,
        forall|q: int| 0 <= q < n ==> (#[trigger] h(q) <= j <==> q < count(|q: int| h(q) <= j, n)),
    decreases n,
{
    let p = |q: int| h(q) <= j;
    if 0 < n {
        lemma_in_front(h, j, n - 1);
        assert(p(n - 1) == (h(n - 1) <= j));
        if h(n - 1) <= j {
            if 1 < n {
                assert(h(n - 2) <= h(n - 1));
                assert(n - 2 < count(p, n - 1));
            }
            assert forall|q: int| 0 <= q < n implies #[trigger] h(q) <= j by {
                assert(h(q) <= h(n - 1));
            }
        }
    }
}

// ---------------------------------------------------------------- One place of a list
/// How many of a row's truths stand before page `p`.
pub(crate) open spec fn before_page(taken: spec_fn(int) -> bool, p: int) -> int {
    count(taken, 32 * p)
}

/// How many pages place `j` is behind: those that have, with all before them, at most `j`.
pub(crate) open spec fn pages_passed(taken: spec_fn(int) -> bool, j: int, pages: int) -> int {
    count(|p: int| before_page(taken, p + 1) <= j, pages)
}

/// And how many bits of page `p`.
pub(crate) open spec fn bits_passed(taken: spec_fn(int) -> bool, j: int, p: int) -> int {
    count(|b: int| count(taken, 32 * p + b + 1) <= j, 32)
}

/// What stands at place `j`: no entry, and then the row has no more than `j`; or a true one with
/// just `j` true ones before it.
pub(crate) open spec fn is_place(
    taken: spec_fn(int) -> bool,
    entries: int,
    j: int,
    n: int,
) -> bool {
    ||| n == -1 && count(taken, entries) <= j
    ||| 0 <= n < entries && taken(n) && count(taken, n) == j
}

/// The pages that are passed, one by one.
pub(crate) proof fn lemma_pages_passed(taken: spec_fn(int) -> bool, j: int, pages: int)
    requires
        0 <= pages && 0 <= j,
    ensures
        0 <= pages_passed(taken, j, pages) <= pages,
        forall|p: int|
            0 <= p < pages ==> (#[trigger] before_page(taken, p + 1) <= j <==> p < pages_passed(
                taken,
                j,
                pages,
            )),
        before_page(taken, pages_passed(taken, j, pages)) <= j,
{
    let h = |p: int| before_page(taken, p + 1);
    assert forall|a: int, b: int| 0 <= a <= b < pages implies #[trigger] h(a) <= #[trigger] h(
        b,
    ) by {
        lemma_count_grows(taken, 32 * (a + 1), 32 * (b + 1));
    }
    lemma_in_front(h, j, pages);
    let n = pages_passed(taken, j, pages);
    lemma_count_same(|p: int| h(p) <= j, |p: int| before_page(taken, p + 1) <= j, pages);
    assert forall|p: int| 0 <= p < pages implies (#[trigger] before_page(taken, p + 1) <= j <==> p
        < n) by {
        assert(h(p) == before_page(taken, p + 1));
    }
    if 0 < n {
        assert(before_page(taken, (n - 1) + 1) <= j);
    }
}

/// **Behind those pages and those bits stands the entry of the place.**
pub(crate) proof fn lemma_place(taken: spec_fn(int) -> bool, j: int, pages: int)
    requires
        0 <= pages && 0 <= j,
    ensures
        ({
            let p = pages_passed(taken, j, pages);
            let n = 32 * p + bits_passed(taken, j, p);
            &&& 0 <= p <= pages && 0 <= bits_passed(taken, j, p) <= 32
            &&& p < pages ==> is_place(taken, 32 * pages, j, n) && 0 <= n
            &&& p == pages ==> is_place(taken, 32 * pages, j, -1)
        }),
{
    lemma_pages_passed(taken, j, pages);
    let p = pages_passed(taken, j, pages);
    let g = |b: int| count(taken, 32 * p + b + 1);
    assert forall|a: int, b: int| 0 <= a <= b < 32 implies #[trigger] g(a) <= #[trigger] g(b) by {
        lemma_count_grows(taken, 32 * p + a + 1, 32 * p + b + 1);
    }
    lemma_in_front(g, j, 32);
    lemma_count_same(|b: int| g(b) <= j, |b: int| count(taken, 32 * p + b + 1) <= j, 32);
    let b = bits_passed(taken, j, p);
    if p < pages {
        assert(before_page(taken, p + 1) > j);
        assert(g(31) == before_page(taken, p + 1));
        assert(b < 32) by {
            if b == 32 {
                assert(g(31) <= j);
            }
        }
        let n = 32 * p + b;
        assert(g(b) > j);
        assert(count(taken, n + 1) > j);
        assert(count(taken, n) <= j) by {
            if 0 < b {
                assert(g(b - 1) <= j);
            }
        }
        lemma_count_grows(taken, n, n + 1);
        assert(count(taken, n + 1) == count(taken, n) + if taken(n) {
            1int
        } else {
            0
        });
    }
}

// ---------------------------------------------------------------- The whole list
/// **A list with the right entry at each place is the list of the taken**, if they are no more than
/// it has room for.
pub(crate) proof fn lemma_row_listed(
    on: HloValue,
    places: HloValue,
    (c, t): (int, int),
    (entries, most): (int, int),
)
    requires
        0 <= entries && 0 <= most,
        count(|k: int| is_taken(on, c, t, k), entries) <= most,
        forall|j: int|
            0 <= j < most ==> (#[trigger] place_at(places, c, t, j)) is Int && is_place(
                |k: int| is_taken(on, c, t, k),
                entries,
                j,
                place_at(places, c, t, j)->Int_0,
            ),
    ensures
        row_is_listed(on, places, (c, t), (entries, most)),
{
    let taken = |k: int| is_taken(on, c, t, k);
    let at = |j: int| place_at(places, c, t, j)->Int_0;
    assert forall|i: int, j: int|
        0 <= i < j < most && 0 <= place_at(places, c, t, i)->Int_0 && 0 <= place_at(
            places,
            c,
            t,
            j,
        )->Int_0 implies (#[trigger] place_at(places, c, t, i))->Int_0 < (#[trigger] place_at(
        places,
        c,
        t,
        j,
    ))->Int_0 by {
        assert(is_place(taken, entries, i, at(i)) && is_place(taken, entries, j, at(j)));
        if at(j) <= at(i) {
            lemma_count_grows(taken, at(j), at(i));
        }
    }
    assert forall|k: int| 0 <= k < entries && #[trigger] is_taken(on, c, t, k) implies exists|
        j: int,
    |
        0 <= j < most && (#[trigger] place_at(places, c, t, j)) == HloNum::Int(k) by {
        let j = count(taken, k);
        assert(taken(k));
        assert(count(taken, k + 1) == j + 1);
        lemma_count_grows(taken, 0, k);
        lemma_count_grows(taken, k + 1, entries);
        let n = at(j);
        assert(place_at(places, c, t, j) is Int && is_place(taken, entries, j, n));
        assert(n != -1);
        assert(count(taken, n + 1) == j + 1);
        if n < k {
            lemma_count_grows(taken, n + 1, k);
        } else if k < n {
            lemma_count_grows(taken, k + 1, n);
        }
        assert(place_at(places, c, t, j) == HloNum::Int(k));
    }
}

// ---------------------------------------------------------------- Examples
/// Of the entries 0, 33 and 34 of two pages place 1 is behind one page and one bit, and is 33; and
/// place 3 is behind both pages.
proof fn three_of_two_pages()
    ensures
        ({
            let taken = |k: int| k == 0 || k == 33 || k == 34;
            &&& is_place(taken, 64, 1, 33) && !is_place(taken, 64, 1, 34) && !is_place(
                taken,
                64,
                1,
                -1,
            )
            &&& is_place(taken, 64, 3, -1) && !is_place(taken, 64, 3, 0)
        }),
{
    let taken = |k: int| k == 0 || k == 33 || k == 34;
    lemma_few(taken, 1, 33);
    lemma_few(taken, 35, 64);
    assert(count(taken, 0) == 0);
    assert(count(taken, 1) == 1);
    assert(count(taken, 34) == 2);
    assert(count(taken, 35) == 3);
}

/// Where none is true a count stays as it is.
pub(crate) proof fn lemma_few(p: spec_fn(int) -> bool, a: int, b: int)
    requires
        0 <= a <= b,
        forall|k: int| a <= k < b ==> !#[trigger] p(k),
    ensures
        count(p, b) == count(p, a),
    decreases b - a,
{
    if a < b {
        lemma_few(p, a, b - 1);
        assert(!p(b - 1));
    }
}

} // verus!
