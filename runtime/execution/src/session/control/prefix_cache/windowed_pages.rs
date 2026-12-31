//! **The cache's pages in the stores that steps read only through a window** ([`WindowedPages`]).
//! It is a table beside the tree, since such a store has no room for a page of every mark. A mark
//! is named by its page in the first store. It has a page in every windowed store or in none, and a
//! request starts only after a mark whose last pages are all here (`goes_on`).
//!
//! To the pools these are cache pages without a predecessor (`cached`), since the page before one
//! may already be gone.
use coral_memory_pools::cached::CachedPages;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::cached::{rooted, CachedPage};
use vstd::prelude::*;

verus! {

/// How many windowed stores a model may have.
pub const MOST_WINDOWED: usize = 4;

/// No page. No pool has this many pages.
const NONE: u32 = u32::MAX;

/// The windowed pages of each mark; see the module.
pub struct WindowedPages {
    /// Indexed by a mark's page in the first store: its page in each windowed store. [`NONE`] in
    /// the first entry: it has none.
    pages_by_mark: Vec<[u32; MOST_WINDOWED]>,
    /// How many windowed stores there are.
    stores: usize,
    /// For each store, the pages listed here.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    pages: Ghost<Seq<CachedPages>>,
}

/// A page as the pools see it: no predecessor and no recurrent state.
// verus-lint: allow(no-new-open-spec): one value that both sides name
pub open spec fn alone() -> CachedPage {
    CachedPage { parent_page: None, state_step: None }
}

/// How many of the last pages the step after a way of `n` pages reads.
// verus-lint: allow(no-new-open-spec): one minimum
pub open spec fn window_page_count(n: int, back: int) -> int {
    if n < back {
        n
    } else {
        back
    }
}

impl WindowedPages {
    /// The number of windowed stores.
    pub closed spec fn stores(&self) -> int {
        self.stores as int
    }

    /// The number of marks that the table has room for.
    pub closed spec fn marks(&self) -> int {
        self.pages_by_mark@.len() as int
    }

    /// **The pages of mark `n`**, one for each windowed store.
    pub closed spec fn mark_pages(&self, n: int) -> Option<Seq<u32>> {
        if 0 <= n < self.pages_by_mark@.len() && self.pages_by_mark@[n]@[0] != NONE {
            Some(self.pages_by_mark@[n]@.take(self.stores as int))
        } else {
            None
        }
    }

    /// Mark `n` has page `p` in windowed store `i`.
    // verus-lint: allow(no-new-open-spec): the term that the table's sentences are matched on
    pub open spec fn has(&self, n: int, i: int, p: int) -> bool {
        self.mark_pages(n) matches Some(ps) && ps[i] as int == p
    }

    /// **The cache's pages of windowed store `i`.**
    pub closed spec fn cached(&self, i: int) -> CachedPages {
        self.pages@[i]
    }

    /// The map of store `i` has exactly the pages in the table.
    spec fn map_matches_table(&self, i: int) -> bool {
        &&& forall|n: int, p: int| #[trigger] self.has(n, i, p) ==> self.pages@[i].contains_key(p)
        &&& forall|p: int| #[trigger]
            self.pages@[i].contains_key(p) ==> self.pages@[i][p] == alone() && exists|n: int|
             #[trigger]
                self.has(n, i, p)
    }

    /// Every mark has a page in each store or in none, and no page belongs to two marks.
    #[verifier::opaque]
    pub closed spec fn inv(&self) -> bool {
        &&& 0 < self.stores <= MOST_WINDOWED && self.pages@.len() == self.stores
        &&& forall|i: int| 0 <= i < self.stores ==> #[trigger] self.map_matches_table(i)
        &&& forall|n: int, i: int|
            0 <= i < self.stores && #[trigger] self.mark_pages(n) is Some
                ==> #[trigger] self.mark_pages(n)->0[i] != NONE
        &&& forall|n: int, m: int, i: int, p: int|
            0 <= i < self.stores && #[trigger] self.has(n, i, p) && #[trigger] self.has(m, i, p)
                ==> n == m
    }

    /// What callers need from the invariant.
    pub proof fn lemma_inv(&self)
        requires
            self.inv(),
        ensures
            0 < self.stores() <= MOST_WINDOWED,
            forall|n: int| #[trigger]
                self.mark_pages(n) is Some ==> 0 <= n < self.marks() && self.mark_pages(n)->0.len()
                    == self.stores(),
            forall|n: int, m: int, i: int, p: int|
                0 <= i < self.stores() && #[trigger] self.has(n, i, p) && #[trigger] self.has(
                    m,
                    i,
                    p,
                ) ==> n == m,
            forall|n: int, i: int, p: int|
                0 <= i < self.stores() && #[trigger] self.has(n, i, p) ==> self.cached(
                    i,
                ).contains_key(p),
            forall|i: int| 0 <= i < self.stores() ==> rooted(#[trigger] self.cached(i)),
            forall|i: int, p: int|
                0 <= i < self.stores() && #[trigger] self.cached(i).contains_key(p) ==> self.cached(
                    i,
                )[p] == alone(),
    {
        reveal(WindowedPages::inv);
        reveal(rooted);
        assert forall|n: int, i: int, p: int|
            0 <= i < self.stores() && #[trigger] self.has(n, i, p) implies self.cached(
            i,
        ).contains_key(p) by {
            assert(self.map_matches_table(i));
        }
        assert forall|i: int| 0 <= i < self.stores() implies rooted(#[trigger] self.cached(i)) by {
            assert(self.map_matches_table(i));
        }
        assert forall|i: int, p: int|
            0 <= i < self.stores() && #[trigger] self.cached(i).contains_key(p) implies self.cached(
            i,
        )[p] == alone() by {
            assert(self.map_matches_table(i));
        }
    }

    /// The mark that has page `p`, from the map alone.
    proof fn lemma_from(&self, i: int, p: int) -> (m: int)
        requires
            self.map_matches_table(i) && self.pages@[i].contains_key(p),
        ensures
            self.has(m, i, p),
    {
        choose|m: int| #[trigger] self.has(m, i, p)
    }

    /// The mark that has page `p` of store `i`.
    pub proof fn lemma_whose(&self, i: int, p: int) -> (n: int)
        requires
            self.inv() && 0 <= i < self.stores() && self.cached(i).contains_key(p),
        ensures
            self.has(n, i, p),
    {
        reveal(WindowedPages::inv);
        assert(self.map_matches_table(i));
        choose|n: int| #[trigger] self.has(n, i, p)
    }

    /// Every mark other than `n` has the pages that it had.
    #[verifier::opaque]
    pub open spec fn but(&self, was: &WindowedPages, n: int) -> bool {
        self.inv() && self.stores() == was.stores() && self.marks() == was.marks() && forall|m: int|

            m != n ==> #[trigger] self.mark_pages(m) == was.mark_pages(m)
    }

    /// An empty table for `marks` marks. `None`: no windowed store, or too many.
    pub fn new(marks: usize, stores: usize) -> (r: Option<WindowedPages>)
        ensures
            r matches Some(t) ==> t.inv() && t.stores() == stores && t.marks() == marks && (forall|
                n: int,
            | #[trigger]
                t.mark_pages(n) is None) && forall|i: int|
                0 <= i < stores ==> #[trigger] t.cached(i) == CachedPages::empty(),
            r is None <==> stores == 0 || stores > MOST_WINDOWED,
    {
        if stores == 0 || stores > MOST_WINDOWED {
            return None;
        }
        let mut at: Vec<[u32; MOST_WINDOWED]> = Vec::with_capacity(marks);
        while at.len() < marks
            invariant
                at@.len() <= marks && forall|n: int|
                    0 <= n < at@.len() ==> #[trigger] at@[n]@[0] == NONE,
            decreases marks - at@.len(),
        {
            at.push([NONE;MOST_WINDOWED]);
        }
        let t = WindowedPages {
            pages_by_mark: at,
            stores,
            pages: Ghost(Seq::new(stores as nat, |i: int| CachedPages::empty())),
        };
        proof {
            reveal(WindowedPages::inv);
            assert forall|i: int| 0 <= i < stores implies #[trigger] t.map_matches_table(i) by {}
        }
        Some(t)
    }

    /// Whether mark `n` has its pages here.
    pub fn has_windowed_pages(&self, n: u32) -> (r: bool)
        ensures
            r == self.mark_pages(n as int) is Some,
    {
        (n as usize) < self.pages_by_mark.len() && self.pages_by_mark[n as usize][0] != NONE
    }

    /// The number of windowed stores.
    pub fn count(&self) -> (n: usize)
        ensures
            n == self.stores(),
    {
        self.stores
    }

    /// The number of marks that the table has room for.
    pub fn room(&self) -> (n: usize)
        ensures
            n == self.marks(),
    {
        self.pages_by_mark.len()
    }

    /// The page of mark `n` in windowed store `i`.
    pub fn page(&self, n: u32, i: usize) -> (p: u32)
        requires
            self.inv() && self.mark_pages(n as int) is Some && i < self.stores(),
        ensures
            self.mark_pages(n as int) matches Some(ps) && p == ps[i as int],
    {
        proof {
            reveal(WindowedPages::inv);
        }
        self.pages_by_mark[n as usize][i]
    }

    /// **Gives `pages` to mark `n`**, which had none: one for each windowed store. None of them
    /// belongs to a mark already.
    pub fn put(&mut self, n: u32, pages: &[u32])
        requires
            old(self).inv() && n < old(self).marks() && old(self).mark_pages(n as int) is None
                && pages@.len() == old(self).stores(),
            forall|i: int|
                0 <= i < pages@.len() ==> #[trigger] pages@[i] < u32::MAX && !old(self).cached(
                    i,
                ).contains_key(pages@[i] as int),
        ensures
            final(self).but(old(self), n as int) && final(self).mark_pages(n as int) == Some(
                pages@,
            ),
            forall|i: int|
                0 <= i < pages@.len() ==> #[trigger] final(self).cached(i) == old(self).cached(
                    i,
                ).insert(pages@[i] as int, alone()),
    {
        proof {
            reveal(WindowedPages::but);
        }
        proof {
            reveal(WindowedPages::inv);
        }
        let mut row = [NONE;MOST_WINDOWED];
        let mut i: usize = 0;
        while i < pages.len()
            invariant
                i <= pages@.len() <= MOST_WINDOWED && forall|k: int|
                    0 <= k < i ==> #[trigger] row@[k] == pages@[k],
            decreases pages@.len() - i,
        {
            row[i] = pages[i];
            i += 1;
        }
        let ghost was = *self;
        self.pages_by_mark[n as usize] = row;
        proof {
            self.pages@ = Seq::new(
                was.pages@.len(),
                |i: int| was.pages@[i].insert(pages@[i] as int, alone()),
            );
            assert(row@.take(pages@.len() as int) =~= pages@);
            assert(pages@[0] < u32::MAX);
            assert forall|m: int| m != n implies #[trigger] self.mark_pages(m) == was.mark_pages(
                m,
            ) by {}
            assert forall|m: int, i: int, p: int| 0 <= i < self.stores implies #[trigger] self.has(
                m,
                i,
                p,
            ) == (if m == n {
                p == pages@[i]
            } else {
                was.has(m, i, p)
            }) by {}
            assert forall|a: int, b: int, i: int, p: int|
                0 <= i < self.stores && #[trigger] self.has(a, i, p) && #[trigger] self.has(
                    b,
                    i,
                    p,
                ) implies a == b by {
                assert(pages@[i] < u32::MAX && !was.cached(i).contains_key(pages@[i] as int));
                assert(was.map_matches_table(i));
                if a != n {
                    assert(was.has(a, i, p));
                }
                if b != n {
                    assert(was.has(b, i, p));
                }
            }
            assert forall|i: int| 0 <= i < self.stores implies #[trigger] self.map_matches_table(
                i,
            ) by {
                assert(was.map_matches_table(i));
                assert forall|p: int| #[trigger]
                    self.pages@[i].contains_key(p) implies self.pages@[i][p] == alone() && exists|
                    m: int,
                | #[trigger]
                    self.has(m, i, p) by {
                    if p == pages@[i] {
                        assert(self.has(n as int, i, p));
                    } else {
                        let m = was.lemma_from(i, p);
                        assert(self.has(m, i, p));
                    }
                }
            }
        }
    }

    /// **Removes the pages of mark `n`** and puts them into `pages`. The caller must release them
    /// in every pool.
    pub fn take(&mut self, n: u32, pages: &mut Vec<u32>) -> (had: bool)
        requires
            old(self).inv(),
        ensures
            final(self).but(old(self), n as int) && final(self).mark_pages(n as int) is None,
            had == old(self).mark_pages(n as int) is Some,
            had ==> old(self).mark_pages(n as int) == Some(final(pages)@),
            !had ==> *final(self) == *old(self),
            had ==> forall|i: int|
                0 <= i < old(self).stores() ==> old(self).cached(i).contains_key(
                    #[trigger] final(pages)@[i] as int,
                ),
            had ==> forall|i: int|
                0 <= i < old(self).stores() ==> #[trigger] final(self).cached(i) == old(
                    self,
                ).cached(i).remove(final(pages)@[i] as int),
    {
        proof {
            reveal(WindowedPages::but);
        }
        pages.clear();
        proof {
            reveal(WindowedPages::inv);
        }
        if !self.has_windowed_pages(n) {
            return false;
        }
        let ghost was = *self;
        let row = self.pages_by_mark[n as usize];
        while pages.len() < self.stores
            invariant
                *self == was && was == *old(self) && self.stores <= MOST_WINDOWED && pages@.len()
                    <= self.stores && forall|k: int|
                    0 <= k < pages@.len() ==> #[trigger] pages@[k] == row@[k],
            decreases self.stores - pages@.len(),
        {
            pages.push(row[pages.len()]);
        }
        self.pages_by_mark[n as usize] = [NONE;MOST_WINDOWED];
        let ghost ps = pages@;
        proof {
            self.pages@ = Seq::new(was.pages@.len(), |i: int| was.pages@[i].remove(ps[i] as int));
            assert(row@.take(self.stores as int) =~= ps);
            assert forall|m: int| m != n implies #[trigger] self.mark_pages(m) == was.mark_pages(
                m,
            ) by {}
            assert forall|m: int, i: int, p: int| 0 <= i < self.stores implies #[trigger] self.has(
                m,
                i,
                p,
            ) == (m != n && was.has(m, i, p)) by {}
            assert forall|a: int, b: int, i: int, p: int|
                0 <= i < self.stores && #[trigger] self.has(a, i, p) && #[trigger] self.has(
                    b,
                    i,
                    p,
                ) implies a == b by {
                assert(was.has(a, i, p) && was.has(b, i, p));
            }
            assert forall|i: int| 0 <= i < self.stores implies #[trigger] self.map_matches_table(i)
                && was.cached(i).contains_key(ps[i] as int) by {
                assert(was.map_matches_table(i));
                assert(was.has(n as int, i, ps[i] as int));
                assert forall|m: int, p: int| #[trigger]
                    self.has(m, i, p) implies self.pages@[i].contains_key(p) by {
                    assert(was.has(m, i, p));
                }
                assert forall|p: int| #[trigger]
                    self.pages@[i].contains_key(p) implies self.pages@[i][p] == alone() && exists|
                    m: int,
                | #[trigger]
                    self.has(m, i, p) by {
                    let m = was.lemma_from(i, p);
                    assert(self.has(m, i, p));
                }
            }
            assert forall|i: int| 0 <= i < self.stores implies was.cached(i).contains_key(
                ps[i] as int,
            ) && #[trigger] self.cached(i) == was.cached(i).remove(ps[i] as int) by {
                assert(self.map_matches_table(i));
            }
            assert(was == *old(self) && ps == pages@ && self.stores() == was.stores());
            assert forall|i: int| 0 <= i < old(self).stores() implies old(self).cached(
                i,
            ).contains_key(#[trigger] pages@[i] as int) by {
                assert(self.map_matches_table(i) && was.cached(i).contains_key(ps[i] as int));
            }
            assert forall|i: int| 0 <= i < old(self).stores() implies #[trigger] self.cached(i)
                == old(self).cached(i).remove(pages@[i] as int) by {}
        }
        true
    }

    /// **A request can start after the first `n` marks of `way`**, given by their pages in the
    /// first store: each of the last `back` of them has its pages here.
    #[verifier::opaque]
    pub open spec fn goes_on(&self, way: Seq<u32>, n: int, back: int) -> bool {
        0 <= n <= way.len() && forall|k: int|
            n - window_page_count(n, back) <= k < n ==> self.mark_pages(
                #[trigger] way[k] as int,
            ) is Some
    }

    /// **The longest prefix of `way` after which a request can start.** Length 0 always qualifies.
    pub fn farthest(&self, way: &[u32], back: usize) -> (n: usize)
        ensures
            self.goes_on(way@, n as int, back as int),
            forall|m: int| n < m <= way@.len() ==> !#[trigger] self.goes_on(way@, m, back as int),
    {
        proof {
            reveal(WindowedPages::goes_on);
        }
        let (mut best, mut run, mut k): (usize, usize, usize) = (0, 0, 0);
        // `run`: how many marks in a row before index `k` have their pages here.
        while k < way.len()
            invariant
                best <= k <= way@.len() && run <= k,
                forall|j: int|
                    k - run <= j < k ==> self.mark_pages(#[trigger] way@[j] as int) is Some,
                run < k ==> self.mark_pages(way@[k - run - 1] as int) is None,
                self.goes_on(way@, best as int, back as int),
                forall|m: int| best < m <= k ==> !#[trigger] self.goes_on(way@, m, back as int),
            decreases way@.len() - k,
        {
            run =
            if self.has_windowed_pages(way[k]) {
                run + 1
            } else {
                0
            };
            k += 1;
            proof {
                reveal(WindowedPages::goes_on);
            }
            if run >= back || run == k {
                best = k;
            } else {
                assert(!self.goes_on(way@, k as int, back as int)) by {
                    assert(self.mark_pages(way@[k - run - 1] as int) is None);
                }
            }
        }
        best
    }

    /// Decides `goes_on` for one prefix. It is asked again when a request starts.
    pub fn may_go_on(&self, way: &[u32], n: usize, back: usize) -> (r: bool)
        requires
            n <= way@.len(),
        ensures
            r == self.goes_on(way@, n as int, back as int),
    {
        proof {
            reveal(WindowedPages::goes_on);
        }
        let mut k = n.saturating_sub(back);
        while k < n
            invariant
                n - window_page_count(n as int, back as int) <= k <= n <= way@.len() && forall|
                    j: int,
                |
                    n - window_page_count(n as int, back as int) <= j < k ==> self.mark_pages(
                        #[trigger] way@[j] as int,
                    ) is Some,
            decreases n - k,
        {
            if !self.has_windowed_pages(way[k]) {
                proof {
                    reveal(WindowedPages::goes_on);
                    assert(self.mark_pages(way@[k as int] as int) is None);
                }
                return false;
            }
            k += 1;
        }
        true
    }

    /// The pages of windowed store `i` with which a request after the first `n` marks of `way`
    /// starts.
    // verus-lint: allow(no-new-open-spec): a list by its places
    pub open spec fn list_of(&self, way: Seq<u32>, n: int, back: int, i: int) -> Seq<u32> {
        Seq::new(
            window_page_count(n, back) as nat,
            |k: int| self.mark_pages(way[n - window_page_count(n, back) + k] as int)->0[i],
        )
    }

    /// **Appends `list_of` to `out`.** The request has already left the pages before these behind:
    /// `n` less the number appended.
    pub fn list(&self, way: &[u32], n: usize, back: usize, i: usize, out: &mut Vec<u32>)
        requires
            self.inv() && i < self.stores() && self.goes_on(way@, n as int, back as int),
        ensures
            final(out)@ == old(out)@ + self.list_of(way@, n as int, back as int, i as int),
    {
        proof {
            reveal(WindowedPages::goes_on);
            reveal(WindowedPages::inv);
        }
        let from = n.saturating_sub(back);
        let mut k = from;
        let ghost all = self.list_of(way@, n as int, back as int, i as int);
        assert(out@ =~= old(out)@ + all.take(0));
        while k < n
            invariant
                from == n - window_page_count(n as int, back as int) && from <= k <= n <= way@.len()
                    && i < self.stores <= MOST_WINDOWED,
                all == self.list_of(way@, n as int, back as int, i as int) && all.len() == n - from,
                forall|j: int| from <= j < n ==> self.mark_pages(#[trigger] way@[j] as int) is Some,
                out@ == old(out)@ + all.take(k - from),
            decreases n - k,
        {
            proof {
                assert(self.mark_pages(way@[k as int] as int) is Some);
                assert(all.take(k + 1 - from) =~= all.take(k - from).push(all[k - from]));
            }
            out.push(self.pages_by_mark[way[k] as usize][i]);
            k += 1;
            assert(out@ =~= old(out)@ + all.take(k - from));
        }
        assert(all.take(n - from) =~= all);
    }

    /// **These pages are the cache's, and none is there twice**, if no mark is twice on the way:
    /// what [`coral_memory_pools::request_slots::Stores`] asks of the list with which a request
    /// starts.
    pub proof fn lemma_list(&self, way: Seq<u32>, n: int, back: int, i: int)
        requires
            self.inv() && 0 <= i < self.stores() && 0 <= back && self.goes_on(way, n, back)
                && way.no_duplicates(),
        ensures
            self.list_of(way, n, back, i).no_duplicates(),
            forall|k: int|
                0 <= k < window_page_count(n, back) ==> self.cached(i).contains_key(
                    #[trigger] self.list_of(way, n, back, i)[k] as int,
                ),
    {
        reveal(WindowedPages::goes_on);
        reveal(WindowedPages::inv);
        let (list, from) = (self.list_of(way, n, back, i), n - window_page_count(n, back));
        assert forall|k: int| 0 <= k < window_page_count(n, back) implies self.cached(
            i,
        ).contains_key(#[trigger] list[k] as int) by {
            assert(self.map_matches_table(i));
            assert(self.has(way[from + k] as int, i, list[k] as int));
        }
        assert forall|a: int, b: int|
            0 <= a < list.len() && 0 <= b < list.len() && a != b implies list[a] != list[b] by {
            assert(self.has(way[from + a] as int, i, list[a] as int));
            assert(self.has(way[from + b] as int, i, list[b] as int));
            assert(way[from + a] != way[from + b]);
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    //! Which prefixes of a token sequence a request can start after, and with which pages, as marks
    //! get and lose theirs.
    use super::WindowedPages;

    /// Six marks, two windowed stores, a window of two pages.
    #[test]
    fn a_request_resumes_after_the_farthest_end_with_its_window() {
        assert!(WindowedPages::new(8, 0).is_none() && WindowedPages::new(8, 5).is_none());
        let mut t = WindowedPages::new(8, 2).expect("two windowed stores");
        let way = [5, 3, 7, 0, 1, 2];
        assert_eq!(t.farthest(&way, 2), 0);
        for (k, n) in way.iter().enumerate() {
            t.put(*n, &[10 + k as u32, 20 + k as u32]);
        }
        assert_eq!(
            (
                t.farthest(&way, 2),
                t.farthest(&way[..3], 2),
                t.farthest(&way, 9)
            ),
            (6, 3, 6)
        );
        let (mut list, mut had) = (vec![], vec![]);
        t.list(&way, 6, 2, 1, &mut list);
        assert_eq!(list, [24, 25]);
        // Mark 1, the fifth, loses its pages: prefixes of five and six marks do not qualify, the
        // one of four does.
        assert!(t.take(1, &mut had) && !t.take(1, &mut vec![]));
        assert_eq!(
            (had, t.has_windowed_pages(1), t.has_windowed_pages(0)),
            (vec![14, 24], false, true)
        );
        assert_eq!(
            (
                t.farthest(&way, 2),
                t.may_go_on(&way, 6, 2),
                t.may_go_on(&way, 4, 2)
            ),
            (4, false, true)
        );
        // After the first page, only that page is read.
        assert!(t.take(3, &mut vec![]) && t.take(7, &mut vec![]) && t.take(0, &mut vec![]));
        assert_eq!(t.farthest(&way, 2), 1);
        list.clear();
        t.list(&way, 1, 2, 0, &mut list);
        assert_eq!(list, [10]);
        t.put(1, &[14, 24]);
        assert_eq!(t.farthest(&way, 2), 6);
    }
}
