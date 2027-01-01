//! **Who owns each page** ([`PagePool`]): the pages of one store, and one map from a page to its
//! owner ([`PageOwner`]).
//!
//! The map gives a page one owner at a time. The page is free, or one request writes it, or it is
//! kept unchanged for those who hold it, or it was let go and a record may still use it. So nothing
//! here compares two pages or two requests.
//!
//! **What a record may rely on**: a page that [`PagePool::take`] gives is used by no record that
//! still runs, and no page becomes free while a record uses it ([`PagePool::done_with`]).
//!
//! No step has to ask the prefix cache for pages. After a launch the cache lets go as many pages as
//! the next step lacks ([`PagePool::lacks`]), and they are free when that record is over.
use crate::pass_positions::{compute_run_after, PassPositionRun};
#[cfg(verus_keep_ghost)]
use crate::pass_positions::{run_not_shrunk, writers_after_pass, none_noted, PassedPositions};
use std::collections::VecDeque;
use vstd::prelude::*;

pub use owner::PageOwner;

mod owner {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Who owns a page. A free page and one that was let go have a place `at` in their list, so
/// none is there twice.
pub ghost enum PageOwner {
    /// Set aside when the store opened: a kernel loads it whatever its list says. It is never
    /// given out, and no record lists it.
    Reserved,
    /// Free.
    Free {
        /// Its place in the list of free pages.
        free_index: int,
    },
    /// One request alone reads and writes it.
    SoleWriter {
        /// The holder's number. Each request gets a number of its own, so two requests that had
        /// the same request slot have different ones.
        holder: int,
    },
    /// Nobody writes it.
    SharedPage {
        /// Who holds it: requests by their holder numbers, and the prefix cache (`cache_holder`).
        holders: Set<int>,
    },
    /// Nobody holds it, and a record may still use it.
    Going {
        /// Its place among the pages let go, counted from the first one ever.
        release_index: int,
        /// The last record that may use it.
        last_user_invocation: nat,
    },
}

} // verus!
}

verus! {

/// The number that stands for the prefix cache among the holders of a page. The number of a request
/// is 0 or more.
// verus-lint: allow(no-new-open-spec): a number
pub open spec fn cache_holder() -> int {
    -1
}

impl PageOwner {
    /// Who holds the page.
    // verus-lint: allow(no-new-open-spec): the set that every move of a page is said by
    pub open spec fn holders(self) -> Set<int> {
        match self {
            PageOwner::SoleWriter { holder } => set![holder],
            PageOwner::SharedPage { holders: by } => by,
            _ => Set::empty(),
        }
    }

    /// It was let go, and waits for no record after `record`.
    // verus-lint: allow(no-new-open-spec): one case of the owner
    pub open spec fn waits_until(self, record: nat) -> bool {
        self is Going && self->Going_last_user_invocation <= record
    }

    /// Somebody holds the page.
    // verus-lint: allow(no-new-open-spec): two cases of the owner
    pub open spec fn has_holder(self) -> bool {
        self is SoleWriter || self is SharedPage
    }
}

/// A set of one that has `x` is `x` alone.
pub(crate) proof fn lemma_only(by: Set<int>, x: int)
    requires
        by.contains(x) && by.len() == 1,
    ensures
        by == set![x],
{
    let rest = by.remove(x);
    assert(rest.len() == 0);
    rest.lemma_len0_is_empty();
    assert forall|y: int| by.contains(y) implies y == x by {
        if y != x {
            assert(rest.contains(y));
        }
    }
    assert(by =~= set![x]);
}

/// The list `free` has each page from `first` on, once: page `p` at `place[p]`.
spec fn has_each_once(free: Seq<u32>, place: Seq<u32>, first: int) -> bool {
    &&& 0 <= first && free.len() == place.len() - first && place.len() <= u32::MAX
    &&& forall|i: int|
        0 <= i < free.len() ==> first <= #[trigger] free[i] < place.len() && place[free[i] as int]
            == i
    &&& forall|p: int|
        first <= p < place.len() ==> #[trigger] place[p] < free.len() && free[place[p] as int] == p
}

/// **Deals the free pages round**: the pool's memory is in `parts` equal parts, one behind the
/// other, and the list gets the first page of each part, then the second of each, and so on. Pages
/// given out one behind the other then lie in different parts. Two places change their pages, so
/// whatever the order is, the list has each page once. With one part, and where the pages are no
/// multiple of `parts`, the list stays as it is.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn deal(free: &mut Vec<u32>, place: &mut Vec<u32>, Ghost(first): Ghost<int>, parts: u32)
    requires
        has_each_once(old(free)@, old(place)@, first),
    ensures
        has_each_once(final(free)@, final(place)@, first),
        final(place)@.len() == old(place)@.len(),
{
    let pages = place.len() as u32;
    if parts <= 1 || pages % parts != 0 {
        return;
    }
    let each = pages / parts;
    if each == 0 {
        return;
    }
    let mut to: usize = 0;
    let mut start: u32 = 0;
    while start < each
        invariant
            has_each_once(free@, place@, first) && place@.len() == pages && 0 < each <= pages,
            place@.len() == old(place)@.len(),
        decreases each - start,
    {
        let mut p: u32 = start;
        loop
            invariant
                has_each_once(free@, place@, first) && place@.len() == pages && p < pages && 0
                    < each,
                place@.len() == old(place)@.len(),
            decreases pages - p,
        {
            let from = place[p as usize] as usize;
            // A page that is set aside is not in the list.
            if to < free.len() && from < free.len() && free[from] == p {
                let other = free[to];
                free.set(to, p);
                free.set(from, other);
                place.set(other as usize, from as u32);
                place.set(p as usize, to as u32);
                to += 1;
            }
            if pages - p <= each {
                break;
            }
            p += each;
        }
        start += 1;
    }
}

/// The pages of a store.
#[allow(dead_code, reason = "the ghost fields are read by specifications alone")]
pub struct PagePool {
    /// The free pages. The last one is given out next.
    free: Vec<u32>,
    /// The pages let go, each with the last record that may use it, in the order of those records.
    going: VecDeque<(u32, u64)>,
    /// How many hold each page. For a page that nobody holds the number means nothing.
    holds: Vec<u32>,
    /// Whether the prefix cache holds the page.
    cached: Vec<bool>,
    /// The last record that was launched when the prefix cache got the page. Nobody writes the page
    /// from then on, so no later record wrote it. For a page that the cache does not hold the
    /// number means nothing.
    since: Vec<u64>,
    /// The last record that was launched, and the last one that is over.
    launched_invocation: u64,
    finished_invocation: u64,
    /// The cached positions of each page that first stages of passes made since the page was given
    /// out ([`PagePool::note_pass`]).
    runs: Vec<PassPositionRun>,
    /// Which pass made each of them, and the last record that was launched when the page was given
    /// out.
    made: Ghost<Seq<(IMap<int, nat>, nat)>>,
    owner: Ghost<Seq<PageOwner>>,
    /// The last record that uses each page.
    used: Ghost<Seq<nat>>,
    /// How many of the first pages were set aside when the store opened.
    reserved_pages: Ghost<nat>,
    /// The last record that may have written each page.
    last_write: Ghost<Seq<nat>>,
    /// How many pages have left `going` so far. A page's place there is counted from the first one
    /// ever, so it does not change when others leave.
    released_so_far: Ghost<int>,
}

impl PagePool {
    // ---------------------------------------------------------------- What one reads of it
    /// How many pages the store has.
    pub closed spec fn pages(self) -> nat {
        self.holds@.len()
    }

    /// How many pages at the front are nobody's, for as long as the store is open.
    pub closed spec fn reserved_pages(self) -> nat {
        self.reserved_pages@
    }

    /// The number of its pages fits 32 bits.
    pub proof fn lemma_pages(self)
        requires
            self.inv(),
        ensures
            self.pages() <= u32::MAX,
    {
        reveal(PagePool::right);
    }

    /// Whose page `p` is.
    pub closed spec fn owner(self, p: int) -> PageOwner {
        self.owner@[p]
    }

    /// The last record that uses page `p`.
    pub closed spec fn used(self, p: int) -> nat {
        self.used@[p]
    }

    /// The last record that may have written page `p`: the last one that used it while the prefix
    /// cache did not hold it.
    pub closed spec fn last_write_of(self, p: int) -> nat {
        self.last_write@[p]
    }

    /// The cached positions of page `p` that first stages of passes made since it was given out or
    /// came back, and which passes made them.
    pub closed spec fn positions_of(self, p: int) -> PassedPositions {
        PassedPositions {
            run: self.runs@[p],
            made_by_pass: self.made@[p].0,
            since: self.made@[p].1,
        }
    }

    /// The last record that was launched.
    pub closed spec fn last_launched_invocation(self) -> nat {
        self.launched_invocation as nat
    }

    /// Every record up to it is over.
    pub closed spec fn last_finished_invocation(self) -> nat {
        self.finished_invocation as nat
    }

    /// How many pages are free.
    pub closed spec fn free_page_count(self) -> nat {
        self.free@.len()
    }

    /// How many more pages are free once the records in flight are over.
    pub closed spec fn pending_release_count(self) -> nat {
        self.going@.len()
    }

    /// The records are as they were in `was`, and so is every page but `p`.
    #[verifier::opaque]
    pub open spec fn unchanged_except(self, was: PagePool, p: int) -> bool {
        &&& self.pages() == was.pages() && self.reserved_pages() == was.reserved_pages()
            && self.last_launched_invocation() == was.last_launched_invocation()
            && self.last_finished_invocation() == was.last_finished_invocation()
        &&& forall|q: int|
            0 <= q < self.pages() && q != p ==> #[trigger] self.owner(q) == was.owner(q)
        &&& forall|q: int| 0 <= q < self.pages() ==> #[trigger] self.used(q) == was.used(q)
        &&& forall|q: int|
            0 <= q < self.pages() ==> #[trigger] self.last_write_of(q) == was.last_write_of(q)
        &&& forall|q: int|
            0 <= q < self.pages() && q != p ==> #[trigger] self.positions_of(q) == was.positions_of(
                q,
            )
    }

    // ---------------------------------------------------------------- The invariant
    /// Page `p` is where its owner says. If it is free, no record that uses it is still running.
    spec fn stands(self, p: int) -> bool {
        &&& self.last_write@[p] <= self.used@[p] && (self.cached@[p] ==> self.last_write@[p]
            <= self.since@[p])
        &&& (self.owner@[p] is Reserved) == (p < self.reserved_pages@)
        &&& self.has_place(p)
    }

    /// **Each cached position of page `p` that counts was made by a pass that went after the page
    /// was given out or came back.**
    spec fn rows_right(self, p: int) -> bool {
        self.positions_of(p).since <= self.launched_invocation && self.positions_of(p).right()
    }

    spec fn has_place(self, p: int) -> bool {
        match self.owner@[p] {
            PageOwner::Reserved => !self.cached@[p] && self.used@[p] == 0,
            PageOwner::Free { free_index: at } => !self.cached@[p] && 0 <= at < self.free@.len()
                && self.free@[at] == p && self.used@[p] <= self.finished_invocation,
            PageOwner::SoleWriter { holder } => holder >= 0 && !self.cached@[p] && self.holds@[p]
                == 1 && self.used@[p] <= self.launched_invocation,
            PageOwner::SharedPage { holders: by } => self.cached@[p] == by.contains(cache_holder())
                && self.holds@[p] == by.len() && by.len() > 0 && self.used@[p]
                <= self.launched_invocation,
            PageOwner::Going { release_index: at, last_user_invocation: until } => {
                &&& !self.cached@[p] && 0 <= at - self.released_so_far@ < self.going@.len()
                    && self.going@[at - self.released_so_far@] == (p as u32, until as u64)
                &&& self.used@[p] <= until <= self.launched_invocation
            },
        }
    }

    spec fn free_ok(self, i: int) -> bool {
        self.free@[i] < self.pages() && self.owner@[self.free@[i] as int] == (PageOwner::Free {
            free_index: i,
        })
    }

    spec fn going_ok(self, i: int) -> bool {
        let (p, until) = self.going@[i];
        p < self.pages() && self.owner@[p as int] == (PageOwner::Going {
            release_index: self.released_so_far@ + i,
            last_user_invocation: until as nat,
        })
    }

    /// Every page is where its owner says.
    #[verifier::opaque]
    closed spec fn right(self) -> bool {
        &&& self.owner@.len() == self.pages() && self.used@.len() == self.pages()
            && self.cached@.len() == self.pages() && self.since@.len() == self.pages()
            && self.last_write@.len() == self.pages() && self.pages() <= u32::MAX
        &&& self.finished_invocation <= self.launched_invocation && self.runs@.len() == self.pages()
            && self.made@.len() == self.pages()
        &&& forall|p: int| 0 <= p < self.pages() ==> #[trigger] self.stands(p)
        &&& forall|p: int| 0 <= p < self.pages() ==> #[trigger] self.rows_right(p)
        &&& forall|i: int| 0 <= i < self.free@.len() ==> #[trigger] self.free_ok(i)
        &&& forall|i: int| 0 <= i < self.going@.len() ==> #[trigger] self.going_ok(i)
        &&& forall|i: int, j: int|
            0 <= i < j < self.going@.len() ==> (#[trigger] self.going@[i]).1 <= (
            #[trigger] self.going@[j]).1
    }

    /// Every page is where its owner says, and none waits for a record that is over.
    pub closed spec fn inv(self) -> bool {
        &&& self.right()
        &&& self.going@.len() > 0 ==> self.going@[0].1 > self.finished_invocation
    }

    /// **What the invariant is for**: a page that a record in flight uses is not free.
    pub proof fn lemma_not_free(self, p: int)
        requires
            self.inv(),
            0 <= p < self.pages(),
            self.used(p) > self.last_finished_invocation(),
        ensures
            !(self.owner(p) is Free),
    {
        reveal(PagePool::right);
        assert(self.stands(p));
    }

    /// A page that the prefix cache holds is written by nobody.
    pub proof fn lemma_cached_kept(self, p: int)
        requires
            self.inv(),
            0 <= p < self.pages() && self.owner(p).holders().contains(cache_holder()),
        ensures
            self.owner(p) is SharedPage,
    {
        reveal(PagePool::right);
        assert(self.stands(p));
    }

    /// If one holder alone writes a page, that holder is a request, and not the prefix cache.
    pub proof fn lemma_row_holder(self, p: int)
        requires
            self.inv(),
            0 <= p < self.pages() && self.owner(p) is SoleWriter,
        ensures
            self.owner(p)->holder >= 0,
    {
        reveal(PagePool::right);
        assert(self.stands(p));
    }

    /// **What was set aside stays so**: a reserved page is nobody's, and no record ever used it.
    /// Every other page has an owner or may be given out.
    pub proof fn lemma_reserved_pages(self, p: int)
        requires
            self.inv(),
            0 <= p < self.pages(),
        ensures
            self.owner(p) is Reserved <==> p < self.reserved_pages(),
            p < self.reserved_pages() ==> self.used(p) == 0,
    {
        reveal(PagePool::right);
        assert(self.stands(p));
    }

    /// No page was used or written by a record later than the last one launched.
    pub proof fn lemma_used(self)
        requires
            self.inv(),
        ensures
            forall|p: int|
                0 <= p < self.pages() ==> #[trigger] self.used(p)
                    <= self.last_launched_invocation(),
            forall|p: int|
                0 <= p < self.pages() ==> #[trigger] self.last_write_of(p)
                    <= self.last_launched_invocation(),
    {
        reveal(PagePool::right);
        assert forall|p: int| 0 <= p < self.pages() implies #[trigger] self.last_write_of(p)
            <= self.last_launched_invocation() by {
            assert(self.stands(p));
        }
        assert forall|p: int| 0 <= p < self.pages() implies #[trigger] self.used(p)
            <= self.last_launched_invocation() by {
            assert(self.stands(p));
        }
    }

    // ---------------------------------------------------------------- The moves
    /// `pages` pages, all free.
    pub fn new(pages: u32) -> (s: PagePool)
        ensures
            s.inv(),
            s.pages() == pages && s.reserved_pages() == 0 && s.free_page_count() == pages
                && s.pending_release_count() == 0 && s.last_launched_invocation() == 0
                && s.last_finished_invocation() == 0,
            forall|p: int| 0 <= p < pages ==> #[trigger] s.owner(p) is Free,
            forall|p: int| 0 <= p < pages ==> #[trigger] s.positions_of(p) == none_noted(0),
    {
        PagePool::with_reserved_pages(pages, 0, 1)
    }

    /// `pages` pages, of which the first `reserved_pages` are nobody's and stay so; the others are
    /// free. The pool's memory is in `parts` equal parts, and pages are given out from each part in
    /// turn (`deal`).
    pub fn with_reserved_pages(pages: u32, reserved_pages: u32, parts: u32) -> (s: PagePool)
        requires
            reserved_pages <= pages,
        ensures
            s.inv(),
            s.pages() == pages && s.reserved_pages() == reserved_pages && s.free_page_count()
                == pages - reserved_pages && s.pending_release_count() == 0
                && s.last_launched_invocation() == 0 && s.last_finished_invocation() == 0,
            forall|p: int| 0 <= p < reserved_pages ==> #[trigger] s.owner(p) is Reserved,
            forall|p: int| reserved_pages <= p < pages ==> #[trigger] s.owner(p) is Free,
            forall|p: int| 0 <= p < pages ==> #[trigger] s.positions_of(p) == none_noted(0),
    {
        let mut free: Vec<u32> = Vec::with_capacity(pages as usize);
        let mut place: Vec<u32> = vec![0; pages as usize];
        let mut p: u32 = reserved_pages;
        while p < pages
            invariant
                reserved_pages <= p <= pages && place@.len() == pages,
                free@.len() == p - reserved_pages,
                forall|i: int|
                    0 <= i < p - reserved_pages ==> #[trigger] free@[i] == reserved_pages + i,
                forall|q: int|
                    reserved_pages <= q < p ==> #[trigger] place@[q] == q - reserved_pages,
            decreases pages - p,
        {
            free.push(p);
            place.set(p as usize, p - reserved_pages);
            p += 1;
        }
        deal(&mut free, &mut place, Ghost(reserved_pages as int), parts);
        let s = PagePool {
            free,
            going: VecDeque::with_capacity(pages as usize),
            holds: vec![0; pages as usize],
            cached: vec![false; pages as usize],
            since: vec![0; pages as usize],
            launched_invocation: 0,
            finished_invocation: 0,
            runs: vec![PassPositionRun { lo: 0, hi: 0 }; pages as usize],
            made: Ghost(Seq::new(pages as nat, |i: int| (IMap::empty(), 0nat))),
            owner: Ghost(
                Seq::new(
                    pages as nat,
                    |i: int|
                        if i < reserved_pages {
                            PageOwner::Reserved
                        } else {
                            PageOwner::Free { free_index: place@[i] as int }
                        },
                ),
            ),
            used: Ghost(Seq::new(pages as nat, |i: int| 0nat)),
            reserved_pages: Ghost(reserved_pages as nat),
            last_write: Ghost(Seq::new(pages as nat, |i: int| 0nat)),
            released_so_far: Ghost(0),
        };
        proof {
            reveal(PagePool::right);
            reveal(PassedPositions::right);
            assert forall|p: int| 0 <= p < s.pages() implies #[trigger] s.stands(p) by {}
            assert forall|p: int| 0 <= p < s.pages() implies #[trigger] s.rows_right(p) by {}
            assert forall|i: int| 0 <= i < s.free@.len() implies #[trigger] s.free_ok(i) by {}
        }
        s
    }

    /// How many pages the store has, for a table with a place for each.
    pub fn size(&self) -> (n: usize)
        ensures
            n == self.pages(),
    {
        self.holds.len()
    }

    /// How many pages are free now.
    pub fn count_free_pages(&self) -> (n: usize)
        ensures
            n == self.free_page_count(),
    {
        self.free.len()
    }

    /// Whether the prefix cache holds page `p` now. A holder may switch to an equal page of the
    /// cache, or offer its next page, only if this says yes of its page before that one. What a
    /// request computed after a page that a fault took out stays its own.
    pub fn in_cache(&self, p: u32) -> (b: bool)
        requires
            self.inv(),
            p < self.pages(),
        ensures
            b == self.owner(p as int).holders().contains(cache_holder()),
    {
        proof {
            reveal(PagePool::right);
            assert(self.stands(p as int));
        }
        self.cached[p as usize]
    }

    /// Whether the prefix cache holds page `p` and nobody else does.
    pub fn only_cache_holds(&self, p: u32) -> (b: bool)
        requires
            self.inv(),
            p < self.pages(),
        ensures
            b <==> self.owner(p as int).holders().contains(cache_holder()) && self.owner(
                p as int,
            ).holders().len() == 1,
    {
        proof {
            reveal(PagePool::right);
            assert(self.stands(p as int));
        }
        self.cached[p as usize] && self.holds[p as usize] == 1
    }

    /// **Whether every record that wrote page `p`, which the prefix cache holds, is over**: then a
    /// copy may read it on a queue of its own. The cache gets a page from its last writer, so this
    /// says yes a record or two later.
    pub fn is_settled(&self, p: u32) -> (b: bool)
        requires
            self.inv(),
            p < self.pages(),
        ensures
            b ==> self.owner(p as int).holders().contains(cache_holder()) && self.last_write_of(
                p as int,
            ) <= self.last_finished_invocation(),
    {
        proof {
            reveal(PagePool::right);
            assert(self.stands(p as int));
        }
        self.cached[p as usize] && self.since[p as usize] <= self.finished_invocation
    }

    /// Whether the prefix cache holds page `p`, and one more holder can be counted.
    pub fn may_join(&self, p: u32) -> (b: bool)
        requires
            self.inv(),
        ensures
            b == (p < self.pages() && self.owner(p as int).holders().contains(cache_holder())
                && self.owner(p as int).holders().len() < u32::MAX),
            b ==> self.owner(p as int) is SharedPage,
    {
        proof {
            reveal(PagePool::right);
            if p < self.pages() {
                assert(self.stands(p as int));
            }
        }
        (p as usize) < self.holds.len() && self.cached[p as usize] && self.holds[p as usize]
            < u32::MAX
    }

    /// **What the run of a page is for**: a pass made each cached position in it, and went after
    /// the page was given out or came back.
    pub proof fn lemma_rows(self, p: int)
        requires
            self.inv() && 0 <= p < self.pages(),
        ensures
            self.positions_of(p).right() && self.positions_of(p).since
                <= self.last_launched_invocation(),
    {
        reveal(PagePool::right);
        assert(self.rows_right(p));
    }

    /// The run of page `p`.
    pub fn position_run_of(&self, p: u32) -> (r: PassPositionRun)
        requires
            self.inv(),
            p < self.pages(),
        ensures
            r == self.positions_of(p as int).run,
    {
        proof {
            reveal(PagePool::right);
        }
        self.runs[p as usize]
    }

    /// **A pass went**: its first stage makes the cached positions `rows.0` to `rows.1` of page
    /// `p`, and its later stages may overwrite those up to `rows.2` (`run_after`). `record`: its
    /// number, as the pools count records. `false`: positions that counted before no longer do, and
    /// others hold the page too, so whoever else checked it has to check it again.
    pub fn note_pass(&mut self, p: u32, rows: (u32, u32, u32), Ghost(record): Ghost<nat>) -> (kept:
        bool)
        requires
            old(self).inv(),
            p < old(self).pages(),
            rows.0 <= rows.1 <= rows.2,
            record > old(self).last_launched_invocation(),
        ensures
            final(self).inv() && final(self).same_but_pass_positions(*old(self), p as int),
            final(self).positions_of(p as int) == old(self).positions_of(p as int).after(
                rows.0,
                rows.1,
                rows.2,
                record,
            ),
            kept ==> run_not_shrunk(
                old(self).positions_of(p as int),
                final(self).positions_of(p as int),
            ) || old(self).owner(p as int).holders().len() <= 1,
    {
        let ghost was = *self;
        proof {
            reveal(PagePool::right);
            reveal(PassedPositions::right);
            assert(self.stands(p as int));
            assert(self.rows_right(p as int));
        }
        let had = self.runs[p as usize];
        let now = compute_run_after(had, rows.0, rows.1, rows.2);
        self.runs.set(p as usize, now);
        proof {
            self.made@ = was.made@.update(
                p as int,
                (
                    writers_after_pass(was.made@[p as int].0, rows.0, rows.1, rows.2, record),
                    was.made@[p as int].1,
                ),
            );
            assert forall|i: int| #[trigger]
                self.positions_of(p as int).run.has(i) implies self.positions_of(
                p as int,
            ).made_by_pass.contains_key(i) && self.positions_of(p as int).made_by_pass[i]
                > self.positions_of(p as int).since by {
                if i < rows.0 || rows.0 >= rows.2 {
                    assert(was.positions_of(p as int).run.has(i));
                }
            }
            was.lemma_pass_positions_alone(*self, p as int);
            was.lemma_few(p as int);
        }
        had.lo >= had.hi || (now.lo <= had.lo && had.hi <= now.hi) || (!self.cached[p as usize]
            && self.holds[p as usize] == 1)
    }

    /// **A copy brings page `p` back**, which its request alone holds. No cached position in it
    /// counts, because nothing says whether the copy carries the proposing network's positions.
    /// `false` as for [`PagePool::note_pass`].
    pub fn note_page_restored(&mut self, p: u32) -> (kept: bool)
        requires
            old(self).inv(),
            p < old(self).pages(),
        ensures
            final(self).inv() && final(self).same_but_pass_positions(*old(self), p as int),
            final(self).positions_of(p as int) == none_noted(old(self).last_launched_invocation()),
            kept ==> run_not_shrunk(
                old(self).positions_of(p as int),
                final(self).positions_of(p as int),
            ) || old(self).owner(p as int).holders().len() <= 1,
    {
        let ghost was = *self;
        proof {
            reveal(PagePool::right);
            reveal(PassedPositions::right);
            assert(self.stands(p as int));
        }
        let had = self.runs[p as usize];
        self.runs.set(p as usize, PassPositionRun { lo: 0, hi: 0 });
        proof {
            self.made@ = was.made@.update(
                p as int,
                (IMap::empty(), was.launched_invocation as nat),
            );
            was.lemma_pass_positions_alone(*self, p as int);
            was.lemma_few(p as int);
        }
        had.lo >= had.hi || (!self.cached[p as usize] && self.holds[p as usize] == 1)
    }

    /// If page `p` has one holder by the count, it has no more than that one.
    proof fn lemma_few(self, p: int)
        requires
            self.inv() && 0 <= p < self.pages(),
        ensures
            !self.cached@[p] && self.holds@[p] == 1 ==> self.owner(p).holders().len() <= 1,
    {
        reveal(PagePool::right);
        assert(self.stands(p));
        if let PageOwner::SoleWriter { holder } = self.owner(p) {
            assert(set![holder].len() == 1);
        }
    }

    /// Nothing changed except what is known of the cached positions of page `p`.
    // verus-lint: allow(no-new-open-spec): what the two moves of a page's rows leave alone
    #[verifier::opaque]
    pub open spec fn same_but_pass_positions(self, was: PagePool, p: int) -> bool {
        &&& self.pages() == was.pages() && self.reserved_pages() == was.reserved_pages()
            && self.last_launched_invocation() == was.last_launched_invocation()
            && self.last_finished_invocation() == was.last_finished_invocation()
        &&& self.free_page_count() == was.free_page_count() && self.pending_release_count()
            == was.pending_release_count()
        &&& forall|q: int| #[trigger] self.owner(q) == was.owner(q)
        &&& forall|q: int| #[trigger] self.used(q) == was.used(q)
        &&& forall|q: int| #[trigger] self.last_write_of(q) == was.last_write_of(q)
        &&& forall|q: int|
            0 <= q < self.pages() && q != p ==> #[trigger] self.positions_of(q) == was.positions_of(
                q,
            )
    }

    /// The invariant does not depend on the other pages' cached positions.
    proof fn lemma_pass_positions_alone(self, new: PagePool, p: int)
        requires
            self.inv() && 0 <= p < self.pages(),
            new == (PagePool { runs: new.runs, made: new.made, ..self }),
            new.runs@.len() == self.runs@.len() && new.made@.len() == self.made@.len(),
            forall|q: int|
                0 <= q < self.pages() && q != p ==> #[trigger] new.runs@[q] == self.runs@[q],
            forall|q: int|
                0 <= q < self.pages() && q != p ==> #[trigger] new.made@[q] == self.made@[q],
            new.rows_right(p),
        ensures
            new.inv() && new.same_but_pass_positions(self, p),
    {
        reveal(PagePool::right);
        reveal(PagePool::same_but_pass_positions);
        assert forall|q: int| 0 <= q < new.pages() implies #[trigger] new.stands(q) by {
            assert(self.stands(q));
        }
        assert forall|q: int| 0 <= q < new.pages() implies #[trigger] new.rows_right(q) by {
            assert(self.rows_right(q));
        }
        assert forall|q: int| 0 <= q < new.pages() implies #[trigger] new.rows_right(q) by {
            assert(self.rows_right(q));
        }
        assert forall|i: int| 0 <= i < new.free@.len() implies #[trigger] new.free_ok(i) by {
            assert(self.free_ok(i));
        }
        assert forall|i: int| 0 <= i < new.going@.len() implies #[trigger] new.going_ok(i) by {
            assert(self.going_ok(i));
        }
    }

    /// Whether page `p` has a single holder and that is not the prefix cache. For a page that
    /// nobody holds the answer means nothing.
    pub fn is_ones(&self, p: u32) -> (b: bool)
        requires
            self.inv(),
            p < self.pages(),
        ensures
            b ==> self.owner(p as int).has_holder() && self.owner(p as int).holders().len() == 1
                && !self.owner(p as int).holders().contains(cache_holder()) || !self.owner(
                p as int,
            ).has_holder(),
    {
        proof {
            reveal(PagePool::right);
            assert(self.stands(p as int));
        }
        !self.cached[p as usize] && self.holds[p as usize] == 1
    }

    /// How many more pages have to be let go so that `want` are free once the records in flight are
    /// over.
    pub fn lacks(&self, want: usize) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == if want > self.free_page_count() + self.pending_release_count() {
                want - self.free_page_count() - self.pending_release_count()
            } else {
                0
            },
    {
        let after = want.saturating_sub(self.free.len());
        after.saturating_sub(self.going.len())
    }

    /// Whether a record is in flight, so that a page that is let go now is not free at once.
    pub fn has_open_invocation(&self) -> (b: bool) {
        self.launched_invocation > self.finished_invocation
    }

    /// A free page for `holder` to write. `None`: none is free, and nothing changed.
    pub fn take(&mut self, Ghost(holder): Ghost<int>) -> (o: Option<u32>)
        requires
            old(self).inv(),
            holder >= 0,
        ensures
            final(self).inv(),
            o is None <==> old(self).free_page_count() == 0,
            o is None ==> *final(self) == *old(self),
            o matches Some(p) ==> {
                &&& p < old(self).pages() && old(self).owner(p as int) is Free && old(self).used(
                    p as int,
                ) <= old(self).last_finished_invocation()
                &&& final(self).owner(p as int) == (PageOwner::SoleWriter { holder })
                    && final(self).unchanged_except(
                    *old(self),
                    p as int,
                )
                // No cached position in it counts, whatever lies there.
                &&& final(self).positions_of(p as int) == none_noted(
                    old(self).last_launched_invocation(),
                )
                &&& final(self).free_page_count() == old(self).free_page_count() - 1
                    && final(self).pending_release_count() == old(self).pending_release_count()
            },
    {
        proof {
            reveal(PagePool::unchanged_except);
        }
        let ghost was = *self;
        if self.free.is_empty() {
            return None;
        }
        let p = self.free.pop()?;
        proof {
            reveal(PagePool::right);
            reveal(PassedPositions::right);
            assert(was.free_ok(was.free@.len() - 1));
            assert(was.stands(p as int));
        }
        self.holds.set(p as usize, 1);
        // No pass made a position in it for its new holder, whatever lies there.
        self.runs.set(p as usize, PassPositionRun { lo: 0, hi: 0 });
        proof {
            self.made@ = was.made@.update(
                p as int,
                (IMap::empty(), was.launched_invocation as nat),
            );
            self.owner@ = was.owner@.update(p as int, PageOwner::SoleWriter { holder });
            assert forall|q: int| 0 <= q < self.pages() implies #[trigger] self.stands(q) by {
                assert(was.stands(q));
            }
            assert forall|q: int| 0 <= q < self.pages() implies #[trigger] self.rows_right(q) by {
                assert(was.rows_right(q));
            }
            assert forall|i: int| 0 <= i < self.free@.len() implies #[trigger] self.free_ok(i) by {
                assert(was.free_ok(i));
            }
            assert forall|i: int| 0 <= i < self.going@.len() implies #[trigger] self.going_ok(
                i,
            ) by {
                assert(was.going_ok(i));
            }
        }
        Some(p)
    }

    /// Page `p`, which `holder` wrote, is full and goes to the prefix cache: from here on nobody
    /// writes it, and both hold it.
    ///
    /// **Only after a page that the cache still holds**: `before` is the holder's page before this
    /// one, `None` if this is its first. A fault takes the pages that it may have touched out of
    /// the cache, and a request that read one goes on. Its later pages were made from that one, so
    /// they stay out of the cache too: `false`, and nothing changed. The check is on the holder's
    /// own page, so an equal page that somebody put into the cache since cannot pass for it.
    pub fn keep(&mut self, p: u32, before: Option<u32>, Ghost(holder): Ghost<int>) -> (ok: bool)
        requires
            old(self).inv(),
            p < old(self).pages(),
            old(self).owner(p as int).has_holder() && old(self).owner(p as int).holders()
                == set![holder] && holder >= 0,
            before matches Some(b) ==> b < old(self).pages() && old(self).owner(
                b as int,
            ).holders().contains(holder),
        ensures
            final(self).inv(),
            ok <==> (before matches Some(b) ==> old(self).owner(b as int).holders().contains(
                cache_holder(),
            )),
            !ok ==> *final(self) == *old(self),
            ok ==> final(self).owner(p as int) == (PageOwner::SharedPage {
                holders: set![holder, cache_holder()],
            }) && final(self).unchanged_except(*old(self), p as int) && final(self).positions_of(
                p as int,
            ) == old(self).positions_of(p as int),
            final(self).free_page_count() == old(self).free_page_count()
                && final(self).pending_release_count() == old(self).pending_release_count(),
    {
        proof {
            reveal(PagePool::unchanged_except);
        }
        let ghost was = *self;
        proof {
            reveal(PagePool::right);
            assert(was.stands(p as int));
            if let Some(b) = before {
                assert(was.stands(b as int));
            }
            assert(!set![holder].contains(cache_holder()));
            assert(set![holder].len() == 1);
            assert(set![holder, cache_holder()].len() == 2);
        }
        if let Some(b) = before {
            if !self.cached[b as usize] {
                return false;
            }
        }
        self.holds.set(p as usize, 2);
        self.cached.set(p as usize, true);
        self.since.set(p as usize, self.launched_invocation);
        proof {
            self.owner@ = was.owner@.update(
                p as int,
                PageOwner::SharedPage { holders: set![holder, cache_holder()] },
            );
            was.lemma_same_lists(*self, p as int);
        }
        true
    }

    /// Holder `who` also holds the kept page `p`, because its request found the page in the prefix
    /// cache. Once the cache lets the page go nobody can join, so the page goes with its last
    /// holder. `false`: it has as many holders as can be counted, and nothing changed.
    pub fn join(&mut self, p: u32, Ghost(who): Ghost<int>) -> (ok: bool)
        requires
            old(self).inv(),
            p < old(self).pages(),
            old(self).owner(p as int) is SharedPage,
            old(self).owner(p as int).holders().contains(cache_holder()),
            who >= 0 && !old(self).owner(p as int).holders().contains(who),
        ensures
            final(self).inv(),
            ok <==> old(self).owner(p as int).holders().len() < u32::MAX,
            !ok ==> *final(self) == *old(self),
            ok ==> final(self).owner(p as int) == (PageOwner::SharedPage {
                holders: old(self).owner(p as int).holders().insert(who),
            }) && final(self).unchanged_except(*old(self), p as int) && final(self).positions_of(
                p as int,
            ) == old(self).positions_of(p as int),
            final(self).free_page_count() == old(self).free_page_count()
                && final(self).pending_release_count() == old(self).pending_release_count(),
    {
        proof {
            reveal(PagePool::unchanged_except);
        }
        let ghost was = *self;
        let ghost by = self.owner@[p as int].holders();
        proof {
            reveal(PagePool::right);
            assert(was.stands(p as int));
        }
        let n = self.holds[p as usize];
        if n == u32::MAX {
            return false;
        }
        self.holds.set(p as usize, n + 1);
        proof {
            self.owner@ = was.owner@.update(
                p as int,
                PageOwner::SharedPage { holders: by.insert(who) },
            );
            assert(self.cached@ =~= was.cached@.update(p as int, true));
            assert(self.since@ =~= was.since@.update(p as int, self.since@[p as int]));
            was.lemma_same_lists(*self, p as int);
        }
        true
    }

    /// Page `p` is nobody's: free once the last record that was launched is over, or at once if
    /// none runs.
    // verus-lint: allow(no-new-open-spec): the two ways out of `holder_released_page`, which its callers tell apart
    pub open spec fn has_back(self, was: PagePool, p: int) -> bool {
        if was.last_launched_invocation() > was.last_finished_invocation() {
            self.free_page_count() == was.free_page_count() && self.pending_release_count()
                == was.pending_release_count() + 1 && (self.owner(p) matches PageOwner::Going {
                last_user_invocation: until,
                ..
            } && until == was.last_launched_invocation())
        } else {
            self.owner(p) is Free && self.free_page_count() == was.free_page_count() + 1
                && self.pending_release_count() == was.pending_release_count()
        }
    }

    /// `who` no longer holds page `p` of `was`. If nobody else does, the page is free once the last
    /// record that was launched is over, or at once if none runs. Every other page is as it was.
    // verus-lint: allow(no-new-open-spec): what the two moves that let a page go say, read by their callers
    pub open spec fn holder_released_page(self, was: PagePool, p: int, who: int) -> bool {
        let by = was.owner(p).holders().remove(who);
        &&& self.unchanged_except(was, p) && self.positions_of(p) == was.positions_of(p)
        &&& by.len() > 0 ==> self.owner(p) == (PageOwner::SharedPage { holders: by })
            && self.free_page_count() == was.free_page_count() && self.pending_release_count()
            == was.pending_release_count()
        &&& by.len() == 0 ==> self.has_back(was, p)
    }

    /// The holder lets page `p` go (`PagePool::holder_released_page`).
    pub fn let_go(&mut self, p: u32, Ghost(holder): Ghost<int>)
        requires
            old(self).inv(),
            p < old(self).pages(),
            holder >= 0,
            old(self).owner(p as int).holders().contains(holder),
        ensures
            final(self).inv(),
            final(self).holder_released_page(*old(self), p as int, holder),
    {
        proof {
            reveal(PagePool::unchanged_except);
        }
        self.out(p, false, Ghost(holder));
    }

    /// The prefix cache lets page `p` go (`PagePool::holder_released_page`): it needs the room, or
    /// a fault may have touched the page. Those who read it go on, and nobody can find it in the
    /// cache after this.
    ///
    /// `false`: the cache does not hold it, and nothing is done. The caller asks this of each page
    /// that leaves, so a list that names too many pages frees none that somebody reads.
    pub fn uncache(&mut self, p: u32) -> (there: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            there == (p < old(self).pages() && old(self).owner(p as int).holders().contains(
                cache_holder(),
            )),
            there ==> final(self).holder_released_page(*old(self), p as int, cache_holder()),
            !there ==> *final(self) == *old(self),
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(PagePool::right);
            if p < self.pages() {
                assert(self.stands(p as int));
            }
        }
        let there = (p as usize) < self.cached.len() && self.cached[p as usize];
        if there {
            self.out(p, true, Ghost(cache_holder()));
        }
        there
    }

    /// The common part of [`PagePool::let_go`] and [`PagePool::uncache`].
    fn out(&mut self, p: u32, by_cache: bool, Ghost(who): Ghost<int>)
        requires
            old(self).inv(),
            p < old(self).pages(),
            by_cache == (who == cache_holder()),
            old(self).owner(p as int).holders().contains(who),
        ensures
            final(self).inv(),
            final(self).holder_released_page(*old(self), p as int, who),
    {
        proof {
            reveal(PagePool::unchanged_except);
        }
        let ghost was = *self;
        let ghost by = self.owner@[p as int].holders();
        proof {
            reveal(PagePool::right);
            assert(was.stands(p as int));
            assert(by.len() == self.holds@[p as int]);
            assert(by.remove(who).len() == by.len() - 1);
        }
        if by_cache {
            self.cached.set(p as usize, false);
        }
        let n = self.holds[p as usize];
        if n > 1 {
            self.holds.set(p as usize, n - 1);
            proof {
                self.owner@ = was.owner@.update(
                    p as int,
                    PageOwner::SharedPage { holders: by.remove(who) },
                );
                assert(self.cached@ =~= was.cached@.update(p as int, self.cached@[p as int]));
                assert(self.since@ =~= was.since@.update(p as int, self.since@[p as int]));
                was.lemma_same_lists(*self, p as int);
            }
        } else if self.launched_invocation == self.finished_invocation {
            self.free.push(p);
            proof {
                self.owner@ = was.owner@.update(
                    p as int,
                    PageOwner::Free { free_index: was.free@.len() as int },
                );
                assert(self.cached@ =~= was.cached@.update(p as int, false));
                was.lemma_one_more(*self, p as int);
            }
        } else {
            self.going.push_back((p, self.launched_invocation));
            proof {
                self.owner@ = was.owner@.update(
                    p as int,
                    PageOwner::Going {
                        release_index: was.released_so_far@ + was.going@.len(),
                        last_user_invocation: was.launched_invocation as nat,
                    },
                );
                assert forall|i: int| 0 <= i < was.going@.len() implies (#[trigger] was.going@[i]).1
                    <= was.launched_invocation by {
                    assert(was.going_ok(i));
                    assert(was.stands(was.going@[i].0 as int));
                }
                assert(self.cached@ =~= was.cached@.update(p as int, false));
                was.lemma_one_more(*self, p as int);
            }
        }
    }

    /// Record `record` is launched and uses the pages `names`, each of which somebody holds.
    pub fn launch(&mut self, record: u64, Ghost(names): Ghost<Set<int>>)
        requires
            old(self).inv(),
            record > old(self).last_launched_invocation(),
            forall|p: int| #[trigger]
                names.contains(p) ==> 0 <= p < old(self).pages() && old(self).owner(p).has_holder(),
        ensures
            final(self).inv(),
            final(self).pages() == old(self).pages() && final(self).reserved_pages() == old(
                self,
            ).reserved_pages() && final(self).last_launched_invocation() == record
                && final(self).last_finished_invocation() == old(self).last_finished_invocation(),
            final(self).free_page_count() == old(self).free_page_count()
                && final(self).pending_release_count() == old(self).pending_release_count(),
            forall|p: int|
                0 <= p < old(self).pages() ==> #[trigger] final(self).owner(p) == old(self).owner(
                    p,
                ),
            forall|p: int|
                0 <= p < old(self).pages() ==> #[trigger] final(self).positions_of(p) == old(
                    self,
                ).positions_of(p),
            forall|p: int|
                0 <= p < old(self).pages() ==> #[trigger] final(self).used(p) == if names.contains(
                    p,
                ) {
                    record as nat
                } else {
                    old(self).used(p)
                },
            forall|p: int|
                0 <= p < old(self).pages() ==> #[trigger] final(self).last_write_of(p)
                    == if names.contains(p) && !old(self).owner(p).holders().contains(
                    cache_holder(),
                ) {
                    record as nat
                } else {
                    old(self).last_write_of(p)
                },
    {
        let ghost was = *self;
        self.launched_invocation = record;
        proof {
            reveal(PagePool::right);
            self.used@ = Seq::new(
                was.used@.len(),
                |p: int|
                    if names.contains(p) {
                        record as nat
                    } else {
                        was.used@[p]
                    },
            );
            self.last_write@ = Seq::new(
                was.last_write@.len(),
                |p: int|
                    if names.contains(p) && !was.owner(p).holders().contains(cache_holder()) {
                        record as nat
                    } else {
                        was.last_write@[p]
                    },
            );
            assert forall|p: int| 0 <= p < self.pages() implies #[trigger] self.stands(p) by {
                assert(was.stands(p));
                assert(names.contains(p) ==> was.owner(p).has_holder());
            }
            assert forall|p: int| 0 <= p < self.pages() implies #[trigger] self.rows_right(p) by {
                assert(was.rows_right(p));
            }
            assert forall|i: int| 0 <= i < self.free@.len() implies #[trigger] self.free_ok(i) by {
                assert(was.free_ok(i));
            }
            assert forall|i: int| 0 <= i < self.going@.len() implies #[trigger] self.going_ok(
                i,
            ) by {
                assert(was.going_ok(i));
            }
        }
    }

    /// Record `record` is over, and with it all before it: the pages that waited for them are free.
    #[allow(clippy::len_zero, reason = "vstd has no specification for is_empty of a VecDeque")]
    pub fn done_with(&mut self, record: u64)
        requires
            old(self).inv(),
            old(self).last_finished_invocation() <= record <= old(self).last_launched_invocation(),
        ensures
            final(self).inv(),
            final(self).pages() == old(self).pages() && final(self).reserved_pages() == old(
                self,
            ).reserved_pages() && final(self).last_launched_invocation() == old(
                self,
            ).last_launched_invocation() && final(self).last_finished_invocation() == record,
            final(self).free_page_count() + final(self).pending_release_count() == old(
                self,
            ).free_page_count() + old(self).pending_release_count(),
            forall|p: int|
                0 <= p < old(self).pages() ==> #[trigger] final(self).used(p) == old(self).used(p),
            forall|p: int|
                0 <= p < old(self).pages() ==> #[trigger] final(self).last_write_of(p) == old(
                    self,
                ).last_write_of(p),
            forall|p: int|
                0 <= p < old(self).pages() ==> #[trigger] final(self).positions_of(p) == old(
                    self,
                ).positions_of(p),
            forall|p: int|
                0 <= p < old(self).pages() && !old(self).owner(p).waits_until(record as nat)
                    ==> #[trigger] final(self).owner(p) == old(self).owner(p),
            forall|p: int|
                0 <= p < old(self).pages() && old(self).owner(p).waits_until(record as nat)
                    ==> #[trigger] final(self).owner(p) is Free,
    {
        let ghost was = *self;
        self.finished_invocation = record;
        proof {
            reveal(PagePool::right);
            assert forall|p: int| 0 <= p < self.pages() implies #[trigger] self.stands(p) by {
                assert(was.stands(p));
            }
            assert forall|p: int| 0 <= p < self.pages() implies #[trigger] self.rows_right(p) by {
                assert(was.rows_right(p));
            }
            assert forall|i: int| 0 <= i < self.free@.len() implies #[trigger] self.free_ok(i) by {
                assert(was.free_ok(i));
            }
            assert forall|i: int| 0 <= i < self.going@.len() implies #[trigger] self.going_ok(
                i,
            ) by {
                assert(was.going_ok(i));
            }
        }
        while self.going.len() > 0 && self.going[0].1 <= record
            invariant
                self.right(),
                self.pages() == was.pages() && self.reserved_pages() == was.reserved_pages()
                    && self.last_launched_invocation() == was.last_launched_invocation()
                    && self.last_finished_invocation() == record,
                self.free_page_count() + self.pending_release_count() == was.free_page_count()
                    + was.pending_release_count(),
                self.used@ == was.used@ && self.last_write@ == was.last_write@ && self.runs@
                    == was.runs@ && self.made@ == was.made@,
                forall|p: int|
                    0 <= p < was.pages() ==> #[trigger] self.owner_same_or_freed(
                        was,
                        record as nat,
                        p,
                    ),
            decreases self.going@.len(),
        {
            let ghost before = *self;
            self.one_back();
            proof {
                reveal(PagePool::right);
                assert(before.going_ok(0));
                assert forall|p: int|
                    0 <= p < was.pages() implies #[trigger] self.owner_same_or_freed(
                    was,
                    record as nat,
                    p,
                ) by {
                    assert(before.owner_same_or_freed(was, record as nat, p));
                }
            }
        }
        proof {
            reveal(PagePool::right);
            assert forall|p: int|
                0 <= p < was.pages() && was.owner(p).waits_until(
                    record as nat,
                ) implies #[trigger] self.owner(p) is Free by {
                assert(self.stands(p));
                assert(self.owner_same_or_freed(was, record as nat, p));
                if self.owner(p) is Going {
                    let i = self.owner@[p]->Going_release_index - self.released_so_far@;
                    assert(self.going@[0].1 > record);
                    assert(self.going@[0].1 <= self.going@[i].1);
                }
            }
            assert forall|p: int|
                0 <= p < was.pages() && !was.owner(p).waits_until(
                    record as nat,
                ) implies #[trigger] self.owner(p) == was.owner(p) by {
                assert(self.owner_same_or_freed(was, record as nat, p));
            }
        }
    }

    /// The records up to `record` are over. Those that this store was not told of
    /// ([`PagePool::launch`]) change nothing.
    pub fn over_to(&mut self, record: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).pages() == old(self).pages()
                && final(self).reserved_pages() == old(self).reserved_pages()
                && final(self).last_launched_invocation() == old(self).last_launched_invocation()
                && final(self).last_finished_invocation() >= old(self).last_finished_invocation(),
            forall|p: int|
                0 <= p < old(self).pages() && !old(self).owner(p).waits_until(record as nat)
                    ==> #[trigger] final(self).owner(p) == old(self).owner(p),
    {
        proof {
            reveal(PagePool::right);
        }
        let upto = if record < self.launched_invocation {
            record
        } else {
            self.launched_invocation
        };
        if upto > self.finished_invocation {
            self.done_with(upto);
        }
    }

    /// Page `p` is as in `was`, or it waited for a record up to `record` and is free.
    spec fn owner_same_or_freed(self, was: PagePool, record: nat, p: int) -> bool {
        self.owner(p) == was.owner(p) || (self.owner(p) is Free && was.owner(p).waits_until(record))
    }

    /// Frees the first page of those let go, whose last record is over.
    fn one_back(&mut self)
        requires
            old(self).right(),
            old(self).going@.len() > 0,
            old(self).going@[0].1 <= old(self).finished_invocation,
        ensures
            final(self).right(),
            final(self).pages() == old(self).pages() && final(self).reserved_pages() == old(
                self,
            ).reserved_pages() && final(self).last_launched_invocation() == old(
                self,
            ).last_launched_invocation() && final(self).last_finished_invocation() == old(
                self,
            ).last_finished_invocation(),
            final(self).free@.len() == old(self).free@.len() + 1 && final(self).going@.len() == old(
                self,
            ).going@.len() - 1,
            final(self).used@ == old(self).used@ && final(self).last_write@ == old(self).last_write@
                && final(self).runs@ == old(self).runs@ && final(self).made@ == old(self).made@,
            final(self).owner(old(self).going@[0].0 as int) is Free,
            forall|p: int|
                0 <= p < old(self).pages() && p != old(self).going@[0].0
                    ==> #[trigger] final(self).owner(p) == old(self).owner(p),
            old(self).going@[0].0 < old(self).pages() && old(self).owner(
                old(self).going@[0].0 as int,
            ) is Going,
    {
        let ghost was = *self;
        let Some((p, _)) = self.going.pop_front() else { return };
        self.free.push(p);
        proof {
            reveal(PagePool::right);
            assert(was.going_ok(0));
            assert(was.stands(p as int));
            self.released_so_far@ = was.released_so_far@ + 1;
            self.owner@ = was.owner@.update(
                p as int,
                PageOwner::Free { free_index: was.free@.len() as int },
            );
            assert forall|q: int| 0 <= q < self.pages() implies #[trigger] self.stands(q) by {
                assert(was.stands(q));
            }
            assert forall|q: int| 0 <= q < self.pages() implies #[trigger] self.rows_right(q) by {
                assert(was.rows_right(q));
            }
            assert forall|i: int| 0 <= i < self.free@.len() implies #[trigger] self.free_ok(i) by {
                if i < was.free@.len() {
                    assert(was.free_ok(i));
                }
            }
            assert forall|i: int| 0 <= i < self.going@.len() implies #[trigger] self.going_ok(
                i,
            ) by {
                assert(was.going_ok(i + 1));
            }
        }
    }

    /// Page `p`, which somebody held, was added at the end of the free pages or of those let go:
    /// every page is where its owner says again.
    proof fn lemma_one_more(self, new: PagePool, p: int)
        requires
            self.right() && self.owner@[p].has_holder(),
            0 <= p < self.pages(),
            new.owner@ == self.owner@.update(p, new.owner@[p]),
            new.used@ == self.used@ && new.last_write@ == self.last_write@ && new.since@
                == self.since@ && new.released_so_far@ == self.released_so_far@ && new.holds@
                == self.holds@ && new.cached@ == self.cached@.update(p, new.cached@[p]),
            new.launched_invocation == self.launched_invocation && new.finished_invocation
                == self.finished_invocation && new.reserved_pages@ == self.reserved_pages@
                && new.runs@ == self.runs@ && new.made@ == self.made@,
            new.stands(p),
            new.free@ == self.free@.push(p as u32) && new.going@ == self.going@ && new.owner@[p]
                == (PageOwner::Free { free_index: self.free@.len() as int }) || {
                &&& new.free@ == self.free@ && new.going@ == self.going@.push(
                    (p as u32, self.launched_invocation),
                )
                &&& new.owner@[p] == (PageOwner::Going {
                    release_index: self.released_so_far@ + self.going@.len(),
                    last_user_invocation: self.launched_invocation as nat,
                })
                &&& forall|i: int|
                    0 <= i < self.going@.len() ==> (#[trigger] self.going@[i]).1
                        <= self.launched_invocation
            },
        ensures
            new.right(),
            new.unchanged_except(self, p),
    {
        reveal(PagePool::unchanged_except);
        reveal(PagePool::right);
        assert forall|q: int| 0 <= q < new.pages() implies #[trigger] new.stands(q) by {
            assert(self.stands(q));
        }
        assert forall|q: int| 0 <= q < new.pages() implies #[trigger] new.rows_right(q) by {
            assert(self.rows_right(q));
        }
        assert forall|i: int| 0 <= i < new.free@.len() implies #[trigger] new.free_ok(i) by {
            if i < self.free@.len() {
                assert(self.free_ok(i));
            }
        }
        assert forall|i: int| 0 <= i < new.going@.len() implies #[trigger] new.going_ok(i) by {
            if i < self.going@.len() {
                assert(self.going_ok(i));
            }
        }
    }

    /// Page `p` was held and is held by others after the change, and the lists are unchanged: the
    /// invariant stays.
    proof fn lemma_same_lists(self, new: PagePool, p: int)
        requires
            self.inv(),
            0 <= p < self.pages(),
            self.owner@[p] is SoleWriter || self.owner@[p] is SharedPage,
            new.owner@[p] is SoleWriter || new.owner@[p] is SharedPage,
            new.owner@ == self.owner@.update(p, new.owner@[p]),
            new.free@ == self.free@ && new.going@ == self.going@ && new.used@ == self.used@
                && new.last_write@ == self.last_write@ && new.released_so_far@
                == self.released_so_far@,
            new.launched_invocation == self.launched_invocation && new.finished_invocation
                == self.finished_invocation && new.reserved_pages@ == self.reserved_pages@
                && new.runs@ == self.runs@ && new.made@ == self.made@,
            new.holds@ == self.holds@.update(p, new.holds@[p]) && new.cached@
                == self.cached@.update(p, new.cached@[p]) && new.since@ == self.since@.update(
                p,
                new.since@[p],
            ),
            new.stands(p),
        ensures
            new.inv(),
            new.unchanged_except(self, p),
    {
        reveal(PagePool::unchanged_except);
        reveal(PagePool::right);
        assert forall|q: int| 0 <= q < new.pages() implies #[trigger] new.stands(q) by {
            assert(self.stands(q));
        }
        assert forall|q: int| 0 <= q < new.pages() implies #[trigger] new.rows_right(q) by {
            assert(self.rows_right(q));
        }
        assert forall|i: int| 0 <= i < new.free@.len() implies #[trigger] new.free_ok(i) by {
            assert(self.free_ok(i));
        }
        assert forall|i: int| 0 <= i < new.going@.len() implies #[trigger] new.going_ok(i) by {
            assert(self.going_ok(i));
        }
    }
}

} // verus!
