//! **The cached positions that a request's passes made, and the first one that a pass may read**
//! ([`Stores::first_row`], [`Stores::pass_went`]). A proposing network keeps cached positions of
//! its own in the pages of the requests. A page may hold positions of others there: if it was given
//! out anew, if a copy brought it back, or if a pass was left out. So each pass is told a first
//! position for each batched request: every position that it finds from there on was made by a pass
//! since the request has the page.
//!
//! Each step checks only the pages that the text filled since the last pass, not all that it has
//! (`PagesLooked`). There is only one way in which a pass takes positions out of a page that
//! another request could notice, and then the others check again.
mod of_store;

#[cfg(verus_keep_ghost)]
use super::{holder_ids_distinct, stays_cached};
#[cfg(verus_keep_ghost)]
use super::RequestSlotHolder;
use super::{RequestSlotStore, Stores};
#[cfg(verus_keep_ghost)]
use crate::held::{
    holds_no_pages, holds_pages, moves_on, names, pass_positions_stay, holder_unaffected,
};
#[cfg(verus_keep_ghost)]
use crate::pass_positions::{PassPositionRun, PassedPositions, run_not_shrunk, none_noted};
#[cfg(verus_keep_ghost)]
use crate::pool::{PagePool, cache_holder};
#[cfg(verus_keep_ghost)]
use coral_collections::row_major::lemma_row_inside;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_div_pos_is_pos, lemma_fundamental_div_mod};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
};
use vstd::prelude::*;

verus! {

/// Stands for a batched request whose request slot was given back since the record was launched.
pub const NO_SLOT: usize = usize::MAX;

/// Place `x` of a text as an offset into the page that begins at place `begins`: 0 if it is before
/// the page, the page's end if it is after it.
// verus-lint: allow(no-new-open-spec): one difference with two bounds
pub open spec fn within(x: int, begins: int, cells: int) -> int {
    if x <= begins {
        0
    } else if x - begins >= cells {
        cells
    } else {
        x - begins
    }
}

/// `within`, computed.
fn compute_position_in_page(x: usize, begins: usize, cells: usize) -> (r: u32)
    requires
        cells <= u32::MAX,
    ensures
        r == within(x as int, begins as int, cells as int),
{
    if x <= begins {
        0
    } else if x - begins >= cells {
        cells as u32
    } else {
        (x - begins) as u32
    }
}

/// Which passes are named in a page that begins at place `begins` of the text, after pass `record`.
/// That pass made the positions `at.0` to `at.1` of the text and may have overwritten those up to
/// `at.2`. A position of the page names what it named in `rows`, or this pass, and then this pass
/// made it. No position that this pass may have written names an older one.
proof fn lemma_page_by(
    positions: PassedPositions,
    at: (int, int, int),
    begins: int,
    cells: int,
    record: nat,
)
    requires
        0 < cells <= u32::MAX && at.0 <= at.1 <= at.2,
    ensures
        ({
            let (a, b, c) = (
                within(at.0, begins, cells),
                within(at.1, begins, cells),
                within(at.2, begins, cells),
            );
            let now = if a < c {
                positions.after(a as u32, b as u32, c as u32, record)
            } else {
                positions
            };
            &&& forall|i: int| #[trigger]
                now.made_by_pass.contains_key(i) ==> positions.made_by_pass.contains_key(i)
                    && positions.made_by_pass[i] == now.made_by_pass[i] || now.made_by_pass[i]
                    == record && 0 <= i < cells && at.0 <= begins + i < at.1
            &&& forall|i: int|
                0 <= i < cells && at.0 <= begins + i < at.2
                    && #[trigger] now.made_by_pass.contains_key(i) ==> now.made_by_pass[i] == record
        }),
{
}

/// If the owners are the same, a holder's list is as right as before, whatever is known of the
/// pages' cached positions.
proof fn lemma_same_whose(a: PagePool, b: PagePool, holder: int, list: Seq<u32>, open: int)
    requires
        b.pages() == a.pages() && forall|p: int| #[trigger] b.owner(p) == a.owner(p),
    ensures
        holds_pages(a, holder, list, open) ==> holds_pages(b, holder, list, open),
        holds_no_pages(a, holder) ==> holds_no_pages(b, holder),
{
    reveal(holds_pages);
    reveal(holds_no_pages);
    if holds_pages(a, holder, list, open) {
        assert forall|p: int|
            0 <= p < b.pages() && #[trigger] b.owner(p).holders().contains(holder) implies names(
            list,
            p,
        ) by {
            assert(a.owner(p).holders().contains(holder));
        }
    }
}

/// What is known of page `k` of the text of request slot `q` after pass `record`, which made the
/// cached positions `at.0` to `at.1` of the text and may have overwritten those up to `at.2`.
/// Without `done`: what was known before that pass.
// verus-lint: allow(no-new-open-spec): what a pass changes in one page
pub open spec fn pass_positions_then(
    was: RequestSlotStore,
    q: int,
    at: (int, int, int),
    cells: int,
    record: nat,
    k: int,
    done: bool,
) -> PassedPositions {
    let (positions, a, b, c) = (
        was.pool().positions_of(was.list(q)[k - was.first(q)] as int),
        within(at.0, k * cells, cells),
        within(at.1, k * cells, cells),
        within(at.2, k * cells, cells),
    );
    if done && a < c {
        positions.after(a as u32, b as u32, c as u32, record)
    } else {
        positions
    }
}

/// A pass changes nothing in a page before the one where it begins, or after the one where it ends.
proof fn lemma_not_of_pass(
    was: RequestSlotStore,
    q: int,
    at: (int, int, int),
    cells: int,
    record: nat,
    k: int,
)
    requires
        0 < cells && 0 <= at.0 < at.2 && (k < at.0 / cells || k > (at.2 - 1) / cells),
    ensures
        pass_positions_then(was, q, at, cells, record, k, true) == pass_positions_then(
            was,
            q,
            at,
            cells,
            record,
            k,
            false,
        ),
{
    let (from, last) = (at.0 / cells, (at.2 - 1) / cells);
    lemma_fundamental_div_mod(at.0, cells);
    lemma_mul_is_commutative(cells, at.0 / cells);
    lemma_div_pos_is_pos(at.0, cells);
    lemma_fundamental_div_mod(at.2 - 1, cells);
    lemma_mul_is_commutative(cells, (at.2 - 1) / (cells));
    lemma_div_pos_is_pos(at.2 - 1, cells);
    if k < from {
        lemma_mul_inequality(k + 1, from, cells);
        lemma_mul_is_distributive_add_other_way(cells, k, 1);
    } else {
        if k < last {
            lemma_row_inside(k, last, cells);
        } else if k > last {
            lemma_row_inside(last, k, cells);
        }
    }
}

impl RequestSlotStore {
    /// Cached position `i` of page `k` of the text of request slot `q` counts: a pass made it since
    /// the request has the page.
    // verus-lint: allow(no-new-open-spec): one row of one page of the list
    pub open spec fn has_made(self, q: int, k: int, i: int) -> bool {
        0 <= k - self.first(q) < self.list(q).len() && self.pool().positions_of(
            self.list(q)[k - self.first(q)] as int,
        ).run.has(i)
    }

    /// **Each cached position of the text of request slot `q` from `from` up to `to` counts**, with
    /// `cells` positions a page: position `k * cells + i` of the text is position `i` of page `k`.
    #[verifier::opaque]
    pub open spec fn positions_readable_between(
        self,
        q: int,
        cells: int,
        from: int,
        to: int,
    ) -> bool {
        forall|k: int, i: int|
            0 <= k && 0 <= i < cells && from <= k * cells + i < to ==> #[trigger] self.has_made(
                q,
                k,
                i,
            )
    }

    /// **What others do keeps the checked extent right**, for each request slot but `but`: a page
    /// that somebody holds loses no position that counted.
    pub(super) proof fn lemma_reaches(
        self,
        was: RequestSlotStore,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        e: int,
        but: int,
    )
        requires
            was.right(request_slot_holders, e) && self.lists@.len() == was.lists@.len()
                && self.released_front_pages@.len() == was.released_front_pages@.len()
                && holder_ids_distinct(request_slot_holders),
            forall|x: int|
                0 <= x < request_slot_holders.len() && x != but ==> #[trigger] self.lists@[x]
                    == was.lists@[x],
            forall|x: int|
                0 <= x < request_slot_holders.len() && x != but
                    ==> #[trigger] self.released_front_pages@[x] == was.released_front_pages@[x],
            forall|x: int|
                0 <= x < request_slot_holders.len() && x != but && request_slot_holders[x] is Some
                    ==> holder_unaffected(
                    was.pages,
                    self.pages,
                    (#[trigger] request_slot_holders[x])->0.holder_id,
                ),
        ensures
            forall|x: int|
                0 <= x < request_slot_holders.len() && x != but ==> #[trigger] self.reach_right(x),
    {
        reveal(RequestSlotStore::right);
        assert forall|x: int|
            0 <= x < request_slot_holders.len() && x != but implies #[trigger] self.reach_right(
            x,
        ) by {
            assert(was.reach_right(x) && was.request_slot_pages_ok(request_slot_holders, e, x));
            assert(self.lists@[x] == was.lists@[x] && self.released_front_pages@[x]
                == was.released_front_pages@[x]);
            if let Some(s) = request_slot_holders[x] {
                assert(holder_unaffected(was.pages, self.pages, s.holder_id));
                reveal(holder_unaffected);
                reveal(holder_ids_distinct);
                was.lemma_reach_on(self, x, s, e);
            } else {
                was.lemma_reach_list(self, x);
            }
        }
    }

    /// The same if only the holder of request slot `q` did something.
    pub(super) proof fn lemma_reaches_beside(
        self,
        was: RequestSlotStore,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        e: int,
        q: int,
    )
        requires
            was.right(request_slot_holders, e) && self.lists@.len() == was.lists@.len()
                && self.released_front_pages@.len() == was.released_front_pages@.len()
                && holder_ids_distinct(request_slot_holders),
            0 <= q < request_slot_holders.len() && request_slot_holders[q] is Some,
            forall|x: int|
                0 <= x < request_slot_holders.len() && x != q ==> #[trigger] self.lists@[x]
                    == was.lists@[x],
            forall|x: int|
                0 <= x < request_slot_holders.len() && x != q
                    ==> #[trigger] self.released_front_pages@[x] == was.released_front_pages@[x],
            forall|h: int|
                h != request_slot_holders[q]->0.holder_id && h >= 0
                    ==> #[trigger] holder_unaffected(was.pages, self.pages, h),
        ensures
            forall|x: int|
                0 <= x < request_slot_holders.len() && x != q ==> #[trigger] self.reach_right(x),
    {
        assert forall|x: int|
            0 <= x < request_slot_holders.len() && x != q
                && request_slot_holders[x] is Some implies holder_unaffected(
            was.pages,
            self.pages,
            (#[trigger] request_slot_holders[x])->0.holder_id,
        ) by {
            reveal(holder_ids_distinct);
            assert(request_slot_holders[x]->0.holder_id != request_slot_holders[q]->0.holder_id);
        }
        self.lemma_reaches(was, request_slot_holders, e, q);
    }

    /// The same for one request slot, whose list may have grown.
    pub(super) proof fn lemma_reach_on(
        self,
        now: RequestSlotStore,
        q: int,
        s: RequestSlotHolder,
        e: int,
    )
        requires
            holds_pages(self.pages, s.holder_id, self.list(q), s.first_open_pages[e]) && forall|
                p: int,
            |
                0 <= p < self.pages.pages() && self.pages.owner(p).holders().contains(s.holder_id)
                    ==> run_not_shrunk(
                    self.pages.positions_of(p),
                    #[trigger] now.pages.positions_of(p),
                ),
            self.list(q).is_prefix_of(now.list(q)) && now.first(q) == self.first(q)
                && now.lists@[q].reach == self.lists@[q].reach,
        ensures
            self.reach_right(q) ==> now.reach_right(q),
    {
        reveal(holds_pages);
        assert forall|j: int| 0 <= j < self.list(q).len() implies now.list(q)[j] == self.list(q)[j]
            && run_not_shrunk(
            self.pages.positions_of(#[trigger] self.list(q)[j] as int),
            now.pages.positions_of(self.list(q)[j] as int),
        ) by {
            assert(self.pages.owner(self.list(q)[j] as int).holders().contains(s.holder_id));
        }
        self.lemma_reach_list(now, q);
    }

    /// The same, from the pages of the list alone.
    pub(super) proof fn lemma_reach_list(self, now: RequestSlotStore, q: int)
        requires
            self.list(q).len() <= now.list(q).len() && now.first(q) == self.first(q)
                && now.lists@[q].reach == self.lists@[q].reach,
            forall|j: int|
                0 <= j < self.list(q).len() ==> now.list(q)[j] == self.list(q)[j] && run_not_shrunk(
                    self.pages.positions_of(#[trigger] self.list(q)[j] as int),
                    now.pages.positions_of(self.list(q)[j] as int),
                ),
        ensures
            self.reach_right(q) ==> now.reach_right(q),
    {
        reveal(RequestSlotStore::positions_readable_between);
        let r = self.lists@[q].reach;
        if self.reach_right(q) && r.cells > 0 {
            assert forall|k: int, i: int|
                0 <= k && 0 <= i < r.cells && r.first <= k * (r.cells as int) + i < r.page_end
                    * r.cells implies #[trigger] now.has_made(q, k, i) by {
                assert(self.has_made(q, k, i));
                let p = self.list(q)[k - self.first(q)];
                assert(self.pages.positions_of(p as int).run.has(i));
            }
        }
    }

    /// **What a pass left in this store**: in each page of the text of request slot `q`, pass
    /// `record` made the positions `at.0` to `at.1` of the text that fall into it, and may have
    /// overwritten those up to `at.2`. Every other page is unchanged.
    // verus-lint: allow(no-new-open-spec): what a pass changes, page by page
    #[verifier::opaque]
    pub open spec fn passed_in(
        self,
        was: RequestSlotStore,
        q: int,
        at: (int, int, int),
        cells: int,
        record: nat,
    ) -> bool {
        &&& forall|k: int|
            #![trigger was.list(q)[k - was.first(q)]]
            0 <= k - was.first(q) < was.list(q).len() ==> self.pool().positions_of(
                was.list(q)[k - was.first(q)] as int,
            ) == pass_positions_then(was, q, at, cells, record, k, true)
        &&& forall|p: int|
            0 <= p < was.pool().pages() && !names(was.list(q), p)
                ==> #[trigger] self.pool().positions_of(p) == was.pool().positions_of(p)
    }

    /// Position `i` of page `p` is one of the places `at.0` to `at.1` of the text of request slot
    /// `q`.
    // verus-lint: allow(no-new-open-spec): one row of a page by its place in the text
    #[verifier::opaque]
    pub open spec fn of_text(self, q: int, at: (int, int), cells: int, p: int, i: int) -> bool {
        0 <= i < cells && exists|k: int|
            0 <= k - self.first(q) < self.list(q).len() && #[trigger] self.list(q)[k - self.first(
                q,
            )] == p && at.0 <= k * cells + i < at.1
    }

    /// Nothing changed except what is known of the pages' cached positions, and how far the lists
    /// were checked.
    // verus-lint: allow(no-new-open-spec): what a pass leaves alone
    #[verifier::opaque]
    pub open spec fn same_but_pass_positions(self, was: RequestSlotStore) -> bool {
        let (a, b) = (was.pool(), self.pool());
        &&& self.firsts() == was.firsts() && forall|x: int|
            0 <= x < was.firsts().len() ==> #[trigger] self.list(x) == was.list(x)
        &&& b.pages() == a.pages() && b.reserved_pages() == a.reserved_pages()
            && b.last_launched_invocation() == a.last_launched_invocation()
            && b.last_finished_invocation() == a.last_finished_invocation() && b.free_page_count()
            == a.free_page_count() && b.pending_release_count() == a.pending_release_count()
        &&& forall|p: int| #[trigger] b.owner(p) == a.owner(p)
        &&& forall|p: int| #[trigger] b.used(p) == a.used(p)
        &&& forall|p: int| #[trigger] b.last_write_of(p) == a.last_write_of(p)
    }

    /// `passed_in` so far, for the pages of the text before page `page`. `of`: the number of
    /// positions in a page, and the pass.
    #[verifier::opaque]
    spec fn passed_to(
        self,
        was: RequestSlotStore,
        q: int,
        at: (int, int, int),
        of: (int, nat),
        page: int,
    ) -> bool {
        &&& forall|k: int|
            #![trigger was.list(q)[k - was.first(q)]]
            0 <= k - was.first(q) < was.list(q).len() ==> self.pool().positions_of(
                was.list(q)[k - was.first(q)] as int,
            ) == pass_positions_then(was, q, at, of.0, of.1, k, at.0 / of.0 <= k < page)
        &&& forall|p: int|
            0 <= p < was.pool().pages() && !names(was.list(q), p)
                ==> #[trigger] self.pool().positions_of(p) == was.pool().positions_of(p)
    }
}

impl Stores {
    /// The request slot of batched request `row` of the last record that had any, if its request
    /// still has the slot.
    pub closed spec fn slot_of(self, row: int) -> Option<int> {
        if 0 <= row < self.on_last@.len() && self.on_last@[row] < self.request_slot_holders@.len()
            && self.request_slot_holders@[self.on_last@[row] as int] is Some {
            Some(self.on_last@[row] as int)
        } else {
            None
        }
    }

    /// Somebody has that request slot.
    pub proof fn lemma_slot_of(self, row: int)
        ensures
            self.slot_of(row) matches Some(q) ==> 0 <= q < self.request_slot_holders().len()
                && self.request_slot_holders()[q] is Some,
    {
    }

    /// `slot_of`, computed. `forget_batched_request` replaced the entry of each request slot that
    /// was given back.
    fn find_slot_of_batch_index(&self, row: usize) -> (q: Option<usize>)
        requires
            self.inv(),
        ensures
            q is Some == self.slot_of(row as int) is Some && (q matches Some(q) ==> self.slot_of(
                row as int,
            ) == Some(q as int)),
    {
        if row < self.on_last.len() && self.on_last[row] != NO_SLOT {
            Some(self.on_last[row])
        } else {
            None
        }
    }

    /// Nothing changed except what is known of the pages' cached positions.
    // verus-lint: allow(no-new-open-spec): what a pass leaves alone
    #[verifier::opaque]
    pub open spec fn same_but_pass_positions(self, was: Stores) -> bool {
        &&& self.request_slot_holders() == was.request_slot_holders() && self.count() == was.count()
            && self.last_invocations() == was.last_invocations() && self.units() == was.units()
            && self.marks() == was.marks() && self.next() == was.next()
        &&& forall|row: int| #[trigger] self.slot_of(row) == was.slot_of(row)
        &&& forall|x: int|
            0 <= x < was.count() ==> (#[trigger] self.store(x)).same_but_pass_positions(
                was.store(x),
            )
    }

    /// `same_but_pass_positions` holds over two such changes, one after the other.
    pub proof fn lemma_rows_twice(a: Stores, b: Stores, c: Stores)
        requires
            b.same_but_pass_positions(a) && c.same_but_pass_positions(b),
        ensures
            c.same_but_pass_positions(a),
    {
        reveal(Stores::same_but_pass_positions);
        assert forall|x: int| 0 <= x < a.count() implies (#[trigger] c.store(
            x,
        )).same_but_pass_positions(a.store(x)) by {
            assert(b.store(x).same_but_pass_positions(a.store(x)) && c.store(
                x,
            ).same_but_pass_positions(b.store(x)));
            RequestSlotStore::lemma_rows_twice(a.store(x), b.store(x), c.store(x));
        }
        assert forall|row: int| #[trigger] c.slot_of(row) == a.slot_of(row) by {
            assert(b.slot_of(row) == a.slot_of(row));
        }
    }

    /// `same_but_pass_positions` holds if nothing changed.
    pub proof fn lemma_rows_itself(self)
        ensures
            self.same_but_pass_positions(self),
    {
        reveal(Stores::same_but_pass_positions);
        reveal(RequestSlotStore::same_but_pass_positions);
    }

    /// After such a change every request slot is as it was, and so is the prefix cache.
    pub proof fn lemma_same_but_rows(self, was: Stores)
        requires
            was.inv() && self.inv() && self.same_but_pass_positions(was),
        ensures
            self.slots_unchanged_except(was, -1) && stays_cached(was, self),
    {
        reveal(Stores::same_but_pass_positions);
        reveal(RequestSlotStore::same_but_pass_positions);
        reveal(Stores::slots_unchanged_except);
        reveal(moves_on);
        reveal(stays_cached);
        reveal(holder_unaffected);
        assert forall|x: int| 0 <= x < was.count() implies (#[trigger] self.store(
            x,
        )).same_but_pass_positions(was.store(x)) by {}
        assert forall|x: int, y: int|
            0 <= x < was.count() && 0 <= y
                < was.request_slot_holders().len() implies #[trigger] self.store(x).list(y)
            == was.store(x).list(y) && self.store(x).first(y) == was.store(x).first(y) by {
            reveal(RequestSlotStore::right);
            assert(was.store_right(was.request_slot_holders@, x));
            assert(self.store(x).same_but_pass_positions(was.store(x)));
            assert(self.store(x).firsts() == was.store(x).firsts());
        }
        assert forall|x: int| 0 <= x < was.count() implies holder_unaffected(
            was.store(x).pool(),
            (#[trigger] self.store(x)).pool(),
            cache_holder(),
        ) && moves_on(was.store(x).pool(), self.store(x).pool()) by {
            assert(self.store(x).same_but_pass_positions(was.store(x)));
        }
    }

    /// The stores are still right after such a change in store `e`.
    proof fn lemma_rows_moved(self, was: Stores, e: int)
        requires
            was.inv() && 0 <= e < was.count() && self == (Stores { stores: self.stores, ..was })
                && self.stores@.len() == was.stores@.len(),
            forall|x: int|
                0 <= x < was.count() && x != e ==> #[trigger] self.stores@[x] == was.stores@[x],
            self.stores@[e].right(was.request_slot_holders@, e)
                && self.stores@[e].same_but_pass_positions(was.stores@[e]),
        ensures
            self.inv() && self.same_but_pass_positions(was),
    {
        reveal(Stores::same_but_pass_positions);
        reveal(RequestSlotStore::same_but_pass_positions);
        assert forall|x: int| 0 <= x < self.stores@.len() implies #[trigger] self.store_right(
            self.request_slot_holders@,
            x,
        ) by {
            assert(was.store_right(was.request_slot_holders@, x));
        }
        assert forall|i: int| 0 <= i < self.marks@.len() implies self.mark_right(
            #[trigger] self.marks@[i],
        ) by {
            let m = was.marks@[i];
            assert(was.mark_right(m));
            assert forall|x: int| 0 <= x < self.stores@.len() implies #[trigger] self.may_wait(
                m,
                x,
            ) by {
                assert(was.may_wait(m, x));
                reveal(RequestSlotStore::right);
                assert(was.store_right(was.request_slot_holders@, x));
                assert(self.store(x).list(m.request_slot as int) == was.store(x).list(
                    m.request_slot as int,
                ));
            }
        }
    }

    /// **Which pass made what lies at position `i` of page `p` of store `e`**, by its record's
    /// number as the pools count it: its first stage made it, since the page was given out or came
    /// back. `None`: no such pass is known.
    pub closed spec fn pass_that_made_position(self, e: int, p: int, i: int) -> Option<nat> {
        if self.store(e).pool().positions_of(p).made_by_pass.contains_key(i) {
            Some(self.store(e).pool().positions_of(p).made_by_pass[i])
        } else {
            None
        }
    }

    /// **Which pass made the cached position at place `j` of batched request `row` of the last
    /// record**, in the page that its request has there in store `e`, with `cells` positions a
    /// page. `None`: that position does not count, so no pass may read it.
    pub closed spec fn pass_that_made(self, e: int, row: int, cells: int, j: int) -> Option<nat> {
        match self.slot_of(row) {
            Some(q) if 0 < cells && 0 <= j && self.store(e).has_made(
                q,
                j / cells,
                j % cells,
            ) => self.pass_that_made_position(
                e,
                self.store(e).list(q)[j / cells - self.store(e).first(q)] as int,
                j % cells,
            ),
            _ => None,
        }
    }

    /// The page of such a position, which is a page of the store.
    pub proof fn lemma_row_made(self, e: int, row: int, cells: int, j: int) -> (p: int)
        requires
            self.inv() && 0 <= e < self.count(),
        ensures
            self.pass_that_made(e, row, cells, j) is Some ==> 0 <= p < self.store(e).pool().pages()
                && self.pass_that_made_position(e, p, j % cells) == self.pass_that_made(
                e,
                row,
                cells,
                j,
            ),
    {
        match self.slot_of(row) {
            Some(q) if self.pass_that_made(e, row, cells, j) is Some => {
                self.lemma_made(e, q, j / cells, j % cells);
                self.store(e).list(q)[j / cells - self.store(e).first(q)] as int
            },
            _ => 0,
        }
    }

    /// Only a store whose pages have cells has such positions.
    pub proof fn lemma_cells(self, e: int, row: int, cells: int, j: int)
        ensures
            self.pass_that_made(e, row, cells, j) is Some ==> 0 < cells,
    {
    }

    /// If the positions from `f` on count, each of them names its pass.
    pub proof fn lemma_all_made(self, e: int, row: int, cells: int, f: int, old: int)
        requires
            self.inv() && 0 <= e < self.count() && 0 <= f && 0 < cells && (self.slot_of(
                row,
            ) matches Some(q) && self.store(e).positions_readable_between(q, cells, f, old)),
        ensures
            forall|j: int|
                f <= j < old ==> #[trigger] self.pass_that_made(e, row, cells, j) is Some,
    {
        let q = self.slot_of(row)->0;
        reveal(RequestSlotStore::positions_readable_between);
        assert forall|j: int| f <= j < old implies #[trigger] self.pass_that_made(
            e,
            row,
            cells,
            j,
        ) is Some by {
            lemma_fundamental_div_mod(j, cells);
            lemma_mul_is_commutative(cells, j / cells);
            lemma_div_pos_is_pos(j, cells);
            assert(self.store(e).has_made(q, j / cells, j % cells));
            self.lemma_made(e, q, j / cells, j % cells);
        }
    }

    /// **No position names a pass.** This is so in new stores.
    #[verifier::opaque]
    pub open spec fn names_none(self) -> bool {
        forall|e: int, p: int, i: int|
            0 <= e < self.count() && 0 <= p < self.store(e).pool().pages()
                ==> #[trigger] self.pass_that_made_position(e, p, i) is None
    }

    /// This holds if nothing is known of any page.
    pub(super) proof fn lemma_names_none(self)
        requires
            forall|e: int, p: int|
                0 <= e < self.count() && 0 <= p < self.store(e).pool().pages()
                    ==> #[trigger] self.store(e).pool().positions_of(p) == none_noted(0),
        ensures
            self.names_none(),
    {
        reveal(Stores::names_none);
        assert forall|e: int, p: int, i: int|
            0 <= e < self.count() && 0 <= p < self.store(
                e,
            ).pool().pages() implies #[trigger] self.pass_that_made_position(e, p, i) is None by {
            assert(self.store(e).pool().positions_of(p) == none_noted(0));
        }
    }

    /// **No position names a pass that it did not name before**: each names the same one, or none.
    #[verifier::opaque]
    pub open spec fn names_stay(self, was: Stores) -> bool {
        forall|e: int, p: int, i: int|
            0 <= e < was.count() && 0 <= p < was.store(e).pool().pages() ==> (
            #[trigger] self.pass_that_made_position(e, p, i) is None
                || self.pass_that_made_position(e, p, i) == was.pass_that_made_position(e, p, i))
    }

    /// This holds if no position counts that did not count before.
    pub proof fn lemma_names_stay(self, was: Stores)
        requires
            forall|e: int|
                0 <= e < was.count() ==> pass_positions_stay(
                    was.store(e).pool(),
                    (#[trigger] self.store(e)).pool(),
                ),
        ensures
            self.names_stay(was),
    {
        reveal(Stores::names_stay);
        reveal(pass_positions_stay);
        assert forall|e: int, p: int, i: int|
            0 <= e < was.count() && 0 <= p < was.store(e).pool().pages() implies (
        #[trigger] self.pass_that_made_position(e, p, i) is None || self.pass_that_made_position(
            e,
            p,
            i,
        ) == was.pass_that_made_position(e, p, i)) by {
            assert(pass_positions_stay(was.store(e).pool(), self.store(e).pool()));
        }
    }

    /// `names_stay` holds over two such changes, in as many stores with as many pages.
    pub proof fn lemma_names_twice(a: Stores, b: Stores, c: Stores)
        requires
            b.names_stay(a) && c.names_stay(b) && b.count() == a.count() && forall|e: int|
                0 <= e < a.count() ==> (#[trigger] b.store(e)).pool().pages() == a.store(
                    e,
                ).pool().pages(),
        ensures
            c.names_stay(a),
    {
        reveal(Stores::names_stay);
        assert forall|e: int, p: int, i: int|
            0 <= e < a.count() && 0 <= p < a.store(e).pool().pages() implies (
        #[trigger] c.pass_that_made_position(e, p, i) is None || c.pass_that_made_position(e, p, i)
            == a.pass_that_made_position(e, p, i)) by {
            assert(b.pass_that_made_position(e, p, i) is None || b.pass_that_made_position(e, p, i)
                == a.pass_that_made_position(e, p, i));
        }
    }

    /// **A position that counts names its pass** (`PassedPositions::right`): position `i` of page
    /// `k` of the text of request slot `q`.
    pub proof fn lemma_made(self, e: int, q: int, k: int, i: int)
        requires
            self.inv() && 0 <= e < self.count() && 0 <= q < self.request_slot_holders().len()
                && self.store(e).has_made(q, k, i),
        ensures
            ({
                let p = self.store(e).list(q)[k - self.store(e).first(q)] as int;
                let positions = self.store(e).pool().positions_of(p);
                p < self.store(e).pool().pages() && positions.made_by_pass.contains_key(i)
                    && positions.made_by_pass[i] > positions.since
            }),
    {
        reveal(PassedPositions::right);
        assert(self.store_right(self.request_slot_holders@, e));
        self.stores@[e].lemma_list_in(self.request_slot_holders@, e, q);
        assert(self.store(e).list(q)[k - self.store(e).first(q)] < self.store(e).pool().pages());
        self.store(e).pool().lemma_rows(self.store(e).list(q)[k - self.store(e).first(q)] as int);
    }

    /// In store `e`, position `i` of page `p` is one of the places `at.0` to `at.1` of the text of
    /// batched request `row`. For a pass whose first stage made those places it is a position that
    /// the pass made.
    // verus-lint: allow(no-new-open-spec): one row that a pass made
    pub open spec fn is_made_for(
        self,
        e: int,
        row: int,
        at: (int, int),
        cells: int,
        p: int,
        i: int,
    ) -> bool {
        self.slot_of(row) matches Some(q) && self.store(e).of_text(q, at, cells, p, i)
    }

    /// **Which passes are named in store `e` after pass `record`**, which for batched request `row`
    /// made the positions `at.0` to `at.1` of the text and may have overwritten those up to `at.2`.
    /// A position names the pass that it named in `was`, or none, or this pass, and then this
    /// pass's first stage made it. No position that this pass may have written names an older one.
    // verus-lint: allow(no-new-open-spec): what a pass changes of the names, cell by cell
    #[verifier::opaque]
    pub open spec fn named_beside(
        self,
        was: Stores,
        e: int,
        row: int,
        at: (int, int, int),
        cells: int,
        record: nat,
    ) -> bool {
        &&& forall|p: int, i: int|
            0 <= p < was.store(e).pool().pages() ==> {
                ||| #[trigger] self.pass_that_made_position(e, p, i) is None
                    || self.pass_that_made_position(e, p, i) == was.pass_that_made_position(e, p, i)
                ||| self.pass_that_made_position(e, p, i) == Some(record) && was.is_made_for(
                    e,
                    row,
                    (at.0, at.1),
                    cells,
                    p,
                    i,
                )
            }
        &&& forall|p: int, i: int|
            0 <= p < was.store(e).pool().pages() && was.is_made_for(
                e,
                row,
                (at.0, at.2),
                cells,
                p,
                i,
            ) ==> #[trigger] self.pass_that_made_position(e, p, i) is None
                || self.pass_that_made_position(e, p, i) == Some(record)
    }

    /// This holds if the store was told of the pass (`passed_in`).
    proof fn lemma_names_own(
        self,
        was: Stores,
        e: int,
        row: int,
        at: (int, int, int),
        cells: int,
        record: nat,
    )
        requires
            was.inv() && 0 <= e < was.count() && 0 < cells <= u32::MAX && at.0 <= at.1 <= at.2 && (
            was.slot_of(row) matches Some(q) && self.store(e).passed_in(
                was.store(e),
                q,
                at,
                cells,
                record,
            )),
        ensures
            self.named_beside(was, e, row, at, cells, record),
    {
        reveal(Stores::named_beside);
        reveal(RequestSlotStore::of_text);
        reveal(RequestSlotStore::passed_in);
        let q = was.slot_of(row)->0;
        let (a, b) = (was.store(e), self.store(e));
        assert(was.store_right(was.request_slot_holders@, e));
        was.stores@[e].lemma_list_in(was.request_slot_holders@, e, q);
        assert forall|p: int, i: int| 0 <= p < a.pool().pages() implies {
            ||| #[trigger] self.pass_that_made_position(e, p, i) is None
                || self.pass_that_made_position(e, p, i) == was.pass_that_made_position(e, p, i)
            ||| self.pass_that_made_position(e, p, i) == Some(record) && was.is_made_for(
                e,
                row,
                (at.0, at.1),
                cells,
                p,
                i,
            )
        } by {
            b.lemma_page_named(a, q, at, (cells, record), p);
            if self.pass_that_made_position(e, p, i) is Some && self.pass_that_made_position(
                e,
                p,
                i,
            ) != was.pass_that_made_position(e, p, i) {
                assert(b.pool().positions_of(p).made_by_pass.contains_key(i));
                assert(a.of_text(q, (at.0, at.1), cells, p, i));
            }
        }
        assert forall|p: int, i: int|
            0 <= p < a.pool().pages() && was.is_made_for(
                e,
                row,
                (at.0, at.2),
                cells,
                p,
                i,
            ) implies #[trigger] self.pass_that_made_position(e, p, i) is None
            || self.pass_that_made_position(e, p, i) == Some(record) by {
            b.lemma_page_written(a, q, at, (cells, record), p);
            assert(a.of_text(q, (at.0, at.2), cells, p, i));
        }
    }

    /// Which passes a store names depends on that store alone.
    pub proof fn lemma_made_same(self, was: Stores, e: int, p: int, i: int)
        requires
            self.store(e) == was.store(e),
        ensures
            self.pass_that_made_position(e, p, i) == was.pass_that_made_position(e, p, i),
    {
    }

    /// Which positions a pass makes does not depend on what is known of the positions.
    pub proof fn lemma_makes_on(self, was: Stores, e: int, row: int, at: (int, int), cells: int)
        requires
            was.inv() && self.inv() && (self.same_but_pass_positions(was)
                || was.same_but_pass_positions(self)) && 0 <= e < was.count(),
        ensures
            forall|p: int, i: int| #[trigger]
                self.is_made_for(e, row, at, cells, p, i) ==> was.is_made_for(
                    e,
                    row,
                    at,
                    cells,
                    p,
                    i,
                ),
    {
        reveal(RequestSlotStore::of_text);
        reveal(Stores::same_but_pass_positions);
        reveal(RequestSlotStore::same_but_pass_positions);
        reveal(Stores::slots_unchanged_except);
        if self.same_but_pass_positions(was) {
            self.lemma_same_but_rows(was);
        } else {
            was.lemma_same_but_rows(self);
        }
        assert forall|p: int, i: int| #[trigger]
            self.is_made_for(e, row, at, cells, p, i) implies was.is_made_for(
            e,
            row,
            at,
            cells,
            p,
            i,
        ) by {
            let q = self.slot_of(row)->0;
            assert(self.store(e).list(q) == was.store(e).list(q) && self.store(e).first(q)
                == was.store(e).first(q));
            let k = choose|k: int|
                0 <= k - self.store(e).first(q) < self.store(e).list(q).len()
                    && #[trigger] self.store(e).list(q)[k - self.store(e).first(q)] == p && at.0
                    <= k * cells + i < at.1;
            assert(was.store(e).list(q)[k - was.store(e).first(q)] == p);
        }
    }

    /// **The first cached position that a pass may read for batched request `row` of the last
    /// record**, of the `old` ones that it finds there. In store `e`, whose pages have `cells`
    /// positions, every position from it on was made by the first stage of a pass since its page
    /// was given out or came back. If the result is `old`, none may be read. This is also the
    /// result if the request has given its slot back since.
    pub fn first_row(&self, e: usize, row: usize, old: u32, cells: usize) -> (f: u32)
        requires
            self.inv(),
        ensures
            f <= old,
            f < old ==> 0 < cells && e < self.count() && self.slot_of(row as int) is Some
                && self.store(e as int).positions_readable_between(
                self.slot_of(row as int)->0,
                cells as int,
                f as int,
                old as int,
            ),
    {
        if e >= self.stores.len() || cells == 0 || cells > u32::MAX as usize {
            return old;
        }
        match self.find_slot_of_batch_index(row) {
            Some(q) => {
                assert(self.store_right(self.request_slot_holders@, e as int));
                self.stores[e].first_row(
                    q,
                    old as usize,
                    cells,
                    Ghost(self.request_slot_holders@),
                    Ghost(e as int),
                ) as u32
            },
            None => old,
        }
    }

    /// **Pass `record` went**: for batched request `row` of the last record its first stage makes
    /// the positions `at.0` to `at.1` of the text, in store `e`, and its later stages may overwrite
    /// those up to `at.2` (`passed_in`).
    pub fn pass_went(
        &mut self,
        e: usize,
        row: usize,
        at: (u32, u32, u32),
        cells: usize,
        Ghost(record): Ghost<nat>,
    )
        requires
            old(self).inv() && at.0 <= at.1 <= at.2 && record > old(self).last_invocations().0,
        ensures
            final(self).inv() && final(self).same_but_pass_positions(*old(self)) && (forall|x: int|
                0 <= x < old(self).count() && x != e ==> #[trigger] final(self).store(x) == old(
                    self,
                ).store(x)),
            e < old(self).count() && 0 < cells <= u32::MAX && at.0 < at.2 && old(self).slot_of(
                row as int,
            ) is Some ==> final(self).store(e as int).passed_in(
                old(self).store(e as int),
                old(self).slot_of(row as int)->0,
                (at.0 as int, at.1 as int, at.2 as int),
                cells as int,
                record,
            ),
            e < old(self).count() ==> final(self).named_beside(
                *old(self),
                e as int,
                row as int,
                (at.0 as int, at.1 as int, at.2 as int),
                cells as int,
                record,
            ) || cells == 0 || cells > u32::MAX,
            // In a store without cells nothing is recorded.
            e >= old(self).count() || cells == 0 || cells > u32::MAX ==> *final(self) == *old(self),
    {
        proof {
            reveal(Stores::same_but_pass_positions);
            reveal(RequestSlotStore::same_but_pass_positions);
            reveal(RequestSlotStore::of_text);
            reveal(Stores::named_beside);
        }
        let ghost was = *self;
        proof {
            // A pass makes no position for a batched request whose request is gone, or for which it
            // has none to write.
            assert(was.slot_of(row as int) is None || at.0 >= at.2 ==> forall|
                c: int,
                p: int,
                i: int,
                to: int,
            |
                to <= at.2 ==> !#[trigger] was.is_made_for(
                    e as int,
                    row as int,
                    (at.0 as int, to),
                    c,
                    p,
                    i,
                ));
        }
        if e >= self.stores.len() || cells == 0 || cells > u32::MAX as usize || at.0 >= at.2 {
            return;
        }
        if let Some(q) = self.find_slot_of_batch_index(row) {
            assert(was.store_right(was.request_slot_holders@, e as int));
            self.stores[e].pass_went(
                q,
                (at.0 as usize, at.1 as usize, at.2 as usize),
                cells,
                Ghost(record),
                Ghost(was.request_slot_holders@),
                Ghost(e as int),
            );
            proof {
                self.lemma_rows_moved(was, e as int);
                self.lemma_names_own(
                    was,
                    e as int,
                    row as int,
                    (at.0 as int, at.1 as int, at.2 as int),
                    cells as int,
                    record,
                );
            }
        }
    }

    /// A copy brings back the pages `from` up to `to` of the text of request slot `q`, in store
    /// `e`: no position in them counts.
    pub fn note_pages_restored(&mut self, e: usize, q: usize, from: usize, to: usize)
        requires
            old(self).inv() && e < old(self).count() && q < old(self).request_slot_holders().len()
                && old(self).request_slot_holders()[q as int] is Some,
        ensures
            final(self).inv() && final(self).same_but_pass_positions(*old(self)) && (forall|x: int|
                0 <= x < old(self).count() && x != e ==> #[trigger] final(self).store(x) == old(
                    self,
                ).store(x)),
            forall|p: int|
                0 <= p < old(self).store(e as int).pool().pages() ==> (#[trigger] final(self).store(
                    e as int,
                ).pool().positions_of(p) == old(self).store(e as int).pool().positions_of(p)
                    || final(self).store(e as int).pool().positions_of(p) == none_noted(
                    final(self).store(e as int).pool().positions_of(p).since,
                )),
            forall|k: int|
                from <= k < to && 0 <= k - old(self).store(e as int).first(q as int) < old(
                    self,
                ).store(e as int).list(q as int).len() ==> final(self).store(
                    e as int,
                ).pool().positions_of(
                    (#[trigger] old(self).store(e as int).list(q as int)[k - old(self).store(
                        e as int,
                    ).first(q as int)]) as int,
                ).run == (PassPositionRun { lo: 0, hi: 0 }),
    {
        let ghost was = *self;
        assert(was.store_right(was.request_slot_holders@, e as int));
        self.stores[e].come_back(q, from, to, Ghost(was.request_slot_holders@), Ghost(e as int));
        proof {
            self.lemma_rows_moved(was, e as int);
        }
    }

    /// Records that the batched requests of the record that is launched are at the request slots
    /// `rows`.
    pub(super) fn rows_of(&mut self, rows: &[usize])
        requires
            forall|i: int|
                0 <= i < rows@.len() ==> #[trigger] rows@[i] < old(
                    self,
                ).request_slot_holders().len() && old(
                    self,
                ).request_slot_holders()[rows@[i] as int] is Some,
            old(self).request_slot_holders().len() <= usize::MAX,
        ensures
            *final(self) == (Stores { on_last: final(self).on_last, ..*old(self) })
                && final(self).on_last@ == rows@,
            final(self).last_invocation_slots_ok() && forall|i: int|
                0 <= i < rows@.len() ==> #[trigger] final(self).slot_of(i) == Some(rows@[i] as int),
    {
        self.on_last.clear();
        let mut i: usize = 0;
        while i < rows.len()
            invariant
                i <= rows@.len() && *self == (Stores { on_last: self.on_last, ..*old(self) })
                    && self.on_last@ =~= rows@.take(i as int),
            decreases rows@.len() - i,
        {
            self.on_last.push(rows[i]);
            i += 1;
        }
        assert(self.on_last@ =~= rows@);
        assert forall|x: int| 0 <= x < self.on_last@.len() implies #[trigger] self.on_last@[x]
            < self.request_slot_holders@.len()
            && self.request_slot_holders@[self.on_last@[x] as int] is Some by {
            assert(self.on_last@[x] == rows@[x]);
        }
    }

    /// The same, for batched requests that come with their last steps.
    pub(super) fn note_batch_slots_of_pairs(&mut self, rows: &[(usize, u64)])
        requires
            forall|i: int|
                0 <= i < rows@.len() ==> (#[trigger] rows@[i]).0 < old(
                    self,
                ).request_slot_holders().len() && old(
                    self,
                ).request_slot_holders()[rows@[i].0 as int] is Some,
            old(self).request_slot_holders().len() <= usize::MAX,
        ensures
            *final(self) == (Stores { on_last: final(self).on_last, ..*old(self) })
                && final(self).on_last@.len() == rows@.len(),
            final(self).last_invocation_slots_ok() && forall|i: int|
                0 <= i < rows@.len() ==> #[trigger] final(self).slot_of(i) == Some(
                    rows@[i].0 as int,
                ),
    {
        self.on_last.clear();
        let mut i: usize = 0;
        while i < rows.len()
            invariant
                i <= rows@.len() && *self == (Stores { on_last: self.on_last, ..*old(self) })
                    && self.on_last@.len() == i,
                forall|x: int| 0 <= x < i ==> self.on_last@[x] == (#[trigger] rows@[x]).0,
            decreases rows@.len() - i,
        {
            self.on_last.push(rows[i].0);
            i += 1;
        }
        assert forall|x: int| 0 <= x < self.on_last@.len() implies #[trigger] self.on_last@[x]
            < self.request_slot_holders@.len()
            && self.request_slot_holders@[self.on_last@[x] as int] is Some by {
            assert(self.on_last@[x] == rows@[x].0);
        }
    }

    /// Request slot `q` is given back: the batch index that it had stands for no request slot any
    /// more.
    pub(super) fn forget_batched_request(&mut self, q: usize)
        ensures
            *final(self) == (Stores { on_last: final(self).on_last, ..*old(self) })
                && final(self).on_last@.len() == old(self).on_last@.len(),
            forall|i: int|
                0 <= i < old(self).on_last@.len() ==> #[trigger] final(self).on_last@[i] == if old(
                    self,
                ).on_last@[i] == q {
                    NO_SLOT
                } else {
                    old(self).on_last@[i]
                },
    {
        let ghost was = *self;
        let mut i: usize = 0;
        while i < self.on_last.len()
            invariant
                i <= self.on_last@.len() && *self == (Stores { on_last: self.on_last, ..was })
                    && self.on_last@.len() == was.on_last@.len(),
                forall|x: int|
                    0 <= x < i ==> #[trigger] self.on_last@[x] == if was.on_last@[x] == q {
                        NO_SLOT
                    } else {
                        was.on_last@[x]
                    },
                forall|x: int|
                    i <= x < was.on_last@.len() ==> #[trigger] self.on_last@[x] == was.on_last@[x],
            decreases self.on_last@.len() - i,
        {
            if self.on_last[i] == q {
                self.on_last.set(i, NO_SLOT);
            }
            i += 1;
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::super::{PageToOffer, Stores};
    use vstd::prelude::Ghost;

    /// A chat in slot `q` with `pages` pages of its own, whose record was launched with it as
    /// batched request 0.
    fn chat(s: &mut Stores, q: usize, pages: usize, record: u64) {
        assert!(s.try_assign_request_slot(q));
        for _ in 0..pages {
            assert!(s.grow(0, q));
        }
        s.launch(record, &[(q, record)], &mut vec![], Ghost::assume_new());
    }

    fn went(s: &mut Stores, rows: (u32, u32, u32)) {
        s.pass_went(0, 0, rows, 4, Ghost::assume_new());
    }

    /// Pages of 4 positions. A new chat reads all its positions, a pass that was left out hides
    /// what is before the next one, and what a later stage overwrote no longer counts.
    #[test]
    fn a_pass_reads_from_the_last_hole_on() {
        let mut s = Stores::new(&[8], 2, 8, None);
        chat(&mut s, 0, 4, 1);
        assert_eq!(s.first_row(0, 0, 0, 4), 0);
        went(&mut s, (0, 6, 8));
        assert_eq!((s.first_row(0, 0, 6, 4), s.first_row(0, 0, 7, 4)), (0, 7));
        // Positions 5 and 6 were made from rejected proposed tokens: the next pass makes position 5
        // anew, and its later stages overwrite 6 and 7.
        went(&mut s, (5, 6, 8));
        assert_eq!(
            (
                s.first_row(0, 0, 6, 4),
                s.first_row(0, 0, 7, 4),
                s.first_row(0, 0, 8, 4)
            ),
            (0, 7, 8)
        );
        // The pass of positions 6 to 9 was left out.
        went(&mut s, (9, 11, 11));
        assert_eq!((s.first_row(0, 0, 9, 4), s.first_row(0, 0, 11, 4)), (9, 9));
        went(&mut s, (11, 14, 14));
        assert_eq!(
            (
                s.first_row(0, 0, 14, 4),
                s.first_row(0, 0, 13, 4),
                s.first_row(0, 0, 10, 4)
            ),
            (9, 9, 9)
        );
    }

    /// If a proposed token at a page's first position is rejected, the run of that page keeps no
    /// position of a later stage.
    #[test]
    fn a_later_stage_takes_rows_out_of_the_next_page() {
        let mut s = Stores::new(&[8], 1, 8, None);
        chat(&mut s, 0, 3, 1);
        went(&mut s, (0, 6, 6));
        went(&mut s, (3, 4, 6));
        assert_eq!((s.first_row(0, 0, 4, 4), s.first_row(0, 0, 6, 4)), (0, 6));
    }

    /// The next request that gets the same pages finds no position of the one before.
    #[test]
    fn a_page_that_is_given_out_has_no_row() {
        let mut s = Stores::new(&[3], 2, 8, None);
        chat(&mut s, 0, 3, 1);
        went(&mut s, (0, 12, 12));
        assert_eq!(s.first_row(0, 0, 12, 4), 0);
        s.finish_invocation_in_stores(1);
        s.release_whole_request_slot(0);
        assert_eq!(s.first_row(0, 0, 12, 4), 12, "the request is gone");
        chat(&mut s, 1, 3, 2);
        assert_eq!((s.first_row(0, 0, 12, 4), s.first_row(0, 0, 3, 4)), (12, 3));
        went(&mut s, (10, 12, 12));
        assert_eq!(s.first_row(0, 0, 12, 4), 10);
    }

    /// No position counts in a page that a copy brought back, but what the request makes after it
    /// does.
    #[test]
    fn a_page_that_came_back_is_hidden() {
        let mut s = Stores::new(&[4], 1, 8, None);
        chat(&mut s, 0, 4, 1);
        went(&mut s, (0, 12, 12));
        s.note_pages_restored(0, 0, 1, 2);
        assert_eq!(s.first_row(0, 0, 12, 4), 8);
        went(&mut s, (12, 13, 13));
        assert_eq!((s.first_row(0, 0, 13, 4), s.first_row(0, 0, 6, 4)), (8, 6));
    }

    /// A pass that goes back to before a hole makes the positions of the hole anew. A later check
    /// sees them, though an earlier one had found the hole.
    #[test]
    fn a_hole_that_was_filled_hides_nothing() {
        let mut s = Stores::new(&[8], 1, 8, None);
        chat(&mut s, 0, 3, 1);
        went(&mut s, (0, 4, 4));
        // The pass of positions 4 to 6 was left out.
        went(&mut s, (7, 8, 8));
        assert_eq!((s.first_row(0, 0, 8, 4), s.first_row(0, 0, 4, 4)), (7, 0));
        went(&mut s, (4, 8, 8));
        assert_eq!((s.first_row(0, 0, 8, 4), s.first_row(0, 0, 4, 4)), (0, 0));
    }

    /// An answer ends in positions that a block of proposed tokens wrote, and its pages are kept. A
    /// request that joins them reads none of these: if it goes on after the first page, it reads
    /// all; if it goes on after the block's positions, it begins with its own.
    #[test]
    fn who_joins_a_page_reads_no_row_of_a_later_stage() {
        let mut s = Stores::new(&[8], 2, 8, None);
        chat(&mut s, 0, 3, 1);
        // Six positions of the text, and a block of five after them. The last record accepts them
        // as text, and no pass goes after it.
        went(&mut s, (0, 6, 11));
        s.finish_invocation_in_stores(1);
        s.judged(0, Ghost::assume_new());
        let pages = s.pages_of(0, 0).to_vec();
        for page in 0..3 {
            s.queue_page_for_cache(PageToOffer {
                request_slot: 0,
                page_index: page,
            });
            assert!(s.offer(1));
        }
        s.release_whole_request_slot(0);
        assert!(s.try_assign_request_slot(1) && pages.iter().all(|p| s.begin(0, 1, *p)));
        s.launch(2, &[(1, 2)], &mut vec![], Ghost::assume_new());
        assert_eq!((s.first_row(0, 0, 6, 4), s.first_row(0, 0, 4, 4)), (0, 0));
        assert_eq!((s.first_row(0, 0, 7, 4), s.first_row(0, 0, 12, 4)), (7, 12));
        // Its own pass after them brings none of them back.
        went(&mut s, (12, 13, 13));
        assert_eq!(s.first_row(0, 0, 12, 4), 12);
    }
}
