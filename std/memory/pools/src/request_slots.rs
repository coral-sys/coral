//! **What the request slots hold in all stores, and the one move that gives it back**
//! ([`Stores::release_whole_request_slot`]).
//!
//! A request holds pages in each store, and one unit where the model keeps a state. All of it is
//! held by a number that is given once ([`RequestSlotHolder::holder_id`]), so nothing that an
//! earlier request in the same request slot had can be taken for the next one's. No other number
//! holds a page: a page that no request holds is the prefix cache's, waits for a record, or is
//! free.
pub mod added_states;
pub mod restored;
pub mod proposed_steps;
pub mod left;
pub mod marks;
pub mod passes;
pub mod pieces;
pub mod reads;
pub mod sent;
pub mod states;
pub mod ways;
mod store;
mod facts;
mod looks;
mod ends;
pub mod window;

pub use marks::PageToOffer;
#[cfg(verus_keep_ghost)]
pub use marks::{lemma_of_others, marks_of_other_slots};

#[cfg(verus_keep_ghost)]
use crate::held::{
    holds_no_pages, holds_pages, lemma_holds, lemma_others, moves_on, names, pass_positions_stay,
    rises, holder_unaffected,
};
use crate::pass_positions::PagesLooked;
#[cfg(verus_keep_ghost)]
use crate::pass_positions::none_noted;
use crate::pool::PagePool;
#[cfg(verus_keep_ghost)]
use crate::pool::{cache_holder, PageOwner};
use crate::units::{RecurrentStatePool, UnitWords};
use std::collections::VecDeque;
use vstd::prelude::*;

verus! {

/// Who holds a request slot, for the proof.
pub ghost struct RequestSlotHolder {
    /// The number that holds its pages. Nobody had it before, and nobody gets it again.
    pub holder_id: int,
    /// For each store the first page with a cell that is not written, or whose step is not judged
    /// yet.
    pub first_open_pages: Seq<int>,
}

/// No holder of a request slot has number `h`.
#[verifier::opaque]
pub open spec fn holder_id_unused(
    request_slot_holders: Seq<Option<RequestSlotHolder>>,
    h: int,
) -> bool {
    forall|q: int|
        0 <= q < request_slot_holders.len() && (#[trigger] request_slot_holders[q]) is Some
            ==> request_slot_holders[q]->0.holder_id != h
}

/// The pages of one request slot, the first one first. Verified startup allocates room for all that
/// it can have.
struct PageList {
    list: Vec<u32>,
    /// How far its pages were checked for positions of passes.
    reach: PagesLooked,
}

/// One store: whose each page is, and the pages of each request slot.
pub struct RequestSlotStore {
    pages: PagePool,
    lists: Vec<PageList>,
    /// How many pages have left the front of each request slot's list, where steps read only the
    /// last positions.
    released_front_pages: Vec<usize>,
}

impl RequestSlotStore {
    /// The pool.
    pub closed spec fn pool(self) -> PagePool {
        self.pages
    }

    /// The pages of request slot `q`.
    pub closed spec fn list(self, q: int) -> Seq<u32> {
        self.lists@[q].list@
    }

    /// The index in its text of the first page in the list of request slot `q`: that many pages
    /// before it left.
    pub closed spec fn first(self, q: int) -> int {
        self.released_front_pages@[q] as int
    }

    /// The same number for every request slot.
    pub closed spec fn firsts(self) -> Seq<usize> {
        self.released_front_pages@
    }

    /// Request slot `q` of store `e` has exactly the pages that its number holds, and its first
    /// open page is one of them or the next one. An empty request slot has none.
    spec fn request_slot_pages_ok(
        self,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        e: int,
        q: int,
    ) -> bool {
        match request_slot_holders[q] {
            None => self.list(q).len() == 0 && self.first(q) == 0,
            Some(s) => holds_pages(self.pages, s.holder_id, self.list(q), s.first_open_pages[e])
                && 0 <= s.first_open_pages[e] <= self.list(q).len(),
        }
    }

    /// What was checked of request slot `q` still counts (`passes`).
    spec fn reach_right(self, q: int) -> bool {
        let r = self.lists@[q].reach;
        r.cells > 0 ==> self.first(q) <= r.page_end && self.positions_readable_between(
            q,
            r.cells as int,
            r.first as int,
            r.page_end * r.cells,
        )
    }

    /// **Store `e` has for each request slot exactly what it holds, and nothing for anybody else.**
    #[verifier::opaque]
    pub closed spec fn right(
        self,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        e: int,
    ) -> bool {
        &&& self.pages.inv() && self.lists@.len() == request_slot_holders.len()
            && self.released_front_pages@.len() == request_slot_holders.len()
        &&& forall|q: int|
            0 <= q < request_slot_holders.len() ==> #[trigger] self.request_slot_pages_ok(
                request_slot_holders,
                e,
                q,
            )
        &&& forall|h: int|
            h >= 0 && holder_id_unused(request_slot_holders, h) ==> #[trigger] holds_no_pages(
                self.pages,
                h,
            )
        &&& forall|q: int| 0 <= q < request_slot_holders.len() ==> #[trigger] self.reach_right(q)
    }
}

/// The page of `m` is the prefix cache's too now, and no other page of the store moved.
// verus-lint: allow(no-new-open-spec): one page of one store
pub open spec fn marked_page_shared(
    was: RequestSlotStore,
    now: RequestSlotStore,
    m: PageToOffer,
) -> bool {
    let p = was.list(m.request_slot as int)[m.page_index - was.first(m.request_slot as int)] as int;
    now.pool().owner(p).holders().contains(cache_holder()) && now.pool().unchanged_except(
        was.pool(),
        p,
    )
}

/// The units are there as before, only `q` of their request slots moved, and no state came.
// verus-lint: allow(no-new-open-spec): the units there or not there
pub open spec fn units_stand(
    was: Option<RecurrentStatePool>,
    now: Option<RecurrentStatePool>,
    q: int,
) -> bool {
    match (was, now) {
        (Some(a), Some(b)) => b.unchanged_except(a, q) && b.no_state_new(a, -1),
        (None, None) => true,
        _ => false,
    }
}

/// The same states are offered as before.
// verus-lint: allow(no-new-open-spec): the units there or not there
pub open spec fn same_states(
    was: Option<RecurrentStatePool>,
    now: Option<RecurrentStatePool>,
) -> bool {
    match (was, now) {
        (Some(a), Some(b)) => b.same_offers(a),
        _ => true,
    }
}

/// **In each store the prefix cache holds the pages that it held.**
#[verifier::opaque]
pub open spec fn stays_cached(was: Stores, now: Stores) -> bool {
    &&& now.count() == was.count()
    &&& forall|e: int|
        0 <= e < was.count() ==> holder_unaffected(
            was.store(e).pool(),
            (#[trigger] now.store(e)).pool(),
            cache_holder(),
        )
}

/// No two holders have the same number, and each number is at least 0.
#[verifier::opaque]
pub open spec fn holder_ids_distinct(request_slot_holders: Seq<Option<RequestSlotHolder>>) -> bool {
    &&& forall|a: int|
        0 <= a < request_slot_holders.len() && (#[trigger] request_slot_holders[a]) is Some
            ==> request_slot_holders[a]->0.holder_id >= 0
    &&& forall|a: int, b: int|
        #![trigger request_slot_holders[a], request_slot_holders[b]]
        0 <= a < request_slot_holders.len() && 0 <= b < request_slot_holders.len() && a != b
            && request_slot_holders[a] is Some && request_slot_holders[b] is Some
            ==> request_slot_holders[a]->0.holder_id != request_slot_holders[b]->0.holder_id
}

/// Store `e` after the launch of `record`, which uses the pages `uses`.
spec fn went(
    now: RequestSlotStore,
    was: RequestSlotStore,
    request_slot_holders: Seq<Option<RequestSlotHolder>>,
    e: int,
    record: u64,
    uses: Set<int>,
) -> bool {
    &&& now.right(request_slot_holders, e) && now.pool().last_launched_invocation() == record
        && now.pool().last_finished_invocation() == was.pool().last_finished_invocation() && rises(
        was.pool(),
        now.pool(),
    )
    &&& now.firsts() == was.firsts() && forall|q: int|
        0 <= q < request_slot_holders.len() ==> #[trigger] now.list(q) == was.list(q)
    &&& forall|p: int|
        0 <= p < was.pool().pages() ==> #[trigger] now.pool().owner(p) == was.pool().owner(p)
    &&& forall|p: int| #[trigger] uses.contains(p) ==> now.pool().used(p) == record
    &&& forall|p: int| #[trigger]
        uses.contains(p) && !was.pool().owner(p).holders().contains(cache_holder())
            ==> now.pool().last_write_of(p) == record
}

/// Page `p` is one of the pool, and somebody holds it: a request, or the prefix cache.
// verus-lint: allow(no-new-open-spec): what a record's launch asks of each page that it names
pub open spec fn held_page(pool: PagePool, p: int) -> bool {
    0 <= p < pool.pages() && pool.owner(p).has_holder()
}

/// Store `e` once `record` is over.
spec fn store_after_record(
    now: RequestSlotStore,
    was: RequestSlotStore,
    request_slot_holders: Seq<Option<RequestSlotHolder>>,
    e: int,
    record: u64,
) -> bool {
    &&& now.right(request_slot_holders, e) && now.pool().last_finished_invocation() == record
        && now.pool().last_launched_invocation() == was.pool().last_launched_invocation() && rises(
        was.pool(),
        now.pool(),
    )
    &&& now.firsts() == was.firsts() && forall|q: int|
        0 <= q < request_slot_holders.len() ==> #[trigger] now.list(q) == was.list(q)
    &&& forall|p: int|
        0 <= p < was.pool().pages() && was.pool().owner(p) is SoleWriter
            ==> #[trigger] now.pool().owner(p) == was.pool().owner(p)
    &&& holder_unaffected(was.pool(), now.pool(), cache_holder())
}

/// The first `n` batched requests of record `record` have their units: `words` says what each reads
/// and writes, and the record uses both now. A request slot without a batched request among them is
/// as it was.
#[verifier::opaque]
pub open spec fn units_went(
    was: RecurrentStatePool,
    now: RecurrentStatePool,
    rows: Seq<(usize, u64)>,
    n: int,
    words: Seq<UnitWords>,
    record: u64,
) -> bool {
    &&& now.inv() && now.request_slots() == was.request_slots() && now.units() == was.units()
        && now.most() == was.most() && now.free_unit_count() >= was.free_unit_count()
        && now.same_offers(was) && now.ended() == was.ended() && words.len() == n
    &&& now.same_stock(was) && forall|u: int, s: nat| #[trigger]
        was.rests_in(u, s) ==> now.rests_in(u, s)
    &&& now.launched() == if n > 0 {
        record as nat
    } else {
        was.launched()
    }
    &&& forall|q: int|
        0 <= q < was.request_slots() ==> #[trigger] now.is_allocated(q) == was.is_allocated(q)
            && now.unjudged_step_count(q) == was.unjudged_step_count(q)
    &&& forall|q: int|
        0 <= q < was.request_slots() && (forall|i: int| 0 <= i < n ==> (#[trigger] rows[i]).0 != q)
            ==> #[trigger] now.slot_unchanged(was, q)
    &&& forall|u: int| 0 <= u < was.units() ==> was.at(u).used <= (#[trigger] now.at(u)).used
    &&& now.same_offers(was)
    &&& forall|i: int|
        0 <= i < n ==> {
            let q = (#[trigger] rows[i]).0 as int;
            &&& words[i] == was.next_unit_words(q) && now.prior_step(q) == Some(rows[i].1 as nat)
                && now.last(q) == record && now.unjudged_step_count(q) == 0
                && now.at_batched_request_end(q)
            &&& now.at(words[i].read_unit as int).used >= record && now.at(
                words[i].write_unit as int,
            ).used >= record
        }
}

/// One more batched request.
proof fn lemma_one_went(
    was: RecurrentStatePool,
    before: RecurrentStatePool,
    now: RecurrentStatePool,
    rows: Seq<(usize, u64)>,
    i: int,
    words: Seq<UnitWords>,
    record: u64,
)
    requires
        was.inv() && 0 <= i < rows.len() && rows[i].0 < was.request_slots() && was.is_allocated(
            rows[i].0 as int,
        ) && was.launched() < record,
        forall|x: int|
            0 <= x < rows.len() ==> (#[trigger] rows[x]).0 < was.request_slots()
                && was.is_allocated(rows[x].0 as int),
        forall|x: int, y: int|
            0 <= x < y < rows.len() ==> (#[trigger] rows[x]).0 != (#[trigger] rows[y]).0,
        words.len() == i + 1 && units_went(was, before, rows, i, words.drop_last(), record),
        now.inv() && now.unchanged_except(before, rows[i].0 as int) && now.ended() == before.ended()
            && now.launched() == record && now.free_unit_count() >= before.free_unit_count()
            && now.same_offers(before) && now.same_stock(before),
        forall|u: int, s: nat| #[trigger] before.rests_in(u, s) ==> now.rests_in(u, s),
        words[i] == before.next_unit_words(rows[i].0 as int) && now.is_allocated(rows[i].0 as int)
            && now.unjudged_step_count(rows[i].0 as int) == was.unjudged_step_count(
            rows[i].0 as int,
        ) && now.unjudged_step_count(rows[i].0 as int) == 0 && now.at_batched_request_end(
            rows[i].0 as int,
        ),
        now.prior_step(rows[i].0 as int) == Some(rows[i].1 as nat) && now.last(rows[i].0 as int)
            == record,
        now.at(words[i].read_unit as int).used >= record && now.at(words[i].write_unit as int).used
            >= record,
    ensures
        units_went(was, now, rows, i + 1, words, record),
{
    reveal(PagePool::unchanged_except);
    reveal(Stores::slots_unchanged_except);
    reveal(Stores::pass_positions_stay);
    reveal(holder_ids_distinct);
    reveal(holds_no_pages);
    reveal(names);
    reveal(holder_id_unused);
    reveal(moves_on);
    reveal(pass_positions_stay);
    reveal(units_went);
    reveal(RecurrentStatePool::unchanged_except);
    now.lemma_same_twice(before, was);
    now.lemma_stock_twice(before, was);
    let s = rows[i].0 as int;
    assert(before.slot_unchanged(was, s)) by {
        assert forall|x: int| 0 <= x < i implies (#[trigger] rows[x]).0 != s by {
            assert(rows[x].0 != rows[i].0);
        }
    }
    assert forall|q: int| 0 <= q < was.request_slots() implies #[trigger] now.is_allocated(q)
        == was.is_allocated(q) && now.unjudged_step_count(q) == was.unjudged_step_count(q) by {
        assert(before.is_allocated(q) == was.is_allocated(q));
        if q != s {
            assert(now.slot_unchanged(before, q));
        }
    }
    assert forall|q: int|
        0 <= q < was.request_slots() && (forall|x: int|
            0 <= x < i + 1 ==> (#[trigger] rows[x]).0 != q) implies #[trigger] now.slot_unchanged(
        was,
        q,
    ) by {
        assert(rows[i].0 != q);
        assert(before.slot_unchanged(was, q));
        assert(now.slot_unchanged(before, q));
        now.lemma_stays_twice(before, was, q);
    }
    assert forall|u: int| 0 <= u < was.units() implies was.at(u).used <= (#[trigger] now.at(
        u,
    )).used by {
        assert(was.at(u).used <= before.at(u).used);
        assert(before.at(u).used <= now.at(u).used);
    }
    assert forall|x: int| 0 <= x < i + 1 implies {
        let q = (#[trigger] rows[x]).0 as int;
        &&& words[x] == was.next_unit_words(q) && now.prior_step(q) == Some(rows[x].1 as nat)
            && now.last(q) == record && now.unjudged_step_count(q) == 0
            && now.at_batched_request_end(q)
        &&& now.at(words[x].read_unit as int).used >= record && now.at(
            words[x].write_unit as int,
        ).used >= record
    } by {
        if x < i {
            let q = rows[x].0 as int;
            assert(words.drop_last()[x] == words[x]);
            assert(rows[x].0 != rows[i].0);
            assert(now.slot_unchanged(before, q));
            was.lemma_words(q);
            assert(before.at(words[x].read_unit as int).used <= now.at(
                words[x].read_unit as int,
            ).used);
            assert(before.at(words[x].write_unit as int).used <= now.at(
                words[x].write_unit as int,
            ).used);
        }
    }
}

/// Request slot `q` got a holder or lost it, and has a unit exactly while it has a holder. So this
/// holds of all request slots.
proof fn lemma_units_but(
    a: RecurrentStatePool,
    b: RecurrentStatePool,
    was: Seq<Option<RequestSlotHolder>>,
    now: Seq<Option<RequestSlotHolder>>,
    q: int,
)
    requires
        a.request_slots() == was.len() && now.len() == was.len() && b.unchanged_except(a, q) && 0
            <= q < was.len(),
        forall|x: int| 0 <= x < was.len() ==> #[trigger] a.is_allocated(x) == (was[x] is Some),
        forall|x: int| 0 <= x < was.len() && x != q ==> #[trigger] now[x] == was[x],
        b.is_allocated(q) == (now[q] is Some),
    ensures
        forall|x: int| 0 <= x < now.len() ==> #[trigger] b.is_allocated(x) == (now[x] is Some),
{
    reveal(PagePool::unchanged_except);
    reveal(Stores::slots_unchanged_except);
    reveal(Stores::pass_positions_stay);
    reveal(moves_on);
    reveal(pass_positions_stay);
    reveal(RecurrentStatePool::unchanged_except);
    assert forall|x: int| 0 <= x < now.len() implies #[trigger] b.is_allocated(x) == (
    now[x] is Some) by {
        if x != q {
            assert(b.slot_unchanged(a, x));
            assert(a.is_allocated(x) == (was[x] is Some));
        }
    }
}

/// A number that holds no page still holds none after a move of another number.
proof fn lemma_none_stays(a: PagePool, b: PagePool, h: int)
    requires
        holds_no_pages(a, h) && holder_unaffected(a, b, h),
    ensures
        holds_no_pages(b, h),
{
    reveal(holder_ids_distinct);
    reveal(holds_no_pages);
    reveal(names);
    reveal(holder_id_unused);
    reveal(holder_unaffected);
    assert forall|p: int| 0 <= p < b.pages() implies !#[trigger] b.owner(p).holders().contains(
        h,
    ) by {
        assert(!a.owner(p).holders().contains(h));
    }
}

/// **The stores of a session**: pages in each, and the units of its states if the model has any.
#[allow(dead_code, reason = "the ghost fields are read by specifications alone")]
pub struct Stores {
    stores: Vec<RequestSlotStore>,
    units: Option<RecurrentStatePool>,
    /// The last record that was launched, and the last one that is over.
    launched_invocation: u64,
    finished_invocation: u64,
    /// Full pages that were not offered to the prefix cache yet. The one that got full first is in
    /// front.
    marks: VecDeque<PageToOffer>,
    /// The request slot of each batched request of the last record that had any; `NO_SLOT` for a
    /// request slot that was given back since.
    on_last: Vec<usize>,
    request_slot_holders: Ghost<Seq<Option<RequestSlotHolder>>>,
    /// The next number to give.
    next: Ghost<int>,
}

/// How many pages of store `e` are reserved: as many as `reserved_pages_by_store` says, and none in
/// a store that it does not name.
// verus-lint: allow(no-new-open-spec): one entry of a list, or 0
pub open spec fn reserved_pages_of(reserved_pages_by_store: Seq<u32>, e: int) -> int {
    if 0 <= e < reserved_pages_by_store.len() {
        reserved_pages_by_store[e] as int
    } else {
        0
    }
}

impl Stores {
    /// Who holds each request slot.
    pub closed spec fn request_slot_holders(self) -> Seq<Option<RequestSlotHolder>> {
        self.request_slot_holders@
    }

    /// Store `e`.
    pub closed spec fn store(self, e: int) -> RequestSlotStore {
        self.stores@[e]
    }

    /// How many stores of pages there are.
    pub closed spec fn count(self) -> nat {
        self.stores@.len()
    }

    /// The units.
    pub closed spec fn units(self) -> Option<RecurrentStatePool> {
        self.units
    }

    /// The last record that was launched, and the last one that is over.
    pub closed spec fn last_invocations(self) -> (nat, nat) {
        (self.launched_invocation as nat, self.finished_invocation as nat)
    }

    /// Store `e` is right, and counts the same records as all others.
    spec fn store_right(
        self,
        request_slot_holders: Seq<Option<RequestSlotHolder>>,
        e: int,
    ) -> bool {
        let s = self.stores@[e];
        s.right(request_slot_holders, e) && s.pool().last_launched_invocation()
            == self.launched_invocation && s.pool().last_finished_invocation()
            == self.finished_invocation
    }

    /// A request slot has a unit exactly if it has a holder.
    spec fn units_right(self, request_slot_holders: Seq<Option<RequestSlotHolder>>) -> bool {
        self.units matches Some(u) ==> {
            &&& u.inv() && u.request_slots() == request_slot_holders.len() && u.ended()
                == self.finished_invocation && u.launched() == self.launched_invocation
            &&& forall|q: int|
                0 <= q < request_slot_holders.len() ==> #[trigger] u.is_allocated(q) == (
                request_slot_holders[q] is Some)
        }
    }

    /// How many steps of the request in request slot `q` are in flight and not judged. A plan
    /// without proposed tokens has none.
    // verus-lint: allow(no-new-open-spec): the units there or not there
    pub open spec fn unjudged(self, q: int) -> nat {
        match self.units() {
            Some(u) => u.unjudged_step_count(q),
            None => 0,
        }
    }

    /// The number that the next holder gets.
    pub closed spec fn next(self) -> int {
        self.next@
    }

    /// The pages that wait to be offered.
    pub closed spec fn marks(self) -> Seq<PageToOffer> {
        self.marks@
    }

    /// The place of the page of `m` in its request slot's list in store `e`. A mark names a page by
    /// its place in the whole text.
    // verus-lint: allow(no-new-open-spec): one difference
    pub open spec fn page_index_in_list(self, m: PageToOffer, e: int) -> int {
        m.page_index - self.store(e).first(m.request_slot as int)
    }

    /// In store `e` only its request holds the page of `m`, and does not write it any more.
    // verus-lint: allow(no-new-open-spec): one page in one store, asked of who marks it
    pub open spec fn may_wait(self, m: PageToOffer, e: int) -> bool {
        &&& 0 <= self.page_index_in_list(m, e) < self.store(e).list(m.request_slot as int).len()
            && self.page_index_in_list(m, e)
            < self.request_slot_holders()[m.request_slot as int]->0.first_open_pages[e]
        &&& self.store(e).pool().owner(
            self.store(e).list(m.request_slot as int)[self.page_index_in_list(m, e)] as int,
        ) == (PageOwner::SoleWriter {
            holder: self.request_slot_holders()[m.request_slot as int]->0.holder_id,
        })
    }

    /// Its request slot has a holder, and the page may wait in every store.
    spec fn mark_right(self, m: PageToOffer) -> bool {
        &&& m.request_slot < self.request_slot_holders@.len()
            && self.request_slot_holders@[m.request_slot as int] is Some
        &&& forall|e: int| 0 <= e < self.stores@.len() ==> #[trigger] self.may_wait(m, e)
    }

    /// Each page that waits is right, and waits once.
    spec fn marks_right(self) -> bool {
        &&& forall|i: int| 0 <= i < self.marks@.len() ==> self.mark_right(#[trigger] self.marks@[i])
        &&& self.marks@.no_duplicates()
    }

    /// Each number was given once.
    spec fn numbers_right(self) -> bool {
        &&& holder_ids_distinct(self.request_slot_holders@) && self.next@ >= 0
        &&& forall|q: int|
            0 <= q < self.request_slot_holders@.len() && (
            #[trigger] self.request_slot_holders@[q]) is Some ==> 0
                <= self.request_slot_holders@[q]->0.holder_id < self.next@
    }

    /// **Every store has for each request slot exactly what it holds, and all count the same
    /// records.**
    pub closed spec fn inv(self) -> bool {
        &&& self.numbers_right() && self.units_right(self.request_slot_holders@)
            && self.marks_right() && self.finished_invocation <= self.launched_invocation
            && self.request_slot_holders@.len() <= usize::MAX
        &&& forall|e: int|
            0 <= e < self.stores@.len() ==> #[trigger] self.store_right(
                self.request_slot_holders@,
                e,
            )
        &&& self.last_invocation_slots_ok()
    }

    /// Each batched request of the last record is in a request slot that has a holder, or that was
    /// given back.
    pub(crate) closed spec fn last_invocation_slots_ok(self) -> bool {
        forall|i: int|
            0 <= i < self.on_last@.len() && #[trigger] self.on_last@[i] != passes::NO_SLOT
                ==> self.on_last@[i] < self.request_slot_holders@.len()
                && self.request_slot_holders@[self.on_last@[i] as int] is Some
    }

    /// Stores with the given numbers of pages, none of them reserved
    /// ([`Stores::with_reserved_pages`]).
    pub fn new(
        pages: &[u32],
        request_slots: usize,
        most: usize,
        units: Option<(usize, usize, usize)>,
    ) -> (s: Stores)
        requires
            units matches Some((n, _, _)) ==> n > 0,
        ensures
            s.inv() && s.count() == pages@.len() && s.request_slot_holders() == Seq::new(
                request_slots as nat,
                |q: int| None::<RequestSlotHolder>,
            ) && s.last_invocations() == (0nat, 0nat) && s.marks().len() == 0,
            s.units() is Some == units is Some,
            forall|q: int| 0 <= q < request_slots ==> #[trigger] s.unjudged(q) == 0,
            (s.units(), units) matches (Some(u), Some((n, steps, _))) ==> u.units() == n && u.most()
                == steps,
            s.units() matches Some(u) ==> forall|x: int|
                0 <= x < u.units() ==> (#[trigger] u.state_in(x)) is None,
            forall|e: int|
                0 <= e < pages@.len() ==> (#[trigger] s.store(e)).pool().pages() == pages@[e]
                    && s.store(e).pool().free_page_count() == pages@[e],
            forall|e: int, p: int|
                0 <= e < pages@.len() && 0 <= p < pages@[e] ==> #[trigger] s.store(e).pool().owner(
                    p,
                ) is Free,
            s.units() matches Some(u) ==> (forall|n: nat| !#[trigger] u.offers(n)) && (forall|
                n: nat,
            |
                !#[trigger] u.claimed(n)) && (forall|q: int, n: nat| !#[trigger] u.unclaimed(q, n)),
            forall|e: int|
                0 <= e < pages@.len() ==> (#[trigger] s.store(e)).pool().reserved_pages() == 0,
            s.names_none(),
    {
        let none: [u32; 0] = [];
        Stores::with_reserved_pages(pages, &none, &none, request_slots, most, units)
    }

    /// Stores with the given numbers of pages. The first ones of each store, as many as
    /// `reserved_pages_by_store` says, are given to no request; a store that it does not name has
    /// none. The memory of each store is in as many equal parts as `parts_by_store` says, and pages
    /// are given out from each in turn; a store that it does not name is one part. There are
    /// `request_slots` empty request slots, with room for `most` pages in each store.
    ///
    /// `units`, if the model keeps states: how many units there are, how many steps a batched
    /// request may have that may not all count, and how many such steps the batched requests of one
    /// record have together.
    pub fn with_reserved_pages(
        pages: &[u32],
        reserved_pages_by_store: &[u32],
        parts_by_store: &[u32],
        request_slots: usize,
        most: usize,
        units: Option<(usize, usize, usize)>,
    ) -> (s: Stores)
        requires
            units matches Some((n, _, _)) ==> n > 0,
            forall|e: int|
                0 <= e < pages@.len() ==> reserved_pages_of(reserved_pages_by_store@, e)
                    <= #[trigger] pages@[e],
        ensures
            s.inv() && s.count() == pages@.len() && s.request_slot_holders() == Seq::new(
                request_slots as nat,
                |q: int| None::<RequestSlotHolder>,
            ) && s.last_invocations() == (0nat, 0nat) && s.marks().len() == 0,
            s.units() is Some == units is Some,
            forall|q: int| 0 <= q < request_slots ==> #[trigger] s.unjudged(q) == 0,
            (s.units(), units) matches (Some(u), Some((n, steps, _))) ==> u.units() == n && u.most()
                == steps,
            s.units() matches Some(u) ==> forall|x: int|
                0 <= x < u.units() ==> (#[trigger] u.state_in(x)) is None,
            forall|e: int|
                0 <= e < pages@.len() ==> (#[trigger] s.store(e)).pool().pages() == pages@[e]
                    && s.store(e).pool().reserved_pages() == reserved_pages_of(
                    reserved_pages_by_store@,
                    e,
                ) && s.store(e).pool().free_page_count() == pages@[e] - reserved_pages_of(
                    reserved_pages_by_store@,
                    e,
                ),
            forall|e: int, p: int|
                0 <= e < pages@.len() && reserved_pages_of(reserved_pages_by_store@, e) <= p
                    < pages@[e] ==> #[trigger] s.store(e).pool().owner(p) is Free,
            s.units() matches Some(u) ==> (forall|n: nat| !#[trigger] u.offers(n)) && (forall|
                n: nat,
            |
                !#[trigger] u.claimed(n)) && (forall|q: int, n: nat| !#[trigger] u.unclaimed(q, n)),
            s.names_none(),
    {
        proof {
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
        }
        let ghost none = Seq::new(request_slots as nat, |q: int| None::<RequestSlotHolder>);
        let mut stores: Vec<RequestSlotStore> = Vec::with_capacity(pages.len());
        let mut e: usize = 0;
        while e < pages.len()
            invariant
                forall|x: int|
                    0 <= x < pages@.len() ==> reserved_pages_of(reserved_pages_by_store@, x)
                        <= #[trigger] pages@[x],
                e <= pages@.len() && stores@.len() == e && none == Seq::new(
                    request_slots as nat,
                    |q: int| None::<RequestSlotHolder>,
                ),
                forall|x: int|
                    0 <= x < e ==> (#[trigger] stores@[x]).right(none, x)
                        && stores@[x].pool().last_launched_invocation() == 0
                        && stores@[x].pool().last_finished_invocation() == 0
                        && stores@[x].pool().pages() == pages@[x]
                        && stores@[x].pool().reserved_pages() == reserved_pages_of(
                        reserved_pages_by_store@,
                        x,
                    ) && stores@[x].pool().free_page_count() == pages@[x] - reserved_pages_of(
                        reserved_pages_by_store@,
                        x,
                    ),
                forall|x: int, p: int|
                    0 <= x < e && reserved_pages_of(reserved_pages_by_store@, x) <= p < pages@[x]
                        ==> #[trigger] stores@[x].pool().owner(p) is Free,
                forall|x: int, p: int|
                    0 <= x < e && 0 <= p < pages@[x] ==> #[trigger] stores@[x].pool().positions_of(
                        p,
                    ) == none_noted(0),
            decreases pages@.len() - e,
        {
            proof {
                reveal(holder_ids_distinct);
                reveal(holds_no_pages);
                reveal(names);
                reveal(holder_id_unused);
            }
            let reserved_pages = if e < reserved_pages_by_store.len() {
                reserved_pages_by_store[e]
            } else {
                0
            };
            let parts = if e < parts_by_store.len() {
                parts_by_store[e]
            } else {
                1
            };
            assert(reserved_pages_of(reserved_pages_by_store@, e as int) <= pages@[e as int]);
            stores.push(
                RequestSlotStore::new(
                    pages[e],
                    reserved_pages,
                    parts,
                    request_slots,
                    most,
                    Ghost(e as int),
                ),
            );
            e += 1;
        }
        #[allow(clippy::manual_map, reason = "a closure would need contracts of its own")]
        let units = match units {
            Some((n, steps, apart)) => {
                let made = RecurrentStatePool::new(n, request_slots, steps, apart);
                assert forall|x: nat| !#[trigger] made.offers(x) by {
                    let c = made.claimed(x);
                }
                assert forall|x: nat| !#[trigger] made.claimed(x) by {
                    let o = made.offers(x);
                }
                Some(made)
            },
            None => None,
        };
        let s = Stores {
            stores,
            units,
            launched_invocation: 0,
            finished_invocation: 0,
            marks: VecDeque::new(),
            on_last: Vec::with_capacity(request_slots),
            request_slot_holders: Ghost(none),
            next: Ghost(0),
        };
        assert forall|x: int| 0 <= x < s.stores@.len() implies #[trigger] s.store_right(
            s.request_slot_holders@,
            x,
        ) by {
            assert(s.stores@[x].right(none, x));
        }
        assert forall|x: int, p: int|
            0 <= x < pages@.len() && reserved_pages_of(reserved_pages_by_store@, x) <= p
                < pages@[x] implies #[trigger] s.store(x).pool().owner(p) is Free by {
            assert(s.stores@[x].pool().owner(p) is Free);
        }
        assert forall|x: int| 0 <= x < pages@.len() implies (#[trigger] s.store(x)).pool().pages()
            == pages@[x] && s.store(x).pool().reserved_pages() == reserved_pages_of(
            reserved_pages_by_store@,
            x,
        ) && s.store(x).pool().free_page_count() == pages@[x] - reserved_pages_of(
            reserved_pages_by_store@,
            x,
        ) by {
            assert(s.stores@[x].right(none, x));
        }
        proof {
            assert forall|x: int, p: int|
                0 <= x < pages@.len() && 0 <= p < pages@[x] implies #[trigger] s.store(
                x,
            ).pool().positions_of(p) == none_noted(0) by {
                assert(s.stores@[x].pool().positions_of(p) == none_noted(0));
            }
            s.lemma_names_none();
            if s.units is Some {
                assert forall|q: int| 0 <= q < request_slots implies #[trigger] s.unjudged(q)
                    == 0 by {
                    assert(!s.units->0.is_allocated(q));
                }
            }
        }
        s
    }

    /// Every request slot but `q` is as it was, with the same pages in each store.
    #[verifier::opaque]
    pub open spec fn slots_unchanged_except(self, was: Stores, q: int) -> bool {
        &&& self.request_slot_holders().len() == was.request_slot_holders().len() && self.count()
            == was.count() && self.last_invocations() == was.last_invocations()
        &&& forall|x: int|
            0 <= x < was.request_slot_holders().len() && x != q
                ==> #[trigger] self.request_slot_holders()[x] == was.request_slot_holders()[x]
        &&& forall|e: int, x: int|
            0 <= e < was.count() && 0 <= x < was.request_slot_holders().len() && x != q
                ==> #[trigger] self.store(e).list(x) == was.store(e).list(x)
        &&& forall|e: int, x: int|
            0 <= e < was.count() && 0 <= x < was.request_slot_holders().len() && x != q
                ==> #[trigger] self.store(e).first(x) == was.store(e).first(x)
        &&& forall|e: int|
            0 <= e < was.count() ==> moves_on(
                was.store(e).pool(),
                (#[trigger] self.store(e)).pool(),
            )
    }

    /// In no store does a position of a pass count that did not count before.
    #[verifier::opaque]
    pub open spec fn pass_positions_stay(self, was: Stores) -> bool {
        forall|e: int|
            0 <= e < was.count() ==> pass_positions_stay(
                was.store(e).pool(),
                (#[trigger] self.store(e)).pool(),
            )
    }

    /// `slots_unchanged_except` and `pass_positions_stay` together.
    // verus-lint: allow(no-new-open-spec): the two opaque halves
    pub open spec fn unchanged_except(self, was: Stores, q: int) -> bool {
        self.slots_unchanged_except(was, q) && self.pass_positions_stay(was)
    }

    /// **Gives the empty request slot `q` a holder**, with a number that nobody ever had, no page
    /// yet, and a unit if the model keeps states. `false`: no unit is free, and nothing changed.
    pub fn try_assign_request_slot(&mut self, q: usize) -> (ok: bool)
        requires
            old(self).inv() && q < old(self).request_slot_holders().len() && old(
                self,
            ).request_slot_holders()[q as int] is None,
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), q as int),
            ok == (old(self).units() matches Some(u) ==> u.can_have(true) > 0),
            !ok ==> *final(self) == *old(self),
            final(self).marks() == old(self).marks(),
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).store(e) == old(self).store(
                    e,
                ),
            ok ==> units_stand(old(self).units(), final(self).units(), q as int) && same_states(
                old(self).units(),
                final(self).units(),
            ),
            ok ==> (final(self).units() matches Some(u) ==> u.prior_step(q as int) is None
                && u.last(q as int) == u.ended()) && final(self).unjudged(q as int) == 0,
            ok ==> {
                &&& final(self).request_slot_holders()[q as int] == Some(
                    RequestSlotHolder {
                        holder_id: old(self).next(),
                        first_open_pages: Seq::new(old(self).count(), |e: int| 0int),
                    },
                ) && final(self).next() == old(self).next() + 1
                &&& forall|e: int|
                    0 <= e < old(self).count() ==> (#[trigger] final(self).store(e)).list(
                        q as int,
                    ).len() == 0 && final(self).store(e).first(q as int) == 0
            },
    {
        self.try_assign_request_slot_with(q, false)
    }

    /// The same. With `again` the request is the one that just left the request slot, and it takes
    /// any free unit (`RecurrentStatePool::try_reallocate`).
    pub fn try_assign_request_slot_with(&mut self, q: usize, again: bool) -> (ok: bool)
        requires
            old(self).inv() && q < old(self).request_slot_holders().len() && old(
                self,
            ).request_slot_holders()[q as int] is None,
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), q as int),
            ok == (old(self).units() matches Some(u) ==> if again {
                u.free_unit_count() > 0
            } else {
                u.can_have(true) > 0
            }),
            !ok ==> *final(self) == *old(self),
            final(self).marks() == old(self).marks(),
            forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).store(e) == old(self).store(
                    e,
                ),
            ok ==> units_stand(old(self).units(), final(self).units(), q as int) && same_states(
                old(self).units(),
                final(self).units(),
            ),
            ok ==> (final(self).units() matches Some(u) ==> u.prior_step(q as int) is None
                && u.last(q as int) == u.ended()) && final(self).unjudged(q as int) == 0,
            ok ==> {
                &&& final(self).request_slot_holders()[q as int] == Some(
                    RequestSlotHolder {
                        holder_id: old(self).next(),
                        first_open_pages: Seq::new(old(self).count(), |e: int| 0int),
                    },
                ) && final(self).next() == old(self).next() + 1
                &&& forall|e: int|
                    0 <= e < old(self).count() ==> (#[trigger] final(self).store(e)).list(
                        q as int,
                    ).len() == 0 && final(self).store(e).first(q as int) == 0
            },
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        if let Some(u) = &mut self.units {
            let there = if again {
                u.try_reallocate(q)
            } else {
                u.try_allocate(q)
            };
            if !there {
                return false;
            }
        }
        proof {
            let s = RequestSlotHolder {
                holder_id: was.next@,
                first_open_pages: Seq::new(was.stores@.len(), |e: int| 0int),
            };
            assert(holder_id_unused(was.request_slot_holders@, s.holder_id));
            self.request_slot_holders@ = was.request_slot_holders@.update(q as int, Some(s));
            self.next@ = was.next@ + 1;
            if was.units is Some {
                reveal(RecurrentStatePool::unchanged_except);
                lemma_units_but(
                    was.units->0,
                    self.units->0,
                    was.request_slot_holders@,
                    self.request_slot_holders@,
                    q as int,
                );
            }
            assert forall|e: int| 0 <= e < self.stores@.len() implies #[trigger] self.store_right(
                self.request_slot_holders@,
                e,
            ) by {
                assert(was.store_right(was.request_slot_holders@, e));
                was.stores@[e].lemma_new_holder(was.request_slot_holders@, e, q as int, s);
            }
            assert forall|e: int| 0 <= e < was.count() implies (#[trigger] self.store(e)).list(
                q as int,
            ).len() == 0 && self.store(e).first(q as int) == 0 by {
                assert(was.store_right(was.request_slot_holders@, e));
                was.stores@[e].lemma_new_holder(was.request_slot_holders@, e, q as int, s);
            }
            assert forall|x: int|
                0 <= x < self.request_slot_holders@.len() && x
                    != q implies #[trigger] self.request_slot_holders@[x]
                == was.request_slot_holders@[x] by {}
            assert forall|i: int| 0 <= i < self.marks@.len() implies self.mark_right(
                #[trigger] self.marks@[i],
            ) by {
                let m = was.marks@[i];
                assert(was.mark_right(m));
                assert forall|e: int| 0 <= e < self.stores@.len() implies #[trigger] self.may_wait(
                    m,
                    e,
                ) by {
                    assert(was.may_wait(m, e));
                }
            }
        }
        true
    }

    /// Adds one page of store `e` for request slot `q`. `false`: none is free, and nothing changed.
    pub fn grow(&mut self, e: usize, q: usize) -> (ok: bool)
        requires
            old(self).inv() && e < old(self).count() && q < old(self).request_slot_holders().len()
                && old(self).request_slot_holders()[q as int] is Some,
        ensures
            final(self).inv() && final(self).unchanged_except(
                *old(self),
                if ok {
                    q as int
                } else {
                    -1
                },
            ) && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks(),
            final(self).units() == old(self).units() && final(self).next() == old(self).next(),
            forall|x: int|
                0 <= x < old(self).count() && x != e ==> #[trigger] final(self).store(x) == old(
                    self,
                ).store(x),
            ok == (old(self).store(e as int).pool().free_page_count() > 0),
            // So a caller that looked how many are free knows how often this succeeds.
            final(self).store(e as int).pool().free_page_count() == old(self).store(
                e as int,
            ).pool().free_page_count() - if ok {
                1int
            } else {
                0
            },
            old(self).store(e as int).list(q as int).is_prefix_of(
                final(self).store(e as int).list(q as int),
            ),
            final(self).store(e as int).list(q as int).len() == old(self).store(e as int).list(
                q as int,
            ).len() + if ok {
                1int
            } else {
                0
            },
            forall|e: int|
                0 <= e < old(self).count() ==> (#[trigger] final(self).store(e)).first(q as int)
                    == old(self).store(e).first(q as int),
            stays_cached(*old(self), *final(self)),
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        assert(was.store_right(was.request_slot_holders@, e as int));
        let ok = self.stores[e].grow(q, Ghost(was.request_slot_holders@), Ghost(e as int));
        proof {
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
                assert forall|e: int| 0 <= e < self.stores@.len() implies #[trigger] self.may_wait(
                    m,
                    e,
                ) by {
                    assert(was.may_wait(m, e));
                    was.lemma_page_there(e, m.request_slot as int, was.page_index_in_list(m, e));
                }
            }
            reveal(stays_cached);
            reveal(holder_unaffected);
        }
        ok
    }

    /// The prefix cache holds the page before that of `m` in store `e`, or there is none before.
    // verus-lint: allow(no-new-open-spec): one page in one store, asked by who offers it
    pub open spec fn reaches(self, m: PageToOffer, e: int) -> bool {
        self.page_index_in_list(m, e) > 0 ==> self.store(e).pool().owner(
            self.store(e).list(m.request_slot as int)[self.page_index_in_list(m, e) - 1] as int,
        ).holders().contains(cache_holder())
    }

    /// **Offers the first page that waits, in all stores or in none**: the prefix cache and its
    /// request hold it from now on. `false`: in some store the cache no longer has the page before
    /// it, and the page stays its request's alone in each store. Either way it waits no longer. The
    /// page before is checked only in the first `whole` stores: in the others steps read only the
    /// last positions, and it may have left.
    pub fn offer(&mut self, whole: usize) -> (ok: bool)
        requires
            old(self).inv() && old(self).marks().len() > 0 && whole <= old(self).count(),
        ensures
            final(self).inv() && final(self).unchanged_except(*old(self), -1)
                && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).next() == old(self).next(),
            final(self).marks() == old(self).marks().drop_first() && final(self).units() == old(
                self,
            ).units(),
            ok <==> forall|e: int|
                0 <= e < whole ==> #[trigger] old(self).reaches(old(self).marks()[0], e),
            !ok ==> forall|e: int|
                0 <= e < old(self).count() ==> #[trigger] final(self).store(e) == old(self).store(
                    e,
                ),
            ok ==> forall|e: int|
                0 <= e < old(self).count() ==> marked_page_shared(
                    old(self).store(e),
                    #[trigger] final(self).store(e),
                    old(self).marks()[0],
                ),
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
        }
        let ghost was = *self;
        let Some(m) = self.marks.pop_front() else { return false };
        let n = self.stores.len();
        proof {
            assert(m == was.marks@[0]);
            assert(was.mark_right(m));
            assert(self.marks@ =~= was.marks@.drop_first());
        }
        let mut e: usize = 0;
        while e < whole
            invariant
                was == *old(self),
                was.inv() && was.mark_right(m) && m == was.marks@[0] && was.marks@.len() > 0 && n
                    == was.stores@.len() && e <= whole <= n,
                *self == (Stores { marks: self.marks, ..was }) && self.marks@
                    == was.marks@.drop_first(),
                forall|x: int| 0 <= x < e ==> #[trigger] was.reaches(m, x),
            decreases whole - e,
        {
            proof {
                reveal(PagePool::unchanged_except);
                reveal(Stores::slots_unchanged_except);
                reveal(Stores::pass_positions_stay);
                reveal(holder_ids_distinct);
                reveal(holds_no_pages);
                reveal(names);
                reveal(holder_id_unused);
                reveal(moves_on);
                reveal(pass_positions_stay);
            }
            proof {
                reveal(RequestSlotStore::right);
                assert(was.store_right(was.request_slot_holders@, e as int));
                assert(was.may_wait(m, e as int));
            }
            let k = m.page_index - self.stores[e].released_front_pages[m.request_slot];
            if !self.stores[e].reaches(
                m.request_slot,
                k,
                Ghost(was.request_slot_holders@),
                Ghost(e as int),
            ) {
                proof {
                    assert(k == was.page_index_in_list(m, e as int));
                    assert(!was.reaches(m, e as int));
                    assert(old(self).marks()[0] == m && was.reaches(m, e as int) == old(
                        self,
                    ).reaches(old(self).marks()[0], e as int));
                    was.lemma_first_waits_no_more(*self);
                }
                return false;
            }
            e += 1;
        }
        e = 0;
        while e < n
            invariant
                was == *old(self),
                was.inv() && was.mark_right(m) && m == was.marks@[0] && was.marks@.len() > 0 && n
                    == was.stores@.len() == self.stores@.len() && e <= n,
                *self == (Stores { marks: self.marks, stores: self.stores, ..was }) && self.marks@
                    == was.marks@.drop_first(),
                forall|x: int| 0 <= x < whole ==> #[trigger] was.reaches(m, x),
                forall|x: int|
                    0 <= x < e ==> marked_page_shared(was.store(x), #[trigger] self.store(x), m)
                        && self.store(x).right(was.request_slot_holders@, x) && rises(
                        was.store(x).pool(),
                        self.store(x).pool(),
                    ),
                forall|x: int, y: int|
                    0 <= x < e && 0 <= y < was.request_slot_holders@.len()
                        ==> #[trigger] self.store(x).list(y) == was.store(x).list(y),
                forall|x: int, y: int|
                    0 <= x < e && 0 <= y < was.request_slot_holders@.len()
                        ==> #[trigger] self.store(x).first(y) == was.store(x).first(y),
                forall|x: int| e <= x < n ==> #[trigger] self.store(x) == was.store(x),
            decreases n - e,
        {
            proof {
                reveal(PagePool::unchanged_except);
                reveal(Stores::slots_unchanged_except);
                reveal(Stores::pass_positions_stay);
                reveal(holder_ids_distinct);
                reveal(holds_no_pages);
                reveal(names);
                reveal(holder_id_unused);
                reveal(moves_on);
                reveal(pass_positions_stay);
            }
            let ghost before = *self;
            proof {
                assert(was.store_right(was.request_slot_holders@, e as int));
                assert(was.may_wait(m, e as int));
                assert(self.store(e as int) == was.store(e as int));
                reveal(RequestSlotStore::right);
                if e < whole {
                    assert(was.reaches(m, e as int));
                }
            }
            let k = m.page_index - self.stores[e].released_front_pages[m.request_slot];
            let _kept = self.stores[e].keep(
                m.request_slot,
                k,
                e < whole,
                Ghost(was.request_slot_holders@),
                Ghost(e as int),
            );
            proof {
                assert(_kept);
                assert forall|x: int| 0 <= x < n && x != e implies #[trigger] self.store(x)
                    == before.store(x) by {}
                assert forall|x: int, y: int|
                    0 <= x < e + 1 && 0 <= y
                        < was.request_slot_holders@.len() implies #[trigger] self.store(x).list(y)
                    == was.store(x).list(y) by {
                    if x < e {
                        assert(before.store(x).list(y) == was.store(x).list(y));
                    }
                }
                assert forall|x: int, y: int|
                    0 <= x < e + 1 && 0 <= y
                        < was.request_slot_holders@.len() implies #[trigger] self.store(x).first(y)
                    == was.store(x).first(y) by {
                    if x < e {
                        assert(before.store(x).first(y) == was.store(x).first(y));
                    }
                }
            }
            e += 1;
        }
        proof {
            assert forall|x: int| 0 <= x < self.stores@.len() implies #[trigger] self.store_right(
                self.request_slot_holders@,
                x,
            ) by {
                assert(was.store_right(was.request_slot_holders@, x));
                assert(marked_page_shared(was.store(x), self.store(x), m));
            }
            assert forall|i: int| 0 <= i < self.marks@.len() implies self.mark_right(
                #[trigger] self.marks@[i],
            ) by {
                let o = was.marks@[i + 1];
                assert(self.marks@[i] == o);
                assert(was.mark_right(o) && o != m);
                assert forall|x: int| 0 <= x < self.stores@.len() implies #[trigger] self.may_wait(
                    o,
                    x,
                ) by {
                    assert(was.may_wait(o, x));
                    was.lemma_page_there(x, o.request_slot as int, was.page_index_in_list(o, x));
                    was.lemma_two_marks(m, o, x);
                    assert(marked_page_shared(was.store(x), self.store(x), m));
                }
            }
        }
        true
    }

    /// The first page no longer waits, and nothing else moved.
    proof fn lemma_first_waits_no_more(self, now: Stores)
        requires
            self.inv() && self.marks@.len() > 0 && now == (Stores { marks: now.marks, ..self })
                && now.marks@ == self.marks@.drop_first(),
        ensures
            now.inv() && now.unchanged_except(self, -1),
    {
        reveal(PagePool::unchanged_except);
        reveal(Stores::slots_unchanged_except);
        reveal(Stores::pass_positions_stay);
        reveal(holder_ids_distinct);
        reveal(holds_no_pages);
        reveal(names);
        reveal(holder_id_unused);
        reveal(moves_on);
        reveal(pass_positions_stay);
        assert forall|x: int| 0 <= x < now.stores@.len() implies #[trigger] now.store_right(
            now.request_slot_holders@,
            x,
        ) by {
            assert(self.store_right(self.request_slot_holders@, x));
        }
        assert forall|i: int| 0 <= i < now.marks@.len() implies now.mark_right(
            #[trigger] now.marks@[i],
        ) by {
            let o = self.marks@[i + 1];
            assert(now.marks@[i] == o);
            assert(self.mark_right(o));
            assert forall|x: int| 0 <= x < now.stores@.len() implies #[trigger] now.may_wait(
                o,
                x,
            ) by {
                assert(self.may_wait(o, x));
            }
        }
    }

    /// How many more pages of store `e` have to be let go so that `want` are free once the records
    /// in flight are over.
    // verus-lint: allow(no-new-open-spec): a difference of two numbers
    pub open spec fn lack(self, e: int, want: int) -> int {
        let p = self.store(e).pool();
        if want > p.free_page_count() + p.pending_release_count() {
            want - p.free_page_count() - p.pending_release_count()
        } else {
            0
        }
    }

    /// The marks stay right if no holder lost a page that it holds alone.
    proof fn lemma_marks_stay(self, was: Stores)
        requires
            was.inv() && self.marks@ == was.marks@ && self.stores@.len() == was.stores@.len()
                && self.request_slot_holders@ == was.request_slot_holders@,
            forall|e: int, x: int|
                0 <= e < was.count() && 0 <= x < was.request_slot_holders@.len()
                    ==> #[trigger] self.store(e).list(x) == was.store(e).list(x),
            forall|e: int, x: int|
                0 <= e < was.count() && 0 <= x < was.request_slot_holders@.len()
                    ==> #[trigger] self.store(e).first(x) == was.store(e).first(x),
            forall|e: int, p: int|
                0 <= e < was.count() && 0 <= p < was.store(e).pool().pages() && was.store(
                    e,
                ).pool().owner(p) is SoleWriter ==> #[trigger] self.store(e).pool().owner(p)
                    == was.store(e).pool().owner(p),
        ensures
            self.marks_right(),
    {
        reveal(holder_ids_distinct);
        reveal(holds_no_pages);
        reveal(names);
        reveal(holder_id_unused);
        assert forall|i: int| 0 <= i < self.marks@.len() implies self.mark_right(
            #[trigger] self.marks@[i],
        ) by {
            let m = was.marks@[i];
            assert(was.mark_right(m));
            assert forall|e: int| 0 <= e < self.stores@.len() implies #[trigger] self.may_wait(
                m,
                e,
            ) by {
                assert(was.may_wait(m, e));
                was.lemma_page_there(e, m.request_slot as int, was.page_index_in_list(m, e));
            }
        }
    }

    /// **The request of request slot `q`, which has no page of its own yet, begins after one more
    /// page of the prefix cache**, in store `e`. `false`: more hold it than can be counted, and
    /// nothing changed.
    pub fn begin(&mut self, e: usize, q: usize, p: u32) -> (ok: bool)
        requires
            old(self).inv() && e < old(self).count() && q < old(self).request_slot_holders().len()
                && old(self).request_slot_holders()[q as int] is Some,
            old(self).request_slot_holders()[q as int]->0.first_open_pages.len() == old(
                self,
            ).count() && old(self).request_slot_holders()[q as int]->0.first_open_pages[e as int]
                == old(self).store(e as int).list(q as int).len(),
            p < old(self).store(e as int).pool().pages() && old(self).store(e as int).pool().owner(
                p as int,
            ) is SharedPage,
            old(self).store(e as int).pool().owner(p as int).holders().contains(cache_holder())
                && !old(self).store(e as int).pool().owner(p as int).holders().contains(
                old(self).request_slot_holders()[q as int]->0.holder_id,
            ),
        ensures
            final(self).inv() && final(self).unchanged_except(
                *old(self),
                if ok {
                    q as int
                } else {
                    -1
                },
            ) && final(self).marks() == old(self).marks() && final(self).units() == old(
                self,
            ).units(),
            ok == (old(self).store(e as int).pool().owner(p as int).holders().len() < u32::MAX),
            forall|x: int|
                0 <= x < old(self).store(e as int).pool().pages() && x != p
                    ==> #[trigger] final(self).store(e as int).pool().owner(x) == old(self).store(
                    e as int,
                ).pool().owner(x),
            !ok ==> final(self).request_slot_holders() == old(self).request_slot_holders(),
            ok ==> {
                let s = old(self).request_slot_holders()[q as int]->0;
                &&& final(self).request_slot_holders()[q as int] == Some(
                    RequestSlotHolder {
                        holder_id: s.holder_id,
                        first_open_pages: s.first_open_pages.update(
                            e as int,
                            s.first_open_pages[e as int] + 1,
                        ),
                    },
                )
                &&& final(self).store(e as int).list(q as int) == old(self).store(e as int).list(
                    q as int,
                ).push(p)
                &&& forall|x: int|
                    0 <= x < old(self).count() && x != e ==> #[trigger] final(self).store(x) == old(
                        self,
                    ).store(x)
            },
            forall|x: int|
                0 <= x < old(self).count() ==> (#[trigger] final(self).store(x)).first(q as int)
                    == old(self).store(x).first(q as int),
            forall|x: int|
                0 <= x < old(self).count() ==> holder_unaffected(
                    old(self).store(x).pool(),
                    (#[trigger] final(self).store(x)).pool(),
                    cache_holder(),
                ),
    {
        proof {
            reveal(PagePool::unchanged_except);
            reveal(Stores::slots_unchanged_except);
            reveal(Stores::pass_positions_stay);
            reveal(holder_ids_distinct);
            reveal(holds_no_pages);
            reveal(names);
            reveal(holder_id_unused);
            reveal(moves_on);
            reveal(pass_positions_stay);
            reveal(holder_unaffected);
        }
        let ghost was = *self;
        let ghost s = was.request_slot_holders@[q as int]->0;
        let ghost open = s.first_open_pages.update(e as int, s.first_open_pages[e as int] + 1);
        assert(was.store_right(was.request_slot_holders@, e as int));
        let ok = self.stores[e].begin(
            q,
            p,
            Ghost(was.request_slot_holders@),
            Ghost(e as int),
            Ghost(open),
        );
        proof {
            if ok {
                self.request_slot_holders@ = was.request_slot_holders@.update(
                    q as int,
                    Some(RequestSlotHolder { holder_id: s.holder_id, first_open_pages: open }),
                );
            }
            assert forall|x: int| 0 <= x < self.stores@.len() implies #[trigger] self.store_right(
                self.request_slot_holders@,
                x,
            ) by {
                assert(was.store_right(was.request_slot_holders@, x));
                if ok && x != e {
                    was.lemma_request_slot(x, q as int);
                    was.stores@[x].lemma_judged(was.request_slot_holders@, x, q as int, open);
                }
            }
            assert forall|i: int| 0 <= i < self.marks@.len() implies self.mark_right(
                #[trigger] self.marks@[i],
            ) by {
                let m = was.marks@[i];
                assert(was.mark_right(m));
                assert forall|e: int| 0 <= e < self.stores@.len() implies #[trigger] self.may_wait(
                    m,
                    e,
                ) by {
                    assert(was.may_wait(m, e));
                    was.lemma_page_there(e, m.request_slot as int, was.page_index_in_list(m, e));
                }
            }
        }
        ok
    }
}

} // verus!
