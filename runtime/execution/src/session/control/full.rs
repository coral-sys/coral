//! **The full pages that wait for the prefix cache, each with the step at its end**
//! ([`WaitingPages`]). The stores keep the marks of these pages in a queue (`Stores::marks`). This
//! list has one entry for each mark, in the same order, with the number of the step that took in
//! the page's last token. That number must be found when the record's tokens are judged: later the
//! request slot knows only the numbers of its next steps.
//!
//! So the cache is offered a page with the step that is proved to be at its end, not with one that
//! a caller names.
use super::ahead::EndsAhead;
#[cfg(verus_keep_ghost)]
use super::ahead::{page_end_matches, EndAt};
use coral_runtime_table_checks::request_cells::RequestSlotPages;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::{holds_pages, shared};
#[cfg(verus_keep_ghost)]
use super::prefix_cache::lemma_units_same;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{
    pool::PageOwner,
    request_slots::{marks_of_other_slots, Stores},
};
use coral_memory_pools::request_slots::PageToOffer;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use std::collections::VecDeque;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_by_multiple, lemma_div_is_ordered, lemma_fundamental_div_mod},
    mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

/// A full page that waits for the prefix cache.
#[derive(Clone, Copy)]
pub struct WaitingPage {
    /// The request slot, and the index of the page in its list.
    pub position: PageToOffer,
    /// The number of the step that took in its last token.
    pub number: u64,
}

/// `f` describes the mark `m`: the page is full of judged steps of its request slot, and the last
/// of them has that number.
// verus-lint: allow(no-new-open-spec): one page of one request slot
pub open spec fn waiting_page_matches(x: RequestSlotPages, m: PageToOffer, f: WaitingPage) -> bool {
    let (n, q) = ((m.page_index + 1) * x.sizes()[0], m.request_slot as int);
    f.position == m && m.request_slot < x.stores().request_slot_holders().len() && 0 < n
        <= x.judged_to(q) <= x.chain(q).len() && x.chain(q)[n - 1] == StepId(f.number as nat)
}

/// The list has one entry for each waiting mark, in the order of the queue, and each entry
/// describes its mark.
#[verifier::opaque]
pub open spec fn waiting_pages_match(pages: RequestSlotPages, full: Seq<WaitingPage>) -> bool {
    full.len() == pages.stores().marks().len() && forall|i: int|
        0 <= i < full.len() ==> waiting_page_matches(
            pages,
            pages.stores().marks()[i],
            #[trigger] full[i],
        )
}

/// The entries that do not belong to request slot `q`.
#[verifier::opaque]
spec fn without_request_slot(full: Seq<WaitingPage>, q: int) -> Seq<WaitingPage>
    decreases full.len(),
{
    if full.len() == 0 {
        full
    } else {
        let before = without_request_slot(full.drop_last(), q);
        if full.last().position.request_slot != q {
            before.push(full.last())
        } else {
            before
        }
    }
}

/// Every request slot except `q` has the same steps as before, and as many of them are judged.
#[verifier::opaque]
pub open spec fn others_same(was: RequestSlotPages, now: RequestSlotPages, q: int) -> bool {
    forall|x: int|
        0 <= x < was.stores().request_slot_holders().len() && x != q ==> #[trigger] now.chain(x)
            == was.chain(x) && now.judged_to(x) == was.judged_to(x)
}

/// Every waiting page of request slot `q` lies within the first `had` steps of the slot.
#[verifier::opaque]
pub open spec fn waits_below(x: RequestSlotPages, q: int, had: int) -> bool {
    forall|i: int|
        0 <= i < x.stores().marks().len() && (#[trigger] x.stores().marks()[i]).request_slot == q
            ==> (x.stores().marks()[i].page_index + 1) * x.sizes()[0] <= had
}

/// The marks of `full`.
spec fn marks_of(full: Seq<WaitingPage>) -> Seq<PageToOffer> {
    full.map_values(|f: WaitingPage| f.position)
}

/// Removing the pages of request slot `q` from the list and from the queue of marks leaves the two
/// in agreement.
proof fn lemma_marks_without_request_slot(full: Seq<WaitingPage>, q: int)
    ensures
        marks_of_other_slots(marks_of(full), q) == marks_of(without_request_slot(full, q)),
        forall|i: int|
            0 <= i < without_request_slot(full, q).len() ==> (#[trigger] without_request_slot(
                full,
                q,
            )[i]).position.request_slot != q && full.contains(without_request_slot(full, q)[i]),
    decreases full.len(),
{
    reveal(marks_of_other_slots);
    reveal(without_request_slot);
    if full.len() > 0 {
        let (before, had, now) = (
            full.drop_last(),
            without_request_slot(full.drop_last(), q),
            without_request_slot(full, q),
        );
        lemma_marks_without_request_slot(before, q);
        assert(marks_of(full).drop_last() =~= marks_of(before));
        assert forall|i: int| 0 <= i < now.len() implies (#[trigger] now[i]).position.request_slot
            != q && full.contains(now[i]) by {
            if i < had.len() {
                assert(now[i] == had[i] && before.contains(had[i]));
                assert(full[before.index_of(had[i])] == had[i]);
            } else {
                assert(full[full.len() - 1] == now[i]);
            }
        }
    }
    assert(marks_of_other_slots(marks_of(full), q) =~= marks_of(without_request_slot(full, q)));
}

/// The list of waiting pages, and the page ends that are noted in advance.
pub struct WaitingPages {
    list: VecDeque<WaitingPage>,
    /// The ends of the pages whose tokens are not judged yet.
    ahead: EndsAhead,
}

impl WaitingPages {
    /// The list and the noted ends are right for `pages`.
    pub closed spec fn right(self, pages: RequestSlotPages) -> bool {
        waiting_pages_match(pages, self.list@) && self.ahead.right(pages)
    }

    /// The waiting pages, the oldest first.
    pub closed spec fn waiting(self) -> Seq<WaitingPage> {
        self.list@
    }

    /// An empty list, for stores without a waiting mark.
    pub fn new(Ghost(pages): Ghost<RequestSlotPages>) -> (f: WaitingPages)
        requires
            pages.stores().marks().len() == 0,
        ensures
            f.right(pages),
    {
        proof {
            reveal(waiting_pages_match);
        }
        WaitingPages { list: VecDeque::new(), ahead: EndsAhead::new(Ghost(pages)) }
    }

    /// The page that has waited longest.
    pub fn first(&self, Ghost(pages): Ghost<RequestSlotPages>) -> (f: Option<WaitingPage>)
        requires
            self.right(pages),
        ensures
            f is None ==> (pages.stores().marks().len() == 0),
            f matches Some(f) ==> (pages.stores().marks().len() > 0 && waiting_page_matches(
                pages,
                pages.stores().marks()[0],
                f,
            )),
    {
        proof {
            reveal(waiting_pages_match);
        }
        let n = self.list.len();
        if n == 0 {
            None
        } else {
            Some(self.list[0])
        }
    }

    /// Removes the first page, after the stores removed it from their queue.
    pub fn pop_waiting_page(
        &mut self,
        Ghost(was): Ghost<RequestSlotPages>,
        Ghost(now): Ghost<RequestSlotPages>,
    )
        requires
            old(self).right(was) && was.stores().marks().len() > 0 && now.stores().marks()
                == was.stores().marks().drop_first() && steps_stay(was, now),
        ensures
            final(self).right(now),
    {
        let ghost had = self.list@;
        let _first = self.list.pop_front();
        proof {
            self.ahead.lemma_stays(was, now);
            reveal(waiting_pages_match);
            assert(self.list@ =~= had.drop_first());
            assert forall|i: int| 0 <= i < self.list@.len() implies waiting_page_matches(
                now,
                now.stores().marks()[i],
                #[trigger] self.list@[i],
            ) by {
                assert(waiting_page_matches(was, was.stores().marks()[i + 1], had[i + 1]));
                lemma_full_page_matches(was, now, was.stores().marks()[i + 1], had[i + 1]);
            }
        }
    }

    /// Adds a page at the end, after the stores added its mark to their queue.
    pub fn push_waiting(
        &mut self,
        f: WaitingPage,
        Ghost(was): Ghost<RequestSlotPages>,
        Ghost(now): Ghost<RequestSlotPages>,
    )
        requires
            old(self).right(was) && now.stores().marks() == was.stores().marks().push(f.position)
                && steps_stay(was, now) && waiting_page_matches(now, f.position, f),
        ensures
            final(self).right(now),
    {
        let ghost had = self.list@;
        self.list.push_back(f);
        proof {
            self.ahead.lemma_stays(was, now);
            reveal(waiting_pages_match);
            assert forall|i: int| 0 <= i < self.list@.len() implies waiting_page_matches(
                now,
                now.stores().marks()[i],
                #[trigger] self.list@[i],
            ) by {
                if i < had.len() {
                    assert(waiting_page_matches(was, was.stores().marks()[i], had[i]));
                    lemma_full_page_matches(was, now, was.stores().marks()[i], had[i]);
                }
            }
        }
    }

    /// The request at slot `q` is over: removes all its pages.
    pub fn left(
        &mut self,
        q: usize,
        Ghost(was): Ghost<RequestSlotPages>,
        Ghost(now): Ghost<RequestSlotPages>,
    )
        requires
            old(self).right(was) && now.stores().marks() == marks_of_other_slots(
                was.stores().marks(),
                q as int,
            ) && now.sizes() == was.sizes() && now.stores().request_slot_holders().len()
                == was.stores().request_slot_holders().len(),
            others_same(was, now, q as int),
        ensures
            final(self).right(now),
    {
        proof {
            reveal(others_same);
        }
        self.ahead.left(q, Ghost(was), Ghost(now));
        let ghost had = self.list@;
        let n = self.list.len();
        let mut i: usize = 0;
        proof {
            reveal(without_request_slot);
            assert(had.skip(0) + without_request_slot(had.take(0), q as int) =~= had);
        }
        while i < n
            invariant
                i <= n && n == had.len() && self.list@ == had.skip(i as int) + without_request_slot(
                    had.take(i as int),
                    q as int,
                ) && self.ahead.right(now),
            decreases n - i,
        {
            proof {
                reveal(others_same);
            }
            let ghost kept = without_request_slot(had.take(i as int), q as int);
            if let Some(f) = self.list.pop_front() {
                proof {
                    reveal(without_request_slot);
                    assert(f == had[i as int]);
                    assert(had.take(i + 1).drop_last() =~= had.take(i as int));
                    assert(self.list@ =~= had.skip(i + 1) + kept);
                }
                if f.position.request_slot != q {
                    self.list.push_back(f);
                    assert(self.list@ =~= had.skip(i + 1) + kept.push(f));
                }
            }
            i += 1;
        }
        proof {
            assert(had.take(n as int) =~= had);
            assert(self.list@ =~= without_request_slot(had, q as int));
            reveal(waiting_pages_match);
            lemma_marks_without_request_slot(had, q as int);
            let (a, b, now_l) = (was.stores().marks(), now.stores().marks(), self.list@);
            assert(a =~= marks_of(had)) by {
                assert forall|j: int| 0 <= j < had.len() implies a[j] == had[j].position by {
                    assert(waiting_page_matches(was, a[j], had[j]));
                }
            }
            assert(b == marks_of(now_l));
            assert forall|j: int| 0 <= j < now_l.len() implies waiting_page_matches(
                now,
                b[j],
                #[trigger] now_l[j],
            ) by {
                let k = had.index_of(now_l[j]);
                assert(had.contains(now_l[j]));
                assert(waiting_page_matches(was, a[k], had[k]));
                assert(b[j] == now_l[j].position);
                assert(without_request_slot(had, q as int)[j].position.request_slot != q);
                lemma_other_full_page_matches(was, now, q as int, a[k], had[k]);
            }
        }
    }

    /// Notes the page ends of the last `count` steps of request slot `q`, which were just submitted
    /// (`EndsAhead::note_page_ends`).
    pub fn note_page_ends(&mut self, x: &RequestSlotPages, q: usize, count: usize)
        requires
            old(self).right(*x) && x.inv() && q < x.stores().request_slot_holders().len(),
        ensures
            final(self).right(*x),
    {
        self.ahead.note_page_ends(x, q, count);
    }

    /// The number of the step at the end of page `p` of request slot `q` (`EndsAhead::find`).
    pub fn end_of(&mut self, q: usize, p: usize, Ghost(x): Ghost<RequestSlotPages>) -> (n: Option<
        u64,
    >)
        requires
            old(self).right(x),
        ensures
            final(self).right(x),
            n matches Some(n) ==> q < x.stores().request_slot_holders().len() && page_end_matches(
                x,
                q as int,
                EndAt { page: p, number: n },
            ),
    {
        self.ahead.find(q, p, Ghost(x))
    }

    /// **Only the first `n` steps of request slot `q` stay**, and all of these are judged
    /// (`EndsAhead::cut`). No waiting page ends after them.
    pub fn cut(
        &mut self,
        q: usize,
        n: usize,
        size: Option<usize>,
        Ghost(was): Ghost<RequestSlotPages>,
        Ghost(now): Ghost<RequestSlotPages>,
    )
        requires
            old(self).right(was) && now.stores().marks() == was.stores().marks(),
            now.sizes() == was.sizes() && now.stores().request_slot_holders().len()
                == was.stores().request_slot_holders().len() && others_same(was, now, q as int),
            size matches Some(size) ==> size == was.sizes()[0] && 0 < size,
            n == now.chain(q as int).len() <= was.chain(q as int).len() && now.chain(q as int)
                == was.chain(q as int).take(n as int),
            was.judged_to(q as int) <= now.judged_to(q as int) == n,
        ensures
            final(self).right(now),
    {
        proof {
            reveal(others_same);
        }
        self.ahead.cut(q, n, size, Ghost(was), Ghost(now));
        proof {
            reveal(waiting_pages_match);
            assert forall|i: int| 0 <= i < self.list@.len() implies waiting_page_matches(
                now,
                now.stores().marks()[i],
                #[trigger] self.list@[i],
            ) by {
                let m = was.stores().marks()[i];
                assert(waiting_page_matches(was, m, self.list@[i]));
                if m.request_slot != q {
                    lemma_other_full_page_matches(was, now, q as int, m, self.list@[i]);
                }
            }
        }
    }

    /// Every waiting page of a request slot is full of its judged steps.
    pub proof fn lemma_waits_below(self, x: RequestSlotPages, q: int)
        requires
            self.right(x),
        ensures
            waits_below(x, q, x.judged_to(q) as int),
    {
        reveal(waiting_pages_match);
        reveal(waits_below);
        assert forall|i: int|
            0 <= i < x.stores().marks().len() && (#[trigger] x.stores().marks()[i]).request_slot
                == q implies (x.stores().marks()[i].page_index + 1) * x.sizes()[0] <= x.judged_to(
            q,
        ) by {
            assert(waiting_page_matches(x, x.stores().marks()[i], self.list@[i]));
        }
    }

    /// The list stays right if the queue of marks is the same and no request slot lost a step or a
    /// judged step.
    pub proof fn lemma_stays(self, was: RequestSlotPages, now: RequestSlotPages)
        requires
            self.right(was) && now.stores().marks() == was.stores().marks() && steps_stay(was, now),
        ensures
            self.right(now),
    {
        self.ahead.lemma_stays(was, now);
        reveal(waiting_pages_match);
        {
            let (x, y) = (was, now);
            assert forall|i: int| 0 <= i < self.list@.len() implies waiting_page_matches(
                y,
                y.stores().marks()[i],
                #[trigger] self.list@[i],
            ) by {
                assert(waiting_page_matches(x, x.stores().marks()[i], self.list@[i]));
                lemma_full_page_matches(x, y, x.stores().marks()[i], self.list@[i]);
            }
        }
    }
}

/// **Queues the pages of request slot `q` that became full after its first `had` judged steps**,
/// each with the step at its end. `was`: the request slots before the tokens were judged, which may
/// have removed steps that were not judged; `full` is right for the request slots after that. A
/// page is passed over if the number of its last step is not known.
pub(super) fn queue_full_pages(
    x: &mut RequestSlotPages,
    full: &mut WaitingPages,
    q: usize,
    had: usize,
    Ghost(was): Ghost<RequestSlotPages>,
)
    requires
        was.inv() && old(x).inv() && old(full).right(*old(x)) && waits_below(
            was,
            q as int,
            had as int,
        ) && old(x).keeps_cache(was) && old(x).same_sizes(was),
        q < was.stores().request_slot_holders().len() && had == was.judged_to(q as int) && had
            <= old(x).judged_to(q as int) && was.stores().request_slot_holders()[q as int] is Some
            && old(x).stores().request_slot_holders()[q as int] is Some,
        // No copy brought the steps of this request slot: its open pages would then differ from
        // what the judged steps say.
        !was.moved(q as int) && !old(x).moved(q as int),
        // Only steps that ran are judged.
        old(x).judged_to(q as int) <= was.chain(q as int).len(),
        old(x).sizes() == was.sizes() && old(x).stores().marks() == was.stores().marks() && old(
            x,
        ).stores().last_invocations() == was.stores().last_invocations(),
        forall|e: int|
            0 <= e < was.stores().count() ==> #[trigger] old(x).stores().store(e)
                == was.stores().store(e),
        old(x).adds_no_state(was),
    ensures
        final(x).inv() && final(full).right(*final(x)) && final(x).keeps_cache(was)
            && final(x).same_sizes(was) && final(x).log() == old(x).log(),
        final(x).sizes() == was.sizes() && final(x).stores().last_invocations()
            == was.stores().last_invocations(),
        others_same(*old(x), *final(x), -1) && final(x).adds_no_state(was),
{
    proof {
        reveal(others_same);
    }
    let ghost judged = *x;
    proof {
        was.lemma_parts();
        judged.lemma_parts();
    }
    let Some((size, _near, back)) = x.reusable_prefix_shape() else {
        return;
    };
    proof {
        assert forall|e: int| 0 <= e < was.stores().count() implies #[trigger] was.sizes()[e]
            == size by {
            assert(e > 0 ==> x.store_window_within(e, back as int));
        }
    }
    let n = x.judged_step_count(q);
    let (mut p, end) = (had / size, whole_pages(n, size));
    proof {
        judged.lemma_open_is(0, q as int);
        judged.lemma_judged(q as int);
        assert(judged.stores().request_slot_holders()[q as int] is Some);
        // The pages of this request slot that wait already were full before.
        reveal(waits_below);
        assert forall|i: int|
            0 <= i < was.stores().marks().len() && (#[trigger] was.stores().marks()[i]).request_slot
                == q implies was.stores().marks()[i].page_index < p by {
            let k = was.stores().marks()[i].page_index + 1;
            lemma_div_by_multiple(k, size as int);
            lemma_div_is_ordered(k * size, had as int, size as int);
        }
    }
    while p < end
        invariant
            x.inv() && full.right(*x) && x.adds_no_state(was) && x.keeps_cache(was) && x.same_sizes(
                was,
            ) && x.log() == judged.log() && x.sizes() == was.sizes()
                && x.stores().last_invocations() == was.stores().last_invocations(),
            was.inv() && was.stores().inv() && x.stores().inv() && judged.stores().inv()
                && judged.inv() && q < was.stores().request_slot_holders().len()
                && was.stores().request_slot_holders()[q as int] is Some,
            x.stores().request_slot_holders() == judged.stores().request_slot_holders()
                && x.stores().count() == was.stores().count() && 0 < was.stores().count(),
            forall|e: int|
                0 <= e < was.stores().count() ==> #[trigger] x.stores().store(e)
                    == was.stores().store(e),
            forall|e: int| 0 <= e < was.stores().count() ==> #[trigger] was.sizes()[e] == size,
            0 < size && size == x.sizes()[0] && had == was.judged_to(q as int) && had / size <= p
                && end == n / size && end * size <= n && n == x.judged_to(q as int) && n
                <= was.chain(q as int).len(),
            judged == *old(x) && had <= n && others_same(judged, *x, -1)
                && judged.stores().request_slot_holders()[q as int] is Some,
            !was.moved(q as int) && !judged.moved(q as int) && n == judged.judged_to(q as int)
                && judged.sizes() == was.sizes() && judged.stores().count() == was.stores().count(),
            forall|e: int|
                0 <= e < was.stores().count() ==> #[trigger] judged.stores().store(e)
                    == was.stores().store(e),
            forall|i: int|
                0 <= i < x.stores().marks().len() && (#[trigger] x.stores().marks()[i]).request_slot
                    == q ==> x.stores().marks()[i].page_index < p,
        decreases end - p,
    {
        proof {
            reveal(others_same);
        }
        let at = PageToOffer { request_slot: q, page_index: p };
        proof {
            lemma_mul_inequality(p + 1, end as int, size as int);
            lemma_mul_is_distributive_add_other_way(size as int, p as int, 1);
            lemma_mul_nonnegative(p as int, size as int);
        }
        let Some(number) = full.end_of(q, p, Ghost(*x)) else {
            p += 1;
            continue;
        };
        let ghost before = *x;
        proof {
            // `judged` is the state right after the tokens were judged. Since then pages were
            // marked, and none moved.
            lemma_may_wait(was, judged, at);
            assert forall|e: int|
                0 <= e < before.stores().count() implies #[trigger] before.stores().may_wait(
                at,
                e,
            ) by {
                assert(judged.stores().may_wait(at, e));
                assert(before.stores().store(e) == was.stores().store(e) && judged.stores().store(e)
                    == was.stores().store(e));
            }
        }
        x.lend().queue_page_for_cache(at);
        proof {
            lemma_units_same(before.stores().units(), -1);
            x.lemma_lent(before);
            shared::lemma_same_cached(before.stores(), x.stores());
            shared::lemma_claims_stay(before.stores().units(), x.stores().units());
            x.lemma_same_backs(before);
            RequestSlotPages::lemma_sizes_twice(was, before, *x);
            x.lemma_keeps_by_log(before);
            RequestSlotPages::lemma_keeps_twice(was, before, *x);
            RequestSlotPages::lemma_no_state_twice(was, before, *x);
            assert(x.stores().last_invocations() == before.stores().last_invocations()) by {
                reveal(Stores::slots_unchanged_except);
            }
            x.lemma_parts();
            x.lemma_judged(q as int);
            lemma_same_steps(before, *x);
        }
        full.push_waiting(WaitingPage { position: at, number }, Ghost(before), Ghost(*x));
        p += 1;
    }
}

/// How many whole pages of `size` steps `n` steps fill.
pub(super) fn whole_pages(n: usize, size: usize) -> (k: usize)
    requires
        0 < size,
    ensures
        k == n / size && k * size <= n,
{
    proof {
        lemma_fundamental_div_mod(n as int, size as int);
        lemma_mul_is_commutative(size as int, n as int / size as int);
    }
    n / size
}

/// **A page that was not full of judged steps before and is full of them after belongs to its
/// request slot alone, in every store.** It was open before, so no one else had it, and only the
/// judging happened since. In a store that is read through a window it is still there, since no
/// page leaves before it is judged.
proof fn lemma_may_wait(was: RequestSlotPages, now: RequestSlotPages, m: PageToOffer)
    requires
        was.inv() && now.inv() && was.stores().inv() && now.stores().inv() && now.stores().count()
            == was.stores().count() && now.sizes() == was.sizes(),
        forall|e: int|
            0 <= e < was.stores().count() ==> #[trigger] now.stores().store(e)
                == was.stores().store(e),
        forall|e: int|
            0 <= e < was.stores().count() ==> #[trigger] was.sizes()[e] == was.sizes()[0],
        ({
            let (q, p) = (m.request_slot as int, m.page_index as int);
            &&& q < was.stores().request_slot_holders().len()
                == now.stores().request_slot_holders().len()
                && was.stores().request_slot_holders()[q] is Some
                && now.stores().request_slot_holders()[q] is Some
            &&& 0 < was.sizes()[0] && was.judged_to(q) / was.sizes()[0] <= p < now.judged_to(q)
                / was.sizes()[0] && now.judged_to(q) <= was.chain(q).len()
            &&& !was.moved(q) && !now.moved(q)
        }),
    ensures
        forall|e: int| 0 <= e < now.stores().count() ==> #[trigger] now.stores().may_wait(m, e),
{
    assert forall|e: int| 0 <= e < now.stores().count() implies #[trigger] now.stores().may_wait(
        m,
        e,
    ) by {
        lemma_may_wait_in(was, now, m, e);
    }
}

/// `lemma_may_wait` for store `e`.
proof fn lemma_may_wait_in(was: RequestSlotPages, now: RequestSlotPages, m: PageToOffer, e: int)
    requires
        was.inv() && now.inv() && was.stores().inv() && now.stores().inv() && 0 <= e
            < was.stores().count() == now.stores().count() && now.sizes() == was.sizes(),
        now.stores().store(e) == was.stores().store(e) && was.sizes()[e] == was.sizes()[0],
        ({
            let (q, p) = (m.request_slot as int, m.page_index as int);
            &&& q < was.stores().request_slot_holders().len()
                == now.stores().request_slot_holders().len()
                && was.stores().request_slot_holders()[q] is Some
                && now.stores().request_slot_holders()[q] is Some
            &&& 0 < was.sizes()[0] && was.judged_to(q) / was.sizes()[0] <= p < now.judged_to(q)
                / was.sizes()[0] && now.judged_to(q) <= was.chain(q).len()
            &&& !was.moved(q) && !now.moved(q)
        }),
    ensures
        now.stores().may_wait(m, e),
{
    let (q, p) = (m.request_slot as int, m.page_index as int);
    let size = was.sizes()[0] as int;
    let (a, b) = (was.stores(), now.stores());
    // Some steps are judged, so the request slot has steps, and it had them before the judging.
    now.lemma_judged(q);
    assert(now.judged_to(q) > 0) by {
        if now.judged_to(q) == 0 {
            lemma_div_is_ordered(0, 0, was.sizes()[0] as int);
            vstd::arithmetic::div_mod::lemma_div_basics(was.sizes()[0] as int);
        }
    }
    was.lemma_open_is(e, q);
    now.lemma_open_is(e, q);
    b.lemma_first(e, q);
    a.lemma_first(e, q);
    now.lemma_first(e, q);
    was.lemma_first(e, q);
    let (x, y, first) = (
        a.request_slot_holders()[q]->0,
        b.request_slot_holders()[q]->0,
        b.store(e).first(q) as int,
    );
    lemma_mul_is_distributive_add_other_way(size, first + x.first_open_pages[e], 1);
    lemma_mul_is_distributive_add_other_way(size, first + y.first_open_pages[e], 1);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        was.judged_to(q) as int,
        size,
        first + x.first_open_pages[e],
        was.judged_to(q) - (first + x.first_open_pages[e]) * size,
    );
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        now.judged_to(q) as int,
        size,
        first + y.first_open_pages[e],
        now.judged_to(q) - (first + y.first_open_pages[e]) * size,
    );
    a.lemma_request_slot(e, q);
    b.lemma_request_slot(e, q);
    reveal(holds_pages);
    let u = b.store(e).list(q)[p - first] as int;
    assert(a.store(e).pool().owner(u) == (PageOwner::SoleWriter { holder: x.holder_id }));
    assert(b.store(e).pool().owner(u).holders().contains(y.holder_id));
}

/// Each request slot keeps its steps, perhaps with more after them, and no fewer of them are
/// judged.
#[verifier::opaque]
pub open spec fn steps_stay(was: RequestSlotPages, now: RequestSlotPages) -> bool {
    &&& now.sizes() == was.sizes() && now.stores().request_slot_holders().len()
        == was.stores().request_slot_holders().len()
    &&& forall|q: int|
        0 <= q < was.stores().request_slot_holders().len() ==> #[trigger] was.judged_to(q)
            <= now.judged_to(q) <= now.chain(q).len() && was.chain(q).is_prefix_of(now.chain(q))
}

/// `steps_stay` holds if every request slot has the same steps and no fewer judged ones.
pub proof fn lemma_same_steps(was: RequestSlotPages, now: RequestSlotPages)
    requires
        now.inv() && now.sizes() == was.sizes() && now.stores().request_slot_holders().len()
            == was.stores().request_slot_holders().len(),
        forall|q: int|
            0 <= q < was.stores().request_slot_holders().len() ==> #[trigger] now.chain(q)
                == was.chain(q) && was.judged_to(q) <= now.judged_to(q),
    ensures
        steps_stay(was, now),
{
    reveal(steps_stay);
    assert forall|q: int|
        0 <= q < was.stores().request_slot_holders().len() implies #[trigger] was.judged_to(q)
        <= now.judged_to(q) <= now.chain(q).len() && was.chain(q).is_prefix_of(now.chain(q)) by {
        assert(now.chain(q) == was.chain(q));
        assert(was.chain(q) =~= now.chain(q).subrange(0, was.chain(q).len() as int));
        now.lemma_judged(q);
    }
}

/// `steps_stay` holds if request slot `q`, which had no steps, got some, and the others did not
/// change.
pub proof fn lemma_steps_began(was: RequestSlotPages, now: RequestSlotPages, q: int)
    requires
        was.inv() && now.inv() && now.sizes() == was.sizes()
            && now.stores().request_slot_holders().len()
            == was.stores().request_slot_holders().len(),
        was.chain(q).len() == 0,
        forall|p: int|
            0 <= p < was.stores().request_slot_holders().len() && p != q ==> (#[trigger] now.chain(
                p,
            )) == was.chain(p),
        forall|p: int|
            0 <= p < was.stores().request_slot_holders().len() && p != q
                ==> #[trigger] now.judged_to(p) == was.judged_to(p),
    ensures
        steps_stay(was, now),
{
    reveal(steps_stay);
    assert forall|p: int|
        0 <= p < was.stores().request_slot_holders().len() implies #[trigger] was.judged_to(p)
        <= now.judged_to(p) <= now.chain(p).len() && was.chain(p).is_prefix_of(now.chain(p)) by {
        was.lemma_judged(p);
        now.lemma_judged(p);
        if p != q {
            assert(now.chain(p) == was.chain(p) && now.judged_to(p) == was.judged_to(p));
        }
        assert(was.chain(p) =~= now.chain(p).subrange(0, was.chain(p).len() as int));
    }
}

/// The entry of a page still describes its mark if only another request slot changed.
proof fn lemma_other_full_page_matches(
    was: RequestSlotPages,
    now: RequestSlotPages,
    q: int,
    m: PageToOffer,
    f: WaitingPage,
)
    requires
        waiting_page_matches(was, m, f) && m.request_slot != q && now.sizes() == was.sizes()
            && now.stores().request_slot_holders().len()
            == was.stores().request_slot_holders().len(),
        others_same(was, now, q),
    ensures
        waiting_page_matches(now, m, f),
{
    reveal(others_same);
    assert(now.chain(m.request_slot as int) == was.chain(m.request_slot as int));
}

/// The entry of a page still describes its mark if the request slots kept their steps.
proof fn lemma_full_page_matches(
    was: RequestSlotPages,
    now: RequestSlotPages,
    m: PageToOffer,
    f: WaitingPage,
)
    requires
        waiting_page_matches(was, m, f) && steps_stay(was, now),
    ensures
        waiting_page_matches(now, m, f),
{
    reveal(steps_stay);
    let (n, q) = ((m.page_index + 1) * was.sizes()[0], m.request_slot as int);
    assert(0 < was.judged_to(q));
    assert(now.chain(q)[n - 1] == was.chain(q)[n - 1]);
}

} // verus!
#[cfg(test)]
mod tests {
    //! Which pages wait when another record is in flight behind the one that is judged.
    use super::{queue_full_pages, WaitingPages};
    use coral_collections::ragged::Ragged;
    use coral_runtime_table_checks::request_cells::RequestSlotPages;
    use vstd::prelude::*;

    /// Request slot 0 with ten pages of four steps each, before any step is submitted.
    fn request_slot_with_ten_pages() -> (RequestSlotPages, WaitingPages) {
        let mut x = RequestSlotPages::new(&[32], 2, 32, None, vec![4], vec![None]);
        assert!(x.try_assign_request_slot(0) && (0..10).all(|_| x.grow(0, 0)));
        (x, WaitingPages::new(Ghost::assume_new()))
    }

    /// Record `k` submits `count` steps in request slot 0, the last of which has the number `last`.
    fn submit_steps(
        x: &mut RequestSlotPages,
        full: &mut WaitingPages,
        k: u64,
        count: usize,
        last: u64,
    ) {
        x.launch(k, &[(0, last)], &[count], &mut vec![], Ghost::assume_new());
        full.note_page_ends(x, 0, count);
    }

    /// Judges the first `n` steps of request slot 0.
    fn judged(x: &mut RequestSlotPages, full: &mut WaitingPages, n: usize) {
        let had = x.judged_step_count(0);
        assert!(x.judge_to(0, n));
        queue_full_pages(x, full, 0, had, Ghost::assume_new());
    }

    /// The pages that wait, each with the number of its last step.
    fn waiting(full: &WaitingPages) -> Vec<(usize, u64)> {
        full.list
            .iter()
            .map(|f| (f.position.page_index, f.number))
            .collect()
    }

    #[test]
    fn a_page_waits_though_two_records_went_since() {
        let (mut x, mut full) = request_slot_with_ten_pages();
        // The step numbers of the three records have gaps, since other requests ran beside this
        // one.
        submit_steps(&mut x, &mut full, 1, 10, 109);
        submit_steps(&mut x, &mut full, 2, 4, 203);
        submit_steps(&mut x, &mut full, 3, 7, 306);
        assert_eq!(waiting(&full), []);
        judged(&mut x, &mut full, 10);
        assert_eq!(waiting(&full), [(0, 103), (1, 107)]);
        judged(&mut x, &mut full, 14);
        assert_eq!(waiting(&full), [(0, 103), (1, 107), (2, 201)]);
        judged(&mut x, &mut full, 21);
        assert_eq!(waiting(&full)[3..], [(3, 301), (4, 305)]);
    }

    /// A record with proposed tokens runs and only its first steps stay. The page that they fill
    /// waits, and a page that the rejected ones would have filled gets its end from the next
    /// record.
    #[test]
    fn the_pages_that_accepted_proposed_tokens_fill_wait() {
        let (mut x, mut full) = request_slot_with_ten_pages();
        submit_steps(&mut x, &mut full, 1, 6, 105);
        judged(&mut x, &mut full, 6);
        for (k, count, kept, last) in [(2, 7, 3, 206), (3, 4, 4, 303)] {
            let ends = Ragged::from_rows(&[&(0..count)
                .map(|j| last + 1 + j - count)
                .collect::<Vec<u64>>()]);
            x.launch_provisional_steps(
                k,
                &[0],
                &[count as usize],
                &ends,
                &mut vec![],
                Ghost::assume_new(),
            );
            full.note_page_ends(&x, 0, count as usize);
            let had = x.judged_step_count(0);
            assert!(x.judge_step_prefix(0, kept));
            full.cut(
                0,
                had + kept,
                x.reusable_prefix_shape().map(|c| c.0),
                Ghost::assume_new(),
                Ghost::assume_new(),
            );
            queue_full_pages(&mut x, &mut full, 0, had, Ghost::assume_new());
        }
        // Steps 6 to 8 are those of record 2 that stayed, 9 to 12 are record 3's.
        assert_eq!(waiting(&full), [(0, 103), (1, 201), (2, 302)]);
    }

    #[test]
    fn a_cancelled_request_leaves_no_end() {
        let (mut x, mut full) = request_slot_with_ten_pages();
        submit_steps(&mut x, &mut full, 1, 10, 109);
        judged(&mut x, &mut full, 6);
        assert_eq!(waiting(&full), [(0, 103)]);
        assert!(x.leave(0));
        full.left(0, Ghost::assume_new(), Ghost::assume_new());
        x.complete_records_through(1);
        assert!(x.try_assign_request_slot(0) && (0..3).all(|_| x.grow(0, 0)));
        submit_steps(&mut x, &mut full, 2, 9, 508);
        judged(&mut x, &mut full, 9);
        assert_eq!(waiting(&full), [(0, 503), (1, 507)]);
    }

    #[test]
    fn steps_taken_back_leave_no_end() {
        let (mut x, mut full) = request_slot_with_ten_pages();
        submit_steps(&mut x, &mut full, 1, 10, 109);
        full.ahead
            .cut(0, 7, Some(4), Ghost::assume_new(), Ghost::assume_new());
        assert_eq!(
            (
                full.end_of(0, 0, Ghost::assume_new()),
                full.end_of(0, 1, Ghost::assume_new())
            ),
            (Some(103), None)
        );
    }
}
