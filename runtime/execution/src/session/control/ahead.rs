//! **The ends of the pages that a request fills, noted when its record is submitted**
//! ([`EndsAhead`]): for each page the number of the step that takes in its last token. The request
//! slots know only the step numbers of a request's last record. When the tokens of a record are
//! judged, its request may already have another record in flight, so the number is looked up here.
#[cfg(verus_keep_ghost)]
use super::full::{others_same, steps_stay};
use super::full::whole_pages;
use coral_collections::nested_lists::NestedLists;
use coral_runtime_request_state::request_cells::RequestSlotPages;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

/// The end of a page of some request slot.
#[derive(Clone, Copy)]
pub struct EndAt {
    /// The index of the page in the request slot's list.
    pub page: usize,
    /// The number of the step that takes in its last token.
    pub number: u64,
}

/// `f` is right for request slot `q`: the request there has that many steps, and the last step of
/// the page has that number.
// verus-lint: allow(no-new-open-spec): one page of one request slot
pub open spec fn page_end_matches(x: RequestSlotPages, q: int, f: EndAt) -> bool {
    let n = (f.page + 1) * x.sizes()[0];
    0 < n <= x.chain(q).len() && x.chain(q)[n - 1] == StepId(f.number as nat)
}

/// Each entry is right for its request slot.
#[verifier::opaque]
spec fn all_ahead(x: RequestSlotPages, l: NestedLists<EndAt>) -> bool {
    &&& l@.len() <= x.stores().request_slot_holders().len()
    &&& forall|q: int, i: int|
        0 <= q < l@.len() && 0 <= i < l@[q].len() ==> page_end_matches(x, q, #[trigger] l@[q][i])
}

/// `all_ahead` still holds if request slot `q` has only entries that it had before, and every other
/// request slot has the same entries.
proof fn lemma_fewer(x: RequestSlotPages, had: NestedLists<EndAt>, l: NestedLists<EndAt>, q: int)
    requires
        all_ahead(x, had) && l@.len() == had@.len() && 0 <= q < l@.len(),
        forall|a: int| 0 <= a < l@.len() && a != q ==> #[trigger] l@[a] == had@[a],
        forall|i: int| 0 <= i < l@[q].len() ==> had@[q].contains(#[trigger] l@[q][i]),
    ensures
        all_ahead(x, l),
{
    reveal(all_ahead);
    assert forall|a: int, i: int|
        0 <= a < l@.len() && 0 <= i < l@[a].len() implies page_end_matches(
        x,
        a,
        #[trigger] l@[a][i],
    ) by {
        if a == q {
            let k = had@[q].index_of(l@[q][i]);
            assert(had@[q].contains(l@[q][i]));
            assert(page_end_matches(x, q, had@[q][k]));
        } else {
            assert(l@[a] == had@[a]);
            assert(page_end_matches(x, a, had@[a][i]));
        }
    }
}

/// The ends of pages, by request slot, in the order of their steps.
pub struct EndsAhead {
    list: NestedLists<EndAt>,
}

impl EndsAhead {
    /// The entries are right for `pages`.
    pub closed spec fn right(self, pages: RequestSlotPages) -> bool {
        all_ahead(pages, self.list)
    }

    /// No ends.
    pub fn new(Ghost(pages): Ghost<RequestSlotPages>) -> (a: EndsAhead)
        ensures
            a.right(pages),
    {
        proof {
            reveal(all_ahead);
        }
        EndsAhead { list: NestedLists::new() }
    }

    /// The entries stay right while each request keeps its steps and only gets more.
    pub proof fn lemma_stays(self, was: RequestSlotPages, now: RequestSlotPages)
        requires
            self.right(was) && steps_stay(was, now),
        ensures
            self.right(now),
    {
        reveal(all_ahead);
        reveal(steps_stay);
        {
            let (x, y) = (was, now);
            assert forall|q: int, i: int|
                0 <= q < self.list@.len() && 0 <= i < self.list@[q].len() implies page_end_matches(
                y,
                q,
                #[trigger] self.list@[q][i],
            ) by {
                let f = self.list@[q][i];
                assert(page_end_matches(x, q, f));
                assert(x.judged_to(q) <= y.judged_to(q));
                assert(y.chain(q)[(f.page + 1) * x.sizes()[0] - 1] == x.chain(q)[(f.page + 1)
                    * x.sizes()[0] - 1]);
            }
        }
    }

    /// **Notes the ends of the pages that the last `count` steps of request slot `q` fill.** These
    /// steps were just submitted.
    pub fn note_page_ends(&mut self, x: &RequestSlotPages, q: usize, count: usize)
        requires
            old(self).right(*x) && x.inv() && q < x.stores().request_slot_holders().len(),
        ensures
            final(self).right(*x),
    {
        let Some((size, _near, _back)) = x.reusable_prefix_shape() else {
            return;
        };
        while self.list.lists() <= q
            invariant
                self.right(*x) && q < x.stores().request_slot_holders().len(),
            decreases q + 1 - self.list@.len(),
        {
            let ghost had = self.list;
            let _row = self.list.push_list();
            proof {
                reveal(all_ahead);
                assert forall|a: int, i: int|
                    0 <= a < self.list@.len() && 0 <= i
                        < self.list@[a].len() implies page_end_matches(
                    *x,
                    a,
                    #[trigger] self.list@[a][i],
                ) by {
                    assert(a < had@.len() && self.list@[a] == had@[a]);
                }
            }
        }
        let n = x.steps_of(q);
        let end = whole_pages(n, size);
        let mut p = if count <= n {
            (n - count) / size
        } else {
            0
        };
        while p < end
            invariant
                self.right(*x) && x.inv() && q < x.stores().request_slot_holders().len() && q
                    < self.list@.len(),
                0 < size && size == x.sizes()[0] && n == x.chain(q as int).len() && end * size <= n,
            decreases end - p,
        {
            proof {
                lemma_mul_inequality(p + 1, end as int, size as int);
                lemma_mul_is_distributive_add_other_way(size as int, p as int, 1);
                lemma_mul_nonnegative(p as int, size as int);
            }
            if let Some(number) = x.number_at(q, p * size + (size - 1)) {
                let f = EndAt { page: p, number };
                let ghost had = self.list;
                let _pushed = self.list.push(q, f);
                proof {
                    assert(page_end_matches(*x, q as int, f));
                    reveal(all_ahead);
                    assert forall|a: int, i: int|
                        0 <= a < self.list@.len() && 0 <= i
                            < self.list@[a].len() implies page_end_matches(
                        *x,
                        a,
                        #[trigger] self.list@[a][i],
                    ) by {
                        if a == q {
                            assert(self.list@[a] == had@[a].push(f));
                            if i < had@[a].len() {
                                assert(page_end_matches(*x, a, had@[a][i]));
                            }
                        } else {
                            assert(self.list@[a] == had@[a]);
                            assert(page_end_matches(*x, a, had@[a][i]));
                        }
                    }
                }
            }
            p += 1;
        }
    }

    /// **The number of the step at the end of page `p` of request slot `q`.** Pages are looked up
    /// in ascending order: the entries of this page and of all pages before it are removed.
    pub fn find(&mut self, q: usize, p: usize, Ghost(x): Ghost<RequestSlotPages>) -> (n: Option<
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
        loop
            invariant
                self.right(x),
            decreases
                    if q < self.list@.len() {
                        self.list@[q as int].len()
                    } else {
                        0
                    },
        {
            let f = *self.list.get(q, 0)?;
            proof {
                reveal(all_ahead);
                assert(page_end_matches(x, q as int, self.list@[q as int][0]));
            }
            if f.page > p {
                return None;
            }
            let ghost had = self.list;
            let _first = self.list.remove(q, 0);
            proof {
                assert forall|i: int|
                    0 <= i < self.list@[q as int].len() implies had@[q as int].contains(
                    #[trigger] self.list@[q as int][i],
                ) by {
                    assert(self.list@[q as int][i] == had@[q as int][i + 1]);
                }
                lemma_fewer(x, had, self.list, q as int);
            }
            if f.page == p {
                return Some(f.number);
            }
        }
    }

    /// **Keeps only the ends within the first `n` steps of request slot `q`**, and removes those of
    /// later pages. `size`: the steps of a page, if one store has them all.
    pub fn cut(
        &mut self,
        q: usize,
        n: usize,
        size: Option<usize>,
        Ghost(was): Ghost<RequestSlotPages>,
        Ghost(now): Ghost<RequestSlotPages>,
    )
        requires
            old(self).right(was) && now.sizes() == was.sizes()
                && now.stores().request_slot_holders().len()
                == was.stores().request_slot_holders().len() && others_same(was, now, q as int),
            size matches Some(size) ==> size == was.sizes()[0] && 0 < size,
            n == now.chain(q as int).len() <= was.chain(q as int).len() && now.chain(q as int)
                == was.chain(q as int).take(n as int),
        ensures
            final(self).right(now),
    {
        proof {
            reveal(others_same);
        }
        let ghost had = self.list;
        // If the length of a page is not known, no end can be kept.
        let end = match size {
            Some(size) => whole_pages(n, size),
            None => 0,
        };
        let mut i = match self.list.list(q) {
            Some(all) => all.len(),
            None => 0,
        };
        while i > 0
            invariant
                self.list@.len() == had@.len() && all_ahead(was, had) && now.sizes() == was.sizes()
                    && (size matches Some(size) ==> size == was.sizes()[0] && 0 < size && end * size
                    <= n) && (size is None ==> end == 0),
                n == now.chain(q as int).len() <= was.chain(q as int).len() && now.chain(q as int)
                    == was.chain(q as int).take(n as int),
                forall|a: int|
                    0 <= a < had@.len() && a != q ==> #[trigger] self.list@[a] == had@[a],
                i > 0 ==> q < had@.len(),
                q < had@.len() ==> i <= self.list@[q as int].len() && i <= had@[q as int].len(),
                forall|j: int|
                    0 <= j < i ==> #[trigger] self.list@[q as int][j] == had@[q as int][j],
                q < had@.len() ==> forall|j: int|
                    i <= j < self.list@[q as int].len() ==> page_end_matches(
                        now,
                        q as int,
                        #[trigger] self.list@[q as int][j],
                    ),
            decreases i,
        {
            i -= 1;
            let ghost before = self.list@[q as int];
            let f = match self.list.get(q, i) {
                Some(f) => *f,
                None => vstd::pervasive::unreached(),
            };
            let stays = f.page < end;
            proof {
                reveal(all_ahead);
                assert(before[i as int] == had@[q as int][i as int]);
                assert(page_end_matches(was, q as int, had@[q as int][i as int]));
                if stays {
                    lemma_mul_inequality(f.page + 1, end as int, size->0 as int);
                    lemma_mul_is_distributive_add_other_way(size->0 as int, f.page as int, 1);
                    lemma_mul_nonnegative(f.page as int, size->0 as int);
                    assert(page_end_matches(now, q as int, before[i as int]));
                }
            }
            if !stays {
                let _gone = self.list.remove(q, i);
                proof {
                    let l = self.list@[q as int];
                    assert forall|j: int| i <= j < l.len() implies page_end_matches(
                        now,
                        q as int,
                        #[trigger] l[j],
                    ) by {
                        assert(l[j] == before[j + 1]);
                    }
                    assert forall|j: int| 0 <= j < i implies #[trigger] l[j]
                        == had@[q as int][j] by {
                        assert(l[j] == before[j]);
                    }
                }
            }
        }
        proof {
            lemma_other_request_slots_stay_ahead(was, now, had, self.list, q as int);
        }
    }

    /// The request in slot `q` is over: removes all its ends.
    pub fn left(
        &mut self,
        q: usize,
        Ghost(was): Ghost<RequestSlotPages>,
        Ghost(now): Ghost<RequestSlotPages>,
    )
        requires
            old(self).right(was) && now.sizes() == was.sizes()
                && now.stores().request_slot_holders().len()
                == was.stores().request_slot_holders().len() && others_same(was, now, q as int),
        ensures
            final(self).right(now),
    {
        proof {
            reveal(others_same);
        }
        let ghost had = self.list;
        self.list.truncate(q, 0);
        proof {
            lemma_other_request_slots_stay_ahead(was, now, had, self.list, q as int);
        }
    }
}

/// After a change of request slot `q` alone, all entries are right if those of `q` are.
proof fn lemma_other_request_slots_stay_ahead(
    was: RequestSlotPages,
    now: RequestSlotPages,
    had: NestedLists<EndAt>,
    l: NestedLists<EndAt>,
    q: int,
)
    requires
        all_ahead(was, had) && l@.len() == had@.len() && now.sizes() == was.sizes()
            && now.stores().request_slot_holders().len()
            == was.stores().request_slot_holders().len() && others_same(was, now, q),
        forall|a: int| 0 <= a < l@.len() && a != q ==> #[trigger] l@[a] == had@[a],
        0 <= q < l@.len() ==> forall|i: int|
            0 <= i < l@[q].len() ==> page_end_matches(now, q, #[trigger] l@[q][i]),
    ensures
        all_ahead(now, l),
{
    reveal(others_same);
    reveal(all_ahead);
    assert forall|a: int, i: int|
        0 <= a < l@.len() && 0 <= i < l@[a].len() implies page_end_matches(
        now,
        a,
        #[trigger] l@[a][i],
    ) by {
        if a != q {
            assert(l@[a] == had@[a]);
            assert(page_end_matches(was, a, had@[a][i]));
            assert(now.chain(a) == was.chain(a));
        }
    }
}

} // verus!
