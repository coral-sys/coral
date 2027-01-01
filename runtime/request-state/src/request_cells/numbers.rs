//! **The number of each request slot's list** ([`ListNumbers`]). A list keeps its number while it
//! grows. One that becomes another list gets a number that no other list of the session ever had,
//! in any store. A step gives the numbers with its lists (`BatchPages::marks`). A block table keeps
//! the numbers that it was last sent for, and does not look at the pages that a list had when it
//! was sent under the same number.
//!
//! A ghost token (`ListVoucher`) says what a number stands for: which page has which place in its
//! list. Each place is entered once in the issuer's map, and no entry is ever removed. So a table
//! needs to know nothing of the request slots, nor of what happened in between: it has the voucher
//! of its last step, the new step brings its own, and two vouchers of one issuer agree
//! (`lemma_vouchers_agree`).
use coral_runtime_table_checks::staged_facts::record_cells::ListVoucher;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::list_recorded;
#[cfg(verus_keep_ghost)]
use coral_collections::row_major::{lemma_cell_unique, lemma_row_inside};
use coral_memory_pools::request_slots::Stores;
use vstd::prelude::*;
use vstd::resource::map::GhostMapAuth;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

verus! {

/// The number of each list, and the issuer of the numbers.
pub(super) struct ListNumbers {
    /// By store and request slot. 0: the list has no number, because it never moved or because the
    /// numbers ran out, and every step looks at all of its pages. Empty: the number of places
    /// overflows, so no list has a number.
    current_numbers: Vec<u64>,
    stores: usize,
    request_slots: usize,
    /// The last number that was given.
    last: u64,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    issuer: Tracked<GhostMapAuth<(u64, int), u32>>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs read it"))]
    voucher: Tracked<ListVoucher>,
}

/// The two states have the same lists, except for that of request slot `q` in store `e`.
// verus-lint: allow(no-new-open-spec): one sentence over two states' lists
pub(super) open spec fn lists_but(was: Stores, now: Stores, e: int, q: int) -> bool {
    &&& was.count() == now.count() && was.request_slot_holders().len()
        == now.request_slot_holders().len()
    &&& forall|d: int, x: int|
        0 <= d < was.count() && 0 <= x < was.request_slot_holders().len() && (d != e || x != q)
            ==> #[trigger] now.store(d).list(x) == was.store(d).list(x)
}

/// The entries of the list `list` of number `k`: each page at its place.
spec fn entries(k: u64, list: Seq<u32>) -> Map<(u64, int), u32>
    decreases list.len(),
{
    if list.len() == 0 {
        Map::empty()
    } else {
        entries(k, list.drop_last()).insert((k, list.len() - 1), list.last())
    }
}

/// The entries are the places of the list, and no others.
proof fn lemma_entries(k: u64, list: Seq<u32>)
    ensures
        forall|x: (u64, int)| #[trigger]
            entries(k, list).contains_key(x) <==> x.0 == k && 0 <= x.1 < list.len(),
        forall|j: int| 0 <= j < list.len() ==> entries(k, list)[(k, j)] == #[trigger] list[j],
    decreases list.len(),
{
    if list.len() > 0 {
        let before = list.drop_last();
        lemma_entries(k, before);
        assert forall|x: (u64, int)| #[trigger]
            entries(k, list).contains_key(x) <==> x.0 == k && 0 <= x.1 < list.len() by {
            assert(entries(k, before).contains_key(x) <==> x.0 == k && 0 <= x.1 < before.len());
            assert(x == (x.0, x.1));
        }
        assert forall|j: int| 0 <= j < list.len() implies entries(k, list)[(k, j)]
            == #[trigger] list[j] by {
            if j < before.len() {
                assert(before[j] == list[j]);
            }
        }
    }
}

impl ListNumbers {
    /// Who gives the numbers.
    pub(super) closed spec fn issuer(self) -> Loc {
        self.issuer@.id()
    }

    /// What each number that was ever given stands for: which page is at which place of its list.
    pub(super) closed spec fn listed(self) -> Map<(u64, int), u32> {
        self.issuer@@
    }

    /// The number of the list of request slot `q` in store `e`.
    spec fn at(self, e: int, q: int) -> u64 {
        if self.current_numbers@.len() > 0 {
            self.current_numbers@[e * self.request_slots + q]
        } else {
            0
        }
    }

    /// **Each number that a list has stands for that list**, and for no place after its end, except
    /// for the lists of `but`, which are about to get a new one. No two lists have the same number,
    /// the voucher has all that was entered, and nothing is entered for a number that was not given
    /// yet.
    spec fn right_but(self, s: Stores, but: spec_fn(int, int) -> bool) -> bool {
        &&& self.current_numbers@.len() == 0 || self.current_numbers@.len() == self.stores
            * self.request_slots
        &&& self.stores == s.count() && self.request_slots == s.request_slot_holders().len()
        &&& self.voucher@.id() == self.issuer@.id() && self.voucher@@ == self.issuer@@
        &&& forall|x: (u64, int)| #[trigger] self.issuer@@.contains_key(x) ==> x.0 <= self.last
        &&& forall|e: int, q: int|
            #![trigger self.at(e, q)]
            0 <= e < self.stores && 0 <= q < self.request_slots ==> self.at(e, q) <= self.last
        &&& forall|e: int, q: int, d: int, x: int|
            #![trigger self.at(e, q), self.at(d, x)]
            0 <= e < self.stores && 0 <= q < self.request_slots && 0 <= d < self.stores && 0 <= x
                < self.request_slots && self.at(e, q) == self.at(d, x) && self.at(e, q) != 0 ==> e
                == d && q == x
        &&& forall|e: int, q: int|
            #![trigger self.at(e, q)]
            0 <= e < self.stores && 0 <= q < self.request_slots && self.at(e, q) != 0 && !but(e, q)
                ==> self.stands_for(self.at(e, q), s.store(e).list(q))
    }

    /// The number `k` stands for `list`: its pages are entered, and nothing after them.
    #[verifier::opaque]
    spec fn stands_for(self, k: u64, list: Seq<u32>) -> bool {
        list_recorded(self.issuer@@, k, list) && forall|j: int| #[trigger]
            self.issuer@@.contains_key((k, j)) ==> 0 <= j < list.len()
    }

    /// Entries for other numbers do not change what `k` stands for.
    proof fn lemma_stands_on(self, was: ListNumbers, k: u64, list: Seq<u32>)
        requires
            was.stands_for(k, list),
            forall|j: int| #[trigger]
                self.issuer@@.contains_key((k, j)) == was.issuer@@.contains_key((k, j)),
            forall|j: int|
                was.issuer@@.contains_key((k, j)) ==> #[trigger] self.issuer@@[(k, j)]
                    == was.issuer@@[(k, j)],
        ensures
            self.stands_for(k, list),
    {
        reveal(ListNumbers::stands_for);
        reveal(list_recorded);
        assert forall|j: int| 0 <= j < list.len() implies self.issuer@@.contains_pair(
            (k, j),
            #[trigger] list[j],
        ) by {
            assert(was.issuer@@.contains_pair((k, j), list[j]));
        }
    }

    /// Every list's number stands for it.
    #[verifier::opaque]
    pub(super) closed spec fn right(self, s: Stores) -> bool {
        self.right_but(s, |e: int, q: int| false)
    }

    /// If no list changed, the numbers need not change either.
    pub(super) proof fn lemma_same_lists(self, was: Stores, now: Stores)
        requires
            self.right(was) && lists_but(was, now, -1, -1),
        ensures
            self.right(now),
    {
        reveal(ListNumbers::right);
    }

    /// No list has a number yet.
    pub(super) fn new(stores: usize, request_slots: usize, Ghost(s): Ghost<Stores>) -> (v:
        ListNumbers)
        requires
            stores == s.count() && request_slots == s.request_slot_holders().len(),
        ensures
            v.right(s),
    {
        let now: Vec<u64> = match stores.checked_mul(request_slots) {
            Some(n) => vec![0; n],
            None => Vec::new(),
        };
        let tracked (issuer, none) = GhostMapAuth::<(u64, int), u32>::new(Map::empty());
        let tracked voucher = none.persist();
        let v = ListNumbers {
            current_numbers: now,
            stores,
            request_slots,
            last: 0,
            issuer: Tracked(issuer),
            voucher: Tracked(voucher),
        };
        proof {
            reveal(ListNumbers::right);
            assert forall|e: int, q: int|
                0 <= e < stores && 0 <= q < request_slots implies #[trigger] v.at(e, q) == 0 by {
                lemma_row_inside(e, stores as int, request_slots as int);
            }
        }
        v
    }

    /// The number of the list that request slot `q` has in store `e`, or 0.
    pub(super) fn number_of(&self, e: usize, q: usize, Ghost(s): Ghost<Stores>) -> (k: u64)
        requires
            self.right(s) && e < s.count() && q < s.request_slot_holders().len(),
        ensures
            k != 0 ==> list_recorded(self.listed(), k, s.store(e as int).list(q as int)),
    {
        proof {
            reveal(ListNumbers::right);
            lemma_row_inside(e as int, self.stores as int, self.request_slots as int);
        }
        if self.current_numbers.is_empty() {
            return 0;
        }
        let n = self.current_numbers.len();
        assert(e * self.request_slots + self.request_slots <= n);
        let k = self.current_numbers[e * self.request_slots + q];
        proof {
            assert(k == self.at(e as int, q as int));
            reveal(ListNumbers::stands_for);
        }
        k
    }

    /// The issuer's voucher for every number that it gave.
    pub(super) fn copy_voucher(&self, Ghost(s): Ghost<Stores>) -> (v: Tracked<ListVoucher>)
        requires
            self.right(s),
        ensures
            v@.id() == self.issuer() && v@@ == self.listed(),
    {
        proof {
            reveal(ListNumbers::right);
        }
        Tracked(self.voucher.borrow().duplicate())
    }

    /// Gives the list of request slot `q` in store `e` a new number. It is then no longer one of
    /// the lists `but` that wait for one.
    fn renew(
        &mut self,
        e: usize,
        q: usize,
        Ghost(s): Ghost<Stores>,
        Ghost(but): Ghost<spec_fn(int, int) -> bool>,
    )
        requires
            old(self).right_but(s, but) && e < s.count() && q < s.request_slot_holders().len(),
        ensures
            final(self).right_but(s, |d: int, x: int| but(d, x) && (d != e || x != q)),
            final(self).issuer() == old(self).issuer() && final(self).stores == old(self).stores,
    {
        let ghost was = *self;
        proof {
            lemma_row_inside(e as int, self.stores as int, self.request_slots as int);
        }
        if self.current_numbers.is_empty() {
            return;
        }
        let n = self.current_numbers.len();
        assert(e * self.request_slots + self.request_slots <= n);
        let i = e * self.request_slots + q;
        // No session lives long enough to reach the last number. After it, a list that moves has
        // none.
        let k = if self.last < u64::MAX {
            self.last + 1
        } else {
            0
        };
        self.current_numbers.set(i, k);
        if k != 0 {
            self.last = k;
            proof {
                let ghost list = s.store(e as int).list(q as int);
                lemma_entries(k, list);
                assert(was.issuer@@.dom().disjoint(entries(k, list).dom()));
                let tracked more = self.issuer.borrow_mut().insert_map(entries(k, list));
                self.voucher.borrow_mut().combine(more.persist());
                assert(self.voucher@@ == self.issuer@@);
                assert(self.stands_for(k, list)) by {
                    reveal(ListNumbers::stands_for);
                    reveal(list_recorded);
                    assert forall|j: int| 0 <= j < list.len() implies self.issuer@@.contains_pair(
                        (k, j),
                        #[trigger] list[j],
                    ) by {
                        assert(entries(k, list).contains_key((k, j)));
                    }
                    assert forall|j: int| #[trigger] self.issuer@@.contains_key((k, j)) implies 0
                        <= j < list.len() by {
                        assert(!was.issuer@@.contains_key((k, j)));
                        assert(entries(k, list).contains_key((k, j)));
                    }
                }
            }
        }
        proof {
            assert forall|d: int, x: int|
                0 <= d < self.stores && 0 <= x < self.request_slots implies #[trigger] self.at(d, x)
                == if d == e && x == q {
                k
            } else {
                was.at(d, x)
            } by {
                lemma_row_inside(d, self.stores as int, self.request_slots as int);
                if d * self.request_slots + x == i {
                    lemma_cell_unique(d, x, e as int, q as int, self.request_slots as int);
                }
            }
            // The new number is greater than every older one, so what the others stand for is as it
            // was.
            assert forall|x: (u64, int)| #[trigger] self.issuer@@.contains_key(x) implies x.0
                <= self.last by {
                if x.0 != k {
                    assert(was.issuer@@.contains_key(x));
                }
            }
            assert forall|d: int, x: int|
                #![trigger self.at(d, x)]
                0 <= d < self.stores && 0 <= x < self.request_slots && self.at(d, x) != 0 && !(but(
                    d,
                    x,
                ) && (d != e || x != q)) implies self.stands_for(
                self.at(d, x),
                s.store(d).list(x),
            ) by {
                if d != e || x != q {
                    self.lemma_stands_on(was, was.at(d, x), s.store(d).list(x));
                }
            }
        }
    }

    /// **The list of request slot `q` in store `e` has one page more at its end**, and no other
    /// list moved. It keeps its number, and the page is entered at its place. So a list that grows
    /// costs a step nothing here. A list that had no number gets one.
    pub(super) fn record_growth(
        &mut self,
        e: usize,
        q: usize,
        Ghost(was): Ghost<Stores>,
        Ghost(now): Ghost<Stores>,
    )
        requires
            old(self).right(was) && lists_but(was, now, e as int, q as int) && e < now.count() && q
                < now.request_slot_holders().len(),
            was.store(e as int).list(q as int).is_prefix_of(now.store(e as int).list(q as int)),
            now.store(e as int).list(q as int).len() == was.store(e as int).list(q as int).len()
                + 1,
        ensures
            final(self).right(now) && final(self).issuer() == old(self).issuer(),
    {
        proof {
            reveal(ListNumbers::right);
            lemma_row_inside(e as int, self.stores as int, self.request_slots as int);
        }
        if self.current_numbers.is_empty() {
            return;
        }
        let n = self.current_numbers.len();
        assert(e * self.request_slots + self.request_slots <= n);
        let k = self.current_numbers[e * self.request_slots + q];
        assert(k == self.at(e as int, q as int));
        if k == 0 {
            self.moved(e, q, Ghost(was), Ghost(now));
            return;
        }
        proof {
            let ghost o = *self;
            let (list, more) = (
                was.store(e as int).list(q as int),
                now.store(e as int).list(q as int),
            );
            let at = (k, list.len() as int);
            assert(!o.issuer@@.contains_key(at)) by {
                reveal(ListNumbers::stands_for);
                assert(o.stands_for(k, list));
            }
            let tracked entry = self.issuer.borrow_mut().insert(at, more.last());
            self.voucher.borrow_mut().combine_points_to(entry.persist());
            assert(self.voucher@@ == self.issuer@@);
            assert(self.stands_for(k, more)) by {
                reveal(ListNumbers::stands_for);
                reveal(list_recorded);
                assert forall|j: int| 0 <= j < more.len() implies self.issuer@@.contains_pair(
                    (k, j),
                    #[trigger] more[j],
                ) by {
                    if j < list.len() {
                        assert(o.issuer@@.contains_pair((k, j), list[j]));
                    }
                }
                assert forall|j: int| #[trigger] self.issuer@@.contains_key((k, j)) implies 0 <= j
                    < more.len() by {
                    if j != list.len() {
                        assert(o.issuer@@.contains_key((k, j)));
                    }
                }
            }
            assert forall|d: int, x: int|
                0 <= d < self.stores && 0 <= x < self.request_slots implies #[trigger] self.at(d, x)
                == o.at(d, x) by {}
            assert forall|d: int, x: int|
                #![trigger self.at(d, x)]
                0 <= d < self.stores && 0 <= x < self.request_slots && self.at(d, x)
                    != 0 implies self.stands_for(self.at(d, x), now.store(d).list(x)) by {
                if d != e || x != q {
                    assert(o.at(d, x) != k);
                    self.lemma_stands_on(o, o.at(d, x), now.store(d).list(x));
                }
            }
        }
    }

    /// **The list of request slot `q` in store `e` became another one**, and no other moved.
    pub(super) fn moved(
        &mut self,
        e: usize,
        q: usize,
        Ghost(was): Ghost<Stores>,
        Ghost(now): Ghost<Stores>,
    )
        requires
            old(self).right(was) && lists_but(was, now, e as int, q as int) && e < now.count() && q
                < now.request_slot_holders().len(),
        ensures
            final(self).right(now) && final(self).issuer() == old(self).issuer(),
    {
        let ghost but = |d: int, x: int| d == e && x == q;
        proof {
            reveal(ListNumbers::right);
            assert(self.right_but(now, but));
        }
        self.renew(e, q, Ghost(now), Ghost(but));
    }

    /// **The lists of request slot `q` became others** in every store, and those of no other
    /// request slot did.
    pub(super) fn moved_all(
        &mut self,
        q: usize,
        Ghost(was): Ghost<Stores>,
        Ghost(now): Ghost<Stores>,
    )
        requires
            old(self).right(was) && was.count() == now.count() && was.request_slot_holders().len()
                == now.request_slot_holders().len() && q < now.request_slot_holders().len(),
            forall|d: int, x: int|
                0 <= d < was.count() && 0 <= x < was.request_slot_holders().len() && x != q
                    ==> #[trigger] now.store(d).list(x) == was.store(d).list(x),
        ensures
            final(self).right(now) && final(self).issuer() == old(self).issuer(),
    {
        let mut e: usize = 0;
        proof {
            reveal(ListNumbers::right);
            assert(self.right_but(now, |d: int, x: int| x == q && d >= 0));
        }
        while e < self.stores
            invariant
                self.right_but(now, |d: int, x: int| x == q && d >= e) && e <= self.stores
                    == now.count() && q < now.request_slot_holders().len(),
                self.issuer() == old(self).issuer(),
            decreases now.count() - e,
        {
            let ghost but = |d: int, x: int| x == q && d >= e;
            self.renew(e, q, Ghost(now), Ghost(but));
            assert(self.right_but(now, |d: int, x: int| x == q && d >= e + 1));
            e += 1;
        }
        proof {
            reveal(ListNumbers::right);
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::ListNumbers;
    use vstd::prelude::Ghost;

    fn numbers(v: &ListNumbers) -> Vec<u64> {
        (0..2)
            .flat_map(|e| (0..3).map(move |q| (e, q)))
            .map(|(e, q)| v.number_of(e, q, Ghost::assume_new()))
            .collect()
    }

    /// A list that becomes another one gets a number that no list had before. Once the numbers have
    /// run out it gets none. A list that grows keeps its number, and gets one if it had none.
    #[test]
    fn a_list_that_moves_gets_a_number_that_none_had() {
        let mut v = ListNumbers::new(2, 3, Ghost::assume_new());
        assert_eq!(numbers(&v), [0; 6]);
        v.moved_all(2, Ghost::assume_new(), Ghost::assume_new());
        v.moved_all(0, Ghost::assume_new(), Ghost::assume_new());
        assert_eq!(numbers(&v), [3, 0, 1, 4, 0, 2]);
        v.moved(1, 2, Ghost::assume_new(), Ghost::assume_new());
        assert_eq!(numbers(&v), [3, 0, 1, 4, 0, 5]);
        v.record_growth(0, 2, Ghost::assume_new(), Ghost::assume_new());
        assert_eq!(numbers(&v), [3, 0, 1, 4, 0, 5], "a list that grows");
        v.record_growth(0, 1, Ghost::assume_new(), Ghost::assume_new());
        assert_eq!(
            numbers(&v),
            [3, 6, 1, 4, 0, 5],
            "and one that had no number"
        );
        v.last = u64::MAX - 1;
        v.moved(1, 2, Ghost::assume_new(), Ghost::assume_new());
        v.moved(0, 0, Ghost::assume_new(), Ghost::assume_new());
        assert_eq!(numbers(&v), [0, 6, 1, 4, 0, u64::MAX]);
    }
}
