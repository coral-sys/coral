//! **A record without a batched request goes out** ([`Stores::launch_reads`]). It reads pages that
//! a request slot or the prefix cache holds, and none of them is given to anybody else before the
//! record is over. Such a record copies pages to another store, so it needs no request slot for
//! what it reads.
use super::*;

verus! {

impl Stores {
    /// **Record `record` goes out without a batched request.** `uses`: for each store the pages
    /// that it reads, each held by somebody. No request slot gets anything from it, and it names no
    /// unit of state.
    pub fn launch_reads(&mut self, record: u64, Ghost(uses): Ghost<Seq<Set<int>>>)
        requires
            old(self).inv() && record > old(self).last_invocations().0 && uses.len() == old(
                self,
            ).count(),
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> held_page(
                    old(self).store(e).pool(),
                    p,
                ),
        ensures
            final(self).inv() && final(self).last_invocations() == (
                record as nat,
                old(self).last_invocations().1,
            ) && final(self).request_slot_holders() == old(self).request_slot_holders()
                && final(self).marks() == old(self).marks(),
            final(self).count() == old(self).count() && final(self).next() == old(self).next(),
            forall|e: int, x: int|
                0 <= e < old(self).count() && 0 <= x < old(self).request_slot_holders().len()
                    ==> #[trigger] final(self).store(e).list(x) == old(self).store(e).list(x),
            forall|e: int, x: int|
                0 <= e < old(self).count() && 0 <= x < old(self).request_slot_holders().len()
                    ==> #[trigger] final(self).store(e).first(x) == old(self).store(e).first(x),
            forall|e: int|
                0 <= e < old(self).count() ==> rises(
                    old(self).store(e).pool(),
                    (#[trigger] final(self).store(e)).pool(),
                ),
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) ==> final(self).store(
                    e,
                ).pool().used(p) == record,
            forall|e: int, p: int|
                0 <= e < uses.len() && #[trigger] uses[e].contains(p) && !old(self).store(
                    e,
                ).pool().owner(p).holders().contains(cache_holder()) ==> final(self).store(
                    e,
                ).pool().last_write_of(p) == record,
            forall|e: int, p: int|
                0 <= e < old(self).count() && 0 <= p < old(self).store(e).pool().pages()
                    ==> #[trigger] final(self).store(e).pool().owner(p) == old(self).store(
                    e,
                ).pool().owner(p),
    {
        let ghost was = *self;
        self.pages_go(record, Ghost(uses));
        let ghost mid = *self;
        self.launched_invocation = record;
        proof {
            self.lemma_sent(was, mid, record, uses);
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use super::super::StateUnits;

    /// A page of the prefix cache that a record reads is not given to anybody else while the record
    /// runs, though the cache lets it go. It is free when the record is over.
    #[test]
    fn a_page_that_a_record_reads_waits_for_it() {
        let mut p = PagePool::new(1);
        let page = p.take(Ghost::assume_new()).expect("a page");
        assert!(p.keep(page, None, Ghost::assume_new()));
        p.let_go(page, Ghost::assume_new());
        p.launch(1, Ghost::assume_new());
        p.uncache(page);
        assert_eq!(
            (p.count_free_pages(), p.take(Ghost::assume_new())),
            (0, None)
        );
        p.done_with(1);
        assert_eq!(p.take(Ghost::assume_new()), Some(page));
    }

    /// The stores and the units take a record without a batched request, and count it like any
    /// other.
    #[test]
    fn a_record_without_a_row_is_counted() {
        for units in [None, Some((5, 0, 0))] {
            let mut s = Stores::new(&[4], 1, 4);
            let mut u = StateUnits::new(1, units);
            assert!(u.allocate(0, false));
            s.assign_request_slot(0);
            assert!(s.grow(0, 0));
            s.launch_reads(3, Ghost::assume_new());
            u.launch_reads(3);
            // The next record with a batched request has a larger number.
            let mut words = vec![];
            s.launch(4, &[(0, 7)], Ghost::assume_new());
            u.launch(4, &[(0, 7)], &mut words);
            s.finish_invocation_in_stores(4);
            u.finish(4);
            assert_eq!(s.free_pages_in(0), 3);
        }
    }
}
