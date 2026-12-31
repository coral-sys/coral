//! **The free units are two by two different, and none of them is a unit that a request slot reads
//! or writes**: a record may write one for each of its rows beside the request slots' own.
use super::RecurrentStatePool;
use vstd::prelude::*;

verus! {

impl RecurrentStatePool {
    /// Two places of the stock have two units.
    pub proof fn lemma_stock_apart(self, i: int, j: int)
        requires
            self.inv() && 0 <= i < self.free_unit_count() && 0 <= j < self.free_unit_count() && i
                != j,
        ensures
            self.stock(i) != self.stock(j),
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        assert(self.free_ok(self.free@.len() - 1 - i) && self.free_ok(self.free@.len() - 1 - j));
    }

    /// A free unit is in no request slot's next words, also where the request slot has no state
    /// yet.
    pub proof fn lemma_stock_no_word(self, i: int, s: int)
        requires
            self.inv() && 0 <= i < self.free_unit_count() && self.is_allocated(s),
        ensures
            self.stock(i) != self.next_unit_words(s).read_unit && self.stock(i)
                != self.next_unit_words(s).write_unit,
    {
        reveal(RecurrentStatePool::core);
        reveal(RecurrentStatePool::list_entries_ok);
        assert(self.free_ok(self.free@.len() - 1 - i) && self.request_slot_unit_ok(s));
    }
}

} // verus!
