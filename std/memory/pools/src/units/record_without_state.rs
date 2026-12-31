//! **A record that names no unit** ([`RecurrentStatePool::record_without_state`]): the units learn
//! its number, and nothing else of them moves.
use super::*;

verus! {

impl RecurrentStatePool {
    /// Record `record` goes out without a batched request, so it reads no state and writes none.
    pub fn record_without_state(&mut self, record: u64)
        requires
            old(self).inv() && record > old(self).launched(),
        ensures
            final(self).inv() && final(self).launched() == record && final(self).ended() == old(
                self,
            ).ended() && final(self).same_offers(*old(self)),
            final(self).unchanged_except(*old(self), -1) && final(self).no_state_new(
                *old(self),
                -1,
            ),
    {
        let ghost was = *self;
        self.tell(record);
        proof {
            let (a, b) = (was.lists(), self.lists());
            assert(b == (Lists { launched: record as nat, ..a }));
            assert(a.own == b.own && a.reads == b.reads && a.begun == b.begun && a.last == b.last
                && a.spare == b.spare && a.unit == b.unit && a.most == b.most && a.ended
                == b.ended);
            reveal(RecurrentStatePool::unchanged_except);
            reveal(RecurrentStatePool::no_state_new);
            assert forall|t: int|
                0 <= t < was.request_slots() implies #[trigger] self.slot_unchanged(was, t) by {
                reveal(RecurrentStatePool::same_unjudged_units);
            }
        }
    }
}

} // verus!
