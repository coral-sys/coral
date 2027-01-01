//! **What the end of a copy to a chip shows.** A copy has an event of its own, which is over when
//! the array holds its bytes there. It says so of that very array and of nothing else: not of a
//! step, and not of an array that the value holds since then.
//!
//! The copies are seen over in the order in which they were begun, so each is known by how many
//! were begun before it. The host's bytes of a copy stand beside its event and go with it
//! (`CopyBegun`), and that an array has come is said only by the named fact that its very own copy
//! was seen over (`own_has_come`).
use super::super::ids::DeviceValue;
use super::super::words::ArrayAsked;
#[cfg(verus_keep_ghost)]
use super::super::arrived::*;
#[cfg(verus_keep_ghost)]
use super::super::line::line_right;
#[cfg(verus_keep_ghost)]
use super::{copies_own, on_chip_in, slots_ok, values_in, way_in, ways_right};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::CallMade;
use super::{Arrival, Contents, OwnerHeld};
use coral_backend_compiled_driver::driver::ProgramDriver;
use vstd::prelude::*;

verus! {

impl<D: ProgramDriver> OwnerHeld<D> {
    /// While the copy that brings these bytes runs, as far as anybody saw: how many were begun
    /// before it.
    pub(super) fn not_come(&self, arrival: &Arrival) -> (r: Option<u64>)
        ensures
            r is None ==> !(arrival matches Arrival::Sent { nth } && nth
                >= self@.line.brought.seen),
    {
        match arrival {
            Arrival::Sent { nth } if *nth >= self.seen => Some(*nth),
            _ => None,
        }
    }

    /// Whether the copy that brings the bytes of `value` was seen over. Bytes that a step made are
    /// no yes here.
    pub fn has_come(&self, value: DeviceValue) -> (r: bool)
        requires
            self.wf(),
        ensures
            r ==> self.own_has_come(value),
    {
        proof {
            reveal(copies_own);
            reveal(values_in);
            reveal(ways_right);
        }
        let at = value.at as usize;
        if at >= self.slots.len() || self.slots[at].turn != value.turn {
            return false;
        }
        let Some(of) = &self.slots[at].value else {
            return false;
        };
        match &of.contents {
            Contents::Device { arrival: Arrival::Sent { nth }, .. } => *nth < self.seen,
            Contents::Device { .. } | Contents::Host(_) | Contents::Nothing => false,
        }
    }

    /// **What was seen over is the driver's word for this very array.**
    pub proof fn lemma_own_has_come(&self, calls: Seq<CallMade>, x: DeviceValue)
        requires
            self.wf(),
            line_right(calls, self@.line),
            self.own_has_come(x),
        ensures
            arrived(self@.owner(true, calls), x),
    {
        reveal(copies_own);
        reveal(values_in);
        reveal(slots_ok);
        reveal(ways_right);
        let v = self.slots@[x.at as int].value->0;
        let n = self.own_copy()[x];
        assert(way_in(v.contents, self@.line.brought));
        assert(self@.line.brought.all[n].array == held_as(self@.values[x]));
        assert(has_arrived(self@, x)) by {
            reveal(has_arrived);
        }
        lemma_has_arrived(calls, self@, x);
    }

    /// What the first copy that nobody saw arrive brings.
    pub fn first_asked(&self) -> Option<ArrayAsked> {
        if self.copies.len() > 0 {
            Some(self.copies[0].brings)
        } else {
            None
        }
    }

    /// The arrays that left their values while their copies ran, and may be freed now.
    pub fn free_after_copies(&mut self) -> (r: Vec<D::Array>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self)@ == old(self)@,
            final(self).own_copy() == old(self).own_copy(),
    {
        let mut free = Vec::new();
        let mut i: usize = 0;
        while i < self.left.len()
            invariant
                self.wf(),
                self@ == old(self)@,
                self.own_copy() == old(self).own_copy(),
            decreases self.left@.len() - i,
        {
            if self.left[i].nth < self.seen {
                let one = self.left.remove(i);
                if let Some(array) = self.after_steps(one.array) {
                    free.push(array);
                }
            } else {
                i += 1;
            }
        }
        free
    }
}

} // verus!
