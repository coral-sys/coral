//! `places![x]`: inputs whose numbers decide where the kernel puts the other rows of the call, as
//! the experts that each row chose where a kernel sorts the rows by expert.
use crate::buffer::Buf;
use crate::contract::Builder;
#[cfg(verus_keep_ghost)]
use crate::contract::events_counted;
use crate::said::*;
use coral_plan_ir::data::*;
use vstd::prelude::*;

verus! {

impl Builder {
    /// Each input that shows `x` places other rows. Refused where none shows it, so the word stands
    /// behind the part that says the inputs.
    pub fn places(&mut self, x: Buf)
        ensures
            final(self).ok() ==> old(self).ok(),
            final(self).said() == (Said {
                places: old(self).said().places + inputs_in(
                    old(self).said().contract.inputs,
                    x,
                    old(self).said().contract.inputs.len(),
                ),
                ..old(self).said()
            }),
    {
        let mut found: Vec<u64> = Vec::new();
        let mut i = 0;
        proof {
            events_counted(self.contract);
        }
        while i < self.contract.inputs.len()
            invariant
                *self == *old(self),
                i <= self.contract.inputs@.len(),
                found@ == inputs_in(self.said().contract.inputs, x, i as nat),
            decreases self.contract.inputs.len() - i,
        {
            let cells = &self.contract.inputs[i].view.cells;
            proof {
                reveal(ContractData::den);
                reveal(ViewData::den);
            }
            if cells.len() > 0 && cells[0].buffer.0 == x.ix.0 {
                found.push(i as u64);
            }
            i += 1;
        }
        if found.len() == 0 {
            self.refuse("no input shows the buffer whose numbers place the other rows");
        }
        self.places.append(&mut found);
    }
}

} // verus!
