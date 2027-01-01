//! **Asking for the arrival of one value's bytes** (`copied`). The host's copy of them goes only
//! once their own copy to the chip was seen over.
use super::super::held::OwnerHeld;
use super::super::ids::DeviceValue;
#[cfg(verus_keep_ghost)]
use super::super::line::*;
use super::super::watch::Watch;
use super::super::words::OwnerEnd;
#[cfg(verus_keep_ghost)]
use super::super::arrived::*;
#[cfg(verus_keep_ghost)]
use super::super::did;
use super::{Calls, Until};
#[cfg(verus_keep_ghost)]
use super::{asked, grew, lemma_end_quiet, lemma_reads_stay, stands, view_of};
use coral_backend_compiled_driver::driver::ProgramDriver;
use vstd::prelude::*;

verus! {

impl<D: ProgramDriver, W: Watch> Calls<D, W> {
    /// Whether the copy of the bytes that `value` holds was seen over. The host's bytes of a copy
    /// went as it was. With `wait` it waits for that, for the limit at most, and an array that is
    /// late ends the owner.
    ///
    /// The copies are seen over from the first on, up to the value's own and no further.
    pub(in crate::own) fn copied(
        &mut self,
        held: &mut OwnerHeld<D>,
        value: DeviceValue,
        wait: bool,
    ) -> (r: Result<bool, OwnerEnd>)
        requires
            stands(*old(self), *old(held)),
        ensures
            r is Ok ==> asked(*old(self), *old(held), *final(self), *final(held)),
            r matches Ok(true) ==> final(held).own_has_come(value) && arrived(
                view_of(*final(self), *final(held)),
                value,
            ),
            r is Ok ==> forall|x: DeviceValue| #[trigger]
                old(held).own_has_come(x) ==> final(held).own_has_come(x),
            grew(*old(self), *final(self)),
    {
        let until = if wait {
            self.limit()
        } else {
            Until::Now
        };
        proof {
            lemma_quiet_none(self.driver.calls(), did::<D>());
        }
        while !held.has_come(value)
            invariant
                asked(*old(self), *old(held), *self, *held),
                grew(*old(self), *self),
                held.own_copy() == old(held).own_copy(),
                held@.line.brought.seen >= old(held)@.line.brought.seen,
            ensures
                held.own_has_come(value),
            decreases held@.line.copies.len(),
        {
            let ghost (calls, h) = (self.driver.calls(), held@);
            let Some(first) = held.first_copy() else {
                // Nothing was sent for it.
                return Ok(false);
            };
            match self.event_over(first, &until)? {
                Ok(true) => {},
                Ok(false) => {
                    if wait {
                        return Err(OwnerEnd::CopyLate(held.first_asked()));
                    }
                    return Ok(false);
                },
                Err(why) => return Err(OwnerEnd::CopyFailed { array: held.first_asked(), why }),
            }
            held.copy_over();
            let arrays = held.free_after_copies();
            proof {
                lemma_end_quiet::<D>(
                    old(self).driver.calls(),
                    calls,
                    self.driver.calls(),
                    h.line.copies[0],
                );
                lemma_copy_over(calls, h.line);
                lemma_reads_stay(calls, self.driver.calls(), h, held@);
            }
            self.free_all(arrays)?;
        }
        proof {
            held.lemma_own_has_come(self.driver.calls(), value);
        }
        Ok(true)
    }
}

} // verus!
