//! **The look at every owner of a session** (`Sides::look`): what each GPU's trusted records and
//! each host hold, at one moment. A caller has no part of the owners to offer: the sides have them
//! all since they were made (`Sides::lemma_every_registered_device`).
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seen::{all_of_session, world_is};
use coral_runtime_plugin::plugin::serving::seen::{look, DeviceRecordsSeen};

verus! {

impl<B: Backend> Sides<B> {
    /// What every owner of this session holds now. It asks each handle for its records
    /// (`records()`) and changes nothing.
    pub fn look(&self) -> (r: Tracked<DeviceRecordsSeen>)
        requires
            self.inv(),
        ensures
            world_is(DeviceRecordsSeen::says(&r@), self.sid(), self.devices(), self.hosts()),
    {
        proof {
            self.lemma_every_registered_device();
            assert(all_of_session(self.arena.sid(), self.devs@, self.hosts@)) by {
                reveal(all_of_session);
                assert forall|d: int| 0 <= d < self.devs@.len() implies (
                #[trigger] self.devs@[d]).wf() && self.devs@[d].view().sid == self.sid() by {
                    assert(self.dev_ok(self.devs@[d]));
                }
            }
        }
        look(&self.arena, self.devs.as_slice(), self.hosts.as_slice())
    }
}

} // verus!
