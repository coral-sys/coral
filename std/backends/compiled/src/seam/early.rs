//! The weights go to the chips before the first launch, as the handle does it: an upload sends what
//! is whole by it, and the first wait after the uploads is over only when all of that has come.
//! What is sent, and when the host gives its bytes up, is in `memory/launch/early.rs`.
//!
//! **A fault here is of no call.** The upload in which a send fails has done its own work, so it
//! says yes. The handle has ended with the driver's words, and the next call on it, whichever it
//! is, is refused with them.
//!
//! **That everything is on the chips before the first request is tested, not proved. Proved is that
//! no byte of the memory becomes wrong by sending early.**
//!
//! Nothing of this is in the log: no program runs, and the traits speak of the same handle before
//! and after ([`CompiledDevice::sent_early`]).
#[cfg(verus_keep_ghost)]
use super::asks::*;
#[cfg(verus_keep_ghost)]
use super::line::line_goes_on;
use super::memory::RangeContents;
use super::stopped::CallStopped;
use super::{CompiledDevice, CompiledLaunch};
#[cfg(verus_keep_ghost)]
use crate::own::did;
use crate::own::DeviceOwner;
#[cfg(verus_keep_ghost)]
use crate::own::view::quiet;
use coral_backend_compiled_driver::driver::ProgramDriver;
use coral_backend_compiled_records::device_story::DeviceStory;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{kept, same_handle};
use vstd::prelude::*;

verus! {

/// Sends early over the story that lends the owner. The book is the same one afterwards.
fn send_early<D: ProgramDriver>(
    story: &mut DeviceStory<DeviceOwner<D>>,
    memory: &mut RangeContents,
    came: Option<(u64, u64)>,
) -> (r: Result<(), CallStopped>)
    requires
        can_ask(*old(story), *old(memory)),
    ensures
        asked_on(*old(story), *final(story)),
        final(memory).told().map.allocations == old(memory).told().map.allocations,
        r is Ok ==> asked_well(*old(story), *old(memory), *final(story), *final(memory)),
{
    let ghost (before, had) = (*story, *memory);
    proof {
        reveal(can_ask);
        had.lemma_on_dev(before.driver().view(), before.book().dev());
    }
    let gave = memory.send_early(story.ask(), came);
    proof {
        lemma_calls_of(before, *story);
        reveal(asked_on);
        if gave is Ok {
            let (v, v2) = (before.driver().view(), story.driver().view());
            assert(v.calls.is_prefix_of(v2.calls));
            story.driver_went_on(before);
            assert(line_goes_on(v, v2)) by {
                reveal(line_goes_on);
            }
            reveal(asked_well);
            reveal(same_bytes);
        }
    }
    gave
}

impl<D: ProgramDriver> CompiledDevice<D> {
    /// **Sends the weights that are whole now, and with `None` waits until all have come.** The
    /// driver's calls only grow, and either the handle has ended or the device can be asked on. The
    /// traits' view of the handle is the same whatever comes of it. If the driver fails, the handle
    /// has ended by the driver's words.
    pub(super) fn sent_early(&mut self, came: Option<(u64, u64)>)
        requires
            old(self).handle_wf(),
        ensures
            final(self).handle_wf() && final(self).hv() == old(self).hv(),
            old(self).ended is Some ==> *final(self) == *old(self),
            asked_on(old(self).story, final(self).story),
            final(self).ended is Some || asked_well(
                old(self).story,
                old(self).memory,
                final(self).story,
                final(self).memory,
            ),
    {
        if self.ended.is_some() {
            proof {
                reveal(asked_on);
            }
            return;
        }
        let ghost was = *self;
        proof {
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::on_record);
            reveal(CompiledDevice::speaks);
            reveal(can_ask);
        }
        let gave = send_early(&mut self.story, &mut self.memory, came);
        let ghost asked = *self;
        proof {
            asked.lemma_asked_device(was);
            assert(asked.hv() == was.hv()) by {
                reveal(asked_on);
            }
        }
        if let Err(why) = gave {
            self.end(why);
            proof {
                self.lemma_ended(asked, was);
            }
        }
    }

    /// Remembers what a packed launch takes, for the weights that are sent before the first one.
    pub(super) fn note_packed(&mut self, packed: &CompiledLaunch)
        requires
            old(self).handle_wf(),
        ensures
            final(self).handle_wf() && final(self).hv() == old(self).hv(),
            final(self).ended == old(self).ended,
    {
        let ghost was = *self;
        if let Some(call) = &packed.call {
            if let Ok(program) = self.programs.of(call) {
                self.memory.note_takes(program, call);
            }
        }
        proof {
            self.lemma_noted(was);
        }
    }

    /// The device took a launch: from now on an array goes with the launch that takes it.
    pub(super) fn note_launched(&mut self)
        requires
            old(self).handle_wf(),
        ensures
            final(self).handle_wf() && final(self).hv() == old(self).hv(),
            final(self).ended == old(self).ended,
    {
        let ghost was = *self;
        self.memory.launch_went();
        proof {
            self.lemma_noted(was);
        }
    }

    /// A memory with the same bytes over the same ranges leaves the handle as it was.
    proof fn lemma_noted(&self, was: Self)
        requires
            was.handle_wf(),
            *self == (CompiledDevice { memory: self.memory, ..was }),
            self.memory.told() == was.memory.told() && self.memory.mem() == was.memory.mem(),
            forall|o: crate::own::view::OwnerView, dev: coral_spec::execution::memory::DeviceId|
             #[trigger]
                was.memory.wf(o, dev) ==> self.memory.wf(o, dev),
        ensures
            self.handle_wf() && self.hv() == was.hv(),
    {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::on_record);
        reveal(CompiledDevice::speaks);
    }
}

} // verus!
