//! **Which host cache slots a copy names** (`HostCacheSlot`), for the call that submits it. An
//! offload names the slots of the places that its pages go to; a restore names those that an
//! offload filled. Both follow the lists made from the plans at startup (`open::offload_plans`), so
//! a piece of a place belongs to the same buffer in both directions.
//!
//! Nothing is promised about the slots' numbers. When the record is submitted, the path checks each
//! slot and refuses one that is not free, has another length, or was last filled by another record.
use super::host_cache_slot_table::HostCacheSlot;
use super::open::offload_plans::{HostCacheUse, OffloadedPage};
use super::PathParts;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
use vstd::prelude::*;

verus! {

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// The number of the slot of piece `at.2` of place `at.1` in the host cache of kind `at.0` on
    /// GPU `gpu`. `None`: there is no such slot.
    fn host_cache_slot_number(&self, at: (usize, u32, usize), gpu: u64) -> Option<u32> {
        if gpu >= self.side_indices.devices.len() as u64 {
            return None;
        }
        let d = self.side_indices.devices[gpu as usize]?;
        let n = self.host_cache_slot_order.find_slot_index(at.0, at.1, at.2, d)?;
        if n < u32::MAX as usize {
            Some(n as u32)
        } else {
            None
        }
    }

    /// **The slots that an offload fills**, one for each of its copies in their order (`uses`, the
    /// plan's list): page `i` of the record goes to place `places[i]` in the host cache of kind
    /// `kind`. `None`: there is no such place.
    pub fn offload_slots(&self, uses: &[HostCacheUse], kind: usize, places: &[u32]) -> Option<
        Vec<HostCacheSlot>,
    > {
        let mut l: Vec<HostCacheSlot> = Vec::with_capacity(uses.len());
        let mut i: usize = 0;
        while i < uses.len()
            invariant
                i <= uses@.len(),
            decreases uses@.len() - i,
        {
            let u = uses[i];
            if u.page as usize >= places.len() {
                return None;
            }
            let slot = self.host_cache_slot_number(
                (kind, places[u.page as usize], u.piece),
                u.gpu,
            )?;
            l.push(HostCacheSlot { buffer: u.buffer, gpu: u.gpu, slot, last_fill: None });
            i += 1;
        }
        Some(l)
    }

    /// **The slots that a restore reads**, one for each of its copies in their order (`by.reads`):
    /// those of place `place` in the host cache of kind `kind`, which record `record` of plan
    /// `by.plan` filled with its page `by.at`. `None`: there is no such place.
    pub fn restore_slots(&self, by: &OffloadedPage, record: u64, kind: usize, place: u32) -> (r:
        Option<Vec<HostCacheSlot>>)
        ensures
            r matches Some(l) ==> l@.len() == by.reads@.len() && forall|n: int|
                0 <= n < l@.len() ==> (#[trigger] l@[n]).buffer == by.reads@[n].buffer
                    && l@[n].last_fill == Some((record, by.reads@[n].offload_buffer)),
    {
        let mut l: Vec<HostCacheSlot> = Vec::with_capacity(by.reads.len());
        let mut i: usize = 0;
        while i < by.reads.len()
            invariant
                i <= by.reads@.len() && l@.len() == i,
                forall|n: int|
                    0 <= n < i ==> (#[trigger] l@[n]).buffer == by.reads@[n].buffer
                        && l@[n].last_fill == Some((record, by.reads@[n].offload_buffer)),
            decreases by.reads@.len() - i,
        {
            let x = by.reads[i];
            let slot = self.host_cache_slot_number((kind, place, x.piece), x.gpu)?;
            l.push(
                HostCacheSlot {
                    buffer: x.buffer,
                    gpu: x.gpu,
                    slot,
                    last_fill: Some((record, x.offload_buffer)),
                },
            );
            i += 1;
        }
        Some(l)
    }
}

} // verus!
